/*
Copyright 2026 The llm-d Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package inflightload

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"sync"
	"testing"

	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	srckvevents "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/kvevents"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	parserutil "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/util"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmhttp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllminference"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
	"github.com/llm-d/llm-d-router/pkg/kvevents/engineadapter"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

const (
	prefillAddress = "10.0.0.1"
	decodeAddress  = "10.0.0.2"
	prefillSource  = prefillAddress + ":8000"
	decodeSource   = decodeAddress + ":8000"
	blockSize      = 64
)

// newKVEventsProducer builds a producer in the production mode (output tokens
// excluded) with KV-event prefill completion on. The name isolates the
// completion counter's label series per test.
func newKVEventsProducer(t testing.TB, name string) *InFlightLoadProducer {
	p, _ := newBoundProducer(t, name)
	return p
}

// newBoundProducer builds a producer bound to a kv-events-source named "events".
func newBoundProducer(t testing.TB, name string) (*InFlightLoadProducer, *srckvevents.Source) {
	return newBoundProducerForEngine(t, name, "")
}

func newBoundProducerForEngine(t testing.TB, name, engineType string, opts ...srckvevents.Option) (*InFlightLoadProducer, *srckvevents.Source) {
	raw, err := json.Marshal(Config{KVEventsSourceRef: "events"})
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	// The metric vectors are process-global; each test reads its own label set from zero.
	prefillCompletions.DeleteLabelValues(name, signalKVEvent)
	prefillCompletions.DeleteLabelValues(name, signalFirstByte)
	prefillPending.DeleteLabelValues(name)
	cfg := kvevents.DefaultConfig()
	cfg.EngineType = engineType
	cfg.PodDiscoveryConfig.PodLabelSelector = ""
	source, err := srckvevents.New(ctx, "events", cfg, opts...)
	require.NoError(t, err)
	handle := testutils.NewTestHandle(ctx)
	handle.AddPlugin("events", source)
	p, err := InFlightLoadProducerFactory(name, json.NewDecoder(bytes.NewReader(raw)), handle)
	require.NoError(t, err)
	return p.(*InFlightLoadProducer), source
}

func TestKVEventsSourceRefBindsTheProducer(t *testing.T) {
	p, source := newBoundProducer(t, "bound")
	require.True(t, p.prefillFromKVEvents)
	state, err := source.DumpState()
	require.NoError(t, err)
	require.Contains(t, string(state), `"consumers":["`+p.TypedName().String()+`"]`)
}

func TestKVEventsSourceRefFailsStartupWhenMisconfigured(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	handle := testutils.NewTestHandle(ctx)
	handle.AddPlugin("other", &stubPlugin{name: "other"})
	for name, tc := range map[string]struct{ ref, want string }{
		"unknown plugin":    {"missing", "no plugin with the name 'missing'"},
		"wrong plugin type": {"other", "not an instance of *kvevents.Source"},
	} {
		t.Run(name, func(t *testing.T) {
			raw, err := json.Marshal(Config{KVEventsSourceRef: tc.ref})
			require.NoError(t, err)
			_, err = InFlightLoadProducerFactory("misconfigured", json.NewDecoder(bytes.NewReader(raw)), handle)
			require.ErrorContains(t, err, tc.want)
		})
	}
}

type stubPlugin struct{ name string }

func (s *stubPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "stub", Name: s.name}
}

func newEventEndpoint(name, role, address string) *stubSchedulingEndpoint {
	ep := newStubSchedulingEndpointWithRole(name, role)
	ep.metadata.Address = address
	ep.metadata.Port = "8000"
	return ep
}

func pdResult(prefill, decode fwksched.Endpoint) *fwksched.SchedulingResult {
	return &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		PrefillProfileName: "prefill",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"prefill": {TargetEndpoints: []fwksched.Endpoint{prefill}},
			"decode":  {TargetEndpoints: []fwksched.Endpoint{decode}},
		},
	}
}

func seq(start, n int) []uint32 {
	tokens := make([]uint32, n)
	for i := range tokens {
		tokens[i] = uint32(start + i) //nolint:gosec // test values
	}
	return tokens
}

func newStampedRequest(id string, prompts ...[]uint32) *fwksched.InferenceRequest {
	tokenized := &fwkrequest.TokenizedRequest{}
	for _, prompt := range prompts {
		tokenized.Prompts = append(tokenized.Prompts, fwkrequest.PromptTokens{TokenIDs: prompt})
	}
	return &fwksched.InferenceRequest{
		RequestID: id,
		Headers:   map[string]string{},
		Body:      &fwkrequest.InferenceRequestBody{TokenizedRequest: tokenized},
	}
}

func storeBatch(stamp string, tokens []uint32) kvevents.EventBatch {
	return kvevents.EventBatch{Events: []kvevents.GenericEvent{&kvevents.BlockStoredEvent{
		SessionID:   &stamp,
		BlockSize:   blockSize,
		Tokens:      tokens,
		BlockHashes: make([]uint64, len(tokens)/blockSize),
	}}}
}

func completions(name, signal string) float64 {
	return promtestutil.ToFloat64(prefillCompletions.WithLabelValues(name, signal))
}

func pendingWatch(name string) float64 {
	return promtestutil.ToFloat64(prefillPending.WithLabelValues(name))
}

func TestKVEventPrefillCompletion_ReleasesWhenDecodeStoresLastBlock(t *testing.T) {
	t.Parallel()
	const name = "kv-release"
	producer := newKVEventsProducer(t, name)
	ctx := context.Background()
	prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
	prefillID, decodeID := fullEndpointName("prefill-0"), fullEndpointName("decode-0")

	prompt := seq(0, 200) // last full block: tokens 128..191
	req := newStampedRequest("req-1", prompt)
	res := pdResult(prefill, decode)
	require.NoError(t, producer.PreRequest(ctx, req, res))
	require.Equal(t, "req-1", req.Headers[sessionIDHeader], "request carries its id as the engine session stamp")
	require.Equal(t, int64(1), producer.requestTracker.get(prefillID))
	require.Equal(t, int64(200), producer.tokenTracker.get(prefillID))
	require.Equal(t, int64(200), producer.tokenTracker.get(decodeID))
	require.Equal(t, float64(1), pendingWatch(name))

	// The prefill engine computes and stores every block: it still holds them for
	// the decode engine's pull, so the prefill entry stays.
	require.NoError(t, producer.ProcessEvents(ctx, kvevents.EventSource{Endpoint: prefillSource}, storeBatch("req-1", prompt[:192])))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillID))
	require.Equal(t, int64(200), producer.tokenTracker.get(prefillID))
	require.Equal(t, float64(0), completions(name, signalKVEvent))

	// The decode engine stores the pulled blocks: the prefill entry is released
	// in full and the decode entry's tokens are freed, as at first byte.
	require.NoError(t, producer.ProcessEvents(ctx, kvevents.EventSource{Endpoint: decodeSource}, storeBatch("req-1", prompt[:192])))
	require.Equal(t, int64(0), producer.requestTracker.get(prefillID))
	require.Equal(t, int64(0), producer.tokenTracker.get(prefillID))
	require.Equal(t, int64(1), producer.requestTracker.get(decodeID))
	require.Equal(t, int64(0), producer.tokenTracker.get(decodeID))
	require.Equal(t, float64(1), completions(name, signalKVEvent))
	require.Equal(t, float64(0), pendingWatch(name))

	// First byte finds the request already released and counts nothing.
	req.SchedulingResult = res
	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
	require.Equal(t, float64(0), completions(name, signalFirstByte))
	producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
	require.Equal(t, int64(0), producer.requestTracker.get(decodeID))
}

// An SGLang decode engine reads the top-level body session_id and publishes the
// pulled prompt at its default page size of 1 stamped with that session id.
func TestKVEventPrefillCompletion_SGLangDecodeStore(t *testing.T) {
	t.Parallel()
	const name = "kv-release-sglang"
	producer, _ := newBoundProducerForEngine(t, name, kvevents.EngineTypeSGLang, srckvevents.WithStampSessionID(true))
	ctx := context.Background()
	prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
	prefillID := fullEndpointName("prefill-0")

	prompt := seq(0, 200)
	req := newStampedRequest("req-sglang", prompt)
	envelope, err := parserutil.UnmarshalEnvelope([]byte(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`))
	require.NoError(t, err)
	req.Body.Payload = fwkrequest.PayloadMap(envelope)
	require.NoError(t, producer.PreRequest(ctx, req, pdResult(prefill, decode)))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillID))
	require.True(t, req.Body.Mutated, "stamping body session_id marks the body for repackaging")
	require.Empty(t, req.Headers[sessionIDHeader], "SGLang stamping writes the body, leaving headers untouched")

	stampedBody, ok := req.Body.Payload.(fwkrequest.PayloadMap)
	require.True(t, ok)
	require.Equal(t, "req-sglang", stampedBody[sessionIDField])
	wireBytes, err := req.Body.WirePayload().(fwkrequest.Marshaler).Marshal()
	require.NoError(t, err)
	var wire map[string]any
	require.NoError(t, json.Unmarshal(wireBytes, &wire))
	require.Equal(t, "req-sglang", wire[sessionIDField])
	require.Equal(t, "m", wire["model"])

	payload, err := msgpack.Marshal([]any{1.0, []any{map[string]any{
		"type":         "BlockStored",
		"block_hashes": seq(1000, len(prompt)),
		"token_ids":    prompt,
		"block_size":   1,
		"medium":       "GPU",
		"session_id":   stampedBody[sessionIDField],
	}}, nil})
	require.NoError(t, err)
	_, _, batch, err := engineadapter.NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{
		Topic: "kv@" + decodeSource + "@model", Payload: payload,
	})
	require.NoError(t, err)

	require.NoError(t, producer.ProcessEvents(ctx, kvevents.EventSource{Endpoint: decodeSource}, batch))
	require.Equal(t, int64(0), producer.requestTracker.get(prefillID))
	require.Equal(t, float64(1), completions(name, signalKVEvent))
}

func TestKVEventPrefillCompletion_SGLangDefaultSkipsBodyStamp(t *testing.T) {
	t.Parallel()
	const name = "kv-sglang-default-no-stamp"
	producer, _ := newBoundProducerForEngine(t, name, kvevents.EngineTypeSGLang)
	ctx := context.Background()
	prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
	prefillID := fullEndpointName("prefill-0")

	prompt := seq(0, 200)
	req := newStampedRequest("req-sglang-default", prompt)
	envelope, err := parserutil.UnmarshalEnvelope([]byte(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`))
	require.NoError(t, err)
	req.Body.Payload = fwkrequest.PayloadMap(envelope)
	res := pdResult(prefill, decode)
	require.NoError(t, producer.PreRequest(ctx, req, res))

	require.False(t, req.Body.Mutated, "SGLang pools leave the request body unstamped by default")
	_, hasSessionID := req.Body.Payload.(fwkrequest.PayloadMap)[sessionIDField]
	require.False(t, hasSessionID)
	require.Empty(t, req.Headers[sessionIDHeader])
	require.Equal(t, float64(0), pendingWatch(name))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillID))

	req.SchedulingResult = res
	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
	require.Equal(t, int64(0), producer.requestTracker.get(prefillID))
}

func TestKVEventPrefillCompletion_SGLangDefaultMatchesClientSessionID(t *testing.T) {
	t.Parallel()
	const name = "kv-sglang-default-client-session"
	producer, _ := newBoundProducerForEngine(t, name, kvevents.EngineTypeSGLang)
	ctx := context.Background()
	prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
	prefillID := fullEndpointName("prefill-0")

	prompt := seq(0, 200)
	req := newStampedRequest("req-sglang-client", prompt)
	envelope, err := parserutil.UnmarshalEnvelope([]byte(`{"model":"m","session_id":"client-sglang"}`))
	require.NoError(t, err)
	req.Body.Payload = fwkrequest.PayloadMap(envelope)
	require.NoError(t, producer.PreRequest(ctx, req, pdResult(prefill, decode)))

	require.False(t, req.Body.Mutated, "client session_id is observed without mutating the body")
	require.Equal(t, float64(1), pendingWatch(name))

	// A block outside the prompt under a client session must not release the entry.
	source := kvevents.EventSource{Endpoint: decodeSource}
	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("client-sglang", seq(9000, blockSize))))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillID))

	// The prompt's last full block releases prefill even with body stamping off.
	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("client-sglang", prompt[128:192])))
	require.Equal(t, int64(0), producer.requestTracker.get(prefillID))
	require.Equal(t, float64(1), completions(name, signalKVEvent))
	require.Equal(t, float64(0), pendingWatch(name))
}

func TestKVEventPrefillCompletion_SGLangSessionParamsFallsBackToFirstByte(t *testing.T) {
	t.Parallel()
	const name = "kv-sglang-session-params"
	producer, _ := newBoundProducerForEngine(t, name, kvevents.EngineTypeSGLang, srckvevents.WithStampSessionID(true))
	ctx := context.Background()
	prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
	prefillID := fullEndpointName("prefill-0")

	prompt := seq(0, 200)
	req := newStampedRequest("req-sp", prompt)
	envelope, err := parserutil.UnmarshalEnvelope([]byte(`{"model":"m","session_params":{"id":"sess-1"}}`))
	require.NoError(t, err)
	req.Body.Payload = fwkrequest.PayloadMap(envelope)
	res := pdResult(prefill, decode)
	require.NoError(t, producer.PreRequest(ctx, req, res))

	require.False(t, req.Body.Mutated, "session_params prevents body session_id injection")
	_, hasSessionID := req.Body.Payload.(fwkrequest.PayloadMap)[sessionIDField]
	require.False(t, hasSessionID)
	require.Empty(t, req.Headers[sessionIDHeader])
	require.Equal(t, float64(0), pendingWatch(name))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillID))

	req.SchedulingResult = res
	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
	require.Equal(t, int64(0), producer.requestTracker.get(prefillID))
}

func TestKVEventPrefillCompletion_VLLMStampDisabledSkipsHeaderStamp(t *testing.T) {
	t.Parallel()
	const name = "kv-vllm-no-stamp"
	producer, _ := newBoundProducerForEngine(t, name, kvevents.EngineTypeVLLM, srckvevents.WithStampSessionID(false))
	ctx := context.Background()
	prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
	prefillID := fullEndpointName("prefill-0")

	prompt := seq(0, 200)
	unstamped := newStampedRequest("req-vllm-unstamped", prompt)
	res := pdResult(prefill, decode)
	require.NoError(t, producer.PreRequest(ctx, unstamped, res))
	require.Empty(t, unstamped.Headers[sessionIDHeader], "stampSessionID=false skips header injection")
	require.Equal(t, float64(0), pendingWatch(name))

	// A client-supplied header is still observed when stamping is disabled.
	clientReq := newStampedRequest("req-vllm-client", prompt)
	clientReq.Headers["X-Session-ID"] = "client-vllm"
	require.NoError(t, producer.PreRequest(ctx, clientReq, res))
	require.Equal(t, float64(1), pendingWatch(name))
	require.NoError(t, producer.ProcessEvents(ctx, kvevents.EventSource{Endpoint: decodeSource}, storeBatch("client-vllm", prompt[128:192])))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillID), "only clientReq's prefill entry is released")
	require.Equal(t, float64(1), completions(name, signalKVEvent))
}

func TestKVEventPrefillCompletion_SGLangConcurrentStampingAndEvents(t *testing.T) {
	t.Parallel()
	const name = "kv-sglang-concurrent"
	producer, _ := newBoundProducerForEngine(t, name, kvevents.EngineTypeSGLang, srckvevents.WithStampSessionID(true))
	ctx := context.Background()
	prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
	prefillID := fullEndpointName("prefill-0")

	// Repeated token blocks across concurrent requests exercise shared-prefix matching.
	repeatedPrefix := make([]uint32, 128)
	for i := range repeatedPrefix {
		repeatedPrefix[i] = uint32(i % 7) //nolint:gosec // test values
	}
	const numReqs = 16
	var wg sync.WaitGroup
	for i := range numReqs {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			prompt := append(slices.Clone(repeatedPrefix), seq(1000+i*100, 72)...)
			reqID := fmt.Sprintf("req-conc-%d", i)
			req := newStampedRequest(reqID, prompt)
			envelope, err := parserutil.UnmarshalEnvelope([]byte(`{"model":"m"}`))
			if err != nil {
				t.Errorf("unmarshal envelope: %v", err)
				return
			}
			req.Body.Payload = fwkrequest.PayloadMap(envelope)
			if err := producer.PreRequest(ctx, req, pdResult(prefill, decode)); err != nil {
				t.Errorf("PreRequest(%s): %v", reqID, err)
				return
			}
			if err := producer.ProcessEvents(ctx, kvevents.EventSource{Endpoint: decodeSource}, storeBatch(reqID, prompt[128:192])); err != nil {
				t.Errorf("ProcessEvents(%s): %v", reqID, err)
			}
		}(i)
	}
	wg.Wait()
	require.Equal(t, int64(0), producer.requestTracker.get(prefillID))
	require.Equal(t, float64(numReqs), completions(name, signalKVEvent))
	require.Equal(t, float64(0), pendingWatch(name))
}

func TestKVEventPrefillCompletion_IgnoresOtherBlocks(t *testing.T) {
	t.Parallel()
	producer := newKVEventsProducer(t, "kv-other-blocks")
	ctx := context.Background()
	prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
	prefillID := fullEndpointName("prefill-0")

	prompt := seq(0, 200)
	req := newStampedRequest("req-2", prompt)
	require.NoError(t, producer.PreRequest(ctx, req, pdResult(prefill, decode)))

	source := kvevents.EventSource{Endpoint: decodeSource}
	// A store of another request under a different stamp is not this request's.
	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("someone-else", prompt[128:192])))
	// A store whose trailing block is not the prompt's last full block completes nothing.
	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("req-2", prompt[:64])))
	// The last block reported from an engine the request was not dispatched to is ignored.
	require.NoError(t, producer.ProcessEvents(ctx, kvevents.EventSource{Endpoint: "10.0.0.9:8000"}, storeBatch("req-2", prompt[128:192])))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillID))
	require.Equal(t, int64(200), producer.tokenTracker.get(prefillID))
}

func TestKVEventPrefillCompletion_ClientSessionIDIsTheStamp(t *testing.T) {
	t.Parallel()
	producer := newKVEventsProducer(t, "kv-client-stamp")
	ctx := context.Background()
	prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
	prefillID := fullEndpointName("prefill-0")

	prompt := seq(0, 200)
	req := newStampedRequest("req-3", prompt)
	req.Body.Payload = fwkrequest.PayloadMap{sessionIDField: "client-session"}
	require.NoError(t, producer.PreRequest(ctx, req, pdResult(prefill, decode)))
	require.Empty(t, req.Headers[sessionIDHeader], "a client session id is left in place")

	source := kvevents.EventSource{Endpoint: decodeSource}
	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("req-3", prompt[128:192])))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillID), "the engine echoes the client's id, not the request id")
	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("client-session", prompt[128:192])))
	require.Equal(t, int64(0), producer.requestTracker.get(prefillID))
}

// vllm.Inference Generate echoes only GenerateRequest.session_id, and vLLM's
// HTTP generate API echoes only the session header, ignoring a body
// session_id.
func TestKVEventPrefillCompletion_GenerateSessionIDMatchesEngine(t *testing.T) {
	t.Parallel()
	prompt := seq(0, 200)
	session := "client-session"
	grpcFramed, err := grpcframe.MarshalProto(&vllmpb.GenerateRequest{
		Model:     "m",
		Prompt:    &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: prompt}},
		SessionId: &session,
	})
	require.NoError(t, err)
	grpcParsed, err := vllminference.NewVllmInferenceParser().ParseRequest(context.Background(), grpcFramed,
		map[string]string{":path": vllmpb.Inference_Generate_FullMethodName})
	require.NoError(t, err)
	noSessionFramed, err := grpcframe.MarshalProto(&vllmpb.GenerateRequest{
		Model:  "m",
		Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: prompt}},
	})
	require.NoError(t, err)
	httpBody, err := json.Marshal(map[string]any{
		"model": "m", "token_ids": prompt, "sampling_params": map[string]any{"max_tokens": 4}, "session_id": session,
	})
	require.NoError(t, err)
	httpParsed, err := vllmhttp.NewVllmHTTPParser().ParseRequest(context.Background(), httpBody,
		map[string]string{":path": reqcommon.PathVLLMGenerate})
	require.NoError(t, err)

	cases := []struct {
		name    string
		path    string
		payload fwkrequest.RequestPayload
		// header is a session header the client sent.
		header string
		// engineStamp is the session id the engine tags store events with.
		engineStamp string
		// wantPrefill is the prefill load left after the store event.
		wantPrefill int64
	}{
		{name: "grpc_session_id_field", path: vllmpb.Inference_Generate_FullMethodName, payload: grpcParsed.Body.Payload, engineStamp: session},
		{name: "grpc_session_id_field_beats_header", path: vllmpb.Inference_Generate_FullMethodName, payload: grpcParsed.Body.Payload, header: "header-session", engineStamp: session},
		{name: "grpc_stream_session_id_field", path: vllmpb.Inference_GenerateStream_FullMethodName, payload: grpcParsed.Body.Payload, engineStamp: session},
		{name: "http_body_session_id_ignored", path: reqcommon.PathVLLMGenerate, payload: httpParsed.Body.Payload, engineStamp: "req-g"},
		// Without session_id the engine stores with no session, so the request
		// is not watched and completes at the first response byte instead.
		{name: "grpc_without_session_id_not_watched", path: vllmpb.Inference_Generate_FullMethodName, payload: fwkrequest.PayloadBytes(noSessionFramed), engineStamp: "", wantPrefill: 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			name := "kv-gen-session-" + tc.name
			producer := newKVEventsProducer(t, name)
			ctx := context.Background()
			prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
			decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
			prefillID := fullEndpointName("prefill-0")

			req := newStampedRequest("req-g", prompt)
			req.Headers[":path"] = tc.path
			req.Body.Payload = tc.payload
			if tc.header != "" {
				req.Headers[sessionIDHeader] = tc.header
			}
			require.NoError(t, producer.PreRequest(ctx, req, pdResult(prefill, decode)))
			require.Equal(t, int64(1), producer.requestTracker.get(prefillID))
			wantWatch := 0.0
			if tc.engineStamp != "" {
				wantWatch = 1
			}
			require.Equal(t, wantWatch, pendingWatch(name))
			wantHeader := tc.header
			if tc.path == reqcommon.PathVLLMGenerate {
				wantHeader = "req-g"
			}
			require.Equal(t, wantHeader, req.Headers[sessionIDHeader],
				"only HTTP generate reads the session header, so only it is stamped")

			source := kvevents.EventSource{Endpoint: decodeSource}
			require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch(tc.engineStamp, prompt[128:192])))
			require.Equal(t, tc.wantPrefill, producer.requestTracker.get(prefillID),
				"the store event tagged with the id the engine received completes the prefill footprint")
		})
	}
}

func TestSessionStampGenerateWithoutSessionID(t *testing.T) {
	t.Parallel()
	framed, err := grpcframe.MarshalProto(&vllmpb.GenerateRequest{
		Model:  "m",
		Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: seq(0, 64)}},
	})
	require.NoError(t, err)
	req := newStampedRequest("req-g", seq(0, 64))
	req.Headers[":path"] = vllmpb.Inference_Generate_FullMethodName
	req.Body.Payload = fwkrequest.PayloadBytes(framed)
	stamp, own, ok := sessionStamp(req, kvevents.EngineTypeVLLM, true)
	require.False(t, ok)
	require.False(t, own)
	require.Empty(t, stamp, "the engine ignores a session header, so there is no stamp to wait for")
	_, stamped := req.Headers[sessionIDHeader]
	require.False(t, stamped, "no header is stamped that the engine would ignore")
}

func TestSessionStampPrecedence(t *testing.T) {
	t.Parallel()
	header := newStampedRequest("req-h", seq(0, 64))
	header.Headers["X-Session-ID"] = "from-header"
	header.Body.Payload = fwkrequest.PayloadMap{extraArgsField: map[string]any{sessionIDField: "from-xargs"}}
	stamp, own, ok := sessionStamp(header, kvevents.EngineTypeVLLM, true)
	require.True(t, ok)
	require.False(t, own)
	require.Equal(t, "from-header", stamp)
	require.False(t, header.Body.Mutated)

	xargs := newStampedRequest("req-x", seq(0, 64))
	xargs.Body.Payload = fwkrequest.PayloadMap{extraArgsField: map[string]any{sessionIDField: "from-xargs"}}
	stamp, own, ok = sessionStamp(xargs, kvevents.EngineTypeVLLM, true)
	require.True(t, ok)
	require.False(t, own)
	require.Equal(t, "from-xargs", stamp)
	require.Empty(t, xargs.Headers[sessionIDHeader])
	require.False(t, xargs.Body.Mutated)

	fresh := newStampedRequest("req-f", seq(0, 64))
	fresh.Body.Payload = fwkrequest.PayloadMap{"model": "m"}
	stamp, own, ok = sessionStamp(fresh, kvevents.EngineTypeVLLM, true)
	require.True(t, ok)
	require.True(t, own, "the producer's own stamp is the request id")
	require.Equal(t, "req-f", stamp)
	require.Equal(t, "req-f", fresh.Headers[sessionIDHeader])
	require.False(t, fresh.Body.Mutated, "vLLM stamps the header without mutating the body")

	disallowed := newStampedRequest("req-no-stamp", seq(0, 64))
	disallowed.Body.Payload = fwkrequest.PayloadMap{"model": "m"}
	stamp, own, ok = sessionStamp(disallowed, kvevents.EngineTypeVLLM, false)
	require.False(t, ok)
	require.False(t, own)
	require.Empty(t, stamp)
	require.Empty(t, disallowed.Headers[sessionIDHeader])

	clientWhileDisallowed := newStampedRequest("req-client-no-stamp", seq(0, 64))
	clientWhileDisallowed.Headers["X-Session-ID"] = "client-hdr"
	stamp, own, ok = sessionStamp(clientWhileDisallowed, kvevents.EngineTypeVLLM, false)
	require.True(t, ok)
	require.False(t, own)
	require.Equal(t, "client-hdr", stamp)

	none := newStampedRequest("req-n", seq(0, 64))
	none.Headers = nil
	_, _, ok = sessionStamp(none, kvevents.EngineTypeVLLM, true)
	require.False(t, ok, "no header map to stamp")
}

func TestSessionStampReadsEnvelopeXargs(t *testing.T) {
	t.Parallel()
	payload, err := parserutil.UnmarshalEnvelope([]byte(`{"model":"m","vllm_xargs":{"session_id":"from-xargs"}}`))
	require.NoError(t, err)
	req := newStampedRequest("req-e", seq(0, 64))
	req.Body.Payload = fwkrequest.PayloadMap(payload)
	stamp, own, ok := sessionStamp(req, kvevents.EngineTypeVLLM, true)
	require.True(t, ok)
	require.False(t, own)
	require.Equal(t, "from-xargs", stamp)
	require.Empty(t, req.Headers[sessionIDHeader], "the client's vllm_xargs session id is left in place")
}

func TestSessionStampSGLang(t *testing.T) {
	t.Parallel()

	t.Run("stamps OpenAI envelope body without touching headers", func(t *testing.T) {
		payload, err := parserutil.UnmarshalEnvelope([]byte(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`))
		require.NoError(t, err)
		req := newStampedRequest("req-sglang", seq(0, 64))
		req.Body.Payload = fwkrequest.PayloadMap(payload)
		stamp, own, ok := sessionStamp(req, kvevents.EngineTypeSGLang, true)
		require.True(t, ok)
		require.True(t, own)
		require.Equal(t, "req-sglang", stamp)
		require.True(t, req.Body.Mutated)
		require.Equal(t, "req-sglang", req.Body.Payload.(fwkrequest.PayloadMap)[sessionIDField])
		require.Empty(t, req.Headers[sessionIDHeader])
	})

	t.Run("skips_body_stamp_when_disabled", func(t *testing.T) {
		payload, err := parserutil.UnmarshalEnvelope([]byte(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`))
		require.NoError(t, err)
		req := newStampedRequest("req-sglang-off", seq(0, 64))
		req.Body.Payload = fwkrequest.PayloadMap(payload)
		stamp, own, ok := sessionStamp(req, kvevents.EngineTypeSGLang, false)
		require.False(t, ok)
		require.False(t, own)
		require.Empty(t, stamp)
		require.False(t, req.Body.Mutated)
		_, hasSessionID := req.Body.Payload.(fwkrequest.PayloadMap)[sessionIDField]
		require.False(t, hasSessionID)
		require.Empty(t, req.Headers[sessionIDHeader])
	})

	t.Run("stamps native generate body preserving raw input_ids", func(t *testing.T) {
		payload, err := parserutil.UnmarshalMapWithRawField([]byte(`{"input_ids":[1,2,3]}`), "input_ids")
		require.NoError(t, err)
		req := newStampedRequest("req-gen", seq(0, 64))
		req.Body.Payload = fwkrequest.PayloadMap(payload)
		stamp, own, ok := sessionStamp(req, kvevents.EngineTypeSGLang, true)
		require.True(t, ok)
		require.True(t, own)
		require.Equal(t, "req-gen", stamp)
		require.True(t, req.Body.Mutated)
		wire, err := req.Body.Payload.(fwkrequest.Marshaler).Marshal()
		require.NoError(t, err)
		require.JSONEq(t, `{"input_ids":[1,2,3],"session_id":"req-gen"}`, string(wire))
	})

	t.Run("keeps client body session_id without mutating", func(t *testing.T) {
		for _, allowStamp := range []bool{false, true} {
			for name, payload := range map[string]fwkrequest.PayloadMap{
				"string":      {sessionIDField: "client-sess"},
				"raw_message": {sessionIDField: json.RawMessage(`"client-sess"`)},
			} {
				t.Run(fmt.Sprintf("%s_allow_%t", name, allowStamp), func(t *testing.T) {
					req := newStampedRequest("req-c", seq(0, 64))
					req.Body.Payload = payload
					stamp, own, ok := sessionStamp(req, kvevents.EngineTypeSGLang, allowStamp)
					require.True(t, ok)
					require.False(t, own)
					require.Equal(t, "client-sess", stamp)
					require.False(t, req.Body.Mutated)
					require.Empty(t, req.Headers[sessionIDHeader])
				})
			}
		}
	})

	t.Run("skips empty or malformed client session_id without overwriting", func(t *testing.T) {
		for name, val := range map[string]any{
			"empty string": "",
			"number":       42,
			"invalid raw":  json.RawMessage(`{`),
		} {
			t.Run(name, func(t *testing.T) {
				req := newStampedRequest("req-bad-sid", seq(0, 64))
				req.Body.Payload = fwkrequest.PayloadMap{sessionIDField: val}
				stamp, own, ok := sessionStamp(req, kvevents.EngineTypeSGLang, true)
				require.False(t, ok)
				require.False(t, own)
				require.Empty(t, stamp)
				require.False(t, req.Body.Mutated)
				require.Equal(t, val, req.Body.Payload.(fwkrequest.PayloadMap)[sessionIDField])
			})
		}
	})

	t.Run("skips stamping when session_params is present", func(t *testing.T) {
		envelope, err := parserutil.UnmarshalEnvelope([]byte(`{"model":"m","session_params":{"id":"sess-1"}}`))
		require.NoError(t, err)
		emptyEnvelope, err := parserutil.UnmarshalEnvelope([]byte(`{"model":"m","session_params":{}}`))
		require.NoError(t, err)
		genMap, err := parserutil.UnmarshalMapWithRawField([]byte(`{"input_ids":[1,2],"session_params":{"id":"sess-1"}}`), "input_ids")
		require.NoError(t, err)
		for name, payload := range map[string]fwkrequest.PayloadMap{
			"envelope object":       fwkrequest.PayloadMap(envelope),
			"envelope empty object": fwkrequest.PayloadMap(emptyEnvelope),
			"decoded map":           fwkrequest.PayloadMap(genMap),
			"malformed raw":         {sessionParamsField: json.RawMessage(`{`)},
			"with session_id too":   {sessionIDField: "client-sess", sessionParamsField: map[string]any{"id": "sess-1"}},
		} {
			t.Run(name, func(t *testing.T) {
				req := newStampedRequest("req-sp", seq(0, 64))
				req.Body.Payload = payload
				_, hadSessionID := payload[sessionIDField]
				stamp, own, ok := sessionStamp(req, kvevents.EngineTypeSGLang, true)
				require.False(t, ok)
				require.False(t, own)
				require.Empty(t, stamp)
				require.False(t, req.Body.Mutated)
				if !hadSessionID {
					_, hasSessionID := payload[sessionIDField]
					require.False(t, hasSessionID)
				}
			})
		}
	})

	t.Run("treats explicit null session_id and session_params as unset", func(t *testing.T) {
		envelope, err := parserutil.UnmarshalEnvelope([]byte(`{"model":"m","session_id":null,"session_params":null}`))
		require.NoError(t, err)
		for name, payload := range map[string]fwkrequest.PayloadMap{
			"envelope nulls": fwkrequest.PayloadMap(envelope),
			"raw nulls":      {sessionIDField: json.RawMessage(`null`), sessionParamsField: json.RawMessage(`null`)},
			"go nils":        {sessionIDField: nil, sessionParamsField: nil},
		} {
			t.Run(name, func(t *testing.T) {
				req := newStampedRequest("req-null", seq(0, 64))
				req.Body.Payload = payload
				stamp, own, ok := sessionStamp(req, kvevents.EngineTypeSGLang, true)
				require.True(t, ok)
				require.True(t, own)
				require.Equal(t, "req-null", stamp)
				require.True(t, req.Body.Mutated)
				require.Equal(t, "req-null", payload[sessionIDField])
			})
		}
	})

	t.Run("ignores X-Session-ID header and vllm_xargs on SGLang", func(t *testing.T) {
		req := newStampedRequest("req-hdr", seq(0, 64))
		req.Headers["X-Session-ID"] = "client-header"
		req.Body.Payload = fwkrequest.PayloadMap{
			"model":        "m",
			extraArgsField: map[string]any{sessionIDField: "xargs-id"},
		}
		stamp, own, ok := sessionStamp(req, kvevents.EngineTypeSGLang, true)
		require.True(t, ok)
		require.True(t, own)
		require.Equal(t, "req-hdr", stamp)
		require.True(t, req.Body.Mutated)
		require.Equal(t, "req-hdr", req.Body.Payload.(fwkrequest.PayloadMap)[sessionIDField])
		require.Equal(t, "client-header", req.Headers["X-Session-ID"], "client header is left intact")
	})

	t.Run("skips non-map payloads and empty request id", func(t *testing.T) {
		grpcReq := newStampedRequest("req-grpc", seq(0, 64))
		grpcReq.Body.Payload = fwkrequest.PayloadBytes([]byte{1, 2, 3})
		_, _, ok := sessionStamp(grpcReq, kvevents.EngineTypeSGLang, true)
		require.False(t, ok)
		require.False(t, grpcReq.Body.Mutated)
		require.Empty(t, grpcReq.Headers[sessionIDHeader])

		nilPayload := newStampedRequest("req-nil", seq(0, 64))
		_, _, ok = sessionStamp(nilPayload, kvevents.EngineTypeSGLang, true)
		require.False(t, ok)
		require.False(t, nilPayload.Body.Mutated)

		emptyID := newStampedRequest("", seq(0, 64))
		emptyID.Body.Payload = fwkrequest.PayloadMap{"model": "m"}
		_, _, ok = sessionStamp(emptyID, kvevents.EngineTypeSGLang, true)
		require.False(t, ok)
		require.False(t, emptyID.Body.Mutated)
		_, hasSessionID := emptyID.Body.Payload.(fwkrequest.PayloadMap)[sessionIDField]
		require.False(t, hasSessionID)
	})
}

func TestKVEventPrefillCompletion_NilBodyIsNotWatched(t *testing.T) {
	t.Parallel()
	const name = "kv-nil-body"
	producer := newKVEventsProducer(t, name)
	prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)

	req := newStampedRequest("req-nb", seq(0, 200))
	req.Body = nil
	require.NoError(t, producer.PreRequest(context.Background(), req, pdResult(prefill, decode)))
	require.Empty(t, req.Headers[sessionIDHeader], "a request without prompt tokens is not stamped")
	require.Equal(t, int64(1), producer.requestTracker.get(fullEndpointName("prefill-0")))
	require.Equal(t, float64(0), pendingWatch(name))
}

func TestKVEventPrefillCompletion_IPv6Endpoint(t *testing.T) {
	t.Parallel()
	const name = "kv-ipv6"
	producer := newKVEventsProducer(t, name)
	ctx := context.Background()
	prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, "fd00::1")
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, "fd00::2")
	prefillID := fullEndpointName("prefill-0")

	prompt := seq(0, 200)
	require.NoError(t, producer.PreRequest(ctx, newStampedRequest("req-v6", prompt), pdResult(prefill, decode)))
	// kv-events-source names an engine's events "<address>:<port>" without brackets.
	source := kvevents.EventSource{Endpoint: "fd00::2:8000"}
	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("req-v6", prompt[128:192])))
	require.Equal(t, int64(0), producer.requestTracker.get(prefillID))
	require.Equal(t, float64(1), completions(name, signalKVEvent))
}

func TestKVEventPrefillCompletion_SharedClientSessionKeepsEveryRequest(t *testing.T) {
	t.Parallel()
	producer := newKVEventsProducer(t, "kv-shared-session")
	ctx := context.Background()
	prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
	prefillID := fullEndpointName("prefill-0")

	promptA, promptB := seq(0, 200), seq(1000, 200)
	for id, prompt := range map[string][]uint32{"req-a": promptA, "req-b": promptB} {
		req := newStampedRequest(id, prompt)
		req.Body.Payload = fwkrequest.PayloadMap{sessionIDField: "shared"}
		require.NoError(t, producer.PreRequest(ctx, req, pdResult(prefill, decode)))
	}
	require.Equal(t, int64(2), producer.requestTracker.get(prefillID))
	require.Equal(t, float64(2), pendingWatch("kv-shared-session"))

	source := kvevents.EventSource{Endpoint: decodeSource}
	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("shared", promptB[128:192])))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillID), "B's last block completes B only")
	require.Equal(t, float64(1), pendingWatch("kv-shared-session"))
	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("shared", seq(5000, 64))))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillID), "a block outside the prompt under a shared stamp belongs to another request")
	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("shared", promptA[128:192])))
	require.Equal(t, int64(0), producer.requestTracker.get(prefillID))
	require.Equal(t, float64(0), pendingWatch("kv-shared-session"))
}

// Two requests share a client session and their prompts end in the same full
// block after different prefixes. A is watched before B. Each store event
// completes at most one of them, and an event whose run covers the blocks
// before the shared one completes only the request whose prompt holds that run.
func TestKVEventPrefillCompletion_SharedClientSessionSameLastBlock(t *testing.T) {
	cases := []struct {
		name string
		// stored is the token range of B's prompt that B's store event carries.
		from, to int
		// wantA and wantB are the requests left on A's and B's prefill
		// endpoints after B's event.
		wantA, wantB int64
	}{
		{name: "last_block_only", from: 128, to: 192, wantA: 0, wantB: 1},
		{name: "run_with_the_block_before", from: 64, to: 192, wantA: 1, wantB: 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			name := "kv-shared-same-tail-" + tc.name
			producer := newKVEventsProducer(t, name)
			ctx := t.Context()
			prefillA := newEventEndpoint("prefill-a", bylabel.RolePrefill, prefillAddress)
			prefillB := newEventEndpoint("prefill-b", bylabel.RolePrefill, "10.0.0.3")
			decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
			prefillAID, prefillBID := fullEndpointName("prefill-a"), fullEndpointName("prefill-b")

			promptA := seq(0, 200)
			promptB := append(seq(1000, 128), promptA[128:]...)
			for _, r := range []struct {
				id      string
				prompt  []uint32
				prefill fwksched.Endpoint
			}{{"req-a", promptA, prefillA}, {"req-b", promptB, prefillB}} {
				req := newStampedRequest(r.id, r.prompt)
				req.Body.Payload = fwkrequest.PayloadMap{sessionIDField: "shared"}
				require.NoError(t, producer.PreRequest(ctx, req, pdResult(r.prefill, decode)))
			}

			source := kvevents.EventSource{Endpoint: decodeSource}
			require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("shared", promptB[tc.from:tc.to])))
			require.Equal(t, tc.wantA, producer.requestTracker.get(prefillAID))
			require.Equal(t, tc.wantB, producer.requestTracker.get(prefillBID))
			require.Equal(t, float64(1), pendingWatch(name), "one store event completes one request")

			require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("shared", promptA[128:192])))
			require.Zero(t, producer.requestTracker.get(prefillAID))
			require.Zero(t, producer.requestTracker.get(prefillBID))
			require.Zero(t, pendingWatch(name))
		})
	}
}

// A shorter prompt registered first under a shared client session must not
// take a store event that carries a block before its first token: the event
// stores the longer prompt that ends in the same block.
func TestKVEventPrefillCompletion_SharedClientSessionLongerEventSkipsShorterPrompt(t *testing.T) {
	const name = "kv-shared-longer-event"
	producer := newKVEventsProducer(t, name)
	ctx := t.Context()
	prefillA := newEventEndpoint("prefill-a", bylabel.RolePrefill, prefillAddress)
	prefillB := newEventEndpoint("prefill-b", bylabel.RolePrefill, "10.0.0.3")
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
	prefillAID, prefillBID := fullEndpointName("prefill-a"), fullEndpointName("prefill-b")

	promptA := seq(0, blockSize+36)                     // one full block T
	promptB := append(seq(1000, blockSize), promptA...) // full blocks P, T
	for _, r := range []struct {
		id      string
		prompt  []uint32
		prefill fwksched.Endpoint
	}{{"req-a", promptA, prefillA}, {"req-b", promptB, prefillB}} {
		req := newStampedRequest(r.id, r.prompt)
		req.Body.Payload = fwkrequest.PayloadMap{sessionIDField: "shared"}
		require.NoError(t, producer.PreRequest(ctx, req, pdResult(r.prefill, decode)))
	}

	source := kvevents.EventSource{Endpoint: decodeSource}
	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("shared", promptB[:2*blockSize])))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillAID), "an event reaching back past req-a's prompt is not req-a's")
	require.Zero(t, producer.requestTracker.get(prefillBID))
	require.Equal(t, float64(1), pendingWatch(name))

	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("shared", promptA[:blockSize])))
	require.Zero(t, producer.requestTracker.get(prefillAID))
	require.Zero(t, pendingWatch(name))
}

func TestKVEventPrefillCompletion_SharedClientSessionMultimodalPositions(t *testing.T) {
	t.Parallel()
	const (
		name               = "kv-shared-mm"
		placeholder uint32 = 151655
	)
	producer := newKVEventsProducer(t, name)
	ctx := t.Context()
	prefillA := newEventEndpoint("prefill-a", bylabel.RolePrefill, prefillAddress)
	prefillB := newEventEndpoint("prefill-b", bylabel.RolePrefill, "10.0.0.3")
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
	prefillAID, prefillBID := fullEndpointName("prefill-a"), fullEndpointName("prefill-b")

	// Both prompts end in the same text block T after one image block, with
	// different leading text; the engine reports the image positions as
	// kvblock.CanonicalMMToken.
	tail := seq(500, blockSize)
	image := slices.Repeat([]uint32{placeholder}, blockSize)
	promptA := slices.Concat(seq(0, blockSize), image, tail)
	promptB := slices.Concat(seq(1000, blockSize), image, tail)
	for _, r := range []struct {
		id      string
		prompt  []uint32
		prefill fwksched.Endpoint
	}{{"req-a", promptA, prefillA}, {"req-b", promptB, prefillB}} {
		req := newStampedRequest(r.id, r.prompt)
		req.Body.Payload = fwkrequest.PayloadMap{sessionIDField: "shared"}
		req.Body.TokenizedRequest.Prompts[0].MultiModalFeatures = []reqcommon.MultiModalFeature{{Offset: blockSize, Length: blockSize}}
		require.NoError(t, producer.PreRequest(ctx, req, pdResult(r.prefill, decode)))
	}

	event := slices.Clone(promptB)
	for i := blockSize; i < 2*blockSize; i++ {
		event[i] = kvblock.CanonicalMMToken
	}
	source := kvevents.EventSource{Endpoint: decodeSource}
	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("shared", event)))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillAID), "req-a's leading text differs from the event's")
	require.Zero(t, producer.requestTracker.get(prefillBID), "masked image positions match req-b's placeholders")
	require.Equal(t, float64(1), pendingWatch(name))
}

// An intermediate image block stored during chunked prefill is all
// kvblock.CanonicalMMToken. Under a shared client session it must not complete
// a watched request, whether that request's prompt is pure text or ends in a
// text block that has not been stored yet.
func TestKVEventPrefillCompletion_SharedClientSessionAllMultimodalBlockMatchesNothing(t *testing.T) {
	t.Parallel()
	const (
		name               = "kv-shared-all-mm"
		placeholder uint32 = 151655
	)
	producer := newKVEventsProducer(t, name)
	ctx := t.Context()
	prefillText := newEventEndpoint("prefill-text", bylabel.RolePrefill, prefillAddress)
	prefillMM := newEventEndpoint("prefill-mm", bylabel.RolePrefill, "10.0.0.3")
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
	prefillTextID, prefillMMID := fullEndpointName("prefill-text"), fullEndpointName("prefill-mm")

	promptText := seq(0, 200)
	promptMM := slices.Concat(seq(1000, blockSize), slices.Repeat([]uint32{placeholder}, blockSize), seq(500, blockSize), seq(600, 8))
	for _, r := range []struct {
		id      string
		prompt  []uint32
		prefill fwksched.Endpoint
	}{{"req-text", promptText, prefillText}, {"req-mm", promptMM, prefillMM}} {
		req := newStampedRequest(r.id, r.prompt)
		req.Body.Payload = fwkrequest.PayloadMap{sessionIDField: "shared"}
		require.NoError(t, producer.PreRequest(ctx, req, pdResult(r.prefill, decode)))
	}
	require.Equal(t, float64(2), pendingWatch(name))

	source := kvevents.EventSource{Endpoint: decodeSource}
	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("shared", slices.Repeat([]uint32{kvblock.CanonicalMMToken}, blockSize))))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillTextID), "an all-image block is not req-text's last block")
	require.Equal(t, int64(1), producer.requestTracker.get(prefillMMID), "an all-image block is not req-mm's last block")
	require.Equal(t, float64(2), pendingWatch(name))

	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("shared", promptText[128:192])))
	require.Zero(t, producer.requestTracker.get(prefillTextID))
	mmTail := slices.Clone(promptMM[128:192])
	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("shared", mmTail)))
	require.Zero(t, producer.requestTracker.get(prefillMMID), "req-mm's own trailing text block completes it")
	require.Zero(t, pendingWatch(name))
}

// A run that starts with text and ends in an all-image block must not complete
// another request under a shared client session.
func TestKVEventPrefillCompletion_SharedClientSessionTextThenMultimodalBlock(t *testing.T) {
	t.Parallel()
	const (
		name               = "kv-shared-text-then-mm"
		placeholder uint32 = 151655
	)
	producer := newKVEventsProducer(t, name)
	ctx := t.Context()
	prefillText := newEventEndpoint("prefill-text", bylabel.RolePrefill, prefillAddress)
	prefillMM := newEventEndpoint("prefill-mm", bylabel.RolePrefill, "10.0.0.3")
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
	prefillTextID, prefillMMID := fullEndpointName("prefill-text"), fullEndpointName("prefill-mm")

	a := seq(100, blockSize)
	b := seq(300, blockSize)
	promptText := slices.Concat(a, b)
	promptMM := slices.Concat(a, slices.Repeat([]uint32{placeholder}, blockSize), seq(500, blockSize))
	for _, r := range []struct {
		id      string
		prompt  []uint32
		prefill fwksched.Endpoint
	}{{"req-text", promptText, prefillText}, {"req-mm", promptMM, prefillMM}} {
		req := newStampedRequest(r.id, r.prompt)
		req.Body.Payload = fwkrequest.PayloadMap{sessionIDField: "shared"}
		require.NoError(t, producer.PreRequest(ctx, req, pdResult(r.prefill, decode)))
	}
	source := kvevents.EventSource{Endpoint: decodeSource}

	imageRun := slices.Concat(a, slices.Repeat([]uint32{kvblock.CanonicalMMToken}, blockSize))
	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("shared", imageRun)))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillTextID), "an earlier matching text block does not identify the final block")
	require.Equal(t, int64(1), producer.requestTracker.get(prefillMMID))
	require.Equal(t, float64(2), pendingWatch(name))
	require.Zero(t, completions(name, signalKVEvent))

	// A partly masked final block must not complete a text request either.
	final := slices.Clone(promptText)
	for i := blockSize; i < 2*blockSize-1; i++ {
		final[i] = kvblock.CanonicalMMToken
	}
	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("shared", final)))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillTextID))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillMMID))
	require.Zero(t, completions(name, signalKVEvent))

	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("shared", promptText)))
	require.Zero(t, producer.requestTracker.get(prefillTextID))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillMMID))

	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("shared", promptMM)))
	require.Zero(t, producer.requestTracker.get(prefillMMID))
	require.Zero(t, pendingWatch(name))
}

func TestKVEventPrefillCompletion_SharedClientSessionPartlyMaskedFinalBlock(t *testing.T) {
	t.Parallel()
	const placeholder uint32 = 151655
	a := seq(100, blockSize)
	b := seq(300, blockSize)
	text := slices.Concat(a, b)
	image := slices.Concat(a, slices.Repeat([]uint32{placeholder}, blockSize-1), b[blockSize-1:])
	image = append(image, 900)
	event := slices.Clone(a)
	event = append(event, slices.Repeat([]uint32{kvblock.CanonicalMMToken}, blockSize-1)...)
	event = append(event, b[blockSize-1])

	earlier := slices.Clone(text)
	earlier[0] = kvblock.CanonicalMMToken

	for _, tc := range []struct {
		name       string
		maskedWith []reqcommon.MultiModalFeature
		event      []uint32
		firstDone  bool
		secondDone bool
	}{
		{name: "missing media spans", event: event, secondDone: true},
		{name: "partly matching media spans", maskedWith: []reqcommon.MultiModalFeature{{Offset: blockSize, Length: blockSize - 2}}, event: event, secondDone: true},
		{name: "matching media spans", maskedWith: []reqcommon.MultiModalFeature{{Offset: blockSize, Length: blockSize - 1}}, event: event, firstDone: true},
		{name: "earlier masked text", event: earlier},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			name := "kv-shared-partly-masked-" + tc.name
			producer := newKVEventsProducer(t, name)
			ctx := t.Context()
			prefillA := newEventEndpoint("prefill-a", bylabel.RolePrefill, prefillAddress)
			prefillB := newEventEndpoint("prefill-b", bylabel.RolePrefill, "10.0.0.3")
			decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)

			first := newStampedRequest("first", text)
			first.Body.Payload = fwkrequest.PayloadMap{sessionIDField: "shared"}
			first.Body.TokenizedRequest.Prompts[0].MultiModalFeatures = tc.maskedWith
			result := pdResult(prefillA, decode)
			require.NoError(t, producer.PreRequest(ctx, first, result))

			second := newStampedRequest("second", image)
			second.Body.Payload = fwkrequest.PayloadMap{sessionIDField: "shared"}
			second.Body.TokenizedRequest.Prompts[0].MultiModalFeatures = []reqcommon.MultiModalFeature{{Offset: blockSize, Length: blockSize - 1}}
			require.NoError(t, producer.PreRequest(ctx, second, pdResult(prefillB, decode)))

			source := kvevents.EventSource{Endpoint: decodeSource}
			require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("shared", tc.event)))
			check := func(id string, done bool) {
				t.Helper()
				want := int64(1)
				if done {
					want = 0
				}
				require.Equal(t, want, producer.requestTracker.get(id), id)
			}
			check(fullEndpointName("prefill-a"), tc.firstDone)
			check(fullEndpointName("prefill-b"), tc.secondDone)

			if !tc.firstDone {
				first.SchedulingResult = result
				producer.ResponseBody(ctx, first, &fwkrh.Response{StartOfStream: true}, nil)
				check(fullEndpointName("prefill-a"), true)
				require.Equal(t, float64(1), completions(name, signalFirstByte))
			}
		})
	}
}

// Unlabeled SGLang media sentinels that fit in uint32 stay literal in the
// event. A private stamp still completes when the final block matches.
func TestKVEventPrefillCompletion_PrivateStampLiteralMediaBeforeFinalBlock(t *testing.T) {
	t.Parallel()
	const (
		pageSize           = 4
		placeholder uint32 = 151655
		sentinel    uint32 = 1_000_123
	)
	for _, tc := range []struct {
		name   string
		bigram bool
	}{{name: "without_lookahead"}, {name: "with_lookahead", bigram: true}} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			name := "kv-private-literal-media-" + tc.name
			producer := newKVEventsProducer(t, name)
			ctx := t.Context()
			prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
			decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
			prefillID := fullEndpointName("prefill-0")

			prompt := slices.Concat(slices.Repeat([]uint32{placeholder}, pageSize), seq(500, pageSize))
			if tc.bigram {
				prompt = append(prompt, 900)
			}
			req := newStampedRequest(name, prompt)
			require.NoError(t, producer.PreRequest(ctx, req, pdResult(prefill, decode)))
			require.Equal(t, int64(1), producer.requestTracker.get(prefillID))

			event := slices.Clone(prompt[:2*pageSize])
			for i := range pageSize {
				event[i] = sentinel
			}
			batch := kvevents.EventBatch{Events: []kvevents.GenericEvent{&kvevents.BlockStoredEvent{
				SessionID: &name, BlockSize: pageSize, Tokens: event,
			}}}
			if tc.bigram {
				batch = bigramStoreBatch(name, event, pageSize, prompt[2*pageSize])
			}
			require.NoError(t, producer.ProcessEvents(ctx, kvevents.EventSource{Endpoint: decodeSource}, batch))
			require.Zero(t, producer.requestTracker.get(prefillID))
			require.Zero(t, pendingWatch(name))
			require.Equal(t, float64(1), completions(name, signalKVEvent))
		})
	}
}

func TestKVEventPrefillCompletion_SharedClientSessionCanonicalLookahead(t *testing.T) {
	t.Parallel()
	const (
		name               = "kv-shared-canonical-lookahead"
		pageSize           = 4
		placeholder uint32 = 151655
	)
	producer := newKVEventsProducer(t, name)
	ctx := t.Context()
	prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
	prefillID := fullEndpointName("prefill-0")
	source := kvevents.EventSource{Endpoint: decodeSource}

	prompt := append(seq(500, pageSize), placeholder)
	req := newStampedRequest("req-lookahead", prompt)
	req.Body.Payload = fwkrequest.PayloadMap{sessionIDField: "shared"}
	require.NoError(t, producer.PreRequest(ctx, req, pdResult(prefill, decode)))

	require.NoError(t, producer.ProcessEvents(ctx, source, bigramStoreBatch("shared", prompt[:pageSize], pageSize, 999)))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillID), "a different literal lookahead does not complete the request")

	pending := producer.watch.lookup(decodeSource, "shared")
	require.Len(t, pending, 1)
	lookahead := kvblock.CanonicalMMToken
	require.NoError(t, producer.ProcessEvents(ctx, source, bigramStoreBatch("shared", prompt[:pageSize], pageSize, lookahead)))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillID), "a masked lookahead does not match without a media span")

	pending[0].media = []reqcommon.MultiModalFeature{{Offset: pageSize, Length: 1}}
	require.NoError(t, producer.ProcessEvents(ctx, source, bigramStoreBatch("shared", prompt[:pageSize], pageSize, lookahead)))
	require.Zero(t, producer.requestTracker.get(prefillID))
	require.Zero(t, pendingWatch(name))
	require.Equal(t, float64(1), completions(name, signalKVEvent))
}

func TestKVEventPrefillCompletion_GeneratedBlockCompletesHeldPrompt(t *testing.T) {
	t.Parallel()
	producer := newKVEventsProducer(t, "kv-generated-block")
	ctx := context.Background()
	prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
	prefillID := fullEndpointName("prefill-0")

	prompt := seq(0, 200)
	req := newStampedRequest("req-g", prompt)
	require.NoError(t, producer.PreRequest(ctx, req, pdResult(prefill, decode)))
	source := kvevents.EventSource{Endpoint: decodeSource}
	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("req-g", prompt[64:128])))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillID), "a prompt block other than the last leaves the request pending")

	generated := append(slices.Clone(prompt[192:]), seq(9000, 56)...)
	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("req-g", generated)))
	require.Equal(t, int64(0), producer.requestTracker.get(prefillID), "the block after the prompt completes a prompt the engine already held")
	require.Equal(t, float64(1), completions("kv-generated-block", signalKVEvent))
	require.Equal(t, float64(0), pendingWatch("kv-generated-block"))
}

func TestKVEventPrefillCompletion_ResetFallsBackToFirstByte(t *testing.T) {
	t.Parallel()
	const name = "kv-reset"
	producer := newKVEventsProducer(t, name)
	ctx := context.Background()
	prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
	prefillID, decodeID := fullEndpointName("prefill-0"), fullEndpointName("decode-0")

	prompt := seq(0, 200)
	req := newStampedRequest("req-4", prompt)
	res := pdResult(prefill, decode)
	require.NoError(t, producer.PreRequest(ctx, req, res))

	source := kvevents.EventSource{Endpoint: decodeSource}
	require.NoError(t, producer.Reset(ctx, source))
	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("req-4", prompt[:192])))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillID), "a reset endpoint's events no longer release")
	require.Equal(t, int64(200), producer.tokenTracker.get(prefillID))

	req.SchedulingResult = res
	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
	require.Equal(t, int64(0), producer.requestTracker.get(prefillID))
	require.Equal(t, int64(0), producer.tokenTracker.get(decodeID))
	require.Equal(t, float64(1), completions(name, signalFirstByte))
	require.Equal(t, float64(0), completions(name, signalKVEvent))
}

func TestKVEventPrefillCompletion_EndOfStreamDropsWatch(t *testing.T) {
	t.Parallel()
	const name = "kv-eos"
	producer := newKVEventsProducer(t, name)
	ctx := context.Background()
	prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)

	req := newStampedRequest("req-5", seq(0, 200))
	res := pdResult(prefill, decode)
	require.NoError(t, producer.PreRequest(ctx, req, res))
	require.NotNil(t, producer.watch.lookup(decodeSource, "req-5"))
	require.Nil(t, producer.watch.lookup(prefillSource, "req-5"), "only the decode engine's events are watched")
	require.Equal(t, float64(1), pendingWatch(name))

	// A request that ends without either signal (an aborted or failed response)
	// leaves no watch behind: the entries' eviction drops it.
	req.SchedulingResult = res
	producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
	require.Nil(t, producer.watch.lookup(decodeSource, "req-5"))
	require.Empty(t, producer.watch.byRequest)
	require.Empty(t, producer.watch.byEndpoint)
	require.Equal(t, float64(0), pendingWatch(name))
	require.Equal(t, float64(0), completions(name, signalKVEvent))
	require.Equal(t, float64(0), completions(name, signalFirstByte))
}

func TestKVEventPrefillCompletion_RenamedPrefillProfileIsNotWatched(t *testing.T) {
	t.Parallel()
	const name = "kv-renamed-prefill"
	producer := newKVEventsProducer(t, name)
	ctx := context.Background()
	prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)

	req := newStampedRequest("req-10", seq(0, 200))
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		PrefillProfileName: "prefill-h200",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"prefill-h200": {TargetEndpoints: []fwksched.Endpoint{prefill}},
			"decode":       {TargetEndpoints: []fwksched.Endpoint{decode}},
		},
	}
	require.NoError(t, producer.PreRequest(ctx, req, res))
	require.NotNil(t, producer.watch.lookup(decodeSource, "req-10"))
	require.Nil(t, producer.watch.lookup(prefillSource, "req-10"),
		"the prefill profile the result names is not watched whatever it is called")
}

func TestKVEventPrefillCompletion_MultiPrompt(t *testing.T) {
	t.Parallel()
	producer := newKVEventsProducer(t, "kv-multi")
	ctx := context.Background()
	prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
	prefillID := fullEndpointName("prefill-0")

	first, second, short := seq(0, 200), seq(1000, 100), seq(5000, 30)
	req := newStampedRequest("req-6", first, second, short)
	req.SchedulingResult = pdResult(prefill, decode)
	require.NoError(t, producer.PreRequest(ctx, req, req.SchedulingResult))

	source := kvevents.EventSource{Endpoint: decodeSource}
	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("req-6", first[:192])))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillID), "second prompt not stored yet")
	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("req-6", second[:64])))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillID), "store events lack prompt indices")
	require.Empty(t, producer.watch.byRequest)
	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true, EndOfStream: true}, nil)
	require.Zero(t, producer.requestTracker.get(prefillID))
}

func TestKVEventPrefillCompletion_ShortPromptCompletesAtFirstByte(t *testing.T) {
	t.Parallel()
	const name = "kv-short"
	producer := newKVEventsProducer(t, name)
	ctx := context.Background()
	prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
	prefillID := fullEndpointName("prefill-0")

	// 13 prompt tokens: the first block the engine stores is mostly generated tokens.
	prompt := seq(0, 13)
	req := newStampedRequest("req-8", prompt)
	res := pdResult(prefill, decode)
	require.NoError(t, producer.PreRequest(ctx, req, res))
	generated := append(append([]uint32{}, prompt...), seq(9000, 51)...)
	require.NoError(t, producer.ProcessEvents(ctx, kvevents.EventSource{Endpoint: decodeSource}, storeBatch("req-8", generated)))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillID), "a generated block completes nothing")
	require.Equal(t, float64(0), completions(name, signalKVEvent))

	req.SchedulingResult = res
	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
	require.Equal(t, int64(0), producer.requestTracker.get(prefillID))
	require.Equal(t, float64(1), completions(name, signalFirstByte))
}

func TestKVEventPrefillCompletion_SingleEngineCompletesOnItsOwnEvents(t *testing.T) {
	t.Parallel()
	const name = "kv-single"
	producer := newKVEventsProducer(t, name)
	ctx := context.Background()
	engine := newEventEndpoint("engine-0", bylabel.RolePrefillDecode, prefillAddress)
	engineID := fullEndpointName("engine-0")

	prompt := seq(0, 200)
	req := newStampedRequest("req-9", prompt)
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{engine}}},
	}
	require.NoError(t, producer.PreRequest(ctx, req, res))
	require.Equal(t, int64(200), producer.tokenTracker.get(engineID))

	// With no transfer, the computing engine's own store of the last block ends
	// the prompt's footprint: its tokens are freed, the request stays until the end.
	require.NoError(t, producer.ProcessEvents(ctx, kvevents.EventSource{Endpoint: prefillSource}, storeBatch("req-9", prompt[:192])))
	require.Equal(t, int64(0), producer.tokenTracker.get(engineID))
	require.Equal(t, int64(1), producer.requestTracker.get(engineID))
	require.Equal(t, float64(1), completions(name, signalKVEvent))
}

func TestKVEventPrefillCompletion_RequiresExactTokens(t *testing.T) {
	t.Parallel()
	dep := newKVEventsProducer(t, "kv-backend").Consumes().Required[tokenproducer.TokenizedPromptDataKey]
	consumed, ok := dep.(fwkplugin.ConsumedData)
	require.True(t, ok, "the tokenized request dependency carries a producer matcher")
	require.NoError(t, consumed.Matches(map[string]string{
		tokenproducer.AttrBackend:     tokenproducer.BackendVLLM,
		tokenproducer.AttrExactTokens: tokenproducer.ExactTokensTrue,
	}))
	require.NoError(t, consumed.Matches(map[string]string{
		tokenproducer.AttrBackend:     tokenproducer.BackendPassthrough,
		tokenproducer.AttrExactTokens: tokenproducer.ExactTokensTrue,
	}))
	require.NoError(t, consumed.Matches(map[string]string{
		tokenproducer.AttrBackend:     "sglang",
		tokenproducer.AttrExactTokens: tokenproducer.ExactTokensTrue,
	}))
	require.Error(t, consumed.Matches(map[string]string{
		tokenproducer.AttrBackend:     tokenproducer.BackendEstimate,
		tokenproducer.AttrExactTokens: tokenproducer.ExactTokensFalse,
	}))
	require.Error(t, consumed.Matches(map[string]string{
		tokenproducer.AttrBackend: tokenproducer.BackendVLLM,
	}))
}

func TestKVEventPrefillCompletion_OffByDefault(t *testing.T) {
	t.Parallel()
	producer := newTestProducer(t)
	producer.addEstimatedOutputTokens = false
	ctx := context.Background()
	prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
	prefillID := fullEndpointName("prefill-0")

	prompt := seq(0, 200)
	req := newStampedRequest("req-7", prompt)
	res := pdResult(prefill, decode)
	require.NoError(t, producer.PreRequest(ctx, req, res))
	require.Empty(t, req.Headers, "no stamp without the option")
	require.NoError(t, producer.ProcessEvents(ctx, kvevents.EventSource{Endpoint: decodeSource}, storeBatch("req-7", prompt[:192])))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillID))
	require.Equal(t, int64(200), producer.tokenTracker.get(prefillID))

	req.SchedulingResult = res
	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
	require.Equal(t, int64(0), producer.requestTracker.get(prefillID))
}

func TestKVEventPrefillCompletion_RankEndpointCompletesOnlyOnOwnRank(t *testing.T) {
	t.Parallel()
	const name = "kv-rank-complete"
	producer := newKVEventsProducer(t, name)
	ctx := context.Background()
	prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
	decode := newEventEndpoint("decode-0-rank-1", bylabel.RoleDecode, decodeAddress)
	decode.GetMetadata().RankByHeader = true
	decode.GetMetadata().RankIndex = 1
	prefillID := fullEndpointName("prefill-0")

	prompt := seq(0, 200)
	req := newStampedRequest("req-rank-1", prompt)
	res := pdResult(prefill, decode)
	require.NoError(t, producer.PreRequest(ctx, req, res))

	// Plain host:port and sibling rank events must not release rank 1's prefill.
	require.NoError(t, producer.ProcessEvents(ctx, kvevents.EventSource{Endpoint: decodeSource}, storeBatch("req-rank-1", prompt[:192])))
	require.NoError(t, producer.ProcessEvents(ctx, kvevents.EventSource{Endpoint: decodeSource + "/rank-0"}, storeBatch("req-rank-1", prompt[:192])))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillID))
	require.Equal(t, int64(200), producer.tokenTracker.get(prefillID))
	require.Equal(t, float64(0), completions(name, signalKVEvent))

	require.NoError(t, producer.ProcessEvents(ctx, kvevents.EventSource{Endpoint: decodeSource + "/rank-1"}, storeBatch("req-rank-1", prompt[:192])))
	require.Equal(t, int64(0), producer.requestTracker.get(prefillID))
	require.Equal(t, int64(0), producer.tokenTracker.get(prefillID))
	require.Equal(t, float64(1), completions(name, signalKVEvent))
}

func TestKVEventPrefillCompletion_RankEndpointResetDropsOnlyOwnRank(t *testing.T) {
	t.Parallel()
	const name = "kv-rank-reset"
	producer := newKVEventsProducer(t, name)
	ctx := context.Background()
	prefill0 := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
	prefill1 := newEventEndpoint("prefill-1", bylabel.RolePrefill, "10.0.0.3")
	decode0 := newEventEndpoint("decode-0-rank-0", bylabel.RoleDecode, decodeAddress)
	decode0.GetMetadata().RankByHeader = true
	decode0.GetMetadata().RankIndex = 0
	decode1 := newEventEndpoint("decode-0-rank-1", bylabel.RoleDecode, decodeAddress)
	decode1.GetMetadata().RankByHeader = true
	decode1.GetMetadata().RankIndex = 1

	prompt := seq(0, 200)
	req0 := newStampedRequest("req-reset-0", prompt)
	res0 := pdResult(prefill0, decode0)
	require.NoError(t, producer.PreRequest(ctx, req0, res0))
	req1 := newStampedRequest("req-reset-1", prompt)
	res1 := pdResult(prefill1, decode1)
	require.NoError(t, producer.PreRequest(ctx, req1, res1))

	require.NoError(t, producer.Reset(ctx, kvevents.EventSource{Endpoint: decodeSource + "/rank-1"}))

	// Rank 1 lost its watch and falls back to first-byte completion.
	require.NoError(t, producer.ProcessEvents(ctx, kvevents.EventSource{Endpoint: decodeSource + "/rank-1"}, storeBatch("req-reset-1", prompt[:192])))
	require.Equal(t, int64(1), producer.requestTracker.get(fullEndpointName("prefill-1")))
	req1.SchedulingResult = res1
	producer.ResponseBody(ctx, req1, &fwkrh.Response{StartOfStream: true}, nil)
	require.Equal(t, int64(0), producer.requestTracker.get(fullEndpointName("prefill-1")))
	require.Equal(t, float64(1), completions(name, signalFirstByte))

	// Rank 0's watch is unaffected and completes via KV event.
	require.NoError(t, producer.ProcessEvents(ctx, kvevents.EventSource{Endpoint: decodeSource + "/rank-0"}, storeBatch("req-reset-0", prompt[:192])))
	require.Equal(t, int64(0), producer.requestTracker.get(fullEndpointName("prefill-0")))
	require.Equal(t, float64(1), completions(name, signalKVEvent))
}

func TestKVEventPrefillCompletion_SGLangUnlabeledMultimodal(t *testing.T) {
	t.Parallel()
	const (
		name               = "kv-sglang-unlabeled-mm"
		placeholder uint32 = 151655
		sentinel62  uint64 = 1_000_000 + (0x1234_5678_9abc << 12)
	)
	producer := newKVEventsProducer(t, name)
	ctx := t.Context()
	prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
	prefillID := fullEndpointName("prefill-0")

	// Prompt: 64 leading text tokens, 64 image tokens, 64 trailing text tokens.
	prompt := seq(100, 192)
	evTokens := make([]any, len(prompt))
	for i, tok := range prompt {
		evTokens[i] = uint64(tok)
	}
	for i := 64; i < 128; i++ {
		prompt[i] = placeholder
		evTokens[i] = sentinel62 + uint64(i%4) //nolint:gosec // small fixed bound
	}

	req := newStampedRequest("req-mm-unlabeled", prompt)
	res := pdResult(prefill, decode)
	require.NoError(t, producer.PreRequest(ctx, req, res))

	payload, err := msgpack.Marshal([]any{1.0, []any{map[string]any{
		"type":         "BlockStored",
		"block_hashes": []uint64{10, 11, 12},
		"token_ids":    evTokens,
		"block_size":   blockSize,
		"medium":       "GPU",
		"cache_salt":   "sglang-mm-v1:aaaa",
		"session_id":   "req-mm-unlabeled",
	}}, nil})
	require.NoError(t, err)
	pod, model, batch, err := engineadapter.NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{
		Topic: "kv@" + decodeSource + "@qwen-vl", Payload: payload,
	})
	require.NoError(t, err)
	require.NoError(t, producer.ProcessEvents(ctx, kvevents.EventSource{Endpoint: pod, ModelName: model}, batch))

	// Trailing text block survives adapter decode and releases prefill load.
	require.Equal(t, int64(0), producer.requestTracker.get(prefillID))
	require.Equal(t, int64(0), producer.tokenTracker.get(prefillID))
	require.Equal(t, float64(1), completions(name, signalKVEvent))
}

func bigramStoreBatch(stamp string, tokens []uint32, pageSize int, lookahead uint32) kvevents.EventBatch {
	return kvevents.EventBatch{Events: []kvevents.GenericEvent{&kvevents.BlockStoredEvent{
		SessionID:      &stamp,
		BlockSize:      pageSize,
		Tokens:         tokens,
		LookaheadToken: &lookahead,
		BlockHashes:    make([]uint64, len(tokens)/pageSize),
	}}}
}

func TestKVEventPrefillCompletion_SGLangBigramDecodeStore(t *testing.T) {
	t.Parallel()
	t.Run("page_size_1_releases_on_final_prompt_bigram", func(t *testing.T) {
		t.Parallel()
		const name = "kv-bigram-page1"
		producer := newKVEventsProducer(t, name)
		ctx := context.Background()
		prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
		decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
		prefillID := fullEndpointName("prefill-0")

		// A 6-token prompt spans 5 bigrams: (t0,t1)..(t4,t5).
		prompt := seq(10, 6)
		req := newStampedRequest("req-bg-1", prompt)
		require.NoError(t, producer.PreRequest(ctx, req, pdResult(prefill, decode)))
		source := kvevents.EventSource{Endpoint: decodeSource}

		for i := range len(prompt) - 2 {
			require.NoError(t, producer.ProcessEvents(ctx, source,
				bigramStoreBatch("req-bg-1", prompt[i:i+1], 1, prompt[i+1])))
			require.Equal(t, int64(1), producer.requestTracker.get(prefillID))
		}
		require.NoError(t, producer.ProcessEvents(ctx, source,
			bigramStoreBatch("req-bg-1", prompt[4:5], 1, prompt[5])))
		require.Equal(t, int64(0), producer.requestTracker.get(prefillID))
		require.Equal(t, float64(1), completions(name, signalKVEvent))
	})

	t.Run("exact_page_multiple_releases_on_last_full_bigram_page", func(t *testing.T) {
		t.Parallel()
		const (
			name     = "kv-bigram-exact"
			pageSize = 16
		)
		producer := newKVEventsProducer(t, name)
		ctx := context.Background()
		prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
		decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
		prefillID := fullEndpointName("prefill-0")

		// 64 tokens span 63 bigrams: 3 full 16-bigram pages ending at (prompt[32:48], prompt[48]).
		prompt := seq(0, 64)
		req := newStampedRequest("req-bg-exact", prompt)
		require.NoError(t, producer.PreRequest(ctx, req, pdResult(prefill, decode)))
		source := kvevents.EventSource{Endpoint: decodeSource}

		require.NoError(t, producer.ProcessEvents(ctx, source,
			bigramStoreBatch("req-bg-exact", prompt[0:16], pageSize, prompt[16])))
		require.NoError(t, producer.ProcessEvents(ctx, source,
			bigramStoreBatch("req-bg-exact", prompt[16:32], pageSize, prompt[32])))
		require.Equal(t, int64(1), producer.requestTracker.get(prefillID))

		require.NoError(t, producer.ProcessEvents(ctx, source,
			bigramStoreBatch("req-bg-exact", prompt[32:48], pageSize, prompt[48])))
		require.Equal(t, int64(0), producer.requestTracker.get(prefillID))
		require.Equal(t, float64(1), completions(name, signalKVEvent))
	})

	t.Run("cached_prompt_generated_bigram_page_respects_stamp_ownership", func(t *testing.T) {
		t.Parallel()
		const (
			name     = "kv-bigram-cached"
			pageSize = 16
		)
		producer := newKVEventsProducer(t, name)
		ctx := context.Background()
		prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
		decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
		prefillID := fullEndpointName("prefill-0")
		source := kvevents.EventSource{Endpoint: decodeSource}

		prompt := seq(0, 64)
		const firstGenerated uint32 = 900

		// Under the producer's own stamp, (prompt[48:64], firstGenerated) is outside
		// the prompt and completes prefill.
		own := newStampedRequest("req-bg-own", prompt)
		require.NoError(t, producer.PreRequest(ctx, own, pdResult(prefill, decode)))
		require.NoError(t, producer.ProcessEvents(ctx, source,
			bigramStoreBatch("req-bg-own", prompt[48:64], pageSize, firstGenerated)))
		require.Equal(t, int64(0), producer.requestTracker.get(prefillID))
		require.Equal(t, float64(1), completions(name, signalKVEvent))

		// Under a client session id, a concurrent longer request sharing the session
		// could store (prompt[48:64], otherToken), so only first byte completes it.
		shared := newStampedRequest("req-bg-shared", prompt)
		shared.Body.Payload = fwkrequest.PayloadMap{sessionIDField: "client-sess"}
		res := pdResult(prefill, decode)
		require.NoError(t, producer.PreRequest(ctx, shared, res))
		require.NoError(t, producer.ProcessEvents(ctx, source,
			bigramStoreBatch("client-sess", prompt[48:64], pageSize, firstGenerated)))
		require.Equal(t, int64(1), producer.requestTracker.get(prefillID))

		shared.SchedulingResult = res
		producer.ResponseBody(ctx, shared, &fwkrh.Response{StartOfStream: true}, nil)
		require.Equal(t, int64(0), producer.requestTracker.get(prefillID))
		require.Equal(t, float64(1), completions(name, signalFirstByte))
	})

	t.Run("prompt_with_page_size_tokens_has_no_full_bigram_page", func(t *testing.T) {
		t.Parallel()
		const (
			name     = "kv-bigram-short"
			pageSize = 16
		)
		producer := newKVEventsProducer(t, name)
		ctx := context.Background()
		prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
		decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
		prefillID := fullEndpointName("prefill-0")

		// 16 tokens span 15 bigrams, short of a 16-bigram page.
		prompt := seq(0, pageSize)
		req := newStampedRequest("req-bg-short", prompt)
		res := pdResult(prefill, decode)
		require.NoError(t, producer.PreRequest(ctx, req, res))
		require.NoError(t, producer.ProcessEvents(ctx, kvevents.EventSource{Endpoint: decodeSource},
			bigramStoreBatch("req-bg-short", seq(100, pageSize), pageSize, 200)))
		require.Equal(t, int64(1), producer.requestTracker.get(prefillID))

		req.SchedulingResult = res
		producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
		require.Equal(t, int64(0), producer.requestTracker.get(prefillID))
		require.Equal(t, float64(1), completions(name, signalFirstByte))
	})
}

func TestKVEventPrefillCompletion_PageSizeOneRepeatedTokens(t *testing.T) {
	t.Parallel()
	// Prompt A B A B A: the trailing token A and trailing bigram (B, A) also
	// appear in earlier positions.
	prompt := []uint32{1, 2, 1, 2, 1}

	t.Run("single_engine_bigram_chunk_falls_back_to_first_byte", func(t *testing.T) {
		t.Parallel()
		const name = "kv-page1-single-bigram"
		producer := newKVEventsProducer(t, name)
		ctx := context.Background()
		engine := newEventEndpoint("engine-0", bylabel.RolePrefillDecode, prefillAddress)
		engineID := fullEndpointName("engine-0")

		req := newStampedRequest("req-single-bg", prompt)
		res := &fwksched.SchedulingResult{
			PrimaryProfileName: "default",
			ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{engine}}},
		}
		require.NoError(t, producer.PreRequest(ctx, req, res))
		source := kvevents.EventSource{Endpoint: prefillSource}

		// Chunk 1 stores (1, 2) and (2, 1), matching the prompt's trailing bigram.
		require.NoError(t, producer.ProcessEvents(ctx, source, bigramStoreBatch("req-single-bg", prompt[0:1], 1, prompt[1])))
		require.NoError(t, producer.ProcessEvents(ctx, source, bigramStoreBatch("req-single-bg", prompt[1:2], 1, prompt[2])))
		require.Equal(t, int64(len(prompt)), producer.tokenTracker.get(engineID))
		require.Equal(t, float64(0), completions(name, signalKVEvent))

		req.SchedulingResult = res
		producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
		require.Equal(t, int64(0), producer.tokenTracker.get(engineID))
		require.Equal(t, float64(1), completions(name, signalFirstByte))
	})

	t.Run("single_engine_plain_chunk_falls_back_to_first_byte", func(t *testing.T) {
		t.Parallel()
		const name = "kv-page1-single-plain"
		producer := newKVEventsProducer(t, name)
		ctx := context.Background()
		engine := newEventEndpoint("engine-0", bylabel.RolePrefillDecode, prefillAddress)
		engineID := fullEndpointName("engine-0")

		req := newStampedRequest("req-single-plain", prompt)
		res := &fwksched.SchedulingResult{
			PrimaryProfileName: "default",
			ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{engine}}},
		}
		require.NoError(t, producer.PreRequest(ctx, req, res))
		source := kvevents.EventSource{Endpoint: prefillSource}

		stamp := "req-single-plain"
		batch := kvevents.EventBatch{Events: []kvevents.GenericEvent{&kvevents.BlockStoredEvent{
			SessionID:   &stamp,
			BlockSize:   1,
			Tokens:      prompt[0:1],
			BlockHashes: []uint64{1},
		}}}
		require.NoError(t, producer.ProcessEvents(ctx, source, batch))
		require.Equal(t, int64(len(prompt)), producer.tokenTracker.get(engineID))
		require.Equal(t, float64(0), completions(name, signalKVEvent))

		req.SchedulingResult = res
		producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
		require.Equal(t, int64(0), producer.tokenTracker.get(engineID))
		require.Equal(t, float64(1), completions(name, signalFirstByte))
	})

	t.Run("disaggregated_decode_releases_on_decode_store_batch", func(t *testing.T) {
		t.Parallel()
		const name = "kv-page1-pd-repeated"
		producer := newKVEventsProducer(t, name)
		ctx := context.Background()
		prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
		decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
		prefillID := fullEndpointName("prefill-0")

		req := newStampedRequest("req-pd-rep", prompt)
		require.NoError(t, producer.PreRequest(ctx, req, pdResult(prefill, decode)))

		stamp := "req-pd-rep"
		events := make([]kvevents.GenericEvent, 0, len(prompt)-1)
		for i := range len(prompt) - 1 {
			la := prompt[i+1]
			events = append(events, &kvevents.BlockStoredEvent{
				SessionID:      &stamp,
				BlockSize:      1,
				Tokens:         prompt[i : i+1],
				LookaheadToken: &la,
				BlockHashes:    []uint64{uint64(100 + i)},
			})
		}
		require.NoError(t, producer.ProcessEvents(ctx, kvevents.EventSource{Endpoint: decodeSource}, kvevents.EventBatch{Events: events}))
		require.Equal(t, int64(0), producer.requestTracker.get(prefillID))
		require.Equal(t, float64(1), completions(name, signalKVEvent))
	})
}

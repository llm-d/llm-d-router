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

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	srckvevents "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/kvevents"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	parserutil "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/util"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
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

func TestKVEventPrefillCompletion_VLLMMultiBlockSuffix(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name          string
		promptBlocks  []byte
		suffixStart   int
		completeEvent bool
	}{
		{name: "unique_three_block_suffix", promptBlocks: []byte("ABCA"), suffixStart: 1, completeEvent: true},
		{name: "ambiguous_two_block_suffix", promptBlocks: []byte("ABAB"), suffixStart: 2},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			name := "kv-vllm-suffix-" + tc.name
			producer := newKVEventsProducer(t, name)
			ctx := t.Context()
			prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
			decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
			prefillID := fullEndpointName("prefill-0")
			blocks := map[byte][]uint32{
				'A': seq(0, blockSize),
				'B': seq(100, blockSize),
				'C': seq(200, blockSize),
			}
			var prompt []uint32
			for _, block := range tc.promptBlocks {
				prompt = append(prompt, blocks[block]...)
			}
			req := newStampedRequest("req-vllm-suffix", prompt)
			res := pdResult(prefill, decode)
			require.NoError(t, producer.PreRequest(ctx, req, res))
			require.Equal(t, int64(len(prompt)), producer.GetTokens(prefillID))

			stored := prompt[tc.suffixStart*blockSize:]
			require.NoError(t, producer.ProcessEvents(ctx,
				kvevents.EventSource{Endpoint: decodeSource}, storeBatch(req.RequestID, stored)))
			if tc.completeEvent {
				require.Zero(t, producer.GetTokens(prefillID))
				require.Equal(t, float64(1), completions(name, signalKVEvent))
				return
			}

			require.Equal(t, int64(len(prompt)), producer.GetTokens(prefillID))
			require.Equal(t, float64(0), completions(name, signalKVEvent))
			req.SchedulingResult = res
			producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
			require.Zero(t, producer.GetTokens(prefillID))
			require.Equal(t, float64(1), completions(name, signalFirstByte))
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
	producer, _ := newBoundProducerForEngine(t, name, engineadapter.EngineTypeSGLang, srckvevents.WithStampSessionID(true))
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
	producer, _ := newBoundProducerForEngine(t, name, engineadapter.EngineTypeSGLang)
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
	producer, _ := newBoundProducerForEngine(t, name, engineadapter.EngineTypeSGLang)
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
	producer, _ := newBoundProducerForEngine(t, name, engineadapter.EngineTypeSGLang, srckvevents.WithStampSessionID(true))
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
	producer, _ := newBoundProducerForEngine(t, name, engineadapter.EngineTypeVLLM, srckvevents.WithStampSessionID(false))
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
	producer, _ := newBoundProducerForEngine(t, name, engineadapter.EngineTypeSGLang, srckvevents.WithStampSessionID(true))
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

func TestSessionStampPrecedence(t *testing.T) {
	t.Parallel()
	header := newStampedRequest("req-h", seq(0, 64))
	header.Headers["X-Session-ID"] = "from-header"
	header.Body.Payload = fwkrequest.PayloadMap{extraArgsField: map[string]any{sessionIDField: "from-xargs"}}
	stamp, own, ok := sessionStamp(header, engineadapter.EngineTypeVLLM, true)
	require.True(t, ok)
	require.False(t, own)
	require.Equal(t, "from-header", stamp)
	require.False(t, header.Body.Mutated)

	xargs := newStampedRequest("req-x", seq(0, 64))
	xargs.Body.Payload = fwkrequest.PayloadMap{extraArgsField: map[string]any{sessionIDField: "from-xargs"}}
	stamp, own, ok = sessionStamp(xargs, engineadapter.EngineTypeVLLM, true)
	require.True(t, ok)
	require.False(t, own)
	require.Equal(t, "from-xargs", stamp)
	require.Empty(t, xargs.Headers[sessionIDHeader])
	require.False(t, xargs.Body.Mutated)

	fresh := newStampedRequest("req-f", seq(0, 64))
	fresh.Body.Payload = fwkrequest.PayloadMap{"model": "m"}
	stamp, own, ok = sessionStamp(fresh, engineadapter.EngineTypeVLLM, true)
	require.True(t, ok)
	require.True(t, own, "the producer's own stamp is the request id")
	require.Equal(t, "req-f", stamp)
	require.Equal(t, "req-f", fresh.Headers[sessionIDHeader])
	require.False(t, fresh.Body.Mutated, "vLLM stamps the header without mutating the body")

	disallowed := newStampedRequest("req-no-stamp", seq(0, 64))
	disallowed.Body.Payload = fwkrequest.PayloadMap{"model": "m"}
	stamp, own, ok = sessionStamp(disallowed, engineadapter.EngineTypeVLLM, false)
	require.False(t, ok)
	require.False(t, own)
	require.Empty(t, stamp)
	require.Empty(t, disallowed.Headers[sessionIDHeader])

	clientWhileDisallowed := newStampedRequest("req-client-no-stamp", seq(0, 64))
	clientWhileDisallowed.Headers["X-Session-ID"] = "client-hdr"
	stamp, own, ok = sessionStamp(clientWhileDisallowed, engineadapter.EngineTypeVLLM, false)
	require.True(t, ok)
	require.False(t, own)
	require.Equal(t, "client-hdr", stamp)

	none := newStampedRequest("req-n", seq(0, 64))
	none.Headers = nil
	_, _, ok = sessionStamp(none, engineadapter.EngineTypeVLLM, true)
	require.False(t, ok, "no header map to stamp")
}

func TestSessionStampReadsEnvelopeXargs(t *testing.T) {
	t.Parallel()
	payload, err := parserutil.UnmarshalEnvelope([]byte(`{"model":"m","vllm_xargs":{"session_id":"from-xargs"}}`))
	require.NoError(t, err)
	req := newStampedRequest("req-e", seq(0, 64))
	req.Body.Payload = fwkrequest.PayloadMap(payload)
	stamp, own, ok := sessionStamp(req, engineadapter.EngineTypeVLLM, true)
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
		stamp, own, ok := sessionStamp(req, engineadapter.EngineTypeSGLang, true)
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
		stamp, own, ok := sessionStamp(req, engineadapter.EngineTypeSGLang, false)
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
		stamp, own, ok := sessionStamp(req, engineadapter.EngineTypeSGLang, true)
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
					stamp, own, ok := sessionStamp(req, engineadapter.EngineTypeSGLang, allowStamp)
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
				stamp, own, ok := sessionStamp(req, engineadapter.EngineTypeSGLang, true)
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
				stamp, own, ok := sessionStamp(req, engineadapter.EngineTypeSGLang, true)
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
				stamp, own, ok := sessionStamp(req, engineadapter.EngineTypeSGLang, true)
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
		stamp, own, ok := sessionStamp(req, engineadapter.EngineTypeSGLang, true)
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
		_, _, ok := sessionStamp(grpcReq, engineadapter.EngineTypeSGLang, true)
		require.False(t, ok)
		require.False(t, grpcReq.Body.Mutated)
		require.Empty(t, grpcReq.Headers[sessionIDHeader])

		nilPayload := newStampedRequest("req-nil", seq(0, 64))
		_, _, ok = sessionStamp(nilPayload, engineadapter.EngineTypeSGLang, true)
		require.False(t, ok)
		require.False(t, nilPayload.Body.Mutated)

		emptyID := newStampedRequest("", seq(0, 64))
		emptyID.Body.Payload = fwkrequest.PayloadMap{"model": "m"}
		_, _, ok = sessionStamp(emptyID, engineadapter.EngineTypeSGLang, true)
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
	require.NoError(t, producer.PreRequest(ctx, req, pdResult(prefill, decode)))

	source := kvevents.EventSource{Endpoint: decodeSource}
	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("req-6", first[:192])))
	require.Equal(t, int64(1), producer.requestTracker.get(prefillID), "second prompt not stored yet")
	// The 30-token prompt never fills a block; the second prompt's only full block completes the request.
	require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch("req-6", second[:64])))
	require.Equal(t, int64(0), producer.requestTracker.get(prefillID))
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

func TestKVEventPrefillCompletion_SharedStampBigramSuffix(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name      string
		prompt    []uint32
		stored    []uint32
		lookahead uint32
		complete  bool
	}{
		{name: "unique_multi_token_suffix", prompt: []uint32{1, 2, 1, 3, 1, 2, 1}, stored: []uint32{3, 1, 2}, lookahead: 1, complete: true},
		{name: "ambiguous_multi_token_suffix", prompt: []uint32{1, 2, 1, 2, 1}, stored: []uint32{1, 2}, lookahead: 1},
		{name: "lookahead_disambiguates_single_token_suffix", prompt: []uint32{1, 2, 3, 2, 1}, stored: []uint32{2}, lookahead: 1, complete: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			name := "kv-shared-bigram-suffix-" + tc.name
			producer := newKVEventsProducer(t, name)
			ctx := t.Context()
			prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
			decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
			prefillID := fullEndpointName("prefill-0")
			req := newStampedRequest("req-shared-bigram", tc.prompt)
			stamp := "client-session"
			req.Headers[sessionIDHeader] = stamp
			res := pdResult(prefill, decode)
			require.NoError(t, producer.PreRequest(ctx, req, res))
			require.Equal(t, int64(len(tc.prompt)), producer.GetTokens(prefillID))

			event := bigramStoreBatch(stamp, tc.stored, 1, tc.lookahead)
			require.NoError(t, producer.ProcessEvents(ctx, kvevents.EventSource{Endpoint: decodeSource}, event))
			if tc.complete {
				require.Zero(t, producer.GetTokens(prefillID))
				require.Equal(t, float64(1), completions(name, signalKVEvent))
				return
			}

			require.Equal(t, int64(len(tc.prompt)), producer.GetTokens(prefillID))
			require.Equal(t, float64(0), completions(name, signalKVEvent))
			req.SchedulingResult = res
			producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
			require.Zero(t, producer.GetTokens(prefillID))
			require.Equal(t, float64(1), completions(name, signalFirstByte))
		})
	}
}

func BenchmarkUniqueStoredSuffix(b *testing.B) {
	for _, size := range []int{4096, 16384, 65536} {
		b.Run(fmt.Sprintf("tokens_%d", size), func(b *testing.B) {
			const sizeBlock = 64
			prompt := make([]uint32, size)
			prompt[size-sizeBlock-1] = 1
			tokens := prompt[size/2:]
			b.ReportAllocs()
			b.ResetTimer()
			for b.Loop() {
				if !uniqueStoredSuffix(prompt, tokens, sizeBlock, nil) {
					b.Fatal("stored suffix should be unique")
				}
			}
		})
	}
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

func TestKVEventPrefillCompletion_RepeatedLastBlockFallsBack(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name        string
		promptLen   int
		repeatAt    int
		sharedStamp bool
		generated   bool
		fullPrompt  bool
	}{
		{name: "unique_last_block", promptLen: 256, repeatAt: -1},
		{name: "repeated_first_block", promptLen: 256, repeatAt: 0},
		{name: "repeated_middle_block", promptLen: 256, repeatAt: 64},
		{name: "partial_prompt_block", promptLen: 264, repeatAt: 0},
		{name: "shared_session", promptLen: 256, repeatAt: 0, sharedStamp: true},
		{name: "generated_block", promptLen: 256, repeatAt: 0, generated: true},
		{name: "shared_session_generated_block", promptLen: 256, repeatAt: 0, sharedStamp: true, generated: true},
		{name: "full_prompt_repeated_block", promptLen: 256, repeatAt: 0, fullPrompt: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			name := "kv-block-position-" + tc.name
			producer := newKVEventsProducer(t, name)
			ctx := t.Context()
			prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
			decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
			prefillID := fullEndpointName("prefill-0")
			prompt := seq(0, tc.promptLen)
			end := len(prompt) / blockSize * blockSize
			if tc.repeatAt >= 0 {
				copy(prompt[end-blockSize:end], prompt[tc.repeatAt:tc.repeatAt+blockSize])
			}
			req := newStampedRequest("req-block-position", prompt)
			stamp := req.RequestID
			if tc.sharedStamp {
				stamp = "client-session"
				req.Headers[sessionIDHeader] = stamp
			}
			res := pdResult(prefill, decode)
			req.SchedulingResult = res
			require.NoError(t, producer.PreRequest(ctx, req, res))
			t.Cleanup(func() {
				producer.ResponseBody(context.Background(), req, &fwkrh.Response{EndOfStream: true}, nil)
			})
			require.Equal(t, int64(tc.promptLen), producer.GetTokens(prefillID))

			source := kvevents.EventSource{Endpoint: decodeSource}
			firstEnd := max(tc.repeatAt+blockSize, blockSize)
			require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch(stamp, prompt[:firstEnd])))
			require.Equal(t, int64(tc.promptLen), producer.GetTokens(prefillID),
				"an early occurrence of the final block must retain prefill load")
			require.Equal(t, float64(1), pendingWatch(name))
			require.Equal(t, int64(1), producer.GetRequests(prefillID))

			stored := prompt[end-blockSize : end]
			if tc.fullPrompt {
				stored = prompt[:end]
			}
			require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch(stamp, stored)))
			if tc.repeatAt >= 0 && !tc.fullPrompt {
				require.Equal(t, int64(tc.promptLen), producer.GetTokens(prefillID),
					"identical block contents cannot establish their prompt position")
				require.Equal(t, float64(1), pendingWatch(name))
				if tc.generated {
					require.NoError(t, producer.ProcessEvents(ctx, source, storeBatch(stamp, seq(9000, blockSize))))
					if tc.sharedStamp {
						require.Equal(t, int64(tc.promptLen), producer.GetTokens(prefillID))
					} else {
						require.Zero(t, producer.GetTokens(prefillID))
						require.Equal(t, float64(1), completions(name, signalKVEvent))
					}
				}
			} else {
				require.Zero(t, producer.GetTokens(prefillID))
				require.Zero(t, pendingWatch(name))
				require.Equal(t, float64(1), completions(name, signalKVEvent))
			}
			producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
			require.Zero(t, producer.GetTokens(prefillID))
			require.Zero(t, pendingWatch(name))
		})
	}
}

func sglangStoreBatch(t testing.TB, stamp string, tokens []uint32) kvevents.EventBatch {
	t.Helper()
	hashes := make([]uint64, len(tokens))
	for i := range hashes {
		hashes[i] = uint64(i + 1)
	}
	payload, err := msgpack.Marshal([]any{1.0, []any{map[string]any{
		"type":         "BlockStored",
		"block_hashes": hashes,
		"token_ids":    tokens,
		"block_size":   1,
		"medium":       "GPU",
		"session_id":   stamp,
	}}, nil})
	require.NoError(t, err)
	_, _, batch, err := engineadapter.NewSGLangAdapter().ParseMessage(&kvevents.RawMessage{
		Topic: "kv@" + decodeSource + "@model", Payload: payload,
	})
	require.NoError(t, err)
	return batch
}

func TestKVEventPrefillCompletion_SGLangPartialSuffix(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name        string
		prompt      []uint32
		stored      []uint32
		sharedStamp bool
		complete    bool
	}{
		{name: "prefix_cached_unique_suffix", prompt: []uint32{1, 2, 3, 1}, stored: []uint32{2, 3, 1}, complete: true},
		{name: "multi_block_unique_suffix", prompt: []uint32{1, 2, 3, 1}, stored: []uint32{2, 3, 1}, sharedStamp: true, complete: true},
		{name: "ambiguous_multi_block_suffix", prompt: []uint32{1, 2, 1, 2}, stored: []uint32{1, 2}, sharedStamp: true},
		{name: "longer_shared_session_event", prompt: []uint32{1, 2}, stored: []uint32{9, 1, 2}, sharedStamp: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			name := "kv-sglang-suffix-" + tc.name
			producer, _ := newBoundProducerForEngine(t, name, engineadapter.EngineTypeSGLang, srckvevents.WithStampSessionID(true))
			ctx := t.Context()
			prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
			decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
			prefillID := fullEndpointName("prefill-0")
			req := newStampedRequest("req-sglang-suffix", tc.prompt)
			req.Body.Payload = fwkrequest.PayloadMap{"model": "m"}
			stamp := req.RequestID
			if tc.sharedStamp {
				stamp = "client-session"
				req.Body.Payload.(fwkrequest.PayloadMap)[sessionIDField] = stamp
			}
			res := pdResult(prefill, decode)
			require.NoError(t, producer.PreRequest(ctx, req, res))
			require.Equal(t, int64(len(tc.prompt)), producer.GetTokens(prefillID))

			source := kvevents.EventSource{Endpoint: decodeSource}
			require.NoError(t, producer.ProcessEvents(ctx, source, sglangStoreBatch(t, stamp, tc.stored)))
			if tc.complete {
				require.Zero(t, producer.GetTokens(prefillID))
				require.Equal(t, float64(1), completions(name, signalKVEvent))
				require.Zero(t, pendingWatch(name))
				return
			}

			require.Equal(t, int64(len(tc.prompt)), producer.GetTokens(prefillID))
			require.Equal(t, float64(0), completions(name, signalKVEvent))
			req.SchedulingResult = res
			producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
			require.Zero(t, producer.GetTokens(prefillID))
			require.Equal(t, float64(1), completions(name, signalFirstByte))
		})
	}
}

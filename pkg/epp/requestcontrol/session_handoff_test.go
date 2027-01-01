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
package requestcontrol_test

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"testing/synctest"

	"cloud.google.com/go/aiplatform/apiv1beta1/aiplatformpb"
	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/genproto/googleapis/api/httpbody"
	"google.golang.org/protobuf/proto"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/passthrough"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vertexai"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

// handoffPod is the one pod the handoff tests schedule to.
const handoffPod = "192.168.1.100:8000"

func handoffSchedulingResult() *fwksched.SchedulingResult {
	endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		Address: "192.168.1.100",
		Port:    "8000",
		ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
	}, nil, fwkdl.NewAttributes())
	return &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{endpoint}}},
	}
}

// capturingScheduler records the request it is asked to schedule.
type capturingScheduler struct {
	result  *fwksched.SchedulingResult
	request *fwksched.InferenceRequest
}

func (s *capturingScheduler) Schedule(_ context.Context, request *fwksched.InferenceRequest, _ []fwksched.Endpoint) (*fwksched.SchedulingResult, error) {
	s.request = request
	return s.result, nil
}

// The session hands the model rewrite header to the director, so the tokens the
// director renders are looked up in the prefix cache under the rewritten model.
func TestSessionPassesModelRewriteHeaderToPrefixCacheLookup(t *testing.T) {
	const (
		model = "llama-3-8b"
		path  = "/google.cloud.aiplatform.v1beta1.PredictionService/ChatCompletions"
	)
	tokenProcessor, err := kvblock.NewChunkedTokenDatabase(nil)
	require.NoError(t, err)
	tokens := make([]uint32, tokenProcessor.BlockSize())
	for i := range tokens {
		tokens[i] = 42
	}

	renderer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{"token_ids": tokens})
	}))
	defer renderer.Close()

	indexerConfig, err := kvcache.NewDefaultConfig()
	require.NoError(t, err)
	indexer, err := kvcache.NewKVCacheIndexer(t.Context(), indexerConfig, tokenProcessor)
	require.NoError(t, err)
	cachedKeys, err := tokenProcessor.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, model, nil)
	require.NoError(t, err)
	require.NoError(t, indexer.KVBlockIndex().Add(t.Context(), nil, cachedKeys, []kvblock.PodEntry{
		{PodIdentifier: handoffPod, DeviceTier: kvcache.GPUTier},
	}))

	parameters := json.RawMessage(fmt.Sprintf(
		`{"modelName":%q,"vllm":{"url":%q,"messagesRenderMode":"native","responsesRenderMode":"native"}}`, model, renderer.URL))
	p, err := tokenizer.PluginFactory("vertex-tokenizer", fwkplugin.StrictDecoder(parameters), fwkplugin.NewEppHandle(t.Context(), nil))
	require.NoError(t, err)
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{p})

	body := fmt.Appendf(nil, `{"model":%q,"messages":[{"role":"user","content":"Hello"}]}`, model)
	payload, err := proto.Marshal(&aiplatformpb.ChatCompletionsRequest{HttpBody: &httpbody.HttpBody{Data: body}})
	require.NoError(t, err)
	frame := make([]byte, 5+len(payload))
	binary.BigEndian.PutUint32(frame[1:5], uint32(len(payload)))
	copy(frame[5:], payload)

	for _, tt := range []struct {
		name        string
		headerModel string
		wantTarget  string
		wantBlocks  int
	}{
		{name: "no_rewrite_header", wantTarget: model, wantBlocks: 1},
		{name: "matching_rewrite_header", headerModel: model, wantTarget: model, wantBlocks: 1},
		{name: "different_rewrite_header", headerModel: "resolved-model", wantTarget: "resolved-model"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			scheduler := &capturingScheduler{result: handoffSchedulingResult()}
			cfg := requestcontrol.NewConfig().
				WithAdmissionPlugins(requestcontrol.NewMockAdmissionPlugin("admit", nil)).
				WithDataProducerPlugins(p.(fwkrh.DataProducer))
			director, ctx := requestcontrol.NewSinglePodDirectorWith(t, scheduler, cfg)
			sess := engine.NewSession(ctx, engine.SessionDeps{
				Director:       director,
				ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{vertexai.NewVertexAIParser()}, logr.Discard()),
			})
			defer sess.Close(ctx)

			headers := map[string]string{reqcommon.HeaderContentType: "application/grpc"}
			if tt.headerModel != "" {
				headers[metadata.ModelNameRewriteKey] = tt.headerModel
			}
			_, err := sess.OnRequestHeaders(ctx, engine.RequestHeadersInput{
				Method: http.MethodPost, Path: path, Headers: headers, HasBody: true, IsGRPC: true,
			})
			require.NoError(t, err)
			_, err = sess.OnRequestBody(ctx, frame, nil)
			require.NoError(t, err)

			require.NotNil(t, scheduler.request)
			assert.Equal(t, tt.wantTarget, scheduler.request.TargetModel)
			tokenized := scheduler.request.Body.TokenizedRequest
			require.NotNil(t, tokenized)
			require.Len(t, tokenized.Prompts, 1)
			keys, err := indexer.ComputeBlockKeysFromTokens(ctx, tokenized.Prompts[0].TokenIDs, scheduler.request.TargetModel, nil)
			require.NoError(t, err)
			matches, err := indexer.MatchBlockKeys(ctx, keys, sets.New(handoffPod))
			require.NoError(t, err)
			assert.Equal(t, tt.wantBlocks, matches[handoffPod].MatchedBlocks)
		})
	}
}

// responseSizeRecorder records the response size that each streaming call reports.
type responseSizeRecorder struct {
	mu    sync.Mutex
	sizes []int
}

func (r *responseSizeRecorder) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "response-size-recorder", Name: "test"}
}

func (r *responseSizeRecorder) ResponseBody(_ context.Context, _ *fwksched.InferenceRequest, response *fwkrh.Response, _ *fwkdl.EndpointMetadata) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.sizes = append(r.sizes, response.ResponseSizeBytes)
}

// The session counts the bytes of every chunk, and the director reports the
// total to streaming plugins only on the final chunk.
func TestSessionReportsResponseSizeOnFinalChunk(t *testing.T) {
	recorder := &responseSizeRecorder{}
	cfg := requestcontrol.NewConfig().
		WithAdmissionPlugins(requestcontrol.NewMockAdmissionPlugin("admit", nil)).
		WithResponseStreamingPlugins(recorder)
	director, ctx := requestcontrol.NewSinglePodDirectorWith(t, requestcontrol.NewMockScheduler(handoffSchedulingResult()), cfg)
	sess := engine.NewSession(ctx, engine.SessionDeps{
		Director:       director,
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
	})

	_, err := sess.OnRequestHeaders(ctx, engine.RequestHeadersInput{
		Method:  http.MethodPost,
		Path:    reqcommon.PathCompletions,
		Headers: map[string]string{reqcommon.HeaderContentType: "application/json"},
		HasBody: true,
	})
	require.NoError(t, err)
	_, err = sess.OnRequestBody(ctx, []byte(`{"model":"model","prompt":"hi","stream":true}`), nil)
	require.NoError(t, err)
	sess.OnResponseHeaders(ctx, engine.ResponseHeadersInput{
		StatusCode: http.StatusOK,
		Headers:    map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream},
	})
	sess.OnResponseBodyChunk(ctx, []byte("data:"), false)
	sess.OnResponseBodyChunk(ctx, []byte(" {}"), false)
	sess.OnResponseBodyChunk(ctx, []byte("\n\n"), true)
	sess.Close(ctx)

	recorder.mu.Lock()
	defer recorder.mu.Unlock()
	assert.Equal(t, []int{0, 0, 10}, recorder.sizes)
}

type disconnectProbe struct {
	eosOnly bool

	mu            sync.Mutex
	causes        []fwkrh.TerminationCause
	endOfStream   bool
	startOfStream bool
	requestNil    bool
	targetNil     bool
}

func (*disconnectProbe) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "disconnect-probe", Name: "test"}
}

func (p *disconnectProbe) ResponseBodyEndOfStreamOnly() bool { return p.eosOnly }

func (p *disconnectProbe) ResponseBody(_ context.Context, req *fwksched.InferenceRequest, resp *fwkrh.Response, target *fwkdl.EndpointMetadata) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.causes = append(p.causes, resp.TerminationCause)
	p.endOfStream = resp.EndOfStream
	p.startOfStream = resp.StartOfStream
	p.requestNil = req == nil
	p.targetNil = target == nil
}

func (p *disconnectProbe) assertCalls(t *testing.T, wantCauses []fwkrh.TerminationCause, wantNil bool) {
	t.Helper()
	p.mu.Lock()
	defer p.mu.Unlock()
	assert.Equal(t, wantCauses, p.causes)
	assert.True(t, p.endOfStream)
	assert.False(t, p.startOfStream)
	assert.Equal(t, wantNil, p.requestNil)
	assert.Equal(t, wantNil, p.targetNil)
}

func startSSEStream(ctx context.Context, t *testing.T, probe *disconnectProbe, method, path string, body []byte) (*engine.Session, *requestcontrol.Director) {
	t.Helper()
	admit := requestcontrol.NewMockAdmissionPlugin("admit", nil)
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{admit, probe})
	cfg := requestcontrol.NewConfig().
		WithAdmissionPlugins(admit).
		WithResponseStreamingPlugins(probe)
	director, _ := requestcontrol.NewSinglePodDirectorWith(t, requestcontrol.NewMockScheduler(handoffSchedulingResult()), cfg)
	sess := engine.NewSession(ctx, engine.SessionDeps{
		Director:       director,
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser(), passthrough.NewPassthroughParser()}, logr.Discard()),
	})

	in := engine.RequestHeadersInput{Method: method, Path: path, HasBody: body != nil}
	if in.HasBody {
		in.Headers = map[string]string{reqcommon.HeaderContentType: reqcommon.ContentTypeJSON}
	}
	action, err := sess.OnRequestHeaders(ctx, in)
	require.NoError(t, err)
	require.Equal(t, in.HasBody, action.NeedBody)
	if in.HasBody {
		_, err = sess.OnRequestBody(sess.CallContext(), body, nil)
		require.NoError(t, err)
	} else {
		require.NotNil(t, action.Decision)
	}
	sess.OnResponseHeaders(sess.CallContext(), engine.ResponseHeadersInput{
		StatusCode: http.StatusOK,
		Headers:    map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream},
	})
	sess.OnResponseBodyChunk(sess.CallContext(), []byte("data: {\"type\":\"response.created\"}\n\n"), false)
	require.True(t, sess.ResponseBodyStarted)
	require.False(t, sess.ResponseComplete())
	return sess, director
}

const fallbackSSEPath = reqcommon.PathResponses + "/resp_123?stream=true"

func TestSessionClose_FallbackSSEDisconnectClearsResponseBodyQueues(t *testing.T) {
	for _, tc := range []struct {
		name             string
		method           string
		path             string
		body             []byte
		wantTargetPodNil bool
	}{
		{
			name:             "bodyless_get_fallback_sse_disconnect",
			method:           http.MethodGet,
			path:             fallbackSSEPath,
			wantTargetPodNil: true,
		},
		{
			name:   "scheduled_post_sse_disconnect",
			method: http.MethodPost,
			path:   reqcommon.PathResponses,
			body:   []byte(`{"model":"model","input":"hi","stream":true}`),
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				reqCtx, cancel := context.WithCancel(t.Context())
				defer cancel()
				probe := &disconnectProbe{}
				sess, director := startSSEStream(reqCtx, t, probe, tc.method, tc.path, tc.body)
				assert.Equal(t, tc.wantTargetPodNil, sess.TargetPod == nil)
				require.Equal(t, 1, requestcontrol.ResponseBodyQueueCount(director))
				synctest.Wait()

				cancel()
				sess.Close(reqCtx)

				assert.Equal(t, 0, requestcontrol.ResponseBodyQueueCount(director))
				probe.assertCalls(t, []fwkrh.TerminationCause{"", fwkrh.TerminationCauseClientDisconnect}, tc.wantTargetPodNil)
			})
		})
	}
}

func TestSessionClose_FallbackSSEDisconnectEOSOnlyLeavesNoQueue(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		reqCtx, cancel := context.WithCancel(t.Context())
		defer cancel()
		probe := &disconnectProbe{eosOnly: true}
		sess, director := startSSEStream(reqCtx, t, probe, http.MethodGet, fallbackSSEPath, nil)
		assert.Nil(t, sess.TargetPod)
		require.Equal(t, 0, requestcontrol.ResponseBodyQueueCount(director))

		cancel()
		sess.Close(reqCtx)

		assert.Equal(t, 0, requestcontrol.ResponseBodyQueueCount(director))
		probe.assertCalls(t, []fwkrh.TerminationCause{fwkrh.TerminationCauseClientDisconnect}, true)
	})
}

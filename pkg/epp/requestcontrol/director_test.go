/*
Copyright 2025 The Kubernetes Authors.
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

package requestcontrol

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"

	"cloud.google.com/go/aiplatform/apiv1beta1/aiplatformpb"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"github.com/prometheus/client_golang/prometheus"
	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/genproto/googleapis/api/httpbody"
	"google.golang.org/protobuf/proto"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"
	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	apixv1 "github.com/llm-d/llm-d-router/apix/v1"
	"github.com/llm-d/llm-d-router/apix/v1alpha2"
	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	fccontractmocks "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts/mocks"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanghttp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/systemone"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vertexai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmhttp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentidentity"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentlineage"
	sessionaffinityfilter "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/sessionaffinity"
	sessionaffinityscorer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/sessionaffinity"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	poolutil "github.com/llm-d/llm-d-router/pkg/epp/util/pool"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	fwkapix "github.com/llm-d/llm-d-router/test/framework/apix"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

var (
	mockProducedDataKey = fwkplugin.NewDataKey("producedDataKey", "mock-producer")
)

func newOpenAIParserWithPriorityPropagation(t *testing.T) *openai.OpenAIParser {
	t.Helper()
	return openai.NewOpenAIParser()
}

func TestDirector_ModelRewriteIfNeeded(t *testing.T) {
	for _, tt := range []struct {
		name         string
		parser       fwkrh.Parser
		path         string
		raw          []byte
		targetModel  string
		wantModel    string
		wantBody     string
		wantMutated  bool
		wantBadModel bool
	}{
		{
			name:        "SGLang missing model with header rewrite",
			parser:      sglanghttp.NewSGLangHTTPParser(),
			path:        "/generate",
			raw:         []byte(`{"text":"Hello"}`),
			targetModel: "llama-3-8b",
			wantModel:   "llama-3-8b",
			wantBody:    `{"text":"Hello","model":"llama-3-8b"}`,
			wantMutated: true,
		},
		{
			name:        "SGLang explicit model with header rewrite",
			parser:      sglanghttp.NewSGLangHTTPParser(),
			path:        "/generate",
			raw:         []byte(`{"text":"Hello","model":"alias"}`),
			targetModel: "llama-3-8b",
			wantModel:   "llama-3-8b",
			wantBody:    `{"text":"Hello","model":"llama-3-8b"}`,
			wantMutated: true,
		},
		{
			name:         "OpenAI missing model remains invalid",
			parser:       openai.NewOpenAIParser(),
			path:         "/v1/completions",
			raw:          []byte(`{"prompt":"Hello"}`),
			wantBadModel: true,
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ctx := t.Context()
			parsed, err := tt.parser.ParseRequest(ctx, tt.raw, map[string]string{":path": tt.path})
			require.NoError(t, err)
			reqCtx := &RequestContext{
				Request:           &Request{RawBody: tt.raw},
				Parser:            tt.parser,
				IncomingModelName: parsed.Body.Model,
				TargetModelName:   tt.targetModel,
			}
			ds := &mockDatastore{}
			director := NewDirectorWithConfig(ds, &mockScheduler{}, &mockAdmissionController{}, NewDatastoreEndpointCandidates(ds), NewConfig(), "")
			err = director.modelRewriteIfNeeded(ctx, reqCtx, parsed.Body)
			if tt.wantBadModel {
				var modelErr errcommon.Error
				require.ErrorAs(t, err, &modelErr)
				require.Equal(t, errcommon.BadRequest, modelErr.Code)
				return
			}
			require.NoError(t, err)
			require.Equal(t, tt.wantModel, reqCtx.TargetModelName)
			require.Equal(t, tt.wantMutated, parsed.Body.Mutated)
			require.NoError(t, director.repackage(ctx, reqCtx, parsed.Body))
			if tt.wantMutated {
				require.JSONEq(t, tt.wantBody, string(reqCtx.Request.RawBody))
			} else {
				require.Equal(t, tt.raw, reqCtx.Request.RawBody)
			}
		})
	}
}

func TestDirector_VertexAIPrefixCache(t *testing.T) {
	model := "llama-3-8b"
	tokenProcessor, err := kvblock.NewChunkedTokenDatabase(nil)
	require.NoError(t, err)
	tokens := make([]uint32, tokenProcessor.BlockSize())
	for i := range tokens {
		tokens[i] = 42
	}

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, "/v1/chat/completions/render", r.URL.Path)
		var rendered map[string]any
		if !assert.NoError(t, json.NewDecoder(r.Body).Decode(&rendered)) {
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		assert.Equal(t, model, rendered["model"])
		assert.NoError(t, json.NewEncoder(w).Encode(map[string]any{"token_ids": tokens}))
	}))
	defer server.Close()
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	indexerConfig, err := kvcache.NewDefaultConfig()
	require.NoError(t, err)
	indexer, err := kvcache.NewKVCacheIndexer(ctx, indexerConfig, tokenProcessor)
	require.NoError(t, err)
	cachedKeys, err := tokenProcessor.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, model, nil)
	require.NoError(t, err)
	require.Len(t, cachedKeys, 1)
	podIdentifier := "192.168.1.100:8000"
	require.NoError(t, indexer.KVBlockIndex().Add(ctx, nil, cachedKeys, []kvblock.PodEntry{
		{PodIdentifier: podIdentifier, DeviceTier: kvcache.GPUTier},
	}))

	parameters := json.RawMessage(fmt.Sprintf(
		`{"modelName":%q,"vllm":{"url":%q,"messagesRenderMode":"native","responsesRenderMode":"native"}}`, model, server.URL))
	p, err := tokenizer.PluginFactory("vertex-tokenizer", fwkplugin.StrictDecoder(parameters), fwkplugin.NewEppHandle(ctx, nil))
	require.NoError(t, err)
	producer, ok := p.(fwkrh.DataProducer)
	require.True(t, ok)
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{p})

	raw := []byte(fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"Hello"}]}`, model))
	payload, err := proto.Marshal(&aiplatformpb.ChatCompletionsRequest{
		HttpBody: &httpbody.HttpBody{Data: raw},
	})
	require.NoError(t, err)
	frame := make([]byte, 5+len(payload))
	binary.BigEndian.PutUint32(frame[1:5], uint32(len(payload))) //#nosec G115 -- test fixture, small proto message
	copy(frame[5:], payload)

	result := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
				Address: "192.168.1.100",
				Port:    "8000",
				ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
			}, nil, fwkdl.NewAttributes())}},
		},
	}

	for _, tt := range []struct {
		name        string
		headerModel string
		wantTarget  string
		wantBlocks  int
	}{
		{name: "no rewrite header", wantTarget: model, wantBlocks: 1},
		{name: "matching rewrite header", headerModel: model, wantTarget: model, wantBlocks: 1},
		{name: "different rewrite header", headerModel: "resolved-model", wantTarget: "resolved-model"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			director, requestCtx := newSinglePodDirector(t, result)
			director.requestControlPlugins.WithDataProducerPlugins(producer)
			headers := map[string]string{
				":method":      http.MethodPost,
				":path":        "/google.cloud.aiplatform.v1beta1.PredictionService/ChatCompletions",
				"content-type": "application/grpc",
			}
			if tt.headerModel != "" {
				headers[metadata.ModelNameRewriteKey] = tt.headerModel
			}

			// The handler copies the rewrite header into TargetModelName before it calls the director.
			reqCtx := &RequestContext{
				Request: &Request{
					ID:      "vertex-cache",
					Headers: headers,
					RawBody: append([]byte(nil), frame...),
				},
				Parser:                   vertexai.NewVertexAIParser(),
				RequestReceivedTimestamp: time.Now(),
				TargetModelName:          tt.headerModel,
			}
			parsed, err := reqCtx.Parser.ParseRequest(requestCtx, reqCtx.Request.RawBody, reqCtx.Request.Headers)
			require.NoError(t, err)
			require.NotNil(t, parsed.Body.ChatCompletions)
			_, err = director.HandleRequest(requestCtx, reqCtx, parsed.Body)
			require.NoError(t, err)
			assert.Equal(t, model, reqCtx.IncomingModelName)
			assert.Equal(t, tt.wantTarget, reqCtx.SchedulingRequest.TargetModel)
			assert.Equal(t, frame, reqCtx.Request.RawBody)
			assert.Equal(t, fwkrequest.RawPayload(raw), parsed.Body.WirePayload())
			assert.False(t, parsed.Body.Mutated)

			tokenized := reqCtx.SchedulingRequest.Body.TokenizedRequest
			require.NotNil(t, tokenized)
			require.Len(t, tokenized.Prompts, 1)
			assert.Equal(t, tokens, tokenized.Prompts[0].TokenIDs)
			keys, err := indexer.ComputeBlockKeysFromTokens(requestCtx, tokenized.Prompts[0].TokenIDs, reqCtx.SchedulingRequest.TargetModel, nil)
			require.NoError(t, err)
			matches, err := indexer.MatchBlockKeys(requestCtx, keys, sets.New(podIdentifier))
			require.NoError(t, err)
			assert.Equal(t, tt.wantBlocks, matches[podIdentifier].MatchedBlocks)
		})
	}
}

func TestRepackagePreservesNativeRenderContent(t *testing.T) {
	for _, tt := range []struct {
		path, content string
		parser        fwkrh.Parser
	}{
		{"/v1/chat/completions", `"messages":[{"role":"user","content":"hi"}]`, openai.NewOpenAIParser()},
		{"/v1/messages", `"max_tokens":8,"messages":[{"role":"user","content":"hi"}]`, anthropic.NewAnthropicParser()},
		{"/v1/completions", `"prompt":[1,2,3],"truncate_prompt_tokens":2`, openai.NewOpenAIParser()},
		{"/v1/chat/completions/render", `"messages":[{"role":"user","content":"hi"}]`, openai.NewOpenAIParser()},
		{"/v1/completions/render", `"prompt":[1,2,3]`, openai.NewOpenAIParser()},
		{"/v1/messages/render", `"messages":[{"role":"user","content":"hi"}]`, anthropic.NewAnthropicParser()},
		{"/v1/systemone", `"state":{"b":2,"a":1},"questions":{"q":{"type":"noul","instructions":"hi"}}`, systemone.NewSystemOneParser()},
		{"/v1/decisions", `"input":[{"role":"user","content":"hi"}],"questions":[{"type":"predicate","instructions":"hi"}]`, openai.NewOpenAIParser()},
	} {
		for _, rewrite := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/rewrite=%t", tt.path, rewrite), func(t *testing.T) {
				raw := []byte(` {"model":"alias",` + tt.content + `,"extension":{"z":9007199254740993,"a":1e0}} `)
				parsed, err := tt.parser.ParseRequest(context.Background(), raw, map[string]string{":path": tt.path})
				require.NoError(t, err)
				body := parsed.Body
				wantModel := `"alias"`
				if rewrite {
					body.Payload, err = tt.parser.(fwkrh.ModelNameRewriter).RewriteModelName(body.Payload.(fwkrequest.MarshalablePayload), "adapter")
					require.NoError(t, err)
					body.Mutated = true
					wantModel = `"adapter"`
				}
				var renderBody []byte
				switch payload := body.WirePayload().(type) {
				case fwkrequest.RawPayload:
					renderBody = payload
				case fwkrequest.Marshaler:
					renderBody, err = payload.Marshal()
				}
				require.NoError(t, err)
				var rendered map[string]json.RawMessage
				require.NoError(t, json.Unmarshal(renderBody, &rendered))
				require.Equal(t, wantModel, string(rendered["model"]))
				reqCtx := &RequestContext{Request: &Request{RawBody: raw}}
				dir := &Director{}
				require.NoError(t, dir.repackage(context.Background(), reqCtx, body))
				require.Equal(t, renderBody, reqCtx.Request.RawBody)
				body.MutatePayloadMap(func(payload fwkrequest.PayloadMap) {
					payload["vllm_xargs"] = map[string]any{"kv_cache_report_mode": "full"}
				})
				require.NoError(t, dir.repackage(context.Background(), reqCtx, body))
				var final map[string]json.RawMessage
				require.NoError(t, json.Unmarshal(reqCtx.Request.RawBody, &final))
				require.Equal(t, wantModel, string(final["model"]))
				require.Equal(t, `{"z":9007199254740993,"a":1e0}`, string(final["extension"]))
				require.Equal(t, len(reqCtx.Request.RawBody), reqCtx.RequestSize)
			})
		}
	}
}

func TestRepackageProtoPayload(t *testing.T) {
	msg := &sglangapiv1.GenerateRequest{
		Text: &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "prompt"}},
	}
	originalBytes, err := grpcframe.MarshalProto(msg)
	require.NoError(t, err)

	reqCtx := &RequestContext{Request: &Request{RawBody: originalBytes}}
	body := &fwkrequest.InferenceRequestBody{
		Generate: &fwkrequest.GenerateRequest{Text: "prompt"},
		Payload:  fwkrequest.PayloadProto{Message: msg},
	}
	dir := &Director{}

	require.NoError(t, dir.repackage(context.Background(), reqCtx, body))
	require.Equal(t, originalBytes, reqCtx.Request.RawBody)
	require.Equal(t, len(originalBytes), reqCtx.RequestSize)

	priority := int64(3)
	msg.Priority = &priority
	body.Mutated = true
	require.NoError(t, dir.repackage(context.Background(), reqCtx, body))

	payloadBytes, err := grpcframe.ParsePayload(reqCtx.Request.RawBody)
	require.NoError(t, err)
	var decoded sglangapiv1.GenerateRequest
	require.NoError(t, proto.Unmarshal(payloadBytes, &decoded))
	require.Equal(t, int64(3), decoded.GetPriority())
	require.Equal(t, len(reqCtx.Request.RawBody), reqCtx.RequestSize)
}

func TestVideoRawPayloadIsForwardedUnchanged(t *testing.T) {
	raw := []byte("--test\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nalias\r\n" +
		"--test\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\na cat\r\n--test--\r\n")
	parser := openai.NewOpenAIParser()
	parsed, err := parser.ParseRequest(context.Background(), raw, map[string]string{
		":path": "/v1/videos", "content-type": "multipart/form-data; boundary=test",
	})
	require.NoError(t, err)
	require.Equal(t, "alias", parsed.Body.Model)
	require.IsType(t, fwkrequest.RawPayload(nil), parsed.Body.Payload)

	reqCtx := &RequestContext{
		Request: &Request{RawBody: raw}, Parser: parser,
		IncomingModelName: "alias", TargetModelName: "backend",
	}
	director := &Director{}
	require.NoError(t, director.modelRewriteIfNeeded(context.Background(), reqCtx, parsed.Body))
	require.False(t, parsed.Body.Mutated)
	require.NoError(t, director.repackage(context.Background(), reqCtx, parsed.Body))
	require.Equal(t, raw, reqCtx.Request.RawBody)
	require.Equal(t, len(raw), reqCtx.RequestSize)
}

// --- Mocks ---

type mockAdmissionController struct {
	admitErr        error
	releaseDispatch func(requestID string)
	admitPriorities []int
}

func (m *mockAdmissionController) Admit(_ context.Context, _ *RequestContext, priority int) error {
	m.admitPriorities = append(m.admitPriorities, priority)
	return m.admitErr
}

func (m *mockAdmissionController) ReleaseDispatchReservation(requestID string) {
	if m.releaseDispatch != nil {
		m.releaseDispatch(requestID)
	}
}

type mockScheduler struct {
	scheduleResults *fwksched.SchedulingResult
	scheduleErr     error
	dataProduced    bool // denotes whether data production is expected.
}

func (m *mockScheduler) Schedule(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) (*fwksched.SchedulingResult, error) {
	if endpoints != nil && m.dataProduced {
		data, ok := endpoints[0].Get(mockProducedDataKey)
		if !ok || data.(mockProducedDataType).value != 42 {
			return nil, errors.New("expected produced data not found in pod")
		}
	}
	return m.scheduleResults, m.scheduleErr
}

type mockDatastore struct {
	pods     []fwkdl.Endpoint
	rewrites []*v1alpha2.InferenceModelRewrite
}

func (ds *mockDatastore) PoolGet() (*datalayer.EndpointPool, error) {
	return nil, errors.New("sentinel error for mock datastore")
}
func (ds *mockDatastore) ObjectiveGet(_ string) *apixv1.InferenceObjective {
	return nil
}
func (ds *mockDatastore) PodList(predicate func(fwkdl.Endpoint) bool) []fwkdl.Endpoint {
	res := []fwkdl.Endpoint{}
	for _, pod := range ds.pods {
		if predicate(pod) {
			res = append(res, pod)
		}
	}

	return res
}

type mockDataProducerPlugin struct {
	name     string
	produces map[fwkplugin.DataKey]any
	consumes map[fwkplugin.DataKey]any
}

func (m *mockDataProducerPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Name: m.name, Type: "mock"}
}

func (m *mockDataProducerPlugin) Produces() map[fwkplugin.DataKey]any {
	return m.produces
}

func (m *mockDataProducerPlugin) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{Required: m.consumes}
}

func (m *mockDataProducerPlugin) Produce(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) error {
	endpoints[0].Put(mockProducedDataKey, mockProducedDataType{value: 42})
	return nil
}

func newMockDataProducerPlugin(name string) *mockDataProducerPlugin {
	return &mockDataProducerPlugin{
		name:     name,
		produces: map[fwkplugin.DataKey]any{mockProducedDataKey: 0},
		consumes: map[fwkplugin.DataKey]any{},
	}
}

// requestStateProducer keeps per-request state between Produce and PreRequest, as the
// prefix-cache and multimodal producers do, so a test can observe which of the two
// release paths the director takes.
type requestStateProducer struct {
	name string

	mu        sync.Mutex
	held      map[string]struct{}
	released  int
	abandoned int
}

func newRequestStateProducer(name string) *requestStateProducer {
	return &requestStateProducer{name: name, held: map[string]struct{}{}}
}

func (p *requestStateProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "mock-request-state", Name: p.name}
}

func (p *requestStateProducer) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{mockProducedDataKey: 0}
}

func (p *requestStateProducer) Produce(_ context.Context, request *fwksched.InferenceRequest, _ []fwksched.Endpoint) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.held[request.RequestID] = struct{}{}
	return nil
}

func (p *requestStateProducer) PreRequest(_ context.Context, request *fwksched.InferenceRequest, _ *fwksched.SchedulingResult) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	delete(p.held, request.RequestID)
	p.released++
	return nil
}

func (p *requestStateProducer) RequestAbandoned(_ context.Context, request *fwksched.InferenceRequest) {
	p.mu.Lock()
	defer p.mu.Unlock()
	delete(p.held, request.RequestID)
	p.abandoned++
}

// counts returns the number of PreRequest and RequestAbandoned releases observed.
func (p *requestStateProducer) counts() (released, abandoned int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.released, p.abandoned
}

// heldIDs returns the request IDs whose state the producer still holds.
func (p *requestStateProducer) heldIDs() []string {
	p.mu.Lock()
	defer p.mu.Unlock()
	ids := make([]string, 0, len(p.held))
	for id := range p.held {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	return ids
}

type mockAdmissionPlugin struct {
	typedName   fwkplugin.TypedName
	denialError error
}

func newMockAdmissionPlugin(name string, denialError error) *mockAdmissionPlugin {
	return &mockAdmissionPlugin{
		typedName:   fwkplugin.TypedName{Type: "mock-admit-data", Name: name},
		denialError: denialError,
	}
}

func (m *mockAdmissionPlugin) TypedName() fwkplugin.TypedName {
	return m.typedName
}

func (m *mockAdmissionPlugin) Admit(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) error {
	return m.denialError
}

type mockRequestHeaderPlugin struct {
	name         string
	attributeKey fwkplugin.DataKey
	// attributeValue is the value written for attributeKey; int for
	// requesthandling.PriorityKey, string for the attribute keys.
	attributeValue any
	// extraProduces declares additional attribute keys modifyFn may write.
	extraProduces []fwkplugin.DataKey
	modifyFn      func(*fwksched.InferenceRequest)
	err           error
}

func (m *mockRequestHeaderPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Name: m.name, Type: "mock-request-header"}
}

func (m *mockRequestHeaderPlugin) Produces() map[fwkplugin.DataKey]any {
	produces := map[fwkplugin.DataKey]any{m.attributeKey: ""}
	for _, key := range m.extraProduces {
		produces[key] = ""
	}
	return produces
}

func (m *mockRequestHeaderPlugin) RequestHeader(_ context.Context, request *fwksched.InferenceRequest) error {
	if m.modifyFn != nil {
		m.modifyFn(request)
	}
	request.PutAttribute(m.attributeKey, m.attributeValue)
	return m.err
}

type mockPreRequestPlugin struct {
	name     string
	modifyFn func(request *fwksched.InferenceRequest)
	err      error
	// produces declares the request attributes modifyFn writes, so the scope
	// the director applies at PreRequest lets them through.
	produces map[fwkplugin.DataKey]any
}

func (m *mockPreRequestPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Name: m.name, Type: "mock"}
}

func (m *mockPreRequestPlugin) Produces() map[fwkplugin.DataKey]any {
	return m.produces
}

func (m *mockPreRequestPlugin) PreRequest(ctx context.Context, request *fwksched.InferenceRequest, schedulingResult *fwksched.SchedulingResult) error {
	if m.modifyFn != nil {
		m.modifyFn(request)
	}
	return m.err
}

type mockProducedDataType struct {
	value int
}

// Clone implements types.Cloneable.
func (m mockProducedDataType) Clone() fwkdl.Cloneable {
	return mockProducedDataType{value: m.value}
}

func (ds *mockDatastore) ModelRewriteGet(modelName string) (*v1alpha2.InferenceModelRewriteRule, string) {
	// This mock implementation simulates the precedence logic for simplicity.
	// It finds the oldest rewrite that has a rule matching the modelName,
	// prioritizing exact matches over generic (empty Matches) rules.
	var matchingRewrites []*v1alpha2.InferenceModelRewrite
	var genericRewrites []*v1alpha2.InferenceModelRewrite
	for _, r := range ds.rewrites {
		for _, rule := range r.Spec.Rules {
			if len(rule.Matches) == 0 {
				genericRewrites = append(genericRewrites, r)
				continue
			}
			for _, match := range rule.Matches {
				if match.Model != nil && match.Model.Value == modelName {
					matchingRewrites = append(matchingRewrites, r)
					break // break inner loop
				}
			}
		}
	}

	if len(matchingRewrites) == 0 && len(genericRewrites) == 0 {
		return nil, ""
	}

	// Exact matches take precedence; fall back to generic rules.
	candidates := matchingRewrites
	if len(candidates) == 0 {
		candidates = genericRewrites
	}

	// Sort by timestamp to find the oldest.
	sort.Slice(candidates, func(i, j int) bool {
		return candidates[i].CreationTimestamp.Before(&candidates[j].CreationTimestamp)
	})

	// Return the first rule from the oldest rewrite.
	return &candidates[0].Spec.Rules[0], candidates[0].Name
}

func TestDirector_HandleRequest(t *testing.T) {
	ctx := logutil.NewTestLoggerIntoContext(context.Background())

	// --- Setup common objects ---
	model := "food-review"
	modelSheddable := "food-review-sheddable"
	modelWithResolvedTarget := "food-review-resolve"
	modelToBeRewritten := "food-review-to-be-rewritten"
	modelRewritten := "food-review-rewritten"

	objectiveName := "ioFoodReview"
	objectiveNameSheddable := "imFoodReviewSheddable"
	objectiveNameResolve := "imFoodReviewResolve"
	// InferenceObjective definitions
	ioFoodReview := fwkapix.MakeV1InferenceObjective("ioFoodReview").
		CreationTimestamp(metav1.Unix(1000, 0)).
		Priority(2).
		ObjRef()
	ioFoodReviewSheddable := fwkapix.MakeV1InferenceObjective("imFoodReviewSheddable").
		CreationTimestamp(metav1.Unix(1000, 0)).
		Priority(-1).
		ObjRef()
	ioFoodReviewResolve := fwkapix.MakeV1InferenceObjective("imFoodReviewResolve").
		CreationTimestamp(metav1.Unix(1000, 0)).
		Priority(1).
		ObjRef()
	ioFoodReviewZero := fwkapix.MakeV1InferenceObjective("ioFoodReviewZero").
		CreationTimestamp(metav1.Unix(1000, 0)).
		Priority(0).
		ObjRef()

	lineagePlugin, err := agentlineage.PluginFactory("agent-lineage-band-real", nil, nil)
	require.NoError(t, err)
	realLineage := lineagePlugin.(*agentlineage.Plugin)
	// Seed the parent at band 5 directly; the Director-level cases below run
	// the real plugin for the children.
	require.NoError(t, realLineage.RequestHeader(context.Background(), &fwksched.InferenceRequest{
		Headers:    map[string]string{agentidentity.OpenCodeOwnSessionHeader: "R"},
		FairnessID: "tenant-1",
		Objectives: fwksched.RequestObjectives{Priority: 5},
	}))

	rewrite := &v1alpha2.InferenceModelRewrite{
		ObjectMeta: metav1.ObjectMeta{
			Name:              "rewrite-rule",
			CreationTimestamp: metav1.Now(),
		},
		Spec: v1alpha2.InferenceModelRewriteSpec{
			Rules: []v1alpha2.InferenceModelRewriteRule{
				{
					Matches: []v1alpha2.Match{
						{
							Model: &v1alpha2.ModelMatch{
								Value: modelToBeRewritten,
							},
						},
					},
					Targets: []v1alpha2.TargetModel{
						{
							ModelRewrite: modelRewritten,
							Weight:       ptr.To[int32](100),
						},
					},
				},
			},
		},
	}

	genericRewriteTarget := "generic-target-model"
	genericRewrite := &v1alpha2.InferenceModelRewrite{
		ObjectMeta: metav1.ObjectMeta{
			Name:              "generic-rewrite-rule",
			CreationTimestamp: metav1.Now(),
		},
		Spec: v1alpha2.InferenceModelRewriteSpec{
			Rules: []v1alpha2.InferenceModelRewriteRule{
				{
					Targets: []v1alpha2.TargetModel{
						{
							ModelRewrite: genericRewriteTarget,
							Weight:       ptr.To[int32](100),
						},
					},
				},
			},
		},
	}

	pool := &v1.InferencePool{
		ObjectMeta: metav1.ObjectMeta{Name: "test-pool", Namespace: "default"},
		Spec: v1.InferencePoolSpec{
			TargetPorts: []v1.Port{{Number: v1.PortNumber(int32(8000))}},
			Selector: v1.LabelSelector{
				MatchLabels: map[v1.LabelKey]v1.LabelValue{
					"app": "inference",
				},
			},
		},
	}

	defaultSuccessfulScheduleResults := &fwksched.SchedulingResult{
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"testProfile": {
				TargetEndpoints: []fwksched.Endpoint{
					&fwksched.ScoredEndpoint{
						Endpoint: fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
							Address:     "192.168.1.100",
							Port:        "8000",
							MetricsHost: "192.168.1.100:8000",
							ID:          types.NamespacedName{Name: "pod1", Namespace: "default"},
						}, nil, nil),
					},
					&fwksched.ScoredEndpoint{
						Endpoint: fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
							Address:     "192.168.2.100",
							Port:        "8000",
							MetricsHost: "192.168.2.100:8000",
							ID:          types.NamespacedName{Name: "pod2", Namespace: "default"},
						}, nil, nil),
					},
					&fwksched.ScoredEndpoint{
						Endpoint: fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
							Address:     "192.168.4.100",
							Port:        "8000",
							MetricsHost: "192.168.4.100:8000",
							ID:          types.NamespacedName{Name: "pod4", Namespace: "default"},
						}, nil, nil),
					},
				},
			},
		},
		PrimaryProfileName: "testProfile",
	}

	scoredEndpoint1 := &fwksched.ScoredEndpoint{
		Endpoint: fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
			Address:     "192.168.1.100",
			Port:        "8000",
			MetricsHost: "192.168.1.100:8000",
			ID:          types.NamespacedName{Name: "pod1", Namespace: "default"},
		}, nil, nil),
		Score: 0.91,
	}
	scoredEndpoint2 := &fwksched.ScoredEndpoint{
		Endpoint: fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
			Address:     "192.168.2.100",
			Port:        "8000",
			MetricsHost: "192.168.2.100:8000",
			ID:          types.NamespacedName{Name: "pod2", Namespace: "default"},
		}, nil, nil),
		Score: 0.74,
	}
	// Scored but not selected by the picker; its score is still surfaced.
	scoredEndpoint3 := &fwksched.ScoredEndpoint{
		Endpoint: fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
			Address:     "192.168.3.100",
			Port:        "8000",
			MetricsHost: "192.168.3.100:8000",
			ID:          types.NamespacedName{Name: "pod3", Namespace: "default"},
		}, nil, nil),
		Score: 0.12,
	}
	scoredScheduleResults := &fwksched.SchedulingResult{
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"testProfile": {
				TargetEndpoints:  []fwksched.Endpoint{scoredEndpoint1, scoredEndpoint2},
				ScoredCandidates: []fwksched.ScoredEndpoint{*scoredEndpoint1, *scoredEndpoint2, *scoredEndpoint3},
			},
		},
		PrimaryProfileName: "testProfile",
	}

	rankEndpoint := func(rank int, score float64) *fwksched.ScoredEndpoint {
		return &fwksched.ScoredEndpoint{
			Endpoint: fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
				Address:      "192.168.5.100",
				Port:         "8000",
				MetricsHost:  "192.168.5.100:8000",
				ID:           types.NamespacedName{Name: fmt.Sprintf("pod5-rank-%d", rank), Namespace: "default"},
				RankIndex:    rank,
				RankByHeader: true,
			}, nil, nil),
			Score: score,
		}
	}
	rank1Endpoint, rank0Endpoint := rankEndpoint(1, 0.83), rankEndpoint(0, 0.41)
	newRankScheduleResults := func() *fwksched.SchedulingResult {
		return &fwksched.SchedulingResult{
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"testProfile": {
					TargetEndpoints:  []fwksched.Endpoint{rank1Endpoint, rank0Endpoint, scoredEndpoint2},
					ScoredCandidates: []fwksched.ScoredEndpoint{*rank1Endpoint, *rank0Endpoint, *scoredEndpoint2},
				},
			},
			PrimaryProfileName: "testProfile",
		}
	}

	tests := []struct {
		name                    string
		reqBodyMap              map[string]any
		requestPath             string
		mockAdmissionController *mockAdmissionController
		inferenceObjectiveName  string
		schedulerMockSetup      func(m *mockScheduler)
		initialTargetModelName  string // Initial target model in the reqCtx.
		parser                  fwkrh.Parser
		wantErrCode             string          // Expected errcommon code string
		wantDroppedReason       string          // If non-empty, expected x-llm-d-request-dropped-reason header on the error
		wantReqCtx              *RequestContext // Fields to check in the returned RequestContext
		targetModelName         string          // Expected model name after target model resolution
		admitRequestDenialError error           // Expected denial error from admission plugin
		dataProducerPlugin      *mockDataProducerPlugin
		screener                *mockScreener
		emptyEndpoints          bool // If true, the director locates no endpoint candidates.
		preRequestPlugins       []*mockPreRequestPlugin
		requestHeaderPlugin     fwkrh.RequestHeaderProcessor
		// extraRequestHeaderPlugins run after requestHeaderPlugin, in order.
		extraRequestHeaderPlugins []fwkrh.RequestHeaderProcessor
		requestHeaders            map[string]string // Extra headers set on the incoming request.
		wantMutatedBody           map[string]any
		wantRawBodyUnchanged      bool    // If true, assert reqCtx.Request.RawBody is byte-identical to the marshaled reqBodyMap.
		propagatePriority         bool    // If true, enable requestHandler.propagatePriority on the director.
		composeFairnessIDs        bool    // If true, enable requestHandler.composeFairnessIDs on the director.
		requestStreamUsage        bool    // If true, enable requestHandler.requestStreamUsage on the director.
		emitEndpointScores        bool    // If true, set EmitEndpointScores on the RequestContext.
		wantUsageRequested        bool    // Asserted against returnedReqCtx.StreamUsageRequested.
		fairnessIDHeader          string  // If non-empty, set as metadata.FlowFairnessIDKey on the incoming request.
		wantFairnessID            string  // If non-empty, asserted against returnedReqCtx.SchedulingRequest.FairnessID.
		wantAdmitPriority         *int    // If non-nil, asserted against the priority passed to Admit and carried on the request.
		priorityClassHeader       *string // When set, sent as metadata.PriorityClassKey, including an empty value.
		wantPriorityClass         string
		wantUnknownPriorityClass  bool
		unknownRawLabel           string   // When set, this label must not be incremented on the unknown counter.
		wantShed                  bool     // Sheddable drop under load increments the shed counter.
		saturation                *float64 // When set, admission uses the legacy controller at this saturation.
		wantErrSubstr             string
		wantSpanFairnessID        string // If non-empty, asserted against request_orchestration span fairness ID.
		wantSource                string // If non-empty, asserted against request_orchestration span source.
		rewrites                  []*v1alpha2.InferenceModelRewrite
	}{
		{
			name: "successful completions request with priority propagation",
			reqBodyMap: map[string]any{
				"model":    model,
				"prompt":   "critical prompt",
				"priority": float64(100),
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			parser:                 newOpenAIParserWithPriorityPropagation(t),
			propagatePriority:      true,
			wantReqCtx: &RequestContext{
				ObjectiveKey:    objectiveName,
				TargetModelName: model,
				TargetPod: &fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "pod1"},
					Address:     "192.168.1.100",
					Port:        "8000",
					MetricsHost: "192.168.1.100:8000",
				},
				TargetEndpoint: "192.168.1.100:8000,192.168.2.100:8000,192.168.4.100:8000",
			},
			wantMutatedBody: map[string]any{
				"model":    model,
				"prompt":   "critical prompt",
				"priority": float64(2),
			},
			inferenceObjectiveName: objectiveName,
		},
		{
			name: "successful completions request leaves client priority untouched when propagation disabled",
			reqBodyMap: map[string]any{
				"model":    model,
				"prompt":   "critical prompt",
				"priority": float64(100),
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			wantReqCtx: &RequestContext{
				ObjectiveKey:    objectiveName,
				TargetModelName: model,
				TargetPod: &fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "pod1"},
					Address:     "192.168.1.100",
					Port:        "8000",
					MetricsHost: "192.168.1.100:8000",
				},
				TargetEndpoint: "192.168.1.100:8000,192.168.2.100:8000,192.168.4.100:8000",
			},
			wantRawBodyUnchanged:   true,
			inferenceObjectiveName: objectiveName,
		},
		{
			name: "decisions request is forwarded unchanged with priority propagation",
			reqBodyMap: map[string]any{
				"model":     model,
				"input":     "evidence",
				"questions": []any{map[string]any{"type": "predicate", "instructions": "True?"}},
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			parser:                 newOpenAIParserWithPriorityPropagation(t),
			propagatePriority:      true,
			wantReqCtx: &RequestContext{
				ObjectiveKey:    objectiveName,
				TargetModelName: model,
				TargetPod: &fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "pod1"},
					Address:     "192.168.1.100",
					Port:        "8000",
					MetricsHost: "192.168.1.100:8000",
				},
				TargetEndpoint: "192.168.1.100:8000,192.168.2.100:8000,192.168.4.100:8000",
			},
			wantRawBodyUnchanged:   true,
			inferenceObjectiveName: objectiveName,
		},
		{
			name: "streamed chat request asks for usage when requestStreamUsage is enabled",
			reqBodyMap: map[string]any{
				"model":    model,
				"messages": []any{map[string]any{"role": "user", "content": "hello"}},
				"stream":   true,
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			wantReqCtx: &RequestContext{
				ObjectiveKey:    objectiveName,
				TargetModelName: model,
				TargetPod: &fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "pod1"},
					Address:     "192.168.1.100",
					Port:        "8000",
					MetricsHost: "192.168.1.100:8000",
				},
				TargetEndpoint: "192.168.1.100:8000,192.168.2.100:8000,192.168.4.100:8000",
			},
			requestStreamUsage: true,
			wantUsageRequested: true,
			wantMutatedBody: map[string]any{
				"model":          model,
				"messages":       []any{map[string]any{"role": "user", "content": "hello"}},
				"stream":         true,
				"stream_options": map[string]any{"include_usage": true},
			},
			inferenceObjectiveName: objectiveName,
		},
		{
			name:                    "streamed vLLM generate request asks for usage when requestStreamUsage is enabled",
			reqBodyMap:              map[string]any{"token_ids": []any{1, 2, 3}, "stream": true},
			requestPath:             "/inference/v1/generate",
			parser:                  vllmhttp.NewVllmHTTPParser(),
			mockAdmissionController: &mockAdmissionController{},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			requestStreamUsage: true,
			wantUsageRequested: true,
			wantMutatedBody: map[string]any{
				"token_ids":      []any{float64(1), float64(2), float64(3)},
				"stream":         true,
				"stream_options": map[string]any{"include_usage": true},
			},
		},
		{
			name: "streamed chat request is forwarded unchanged when requestStreamUsage is disabled",
			reqBodyMap: map[string]any{
				"model":    model,
				"messages": []any{map[string]any{"role": "user", "content": "hello"}},
				"stream":   true,
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			wantReqCtx: &RequestContext{
				ObjectiveKey:    objectiveName,
				TargetModelName: model,
				TargetPod: &fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "pod1"},
					Address:     "192.168.1.100",
					Port:        "8000",
					MetricsHost: "192.168.1.100:8000",
				},
				TargetEndpoint: "192.168.1.100:8000,192.168.2.100:8000,192.168.4.100:8000",
			},
			wantRawBodyUnchanged:   true,
			inferenceObjectiveName: objectiveName,
		},
		{
			name: "non-streaming chat request is forwarded unchanged with requestStreamUsage",
			reqBodyMap: map[string]any{
				"model":    model,
				"messages": []any{map[string]any{"role": "user", "content": "hello"}},
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			wantReqCtx: &RequestContext{
				ObjectiveKey:    objectiveName,
				TargetModelName: model,
				TargetPod: &fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "pod1"},
					Address:     "192.168.1.100",
					Port:        "8000",
					MetricsHost: "192.168.1.100:8000",
				},
				TargetEndpoint: "192.168.1.100:8000,192.168.2.100:8000,192.168.4.100:8000",
			},
			requestStreamUsage:     true,
			wantRawBodyUnchanged:   true,
			inferenceObjectiveName: objectiveName,
		},
		{
			name: "streamed chat request that asks for usage is forwarded unchanged with requestStreamUsage",
			reqBodyMap: map[string]any{
				"model":          model,
				"messages":       []any{map[string]any{"role": "user", "content": "hello"}},
				"stream":         true,
				"stream_options": map[string]any{"include_usage": true},
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			wantReqCtx: &RequestContext{
				ObjectiveKey:    objectiveName,
				TargetModelName: model,
				TargetPod: &fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "pod1"},
					Address:     "192.168.1.100",
					Port:        "8000",
					MetricsHost: "192.168.1.100:8000",
				},
				TargetEndpoint: "192.168.1.100:8000,192.168.2.100:8000,192.168.4.100:8000",
			},
			requestStreamUsage:     true,
			wantRawBodyUnchanged:   true,
			inferenceObjectiveName: objectiveName,
		},
		{
			name: "successful request with scored endpoints",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = scoredScheduleResults
			},
			initialTargetModelName: model,
			emitEndpointScores:     true,
			wantReqCtx: &RequestContext{
				ObjectiveKey:    objectiveName,
				TargetModelName: model,
				TargetPod: &fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "pod1"},
					Address:     "192.168.1.100",
					Port:        "8000",
					MetricsHost: "192.168.1.100:8000",
				},
				TargetEndpoint: "192.168.1.100:8000,192.168.2.100:8000",
				TargetEndpointScores: map[string]float64{
					"192.168.1.100:8000": 0.91,
					"192.168.2.100:8000": 0.74,
					"192.168.3.100:8000": 0.12,
				},
			},
			inferenceObjectiveName: objectiveName,
		},
		{
			name: "scored_endpoints_omit_scores_when_emit_disabled",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = scoredScheduleResults
			},
			initialTargetModelName: model,
			wantReqCtx: &RequestContext{
				ObjectiveKey:    objectiveName,
				TargetModelName: model,
				TargetPod: &fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "pod1"},
					Address:     "192.168.1.100",
					Port:        "8000",
					MetricsHost: "192.168.1.100:8000",
				},
				TargetEndpoint: "192.168.1.100:8000,192.168.2.100:8000",
			},
			inferenceObjectiveName: objectiveName,
		},
		{
			name: "a data-parallel rank is sent without fallback destinations and takes its address's best score",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = newRankScheduleResults()
			},
			initialTargetModelName: model,
			emitEndpointScores:     true,
			wantReqCtx: &RequestContext{
				ObjectiveKey:    objectiveName,
				TargetModelName: model,
				TargetPod:       rank1Endpoint.GetMetadata(),
				TargetEndpoint:  "192.168.5.100:8000",
				TargetEndpointScores: map[string]float64{
					"192.168.5.100:8000": 0.83,
					"192.168.2.100:8000": 0.74,
				},
				Request: &Request{
					Headers: map[string]string{routing.DataParallelRankHeader: "1"},
				},
			},
			inferenceObjectiveName: objectiveName,
		},
		{
			name: "fairness ID derived from header",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			fairnessIDHeader:       "user-123",
			wantFairnessID:         "user-123",
			wantSpanFairnessID:     "user-123",
			wantSource:             tracing.AttributionSourceHeader,
		},
		{
			name: "fairness ID falls back to default when header absent",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			wantFairnessID:         reqcommon.DefaultFairnessID,
			wantSource:             tracing.AttributionSourceDefault,
		},
		{
			name: "agent identity resolves fairness ID and span source",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			requestHeaderPlugin: &mockRequestHeaderPlugin{
				name:           "agent-identity",
				attributeKey:   agentidentity.AgentIdentityKey,
				attributeValue: "session-abc",
			},
			wantFairnessID:     "session-abc",
			wantSpanFairnessID: "session-abc",
			wantSource:         tracing.AttributionSourceAgentIdentity,
		},
		{
			name: "tenant produced through TenantKey resolves its own source",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			requestHeaderPlugin: &mockRequestHeaderPlugin{
				name:           "qos-contract",
				attributeKey:   fwkrh.TenantKey,
				attributeValue: "team-a",
			},
			wantFairnessID:     "team-a",
			wantSpanFairnessID: "team-a",
			wantSource:         tracing.AttributionSourceTenantKey,
		},
		{
			name: "fairness header source wins over a produced TenantKey",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			requestHeaderPlugin: &mockRequestHeaderPlugin{
				name:           "qos-contract",
				attributeKey:   fwkrh.TenantKey,
				attributeValue: "team-a",
			},
			fairnessIDHeader:   "from-header",
			wantFairnessID:     "from-header",
			wantSpanFairnessID: "from-header",
			wantSource:         tracing.AttributionSourceHeader,
		},
		{
			name: "fairness header and agent-identity attribute compose into a tenant-prefixed fairness ID",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			fairnessIDHeader:       "tenant-1",
			composeFairnessIDs:     true,
			requestHeaderPlugin: &mockRequestHeaderPlugin{
				name:           "agent-identity",
				attributeKey:   agentidentity.AgentIdentityKey,
				attributeValue: "session-abc",
			},
			wantFairnessID:     "tenant-1/session-abc",
			wantSpanFairnessID: "tenant-1/session-abc",
			wantSource:         tracing.AttributionSourceHeader,
		},
		{
			name: "fairness header wins when composition is disabled",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			fairnessIDHeader:       "tenant-1",
			requestHeaderPlugin: &mockRequestHeaderPlugin{
				name:           "agent-identity",
				attributeKey:   agentidentity.AgentIdentityKey,
				attributeValue: "session-abc",
			},
			wantFairnessID:     "tenant-1",
			wantSpanFairnessID: "tenant-1",
			wantSource:         tracing.AttributionSourceHeader,
		},
		{
			name: "tenant fairness ID containing the separator is escaped when composing",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			fairnessIDHeader:       "tenant-1/eu",
			composeFairnessIDs:     true,
			requestHeaderPlugin: &mockRequestHeaderPlugin{
				name:           "agent-identity",
				attributeKey:   agentidentity.AgentIdentityKey,
				attributeValue: "session-abc",
			},
			wantFairnessID:     "tenant-1%2Feu/session-abc",
			wantSpanFairnessID: "tenant-1%2Feu/session-abc",
			wantSource:         tracing.AttributionSourceHeader,
		},
		{
			name: "tenant fairness ID containing a percent sign is escaped when composing",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			fairnessIDHeader:       "tenant-1%2F",
			composeFairnessIDs:     true,
			requestHeaderPlugin: &mockRequestHeaderPlugin{
				name:           "agent-identity",
				attributeKey:   agentidentity.AgentIdentityKey,
				attributeValue: "session-abc",
			},
			wantFairnessID:     "tenant-1%252F/session-abc",
			wantSpanFairnessID: "tenant-1%252F/session-abc",
			wantSource:         tracing.AttributionSourceHeader,
		},
		{
			name: "header-only tenant fairness ID is escaped when composing",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			fairnessIDHeader:       "tenant-1/eu",
			composeFairnessIDs:     true,
			wantFairnessID:         "tenant-1%2Feu",
			wantSpanFairnessID:     "tenant-1%2Feu",
			wantSource:             tracing.AttributionSourceHeader,
		},
		{
			name: "header-only tenant fairness ID is sent verbatim when composition is disabled",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			fairnessIDHeader:       "tenant-1/eu",
			wantFairnessID:         "tenant-1/eu",
			wantSpanFairnessID:     "tenant-1/eu",
			wantSource:             tracing.AttributionSourceHeader,
		},
		{
			name: "agent identity containing the separator is composed",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			fairnessIDHeader:       "tenant-1",
			composeFairnessIDs:     true,
			requestHeaderPlugin: &mockRequestHeaderPlugin{
				name:           "agent-identity",
				attributeKey:   agentidentity.AgentIdentityKey,
				attributeValue: "org/session-abc",
			},
			wantFairnessID:     "tenant-1/org/session-abc",
			wantSpanFairnessID: "tenant-1/org/session-abc",
			wantSource:         tracing.AttributionSourceHeader,
		},
		{
			name: "empty agent-identity attribute composes the escaped tenant alone",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			fairnessIDHeader:       "tenant-1/eu",
			composeFairnessIDs:     true,
			requestHeaderPlugin: &mockRequestHeaderPlugin{
				name:           "agent-identity",
				attributeKey:   agentidentity.AgentIdentityKey,
				attributeValue: "",
			},
			wantFairnessID:     "tenant-1%2Feu",
			wantSpanFairnessID: "tenant-1%2Feu",
			wantSource:         tracing.AttributionSourceHeader,
		},
		{
			name: "fairness header and derived-root attribute compose into a tenant-prefixed fairness ID",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			fairnessIDHeader:       "tenant-1",
			composeFairnessIDs:     true,
			requestHeaderPlugin: &mockRequestHeaderPlugin{
				name:           "agent-lineage",
				attributeKey:   agentlineage.DerivedRootKey,
				attributeValue: "root-abc",
			},
			wantFairnessID:     "tenant-1/root-abc",
			wantSpanFairnessID: "tenant-1/root-abc",
			wantSource:         tracing.AttributionSourceHeader,
		},
		{
			name: "derived root wins over agent identity when composing",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			fairnessIDHeader:       "tenant-1",
			composeFairnessIDs:     true,
			requestHeaderPlugin: &mockRequestHeaderPlugin{
				// A distinct mock name: the scope-spec registry caches a
				// plugin's declarations per typed name, and this case's mock
				// produces one more key than the other agent-lineage mocks.
				name:           "agent-lineage-precedence",
				attributeKey:   agentlineage.DerivedRootKey,
				attributeValue: "root-abc",
				extraProduces:  []fwkplugin.DataKey{agentidentity.AgentIdentityKey},
				modifyFn: func(req *fwksched.InferenceRequest) {
					req.PutAttribute(agentidentity.AgentIdentityKey, "session-xyz")
				},
			},
			wantFairnessID:     "tenant-1/root-abc",
			wantSpanFairnessID: "tenant-1/root-abc",
			wantSource:         tracing.AttributionSourceHeader,
		},
		{
			name: "derived root without fairness header composes onto the default tenant",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			composeFairnessIDs:     true,
			requestHeaderPlugin: &mockRequestHeaderPlugin{
				name:           "agent-lineage",
				attributeKey:   agentlineage.DerivedRootKey,
				attributeValue: "root-abc",
			},
			wantFairnessID:     "default-tenant/root-abc",
			wantSpanFairnessID: "default-tenant/root-abc",
			wantSource:         tracing.AttributionSourceDerivedRoot,
		},
		{
			name: "derived root without fairness header keys the flow on the root when composition is disabled",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			requestHeaderPlugin: &mockRequestHeaderPlugin{
				name:           "agent-lineage",
				attributeKey:   agentlineage.DerivedRootKey,
				attributeValue: "root-abc",
			},
			wantFairnessID:     "root-abc",
			wantSpanFairnessID: "root-abc",
			wantSource:         tracing.AttributionSourceDerivedRoot,
		},
		{
			name: "derived root does not override the fairness header when composition is disabled",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			fairnessIDHeader:       "tenant-1",
			requestHeaderPlugin: &mockRequestHeaderPlugin{
				name:           "agent-lineage",
				attributeKey:   agentlineage.DerivedRootKey,
				attributeValue: "root-abc",
			},
			wantFairnessID:     "tenant-1",
			wantSpanFairnessID: "tenant-1",
			wantSource:         tracing.AttributionSourceHeader,
		},
		{
			name: "resolved band overrides the seeded priority at admission",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			requestHeaderPlugin: &mockRequestHeaderPlugin{
				// A distinct mock name: the scope-spec registry caches a
				// plugin's declarations per typed name, and this case's mock
				// produces one more key than the other agent-lineage mocks.
				name:           "agent-lineage-band",
				attributeKey:   agentlineage.DerivedRootKey,
				attributeValue: "root-abc",
				extraProduces:  []fwkplugin.DataKey{agentlineage.ResolvedBandKey},
				modifyFn: func(req *fwksched.InferenceRequest) {
					req.PutAttribute(agentlineage.ResolvedBandKey, 5)
				},
			},
			wantFairnessID:     "root-abc",
			wantSpanFairnessID: "root-abc",
			wantSource:         tracing.AttributionSourceDerivedRoot,
			wantAdmitPriority:  ptr.To(5),
		},
		{
			name: "seeded priority passes through when no resolved band is published",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			wantAdmitPriority:      ptr.To(2),
		},
		{
			name: "propagated body priority carries the resolved band",
			reqBodyMap: map[string]any{
				"model":    model,
				"prompt":   "critical prompt",
				"priority": float64(100),
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			parser:                 newOpenAIParserWithPriorityPropagation(t),
			propagatePriority:      true,
			inferenceObjectiveName: objectiveName,
			requestHeaderPlugin: &mockRequestHeaderPlugin{
				name:           "agent-lineage-band",
				attributeKey:   agentlineage.DerivedRootKey,
				attributeValue: "root-abc",
				extraProduces:  []fwkplugin.DataKey{agentlineage.ResolvedBandKey},
				modifyFn: func(req *fwksched.InferenceRequest) {
					req.PutAttribute(agentlineage.ResolvedBandKey, 5)
				},
			},
			wantMutatedBody: map[string]any{
				"model":    model,
				"prompt":   "critical prompt",
				"priority": float64(5),
			},
			wantAdmitPriority: ptr.To(5),
		},
		{
			name: "lineage child without an explicit objective inherits the parent band",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			fairnessIDHeader:       "tenant-1",
			requestHeaders: map[string]string{
				agentidentity.OpenCodeOwnSessionHeader: "S1",
				agentidentity.ParentSessionHeader:      "R",
			},
			requestHeaderPlugin: realLineage,
			wantFairnessID:      "tenant-1",
			wantAdmitPriority:   ptr.To(5),
		},
		{
			name: "lineage child with an explicit lower objective keeps it",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: "ioFoodReviewZero",
			fairnessIDHeader:       "tenant-1",
			requestHeaders: map[string]string{
				agentidentity.OpenCodeOwnSessionHeader: "S2",
				agentidentity.ParentSessionHeader:      "R",
				metadata.ObjectiveKey:                  "ioFoodReviewZero",
			},
			requestHeaderPlugin: realLineage,
			wantFairnessID:      "tenant-1",
			wantAdmitPriority:   ptr.To(0),
		},
		{
			name: "a declared priority caps a higher resolved band",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			requestHeaderPlugin: &mockRequestHeaderPlugin{
				name:           "qos-contract-band",
				attributeKey:   fwkrh.PriorityKey,
				attributeValue: 0,
				extraProduces:  []fwkplugin.DataKey{agentlineage.ResolvedBandKey},
				modifyFn: func(req *fwksched.InferenceRequest) {
					req.PutAttribute(agentlineage.ResolvedBandKey, 5)
				},
			},
			wantAdmitPriority: ptr.To(0),
		},
		// The band is below the declared priority, so this case yields 0 with or without
		// the cap and stays green if the cap is removed. It guards against the cap
		// using max instead of min; the two neighboring cases detect a revert.
		{
			name: "a resolved band lowers a declared priority",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			requestHeaderPlugin: &mockRequestHeaderPlugin{
				name:           "qos-contract-band-high",
				attributeKey:   fwkrh.PriorityKey,
				attributeValue: 5,
				extraProduces:  []fwkplugin.DataKey{agentlineage.ResolvedBandKey},
				modifyFn: func(req *fwksched.InferenceRequest) {
					req.PutAttribute(agentlineage.ResolvedBandKey, 0)
				},
			},
			wantAdmitPriority: ptr.To(0),
		},
		{
			name: "a declared priority holds against lineage band inheritance",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			fairnessIDHeader:       "tenant-1",
			requestHeaders: map[string]string{
				agentidentity.OpenCodeOwnSessionHeader: "S3",
				agentidentity.ParentSessionHeader:      "R",
			},
			// A qos-contract downgrade runs before agent-lineage, which would
			// otherwise inherit the parent's higher band for this stamped child.
			requestHeaderPlugin: &mockRequestHeaderPlugin{
				name:           "qos-contract-down",
				attributeKey:   fwkrh.PriorityKey,
				attributeValue: 0,
				extraProduces:  []fwkplugin.DataKey{fwkrh.TenantKey},
			},
			extraRequestHeaderPlugins: []fwkrh.RequestHeaderProcessor{realLineage},
			wantFairnessID:            "tenant-1",
			wantAdmitPriority:         ptr.To(0),
		},
		{
			name: "successful request with preRequest plugin adding key",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "original prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			wantReqCtx: &RequestContext{
				ObjectiveKey:    objectiveName,
				TargetModelName: model,
				TargetPod: &fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "pod1"},
					Address:     "192.168.1.100",
					Port:        "8000",
					MetricsHost: "192.168.1.100:8000",
				},
				TargetEndpoint: "192.168.1.100:8000,192.168.2.100:8000,192.168.4.100:8000",
			},
			wantMutatedBody: map[string]any{
				"model":   model,
				"prompt":  "original prompt",
				"new_key": "new_value",
			},
			inferenceObjectiveName: objectiveName,
			preRequestPlugins: []*mockPreRequestPlugin{{
				name: "test-pre-request-plugin",
				modifyFn: func(request *fwksched.InferenceRequest) {
					request.Body.MutatePayloadMap(func(m fwkrequest.PayloadMap) {
						m["new_key"] = "new_value"
					})
				},
			}},
		},
		{
			name: "preRequest plugin returns typed error surfaces as its status code",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			preRequestPlugins: []*mockPreRequestPlugin{{
				name: "failing-pre-request-plugin",
				err:  errcommon.Error{Code: errcommon.PreconditionFailed, Msg: "plugin rejected request"},
			}},
			wantErrCode: errcommon.PreconditionFailed,
		},
		{
			name: "preRequest plugin returns untyped error collapses to Internal",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			preRequestPlugins: []*mockPreRequestPlugin{{
				name: "failing-untyped-pre-request-plugin",
				err:  errors.New("plugin exploded"),
			}},
			wantErrCode: errcommon.Internal,
		},
		{
			name: "multiple typed preRequest plugin failures collapse to Internal",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			preRequestPlugins: []*mockPreRequestPlugin{
				{
					name: "failing-typed-a",
					err:  errcommon.Error{Code: errcommon.PreconditionFailed, Msg: "a rejected"},
				},
				{
					name: "failing-typed-b",
					err:  errcommon.Error{Code: errcommon.BadRequest, Msg: "b rejected"},
				},
			},
			wantErrCode: errcommon.Internal,
		},
		{
			name: "mixed typed and untyped preRequest failures collapse to Internal",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			preRequestPlugins: []*mockPreRequestPlugin{
				{
					name: "failing-typed",
					err:  errcommon.Error{Code: errcommon.PreconditionFailed, Msg: "typed rejected"},
				},
				{
					name: "failing-untyped",
					err:  errors.New("untyped exploded"),
				},
			},
			wantErrCode: errcommon.Internal,
		},
		{
			name: "successful request with model rewrite",
			reqBodyMap: map[string]any{
				"model":  modelToBeRewritten,
				"prompt": "some prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			wantReqCtx: &RequestContext{
				ObjectiveKey:    model,
				TargetModelName: modelRewritten,
				TargetPod: &fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "pod1"},
					Address:     "192.168.1.100",
					Port:        "8000",
					MetricsHost: "192.168.1.100:8000",
				},
				TargetEndpoint: "192.168.1.100:8000,192.168.2.100:8000,192.168.4.100:8000",
			},
			wantMutatedBody: map[string]any{
				"model":  modelRewritten,
				"prompt": "some prompt",
			},
			inferenceObjectiveName: model,
			rewrites:               []*v1alpha2.InferenceModelRewrite{rewrite},
		}, {
			name: "successful chat completions request",
			reqBodyMap: map[string]any{
				"model": model,
				"messages": []any{
					map[string]any{
						"role":    "user",
						"content": "critical prompt",
					},
				},
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			wantReqCtx: &RequestContext{
				TargetModelName: model,
				TargetPod: &fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "pod1"},
					Address:     "192.168.1.100",
					Port:        "8000",
					MetricsHost: "192.168.1.100:8000",
				},
				TargetEndpoint: "192.168.1.100:8000,192.168.2.100:8000,192.168.4.100:8000",
			},
			wantMutatedBody: map[string]any{
				"model": model,
				"messages": []any{
					map[string]any{
						"role":    "user",
						"content": "critical prompt",
					},
				},
			},
			targetModelName: model,
		},
		{
			name: "successful chat completions request with DataProducer plugins",
			reqBodyMap: map[string]any{
				"model": model,
				"messages": []any{
					map[string]any{
						"role":    "user",
						"content": "critical prompt",
					},
				},
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
				m.dataProduced = true
			},
			wantReqCtx: &RequestContext{
				TargetModelName: model,
				TargetPod: &fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "pod1"},
					Address:     "192.168.1.100",
					Port:        "8000",
					MetricsHost: "192.168.1.100:8000",
				},
				TargetEndpoint: "192.168.1.100:8000,192.168.2.100:8000,192.168.4.100:8000",
			},
			wantMutatedBody: map[string]any{
				"model": model,
				"messages": []any{
					map[string]any{
						"role":    "user",
						"content": "critical prompt",
					},
				},
			},
			targetModelName:    model,
			dataProducerPlugin: newMockDataProducerPlugin("test-plugin"),
		},
		{
			name: "successful chat completions request with admit request plugins",
			reqBodyMap: map[string]any{
				"model": model,
				"messages": []any{
					map[string]any{
						"role":    "user",
						"content": "critical prompt",
					},
				},
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			wantReqCtx: &RequestContext{
				TargetModelName: model,
				TargetPod: &fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "pod1"},
					Address:     "192.168.1.100",
					Port:        "8000",
					MetricsHost: "192.168.1.100:8000",
				},
				TargetEndpoint: "192.168.1.100:8000,192.168.2.100:8000,192.168.4.100:8000",
			},
			wantMutatedBody: map[string]any{
				"model": model,
				"messages": []any{
					map[string]any{
						"role":    "user",
						"content": "critical prompt",
					},
				},
			},
			targetModelName:         model,
			admitRequestDenialError: nil,
		},
		{
			name: "denied request by admit request plugin",
			reqBodyMap: map[string]any{
				"model": model,
				"messages": []any{
					map[string]any{
						"role":    "user",
						"content": "critical prompt",
					},
				},
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			wantMutatedBody: map[string]any{
				"model": model,
				"messages": []any{
					map[string]any{
						"role":    "user",
						"content": "critical prompt",
					},
				},
			},
			targetModelName:         model,
			admitRequestDenialError: errors.New("denied by admit plugin"),
			wantErrCode:             errcommon.Internal,
		},
		{
			name: "typed denial by admit request plugin surfaces as its status code and drop reason",
			reqBodyMap: map[string]any{
				"model": model,
				"messages": []any{
					map[string]any{
						"role":    "user",
						"content": "critical prompt",
					},
				},
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			wantMutatedBody: map[string]any{
				"model": model,
				"messages": []any{
					map[string]any{
						"role":    "user",
						"content": "critical prompt",
					},
				},
			},
			targetModelName: model,
			admitRequestDenialError: errcommon.Error{
				Code:    errcommon.ResourceExhausted,
				Msg:     "shed: pool near saturation",
				Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonSaturated)},
			},
			wantErrCode:       errcommon.ResourceExhausted,
			wantDroppedReason: string(errcommon.RequestDroppedReasonSaturated),
		},
		{
			name: "wrapped typed denial by admit request plugin keeps its status code",
			reqBodyMap: map[string]any{
				"model": model,
				"messages": []any{
					map[string]any{
						"role":    "user",
						"content": "critical prompt",
					},
				},
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			wantMutatedBody: map[string]any{
				"model": model,
				"messages": []any{
					map[string]any{
						"role":    "user",
						"content": "critical prompt",
					},
				},
			},
			targetModelName: model,
			admitRequestDenialError: fmt.Errorf("admitter wrapped: %w",
				errcommon.Error{Code: errcommon.ServiceUnavailable, Msg: "shed"}),
			wantErrCode: errcommon.ServiceUnavailable,
		},
		{
			name: "successful chat completions request with multiple messages",
			reqBodyMap: map[string]any{
				"model": model,
				"messages": []any{
					map[string]any{
						"role":    "developer",
						"content": "You are a helpful assistant.",
					},
					map[string]any{
						"role":    "user",
						"content": "Hello!",
					},
				},
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			wantReqCtx: &RequestContext{
				ObjectiveKey:    objectiveName,
				TargetModelName: model,
				TargetPod: &fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "pod1"},
					Address:     "192.168.1.100",
					Port:        "8000",
					MetricsHost: "192.168.1.100:8000",
				},
				TargetEndpoint: "192.168.1.100:8000,192.168.2.100:8000,192.168.4.100:8000",
			},
			inferenceObjectiveName: objectiveName,
		}, {
			name: "successful request with target model resolution",
			reqBodyMap: map[string]any{
				"model":  modelWithResolvedTarget,
				"prompt": "prompt for target resolution",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: "resolved-target-model-A",
			wantReqCtx: &RequestContext{
				ObjectiveKey:    objectiveNameResolve,
				TargetModelName: "resolved-target-model-A",
				TargetPod: &fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "pod1"},
					Address:     "192.168.1.100",
					Port:        "8000",
					MetricsHost: "192.168.1.100:8000",
				},
				TargetEndpoint: "192.168.1.100:8000,192.168.2.100:8000,192.168.4.100:8000",
			},
			wantMutatedBody: map[string]any{
				"model":  "resolved-target-model-A",
				"prompt": "prompt for target resolution",
			},
			inferenceObjectiveName: objectiveNameResolve,
		},
		{
			name: "nonexistent target defined, use default inference model",
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: "food-review-1",
			wantReqCtx: &RequestContext{
				ObjectiveKey:    "food-review-1",
				TargetModelName: "food-review-1",
				TargetPod: &fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "pod1"},
					Address:     "192.168.1.100",
					Port:        "8000",
					MetricsHost: "192.168.1.100:8000",
				},
				TargetEndpoint: "192.168.1.100:8000,192.168.2.100:8000,192.168.4.100:8000",
			},
			wantMutatedBody: map[string]any{
				"model":  "food-review-1",
				"prompt": "test prompt",
			},
			reqBodyMap: map[string]any{
				"model":  "food-review-1",
				"prompt": "test prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			inferenceObjectiveName:  "food-review-1",
			wantRawBodyUnchanged:    true,
		},
		{
			name: "request rejected by admission controller",
			reqBodyMap: map[string]any{
				"model":  modelSheddable,
				"prompt": "sheddable prompt",
			},
			inferenceObjectiveName:  objectiveNameSheddable,
			mockAdmissionController: &mockAdmissionController{admitErr: errcommon.Error{Code: errcommon.ResourceExhausted, Msg: "simulated admission rejection"}},
			wantErrCode:             errcommon.ResourceExhausted,
			wantSource:              tracing.AttributionSourceDefault,
		},
		{
			name:                    "model not found, expect err",
			reqBodyMap:              map[string]any{"prompt": "p"},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			wantErrCode:             errcommon.BadRequest,
			wantSource:              tracing.AttributionSourceDefault,
		},
		{
			name:                    "native SGLang text without model",
			reqBodyMap:              map[string]any{"text": "Hello"},
			requestPath:             "/generate",
			parser:                  sglanghttp.NewSGLangHTTPParser(),
			mockAdmissionController: &mockAdmissionController{},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			wantReqCtx: &RequestContext{
				TargetPod: &fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "pod1"},
					Address:     "192.168.1.100",
					Port:        "8000",
					MetricsHost: "192.168.1.100:8000",
				},
				TargetEndpoint: "192.168.1.100:8000,192.168.2.100:8000,192.168.4.100:8000",
			},
			wantRawBodyUnchanged: true,
		},
		{
			name:                    "native SGLang input_ids without model",
			reqBodyMap:              map[string]any{"input_ids": []int{1, 2, 3}},
			requestPath:             "/generate",
			parser:                  sglanghttp.NewSGLangHTTPParser(),
			mockAdmissionController: &mockAdmissionController{},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			wantReqCtx: &RequestContext{
				TargetPod: &fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "pod1"},
					Address:     "192.168.1.100",
					Port:        "8000",
					MetricsHost: "192.168.1.100:8000",
				},
				TargetEndpoint: "192.168.1.100:8000,192.168.2.100:8000,192.168.4.100:8000",
			},
			wantRawBodyUnchanged: true,
		},
		{
			name:                    "native vLLM token_ids without model",
			reqBodyMap:              map[string]any{"token_ids": []int{1, 2, 3}},
			requestPath:             "/inference/v1/generate",
			parser:                  vllmhttp.NewVllmHTTPParser(),
			mockAdmissionController: &mockAdmissionController{},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			wantReqCtx: &RequestContext{
				TargetPod: &fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "pod1"},
					Address:     "192.168.1.100",
					Port:        "8000",
					MetricsHost: "192.168.1.100:8000",
				},
				TargetEndpoint: "192.168.1.100:8000,192.168.2.100:8000,192.168.4.100:8000",
			},
			wantRawBodyUnchanged: true,
		},
		{
			name:                    "native SGLang missing model resolved by generic rewrite",
			reqBodyMap:              map[string]any{"text": "Hello"},
			requestPath:             "/generate",
			parser:                  sglanghttp.NewSGLangHTTPParser(),
			mockAdmissionController: &mockAdmissionController{},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			wantReqCtx: &RequestContext{
				TargetModelName: genericRewriteTarget,
				TargetPod: &fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "pod1"},
					Address:     "192.168.1.100",
					Port:        "8000",
					MetricsHost: "192.168.1.100:8000",
				},
				TargetEndpoint: "192.168.1.100:8000,192.168.2.100:8000,192.168.4.100:8000",
			},
			wantMutatedBody: map[string]any{
				"model": genericRewriteTarget,
				"text":  "Hello",
			},
			rewrites: []*v1alpha2.InferenceModelRewrite{genericRewrite},
		},
		{
			name:                    "native SGLang batched text without model",
			reqBodyMap:              map[string]any{"text": []any{"one", "two"}},
			requestPath:             "/generate",
			parser:                  sglanghttp.NewSGLangHTTPParser(),
			mockAdmissionController: &mockAdmissionController{},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			wantReqCtx: &RequestContext{
				TargetPod: &fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "pod1"},
					Address:     "192.168.1.100",
					Port:        "8000",
					MetricsHost: "192.168.1.100:8000",
				},
				TargetEndpoint: "192.168.1.100:8000,192.168.2.100:8000,192.168.4.100:8000",
			},
			wantRawBodyUnchanged: true,
		},
		{
			name:                    "native SGLang batched text resolved by generic rewrite",
			reqBodyMap:              map[string]any{"text": []any{"one", "two"}},
			requestPath:             "/generate",
			parser:                  sglanghttp.NewSGLangHTTPParser(),
			mockAdmissionController: &mockAdmissionController{},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			wantReqCtx: &RequestContext{
				TargetModelName: genericRewriteTarget,
				TargetPod: &fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "pod1"},
					Address:     "192.168.1.100",
					Port:        "8000",
					MetricsHost: "192.168.1.100:8000",
				},
				TargetEndpoint: "192.168.1.100:8000,192.168.2.100:8000,192.168.4.100:8000",
			},
			wantMutatedBody: map[string]any{
				"model": genericRewriteTarget,
				"text":  []any{"one", "two"},
			},
			rewrites: []*v1alpha2.InferenceModelRewrite{genericRewrite},
		},
		{
			name: "native SGLang batched input_ids with priority propagation",
			reqBodyMap: map[string]any{
				"model":     model,
				"input_ids": []any{[]any{1, 2}, []any{3}},
				"priority":  float64(100),
			},
			requestPath:             "/generate",
			parser:                  sglanghttp.NewSGLangHTTPParser(),
			mockAdmissionController: &mockAdmissionController{},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			propagatePriority:      true,
			wantReqCtx: &RequestContext{
				ObjectiveKey:    objectiveName,
				TargetModelName: model,
				TargetPod: &fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "pod1"},
					Address:     "192.168.1.100",
					Port:        "8000",
					MetricsHost: "192.168.1.100:8000",
				},
				TargetEndpoint: "192.168.1.100:8000,192.168.2.100:8000,192.168.4.100:8000",
			},
			wantMutatedBody: map[string]any{
				"model":     model,
				"input_ids": []any{[]any{float64(1), float64(2)}, []any{float64(3)}},
				"priority":  float64(2),
			},
			inferenceObjectiveName: objectiveName,
		},
		{
			name:                    "missing model field resolved by generic rewrite",
			reqBodyMap:              map[string]any{"prompt": "p"},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			wantReqCtx: &RequestContext{
				TargetModelName: genericRewriteTarget,
				TargetPod: &fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "pod1"},
					Address:     "192.168.1.100",
					Port:        "8000",
					MetricsHost: "192.168.1.100:8000",
				},
				TargetEndpoint: "192.168.1.100:8000,192.168.2.100:8000,192.168.4.100:8000",
			},
			wantMutatedBody: map[string]any{
				"model":  genericRewriteTarget,
				"prompt": "p",
			},
			rewrites: []*v1alpha2.InferenceModelRewrite{genericRewrite},
		},
		{
			name:        "prompt or messages not found, expect err",
			reqBodyMap:  map[string]any{"model": model},
			wantErrCode: errcommon.BadRequest,
		},
		{
			name: "empty messages, expect err",
			reqBodyMap: map[string]any{
				"model":    model,
				"messages": []any{},
			},
			wantErrCode: errcommon.BadRequest,
		},
		{
			name: "screener eliminates all candidates",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			initialTargetModelName:  model,
			inferenceObjectiveName:  objectiveName,
			screener: &mockScreener{name: "eliminate-all", screen: func([]fwksched.Endpoint) []fwksched.Endpoint {
				return nil
			}},
			wantErrCode:       errcommon.ServiceUnavailable,
			wantDroppedReason: string(errcommon.RequestDroppedReasonNoEndpoints),
		},
		{
			name: "no endpoint candidates located",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			initialTargetModelName:  model,
			inferenceObjectiveName:  objectiveName,
			emptyEndpoints:          true,
			wantErrCode:             errcommon.ServiceUnavailable,
			wantDroppedReason:       string(errcommon.RequestDroppedReasonNoEndpoints),
		},
		{
			name: "scheduler returns error",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "prompt that causes scheduler error",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleErr = errors.New("simulated scheduler failure")
			},
			wantErrCode:            errcommon.ResourceExhausted,
			inferenceObjectiveName: objectiveName,
		},
		{
			// The typed error inside a joined scheduler error, including its
			// drop-reason header, must reach the caller instead of the
			// untyped-error fallback.
			name: "scheduler returns joined error with typed capacity rejection",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "prompt that causes scheduling drain",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleErr = errors.Join(
					errors.New("failed to run scheduler profile 'default'"),
					fmt.Errorf("profile %q: %w", "default", errcommon.Error{
						Code:    errcommon.ResourceExhausted,
						Msg:     "no endpoints available for the given request",
						Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonSaturated)},
					}),
				)
			},
			wantErrCode:            errcommon.ResourceExhausted,
			wantDroppedReason:      string(errcommon.RequestDroppedReasonSaturated),
			inferenceObjectiveName: objectiveName,
		},
		{
			name: "scheduler returns nil result and nil error",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "prompt for nil,nil scheduler return",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = nil
				m.scheduleErr = nil
			},
			wantErrCode:            errcommon.Internal,
			inferenceObjectiveName: objectiveName,
		},
		{
			name: "missing priority class keeps the objective priority",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			wantFairnessID:         reqcommon.DefaultFairnessID,
			wantPriorityClass:      metadata.PriorityClassCritical,
			wantAdmitPriority:      ptr.To(2),
		},
		{
			name: "sheddable priority class moves admission onto the negative band",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			fairnessIDHeader:       "user-123",
			wantFairnessID:         "user-123",
			priorityClassHeader:    ptr.To(metadata.PriorityClassSheddable),
			wantPriorityClass:      metadata.PriorityClassSheddable,
			wantAdmitPriority:      ptr.To(sheddableAdmissionPriority),
		},
		{
			name: "critical priority class does not promote a negative objective",
			reqBodyMap: map[string]any{
				"model":  modelSheddable,
				"prompt": "sheddable prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: modelSheddable,
			inferenceObjectiveName: objectiveNameSheddable,
			fairnessIDHeader:       "user-123",
			wantFairnessID:         "user-123",
			priorityClassHeader:    ptr.To(metadata.PriorityClassCritical),
			wantPriorityClass:      metadata.PriorityClassCritical,
			wantAdmitPriority:      ptr.To(-1),
		},
		{
			name: "full pool drops a critical request that kept a negative objective",
			reqBodyMap: map[string]any{
				"model":  modelSheddable,
				"prompt": "sheddable prompt",
			},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: modelSheddable,
			inferenceObjectiveName: objectiveNameSheddable,
			wantFairnessID:         reqcommon.DefaultFairnessID,
			priorityClassHeader:    ptr.To(metadata.PriorityClassCritical),
			wantPriorityClass:      metadata.PriorityClassCritical,
			wantAdmitPriority:      ptr.To(-1),
			saturation:             ptr.To(1.0),
			wantErrCode:            errcommon.ResourceExhausted,
			wantErrSubstr:          "system saturated, sheddable request dropped",
			wantShed:               true,
		},
		{
			name: "full pool drops a sheddable priority class",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "sheddable prompt",
			},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			wantFairnessID:         reqcommon.DefaultFairnessID,
			priorityClassHeader:    ptr.To(metadata.PriorityClassSheddable),
			wantPriorityClass:      metadata.PriorityClassSheddable,
			wantAdmitPriority:      ptr.To(sheddableAdmissionPriority),
			saturation:             ptr.To(1.0),
			wantErrCode:            errcommon.ResourceExhausted,
			wantErrSubstr:          "system saturated, sheddable request dropped",
			wantShed:               true,
		},
		{
			name: "spare capacity admits a sheddable priority class",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "sheddable prompt",
			},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			wantFairnessID:         reqcommon.DefaultFairnessID,
			priorityClassHeader:    ptr.To(metadata.PriorityClassSheddable),
			wantPriorityClass:      metadata.PriorityClassSheddable,
			wantAdmitPriority:      ptr.To(sheddableAdmissionPriority),
			saturation:             ptr.To(0.0),
		},
		{
			name: "full pool still admits a critical priority class",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			wantFairnessID:         reqcommon.DefaultFairnessID,
			priorityClassHeader:    ptr.To(metadata.PriorityClassCritical),
			wantPriorityClass:      metadata.PriorityClassCritical,
			wantAdmitPriority:      ptr.To(2),
			saturation:             ptr.To(1.0),
		},
		{
			name: "flow control capacity reject of a sheddable request is a shed",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "sheddable prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: errcommon.Error{
				Code:    errcommon.ResourceExhausted,
				Msg:     "request rejected by flow control",
				Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonSaturated)},
			}},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			fairnessIDHeader:       "tenant-a",
			wantFairnessID:         "tenant-a",
			priorityClassHeader:    ptr.To(metadata.PriorityClassSheddable),
			wantPriorityClass:      metadata.PriorityClassSheddable,
			wantAdmitPriority:      ptr.To(sheddableAdmissionPriority),
			wantErrCode:            errcommon.ResourceExhausted,
			wantErrSubstr:          "request rejected by flow control",
			wantShed:               true,
		},
		{
			name: "flow control queue expiry of a sheddable request is a shed",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "sheddable prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: errcommon.Error{
				Code:    errcommon.ServiceUnavailable,
				Msg:     "request timed out in queue",
				Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonTTLExpired)},
			}},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			wantFairnessID:         reqcommon.DefaultFairnessID,
			priorityClassHeader:    ptr.To(metadata.PriorityClassSheddable),
			wantPriorityClass:      metadata.PriorityClassSheddable,
			wantAdmitPriority:      ptr.To(sheddableAdmissionPriority),
			wantErrCode:            errcommon.ServiceUnavailable,
			wantErrSubstr:          "request timed out in queue",
			wantShed:               true,
		},
		{
			name: "client disconnect of a sheddable request is not a shed",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "sheddable prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: errcommon.Error{
				Code:    errcommon.ServiceUnavailable,
				Msg:     "client disconnected",
				Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonContextCancelled)},
			}},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			wantFairnessID:         reqcommon.DefaultFairnessID,
			priorityClassHeader:    ptr.To(metadata.PriorityClassSheddable),
			wantPriorityClass:      metadata.PriorityClassSheddable,
			wantAdmitPriority:      ptr.To(sheddableAdmissionPriority),
			wantErrCode:            errcommon.ServiceUnavailable,
			wantErrSubstr:          "client disconnected",
		},
		{
			name: "flow control capacity reject of a critical request is not a priority-class shed",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: errcommon.Error{
				Code:    errcommon.ResourceExhausted,
				Msg:     "request rejected by flow control",
				Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonSaturated)},
			}},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName: model,
			inferenceObjectiveName: objectiveName,
			fairnessIDHeader:       "tenant-a",
			wantFairnessID:         "tenant-a",
			priorityClassHeader:    ptr.To(metadata.PriorityClassCritical),
			wantPriorityClass:      metadata.PriorityClassCritical,
			wantAdmitPriority:      ptr.To(2),
			wantErrCode:            errcommon.ResourceExhausted,
			wantErrSubstr:          "request rejected by flow control",
		},
		{
			name: "empty priority class is critical and invalid",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName:   model,
			inferenceObjectiveName:   objectiveName,
			wantFairnessID:           reqcommon.DefaultFairnessID,
			priorityClassHeader:      ptr.To(""),
			wantPriorityClass:        metadata.PriorityClassCritical,
			wantAdmitPriority:        ptr.To(2),
			wantUnknownPriorityClass: true,
		},
		{
			name: "unrecognized priority class is critical and does not label the raw value",
			reqBodyMap: map[string]any{
				"model":  model,
				"prompt": "critical prompt",
			},
			mockAdmissionController: &mockAdmissionController{admitErr: nil},
			schedulerMockSetup: func(m *mockScheduler) {
				m.scheduleResults = defaultSuccessfulScheduleResults
			},
			initialTargetModelName:   model,
			inferenceObjectiveName:   objectiveName,
			wantFairnessID:           reqcommon.DefaultFairnessID,
			priorityClassHeader:      ptr.To("excess"),
			wantPriorityClass:        metadata.PriorityClassCritical,
			wantAdmitPriority:        ptr.To(2),
			wantUnknownPriorityClass: true,
			unknownRawLabel:          "excess",
		},
	}

	period := time.Second
	factories := []datalayer.EndpointFactory{
		datalayer.NewTestRuntime(t, period),
	}
	for _, epf := range factories {
		// Datastore setup
		ds := datastore.NewDatastore(t.Context(), epf)
		ds.ObjectiveSet(ioFoodReview)
		ds.ObjectiveSet(ioFoodReviewResolve)
		ds.ObjectiveSet(ioFoodReviewSheddable)
		ds.ObjectiveSet(ioFoodReviewZero)
		ds.ModelRewriteSet(rewrite)

		scheme := runtime.NewScheme()
		_ = clientgoscheme.AddToScheme(scheme)
		fakeClient := fake.NewClientBuilder().WithScheme(scheme).Build()

		if err := ds.PoolSet(ctx, fakeClient, poolutil.InferencePoolToEndpointPool(pool)); err != nil {
			t.Fatalf("Error while setting inference pool: %v", err)
		}

		for i := range 5 {
			// Pod setup
			testPod := &corev1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:      fmt.Sprintf("pod%v", i+1),
					Namespace: "default",
					Labels:    map[string]string{"app": "inference"},
				},
				Status: corev1.PodStatus{
					PodIP:      fmt.Sprintf("192.168.%v.100", i+1),
					Phase:      corev1.PodRunning,
					Conditions: []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionTrue}},
				},
			}
			_ = ds.PodUpdateOrAddIfNotExist(ctx, testPod)
		}

		for _, test := range tests {
			t.Run(test.name, func(t *testing.T) {
				mockSched := &mockScheduler{}
				if test.schedulerMockSetup != nil {
					test.schedulerMockSetup(mockSched)
				}
				config := NewConfig()
				if test.dataProducerPlugin != nil {
					datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{test.dataProducerPlugin})
					config = config.WithDataProducerPlugins(test.dataProducerPlugin)
				}
				var recorder *tracetest.SpanRecorder
				if test.wantSource != "" || test.wantAdmitPriority != nil || test.wantPriorityClass != "" {
					recorder = tracetest.NewSpanRecorder()
					previousProvider := otel.GetTracerProvider()
					provider := sdktrace.NewTracerProvider(
						sdktrace.WithSpanProcessor(tracing.NewRequestAttributionProcessor()),
						sdktrace.WithSpanProcessor(recorder),
					)
					otel.SetTracerProvider(provider)
					t.Cleanup(func() { otel.SetTracerProvider(previousProvider); _ = provider.Shutdown(context.Background()) })
				}
				if test.screener != nil {
					config = config.WithScreeners(test.screener)
				}
				if len(test.preRequestPlugins) > 0 {
					plugins := make([]fwkrh.PreRequest, len(test.preRequestPlugins))
					for i, p := range test.preRequestPlugins {
						plugins[i] = p
					}
					config = config.WithPreRequestPlugins(plugins...)
				}
				if len(test.extraRequestHeaderPlugins) > 0 || test.requestHeaderPlugin != nil {
					plugins := make([]fwkrh.RequestHeaderProcessor, 0, 1+len(test.extraRequestHeaderPlugins))
					if test.requestHeaderPlugin != nil {
						plugins = append(plugins, test.requestHeaderPlugin)
					}
					plugins = append(plugins, test.extraRequestHeaderPlugins...)
					config = config.WithRequestHeaderPlugins(plugins...)
				}
				config = config.WithAdmissionPlugins(newMockAdmissionPlugin("test-admit-plugin", test.admitRequestDenialError))
				if test.propagatePriority {
					config = config.WithPropagatePriority(true)
				}
				if test.composeFairnessIDs {
					config = config.WithComposeFairnessIDs(true)
				}
				if test.requestStreamUsage {
					config = config.WithRequestStreamUsage(true)
				}

				endpointCandidates := NewDatastoreEndpointCandidates(ds)
				admissionController := AdmissionController(test.mockAdmissionController)
				if test.saturation != nil {
					saturation := *test.saturation
					admissionController = NewLegacyAdmissionController(&mockSaturationDetector{
						SaturationFunc: func(context.Context, []fwkdl.Endpoint) float64 { return saturation },
					}, endpointCandidates)
				}
				director := NewDirectorWithConfig(ds, mockSched, admissionController, endpointCandidates, config, "")
				if test.emptyEndpoints {
					director.endpointCandidates = &fccontractmocks.MockEndpointCandidates{}
				}
				if len(test.rewrites) > 0 {
					mockDs := &mockDatastore{
						pods:     ds.PodList(datastore.AllPodsPredicate),
						rewrites: test.rewrites,
					}
					director.datastore = mockDs
					director.endpointCandidates = NewDatastoreEndpointCandidates(mockDs)
				}

				reqCtx := &RequestContext{
					EmitEndpointScores: test.emitEndpointScores,
					Request: &Request{
						ID: "epp-req-id-" + test.name,
						Headers: map[string]string{
							reqcommon.RequestIDHeaderKey: "test-req-id-" + test.name, // Ensure a default request ID
						},
					},
					ObjectiveKey:    test.inferenceObjectiveName,
					TargetModelName: test.initialTargetModelName,
				}
				reqCtx.RequestReceivedTimestamp = time.Unix(100, 0)
				var err error
				reqCtx.Request.RawBody, err = json.Marshal(test.reqBodyMap)
				if err != nil {
					t.Fatalf("Error parsing the reqBodyMap, err is %v", err)
				}
				originalRawBody := append([]byte(nil), reqCtx.Request.RawBody...)

				// Add appropriate path header based on request body content for path-based API detection
				if test.requestPath != "" {
					reqCtx.Request.Headers[":path"] = test.requestPath
				} else if _, hasPrompt := test.reqBodyMap["prompt"]; hasPrompt {
					reqCtx.Request.Headers[":path"] = "/v1/completions"
				} else if _, hasMessages := test.reqBodyMap["messages"]; hasMessages {
					reqCtx.Request.Headers[":path"] = "/v1/chat/completions"
				} else if _, hasQuestions := test.reqBodyMap["questions"]; hasQuestions {
					reqCtx.Request.Headers[":path"] = "/v1/decisions"
				}

				for key, value := range test.requestHeaders {
					reqCtx.Request.Headers[key] = value
				}
				if test.fairnessIDHeader != "" {
					reqCtx.Request.Headers[metadata.FlowFairnessIDKey] = test.fairnessIDHeader
				}
				if test.priorityClassHeader != nil {
					reqCtx.Request.Headers[metadata.PriorityClassKey] = *test.priorityClassHeader
				}
				var beforeClass, beforeUnknown, beforeRaw, beforeShed float64
				shedFairnessID := test.wantFairnessID
				if shedFairnessID == "" {
					shedFairnessID = reqcommon.DefaultFairnessID
				}
				if test.wantPriorityClass != "" {
					beforeClass = promtestutil.ToFloat64(metrics.LlmdPriorityClassRequestsTotal.WithLabelValues(test.wantPriorityClass, shedFairnessID))
					beforeUnknown = promtestutil.ToFloat64(metrics.LlmdPriorityClassUnknownTotal.WithLabelValues(metrics.PriorityClassUnknownReasonInvalid))
					beforeShed = promtestutil.ToFloat64(metrics.LlmdPriorityClassShedTotal.WithLabelValues(test.wantPriorityClass, shedFairnessID))
					if test.unknownRawLabel != "" {
						beforeRaw = promtestutil.ToFloat64(metrics.LlmdPriorityClassUnknownTotal.WithLabelValues(test.unknownRawLabel))
					}
				}

				reqCtx.Parser = test.parser
				if reqCtx.Parser == nil {
					reqCtx.Parser = openai.NewOpenAIParser()
				}
				parseResult, parseErr := reqCtx.Parser.ParseRequest(ctx, reqCtx.Request.RawBody, reqCtx.Request.Headers)
				var returnedReqCtx *RequestContext
				if parseErr != nil {
					err = errcommon.Error{Code: errcommon.BadRequest, Msg: parseErr.Error()}
				} else {
					// Production begins attribution at ext_proc ingress before calling the Director.
					reqTraceCtx := tracing.BeginRequestAttribution(ctx, test.fairnessIDHeader)
					returnedReqCtx, err = director.HandleRequest(reqTraceCtx, reqCtx, parseResult.Body)
				}
				if parseErr == nil && (test.wantSource != "" || test.wantAdmitPriority != nil || test.wantPriorityClass != "") {
					wantID := test.wantSpanFairnessID
					if wantID == "" {
						wantID = reqcommon.DefaultFairnessID
					}
					found := false
					for _, span := range recorder.Ended() {
						if span.Name() != "request_orchestration" {
							continue
						}
						found = true
						attrs := attribute.NewSet(span.Attributes()...)
						if test.wantSource != "" {
							id, hasID := attrs.Value(semconv.LLMDEPPFairnessIDKey)
							source, hasSource := attrs.Value(semconv.LLMDEPPFairnessSourceKey)
							require.True(t, hasID && hasSource, "attribution must be paired")
							assert.Equal(t, wantID, id.AsString())
							assert.Equal(t, test.wantSource, source.AsString())
						}
						if test.wantAdmitPriority != nil {
							priority, hasPriority := attrs.Value(attribute.Key("request_prio"))
							require.True(t, hasPriority, "request_prio attribute must be set")
							assert.Equal(t, int64(*test.wantAdmitPriority), priority.AsInt64(), "request_prio attribute mismatch")
						}
						if test.wantPriorityClass != "" {
							classAttr, hasClass := attrs.Value(attribute.Key("llm_d.epp.priority_class"))
							require.True(t, hasClass, "span should carry llm_d.epp.priority_class")
							assert.Equal(t, test.wantPriorityClass, classAttr.AsString())
						}
					}
					require.True(t, found, "request orchestration span must exist")
				}

				if test.wantPriorityClass != "" {
					require.NotNil(t, returnedReqCtx)
					assert.Equal(t, test.wantPriorityClass, returnedReqCtx.PriorityClass)
					if returnedReqCtx.SchedulingRequest != nil {
						assert.Equal(t, test.wantPriorityClass, returnedReqCtx.SchedulingRequest.PriorityClass)
					}
					if test.wantAdmitPriority != nil {
						assert.Equal(t, *test.wantAdmitPriority, returnedReqCtx.Priority)
					}
					wantShed := beforeShed
					if test.wantShed {
						wantShed++
					}
					assert.Equal(t, wantShed, promtestutil.ToFloat64(metrics.LlmdPriorityClassShedTotal.WithLabelValues(test.wantPriorityClass, shedFairnessID)))
					assert.Equal(t, beforeClass+1, promtestutil.ToFloat64(metrics.LlmdPriorityClassRequestsTotal.WithLabelValues(test.wantPriorityClass, shedFairnessID)))
					unknownAfter := promtestutil.ToFloat64(metrics.LlmdPriorityClassUnknownTotal.WithLabelValues(metrics.PriorityClassUnknownReasonInvalid))
					if test.wantUnknownPriorityClass {
						assert.Equal(t, beforeUnknown+1, unknownAfter)
					} else {
						assert.Equal(t, beforeUnknown, unknownAfter)
					}
					if test.unknownRawLabel != "" {
						assert.Equal(t, beforeRaw, promtestutil.ToFloat64(metrics.LlmdPriorityClassUnknownTotal.WithLabelValues(test.unknownRawLabel)))
					}
				}

				if test.wantErrCode != "" {
					assert.Error(t, err, "HandleRequest() should have returned an error")
					var e errcommon.Error
					if assert.ErrorAs(t, err, &e, "Error should be of type errcommon.Error") {
						assert.Equal(t, test.wantErrCode, e.Code, "Error code mismatch")
						if test.wantDroppedReason != "" {
							assert.Equal(t, test.wantDroppedReason, e.Headers[errcommon.RequestDroppedReasonHeaderKey], "drop-reason header mismatch")
						}
						if test.wantErrSubstr != "" {
							assert.Contains(t, e.Msg, test.wantErrSubstr, "Error message mismatch")
						}
					}
					return
				}

				assert.NoError(t, err, "HandleRequest() returned unexpected error")
				if returnedReqCtx.SchedulingRequest != nil {
					assert.Equal(t, reqCtx.Request.ID, returnedReqCtx.SchedulingRequest.RequestID,
						"SchedulingRequest.RequestID should be the EPP request ID, not the x-request-id header")
					assert.Equal(t, time.Unix(100, 0), returnedReqCtx.SchedulingRequest.ReceivedTimestamp)
				}

				if test.wantReqCtx != nil {
					require.NotNil(t, returnedReqCtx.SchedulingRequest)
					assert.Equal(t, test.wantReqCtx.TargetModelName, returnedReqCtx.SchedulingRequest.TargetModel)
					assert.Equal(t, test.wantReqCtx.ObjectiveKey, returnedReqCtx.ObjectiveKey, "reqCtx.Model mismatch")
					assert.Equal(t, test.wantReqCtx.TargetModelName, returnedReqCtx.TargetModelName,
						"reqCtx.ResolvedTargetModel mismatch")
					if diff := cmp.Diff(test.wantReqCtx.TargetPod, returnedReqCtx.TargetPod, cmpopts.EquateEmpty()); diff != "" {
						t.Errorf("reqCtx.TargetPod mismatch (-want +got):\n%s", diff)
					}
					assert.Equal(t, test.wantReqCtx.TargetEndpoint, returnedReqCtx.TargetEndpoint, "reqCtx.TargetEndpoint mismatch")
					assert.Equal(t, test.wantReqCtx.TargetEndpointScores, returnedReqCtx.TargetEndpointScores, "reqCtx.TargetEndpointScores mismatch")
					if test.wantReqCtx.Request != nil {
						for k, v := range test.wantReqCtx.Request.Headers {
							assert.Equal(t, v, returnedReqCtx.Request.Headers[k], "reqCtx.Request.Headers[%q] mismatch", k)
						}
					}
				}

				assert.Equal(t, test.wantUsageRequested, returnedReqCtx.StreamUsageRequested, "reqCtx.StreamUsageRequested mismatch")

				if test.wantFairnessID != "" {
					require.NotNil(t, returnedReqCtx.SchedulingRequest, "SchedulingRequest should be populated")
					assert.Equal(t, test.wantFairnessID, returnedReqCtx.SchedulingRequest.FairnessID, "SchedulingRequest.FairnessID mismatch")
				}

				if test.wantAdmitPriority != nil && test.mockAdmissionController != nil {
					require.NotEmpty(t, test.mockAdmissionController.admitPriorities, "admission controller was never called")
					assert.Equal(t, *test.wantAdmitPriority,
						test.mockAdmissionController.admitPriorities[len(test.mockAdmissionController.admitPriorities)-1],
						"priority passed to Admit mismatch")
					assert.Equal(t, *test.wantAdmitPriority, returnedReqCtx.Priority, "reqCtx.Priority mismatch")
					assert.Equal(t, *test.wantAdmitPriority, returnedReqCtx.SchedulingRequest.Objectives.Priority,
						"SchedulingRequest.Objectives.Priority mismatch")
				}

				if test.wantMutatedBody != nil {
					assert.NotEmpty(t, returnedReqCtx.Request.RawBody, "Expected mutated body, but reqCtx.Request.Body is nil")
					updatedBodyMap := make(map[string]any)
					if err := json.Unmarshal(reqCtx.Request.RawBody, &updatedBodyMap); err != nil {
						t.Errorf("Error to Unmarshal reqCtx.Request.UpdatedBody, err is %v", err)
					}
					if diff := cmp.Diff(test.wantMutatedBody, updatedBodyMap); diff != "" {
						t.Errorf("reqCtx.Request.RawBody mismatch (-want +got):\n%s", diff)
					}
				}
				if test.wantRawBodyUnchanged {
					assert.Equal(t, originalRawBody, returnedReqCtx.Request.RawBody,
						"reqCtx.Request.RawBody should be byte-identical to the input when no rewrite applies")
				}
				assert.Equal(t, len(reqCtx.Request.RawBody), reqCtx.RequestSize)
			})
		}
	}
}

func TestGetRandomEndpoint(t *testing.T) {
	tests := []struct {
		name      string
		storePods []*corev1.Pod
		expectNil bool
	}{
		{
			name:      "No pods available",
			storePods: []*corev1.Pod{},
			expectNil: true,
		},
		{
			name: "Single pod available",
			storePods: []*corev1.Pod{
				{ObjectMeta: metav1.ObjectMeta{Name: "pod1"}},
			},
			expectNil: false,
		},
		{
			name: "Multiple pods available",
			storePods: []*corev1.Pod{
				{ObjectMeta: metav1.ObjectMeta{Name: "pod1"}},
				{ObjectMeta: metav1.ObjectMeta{Name: "pod2"}},
				{ObjectMeta: metav1.ObjectMeta{Name: "pod3"}},
			},
			expectNil: false,
		},
	}

	scheme := runtime.NewScheme()
	_ = clientgoscheme.AddToScheme(scheme)
	_ = v1alpha2.Install(scheme)
	_ = v1.Install(scheme)
	fakeClient := fake.NewClientBuilder().
		WithScheme(scheme).
		Build()
	pool := &v1.InferencePool{
		Spec: v1.InferencePoolSpec{
			TargetPorts: []v1.Port{
				{Number: 8000},
			},
		},
	}

	for _, test := range tests {
		period := time.Millisecond
		factories := []datalayer.EndpointFactory{
			datalayer.NewTestRuntime(t, period),
		}
		for _, epf := range factories {
			t.Run(test.name, func(t *testing.T) {
				endpointPool := poolutil.InferencePoolToEndpointPool(pool)
				ds := datastore.NewDatastore(t.Context(), epf)
				err := ds.PoolSet(t.Context(), fakeClient, endpointPool)
				if err != nil {
					t.Errorf("unexpected error setting pool: %s", err)
				}
				for _, pod := range test.storePods {
					_ = ds.PodUpdateOrAddIfNotExist(context.Background(), pod)
				}
				d := &Director{datastore: ds}
				gotEndpoint := d.GetRandomEndpoint()

				if test.expectNil && gotEndpoint != nil {
					t.Errorf("expected nil pod, got: %v", gotEndpoint)
				}
				if !test.expectNil && gotEndpoint == nil {
					t.Errorf("expected non-nil pod, got nil")
				}
			})
		}
	}
}

func TestDirector_ApplyWeightedModelRewrite(t *testing.T) {
	_ = logutil.NewTestLoggerIntoContext(context.Background())

	// Mock InferenceModelRewrite objects
	rewriteOld := &v1alpha2.InferenceModelRewrite{
		ObjectMeta: metav1.ObjectMeta{
			Name:              "rewrite-old",
			CreationTimestamp: metav1.Unix(1000, 0),
		},
		Spec: v1alpha2.InferenceModelRewriteSpec{
			Rules: []v1alpha2.InferenceModelRewriteRule{
				{
					Matches: []v1alpha2.Match{
						{
							Model: &v1alpha2.ModelMatch{
								Value: "model-a",
							},
						},
					},
					Targets: []v1alpha2.TargetModel{
						{
							ModelRewrite: "model-a-old-tuned",
							Weight:       ptr.To[int32](100),
						},
					},
				},
			},
		},
	}

	rewriteNew := &v1alpha2.InferenceModelRewrite{
		ObjectMeta: metav1.ObjectMeta{
			Name:              "rewrite-new",
			CreationTimestamp: metav1.Unix(2000, 0),
		},
		Spec: v1alpha2.InferenceModelRewriteSpec{
			Rules: []v1alpha2.InferenceModelRewriteRule{
				{
					Matches: []v1alpha2.Match{
						{
							Model: &v1alpha2.ModelMatch{
								Value: "model-a",
							},
						},
					},
					Targets: []v1alpha2.TargetModel{
						{
							ModelRewrite: "model-a-new-tuned",
							Weight:       ptr.To[int32](100),
						},
					},
				},
			},
		},
	}

	rewriteB := &v1alpha2.InferenceModelRewrite{
		ObjectMeta: metav1.ObjectMeta{
			Name:              "rewrite-b",
			CreationTimestamp: metav1.Unix(1500, 0),
		},
		Spec: v1alpha2.InferenceModelRewriteSpec{
			Rules: []v1alpha2.InferenceModelRewriteRule{
				{
					Matches: []v1alpha2.Match{
						{
							Model: &v1alpha2.ModelMatch{
								Value: "model-b",
							},
						},
					},
					Targets: []v1alpha2.TargetModel{
						{
							ModelRewrite: "model-b-tuned",
							Weight:       ptr.To[int32](100),
						},
					},
				},
			},
		},
	}

	rewriteWeighted := &v1alpha2.InferenceModelRewrite{
		ObjectMeta: metav1.ObjectMeta{
			Name:              "rewrite-weighted",
			CreationTimestamp: metav1.Unix(1200, 0),
		},
		Spec: v1alpha2.InferenceModelRewriteSpec{
			Rules: []v1alpha2.InferenceModelRewriteRule{
				{
					Matches: []v1alpha2.Match{
						{
							Model: &v1alpha2.ModelMatch{
								Value: "model-c",
							},
						},
					},
					Targets: []v1alpha2.TargetModel{
						{
							ModelRewrite: "model-c-v1",
							Weight:       ptr.To[int32](70),
						},
						{
							ModelRewrite: "model-c-v2",
							Weight:       ptr.To[int32](30),
						},
					},
				},
			},
		},
	}

	tests := []struct {
		name           string
		rewrites       []*v1alpha2.InferenceModelRewrite
		incomingModel  string
		expectedTarget []string
		initialTarget  string // Initial value of reqCtx.TargetModelName
	}{
		{
			name:           "no rewrites",
			rewrites:       []*v1alpha2.InferenceModelRewrite{},
			incomingModel:  "model-x",
			expectedTarget: []string{"model-x"},
			initialTarget:  "model-x",
		},
		{
			name:           "single matching rewrite",
			rewrites:       []*v1alpha2.InferenceModelRewrite{rewriteB},
			incomingModel:  "model-b",
			expectedTarget: []string{"model-b-tuned"},
			initialTarget:  "model-b",
		},
		{
			name:           "no matching rewrite",
			rewrites:       []*v1alpha2.InferenceModelRewrite{rewriteB},
			incomingModel:  "model-x",
			expectedTarget: []string{"model-x"},
			initialTarget:  "model-x",
		},
		{
			name:           "oldest rewrite wins for duplicate model",
			rewrites:       []*v1alpha2.InferenceModelRewrite{rewriteNew, rewriteOld}, // New is first, but Old has older timestamp
			incomingModel:  "model-a",
			expectedTarget: []string{"model-a-old-tuned"},
			initialTarget:  "model-a",
		},
		{
			name:           "weighted rewrite applied (probabilistic check)",
			rewrites:       []*v1alpha2.InferenceModelRewrite{rewriteWeighted},
			incomingModel:  "model-c",
			initialTarget:  "model-c",
			expectedTarget: []string{"model-c-v1", "model-c-v2"},
		},
		{
			name:           "initial TargetModelName is respected if no rewrite matches",
			rewrites:       []*v1alpha2.InferenceModelRewrite{rewriteB},
			incomingModel:  "model-x",
			initialTarget:  "pre-existing-target",
			expectedTarget: []string{"pre-existing-target"},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			mockDs := &mockDatastore{rewrites: test.rewrites}
			endpointCandidates := NewDatastoreEndpointCandidates(mockDs)
			director := NewDirectorWithConfig(mockDs, &mockScheduler{}, &mockAdmissionController{}, endpointCandidates, NewConfig(), "")

			reqCtx := &RequestContext{
				Request:           &Request{},
				IncomingModelName: test.incomingModel,
				TargetModelName:   test.initialTarget,
			}

			director.applyWeightedModelRewrite(t.Context(), reqCtx)
			assert.Contains(t, test.expectedTarget, reqCtx.TargetModelName, "TargetModelName mismatch")
		})
	}
}

func TestDirector_HandleRequest_SameDecisionIDSameTarget(t *testing.T) {
	newDirector := func(targets []v1alpha2.TargetModel) *Director {
		rewrite := &v1alpha2.InferenceModelRewrite{
			ObjectMeta: metav1.ObjectMeta{Name: "rewrite-split"},
			Spec: v1alpha2.InferenceModelRewriteSpec{
				Rules: []v1alpha2.InferenceModelRewriteRule{{
					Matches: []v1alpha2.Match{{Model: &v1alpha2.ModelMatch{Value: "model-c"}}},
					Targets: targets,
				}},
			},
		}
		endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
			Address: "192.168.1.100", Port: "8000",
			ID: types.NamespacedName{Name: "pod1", Namespace: "default"},
		}, nil, fwkdl.NewAttributes())
		director, _ := newSinglePodDirector(t, &fwksched.SchedulingResult{
			PrimaryProfileName: "default",
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"default": {TargetEndpoints: []fwksched.Endpoint{endpoint}},
			},
		})
		director.datastore.(datastore.Datastore).ModelRewriteSet(rewrite)
		return director
	}
	pick := func(director *Director, decisionID string) string {
		t.Helper()
		headers := map[string]string{":path": "/v1/completions"}
		if decisionID != "" {
			headers[reqcommon.RevisionDecisionIDHeaderKey] = decisionID
		}
		reqCtx := &RequestContext{
			Request: &Request{Headers: headers, RawBody: []byte(`{"model":"model-c","prompt":"hello"}`)},
			Parser:  openai.NewOpenAIParser(),
		}
		parsed, err := reqCtx.Parser.ParseRequest(t.Context(), reqCtx.Request.RawBody, headers)
		require.NoError(t, err)
		_, err = director.HandleRequest(t.Context(), reqCtx, parsed.Body)
		require.NoError(t, err)
		body, err := parsed.Body.WirePayload().(fwkrequest.Marshaler).Marshal()
		require.NoError(t, err)
		var payload struct{ Model string }
		require.NoError(t, json.Unmarshal(body, &payload))
		require.Equal(t, reqCtx.TargetModelName, payload.Model)
		return payload.Model
	}
	prefillDirector := newDirector([]v1alpha2.TargetModel{
		{ModelRewrite: "", Weight: ptr.To[int32](100)},
		{ModelRewrite: "model-c-v1", Weight: ptr.To[int32](25)},
		{ModelRewrite: "model-c-v2", Weight: ptr.To[int32](50)},
		{ModelRewrite: "model-c-v1", Weight: ptr.To[int32](25)},
	})
	decodeDirector := newDirector([]v1alpha2.TargetModel{
		{ModelRewrite: "model-c-v2", Weight: ptr.To[int32](50)},
		{ModelRewrite: "model-c-v1", Weight: ptr.To[int32](50)},
	})
	repeated := make([]v1alpha2.TargetModel, 0, 10)
	for range 5 {
		repeated = append(repeated, v1alpha2.TargetModel{ModelRewrite: "model-c-v1"}, v1alpha2.TargetModel{ModelRewrite: "model-c-v2"})
	}
	repeatedDirector := newDirector(repeated)
	allTargets := sets.New("model-c-v1", "model-c-v2")

	byDecisionID := sets.New[string]()
	for i := range 40 {
		decisionID := fmt.Sprintf("decision-%d", i)
		prefillTarget := pick(prefillDirector, decisionID)
		require.Equal(t, prefillTarget, pick(decodeDirector, decisionID), "phases of decision-%d got different targets", i)
		require.Equal(t, prefillTarget, pick(repeatedDirector, decisionID))
		byDecisionID.Insert(prefillTarget)
	}
	assert.Equal(t, allTargets, byDecisionID, "decision IDs split across targets")

	withoutDecisionID := sets.New[string]()
	for range 100 {
		withoutDecisionID.Insert(pick(prefillDirector, ""))
	}
	assert.Equal(t, allTargets, withoutDecisionID, "requests without a decision ID split across targets")
}

func TestDirector_SelectWeightedModel(t *testing.T) {
	tests := []struct {
		name           string
		targets        []v1alpha2.TargetModel
		possibleModels sets.Set[string] // For probabilistic cases
	}{
		{
			name: "single target",
			targets: []v1alpha2.TargetModel{
				{ModelRewrite: "model-a", Weight: ptr.To[int32](100)},
			},
			possibleModels: sets.New("model-a"),
		},
		{
			name: "multiple targets, equal weight",
			targets: []v1alpha2.TargetModel{
				{ModelRewrite: "model-a", Weight: ptr.To[int32](50)},
				{ModelRewrite: "model-b", Weight: ptr.To[int32](50)},
			},
			possibleModels: sets.New("model-a", "model-b"),
		},
		{
			name: "multiple targets, different weights",
			targets: []v1alpha2.TargetModel{
				{ModelRewrite: "model-x", Weight: ptr.To[int32](70)},
				{ModelRewrite: "model-y", Weight: ptr.To[int32](30)},
			},
			possibleModels: sets.New("model-x", "model-y"),
		},
		{
			name: "omitted weights, distribute evenly",
			targets: []v1alpha2.TargetModel{
				{ModelRewrite: "model-z1"},
				{ModelRewrite: "model-z2"},
			},
			possibleModels: sets.New("model-z1", "model-z2"),
		},
		{
			name: "mixed weights select explicitly weighted targets",
			targets: []v1alpha2.TargetModel{
				{ModelRewrite: "model-without-weight"},
				{ModelRewrite: "model-with-weight", Weight: ptr.To[int32](100)},
			},
			possibleModels: sets.New("model-with-weight"),
		},
	}

	director := &Director{}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			// Run multiple times to check distribution
			counter := make(map[string]int)
			numRuns := 1000
			for i := range numRuns {
				selected := director.selectWeightedModel(t.Context(), test.targets, fmt.Sprintf("decision-%d", i))
				counter[selected]++
			}

			// Assert that all selected models are within the possible models
			for model := range counter {
				if !test.possibleModels.Has(model) {
					t.Errorf("Selected model %s is not in possible models %v", model, test.possibleModels)
				}
			}

			// Basic check for distribution (e.g., if 70/30, expect roughly 700/300)
			if len(test.targets) > 1 {
				totalWeight := int32(0)
				for _, target := range test.targets {
					if target.Weight != nil {
						totalWeight += *target.Weight
					}
				}

				if totalWeight == 0 { // Special case for zero total weight
					for _, target := range test.targets {
						expectedCount := numRuns / len(test.targets)
						assert.InDelta(t, expectedCount, counter[target.ModelRewrite], float64(numRuns)/float64(len(test.targets))*0.2, "Distribution for %s is off", target.ModelRewrite)
					}
				} else {
					for _, target := range test.targets {
						if target.Weight == nil {
							assert.Zero(t, counter[target.ModelRewrite], "Unweighted target %s should not be selected when other targets have weights", target.ModelRewrite)
							continue
						}
						expectedCount := float64(numRuns) * (float64(*target.Weight) / float64(totalWeight))
						assert.InDelta(t, expectedCount, float64(counter[target.ModelRewrite]), expectedCount*0.2, "Distribution for %s is off", target.ModelRewrite)
					}
				}
			}
		})
	}
}

func TestDirector_HandleResponseReceived(t *testing.T) {
	pr1 := newTestResponseReceived("pr1")

	ctx := logutil.NewTestLoggerIntoContext(context.Background())
	ds := datastore.NewDatastore(t.Context(), nil)
	mockSched := &mockScheduler{}
	endpointCandidates := NewDatastoreEndpointCandidates(ds)
	director := NewDirectorWithConfig(
		ds,
		mockSched,
		&mockAdmissionController{},
		endpointCandidates,
		NewConfig().WithResponseReceivedPlugins(pr1),
		"",
	)

	reqCtx := &RequestContext{
		Request: &Request{
			ID: "epp-req-id-for-response",
			Headers: map[string]string{
				reqcommon.RequestIDHeaderKey: "test-req-id-for-response",
			},
		},
		Response: &Response{ // Simulate some response headers
			Headers: map[string]string{"X-Test-Response-Header": "TestValue"},
		},

		TargetPod: &fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "namespace1", Name: "test-pod-name"}},
	}

	director.HandleResponseHeader(ctx, reqCtx)

	if diff := cmp.Diff("epp-req-id-for-response", pr1.lastRespOnResponse.RequestID); diff != "" {
		t.Errorf("Scheduler.OnResponse RequestId mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(reqCtx.Response.Headers, pr1.lastRespOnResponse.Headers); diff != "" {
		t.Errorf("Scheduler.OnResponse Headers mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff("namespace1/test-pod-name", pr1.lastTargetPodOnResponse); diff != "" {
		t.Errorf("Scheduler.OnResponse TargetPodName mismatch (-want +got):\n%s", diff)
	}
}

// TestDirector_HandleResponseHeader_SessionAffinity validates that the
// session-affinity scorer and filter, registered as response-received plugins,
// set the session token header when the director runs the response-header hook.
func TestDirector_HandleResponseHeader_SessionAffinity(t *testing.T) {
	targetPod := &fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "namespace1", Name: "test-pod-name"}}
	wantToken := base64.StdEncoding.EncodeToString([]byte(targetPod.ID.String()))

	tests := []struct {
		name       string
		plugin     fwkrh.ResponseHeaderProcessor
		wantHeader string
	}{
		{
			name:       "scorer with default header",
			plugin:     sessionaffinityscorer.NewSessionAffinity("test-scorer", "", ""),
			wantHeader: "x-session-token",
		},
		{
			name:       "scorer with custom header",
			plugin:     sessionaffinityscorer.NewSessionAffinity("test-scorer", "x-custom-session", ""),
			wantHeader: "x-custom-session",
		},
		{
			name:       "filter with default header",
			plugin:     sessionaffinityfilter.NewSessionAffinity("test-filter", "", ""),
			wantHeader: "x-session-token",
		},
		{
			name:       "filter with custom header",
			plugin:     sessionaffinityfilter.NewSessionAffinity("test-filter", "x-custom-session", ""),
			wantHeader: "x-custom-session",
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			ctx := logutil.NewTestLoggerIntoContext(context.Background())
			ds := datastore.NewDatastore(t.Context(), nil)
			endpointCandidates := NewDatastoreEndpointCandidates(ds)
			director := NewDirectorWithConfig(
				ds,
				&mockScheduler{},
				&mockAdmissionController{},
				endpointCandidates,
				NewConfig().WithResponseReceivedPlugins(test.plugin),
				"",
			)

			reqCtx := &RequestContext{
				Request: &Request{
					Headers: map[string]string{reqcommon.RequestIDHeaderKey: "test-req-id"},
				},
				Response:  &Response{Headers: map[string]string{}},
				TargetPod: targetPod,
			}

			director.HandleResponseHeader(ctx, reqCtx)

			assert.Equal(t, wantToken, reqCtx.Response.Headers[test.wantHeader],
				"session token should be set on the %q response header", test.wantHeader)
		})
	}
}

func TestDirector_HandleResponseBody(t *testing.T) {
	ps1 := newTestResponseStreaming("ps1")

	ctx := logutil.NewTestLoggerIntoContext(context.Background())
	ds := datastore.NewDatastore(t.Context(), nil)
	mockSched := &mockScheduler{}
	endpointCandidates := NewDatastoreEndpointCandidates(ds)
	director := NewDirectorWithConfig(ds, mockSched, nil, endpointCandidates, NewConfig().WithResponseStreamingPlugins(ps1), "")

	reqCtx := &RequestContext{
		Request: &Request{
			ID: "epp-req-id-for-streaming",
			Headers: map[string]string{
				reqcommon.RequestIDHeaderKey: "test-req-id-for-streaming",
			},
		},
		Response: &Response{
			Headers: map[string]string{"X-Test-Streaming-Header": "StreamValue"},
		},
		TargetPod: &fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "namespace1", Name: "test-pod-name"}},
	}

	// Each dispatch snapshots the accumulator, so every invocation carries the total at call time.
	reqCtx.StreamedEvents = 5
	director.HandleResponseBody(ctx, reqCtx, false)
	reqCtx.StreamedEvents = 6
	director.HandleResponseBody(ctx, reqCtx, false)

	// Intermediate chunks (endOfStream=false) run asynchronously, wait for them.
	require.Eventually(t, func() bool {
		ps1.mu.Lock()
		defer ps1.mu.Unlock()
		return len(ps1.respsOnStreaming) >= 2
	}, time.Second, 10*time.Millisecond, "async response body plugins should have been called for intermediate chunks")

	// Final chunk (endOfStream=true) runs synchronously (drains queue first).
	reqCtx.StreamedEvents = 7
	director.HandleResponseBody(ctx, reqCtx, true)

	ps1.mu.Lock()
	resps := make([]*fwkrh.Response, len(ps1.respsOnStreaming))
	copy(resps, ps1.respsOnStreaming)
	targetPods := make([]string, len(ps1.targetPodsOnStreaming))
	copy(targetPods, ps1.targetPodsOnStreaming)
	ps1.mu.Unlock()

	assert.Equal(t, 3, len(resps), "Should have received 3 streaming calls")

	for i, resp := range resps {
		assert.Equal(t, "epp-req-id-for-streaming", resp.RequestID)
		assert.Equal(t, reqCtx.Response.Headers, resp.Headers)
		assert.Equal(t, "namespace1/test-pod-name", targetPods[i])
		assert.Equal(t, 5+i, resp.StreamedEvents, "StreamedEvents should carry the accumulator value at dispatch time for chunk %d", i)
		if i < 2 {
			assert.False(t, resp.EndOfStream, "EndOfStream should be false for chunk %d", i)
		} else {
			assert.True(t, resp.EndOfStream, "EndOfStream should be true for last chunk")
		}
	}
}

// grpcStatusSnapshot records the grpc-status value each ResponseBody call saw
// at call time, so a later write to the shared headers map cannot rewrite
// what an earlier chunk observed.
type grpcStatusSnapshot struct {
	mu       sync.Mutex
	statuses []string
	// served records the endpoint each call saw on the response metadata, which
	// response plugins read to tell a fallback-served response from one the
	// target served.
	served []string
}

func (p *grpcStatusSnapshot) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "grpc-status-snapshot", Name: "snapshot"}
}

func (p *grpcStatusSnapshot) ResponseBody(_ context.Context, _ *fwksched.InferenceRequest,
	response *fwkrh.Response, _ *fwkdl.EndpointMetadata) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.statuses = append(p.statuses, response.Headers[grpcframe.HeaderStatus])
	served, _ := metadata.ServedEndpoint(response.ReqMetadata)
	p.served = append(p.served, served)
}

// A gRPC stream's final status arrives in trailers, after the response
// headers were already reported, so the director publishes it on the
// end-of-stream response headers: intermediate chunks do not see it, and the
// final chunk does.
func TestDirector_HandleResponseBody_PublishesGRPCStatus(t *testing.T) {
	snapshot := &grpcStatusSnapshot{}

	ctx := logutil.NewTestLoggerIntoContext(context.Background())
	ds := datastore.NewDatastore(t.Context(), nil)
	director := NewDirectorWithConfig(ds, &mockScheduler{}, nil, NewDatastoreEndpointCandidates(ds),
		NewConfig().WithResponseStreamingPlugins(snapshot), "")

	reqCtx := &RequestContext{
		Request: &Request{
			ID:      "grpc-status-req",
			Headers: map[string]string{},
			// Envoy reports the endpoint that actually served the request in
			// the response metadata, which a fallback-served response needs so
			// response plugins do not charge the target endpoint for it.
			Metadata: map[string]any{
				metadata.DestinationEndpointNamespace: map[string]any{
					metadata.DestinationEndpointServedKey: "10.0.0.2:50051",
				},
			},
		},
		Response: &Response{Headers: map[string]string{"content-type": grpcframe.MediaType}},
		TargetPod: &fwkdl.EndpointMetadata{
			ID: types.NamespacedName{Namespace: "namespace1", Name: "test-pod-name"},
		},
		ResponseGRPCStatus: "14",
	}

	director.HandleResponseBody(ctx, reqCtx, false)
	require.Eventually(t, func() bool {
		snapshot.mu.Lock()
		defer snapshot.mu.Unlock()
		return len(snapshot.statuses) >= 1
	}, time.Second, 10*time.Millisecond, "the intermediate chunk should have been processed")

	director.HandleResponseBody(ctx, reqCtx, true)

	snapshot.mu.Lock()
	defer snapshot.mu.Unlock()
	require.Equal(t, []string{"", "14"}, snapshot.statuses)
	require.Equal(t, []string{"10.0.0.2:50051", "10.0.0.2:50051"}, snapshot.served,
		"every body-phase response carries the endpoint Envoy reports it served")
}

// statusSnapshot records the :status value each ResponseBody call saw.
type statusSnapshot struct {
	mu       sync.Mutex
	statuses []string
}

func (p *statusSnapshot) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "status-snapshot", Name: "snapshot"}
}

func (p *statusSnapshot) ResponseBody(_ context.Context, _ *fwksched.InferenceRequest,
	response *fwkrh.Response, _ *fwkdl.EndpointMetadata) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.statuses = append(p.statuses, response.Headers[reqcommon.PseudoHeaderStatus])
}

// An event stream that failed after its 200 headers reports the error event's
// status as :status on the end-of-stream response, and leaves the request's
// own headers with the status the client received.
func TestDirector_HandleResponseBody_PublishesStreamErrorStatus(t *testing.T) {
	snapshot := &statusSnapshot{}

	ctx := logutil.NewTestLoggerIntoContext(context.Background())
	ds := datastore.NewDatastore(t.Context(), nil)
	director := NewDirectorWithConfig(ds, &mockScheduler{}, nil, NewDatastoreEndpointCandidates(ds),
		NewConfig().WithResponseStreamingPlugins(snapshot), "")

	reqCtx := &RequestContext{
		Request: &Request{ID: "stream-error-req", Headers: map[string]string{}},
		Response: &Response{Headers: map[string]string{
			reqcommon.PseudoHeaderStatus: "200",
			reqcommon.HeaderContentType:  reqcommon.MediaTypeEventStream,
		}},
		TargetPod: &fwkdl.EndpointMetadata{
			ID: types.NamespacedName{Namespace: "namespace1", Name: "test-pod-name"},
		},
	}

	director.HandleResponseBody(ctx, reqCtx, false)
	require.Eventually(t, func() bool {
		snapshot.mu.Lock()
		defer snapshot.mu.Unlock()
		return len(snapshot.statuses) >= 1
	}, time.Second, 10*time.Millisecond, "the intermediate chunk should have been processed")

	reqCtx.ResponseStreamErrorStatus = 500
	director.HandleResponseBody(ctx, reqCtx, true)

	snapshot.mu.Lock()
	defer snapshot.mu.Unlock()
	require.Equal(t, []string{"200", "500"}, snapshot.statuses)
	require.Equal(t, "200", reqCtx.Response.Headers[reqcommon.PseudoHeaderStatus])
}

// The response size is set only on the final response, and it is the total of the chunks the
// handler received.
func TestDirector_HandleResponseBody_ResponseSizeBytes(t *testing.T) {
	ps := newTestResponseStreaming("ps")
	ctx := logutil.NewTestLoggerIntoContext(t.Context())
	ds := datastore.NewDatastore(t.Context(), nil)
	director := NewDirectorWithConfig(ds, &mockScheduler{}, nil, nil, NewConfig().WithResponseStreamingPlugins(ps), "")
	reqCtx := newResponseBodyTestRequestContext("response-size-request")

	// The handler adds each chunk to ResponseSize before it calls the director.
	for _, chunk := range []struct {
		size        int
		endOfStream bool
	}{{size: 5}, {size: 3}, {size: 2, endOfStream: true}} {
		reqCtx.ResponseSize += chunk.size
		director.HandleResponseBody(ctx, reqCtx, chunk.endOfStream)
	}

	ps.mu.Lock()
	defer ps.mu.Unlock()
	sizes := make([]int, 0, len(ps.respsOnStreaming))
	for _, resp := range ps.respsOnStreaming {
		sizes = append(sizes, resp.ResponseSizeBytes)
	}
	assert.Equal(t, []int{0, 0, 10}, sizes)
}

func TestDirector_HandleResponseBody_ChunkOrdering(t *testing.T) {
	// orderTrackingPlugin records the RequestId of each chunk it processes.
	// Since we set a unique RequestId per chunk, the recorded order lets us
	// verify that chunks are processed in the exact order they were sent,
	// even though they go through the async queue.
	plugin := &orderTrackingPlugin{
		typedName: fwkplugin.TypedName{Type: "order-tracker", Name: "order-tracker"},
	}

	ctx := logutil.NewTestLoggerIntoContext(context.Background())
	ds := datastore.NewDatastore(t.Context(), nil)
	director := NewDirectorWithConfig(ds, &mockScheduler{}, nil, nil, NewConfig().WithResponseStreamingPlugins(plugin), "")

	const numChunks = 50
	reqCtx := newResponseBodyTestRequestContext("ordering-test-request")

	for i := range numChunks {
		reqCtx.Usage = fwkrequest.Usage{CompletionTokens: i}
		director.HandleResponseBody(ctx, reqCtx, false)
	}

	// Send final chunk to drain the queue.
	reqCtx.Usage = fwkrequest.Usage{CompletionTokens: numChunks}
	director.HandleResponseBody(ctx, reqCtx, true)

	// Total calls: numChunks async + 1 sync final.
	plugin.mu.Lock()
	tokenCounts := make([]int, len(plugin.observedTokenCounts))
	copy(tokenCounts, plugin.observedTokenCounts)
	plugin.mu.Unlock()

	require.Equal(t, numChunks+1, len(tokenCounts), "should have received all chunk calls")

	// Verify ordering: each chunk's CompletionTokens should appear in the order 0, 1, 2, ..., numChunks.
	for i, tokens := range tokenCounts {
		assert.Equal(t, i, tokens, "chunk %d was processed out of order", i)
	}
}

func TestDirector_HandleResponseBody_DuplicateRequestIDQueuesAreIndependent(t *testing.T) {
	ctx := logutil.NewTestLoggerIntoContext(context.Background())
	plugin := newBlockingResponseStreamingPlugin()
	director := NewDirectorWithConfig(nil, &mockScheduler{}, nil, nil, NewConfig().WithResponseStreamingPlugins(plugin), "")

	const requestID = "duplicate-request-id"
	firstReqCtx := newResponseBodyTestRequestContext(requestID)
	secondReqCtx := newResponseBodyTestRequestContext(requestID)

	director.HandleResponseBody(ctx, firstReqCtx, false)
	require.Eventually(t, func() bool {
		return plugin.started()
	}, time.Second, 10*time.Millisecond, "first request should start processing")

	for i := range responseBodyQueueCapacity {
		firstReqCtx.Usage = fwkrequest.Usage{CompletionTokens: i + 1}
		director.HandleResponseBody(ctx, firstReqCtx, false)
	}

	secondDone := make(chan any, 1)
	go func() {
		defer func() {
			secondDone <- recover()
		}()
		director.HandleResponseBody(ctx, secondReqCtx, false)
	}()

	secondCompletedBeforeFinal := false
	select {
	case panicValue := <-secondDone:
		require.Nil(t, panicValue, "second request with duplicate request ID should not panic")
		secondCompletedBeforeFinal = true
	case <-time.After(time.Second):
	}

	firstFinalDone := make(chan any, 1)
	go func() {
		defer func() {
			firstFinalDone <- recover()
		}()
		director.HandleResponseBody(ctx, firstReqCtx, true)
	}()

	if !secondCompletedBeforeFinal {
		select {
		case panicValue := <-secondDone:
			require.Nil(t, panicValue, "second request with duplicate request ID should not panic")
		case <-time.After(time.Second):
			t.Fatal("second request with duplicate request ID should not remain blocked")
		}
	}
	require.True(t, secondCompletedBeforeFinal, "second request with duplicate request ID should not block behind the first request queue")

	plugin.release()

	select {
	case panicValue := <-firstFinalDone:
		require.Nil(t, panicValue, "first request final chunk should not panic")
	case <-time.After(time.Second):
		t.Fatal("first request final chunk should drain")
	}

	director.HandleResponseBody(ctx, secondReqCtx, true)
}

// orderTrackingPlugin records the CompletionTokens from each ResponseBody call to verify ordering.
type orderTrackingPlugin struct {
	mu                  sync.Mutex
	typedName           fwkplugin.TypedName
	observedTokenCounts []int
}

func (p *orderTrackingPlugin) TypedName() fwkplugin.TypedName {
	return p.typedName
}

func (p *orderTrackingPlugin) ResponseBody(_ context.Context, _ *fwksched.InferenceRequest, response *fwkrh.Response, _ *fwkdl.EndpointMetadata) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.observedTokenCounts = append(p.observedTokenCounts, response.Usage.CompletionTokens)
}

const (
	testResponseReceivedType = "test-response-received"
	testPostStreamingType    = "test-response-streaming"
	testPostCompleteType     = "test-response-complete"
)

type testResponseReceived struct {
	mu                      sync.Mutex
	typedName               fwkplugin.TypedName
	lastRespOnResponse      *fwkrh.Response
	lastTargetPodOnResponse string
}

type testResponseStreaming struct {
	mu                    sync.Mutex
	typedName             fwkplugin.TypedName
	respsOnStreaming      []*fwkrh.Response
	targetPodsOnStreaming []string

	// Legacy fields for existing tests if any, but better to update them
	lastRespOnStreaming      *fwkrh.Response
	lastTargetPodOnStreaming string
}

func newTestResponseReceived(name string) *testResponseReceived {
	return &testResponseReceived{
		typedName: fwkplugin.TypedName{Type: testResponseReceivedType, Name: name},
	}
}

func newTestResponseStreaming(name string) *testResponseStreaming {
	return &testResponseStreaming{
		typedName: fwkplugin.TypedName{Type: testPostStreamingType, Name: name},
	}
}

func (p *testResponseReceived) TypedName() fwkplugin.TypedName {
	return p.typedName
}

func (p *testResponseStreaming) TypedName() fwkplugin.TypedName {
	return p.typedName
}

func (p *testResponseReceived) ResponseHeader(_ context.Context, _ *fwksched.InferenceRequest, response *fwkrh.Response, targetPod *fwkdl.EndpointMetadata) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.lastRespOnResponse = response
	p.lastTargetPodOnResponse = targetPod.ID.String()
}

func (p *testResponseStreaming) ResponseBody(_ context.Context, _ *fwksched.InferenceRequest, response *fwkrh.Response, targetPod *fwkdl.EndpointMetadata) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.respsOnStreaming = append(p.respsOnStreaming, response)
	p.targetPodsOnStreaming = append(p.targetPodsOnStreaming, targetPod.ID.String())

	// Maintain legacy fields for compatibility
	p.lastRespOnStreaming = response
	p.lastTargetPodOnStreaming = targetPod.ID.String()
}

func TestResponseBodyQueue_CloseWaitsForBlockedEnqueue(t *testing.T) {
	q := newResponseBodyQueue()
	close(q.done)

	for range responseBodyQueueCapacity {
		require.True(t, q.enqueue(responseBodyWork{}))
	}

	enqueueDone := make(chan any, 1)
	go func() {
		defer func() {
			enqueueDone <- recover()
		}()
		q.enqueue(responseBodyWork{})
	}()

	require.Eventually(t, func() bool {
		if q.mu.TryLock() {
			q.mu.Unlock()
			return false
		}
		return true
	}, time.Second, 10*time.Millisecond, "enqueue should block while the queue is full")

	closeDone := make(chan any, 1)
	go func() {
		defer func() {
			closeDone <- recover()
		}()
		q.closeAndWait()
	}()

	<-q.ch

	select {
	case panicValue := <-enqueueDone:
		require.Nil(t, panicValue, "enqueue should not panic when close waits")
	case <-time.After(time.Second):
		t.Fatal("enqueue should finish after queue space is available")
	}

	select {
	case panicValue := <-closeDone:
		require.Nil(t, panicValue, "close should not panic")
	case <-time.After(time.Second):
		t.Fatal("close should finish after enqueue completes")
	}

	require.False(t, q.enqueue(responseBodyWork{}), "enqueue should fail after the queue is closed")
}

type blockingResponseStreamingPlugin struct {
	typedName fwkplugin.TypedName
	once      sync.Once
	startedCh chan struct{}
	releaseCh chan struct{}
}

func newBlockingResponseStreamingPlugin() *blockingResponseStreamingPlugin {
	return &blockingResponseStreamingPlugin{
		typedName: fwkplugin.TypedName{Type: testPostStreamingType, Name: "blocking"},
		startedCh: make(chan struct{}),
		releaseCh: make(chan struct{}),
	}
}

func (p *blockingResponseStreamingPlugin) TypedName() fwkplugin.TypedName {
	return p.typedName
}

func (p *blockingResponseStreamingPlugin) ResponseBody(_ context.Context, _ *fwksched.InferenceRequest, _ *fwkrh.Response, _ *fwkdl.EndpointMetadata) {
	p.once.Do(func() {
		close(p.startedCh)
	})
	<-p.releaseCh
}

func (p *blockingResponseStreamingPlugin) started() bool {
	select {
	case <-p.startedCh:
		return true
	default:
		return false
	}
}

func (p *blockingResponseStreamingPlugin) release() {
	close(p.releaseCh)
}

func newResponseBodyTestRequestContext(requestID string) *RequestContext {
	return &RequestContext{
		Request: &Request{
			Headers: map[string]string{
				reqcommon.RequestIDHeaderKey: requestID,
			},
		},
		Response: &Response{
			Headers: map[string]string{},
		},
		TargetPod: &fwkdl.EndpointMetadata{},
	}
}

// newSinglePodDirector builds a minimal Director over a datastore holding one ready pod,
// scheduling every request to scheduleResult.
func newSinglePodDirector(t *testing.T, scheduleResult *fwksched.SchedulingResult) (*Director, context.Context) {
	t.Helper()
	cfg := NewConfig().WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil))
	return newSinglePodDirectorWith(t, &mockScheduler{scheduleResults: scheduleResult}, cfg)
}

// newSinglePodDirectorWith returns a director over a datastore that holds one ready pod.
func newSinglePodDirectorWith(t *testing.T, scheduler Scheduler, cfg *Config) (*Director, context.Context) {
	t.Helper()
	ctx := logutil.NewTestLoggerIntoContext(context.Background())

	ds := datastore.NewDatastore(t.Context(), datalayer.NewTestRuntime(t, time.Second))
	scheme := runtime.NewScheme()
	_ = clientgoscheme.AddToScheme(scheme)
	fakeClient := fake.NewClientBuilder().WithScheme(scheme).Build()
	pool := &v1.InferencePool{
		ObjectMeta: metav1.ObjectMeta{Name: "test-pool", Namespace: "default"},
		Spec: v1.InferencePoolSpec{
			TargetPorts: []v1.Port{{Number: v1.PortNumber(int32(8000))}},
			Selector: v1.LabelSelector{
				MatchLabels: map[v1.LabelKey]v1.LabelValue{"app": "inference"},
			},
		},
	}
	if err := ds.PoolSet(ctx, fakeClient, poolutil.InferencePoolToEndpointPool(pool)); err != nil {
		t.Fatalf("PoolSet: %v", err)
	}
	_ = ds.PodUpdateOrAddIfNotExist(ctx, &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "pod1", Namespace: "default", Labels: map[string]string{"app": "inference"}},
		Status: corev1.PodStatus{
			PodIP:      "192.168.1.100",
			Phase:      corev1.PodRunning,
			Conditions: []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionTrue}},
		},
	})

	candidates := NewDatastoreEndpointCandidates(ds)
	dir := NewDirectorWithConfig(ds, scheduler, &mockAdmissionController{}, candidates, cfg, "test-pool")
	return dir, ctx
}

func TestDirector_ReleasesDispatchReservationAfterPreRequest(t *testing.T) {
	endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		Address: "192.168.1.100",
		Port:    "8000",
		ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
	}, nil, fwkdl.NewAttributes())
	result := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"decode": {TargetEndpoints: []fwksched.Endpoint{endpoint}},
		},
	}
	dir, ctx := newSinglePodDirector(t, result)

	released := false
	dir.admissionController = &mockAdmissionController{releaseDispatch: func(requestID string) {
		require.Equal(t, "test-reservation", requestID)
		require.False(t, released, "reservation must be released exactly once")
		released = true
	}}
	dir.requestControlPlugins = *NewConfig().WithPreRequestPlugins(&mockPreRequestPlugin{
		name: "observe-reservation",
		modifyFn: func(*fwksched.InferenceRequest) {
			require.False(t, released, "reservation must cover all PreRequest hooks")
		},
	})

	body, err := json.Marshal(map[string]any{"model": "m", "prompt": "p"})
	require.NoError(t, err)
	reqCtx := &RequestContext{
		Request: &Request{
			ID: "test-reservation",
			Headers: map[string]string{
				reqcommon.RequestIDHeaderKey: "test-reservation",
				":path":                      "/v1/completions",
			},
			RawBody: body,
		},
		Parser: openai.NewOpenAIParser(),
	}
	parseResult, err := reqCtx.Parser.ParseRequest(ctx, body, reqCtx.Request.Headers)
	require.NoError(t, err)

	_, err = dir.HandleRequest(ctx, reqCtx, parseResult.Body)
	require.NoError(t, err)
	require.True(t, released)
}

// TestDirector_AnsweredRequestKeepsBody covers the HandleRequest return for an
// answered request: with priority propagation enabled, the body of a
// conditional-decode cache miss is not rewritten.
func TestDirector_AnsweredRequestKeepsBody(t *testing.T) {
	endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		Address: "192.168.1.100",
		Port:    "8000",
		ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
	}, nil, fwkdl.NewAttributes())
	result := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"decode": {TargetEndpoints: []fwksched.Endpoint{endpoint}},
		},
	}
	dir, ctx := newSinglePodDirector(t, result)
	dir.requestControlPlugins = *NewConfig().WithPropagatePriority(true).WithPreRequestPlugins(&mockPreRequestPlugin{
		name: "gate",
		modifyFn: func(r *fwksched.InferenceRequest) {
			fwkrh.PutConditionalDecodeDecision(r, fwkrh.ConditionalDecodeMiss)
		},
		produces: map[fwkplugin.DataKey]any{fwkrh.ConditionalDecodeHandledAttributeKey: fwkrh.ConditionalDecodeForward},
	})

	body, err := json.Marshal(map[string]any{"model": "m", "prompt": "p", "priority": 100})
	require.NoError(t, err)
	reqCtx := &RequestContext{
		Request: &Request{
			ID: "test-answered",
			Headers: map[string]string{
				reqcommon.RequestIDHeaderKey: "test-answered",
				":path":                      "/v1/completions",
				routing.PreferHeader:         routing.PreferIfAvailable,
			},
			RawBody: body,
		},
		Parser: newOpenAIParserWithPriorityPropagation(t),
	}
	parseResult, err := reqCtx.Parser.ParseRequest(ctx, body, reqCtx.Request.Headers)
	require.NoError(t, err)

	got, err := dir.HandleRequest(ctx, reqCtx, parseResult.Body)
	require.NoError(t, err)
	assert.Equal(t, http.StatusNoContent, got.AnswerStatus)
	assert.False(t, parseResult.Body.Mutated, "the body of an answered request must not be rewritten")
	assert.JSONEq(t, string(body), string(got.Request.RawBody))
}

func TestDirector_ForwardsRoutingHeadersAfterProducerTimeout(t *testing.T) {
	for _, phase := range []fwkrh.DataProducerPhase{fwkrh.DataProducerPhaseRequestHandling, fwkrh.DataProducerPhaseScheduling} {
		t.Run(string(phase), func(t *testing.T) {
			endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
				Address: "192.168.1.100",
				Port:    "8000",
				ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
			}, nil, fwkdl.NewAttributes())
			result := &fwksched.SchedulingResult{
				PrimaryProfileName: "decode",
				ProfileResults: map[string]*fwksched.ProfileRunResult{
					"decode": {TargetEndpoints: []fwksched.Endpoint{endpoint}},
				},
			}
			dir, ctx := newSinglePodDirector(t, result)
			producer := &lateHeaderPlugin{
				header:   routing.KVCacheSourceHeader,
				started:  make(chan struct{}),
				release:  make(chan struct{}),
				observed: make(chan string, 1),
			}
			t.Cleanup(func() { close(producer.release) })
			cfg := NewConfig().WithPreRequestPlugins(&mockPreRequestPlugin{
				name: "stamp-routing-header",
				modifyFn: func(request *fwksched.InferenceRequest) {
					routing.SetRoutingHeader(request.Headers, routing.KVCacheSourceHeader, "10.0.0.1:5555")
				},
			})
			if phase == fwkrh.DataProducerPhaseRequestHandling {
				cfg.WithRequestHandlingDataProducers(producer)
			} else {
				cfg.WithDataProducerPlugins(producer)
			}
			dir.requestControlPlugins = *cfg

			body := []byte(`{"model":"m","prompt":"p"}`)
			originalHeaders := map[string]string{":path": "/v1/completions"}
			reqCtx := &RequestContext{
				Request: &Request{ID: "test-producer-timeout", Headers: originalHeaders, RawBody: body},
				Parser:  openai.NewOpenAIParser(),
			}
			parsed, err := reqCtx.Parser.ParseRequest(ctx, body, originalHeaders)
			require.NoError(t, err)
			got, err := dir.HandleRequest(ctx, reqCtx, parsed.Body)
			require.NoError(t, err)
			assert.Equal(t, "10.0.0.1:5555", got.Request.Headers[routing.KVCacheSourceHeader])
			assert.Equal(t, got.SchedulingRequest.Headers, got.Request.Headers)
			assert.Equal(t, "/v1/completions", got.Request.Headers[":path"])
			assert.NotContains(t, originalHeaders, routing.KVCacheSourceHeader)
		})
	}
}

func TestDirector_ForwardsBodyMutationsAfterProducerTimeout(t *testing.T) {
	phases := []struct {
		name  string
		phase fwkrh.DataProducerPhase
	}{
		{name: "request_handling", phase: fwkrh.DataProducerPhaseRequestHandling},
		{name: "scheduling", phase: fwkrh.DataProducerPhaseScheduling},
	}

	for _, tc := range phases {
		t.Run(tc.name, func(t *testing.T) {
			endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
				Address: "192.168.1.100",
				Port:    "8000",
				ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
			}, nil, fwkdl.NewAttributes())
			result := &fwksched.SchedulingResult{
				PrimaryProfileName: "decode",
				ProfileResults: map[string]*fwksched.ProfileRunResult{
					"decode": {TargetEndpoints: []fwksched.Endpoint{endpoint}},
				},
			}
			dir, ctx := newSinglePodDirector(t, result)

			var (
				observedBytes []byte
				observedErr   error
			)
			producer := &lateBodyPlugin{
				started: make(chan struct{}),
				release: make(chan struct{}),
				done:    make(chan struct{}),
				fn: func(req *fwksched.InferenceRequest) {
					marshaler, ok := req.Body.WirePayload().(fwkrequest.Marshaler)
					if !ok {
						observedErr = errors.New("wire payload is not a Marshaler")
						return
					}
					observedBytes, observedErr = marshaler.Marshal()
				},
			}
			t.Cleanup(producer.stop)

			cfg := NewConfig().
				// RequestStreamUsage sets Body.Mutated before producers run so
				// WirePayload exposes the PayloadMap for marshaling.
				WithRequestStreamUsage(true).
				WithPropagatePriority(true).
				WithPreRequestPlugins(&mockPreRequestPlugin{
					name: "mutate-body",
					modifyFn: func(request *fwksched.InferenceRequest) {
						select {
						case <-producer.started:
						case <-time.After(5 * time.Second):
							t.Error("producer did not start before PreRequest")
							return
						}
						producer.stop()
						request.Body.MutatePayloadMap(func(m fwkrequest.PayloadMap) {
							m[reqcommon.FieldKVTransferParams] = map[string]any{
								reqcommon.FieldRemoteKVSource: "10.0.0.1:5555",
							}
						})
					},
				})
			if tc.phase == fwkrh.DataProducerPhaseRequestHandling {
				cfg.WithRequestHandlingDataProducers(producer)
			} else {
				cfg.WithDataProducerPlugins(producer)
			}
			dir.requestControlPlugins = *cfg

			rawBody := []byte(`{"model":"m","prompt":"p","stream":true}`)
			headers := map[string]string{":path": "/v1/completions"}
			reqCtx := &RequestContext{
				Request: &Request{ID: "test-body-timeout", Headers: headers, RawBody: rawBody},
				Parser:  openai.NewOpenAIParser(),
			}
			parsed, err := reqCtx.Parser.ParseRequest(ctx, rawBody, headers)
			require.NoError(t, err)
			originalPayload := parsed.Body.Payload.(fwkrequest.PayloadMap)

			got, err := dir.HandleRequest(ctx, reqCtx, parsed.Body)
			require.NoError(t, err)

			select {
			case <-producer.done:
			case <-time.After(5 * time.Second):
				t.Fatal("producer goroutine did not finish")
			}
			require.NoError(t, observedErr)

			var observed map[string]any
			require.NoError(t, json.Unmarshal(observedBytes, &observed))
			assert.Contains(t, observed, reqcommon.FieldStreamOptions)
			assert.NotContains(t, observed, reqcommon.FieldKVTransferParams)
			assert.NotContains(t, observed, reqcommon.FieldPriority)

			assert.NotContains(t, originalPayload, reqcommon.FieldKVTransferParams)
			assert.NotContains(t, originalPayload, reqcommon.FieldPriority)

			var forwarded map[string]any
			require.NoError(t, json.Unmarshal(got.Request.RawBody, &forwarded))
			assert.Contains(t, forwarded, reqcommon.FieldStreamOptions)
			assert.Equal(t, map[string]any{reqcommon.FieldRemoteKVSource: "10.0.0.1:5555"}, forwarded[reqcommon.FieldKVTransferParams])
			assert.Contains(t, forwarded, reqcommon.FieldPriority)
		})
	}
}

// TestDirector_ReleasesProducerStateOnEarlyReturn verifies that per-request state a DataProducer
// writes in Produce is released before HandleRequest returns when the request never reaches
// PreRequest, and that PreRequest owns the release on the paths that do reach it.
func TestDirector_ReleasesProducerStateOnEarlyReturn(t *testing.T) {
	scheduleResult := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"decode": {TargetEndpoints: []fwksched.Endpoint{fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
				Address: "192.168.1.100",
				Port:    "8000",
				ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
			}, nil, fwkdl.NewAttributes())}},
		},
	}

	tests := []struct {
		name           string
		flowControlErr error
		producerPanic  bool
		admitError     error
		scheduleError  error
		preRequestErr  error
		wantReleased   int
		wantAbandoned  int
	}{
		{
			name:           "flow-control rejection releases state through RequestAbandoned",
			flowControlErr: errors.New("request rejected by flow control"),
			wantAbandoned:  1,
		},
		{
			name:          "producer panic releases state through RequestAbandoned",
			producerPanic: true,
			wantAbandoned: 1,
		},
		{
			name:          "admission denial releases state through RequestAbandoned",
			admitError:    errors.New("endpoint cannot be admitted"),
			wantAbandoned: 1,
		},
		{
			name:          "scheduler error releases state through RequestAbandoned",
			scheduleError: errors.New("no endpoint available"),
			wantAbandoned: 1,
		},
		{
			name:          "PreRequest error releases state through PreRequest and RequestAbandoned",
			preRequestErr: errors.New("pre request failed"),
			wantReleased:  1,
			wantAbandoned: 1,
		},
		{
			name:         "successful request releases state through PreRequest only",
			wantReleased: 1,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dir, ctx := newSinglePodDirector(t, scheduleResult)
			if tt.scheduleError != nil {
				dir.scheduler = &mockScheduler{scheduleErr: tt.scheduleError}
			}
			if tt.flowControlErr != nil {
				dir.admissionController = &mockAdmissionController{admitErr: tt.flowControlErr}
			}
			producer := newRequestStateProducer("state")
			producers := []fwkrh.DataProducer{producer}
			if tt.producerPanic {
				producers = append(producers, &panickingPlugin{})
			}
			preRequest := []fwkrh.PreRequest{producer}
			if tt.preRequestErr != nil {
				preRequest = append(preRequest, &mockPreRequestPlugin{name: "fail-pre-request", err: tt.preRequestErr})
			}
			dir.requestControlPlugins = *NewConfig().
				WithAdmissionPlugins(newMockAdmissionPlugin("admit", tt.admitError)).
				WithDataProducerPlugins(producers...).
				WithPreRequestPlugins(preRequest...)

			body, err := json.Marshal(map[string]any{"model": "m", "prompt": "p"})
			require.NoError(t, err)
			reqCtx := &RequestContext{
				Request: &Request{
					ID: "abandoned-request",
					Headers: map[string]string{
						reqcommon.RequestIDHeaderKey: "abandoned-request",
						":path":                      "/v1/completions",
					},
					RawBody: body,
				},
				Parser: openai.NewOpenAIParser(),
			}
			parseResult, err := reqCtx.Parser.ParseRequest(ctx, body, reqCtx.Request.Headers)
			require.NoError(t, err)

			_, handleErr := dir.HandleRequest(ctx, reqCtx, parseResult.Body)
			if tt.flowControlErr != nil || tt.producerPanic || tt.admitError != nil || tt.scheduleError != nil || tt.preRequestErr != nil {
				require.Error(t, handleErr)
			} else {
				require.NoError(t, handleErr)
			}

			require.Empty(t, producer.heldIDs(), "per-request state must not outlive HandleRequest")
			released, abandoned := producer.counts()
			require.Equal(t, tt.wantReleased, released, "PreRequest releases")
			require.Equal(t, tt.wantAbandoned, abandoned, "RequestAbandoned calls")
		})
	}
}

// TestDirector_ApproxPrefixContinuationStateOnPreRequestFailure runs the
// approximate prefix producer, which keeps continuation state past its own
// PreRequest, ahead of a PreRequest plugin that fails.
func TestDirector_ApproxPrefixContinuationStateOnPreRequestFailure(t *testing.T) {
	scheduleResult := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"decode": {TargetEndpoints: []fwksched.Endpoint{fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
				Address: "192.168.1.100",
				Port:    "8000",
				ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
			}, fwkdl.NewMetrics(), fwkdl.NewAttributes())}},
		},
	}

	tests := []struct {
		name          string
		preRequestErr error
		wantTracked   bool
	}{
		{name: "later PreRequest plugin fails", preRequestErr: errors.New("pre request failed")},
		{name: "PreRequest succeeds", wantTracked: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dir, ctx := newSinglePodDirector(t, scheduleResult)
			handle := fwkplugin.NewEppHandle(ctx, nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
			tp, err := tokenizer.PluginFactory(tokenizer.PluginType, fwkplugin.StrictDecoder(json.RawMessage(`{}`)), handle)
			require.NoError(t, err)
			approx, err := approximateprefix.ApproxPrefixCacheFactory("approx", fwkplugin.StrictDecoder(json.RawMessage(`{"indexCompletions":true}`)), handle)
			require.NoError(t, err)
			dag, err := datalayer.ValidateAndOrderDataDependencies([]fwkplugin.Plugin{tp, approx})
			require.NoError(t, err)

			preRequest := []fwkrh.PreRequest{approx.(fwkrh.PreRequest)}
			if tt.preRequestErr != nil {
				preRequest = append(preRequest, &mockPreRequestPlugin{name: "fail-pre-request", err: tt.preRequestErr})
			}
			cfg := NewConfig().
				WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
				WithDataProducerPlugins(tp.(fwkrh.DataProducer), approx.(fwkrh.DataProducer)).
				WithPreRequestPlugins(preRequest...)
			cfg.OrderPlugins(dag)
			dir.requestControlPlugins = *cfg

			const requestID = "continuation-request"
			body, err := json.Marshal(map[string]any{"model": "m", "prompt": strings.Repeat("The quick brown fox. ", 20)})
			require.NoError(t, err)
			reqCtx := &RequestContext{
				Request: &Request{
					ID: requestID,
					Headers: map[string]string{
						reqcommon.RequestIDHeaderKey: requestID,
						":path":                      "/v1/completions",
					},
					RawBody: body,
				},
				Parser: openai.NewOpenAIParser(),
			}
			parseResult, err := reqCtx.Parser.ParseRequest(ctx, body, reqCtx.Request.Headers)
			require.NoError(t, err)

			_, handleErr := dir.HandleRequest(ctx, reqCtx, parseResult.Body)
			if tt.preRequestErr != nil {
				require.Error(t, handleErr)
			} else {
				require.NoError(t, handleErr)
			}

			state := approx.(interface{ PluginState() *fwkplugin.PluginState }).PluginState()
			_, tracked := state.LastAccessTime(requestID)
			assert.Equal(t, tt.wantTracked, tracked, "continuation state after HandleRequest")
		})
	}
}

// TestDirector_SharedRequestIDHeaderReleasesInFlightLoad verifies that two
// overlapping requests sharing an x-request-id each release their in-flight
// load in the inflight-load-producer when they complete.
func TestDirector_SharedRequestIDHeaderReleasesInFlightLoad(t *testing.T) {
	endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		Address: "192.168.1.100",
		Port:    "8000",
		ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
	}, nil, fwkdl.NewAttributes())
	endpointID := endpoint.GetMetadata().ID.String()
	dir, ctx := newSinglePodDirector(t, &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{endpoint}},
		},
	})
	plugin, err := inflightload.InFlightLoadProducerFactory("inflight-load-producer", nil, testutils.NewTestHandle(ctx))
	require.NoError(t, err)
	producer := plugin.(*inflightload.InFlightLoadProducer)
	dir.requestControlPlugins = *NewConfig().WithPreRequestPlugins(producer).WithResponseStreamingPlugins(producer)

	body, err := json.Marshal(map[string]any{"model": "m", "prompt": "p"})
	require.NoError(t, err)
	reqCtxs := make([]*RequestContext, 2)
	for i := range reqCtxs {
		reqCtx := &RequestContext{
			Request: &Request{
				ID: fmt.Sprintf("epp-req-%d", i),
				Headers: map[string]string{
					reqcommon.RequestIDHeaderKey: "test-shared-id",
					":path":                      "/v1/completions",
				},
				RawBody: body,
			},
			Response: &Response{Headers: map[string]string{}},
			Parser:   openai.NewOpenAIParser(),
		}
		parseResult, err := reqCtx.Parser.ParseRequest(ctx, body, reqCtx.Request.Headers)
		require.NoError(t, err)
		reqCtxs[i], err = dir.HandleRequest(ctx, reqCtx, parseResult.Body)
		require.NoError(t, err)
	}
	require.Equal(t, int64(2), producer.GetRequests(endpointID))

	dir.HandleResponseBody(ctx, reqCtxs[0], true)
	require.Equal(t, int64(1), producer.GetRequests(endpointID), "completing one request must not release the other")

	dir.HandleResponseBody(ctx, reqCtxs[1], true)
	require.Equal(t, int64(0), producer.GetRequests(endpointID), "in-flight requests leaked")
}

// Each request is counted once where its fairness ID is resolved, before admission, so rejected
// requests count too. Folding the metric label must not change the ID used for scheduling.
func TestDirector_RecordsFairnessIDResolution(t *testing.T) {
	metrics.Register()
	metrics.Reset()
	t.Cleanup(metrics.Reset)
	metricsutil.SetFairnessIDLabelLimit(1)
	t.Cleanup(func() { metricsutil.SetFairnessIDLabelLimit(metricsutil.DefaultFairnessIDLabelLimit) })

	endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		Address: "192.168.1.100",
		Port:    "8000",
		ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
	}, nil, fwkdl.NewAttributes())
	dir, ctx := newSinglePodDirector(t, &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{endpoint}},
		},
	})
	// The pool label is fixed when the Director is built, so a datastore whose pool is not
	// synced, as after the pool is deleted, must not change it.
	dir.datastore = &mockDatastore{}
	body, err := json.Marshal(map[string]any{"model": "m", "prompt": "p"})
	require.NoError(t, err)
	send := func(fairnessHeader string) *RequestContext {
		headers := map[string]string{":path": "/v1/completions"}
		if fairnessHeader != "" {
			headers[metadata.FlowFairnessIDKey] = fairnessHeader
		}
		reqCtx := &RequestContext{
			Request: &Request{ID: "req", Headers: headers, RawBody: body},
			Parser:  openai.NewOpenAIParser(),
		}
		parseResult, err := reqCtx.Parser.ParseRequest(ctx, body, headers)
		require.NoError(t, err)
		reqCtx, _ = dir.HandleRequest(ctx, reqCtx, parseResult.Body)
		return reqCtx
	}

	send("team-a")
	dir.admissionController = &mockAdmissionController{admitErr: errcommon.Error{Code: errcommon.ResourceExhausted}}
	rejected := send("team-b")
	dir.admissionController = &mockAdmissionController{}
	send("")
	dir.requestControlPlugins = *NewConfig().
		WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
		WithRequestHeaderPlugins(&mockRequestHeaderPlugin{name: "agent-identity", attributeKey: agentidentity.AgentIdentityKey, attributeValue: "session-1"})
	send("")
	dir.requestControlPlugins = *NewConfig().
		WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
		WithRequestHeaderPlugins(&mockRequestHeaderPlugin{name: "qos-contract", attributeKey: fwkrh.TenantKey, attributeValue: "team-key"})
	send("")

	require.Equal(t, "team-b", rejected.SchedulingRequest.FairnessID, "scheduling keeps the raw fairness ID")
	want := `
# HELP llm_d_epp_fairness_id_resolved_total [ALPHA] Total number of requests by resolved fairness ID and where the ID came from.
# TYPE llm_d_epp_fairness_id_resolved_total counter
llm_d_epp_fairness_id_resolved_total{fairness_id="default-flow",inference_pool="test-pool",source="default"} 1
llm_d_epp_fairness_id_resolved_total{fairness_id="other",inference_pool="test-pool",source="agent_identity"} 1
llm_d_epp_fairness_id_resolved_total{fairness_id="other",inference_pool="test-pool",source="header"} 1
llm_d_epp_fairness_id_resolved_total{fairness_id="other",inference_pool="test-pool",source="tenant_key"} 1
llm_d_epp_fairness_id_resolved_total{fairness_id="team-a",inference_pool="test-pool",source="header"} 1
# HELP llm_d_epp_fairness_id_overflow_total [ALPHA] Total number of requests whose fairness ID was folded into the overflow label value because the label cap was full.
# TYPE llm_d_epp_fairness_id_overflow_total counter
llm_d_epp_fairness_id_overflow_total{inference_pool="test-pool",source="agent_identity"} 1
llm_d_epp_fairness_id_overflow_total{inference_pool="test-pool",source="header"} 1
llm_d_epp_fairness_id_overflow_total{inference_pool="test-pool",source="tenant_key"} 1
`
	require.NoError(t, promtestutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(want),
		"llm_d_epp_fairness_id_resolved_total", "llm_d_epp_fairness_id_overflow_total"))
}

// With requestHandler.composeFairnessIDs enabled, a tenant one RequestHeaderProcessor produces
// through TenantKey composes with the agent identity another produces, and the composed ID is
// recorded with source="tenant_key".
func TestDirector_ComposesTenantKeyWithAgentIdentity(t *testing.T) {
	metrics.Register()
	metrics.Reset()
	t.Cleanup(metrics.Reset)

	endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		Address: "192.168.1.100",
		Port:    "8000",
		ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
	}, nil, fwkdl.NewAttributes())
	dir, ctx := newSinglePodDirector(t, &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{endpoint}},
		},
	})
	dir.requestControlPlugins = *NewConfig().
		WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
		WithRequestHeaderPlugins(
			&mockRequestHeaderPlugin{name: "qos-contract", attributeKey: fwkrh.TenantKey, attributeValue: "team/a"},
			&mockRequestHeaderPlugin{name: "agent-identity", attributeKey: agentidentity.AgentIdentityKey, attributeValue: "session-1"},
		).
		WithComposeFairnessIDs(true)

	body, err := json.Marshal(map[string]any{"model": "m", "prompt": "p"})
	require.NoError(t, err)
	headers := map[string]string{":path": "/v1/completions"}
	reqCtx := &RequestContext{
		Request: &Request{ID: "req", Headers: headers, RawBody: body},
		Parser:  openai.NewOpenAIParser(),
	}
	parseResult, err := reqCtx.Parser.ParseRequest(ctx, body, headers)
	require.NoError(t, err)
	reqCtx, err = dir.HandleRequest(ctx, reqCtx, parseResult.Body)
	require.NoError(t, err)

	require.Equal(t, "team%2Fa/session-1", reqCtx.SchedulingRequest.FairnessID,
		"the TenantKey tenant is percent-encoded and joined with the agent identity")
	want := `
# HELP llm_d_epp_fairness_id_resolved_total [ALPHA] Total number of requests by resolved fairness ID and where the ID came from.
# TYPE llm_d_epp_fairness_id_resolved_total counter
llm_d_epp_fairness_id_resolved_total{fairness_id="team%2Fa/session-1",inference_pool="test-pool",source="tenant_key"} 1
`
	require.NoError(t, promtestutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(want),
		"llm_d_epp_fairness_id_resolved_total"))
}

// TestDirector_AgentIdentityPublishIdentity proves publishIdentity:false is
// routing-neutral for fairness attribution: a request carrying a session
// header but no fairness header resolves the same FairnessID and attribution
// source as when agent-identity is not configured at all, while the default
// (publishIdentity:true) keeps deriving the FairnessID from the agent id.
func TestDirector_AgentIdentityPublishIdentity(t *testing.T) {
	endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		Address: "192.168.1.100",
		Port:    "8000",
		ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
	}, nil, fwkdl.NewAttributes())
	dir, ctx := newSinglePodDirector(t, &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{endpoint}},
		},
	})

	newPlugin := func(name, params string) fwkrh.RequestHeaderProcessor {
		pi, err := agentidentity.PluginFactory(name, fwkplugin.StrictDecoder(json.RawMessage(params)), nil)
		require.NoError(t, err)
		rh, ok := pi.(fwkrh.RequestHeaderProcessor)
		require.True(t, ok)
		return rh
	}

	body, err := json.Marshal(map[string]any{"model": "m", "prompt": "p"})
	require.NoError(t, err)

	for _, tc := range []struct {
		name           string
		plugin         fwkrh.RequestHeaderProcessor // nil = agent-identity not configured
		wantFairnessID string
		wantSource     string
	}{
		{name: "agent-identity not configured", wantFairnessID: reqcommon.DefaultFairnessID, wantSource: tracing.AttributionSourceDefault},
		{name: "publishIdentity false", plugin: newPlugin("agent-identity-silent", `{"publishIdentity": false, "metrics": true}`), wantFairnessID: reqcommon.DefaultFairnessID, wantSource: tracing.AttributionSourceDefault},
		{name: "publishIdentity true", plugin: newPlugin("agent-identity-publishing", `{}`), wantFairnessID: "session-abc", wantSource: tracing.AttributionSourceAgentIdentity},
	} {
		t.Run(tc.name, func(t *testing.T) {
			recorder := tracetest.NewSpanRecorder()
			previousProvider := otel.GetTracerProvider()
			provider := sdktrace.NewTracerProvider(
				sdktrace.WithSpanProcessor(tracing.NewRequestAttributionProcessor()),
				sdktrace.WithSpanProcessor(recorder),
			)
			otel.SetTracerProvider(provider)
			t.Cleanup(func() { otel.SetTracerProvider(previousProvider); _ = provider.Shutdown(context.Background()) })

			cfg := NewConfig().WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil))
			if tc.plugin != nil {
				cfg = cfg.WithRequestHeaderPlugins(tc.plugin)
			}
			dir.requestControlPlugins = *cfg

			reqCtx := &RequestContext{
				Request: &Request{
					ID: "req-" + tc.name,
					Headers: map[string]string{
						":path":                               "/v1/completions",
						agentidentity.ClaudeCodeSessionHeader: "session-abc",
					},
					RawBody: body,
				},
				Parser: openai.NewOpenAIParser(),
			}
			parseResult, parseErr := reqCtx.Parser.ParseRequest(ctx, body, reqCtx.Request.Headers)
			require.NoError(t, parseErr)
			reqTraceCtx := tracing.BeginRequestAttribution(ctx, "")
			returned, err := dir.HandleRequest(reqTraceCtx, reqCtx, parseResult.Body)
			require.NoError(t, err)
			require.NotNil(t, returned.SchedulingRequest)
			assert.Equal(t, tc.wantFairnessID, returned.SchedulingRequest.FairnessID, "FairnessID mismatch")

			found := false
			for _, span := range recorder.Ended() {
				if span.Name() != "request_orchestration" {
					continue
				}
				found = true
				attrs := attribute.NewSet(span.Attributes()...)
				id, hasID := attrs.Value(semconv.LLMDEPPFairnessIDKey)
				source, hasSource := attrs.Value(semconv.LLMDEPPFairnessSourceKey)
				require.True(t, hasID && hasSource, "attribution must be paired")
				assert.Equal(t, tc.wantFairnessID, id.AsString())
				assert.Equal(t, tc.wantSource, source.AsString())
			}
			require.True(t, found, "request orchestration span must exist")
		})
	}
}

func TestDirector_SpanKind(t *testing.T) {
	endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		Address: "192.168.1.100",
		Port:    "8000",
		ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
	}, nil, fwkdl.NewAttributes())
	body, err := json.Marshal(map[string]any{"model": "m", "prompt": "p"})
	require.NoError(t, err)

	for _, tc := range []struct {
		name string
		set  trace.SpanKind
		want trace.SpanKind
	}{
		{name: "unset_is_server", want: trace.SpanKindServer},
		{name: "internal", set: trace.SpanKindInternal, want: trace.SpanKindInternal},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir, ctx := newSinglePodDirector(t, &fwksched.SchedulingResult{
				PrimaryProfileName: "default",
				ProfileResults: map[string]*fwksched.ProfileRunResult{
					"default": {TargetEndpoints: []fwksched.Endpoint{endpoint}},
				},
			})
			dir.requestControlPlugins = *NewConfig().WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil))
			dir.SetSpanKind(tc.set)

			recorder := tracetest.NewSpanRecorder()
			previousProvider := otel.GetTracerProvider()
			provider := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
			otel.SetTracerProvider(provider)
			t.Cleanup(func() { otel.SetTracerProvider(previousProvider); _ = provider.Shutdown(context.Background()) })

			reqCtx := &RequestContext{
				Request: &Request{
					ID:      "req-" + tc.name,
					Headers: map[string]string{":path": "/v1/completions"},
					RawBody: body,
				},
				Parser: openai.NewOpenAIParser(),
			}
			parseResult, err := reqCtx.Parser.ParseRequest(ctx, body, reqCtx.Request.Headers)
			require.NoError(t, err)
			_, err = dir.HandleRequest(ctx, reqCtx, parseResult.Body)
			require.NoError(t, err)

			var kinds []trace.SpanKind
			for _, span := range recorder.Ended() {
				if span.Name() == "request_orchestration" {
					kinds = append(kinds, span.SpanKind())
				}
			}
			assert.Equal(t, []trace.SpanKind{tc.want}, kinds)
		})
	}
}

// TestRunPreRequestPlugins_NoPlugins verifies that runPreRequestPlugins returns
// nil when no PreRequest plugins are registered.
func TestRunPreRequestPlugins_NoPlugins(t *testing.T) {
	ctx := logutil.NewTestLoggerIntoContext(context.Background())

	dir := &Director{requestControlPlugins: *NewConfig()}

	err := dir.runPreRequestPlugins(ctx, &fwksched.InferenceRequest{RequestID: "req-none"}, &fwksched.SchedulingResult{})
	assert.NoError(t, err)
}

// TestRunPreRequestPlugins_AllSucceed verifies that runPreRequestPlugins invokes
// every registered PreRequest plugin and returns nil when none fail.
func TestRunPreRequestPlugins_AllSucceed(t *testing.T) {
	ctx := logutil.NewTestLoggerIntoContext(context.Background())

	var invoked []string
	record := func(name string) func(*fwksched.InferenceRequest) {
		return func(*fwksched.InferenceRequest) { invoked = append(invoked, name) }
	}
	plugins := []fwkrh.PreRequest{
		&mockPreRequestPlugin{name: "first", modifyFn: record("first")},
		&mockPreRequestPlugin{name: "second", modifyFn: record("second")},
		&mockPreRequestPlugin{name: "third", modifyFn: record("third")},
	}

	dir := &Director{requestControlPlugins: *NewConfig().WithPreRequestPlugins(plugins...)}

	err := dir.runPreRequestPlugins(ctx, &fwksched.InferenceRequest{RequestID: "req-ok"}, &fwksched.SchedulingResult{})
	assert.NoError(t, err)
	assert.Equal(t, []string{"first", "second", "third"}, invoked, "every plugin must run")
}

// TestRunPreRequestPlugins_AggregatesErrors verifies that runPreRequestPlugins
// invokes every registered PreRequest plugin regardless of individual failures
// and returns the joined error covering all failed plugins.
func TestRunPreRequestPlugins_AggregatesErrors(t *testing.T) {
	ctx := logutil.NewTestLoggerIntoContext(context.Background())

	firstErr := errors.New("first plugin boom")
	thirdErr := errors.New("third plugin boom")

	var invoked []string
	record := func(name string) func(*fwksched.InferenceRequest) {
		return func(*fwksched.InferenceRequest) { invoked = append(invoked, name) }
	}
	plugins := []fwkrh.PreRequest{
		&mockPreRequestPlugin{name: "first", modifyFn: record("first"), err: firstErr},
		&mockPreRequestPlugin{name: "second", modifyFn: record("second")},
		&mockPreRequestPlugin{name: "third", modifyFn: record("third"), err: thirdErr},
	}

	dir := &Director{requestControlPlugins: *NewConfig().WithPreRequestPlugins(plugins...)}

	request := &fwksched.InferenceRequest{RequestID: "req-multi-err"}
	err := dir.runPreRequestPlugins(ctx, request, &fwksched.SchedulingResult{})

	require.Error(t, err)
	assert.ErrorIs(t, err, firstErr, "aggregated error must wrap the first plugin's error")
	assert.ErrorIs(t, err, thirdErr, "aggregated error must wrap the third plugin's error")
	assert.Contains(t, err.Error(), `PreRequest "first/mock" failed`)
	assert.Contains(t, err.Error(), `PreRequest "third/mock" failed`)
	assert.Equal(t, []string{"first", "second", "third"}, invoked,
		"every plugin must run; a failure in one must not short-circuit the rest")
}

func TestDirector_HandleResponseBody_TerminationCause(t *testing.T) {
	testCases := []struct {
		name     string
		recorded fwkrh.TerminationCause
		want     fwkrh.TerminationCause
	}{
		{
			name: "a stream that reached its end completed naturally",
			want: fwkrh.TerminationCauseNatural,
		},
		{
			name:     "a recorded cause survives to the record",
			recorded: fwkrh.TerminationCauseEvicted,
			want:     fwkrh.TerminationCauseEvicted,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			ps := newTestResponseStreaming("ps")
			ctx := logutil.NewTestLoggerIntoContext(context.Background())
			director := NewDirectorWithConfig(nil, &mockScheduler{}, nil, nil,
				NewConfig().WithResponseStreamingPlugins(ps), "")

			reqCtx := newResponseBodyTestRequestContext("test-req-id")
			reqCtx.TerminationCause = tc.recorded

			director.HandleResponseBody(ctx, reqCtx, true)

			ps.mu.Lock()
			defer ps.mu.Unlock()
			require.Len(t, ps.respsOnStreaming, 1)
			assert.Equal(t, tc.want, ps.respsOnStreaming[0].TerminationCause)
		})
	}
}

func TestDirector_HandleResponseBody_TerminationCauseOnlyAtEndOfStream(t *testing.T) {
	ps := newTestResponseStreaming("ps")
	ctx := logutil.NewTestLoggerIntoContext(context.Background())
	director := NewDirectorWithConfig(nil, &mockScheduler{}, nil, nil,
		NewConfig().WithResponseStreamingPlugins(ps), "")

	reqCtx := newResponseBodyTestRequestContext("test-req-id")
	reqCtx.TerminationCause = fwkrh.TerminationCauseClientDisconnect

	director.HandleResponseBody(ctx, reqCtx, false)

	require.Eventually(t, func() bool {
		ps.mu.Lock()
		defer ps.mu.Unlock()
		return len(ps.respsOnStreaming) == 1
	}, time.Second, 10*time.Millisecond)

	ps.mu.Lock()
	defer ps.mu.Unlock()
	assert.Empty(t, ps.respsOnStreaming[0].TerminationCause,
		"mid-stream chunks carry no cause: the stream has not ended")
}

func TestDirector_HandleResponseBody_CompletionAtEndOfStream(t *testing.T) {
	for _, endOfStream := range []bool{false, true} {
		t.Run(fmt.Sprintf("endOfStream=%v", endOfStream), func(t *testing.T) {
			ps := newTestResponseStreaming("ps")
			ctx := logutil.NewTestLoggerIntoContext(context.Background())
			director := NewDirectorWithConfig(nil, &mockScheduler{}, nil, nil,
				NewConfig().WithResponseStreamingPlugins(ps), "")

			reqCtx := newResponseBodyTestRequestContext("test-req-id")
			reqCtx.Completion = &fwkrh.Completion{Text: "hello", FinishReason: "stop"}

			director.HandleResponseBody(ctx, reqCtx, endOfStream)

			require.Eventually(t, func() bool {
				ps.mu.Lock()
				defer ps.mu.Unlock()
				return len(ps.respsOnStreaming) == 1
			}, time.Second, 10*time.Millisecond)
			ps.mu.Lock()
			defer ps.mu.Unlock()
			if endOfStream {
				assert.Equal(t, reqCtx.Completion, ps.respsOnStreaming[0].Completion)
			} else {
				assert.Nil(t, ps.respsOnStreaming[0].Completion)
			}
		})
	}
}

// TestPrepareRequest_ConditionalDecodeDefaultDeny pins the director's
// default-deny for "Prefer: if-available" requests: after PreRequest plugins
// run, if no plugin marked ConditionalDecodeHandledAttributeKey, the request
// is rejected with 412. A claimed request that a plugin marked as a cache miss
// is answered with 204. Other requests pass through.
func TestPrepareRequest_ConditionalDecodeDefaultDeny(t *testing.T) {
	ctx := logutil.NewTestLoggerIntoContext(context.Background())

	scheduleResult := &fwksched.SchedulingResult{
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"decode": {
				TargetEndpoints: []fwksched.Endpoint{
					&fwksched.ScoredEndpoint{
						Endpoint: fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
							Address: "192.168.1.100",
							Port:    "8000",
							ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
						}, nil, nil),
					},
				},
			},
		},
		PrimaryProfileName: "decode",
	}

	claimingPlugin := &mockPreRequestPlugin{
		name: "claimer",
		modifyFn: func(r *fwksched.InferenceRequest) {
			r.PutAttribute(fwkrh.ConditionalDecodeHandledAttributeKey, true)
		},
		produces: map[fwkplugin.DataKey]any{fwkrh.ConditionalDecodeHandledAttributeKey: false},
	}

	gatePlugin := func(decision fwkrh.ConditionalDecodeDecision) *mockPreRequestPlugin {
		return &mockPreRequestPlugin{
			name: "gate",
			modifyFn: func(r *fwksched.InferenceRequest) {
				fwkrh.PutConditionalDecodeDecision(r, decision)
			},
			produces: map[fwkplugin.DataKey]any{fwkrh.ConditionalDecodeHandledAttributeKey: fwkrh.ConditionalDecodeForward},
		}
	}

	tests := []struct {
		name        string
		headers     map[string]string
		plugins     []fwkrh.PreRequest
		wantErrCode string
		wantAnswer  bool
	}{
		{
			name:       "conditional-decode with a plugin that reports a miss → 204 answer",
			headers:    map[string]string{routing.PreferHeader: routing.PreferIfAvailable},
			plugins:    []fwkrh.PreRequest{gatePlugin(fwkrh.ConditionalDecodeMiss)},
			wantAnswer: true,
		},
		{
			name:    "conditional-decode with a plugin that decides to forward → forward",
			headers: map[string]string{routing.PreferHeader: routing.PreferIfAvailable},
			plugins: []fwkrh.PreRequest{gatePlugin(fwkrh.ConditionalDecodeForward)},
		},
		{
			name:       "a later forward decision does not replace a miss → 204 answer",
			headers:    map[string]string{routing.PreferHeader: routing.PreferIfAvailable},
			plugins:    []fwkrh.PreRequest{gatePlugin(fwkrh.ConditionalDecodeMiss), gatePlugin(fwkrh.ConditionalDecodeForward)},
			wantAnswer: true,
		},
		{
			name:       "a miss decision replaces an earlier forward → 204 answer",
			headers:    map[string]string{routing.PreferHeader: routing.PreferIfAvailable},
			plugins:    []fwkrh.PreRequest{gatePlugin(fwkrh.ConditionalDecodeForward), gatePlugin(fwkrh.ConditionalDecodeMiss)},
			wantAnswer: true,
		},
		{
			name:    "a miss decision without the Prefer header is ignored",
			headers: map[string]string{},
			plugins: []fwkrh.PreRequest{gatePlugin(fwkrh.ConditionalDecodeMiss)},
		},
		{
			name:    "no Prefer header is unaffected",
			headers: map[string]string{},
		},
		{
			name:        "conditional-decode with no plugin registered → 412",
			headers:     map[string]string{routing.PreferHeader: routing.PreferIfAvailable},
			plugins:     nil,
			wantErrCode: errcommon.PreconditionFailed,
		},
		{
			name:    "conditional-decode with a plugin that does not claim → 412",
			headers: map[string]string{routing.PreferHeader: routing.PreferIfAvailable},
			plugins: []fwkrh.PreRequest{
				&mockPreRequestPlugin{name: "noop"},
			},
			wantErrCode: errcommon.PreconditionFailed,
		},
		{
			name:    "conditional-decode with a plugin that claims → forward",
			headers: map[string]string{routing.PreferHeader: routing.PreferIfAvailable},
			plugins: []fwkrh.PreRequest{claimingPlugin},
		},
		{
			name:    "unrelated Prefer token is not a conditional-decode → unaffected",
			headers: map[string]string{routing.PreferHeader: "return=minimal"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dir := &Director{requestControlPlugins: *NewConfig().WithPreRequestPlugins(tt.plugins...)}
			reqCtx := &RequestContext{
				Request:           &Request{Headers: tt.headers},
				SchedulingRequest: &fwksched.InferenceRequest{RequestID: "req-" + tt.name, Headers: tt.headers},
			}

			_, err := dir.prepareRequest(ctx, reqCtx, scheduleResult)

			if tt.wantErrCode == "" {
				require.NoError(t, err)
				wantStatus, wantReason := 0, ""
				if tt.wantAnswer {
					wantStatus, wantReason = http.StatusNoContent, AnswerReasonCacheMiss
				}
				assert.Equal(t, wantStatus, reqCtx.AnswerStatus)
				assert.Equal(t, wantReason, reqCtx.AnswerReason)
				return
			}
			var e errcommon.Error
			require.ErrorAs(t, err, &e)
			assert.Equal(t, tt.wantErrCode, e.Code)
		})
	}
}

type immediateHeaderStubPlugin struct {
	name             string
	headerKey        string
	headerValue      string
	responseCalls    int
	immediateCalls   int
	seenTargetLabels map[string]string
}

func (p *immediateHeaderStubPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "immediate-header-stub", Name: p.name}
}

func (p *immediateHeaderStubPlugin) ResponseHeader(_ context.Context, _ *fwksched.InferenceRequest, response *fwkrh.Response, _ *fwkdl.EndpointMetadata) {
	p.responseCalls++
	if response != nil && response.Headers != nil && p.headerKey != "" {
		response.Headers[p.headerKey] = p.headerValue
	}
}

func (p *immediateHeaderStubPlugin) ImmediateResponseHeader(_ context.Context, _ *fwksched.InferenceRequest, headers map[string]string, target *fwkdl.EndpointMetadata) {
	p.immediateCalls++
	if target != nil {
		p.seenTargetLabels = target.Labels
	}
	if p.headerKey != "" {
		headers[p.headerKey] = p.headerValue
	}
}

type plainResponseHeaderStubPlugin struct {
	name          string
	responseCalls int
}

func (p *plainResponseHeaderStubPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "plain-response-header-stub", Name: p.name}
}

func (p *plainResponseHeaderStubPlugin) ResponseHeader(_ context.Context, _ *fwksched.InferenceRequest, _ *fwkrh.Response, _ *fwkdl.EndpointMetadata) {
	p.responseCalls++
}

func TestDirector_ImmediateResponseHeaders(t *testing.T) {
	ctx := logutil.NewTestLoggerIntoContext(context.Background())

	const revisionHeader = "x-llm-d-disagg-revision"
	scheduleResult := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"decode": {
				TargetEndpoints: []fwksched.Endpoint{
					&fwksched.ScoredEndpoint{
						Endpoint: fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
							Address: "192.168.1.100",
							Port:    "8000",
							ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
							Labels:  map[string]string{"llm-d.ai/revision": "rev-b"},
						}, nil, nil),
					},
				},
			},
		},
	}

	gatePlugin := func(decision fwkrh.ConditionalDecodeDecision) *mockPreRequestPlugin {
		return &mockPreRequestPlugin{
			name: "gate",
			modifyFn: func(r *fwksched.InferenceRequest) {
				fwkrh.PutConditionalDecodeDecision(r, decision)
			},
			produces: map[fwkplugin.DataKey]any{fwkrh.ConditionalDecodeHandledAttributeKey: fwkrh.ConditionalDecodeForward},
		}
	}

	t.Run("204_conditional_decode_miss_stamps_opt_in_only", func(t *testing.T) {
		optIn := &immediateHeaderStubPlugin{name: "rollout", headerKey: revisionHeader, headerValue: "rev-b"}
		plain := &plainResponseHeaderStubPlugin{name: "session-affinity"}
		dir := &Director{
			requestControlPlugins: *NewConfig().
				WithPreRequestPlugins(gatePlugin(fwkrh.ConditionalDecodeMiss)).
				WithResponseReceivedPlugins(optIn, plain),
		}
		headers := map[string]string{routing.PreferHeader: routing.PreferIfAvailable}
		reqCtx := &RequestContext{
			Request:           &Request{Headers: headers},
			SchedulingRequest: &fwksched.InferenceRequest{RequestID: "req-204", Headers: headers},
		}

		_, err := dir.prepareRequest(ctx, reqCtx, scheduleResult)
		require.NoError(t, err)
		assert.Equal(t, http.StatusNoContent, reqCtx.AnswerStatus)
		assert.Equal(t, AnswerReasonCacheMiss, reqCtx.AnswerReason)
		assert.Equal(t, map[string]string{revisionHeader: "rev-b"}, reqCtx.AnswerHeaders)
		assert.Equal(t, 1, optIn.immediateCalls)
		assert.Equal(t, "rev-b", optIn.seenTargetLabels["llm-d.ai/revision"])
		assert.Zero(t, optIn.responseCalls)
		assert.Zero(t, plain.responseCalls)
	})

	t.Run("412_default_deny_stamps_opt_in_only", func(t *testing.T) {
		optIn := &immediateHeaderStubPlugin{name: "rollout", headerKey: revisionHeader, headerValue: "rev-b"}
		plain := &plainResponseHeaderStubPlugin{name: "session-affinity"}
		dir := &Director{
			requestControlPlugins: *NewConfig().
				WithResponseReceivedPlugins(optIn, plain),
		}
		headers := map[string]string{routing.PreferHeader: routing.PreferIfAvailable}
		reqCtx := &RequestContext{
			Request:           &Request{Headers: headers},
			SchedulingRequest: &fwksched.InferenceRequest{RequestID: "req-412-default-deny", Headers: headers},
		}

		_, err := dir.prepareRequest(ctx, reqCtx, scheduleResult)
		var e errcommon.Error
		require.ErrorAs(t, err, &e)
		assert.Equal(t, errcommon.PreconditionFailed, e.Code)
		assert.Equal(t, map[string]string{revisionHeader: "rev-b"}, e.Headers)
		assert.Equal(t, 1, optIn.immediateCalls)
		assert.Zero(t, optIn.responseCalls)
		assert.Zero(t, plain.responseCalls)
	})

	t.Run("pre_request_error_preserves_own_headers_and_does_not_mutate_sentinel", func(t *testing.T) {
		sharedHeaders := map[string]string{
			errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonSaturated),
			"x-conflict":                            "from-error",
		}
		sentinelErr := errcommon.Error{
			Code:    errcommon.PreconditionFailed,
			Msg:     "cache miss",
			Headers: sharedHeaders,
		}
		optIn := &immediateHeaderStubPlugin{name: "rollout", headerKey: revisionHeader, headerValue: "rev-b"}
		conflict := &immediateHeaderStubPlugin{name: "conflict", headerKey: "x-conflict", headerValue: "from-plugin"}
		plain := &plainResponseHeaderStubPlugin{name: "session-affinity"}
		dir := &Director{
			requestControlPlugins: *NewConfig().
				WithPreRequestPlugins(&mockPreRequestPlugin{name: "reject", err: sentinelErr}).
				WithResponseReceivedPlugins(optIn, conflict, plain),
		}
		reqCtx := &RequestContext{
			Request:           &Request{Headers: map[string]string{}},
			SchedulingRequest: &fwksched.InferenceRequest{RequestID: "req-412-plugin", Headers: map[string]string{}},
		}

		_, err := dir.prepareRequest(ctx, reqCtx, scheduleResult)
		var e errcommon.Error
		require.ErrorAs(t, err, &e)
		assert.Equal(t, errcommon.PreconditionFailed, e.Code)
		assert.Equal(t, "rev-b", e.Headers[revisionHeader])
		assert.Equal(t, string(errcommon.RequestDroppedReasonSaturated), e.Headers[errcommon.RequestDroppedReasonHeaderKey])
		assert.Equal(t, "from-error", e.Headers["x-conflict"], "error's own header must take precedence over stamped header")
		assert.NotContains(t, sharedHeaders, revisionHeader, "original error Headers map must not be mutated")
		assert.Zero(t, plain.responseCalls)
	})

	t.Run("forward_path_does_not_invoke_immediate_hook", func(t *testing.T) {
		optIn := &immediateHeaderStubPlugin{name: "rollout", headerKey: revisionHeader, headerValue: "rev-b"}
		dir := &Director{
			requestControlPlugins: *NewConfig().
				WithPreRequestPlugins(gatePlugin(fwkrh.ConditionalDecodeForward)).
				WithResponseReceivedPlugins(optIn),
		}
		headers := map[string]string{routing.PreferHeader: routing.PreferIfAvailable}
		reqCtx := &RequestContext{
			Request:           &Request{Headers: headers},
			SchedulingRequest: &fwksched.InferenceRequest{RequestID: "req-forward", Headers: headers},
		}

		_, err := dir.prepareRequest(ctx, reqCtx, scheduleResult)
		require.NoError(t, err)
		assert.Zero(t, reqCtx.AnswerStatus)
		assert.Nil(t, reqCtx.AnswerHeaders)
		assert.Zero(t, optIn.immediateCalls)
	})
}

func TestBoundFairnessID(t *testing.T) {
	atLimit := strings.Repeat("a", maxFairnessIDBytes)
	assert.Equal(t, atLimit, boundFairnessID(atLimit), "an ID at the limit is kept as sent")
	assert.Equal(t, "tenant-1/session-1", boundFairnessID("tenant-1/session-1"))
	assert.Equal(t, "", boundFairnessID(""))

	long := "tenant-1/" + strings.Repeat("s", 48*1024)
	bounded := boundFairnessID(long)
	assert.Equal(t, maxFairnessIDBytes, len(bounded))
	assert.True(t, strings.HasPrefix(bounded, "tenant-1/"), "the tenant at the start stays readable")
	assert.Contains(t, bounded, fairnessIDDigestMarker)
	assert.Equal(t, bounded, boundFairnessID(long), "the same ID maps to the same flow")
	assert.NotEqual(t, bounded, boundFairnessID(long+"x"), "distinct long IDs keep distinct flows")
	assert.NotEqual(t, bounded, boundFairnessID(atLimit+"x"))

	// A multi-byte rune that straddles the cut is dropped whole.
	multiByte := strings.Repeat("\u00e9", maxFairnessIDBytes)
	boundedMultiByte := boundFairnessID(multiByte)
	assert.LessOrEqual(t, len(boundedMultiByte), maxFairnessIDBytes)
	assert.True(t, utf8.ValidString(boundedMultiByte))
}

// A client-chosen fairness ID longer than maxFairnessIDBytes keys flow control on a
// bounded ID, whichever source the ID came from.
func TestDirector_BoundsLongFairnessID(t *testing.T) {
	metrics.Register()
	metrics.Reset()
	t.Cleanup(metrics.Reset)

	endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		Address: "192.168.1.100",
		Port:    "8000",
		ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
	}, nil, fwkdl.NewAttributes())
	dir, ctx := newSinglePodDirector(t, &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{endpoint}},
		},
	})
	body, err := json.Marshal(map[string]any{"model": "m", "prompt": "p"})
	require.NoError(t, err)
	send := func(fairnessHeader string) string {
		headers := map[string]string{":path": "/v1/completions"}
		if fairnessHeader != "" {
			headers[metadata.FlowFairnessIDKey] = fairnessHeader
		}
		reqCtx := &RequestContext{
			Request: &Request{ID: "req", Headers: headers, RawBody: body},
			Parser:  openai.NewOpenAIParser(),
		}
		parseResult, err := reqCtx.Parser.ParseRequest(ctx, body, headers)
		require.NoError(t, err)
		reqCtx, err = dir.HandleRequest(ctx, reqCtx, parseResult.Body)
		require.NoError(t, err)
		return reqCtx.SchedulingRequest.FairnessID
	}

	longHeader := strings.Repeat("h", 48*1024)
	assert.Equal(t, boundFairnessID(longHeader), send(longHeader), "a long fairness header is bounded")
	assert.Equal(t, "team-a", send("team-a"), "a short fairness header is kept as sent")

	longSession := strings.Repeat("s", 48*1024)
	dir.requestControlPlugins = *NewConfig().
		WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
		WithRequestHeaderPlugins(&mockRequestHeaderPlugin{name: "agent-identity", attributeKey: agentidentity.AgentIdentityKey, attributeValue: longSession})
	assert.Equal(t, boundFairnessID(longSession), send(""), "a long agent identity is bounded")

	dir.requestControlPlugins = *NewConfig().
		WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
		WithRequestHeaderPlugins(&mockRequestHeaderPlugin{name: "agent-identity", attributeKey: agentidentity.AgentIdentityKey, attributeValue: longSession}).
		WithComposeFairnessIDs(true)
	composed := send("team/a")
	assert.Equal(t, maxFairnessIDBytes, len(composed), "a long composed ID is bounded")
	assert.True(t, strings.HasPrefix(composed, "team%2Fa/"), "the composed ID keeps its tenant prefix")
}

type priorityCapturingAdmissionController struct {
	priority int
	called   bool
}

func (m *priorityCapturingAdmissionController) Admit(_ context.Context, _ *RequestContext, priority int) error {
	m.priority = priority
	m.called = true
	return nil
}

// overrideRequestHeaderPlugin sets a priority and a tenant. By default it writes them through
// PriorityKey and TenantKey, declared in Produces. With direct it writes the request fields
// instead; with undeclared it writes the keys without declaring them.
type overrideRequestHeaderPlugin struct {
	name       string
	priority   *int
	tenant     string
	direct     bool
	undeclared bool
}

func (m *overrideRequestHeaderPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Name: m.name, Type: "mock-override"}
}

func (m *overrideRequestHeaderPlugin) Produces() map[fwkplugin.DataKey]any {
	if m.undeclared || m.direct {
		return nil
	}
	return map[fwkplugin.DataKey]any{fwkrh.PriorityKey: 0, fwkrh.TenantKey: ""}
}

func (m *overrideRequestHeaderPlugin) RequestHeader(_ context.Context, request *fwksched.InferenceRequest) error {
	if m.direct {
		if m.priority != nil {
			request.Objectives.Priority = *m.priority
		}
		if m.tenant != "" {
			request.FairnessID = m.tenant
		}
		return nil
	}
	if m.priority != nil {
		request.PutAttribute(fwkrh.PriorityKey, *m.priority)
	}
	if m.tenant != "" {
		request.PutAttribute(fwkrh.TenantKey, m.tenant)
	}
	return nil
}

// observingRequestHeaderPlugin records the priority and fairness ID it sees. It consumes the
// override keys, as a processor that relies on them must.
type observingRequestHeaderPlugin struct {
	priority   int
	fairnessID string
}

func (m *observingRequestHeaderPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Name: "observer", Type: "mock-observer"}
}

func (m *observingRequestHeaderPlugin) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{Optional: map[fwkplugin.DataKey]any{fwkrh.PriorityKey: 0, fwkrh.TenantKey: ""}}
}

func (m *observingRequestHeaderPlugin) RequestHeader(_ context.Context, request *fwksched.InferenceRequest) error {
	m.priority = request.Objectives.Priority
	m.fairnessID = request.FairnessID
	return nil
}

// runOverrideRequest runs one request with the given headers through a director whose only
// RequestHeader processors are plugins.
func runOverrideRequest(t *testing.T, headers map[string]string, plugins ...fwkrh.RequestHeaderProcessor) (
	*RequestContext, *priorityCapturingAdmissionController, error) {
	t.Helper()
	endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		Address: "192.168.1.100",
		Port:    "8000",
		ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
	}, nil, fwkdl.NewAttributes())
	result := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"decode": {TargetEndpoints: []fwksched.Endpoint{endpoint}},
		},
	}
	dir, ctx := newSinglePodDirector(t, result)
	admission := &priorityCapturingAdmissionController{}
	dir.admissionController = admission
	dir.requestControlPlugins = *NewConfig().WithRequestHeaderPlugins(plugins...)

	body, err := json.Marshal(map[string]any{"model": "m", "prompt": "p"})
	require.NoError(t, err)
	allHeaders := map[string]string{
		reqcommon.RequestIDHeaderKey: "test-override",
		":path":                      "/v1/completions",
	}
	for k, v := range headers {
		allHeaders[k] = v
	}
	reqCtx := &RequestContext{
		Request: &Request{ID: "test-override", Headers: allHeaders, RawBody: body},
		Parser:  openai.NewOpenAIParser(),
	}
	parseResult, err := reqCtx.Parser.ParseRequest(ctx, body, reqCtx.Request.Headers)
	require.NoError(t, err)

	reqCtx, err = dir.HandleRequest(ctx, reqCtx, parseResult.Body)
	return reqCtx, admission, err
}

// abandonTrackingRequestHeaderPlugin counts RequestAbandoned calls.
type abandonTrackingRequestHeaderPlugin struct {
	abandoned int
}

func (m *abandonTrackingRequestHeaderPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Name: "abandon", Type: "mock-abandon"}
}

func (m *abandonTrackingRequestHeaderPlugin) RequestHeader(context.Context, *fwksched.InferenceRequest) error {
	return nil
}

func (m *abandonTrackingRequestHeaderPlugin) RequestAbandoned(context.Context, *fwksched.InferenceRequest) {
	m.abandoned++
}

// failingRequestHeaderPlugin fails every request.
type failingRequestHeaderPlugin struct{}

func (m *failingRequestHeaderPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Name: "zz-fail", Type: "mock-fail"}
}

func (m *failingRequestHeaderPlugin) RequestHeader(context.Context, *fwksched.InferenceRequest) error {
	return errcommon.Error{Code: errcommon.BadRequest, Msg: "rejected"}
}

// TestDirector_RequestHeaderPluginRequestAbandoned verifies that a RequestHeaderProcessor that
// implements RequestAbandoned is called once when the request leaves before dispatch, and not
// when it is dispatched.
func TestDirector_RequestHeaderPluginRequestAbandoned(t *testing.T) {
	dispatched := &abandonTrackingRequestHeaderPlugin{}
	_, _, err := runOverrideRequest(t, nil, dispatched)
	require.NoError(t, err)
	assert.Equal(t, 0, dispatched.abandoned, "a dispatched request is settled at end of stream")

	abandoned := &abandonTrackingRequestHeaderPlugin{}
	_, _, err = runOverrideRequest(t, nil, abandoned, &failingRequestHeaderPlugin{})
	require.Error(t, err)
	assert.Equal(t, 1, abandoned.abandoned, "a request a later plugin fails is abandoned")
}

// TestDirector_RequestHeaderPluginSetsDeclaredPriority verifies that a priority produced through
// PriorityKey is the one admission control and the request context see.
func TestDirector_RequestHeaderPluginSetsDeclaredPriority(t *testing.T) {
	reqCtx, admission, err := runOverrideRequest(t, nil, &overrideRequestHeaderPlugin{name: "override", priority: ptr.To(-7)})
	require.NoError(t, err)
	require.True(t, admission.called)
	assert.Equal(t, -7, admission.priority)
	assert.Equal(t, -7, reqCtx.Priority)
	assert.Equal(t, -7, reqCtx.SchedulingRequest.Objectives.Priority)
}

// TestDirector_RequestHeaderPluginSetsDeclaredTenant verifies that a tenant produced through
// TenantKey becomes the fairness ID only when the request has no fairness-ID header.
func TestDirector_RequestHeaderPluginSetsDeclaredTenant(t *testing.T) {
	plugin := &overrideRequestHeaderPlugin{name: "override", tenant: "team-a"}

	reqCtx, _, err := runOverrideRequest(t, nil, plugin)
	require.NoError(t, err)
	assert.Equal(t, "team-a", reqCtx.SchedulingRequest.FairnessID)

	reqCtx, _, err = runOverrideRequest(t, map[string]string{metadata.FlowFairnessIDKey: "from-header"}, plugin)
	require.NoError(t, err)
	assert.Equal(t, "from-header", reqCtx.SchedulingRequest.FairnessID, "the fairness-ID header wins")
}

// TestDirector_LaterRequestHeaderPluginSeesDeclaredOverrides verifies that the director applies
// the produced priority and tenant before the next processor runs.
func TestDirector_LaterRequestHeaderPluginSeesDeclaredOverrides(t *testing.T) {
	observer := &observingRequestHeaderPlugin{}
	_, _, err := runOverrideRequest(t, nil,
		&overrideRequestHeaderPlugin{name: "override", priority: ptr.To(-7), tenant: "team-a"}, observer)
	require.NoError(t, err)
	assert.Equal(t, -7, observer.priority)
	assert.Equal(t, "team-a", observer.fairnessID)
}

// TestDirector_RequestHeaderPluginDirectFieldWritesAreIgnored verifies that a processor cannot
// change the priority or fairness ID by writing the request fields.
func TestDirector_RequestHeaderPluginDirectFieldWritesAreIgnored(t *testing.T) {
	reqCtx, admission, err := runOverrideRequest(t, nil,
		&overrideRequestHeaderPlugin{name: "direct", priority: ptr.To(-7), tenant: "team-a", direct: true})
	require.NoError(t, err)
	assert.Equal(t, 0, admission.priority)
	assert.Equal(t, 0, reqCtx.Priority)
	assert.NotEqual(t, "team-a", reqCtx.SchedulingRequest.FairnessID)
}

// TestDirector_RequestHeaderPluginUndeclaredOverrideFails verifies that writing PriorityKey
// without declaring it fails the request, like any undeclared attribute write.
func TestDirector_RequestHeaderPluginUndeclaredOverrideFails(t *testing.T) {
	_, admission, err := runOverrideRequest(t, nil,
		&overrideRequestHeaderPlugin{name: "undeclared", priority: ptr.To(-7), undeclared: true})
	var e errcommon.Error
	require.True(t, errors.As(err, &e), "want errcommon.Error, got %v", err)
	assert.Equal(t, errcommon.Internal, e.Code)
	assert.False(t, admission.called)
}

// TestDirector_HandleResponseBody_LifecycleTimestamps verifies that the end-of-stream response
// record carries the request lifecycle timestamps and streaming mode.
func TestDirector_HandleResponseBody_LifecycleTimestamps(t *testing.T) {
	ps := newTestResponseStreaming("ps")
	ctx := logutil.NewTestLoggerIntoContext(context.Background())
	director := NewDirectorWithConfig(nil, &mockScheduler{}, nil, nil,
		NewConfig().WithResponseStreamingPlugins(ps), "")

	reqCtx := newResponseBodyTestRequestContext("test-req-id")
	received := time.Unix(100, 0)
	reqCtx.RequestReceivedTimestamp = received

	director.HandleResponseBody(ctx, reqCtx, true)

	ps.mu.Lock()
	defer ps.mu.Unlock()
	require.Len(t, ps.respsOnStreaming, 1)
	resp := ps.respsOnStreaming[0]
	assert.Equal(t, received, resp.ReceivedTimestamp)
	assert.Equal(t, reqCtx.FirstTokenTimestamp, resp.FirstTokenTimestamp)
	assert.Equal(t, reqCtx.ResponseCompleteTimestamp, resp.CompleteTimestamp)
	assert.Equal(t, reqCtx.ModelServerStreaming, resp.Streaming)
}

func TestPrepareRequest_DataParallelRankHeader(t *testing.T) {
	ctx := logutil.NewTestLoggerIntoContext(context.Background())
	endpoint := func(name, address string, rank, ranksPerPort int) fwksched.Endpoint {
		meta := &fwkdl.EndpointMetadata{
			ID:           types.NamespacedName{Name: name, Namespace: "default"},
			Address:      address,
			Port:         "8000",
			RankIndex:    rank,
			RankByHeader: ranksPerPort > 1,
		}
		return &fwksched.ScoredEndpoint{Endpoint: fwksched.NewEndpoint(meta, nil, nil)}
	}
	result := func(targets ...fwksched.Endpoint) *fwksched.SchedulingResult {
		return &fwksched.SchedulingResult{
			ProfileResults:     map[string]*fwksched.ProfileRunResult{"decode": {TargetEndpoints: targets}},
			PrimaryProfileName: "decode",
		}
	}

	tests := []struct {
		name         string
		result       *fwksched.SchedulingResult
		wantEndpoint string
		wantRank     string
		wantOverride string
		// wantTargets lists the endpoints that the result holds for the PreRequest plugins.
		wantTargets []string
	}{
		{
			name:         "rank endpoint sets its global rank and drops fallbacks",
			result:       result(endpoint("pod1-rank-1", "10.0.0.1", 3, 2), endpoint("pod1-rank-0", "10.0.0.1", 2, 2), endpoint("pod2", "10.0.0.2", 0, 0)),
			wantEndpoint: "10.0.0.1:8000",
			wantRank:     "3",
			wantOverride: "3",
			wantTargets:  []string{"pod1-rank-1"},
		},
		{
			// pod2 has a RankIndex, as one port of a multi-port pod has, but no marker.
			name: "endpoint without the marker keeps the client's header and its fallbacks without ranks",
			result: result(endpoint("pod2", "10.0.0.2", 1, 0), endpoint("pod1-rank-1", "10.0.0.1", 1, 2),
				endpoint("pod3", "10.0.0.3", 0, 0)),
			// The EPP sets no rank here, so the rank endpoint must not get the client's.
			wantEndpoint: "10.0.0.2:8000,10.0.0.3:8000",
			wantRank:     "7",
			wantTargets:  []string{"pod2", "pod3"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dir := &Director{requestControlPlugins: *NewConfig()}
			headers := map[string]string{routing.DataParallelRankHeader: "7"}
			reqCtx := &RequestContext{
				Request:           &Request{Headers: headers},
				SchedulingRequest: &fwksched.InferenceRequest{RequestID: "req", Headers: headers},
			}

			got, err := dir.prepareRequest(ctx, reqCtx, tt.result)

			require.NoError(t, err)
			assert.Equal(t, tt.wantEndpoint, got.TargetEndpoint)
			assert.Equal(t, tt.wantRank, got.SchedulingRequest.Headers[routing.DataParallelRankHeader])
			assert.Equal(t, tt.wantOverride, got.SchedulingRequest.Headers[reqcommon.SGLangOverrideRoutedDPRankHeaderKey])
			var targets []string
			for _, target := range tt.result.ProfileResults["decode"].TargetEndpoints {
				targets = append(targets, target.GetMetadata().ID.Name)
			}
			assert.Equal(t, tt.wantTargets, targets, "the result lists only the endpoints that get the request")
		})
	}

	// A PreRequest plugin that writes or deletes the header, as endpoint-header-stamper
	// can, must not change the rank of the endpoint that the scheduler picked.
	for name, modify := range map[string]func(*fwksched.InferenceRequest){
		"a plugin that replaces the header": func(r *fwksched.InferenceRequest) { r.Headers[routing.DataParallelRankHeader] = "9" },
		"a plugin that deletes the header":  func(r *fwksched.InferenceRequest) { delete(r.Headers, routing.DataParallelRankHeader) },
		"a plugin that replaces the SGLang override": func(r *fwksched.InferenceRequest) {
			r.Headers[reqcommon.SGLangOverrideRoutedDPRankHeaderKey] = "9"
		},
	} {
		t.Run("rank endpoint keeps its rank after "+name, func(t *testing.T) {
			dir := &Director{requestControlPlugins: *NewConfig().WithPreRequestPlugins(&mockPreRequestPlugin{name: "stamper", modifyFn: modify})}
			headers := map[string]string{}
			reqCtx := &RequestContext{
				Request:           &Request{Headers: headers},
				SchedulingRequest: &fwksched.InferenceRequest{RequestID: "req", Headers: headers},
			}

			got, err := dir.prepareRequest(ctx, reqCtx, result(endpoint("pod1-rank-1", "10.0.0.1", 1, 2)))

			require.NoError(t, err)
			assert.Equal(t, "1", got.Request.Headers[routing.DataParallelRankHeader])
			assert.Equal(t, "1", got.Request.Headers[reqcommon.SGLangOverrideRoutedDPRankHeaderKey])
		})
	}

	// The P/D sidecar writes routed_dp_rank into each leg's body itself, and a
	// sidecar that copies the override onto prefill would send it the decode rank.
	for _, header := range routing.HeaderNames(routing.PrefillEndpointHeader, routing.EncoderEndpointsHeader) {
		t.Run("rank endpoint sends no SGLang override with "+header, func(t *testing.T) {
			dir := &Director{requestControlPlugins: *NewConfig().WithPreRequestPlugins(&mockPreRequestPlugin{
				name: "disagg",
				modifyFn: func(r *fwksched.InferenceRequest) {
					r.Headers[header] = "10.0.0.9:8000"
					r.Headers[reqcommon.SGLangOverrideRoutedDPRankHeaderKey] = "9"
				},
			})}
			headers := map[string]string{}
			reqCtx := &RequestContext{
				Request:           &Request{Headers: headers},
				SchedulingRequest: &fwksched.InferenceRequest{RequestID: "req", Headers: headers},
			}

			got, err := dir.prepareRequest(ctx, reqCtx, result(endpoint("pod1-rank-1", "10.0.0.1", 1, 2)))

			require.NoError(t, err)
			assert.Equal(t, "1", got.Request.Headers[routing.DataParallelRankHeader])
			assert.NotContains(t, got.Request.Headers, reqcommon.SGLangOverrideRoutedDPRankHeaderKey)
		})
	}

	// The header mutation is built from Request.Headers, so the rank must be there
	// when no header map exists yet, without dropping headers written by PreRequest
	// plugins onto SchedulingRequest.Headers.
	t.Run("rank endpoint sets its rank on a request without headers", func(t *testing.T) {
		dir := &Director{requestControlPlugins: *NewConfig().WithPreRequestPlugins(&mockPreRequestPlugin{
			name: "marker",
			modifyFn: func(r *fwksched.InferenceRequest) {
				r.Headers["x-plugin-header"] = "kept"
			},
		})}
		reqCtx := &RequestContext{
			Request:           &Request{},
			SchedulingRequest: &fwksched.InferenceRequest{RequestID: "req"},
		}

		got, err := dir.prepareRequest(ctx, reqCtx, result(endpoint("pod1-rank-1", "10.0.0.1", 1, 2)))

		require.NoError(t, err)
		assert.Equal(t, "1", got.Request.Headers[routing.DataParallelRankHeader])
		assert.Equal(t, "1", got.SchedulingRequest.Headers[routing.DataParallelRankHeader])
		assert.Equal(t, "1", got.Request.Headers[reqcommon.SGLangOverrideRoutedDPRankHeaderKey])
		assert.Equal(t, "kept", got.Request.Headers["x-plugin-header"])
	})

	// Secondary profiles (such as encode fan-out) must not repeat the same host:port
	// when multiple ranks of one pod are selected.
	t.Run("secondary profile deduplicates colocated rank endpoints by address", func(t *testing.T) {
		dir := &Director{requestControlPlugins: *NewConfig()}
		headers := map[string]string{}
		reqCtx := &RequestContext{
			Request:           &Request{Headers: headers},
			SchedulingRequest: &fwksched.InferenceRequest{RequestID: "req", Headers: headers},
		}
		res := &fwksched.SchedulingResult{
			PrimaryProfileName: "decode",
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"decode": {TargetEndpoints: []fwksched.Endpoint{endpoint("dec-rank-1", "10.0.0.1", 1, 2)}},
				"encode": {TargetEndpoints: []fwksched.Endpoint{
					endpoint("enc1-rank-0", "10.0.0.2", 0, 2),
					endpoint("enc1-rank-1", "10.0.0.2", 1, 2),
					endpoint("enc2-rank-0", "10.0.0.3", 0, 2),
				}},
			},
		}

		_, err := dir.prepareRequest(ctx, reqCtx, res)

		require.NoError(t, err)
		encTargets := make([]string, 0, len(res.ProfileResults["encode"].TargetEndpoints))
		for _, ep := range res.ProfileResults["encode"].TargetEndpoints {
			encTargets = append(encTargets, ep.GetMetadata().ID.Name)
		}
		assert.Equal(t, []string{"enc1-rank-0", "enc2-rank-0"}, encTargets)
	})

	// The log names endpoints by ID, since ranks behind one port share an address.
	t.Run("profile endpoints for the log name each rank picked", func(t *testing.T) {
		res := &fwksched.SchedulingResult{
			PrimaryProfileName: "decode",
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"decode":  {TargetEndpoints: []fwksched.Endpoint{endpoint("dec-rank-5", "10.0.0.1", 5, 8)}},
				"prefill": {TargetEndpoints: []fwksched.Endpoint{endpoint("pre-rank-3", "10.0.0.2", 3, 8)}},
				"encode":  {TargetEndpoints: []fwksched.Endpoint{endpoint("enc", "10.0.0.3", 0, 0)}},
				"skipped": nil,
			},
		}
		assert.Equal(t, map[string][]string{
			"decode":  {"default/dec-rank-5 (dataParallelRank=5)"},
			"prefill": {"default/pre-rank-3 (dataParallelRank=3)"},
			"encode":  {"default/enc"},
		}, profileEndpointsForLog(res))
	})
}

func TestDirector_HandleResponseBody_PluginLatencyAcrossReset(t *testing.T) {
	metrics.Register()
	metrics.Reset()
	t.Cleanup(metrics.Reset)

	plugin := newTestResponseStreaming("latency-plugin")
	ctx := logutil.NewTestLoggerIntoContext(t.Context())
	ds := datastore.NewDatastore(t.Context(), nil)
	director := NewDirectorWithConfig(ds, &mockScheduler{}, nil, NewDatastoreEndpointCandidates(ds),
		NewConfig().WithResponseStreamingPlugins(plugin), "")

	newReqCtx := func(id string) *RequestContext {
		return &RequestContext{
			Request: &Request{
				ID:      id,
				Headers: map[string]string{reqcommon.RequestIDHeaderKey: id},
			},
			Response:  &Response{Headers: map[string]string{}},
			TargetPod: &fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "ns", Name: "pod"}},
		}
	}

	pluginLatencySampleCount := func(t *testing.T) uint64 {
		t.Helper()
		families, err := ctrlmetrics.Registry.Gather()
		require.NoError(t, err)
		wantType := plugin.TypedName().Type
		wantName := plugin.TypedName().Name
		for _, family := range families {
			if family.GetName() != "llm_d_epp_plugin_duration_seconds" {
				continue
			}
			for _, m := range family.GetMetric() {
				labels := make(map[string]string, len(m.GetLabel()))
				for _, l := range m.GetLabel() {
					labels[l.GetName()] = l.GetValue()
				}
				if labels["extension_point"] == fwkrh.ResponseStreamingExtensionPoint &&
					labels["plugin_type"] == wantType &&
					labels["plugin_name"] == wantName {
					return m.GetHistogram().GetSampleCount()
				}
			}
		}
		return 0
	}

	req1 := newReqCtx("req-1")
	director.HandleResponseBody(ctx, req1, false)
	director.HandleResponseBody(ctx, req1, false)
	director.HandleResponseBody(ctx, req1, true)
	require.Equal(t, uint64(3), pluginLatencySampleCount(t))

	// Resetting collectors between requests on the same Director resolves fresh
	// observers for subsequent requests.
	metrics.Reset()
	require.Zero(t, pluginLatencySampleCount(t))

	req2 := newReqCtx("req-2")
	director.HandleResponseBody(ctx, req2, false)
	director.HandleResponseBody(ctx, req2, false)
	director.HandleResponseBody(ctx, req2, true)
	require.Equal(t, uint64(3), pluginLatencySampleCount(t))

	// A single-chunk response that skips the async queue also records latency after Reset.
	metrics.Reset()
	req3 := newReqCtx("req-3")
	director.HandleResponseBody(ctx, req3, true)
	require.Equal(t, uint64(1), pluginLatencySampleCount(t))
}

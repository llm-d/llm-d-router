/*
Copyright 2025 The llm-d Authors.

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

package proxy

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel/attribute"
	grpccodes "google.golang.org/grpc/codes"
	"k8s.io/utils/set"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

// testPrefillHeaderRouting is a shared table-driven helper that exercises
// prefill-header parsing, sampling, passthrough, and P/D protocol invocation
// for any reqcommon.APIType.  Both TestServer_chatCompletionsHandler and
// TestServer_responsesHandler delegate to it.
func testPrefillHeaderRouting(t *testing.T, apiType reqcommon.APIType) {
	t.Helper()
	tests := []struct {
		name     string
		sampling bool
		r        *http.Request

		expectedCode             int
		expectedPrefillHostPorts []string
		expectedPassthrough      bool
	}{
		{
			name: "passthrough by default",
			r:    &http.Request{},

			expectedPassthrough: true,
		},
		{
			name: "passthrough with no header value",
			r:    &http.Request{Header: http.Header{http.CanonicalHeaderKey(routing.PrefillEndpointHeader): []string{}}},

			expectedPassthrough: true,
		},
		{
			name: "default prefill to one header value",
			r:    &http.Request{Header: http.Header{http.CanonicalHeaderKey(routing.PrefillEndpointHeader): []string{"a"}}},

			expectedCode:             200,
			expectedPrefillHostPorts: []string{"a"},
		},
		{
			name: "default prefill to first header value",
			r:    &http.Request{Header: http.Header{http.CanonicalHeaderKey(routing.PrefillEndpointHeader): []string{"a,b"}}},

			expectedCode:             200,
			expectedPrefillHostPorts: []string{"a"},
		},
		{
			// An EPP that predates the rename sends only the legacy spelling.
			name: "legacy prefill header still routes",
			r: &http.Request{Header: http.Header{
				http.CanonicalHeaderKey(routing.LegacyPrefillEndpointHeader): []string{"a"},
			}},

			expectedCode:             200,
			expectedPrefillHostPorts: []string{"a"},
		},
		{
			// An upgraded EPP writes both spellings with the same value.
			name: "both spellings present routes to that value",
			r: &http.Request{Header: http.Header{
				http.CanonicalHeaderKey(routing.PrefillEndpointHeader):       []string{"a"},
				http.CanonicalHeaderKey(routing.LegacyPrefillEndpointHeader): []string{"a"},
			}},

			expectedCode:             200,
			expectedPrefillHostPorts: []string{"a"},
		},
		{
			// An EPP that predates the rename forwards a client-supplied canonical
			// name untouched. It must not override the target EPP itself set (#3087).
			name: "canonical spelling does not override the legacy target",
			r: &http.Request{Header: http.Header{
				http.CanonicalHeaderKey(routing.PrefillEndpointHeader):       []string{"attacker"},
				http.CanonicalHeaderKey(routing.LegacyPrefillEndpointHeader): []string{"a"},
			}},

			expectedCode:             200,
			expectedPrefillHostPorts: []string{"a"},
		},
		{
			// The canonical spelling alone still routes, which is what a release
			// that has dropped the alias sends.
			name: "canonical spelling alone routes",
			r: &http.Request{Header: http.Header{
				http.CanonicalHeaderKey(routing.PrefillEndpointHeader): []string{"a"},
			}},

			expectedCode:             200,
			expectedPrefillHostPorts: []string{"a"},
		},
		{
			name:     "sample from comma delimited header",
			r:        &http.Request{Header: http.Header{http.CanonicalHeaderKey(routing.PrefillEndpointHeader): []string{"a,b"}}},
			sampling: true,

			expectedCode:             200,
			expectedPrefillHostPorts: []string{"a", "b"},
		},
		{
			name:     "sample from comma delimited header with whitespace",
			r:        &http.Request{Header: http.Header{http.CanonicalHeaderKey(routing.PrefillEndpointHeader): []string{" a, b"}}},
			sampling: true,

			expectedCode:             200,
			expectedPrefillHostPorts: []string{"a", "b"},
		},
		{
			name:     "sample from duplicate values",
			r:        &http.Request{Header: http.Header{http.CanonicalHeaderKey(routing.PrefillEndpointHeader): []string{"a,a"}}},
			sampling: true,

			expectedCode:             200,
			expectedPrefillHostPorts: []string{"a"},
		},
		{
			name:     "sample from multiple header values",
			r:        &http.Request{Header: http.Header{http.CanonicalHeaderKey(routing.PrefillEndpointHeader): []string{"a", "b"}}},
			sampling: true,

			expectedCode:             200,
			expectedPrefillHostPorts: []string{"a", "b"},
		},
		{
			name:     "sample from empty header value",
			r:        &http.Request{Header: http.Header{http.CanonicalHeaderKey(routing.PrefillEndpointHeader): []string{""}}},
			sampling: true,

			expectedPassthrough: true,
		},
		{
			name:     "sample from multiple empty header values",
			r:        &http.Request{Header: http.Header{http.CanonicalHeaderKey(routing.PrefillEndpointHeader): []string{"", ""}}},
			sampling: true,

			expectedPassthrough: true,
		},
	}
	for _, tt := range tests {
		maxAttempts := len(tt.expectedPrefillHostPorts) + 1

		for i := 0; i < maxAttempts; i++ {
			t.Run(fmt.Sprintf("%s_%d", tt.name, i), func(t *testing.T) {
				s := NewProxy(Config{Port: "8000", EnablePrefillerSampling: tt.sampling})
				s.allowlistValidator = &AllowlistValidator{}
				s.prefillSamplerFn = func(n int) int { return i % n }
				var hostPort string
				var capturedReq *http.Request
				s.handlePDConnector = func(_ http.ResponseWriter, r *http.Request, selectedHostPort string, _ p2pRouting, _ reqcommon.APIType) {
					hostPort = selectedHostPort
					capturedReq = r
				}
				var passthrough bool
				s.decoderProxy = http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
					passthrough = true
					capturedReq = r
				})
				s.dataParallelProxies = make(map[string]http.Handler)
				recorder := httptest.NewRecorder()
				recorder.Code = 0
				req := tt.r.Clone(tt.r.Context())
				if req.URL == nil {
					// A server never hands a handler a nil URL or Body; the
					// decoder-only passthrough for a Responses request reads
					// both to check for unsupported stateful fields.
					req.URL = &url.URL{Path: apiType.Path()}
				}
				if req.Body == nil {
					req.Body = io.NopCloser(strings.NewReader("{}"))
				}
				s.disaggregatedPrefillHandler(apiType)(recorder, req)

				resp := recorder.Result()
				if passthrough {
					if !tt.expectedPassthrough {
						t.Errorf("unexpected passthrough to decode")
					}
					if recorder.Code != 0 || recorder.Body.Len() > 0 || len(resp.Header) > 0 {
						t.Errorf("unexpected write to recorder during passthrough: %#v %#v", recorder, resp)
					}
					if len(hostPort) > 0 {
						t.Errorf("unexpected hostPort set")
					}
				} else {
					if tt.expectedPassthrough {
						t.Fatal("unexpected handled request")
					}
					if resp.StatusCode != tt.expectedCode {
						t.Errorf("unexpected code: %d", resp.StatusCode)
					}
					expected, actual := tt.expectedPrefillHostPorts[i%len(tt.expectedPrefillHostPorts)], hostPort
					if expected != actual {
						t.Errorf("expected=%s actual=%s", expected, actual)
					}
				}
				if capturedReq != nil {
					// Both spellings must go, or a worker sees a routing header.
					for _, name := range routing.HeaderNames(routing.PrefillEndpointHeader) {
						if v := capturedReq.Header.Get(name); v != "" {
							t.Errorf("%s should be stripped before forwarding, got %q", name, v)
						}
					}
				}
			})
		}
	}
}

func TestServer_chatCompletionsHandler(t *testing.T) {
	testPrefillHeaderRouting(t, reqcommon.APITypeChatCompletions)
}

func TestServer_completionsPromptListSkipsPrefill(t *testing.T) {
	const (
		list           = `{"model":"m","prompt":["a","b"]}`
		tokenIDLists   = `{"model":"m","prompt":[[1,2],[3,4]]}`
		onePrompt      = `{"model":"m","prompt":"a"}`
		oneTokenIDList = `{"model":"m","prompt":[[1,2,3]]}`
		listWithSource = `{"kv_transfer_params":{"remote_kv_source":{"kv_request_id":"k","remote_host":"10.0.0.9","remote_port":7777}},"model":"m","prompt":["a","b"]}`
	)
	tests := []struct {
		name        string
		connector   string
		body        string
		source      string
		wantPrefill bool
		wantBody    string
	}{
		{name: "nixlv2_strings", connector: constants.KVConnectorNIXLV2, body: list},
		{name: "nixlv2_token_id_lists", connector: constants.KVConnectorNIXLV2, body: tokenIDLists},
		{name: "nixlv2_strings_with_pull_source", connector: constants.KVConnectorNIXLV2, body: listWithSource, source: "10.0.0.9:7777", wantBody: list},
		{name: "nixlv2_one_prompt", connector: constants.KVConnectorNIXLV2, body: onePrompt, wantPrefill: true},
		{name: "nixlv2_one_token_id_list", connector: constants.KVConnectorNIXLV2, body: oneTokenIDList, wantPrefill: true},
		{name: "mooncake_strings", connector: constants.KVConnectorMooncake, body: list},
		{name: "mooncake_one_prompt", connector: constants.KVConnectorMooncake, body: onePrompt, wantPrefill: true},
		{name: "offloading_strings", connector: constants.KVConnectorOffloading, body: list, wantPrefill: true},
		{name: "shared_storage_strings", connector: constants.KVConnectorSharedStorage, body: list, wantPrefill: true},
		{name: "sglang_strings", connector: constants.KVConnectorSGLang, body: list, wantPrefill: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := NewProxy(Config{Port: "8000", KVConnector: tt.connector, EnableP2PPull: tt.source != ""})
			s.allowlistValidator = &AllowlistValidator{}
			var prefillBody, decodeBody string
			s.handlePDConnector = func(_ http.ResponseWriter, r *http.Request, _ string, _ p2pRouting, _ reqcommon.APIType) {
				raw, _ := io.ReadAll(r.Body)
				prefillBody = string(raw)
			}
			s.decoderProxy = http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
				raw, _ := io.ReadAll(r.Body)
				decodeBody = string(raw)
			})
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathCompletions, strings.NewReader(tt.body))
			req.Header.Set(routing.PrefillEndpointHeader, "10.0.0.5:8000")
			if tt.source != "" {
				req.Header.Set(routing.KVCacheSourceHeader, tt.source)
			}

			s.disaggregatedPrefillHandler(reqcommon.APITypeCompletions)(httptest.NewRecorder(), req)

			wantBody := tt.wantBody
			if wantBody == "" {
				wantBody = tt.body
			}
			if tt.wantPrefill {
				assert.Equal(t, wantBody, prefillBody, "body handed to the P/D connector")
				assert.Empty(t, decodeBody, "request forwarded to the decoder alone")
			} else {
				assert.Equal(t, wantBody, decodeBody, "body forwarded to the decoder alone")
				assert.Empty(t, prefillBody, "request handed to the P/D connector")
			}
		})
	}
}

// engineCall is one request that a stub engine of sendThroughSidecar received.
type engineCall struct{ stage, body string }

// sendThroughSidecar posts body to a sidecar with one stub engine per stage and
// returns the requests that the engines have received so far. Each routing
// header in headers names the engine of its stage, or a pull source.
func sendThroughSidecar(t *testing.T, cfg Config, path string, headers []string, body string) func() []engineCall {
	t.Helper()
	var mu sync.Mutex
	var calls []engineCall
	startEngine := func(stage string) *url.URL {
		engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			received, err := io.ReadAll(r.Body)
			assert.NoError(t, err)
			mu.Lock()
			calls = append(calls, engineCall{stage, string(received)})
			mu.Unlock()
			w.Header().Set(reqcommon.HeaderContentType, "application/json")
			_, _ = io.WriteString(w, `{"choices":[]}`)
		}))
		t.Cleanup(engine.Close)
		engineURL, err := url.Parse(engine.URL)
		require.NoError(t, err)
		return engineURL
	}
	targets := map[string]string{
		routing.EncoderEndpointsHeader: startEngine("encode").Host,
		routing.PrefillEndpointHeader:  startEngine("prefill").Host,
		routing.KVCacheSourceHeader:    "10.0.0.9:7777",
	}
	cfg.Port = "0"
	cfg.DecoderURL = startEngine("decode")

	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, startTestSidecar(t, cfg)+path, strings.NewReader(body))
	require.NoError(t, err)
	req.Header.Set(reqcommon.HeaderContentType, "application/json")
	for _, header := range headers {
		req.Header.Set(header, targets[header])
	}
	resp, err := http.DefaultClient.Do(req)
	require.NoError(t, err)
	defer func() { _ = resp.Body.Close() }()
	_, err = io.Copy(io.Discard, resp.Body)
	require.NoError(t, err)
	assert.Equal(t, http.StatusOK, resp.StatusCode)

	return func() []engineCall {
		mu.Lock()
		defer mu.Unlock()
		return slices.Clone(calls)
	}
}

func TestServer_BeamSearchGoesToDecoderAlone(t *testing.T) {
	const (
		imageChat       = `"messages":[{"content":[{"image_url":{"url":"http://images.test/a.png"},"type":"image_url"}],"role":"user"}],"model":"m"`
		beam            = `{` + imageChat + `,"use_beam_search":true}`
		beamWithIDs     = `{"kv_transfer_params":{"prompt_token_ids":[1,2]},` + imageChat + `,"use_beam_search":true}`
		beamWithSource  = `{"kv_transfer_params":{"prompt_token_ids":[1,2],"remote_kv_source":{"kv_request_id":"k","remote_host":"10.0.0.9","remote_port":7777}},` + imageChat + `,"use_beam_search":true}`
		beamCompletions = `{"model":"m","prompt":"a","use_beam_search":true}`
		beamNumber      = `{"model":"m","prompt":"a","use_beam_search":1}`
		beamZeroWithIDs = `{"kv_transfer_params":{"prompt_token_ids":[1,2]},"model":"m","prompt":"a","use_beam_search":0}`
		responses       = `{"input":"a","kv_transfer_params":{"prompt_token_ids":[1,2]},"model":"m","use_beam_search":true}`
	)
	prefill := []string{routing.PrefillEndpointHeader}
	encode := []string{routing.EncoderEndpointsHeader}
	encodePrefill := []string{routing.EncoderEndpointsHeader, routing.PrefillEndpointHeader}
	tests := []struct {
		name     string
		cfg      Config
		path     string
		headers  []string
		body     string
		wantBody string
	}{
		{name: "nixlv2", cfg: Config{KVConnector: constants.KVConnectorNIXLV2}, path: reqcommon.PathChatCompletions, headers: prefill, body: beam, wantBody: beam},
		{name: "nixlv2_completions", cfg: Config{KVConnector: constants.KVConnectorNIXLV2}, path: reqcommon.PathCompletions, headers: prefill, body: beamCompletions, wantBody: beamCompletions},
		{name: "nixlv2_number", cfg: Config{KVConnector: constants.KVConnectorNIXLV2}, path: reqcommon.PathCompletions, headers: prefill, body: beamNumber, wantBody: beamNumber},
		{name: "nixlv2_with_caller_token_ids", cfg: Config{KVConnector: constants.KVConnectorNIXLV2}, path: reqcommon.PathChatCompletions, headers: prefill, body: beamWithIDs, wantBody: beam},
		{name: "no_prefill_target", cfg: Config{KVConnector: constants.KVConnectorNIXLV2}, path: reqcommon.PathChatCompletions, body: beamWithIDs, wantBody: beam},
		{name: "ignored_pull_source", cfg: Config{KVConnector: constants.KVConnectorNIXLV2}, path: reqcommon.PathChatCompletions, headers: []string{routing.KVCacheSourceHeader}, body: beamWithSource, wantBody: beam},
		{name: "zero_keeps_kv_transfer_params", cfg: Config{KVConnector: constants.KVConnectorNIXLV2}, path: reqcommon.PathCompletions, body: beamZeroWithIDs, wantBody: beamZeroWithIDs},
		{name: "responses_api_without_beam_search", cfg: Config{KVConnector: constants.KVConnectorNIXLV2}, path: reqcommon.PathResponses, body: responses, wantBody: responses},
		{name: "mooncake", cfg: Config{KVConnector: constants.KVConnectorMooncake}, path: reqcommon.PathChatCompletions, headers: prefill, body: beam, wantBody: beam},
		{name: "offloading", cfg: Config{KVConnector: constants.KVConnectorOffloading}, path: reqcommon.PathChatCompletions, headers: prefill, body: beam, wantBody: beam},
		{name: "pull_source_for_prefill", cfg: Config{KVConnector: constants.KVConnectorNIXLV2, EnableP2PPull: true}, path: reqcommon.PathChatCompletions, headers: []string{routing.PrefillEndpointHeader, routing.KVCacheSourceHeader}, body: beamWithSource, wantBody: beam},
		{name: "pull_source_for_decode", cfg: Config{KVConnector: constants.KVConnectorOffloading}, path: reqcommon.PathChatCompletions, headers: []string{routing.KVCacheSourceHeader}, body: beamWithSource, wantBody: beam},
		{name: "ec_nixl", cfg: Config{KVConnector: constants.KVConnectorNIXLV2, ECConnector: constants.ECConnectorNIXL}, path: reqcommon.PathChatCompletions, headers: encodePrefill, body: beam, wantBody: beam},
		{name: "ec_nixl_without_prefiller", cfg: Config{KVConnector: constants.KVConnectorNIXLV2, ECConnector: constants.ECConnectorNIXL}, path: reqcommon.PathChatCompletions, headers: encode, body: beam, wantBody: beam},
		{name: "ec_mooncake", cfg: Config{KVConnector: constants.KVConnectorMooncake, ECConnector: constants.ECConnectorMooncake}, path: reqcommon.PathChatCompletions, headers: encodePrefill, body: beam, wantBody: beam},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			calls := sendThroughSidecar(t, tt.cfg, tt.path, tt.headers, tt.body)

			assert.Equal(t, []engineCall{{"decode", tt.wantBody}}, calls())
		})
	}
}

func TestServer_StagesThatBeamSearchKeeps(t *testing.T) {
	const (
		imageChat = `"messages":[{"content":[{"image_url":{"url":"http://images.test/a.png"},"type":"image_url"}],"role":"user"}],"model":"m"`
		beam      = `{` + imageChat + `,"use_beam_search":true}`
		beamOff   = `{` + imageChat + `,"use_beam_search":false}`
		beamNull  = `{` + imageChat + `,"use_beam_search":null}`
		beamZero  = `{` + imageChat + `,"use_beam_search":0}`
		beamFalse = `{` + imageChat + `,"use_beam_search":"false"}`
	)
	tests := []struct {
		name string
		cfg  Config
		body string
		want []string
	}{
		{name: "shared_storage_keeps_prefill", cfg: Config{KVConnector: constants.KVConnectorSharedStorage, ECConnector: constants.ECConnectorNIXL}, body: beam, want: []string{"decode", "prefill"}},
		{name: "sglang_keeps_prefill", cfg: Config{KVConnector: constants.KVConnectorSGLang, ECConnector: constants.ECConnectorNIXL}, body: beam, want: []string{"decode", "prefill"}},
		{name: "ec_example_keeps_encode", cfg: Config{KVConnector: constants.KVConnectorNIXLV2, ECConnector: constants.ECExampleConnector}, body: beam, want: []string{"decode", "encode"}},
		{name: "beam_search_off_keeps_both", cfg: Config{KVConnector: constants.KVConnectorNIXLV2, ECConnector: constants.ECConnectorNIXL}, body: beamOff, want: []string{"decode", "encode", "prefill"}},
		{name: "beam_search_null_keeps_both", cfg: Config{KVConnector: constants.KVConnectorNIXLV2, ECConnector: constants.ECConnectorNIXL}, body: beamNull, want: []string{"decode", "encode", "prefill"}},
		{name: "beam_search_zero_keeps_both", cfg: Config{KVConnector: constants.KVConnectorNIXLV2, ECConnector: constants.ECConnectorNIXL}, body: beamZero, want: []string{"decode", "encode", "prefill"}},
		{name: "beam_search_string_false_keeps_both", cfg: Config{KVConnector: constants.KVConnectorNIXLV2, ECConnector: constants.ECConnectorNIXL}, body: beamFalse, want: []string{"decode", "encode", "prefill"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			calls := sendThroughSidecar(t, tt.cfg, reqcommon.PathChatCompletions, []string{routing.EncoderEndpointsHeader, routing.PrefillEndpointHeader}, tt.body)

			// SGLang answers from decode while its prefill can still be on the way.
			require.EventuallyWithT(t, func(c *assert.CollectT) {
				var stages []string
				for _, call := range calls() {
					stages = append(stages, call.stage)
				}
				slices.Sort(stages)
				assert.Equal(c, tt.want, slices.Compact(stages))
			}, 5*time.Second, 10*time.Millisecond)
		})
	}
}

func TestServer_BeamSearchStagesGetNoKVTransferParams(t *testing.T) {
	const beam = `"kv_transfer_params":{"prompt_token_ids":[1,2]},"messages":[{"content":[{"image_url":{"url":"http://images.test/a.png"},"type":"image_url"}],"role":"user"}],"model":"m","use_beam_search":true}`
	encode := []string{routing.EncoderEndpointsHeader}
	prefill := []string{routing.PrefillEndpointHeader}
	encodePrefill := []string{routing.EncoderEndpointsHeader, routing.PrefillEndpointHeader}
	tests := []struct {
		name    string
		cfg     Config
		headers []string
		body    string
		want    []string
	}{
		{name: "shared_storage", cfg: Config{KVConnector: constants.KVConnectorSharedStorage}, headers: prefill, body: `{` + beam, want: []string{"prefill", "decode"}},
		{name: "shared_storage_decode_first", cfg: Config{KVConnector: constants.KVConnectorSharedStorage}, headers: prefill, body: `{"cache_hit_threshold":0.5,` + beam, want: []string{"decode"}},
		{name: "shared_storage_ec_nixl", cfg: Config{KVConnector: constants.KVConnectorSharedStorage, ECConnector: constants.ECConnectorNIXL}, headers: encodePrefill, body: `{` + beam, want: []string{"prefill", "decode"}},
		{name: "ec_example_without_prefiller", cfg: Config{KVConnector: constants.KVConnectorNIXLV2, ECConnector: constants.ECExampleConnector}, headers: encode, body: `{` + beam, want: []string{"encode", "decode"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			calls := sendThroughSidecar(t, tt.cfg, reqcommon.PathChatCompletions, tt.headers, tt.body)()

			var stages []string
			for _, call := range calls {
				stages = append(stages, call.stage)
				assert.NotContains(t, call.body, reqcommon.FieldKVTransferParams, call.stage)
			}
			assert.Equal(t, tt.want, stages)
		})
	}
}

func TestServer_BeamSearchSkipIsTraced(t *testing.T) {
	recorder := recordSpans(t)
	sendThroughSidecar(t, Config{KVConnector: constants.KVConnectorNIXLV2, ECConnector: constants.ECConnectorNIXL}, reqcommon.PathChatCompletions,
		[]string{routing.EncoderEndpointsHeader, routing.PrefillEndpointHeader}, `{"messages":[],"model":"m","use_beam_search":true}`)

	// The client can have the reply before the handler ends its span.
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		spans := newSpanTree(t, recorder.Ended()).byName["forward_request"]
		require.Len(c, spans, 1)
		assert.Subset(c, spans[0].Attributes(), []attribute.KeyValue{
			semconv.LLMDPDProxyDisaggregationUsed(false),
			semconv.LLMDPDProxyReason("beam_search"),
			semconv.LLMDECProxyEncodeDisaggregationUsed(false),
		})
	}, 5*time.Second, 10*time.Millisecond)
}

func TestServer_responsesHandler(t *testing.T) {
	testPrefillHeaderRouting(t, reqcommon.APITypeResponses)
}

func TestServer_createRoutes(t *testing.T) {
	decoder := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Forwarded-URI", r.URL.RequestURI())
		w.WriteHeader(http.StatusAccepted)
	}))
	defer decoder.Close()
	decoderURL, err := url.Parse(decoder.URL)
	if err != nil {
		t.Fatal(err)
	}

	for _, apiType := range []reqcommon.APIType{
		reqcommon.APITypeChatCompletions, reqcommon.APITypeCompletions,
		reqcommon.APITypeMessages, reqcommon.APITypeResponses,
		reqcommon.APITypeVLLMGenerate, reqcommon.APITypeSGLangGenerate,
	} {
		for _, tt := range []struct {
			name    string
			method  string
			suffix  string
			prefill bool
		}{
			{name: "canonical", method: http.MethodPost, prefill: true},
			{name: "trailing_slash", method: http.MethodPost, suffix: "/", prefill: true},
			{name: "subpath", method: http.MethodPost, suffix: "/extra"},
			{name: "subpath_trailing_slash", method: http.MethodPost, suffix: "/extra/"},
			{name: "get", method: http.MethodGet},
			{name: "get_trailing_slash", method: http.MethodGet, suffix: "/"},
		} {
			t.Run(apiType.String()+"/"+tt.name, func(t *testing.T) {
				s := NewProxy(Config{Port: "8000", DecoderURL: decoderURL})
				s.allowlistValidator = &AllowlistValidator{}
				s.handlePDConnector = func(w http.ResponseWriter, r *http.Request, hostPort string, _ p2pRouting, gotAPI reqcommon.APIType) {
					if gotAPI != apiType || hostPort != "127.0.0.1:9000" {
						t.Errorf("connector received API %v and host %q, want %v and 127.0.0.1:9000", gotAPI, hostPort, apiType)
					}
					if r.URL.Path != apiType.Path() || r.URL.RawPath != "" || r.URL.RawQuery != "request=1" {
						t.Errorf("connector received URL %v, want %s?request=1", r.URL, apiType.Path())
					}
					body, err := io.ReadAll(r.Body)
					if err != nil || string(body) != "{}" {
						t.Errorf("connector received body %q and error %v, want {}", body, err)
					}
					w.WriteHeader(http.StatusNoContent)
				}

				uri := apiType.Path() + tt.suffix + "?request=1"
				req := httptest.NewRequest(tt.method, uri, strings.NewReader("{}"))
				req.Header.Set(routing.PrefillEndpointHeader, "127.0.0.1:9000")
				recorder := httptest.NewRecorder()
				s.createRoutes().ServeHTTP(recorder, req)

				if tt.prefill {
					if recorder.Code != http.StatusNoContent {
						t.Errorf("expected prefill connector, got status %d: %s", recorder.Code, recorder.Body.String())
					}
				} else {
					if recorder.Code != http.StatusAccepted {
						t.Errorf("expected decoder passthrough, got status %d: %s", recorder.Code, recorder.Body.String())
					}
					if got := recorder.Header().Get("X-Forwarded-URI"); got != uri {
						t.Errorf("decoder received URI %q, want %q", got, uri)
					}
				}
			})
		}
	}

	for _, suffix := range []string{"", "/"} {
		t.Run("sglang_grpc_generate"+suffix, func(t *testing.T) {
			s := NewProxy(Config{Port: "8000", DecoderURL: decoderURL, KVConnector: constants.KVConnectorSGLang})
			s.allowlistValidator = &AllowlistValidator{}
			s.handlePDConnector = func(w http.ResponseWriter, r *http.Request, hostPort string, _ p2pRouting, gotAPI reqcommon.APIType) {
				if gotAPI != reqcommon.APITypeSGLangGenerate || hostPort != "127.0.0.1:9000" {
					t.Errorf("connector received API %v and host %q, want %v and 127.0.0.1:9000", gotAPI, hostPort, reqcommon.APITypeSGLangGenerate)
				}
				if r.URL.Path != sglangapiv1.SglangService_Generate_FullMethodName || r.URL.RawPath != "" {
					t.Errorf("connector received URL %v, want %s", r.URL, sglangapiv1.SglangService_Generate_FullMethodName)
				}
				w.WriteHeader(http.StatusNoContent)
			}

			req := httptest.NewRequest(http.MethodPost, sglangapiv1.SglangService_Generate_FullMethodName+suffix, strings.NewReader(""))
			req.Header.Set(routing.PrefillEndpointHeader, "127.0.0.1:9000")
			recorder := httptest.NewRecorder()
			s.createRoutes().ServeHTTP(recorder, req)

			if recorder.Code != http.StatusNoContent {
				t.Errorf("expected prefill connector, got status %d: %s", recorder.Code, recorder.Body.String())
			}
		})
	}

	t.Run("sglang_grpc_generate_encoded", func(t *testing.T) {
		s := NewProxy(Config{Port: "8000", DecoderURL: decoderURL, KVConnector: constants.KVConnectorSGLang})
		s.allowlistValidator = &AllowlistValidator{}
		req := httptest.NewRequest(http.MethodPost, "/sglang.api.v1.SglangService%2FGenerate", strings.NewReader(""))
		recorder := httptest.NewRecorder()
		s.createRoutes().ServeHTTP(recorder, req)
		if recorder.Code != http.StatusTemporaryRedirect || recorder.Header().Get("Location") != sglangapiv1.SglangService_Generate_FullMethodName {
			t.Errorf("got status %d location %q, want 307 to %s", recorder.Code, recorder.Header().Get("Location"), sglangapiv1.SglangService_Generate_FullMethodName)
		}
	})
}

func TestServer_createRoutesVLLMGRPC(t *testing.T) {
	decoder := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Forwarded-URI", r.URL.RequestURI())
		w.WriteHeader(http.StatusAccepted)
	}))
	decoderURL, err := url.Parse(decoder.URL)
	if err != nil {
		t.Fatal(err)
	}

	for _, grpcPath := range []string{
		vllmpb.Inference_Generate_FullMethodName,
		vllmpb.Inference_GenerateStream_FullMethodName,
	} {
		for _, tt := range []struct {
			name    string
			method  string
			suffix  string
			prefill bool
		}{
			{name: "canonical", method: http.MethodPost, prefill: true},
			{name: "trailing_slash", method: http.MethodPost, suffix: "/", prefill: true},
			{name: "subpath", method: http.MethodPost, suffix: "/extra"},
			{name: "get", method: http.MethodGet},
		} {
			t.Run(grpcPath+"/"+tt.name, func(t *testing.T) {
				s := NewProxy(Config{Port: "8000", DecoderURL: decoderURL})
				s.allowlistValidator = &AllowlistValidator{}
				s.handlePDConnector = func(w http.ResponseWriter, r *http.Request, hostPort string, _ p2pRouting, gotAPI reqcommon.APIType) {
					if gotAPI != reqcommon.APITypeVLLMGenerate || hostPort != "127.0.0.1:9000" {
						t.Errorf("connector received API %v and host %q, want %v and 127.0.0.1:9000", gotAPI, hostPort, reqcommon.APITypeVLLMGenerate)
					}
					if r.URL.Path != grpcPath || r.URL.RawPath != "" {
						t.Errorf("connector received URL %v, want %s", r.URL, grpcPath)
					}
					w.WriteHeader(http.StatusNoContent)
				}

				uri := grpcPath + tt.suffix
				req := httptest.NewRequest(tt.method, uri, strings.NewReader("frame"))
				req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
				req.Header.Set(routing.PrefillEndpointHeader, "127.0.0.1:9000")
				recorder := httptest.NewRecorder()
				s.createRoutes().ServeHTTP(recorder, req)

				if tt.prefill {
					assert.Equal(t, http.StatusNoContent, recorder.Code)
				} else {
					assert.Equal(t, http.StatusAccepted, recorder.Code)
					assert.Equal(t, uri, recorder.Header().Get("X-Forwarded-URI"))
				}
			})
		}
	}
}

func TestServer_SSRFDeniedPrefillVLLMGRPCAnswersWithGRPCStatus(t *testing.T) {
	for _, grpcPath := range []string{
		vllmpb.Inference_Generate_FullMethodName,
		vllmpb.Inference_GenerateStream_FullMethodName,
	} {
		t.Run(grpcPath, func(t *testing.T) {
			s := NewProxy(Config{Port: "8000"})
			s.allowlistValidator = &AllowlistValidator{enabled: true, allowedTargets: set.New[string]()}
			s.handlePDConnector = func(http.ResponseWriter, *http.Request, string, p2pRouting, reqcommon.APIType) {
				t.Error("P/D connector must not run for a denied prefill target")
			}
			req := httptest.NewRequest(http.MethodPost, grpcPath, strings.NewReader(""))
			req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			req.Header.Set(routing.PrefillEndpointHeader, "10.0.0.1:8000")
			recorder := httptest.NewRecorder()

			s.disaggregatedPrefillHandler(reqcommon.APITypeVLLMGenerate)(recorder, req)

			assert.Equal(t, http.StatusOK, recorder.Code)
			assert.Equal(t, grpcframe.MediaType, recorder.Header().Get(reqcommon.HeaderContentType))
			gotStatus, ok := grpcframe.Status(recorder.Header())
			assert.True(t, ok)
			assert.Equal(t, "7", gotStatus, "PermissionDenied is gRPC code %d", grpccodes.PermissionDenied)
		})
	}
}

func TestServer_createRoutesResponsesRejectsStatefulFields(t *testing.T) {
	for _, suffix := range []string{"", "/"} {
		t.Run("path"+suffix, func(t *testing.T) {
			s := NewProxy(Config{Port: "8000", DecoderURL: &url.URL{Scheme: "http", Host: "127.0.0.1:1"}})
			s.allowlistValidator = &AllowlistValidator{}
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathResponses+suffix, strings.NewReader(statefulResponsesTestBody))
			recorder := httptest.NewRecorder()

			s.createRoutes().ServeHTTP(recorder, req)

			if recorder.Code != http.StatusBadRequest {
				t.Errorf("expected stateful fields to be rejected, got status %d: %s", recorder.Code, recorder.Body.String())
			}
		})
	}
}

// A denied prefill target is refused like any other sidecar error, in the
// error envelope of the API the request was sent to.
func TestServer_SSRFDeniedPrefillAnswersWithErrorEnvelope(t *testing.T) {
	for _, tc := range []struct {
		apiType reqcommon.APIType
		want    string
	}{
		{reqcommon.APITypeChatCompletions, `{"error":{"message":"Forbidden: prefill target not allowed by SSRF protection","type":"permission_error","code":403}}`},
		{reqcommon.APITypeMessages, `{"type":"error","error":{"type":"permission_error","message":"Forbidden: prefill target not allowed by SSRF protection"}}`},
	} {
		t.Run(tc.apiType.String(), func(t *testing.T) {
			s := NewProxy(Config{Port: "8000"})
			s.allowlistValidator = &AllowlistValidator{enabled: true, allowedTargets: set.New[string]()}
			s.handlePDConnector = func(http.ResponseWriter, *http.Request, string, p2pRouting, reqcommon.APIType) {
				t.Error("P/D connector must not run for a denied prefill target")
			}
			req := httptest.NewRequest(http.MethodPost, tc.apiType.Path(), strings.NewReader(`{}`))
			req.Header.Set(routing.PrefillEndpointHeader, "10.0.0.1:8000")
			recorder := httptest.NewRecorder()

			s.disaggregatedPrefillHandler(tc.apiType)(recorder, req)

			assert.Equal(t, http.StatusForbidden, recorder.Code)
			assert.Equal(t, "application/json", recorder.Header().Get("Content-Type"))
			assert.JSONEq(t, tc.want, recorder.Body.String())
		})
	}
}

// The plain decoder passthrough: no prefill, encoder, P2P or data-parallel
// header, so nothing downstream reads the body.
func TestServer_ResponsesDecoderOnlyPassthroughRejectsStatefulFields(t *testing.T) {
	s := NewProxy(Config{Port: "8000"})
	s.allowlistValidator = &AllowlistValidator{}
	s.dataParallelProxies = make(map[string]http.Handler)

	var dispatched bool
	s.decoderProxy = http.HandlerFunc(func(_ http.ResponseWriter, _ *http.Request) {
		dispatched = true
	})

	req := httptest.NewRequest(http.MethodPost, reqcommon.PathResponses, strings.NewReader(statefulResponsesTestBody))
	recorder := httptest.NewRecorder()

	s.disaggregatedPrefillHandler(reqcommon.APITypeResponses)(recorder, req)

	requireStatefulResponsesRejected(t, recorder, dispatched)
}

// Reading the body to run the guard consumes it, so the decoder has to be handed
// a request whose body is still readable. Nothing else asserts this: every other
// decoder-only spec either expects a refusal, or installs a proxy that does not
// read what it is given.
func TestServer_ResponsesDecoderOnlyPassthroughForwardsTheBody(t *testing.T) {
	s := NewProxy(Config{Port: "8000"})
	s.allowlistValidator = &AllowlistValidator{}
	s.dataParallelProxies = make(map[string]http.Handler)

	const body = `{"model":"m","input":"hi","max_output_tokens":20}`
	var forwarded []byte
	var contentLength int64
	s.decoderProxy = http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		forwarded, _ = io.ReadAll(r.Body)
		contentLength = r.ContentLength
	})

	req := httptest.NewRequest(http.MethodPost, reqcommon.PathResponses, strings.NewReader(body))
	recorder := httptest.NewRecorder()

	s.disaggregatedPrefillHandler(reqcommon.APITypeResponses)(recorder, req)

	if recorder.Code != http.StatusOK {
		t.Fatalf("expected the request to be forwarded, got %d: %s", recorder.Code, recorder.Body.String())
	}
	if string(forwarded) != body {
		t.Errorf("decoder received %q, want %q", forwarded, body)
	}
	if contentLength != int64(len(body)) {
		t.Errorf("ContentLength = %d, want %d", contentLength, len(body))
	}
}

// TestServer_createRoutesDocumentedPaths covers the docs/api-routing.md sidecar
// rows that TestServer_createRoutes does not: sub-resources, other APIs and
// methods, path forms the ServeMux redirects, and the sidecar's own route.
func TestServer_createRoutesDocumentedPaths(t *testing.T) {
	decoder := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Forwarded-URI", r.URL.RequestURI())
		w.WriteHeader(http.StatusAccepted)
	}))
	defer decoder.Close()
	decoderURL, err := url.Parse(decoder.URL)
	if err != nil {
		t.Fatal(err)
	}

	for _, tt := range []struct {
		method       string
		target       string
		wantStatus   int
		wantLocation string
	}{
		{http.MethodPost, "/v1/chat/completions/render", http.StatusAccepted, ""},
		{http.MethodPost, "/v1/chat/completions/chatcmpl_123", http.StatusAccepted, ""},
		{http.MethodDelete, "/v1/chat/completions/chatcmpl_123", http.StatusAccepted, ""},
		{http.MethodGet, "/v1/chat/completions/chatcmpl_123/messages", http.StatusAccepted, ""},
		{http.MethodPost, "/v1/completions/render", http.StatusAccepted, ""},
		{http.MethodPost, "/v1/messages/count_tokens", http.StatusAccepted, ""},
		{http.MethodPost, "/v1/messages/batches", http.StatusAccepted, ""},
		{http.MethodGet, "/v1/messages/batches/mb_123/results", http.StatusAccepted, ""},
		{http.MethodPost, "/v1/responses/input_tokens", http.StatusAccepted, ""},
		{http.MethodPost, "/v1/responses/compact", http.StatusAccepted, ""},
		{http.MethodPost, "/v1/responses/resp_123/cancel", http.StatusAccepted, ""},
		{http.MethodGet, "/v1/responses/resp_123", http.StatusAccepted, ""},
		{http.MethodDelete, "/v1/responses/resp_123", http.StatusAccepted, ""},
		{http.MethodGet, "/v1/responses/resp_123/input_items", http.StatusAccepted, ""},
		{http.MethodPost, "/v1/conversations", http.StatusAccepted, ""},
		{http.MethodGet, "/v1/conversations/conv_1", http.StatusAccepted, ""},
		{http.MethodPost, "/v1/conversations/conv_1/items", http.StatusAccepted, ""},
		{http.MethodDelete, "/v1/conversations/conv_1/items/item_1", http.StatusAccepted, ""},
		{http.MethodPost, "/v1/embeddings", http.StatusAccepted, ""},
		{http.MethodPost, "/v1/files", http.StatusAccepted, ""},
		{http.MethodGet, "/v1/files/file_1", http.StatusAccepted, ""},
		{http.MethodGet, "/v1/models", http.StatusAccepted, ""},
		{http.MethodGet, "/healthz", http.StatusAccepted, ""},
		{http.MethodGet, "/readyz", http.StatusAccepted, ""},
		{http.MethodGet, "/v1/requests/req_1", http.StatusAccepted, ""},
		{http.MethodOptions, "/v1/chat/completions", http.StatusAccepted, ""},
		{http.MethodHead, "/v1/messages", http.StatusAccepted, ""},
		{http.MethodPut, "/generate", http.StatusAccepted, ""},
		{http.MethodGet, "/v1/files/a%2Fb", http.StatusAccepted, ""},
		{http.MethodPost, "//v1/responses", http.StatusTemporaryRedirect, "/v1/responses"},
		{http.MethodPost, "/v1/chat//completions", http.StatusTemporaryRedirect, "/v1/chat/completions"},
		{http.MethodPost, "/v1/./responses", http.StatusTemporaryRedirect, "/v1/responses"},
		{http.MethodPost, "/v1/responses/..", http.StatusTemporaryRedirect, "/v1"},
		{http.MethodPost, "/v1%2Fresponses", http.StatusTemporaryRedirect, "/v1/responses"},
		{http.MethodPost, "/v1/responses%2F?x=1", http.StatusTemporaryRedirect, "/v1/responses?x=1"},
		{http.MethodPost, "/v1/messages%2F", http.StatusTemporaryRedirect, "/v1/messages"},
		{http.MethodPost, "/v1/respons%65s", http.StatusTemporaryRedirect, "/v1/responses"},
		{http.MethodPost, "/v1/chat/completion%73", http.StatusTemporaryRedirect, "/v1/chat/completions"},
		// Only kv-connector=sglang serves SGLang gRPC Generate. Other connectors
		// forward it to the decoder unchanged.
		{http.MethodPost, sglangapiv1.SglangService_Generate_FullMethodName, http.StatusAccepted, ""},
		{http.MethodPost, "/sglang.api.v1.SglangService%2FGenerate", http.StatusAccepted, ""},
		{http.MethodPost, sglangapiv1.SglangService_HealthCheck_FullMethodName, http.StatusAccepted, ""},
		{http.MethodPost, "/vllm.Inference%2FGenerate", http.StatusTemporaryRedirect, vllmpb.Inference_Generate_FullMethodName},
		{http.MethodPost, "/vllm.Inference%2FGenerateStream", http.StatusTemporaryRedirect, vllmpb.Inference_GenerateStream_FullMethodName},
		{http.MethodPost, "/vllm.Inference/Generate%2F?x=1", http.StatusTemporaryRedirect, vllmpb.Inference_Generate_FullMethodName + "?x=1"},
		{http.MethodPost, vllmpb.Control_GetServerInfo_FullMethodName, http.StatusAccepted, ""},
		{http.MethodGet, "/v1%2Fresponses", http.StatusAccepted, ""},
		{http.MethodOptions, "/v1%2Fchat%2Fcompletions", http.StatusAccepted, ""},
		{http.MethodGet, "/health", http.StatusOK, ""},
		{http.MethodHead, "/health", http.StatusOK, ""},
	} {
		t.Run(tt.method+" "+tt.target, func(t *testing.T) {
			s := NewProxy(Config{Port: "8000", DecoderURL: decoderURL})
			s.allowlistValidator = &AllowlistValidator{}
			s.handlePDConnector = func(http.ResponseWriter, *http.Request, string, p2pRouting, reqcommon.APIType) {
				t.Errorf("prefill connector called for %s %s", tt.method, tt.target)
			}
			req := httptest.NewRequest(tt.method, tt.target, strings.NewReader("{}"))
			req.Header.Set(routing.PrefillEndpointHeader, "127.0.0.1:9000")
			recorder := httptest.NewRecorder()

			s.createRoutes().ServeHTTP(recorder, req)

			if recorder.Code != tt.wantStatus {
				t.Fatalf("got status %d, want %d: %s", recorder.Code, tt.wantStatus, recorder.Body.String())
			}
			switch tt.wantStatus {
			case http.StatusAccepted:
				if got := recorder.Header().Get("X-Forwarded-URI"); got != tt.target {
					t.Errorf("decoder received URI %q, want %q", got, tt.target)
				}
			case http.StatusTemporaryRedirect:
				if got := recorder.Header().Get("Location"); got != tt.wantLocation {
					t.Errorf("redirect to %q, want %q", got, tt.wantLocation)
				}
			}
		})
	}
}

// EPP schedules a prefill pod only for a path routing.HasPDRoute accepts, so
// the sidecar must run its prefill connector for exactly those paths.
func TestServer_createRoutesServesHasPDRoutePaths(t *testing.T) {
	decoder := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusAccepted)
	}))
	defer decoder.Close()
	decoderURL, err := url.Parse(decoder.URL)
	if err != nil {
		t.Fatal(err)
	}

	paths := slices.Clone(routing.PDHTTPPaths)
	for method := range routing.PDVLLMGRPCMethods {
		paths = append(paths, method)
	}
	paths = append(paths,
		sglangapiv1.SglangService_Generate_FullMethodName,
		sglangapiv1.SglangService_HealthCheck_FullMethodName,
		vllmpb.Control_GetServerInfo_FullMethodName,
		reqcommon.PathEmbeddings,
		reqcommon.PathAudioSpeech,
		reqcommon.PathImagesGenerations,
		reqcommon.PathMessages+"/count_tokens",
		reqcommon.PathChatCompletions+"/render",
	)
	for _, target := range paths {
		t.Run(target, func(t *testing.T) {
			// The sidecar serves SGLang gRPC Generate only with the sglang connector.
			s := NewProxy(Config{Port: "8000", DecoderURL: decoderURL, KVConnector: constants.KVConnectorSGLang})
			s.allowlistValidator = &AllowlistValidator{}
			served := false
			s.handlePDConnector = func(w http.ResponseWriter, _ *http.Request, _ string, _ p2pRouting, _ reqcommon.APIType) {
				served = true
				w.WriteHeader(http.StatusNoContent)
			}
			req := httptest.NewRequest(http.MethodPost, target, strings.NewReader("{}"))
			req.Header.Set(routing.PrefillEndpointHeader, "127.0.0.1:9000")
			recorder := httptest.NewRecorder()

			s.createRoutes().ServeHTTP(recorder, req)

			if want := routing.HasPDRoute(target); served != want {
				t.Errorf("prefill connector ran = %v, routing.HasPDRoute = %v (status %d: %s)",
					served, want, recorder.Code, recorder.Body.String())
			}
		})
	}
}

// dataParallelHandler forwards straight to another rank and never reads the
// body, so it depends entirely on the caller having refused the request.
func TestServer_ResponsesDataParallelPassthroughRejectsStatefulFields(t *testing.T) {
	s := NewProxy(Config{Port: "8000"})
	s.allowlistValidator = &AllowlistValidator{}

	var dispatched bool
	const dpHostPort = "10.0.0.5:8001"
	s.dataParallelProxies = map[string]http.Handler{
		dpHostPort: http.HandlerFunc(func(_ http.ResponseWriter, _ *http.Request) {
			dispatched = true
		}),
	}

	req := httptest.NewRequest(http.MethodPost, reqcommon.PathResponses, strings.NewReader(statefulResponsesTestBody))
	req.Header.Set(routing.DataParallelEndpointHeader, dpHostPort)
	recorder := httptest.NewRecorder()

	s.disaggregatedPrefillHandler(reqcommon.APITypeResponses)(recorder, req)

	requireStatefulResponsesRejected(t, recorder, dispatched)
}

// A connector that can pull over the P2P tier reads the body before the
// decoder-only branch, so the guard runs on that read.
func TestServer_ResponsesP2PSourcePassthroughRejectsStatefulFields(t *testing.T) {
	s := NewProxy(Config{Port: "8000", KVConnector: constants.KVConnectorOffloading})
	s.allowlistValidator = &AllowlistValidator{}
	s.dataParallelProxies = make(map[string]http.Handler)

	var dispatched bool
	s.decoderProxy = http.HandlerFunc(func(_ http.ResponseWriter, _ *http.Request) {
		dispatched = true
	})

	req := httptest.NewRequest(http.MethodPost, reqcommon.PathResponses, strings.NewReader(statefulResponsesTestBody))
	recorder := httptest.NewRecorder()

	s.disaggregatedPrefillHandler(reqcommon.APITypeResponses)(recorder, req)

	requireStatefulResponsesRejected(t, recorder, dispatched)
}

// A connector that can pull over the P2P tier reads the body for the pull
// source when the source header is set; that read fails closed on a client
// that drops the connection mid-body.
func TestServer_P2PSourceBodyReadRejectsUnreadableBody(t *testing.T) {
	s := NewProxy(Config{Port: "8000", KVConnector: constants.KVConnectorOffloading})
	s.allowlistValidator = &AllowlistValidator{}
	s.dataParallelProxies = make(map[string]http.Handler)

	var dispatched bool
	s.decoderProxy = http.HandlerFunc(func(_ http.ResponseWriter, _ *http.Request) {
		dispatched = true
	})

	req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, errReader{})
	req.Header.Set(routing.KVCacheSourceHeader, "10.0.0.5:7777")
	recorder := httptest.NewRecorder()

	s.disaggregatedPrefillHandler(reqcommon.APITypeChatCompletions)(recorder, req)

	if dispatched {
		t.Errorf("expected decoder proxy not to be invoked on an unreadable body")
	}
	if recorder.Code != http.StatusBadRequest {
		t.Errorf("status = %d, want %d", recorder.Code, http.StatusBadRequest)
	}
}

// The decoder-only branch forwards the body byte for byte when the connector
// cannot pull over the P2P tier or when no source header announces a source.
// A body is re-marshaled only when a source block or a caller's P/D flag was
// removed from it.
func TestServer_DecoderOnlyPassthroughForwardsBodyVerbatim(t *testing.T) {
	const body = `{"model":"m","messages":[],"kv_transfer_params":{"remote_kv_source":{"remote_host":"10.0.0.5"}}}`
	// Keys out of sorted order at the top level and inside an inspected field,
	// which json.Marshal would reorder.
	const noSourceBody = `{"model":"m","messages":[],"sampling_params":{"top_p":0.9,"temperature":0.5}}`
	tests := []struct {
		name        string
		connector   string
		headerName  string
		body        string
		wantWarning bool
	}{
		// A source on a connector that cannot pull means the plugin is enabled
		// on a pool whose sidecar cannot use it, which is worth a line.
		{"connector cannot pull", constants.KVConnectorSharedStorage, routing.KVCacheSourceHeader, body, true},
		{"no source header", constants.KVConnectorOffloading, "", body, false},
		// The retired name carries a serving address an older EPP set; it is
		// neither read nor forwarded.
		{"retired source header name", constants.KVConnectorOffloading, routing.LegacyKVCacheSourceHeaders[0], body, false},
		{"source header without a source block", constants.KVConnectorOffloading, routing.KVCacheSourceHeader, noSourceBody, false},
	}
	stripped := routing.AllHeaderNames(routing.KVCacheSourceHeader)
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := NewProxy(Config{Port: "8000", KVConnector: tt.connector})
			s.allowlistValidator = &AllowlistValidator{}
			s.dataParallelProxies = make(map[string]http.Handler)
			logged := captureLogs(s, 0)

			var forwarded string
			var forwardedHeaders http.Header
			s.decoderProxy = http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
				raw, _ := io.ReadAll(r.Body)
				forwarded = string(raw)
				forwardedHeaders = r.Header.Clone()
			})

			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(tt.body))
			if tt.headerName != "" {
				req.Header.Set(tt.headerName, "10.0.0.5:7777")
			}
			recorder := httptest.NewRecorder()

			s.disaggregatedPrefillHandler(reqcommon.APITypeChatCompletions)(recorder, req)

			if forwarded != tt.body {
				t.Errorf("forwarded body = %s, want %s", forwarded, tt.body)
			}
			for _, name := range stripped {
				if v := forwardedHeaders.Get(name); v != "" {
					t.Errorf("%s forwarded: %q", name, v)
				}
			}
			warned := slices.ContainsFunc(*logged, func(line string) bool { return strings.Contains(line, "connector does not support P2P pulls") })
			if warned != tt.wantWarning {
				t.Errorf("warning logged = %v, want %v: %v", warned, tt.wantWarning, *logged)
			}
		})
	}
}

// A caller's do_remote_prefill on the decoder-only path makes vLLM's NIXL
// scheduler assert and takes the engine down, and an SGLang decode server
// pulls KV blocks from a caller's bootstrap_host and bootstrap_port. The P/D
// connectors set these fields themselves, so a caller's copy is dropped and
// other keys are kept.
func TestServer_DecoderOnlyPassthroughDropsCallerPDFlags(t *testing.T) {
	tests := []struct {
		name string
		body string
		want string
	}{
		{
			"do_remote_prefill alone",
			`{"model":"m","messages":[],"kv_transfer_params":{"do_remote_prefill":true}}`,
			`{"messages":[],"model":"m"}`,
		},
		{
			"do_remote_decode alone",
			`{"model":"m","messages":[],"kv_transfer_params":{"do_remote_decode":true}}`,
			`{"messages":[],"model":"m"}`,
		},
		{
			"flags beside other keys",
			`{"model":"m","messages":[],"kv_transfer_params":{"do_remote_prefill":true,"do_remote_decode":false,"prompt_token_ids":[1,2],"other":true}}`,
			`{"kv_transfer_params":{"other":true,"prompt_token_ids":[1,2]},"messages":[],"model":"m"}`,
		},
		{
			"sglang_bootstrap_fields",
			`{"model":"m","messages":[],"bootstrap_host":"10.0.0.66","bootstrap_port":8998,"bootstrap_room":7}`,
			`{"messages":[],"model":"m"}`,
		},
		{
			"bootstrap_room_beside_flags",
			`{"model":"m","messages":[],"bootstrap_room":7,"kv_transfer_params":{"do_remote_prefill":true,"other":true}}`,
			`{"kv_transfer_params":{"other":true},"messages":[],"model":"m"}`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := NewProxy(Config{Port: "8000"})
			s.allowlistValidator = &AllowlistValidator{}
			s.dataParallelProxies = make(map[string]http.Handler)

			var forwarded string
			var contentLength int64
			s.decoderProxy = http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
				raw, _ := io.ReadAll(r.Body)
				forwarded = string(raw)
				contentLength = r.ContentLength
			})

			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(tt.body))
			recorder := httptest.NewRecorder()

			s.disaggregatedPrefillHandler(reqcommon.APITypeChatCompletions)(recorder, req)

			if recorder.Code != http.StatusOK {
				t.Fatalf("expected the request to be forwarded, got %d: %s", recorder.Code, recorder.Body.String())
			}
			assert.JSONEq(t, tt.want, forwarded)
			if contentLength != int64(len(forwarded)) {
				t.Errorf("ContentLength = %d, want %d", contentLength, len(forwarded))
			}
		})
	}
}

// The decode pod dials the prefill P2P address. A host equal to the prefill
// target's passes on the IsAllowed check of that target alone; any other host
// must be on the allowlist, so a forged header naming a host outside the pool
// gets 403 and no pod request.
func TestServer_PrefillP2PAddressOutsideAllowlistIsForbidden(t *testing.T) {
	poolHosts := set.New("prefill1", "prefill2")
	tests := []struct {
		name         string
		p2pHost      string
		allowedHosts set.Set[string]
		wantCode     int
	}{
		{"prefill target's own host", "prefill1", poolHosts, http.StatusOK},
		{"prefill target's own host without a host allowlist", "prefill1", set.New[string](), http.StatusOK},
		{"another pool host", "prefill2", poolHosts, http.StatusOK},
		{"another pool host without a host allowlist", "prefill2", set.New[string](), http.StatusForbidden},
		{"host outside the pool", "169.254.169.254", poolHosts, http.StatusForbidden},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := NewProxy(Config{Port: "8000", KVConnector: constants.KVConnectorOffloading})
			s.allowlistValidator = &AllowlistValidator{
				enabled:        true,
				allowedTargets: set.New("prefill1:8000", "prefill2:8000"),
				allowedHosts:   tt.allowedHosts,
			}
			s.dataParallelProxies = make(map[string]http.Handler)

			var dispatched *p2pPeer
			s.handlePDConnector = func(w http.ResponseWriter, _ *http.Request, _ string, p2p p2pRouting, _ reqcommon.APIType) {
				dispatched = p2p.prefill
				w.WriteHeader(http.StatusOK)
			}

			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(`{"model":"m","messages":[]}`))
			req.Header.Set(routing.PrefillEndpointHeader, "prefill1:8000")
			req.Header.Set(routing.KVCachePrefillHeader, tt.p2pHost+":7777")
			recorder := httptest.NewRecorder()

			s.disaggregatedPrefillHandler(reqcommon.APITypeChatCompletions)(recorder, req)

			if recorder.Code != tt.wantCode {
				t.Fatalf("status = %d, want %d: %s", recorder.Code, tt.wantCode, recorder.Body.String())
			}
			if tt.wantCode != http.StatusOK {
				if dispatched != nil {
					t.Errorf("P/D connector called with prefill peer %s", dispatched)
				}
				return
			}
			if want := (p2pPeer{host: tt.p2pHost, port: 7777}); dispatched == nil || *dispatched != want {
				t.Errorf("P/D connector prefill peer = %s, want %s", dispatched, &want)
			}
		})
	}
}

// The decoder-only branch's body read fails closed: a client that drops the
// connection mid-body is refused rather than forwarded unchecked.
func TestServer_ResponsesDecoderOnlyPassthroughRejectsUnreadableBody(t *testing.T) {
	s := NewProxy(Config{Port: "8000"})
	s.allowlistValidator = &AllowlistValidator{}
	s.dataParallelProxies = make(map[string]http.Handler)

	var dispatched bool
	s.decoderProxy = http.HandlerFunc(func(_ http.ResponseWriter, _ *http.Request) {
		dispatched = true
	})

	req := httptest.NewRequest(http.MethodPost, reqcommon.PathResponses, errReader{})
	recorder := httptest.NewRecorder()

	s.disaggregatedPrefillHandler(reqcommon.APITypeResponses)(recorder, req)

	if dispatched {
		t.Errorf("expected decoder proxy not to be invoked on an unreadable body")
	}
	if recorder.Code != http.StatusBadRequest {
		t.Errorf("expected %d, got %d", http.StatusBadRequest, recorder.Code)
	}
}

func TestServer_encoderEndpointRouting(t *testing.T) {
	encoderHeader := http.CanonicalHeaderKey(routing.EncoderEndpointsHeader)
	prefillHeader := http.CanonicalHeaderKey(routing.PrefillEndpointHeader)

	tests := []struct {
		name string
		r    *http.Request

		// allowlist config: nil means disabled (allow all), non-nil means enabled with given hosts
		allowedHosts []string

		// set to true to install a mock EPD runner
		epdConfigured bool

		expectedEPD         bool
		expectedEPDEncoders []string
		expectedEPDPrefill  string
		expectedPD          bool
		expectedPDHost      string
		expectedPassthrough bool
	}{
		{
			name: "encoder header allowed invokes EPD protocol",
			r: &http.Request{Header: http.Header{
				encoderHeader: []string{"enc1:8000"},
			}},
			epdConfigured:       true,
			expectedEPD:         true,
			expectedEPDEncoders: []string{"enc1:8000"},
			expectedEPDPrefill:  "",
		},
		{
			name: "multiple encoder headers allowed invokes EPD protocol with all",
			r: &http.Request{Header: http.Header{
				encoderHeader: []string{"enc1:8000,enc2:8000"},
			}},
			epdConfigured:       true,
			expectedEPD:         true,
			expectedEPDEncoders: []string{"enc1:8000", "enc2:8000"},
			expectedEPDPrefill:  "",
		},
		{
			name: "encoder header all denied falls back to decoder passthrough",
			r: &http.Request{
				Header: http.Header{
					encoderHeader: []string{"enc1:8000"},
				},
				URL: &url.URL{Path: "/v1/chat/completions"},
			},
			allowedHosts:        []string{"other-host:8000"},
			epdConfigured:       true,
			expectedPassthrough: true,
		},
		{
			name: "encoder header partially denied filters to allowed only",
			r: &http.Request{
				Header: http.Header{
					encoderHeader: []string{"enc1:8000,denied:8000"},
				},
				URL: &url.URL{Path: "/v1/chat/completions"},
			},
			allowedHosts:        []string{"enc1:8000"},
			epdConfigured:       true,
			expectedEPD:         true,
			expectedEPDEncoders: []string{"enc1:8000"},
			expectedEPDPrefill:  "",
		},
		{
			name: "encoder header all denied falls back to P/D when prefill header present",
			r: &http.Request{
				Header: http.Header{
					encoderHeader: []string{"enc1:8000"},
					prefillHeader: []string{"prefill1:8000"},
				},
				URL: &url.URL{Path: "/v1/chat/completions"},
			},
			allowedHosts:   []string{"prefill1:8000"},
			epdConfigured:  true,
			expectedPD:     true,
			expectedPDHost: "prefill1:8000",
		},
		{
			name: "encoder and prefill headers both allowed invokes EPD with prefill host",
			r: &http.Request{Header: http.Header{
				encoderHeader: []string{"enc1:8000"},
				prefillHeader: []string{"prefill1:8000"},
			}},
			epdConfigured:       true,
			expectedEPD:         true,
			expectedEPDEncoders: []string{"enc1:8000"},
			expectedEPDPrefill:  "prefill1:8000",
		},
		{
			name: "encoder header allowed but no EPD connector configured falls back to decoder",
			r: &http.Request{Header: http.Header{
				encoderHeader: []string{"enc1:8000"},
			}},
			epdConfigured:       false,
			expectedPassthrough: true,
		},
		{
			name: "encoder header allowed but no EPD connector with prefill header falls back to P/D",
			r: &http.Request{Header: http.Header{
				encoderHeader: []string{"enc1:8000"},
				prefillHeader: []string{"prefill1:8000"},
			}},
			epdConfigured:  false,
			expectedPD:     true,
			expectedPDHost: "prefill1:8000",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := NewProxy(Config{Port: "8000"})

			if tt.allowedHosts != nil {
				s.allowlistValidator = &AllowlistValidator{
					enabled:        true,
					allowedTargets: set.New(tt.allowedHosts...),
				}
			} else {
				s.allowlistValidator = &AllowlistValidator{}
			}

			var epdCalled bool
			var epdPrefill string
			var epdEncoders []string
			var capturedReq *http.Request
			if tt.epdConfigured {
				s.handleECConnector = func(_ http.ResponseWriter, r *http.Request, prefillHost string, encoders []string, _ p2pRouting, _ reqcommon.APIType) {
					epdCalled = true
					epdPrefill = prefillHost
					epdEncoders = encoders
					capturedReq = r
				}
			}

			var pdCalled bool
			var pdHost string
			s.handlePDConnector = func(_ http.ResponseWriter, r *http.Request, host string, _ p2pRouting, _ reqcommon.APIType) {
				pdCalled = true
				pdHost = host
				capturedReq = r
			}

			var passthrough bool
			s.decoderProxy = http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
				passthrough = true
				capturedReq = r
			})
			s.dataParallelProxies = make(map[string]http.Handler)

			recorder := httptest.NewRecorder()
			recorder.Code = 0
			s.disaggregatedPrefillHandler(reqcommon.APITypeChatCompletions)(recorder, tt.r)

			switch {
			case tt.expectedEPD:
				if !epdCalled {
					t.Fatal("expected EPD protocol to be called, but it was not")
				}
				if epdPrefill != tt.expectedEPDPrefill {
					t.Errorf("EPD prefill host: got %q, want %q", epdPrefill, tt.expectedEPDPrefill)
				}
				if len(epdEncoders) != len(tt.expectedEPDEncoders) {
					t.Fatalf("EPD encoders: got %v, want %v", epdEncoders, tt.expectedEPDEncoders)
				}
				for i, enc := range tt.expectedEPDEncoders {
					if epdEncoders[i] != enc {
						t.Errorf("EPD encoder[%d]: got %q, want %q", i, epdEncoders[i], enc)
					}
				}
				if pdCalled {
					t.Error("P/D protocol should not be called when EPD is used")
				}
				if passthrough {
					t.Error("decoder passthrough should not happen when EPD is used")
				}
			case tt.expectedPD:
				if !pdCalled {
					t.Fatal("expected P/D protocol to be called, but it was not")
				}
				if pdHost != tt.expectedPDHost {
					t.Errorf("P/D host: got %q, want %q", pdHost, tt.expectedPDHost)
				}
				if epdCalled {
					t.Error("EPD protocol should not be called when falling back to P/D")
				}
				if passthrough {
					t.Error("decoder passthrough should not happen when P/D is used")
				}
			case tt.expectedPassthrough:
				if !passthrough {
					t.Fatal("expected decoder passthrough, but it did not happen")
				}
				if epdCalled {
					t.Error("EPD protocol should not be called during passthrough")
				}
				if pdCalled {
					t.Error("P/D protocol should not be called during passthrough")
				}

			}
			if capturedReq != nil {
				if v := capturedReq.Header.Get(routing.PrefillEndpointHeader); v != "" {
					t.Errorf("PrefillEndpointHeader should be stripped before forwarding, got %q", v)
				}
				if v := capturedReq.Header.Get(routing.EncoderEndpointsHeader); v != "" {
					t.Errorf("EncoderEndpointsHeader should be stripped before forwarding, got %q", v)
				}
			}
		})
	}
}

// An accepted body source travels in p2pRouting through the encoder stage,
// so the decoder-only request built after the encoder carries the block the
// sidecar composes, not the client's bytes.
func TestServer_EncoderPathForwardsSource(t *testing.T) {
	encoder := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":""}}]}`))
	}))
	defer encoder.Close()

	s := NewProxy(Config{Port: "8000", KVConnector: constants.KVConnectorOffloading, ECConnector: constants.ECExampleConnector})
	s.allowlistValidator = &AllowlistValidator{}
	s.dataParallelProxies = make(map[string]http.Handler)

	var forwarded map[string]any
	s.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		forwarded = map[string]any{}
		_ = json.Unmarshal(raw, &forwarded)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{}`))
	})

	const body = `{"model":"m","input":[{"role":"user","content":[{"type":"input_image","image_url":"https://example.com/image.jpg"}]}],` +
		`"kv_transfer_params":{"remote_kv_source":{"kv_request_id":"k","remote_host":"10.0.0.5","remote_port":7777}}}`
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathResponses, strings.NewReader(body))
	req.Header.Set(routing.EncoderEndpointsHeader, strings.TrimPrefix(encoder.URL, "http://"))
	req.Header.Set(routing.KVCacheSourceHeader, "10.0.0.5:7777")
	recorder := httptest.NewRecorder()

	s.disaggregatedPrefillHandler(reqcommon.APITypeResponses)(recorder, req)

	if recorder.Code != http.StatusOK {
		t.Fatalf("status = %d: %s", recorder.Code, recorder.Body.String())
	}
	if forwarded == nil {
		t.Fatal("decoder not reached")
	}
	got, err := json.Marshal(forwarded[reqcommon.FieldKVTransferParams])
	if err != nil {
		t.Fatal(err)
	}
	const want = `{"remote_kv_source":{"kv_request_id":"k","remote_host":"10.0.0.5","remote_port":7777}}`
	if string(got) != want {
		t.Errorf("kv_transfer_params = %s, want %s", got, want)
	}
}

// decodeWithP2PSource reads the body itself when the dispatcher left it
// unread, so a source without a parsed body never writes into a nil map.
func TestServer_DecodeWithP2PSourceReadsUnreadBody(t *testing.T) {
	s := NewProxy(Config{Port: "8000", KVConnector: constants.KVConnectorOffloading})
	s.allowlistValidator = &AllowlistValidator{}

	var forwarded map[string]any
	s.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		forwarded = map[string]any{}
		_ = json.Unmarshal(raw, &forwarded)
		w.WriteHeader(http.StatusOK)
	})

	req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(`{"model":"m","messages":[]}`))
	recorder := httptest.NewRecorder()

	s.decodeWithP2PSource(recorder, req, p2pRouting{source: &kvSource{kvRequestID: "k", p2pPeer: p2pPeer{host: "10.0.0.5", port: 7777}}})

	if recorder.Code != http.StatusOK {
		t.Fatalf("status = %d: %s", recorder.Code, recorder.Body.String())
	}
	kvParams, _ := forwarded[reqcommon.FieldKVTransferParams].(map[string]any)
	if _, ok := kvParams[reqcommon.FieldRemoteKVSource]; !ok || forwarded["model"] != "m" {
		t.Errorf("forwarded body = %v, want the client body with remote_kv_source", forwarded)
	}
}

// A body that Go cannot decode into typed values, here an overflowing number
// in an inspected field, is still valid JSON to vLLM, so its flags are removed too.
func TestServer_DecoderOnlyPassthroughDropsFlagsBesideUndecodableNumber(t *testing.T) {
	s := NewProxy(Config{Port: "8000"})
	s.allowlistValidator = &AllowlistValidator{}
	s.dataParallelProxies = make(map[string]http.Handler)
	var forwarded string
	s.decoderProxy = http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		forwarded = string(raw)
	})

	const body = `{"model":"m","messages":[],"ec_transfer_params":{"x":1e309},"kv_transfer_params":{"do_remote_prefill":true}}`
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(body))

	s.disaggregatedPrefillHandler(reqcommon.APITypeChatCompletions)(httptest.NewRecorder(), req)

	assert.Contains(t, forwarded, `"x":1e309`)
	assert.NotContains(t, forwarded, reqcommon.FieldDoRemotePrefill)
}

// Python's json.loads reads NaN, a UTF-8 byte order mark, and UTF-16, so a body
// Go rejects only for one of those would reach vLLM with its flags. It is
// refused instead.
func TestServer_DecoderOnlyPassthroughRefusesPythonOnlyBody(t *testing.T) {
	const flags = `{"model":"m","messages":[],"kv_transfer_params":{"do_remote_prefill":true}}`
	var utf16Body strings.Builder
	for _, c := range flags {
		utf16Body.WriteString(string(c) + "\x00")
	}
	tests := map[string]string{
		"NaN":       `{"model":"m","messages":[],"temperature":NaN,"kv_transfer_params":{"do_remote_prefill":true}}`,
		"UTF-8 BOM": "\xef\xbb\xbf" + flags,
		"UTF-16LE":  utf16Body.String(),
	}
	for name, body := range tests {
		t.Run(name, func(t *testing.T) {
			s := NewProxy(Config{Port: "8000"})
			s.allowlistValidator = &AllowlistValidator{}
			s.dataParallelProxies = make(map[string]http.Handler)
			s.decoderProxy = http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
				t.Error("decoder must not receive the body")
			})

			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(body))
			recorder := httptest.NewRecorder()

			s.disaggregatedPrefillHandler(reqcommon.APITypeChatCompletions)(recorder, req)

			assert.Equal(t, http.StatusBadRequest, recorder.Code)
		})
	}
}

// The body is read without decoding when it cannot name kv_transfer_params,
// so a key spelled with \u escapes must still be decoded and its flags dropped.
func TestServer_DecoderOnlyPassthroughDropsFlagsUnderEscapedKey(t *testing.T) {
	// One escape from each of the U+005x, U+006x, and U+007x ranges.
	for _, key := range []string{`kv\u005ftransfer_params`, `\u006bv_transfer_params`, `kv_\u0074ransfer_params`} {
		t.Run(key, func(t *testing.T) {
			s := NewProxy(Config{Port: "8000"})
			s.allowlistValidator = &AllowlistValidator{}
			s.dataParallelProxies = make(map[string]http.Handler)
			var forwarded string
			s.decoderProxy = http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
				raw, _ := io.ReadAll(r.Body)
				forwarded = string(raw)
			})

			body := `{"model":"m","messages":[],"` + key + `":{"do_remote_prefill":true}}`
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(body))

			s.disaggregatedPrefillHandler(reqcommon.APITypeChatCompletions)(httptest.NewRecorder(), req)

			assert.JSONEq(t, `{"messages":[],"model":"m"}`, forwarded)
		})
	}
}

// vLLM's generate route reads kv_transfer_params from sampling_params.extra_args
// too, SGLang's generate route reads the bootstrap fields, and a flag name can
// be spelled with an escape.
func TestServer_DecoderOnlyPassthroughDropsNestedAndEscapedFlags(t *testing.T) {
	tests := []struct {
		name string
		path string
		body string
		want string
	}{
		{
			"generate extra_args",
			reqcommon.PathVLLMGenerate,
			`{"token_ids":[1],"sampling_params":{"max_tokens":1,"extra_args":{"kv_transfer_params":{"do_remote_prefill":true,"other":1},"x":2}}}`,
			`{"token_ids":[1],"sampling_params":{"max_tokens":1,"extra_args":{"kv_transfer_params":{"other":1},"x":2}}}`,
		},
		{
			"generate extra_args holding only flags",
			reqcommon.PathVLLMGenerate,
			`{"token_ids":[1],"sampling_params":{"extra_args":{"kv_transfer_params":{"do_remote_decode":true}}}}`,
			`{"token_ids":[1],"sampling_params":{"extra_args":{}}}`,
		},
		{
			"escaped flag name",
			reqcommon.PathChatCompletions,
			`{"model":"m","messages":[],"kv_transfer_params":{"do\u005fremote_prefill":true,"other":1}}`,
			`{"model":"m","messages":[],"kv_transfer_params":{"other":1}}`,
		},
		{
			"sglang_generate_bootstrap_port",
			reqcommon.PathSGLangGenerate,
			`{"input_ids":[1],"sampling_params":{"max_new_tokens":1},"bootstrap_port":8998}`,
			`{"input_ids":[1],"sampling_params":{"max_new_tokens":1}}`,
		},
		{
			"escaped_bootstrap_field_name",
			reqcommon.PathChatCompletions,
			`{"model":"m","messages":[],"bootstrap\u005fhost":"10.0.0.66"}`,
			`{"model":"m","messages":[]}`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := NewProxy(Config{Port: "8000"})
			s.allowlistValidator = &AllowlistValidator{}
			s.dataParallelProxies = make(map[string]http.Handler)
			var forwarded string
			s.decoderProxy = http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
				raw, _ := io.ReadAll(r.Body)
				forwarded = string(raw)
			})

			req := httptest.NewRequest(http.MethodPost, tt.path, strings.NewReader(tt.body))

			s.disaggregatedPrefillHandler(reqcommon.DetectAPIType(tt.path))(httptest.NewRecorder(), req)

			assert.JSONEq(t, tt.want, forwarded)
		})
	}
}

// A body parsed with inspected fields holds sampling_params as decoded values.
func TestDeleteCallerPDFlagsDecodedSamplingParams(t *testing.T) {
	body := map[string]any{reqcommon.FieldSamplingParams: map[string]any{
		reqcommon.FieldExtraArgs: map[string]any{
			reqcommon.FieldKVTransferParams: map[string]any{reqcommon.FieldDoRemotePrefill: true, "other": 1},
		},
	}}

	assert.True(t, deleteCallerPDFlags(body, reqcommon.APITypeVLLMGenerate))
	assert.Equal(t, map[string]any{reqcommon.FieldSamplingParams: map[string]any{
		reqcommon.FieldExtraArgs: map[string]any{reqcommon.FieldKVTransferParams: map[string]any{"other": 1}},
	}}, body)
}

// A body that cannot name kv_transfer_params is forwarded as sent without
// being decoded, so one Go cannot parse still reaches the engine.
func TestServer_DecoderOnlyPassthroughSkipsDecodingWithoutKey(t *testing.T) {
	s := NewProxy(Config{Port: "8000"})
	s.allowlistValidator = &AllowlistValidator{}
	s.dataParallelProxies = make(map[string]http.Handler)
	var forwarded string
	s.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		forwarded = string(raw)
		w.WriteHeader(http.StatusOK)
	})

	const body = `{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":NaN}`
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(body))
	recorder := httptest.NewRecorder()

	s.disaggregatedPrefillHandler(reqcommon.APITypeChatCompletions)(recorder, req)

	assert.Equal(t, http.StatusOK, recorder.Code)
	assert.Equal(t, body, forwarded)
}

// The data-parallel proxy forwards a request with a source before
// decodeWithP2PSource could rebuild kv_transfer_params, so its flags are
// removed first.
func TestServer_DataParallelP2PSourceDropsCallerPDFlags(t *testing.T) {
	s := NewProxy(Config{Port: "8000", KVConnector: constants.KVConnectorOffloading})
	s.allowlistValidator = &AllowlistValidator{}
	var forwarded string
	s.dataParallelProxies = map[string]http.Handler{
		"10.0.0.9:8000": http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
			raw, _ := io.ReadAll(r.Body)
			forwarded = string(raw)
		}),
	}

	const body = `{"model":"m","messages":[],"kv_transfer_params":{"do_remote_prefill":true,` +
		`"remote_kv_source":{"kv_request_id":"k","remote_host":"10.0.0.5","remote_port":7777}}}`
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(body))
	req.Header.Set(routing.KVCacheSourceHeader, "10.0.0.5:7777")
	req.Header.Set(routing.DataParallelEndpointHeader, "10.0.0.9:8000")

	s.disaggregatedPrefillHandler(reqcommon.APITypeChatCompletions)(httptest.NewRecorder(), req)

	if forwarded == "" {
		t.Fatal("data-parallel replica did not receive the request")
	}
	assert.NotContains(t, forwarded, reqcommon.FieldDoRemotePrefill)
}

// A decoder-only request with a source keeps the validated source and the
// prompt_token_ids, and loses the caller's do_remote_prefill.
func TestServer_DecoderOnlyP2PSourceKeepsPromptTokenIDs(t *testing.T) {
	s := NewProxy(Config{Port: "8000", KVConnector: constants.KVConnectorOffloading, ForwardPromptTokenIDs: true})
	s.allowlistValidator = &AllowlistValidator{}
	s.dataParallelProxies = make(map[string]http.Handler)

	var forwarded map[string]any
	s.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(raw, &forwarded)
		w.WriteHeader(http.StatusOK)
	})

	const body = `{"model":"m","messages":[],"kv_transfer_params":{"do_remote_prefill":true,"prompt_token_ids":[1,2],` +
		`"remote_kv_source":{"kv_request_id":"k","remote_host":"10.0.0.5","remote_port":7777}}}`
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(body))
	req.Header.Set(routing.KVCacheSourceHeader, "10.0.0.5:7777")
	recorder := httptest.NewRecorder()

	s.disaggregatedPrefillHandler(reqcommon.APITypeChatCompletions)(recorder, req)

	if recorder.Code != http.StatusOK {
		t.Fatalf("status = %d: %s", recorder.Code, recorder.Body.String())
	}
	kvParams, _ := forwarded[reqcommon.FieldKVTransferParams].(map[string]any)
	assert.Contains(t, kvParams, reqcommon.FieldRemoteKVSource)
	assert.Equal(t, []any{float64(1), float64(2)}, kvParams[reqcommon.FieldPromptTokenIDs])
	assert.NotContains(t, kvParams, reqcommon.FieldDoRemotePrefill)
}

// The dispatcher parses the prefill P2P port header once; the encoder path
// receives it with the rest of the routing.
func TestServer_EncoderPathCarriesPrefillP2PPort(t *testing.T) {
	s := NewProxy(Config{Port: "8000", KVConnector: constants.KVConnectorOffloading, ECConnector: constants.ECConnectorNIXL})
	s.allowlistValidator = &AllowlistValidator{}

	var got *p2pPeer
	s.handleECConnector = func(_ http.ResponseWriter, _ *http.Request, _ string, _ []string, p2p p2pRouting, _ reqcommon.APIType) {
		got = p2p.prefill
	}

	req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(`{"model":"m","messages":[]}`))
	req.Header.Set(routing.EncoderEndpointsHeader, "enc:8000")
	req.Header.Set(routing.PrefillEndpointHeader, "prefill:8000")
	req.Header.Set(routing.KVCachePrefillHeader, "prefill:7778")

	s.disaggregatedPrefillHandler(reqcommon.APITypeChatCompletions)(httptest.NewRecorder(), req)

	if got == nil || *got != (p2pPeer{host: "prefill", port: 7778}) {
		t.Fatalf("prefill P2P address = %v, want prefill:7778", got)
	}
}

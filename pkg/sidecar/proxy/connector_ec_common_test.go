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

package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

// TestRequestInput pins requestInput's own contract: extractMMItems returns an
// empty slice on the error path too, so a caller-level test cannot tell a
// malformed input from an absent one.
func TestRequestInput(t *testing.T) {
	tests := []struct {
		name      string
		input     any
		absent    bool
		wantItems int
		wantErr   bool
	}{
		{
			name:   "absent input",
			absent: true,
		},
		{
			name:      "input array",
			input:     json.RawMessage(`[{"role":"user"},{"role":"user"}]`),
			wantItems: 2,
		},
		{
			name:  "bare string is a single text turn",
			input: json.RawMessage(`"hello"`),
		},
		{
			name:  "explicit null is treated as absent",
			input: json.RawMessage(`null`),
		},
		{
			name:    "object",
			input:   json.RawMessage(`{"role":"user"}`),
			wantErr: true,
		},
		{
			name:    "number",
			input:   json.RawMessage(`42`),
			wantErr: true,
		},
		{
			name:    "bool",
			input:   json.RawMessage(`true`),
			wantErr: true,
		},
		// requestMessages accepts an already-decoded slice; requestInput
		// refuses one, because nothing writes a decoded slice under input.
		{
			name:    "decoded slice of raw messages",
			input:   []json.RawMessage{json.RawMessage(`{"role":"user"}`)},
			wantErr: true,
		},
		{
			name:    "fully decoded array",
			input:   []any{map[string]any{"role": "user"}},
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			request := map[string]any{}
			if !tt.absent {
				request[reqcommon.FieldInput] = tt.input
			}

			items, err := requestInput(request)

			if tt.wantErr {
				assert.Error(t, err)
				assert.Nil(t, items)
				return
			}
			assert.NoError(t, err)
			assert.Len(t, items, tt.wantItems)
		})
	}
}

func TestECPipelineTokenLimits(t *testing.T) {
	tests := []struct {
		name    string
		apiType reqcommon.APIType
		path    string
		body    string
		// Output cap fields the prefill request must set to 1.
		tokenFields []string
	}{
		{
			name:        "chat",
			apiType:     reqcommon.APITypeChatCompletions,
			path:        reqcommon.PathChatCompletions,
			body:        `{"model":"m","messages":[{"role":"user","content":"hello"}],"max_tokens":80,"max_completion_tokens":90,"min_tokens":5}`,
			tokenFields: []string{reqcommon.FieldMaxTokens, reqcommon.FieldMaxCompletionTokens},
		},
		{
			name:        "responses",
			apiType:     reqcommon.APITypeResponses,
			path:        reqcommon.PathResponses,
			body:        `{"model":"m","input":"hello","max_output_tokens":800,"store":true}`,
			tokenFields: []string{reqcommon.FieldMaxOutputTokens},
		},
		{
			name:        "responses without limit",
			apiType:     reqcommon.APITypeResponses,
			path:        reqcommon.PathResponses,
			body:        `{"model":"m","input":"hello"}`,
			tokenFields: []string{reqcommon.FieldMaxOutputTokens},
		},
		{
			name:        "generate",
			apiType:     reqcommon.APITypeVLLMGenerate,
			path:        reqcommon.PathVLLMGenerate,
			body:        `{"model":"m","token_ids":[1,2],"sampling_params":{"max_tokens":800,"min_tokens":5,"temperature":0.7}}`,
			tokenFields: []string{reqcommon.FieldMaxTokens},
		},
		{
			name:        "generate without limits",
			apiType:     reqcommon.APITypeVLLMGenerate,
			path:        reqcommon.PathVLLMGenerate,
			body:        `{"model":"m","token_ids":[1,2],"sampling_params":{"temperature":0.7}}`,
			tokenFields: []string{reqcommon.FieldMaxTokens},
		},
		{
			name:        "generate without sampling params",
			apiType:     reqcommon.APITypeVLLMGenerate,
			path:        reqcommon.PathVLLMGenerate,
			body:        `{"model":"m","token_ids":[1,2]}`,
			tokenFields: []string{reqcommon.FieldMaxTokens},
		},
		{
			name:        "generate with null sampling params",
			apiType:     reqcommon.APITypeVLLMGenerate,
			path:        reqcommon.PathVLLMGenerate,
			body:        `{"model":"m","token_ids":[1,2],"sampling_params":null}`,
			tokenFields: []string{reqcommon.FieldMaxTokens},
		},
		{
			name:        "generate with non-object sampling params",
			apiType:     reqcommon.APITypeVLLMGenerate,
			path:        reqcommon.PathVLLMGenerate,
			body:        `{"model":"m","token_ids":[1,2],"sampling_params":"not-an-object"}`,
			tokenFields: []string{reqcommon.FieldMaxTokens},
		},
	}

	for _, connector := range []string{constants.ECExampleConnector, constants.ECConnectorNIXL, constants.ECConnectorMooncake} {
		t.Run(connector, func(t *testing.T) {
			for _, tt := range tests {
				t.Run(tt.name, func(t *testing.T) {
					prefillBodies := make(chan map[string]any, 1)
					prefill := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						assert.Equal(t, tt.path, r.URL.Path)
						var body map[string]any
						assert.NoError(t, json.NewDecoder(r.Body).Decode(&body))
						prefillBodies <- body
						w.Header().Set("Content-Type", "application/json")
						_, _ = w.Write([]byte(`{"kv_transfer_params":{}}`))
					}))
					defer prefill.Close()

					decodeURL, err := url.Parse("http://decoder:8000")
					require.NoError(t, err)
					srv := NewProxy(Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorNIXLV2, ECConnector: connector})
					srv.logger = log.Log
					srv.allowlistValidator = &AllowlistValidator{}
					var decodeBody map[string]any
					srv.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						assert.Equal(t, tt.path, r.URL.Path)
						assert.NoError(t, json.NewDecoder(r.Body).Decode(&decodeBody))
						w.Header().Set("Content-Type", "application/json")
						_, _ = w.Write([]byte(`{}`))
					})

					// Text-only inputs exercise the EC handoff without requiring multimodal API support.
					req := httptest.NewRequest(http.MethodPost, tt.path, strings.NewReader(tt.body))
					req.Header.Set(routing.PrefillEndpointHeader, strings.TrimPrefix(prefill.URL, "http://"))
					req.Header.Set(routing.EncoderEndpointsHeader, "encoder:8000")
					recorder := httptest.NewRecorder()
					srv.disaggregatedPrefillHandler(tt.apiType)(recorder, req)
					require.Equal(t, http.StatusOK, recorder.Code, recorder.Body.String())
					require.Len(t, prefillBodies, 1)
					prefillBody := <-prefillBodies
					require.NotNil(t, decodeBody)

					var wantPrefill, wantDecode map[string]any
					require.NoError(t, json.Unmarshal([]byte(tt.body), &wantPrefill))
					require.NoError(t, json.Unmarshal([]byte(tt.body), &wantDecode))
					limits := wantPrefill
					if tt.apiType == reqcommon.APITypeVLLMGenerate {
						limits, _ = wantPrefill[reqcommon.FieldSamplingParams].(map[string]any)
						if limits == nil {
							limits = make(map[string]any)
							wantPrefill[reqcommon.FieldSamplingParams] = limits
						}
					}
					for _, field := range tt.tokenFields {
						limits[field] = float64(1)
					}
					// The prefill request drops min_tokens; see reqcommon.CapSingleToken.
					delete(limits, reqcommon.FieldMinTokens)
					wantPrefill[reqcommon.FieldStream] = false
					wantPrefill[reqcommon.FieldCacheHitThreshold] = float64(0)
					if tt.apiType == reqcommon.APITypeResponses {
						// The synthetic prefill leg pins store so it leaves no
						// stored response object behind. The responses case sends
						// store: true, so the wantDecode compare below pins that
						// the decode leg forwards the client's own value.
						wantPrefill[reqcommon.FieldStore] = false
					}
					delete(prefillBody, reqcommon.FieldKVTransferParams)
					assert.Equal(t, wantPrefill, prefillBody)

					delete(decodeBody, reqcommon.FieldKVTransferParams)
					delete(decodeBody, reqcommon.FieldCacheHitThreshold)
					assert.Equal(t, wantDecode, decodeBody)
				})
			}
		})
	}
}

func TestECPipelineResponsesImage(t *testing.T) {
	for _, connector := range []string{constants.ECExampleConnector, constants.ECConnectorNIXL} {
		t.Run(connector, func(t *testing.T) {
			var encoderCalls atomic.Int32
			encoder := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				encoderCalls.Add(1)
				var body map[string]any
				assert.NoError(t, json.NewDecoder(r.Body).Decode(&body))

				// The encoder is addressed with the client's own API, so a
				// Responses request's input_image part arrives unmodified
				// under input, not reshaped into chat completions' messages.
				assert.Equal(t, reqcommon.PathResponses, r.URL.Path)
				input, ok := body["input"].([]any)
				require.True(t, ok, "encoder request must carry input")
				require.Len(t, input, 1)
				msg, ok := input[0].(map[string]any)
				require.True(t, ok)
				content, ok := msg["content"].([]any)
				require.True(t, ok)
				require.Len(t, content, 1)
				part, ok := content[0].(map[string]any)
				require.True(t, ok)
				assert.Equal(t, "input_image", part["type"])
				assert.Equal(t, "https://example.com/image.jpg", part["image_url"])

				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte(`{"choices":[{"message":{"content":""}}],"ec_transfer_params":{"hash-0":{"peer_host":"10.0.0.1"}}}`))
			}))
			defer encoder.Close()

			var prefillECParams any
			prefill := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var body map[string]any
				assert.NoError(t, json.NewDecoder(r.Body).Decode(&body))
				prefillECParams = body[reqcommon.FieldECTransferParams]
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"kv_transfer_params":{}}`))
			}))
			defer prefill.Close()

			decodeURL, err := url.Parse("http://decoder:8000")
			require.NoError(t, err)
			srv := NewProxy(Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorNIXLV2, ECConnector: connector})
			srv.logger = log.Log
			srv.allowlistValidator = &AllowlistValidator{}
			var decodeCalls atomic.Int32
			srv.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				decodeCalls.Add(1)
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{}`))
			})

			body := `{"model":"m","input":[{"role":"user","content":[{"type":"input_text","text":"what is this?"},{"type":"input_image","image_url":"https://example.com/image.jpg"}]}]}`
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathResponses, strings.NewReader(body))
			req.Header.Set(routing.PrefillEndpointHeader, strings.TrimPrefix(prefill.URL, "http://"))
			req.Header.Set(routing.EncoderEndpointsHeader, strings.TrimPrefix(encoder.URL, "http://"))
			recorder := httptest.NewRecorder()
			srv.disaggregatedPrefillHandler(reqcommon.APITypeResponses)(recorder, req)

			require.Equal(t, http.StatusOK, recorder.Code, recorder.Body.String())
			assert.Equal(t, int32(1), encoderCalls.Load(), "the encoder must be called for a Responses request carrying an image")
			assert.Equal(t, int32(1), decodeCalls.Load(), "the pipeline must still reach the decoder after the encoder/prefill stages")

			// Merging the encoder's params into the prefill body is what the
			// ec-nixl connector exists to do: without this the pipeline can
			// reach every stage in order and still prime nothing the prefiller
			// can look up. ec-example primes by status alone and merges nothing.
			if connector == constants.ECConnectorNIXL {
				assert.Equal(t,
					map[string]any{"hash-0": map[string]any{"peer_host": "10.0.0.1"}},
					prefillECParams,
					"the encoder's ec_transfer_params must reach the prefiller")
			} else {
				assert.Nil(t, prefillECParams, "ec-example must not synthesize ec_transfer_params")
			}
		})
	}
}

// TestECPipelineForwardsAuthorization pins that the encoder fan-out carries the
// client's Authorization header, as the prefill and decode legs do: vLLM pods
// started with --api-key answer 401 on /v1/* to a request without it.
func TestECPipelineForwardsAuthorization(t *testing.T) {
	const auth = "Bearer k"
	requireAuth := func(calls *atomic.Int32, resp string) http.HandlerFunc {
		return func(w http.ResponseWriter, r *http.Request) {
			calls.Add(1)
			if r.Header.Get("Authorization") != auth {
				w.WriteHeader(http.StatusUnauthorized)
				_, _ = w.Write([]byte(`{"error":"Unauthorized"}`))
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(resp))
		}
	}

	tests := []struct {
		connector   string
		ecParams    string
		mooncakeZMQ int
	}{
		{connector: constants.ECExampleConnector, ecParams: `{"hash-0":{"peer_host":"10.0.0.1"}}`},
		{connector: constants.ECConnectorNIXL, ecParams: `{"hash-0":{"peer_host":"10.0.0.1"}}`},
		{connector: constants.ECConnectorMooncake, ecParams: `{"h":{"metadata":{},"item_indices":[0]}}`, mooncakeZMQ: 19019},
	}
	for _, tt := range tests {
		t.Run(tt.connector, func(t *testing.T) {
			var encoderCalls, prefillCalls, decodeCalls atomic.Int32
			encoderHandler := requireAuth(&encoderCalls,
				`{"choices":[{"message":{"content":""}}],"ec_transfer_params":`+tt.ecParams+`}`)
			encoder := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				// The client's rank header names a decode worker rank, not an encoder one.
				assert.Empty(t, r.Header.Get(routing.DataParallelRankHeader))
				assert.Empty(t, r.Header.Values(reqcommon.SGLangOverrideRoutedDPRankHeaderKey))
				encoderHandler(w, r)
			}))
			defer encoder.Close()
			prefillHandler := requireAuth(&prefillCalls, `{"kv_transfer_params":{}}`)
			prefill := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				assert.Empty(t, r.Header.Values(reqcommon.SGLangOverrideRoutedDPRankHeaderKey))
				prefillHandler(w, r)
			}))
			defer prefill.Close()

			decodeURL, err := url.Parse("http://decoder:8000")
			require.NoError(t, err)
			srv := NewProxy(Config{
				Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorNIXLV2,
				ECConnector: tt.connector, ECMooncakePort: tt.mooncakeZMQ,
			})
			srv.logger = log.Log
			srv.allowlistValidator = &AllowlistValidator{}
			srv.decoderProxy = requireAuth(&decodeCalls, `{}`)

			body, err := json.Marshal(userMessageRequest(imageURLItem("https://example.com/img.jpg")))
			require.NoError(t, err)
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, bytes.NewReader(body))
			req.Header.Set("Authorization", auth)
			req.Header.Set(routing.DataParallelRankHeader, "1")
			req.Header.Set(reqcommon.SGLangOverrideRoutedDPRankHeaderKey, "1")
			req.Header.Set(routing.PrefillEndpointHeader, strings.TrimPrefix(prefill.URL, "http://"))
			req.Header.Set(routing.EncoderEndpointsHeader, strings.TrimPrefix(encoder.URL, "http://"))
			recorder := httptest.NewRecorder()
			srv.disaggregatedPrefillHandler(reqcommon.APITypeChatCompletions)(recorder, req)

			require.Equal(t, http.StatusOK, recorder.Code,
				"failed-stage=%q body=%s", recorder.Header().Get(routing.FailedStageHeader), recorder.Body.String())
			assert.Equal(t, int32(1), encoderCalls.Load())
			assert.Equal(t, int32(1), prefillCalls.Load())
			assert.Equal(t, int32(1), decodeCalls.Load())
		})
	}
}

// TestECPipelineSkipsCachedItems pins which images go to the encoder when the
// EPP reports the first ones as cached on the worker that reads the output.
func TestECPipelineSkipsCachedItems(t *testing.T) {
	images := []string{"https://example.com/0.jpg", "https://example.com/1.jpg", "https://example.com/2.jpg"}
	tests := []struct {
		name        string
		connector   string
		cachedItems string
		wantEncoded []string
	}{
		{"shared_storage_first_two_cached", constants.ECExampleConnector, "2/3", images[2:]},
		{"nixl_first_two_cached", constants.ECConnectorNIXL, "2/3", images[2:]},
		{"nixl_all_cached", constants.ECConnectorNIXL, "3/3", nil},
		{"nixl_no_header", constants.ECConnectorNIXL, "", images},
		{"nixl_other_total", constants.ECConnectorNIXL, "2/4", images},
		{"nixl_more_than_total", constants.ECConnectorNIXL, "4/3", images},
		{"nixl_not_a_number", constants.ECConnectorNIXL, "a/3", images},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var mu sync.Mutex
			var encoded []string
			encoder := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				assert.Empty(t, r.Header.Get(routing.EncoderCachedItemsHeader))
				body, err := io.ReadAll(r.Body)
				assert.NoError(t, err)
				mu.Lock()
				defer mu.Unlock()
				for _, image := range images {
					if bytes.Contains(body, []byte(image)) {
						encoded = append(encoded, image)
					}
				}
				_, _ = w.Write([]byte(`{"ec_transfer_params":{"hash":{"peer_host":"10.0.0.1"}}}`))
			}))
			defer encoder.Close()

			decodeURL, err := url.Parse("http://decoder:8000")
			require.NoError(t, err)
			srv := NewProxy(Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorNIXLV2, ECConnector: tt.connector})
			srv.logger = log.Log
			srv.allowlistValidator = &AllowlistValidator{}
			var decodeBody []byte
			srv.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				assert.Empty(t, r.Header.Get(routing.EncoderCachedItemsHeader))
				decodeBody, err = io.ReadAll(r.Body)
				assert.NoError(t, err)
				_, _ = w.Write([]byte(`{}`))
			})

			body, err := json.Marshal(userMessageRequest(imageURLItem(images[0]), imageURLItem(images[1]), imageURLItem(images[2])))
			require.NoError(t, err)
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, bytes.NewReader(body))
			req.Header.Set(routing.EncoderEndpointsHeader, strings.TrimPrefix(encoder.URL, "http://"))
			req.Header.Set(routing.EncoderCachedItemsHeader, tt.cachedItems)
			recorder := httptest.NewRecorder()
			srv.disaggregatedPrefillHandler(reqcommon.APITypeChatCompletions)(recorder, req)

			require.Equal(t, http.StatusOK, recorder.Code, recorder.Body.String())
			assert.ElementsMatch(t, tt.wantEncoded, encoded)
			for _, image := range images {
				assert.Contains(t, string(decodeBody), image)
			}
		})
	}
}

// TestHandleEC_EncoderErrorStatus pins what a failed fanout answers the client
// and that it dispatches nothing. The encoder's status is not relayed: the
// client addressed the gateway, and which of the encoders behind it refused the
// priming leg is not a distinction the client can act on.
func TestHandleEC_EncoderErrorStatus(t *testing.T) {
	handlers := map[string]func(*Server, http.ResponseWriter, *http.Request, string, []string, p2pRouting, reqcommon.APIType){
		"ec-nixl":           (*Server).handleECNIXL,
		"ec-shared-storage": (*Server).handleECSharedStorage,
		"ec-mooncake":       (*Server).handleECMooncake,
	}
	tests := []struct {
		name        string
		encoderCode int
		wantClient  int
		truncated   bool
	}{
		{"encoder rejects the body", http.StatusBadRequest, http.StatusBadGateway, false},
		{"encoder finds the body unprocessable", http.StatusUnprocessableEntity, http.StatusBadGateway, false},
		{"encoder does not serve the route", http.StatusNotFound, http.StatusBadGateway, false},
		{"encoder is at capacity", http.StatusTooManyRequests, http.StatusBadGateway, false},
		{"encoder is unavailable", http.StatusServiceUnavailable, http.StatusBadGateway, false},
		{"encoder fails internally", http.StatusInternalServerError, http.StatusBadGateway, false},
		{"encoder response is truncated", http.StatusOK, http.StatusBadGateway, true},
	}

	for name, handle := range handlers {
		for _, tt := range tests {
			t.Run(name+"/"+tt.name, func(t *testing.T) {
				encoder := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					w.Header().Set("Content-Type", "application/json")
					if tt.truncated {
						w.Header().Set("Content-Length", "100")
					}
					w.WriteHeader(tt.encoderCode)
					_, _ = w.Write([]byte(`{"error":"nope"}`))
				}))
				defer encoder.Close()

				encoderURL, err := url.Parse(encoder.URL)
				require.NoError(t, err)
				srv := NewProxy(Config{Port: "0", DecoderURL: encoderURL})
				srv.logger = log.Log

				var dispatched bool
				srv.handlePDConnector = func(http.ResponseWriter, *http.Request, string, p2pRouting, reqcommon.APIType) {
					dispatched = true
				}
				srv.decoderProxy = http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
					dispatched = true
				})

				body, err := json.Marshal(userMessageRequest(imageURLItem("https://example.com/img.jpg")))
				require.NoError(t, err)
				req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, bytes.NewReader(body))
				req = req.WithContext(context.WithValue(req.Context(), http.ServerContextKey, &http.Server{}))
				rw := httptest.NewRecorder()

				handle(srv, rw, req, "fake-prefiller:8000", []string{encoderURL.Host}, p2pRouting{}, reqcommon.APITypeChatCompletions)

				assert.False(t, dispatched, "a failed fanout must not reach the P/D connector")
				assert.Equal(t, tt.wantClient, rw.Code, "body=%s", rw.Body.String())
			})
		}
	}
}

func TestExtractMMItemsConvertsAnthropicImages(t *testing.T) {
	messages, err := json.Marshal([]any{
		map[string]any{"role": "system", "content": []any{
			map[string]any{"type": "image", "source": map[string]any{"type": "url", "url": "https://example.com/system.png"}},
		}},
		map[string]any{"role": "user", "content": []any{
			map[string]any{"type": "text", "text": "look"},
			map[string]any{"type": "image", "source": map[string]any{"type": "url", "url": "https://example.com/a.png"}},
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": "https://example.com/chat.png"}},
			map[string]any{"type": "tool_result", "tool_use_id": "toolu_1", "content": []any{
				map[string]any{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/png", "data": "aaaa"}},
				map[string]any{"type": "image", "source": map[string]any{"media_type": "image/gif", "data": "bbbb"}},
				map[string]any{"type": "image", "source": map[string]any{"type": "base64", "data": "cccc"}},
				map[string]any{"type": "image", "source": map[string]any{"url": "https://example.com/bare.png"}},
				map[string]any{"type": "tool_result", "content": []any{
					map[string]any{"type": "image", "source": map[string]any{"type": "url", "url": "https://example.com/deep.png"}},
				}},
			}},
		}},
		map[string]any{"role": "assistant", "content": []any{
			map[string]any{"type": "image", "source": map[string]any{"type": "url", "url": "https://example.com/assistant.png"}},
			map[string]any{"type": "tool_result", "tool_use_id": "toolu_2", "content": []any{
				map[string]any{"type": "image", "source": map[string]any{"type": "url", "url": "https://example.com/assistant-tool.png"}},
			}},
		}},
	})
	require.NoError(t, err)

	items := extractMMItems(log.Log, map[string]any{"messages": json.RawMessage(messages)}, reqcommon.APITypeMessages)
	urls := make([]any, 0, len(items))
	for _, item := range items {
		assert.Equal(t, reqcommon.PartTypeImageURL, item["type"])
		urls = append(urls, item["image_url"])
	}
	// A user turn's tool_result images come before its own, the order vLLM
	// renders them in.
	assert.Equal(t, []any{
		map[string]any{"url": "data:image/png;base64,aaaa"},
		map[string]any{"url": "data:image/gif;base64,bbbb"},
		map[string]any{"url": "data:image/jpeg;base64,cccc"},
		map[string]any{"url": "https://example.com/bare.png"},
		map[string]any{"url": "https://example.com/a.png"},
		map[string]any{"url": "https://example.com/assistant.png"},
	}, urls)

	// A chat completion does not speak Anthropic image blocks.
	chat, err := json.Marshal([]any{
		map[string]any{"role": "user", "content": []any{
			map[string]any{"type": "image", "source": map[string]any{"type": "url", "url": "https://example.com/a.png"}},
		}},
	})
	require.NoError(t, err)
	assert.Empty(t, extractMMItems(log.Log, map[string]any{"messages": json.RawMessage(chat)}, reqcommon.APITypeChatCompletions))
}

func TestFanoutEncoderBoundsResponse(t *testing.T) {
	decoderURL, err := url.Parse("http://decoder:8000")
	require.NoError(t, err)
	s := NewProxy(Config{DecoderURL: decoderURL})
	s.allowlistValidator = &AllowlistValidator{}
	s.encoderProxies.Add("encoder:8000", http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write(make([]byte, reqcommon.MaxPrefillResponseBytes+1))
	}))
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, nil)
	items := []map[string]any{imageURLItem("https://example.com/image.jpg")}
	err = s.fanoutEncoder(t.Context(), req, map[string]any{"model": "test"}, items, []string{"encoder:8000"}, "req", reqcommon.APITypeChatCompletions, nil, nil)
	require.ErrorIs(t, err, errPrefillResponseTooLarge)
}

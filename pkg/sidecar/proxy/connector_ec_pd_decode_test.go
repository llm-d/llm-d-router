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
	"net/http/httputil"
	"net/url"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

// TestECPDDecodeBodyAfterPrefill verifies that, behind the encoder stage, the
// shared-storage, offloading and mooncake P/D connectors run prefill with
// ec_transfer_params (prefill consumes the encoder cache) and send one decode
// request without it. shared-storage must not try decode first: the decoder
// would complete the request and prefill would never see the encoder cache.
func TestECPDDecodeBodyAfterPrefill(t *testing.T) {
	tests := []struct {
		name         string
		kvConnector  string
		wantKVParams bool
	}{
		{name: "shared_storage", kvConnector: constants.KVConnectorSharedStorage},
		{name: "offloading_p2p", kvConnector: constants.KVConnectorOffloading, wantKVParams: true},
		{name: "mooncake", kvConnector: constants.KVConnectorMooncake, wantKVParams: true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			prefillBodies := make(chan []byte, 4)
			decodeBodies := make(chan []byte, 4)
			recorder := func(out chan<- []byte, resp string) http.HandlerFunc {
				return func(w http.ResponseWriter, r *http.Request) {
					buf, _ := io.ReadAll(r.Body)
					out <- buf
					w.Header().Set("Content-Type", "application/json")
					_, _ = w.Write([]byte(resp))
				}
			}

			encoderBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"choices":[{"message":{"content":""}}],"ec_transfer_params":{"hash-0":{"peer_host":"10.0.0.1"}}}`))
			}))
			defer encoderBackend.Close()
			prefillBackend := httptest.NewServer(recorder(prefillBodies, `{"choices":[]}`))
			defer prefillBackend.Close()
			// A decoder that completes whatever it is sent, like vLLM v0.34.0 with
			// cache_hit_threshold=0: a shared-storage decode-first attempt would end the request here.
			decodeBackend := httptest.NewServer(recorder(decodeBodies, `{"choices":[{"finish_reason":"stop"}]}`))
			defer decodeBackend.Close()
			bootstrap := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"0": {"engine_id": "test-engine", "worker_addr": {"0": {"0": "10.0.0.1:5000"}}}}`))
			}))
			defer bootstrap.Close()

			encoderURL, err := url.Parse(encoderBackend.URL)
			require.NoError(t, err)
			decodeURL, err := url.Parse(decodeBackend.URL)
			require.NoError(t, err)
			bootstrapURL, err := url.Parse(bootstrap.URL)
			require.NoError(t, err)
			bootstrapPort, err := strconv.Atoi(bootstrapURL.Port())
			require.NoError(t, err)

			srv := NewProxy(Config{Port: "0", DecoderURL: decodeURL, KVConnector: tc.kvConnector, MooncakeBootstrapPort: bootstrapPort})
			srv.logger = log.Log
			srv.decoderProxy = httputil.NewSingleHostReverseProxy(decodeURL)

			prefillURL, err := url.Parse(prefillBackend.URL)
			require.NoError(t, err)
			prefillPort, err := strconv.Atoi(prefillURL.Port())
			require.NoError(t, err)
			p2p := p2pRouting{prefill: &p2pPeer{host: prefillURL.Hostname(), port: prefillPort}}

			reqBody, _ := json.Marshal(userMessageRequest(imageURLItem("https://example.com/img.jpg")))
			httpReq := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, io.NopCloser(bytes.NewReader(reqBody)))
			rw := httptest.NewRecorder()

			srv.handleECNIXL(rw, httpReq, prefillURL.Host, []string{encoderURL.Host}, p2p, reqcommon.APITypeChatCompletions)
			require.Equal(t, http.StatusOK, rw.Code, rw.Body.String())

			// Mooncake sends prefill concurrently, so it can land after the handler returns.
			var prefillRaw []byte
			select {
			case prefillRaw = <-prefillBodies:
			case <-time.After(5 * time.Second):
				t.Fatal("prefill backend received no request")
			}
			// Decode has returned once handleECNIXL does.
			require.Len(t, decodeBodies, 1, "decode request count")
			var prefill map[string]any
			require.NoError(t, json.Unmarshal(prefillRaw, &prefill))
			assert.Contains(t, prefill[reqcommon.FieldECTransferParams], "hash-0", "prefill body ec_transfer_params")
			var decode map[string]any
			require.NoError(t, json.Unmarshal(<-decodeBodies, &decode))
			assert.Contains(t, decode, "messages", "decode body keeps the request")
			assert.NotContains(t, decode, reqcommon.FieldECTransferParams, "decode body ec_transfer_params presence")
			if tc.wantKVParams {
				assert.Contains(t, decode, reqcommon.FieldKVTransferParams, "decode after prefill keeps kv_transfer_params")
			}
		})
	}
}

// TestSharedStorageDecodeFirstFollowsEncoder verifies that shared-storage
// skips decode-first exactly when an encoder ran or the prefiller has all media
// items cached, whatever the body carries: an encoder that returns no
// ec_transfer_params still sends the request to prefill, and a caller's own
// ec_transfer_params without an encoder still tries decode first.
func TestSharedStorageDecodeFirstFollowsEncoder(t *testing.T) {
	tests := []struct {
		name        string
		ecConnector string // "" calls the shared-storage P/D handler with no encoder stage
		cachedItems string // value of routing.EncoderCachedItemsHeader
		body        string
		wantPrefill int
	}{
		{
			name:        "ec-example encoder without ec_transfer_params runs prefill",
			ecConnector: "ec-example",
			body:        `{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/img.jpg"}}]}]}`,
			wantPrefill: 1,
		},
		{
			name:        "ec-nixl encoder without ec_transfer_params runs prefill",
			ecConnector: "ec-nixl",
			body:        `{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/img.jpg"}}]}]}`,
			wantPrefill: 1,
		},
		{
			name:        "ec_example_cached_image_runs_prefill",
			ecConnector: "ec-example",
			cachedItems: "1/1",
			body:        `{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/img.jpg"}}]}]}`,
			wantPrefill: 1,
		},
		{
			name:        "ec_nixl_cached_image_runs_prefill",
			ecConnector: "ec-nixl",
			cachedItems: "1/1",
			body:        `{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/img.jpg"}}]}]}`,
			wantPrefill: 1,
		},
		{
			name:        "caller ec_transfer_params without an encoder tries decode first",
			body:        `{"model":"m","messages":[],"cache_hit_threshold":0.5,"ec_transfer_params":null}`,
			wantPrefill: 0,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var prefillCount, decodeCount atomic.Int32
			counting := func(n *atomic.Int32, resp string) *httptest.Server {
				return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					_, _ = io.Copy(io.Discard, r.Body)
					n.Add(1)
					w.Header().Set("Content-Type", "application/json")
					_, _ = w.Write([]byte(resp))
				}))
			}
			encoderBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"choices":[{"message":{"content":""}}]}`))
			}))
			defer encoderBackend.Close()
			prefillBackend := counting(&prefillCount, `{"choices":[]}`)
			defer prefillBackend.Close()
			decodeBackend := counting(&decodeCount, `{"choices":[{"finish_reason":"stop"}]}`)
			defer decodeBackend.Close()

			decodeURL, err := url.Parse(decodeBackend.URL)
			require.NoError(t, err)
			srv := NewProxy(Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
			srv.logger = log.Log
			srv.decoderProxy = httputil.NewSingleHostReverseProxy(decodeURL)

			prefillHost := strings.TrimPrefix(prefillBackend.URL, "http://")
			encoders := []string{strings.TrimPrefix(encoderBackend.URL, "http://")}
			httpReq := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(tc.body))
			httpReq = httpReq.WithContext(context.WithValue(httpReq.Context(), encoderCachedItemsKey, tc.cachedItems))
			rw := httptest.NewRecorder()
			switch tc.ecConnector {
			case "ec-example":
				srv.handleECSharedStorage(rw, httpReq, prefillHost, encoders, p2pRouting{}, reqcommon.APITypeChatCompletions)
			case "ec-nixl":
				srv.handleECNIXL(rw, httpReq, prefillHost, encoders, p2pRouting{}, reqcommon.APITypeChatCompletions)
			default:
				srv.handleSharedStorage(rw, httpReq, prefillHost, reqcommon.APITypeChatCompletions)
			}

			require.Equal(t, http.StatusOK, rw.Code, rw.Body.String())
			assert.Equal(t, int32(tc.wantPrefill), prefillCount.Load(), "prefill request count")
			assert.Equal(t, int32(1), decodeCount.Load(), "decode request count")
		})
	}
}

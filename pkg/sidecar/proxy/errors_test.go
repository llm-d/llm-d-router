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
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strconv"
	"strings"
	"testing"

	. "github.com/onsi/ginkgo/v2" //nolint:revive
	. "github.com/onsi/gomega"    //nolint:revive

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/codes"
	"google.golang.org/protobuf/proto"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/vllmwire"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

var _ = Describe("sendError", func() {
	// Without an explicit header, net/http sniffs the JSON body as text/plain.
	DescribeTable("writes the error envelope of the request's API",
		func(send func(http.ResponseWriter, *http.Request, error) error, path string, code int, want string) {
			w := httptest.NewRecorder()

			Expect(send(w, httptest.NewRequest(http.MethodPost, path, nil), errors.New("boom <&>"))).To(Succeed())

			resp := w.Result()
			Expect(resp.StatusCode).To(Equal(code))
			Expect(resp.Header.Get("Content-Type")).To(Equal("application/json"))
			Expect(w.Body.String()).To(MatchJSON(want))
		},
		Entry("bad request on chat completions", errorJSONInvalid, reqcommon.PathChatCompletions, http.StatusBadRequest,
			`{"error":{"message":"boom <&>","type":"invalid_request_error","code":400}}`),
		Entry("internal server error on completions", errorInternalServerError, reqcommon.PathCompletions, http.StatusInternalServerError,
			`{"error":{"message":"boom <&>","type":"server_error","code":500}}`),
		Entry("bad request on messages", errorJSONInvalid, reqcommon.PathMessages, http.StatusBadRequest,
			`{"type":"error","error":{"type":"invalid_request_error","message":"boom <&>"}}`),
	)

	// A request or URL net/http never produces, which a synthetic caller can
	// pass, falls back to the OpenAI envelope instead of panicking.
	It("answers a nil request with the OpenAI envelope", func() {
		w := httptest.NewRecorder()
		Expect(errorJSONInvalid(w, nil, errors.New("boom"))).To(Succeed())
		Expect(w.Result().StatusCode).To(Equal(http.StatusBadRequest))
		Expect(w.Body.String()).To(MatchJSON(`{"error":{"message":"boom","type":"invalid_request_error","code":400}}`))
	})

	It("answers a request with a nil URL with the OpenAI envelope", func() {
		w := httptest.NewRecorder()
		Expect(errorJSONInvalid(w, &http.Request{}, errors.New("boom"))).To(Succeed())
		Expect(w.Result().StatusCode).To(Equal(http.StatusBadRequest))
		Expect(w.Body.String()).To(MatchJSON(`{"error":{"message":"boom","type":"invalid_request_error","code":400}}`))
	})
})

// The raw error behind a 502 can carry internal routing details, so the client
// gets the fixed message the coordinator answers upstream failures with.
var _ = Describe("errorBadGateway", func() {
	DescribeTable("writes the fixed message in the error envelope of the request's API",
		func(path string, want string) {
			w := httptest.NewRecorder()
			r := httptest.NewRequest(http.MethodPost, path, nil)
			r.Header.Set(reqcommon.RequestIDHeaderKey, "req-1")

			Expect(errorBadGateway(w, r)).To(Succeed())

			resp := w.Result()
			Expect(resp.StatusCode).To(Equal(http.StatusBadGateway))
			Expect(resp.Header.Get("Content-Type")).To(Equal("application/json"))
			Expect(w.Body.String()).To(MatchJSON(want))
		},
		Entry("responses", reqcommon.PathResponses,
			`{"error":{"message":"internal error (request_id: req-1)","type":"server_error","code":502}}`),
		Entry("messages", reqcommon.PathMessages,
			`{"type":"error","error":{"type":"api_error","message":"internal error (request_id: req-1)"}}`),
		// The decoder catch-all proxies paths that are not inference routes.
		Entry("a path that is not an inference route", reqcommon.PathModels,
			`{"error":{"message":"internal error (request_id: req-1)","type":"server_error","code":502}}`),
	)

	It("answers a nil request with the OpenAI envelope and no request ID", func() {
		w := httptest.NewRecorder()
		Expect(errorBadGateway(w, nil)).To(Succeed())
		Expect(w.Result().StatusCode).To(Equal(http.StatusBadGateway))
		Expect(w.Body.String()).To(MatchJSON(`{"error":{"message":"internal error","type":"server_error","code":502}}`))
	})
})

// A sidecar error response echoes x-request-id only when reqcommon.ValidRequestID
// accepts it, as every other error path does. Invalid and absent IDs produce the
// same message.
func TestBadGatewayErrorOmitsInvalidClientRequestID(t *testing.T) {
	ids := []struct {
		name    string
		id      string // "" sends no x-request-id header
		wantMsg string
	}{
		{name: "invalid_id_is_omitted", id: "bad id <script>", wantMsg: "internal error"},
		{name: "valid_id_is_echoed", id: "req-123", wantMsg: "internal error (request_id: req-123)"},
		{name: "no_id", id: "", wantMsg: "internal error"},
	}
	handlers := []struct {
		name   string
		cfg    Config
		handle func(s *Server, w http.ResponseWriter, r *http.Request, prefill string)
	}{
		{
			name: "shared_storage",
			cfg:  Config{Port: "0", KVConnector: constants.KVConnectorSharedStorage},
			handle: func(s *Server, w http.ResponseWriter, r *http.Request, prefill string) {
				s.handleSharedStorage(w, r, prefill, reqcommon.APITypeChatCompletions)
			},
		},
		{
			name: "p2p",
			cfg:  Config{Port: "0", KVConnector: constants.KVConnectorOffloading},
			handle: func(s *Server, w http.ResponseWriter, r *http.Request, prefill string) {
				peer := &p2pPeer{host: routing.ExtractHost(prefill), port: p2pConnectorPort}
				s.handleP2P(w, r, prefill, p2pRouting{prefill: peer}, reqcommon.APITypeChatCompletions)
			},
		},
	}

	for _, h := range handlers {
		for _, tc := range ids {
			t.Run(h.name+"_"+tc.name, func(t *testing.T) {
				// A closed listener gives a prefill address that refuses connections.
				prefill := httptest.NewServer(http.NotFoundHandler())
				prefillHostPort := prefill.Listener.Addr().String()
				prefill.Close()

				r := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions,
					strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`))
				if tc.id != "" {
					r.Header.Set(reqcommon.RequestIDHeaderKey, tc.id)
				}
				w := httptest.NewRecorder()

				h.handle(NewProxy(h.cfg), w, r, prefillHostPort)

				require.Equal(t, http.StatusBadGateway, w.Code, "body: %s", w.Body.String())
				var body struct {
					Error struct {
						Message string `json:"message"`
					} `json:"error"`
				}
				require.NoError(t, json.Unmarshal(w.Body.Bytes(), &body), "body: %s", w.Body.String())
				assert.Equal(t, tc.wantMsg, body.Error.Message)
			})
		}
	}

	// A vLLM gRPC stream cut mid-frame ends with an Unavailable trailer.
	for _, tc := range ids {
		t.Run("vllm_grpc_truncated_stream_"+tc.name, func(t *testing.T) {
			rec := httptest.NewRecorder()
			rw := newVLLMCachedTokensResponseWriter(rec, vllmwire.CacheCounts{CachedTokens: proto.Uint32(10)})
			rw.WriteHeader(http.StatusOK)
			_, err := rw.Write([]byte{0, 0, 0, 0, 20, 1, 2})
			require.NoError(t, err)

			r := httptest.NewRequest(http.MethodPost, vllmpb.Inference_Generate_FullMethodName, nil)
			if tc.id != "" {
				r.Header.Set(reqcommon.RequestIDHeaderKey, tc.id)
			}
			rw.finish(r)

			trailer := rec.Result().Trailer
			code, ok := grpcframe.Status(trailer)
			require.True(t, ok, "grpc-status must be sent as a trailer")
			assert.Equal(t, strconv.Itoa(int(codes.Unavailable)), code)
			msg, err := url.PathUnescape(grpcframe.Message(trailer))
			require.NoError(t, err)
			assert.Equal(t, tc.wantMsg, msg)
		})
	}
}

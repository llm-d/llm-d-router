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

package handlers

import (
	"bytes"
	"compress/gzip"
	"context"
	"strconv"
	"strings"
	"testing"

	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	envoyTypePb "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/envoy"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/passthrough"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

// budgetProbeDirector records the request body and the budget bytes charged
// while the request is scheduled.
type budgetProbeDirector struct {
	mockDirector
	budget  *engine.RequestBodyBudget
	rawBody []byte
	used    int64
}

func (d *budgetProbeDirector) HandleRequest(_ context.Context, reqCtx *requestcontrol.RequestContext, _ *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	d.rawBody = reqCtx.Request.RawBody
	d.used = d.budget.UsedBytes()
	return reqCtx, nil
}

func gzipBody(t *testing.T, body []byte) []byte {
	t.Helper()
	var buf bytes.Buffer
	w := gzip.NewWriter(&buf)
	_, err := w.Write(body)
	require.NoError(t, err)
	require.NoError(t, w.Close())
	return buf.Bytes()
}

// processEncodedBody runs Process over a request for path that carries body
// with the given Content-Encoding, in chunks of 64 bytes.
func processEncodedBody(t *testing.T, cfg engine.Config, poolCap int, path, coding string, body []byte) (*budgetProbeDirector, []*extProcPb.ProcessingResponse) {
	t.Helper()
	director := &budgetProbeDirector{}
	registry := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser(), passthrough.NewPassthroughParser()}, logr.Discard())
	eng := engine.NewWithDependencies(engine.Dependencies{Config: cfg, Director: director, ParserRegistry: registry})
	director.budget = eng.RequestBodyBudget()
	reqs := requestMessages(path, body, 64)
	reqs[0] = newRequestHeaders(map[string]string{
		":path":                         path,
		reqcommon.RequestIDHeaderKey:    "req-1",
		"content-length":                strconv.Itoa(len(body)),
		reqcommon.HeaderContentEncoding: coding,
	})
	srv := &replayProcessServer{ctx: log.IntoContext(t.Context(), logr.Discard()), reqs: reqs}

	require.NoError(t, newStreamingServerWithEngine(eng, poolCap, 0).Process(srv))
	require.Zero(t, eng.RequestBodyBudget().UsedBytes(), "budget bytes still charged after the stream ended")
	return director, srv.sentResponses
}

func forwardedRequest(t *testing.T, responses []*extProcPb.ProcessingResponse) (contentLength string, removed []string, body []byte) {
	t.Helper()
	require.NotEmpty(t, responses)
	mutation := responses[0].GetRequestHeaders().GetResponse().GetHeaderMutation()
	require.NotNil(t, mutation, "the first response must carry the request headers: %v", responses[0])
	for _, h := range mutation.GetSetHeaders() {
		if strings.EqualFold(h.GetHeader().GetKey(), "content-length") {
			contentLength = envoy.GetHeaderValue(h.GetHeader())
		}
	}
	for _, r := range responses[1:] {
		body = append(body, r.GetRequestBody().GetResponse().GetBodyMutation().GetStreamedResponse().GetBody()...)
	}
	return contentLength, mutation.GetRemoveHeaders(), body
}

func TestProcessForwardsDecodedBody(t *testing.T) {
	plain := chatCompletionsBody(100 << 10)
	for _, tt := range []struct {
		name    string
		poolCap int
	}{
		{name: "pooled_receive_buffer"},
		{name: "receive_buffer_above_pool_cap", poolCap: 1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			director, responses := processEncodedBody(t, engine.Config{RequestBodyMemoryLimit: 1 << 20}, tt.poolCap, reqcommon.PathChatCompletions, "gzip", gzipBody(t, plain))

			require.Equal(t, plain, director.rawBody)
			require.Equal(t, int64(len(plain)), director.used, "the budget must hold the decoded body alone")
			contentLength, removed, body := forwardedRequest(t, responses)
			require.Equal(t, strconv.Itoa(len(plain)), contentLength)
			require.Contains(t, removed, reqcommon.HeaderContentEncoding)
			require.Equal(t, plain, body)
		})
	}
}

func TestProcessPassthroughKeepsEncodedBody(t *testing.T) {
	encoded := gzipBody(t, []byte(`{"model":"m","queries":"a","documents":["b"]}`))

	_, responses := processEncodedBody(t, engine.Config{RequestBodyMemoryLimit: 1 << 20}, 0, "/v1/score", "gzip", encoded)

	contentLength, removed, body := forwardedRequest(t, responses)
	require.Equal(t, strconv.Itoa(len(encoded)), contentLength)
	require.NotContains(t, removed, reqcommon.HeaderContentEncoding)
	require.Equal(t, encoded, body)
}

func TestProcessRejectsEncodedBody(t *testing.T) {
	encoded := gzipBody(t, chatCompletionsBody(100<<10))
	tests := []struct {
		name       string
		coding     string
		wantStatus envoyTypePb.StatusCode
		wantAccept string
		wantBody   string
	}{
		{
			name: "unsupported_coding", coding: "br",
			wantStatus: envoyTypePb.StatusCode_UnsupportedMediaType, wantAccept: "gzip, deflate",
			wantBody: `{"error":{"message":"unsupported Content-Encoding, supported codings are gzip, deflate (request_id: req-1)","type":"invalid_request_error","code":415}}`,
		},
		{
			name: "corrupt_body", coding: "deflate",
			wantStatus: envoyTypePb.StatusCode_BadRequest,
			wantBody:   `{"error":{"message":"invalid deflate request body: zlib: invalid header (request_id: req-1)","type":"invalid_request_error","code":400}}`,
		},
		{
			name: "decoded_body_over_limit", coding: "gzip",
			wantStatus: envoyTypePb.StatusCode_PayloadTooLarge,
			wantBody:   `{"error":{"message":"request body exceeds the 65536-byte limit (request_id: req-1)","type":"invalid_request_error","code":413}}`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			director, responses := processEncodedBody(t, engine.Config{MaxRequestBodySize: 64 << 10, RequestBodyMemoryLimit: 1 << 20}, 0, reqcommon.PathChatCompletions, tt.coding, encoded)

			require.Nil(t, director.rawBody, "a rejected request must not be scheduled")
			require.Len(t, responses, 1)
			resp := responses[0].GetImmediateResponse()
			require.Equal(t, tt.wantStatus, resp.GetStatus().GetCode())
			require.JSONEq(t, tt.wantBody, string(resp.GetBody()))
			var accept string
			for _, h := range resp.GetHeaders().GetSetHeaders() {
				if h.GetHeader().GetKey() == "accept-encoding" {
					accept = envoy.GetHeaderValue(h.GetHeader())
				}
			}
			require.Equal(t, tt.wantAccept, accept)
		})
	}
}

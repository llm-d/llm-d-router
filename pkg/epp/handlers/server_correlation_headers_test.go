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
	"context"
	"net/http"
	"strings"
	"testing"

	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	envoyTypePb "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

// correlationConfig returns both response headers enabled, as an operator who
// opted into the trace context has them.
func correlationConfig() engine.Config {
	return engine.Config{EnableRequestIDResponseHeader: true, EnableTraceparentResponseHeader: true}
}

// immediateResponseHeaders returns the headers set on the ImmediateResponse of
// the single reply sent on the stream, lowercasing keys and counting repeats so
// a duplicate emission is visible.
func immediateResponseHeaders(t *testing.T, sent []*extProcPb.ProcessingResponse) (map[string]string, map[string]int) {
	t.Helper()
	require.Len(t, sent, 1)
	immediate := sent[0].GetImmediateResponse()
	require.NotNil(t, immediate)

	headers := make(map[string]string)
	counts := make(map[string]int)
	for _, header := range immediate.GetHeaders().GetSetHeaders() {
		key := strings.ToLower(header.GetHeader().GetKey())
		value := string(header.GetHeader().GetRawValue())
		if value == "" {
			value = header.GetHeader().GetValue()
		}
		headers[key] = value
		counts[key]++
	}
	return headers, counts
}

// A request the EPP rejects is the one a user reports, so the reply carries the
// same correlation headers as a routed response. It ends the exchange with an
// ImmediateResponse the engine does not build the headers of.
func TestProcessRejectedRequestCarriesCorrelationHeaders(t *testing.T) {
	useTracerProvider(t, sdktrace.NewTracerProvider(sdktrace.WithSampler(sdktrace.AlwaysSample())))

	srv := &replayProcessServer{
		ctx: context.Background(),
		reqs: []*extProcPb.ProcessingRequest{
			newRequestHeaders(map[string]string{":path": reqcommon.PathChatCompletions, reqcommon.RequestIDHeaderKey: "req-from-client"}),
			{Request: &extProcPb.ProcessingRequest_RequestBody{RequestBody: &extProcPb.HttpBody{
				Body:        []byte(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`),
				EndOfStream: true,
			}}},
		},
	}
	registry := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard())
	director := &rejectingDirector{err: errcommon.Error{Code: errcommon.ServiceUnavailable, Msg: "no endpoints available"}}

	require.NoError(t, newTestStreamingServer(engine.Dependencies{
		Config: correlationConfig(), Director: director, ParserRegistry: registry,
	}).Process(srv))

	require.Equal(t, envoyTypePb.StatusCode_ServiceUnavailable, srv.sentResponses[0].GetImmediateResponse().GetStatus().GetCode())
	headers, counts := immediateResponseHeaders(t, srv.sentResponses)
	assert.Equal(t, "req-from-client", headers[reqcommon.RequestIDHeaderKey])
	assert.Equal(t, 1, counts[reqcommon.RequestIDHeaderKey], "client must receive exactly one x-request-id")
	assert.NotEmpty(t, headers[reqcommon.TraceparentHeaderKey], "reply must point at the request trace")
	assert.Equal(t, 1, counts[reqcommon.TraceparentHeaderKey])
	assert.Equal(t, reqcommon.ContentTypeJSON, headers[reqcommon.HeaderContentType], "the error envelope's own headers are kept")
}

// A request the EPP answers itself is answered from the engine's reply, so the
// transport carries the headers the engine resolved, and a responder's own
// request ID does not reach the client beside the returned one.
func TestProcessLocalReplyCarriesCorrelationHeaders(t *testing.T) {
	useTracerProvider(t, sdktrace.NewTracerProvider(sdktrace.WithSampler(sdktrace.AlwaysSample())))

	responder := &testResponder{response: &fwkrh.LocalResponse{
		StatusCode: http.StatusOK,
		Headers: map[string]string{
			reqcommon.HeaderContentType:  reqcommon.ContentTypeJSON,
			reqcommon.RequestIDHeaderKey: "req-from-responder",
		},
		Body: []byte(`{"object":"list"}`),
	}}
	server := newTestStreamingServer(engine.Dependencies{
		Config:     correlationConfig(),
		Datastore:  &responderTestDatastore{},
		Director:   &mockDirector{},
		Responders: []fwkrh.Responder{responder},
	})
	process := &responderProcessServer{request: newRequestHeaders(map[string]string{
		":method":                    http.MethodGet,
		":path":                      reqcommon.PathModels,
		reqcommon.RequestIDHeaderKey: "req-from-client",
	})}

	require.NoError(t, server.Process(process))

	headers, counts := immediateResponseHeaders(t, process.sentResponses)
	assert.Equal(t, "req-from-client", headers[reqcommon.RequestIDHeaderKey])
	assert.Equal(t, 1, counts[reqcommon.RequestIDHeaderKey])
	assert.NotEmpty(t, headers[reqcommon.TraceparentHeaderKey])
	assert.Equal(t, reqcommon.ContentTypeJSON, headers[reqcommon.HeaderContentType])
}

// An ImmediateResponse built before the request ID is resolved, such as a stream
// that fails on its first message, has nothing to correlate and must not gain an
// empty header.
func TestAppendCorrelationHeadersWithoutAResolvedRequest(t *testing.T) {
	t.Parallel()

	sess := engine.NewSession(t.Context(), engine.SessionDeps{RequestIDResponseHeader: true})
	imm := &extProcPb.ImmediateResponse{}
	appendCorrelationHeaders(sess, imm)
	assert.Nil(t, imm.Headers, "no correlation header means no mutation at all")

	appendCorrelationHeaders(sess, nil)
}

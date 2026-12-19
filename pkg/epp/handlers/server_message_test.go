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
	"testing"

	corev3 "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
)

func TestProcessMissingMessage(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)
	for _, tt := range []struct {
		name string
		req  *extProcPb.ProcessingRequest
	}{
		{"empty", &extProcPb.ProcessingRequest{}},
		{"nil_request", nil},
		{"nil_request_headers", &extProcPb.ProcessingRequest{Request: (*extProcPb.ProcessingRequest_RequestHeaders)(nil)}},
		{"nil_request_body", &extProcPb.ProcessingRequest{Request: (*extProcPb.ProcessingRequest_RequestBody)(nil)}},
		{"nil_request_trailers", &extProcPb.ProcessingRequest{Request: (*extProcPb.ProcessingRequest_RequestTrailers)(nil)}},
		{"nil_response_headers", &extProcPb.ProcessingRequest{Request: (*extProcPb.ProcessingRequest_ResponseHeaders)(nil)}},
		{"nil_response_body", &extProcPb.ProcessingRequest{Request: (*extProcPb.ProcessingRequest_ResponseBody)(nil)}},
		{"nil_response_trailers", &extProcPb.ProcessingRequest{Request: (*extProcPb.ProcessingRequest_ResponseTrailers)(nil)}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			srv := &replayProcessServer{ctx: t.Context(), reqs: []*extProcPb.ProcessingRequest{tt.req}}
			server := newTestStreamingServer(engine.Dependencies{Director: &mockDirector{}})
			require.Equal(t, codes.InvalidArgument, status.Code(server.Process(srv)))
			require.Empty(t, srv.sentResponses)
			require.Zero(t, requestErrorCount(t, errcommon.Unknown))
		})
	}
}

func TestProcessOmittedFields(t *testing.T) {
	for _, tt := range []struct {
		name    string
		headers *extProcPb.HttpHeaders
	}{
		{"no_headers", nil},
		{"no_header_map", &extProcPb.HttpHeaders{}},
		{"nil_entry", &extProcPb.HttpHeaders{Headers: &corev3.HeaderMap{Headers: []*corev3.HeaderValue{nil}}}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			srv := &replayProcessServer{ctx: t.Context(), reqs: []*extProcPb.ProcessingRequest{
				{Request: &extProcPb.ProcessingRequest_RequestHeaders{RequestHeaders: tt.headers}},
				{Request: &extProcPb.ProcessingRequest_RequestBody{}},
				{Request: &extProcPb.ProcessingRequest_ResponseHeaders{ResponseHeaders: tt.headers}},
				{Request: &extProcPb.ProcessingRequest_ResponseBody{}},
			}}
			server := newTestStreamingServer(engine.Dependencies{Director: &mockDirector{}})
			require.NoError(t, server.Process(srv))
			require.Len(t, srv.sentResponses, 1)
			require.NotNil(t, srv.sentResponses[0].GetResponseHeaders())
		})
	}
}

func TestHandleNilHeaders(t *testing.T) {
	server := newTestStreamingServer(engine.Dependencies{Director: &mockDirector{}})
	ctx := &RequestContext{RequestContext: requestcontrol.RequestContext{Request: &requestcontrol.Request{}, Response: &requestcontrol.Response{}}}
	require.NoError(t, server.HandleRequestHeaders(t.Context(), ctx, nil))
	require.Same(t, ctx, server.HandleResponseHeaders(t.Context(), ctx, nil))
}

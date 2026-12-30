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
	"fmt"
	"strconv"
	"strings"
	"testing"

	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/go-logr/logr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

func buildBenchEnvoyRequestHeaders(total int) *extProcPb.ProcessingRequest_RequestHeaders {
	base := []*configPb.HeaderValue{
		{Key: ":method", RawValue: []byte("POST")},
		{Key: ":path", RawValue: []byte("/v1/chat/completions")},
		{Key: ":scheme", RawValue: []byte("https")},
		{Key: ":authority", RawValue: []byte("api.llm-d.internal")},
		{Key: "host", RawValue: []byte("api.llm-d.internal")},
		{Key: "content-type", RawValue: []byte("application/json")},
		{Key: "content-length", RawValue: []byte("512")},
		{Key: "authorization", RawValue: []byte("Bearer " + strings.Repeat("eyJhbGciOiJSUzI1NiJ9.", 12))},
		{Key: "user-agent", RawValue: []byte("openai-python/1.68.2")},
		{Key: "accept", RawValue: []byte("application/json")},
		{Key: "connection", RawValue: []byte("keep-alive")},
		{Key: reqcommon.RequestIDHeaderKey, RawValue: []byte("req-bench-0123456789abcdef")},
		{Key: metadata.ObjectiveKey, RawValue: []byte("chat-prod")},
		{Key: metadata.FlowFairnessIDKey, RawValue: []byte("tenant-acme")},
	}
	headers := make([]*configPb.HeaderValue, 0, max(total, len(base)))
	headers = append(headers, base...)
	for len(headers) < total {
		i := len(headers) - len(base)
		headers = append(headers, &configPb.HeaderValue{
			Key:      fmt.Sprintf("x-client-header-%02d", i),
			RawValue: []byte(fmt.Sprintf("client-value-%02d", i)),
		})
	}
	return &extProcPb.ProcessingRequest_RequestHeaders{
		RequestHeaders: &extProcPb.HttpHeaders{
			Headers: &configPb.HeaderMap{Headers: headers[:total]},
		},
	}
}

func buildBenchEnvoyResponseHeaders(total int) *extProcPb.ProcessingRequest_ResponseHeaders {
	base := []*configPb.HeaderValue{
		{Key: ":status", RawValue: []byte("200")},
		{Key: "content-type", RawValue: []byte("text/event-stream; charset=utf-8")},
		{Key: "date", RawValue: []byte("Fri, 04 Dec 2026 15:00:00 GMT")},
		{Key: "server", RawValue: []byte("uvicorn")},
		{Key: "cache-control", RawValue: []byte("no-cache")},
		{Key: "x-request-id", RawValue: []byte("req-bench-0123456789abcdef")},
	}
	headers := make([]*configPb.HeaderValue, 0, max(total, len(base)))
	headers = append(headers, base...)
	for len(headers) < total {
		i := len(headers) - len(base)
		headers = append(headers, &configPb.HeaderValue{
			Key:      fmt.Sprintf("x-upstream-header-%02d", i),
			RawValue: []byte(fmt.Sprintf("upstream-value-%02d", i)),
		})
	}
	return &extProcPb.ProcessingRequest_ResponseHeaders{
		ResponseHeaders: &extProcPb.HttpHeaders{
			Headers: &configPb.HeaderMap{Headers: headers[:total]},
		},
	}
}

// benchDirector routes a request without a body to a fixed address, where
// mockDirector leaves the address empty.
type benchDirector struct {
	mockDirector
}

func (*benchDirector) GetRandomEndpoint() *fwkdl.EndpointMetadata {
	return &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}
}

// BenchmarkDecisionToRequestHeaderResponse times only the conversion of a
// routing decision into the ext_proc message. The session computes the decision
// before the timer starts; BenchmarkSessionBuildRequestHeaderMutations and
// BenchmarkSessionBuildRequestDynamicMetadata in pkg/epp/engine time that work.
// The conversion does not depend on the number of unchanged client headers, so
// there is one size.
func BenchmarkDecisionToRequestHeaderResponse(b *testing.B) {
	ctx := log.IntoContext(context.Background(), logr.Discard())
	server := newTestStreamingServer(engine.Dependencies{Director: &benchDirector{}})
	envoyReq := buildBenchEnvoyRequestHeaders(20)
	envoyReq.RequestHeaders.EndOfStream = true
	var reqIn inboundRequest
	reqIn.populate(envoyReq)
	sess := server.newSession(ctx)
	action, err := sess.OnRequestHeaders(ctx, reqIn.toEngineInput(true))
	if err != nil {
		b.Fatal(err)
	}
	sess.Close(ctx)
	decision := action.Decision
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		_ = decisionToRequestHeaderResponse(decision)
	}
}

func BenchmarkHandleRequestHeadersAndMutate(b *testing.B) {
	ctx := log.IntoContext(context.Background(), logr.Discard())
	for _, count := range []int{20, 50} {
		b.Run(strconv.Itoa(count)+"headers", func(b *testing.B) {
			server := newTestStreamingServer(engine.Dependencies{Director: &mockDirector{}})
			envoyReq := buildBenchEnvoyRequestHeaders(count)
			envoyReq.RequestHeaders.EndOfStream = true
			b.ReportAllocs()
			b.ResetTimer()
			for b.Loop() {
				var reqIn inboundRequest
				reqIn.populate(envoyReq)
				sess := server.newSession(ctx)
				action, err := sess.OnRequestHeaders(ctx, reqIn.toEngineInput(true))
				if err != nil {
					b.Fatal(err)
				}
				_ = decisionToRequestHeaderResponse(action.Decision)
				sess.Close(ctx)
			}
		})
	}
}

func BenchmarkHandleResponseHeadersAndMutate(b *testing.B) {
	ctx := log.IntoContext(context.Background(), logr.Discard())
	for _, count := range []int{15, 40} {
		b.Run(strconv.Itoa(count)+"headers", func(b *testing.B) {
			server := newTestStreamingServer(engine.Dependencies{Director: &mockDirector{}})
			envoyResp := buildBenchEnvoyResponseHeaders(count)
			b.ReportAllocs()
			b.ResetTimer()
			for b.Loop() {
				var respIn inboundResponse
				meta := respIn.populate(envoyResp, logr.Discard())
				sess := server.newSession(ctx)
				action := sess.OnResponseHeaders(ctx, engine.ResponseHeadersInput{
					Headers:       respIn.headers,
					Duplicates:    respIn.duplicates,
					GRPCStatus:    meta.grpcStatus,
					HasGRPCStatus: meta.hasGRPCStatus,
				})
				_ = actionToResponseHeaderResponse(action)
				sess.Close(ctx)
			}
		})
	}
}

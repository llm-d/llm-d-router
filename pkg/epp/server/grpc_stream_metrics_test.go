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

package server

import (
	"context"
	"errors"
	"testing"

	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/status"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

type fakeServerStream struct{ ctx context.Context }

func (f *fakeServerStream) SetHeader(metadata.MD) error  { return nil }
func (f *fakeServerStream) SendHeader(metadata.MD) error { return nil }
func (f *fakeServerStream) SetTrailer(metadata.MD)       {}
func (f *fakeServerStream) Context() context.Context     { return f.ctx }
func (f *fakeServerStream) SendMsg(any) error            { return nil }
func (f *fakeServerStream) RecvMsg(any) error            { return nil }

// streamsTotal returns llm_d_epp_extproc_streams_total for one status code, or
// for every code when code is empty. The counter is process-wide, so tests
// compare values before and after, which also holds under -count.
func streamsTotal(t *testing.T, code string) float64 {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	var total float64
	for _, family := range families {
		if family.GetName() != "llm_d_epp_extproc_streams_total" {
			continue
		}
		for _, metric := range family.GetMetric() {
			for _, label := range metric.GetLabel() {
				if label.GetName() == "code" && (code == "" || label.GetValue() == code) {
					total += metric.GetCounter().GetValue()
				}
			}
		}
	}
	return total
}

func invoke(t *testing.T, method string, handlerErr error) error {
	t.Helper()
	called := false
	handler := func(_ any, _ grpc.ServerStream) error {
		called = true
		return handlerErr
	}
	err := streamMetricsInterceptor(nil, &fakeServerStream{ctx: context.Background()},
		&grpc.StreamServerInfo{FullMethod: method}, handler)
	require.True(t, called, "handler must be invoked")
	return err
}

// Handler error propagates verbatim and the code maps.
func TestStreamMetricsInterceptor_Propagation(t *testing.T) {
	tests := []struct {
		name string
		in   error
		code codes.Code
	}{
		{"ok", nil, codes.OK},
		{"status error", status.Error(codes.Internal, "boom"), codes.Internal},
		{"plain error", errors.New("x"), codes.Unknown},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := invoke(t, extProcPb.ExternalProcessor_Process_FullMethodName, tc.in)
			require.Equal(t, tc.in, err, "handler error must propagate verbatim")
			require.Equal(t, tc.code, status.Code(err))
		})
	}
}

// Bare ctx.Err() classifies as Canceled/DeadlineExceeded, not Unknown.
func TestStreamMetricsInterceptor_ContextErrorClassification(t *testing.T) {
	metrics.RegisterGRPCStreamMetrics()

	for _, tc := range []struct {
		in   error
		code string
	}{
		{context.Canceled, codes.Canceled.String()},
		{context.DeadlineExceeded, codes.DeadlineExceeded.String()},
	} {
		t.Run(tc.code, func(t *testing.T) {
			before := streamsTotal(t, tc.code)
			_ = invoke(t, extProcPb.ExternalProcessor_Process_FullMethodName, tc.in)
			require.Equal(t, before+1, streamsTotal(t, tc.code), "must count one stream under code=%q", tc.code)
		})
	}
}

// Only the ext_proc Process stream is recorded; health Watch passes through.
func TestStreamMetricsInterceptor_MethodScope(t *testing.T) {
	metrics.RegisterGRPCStreamMetrics()

	before := streamsTotal(t, "")

	// Non-ext_proc method: served, not recorded.
	require.NoError(t, invoke(t, "/grpc.health.v1.Health/Watch", nil))
	mid := streamsTotal(t, "")
	require.Equal(t, before, mid, "health Watch must not be counted as an ext_proc stream")

	// ext_proc stream: counted once.
	_ = invoke(t, extProcPb.ExternalProcessor_Process_FullMethodName, status.Error(codes.ResourceExhausted, "x"))
	require.Equal(t, mid+1, streamsTotal(t, ""), "ext_proc Process stream must be counted once")
}

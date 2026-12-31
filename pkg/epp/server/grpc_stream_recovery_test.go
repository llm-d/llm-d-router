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
	"errors"
	"strings"
	"testing"

	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/go-logr/logr"
	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

func TestStreamRecoveryInterceptor_Passthrough(t *testing.T) {
	t.Parallel()
	interceptor := streamRecoveryInterceptor(logr.Discard())
	info := &grpc.StreamServerInfo{FullMethod: extProcPb.ExternalProcessor_Process_FullMethodName}
	tests := []struct {
		name string
		in   error
	}{
		{name: "ok_returns_nil", in: nil},
		{name: "status_error_propagates", in: status.Error(codes.InvalidArgument, "bad")},
		{name: "plain_error_propagates", in: errors.New("boom")},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			err := interceptor(nil, &fakeServerStream{ctx: t.Context()}, info, func(any, grpc.ServerStream) error {
				return tc.in
			})
			assert.Equal(t, tc.in, err)
		})
	}
}

func TestStreamRecoveryInterceptor_RecoversPanicAndLogsStack(t *testing.T) {
	t.Parallel()
	logs := &strings.Builder{}
	logger := funcr.New(func(prefix, args string) {
		logs.WriteString(prefix)
		logs.WriteString(args)
		logs.WriteByte('\n')
	}, funcr.Options{})
	interceptor := streamRecoveryInterceptor(logger)
	info := &grpc.StreamServerInfo{FullMethod: extProcPb.ExternalProcessor_Process_FullMethodName}

	err := interceptor(nil, &fakeServerStream{ctx: t.Context()}, info, func(any, grpc.ServerStream) error {
		panic("secret-boom")
	})

	require.Equal(t, codes.Internal, status.Code(err))
	assert.NotContains(t, err.Error(), "secret-boom")
	assert.Contains(t, logs.String(), "ext_proc stream panicked")
	assert.Contains(t, logs.String(), "secret-boom")
	assert.Contains(t, logs.String(), `"stack"=`)
	assert.Contains(t, logs.String(), "TestStreamRecoveryInterceptor_RecoversPanicAndLogsStack")
}

func TestStreamRecoveryInterceptor_NonExtProcPanicPropagates(t *testing.T) {
	t.Parallel()
	interceptor := streamRecoveryInterceptor(logr.Discard())
	info := &grpc.StreamServerInfo{FullMethod: "/grpc.health.v1.Health/Watch"}

	assert.PanicsWithValue(t, "health-boom", func() {
		_ = interceptor(nil, &fakeServerStream{ctx: t.Context()}, info, func(any, grpc.ServerStream) error {
			panic("health-boom")
		})
	})
}

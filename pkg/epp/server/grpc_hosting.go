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

	"google.golang.org/grpc"

	"github.com/llm-d/llm-d-router/pkg/common/hosting"
)

// hostingStreamInterceptor gives the context of each stream the host h. A gRPC stream's context does not derive from
// the context that the server runs in, so without it the request handlers would read the wall clock.
func hostingStreamInterceptor(h hosting.Host) grpc.StreamServerInterceptor {
	return func(srv any, ss grpc.ServerStream, _ *grpc.StreamServerInfo, handler grpc.StreamHandler) error {
		return handler(srv, &hostedStream{ServerStream: ss, ctx: hosting.Into(ss.Context(), h)})
	}
}

type hostedStream struct {
	grpc.ServerStream
	ctx context.Context
}

func (s *hostedStream) Context() context.Context { return s.ctx }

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
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	testclock "k8s.io/utils/clock/testing"

	"github.com/llm-d/llm-d-router/pkg/common/hosting"
)

// TestHostingStreamInterceptorGivesTheHost checks that the handler of a stream reads the host of the interceptor from
// the stream's context.
func TestHostingStreamInterceptorGivesTheHost(t *testing.T) {
	epoch := time.Date(2000, 1, 1, 0, 0, 0, 0, time.UTC)
	h := hosting.OnClock(testclock.NewFakeClock(epoch))
	var got time.Time
	handler := func(_ any, ss grpc.ServerStream) error {
		got = hosting.Now(ss.Context())
		return nil
	}

	err := hostingStreamInterceptor(h)(nil, &fakeServerStream{ctx: context.Background()}, &grpc.StreamServerInfo{}, handler)
	require.NoError(t, err)
	require.Equal(t, epoch, got)
}

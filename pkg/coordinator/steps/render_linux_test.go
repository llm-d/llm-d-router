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

package steps

import (
	"net"
	"net/http"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/coordinator/common/sockopt"
	"github.com/llm-d/llm-d-router/pkg/coordinator/common/sockopt/sockopttest"
)

func TestRenderStepTransportSetsTCPUserTimeout(t *testing.T) {
	step, err := NewRenderStep(nil, map[string]any{})
	require.NoError(t, err)
	transport, ok := step.(*RenderStep).client.Transport.(*http.Transport)
	require.True(t, ok)

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	defer func() { _ = ln.Close() }()

	conn, err := transport.DialContext(t.Context(), "tcp", ln.Addr().String())
	require.NoError(t, err)
	defer func() { _ = conn.Close() }()

	assert.Equal(t, sockopt.UserTimeout, sockopttest.UserTimeout(t, conn))
}

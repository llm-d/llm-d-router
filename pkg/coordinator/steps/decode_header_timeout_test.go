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
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// A worker that accepts a decode call and never sends its response headers
// ends the request after decode_header_timeout, when the client streams and
// when the step force-streams a non-streaming request.
func TestDecodeHeaderTimeout(t *testing.T) {
	for _, tc := range []struct {
		name    string
		newStep pipeline.StepFactory
		stream  bool
	}{
		{name: "decode_streaming", newStep: NewDecodeStep, stream: true},
		{name: "decode_forced", newStep: NewDecodeStep},
		{name: "conditional_decode_streaming", newStep: NewConditionalDecodeStep, stream: true},
		{name: "conditional_decode_forced", newStep: NewConditionalDecodeStep},
	} {
		t.Run(tc.name, func(t *testing.T) {
			worker := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				<-r.Context().Done()
			}))
			defer worker.Close()
			step, err := tc.newStep(gateway.New(config.GatewayConfig{Address: worker.URL}), nil)
			require.NoError(t, err)
			steps := []pipeline.Step{step}
			require.NoError(t, EnableForceStream(steps, "", "", ""))
			SetDecodeHeaderTimeout(steps, 10*time.Millisecond)

			// The deadline ends the call only if the header timeout never fires.
			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
			defer cancel()
			reqCtx := condForcedRequest(httptest.NewRecorder())
			reqCtx.Stream = tc.stream
			err = step.Execute(ctx, reqCtx)

			require.ErrorIs(t, err, errDecodeHeaderTimeout)
			var netErr net.Error
			require.ErrorAs(t, err, &netErr)
			assert.True(t, netErr.Timeout())
			assert.Equal(t, coordmetrics.ErrorCodeUpstreamTransport, coordmetrics.ClassifyErrorCode(err, pipeline.ClassifyOpts))
			var answered *pipeline.UpstreamStreamedError
			assert.Equal(t, tc.stream, errors.As(err, &answered), "only the proxied stream answers the client in the step")
		})
	}
}

// The 1ns timeout would end each of these calls if it applied to them.
func TestDecodeHeaderTimeoutNotApplied(t *testing.T) {
	for _, tc := range []struct {
		name    string
		newStep pipeline.StepFactory
		wantErr error
		stream  bool
		sglang  bool
	}{
		{name: "decode_non_streaming", newStep: NewDecodeStep},
		{name: "conditional_decode_non_streaming", newStep: NewConditionalDecodeStep, wantErr: pipeline.ErrPipelineDone},
		{name: "sglang_decode_alongside_prefill", newStep: NewDecodeStep, stream: true, sglang: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			worker := httptest.NewServer(jsonReply("ok"))
			defer worker.Close()
			params := map[string]any{}
			reqCtx := condForcedRequest(httptest.NewRecorder())
			reqCtx.Stream = tc.stream
			if tc.sglang {
				params[ParamKVConnector] = kv.SGLang
				reqCtx.OriginalPath = reqcommon.PathSGLangGenerate
				reqCtx.SGLangHTTPPrefillStream = pipeline.NewSGLangPrefillStream(func() {}, func() bool { return true })
			}
			step, err := tc.newStep(gateway.New(config.GatewayConfig{Address: worker.URL}), params)
			require.NoError(t, err)
			SetDecodeHeaderTimeout([]pipeline.Step{step}, time.Nanosecond)

			require.ErrorIs(t, step.Execute(t.Context(), reqCtx), tc.wantErr)
		})
	}
}

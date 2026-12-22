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
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/metrics/metricstest"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

const (
	drainRejectBody = `{"error":{"message":"Server is shutting down. Please retry on another instance.","type":"ServiceUnavailableError","code":503}}`
	chatAbortBody   = `{"choices":[{"index":0,"message":{"role":"assistant","content":""},"finish_reason":"abort"}]}`
)

// newPrefillGateway starts a fake gateway that answers the first failures
// prefill attempts with status and body, and every later attempt with HTTP 200
// and a KV handoff whose remote_host names the attempt. It returns the client
// and the attempt counter.
func newPrefillGateway(t *testing.T, failures, status int, body string) (*gateway.Client, *atomic.Int32) {
	t.Helper()
	var attempts atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		attempt := int(attempts.Add(1))
		if attempt <= failures {
			w.WriteHeader(status)
			_, _ = w.Write([]byte(body))
			return
		}
		_, _ = fmt.Fprintf(w, `{"choices":[{"index":0,"finish_reason":"length"}],"kv_transfer_params":{"remote_block_ids":[1],"remote_host":%q}}`,
			attemptHost(gateway.PhasePrefill, attempt))
	}))
	t.Cleanup(srv.Close)
	return gateway.New(config.GatewayConfig{Address: srv.URL}), &attempts
}

// newPrefillOnlyPipeline returns a pipeline of one kv-nixl prefill step that
// honors maxReruns re-runs for each request.
func newPrefillOnlyPipeline(t *testing.T, gwClient *gateway.Client, maxReruns int) *pipeline.Pipeline {
	t.Helper()
	step, err := NewPrefillStep(gwClient, map[string]any{ParamKVConnector: kv.NIXL})
	require.NoError(t, err)
	p := pipeline.New([]pipeline.Step{step})
	p.SetMaxStepReruns(maxReruns)
	return p
}

func newPrefillRequest(path string) *pipeline.RequestContext {
	return &pipeline.RequestContext{
		RequestID:        "req-prefill",
		Model:            "m",
		OriginalPath:     path,
		TokenIDs:         []uint32{1, 2, 3},
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model":    "m",
			"messages": []any{map[string]any{"role": "user", "content": "hi"}},
		},
	}
}

func TestPrefillStep_RerunsAbortedPrefill(t *testing.T) {
	tests := []struct {
		name string
		path string
		body string
	}{
		{name: "chat_completions", path: reqcommon.PathChatCompletions, body: chatAbortBody},
		{name: "completions", path: reqcommon.PathCompletions,
			body: `{"choices":[{"index":0,"text":"","finish_reason":"abort"}]}`},
		{name: "generate", path: reqcommon.PathVLLMGenerate,
			body: `{"request_id":"req-prefill","choices":[{"index":0,"token_ids":[],"finish_reason":"abort"}]}`},
		{name: "empty_kv_transfer_params", path: reqcommon.PathChatCompletions,
			body: `{"choices":[{"index":0,"finish_reason":"abort"}],"kv_transfer_params":{}}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
			gwClient, attempts := newPrefillGateway(t, 1, http.StatusOK, tt.body)
			reqCtx := newPrefillRequest(tt.path)

			require.NoError(t, newPrefillOnlyPipeline(t, gwClient, 1).Execute(rerunTestContext(t), reqCtx))

			require.EqualValues(t, 2, attempts.Load())
			require.Equal(t, attemptHost(gateway.PhasePrefill, 2), reqCtx.KVTransferParams["remote_host"],
				"decode gets the KV handoff of the second prefill")
			require.InDelta(t, 1.0, counterValue(t, reg, stepRerunMetric, map[string]string{"step": PrefillStepName}), 1e-9)
			require.Zero(t, counterValue(t, reg, stepErrorMetric, map[string]string{"step": PrefillStepName}))
		})
	}
}

func TestPrefillStep_AnswersServiceUnavailableForAbortWithoutRerunLeft(t *testing.T) {
	tests := []struct {
		name      string
		maxReruns int
	}{
		{name: "reruns_disabled", maxReruns: 0},
		{name: "after_last_rerun", maxReruns: 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gwClient, attempts := newPrefillGateway(t, tt.maxReruns+1, http.StatusOK, chatAbortBody)
			reqCtx := newPrefillRequest(reqcommon.PathChatCompletions)

			err := newPrefillOnlyPipeline(t, gwClient, tt.maxReruns).Execute(rerunTestContext(t), reqCtx)

			require.ErrorIs(t, err, pipeline.ErrServiceUnavailable)
			var upstream *pipeline.UpstreamError
			require.ErrorAs(t, err, &upstream)
			require.Equal(t, PrefillStepName, upstream.Step)
			require.EqualValues(t, tt.maxReruns+1, attempts.Load())
			require.Empty(t, reqCtx.KVTransferParams, "a prefill that did not run leaves no KV handoff")
		})
	}
}

// A 503 is not run again, also with a re-run left: the Gateway retry policy
// owns retries toward workers. The client gets the 503.
func TestPrefillStep_PassesServiceUnavailableThrough(t *testing.T) {
	for _, maxReruns := range []int{0, 1} {
		t.Run(fmt.Sprintf("max_step_reruns_%d", maxReruns), func(t *testing.T) {
			reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
			gwClient, attempts := newPrefillGateway(t, 1, http.StatusServiceUnavailable, drainRejectBody)
			reqCtx := newPrefillRequest(reqcommon.PathChatCompletions)

			err := newPrefillOnlyPipeline(t, gwClient, maxReruns).Execute(rerunTestContext(t), reqCtx)

			require.ErrorIs(t, err, pipeline.ErrServiceUnavailable)
			var upstream *pipeline.UpstreamError
			require.ErrorAs(t, err, &upstream)
			require.Equal(t, http.StatusServiceUnavailable, upstream.StatusCode)
			require.EqualValues(t, 1, attempts.Load())
			require.Zero(t, counterValue(t, reg, stepRerunMetric, map[string]string{"step": PrefillStepName}))
		})
	}
}

// A prefill that the worker ran is not run again: an abort with a KV handoff,
// and a reply without kv_transfer_params (engines before v0.29.0), where decode
// computes the prompt.
func TestPrefillStep_KeepsPrefillTheWorkerRan(t *testing.T) {
	tests := []struct {
		name           string
		body           string
		wantRemoteHost any
	}{
		{name: "abort_with_remote_block_ids",
			body:           `{"choices":[{"index":0,"finish_reason":"abort"}],"kv_transfer_params":{"remote_block_ids":[7],"remote_host":"kept"}}`,
			wantRemoteHost: "kept"},
		{name: "no_kv_transfer_params", body: `{"choices":[{"index":0,"finish_reason":"length"}]}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
			gwClient, attempts := newPrefillGateway(t, 1, http.StatusOK, tt.body)
			reqCtx := newPrefillRequest(reqcommon.PathChatCompletions)

			require.NoError(t, newPrefillOnlyPipeline(t, gwClient, 1).Execute(rerunTestContext(t), reqCtx))

			require.EqualValues(t, 1, attempts.Load())
			require.Equal(t, tt.wantRemoteHost, reqCtx.KVTransferParams["remote_host"])
			require.Zero(t, counterValue(t, reg, stepRerunMetric, map[string]string{"step": PrefillStepName}))
		})
	}
}

func TestPrefillStep_InternalServerErrorIsNotRerun(t *testing.T) {
	gwClient, attempts := newPrefillGateway(t, 1, http.StatusInternalServerError, `{"error":{"message":"boom","code":500}}`)
	reqCtx := newPrefillRequest(reqcommon.PathChatCompletions)

	err := newPrefillOnlyPipeline(t, gwClient, 1).Execute(rerunTestContext(t), reqCtx)

	var upstream *pipeline.UpstreamError
	require.ErrorAs(t, err, &upstream)
	require.Equal(t, http.StatusInternalServerError, upstream.StatusCode)
	require.NotErrorIs(t, err, pipeline.ErrServiceUnavailable)
	require.EqualValues(t, 1, attempts.Load())
}

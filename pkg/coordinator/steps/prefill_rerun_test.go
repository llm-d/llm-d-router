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
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/ec"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/metrics/metricstest"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

const chatAbortBody = `{"choices":[{"index":0,"message":{"role":"assistant","content":""},"finish_reason":"abort"}]}`

// newPrefillGateway starts a fake gateway that answers the first failures
// prefill attempts with status and body, and every later attempt with HTTP 200
// and a KV handoff whose remote_host names the attempt. The endpoint header of
// a response names the attempt too. It returns the client and the attempt
// counter.
func newPrefillGateway(t *testing.T, failures, status int, body string) (*gateway.Client, *atomic.Int32) {
	t.Helper()
	var attempts atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		attempt := int(attempts.Add(1))
		w.Header().Set(routing.PrefillEndpointHeader, attemptHost(gateway.PhasePrefill, attempt)+":8000")
		w.Header().Set(routing.KVCachePrefillHeader, "192.0.2.1:5555") // kv-offloading fails without it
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

// The worker that aborted may have loaded the encoder output, and the encoder may
// have dropped it since. So encode runs again too, and the second prefill gets the
// output of the second encode only.
func TestPrefillStep_RerunsAbortedPrefillFromEncode(t *testing.T) {
	var mu sync.Mutex
	attempts := map[string]int{}
	var ecParams []any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		phase := r.Header.Get(reqcommon.EPPProfileHeaderKey)
		attempts[phase]++
		host := attemptHost(phase, attempts[phase])
		if phase == gateway.PhaseEncode {
			_, _ = fmt.Fprintf(w, `{"ec_transfer_params":{"img-hash":{"peer_host":%q}}}`, host)
			return
		}
		var body map[string]any
		assert.NoError(t, json.NewDecoder(r.Body).Decode(&body))
		ecParams = append(ecParams, body[reqcommon.FieldECTransferParams])
		if attempts[phase] == 1 {
			_, _ = w.Write([]byte(`{"choices":[{"index":0,"token_ids":[],"finish_reason":"abort"}]}`))
			return
		}
		_, _ = fmt.Fprintf(w, `{"kv_transfer_params":{"remote_block_ids":[1],"remote_host":%q}}`, host)
	}))
	t.Cleanup(srv.Close)
	gwClient := gateway.New(config.GatewayConfig{Address: srv.URL})
	encode, err := NewEncodeStep(gwClient, map[string]any{
		config.ParamWorkerFormat: config.WorkerFormatTokens, ParamECConnector: ec.NIXL,
	})
	require.NoError(t, err)
	prefill, err := NewPrefillStep(gwClient, map[string]any{
		config.ParamWorkerFormat: config.WorkerFormatTokens, ParamECConnector: ec.NIXL, ParamKVConnector: kv.NIXL,
	})
	require.NoError(t, err)
	p := pipeline.New([]pipeline.Step{encode, prefill})
	p.SetMaxStepReruns(1)

	reqCtx := &pipeline.RequestContext{
		RequestID: "req-prefill",
		Model:     "m",
		TokenIDs:  []uint32{1, 32000, 2},
		MultimodalEntries: []pipeline.MultimodalEntry{{
			Modality: reqcommon.ModalityImage, Hash: "img-hash", KwargsData: "dDE=",
			Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 1},
		}},
		KVTransferParams: map[string]any{},
	}
	require.NoError(t, p.Execute(rerunTestContext(t), reqCtx))

	require.Equal(t, map[string]int{gateway.PhaseEncode: 2, gateway.PhasePrefill: 2}, attempts)
	require.Equal(t, []any{
		map[string]any{"img-hash": map[string]any{"peer_host": attemptHost(gateway.PhaseEncode, 1)}},
		map[string]any{"img-hash": map[string]any{"peer_host": attemptHost(gateway.PhaseEncode, 2)}},
	}, ecParams)
	require.Equal(t, attemptHost(gateway.PhasePrefill, 2), reqCtx.KVTransferParams["remote_host"])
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
			reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
			gwClient, attempts := newPrefillGateway(t, tt.maxReruns+1, http.StatusOK, chatAbortBody)
			reqCtx := newPrefillRequest(reqcommon.PathChatCompletions)
			var logs strings.Builder
			ctx := log.IntoContext(rerunTestContext(t), funcr.New(func(_, args string) { logs.WriteString(args) }, funcr.Options{}))

			err := newPrefillOnlyPipeline(t, gwClient, tt.maxReruns).Execute(ctx, reqCtx)

			require.ErrorIs(t, err, pipeline.ErrServiceUnavailable)
			var upstream *pipeline.UpstreamError
			require.ErrorAs(t, err, &upstream)
			require.Equal(t, PrefillStepName, upstream.Step)
			require.EqualValues(t, tt.maxReruns+1, attempts.Load())
			require.Empty(t, reqCtx.KVTransferParams, "a prefill that did not run leaves no KV handoff")
			require.InDelta(t, 1.0, counterValue(t, reg, stepErrorMetric,
				map[string]string{"step": PrefillStepName, "error_code": coordmetrics.ErrorCodeUpstream5xx}), 1e-9)
			for attempt := 1; attempt <= tt.maxReruns+1; attempt++ {
				require.Contains(t, logs.String(), fmt.Sprintf(`"endpoint"="%s:8000"`, attemptHost(gateway.PhasePrefill, attempt)))
			}
		})
	}
}

// Only kv-nixl reports the KV handoff in remote_block_ids. With another
// connector, an abort does not say whether decode can load the KV blocks.
func TestPrefillStep_KeepsAbortedPrefillOfOtherConnectors(t *testing.T) {
	for _, connector := range []string{kv.SharedStorage, kv.Offloading} {
		t.Run(connector, func(t *testing.T) {
			gwClient, attempts := newPrefillGateway(t, 2, http.StatusOK, chatAbortBody)
			step, err := NewPrefillStep(gwClient, map[string]any{ParamKVConnector: connector})
			require.NoError(t, err)
			p := pipeline.New([]pipeline.Step{step})
			p.SetMaxStepReruns(1)
			reqCtx := newPrefillRequest(reqcommon.PathChatCompletions)

			require.NoError(t, p.Execute(rerunTestContext(t), reqCtx))

			require.EqualValues(t, 1, attempts.Load())
			require.True(t, reqCtx.PrefillRan)
		})
	}
}

// A prefill that the worker ran is not run again: an abort with a KV handoff,
// and a finished reply without kv_transfer_params (engines before v0.29.0),
// where decode computes the prompt.
func TestPrefillStep_KeepsPrefillTheWorkerRan(t *testing.T) {
	tests := []struct {
		name           string
		body           string
		wantRemoteHost any
	}{
		{name: "abort_with_remote_block_ids",
			body:           `{"choices":[{"index":0,"finish_reason":"abort"}],"kv_transfer_params":{"remote_block_ids":[7],"remote_host":"kept"}}`,
			wantRemoteHost: "kept"},
		{name: "finished_without_kv_transfer_params", body: `{"choices":[{"index":0,"finish_reason":"length"}]}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
			gwClient, attempts := newPrefillGateway(t, 1, http.StatusOK, tt.body)
			reqCtx := newPrefillRequest(reqcommon.PathChatCompletions)

			require.NoError(t, newPrefillOnlyPipeline(t, gwClient, 1).Execute(rerunTestContext(t), reqCtx))

			require.EqualValues(t, 1, attempts.Load())
			require.True(t, reqCtx.PrefillRan)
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

type rerunStubStep struct {
	name string
	fn   func(reqCtx *pipeline.RequestContext) error
}

func (s *rerunStubStep) Name() string { return s.name }
func (s *rerunStubStep) Execute(_ context.Context, reqCtx *pipeline.RequestContext) error {
	return s.fn(reqCtx)
}

func TestPrefillStep_RerunFromEncodeClearsCapturedRevisionHeader(t *testing.T) {
	auth, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte("test-shared-secret-key-000000001")}, 0)
	require.NoError(t, err)
	var mu sync.Mutex
	attempts := map[string]int{}
	headers := map[string][]http.Header{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		phase := r.Header.Get(reqcommon.EPPProfileHeaderKey)
		attempts[phase]++
		headers[phase] = append(headers[phase], r.Header.Clone())
		attempt := attempts[phase]
		host := attemptHost(phase, attempt)
		switch {
		case phase == gateway.PhaseEncode && attempt == 1:
			w.Header().Set(reqcommon.DisaggregatedRevisionHeaderKey, "rev-draining")
			w.Header().Set(rerunCustomRouteHeader, "enc-old")
			_, _ = fmt.Fprintf(w, `{"ec_transfer_params":{"img-hash":{"peer_host":%q}}}`, host)
		case phase == gateway.PhaseEncode:
			w.Header().Set(reqcommon.DisaggregatedRevisionHeaderKey, "rev-healthy")
			_, _ = fmt.Fprintf(w, `{"ec_transfer_params":{"img-hash":{"peer_host":%q}}}`, host)
		case phase == gateway.PhasePrefill && attempt == 1:
			_, _ = w.Write([]byte(`{"choices":[{"index":0,"token_ids":[],"finish_reason":"abort"}]}`))
		default:
			_, _ = fmt.Fprintf(w, `{"kv_transfer_params":{"remote_block_ids":[1],"remote_host":%q}}`, host)
		}
	}))
	t.Cleanup(srv.Close)
	gwClient := gateway.New(config.GatewayConfig{Address: srv.URL}, gateway.WithTrustedCallerAuth(auth))
	encode, err := NewEncodeStep(gwClient, map[string]any{
		config.ParamWorkerFormat: config.WorkerFormatTokens, ParamECConnector: ec.NIXL,
	})
	require.NoError(t, err)
	prefill, err := NewPrefillStep(gwClient, map[string]any{
		config.ParamWorkerFormat: config.WorkerFormatTokens, ParamECConnector: ec.NIXL, ParamKVConnector: kv.NIXL,
	})
	require.NoError(t, err)
	p, err := pipeline.NewWithForwardResponseHeaders(
		[]pipeline.Step{encode, prefill},
		[]string{reqcommon.DisaggregatedRevisionHeaderKey, rerunCustomRouteHeader},
	)
	require.NoError(t, err)
	p.SetMaxStepReruns(1)

	reqCtx := &pipeline.RequestContext{
		RequestID: "req-prefill",
		Model:     "m",
		TokenIDs:  []uint32{1, 32000, 2},
		MultimodalEntries: []pipeline.MultimodalEntry{{
			Modality: reqcommon.ModalityImage, Hash: "img-hash", KwargsData: "dDE=",
			Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 1},
		}},
		KVTransferParams: map[string]any{},
	}
	require.NoError(t, p.Execute(rerunTestContext(t), reqCtx))

	require.Equal(t, map[string]int{gateway.PhaseEncode: 2, gateway.PhasePrefill: 2}, attempts)
	decisionID := headers[gateway.PhaseEncode][0].Get(reqcommon.RevisionDecisionIDHeaderKey)
	require.NotEmpty(t, decisionID)
	require.Equal(t, decisionID, reqCtx.RevisionDecisionID)

	require.Empty(t, headers[gateway.PhaseEncode][1].Get(reqcommon.DisaggregatedRevisionHeaderKey))
	require.Empty(t, headers[gateway.PhaseEncode][1].Get(rerunCustomRouteHeader))
	require.Empty(t, headers[gateway.PhaseEncode][1].Get(reqcommon.TrustedRoutingAuthHeaderKey))
	require.Equal(t, decisionID, headers[gateway.PhaseEncode][1].Get(reqcommon.RevisionDecisionIDHeaderKey))

	require.Equal(t, "rev-draining", headers[gateway.PhasePrefill][0].Get(reqcommon.DisaggregatedRevisionHeaderKey))
	require.Equal(t, "enc-old", headers[gateway.PhasePrefill][0].Get(rerunCustomRouteHeader))
	require.Equal(t, decisionID, headers[gateway.PhasePrefill][0].Get(reqcommon.RevisionDecisionIDHeaderKey))

	require.Equal(t, "rev-healthy", headers[gateway.PhasePrefill][1].Get(reqcommon.DisaggregatedRevisionHeaderKey))
	require.Empty(t, headers[gateway.PhasePrefill][1].Get(rerunCustomRouteHeader))
	require.Equal(t, decisionID, headers[gateway.PhasePrefill][1].Get(reqcommon.RevisionDecisionIDHeaderKey))
	require.Equal(t, attemptHost(gateway.PhasePrefill, 2), reqCtx.KVTransferParams["remote_host"])
}

func TestPrefillStep_RerunFromPrefillPreservesEncodeRevisionHeader(t *testing.T) {
	var mu sync.Mutex
	attempts := map[string]int{}
	headers := map[string][]http.Header{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		phase := r.Header.Get(reqcommon.EPPProfileHeaderKey)
		attempts[phase]++
		headers[phase] = append(headers[phase], r.Header.Clone())
		attempt := attempts[phase]
		host := attemptHost(phase, attempt)
		switch {
		case phase == gateway.PhaseEncode:
			w.Header().Set(reqcommon.DisaggregatedRevisionHeaderKey, "rev-from-encode")
			_, _ = fmt.Fprintf(w, `{"ec_transfer_params":{"img-hash":{"peer_host":%q}}}`, host)
		case phase == gateway.PhasePrefill && attempt == 1:
			w.Header().Set(reqcommon.DisaggregatedRevisionHeaderKey, "rev-from-prefill-1")
			w.Header().Set(rerunCustomRouteHeader, "shard-old")
			_, _ = fmt.Fprintf(w, `{"kv_transfer_params":{"remote_block_ids":[1],"remote_host":%q}}`, host)
		default:
			_, _ = fmt.Fprintf(w, `{"kv_transfer_params":{"remote_block_ids":[1],"remote_host":%q}}`, host)
		}
	}))
	t.Cleanup(srv.Close)
	gwClient := gateway.New(config.GatewayConfig{Address: srv.URL})
	encode, err := NewEncodeStep(gwClient, map[string]any{
		config.ParamWorkerFormat: config.WorkerFormatTokens, ParamECConnector: ec.NIXL,
	})
	require.NoError(t, err)
	prefill, err := NewPrefillStep(gwClient, map[string]any{
		config.ParamWorkerFormat: config.WorkerFormatTokens, ParamECConnector: ec.NIXL, ParamKVConnector: kv.NIXL,
	})
	require.NoError(t, err)
	decodeAttempts := 0
	var decodeForwarded map[string]string
	var decodeDecisionID string
	decode := &rerunStubStep{name: DecodeStepName, fn: func(reqCtx *pipeline.RequestContext) error {
		decodeAttempts++
		if decodeAttempts == 1 {
			return &pipeline.StepRerunError{
				Step:  DecodeStepName,
				From:  PrefillStepName,
				Cause: &pipeline.UpstreamError{Step: DecodeStepName, StatusCode: http.StatusBadGateway},
			}
		}
		decodeForwarded = reqCtx.ForwardedHeaders()
		decodeDecisionID = reqCtx.RevisionDecisionID
		return nil
	}}
	p, err := pipeline.NewWithForwardResponseHeaders(
		[]pipeline.Step{encode, prefill, decode},
		[]string{reqcommon.DisaggregatedRevisionHeaderKey, rerunCustomRouteHeader},
	)
	require.NoError(t, err)
	p.SetMaxStepReruns(1)

	reqCtx := &pipeline.RequestContext{
		RequestID: "req-prefill",
		Model:     "m",
		TokenIDs:  []uint32{1, 32000, 2},
		MultimodalEntries: []pipeline.MultimodalEntry{{
			Modality: reqcommon.ModalityImage, Hash: "img-hash", KwargsData: "dDE=",
			Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 1},
		}},
		KVTransferParams: map[string]any{},
	}
	require.NoError(t, p.Execute(rerunTestContext(t), reqCtx))

	require.Equal(t, map[string]int{gateway.PhaseEncode: 1, gateway.PhasePrefill: 2}, attempts)
	decisionID := headers[gateway.PhaseEncode][0].Get(reqcommon.RevisionDecisionIDHeaderKey)
	require.NotEmpty(t, decisionID)
	require.Equal(t, decisionID, headers[gateway.PhasePrefill][0].Get(reqcommon.RevisionDecisionIDHeaderKey))
	require.Equal(t, decisionID, headers[gateway.PhasePrefill][1].Get(reqcommon.RevisionDecisionIDHeaderKey))
	require.Equal(t, decisionID, decodeDecisionID)

	require.Equal(t, "rev-from-encode", headers[gateway.PhasePrefill][0].Get(reqcommon.DisaggregatedRevisionHeaderKey))
	require.Empty(t, headers[gateway.PhasePrefill][0].Get(rerunCustomRouteHeader))

	require.Equal(t, "rev-from-encode", headers[gateway.PhasePrefill][1].Get(reqcommon.DisaggregatedRevisionHeaderKey))
	require.Empty(t, headers[gateway.PhasePrefill][1].Get(rerunCustomRouteHeader))

	require.Equal(t, "rev-from-encode", decodeForwarded[reqcommon.DisaggregatedRevisionHeaderKey])
	require.Empty(t, decodeForwarded[rerunCustomRouteHeader])
	require.Equal(t, attemptHost(gateway.PhasePrefill, 2), reqCtx.KVTransferParams["remote_host"])
}

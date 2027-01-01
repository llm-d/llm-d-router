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

package pipeline

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strings"
	"testing"
	"time"

	"github.com/go-logr/logr/funcr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/metrics/metricstest"
)

type mockStep struct {
	name string
	fn   func(ctx context.Context, rc *RequestContext) error
}

func (m *mockStep) Name() string { return m.name }
func (m *mockStep) Execute(ctx context.Context, rc *RequestContext) error {
	return m.fn(ctx, rc)
}

func TestPipeline_ExecutesStepsInOrder(t *testing.T) {
	order := []string{}
	steps := []Step{
		&mockStep{name: "a", fn: func(_ context.Context, _ *RequestContext) error {
			order = append(order, "a")
			return nil
		}},
		&mockStep{name: "b", fn: func(_ context.Context, _ *RequestContext) error {
			order = append(order, "b")
			return nil
		}},
		&mockStep{name: "c", fn: func(_ context.Context, _ *RequestContext) error {
			order = append(order, "c")
			return nil
		}},
	}

	p := New(steps)
	err := p.Execute(context.Background(), &RequestContext{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(order) != 3 || order[0] != "a" || order[1] != "b" || order[2] != "c" {
		t.Fatalf("unexpected execution order: %v", order)
	}
}

func TestPipeline_GeneratesRevisionDecisionID(t *testing.T) {
	var decisionID string
	p := New([]Step{&mockStep{name: "capture", fn: func(_ context.Context, rc *RequestContext) error {
		decisionID = rc.RevisionDecisionID
		return nil
	}}})

	if err := p.Execute(context.Background(), &RequestContext{}); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if decisionID == "" {
		t.Fatal("pipeline did not generate a revision decision ID")
	}
}

func TestPipeline_ForwardsConfiguredResponseHeadersBetweenArbitrarySteps(t *testing.T) {
	steps := []Step{
		&mockStep{name: "producer", fn: func(_ context.Context, rc *RequestContext) error {
			if got := rc.ForwardedHeaders()["x-llm-d-disagg-revision"]; got != "" {
				t.Fatalf("client supplied relay header reached first step: %q", got)
			}
			responseHeaders := make(http.Header)
			responseHeaders.Set("X-LLM-D-Disagg-Revision", "revision-b")
			responseHeaders.Set("X-Worker-Only", "worker-value")
			rc.CaptureResponseHeaders(responseHeaders)
			return nil
		}},
		&mockStep{name: "consumer", fn: func(_ context.Context, rc *RequestContext) error {
			headers := rc.ForwardedHeaders()
			if got := headers["x-llm-d-disagg-revision"]; got != "revision-b" {
				t.Fatalf("relayed revision = %q, want %q", got, "revision-b")
			}
			if got := headers["x-worker-only"]; got != "" {
				t.Fatalf("unconfigured response header was relayed: %q", got)
			}
			return nil
		}},
	}

	p, err := NewWithForwardResponseHeaders(steps, []string{" X-LLM-D-Disagg-Revision "})
	if err != nil {
		t.Fatalf("NewWithForwardResponseHeaders() error = %v", err)
	}
	reqCtx := &RequestContext{OriginalHeaders: http.Header{"X-LLM-D-Disagg-Revision": {"client-revision"}}}
	if err := p.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("Execute() error = %v", err)
	}
}

func TestPipeline_SelectsMostFrequentValueForEachForwardedHeader(t *testing.T) {
	steps := []Step{
		&mockStep{name: "producer", fn: func(_ context.Context, rc *RequestContext) error {
			responses := []http.Header{
				{"X-Route-One": {"one-b"}, "X-Route-Two": {"two-a"}},
				{"X-Route-One": {"one-a"}, "X-Route-Two": {"two-b"}},
				{"X-Route-One": {"one-a"}, "X-Route-Two": {"two-a"}},
				{"X-Route-One": {"one-b"}},
			}
			rc.CaptureResponseHeaders(responses...)
			return nil
		}},
		&mockStep{name: "consumer", fn: func(_ context.Context, rc *RequestContext) error {
			headers := rc.ForwardedHeaders()
			if got := headers["x-route-one"]; got != "one-b" {
				t.Errorf("tie winner = %q, want first value %q", got, "one-b")
			}
			if got := headers["x-route-two"]; got != "two-a" {
				t.Errorf("majority winner = %q, want %q", got, "two-a")
			}
			return nil
		}},
	}

	p, err := NewWithForwardResponseHeaders(steps, []string{"X-Route-One", "X-Route-Two"})
	if err != nil {
		t.Fatalf("NewWithForwardResponseHeaders() error = %v", err)
	}
	if err := p.Execute(context.Background(), &RequestContext{}); err != nil {
		t.Fatalf("Execute() error = %v", err)
	}
}

func TestCaptureResponseHeaders_IgnoresEmptyValues(t *testing.T) {
	rc := &RequestContext{
		forwardResponseHeaders: map[string]struct{}{"x-route": {}},
	}

	rc.CaptureResponseHeaders(
		http.Header{"X-Route": {""}},
		http.Header{"X-Route": {"route-a"}},
		http.Header{"X-Route": {""}},
	)

	if got := rc.downstreamHeaders["x-route"]; got != "route-a" {
		t.Fatalf("captured route = %q, want %q", got, "route-a")
	}
}

func TestNewWithForwardResponseHeaders_RejectsInvalidNames(t *testing.T) {
	for _, headers := range [][]string{
		{""},
		{"x-llm-d-disagg-revision", "X-LLM-D-Disagg-Revision"},
		{"Content-Type"},
		{"Accept-Encoding"},
	} {
		if _, err := NewWithForwardResponseHeaders(nil, headers); err == nil {
			t.Fatalf("NewWithForwardResponseHeaders(%v) expected error", headers)
		}
	}
}

func TestPipeline_AbortsOnError(t *testing.T) {
	executed := map[string]bool{}
	steps := []Step{
		&mockStep{name: "a", fn: func(_ context.Context, _ *RequestContext) error {
			executed["a"] = true
			return errors.New("step a failed")
		}},
		&mockStep{name: "b", fn: func(_ context.Context, _ *RequestContext) error {
			executed["b"] = true
			return nil
		}},
	}

	p := New(steps)
	err := p.Execute(context.Background(), &RequestContext{})
	if err == nil {
		t.Fatal("expected error")
	}
	if !executed["a"] {
		t.Fatal("step a should have executed")
	}
	if executed["b"] {
		t.Fatal("step b should NOT have executed")
	}
}

func TestPipeline_StopsOnErrPipelineDone(t *testing.T) {
	executed := map[string]bool{}
	steps := []Step{
		&mockStep{name: "a", fn: func(_ context.Context, _ *RequestContext) error {
			executed["a"] = true
			return ErrPipelineDone
		}},
		&mockStep{name: "b", fn: func(_ context.Context, _ *RequestContext) error {
			executed["b"] = true
			return nil
		}},
	}

	p := New(steps)
	err := p.Execute(context.Background(), &RequestContext{})
	if err != nil {
		t.Fatalf("expected nil error, got %v", err)
	}
	if !executed["a"] {
		t.Fatal("step a should have executed")
	}
	if executed["b"] {
		t.Fatal("step b should NOT have executed after ErrPipelineDone")
	}
}

func TestPipeline_RespectsContextCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	steps := []Step{
		&mockStep{name: "a", fn: func(_ context.Context, _ *RequestContext) error {
			t.Fatal("should not execute")
			return nil
		}},
	}

	p := New(steps)
	err := p.Execute(ctx, &RequestContext{})
	if err == nil {
		t.Fatal("expected cancellation error")
	}
}

// A step returns after the client's request context ended; only the context
// error itself is the departure.
func TestExecute_AbortedRequestAccounting(t *testing.T) {
	paths := []string{metricsutil.DisaggPathDecodeOnly, metricsutil.DisaggPathPrefillDecode, metricsutil.DisaggPathEncodePrefillDecode}
	codes := []string{coordmetrics.ErrorCodeInternal, coordmetrics.ErrorCodeUpstream5xx}
	cases := []struct {
		name     string
		before   []string // steps that complete before the client leaves
		during   string   // step running when the client leaves
		returns  error    // error the step returns; nil returns the context error
		wantCode string   // step_errors_total{during, wantCode}; "" counts nothing
		wantPath string   // "" records no path
	}{
		{
			name:   "probe returns before the worker answers",
			during: "conditional-decode",
		},
		{
			name:     "decode returns after prefill",
			before:   []string{"prefill"},
			during:   "decode",
			wantPath: metricsutil.DisaggPathPrefillDecode,
		},
		{
			name:     "decode streamed a 500 before the client left",
			before:   []string{"prefill"},
			during:   "decode",
			returns:  &UpstreamStreamedError{Step: "decode", StatusCode: http.StatusInternalServerError},
			wantCode: coordmetrics.ErrorCodeUpstream5xx,
			wantPath: metricsutil.DisaggPathPrefillDecode,
		},
		{
			name:     "prefill answered 503 before the client left",
			during:   "prefill",
			returns:  &UpstreamError{Step: "prefill", StatusCode: http.StatusServiceUnavailable},
			wantCode: coordmetrics.ErrorCodeUpstream5xx,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			reg := newMetricsRegistry(t)
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			steps := make([]Step, 0, len(tc.before)+1)
			for _, n := range tc.before {
				steps = append(steps, &mockStep{name: n, fn: func(context.Context, *RequestContext) error { return nil }})
			}
			steps = append(steps, &mockStep{name: tc.during, fn: func(ctx context.Context, _ *RequestContext) error {
				cancel()
				if tc.returns != nil {
					return tc.returns
				}
				return ctx.Err()
			}})

			err := New(steps).Execute(ctx, &RequestContext{Model: "m"})
			if tc.returns != nil {
				require.ErrorIs(t, err, tc.returns)
			} else {
				require.ErrorIs(t, err, context.Canceled)
			}
			for _, code := range codes {
				want := 0.0
				if code == tc.wantCode {
					want = 1
				}
				require.InDelta(t, want, stepErrorCount(t, reg, tc.during, code), 1e-9, "error_code %q", code)
			}
			for _, p := range paths {
				want := 0.0
				if p == tc.wantPath {
					want = 1
				}
				require.InDelta(t, want, pathCount(t, reg, p), 1e-9, "path %q", p)
			}
		})
	}
}

// After a miss the decode phase is the decode step: the path is recorded once
// it starts, whichever step the client leaves during.
func TestExecute_DeferredProbePath(t *testing.T) {
	cases := []struct {
		name     string
		cancelIn string // step that observes the client leaving; the probe itself for right after the miss
		wantPath string // "" records no path
	}{
		{name: "client leaves right after the miss", cancelIn: "conditional-decode"},
		{name: "client leaves during prefill", cancelIn: "prefill"},
		{name: "client leaves during decode", cancelIn: "decode", wantPath: metricsutil.DisaggPathPrefillDecode},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			reg := newMetricsRegistry(t)
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			stepFn := func(name string) func(context.Context, *RequestContext) error {
				return func(ctx context.Context, _ *RequestContext) error {
					if name != tc.cancelIn {
						return nil
					}
					cancel()
					if name == "conditional-decode" {
						return nil // the miss arrived; the proxy swallows it before looking at the context
					}
					return ctx.Err()
				}
			}
			steps := []Step{
				&mockStep{name: "conditional-decode", fn: stepFn("conditional-decode")},
				&mockStep{name: "prefill", fn: stepFn("prefill")},
				&mockStep{name: "decode", fn: stepFn("decode")},
			}

			err := New(steps).Execute(ctx, &RequestContext{Model: "m"})
			require.ErrorIs(t, err, context.Canceled)
			for _, p := range []string{metricsutil.DisaggPathDecodeOnly, metricsutil.DisaggPathPrefillDecode, metricsutil.DisaggPathEncodePrefillDecode} {
				want := 0.0
				if p == tc.wantPath {
					want = 1
				}
				require.InDelta(t, want, pathCount(t, reg, p), 1e-9, "path %q", p)
			}
		})
	}
}

// newMetricsRegistry wires the coordinator's package-level metric vectors
// onto a fresh registry so the pipeline's step recording is observable in
// isolation, and clears their state so concurrent tests do not see each
// other's increments.
func newMetricsRegistry(t *testing.T) *prometheus.Registry {
	return metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
}

// stepErrorCount reads the error counter for the given step and error_code
// via the passed gatherer. Absent series is 0.
func stepErrorCount(t *testing.T, reg *prometheus.Registry, step, errorCode string) float64 {
	t.Helper()
	mfs, err := reg.Gather()
	require.NoError(t, err)
	for _, mf := range mfs {
		if mf.GetName() != "llm_d_coordinator_step_errors_total" {
			continue
		}
		for _, m := range mf.GetMetric() {
			labels := map[string]string{}
			for _, l := range m.GetLabel() {
				labels[l.GetName()] = l.GetValue()
			}
			if labels["step"] == step && labels["error_code"] == errorCode {
				return m.GetCounter().GetValue()
			}
		}
	}
	return 0
}

func TestExecute_SuccessRecordsStepDuration(t *testing.T) {
	reg := newMetricsRegistry(t)
	steps := []Step{
		&mockStep{name: "render", fn: func(_ context.Context, _ *RequestContext) error { return nil }},
		&mockStep{name: "decode", fn: func(_ context.Context, _ *RequestContext) error { return nil }},
	}

	if err := New(steps).Execute(context.Background(), &RequestContext{}); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	require.InDelta(t, 0.0,
		mustGauge(t, reg, "llm_d_coordinator_step_running", map[string]string{"step": "render"}),
		1e-9, "step_running must be balanced back to 0 after success",
	)
	require.InDelta(t, 0.0, stepErrorCount(t, reg, "render", coordmetrics.ErrorCodeInternal), 1e-9)
}

func TestExecute_StepPanicRecordsErrorAndBalancesGauge(t *testing.T) {
	reg := newMetricsRegistry(t)
	steps := []Step{
		&mockStep{name: "render", fn: func(_ context.Context, _ *RequestContext) error {
			panic("boom")
		}},
	}
	defer func() {
		r := recover()
		require.NotNil(t, r, "step panic must propagate out of Execute so chi Recoverer handles it")
		require.InDelta(t, 0.0,
			mustGauge(t, reg, "llm_d_coordinator_step_running", map[string]string{"step": "render"}),
			1e-9, "step_running must be balanced back to 0 after a step panic",
		)
		require.InDelta(t, 1.0,
			stepErrorCount(t, reg, "render", coordmetrics.ErrorCodeInternal),
			1e-9, "step_errors_total must record the panic under error_code=internal",
		)
	}()
	_ = New(steps).Execute(context.Background(), &RequestContext{})
}

func TestExecute_BadRequestErrorClassified(t *testing.T) {
	reg := newMetricsRegistry(t)
	stepErr := fmt.Errorf("render: prompt must be a string: %w", ErrBadRequest)
	steps := []Step{
		&mockStep{name: "render", fn: func(_ context.Context, _ *RequestContext) error { return stepErr }},
	}
	if err := New(steps).Execute(context.Background(), &RequestContext{}); err == nil {
		t.Fatal("expected error")
	}
	require.InDelta(t, 1.0, stepErrorCount(t, reg, "render", coordmetrics.ErrorCodeBadRequest), 1e-9)
}

func TestExecute_Upstream4xxAnd5xxClassified(t *testing.T) {
	cases := []struct {
		name       string
		status     int
		wantCode   string
		otherCodes []string
	}{
		{"4xx", http.StatusUnprocessableEntity, coordmetrics.ErrorCodeUpstream4xx, []string{coordmetrics.ErrorCodeUpstream5xx, coordmetrics.ErrorCodeInternal}},
		{"5xx", http.StatusServiceUnavailable, coordmetrics.ErrorCodeUpstream5xx, []string{coordmetrics.ErrorCodeUpstream4xx, coordmetrics.ErrorCodeInternal}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			reg := newMetricsRegistry(t)
			stepErr := fmt.Errorf("prefill: %w", &UpstreamError{Step: "prefill", StatusCode: tc.status})
			steps := []Step{
				&mockStep{name: "prefill", fn: func(_ context.Context, _ *RequestContext) error { return stepErr }},
			}
			if err := New(steps).Execute(context.Background(), &RequestContext{}); err == nil {
				t.Fatal("expected error")
			}
			require.InDelta(t, 1.0, stepErrorCount(t, reg, "prefill", tc.wantCode), 1e-9)
			for _, other := range tc.otherCodes {
				require.Zero(t, stepErrorCount(t, reg, "prefill", other), "series for %q must be absent", other)
			}
		})
	}
}

func TestUpstreamError_Error(t *testing.T) {
	cases := []struct {
		name   string
		status int
		want   string
	}{
		{"status", http.StatusServiceUnavailable, "async-broker: upstream returned HTTP 503"},
		{"transport", 0, "async-broker: upstream transport error"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := &UpstreamError{Step: "async-broker", StatusCode: tc.status}
			require.Equal(t, tc.want, err.Error())
		})
	}
}

func TestExecute_ErrPipelineDoneIsNotAnError(t *testing.T) {
	reg := newMetricsRegistry(t)
	steps := []Step{
		&mockStep{name: "conditional-decode", fn: func(_ context.Context, _ *RequestContext) error { return ErrPipelineDone }},
	}
	if err := New(steps).Execute(context.Background(), &RequestContext{}); err != nil {
		t.Fatalf("expected nil (clean early exit), got %v", err)
	}
	// No error code should have any observations; the metric family may still
	// carry other series from prior tests, so scan for our step name.
	for _, code := range []string{coordmetrics.ErrorCodeBadRequest, coordmetrics.ErrorCodeUpstream4xx, coordmetrics.ErrorCodeUpstream5xx, coordmetrics.ErrorCodeInternal} {
		require.Zero(t, stepErrorCount(t, reg, "conditional-decode", code))
	}
}

func TestExecute_ResponseWrittenErrorClassified(t *testing.T) {
	cases := []struct {
		name     string
		cause    error
		wantCode string
	}{
		{"bad request", ErrBadRequest, coordmetrics.ErrorCodeBadRequest},
		{"upstream", &UpstreamError{Step: "async-broker", StatusCode: http.StatusGatewayTimeout}, coordmetrics.ErrorCodeUpstream5xx},
		{"internal", errors.New("redis down"), coordmetrics.ErrorCodeInternal},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			reg := newMetricsRegistry(t)
			stepErr := &ResponseWrittenError{Step: "async-broker", StatusCode: http.StatusServiceUnavailable, Cause: tc.cause}
			steps := []Step{
				&mockStep{name: "async-broker", fn: func(_ context.Context, _ *RequestContext) error { return stepErr }},
			}
			err := New(steps).Execute(context.Background(), &RequestContext{})
			require.ErrorIs(t, err, stepErr)
			require.InDelta(t, 1.0, stepErrorCount(t, reg, "async-broker", tc.wantCode), 1e-9)
		})
	}
}

// pathCount reads the execution_path_total counter for the given path under
// the test's canonical model_name "m".
func pathCount(t *testing.T, reg *prometheus.Registry, path string) float64 {
	t.Helper()
	mfs, err := reg.Gather()
	require.NoError(t, err)
	for _, mf := range mfs {
		if mf.GetName() != "llm_d_coordinator_execution_path_total" {
			continue
		}
		for _, m := range mf.GetMetric() {
			labels := map[string]string{}
			for _, l := range m.GetLabel() {
				labels[l.GetName()] = l.GetValue()
			}
			if labels["model_name"] == "m" && labels["path"] == path {
				return m.GetCounter().GetValue()
			}
		}
	}
	return 0
}

// inputTokensCount reads the request_input_tokens histogram observation count
// for the given model. Zero means the histogram never observed a value for
// that label combination.
func inputTokensCount(t *testing.T, reg *prometheus.Registry, model string) uint64 {
	t.Helper()
	mfs, err := reg.Gather()
	require.NoError(t, err)
	for _, mf := range mfs {
		if mf.GetName() != "llm_d_coordinator_request_input_tokens" {
			continue
		}
		for _, m := range mf.GetMetric() {
			labels := map[string]string{}
			for _, l := range m.GetLabel() {
				labels[l.GetName()] = l.GetValue()
			}
			if labels["model_name"] == model {
				return m.GetHistogram().GetSampleCount()
			}
		}
	}
	return 0
}

func TestExecute_ExecutionPathTable(t *testing.T) {
	cases := []struct {
		name      string
		stepNames []string
		wantPath  string
	}{
		{"decode-only via cache hit", []string{"conditional-decode"}, metricsutil.DisaggPathDecodeOnly},
		{"prefill-decode without encode", []string{"prefill", "decode"}, metricsutil.DisaggPathPrefillDecode},
		{"encode-prefill-decode full path", []string{"encode", "prefill", "decode"}, metricsutil.DisaggPathEncodePrefillDecode},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			reg := newMetricsRegistry(t)
			steps := make([]Step, 0, len(tc.stepNames))
			for _, n := range tc.stepNames {
				fn := func(_ context.Context, _ *RequestContext) error { return nil }
				if n == "conditional-decode" {
					// The cache-hit case returns ErrPipelineDone; the executor
					// must still count the step toward the path.
					fn = func(_ context.Context, _ *RequestContext) error { return ErrPipelineDone }
				}
				steps = append(steps, &mockStep{name: n, fn: fn})
			}
			if err := New(steps).Execute(context.Background(), &RequestContext{Model: "m"}); err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			require.InDelta(t, 1.0, pathCount(t, reg, tc.wantPath), 1e-9)
		})
	}
}

func TestExecute_ExecutionPathRecordedOnDecodeFailure(t *testing.T) {
	// Regular decode fails after running: path totals must still record the
	// request as prefill-decode.
	reg := newMetricsRegistry(t)
	steps := []Step{
		&mockStep{name: "render", fn: func(_ context.Context, _ *RequestContext) error { return nil }},
		&mockStep{name: "prefill", fn: func(_ context.Context, _ *RequestContext) error { return nil }},
		&mockStep{name: "decode", fn: func(_ context.Context, _ *RequestContext) error {
			return &UpstreamStreamedError{Step: "decode", StatusCode: http.StatusServiceUnavailable}
		}},
	}
	if err := New(steps).Execute(context.Background(), &RequestContext{Model: "m"}); err == nil {
		t.Fatal("expected error")
	}
	require.InDelta(t, 1.0, pathCount(t, reg, metricsutil.DisaggPathPrefillDecode), 1e-9)
}

func TestExecute_ExecutionPathRecordedOnConditionalDecodeFailure(t *testing.T) {
	// Conditional-decode probe fails (transport error / worker 4xx/5xx):
	// the request was routed via decode-only and must record that.
	reg := newMetricsRegistry(t)
	steps := []Step{
		&mockStep{name: "conditional-decode", fn: func(_ context.Context, _ *RequestContext) error {
			return &UpstreamStreamedError{Step: "conditional-decode", Cause: errors.New("connection reset")}
		}},
	}
	if err := New(steps).Execute(context.Background(), &RequestContext{Model: "m"}); err == nil {
		t.Fatal("expected error")
	}
	require.InDelta(t, 1.0, pathCount(t, reg, metricsutil.DisaggPathDecodeOnly), 1e-9)
}

func TestExecute_ExecutionPathNotRecordedWhenDecodeAbsent(t *testing.T) {
	reg := newMetricsRegistry(t)
	// A pipeline that aborts before decode-ish must not record any path.
	stepErr := fmt.Errorf("prefill: %w", &UpstreamError{Step: "prefill", StatusCode: http.StatusServiceUnavailable})
	steps := []Step{
		&mockStep{name: "render", fn: func(_ context.Context, _ *RequestContext) error { return nil }},
		&mockStep{name: "prefill", fn: func(_ context.Context, _ *RequestContext) error { return stepErr }},
	}
	if err := New(steps).Execute(context.Background(), &RequestContext{Model: "m"}); err == nil {
		t.Fatal("expected error")
	}
	for _, p := range []string{metricsutil.DisaggPathDecodeOnly, metricsutil.DisaggPathPrefillDecode, metricsutil.DisaggPathEncodePrefillDecode} {
		require.Zero(t, pathCount(t, reg, p))
	}
}

func TestExecute_InputTokensRecordedOnlyWhenPopulated(t *testing.T) {
	// TokenIDs is populated by render; the executor records after any success
	// or clean early-exit path.
	reg := newMetricsRegistry(t)
	steps := []Step{
		&mockStep{name: "render", fn: func(_ context.Context, rc *RequestContext) error {
			rc.TokenIDs = []uint32{1, 2, 3, 4}
			return nil
		}},
		&mockStep{name: "decode", fn: func(_ context.Context, _ *RequestContext) error { return nil }},
	}
	if err := New(steps).Execute(context.Background(), &RequestContext{Model: "m"}); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	require.Equal(t, uint64(1), inputTokensCount(t, reg, "m"))

	// A pipeline that never runs render leaves TokenIDs empty, so the
	// histogram must not observe zero.
	reg2 := newMetricsRegistry(t)
	steps2 := []Step{
		&mockStep{name: "prefill", fn: func(_ context.Context, _ *RequestContext) error {
			return fmt.Errorf("prefill: %w", &UpstreamError{Step: "prefill", StatusCode: http.StatusServiceUnavailable})
		}},
	}
	_ = New(steps2).Execute(context.Background(), &RequestContext{Model: "m"})
	require.Equal(t, uint64(0), inputTokensCount(t, reg2, "m"))

	// A render that succeeds with a zero-length prompt (e.g. completions
	// empty array) is a valid observation and must be recorded.
	reg3 := newMetricsRegistry(t)
	steps3 := []Step{
		&mockStep{name: "render", fn: func(_ context.Context, rc *RequestContext) error {
			rc.TokenIDs = []uint32{}
			return nil
		}},
	}
	if err := New(steps3).Execute(context.Background(), &RequestContext{Model: "m"}); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	require.Equal(t, uint64(1), inputTokensCount(t, reg3, "m"))
}

// mustGauge finds a gauge series matching all of labels in reg and returns
// its value. A missing series is a test failure, so callers cannot silently
// see 0 when the series was never emitted.
func mustGauge(t *testing.T, reg *prometheus.Registry, name string, labels map[string]string) float64 {
	t.Helper()
	mfs, err := reg.Gather()
	require.NoError(t, err)
	for _, mf := range mfs {
		if mf.GetName() != name {
			continue
		}
		for _, m := range mf.GetMetric() {
			match := true
			got := map[string]string{}
			for _, l := range m.GetLabel() {
				got[l.GetName()] = l.GetValue()
			}
			for k, v := range labels {
				if got[k] != v {
					match = false
					break
				}
			}
			if match {
				return m.GetGauge().GetValue()
			}
		}
	}
	t.Fatalf("gauge %s%v not present", name, labels)
	return 0
}

func histogramSampleCount(t *testing.T, reg *prometheus.Registry, name string, labels map[string]string) uint64 {
	return metricstest.HistogramCount(t, reg, name, labels)
}

func histogramSampleSum(t *testing.T, reg *prometheus.Registry, name string, labels map[string]string) float64 {
	return metricstest.HistogramSum(t, reg, name, labels)
}

func TestExecute_RecordsEncodeFanoutIncludingZero(t *testing.T) {
	reg := newMetricsRegistry(t)
	steps := []Step{
		&mockStep{name: "decode", fn: func(_ context.Context, _ *RequestContext) error { return nil }},
	}
	if err := New(steps).Execute(context.Background(), &RequestContext{Route: coordmetrics.RouteChatCompletions}); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	require.Equal(t, uint64(1), histogramSampleCount(t, reg, "llm_d_coordinator_encode_subrequests", map[string]string{"route": coordmetrics.RouteChatCompletions}))
	require.InDelta(t, 0.0, histogramSampleSum(t, reg, "llm_d_coordinator_encode_subrequests", map[string]string{"route": coordmetrics.RouteChatCompletions}), 1e-9)

	reg = newMetricsRegistry(t)
	steps = []Step{
		&mockStep{name: "encode", fn: func(_ context.Context, rc *RequestContext) error {
			rc.EncodeFanout = 3
			return nil
		}},
		&mockStep{name: "decode", fn: func(_ context.Context, _ *RequestContext) error { return nil }},
	}
	// Empty Route is normalized to RouteUnknown by boundRoute at record time.
	if err := New(steps).Execute(context.Background(), &RequestContext{}); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	require.Equal(t, uint64(1), histogramSampleCount(t, reg, "llm_d_coordinator_encode_subrequests", map[string]string{"route": coordmetrics.RouteUnknown}))
	require.InDelta(t, 3.0, histogramSampleSum(t, reg, "llm_d_coordinator_encode_subrequests", map[string]string{"route": coordmetrics.RouteUnknown}), 1e-9)
}

func TestExecuteStep_RecordsStepMetrics(t *testing.T) {
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	for _, tc := range []struct {
		name      string
		ctx       context.Context
		err       error
		wantError string
	}{
		{name: "success", ctx: context.Background()},
		{name: "bad_request", ctx: context.Background(), err: fmt.Errorf("bad media: %w", ErrBadRequest), wantError: coordmetrics.ErrorCodeBadRequest},
		{name: "client_cancellation", ctx: cancelled, err: fmt.Errorf("download: %w", context.Canceled)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reg := newMetricsRegistry(t)
			step := &mockStep{name: "prefetch", fn: func(context.Context, *RequestContext) error { return tc.err }}
			require.ErrorIs(t, ExecuteStep(tc.ctx, &RequestContext{}, step), tc.err)
			require.Equal(t, uint64(1), histogramSampleCount(t, reg, stepDurationMetric, map[string]string{"step": "prefetch"}))
			require.InDelta(t, 0.0, mustGauge(t, reg, "llm_d_coordinator_step_running", map[string]string{"step": "prefetch"}), 1e-9)
			for _, code := range []string{coordmetrics.ErrorCodeBadRequest, coordmetrics.ErrorCodeInternal} {
				want := 0.0
				if code == tc.wantError {
					want = 1
				}
				require.InDelta(t, want, stepErrorCount(t, reg, "prefetch", code), 1e-9, code)
			}
		})
	}
}

// skipStep is a mockStep that implements Skipper.
type skipStep struct {
	mockStep
	skip bool
}

func (s *skipStep) Skip(*RequestContext) bool { return s.skip }

// stepSeries counts the series of the step_* metric name that carry the step
// label value step.
func stepSeries(t *testing.T, reg *prometheus.Registry, name, step string) int {
	t.Helper()
	mfs, err := reg.Gather()
	require.NoError(t, err)
	n := 0
	for _, mf := range mfs {
		if mf.GetName() != name {
			continue
		}
		for _, m := range mf.GetMetric() {
			for _, l := range m.GetLabel() {
				if l.GetName() == "step" && l.GetValue() == step {
					n++
				}
			}
		}
	}
	return n
}

// A step that skips the request does not run and leaves no span, step_*
// series or timing; one that does not skip runs as any step does.
func TestExecute_SkipperStep(t *testing.T) {
	for _, tc := range []struct {
		name string
		skip bool
	}{
		{"skipped", true},
		{"not_skipped", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			recorder := setupSpanRecorder(t)
			reg := newMetricsRegistry(t)
			var logged []string
			ctx := log.IntoContext(context.Background(), funcr.New(func(_, args string) {
				logged = append(logged, args)
			}, funcr.Options{Verbosity: logutil.DEFAULT}))
			calls := 0
			prefetch := &skipStep{skip: tc.skip, mockStep: mockStep{name: "prefetch", fn: func(context.Context, *RequestContext) error {
				calls++
				time.Sleep(time.Millisecond)
				return nil
			}}}
			decode := &mockStep{name: "decode", fn: func(context.Context, *RequestContext) error { return nil }}
			reqCtx := &RequestContext{}

			require.NoError(t, New([]Step{prefetch, decode}).Execute(ctx, reqCtx))

			want := 1
			if tc.skip {
				want = 0
			}
			require.Equal(t, want, calls)
			require.Equal(t, uint64(want), histogramSampleCount(t, reg, stepDurationMetric, map[string]string{"step": "prefetch"}))
			require.Equal(t, want, stepSeries(t, reg, "llm_d_coordinator_step_running", "prefetch"))
			require.Equal(t, want, strings.Count(strings.Join(spanNames(recorder), ","), "prefetch"))
			require.Equal(t, want, strings.Count(strings.Join(logged, "\n"), `"prefetch"=`))
			require.Equal(t, want == 1, reqCtx.StepDuration >= time.Millisecond)
			require.Equal(t, uint64(1), histogramSampleCount(t, reg, stepDurationMetric, map[string]string{"step": "decode"}))
		})
	}
}

// A re-run that starts at a skipped step skips it again and re-runs the steps
// after it.
func TestExecute_StepRerunFromSkippedStep(t *testing.T) {
	prefetchCalls, renderCalls, decodeCalls := 0, 0, 0
	steps := []Step{
		&skipStep{skip: true, mockStep: mockStep{name: "prefetch", fn: func(context.Context, *RequestContext) error {
			prefetchCalls++
			return nil
		}}},
		&mockStep{name: "render", fn: func(context.Context, *RequestContext) error {
			renderCalls++
			return nil
		}},
		&mockStep{name: "decode", fn: func(context.Context, *RequestContext) error {
			decodeCalls++
			if decodeCalls == 1 {
				return &StepRerunError{Step: "decode", From: "prefetch", Cause: errors.New("retryable")}
			}
			return nil
		}},
	}
	p := New(steps)
	p.SetMaxStepReruns(1)
	require.NoError(t, p.Execute(context.Background(), &RequestContext{}))
	require.Zero(t, prefetchCalls)
	require.Equal(t, 2, renderCalls)
	require.Equal(t, 2, decodeCalls)
}

func TestExecuteStep_SkippedStepRecordsNothing(t *testing.T) {
	reg := newMetricsRegistry(t)
	calls := 0
	step := &skipStep{skip: true, mockStep: mockStep{name: "prefetch", fn: func(context.Context, *RequestContext) error {
		calls++
		return errors.New("must not run")
	}}}
	require.NoError(t, ExecuteStep(context.Background(), &RequestContext{}, step))
	require.Zero(t, calls)
	require.Zero(t, stepSeries(t, reg, stepDurationMetric, "prefetch"))
	require.Zero(t, stepSeries(t, reg, "llm_d_coordinator_step_running", "prefetch"))
}

func TestExecute_AccumulatesStepDuration(t *testing.T) {
	reqCtx := &RequestContext{}
	// Each step sleeps briefly: with instantly-returning fns the measured
	// durations can round to zero on coarse clocks and make the test flaky.
	steps := []Step{
		&mockStep{name: "render", fn: func(_ context.Context, _ *RequestContext) error {
			time.Sleep(time.Millisecond)
			return nil
		}},
		&mockStep{name: "decode", fn: func(_ context.Context, _ *RequestContext) error {
			time.Sleep(time.Millisecond)
			return nil
		}},
	}
	if err := New(steps).Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if reqCtx.StepDuration <= 0 {
		t.Fatalf("expected StepDuration > 0, got %s", reqCtx.StepDuration)
	}
}

// stepRerunCount reads step_reruns_total for the given step via the passed
// gatherer. Absent series is 0.
func stepRerunCount(t *testing.T, reg *prometheus.Registry, step string) float64 {
	t.Helper()
	mfs, err := reg.Gather()
	require.NoError(t, err)
	for _, mf := range mfs {
		if mf.GetName() != "llm_d_coordinator_step_reruns_total" {
			continue
		}
		for _, m := range mf.GetMetric() {
			for _, l := range m.GetLabel() {
				if l.GetName() == "step" && l.GetValue() == step {
					return m.GetCounter().GetValue()
				}
			}
		}
	}
	return 0
}

func TestExecute_StepRerun(t *testing.T) {
	cases := []struct {
		name       string
		steps      []string // step names, in pipeline order
		maxReruns  int
		failing    string // step that asks for a re-run
		from       string // step that the re-run starts from
		failures   int    // attempts of failing that ask for a re-run
		wantOrder  []string
		wantReruns float64
		wantErr    bool
	}{
		{
			name:       "restarts at the named earlier step",
			steps:      []string{"encode", "prefill", "decode"},
			maxReruns:  1,
			failing:    "decode",
			from:       "prefill",
			failures:   1,
			wantOrder:  []string{"encode", "prefill", "decode", "prefill", "decode"},
			wantReruns: 1,
		},
		{
			name:       "restarts at the failed step when the named step is absent",
			steps:      []string{"encode", "decode"},
			maxReruns:  1,
			failing:    "decode",
			from:       "prefill",
			failures:   1,
			wantOrder:  []string{"encode", "decode", "decode"},
			wantReruns: 1,
		},
		{
			name:       "honors each re-run up to the limit",
			steps:      []string{"prefill", "decode"},
			maxReruns:  2,
			failing:    "decode",
			from:       "prefill",
			failures:   2,
			wantOrder:  []string{"prefill", "decode", "prefill", "decode", "prefill", "decode"},
			wantReruns: 2,
		},
		{
			name:       "returns the step error after the last re-run",
			steps:      []string{"prefill", "decode"},
			maxReruns:  1,
			failing:    "decode",
			from:       "prefill",
			failures:   2,
			wantOrder:  []string{"prefill", "decode", "prefill", "decode"},
			wantReruns: 1,
			wantErr:    true,
		},
		{
			name:      "does not re-run by default",
			steps:     []string{"prefill", "decode"},
			failing:   "decode",
			from:      "prefill",
			failures:  1,
			wantOrder: []string{"prefill", "decode"},
			wantErr:   true,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			reg := newMetricsRegistry(t)
			upstream := &UpstreamError{Step: tc.failing, StatusCode: http.StatusBadGateway}
			var order []string
			failures := 0
			steps := make([]Step, 0, len(tc.steps))
			for _, name := range tc.steps {
				steps = append(steps, &mockStep{name: name, fn: func(context.Context, *RequestContext) error {
					order = append(order, name)
					if name != tc.failing || failures == tc.failures {
						return nil
					}
					failures++
					return &StepRerunError{Step: name, From: tc.from, Cause: upstream}
				}})
			}
			p := New(steps)
			p.SetMaxStepReruns(tc.maxReruns)

			err := p.Execute(context.Background(), &RequestContext{})

			require.Equal(t, tc.wantOrder, order)
			require.InDelta(t, tc.wantReruns, stepRerunCount(t, reg, tc.failing), 1e-9)
			wantErrors := 0.0
			if tc.wantErr {
				require.ErrorIs(t, err, upstream)
				wantErrors = 1
			} else {
				require.NoError(t, err)
			}
			require.InDelta(t, wantErrors, stepErrorCount(t, reg, tc.failing, coordmetrics.ErrorCodeUpstream5xx), 1e-9,
				"only the error that reaches the client counts as a step error")
		})
	}
}

// The re-runs of one request are shared by its steps, and every request starts
// with the full count.
func TestExecute_StepRerunLimitIsPerRequest(t *testing.T) {
	newPipeline := func(failures map[string]int) *Pipeline {
		steps := make([]Step, 0, 3)
		for _, name := range []string{"encode", "prefill", "decode"} {
			steps = append(steps, &mockStep{name: name, fn: func(context.Context, *RequestContext) error {
				if failures[name] == 0 {
					return nil
				}
				failures[name]--
				return &StepRerunError{Step: name, From: "encode", Cause: &UpstreamError{Step: name, StatusCode: http.StatusBadGateway}}
			}})
		}
		p := New(steps)
		p.SetMaxStepReruns(1)
		return p
	}

	failures := map[string]int{"prefill": 1, "decode": 1}
	err := newPipeline(failures).Execute(context.Background(), &RequestContext{})
	require.ErrorContains(t, err, `step "decode" failed`, "prefill used the only re-run of the request")

	failures = map[string]int{"decode": 2}
	p := newPipeline(failures)
	require.Error(t, p.Execute(context.Background(), &RequestContext{}))
	require.Equal(t, 0, failures["decode"])
	failures["decode"] = 1
	require.NoError(t, p.Execute(context.Background(), &RequestContext{}), "the next request has its own re-run")
}

func TestExecute_NoStepRerunAfterClientCancellation(t *testing.T) {
	reg := newMetricsRegistry(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	attempts := 0
	p := New([]Step{&mockStep{name: "decode", fn: func(context.Context, *RequestContext) error {
		attempts++
		cancel()
		return &StepRerunError{Step: "decode", From: "prefill", Cause: &UpstreamError{Step: "decode", StatusCode: http.StatusBadGateway}}
	}}})
	p.SetMaxStepReruns(1)

	err := p.Execute(ctx, &RequestContext{})

	require.ErrorContains(t, err, `step "decode" failed`)
	require.Equal(t, 1, attempts)
	require.Zero(t, stepRerunCount(t, reg, "decode"))
	require.InDelta(t, 1.0, stepErrorCount(t, reg, "decode", coordmetrics.ErrorCodeUpstream5xx), 1e-9)
}

func TestCanRerunStep(t *testing.T) {
	var nilCtx *RequestContext
	require.False(t, nilCtx.CanRerunStep())
	require.False(t, (&RequestContext{}).CanRerunStep(), "a request outside Execute has no re-run")

	var seen []bool
	p := New([]Step{&mockStep{name: "decode", fn: func(_ context.Context, rc *RequestContext) error {
		seen = append(seen, rc.CanRerunStep())
		if len(seen) == 1 {
			return &StepRerunError{Step: "decode", From: "prefill", Cause: errors.New("unavailable")}
		}
		return nil
	}}})
	p.SetMaxStepReruns(1)
	require.NoError(t, p.Execute(context.Background(), &RequestContext{}))
	require.Equal(t, []bool{true, false}, seen, "the second attempt has no re-run left")
}

func TestStepRerunError(t *testing.T) {
	cause := &UpstreamError{Step: "decode", StatusCode: http.StatusBadGateway}
	err := &StepRerunError{Step: "decode", From: "prefill", Cause: cause}
	require.ErrorIs(t, err, cause)
	require.Equal(t, "decode: re-run requested: "+cause.Error(), err.Error())
	require.Equal(t, coordmetrics.ErrorCodeUpstream5xx, coordmetrics.ClassifyErrorCode(err, ClassifyOpts))
}

func TestExecute_StepRerunRecordsPeerFailedStepLabel(t *testing.T) {
	reg := newMetricsRegistry(t)
	decodeAttempts := 0
	p := New([]Step{
		&mockStep{name: "prefill", fn: func(context.Context, *RequestContext) error { return nil }},
		&mockStep{name: "decode", fn: func(context.Context, *RequestContext) error {
			decodeAttempts++
			if decodeAttempts == 1 {
				return &StepRerunError{
					Step:  "prefill",
					From:  "prefill",
					Cause: &UpstreamError{Step: "prefill", StatusCode: http.StatusBadGateway},
				}
			}
			return nil
		}},
	})
	p.SetMaxStepReruns(1)

	require.NoError(t, p.Execute(context.Background(), &RequestContext{}))
	require.Equal(t, 2, decodeAttempts)
	require.InDelta(t, 1.0, stepRerunCount(t, reg, "prefill"), 1e-9)
	require.Zero(t, stepRerunCount(t, reg, "decode"))
}

func TestExecute_StepRerunRestoresDownstreamHeaders(t *testing.T) {
	const (
		renderHdr  = "x-render-hdr"
		probeHdr   = "x-probe-hdr"
		prefillHdr = "x-prefill-hdr"
	)
	var (
		prefillForwarded []map[string]string
		prefillPhaseHdrs []map[string]string
		decodeForwarded  []map[string]string
		decisionIDs      []string
	)
	recordDecision := func(rc *RequestContext) {
		decisionIDs = append(decisionIDs, rc.RevisionDecisionID)
	}
	steps := []Step{
		&mockStep{name: "render", fn: func(_ context.Context, rc *RequestContext) error {
			recordDecision(rc)
			rc.CaptureResponseHeaders(http.Header{http.CanonicalHeaderKey(renderHdr): {"r1"}})
			return nil
		}},
		&mockStep{name: "conditional-decode", fn: func(_ context.Context, rc *RequestContext) error {
			recordDecision(rc)
			rc.CaptureResponseHeaders(http.Header{http.CanonicalHeaderKey(probeHdr): {"p1"}})
			return nil
		}},
		&mockStep{name: "prefill", fn: func(_ context.Context, rc *RequestContext) error {
			recordDecision(rc)
			prefillForwarded = append(prefillForwarded, rc.ForwardedHeaders())
			prefillPhaseHdrs = append(prefillPhaseHdrs, rc.PhaseRequestHeaders())
			if len(prefillForwarded) == 1 {
				rc.CaptureResponseHeaders(http.Header{
					http.CanonicalHeaderKey(reqcommon.DisaggregatedRevisionHeaderKey): {"rev-draining"},
					http.CanonicalHeaderKey(prefillHdr):                               {"shard-1"},
				})
				return nil
			}
			rc.CaptureResponseHeaders(http.Header{
				http.CanonicalHeaderKey(reqcommon.DisaggregatedRevisionHeaderKey): {"rev-healthy"},
			})
			return nil
		}},
		&mockStep{name: "decode", fn: func(_ context.Context, rc *RequestContext) error {
			recordDecision(rc)
			decodeForwarded = append(decodeForwarded, rc.ForwardedHeaders())
			if len(decodeForwarded) == 1 {
				return &StepRerunError{
					Step:  "decode",
					From:  "prefill",
					Cause: &UpstreamError{Step: "decode", StatusCode: http.StatusBadGateway},
				}
			}
			return nil
		}},
	}
	p, err := NewWithForwardResponseHeaders(steps, []string{reqcommon.DisaggregatedRevisionHeaderKey, renderHdr, probeHdr, prefillHdr})
	require.NoError(t, err)
	p.SetMaxStepReruns(1)

	require.NoError(t, p.Execute(t.Context(), &RequestContext{}))

	require.Len(t, prefillForwarded, 2)
	require.Len(t, decodeForwarded, 2)
	require.Equal(t, "r1", prefillForwarded[1][renderHdr])
	require.Equal(t, "p1", prefillForwarded[1][probeHdr])
	require.Empty(t, prefillForwarded[1][reqcommon.DisaggregatedRevisionHeaderKey])
	require.Empty(t, prefillForwarded[1][prefillHdr])

	routingAuth, err := url.ParseQuery(prefillPhaseHdrs[1][reqcommon.TrustedRoutingAuthHeaderKey])
	require.NoError(t, err)
	require.Equal(t, "r1", routingAuth.Get(renderHdr))
	require.Equal(t, "p1", routingAuth.Get(probeHdr))
	require.Empty(t, routingAuth.Get(reqcommon.DisaggregatedRevisionHeaderKey))
	require.Empty(t, routingAuth.Get(prefillHdr))

	require.Equal(t, "r1", decodeForwarded[1][renderHdr])
	require.Equal(t, "p1", decodeForwarded[1][probeHdr])
	require.Equal(t, "rev-healthy", decodeForwarded[1][reqcommon.DisaggregatedRevisionHeaderKey])
	require.Empty(t, decodeForwarded[1][prefillHdr])

	require.Len(t, decisionIDs, 6)
	require.NotEmpty(t, decisionIDs[0])
	for i, id := range decisionIDs {
		require.Equal(t, decisionIDs[0], id, "invocation %d", i)
	}
	require.Equal(t, decisionIDs[0], prefillForwarded[1][reqcommon.RevisionDecisionIDHeaderKey])
	require.Equal(t, decisionIDs[0], decodeForwarded[1][reqcommon.RevisionDecisionIDHeaderKey])
}

func TestExecute_StepRerunOverwritesStepHeaderSnapshotOnReentry(t *testing.T) {
	const (
		encHdr     = "x-enc-hdr"
		prefillHdr = "x-prefill-hdr"
	)
	upstream := &UpstreamError{Step: "upstream", StatusCode: http.StatusBadGateway}
	var (
		encodeForwarded  []map[string]string
		prefillForwarded []map[string]string
		decodeForwarded  []map[string]string
		decisionIDs      []string
	)
	recordDecision := func(rc *RequestContext) {
		decisionIDs = append(decisionIDs, rc.RevisionDecisionID)
	}
	steps := []Step{
		&mockStep{name: "encode", fn: func(_ context.Context, rc *RequestContext) error {
			recordDecision(rc)
			encodeForwarded = append(encodeForwarded, rc.ForwardedHeaders())
			if len(encodeForwarded) == 1 {
				rc.CaptureResponseHeaders(http.Header{http.CanonicalHeaderKey(encHdr): {"A"}})
				return nil
			}
			rc.CaptureResponseHeaders(http.Header{http.CanonicalHeaderKey(encHdr): {"B"}})
			return nil
		}},
		&mockStep{name: "prefill", fn: func(_ context.Context, rc *RequestContext) error {
			recordDecision(rc)
			prefillForwarded = append(prefillForwarded, rc.ForwardedHeaders())
			switch len(prefillForwarded) {
			case 1:
				return &StepRerunError{Step: "prefill", From: "encode", Cause: upstream}
			case 2:
				rc.CaptureResponseHeaders(http.Header{
					http.CanonicalHeaderKey(prefillHdr): {"P2"},
					http.CanonicalHeaderKey(encHdr):     {"stale-prefill-2"},
				})
				return nil
			default:
				return nil
			}
		}},
		&mockStep{name: "decode", fn: func(_ context.Context, rc *RequestContext) error {
			recordDecision(rc)
			decodeForwarded = append(decodeForwarded, rc.ForwardedHeaders())
			if len(decodeForwarded) == 1 {
				return &StepRerunError{Step: "decode", From: "prefill", Cause: upstream}
			}
			return nil
		}},
	}
	p, err := NewWithForwardResponseHeaders(steps, []string{encHdr, prefillHdr})
	require.NoError(t, err)
	p.SetMaxStepReruns(2)

	require.NoError(t, p.Execute(t.Context(), &RequestContext{}))

	require.Len(t, encodeForwarded, 2)
	require.Len(t, prefillForwarded, 3)
	require.Len(t, decodeForwarded, 2)
	require.Equal(t, "A", prefillForwarded[0][encHdr])
	require.Empty(t, encodeForwarded[1][encHdr])
	require.Equal(t, "B", prefillForwarded[1][encHdr])
	require.Equal(t, "B", prefillForwarded[2][encHdr])
	require.Empty(t, prefillForwarded[2][prefillHdr])
	require.Equal(t, "B", decodeForwarded[1][encHdr])
	require.Empty(t, decodeForwarded[1][prefillHdr])

	require.Len(t, decisionIDs, 7)
	require.NotEmpty(t, decisionIDs[0])
	for i, id := range decisionIDs {
		require.Equal(t, decisionIDs[0], id, "invocation %d", i)
	}
}

func TestExecute_StepRerunIsolatesRestoredSnapshotAcrossRepeatedRewinds(t *testing.T) {
	const (
		encHdr     = "x-enc-hdr"
		prefillHdr = "x-prefill-hdr"
	)
	upstream := &UpstreamError{Step: "decode", StatusCode: http.StatusBadGateway}
	var (
		prefillForwarded []map[string]string
		decodeForwarded  []map[string]string
		decisionIDs      []string
	)
	recordDecision := func(rc *RequestContext) {
		decisionIDs = append(decisionIDs, rc.RevisionDecisionID)
	}
	steps := []Step{
		&mockStep{name: "encode", fn: func(_ context.Context, rc *RequestContext) error {
			recordDecision(rc)
			rc.CaptureResponseHeaders(http.Header{http.CanonicalHeaderKey(encHdr): {"enc-1"}})
			return nil
		}},
		&mockStep{name: "prefill", fn: func(_ context.Context, rc *RequestContext) error {
			recordDecision(rc)
			prefillForwarded = append(prefillForwarded, rc.ForwardedHeaders())
			switch len(prefillForwarded) {
			case 1:
				rc.CaptureResponseHeaders(http.Header{
					http.CanonicalHeaderKey(encHdr):     {"mutated-1"},
					http.CanonicalHeaderKey(prefillHdr): {"p1"},
				})
			case 2:
				rc.CaptureResponseHeaders(http.Header{
					http.CanonicalHeaderKey(encHdr):     {"mutated-2"},
					http.CanonicalHeaderKey(prefillHdr): {"p2"},
				})
			}
			return nil
		}},
		&mockStep{name: "decode", fn: func(_ context.Context, rc *RequestContext) error {
			recordDecision(rc)
			decodeForwarded = append(decodeForwarded, rc.ForwardedHeaders())
			if len(decodeForwarded) <= 2 {
				return &StepRerunError{Step: "decode", From: "prefill", Cause: upstream}
			}
			return nil
		}},
	}
	p, err := NewWithForwardResponseHeaders(steps, []string{encHdr, prefillHdr})
	require.NoError(t, err)
	p.SetMaxStepReruns(2)

	require.NoError(t, p.Execute(t.Context(), &RequestContext{}))

	require.Len(t, prefillForwarded, 3)
	require.Len(t, decodeForwarded, 3)
	for i, fwd := range prefillForwarded {
		require.Equal(t, "enc-1", fwd[encHdr], "prefill attempt %d", i+1)
		require.Empty(t, fwd[prefillHdr], "prefill attempt %d", i+1)
	}
	require.Equal(t, "mutated-1", decodeForwarded[0][encHdr])
	require.Equal(t, "p1", decodeForwarded[0][prefillHdr])
	require.Equal(t, "mutated-2", decodeForwarded[1][encHdr])
	require.Equal(t, "p2", decodeForwarded[1][prefillHdr])
	require.Equal(t, "enc-1", decodeForwarded[2][encHdr])
	require.Empty(t, decodeForwarded[2][prefillHdr])

	require.Len(t, decisionIDs, 7)
	require.NotEmpty(t, decisionIDs[0])
	for i, id := range decisionIDs {
		require.Equal(t, decisionIDs[0], id, "invocation %d", i)
	}
}

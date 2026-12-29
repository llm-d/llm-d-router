/*
Copyright 2025 The llm-d Authors.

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

package metrics

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

func TestRequestMetricsBoundAPISurface(t *testing.T) {
	Reset()
	t.Cleanup(Reset)
	received := time.Now()
	record := func(surface reqcommon.APISurface) {
		RecordRequestCounter("model", "target", surface, "", 0)
		RecordRequestErrCounter(context.Background(), "model", "target", surface, "", "0", "502")
		require.True(t, RecordRequestLatencies(context.Background(), "model", "target", surface, "", "0", received, received.Add(time.Second)))
		RecordRequestSizes("model", "target", surface, "", "0", 100)
		RecordResponseSizes("model", "target", surface, "", "0", 200)
		RecordInputTokens("model", "target", surface, "", "0", 10)
		RecordOutputTokens("model", "target", surface, "", "0", 10)
		RecordPromptCachedTokens("model", "target", surface, "", "0", 5)
		require.True(t, RecordNormalizedTimePerOutputToken(context.Background(), "model", "target", surface, "", "0", received, received.Add(time.Second), 10))
		require.True(t, RecordRequestTTFT(context.Background(), "model", "target", surface, "", "0", true, received, received.Add(time.Millisecond)))
		require.True(t, RecordRequestTPOT(context.Background(), "model", "target", surface, "", "0", true, received, received.Add(time.Millisecond), received.Add(time.Second), 10))
		require.True(t, RecordInterTokenLatency(context.Background(), "model", "target", surface, "", "0", 0.01))
		IncRunningRequests("model", "target", surface, "", "0")
		DecRunningRequests("model", "target", surface, "", "0")
		RecordRequestOutcome("model", "target", surface, "", "0", "completed", "")
		RecordRequestProcessingLatency(surface, time.Millisecond)
		RecordResponseProcessingLatency(surface, time.Millisecond)
	}
	for _, apiType := range []reqcommon.APIType{
		reqcommon.APITypeChatCompletions, reqcommon.APITypeCompletions, reqcommon.APITypeResponses,
		reqcommon.APITypeMessages, reqcommon.APITypeVLLMGenerate, reqcommon.APITypeSGLangGenerate,
	} {
		record(apiType.Surface())
	}
	for i := 0; i < 1000; i++ {
		record(reqcommon.DetectAPISurface(fmt.Sprintf("/unrecognized/%d", i)))
		record(reqcommon.APISurface(1000 + i))
	}
	for _, collector := range []prometheus.Collector{
		llmdRequestCounter, llmdRequestErrCounter, llmdRequestOutcomeCounter, llmdRequestLatencies, llmdRequestSizes, llmdResponseSizes,
		llmdInputTokens, llmdOutputTokens, llmdPromptCachedTokens, llmdNormalizedTimePerOutputToken,
		llmdRequestTTFT, llmdRequestTPOT, llmdInterTokenLatency, llmdRunningRequests,
		llmdRequestProcessingLatency, llmdResponseProcessingLatency,
	} {
		require.Equal(t, 7, promtestutil.CollectAndCount(collector), "six supported surfaces plus unknown must bound the series count")
	}
	require.Equal(t, float64(2000), promtestutil.ToFloat64(llmdRequestCounter.WithLabelValues(
		boundModel("model"), boundModel("target"), "", "0", reqcommon.APISurfaceUnknown.String(),
	)))
	for _, surface := range []string{reqcommon.APITypeMessages.String(), reqcommon.APISurfaceUnknown.String()} {
		require.Zero(t, promtestutil.ToFloat64(llmdRunningRequests.WithLabelValues(
			boundModel("model"), boundModel("target"), "", "0", surface,
		)))
	}
}

func TestTrackRunningRequestReleasesOriginalSeries(t *testing.T) {
	Reset()
	t.Cleanup(Reset)
	originalLimiter := modelLabelLimiter
	modelLabelLimiter = metricsutil.NewBoundedLabel(0)
	t.Cleanup(func() { modelLabelLimiter = originalLimiter })

	const model = "served-model"
	gauge := TrackRunningRequest(model, model, reqcommon.APISurfaceUnknown, "", "0")
	require.NotNil(t, gauge)
	require.Equal(t, float64(1), promtestutil.ToFloat64(gauge))

	PreAdmitModelLabels(model)
	gauge.Dec()
	require.Zero(t, promtestutil.ToFloat64(gauge))
	require.Equal(t, 1, promtestutil.CollectAndCount(llmdRunningRequests))
}

// resetFairnessLabelLimit restores the shared fairness cap to its default after a test.
func resetFairnessLabelLimit(t *testing.T) {
	t.Helper()
	t.Cleanup(func() { metricsutil.SetFairnessIDLabelLimit(metricsutil.DefaultFairnessIDLabelLimit) })
}

// PreAdmitModelLabels feeds the package-level limiter used by the record
// functions, so a flood of junk names must not displace a configured model.
func TestPreAdmitModelLabelsSurvivesFlood(t *testing.T) {
	const testCap = 5
	old := modelLabelLimiter
	modelLabelLimiter = metricsutil.NewBoundedLabel(testCap)
	llmdRequestCounter.Reset()
	t.Cleanup(func() {
		modelLabelLimiter = old
		llmdRequestCounter.Reset()
	})

	PreAdmitModelLabels("llama-70b", "llama-70b-canary")
	for i := 0; i < 1000; i++ {
		RecordRequestCounter(fmt.Sprintf("junk-%d", i), "target", reqcommon.APISurfaceUnknown, "fairness", 0)
	}
	RecordRequestCounter("llama-70b", "llama-70b-canary", reqcommon.APISurfaceUnknown, "fairness", 0)

	series := promtestutil.CollectAndCount(llmdRequestCounter)
	require.LessOrEqualf(t, series, testCap+2, "cardinality must stay bounded, got %d series", series)
	require.Equal(t, "llama-70b", boundModel("llama-70b"),
		"configured model emits its real label after the flood")
	require.Equal(t, "llama-70b-canary", boundModel("llama-70b-canary"),
		"configured target emits its real label after the flood")
}

// RecordRequestCounter draws its model_name label from the request body, so a
// flood of distinct names must not grow the time series set without bound.
func TestRecordRequestCounterBoundsModelCardinality(t *testing.T) {
	const testCap = 5
	old := modelLabelLimiter
	modelLabelLimiter = metricsutil.NewBoundedLabel(testCap)
	llmdRequestCounter.Reset()
	t.Cleanup(func() {
		modelLabelLimiter = old
		llmdRequestCounter.Reset()
	})

	for i := 0; i < 1000; i++ {
		RecordRequestCounter(fmt.Sprintf("model-%d", i), "target", reqcommon.APISurfaceUnknown, "fairness", 0)
	}

	count := promtestutil.CollectAndCount(llmdRequestCounter)
	require.LessOrEqualf(t, count, testCap+1,
		"model_name cardinality must stay bounded by the cap, got %d series", count)
}

// The model_name and fairness_id labels come from request headers that Envoy
// forwards as raw bytes. Prometheus panics on a label value that is not valid
// UTF-8, and the gRPC server does not recover handler panics, so such a
// request must fold to the overflow label instead of exiting the process.
func TestRecordRequestCounterSurvivesNonUTF8AndOversizedLabels(t *testing.T) {
	Reset()
	resetFairnessLabelLimit(t)
	t.Cleanup(Reset)

	invalid := "model\xff"
	oversized := strings.Repeat("m", metricsutil.MaxLabelValueLength+1)

	require.NotPanics(t, func() {
		RecordRequestCounter(invalid, invalid, reqcommon.APISurfaceUnknown, invalid, 0)
		RecordRequestCounter(oversized, oversized, reqcommon.APISurfaceUnknown, oversized, 0)
		RecordRequestErrCounter(context.Background(), invalid, invalid, reqcommon.APISurfaceUnknown, invalid, "0", "400")
	})

	require.Equal(t, 1, promtestutil.CollectAndCount(llmdRequestCounter),
		"both requests must land on the single overflow series")
	require.Equal(t, float64(2), promtestutil.ToFloat64(llmdRequestCounter.WithLabelValues(
		metricsutil.OverflowValue, metricsutil.OverflowValue, metricsutil.OverflowValue, "0", reqcommon.APISurfaceUnknown.String())))
}

// The fairness_id label is populated from a client request header, so the shared limiter must
// collapse an unbounded flood of distinct IDs into the overflow bucket instead of minting a series
// per ID.
func TestFairnessLabelFloodCollapsesToOverflow(t *testing.T) {
	const testCap = 5
	resetFairnessLabelLimit(t)
	metricsutil.SetFairnessIDLabelLimit(testCap)
	llmdFlowControlRequestEnqueueDuration.Reset()
	t.Cleanup(func() {
		llmdFlowControlRequestEnqueueDuration.Reset()
	})

	for i := 0; i < 1000; i++ {
		RecordFlowControlRequestEnqueueDuration(fmt.Sprintf("tenant-%d", i), "0", "Dispatched", time.Millisecond)
	}

	// testCap admitted IDs + 1 overflow series.
	require.Equal(t, testCap+1, promtestutil.CollectAndCount(llmdFlowControlRequestEnqueueDuration),
		"1000 distinct fairness IDs must collapse to cap+overflow series, not one series each")
}

// DeleteFlowControlFlowSeries backs the flow registry's GC hook: once a flow is collected, its
// series must not linger for the lifetime of the process.
func TestDeleteFlowControlFlowSeries(t *testing.T) {
	resetFairnessLabelLimit(t)
	metricsutil.SetFairnessIDLabelLimit(10)
	llmdFlowControlRequestEnqueueDuration.Reset()
	t.Cleanup(func() {
		llmdFlowControlRequestEnqueueDuration.Reset()
	})

	RecordFlowControlRequestEnqueueDuration("tenant-a", "0", "Dispatched", time.Millisecond)
	RecordFlowControlRequestEnqueueDuration("tenant-a", "0", "Rejected", time.Millisecond)
	RecordFlowControlRequestEnqueueDuration("tenant-b", "0", "Dispatched", time.Millisecond)
	require.Equal(t, 3, promtestutil.CollectAndCount(llmdFlowControlRequestEnqueueDuration),
		"setup: expected one series per (fairness_id, outcome) pair")

	DeleteFlowControlFlowSeries("tenant-a", "0")

	require.Equal(t, 1, promtestutil.CollectAndCount(llmdFlowControlRequestEnqueueDuration),
		"all of tenant-a's series (every outcome) must be pruned; tenant-b's must survive")
}

// The bound is applied mechanically in every record function that takes a fairness ID; this guards
// the request-metric family (distinct label ordering from the flow control family) against the
// pattern regressing there.
func TestFairnessLabelBoundOnRequestMetrics(t *testing.T) {
	const testCap = 3
	resetFairnessLabelLimit(t)
	metricsutil.SetFairnessIDLabelLimit(testCap)
	oldModels := modelLabelLimiter
	modelLabelLimiter = metricsutil.NewBoundedLabel(10)
	llmdRequestCounter.Reset()
	t.Cleanup(func() {
		modelLabelLimiter = oldModels
		llmdRequestCounter.Reset()
	})

	for i := 0; i < 100; i++ {
		RecordRequestCounter("model-a", "model-a", reqcommon.APISurfaceUnknown, fmt.Sprintf("tenant-%d", i), 0)
	}

	require.Equal(t, testCap+1, promtestutil.CollectAndCount(llmdRequestCounter),
		"100 distinct fairness IDs must collapse to cap+overflow series on the request family")
}

// RecordFlowControlRequestQueueDuration takes request-body model names; they must flow through the
// model limiter like every sibling record function.
func TestQueueDurationBoundsModelLabels(t *testing.T) {
	const testCap = 3
	oldModels := modelLabelLimiter
	modelLabelLimiter = metricsutil.NewBoundedLabel(testCap)
	resetFairnessLabelLimit(t)
	metricsutil.SetFairnessIDLabelLimit(10)
	llmdFlowControlRequestQueueDuration.Reset()
	t.Cleanup(func() {
		modelLabelLimiter = oldModels
		llmdFlowControlRequestQueueDuration.Reset()
	})

	for i := 0; i < 100; i++ {
		m := fmt.Sprintf("model-%d", i)
		RecordFlowControlRequestQueueDuration(context.Background(), "tenant", "0", "Dispatched", "pool", m, m, time.Millisecond)
	}

	require.Equal(t, testCap+1, promtestutil.CollectAndCount(llmdFlowControlRequestQueueDuration),
		"100 distinct model names must collapse to cap+overflow series, not one series each")
}

// RecordSchedulerAttempt's target_model_name falls back to the request-body model when no
// rewrite rule matches, so it must go through the model limiter like the other record functions.
func TestSchedulerAttemptBoundsTargetModelLabel(t *testing.T) {
	const testCap = 3
	oldModels := modelLabelLimiter
	modelLabelLimiter = metricsutil.NewBoundedLabel(testCap)
	llmdSchedulerAttemptsTotal.Reset()
	t.Cleanup(func() {
		modelLabelLimiter = oldModels
		llmdSchedulerAttemptsTotal.Reset()
	})

	for i := 0; i < 100; i++ {
		RecordSchedulerAttempt(nil, fmt.Sprintf("model-%d", i), nil)
	}

	require.Equal(t, testCap+1, promtestutil.CollectAndCount(llmdSchedulerAttemptsTotal),
		"100 distinct target models must collapse to cap+overflow series, not one series each")
}

// A client can choose the overflow value itself as its fairness ID; GC of that flow must not
// delete the shared overflow series that aggregates every capped-out tenant.
func TestDeleteFlowControlFlowSeriesPreservesOverflowSeries(t *testing.T) {
	resetFairnessLabelLimit(t)
	metricsutil.SetFairnessIDLabelLimit(1)
	llmdFlowControlRequestEnqueueDuration.Reset()
	t.Cleanup(func() {
		llmdFlowControlRequestEnqueueDuration.Reset()
	})

	// tenant-a fills the single cap slot; tenant-b folds to the overflow series.
	RecordFlowControlRequestEnqueueDuration("tenant-a", "0", "Dispatched", time.Millisecond)
	RecordFlowControlRequestEnqueueDuration("tenant-b", "0", "Dispatched", time.Millisecond)
	require.Equal(t, 2, promtestutil.CollectAndCount(llmdFlowControlRequestEnqueueDuration),
		"setup: expected the admitted series plus the overflow series")

	DeleteFlowControlFlowSeries(metricsutil.OverflowValue, "0")

	require.Equal(t, 2, promtestutil.CollectAndCount(llmdFlowControlRequestEnqueueDuration),
		"deleting the overflow value must be a no-op; the shared overflow series must survive")
}

// The fallback fairness ID is pinned, so it keeps its own series once the cap is full, and GC of
// its flow must still prune them.
func TestDeleteFlowControlFlowSeriesPrunesPinnedID(t *testing.T) {
	resetFairnessLabelLimit(t)
	metricsutil.SetFairnessIDLabelLimit(1)
	llmdFlowControlRequestEnqueueDuration.Reset()
	t.Cleanup(func() {
		llmdFlowControlRequestEnqueueDuration.Reset()
	})

	RecordFlowControlRequestEnqueueDuration("tenant-a", "0", "Dispatched", time.Millisecond)
	RecordFlowControlRequestEnqueueDuration(reqcommon.DefaultFairnessID, "0", "Dispatched", time.Millisecond)
	require.Equal(t, 2, promtestutil.CollectAndCount(llmdFlowControlRequestEnqueueDuration),
		"setup: tenant-a holds the cap slot and the pinned fallback ID has its own series")

	DeleteFlowControlFlowSeries(reqcommon.DefaultFairnessID, "0")

	require.Equal(t, 1, promtestutil.CollectAndCount(llmdFlowControlRequestEnqueueDuration),
		"the pinned fallback ID's series must be pruned; tenant-a's must survive")
}

// An ID the cap folded has no series of its own, so pruning its flow must not scan the vectors:
// it returns while a scrape holds a vector's read lock.
func TestDeleteFlowControlFlowSeriesSkipsFoldedID(t *testing.T) {
	resetFairnessLabelLimit(t)
	metricsutil.SetFairnessIDLabelLimit(1)
	llmdFlowControlRequestEnqueueDuration.Reset()
	t.Cleanup(func() {
		llmdFlowControlRequestEnqueueDuration.Reset()
	})

	RecordFlowControlRequestEnqueueDuration("tenant-a", "0", "Dispatched", time.Millisecond)
	RecordFlowControlRequestEnqueueDuration("tenant-b", "0", "Dispatched", time.Millisecond)
	require.Equal(t, 2, promtestutil.CollectAndCount(llmdFlowControlRequestEnqueueDuration),
		"setup: tenant-a holds the cap slot and tenant-b folds to the overflow series")

	// A vector keeps its read lock while it sends its series, so a scrape that has sent one of the
	// two and is not read further holds the lock.
	scrape := make(chan prometheus.Metric)
	go func() {
		defer close(scrape)
		llmdFlowControlRequestEnqueueDuration.Collect(scrape)
	}()
	t.Cleanup(func() {
		for range scrape {
		}
	})
	<-scrape

	pruned := make(chan struct{})
	go func() {
		defer close(pruned)
		DeleteFlowControlFlowSeries("tenant-b", "0")
	}()
	select {
	case <-pruned:
	case <-time.After(5 * time.Second):
		require.FailNow(t, "pruning a folded fairness ID waited for the metric vector's lock")
	}
}

// The configured cap propagates through the record functions to the emitted series.
func TestFairnessIDLabelLimitAppliesToRecordedMetrics(t *testing.T) {
	resetFairnessLabelLimit(t)
	t.Cleanup(func() {
		llmdFlowControlRequestEnqueueDuration.Reset()
	})

	tests := []struct {
		name       string
		limit      int
		wantSeries int
	}{
		// cap distinct IDs to the limit plus one overflow series.
		{name: "low cap", limit: 3, wantSeries: 4},
		// a zero cap folds every ID onto the single overflow series.
		{name: "zero disables per-id recording", limit: 0, wantSeries: 1},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			metricsutil.SetFairnessIDLabelLimit(test.limit)
			llmdFlowControlRequestEnqueueDuration.Reset()

			for i := 0; i < 100; i++ {
				RecordFlowControlRequestEnqueueDuration(fmt.Sprintf("tenant-%d", i), "0", "Dispatched", time.Millisecond)
			}

			require.Equal(t, test.wantSeries, promtestutil.CollectAndCount(llmdFlowControlRequestEnqueueDuration))
		})
	}
}

// A scrape of the registered collector reports every series from the start, follows lookups, and
// reads the limiter that the latest SetFairnessIDLabelLimit call installed.
func TestLabelLimitCollector(t *testing.T) {
	resetFairnessLabelLimit(t)
	metricsutil.SetFairnessIDLabelLimit(1)
	oldModels := modelLabelLimiter
	modelLabelLimiter = metricsutil.NewBoundedLabel(2)
	t.Cleanup(func() { modelLabelLimiter = oldModels })

	requireLabelLimits(t, metricsutil.LabelStats{Limit: 2}, metricsutil.LabelStats{Limit: 1})

	for _, model := range []string{"a", "a", "b", "c", "bad-\xff"} {
		BoundModelName(model)
	}
	for _, id := range []string{"team-a", "team-b", "team-c", reqcommon.DefaultFairnessID} {
		metricsutil.BoundFairnessID(id)
	}
	models := metricsutil.LabelStats{Values: 2, Limit: 2, LimitOverflows: 1, InvalidOverflows: 1}
	requireLabelLimits(t, models, metricsutil.LabelStats{Values: 1, Limit: 1, LimitOverflows: 2})

	metricsutil.SetFairnessIDLabelLimit(3)
	metricsutil.BoundFairnessID("bad-\xff")
	requireLabelLimits(t, models, metricsutil.LabelStats{Limit: 3, InvalidOverflows: 1})
}

func requireLabelLimits(t *testing.T, models, fairnessIDs metricsutil.LabelStats) {
	t.Helper()
	want := fmt.Sprintf(`
# HELP llm_d_epp_metric_label_limit [ALPHA] Maximum number of distinct values the metric label limit admits.
# TYPE llm_d_epp_metric_label_limit gauge
llm_d_epp_metric_label_limit{limiter="fairness_id"} %d
llm_d_epp_metric_label_limit{limiter="model_name"} %d
# HELP llm_d_epp_metric_label_overflow_total [ALPHA] Total number of metric label lookups folded into the overflow label value, by reason.
# TYPE llm_d_epp_metric_label_overflow_total counter
llm_d_epp_metric_label_overflow_total{limiter="fairness_id",reason="invalid"} %d
llm_d_epp_metric_label_overflow_total{limiter="fairness_id",reason="limit"} %d
llm_d_epp_metric_label_overflow_total{limiter="model_name",reason="invalid"} %d
llm_d_epp_metric_label_overflow_total{limiter="model_name",reason="limit"} %d
# HELP llm_d_epp_metric_label_values [ALPHA] Number of distinct values holding a slot under the metric label limit.
# TYPE llm_d_epp_metric_label_values gauge
llm_d_epp_metric_label_values{limiter="fairness_id"} %d
llm_d_epp_metric_label_values{limiter="model_name"} %d
`,
		fairnessIDs.Limit, models.Limit,
		fairnessIDs.InvalidOverflows, fairnessIDs.LimitOverflows, models.InvalidOverflows, models.LimitOverflows,
		fairnessIDs.Values, models.Values)
	require.NoError(t, promtestutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(want),
		"llm_d_epp_metric_label_values", "llm_d_epp_metric_label_limit", "llm_d_epp_metric_label_overflow_total"))
}

// Each resolution is counted under its bounded ID, and folded IDs also count as overflow
// for their source.
func TestRecordFairnessIDResolution(t *testing.T) {
	resetFairnessLabelLimit(t)
	metricsutil.SetFairnessIDLabelLimit(1)
	llmdFairnessIDResolvedCounter.Reset()
	llmdFairnessIDOverflowCounter.Reset()
	t.Cleanup(func() {
		llmdFairnessIDResolvedCounter.Reset()
		llmdFairnessIDOverflowCounter.Reset()
	})

	InitFairnessIDResolutionMetrics("pool-a")
	RecordFairnessIDResolution("pool-a", "team-a", "header")
	RecordFairnessIDResolution("pool-a", "team-b", "header")
	RecordFairnessIDResolution("pool-a", "session-1", "agent_identity")
	RecordFairnessIDResolution("pool-a", "default-flow", "default")

	resolved := func(id, source string) float64 {
		return promtestutil.ToFloat64(llmdFairnessIDResolvedCounter.WithLabelValues(id, source, "pool-a"))
	}
	overflow := func(source string) float64 {
		return promtestutil.ToFloat64(llmdFairnessIDOverflowCounter.WithLabelValues(source, "pool-a"))
	}
	require.Equal(t, 1.0, resolved("team-a", "header"))
	require.Equal(t, 1.0, resolved(metricsutil.OverflowValue, "header"))
	require.Equal(t, 1.0, resolved(metricsutil.OverflowValue, "agent_identity"))
	require.Equal(t, 1.0, resolved("default-flow", "default"))
	require.Equal(t, 1.0, overflow("header"))
	require.Equal(t, 1.0, overflow("agent_identity"))
	require.Equal(t, 0.0, overflow("default"))
}

// The overflow series exist at 0 before any request, so increase() sees the first overflow.
func TestInitFairnessIDResolutionMetricsCreatesOverflowSeries(t *testing.T) {
	llmdFairnessIDOverflowCounter.Reset()
	t.Cleanup(llmdFairnessIDOverflowCounter.Reset)

	InitFairnessIDResolutionMetrics("pool-a")

	require.Equal(t, 5, promtestutil.CollectAndCount(llmdFairnessIDOverflowCounter))
	require.Equal(t, 0.0, promtestutil.ToFloat64(llmdFairnessIDOverflowCounter.WithLabelValues("header", "pool-a")))
	require.Equal(t, 0.0, promtestutil.ToFloat64(llmdFairnessIDOverflowCounter.WithLabelValues(tracing.AttributionSourceDerivedRoot, "pool-a")))
	require.Equal(t, 0.0, promtestutil.ToFloat64(llmdFairnessIDOverflowCounter.WithLabelValues(tracing.AttributionSourceTenantKey, "pool-a")))
}

func TestInterTokenLatencyObserverBoundsLabels(t *testing.T) {
	t.Run("model_cardinality_cap", func(t *testing.T) {
		const testCap = 3
		oldModels := modelLabelLimiter
		modelLabelLimiter = metricsutil.NewBoundedLabel(testCap)
		resetFairnessLabelLimit(t)
		metricsutil.SetFairnessIDLabelLimit(10)
		llmdInterTokenLatency.Reset()
		t.Cleanup(func() {
			modelLabelLimiter = oldModels
			llmdInterTokenLatency.Reset()
		})

		for i := range 100 {
			m := fmt.Sprintf("model-%d", i)
			obs := InterTokenLatencyObserver(m, m, reqcommon.APITypeChatCompletions.Surface(), "tenant-a", "0")
			require.True(t, ObserveInterTokenLatency(t.Context(), obs, 0.01))
		}

		require.Equal(t, testCap+1, promtestutil.CollectAndCount(llmdInterTokenLatency))
	})

	t.Run("fairness_cardinality_cap", func(t *testing.T) {
		const testCap = 3
		resetFairnessLabelLimit(t)
		metricsutil.SetFairnessIDLabelLimit(testCap)
		oldModels := modelLabelLimiter
		modelLabelLimiter = metricsutil.NewBoundedLabel(10)
		llmdInterTokenLatency.Reset()
		t.Cleanup(func() {
			modelLabelLimiter = oldModels
			llmdInterTokenLatency.Reset()
		})

		for i := range 100 {
			obs := InterTokenLatencyObserver("model-a", "model-a", reqcommon.APITypeChatCompletions.Surface(), fmt.Sprintf("tenant-%d", i), "0")
			require.True(t, ObserveInterTokenLatency(t.Context(), obs, 0.01))
		}

		require.Equal(t, testCap+1, promtestutil.CollectAndCount(llmdInterTokenLatency))
	})

	t.Run("non_utf8_and_oversized_labels", func(t *testing.T) {
		Reset()
		resetFairnessLabelLimit(t)
		t.Cleanup(Reset)

		invalid := "model\xff"
		oversized := strings.Repeat("m", metricsutil.MaxLabelValueLength+1)

		require.NotPanics(t, func() {
			obs1 := InterTokenLatencyObserver(invalid, invalid, reqcommon.APISurfaceUnknown, invalid, "0")
			require.True(t, ObserveInterTokenLatency(t.Context(), obs1, 0.01))
			obs2 := InterTokenLatencyObserver(oversized, oversized, reqcommon.APISurfaceUnknown, oversized, "0")
			require.True(t, ObserveInterTokenLatency(t.Context(), obs2, 0.02))
		})

		require.Equal(t, 1, promtestutil.CollectAndCount(llmdInterTokenLatency))
		h, err := getHistogramVecLabelValues(t, llmdInterTokenLatency,
			metricsutil.OverflowValue, metricsutil.OverflowValue, metricsutil.OverflowValue, "0", reqcommon.APISurfaceUnknown.String())
		require.NoError(t, err)
		require.Equal(t, uint64(2), h.GetSampleCount())
	})
}

func TestRequestMetricCombinations(t *testing.T) {
	Reset()
	t.Cleanup(Reset)
	resetFairnessLabelLimit(t)
	metricsutil.SetFairnessIDLabelLimit(100)
	metricsutil.PinFairnessID("weighted-flow")
	oldModels := modelLabelLimiter
	modelLabelLimiter = metricsutil.NewBoundedLabel(100)
	t.Cleanup(func() { modelLabelLimiter = oldModels })
	PreAdmitModelLabels("configured", "rewrite")

	const priority, pool, outcome = "100", "pool", "Dispatched"
	surface := reqcommon.APITypeChatCompletions.Surface()
	registry := prometheus.NewPedanticRegistry()
	registry.MustRegister(llmdRequestCounter, llmdRequestErrCounter, llmdRequestOutcomeCounter, llmdRequestLatencies,
		llmdRequestSizes, llmdResponseSizes, llmdInputTokens, llmdOutputTokens, llmdPromptCachedTokens,
		llmdNormalizedTimePerOutputToken, llmdRequestTTFT, llmdRequestTPOT, llmdInterTokenLatency, llmdRunningRequests,
		llmdFlowControlRequestQueueDuration, llmdFlowControlRequestEnqueueDuration, llmdFlowControlQueueSize, llmdFlowControlQueueBytes)

	ctx := t.Context()
	start := time.Now()
	first, end := start.Add(time.Millisecond), start.Add(time.Second)
	record := func(model, target, id string) {
		RecordRequestCounter(model, target, surface, id, 100)
		RecordRequestErrCounter(ctx, model, target, surface, id, priority, "502")
		RecordRequestOutcome(model, target, surface, id, priority, "failed", "upstream")
		RecordRequestLatencies(ctx, model, target, surface, id, priority, start, end)
		RecordRequestSizes(model, target, surface, id, priority, 100)
		RecordResponseSizes(model, target, surface, id, priority, 200)
		RecordInputTokens(model, target, surface, id, priority, 10)
		RecordOutputTokens(model, target, surface, id, priority, 10)
		RecordPromptCachedTokens(model, target, surface, id, priority, 5)
		RecordNormalizedTimePerOutputToken(ctx, model, target, surface, id, priority, start, end, 10)
		RecordRequestTTFT(ctx, model, target, surface, id, priority, true, start, first)
		RecordRequestTPOT(ctx, model, target, surface, id, priority, true, start, first, end, 10)
		RecordInterTokenLatency(ctx, model, target, surface, id, priority, 0.01)
		TrackRunningRequest(model, target, surface, id, priority).Dec()
		RecordFlowControlRequestQueueDuration(ctx, id, priority, outcome, pool, model, target, time.Second)
		RecordFlowControlRequestEnqueueDuration(id, priority, outcome, time.Millisecond)
		TrackFlowControlQueue(id, priority, pool, model, target, 64).Stop()
	}

	// Leave one slot for both the queue and the request. Enqueue duration
	// uses only the fairness ID limit, even when the combination limit fills.
	RecordRequestCounter("configured", "rewrite", surface, reqcommon.DefaultFairnessID, 100)
	for i := range maxRequestCombinations - 1 {
		RecordRequestCounter(fmt.Sprintf("m%d", i/32), "target", surface, fmt.Sprintf("f%d", i%32), 100)
	}
	llmdRequestCounter.Reset()
	RecordFlowControlRequestEnqueueDuration("tenant", priority, outcome, time.Millisecond)
	RecordFlowControlRequestQueueDuration(ctx, "tenant", priority, outcome, pool, "first", "target", time.Second)
	RecordRequestCounter("first", "target", surface, "tenant", 100)
	for _, model := range []string{"a", "b", "c"} {
		for _, target := range []string{"x", "y", "z"} {
			for _, id := range []string{"1", "2", "3"} {
				record(model, target, id)
			}
		}
	}
	record("first", "target", "tenant")
	record("configured", "rewrite", reqcommon.DefaultFairnessID)
	record("configured", "y", "weighted-flow")
	record("b", "rewrite", "weighted-flow")

	families, err := registry.Gather()
	require.NoError(t, err)
	require.Len(t, families, 18)
	const other = metricsutil.OverflowValue
	for _, family := range families {
		name := family.GetName()
		got := make([][3]string, 0, len(family.GetMetric()))
		for _, metric := range family.GetMetric() {
			labels := make(map[string]string)
			for _, label := range metric.GetLabel() {
				labels[label.GetName()] = label.GetValue()
			}
			got = append(got, [3]string{labels["model_name"], labels["target_model_name"], labels["fairness_id"]})
			require.Equal(t, priority, labels["priority"], name)
			if metric.Gauge != nil {
				require.Zero(t, metric.GetGauge().GetValue(), name)
			}
			if labels["fairness_id"] == other {
				if metric.Counter != nil {
					require.Equal(t, 27.0, metric.GetCounter().GetValue(), name)
				}
				if metric.Histogram != nil {
					require.Equal(t, uint64(27), metric.GetHistogram().GetSampleCount(), name)
				}
			}
			if strings.Contains(name, "flow_control") {
				if labels["model_name"] != "" {
					require.Equal(t, pool, labels["inference_pool"], name)
				}
				if metric.Histogram != nil {
					require.Equal(t, outcome, labels["outcome"], name)
				}
			} else {
				require.Equal(t, surface.String(), labels["api_surface"], name)
			}
			switch name {
			case "llm_d_epp_request_error_total":
				require.Equal(t, "502", labels["error_code"])
			case "llm_d_epp_request_outcome_total":
				require.Equal(t, "failed", labels["outcome"])
				require.Equal(t, "upstream", labels["reason"])
			case "llm_d_epp_request_ttft_seconds":
				require.Equal(t, "true", labels["streaming"])
			}
		}
		want := [][3]string{
			{"first", "target", "tenant"}, {other, other, other}, {"configured", "rewrite", reqcommon.DefaultFairnessID},
			{"configured", other, "weighted-flow"}, {other, "rewrite", "weighted-flow"},
		}
		if name == "llm_d_epp_flow_control_request_enqueue_duration_seconds" {
			want = [][3]string{
				{"", "", "tenant"}, {"", "", "1"}, {"", "", "2"}, {"", "", "3"},
				{"", "", reqcommon.DefaultFairnessID}, {"", "", "weighted-flow"},
			}
		}
		require.ElementsMatch(t, want, got, name)
	}
}

func TestTrackFlowControlQueuePreservesActiveGauges(t *testing.T) {
	Reset()
	t.Cleanup(Reset)
	resetFairnessLabelLimit(t)
	metricsutil.SetFairnessIDLabelLimit(10)
	oldModels := modelLabelLimiter
	modelLabelLimiter = metricsutil.NewBoundedLabel(0)
	t.Cleanup(func() { modelLabelLimiter = oldModels })

	const id, priority, pool = "queue-tenant", "0", "pool"
	hold := TrackFlowControlQueue(id, priority, pool, "model", "target", 16)
	PreAdmitModelLabels("model", "target")
	TrackFlowControlQueue(id, priority, pool, "model", "target", 32).Stop()
	DeleteFlowControlFlowSeries(id, priority)

	labels := []string{id, priority, pool, metricsutil.OverflowValue, metricsutil.OverflowValue}
	size := llmdFlowControlQueueSize.WithLabelValues(labels...)
	queuedBytes := llmdFlowControlQueueBytes.WithLabelValues(labels...)
	require.Equal(t, 1.0, promtestutil.ToFloat64(size))
	require.Equal(t, 16.0, promtestutil.ToFloat64(queuedBytes))
	hold.Stop()
	require.Zero(t, promtestutil.ToFloat64(size))
	require.Zero(t, promtestutil.ToFloat64(queuedBytes))

	DeleteFlowControlFlowSeries(id, priority)
	require.Zero(t, promtestutil.CollectAndCount(llmdFlowControlQueueSize))
	require.Zero(t, promtestutil.CollectAndCount(llmdFlowControlQueueBytes))
}

func TestConcurrentQueueTrackingAndPruning(t *testing.T) {
	Reset()
	t.Cleanup(Reset)
	const id, priority, pool = "queue-tenant", "0", "pool"
	hold := TrackFlowControlQueue(id, priority, pool, "model", "target", 16)
	var wg sync.WaitGroup
	for i := range 32 {
		wg.Go(func() {
			queue := TrackFlowControlQueue(id, priority, pool, fmt.Sprintf("m%d", i), "target", 32)
			defer queue.Stop()
			DeleteFlowControlFlowSeries(id, priority)
		})
	}
	wg.Wait()
	size := llmdFlowControlQueueSize.WithLabelValues(id, priority, pool, "model", "target")
	require.Equal(t, 1.0, promtestutil.ToFloat64(size))
	hold.Stop()
	DeleteFlowControlFlowSeries(id, priority)
	require.Zero(t, promtestutil.CollectAndCount(llmdFlowControlQueueSize))
	require.Zero(t, promtestutil.CollectAndCount(llmdFlowControlQueueBytes))
}

func TestTrackFlowControlQueueAllocations(t *testing.T) {
	Reset()
	t.Cleanup(Reset)
	allocs := testing.AllocsPerRun(100, func() {
		queue := TrackFlowControlQueue("queue-tenant", "0", "pool", "model", "target", 32)
		defer queue.Stop()
	})
	require.Zero(t, allocs, "tracking an existing queue should reuse its gauges")
}

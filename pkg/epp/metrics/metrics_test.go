/*
Copyright 2025 The Kubernetes Authors.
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

package metrics

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"
	"k8s.io/component-base/metrics/testutil"
	"sigs.k8s.io/controller-runtime/pkg/metrics"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

func TestMain(m *testing.M) {
	// Register all metrics once for the entire test suite.
	Register()
	os.Exit(m.Run())
}

const testdataDir = "testdata"

// openGoldenFile opens a fixture under testdataDir, discarding any directory
// component of name so the resolved path cannot escape testdataDir.
func openGoldenFile(name string) (*os.File, error) {
	return os.Open(filepath.Join(testdataDir, filepath.Base(name)))
}

func TestCoreLegacyMetricFamiliesAreNotRegistered(t *testing.T) {
	families, err := metrics.Registry.Gather()
	require.NoError(t, err)

	legacy := map[string]struct{}{
		"inference_objective_request_total":                                 {},
		"inference_objective_request_error_total":                           {},
		"inference_objective_request_duration_seconds":                      {},
		"inference_objective_request_sizes":                                 {},
		"inference_objective_response_sizes":                                {},
		"inference_objective_input_tokens":                                  {},
		"inference_objective_output_tokens":                                 {},
		"inference_objective_prompt_cached_tokens":                          {},
		"inference_objective_running_requests":                              {},
		"inference_pool_average_kv_cache_utilization":                       {},
		"inference_pool_average_queue_size":                                 {},
		"inference_pool_average_running_requests":                           {},
		"inference_pool_ready_pods":                                         {},
		"inference_extension_scheduler_e2e_duration_seconds":                {},
		"inference_extension_plugin_duration_seconds":                       {},
		"inference_extension_info":                                          {},
		"inference_extension_model_rewrite_decisions_total":                 {},
		"inference_extension_flow_control_request_queue_duration_seconds":   {},
		"inference_extension_flow_control_dispatch_cycle_duration_seconds":  {},
		"inference_extension_flow_control_request_enqueue_duration_seconds": {},
		"inference_extension_flow_control_pool_saturation":                  {},
		"llm_d_inference_scheduler_datalayer_poll_errors_total":             {},
		"llm_d_inference_scheduler_datalayer_extract_errors_total":          {},
	}
	for _, family := range families {
		_, found := legacy[family.GetName()]
		require.Falsef(t, found, "legacy metric family %q must not be registered", family.GetName())
	}
}

func TestRequestBodyBudgetMetrics(t *testing.T) {
	var current int64 = 4096
	SetRequestBodyBufferedBytesProvider(func() int64 { return current })
	t.Cleanup(func() { SetRequestBodyBufferedBytesProvider(nil) })

	require.Equal(t, float64(4096), promtestutil.ToFloat64(llmdRequestBodyBufferedBytes))
	current = 0
	require.Equal(t, float64(0), promtestutil.ToFloat64(llmdRequestBodyBufferedBytes))
	SetRequestBodyBufferedBytesProvider(nil)
	require.Equal(t, float64(0), promtestutil.ToFloat64(llmdRequestBodyBufferedBytes))

	before := promtestutil.ToFloat64(llmdRequestBodyBudgetRejections)
	RecordRequestBodyBudgetRejection()
	require.Equal(t, before+1, promtestutil.ToFloat64(llmdRequestBodyBudgetRejections))
}

func TestRecordRequestCounterandSizes(t *testing.T) {
	Reset()
	type requests struct {
		modelName       string
		targetModelName string
		fairnessID      string
		reqSize         int
	}
	scenarios := []struct {
		name string
		reqs []requests
	}{{
		name: "multiple requests",
		reqs: []requests{
			{
				modelName:       "m10",
				targetModelName: "t10",
				fairnessID:      "tenant-a",
				reqSize:         1200,
			},
			{
				modelName:       "m10",
				targetModelName: "t10",
				fairnessID:      "tenant-a",
				reqSize:         500,
			},
			{
				modelName:       "m10",
				targetModelName: "t11",
				fairnessID:      "tenant-b",
				reqSize:         2480,
			},
			{
				modelName:       "m20",
				targetModelName: "t20",
				fairnessID:      "tenant-c",
				reqSize:         80,
			},
		},
	}}
	for _, scenario := range scenarios {
		t.Run(scenario.name, func(t *testing.T) {
			for _, req := range scenario.reqs {
				RecordRequestCounter(req.modelName, req.targetModelName, reqcommon.APISurfaceUnknown, req.fairnessID, 0)
				RecordRequestSizes(req.modelName, req.targetModelName, reqcommon.APISurfaceUnknown, req.fairnessID, "0", req.reqSize)
			}

			// Verify llm_d_epp metrics.
			wantRequestTotalNew, err := os.Open("testdata/llm_d_request_total_metric")
			if err != nil {
				t.Fatal(err)
			}
			defer wantRequestTotalNew.Close()
			if err := promtestutil.GatherAndCompare(metrics.Registry, wantRequestTotalNew, "llm_d_epp_request_total"); err != nil {
				t.Error(err)
			}

			wantRequestSizesNew, err := os.Open("testdata/llm_d_request_size_bytes_metric")
			if err != nil {
				t.Fatal(err)
			}
			defer wantRequestSizesNew.Close()
			if err := promtestutil.GatherAndCompare(metrics.Registry, wantRequestSizesNew, "llm_d_epp_request_size_bytes"); err != nil {
				t.Error(err)
			}
		})
	}
}

func TestRecordRequestErrorCounter(t *testing.T) {
	Reset()
	type requests struct {
		modelName       string
		targetModelName string
		error           string
	}
	scenarios := []struct {
		name    string
		reqs    []requests
		invalid bool
	}{
		{
			name: "multiple requests",
			reqs: []requests{
				{
					modelName:       "m10",
					targetModelName: "t10",
					error:           errcommon.Internal,
				},
				{
					modelName:       "m10",
					targetModelName: "t10",
					error:           errcommon.Internal,
				},
				{
					modelName:       "m10",
					targetModelName: "t11",
					error:           errcommon.ModelServerError,
				},
				{
					modelName:       "m20",
					targetModelName: "t20",
					error:           errcommon.ResourceExhausted,
				},
			},
		},
	}
	for _, scenario := range scenarios {
		t.Run(scenario.name, func(t *testing.T) {
			for _, req := range scenario.reqs {
				RecordRequestErrCounter(context.Background(), req.modelName, req.targetModelName, reqcommon.APISurfaceUnknown, "", "0", req.error)
			}

			// Verify llm_d_epp metric.
			wantRequestErrorCounterNew, err := os.Open("testdata/llm_d_request_error_total_metric")
			if err != nil {
				t.Fatal(err)
			}
			defer wantRequestErrorCounterNew.Close()
			if err := promtestutil.GatherAndCompare(metrics.Registry, wantRequestErrorCounterNew, "llm_d_epp_request_error_total"); err != nil {
				t.Error(err)
			}
		})
	}
}

func TestRecordRequestLatencies(t *testing.T) {
	Reset()
	ctx := logutil.NewTestLoggerIntoContext(context.Background())
	timeBaseline := time.Now()
	type requests struct {
		modelName       string
		targetModelName string
		receivedTime    time.Time
		completeTime    time.Time
	}
	scenarios := []struct {
		name    string
		reqs    []requests
		invalid bool
	}{
		{
			name: "multiple requests",
			reqs: []requests{
				{
					modelName:       "m10",
					targetModelName: "t10",
					receivedTime:    timeBaseline,
					completeTime:    timeBaseline.Add(time.Millisecond * 10),
				},
				{
					modelName:       "m10",
					targetModelName: "t10",
					receivedTime:    timeBaseline,
					completeTime:    timeBaseline.Add(time.Millisecond * 1600),
				},
				{
					modelName:       "m10",
					targetModelName: "t11",
					receivedTime:    timeBaseline,
					completeTime:    timeBaseline.Add(time.Millisecond * 60),
				},
				{
					modelName:       "m20",
					targetModelName: "t20",
					receivedTime:    timeBaseline,
					completeTime:    timeBaseline.Add(time.Millisecond * 120),
				},
			},
		},
		{
			name: "invalid elapsed time",
			reqs: []requests{
				{
					modelName:       "m10",
					targetModelName: "t10",
					receivedTime:    timeBaseline.Add(time.Millisecond * 10),
					completeTime:    timeBaseline,
				},
			},
			invalid: true,
		},
	}
	for _, scenario := range scenarios {
		t.Run(scenario.name, func(t *testing.T) {
			for _, req := range scenario.reqs {
				success := RecordRequestLatencies(ctx, req.modelName, req.targetModelName, reqcommon.APISurfaceUnknown, "", "0", req.receivedTime, req.completeTime)
				if success == scenario.invalid {
					t.Errorf("got record success(%v), but the request expects invalid(%v)", success, scenario.invalid)
				}
			}

			// Verify llm_d_epp metric.
			wantRequestLatenciesNew, err := os.Open("testdata/llm_d_request_duration_seconds_metric")
			if err != nil {
				t.Fatal(err)
			}
			defer wantRequestLatenciesNew.Close()
			if err := promtestutil.GatherAndCompare(metrics.Registry, wantRequestLatenciesNew, "llm_d_epp_request_duration_seconds"); err != nil {
				t.Error(err)
			}
		})
	}
}

func TestRecordNormalizedTimePerOutputToken(t *testing.T) {
	Reset()
	ctx := logutil.NewTestLoggerIntoContext(context.Background())
	timeBaseline := time.Now()
	type tokenRequests struct {
		modelName       string
		targetModelName string
		receivedTime    time.Time
		completeTime    time.Time
		outputTokens    int
	}
	scenarios := []struct {
		name    string
		reqs    []tokenRequests
		invalid bool
	}{
		{
			name: "multiple requests",
			reqs: []tokenRequests{
				{
					modelName:       "m10",
					targetModelName: "t10",
					receivedTime:    timeBaseline,
					completeTime:    timeBaseline.Add(time.Millisecond * 1000),
					outputTokens:    100,
				},
				{
					modelName:       "m10",
					targetModelName: "t10",
					receivedTime:    timeBaseline,
					completeTime:    timeBaseline.Add(time.Millisecond * 1600),
					outputTokens:    80,
				},
				{
					modelName:       "m10",
					targetModelName: "t11",
					receivedTime:    timeBaseline,
					completeTime:    timeBaseline.Add(time.Millisecond * 6000),
					outputTokens:    300,
				},
				{
					modelName:       "m20",
					targetModelName: "t20",
					receivedTime:    timeBaseline,
					completeTime:    timeBaseline.Add(time.Millisecond * 2400),
					outputTokens:    400,
				},
			},
		},
		{
			name: "invalid elapsed time",
			reqs: []tokenRequests{
				{
					modelName:       "m10",
					targetModelName: "t10",
					receivedTime:    timeBaseline.Add(time.Millisecond * 10),
					completeTime:    timeBaseline,
					outputTokens:    100,
				},
			},
			invalid: true,
		},
		{
			name: "invalid token count",
			reqs: []tokenRequests{
				{
					modelName:       "m10",
					targetModelName: "t10",
					receivedTime:    timeBaseline,
					completeTime:    timeBaseline.Add(time.Millisecond * 1000),
					outputTokens:    0,
				},
			},
			invalid: true,
		},
	}
	for _, scenario := range scenarios {
		t.Run(scenario.name, func(t *testing.T) {
			for _, req := range scenario.reqs {
				success := RecordNormalizedTimePerOutputToken(ctx, req.modelName, req.targetModelName, reqcommon.APISurfaceUnknown, "tenant-a", "3", req.receivedTime, req.completeTime, req.outputTokens)
				if success == scenario.invalid {
					t.Errorf("got record success(%v), but the request expects invalid(%v)", success, scenario.invalid)
				}
			}

			// Verify llm_d_epp metric.
			wantLatencyPerTokenNew, err := os.Open("testdata/llm_d_normalized_time_per_output_token_seconds_metric")
			if err != nil {
				t.Fatal(err)
			}
			defer wantLatencyPerTokenNew.Close()
			if err := promtestutil.GatherAndCompare(metrics.Registry, wantLatencyPerTokenNew, "llm_d_epp_request_ntpot_seconds"); err != nil {
				t.Error(err)
			}

			// Verify llm_d_epp metric labels directly.
			if !scenario.invalid {
				observed, err := getHistogramVecLabelValues(t, llmdNormalizedTimePerOutputToken, "m10", "t10", "tenant-a", "3", reqcommon.APISurfaceUnknown.String())
				require.NoError(t, err)
				require.Equal(t, uint64(2), observed.GetSampleCount())
				require.InEpsilon(t, 0.03, observed.GetSampleSum(), 0.000001)
			}
		})
	}
}

func TestRecordResponseMetrics(t *testing.T) {
	Reset()
	type responses struct {
		modelName       string
		targetModelName string
		inputToken      int
		outputToken     int
		respSize        int
		cachedToken     int
	}
	scenarios := []struct {
		name string
		resp []responses
	}{{
		name: "multiple requests",
		resp: []responses{
			{
				modelName:       "m10",
				targetModelName: "t10",
				respSize:        1200,
				inputToken:      10,
				outputToken:     100,
				cachedToken:     5,
			},
			{
				modelName:       "m10",
				targetModelName: "t10",
				respSize:        500,
				inputToken:      20,
				outputToken:     200,
				cachedToken:     10,
			},
			{
				modelName:       "m10",
				targetModelName: "t11",
				respSize:        2480,
				inputToken:      30,
				outputToken:     300,
				cachedToken:     15,
			},
			{
				modelName:       "m20",
				targetModelName: "t20",
				respSize:        80,
				inputToken:      40,
				outputToken:     400,
				cachedToken:     20,
			},
		},
	}}
	for _, scenario := range scenarios {
		t.Run(scenario.name, func(t *testing.T) {
			for _, resp := range scenario.resp {
				RecordInputTokens(resp.modelName, resp.targetModelName, reqcommon.APISurfaceUnknown, "", "0", resp.inputToken)
				RecordOutputTokens(resp.modelName, resp.targetModelName, reqcommon.APISurfaceUnknown, "", "0", resp.outputToken)
				RecordResponseSizes(resp.modelName, resp.targetModelName, reqcommon.APISurfaceUnknown, "", "0", resp.respSize)
				RecordPromptCachedTokens(resp.modelName, resp.targetModelName, reqcommon.APISurfaceUnknown, "", "0", resp.cachedToken)
			}

			// Verify llm_d_epp metrics.
			wantResponseSizeNew, err := os.Open("testdata/llm_d_response_size_bytes_metric")
			if err != nil {
				t.Fatal(err)
			}
			defer wantResponseSizeNew.Close()
			if err := promtestutil.GatherAndCompare(metrics.Registry, wantResponseSizeNew, "llm_d_epp_response_size_bytes"); err != nil {
				t.Error(err)
			}

			wantInputTokenNew, err := os.Open("testdata/llm_d_input_tokens_metric")
			if err != nil {
				t.Fatal(err)
			}
			defer wantInputTokenNew.Close()
			if err := promtestutil.GatherAndCompare(metrics.Registry, wantInputTokenNew, "llm_d_epp_request_input_tokens"); err != nil {
				t.Error(err)
			}

			wantOutputTokenNew, err := os.Open("testdata/llm_d_output_tokens_metric")
			if err != nil {
				t.Fatal(err)
			}
			defer wantOutputTokenNew.Close()
			if err := promtestutil.GatherAndCompare(metrics.Registry, wantOutputTokenNew, "llm_d_epp_request_output_tokens"); err != nil {
				t.Error(err)
			}
		})
	}
}

func TestRunningRequestsMetrics(t *testing.T) {
	Reset()
	type request struct {
		modelName   string
		targetModel string
		fairnessID  string
		priority    string
		complete    bool
	}

	scenarios := []struct {
		name     string
		requests []request
	}{
		{
			name: "basic test",
			requests: []request{
				{
					modelName:   "m1",
					targetModel: "t1",
					fairnessID:  "tenant-x",
					priority:    "10",
					complete:    false,
				},
				{
					modelName:   "m1",
					targetModel: "t1",
					fairnessID:  "tenant-x",
					priority:    "10",
					complete:    false,
				},
				{
					modelName:   "m1",
					targetModel: "t1",
					fairnessID:  "tenant-x",
					priority:    "10",
					complete:    true,
				},
				{
					modelName:   "m2",
					targetModel: "t2",
					fairnessID:  "tenant-y",
					priority:    "20",
					complete:    false,
				},
			},
		},
	}

	for _, scenario := range scenarios {
		t.Run(scenario.name, func(t *testing.T) {
			for _, req := range scenario.requests {
				if req.complete {
					DecRunningRequests(req.modelName, req.targetModel, reqcommon.APISurfaceUnknown, req.fairnessID, req.priority)
				} else {
					IncRunningRequests(req.modelName, req.targetModel, reqcommon.APISurfaceUnknown, req.fairnessID, req.priority)
				}
			}

			// Verify llm_d_epp metric.
			wantRunningRequestsNew, err := os.Open("testdata/llm_d_running_requests_metrics")
			if err != nil {
				t.Fatal(err)
			}
			defer wantRunningRequestsNew.Close()
			if err := promtestutil.GatherAndCompare(metrics.Registry, wantRunningRequestsNew, "llm_d_epp_request_running"); err != nil {
				t.Error(err)
			}
		})
	}
}

func TestInferencePoolMetrics(t *testing.T) {
	Reset()
	scenarios := []struct {
		name                  string
		poolName              string
		kvCacheAvg            float64
		queueSizeAvg          float64
		runningRequestsAvg    float64
		kvCacheStdDev         float64
		queueSizeStdDev       float64
		runningRequestsStdDev float64
	}{
		{
			name:                  "basic test",
			poolName:              "p1",
			kvCacheAvg:            0.3,
			queueSizeAvg:          0.4,
			runningRequestsAvg:    0.5,
			kvCacheStdDev:         0.1,
			queueSizeStdDev:       0.2,
			runningRequestsStdDev: 0.3,
		},
	}
	for _, scenario := range scenarios {
		t.Run(scenario.name, func(t *testing.T) {
			RecordInferencePoolAvgKVCache(scenario.poolName, scenario.kvCacheAvg)
			RecordInferencePoolAvgQueueSize(scenario.poolName, scenario.queueSizeAvg)
			RecordInferencePoolAvgRunningRequests(scenario.poolName, scenario.runningRequestsAvg)
			RecordInferencePoolStdDevKVCache(scenario.poolName, scenario.kvCacheStdDev)
			RecordInferencePoolStdDevQueueSize(scenario.poolName, scenario.queueSizeStdDev)
			RecordInferencePoolStdDevRunningRequests(scenario.poolName, scenario.runningRequestsStdDev)

			// Verify llm_d_epp metrics.
			wantKVCacheNew, err := os.Open("testdata/llm_d_kv_cache_avg_metrics")
			if err != nil {
				t.Fatal(err)
			}
			defer wantKVCacheNew.Close()
			if err := promtestutil.GatherAndCompare(metrics.Registry, wantKVCacheNew, "llm_d_epp_average_kv_cache_utilization"); err != nil {
				t.Error(err)
			}

			wantQueueSizeNew, err := os.Open("testdata/llm_d_queue_avg_size_metrics")
			if err != nil {
				t.Fatal(err)
			}
			defer wantQueueSizeNew.Close()
			if err := promtestutil.GatherAndCompare(metrics.Registry, wantQueueSizeNew, "llm_d_epp_average_queue_size"); err != nil {
				t.Error(err)
			}

			wantRunningRequestsNew, err := os.Open("testdata/llm_d_running_requests_avg_metrics")
			if err != nil {
				t.Fatal(err)
			}
			defer wantRunningRequestsNew.Close()
			if err := promtestutil.GatherAndCompare(metrics.Registry, wantRunningRequestsNew, "llm_d_epp_average_running_requests"); err != nil {
				t.Error(err)
			}

			wantKVCacheStdDev, err := os.Open("testdata/llm_d_kv_cache_std_dev_metrics")
			if err != nil {
				t.Fatal(err)
			}
			defer wantKVCacheStdDev.Close()
			if err := promtestutil.GatherAndCompare(metrics.Registry, wantKVCacheStdDev, "llm_d_epp_std_dev_kv_cache_utilization"); err != nil {
				t.Error(err)
			}

			wantQueueSizeStdDev, err := os.Open("testdata/llm_d_queue_std_dev_size_metrics")
			if err != nil {
				t.Fatal(err)
			}
			defer wantQueueSizeStdDev.Close()
			if err := promtestutil.GatherAndCompare(metrics.Registry, wantQueueSizeStdDev, "llm_d_epp_std_dev_queue_size"); err != nil {
				t.Error(err)
			}

			wantRunningRequestsStdDev, err := os.Open("testdata/llm_d_running_requests_std_dev_metrics")
			if err != nil {
				t.Fatal(err)
			}
			defer wantRunningRequestsStdDev.Close()
			if err := promtestutil.GatherAndCompare(metrics.Registry, wantRunningRequestsStdDev, "llm_d_epp_std_dev_running_requests"); err != nil {
				t.Error(err)
			}
		})
	}
}

func TestPluginProcessingLatencies(t *testing.T) {
	Reset()
	type pluginLatency struct {
		extensionPoint string
		pluginType     string
		pluginName     string
		duration       time.Duration
	}
	scenarios := []struct {
		name      string
		latencies []pluginLatency
	}{
		{
			name: "multiple plugins",
			latencies: []pluginLatency{
				{
					extensionPoint: "ProfilePicker",
					pluginType:     "ProfileHandler",
					pluginName:     "PluginB",
					duration:       200 * time.Millisecond,
				},
				{
					extensionPoint: "Filter",
					pluginType:     "TestFilter",
					pluginName:     "PluginC",
					duration:       50 * time.Millisecond,
				},
				{
					extensionPoint: "Scorer",
					pluginType:     "TestScorer",
					pluginName:     "PluginD",
					duration:       10 * time.Millisecond,
				},
				{
					extensionPoint: "Picker",
					pluginType:     "TestPicker",
					pluginName:     "PluginE",
					duration:       10 * time.Microsecond,
				},
				{
					extensionPoint: "Admission",
					pluginType:     "TestAdmitter",
					pluginName:     "PluginF",
					duration:       5 * time.Millisecond,
				},
				{
					extensionPoint: "DataProducer",
					pluginType:     "TestDataProducer",
					pluginName:     "PluginG",
					duration:       1 * time.Millisecond,
				},
				{
					extensionPoint: "RequestParsing",
					pluginType:     "TestParser",
					pluginName:     "PluginH",
					duration:       2 * time.Millisecond,
				},
				{
					extensionPoint: "ResponseParsing",
					pluginType:     "TestParser",
					pluginName:     "PluginH",
					duration:       8 * time.Millisecond,
				},
			},
		},
	}
	for _, scenario := range scenarios {
		t.Run(scenario.name, func(t *testing.T) {
			for _, latency := range scenario.latencies {
				RecordPluginProcessingLatency(latency.extensionPoint, latency.pluginType, latency.pluginName, latency.duration)
			}

			// Verify llm_d_epp metric
			wantPluginLatenciesNew, err := os.Open("testdata/llm_d_plugin_processing_latencies_metric")
			if err != nil {
				t.Fatal(err)
			}
			defer wantPluginLatenciesNew.Close()
			if err := promtestutil.GatherAndCompare(metrics.Registry, wantPluginLatenciesNew, "llm_d_epp_plugin_duration_seconds"); err != nil {
				t.Error(err)
			}
		})
	}
}

func TestSchedulerE2ELatency(t *testing.T) {
	Reset()
	scenarios := []struct {
		name      string
		durations []time.Duration
	}{
		{
			name: "multiple scheduling latencies",
			durations: []time.Duration{
				200 * time.Microsecond,
				800 * time.Microsecond,
				1500 * time.Microsecond,
				3 * time.Millisecond,
				8 * time.Millisecond,
				15 * time.Millisecond,
				30 * time.Millisecond,
				75 * time.Millisecond,
				150 * time.Millisecond,
			},
		},
	}
	for _, scenario := range scenarios {
		t.Run(scenario.name, func(t *testing.T) {
			for _, duration := range scenario.durations {
				RecordSchedulerE2ELatency(context.Background(), duration)
			}

			// Verify llm_d_epp metric
			wantE2ELatencyNew, err := os.Open("testdata/llm_d_scheduler_e2e_duration_seconds_metric")
			if err != nil {
				t.Fatal(err)
			}
			defer wantE2ELatencyNew.Close()
			if err := promtestutil.GatherAndCompare(metrics.Registry, wantE2ELatencyNew, "llm_d_epp_scheduler_e2e_duration_seconds"); err != nil {
				t.Error(err)
			}
		})
	}
}

func TestRequestProcessingLatency(t *testing.T) {
	Reset()
	durations := []time.Duration{
		200 * time.Microsecond,
		800 * time.Microsecond,
		1500 * time.Microsecond,
		3 * time.Millisecond,
		8 * time.Millisecond,
		15 * time.Millisecond,
		30 * time.Millisecond,
		75 * time.Millisecond,
		150 * time.Millisecond,
	}
	for _, duration := range durations {
		RecordRequestProcessingLatency(reqcommon.APISurfaceUnknown, duration)
	}

	want, err := os.Open("testdata/llm_d_request_processing_duration_seconds_metric")
	if err != nil {
		t.Fatal(err)
	}
	defer want.Close()
	if err := promtestutil.GatherAndCompare(metrics.Registry, want, "llm_d_epp_request_processing_duration_seconds"); err != nil {
		t.Error(err)
	}
}

func TestResponseProcessingLatency(t *testing.T) {
	Reset()
	durations := []time.Duration{
		200 * time.Microsecond,
		800 * time.Microsecond,
		1500 * time.Microsecond,
		3 * time.Millisecond,
		8 * time.Millisecond,
		15 * time.Millisecond,
		30 * time.Millisecond,
		75 * time.Millisecond,
		150 * time.Millisecond,
	}
	for _, duration := range durations {
		RecordResponseProcessingLatency(reqcommon.APISurfaceUnknown, duration)
	}

	want, err := os.Open("testdata/llm_d_response_processing_duration_seconds_metric")
	if err != nil {
		t.Fatal(err)
	}
	defer want.Close()
	if err := promtestutil.GatherAndCompare(metrics.Registry, want, "llm_d_epp_response_processing_duration_seconds"); err != nil {
		t.Error(err)
	}
}

func TestFlowControlDispatchCycleLengthMetric(t *testing.T) {
	Reset()
	scenarios := []struct {
		name      string
		durations []time.Duration
	}{
		{
			name: "multiple scheduling latencies",
			durations: []time.Duration{
				50 * time.Microsecond,
				150 * time.Microsecond,
				300 * time.Microsecond,
				800 * time.Microsecond,
				1500 * time.Microsecond,
				4 * time.Millisecond,
				8 * time.Millisecond,
				15 * time.Millisecond,
				30 * time.Millisecond,
				80 * time.Millisecond,
				200 * time.Millisecond,
			},
		},
	}
	for _, scenario := range scenarios {
		t.Run(scenario.name, func(t *testing.T) {
			for _, duration := range scenario.durations {
				RecordFlowControlDispatchCycleDuration(duration)
			}

			// Verify llm_d_epp metric
			wantDispatchCycleLatencyNew, err := os.Open("testdata/llm_d_flow_control_dispatch_cycle_duration_seconds_metric")
			if err != nil {
				t.Fatal(err)
			}
			defer wantDispatchCycleLatencyNew.Close()
			if err := promtestutil.GatherAndCompare(metrics.Registry, wantDispatchCycleLatencyNew, "llm_d_epp_flow_control_dispatch_cycle_duration_seconds"); err != nil {
				t.Error(err)
			}
		})
	}
}

func TestFlowControlEnqueueDurationMetric(t *testing.T) {
	Reset()

	scenarios := []struct {
		name       string
		priorities []string
		outcomes   []string
		durations  []time.Duration
	}{
		{
			name: "multiple enqueue latencies",
			priorities: []string{
				"1", "1", "1", "1", "1", "1", "1",
				"2", "2", "2", "2", "2", "2", "2",
			},
			outcomes: []string{
				"Dispatched", "NotYetFinalized", "RejectedCapacity", "RejectedOther", "EvictedTTL", "EvictedContextCancelled", "EvictedOther",
				"Dispatched", "NotYetFinalized", "RejectedCapacity", "RejectedOther", "EvictedTTL", "EvictedContextCancelled", "EvictedOther",
			},
			durations: []time.Duration{
				50 * time.Microsecond,
				200 * time.Millisecond,
				400 * time.Microsecond,
				15 * time.Millisecond,
				1500 * time.Microsecond,
				80 * time.Millisecond,
				100 * time.Nanosecond,
				800 * time.Microsecond,
				1 * time.Second,
				4 * time.Millisecond,
				40 * time.Millisecond,
				8 * time.Millisecond,
				500 * time.Millisecond,
				150 * time.Microsecond,
			},
		},
	}

	for _, scenario := range scenarios {
		t.Run(scenario.name, func(t *testing.T) {
			for i := range scenario.priorities {
				RecordFlowControlRequestEnqueueDuration(
					"default-fairness",
					scenario.priorities[i],
					scenario.outcomes[i],
					scenario.durations[i],
				)
			}

			// Verify llm_d_epp metric
			func() {
				wantEnqueueLatencyNew, err := os.Open("testdata/llm_d_flow_control_enqueue_duration_seconds_metric")
				if err != nil {
					t.Fatal(err)
				}
				defer wantEnqueueLatencyNew.Close()
				if err := promtestutil.GatherAndCompare(metrics.Registry, wantEnqueueLatencyNew, "llm_d_epp_flow_control_request_enqueue_duration_seconds"); err != nil {
					t.Error(err)
				}
			}()
		})
	}
}

func TestSchedulerAttemptsTotal(t *testing.T) {
	compareMetrics := func(t *testing.T, family, goldenFile string) {
		t.Helper()
		wantMetrics, err := openGoldenFile(goldenFile)
		if err != nil {
			t.Fatal(err)
		}
		defer wantMetrics.Close()
		if err := promtestutil.GatherAndCompare(metrics.Registry, wantMetrics, family); err != nil {
			t.Errorf("metric comparison failed: %v", err)
		}
	}

	t.Run("success with endpoint metadata", func(t *testing.T) {
		Reset()
		result := &fwksched.SchedulingResult{
			PrimaryProfileName: "primary",
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"primary": {
					TargetEndpoints: []fwksched.Endpoint{
						fwksched.NewEndpoint(
							&fwkdl.EndpointMetadata{
								ID:   k8stypes.NamespacedName{Name: "pod-1", Namespace: "ns-1"},
								Name: "pod-1",
								Port: "8080",
							},
							nil, nil,
						),
					},
				},
			},
		}
		RecordSchedulerAttempt(nil, "modelA", result)
		RecordSchedulerAttempt(nil, "modelA", result)
		compareMetrics(t, "llm_d_epp_scheduler_attempts_total", "testdata/llm_d_scheduler_attempts_with_result_metrics")
	})

	t.Run("success with multiple endpoints uses first", func(t *testing.T) {
		Reset()
		result := &fwksched.SchedulingResult{
			PrimaryProfileName: "primary",
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"primary": {
					TargetEndpoints: []fwksched.Endpoint{
						fwksched.NewEndpoint(
							&fwkdl.EndpointMetadata{
								ID:   k8stypes.NamespacedName{Name: "pod-1", Namespace: "ns-1"},
								Name: "pod-1",
								Port: "8080",
							},
							nil, nil,
						),
						fwksched.NewEndpoint(
							&fwkdl.EndpointMetadata{
								ID:   k8stypes.NamespacedName{Name: "pod-2", Namespace: "ns-2"},
								Name: "pod-2",
								Port: "9090",
							},
							nil, nil,
						),
					},
				},
			},
		}
		RecordSchedulerAttempt(nil, "modelA", result)
		RecordSchedulerAttempt(nil, "modelB", result)
		compareMetrics(t, "llm_d_epp_scheduler_attempts_total", "testdata/llm_d_scheduler_attempts_multiple_endpoints_metrics")
	})

	t.Run("success with different models and endpoints", func(t *testing.T) {
		Reset()
		resultA := &fwksched.SchedulingResult{
			PrimaryProfileName: "primary",
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"primary": {
					TargetEndpoints: []fwksched.Endpoint{
						fwksched.NewEndpoint(
							&fwkdl.EndpointMetadata{
								ID:   k8stypes.NamespacedName{Name: "pod-1", Namespace: "ns-1"},
								Name: "pod-1",
								Port: "8080",
							},
							nil, nil,
						),
					},
				},
			},
		}
		resultB := &fwksched.SchedulingResult{
			PrimaryProfileName: "primary",
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"primary": {
					TargetEndpoints: []fwksched.Endpoint{
						fwksched.NewEndpoint(
							&fwkdl.EndpointMetadata{
								ID:   k8stypes.NamespacedName{Name: "pod-2", Namespace: "ns-2"},
								Name: "pod-2",
								Port: "9090",
							},
							nil, nil,
						),
					},
				},
			},
		}
		RecordSchedulerAttempt(nil, "modelA", resultA)
		RecordSchedulerAttempt(nil, "modelA", resultA)
		RecordSchedulerAttempt(nil, "modelB", resultB)
		compareMetrics(t, "llm_d_epp_scheduler_attempts_total", "testdata/llm_d_scheduler_attempts_different_models_metrics")
	})

	t.Run("mixed success and failure attempts", func(t *testing.T) {
		Reset()
		for range 10 {
			RecordSchedulerAttempt(nil, "modelA", nil)
		}
		for range 5 {
			RecordSchedulerAttempt(errors.New("simulated scheduling failure"), "modelA", nil)
		}
		compareMetrics(t, "llm_d_epp_scheduler_attempts_total", "testdata/llm_d_scheduler_attempts_total_metrics")
	})
}

func getHistogramVecLabelValues(t *testing.T, h *prometheus.HistogramVec, labelValues ...string) (*dto.Histogram, error) {
	t.Helper()
	m, err := h.GetMetricWithLabelValues(labelValues...)
	if err != nil {
		return nil, err
	}
	metricDto := &dto.Metric{}
	if err := m.(prometheus.Histogram).Write(metricDto); err != nil {
		return nil, err
	}
	return metricDto.GetHistogram(), nil
}

func TestFlowControlQueueDurationMetric(t *testing.T) {
	Reset()

	const (
		pool   = "pool-1"
		model  = "qwen-3"
		target = "qwen-3-base"
	)

	records := []struct {
		fairnessID string
		priority   string
		outcome    string
		duration   time.Duration
	}{
		{fairnessID: "user-a", priority: "100", outcome: "Dispatched", duration: 10 * time.Millisecond},
		{fairnessID: "user-a", priority: "100", outcome: "Dispatched", duration: 20 * time.Millisecond},
		{fairnessID: "user-b", priority: "100", outcome: "RejectedCapacity", duration: 5 * time.Millisecond},
		{fairnessID: "user-a", priority: "50", outcome: "Dispatched", duration: 100 * time.Millisecond},
	}

	for _, rec := range records {
		RecordFlowControlRequestQueueDuration(context.Background(), rec.fairnessID, rec.priority, rec.outcome, pool, model, target, rec.duration)
	}

	testCases := []struct {
		name        string
		labels      prometheus.Labels
		expectCount uint64
		expectSum   float64
	}{
		{
			name: "user-a, prio 100, dispatched",
			labels: prometheus.Labels{
				"fairness_id":       "user-a",
				"priority":          "100",
				"outcome":           "Dispatched",
				"inference_pool":    pool,
				"model_name":        model,
				"target_model_name": target,
			},
			expectCount: 2,
			expectSum:   0.03,
		},
		{
			name: "user-b, prio 100, rejected",
			labels: prometheus.Labels{
				"fairness_id":       "user-b",
				"priority":          "100",
				"outcome":           "RejectedCapacity",
				"inference_pool":    pool,
				"model_name":        model,
				"target_model_name": target,
			},
			expectCount: 1,
			expectSum:   0.005,
		},
		{
			name: "user-a, prio 50, dispatched",
			labels: prometheus.Labels{
				"fairness_id":       "user-a",
				"priority":          "50",
				"outcome":           "Dispatched",
				"inference_pool":    pool,
				"model_name":        model,
				"target_model_name": target,
			},
			expectCount: 1,
			expectSum:   0.1,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			labels := []string{
				tc.labels["fairness_id"],
				tc.labels["priority"],
				tc.labels["outcome"],
				tc.labels["inference_pool"],
				tc.labels["model_name"],
				tc.labels["target_model_name"],
			}

			// llm_d_epp metric
			hist, err := getHistogramVecLabelValues(t, llmdFlowControlRequestQueueDuration, labels...)
			require.NoError(t, err, "Failed to get llm_d_epp histogram for labels %v", tc.labels)
			require.Equal(t, tc.expectCount, hist.GetSampleCount(), "llm_d_epp sample count mismatch for labels %v", tc.labels)
			require.InDelta(t, tc.expectSum, hist.GetSampleSum(), 0.00001, "llm_d_epp sample sum mismatch for labels %v", tc.labels)
		})
	}
}

func TestFlowControlQueueSizeMetric(t *testing.T) {
	Reset()

	const (
		pool   = "pool-1"
		model  = "qwen-3"
		target = "qwen-3-base"
	)

	// Basic Inc/Dec
	IncFlowControlQueueSize("user-a", "100", pool, model, target)
	val, err := testutil.GetGaugeMetricValue(llmdFlowControlQueueSize.WithLabelValues("user-a", "100", pool, model, target))
	require.NoError(t, err)
	require.Equal(t, 1.0, val)

	DecFlowControlQueueSize("user-a", "100", pool, model, target)
	val, err = testutil.GetGaugeMetricValue(llmdFlowControlQueueSize.WithLabelValues("user-a", "100", pool, model, target))
	require.NoError(t, err)
	require.Equal(t, 0.0, val)
}

func TestFlowControlQueueBytesMetric(t *testing.T) {
	Reset()

	const (
		pool   = "pool-1"
		model  = "qwen-3"
		target = "qwen-3-base"
	)

	AddFlowControlQueueBytes("user-a", "100", pool, model, target, 32)
	val, err := testutil.GetGaugeMetricValue(llmdFlowControlQueueBytes.WithLabelValues("user-a", "100", pool, model, target))
	require.NoError(t, err)
	require.Equal(t, 32.0, val)

	SubFlowControlQueueBytes("user-a", "100", pool, model, target, 32)
	val, err = testutil.GetGaugeMetricValue(llmdFlowControlQueueBytes.WithLabelValues("user-a", "100", pool, model, target))
	require.NoError(t, err)
	require.Equal(t, 0.0, val)
}

func TestFlowControlPoolSaturationMetric(t *testing.T) {
	Reset()

	const pool = "test-pool"

	RecordFlowControlPoolSaturation(pool, "effective", 0.5)
	val, err := testutil.GetGaugeMetricValue(llmdFlowControlPoolSaturation.WithLabelValues(pool, "effective"))
	require.NoError(t, err)
	require.Equal(t, 0.5, val)

	RecordFlowControlPoolSaturation(pool, "prefill", 0.3)
	val, err = testutil.GetGaugeMetricValue(llmdFlowControlPoolSaturation.WithLabelValues(pool, "prefill"))
	require.NoError(t, err)
	require.Equal(t, 0.3, val)

	RecordFlowControlPoolSaturation(pool, "decode", 0.7)
	val, err = testutil.GetGaugeMetricValue(llmdFlowControlPoolSaturation.WithLabelValues(pool, "decode"))
	require.NoError(t, err)
	require.Equal(t, 0.7, val)
}

func TestFlowControlDetectorSaturationMetric(t *testing.T) {
	Reset()

	RecordFlowControlDetectorSaturation("concurrency", "prefill", 0.4)
	RecordFlowControlDetectorSaturation("concurrency", "decode", 0.9)
	RecordFlowControlDetectorSaturation("queue", "decode", 0.1)

	val, err := testutil.GetGaugeMetricValue(llmdFlowControlDetectorSaturation.WithLabelValues("concurrency", "prefill"))
	require.NoError(t, err)
	require.Equal(t, 0.4, val)

	val, err = testutil.GetGaugeMetricValue(llmdFlowControlDetectorSaturation.WithLabelValues("concurrency", "decode"))
	require.NoError(t, err)
	require.Equal(t, 0.9, val)

	DeleteFlowControlDetectorSaturationStage("decode")
	require.Equal(t, 1, promtestutil.CollectAndCount(llmdFlowControlDetectorSaturation),
		"only the prefill series should remain")
}

func TestFlowControlDetectorCapacityMetric(t *testing.T) {
	Reset()

	RecordFlowControlDetectorCapacity("concurrency", "prefill", "requests", 40)
	RecordFlowControlDetectorCapacity("concurrency", "prefill", "tokens", 4000)
	RecordFlowControlDetectorCapacity("concurrency", "decode", "requests", 90)
	RecordFlowControlDetectorCapacity("concurrency", "decode", "tokens", 9000)

	val, err := testutil.GetGaugeMetricValue(llmdFlowControlDetectorCapacity.WithLabelValues("concurrency", "prefill", "requests"))
	require.NoError(t, err)
	require.Equal(t, 40.0, val)

	val, err = testutil.GetGaugeMetricValue(llmdFlowControlDetectorCapacity.WithLabelValues("concurrency", "decode", "tokens"))
	require.NoError(t, err)
	require.Equal(t, 9000.0, val)

	DeleteFlowControlDetectorCapacityStage("decode")
	require.Equal(t, 2, promtestutil.CollectAndCount(llmdFlowControlDetectorCapacity),
		"only the prefill requests and tokens series should remain")
}

func TestFlowControlRequestsTotalMetric(t *testing.T) {
	Reset()

	const pool = "test-pool"

	IncFlowControlRequestsTotal("Dispatched", "0", pool)
	IncFlowControlRequestsTotal("Dispatched", "0", pool)
	IncFlowControlRequestsTotal("RejectedCapacity", "10", pool)

	val, err := testutil.GetCounterMetricValue(llmdFlowControlRequestsTotal.WithLabelValues("Dispatched", "0", pool))
	require.NoError(t, err)
	require.Equal(t, float64(2), val)

	val, err = testutil.GetCounterMetricValue(llmdFlowControlRequestsTotal.WithLabelValues("RejectedCapacity", "10", pool))
	require.NoError(t, err)
	require.Equal(t, float64(1), val)
}

func TestFlowControlResumedMetrics(t *testing.T) {
	Reset()

	const pool = "test-resumed-pool"

	IncFlowControlResumedQueueSize("-10", pool)
	IncFlowControlResumedQueueSize("-10", pool)
	DecFlowControlResumedQueueSize("-10", pool)
	gaugeVal, err := testutil.GetGaugeMetricValue(llmdFlowControlResumedQueueSize.WithLabelValues("-10", pool))
	require.NoError(t, err)
	require.Equal(t, float64(1), gaugeVal)

	IncFlowControlResumedRequestsTotal("Dispatched", "-10", pool)
	IncFlowControlResumedRequestsTotal("RejectedCapacity", "-10", pool)
	counterVal, err := testutil.GetCounterMetricValue(llmdFlowControlResumedRequestsTotal.WithLabelValues("Dispatched", "-10", pool))
	require.NoError(t, err)
	require.Equal(t, float64(1), counterVal)
	counterVal, err = testutil.GetCounterMetricValue(llmdFlowControlResumedRequestsTotal.WithLabelValues("RejectedCapacity", "-10", pool))
	require.NoError(t, err)
	require.Equal(t, float64(1), counterVal)

	RecordFlowControlResumedRequestQueueDuration(t.Context(), "-10", "Dispatched", pool, 150*time.Millisecond)
	h, err := getHistogramVecLabelValues(t, llmdFlowControlResumedRequestQueueDuration, "-10", "Dispatched", pool)
	require.NoError(t, err)
	require.Equal(t, uint64(1), h.GetSampleCount())
	require.InDelta(t, 0.15, h.GetSampleSum(), 1e-6)

	Reset()
	require.Equal(t, 0, promtestutil.CollectAndCount(llmdFlowControlResumedQueueSize))
	require.Equal(t, 0, promtestutil.CollectAndCount(llmdFlowControlResumedRequestsTotal))
	require.Equal(t, 0, promtestutil.CollectAndCount(llmdFlowControlResumedRequestQueueDuration))
}

func TestRecordRequestTTFT(t *testing.T) {
	Reset()
	ctx := logutil.NewTestLoggerIntoContext(context.Background())
	timeBaseline := time.Now()

	t.Run("valid streaming requests", func(t *testing.T) {
		require.True(t, RecordRequestTTFT(ctx, "m10", "t10", reqcommon.APISurfaceUnknown, "tenant-a", "3", true, timeBaseline, timeBaseline.Add(10*time.Millisecond)))
		require.True(t, RecordRequestTTFT(ctx, "m10", "t10", reqcommon.APISurfaceUnknown, "tenant-a", "3", true, timeBaseline, timeBaseline.Add(1600*time.Millisecond)))
		require.True(t, RecordRequestTTFT(ctx, "m20", "t20", reqcommon.APISurfaceUnknown, "tenant-b", "5", false, timeBaseline, timeBaseline.Add(120*time.Millisecond)))

		h, err := getHistogramVecLabelValues(t, llmdRequestTTFT, "m10", "t10", "tenant-a", "3", reqcommon.APISurfaceUnknown.String(), "true")
		require.NoError(t, err)
		require.Equal(t, uint64(2), h.GetSampleCount())
		require.InDelta(t, 1.61, h.GetSampleSum(), 0.001)

		h, err = getHistogramVecLabelValues(t, llmdRequestTTFT, "m20", "t20", "tenant-b", "5", reqcommon.APISurfaceUnknown.String(), "false")
		require.NoError(t, err)
		require.Equal(t, uint64(1), h.GetSampleCount())
		require.InDelta(t, 0.12, h.GetSampleSum(), 0.001)
	})

	t.Run("zero first token timestamp", func(t *testing.T) {
		require.False(t, RecordRequestTTFT(ctx, "m10", "t10", reqcommon.APISurfaceUnknown, "tenant-a", "3", true, timeBaseline, time.Time{}))
	})

	t.Run("first token before received", func(t *testing.T) {
		require.False(t, RecordRequestTTFT(ctx, "m10", "t10", reqcommon.APISurfaceUnknown, "tenant-a", "3", true, timeBaseline.Add(10*time.Millisecond), timeBaseline))
	})
}

func TestRecordRequestTPOT(t *testing.T) {
	Reset()
	ctx := logutil.NewTestLoggerIntoContext(context.Background())
	timeBaseline := time.Now()

	t.Run("valid multi-token request", func(t *testing.T) {
		received := timeBaseline
		firstToken := timeBaseline.Add(500 * time.Millisecond)
		complete := timeBaseline.Add(2000 * time.Millisecond)
		require.True(t, RecordRequestTPOT(ctx, "m10", "t10", reqcommon.APISurfaceUnknown, "tenant-a", "3", true, received, firstToken, complete, 11))

		h, err := getHistogramVecLabelValues(t, llmdRequestTPOT, "m10", "t10", "tenant-a", "3", reqcommon.APISurfaceUnknown.String())
		require.NoError(t, err)
		require.Equal(t, uint64(1), h.GetSampleCount())
		require.InDelta(t, 0.15, h.GetSampleSum(), 0.001)
	})

	t.Run("non-streaming skipped without error log", func(t *testing.T) {
		received := timeBaseline
		firstToken := timeBaseline.Add(500 * time.Millisecond)
		// Non-streaming: the whole body arrives at once, so complete == firstToken.
		require.False(t, RecordRequestTPOT(ctx, "m10", "t10", reqcommon.APISurfaceUnknown, "tenant-a", "3", false, received, firstToken, firstToken, 11))
	})

	t.Run("single token skipped", func(t *testing.T) {
		require.False(t, RecordRequestTPOT(ctx, "m10", "t10", reqcommon.APISurfaceUnknown, "tenant-a", "3", true, timeBaseline, timeBaseline.Add(100*time.Millisecond), timeBaseline.Add(200*time.Millisecond), 1))
	})

	t.Run("zero tokens skipped", func(t *testing.T) {
		require.False(t, RecordRequestTPOT(ctx, "m10", "t10", reqcommon.APISurfaceUnknown, "tenant-a", "3", true, timeBaseline, timeBaseline.Add(100*time.Millisecond), timeBaseline.Add(200*time.Millisecond), 0))
	})

	t.Run("zero first token timestamp", func(t *testing.T) {
		require.False(t, RecordRequestTPOT(ctx, "m10", "t10", reqcommon.APISurfaceUnknown, "tenant-a", "3", true, timeBaseline, time.Time{}, timeBaseline.Add(200*time.Millisecond), 10))
	})

	t.Run("first token before received", func(t *testing.T) {
		require.False(t, RecordRequestTPOT(ctx, "m10", "t10", reqcommon.APISurfaceUnknown, "tenant-a", "3", true, timeBaseline.Add(100*time.Millisecond), timeBaseline, timeBaseline.Add(200*time.Millisecond), 10))
	})

	t.Run("complete before first token", func(t *testing.T) {
		require.False(t, RecordRequestTPOT(ctx, "m10", "t10", reqcommon.APISurfaceUnknown, "tenant-a", "3", true, timeBaseline, timeBaseline.Add(200*time.Millisecond), timeBaseline.Add(100*time.Millisecond), 10))
	})
}

func TestRecordInterTokenLatency(t *testing.T) {
	Reset()
	ctx := logutil.NewTestLoggerIntoContext(context.Background())

	t.Run("valid observations", func(t *testing.T) {
		require.True(t, RecordInterTokenLatency(ctx, "m10", "t10", reqcommon.APISurfaceUnknown, "tenant-a", "3", 0.05))
		require.True(t, RecordInterTokenLatency(ctx, "m10", "t10", reqcommon.APISurfaceUnknown, "tenant-a", "3", 0.08))
		require.True(t, RecordInterTokenLatency(ctx, "m10", "t10", reqcommon.APISurfaceUnknown, "tenant-a", "3", 0.12))
		require.True(t, RecordInterTokenLatency(ctx, "m20", "t20", reqcommon.APISurfaceUnknown, "tenant-b", "5", 0.03))

		h, err := getHistogramVecLabelValues(t, llmdInterTokenLatency, "m10", "t10", "tenant-a", "3", reqcommon.APISurfaceUnknown.String())
		require.NoError(t, err)
		require.Equal(t, uint64(3), h.GetSampleCount())
		require.InDelta(t, 0.25, h.GetSampleSum(), 0.001)

		h, err = getHistogramVecLabelValues(t, llmdInterTokenLatency, "m20", "t20", "tenant-b", "5", reqcommon.APISurfaceUnknown.String())
		require.NoError(t, err)
		require.Equal(t, uint64(1), h.GetSampleCount())
		require.InDelta(t, 0.03, h.GetSampleSum(), 0.001)
	})

	t.Run("zero latency accepted", func(t *testing.T) {
		require.True(t, RecordInterTokenLatency(ctx, "m10", "t10", reqcommon.APISurfaceUnknown, "tenant-a", "3", 0))
	})

	t.Run("negative latency rejected", func(t *testing.T) {
		require.False(t, RecordInterTokenLatency(ctx, "m10", "t10", reqcommon.APISurfaceUnknown, "tenant-a", "3", -0.01))
	})
}

func TestObserveInterTokenLatency(t *testing.T) {
	t.Cleanup(Reset)
	ctx := logutil.NewTestLoggerIntoContext(t.Context())

	t.Run("valid_observations", func(t *testing.T) {
		Reset()
		obs := InterTokenLatencyObserver("m10", "t10", reqcommon.APITypeChatCompletions.Surface(), "tenant-a", "3")
		require.True(t, ObserveInterTokenLatency(ctx, obs, 0.05))
		require.True(t, ObserveInterTokenLatency(ctx, obs, 0.08))
		require.True(t, ObserveInterTokenLatency(ctx, obs, 0.12))

		h, err := getHistogramVecLabelValues(t, llmdInterTokenLatency, "m10", "t10", "tenant-a", "3", reqcommon.APITypeChatCompletions.String())
		require.NoError(t, err)
		require.Equal(t, uint64(3), h.GetSampleCount())
		require.InDelta(t, 0.25, h.GetSampleSum(), 0.001)
	})

	t.Run("zero_latency_accepted", func(t *testing.T) {
		Reset()
		obs := InterTokenLatencyObserver("m10", "t10", reqcommon.APISurfaceUnknown, "tenant-a", "3")
		require.True(t, ObserveInterTokenLatency(ctx, obs, 0))

		h, err := getHistogramVecLabelValues(t, llmdInterTokenLatency, "m10", "t10", "tenant-a", "3", reqcommon.APISurfaceUnknown.String())
		require.NoError(t, err)
		require.Equal(t, uint64(1), h.GetSampleCount())
	})

	t.Run("negative_latency_rejected", func(t *testing.T) {
		Reset()
		obs := InterTokenLatencyObserver("m10", "t10", reqcommon.APISurfaceUnknown, "tenant-a", "3")
		require.False(t, ObserveInterTokenLatency(ctx, obs, -0.01))

		h, err := getHistogramVecLabelValues(t, llmdInterTokenLatency, "m10", "t10", "tenant-a", "3", reqcommon.APISurfaceUnknown.String())
		require.NoError(t, err)
		require.Zero(t, h.GetSampleCount())
	})

	t.Run("nan_latency_rejected", func(t *testing.T) {
		Reset()
		obs := InterTokenLatencyObserver("m10", "t10", reqcommon.APISurfaceUnknown, "tenant-a", "3")
		require.False(t, ObserveInterTokenLatency(ctx, obs, math.NaN()))

		h, err := getHistogramVecLabelValues(t, llmdInterTokenLatency, "m10", "t10", "tenant-a", "3", reqcommon.APISurfaceUnknown.String())
		require.NoError(t, err)
		require.Zero(t, h.GetSampleCount())
	})

	t.Run("inf_latency_rejected", func(t *testing.T) {
		Reset()
		obs := InterTokenLatencyObserver("m10", "t10", reqcommon.APISurfaceUnknown, "tenant-a", "3")
		require.False(t, ObserveInterTokenLatency(ctx, obs, math.Inf(1)))
		require.False(t, ObserveInterTokenLatency(ctx, obs, math.Inf(-1)))

		h, err := getHistogramVecLabelValues(t, llmdInterTokenLatency, "m10", "t10", "tenant-a", "3", reqcommon.APISurfaceUnknown.String())
		require.NoError(t, err)
		require.Zero(t, h.GetSampleCount())
	})

	t.Run("negative_latency_with_nil_observer", func(t *testing.T) {
		Reset()
		require.False(t, ObserveInterTokenLatency(ctx, nil, -0.01))
		require.Zero(t, promtestutil.CollectAndCount(llmdInterTokenLatency))
	})

	t.Run("nil_observer_rejected", func(t *testing.T) {
		Reset()
		require.False(t, ObserveInterTokenLatency(ctx, nil, 0.05))
		require.Zero(t, promtestutil.CollectAndCount(llmdInterTokenLatency))
	})

	t.Run("record_negative_latency_creates_no_series", func(t *testing.T) {
		Reset()
		require.False(t, RecordInterTokenLatency(ctx, "m10", "t10", reqcommon.APISurfaceUnknown, "tenant-a", "3", -0.01))
		require.Zero(t, promtestutil.CollectAndCount(llmdInterTokenLatency))
	})

	t.Run("record_non_finite_latency_creates_no_series", func(t *testing.T) {
		Reset()
		for _, itl := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
			require.False(t, RecordInterTokenLatency(ctx, "m10", "t10", reqcommon.APISurfaceUnknown, "tenant-a", "3", itl))
		}
		require.Zero(t, promtestutil.CollectAndCount(llmdInterTokenLatency))
	})
}

func TestPluginProcessingLatencyObserver(t *testing.T) {
	Reset()
	t.Cleanup(Reset)

	obs := PluginProcessingLatencyObserver(fwkrh.ResponseParsingExtensionPoint, "openai-parser", "openai-parser")
	obs.Observe((5 * time.Millisecond).Seconds())
	RecordPluginProcessingLatency(fwkrh.ResponseParsingExtensionPoint, "openai-parser", "openai-parser", 15*time.Millisecond)

	h, err := getHistogramVecLabelValues(t, llmdPluginProcessingLatencies, fwkrh.ResponseParsingExtensionPoint, "openai-parser", "openai-parser")
	require.NoError(t, err)
	require.Equal(t, uint64(2), h.GetSampleCount())
	require.InDelta(t, 0.02, h.GetSampleSum(), 0.0001)
}

func TestInferenceModelRewriteDecisionsTotalMetric(t *testing.T) {
	Reset()

	RecordInferenceModelRewriteDecision("rewrite-rule-1", "model-a", "model-b")

	val, err := testutil.GetCounterMetricValue(llmdInferenceModelRewriteDecisionsTotal.WithLabelValues("rewrite-rule-1", "model-a", "model-b"))
	require.NoError(t, err)
	require.Equal(t, 1.0, val)
}

func TestFlowControlEvictionMetrics(t *testing.T) {
	RecordFlowControlRevocationsIssued("pool-evict", "10", 2)
	RecordFlowControlRevocations("pool-evict", RevocationOutcomeConfirmed, 1)
	RecordFlowControlRevocations("pool-evict", RevocationOutcomeTimedOut, 1)
	RecordFlowControlReclaimTarget("pool-evict", 0.1)
	RecordFlowControlPendingReclaim("pool-evict", 0.05)
	RecordFlowControlRevocationConfirmationDuration("pool-evict", 5*time.Millisecond)

	for name, testdata := range map[string]string{
		"llm_d_epp_flow_control_revocations_issued_total": "testdata/llm_d_flow_control_revocations_issued_metric",
		"llm_d_epp_flow_control_revocations_total":        "testdata/llm_d_flow_control_revocations_metric",
		"llm_d_epp_flow_control_reclaim_target":           "testdata/llm_d_flow_control_reclaim_target_metric",
		"llm_d_epp_flow_control_pending_reclaim":          "testdata/llm_d_flow_control_pending_reclaim_metric",
	} {
		want, err := openGoldenFile(testdata)
		if err != nil {
			t.Fatal(err)
		}
		defer want.Close()
		if err := promtestutil.GatherAndCompare(metrics.Registry, want, name); err != nil {
			t.Error(err)
		}
	}

	if got := promtestutil.CollectAndCount(llmdFlowControlRevocationConfirmationDuration,
		"llm_d_epp_flow_control_revocation_confirmation_seconds"); got != 1 {
		t.Errorf("confirmation duration histogram series = %d, want 1", got)
	}
}

func TestRecordPluginDataScopeViolation(t *testing.T) {
	Register()
	t.Cleanup(Reset)
	Reset()

	for i := 0; i < 2; i++ {
		RecordPluginDataScopeViolation("Filter", "test-filter", "f1", DataScopeAccessWrite)
	}
	for i := 0; i < 3; i++ {
		RecordPluginDataScopeViolation("Filter", "test-filter", "f1", DataScopeAccessRead)
	}
	RecordPluginDataScopeViolation("DataProducer", "test-producer", "p1", DataScopeAccessWrite)

	want, err := os.Open("testdata/llm_d_plugin_data_scope_violations_total_metric")
	if err != nil {
		t.Fatal(err)
	}
	defer want.Close()
	if err := promtestutil.GatherAndCompare(metrics.Registry, want,
		"llm_d_epp_plugin_data_scope_violations_total"); err != nil {
		t.Error(err)
	}
}

func TestRecordSchedulerFilterEliminated(t *testing.T) {
	Register()
	t.Cleanup(Reset)
	Reset()

	RecordSchedulerFilterEliminated("decode", "test-filter", "f1", 2)
	RecordSchedulerFilterEliminated("decode", "test-filter", "f1", 3)
	RecordSchedulerFilterEliminated("prefill", "test-filter", "f1", 1)

	want, err := os.Open("testdata/llm_d_scheduler_filter_eliminated_total_metric")
	if err != nil {
		t.Fatal(err)
	}
	defer want.Close()
	if err := promtestutil.GatherAndCompare(metrics.Registry, want,
		"llm_d_epp_scheduler_filter_eliminated_total"); err != nil {
		t.Error(err)
	}
}

func TestRecordSchedulerFailure(t *testing.T) {
	Register()
	t.Cleanup(Reset)
	Reset()

	RecordSchedulerFailure(SchedulerFailureReasonAllFiltered)
	RecordSchedulerFailure(SchedulerFailureReasonAllFiltered)
	RecordSchedulerFailure(SchedulerFailureReasonNoProfileSelected)
	RecordSchedulerFailure(SchedulerFailureReasonProfileHandlerError)

	want, err := os.Open("testdata/llm_d_scheduler_failures_total_metric")
	if err != nil {
		t.Fatal(err)
	}
	defer want.Close()
	if err := promtestutil.GatherAndCompare(metrics.Registry, want,
		"llm_d_epp_scheduler_failures_total"); err != nil {
		t.Error(err)
	}
}

// TestRecordDataLayerPoll confirms both poll families reach the scrape with
// their outcome and duration samples, and that Reset clears them.
func TestRecordDataLayerPoll(t *testing.T) {
	Register()
	t.Cleanup(Reset)
	Reset()

	polls := []struct {
		sourceType, outcome string
		duration            time.Duration
	}{
		{"http-type", DataLayerPollOutcomeSuccess, 250 * time.Millisecond},
		{"http-type", DataLayerPollOutcomeSuccess, 125 * time.Millisecond},
		{"http-type", DataLayerPollOutcomeError, 500 * time.Millisecond},
		{"http-type", DataLayerPollOutcomeTimeout, time.Second},
		{"dcgm-type", DataLayerPollOutcomeSuccess, 2 * time.Second},
	}
	for _, p := range polls {
		RecordDataLayerPoll(p.sourceType, p.outcome, p.duration)
	}

	for _, tc := range []struct{ golden, family string }{
		{"llm_d_datalayer_polls_total_metric", "llm_d_epp_datalayer_polls_total"},
		{"llm_d_datalayer_poll_duration_seconds_metric", "llm_d_epp_datalayer_poll_duration_seconds"},
	} {
		t.Run(tc.family, func(t *testing.T) {
			want, err := openGoldenFile(tc.golden)
			require.NoError(t, err)
			defer want.Close()
			require.NoError(t, promtestutil.GatherAndCompare(metrics.Registry, want, tc.family))
		})
	}

	Reset()
	require.Zero(t, promtestutil.CollectAndCount(LlmdDataLayerPollsTotal))
	require.Zero(t, promtestutil.CollectAndCount(LlmdDataLayerPollDuration))
}

// TestInitDataLayerPollMetrics confirms every outcome series and the histogram
// exist at zero after init, that init is idempotent, and that a later poll
// increments the pre-existing series rather than creating one.
func TestInitDataLayerPollMetrics(t *testing.T) {
	Register()
	t.Cleanup(Reset)
	Reset()

	InitDataLayerPollMetrics("http-type")
	InitDataLayerPollMetrics("http-type")

	want := `
# HELP llm_d_epp_datalayer_polls_total [ALPHA] Data-source polls per source type and outcome.
# TYPE llm_d_epp_datalayer_polls_total counter
llm_d_epp_datalayer_polls_total{outcome="error",source_type="http-type"} 0
llm_d_epp_datalayer_polls_total{outcome="success",source_type="http-type"} 0
llm_d_epp_datalayer_polls_total{outcome="timeout",source_type="http-type"} 0
`
	require.NoError(t, promtestutil.GatherAndCompare(metrics.Registry, strings.NewReader(want), "llm_d_epp_datalayer_polls_total"))
	require.Equal(t, 1, promtestutil.CollectAndCount(LlmdDataLayerPollDuration), "one histogram series per source type")
	families, err := metrics.Registry.Gather()
	require.NoError(t, err)
	for _, f := range families {
		if f.GetName() == "llm_d_epp_datalayer_poll_duration_seconds" {
			require.Len(t, f.GetMetric(), 1)
			require.Zero(t, f.GetMetric()[0].GetHistogram().GetSampleCount(), "histogram exists with no observations")
		}
	}

	RecordDataLayerPoll("http-type", DataLayerPollOutcomeTimeout, time.Second)
	require.Equal(t, 3, promtestutil.CollectAndCount(LlmdDataLayerPollsTotal), "no new series after a poll")
	require.Equal(t, float64(1), promtestutil.ToFloat64(LlmdDataLayerPollsTotal.WithLabelValues("http-type", DataLayerPollOutcomeTimeout)))
}

// TestFlowControlWaitTotals: dispatched waits accumulate per outcome and priority, and Reset clears them.
func TestFlowControlWaitTotals(t *testing.T) {
	Reset()
	t.Cleanup(Reset)
	ctx := context.Background()
	before := time.Now()
	RecordFlowControlRequestQueueDuration(ctx, "f", "60", "Dispatched", "pool", "m", "m", 2*time.Second)
	RecordFlowControlRequestQueueDuration(ctx, "g", "60", "Dispatched", "pool", "m", "m", 4*time.Second)
	RecordFlowControlRequestQueueDuration(ctx, "f", "60", "EvictedTTL", "pool", "m", "m", time.Second)
	RecordFlowControlRequestQueueDuration(ctx, "f", "x", "Dispatched", "pool", "m", "m", time.Second)

	got := FlowControlWaitTotalsByPriority("Dispatched")
	require.Len(t, got, 1, "other outcomes and non-numeric priorities are not counted")
	require.InDelta(t, 6, got[60].Sum, 1e-9)
	require.Equal(t, uint64(2), got[60].Count)
	require.False(t, got[60].Last.Before(before))
	require.True(t, FlowControlWaitTotalsByPriority("EvictedTTL")[60].Last.IsZero(), "only a dispatch sets Last")

	Reset()
	require.Empty(t, FlowControlWaitTotalsByPriority("Dispatched"))
}

// TestFlowControlReplicasGauges: Record sets the three gauges of a band and Delete removes only that band's.
func TestFlowControlReplicasGauges(t *testing.T) {
	Reset()
	t.Cleanup(Reset)
	RecordFlowControlReplicas("60", "pool", 7, 2.5, 100)
	RecordFlowControlReplicas("0", "pool", 1, 0, 0)
	DeleteFlowControlReplicas("0", "pool")

	for gauge, want := range map[*prometheus.GaugeVec]float64{
		llmdFlowControlReplicasQueueSize: 7, llmdFlowControlReplicasRecentWait: 2.5, llmdFlowControlReplicasLastDispatch: 100,
	} {
		require.Equal(t, 1, promtestutil.CollectAndCount(gauge), "only band 60 is left")
		require.Equal(t, want, promtestutil.ToFloat64(gauge.WithLabelValues("60", "pool")))
	}
}

func TestDeleteSchedulerAttemptsEndpoint_EmptyLabelsKeepSharedSeries(t *testing.T) {
	Register()
	Reset()
	RecordSchedulerAttempt(errors.New("no endpoints"), "modelA", nil)
	RecordSchedulerAttempt(nil, "modelB", nil)

	DeleteSchedulerAttemptsEndpoint("", "", "")

	require.Equal(t, 2, promtestutil.CollectAndCount(llmdSchedulerAttemptsTotal))
}

// TestFlowControlOldestQueuedRequestAge: Record sets a band's gauge in seconds, Delete removes only that band's, and
// Reset removes the rest.
func TestFlowControlOldestQueuedRequestAge(t *testing.T) {
	Reset()
	t.Cleanup(Reset)
	RecordFlowControlOldestQueuedRequestAge("60", "pool", 1500*time.Millisecond)
	RecordFlowControlOldestQueuedRequestAge("0", "pool", time.Second)
	DeleteFlowControlOldestQueuedRequestAge("0", "pool")

	require.Equal(t, 1, promtestutil.CollectAndCount(llmdFlowControlOldestQueuedRequestAge), "only band 60 is left")
	require.Equal(t, 1.5, promtestutil.ToFloat64(llmdFlowControlOldestQueuedRequestAge.WithLabelValues("60", "pool")))

	Reset()
	require.Zero(t, promtestutil.CollectAndCount(llmdFlowControlOldestQueuedRequestAge))
}

func TestFlowControlRunAheadMetrics(t *testing.T) {
	Register()
	Reset()
	t.Cleanup(Reset)

	RecordFlowControlRunAheadState("pool-a", "decode", 4, 8, 2.5, false)
	IncFlowControlRunAheadAdjustment("pool-a", "decode", "rate_target")
	IncFlowControlRunAheadAdjustment("pool-a", "decode", "rate_target")
	RecordFlowControlRunAheadState("pool-b", "decode", 2, 2, 0.0, true)
	IncFlowControlRunAheadAdjustment("pool-b", "decode", "degraded_static")

	families, err := metrics.Registry.Gather()
	require.NoError(t, err)
	gathered := make(map[string]bool, len(families))
	for _, fam := range families {
		gathered[fam.GetName()] = true
	}
	for _, name := range []string{
		"llm_d_epp_flow_control_run_ahead_limit",
		"llm_d_epp_flow_control_run_ahead_littles_law_cap",
		"llm_d_epp_flow_control_run_ahead_decode_rate_per_second",
		"llm_d_epp_flow_control_run_ahead_adjustments_total",
		"llm_d_epp_flow_control_run_ahead_degraded",
	} {
		require.True(t, gathered[name], "metric %s not gathered", name)
	}

	require.Equal(t, 4.0, promtestutil.ToFloat64(llmdFlowControlRunAheadLimit.WithLabelValues("pool-a", "decode")))
	require.Equal(t, 8.0, promtestutil.ToFloat64(llmdFlowControlRunAheadLittlesLawCap.WithLabelValues("pool-a", "decode")))
	require.Equal(t, 2.5, promtestutil.ToFloat64(llmdFlowControlRunAheadDecodeRate.WithLabelValues("pool-a", "decode")))
	require.Equal(t, 0.0, promtestutil.ToFloat64(llmdFlowControlRunAheadDegraded.WithLabelValues("pool-a", "decode")))
	require.Equal(t, 2.0, promtestutil.ToFloat64(llmdFlowControlRunAheadAdjustmentsTotal.WithLabelValues("pool-a", "decode", "rate_target")))
	require.Equal(t, 1.0, promtestutil.ToFloat64(llmdFlowControlRunAheadDegraded.WithLabelValues("pool-b", "decode")))

	RecordFlowControlRunAheadState("pool-a", "decode", 4, 8, math.NaN(), false)
	require.Equal(t, 2.5, promtestutil.ToFloat64(llmdFlowControlRunAheadDecodeRate.WithLabelValues("pool-a", "decode")),
		"non-finite decode rate must not overwrite the last valid sample")

	DeleteFlowControlRunAheadSeries("pool-a", "decode")
	for _, gauge := range []*prometheus.GaugeVec{
		llmdFlowControlRunAheadLimit,
		llmdFlowControlRunAheadLittlesLawCap,
		llmdFlowControlRunAheadDecodeRate,
		llmdFlowControlRunAheadDegraded,
	} {
		require.Equal(t, 1, promtestutil.CollectAndCount(gauge))
	}
	require.Equal(t, 1, promtestutil.CollectAndCount(llmdFlowControlRunAheadAdjustmentsTotal))
}

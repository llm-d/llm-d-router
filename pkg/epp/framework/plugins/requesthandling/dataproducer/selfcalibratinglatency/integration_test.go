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

package selfcalibratinglatency_test

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/prometheus/common/expfmt"
	"github.com/prometheus/common/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	k8stypes "k8s.io/apimachinery/pkg/types"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	extractormetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/selfcalibratinglatency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/sloheadroomtier"
	latencyscorer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/latency"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

// TestEndToEndSGLangLoadsToSLOFilterAndLatencyScorer wires the full upstream
// pipeline using core-metrics-extractor overriding name="sglang" for
// /v1/loads?format=prometheus (all gauges, matching upstream SGLang v1_loads.py),
// drives multi-tick online self-calibration under synctest using production
// defaults, and routes through slo-headroom-tier-filter and latency-scorer.
func TestEndToEndSGLangLoadsToSLOFilterAndLatencyScorer(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx := t.Context()

		extCfg := json.RawMessage(`{
			"defaultEngine": "sglang",
			"engineConfigs": [{
				"name": "sglang",
				"queuedRequestsSpec": "sglang_num_waiting_reqs",
				"runningRequestsSpec": "sglang_num_running_reqs",
				"kvUsageSpec": "sglang_token_usage",
				"rankLabelName": "dp_rank",
				"customMetrics": [
					{"attributeKey": "prefill_waiting_uncached_tokens", "metricSpec": "sglang_num_waiting_uncached_tokens", "aggregation": "sum", "optional": true},
					{"attributeKey": "prefill_uncached_tokens_total", "metricSpec": "sglang_total_prefill_uncached_tokens", "aggregation": "sum", "optional": true},
					{"attributeKey": "prefill_busy_us_total", "metricSpec": "sglang_total_prefill_busy_us", "aggregation": "sum", "optional": true}
				]
			}]
		}`)
		extPlugin, err := extractormetrics.CoreMetricsExtractorFactory("core-metrics", fwkplugin.StrictDecoder(extCfg), nil)
		require.NoError(t, err)
		extractor := extPlugin.(*extractormetrics.Extractor)

		parser := expfmt.NewTextParser(model.LegacyValidation)
		extractText := func(ep fwkdl.Endpoint, body string) {
			t.Helper()
			families, parseErr := parser.TextToMetricFamilies(strings.NewReader(body))
			require.NoError(t, parseErr)
			require.NoError(t, extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
				Payload:  families,
				Endpoint: ep,
			}))
		}

		epFast := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:      k8stypes.NamespacedName{Namespace: "default", Name: "prefill-fast"},
			Address: "10.0.0.1:8000",
			Labels: map[string]string{
				extractormetrics.DefaultEngineTypeLabelKey: "sglang",
				bylabel.RoleLabel:                          bylabel.RolePrefill,
			},
		}, nil)
		epBusy := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:      k8stypes.NamespacedName{Namespace: "default", Name: "prefill-busy"},
			Address: "10.0.0.2:8000",
			Labels: map[string]string{
				extractormetrics.DefaultEngineTypeLabelKey: "sglang",
				bylabel.RoleLabel:                          bylabel.RolePrefill,
			},
		}, nil)

		const producerName = "self-calibrating-latency"
		producer, err := selfcalibratinglatency.NewProducer(ctx, producerName, selfcalibratinglatency.Config{
			InitialPrefillThroughputTokPerSec: 10000,
			ThroughputSafetyFactor:            1.0,
		})
		require.NoError(t, err)
		require.NoError(t, producer.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epFast}))
		require.NoError(t, producer.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epBusy}))

		// Drive 6 scrapes (5 deltas = default minSamplesForCalibration) so both pods
		// self-calibrate to 20,000 tok/s (distinct from the 10,000 tok/s prior).
		for i := 0; i < 6; i++ {
			if i > 0 {
				time.Sleep(100 * time.Millisecond)
			}
			tok := 100000 + i*20000
			busy := 5000000 + i*1000000
			extractText(epFast, fmt.Sprintf(`
# TYPE sglang_num_waiting_reqs gauge
sglang_num_waiting_reqs{dp_rank="0"} 0
# TYPE sglang_num_running_reqs gauge
sglang_num_running_reqs{dp_rank="0"} 1
# TYPE sglang_token_usage gauge
sglang_token_usage{dp_rank="0"} 0.2
# TYPE sglang_num_waiting_uncached_tokens gauge
sglang_num_waiting_uncached_tokens{dp_rank="0"} 512
# TYPE sglang_total_prefill_uncached_tokens gauge
sglang_total_prefill_uncached_tokens{dp_rank="0"} %d
# TYPE sglang_total_prefill_busy_us gauge
sglang_total_prefill_busy_us{dp_rank="0"} %d
`, tok, busy))
			extractText(epBusy, fmt.Sprintf(`
# TYPE sglang_num_waiting_reqs gauge
sglang_num_waiting_reqs{dp_rank="0"} 6
# TYPE sglang_num_running_reqs gauge
sglang_num_running_reqs{dp_rank="0"} 2
# TYPE sglang_token_usage gauge
sglang_token_usage{dp_rank="0"} 0.7
# TYPE sglang_num_waiting_uncached_tokens gauge
sglang_num_waiting_uncached_tokens{dp_rank="0"} 25000
# TYPE sglang_total_prefill_uncached_tokens gauge
sglang_total_prefill_uncached_tokens{dp_rank="0"} %d
# TYPE sglang_total_prefill_busy_us gauge
sglang_total_prefill_busy_us{dp_rank="0"} %d
`, tok, busy))
			producer.CalibrateOnce()
		}

		rawDump, err := producer.DumpState()
		require.NoError(t, err)
		assert.Contains(t, string(rawDump), `"fleetThroughputTokPerSec":20000`)

		filterPlugin, err := sloheadroomtier.Factory(
			"slo-tier",
			fwkplugin.StrictDecoder(json.RawMessage(`{"epsilonExploreNeg":0,"latencyPredictionInfoProducerName":"self-calibrating-latency"}`)),
			nil,
		)
		require.NoError(t, err)
		tierFilter := filterPlugin.(fwksched.Filter)

		scorerPlugin, err := latencyscorer.Factory(
			"lat-scorer",
			fwkplugin.StrictDecoder(json.RawMessage(`{"ttftWeight":1.0,"tpotWeight":0.0,"headroomSelectionStrategy":"most","latencyPredictionInfoProducerName":"self-calibrating-latency"}`)),
			nil,
		)
		require.NoError(t, err)
		latScorer := scorerPlugin.(fwksched.Scorer)

		ids := make([]uint32, 1024)
		req := &fwksched.InferenceRequest{
			RequestID: "e2e-req-1",
			Headers:   map[string]string{metadata.TTFTSLOHeaderKey: "500"},
			Body: &fwkrequest.InferenceRequestBody{
				TokenizedRequest: fwkrequest.NewTokenizedRequest([][]uint32{ids}),
			},
		}

		schedFast := fwksched.NewEndpoint(epFast.GetMetadata(), epFast.GetMetrics(), epFast.GetAttributes())
		schedBusy := fwksched.NewEndpoint(epBusy.GetMetadata(), epBusy.GetMetrics(), epBusy.GetAttributes())
		candidates := []fwksched.Endpoint{schedFast, schedBusy}
		require.NoError(t, producer.Produce(ctx, req, candidates))

		kept := tierFilter.Filter(ctx, req, candidates)
		require.Len(t, kept, 1)
		assert.Equal(t, "prefill-fast", kept[0].GetMetadata().ID.Name)

		scores := latScorer.Score(ctx, req, candidates)
		assert.Greater(t, scores[schedFast], scores[schedBusy])
	})
}

// TestEndToEndVLLMMetricsWithInFlightComplement verifies the vLLM /metrics path
// end to end: multi-tick C_max + R_req + avgUncachedPerReq calibration from
// prompt/cached counters and untyped _count (without parsing histogram buckets)
// plus InFlightLoad blind-window complement.
func TestEndToEndVLLMMetricsWithInFlightComplement(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx := t.Context()

		extCfg := json.RawMessage(`{
			"defaultEngine": "vllm",
			"engineConfigs": [{
				"name": "vllm",
				"queuedRequestsSpec": "vllm:num_requests_waiting",
				"runningRequestsSpec": "vllm:num_requests_running",
				"kvUsageSpec": "vllm:kv_cache_usage_perc",
				"rankLabelName": "engine",
				"customMetrics": [
					{"attributeKey": "prefill_prompt_tokens_total", "metricSpec": "vllm:prompt_tokens_total", "aggregation": "sum", "optional": true},
					{"attributeKey": "prefill_cached_prompt_tokens_total", "metricSpec": "vllm:prompt_tokens_cached_total", "aggregation": "sum", "optional": true},
					{"attributeKey": "prefill_completed_requests_total", "metricSpec": "vllm:time_to_first_token_seconds_count", "aggregation": "sum", "optional": true}
				]
			}]
		}`)
		extPlugin, err := extractormetrics.CoreMetricsExtractorFactory("core-metrics", fwkplugin.StrictDecoder(extCfg), nil)
		require.NoError(t, err)
		extractor := extPlugin.(*extractormetrics.Extractor)

		parser := expfmt.NewTextParser(model.LegacyValidation)
		epLight := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:      k8stypes.NamespacedName{Namespace: "default", Name: "vllm-light"},
			Address: "10.0.1.1:8000",
		}, nil)
		epInFlightBusy := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:      k8stypes.NamespacedName{Namespace: "default", Name: "vllm-inflight-busy"},
			Address: "10.0.1.2:8000",
		}, nil)

		producer, err := selfcalibratinglatency.NewProducer(ctx, "scl-vllm", selfcalibratinglatency.Config{
			InitialPrefillThroughputTokPerSec: 10000,
			ThroughputSafetyFactor:            1.0,
			DefaultSLOTTFT:                    &metav1.Duration{Duration: 500 * time.Millisecond},
			InFlightBlindWindowWeight:         1.0,
		})
		require.NoError(t, err)
		require.NoError(t, producer.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epLight}))
		require.NoError(t, producer.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epInFlightBusy}))

		// Drive 6 saturated scrapes (waiting >= 1) at 1s virtual intervals:
		// +25,000 prompt - +5,000 cached = 20,000 tok/s, +10 completed reqs/s.
		for i := 0; i < 6; i++ {
			if i > 0 {
				time.Sleep(time.Second)
			}
			body := fmt.Sprintf(`
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{model_name="m"} 2
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="m"} 1
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{model_name="m"} 0.25
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{model_name="m"} %d
# TYPE vllm:prompt_tokens_cached_total counter
vllm:prompt_tokens_cached_total{model_name="m"} %d
vllm:time_to_first_token_seconds_count{model_name="m"} %d
`, 64000+i*25000, 16000+i*5000, 12+i*10)
			for _, ep := range []fwkdl.Endpoint{epLight, epInFlightBusy} {
				families, parseErr := parser.TextToMetricFamilies(strings.NewReader(body))
				require.NoError(t, parseErr)
				require.NoError(t, extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
					Payload:  families,
					Endpoint: ep,
				}))
			}
			producer.CalibrateOnce()
		}

		// Transition both pods back to idle (waiting = 0) before testing
		// blind-window InFlightLoad differentiation on Produce.
		idleBody := fmt.Sprintf(`
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{model_name="m"} 0
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="m"} 1
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{model_name="m"} 0.25
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{model_name="m"} %d
# TYPE vllm:prompt_tokens_cached_total counter
vllm:prompt_tokens_cached_total{model_name="m"} %d
vllm:time_to_first_token_seconds_count{model_name="m"} %d
`, 64000+5*25000, 16000+5*5000, 12+5*10)
		for _, ep := range []fwkdl.Endpoint{epLight, epInFlightBusy} {
			families, parseErr := parser.TextToMetricFamilies(strings.NewReader(idleBody))
			require.NoError(t, parseErr)
			require.NoError(t, extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
				Payload:  families,
				Endpoint: ep,
			}))
		}

		rawDump, err := producer.DumpState()
		require.NoError(t, err)
		assert.Contains(t, string(rawDump), `"fleetThroughputTokPerSec":20000`)
		assert.Contains(t, string(rawDump), `"fleetRequestRatePerSec":10`)

		schedLight := fwksched.NewEndpoint(epLight.GetMetadata(), epLight.GetMetrics(), epLight.GetAttributes())
		schedBusy := fwksched.NewEndpoint(epInFlightBusy.GetMetadata(), epInFlightBusy.GetMetrics(), epInFlightBusy.GetAttributes())
		// At calibrated 20,000 tok/s, 12,000 in-flight tokens + 1,000 prompt tokens = 650ms + 50ms = 700ms > 500ms SLO.
		fwkdl.NewSlot[*attrconcurrency.InFlightLoad](attrconcurrency.InFlightLoadDataKey).Put(schedBusy, &attrconcurrency.InFlightLoad{
			Tokens:   12000,
			Requests: 3,
		})

		filterPlugin, err := sloheadroomtier.Factory(
			"slo-tier",
			fwkplugin.StrictDecoder(json.RawMessage(`{"epsilonExploreNeg":0,"latencyPredictionInfoProducerName":"scl-vllm"}`)),
			nil,
		)
		require.NoError(t, err)
		tierFilter := filterPlugin.(fwksched.Filter)

		ids := make([]uint32, 1000)
		req := &fwksched.InferenceRequest{
			RequestID: "e2e-vllm-1",
			Body: &fwkrequest.InferenceRequestBody{
				TokenizedRequest: fwkrequest.NewTokenizedRequest([][]uint32{ids}),
			},
		}

		candidates := []fwksched.Endpoint{schedLight, schedBusy}
		require.NoError(t, producer.Produce(ctx, req, candidates))

		kept := tierFilter.Filter(ctx, req, candidates)
		require.Len(t, kept, 1)
		assert.Equal(t, "vllm-light", kept[0].GetMetadata().ID.Name)
	})
}

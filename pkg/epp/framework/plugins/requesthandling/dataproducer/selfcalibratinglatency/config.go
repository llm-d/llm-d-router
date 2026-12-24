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

package selfcalibratinglatency

import (
	"fmt"
	"math"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

// Default custom scalar attribute keys read from Endpoint.GetMetrics().CustomScalarSample.
// Operators can override any key through Config.MetricAttributeKeys to bind
// custom engineConfigs entries without modifying Go code.
const (
	DefaultWaitingUncachedTokensKey      = "prefill_waiting_uncached_tokens"
	DefaultUnreceivedUncachedTokensKey   = "prefill_unreceived_uncached_tokens" //#nosec G101 -- metric key name, not a credential
	DefaultUncachedTokensTotalKey        = "prefill_uncached_tokens_total"      //#nosec G101 -- metric key name, not a credential
	DefaultBusyMicrosTotalKey            = "prefill_busy_us_total"
	DefaultRealtimeComputeTokensTotalKey = "prefill_realtime_compute_tokens_total"
	DefaultPromptTokensTotalKey          = "prefill_prompt_tokens_total"        //#nosec G101 -- metric key name, not a credential
	DefaultCachedPromptTokensTotalKey    = "prefill_cached_prompt_tokens_total" //#nosec G101 -- metric key name, not a credential
	DefaultCompletedRequestsTotalKey     = "prefill_completed_requests_total"
)

// Internal algorithm defaults kept package-private at Alpha stability to avoid
// exposing low-level tuning knobs until operator feedback warrants promoting them.
const (
	defaultCalibrationInterval        = 500 * time.Millisecond
	defaultMaxTelemetryAge            = 10 * time.Second
	defaultInitialThroughputTokPerSec = 10000.0
	defaultMinThroughputTokPerSec     = 500.0
	defaultMinRequestRatePerSec       = 0.5
	defaultInitialFixedOverheadMs     = 50.0
	defaultMinFixedOverheadMs         = 10.0
	defaultMaxFixedOverheadMs         = 2000.0
	defaultThroughputSafetyFactor     = 0.90
	defaultBootstrapSaturatedThresh   = 4
	defaultKVCacheStarvationThresh    = 0.95
	defaultCalibrationWindowSize      = 60
	defaultMinSamplesForCalibration   = 5
	defaultFixedOverheadEMAAlpha      = 0.15
	defaultInFlightBlindWindowWeight  = 0.0
	defaultAvgUncachedTokensPerReq    = 2048.0
)

// MetricAttributeKeys configures the custom scalar attribute keys read from
// Endpoint.GetMetrics().CustomScalarSample(key). Empty fields fall back to the
// corresponding Default*Key constants.
type MetricAttributeKeys struct {
	// WaitingUncachedTokens names the exact waiting uncached prompt tokens gauge
	// (for example SGLang /v1/loads sglang_num_waiting_uncached_tokens).
	WaitingUncachedTokens string `json:"waitingUncachedTokens,omitempty"`
	// UnreceivedUncachedTokens names the unreceived uncached prompt tokens gauge
	// (for example SGLang /v1/loads sglang_num_unreceived_uncached_tokens).
	UnreceivedUncachedTokens string `json:"unreceivedUncachedTokens,omitempty"`
	// UncachedTokensTotal names the cumulative uncached prefill tokens counter
	// paired with BusyMicrosTotal (for example sglang_total_prefill_uncached_tokens).
	UncachedTokensTotal string `json:"uncachedTokensTotal,omitempty"`
	// BusyMicrosTotal names the cumulative prefill busy time in microseconds
	// (for example sglang_total_prefill_busy_us).
	BusyMicrosTotal string `json:"busyMicrosTotal,omitempty"`
	// RealtimeComputeTokensTotal names the cumulative real-time uncached prefill
	// compute tokens counter (for example sglang:realtime_tokens_total{mode="prefill_compute"}).
	RealtimeComputeTokensTotal string `json:"realtimeComputeTokensTotal,omitempty"`
	// PromptTokensTotal names the cumulative prompt tokens counter
	// (for example vllm:prompt_tokens_total).
	PromptTokensTotal string `json:"promptTokensTotal,omitempty"`
	// CachedPromptTokensTotal names the cumulative cached prompt tokens counter
	// (for example vllm:prompt_tokens_cached_total).
	CachedPromptTokensTotal string `json:"cachedPromptTokensTotal,omitempty"`
	// CompletedRequestsTotal names a monotonic prefill completion (departure /
	// first-token) counter used for R_req and avgUncachedPerReq calibration
	// (for example vllm:time_to_first_token_seconds_count). Do not bind an
	// ingress arrival counter such as sglang_total_received_reqs, which inflates
	// R_req during queueing bursts.
	CompletedRequestsTotal string `json:"completedRequestsTotal,omitempty"`
	// BootstrapQueueRequests names the disaggregated prefill bootstrap queue gauge
	// used for anti-dilution guarding (default: sglang_prefill_bootstrap_queue_reqs).
	BootstrapQueueRequests string `json:"bootstrapQueueRequests,omitempty"`
}

func (k MetricAttributeKeys) withDefaults() MetricAttributeKeys {
	if k.WaitingUncachedTokens == "" {
		k.WaitingUncachedTokens = DefaultWaitingUncachedTokensKey
	}
	if k.UnreceivedUncachedTokens == "" {
		k.UnreceivedUncachedTokens = DefaultUnreceivedUncachedTokensKey
	}
	if k.UncachedTokensTotal == "" {
		k.UncachedTokensTotal = DefaultUncachedTokensTotalKey
	}
	if k.BusyMicrosTotal == "" {
		k.BusyMicrosTotal = DefaultBusyMicrosTotalKey
	}
	if k.RealtimeComputeTokensTotal == "" {
		k.RealtimeComputeTokensTotal = DefaultRealtimeComputeTokensTotalKey
	}
	if k.PromptTokensTotal == "" {
		k.PromptTokensTotal = DefaultPromptTokensTotalKey
	}
	if k.CachedPromptTokensTotal == "" {
		k.CachedPromptTokensTotal = DefaultCachedPromptTokensTotalKey
	}
	if k.CompletedRequestsTotal == "" {
		k.CompletedRequestsTotal = DefaultCompletedRequestsTotalKey
	}
	if k.BootstrapQueueRequests == "" {
		k.BootstrapQueueRequests = attrmetrics.SGLangPrefillBootstrapQueueReqsKey
	}
	return k
}

// Config controls self-calibrating-latency-producer. All duration fields accept
// standard Kubernetes Duration strings (for example "500ms" or "10s").
type Config struct {
	// PrefixMatchInfoProducerName selects which prefix-cache producer's
	// PrefixCacheMatchInfo attribute to read for cached prompt token discount.
	// Empty defaults to approx-prefix-cache-producer.
	PrefixMatchInfoProducerName string `json:"prefixMatchInfoProducerName,omitempty"`

	// InFlightLoadProducerName selects which inflight-load-producer's
	// InFlightLoad attribute to read when InFlightBlindWindowWeight > 0.
	// Empty defaults to inflight-load-producer.
	InFlightLoadProducerName string `json:"inFlightLoadProducerName,omitempty"`

	// LoadSnapshotProducerName selects which load-snapshot-source instance's
	// pushed LoadSnapshot attribute to prefer when fresh. Empty defaults to
	// load-snapshot-source. When absent or expired past stalenessTTL, telemetry
	// falls back automatically to Endpoint.GetMetrics().
	LoadSnapshotProducerName string `json:"loadSnapshotProducerName,omitempty"`

	// MetricAttributeKeys overrides the custom scalar attribute keys read from
	// core-metrics-extractor's CustomScalarSample map.
	MetricAttributeKeys MetricAttributeKeys `json:"metricAttributeKeys,omitempty"`

	// DefaultSLOTTFT is the optional fallback TTFT SLO used when a request does
	// not carry the x-llm-d-slo-ttft-ms header. When unset or zero, requests
	// without an SLO header receive negative headroom (-predictedTTFTMs),
	// preserving relative ordering in latency-scorer.
	DefaultSLOTTFT *metav1.Duration `json:"defaultSLOTTFT,omitempty"`

	// CalibrationInterval controls how often the background calibrator refreshes
	// per-endpoint and fleet-wide throughput snapshots. Default: 500ms.
	CalibrationInterval *metav1.Duration `json:"calibrationInterval,omitempty"`

	// MaxTelemetryAge bounds how old a scraped telemetry sample may be before it
	// is ignored for calibration and prediction. Default: 10s.
	MaxTelemetryAge *metav1.Duration `json:"maxTelemetryAge,omitempty"`

	// InitialPrefillThroughputTokPerSec is an optional cold-start prefill compute
	// throughput prior (tokens/sec) used before online samples calibrate the
	// fleet. Default: 10000.
	InitialPrefillThroughputTokPerSec float64 `json:"initialPrefillThroughputTokPerSec,omitempty"`

	// ThroughputSafetyFactor scales calibrated C_max and R_req down to
	// conservative effective service rates to absorb variance. Must be in (0, 1].
	// Default: 0.90.
	ThroughputSafetyFactor float64 `json:"throughputSafetyFactor,omitempty"`

	// InFlightBlindWindowWeight optionally scales InFlightLoad.Tokens as a
	// uniform blind-window complement across engines (taking
	// max(decayedEngineBacklog, inFlightLoad.Tokens * weight)). Range [0, 1].
	// Default: 0 (disabled; recommended for frequent /v1/loads scrapes). Enable
	// (for example 1.0) for slow scrape intervals or engines such as vLLM
	// /metrics that do not expose waiting uncached prompt tokens, with
	// inflight-load-producer kept at its default addEstimatedOutputTokens: false.
	InFlightBlindWindowWeight float64 `json:"inFlightBlindWindowWeight,omitempty"`

	// EndpointRoleLabel is the pod label key inspected to identify Decode-only
	// disaggregated endpoints, which are skipped because TTFT prefill compute
	// occurs on Prefill or aggregated endpoints. Default: llm-d.ai/role.
	EndpointRoleLabel string `json:"endpointRoleLabel,omitempty"`
}

type resolvedConfig struct {
	prefixMatchInfoProducerName string
	inFlightLoadProducerName    string
	loadSnapshotProducerName    string
	keys                        MetricAttributeKeys
	defaultSLOTTFTMs            float64
	hasDefaultSLOTTFT           bool
	calibrationInterval         time.Duration
	maxTelemetryAge             time.Duration
	initialThroughputTokPerSec  float64
	minThroughputTokPerSec      float64
	minRequestRatePerSec        float64
	initialFixedOverheadMs      float64
	minFixedOverheadMs          float64
	maxFixedOverheadMs          float64
	throughputSafetyFactor      float64
	bootstrapSaturatedThreshold int
	kvCacheStarvationThreshold  float64
	calibrationWindowSize       int
	minSamplesForCalibration    int
	fixedOverheadEMAAlpha       float64
	inFlightBlindWindowWeight   float64
	endpointRoleLabel           string
}

func (c Config) resolve() (resolvedConfig, error) {
	out := resolvedConfig{
		prefixMatchInfoProducerName: c.PrefixMatchInfoProducerName,
		inFlightLoadProducerName:    c.InFlightLoadProducerName,
		loadSnapshotProducerName:    c.LoadSnapshotProducerName,
		keys:                        c.MetricAttributeKeys.withDefaults(),
		calibrationInterval:         defaultCalibrationInterval,
		maxTelemetryAge:             defaultMaxTelemetryAge,
		initialThroughputTokPerSec:  c.InitialPrefillThroughputTokPerSec,
		minThroughputTokPerSec:      defaultMinThroughputTokPerSec,
		minRequestRatePerSec:        defaultMinRequestRatePerSec,
		initialFixedOverheadMs:      defaultInitialFixedOverheadMs,
		minFixedOverheadMs:          defaultMinFixedOverheadMs,
		maxFixedOverheadMs:          defaultMaxFixedOverheadMs,
		throughputSafetyFactor:      c.ThroughputSafetyFactor,
		bootstrapSaturatedThreshold: defaultBootstrapSaturatedThresh,
		kvCacheStarvationThreshold:  defaultKVCacheStarvationThresh,
		calibrationWindowSize:       defaultCalibrationWindowSize,
		minSamplesForCalibration:    defaultMinSamplesForCalibration,
		fixedOverheadEMAAlpha:       defaultFixedOverheadEMAAlpha,
		inFlightBlindWindowWeight:   defaultInFlightBlindWindowWeight,
		endpointRoleLabel:           c.EndpointRoleLabel,
	}

	if c.DefaultSLOTTFT != nil {
		if c.DefaultSLOTTFT.Duration < 0 {
			return out, fmt.Errorf("defaultSLOTTFT must be >= 0, got %v", c.DefaultSLOTTFT.Duration)
		}
		if c.DefaultSLOTTFT.Duration > 0 {
			out.defaultSLOTTFTMs = float64(c.DefaultSLOTTFT.Duration) / float64(time.Millisecond)
			out.hasDefaultSLOTTFT = true
		}
	}
	if c.CalibrationInterval != nil {
		if c.CalibrationInterval.Duration <= 0 {
			return out, fmt.Errorf("calibrationInterval must be > 0, got %v", c.CalibrationInterval.Duration)
		}
		out.calibrationInterval = c.CalibrationInterval.Duration
	}
	if c.MaxTelemetryAge != nil {
		if c.MaxTelemetryAge.Duration <= 0 {
			return out, fmt.Errorf("maxTelemetryAge must be > 0, got %v", c.MaxTelemetryAge.Duration)
		}
		out.maxTelemetryAge = c.MaxTelemetryAge.Duration
	}

	if out.initialThroughputTokPerSec == 0 {
		out.initialThroughputTokPerSec = defaultInitialThroughputTokPerSec
	}
	if !isFinitePositive(out.initialThroughputTokPerSec) {
		return out, fmt.Errorf("initialPrefillThroughputTokPerSec must be finite and > 0, got %v", out.initialThroughputTokPerSec)
	}
	if out.initialThroughputTokPerSec < out.minThroughputTokPerSec {
		return out, fmt.Errorf("initialPrefillThroughputTokPerSec (%v) must be >= %v",
			out.initialThroughputTokPerSec, out.minThroughputTokPerSec)
	}

	if out.throughputSafetyFactor == 0 {
		out.throughputSafetyFactor = defaultThroughputSafetyFactor
	}
	if !isFinitePositive(out.throughputSafetyFactor) || out.throughputSafetyFactor > 1.0 {
		return out, fmt.Errorf("throughputSafetyFactor must be in (0, 1], got %v", out.throughputSafetyFactor)
	}

	if w := c.InFlightBlindWindowWeight; w != 0 {
		if math.IsNaN(w) || math.IsInf(w, 0) || w < 0 || w > 1.0 {
			return out, fmt.Errorf("inFlightBlindWindowWeight must be in [0, 1], got %v", w)
		}
		out.inFlightBlindWindowWeight = w
	}

	if out.endpointRoleLabel == "" {
		out.endpointRoleLabel = bylabel.RoleLabel
	}

	return out, nil
}

func isFinitePositive(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v > 0
}

func clampFloat(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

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

package predictiveautoscale

import (
	"fmt"
	"time"
)

// Config configures the predictive-autoscaler-producer plugin.
type Config struct {
	// PoolName labels exported metrics. Defaults to the plugin name when empty.
	PoolName string `json:"poolName,omitempty"`
	// Mode selects "colocated" (default) or "pd" (prefill/decode disaggregated).
	Mode string `json:"mode,omitempty"`
	// PrefixMatchInfoProducerName selects which prefix-cache producer's match info to read.
	PrefixMatchInfoProducerName string `json:"prefixMatchInfoProducerName,omitempty"`
	// InFlightLoadProducerName selects which inflight-load producer to read.
	InFlightLoadProducerName string `json:"inFlightLoadProducerName,omitempty"`

	// EvaluationInterval controls how often gauges are recomputed (e.g., "5s").
	EvaluationInterval string `json:"evaluationInterval,omitempty"`
	// DemandWindow is the trailing window for pre-admission arrival rate Lambda(t) (e.g., "20s").
	DemandWindow string `json:"demandWindow,omitempty"`
	// WorkloadWindow is the trailing window for prompt/output/latency moments (e.g., "120s").
	WorkloadWindow string `json:"workloadWindow,omitempty"`
	// PersistenceDuration requires raw excess demand to persist this long before
	// raising required_replicas (e.g., "65s"). Set "0s" to disable persistence filtering.
	PersistenceDuration string `json:"persistenceDuration,omitempty"`

	// MinReplicas and MaxReplicas bound exported required_replicas.
	MinReplicas int `json:"minReplicas,omitempty"`
	MaxReplicas int `json:"maxReplicas,omitempty"`

	// TargetTTFTSeconds and TargetTPOTSeconds are the SLO operating points.
	TargetTTFTSeconds float64 `json:"targetTTFTSeconds,omitempty"`
	TargetTPOTSeconds float64 `json:"targetTPOTSeconds,omitempty"`

	// HeadroomRPS is declared arrival-rate headroom H added to Lambda(t).
	HeadroomRPS float64 `json:"headroomRPS,omitempty"`
	// InitialEta is the utilization efficiency factor eta in (0, 1].
	InitialEta float64 `json:"initialEta,omitempty"`
	// MinEta and MaxEta bound online AIMD eta updates when EnableAIMDEta is true.
	MinEta        float64 `json:"minEta,omitempty"`
	MaxEta        float64 `json:"maxEta,omitempty"`
	EnableAIMDEta bool    `json:"enableAIMDEta,omitempty"`

	// Hardware capacity priors (calibrated in A0; refined online where enabled).
	// PeakPrefillThroughput is uncached prefill speed V_P in tokens/sec.
	PeakPrefillThroughput float64 `json:"peakPrefillThroughput,omitempty"`
	// PrefillBaseSeconds is fixed per-request prefill overhead t_pf_base.
	PrefillBaseSeconds float64 `json:"prefillBaseSeconds,omitempty"`
	// AttentionQuadCoeff is rho_attn in W_pf = u + rho_attn*(c*u + 0.5*u^2).
	AttentionQuadCoeff float64 `json:"attentionQuadCoeff,omitempty"`
	// PrefillFullness is batch packing gain in P/D prefill mode (default 1.0).
	PrefillFullness float64 `json:"prefillFullness,omitempty"`
	// OnlinePrefillCalibration enables EWMA refinement of effective V_P from low-load TTFT.
	OnlinePrefillCalibration bool `json:"onlinePrefillCalibration,omitempty"`

	// Decode three-wall capacity parameters.
	// MaxNumSeqs is the engine slot cap S_cfg.
	MaxNumSeqs int `json:"maxNumSeqs,omitempty"`
	// KVCacheTokenBudget is the fallback KV token capacity B_kv when vLLM does not report blocks.
	KVCacheTokenBudget float64 `json:"kvCacheTokenBudget,omitempty"`
	// KVReserveFraction is the growth reserve fraction G / B_kv (default 0.10).
	KVReserveFraction float64 `json:"kvReserveFraction,omitempty"`
	// SystemPrefixTokens is shared non-request KV budget c_sys.
	SystemPrefixTokens float64 `json:"systemPrefixTokens,omitempty"`
	// TPOTBaseSeconds, TPOTStepSlope, TPOTMemSlope define
	// TPOT(n, m_bar) = t_base + alpha_step*n + alpha_mem*n*m_bar.
	TPOTBaseSeconds float64 `json:"tpotBaseSeconds,omitempty"`
	TPOTStepSlope   float64 `json:"tpotStepSlope,omitempty"`
	TPOTMemSlope    float64 `json:"tpotMemSlope,omitempty"`
	// TransferBandwidthRPS caps per-replica P/D KV handoff rate when > 0.
	TransferBandwidthRPS float64 `json:"transferBandwidthRPS,omitempty"`

	// Workload fallback priors used before enough requests complete.
	DefaultPromptTokens float64 `json:"defaultPromptTokens,omitempty"`
	DefaultOutputTokens float64 `json:"defaultOutputTokens,omitempty"`
	DefaultOutputCV2    float64 `json:"defaultOutputCV2,omitempty"`

	// UncensoredResidency enables active-stream right-censoring correction.
	UncensoredResidency *bool `json:"uncensoredResidency,omitempty"`

	// Cold-replica warmup discount for newly added pods.
	WarmupDuration            string  `json:"warmupDuration,omitempty"`
	ColdReplicaCapacityFactor float64 `json:"coldReplicaCapacityFactor,omitempty"`

	// Prefill anti-windup in P/D mode.
	EnablePrefillAntiWindup       *bool   `json:"enablePrefillAntiWindup,omitempty"`
	DecodeKVBackpressureThreshold float64 `json:"decodeKVBackpressureThreshold,omitempty"`
	DecodeQueueBackpressureThresh float64 `json:"decodeQueueBackpressureThreshold,omitempty"`
	AntiWindupHeadroom            float64 `json:"antiWindupHeadroom,omitempty"`

	// Priority slicing: requests with priority >= CriticalPriorityThreshold (and not
	// explicitly marked sheddable) count toward scope="critical".
	CriticalPriorityThreshold int `json:"criticalPriorityThreshold,omitempty"`
	// PriorityHeader names an optional HTTP header carrying "critical" or "sheddable".
	PriorityHeader string `json:"priorityHeader,omitempty"`

	// UncachedTokenSource selects how uncached prompt tokens are estimated:
	// "approx" (default, 64-token approx-prefix-cache-producer), "vllm_exact"
	// (vLLM-measured 16-token block counters), or "blend" (weighted combination).
	UncachedTokenSource string `json:"uncachedTokenSource,omitempty"`
	// VLLMUncachedBlendWeight is the weight w in [0, 1] assigned to vLLM's exact
	// uncached fraction when UncachedTokenSource is "blend" (default 0.5).
	VLLMUncachedBlendWeight float64 `json:"vllmUncachedBlendWeight,omitempty"`
	// VLLMUncachedWindow is the trailing window for aggregating vLLM prompt/cache
	// counter deltas (default "60s").
	VLLMUncachedWindow string `json:"vllmUncachedWindow,omitempty"`
}

// DefaultConfig holds conservative production defaults.
func DefaultConfig() Config {
	t := true
	return Config{
		Mode:                          "colocated",
		EvaluationInterval:            "5s",
		DemandWindow:                  "20s",
		WorkloadWindow:                "120s",
		PersistenceDuration:           "65s",
		MinReplicas:                   1,
		MaxReplicas:                   16,
		TargetTTFTSeconds:             2.0,
		TargetTPOTSeconds:             0.08,
		HeadroomRPS:                   0.0,
		InitialEta:                    0.80,
		MinEta:                        0.50,
		MaxEta:                        0.95,
		EnableAIMDEta:                 false,
		PeakPrefillThroughput:         10000.0,
		PrefillBaseSeconds:            0.015,
		AttentionQuadCoeff:            0.0,
		PrefillFullness:               1.0,
		OnlinePrefillCalibration:      false,
		MaxNumSeqs:                    64,
		KVCacheTokenBudget:            65536.0,
		KVReserveFraction:             0.10,
		SystemPrefixTokens:            0.0,
		TPOTBaseSeconds:               0.015,
		TPOTStepSlope:                 0.001,
		TPOTMemSlope:                  1e-6,
		TransferBandwidthRPS:          0.0,
		DefaultPromptTokens:           512.0,
		DefaultOutputTokens:           128.0,
		DefaultOutputCV2:              0.25,
		UncensoredResidency:           &t,
		WarmupDuration:                "0s",
		ColdReplicaCapacityFactor:     0.5,
		EnablePrefillAntiWindup:       &t,
		DecodeKVBackpressureThreshold: 0.85,
		DecodeQueueBackpressureThresh: 4.0,
		AntiWindupHeadroom:            1.15,
		CriticalPriorityThreshold:     0,
		PriorityHeader:                "x-llm-d-priority",
		UncachedTokenSource:           "approx",
		VLLMUncachedBlendWeight:       0.5,
		VLLMUncachedWindow:            "60s",
	}
}

type resolvedConfig struct {
	poolName                      string
	mode                          string
	prefixMatchInfoProducerName   string
	inFlightLoadProducerName      string
	evaluationInterval            time.Duration
	demandWindow                  time.Duration
	workloadWindow                time.Duration
	persistenceDuration           time.Duration
	minReplicas                   int
	maxReplicas                   int
	targetTTFTSeconds             float64
	targetTPOTSeconds             float64
	headroomRPS                   float64
	initialEta                    float64
	minEta                        float64
	maxEta                        float64
	enableAIMDEta                 bool
	peakPrefillThroughput         float64
	prefillBaseSeconds            float64
	attentionQuadCoeff            float64
	prefillFullness               float64
	onlinePrefillCalibration      bool
	maxNumSeqs                    int
	kvCacheTokenBudget            float64
	kvReserveFraction             float64
	systemPrefixTokens            float64
	tpotBaseSeconds               float64
	tpotStepSlope                 float64
	tpotMemSlope                  float64
	transferBandwidthRPS          float64
	defaultPromptTokens           float64
	defaultOutputTokens           float64
	defaultOutputCV2              float64
	uncensoredResidency           bool
	warmupDuration                time.Duration
	coldReplicaCapacityFactor     float64
	enablePrefillAntiWindup       bool
	decodeKVBackpressureThreshold float64
	decodeQueueBackpressureThresh float64
	antiWindupHeadroom            float64
	criticalPriorityThreshold     int
	priorityHeader                string
	uncachedTokenSource           string
	vllmUncachedBlendWeight       float64
	vllmUncachedWindow            time.Duration
}

func (c Config) resolve(pluginName string) (resolvedConfig, error) {
	out := resolvedConfig{
		poolName:                      c.PoolName,
		mode:                          c.Mode,
		prefixMatchInfoProducerName:   c.PrefixMatchInfoProducerName,
		inFlightLoadProducerName:      c.InFlightLoadProducerName,
		minReplicas:                   c.MinReplicas,
		maxReplicas:                   c.MaxReplicas,
		targetTTFTSeconds:             c.TargetTTFTSeconds,
		targetTPOTSeconds:             c.TargetTPOTSeconds,
		headroomRPS:                   c.HeadroomRPS,
		initialEta:                    c.InitialEta,
		minEta:                        c.MinEta,
		maxEta:                        c.MaxEta,
		enableAIMDEta:                 c.EnableAIMDEta,
		peakPrefillThroughput:         c.PeakPrefillThroughput,
		prefillBaseSeconds:            c.PrefillBaseSeconds,
		attentionQuadCoeff:            c.AttentionQuadCoeff,
		prefillFullness:               c.PrefillFullness,
		onlinePrefillCalibration:      c.OnlinePrefillCalibration,
		maxNumSeqs:                    c.MaxNumSeqs,
		kvCacheTokenBudget:            c.KVCacheTokenBudget,
		kvReserveFraction:             c.KVReserveFraction,
		systemPrefixTokens:            c.SystemPrefixTokens,
		tpotBaseSeconds:               c.TPOTBaseSeconds,
		tpotStepSlope:                 c.TPOTStepSlope,
		tpotMemSlope:                  c.TPOTMemSlope,
		transferBandwidthRPS:          c.TransferBandwidthRPS,
		defaultPromptTokens:           c.DefaultPromptTokens,
		defaultOutputTokens:           c.DefaultOutputTokens,
		defaultOutputCV2:              c.DefaultOutputCV2,
		coldReplicaCapacityFactor:     c.ColdReplicaCapacityFactor,
		decodeKVBackpressureThreshold: c.DecodeKVBackpressureThreshold,
		decodeQueueBackpressureThresh: c.DecodeQueueBackpressureThresh,
		antiWindupHeadroom:            c.AntiWindupHeadroom,
		criticalPriorityThreshold:     c.CriticalPriorityThreshold,
		priorityHeader:                c.PriorityHeader,
		uncachedTokenSource:           c.UncachedTokenSource,
		vllmUncachedBlendWeight:       c.VLLMUncachedBlendWeight,
	}
	if out.uncachedTokenSource == "" {
		out.uncachedTokenSource = "approx"
	}
	switch out.uncachedTokenSource {
	case "approx", "vllm_exact", "blend":
	default:
		return out, fmt.Errorf("uncachedTokenSource must be 'approx', 'vllm_exact', or 'blend', got %q", out.uncachedTokenSource)
	}
	if out.vllmUncachedBlendWeight < 0 || out.vllmUncachedBlendWeight > 1.0 {
		return out, fmt.Errorf("vllmUncachedBlendWeight must be in [0, 1], got %v", out.vllmUncachedBlendWeight)
	}
	if out.poolName == "" {
		out.poolName = pluginName
	}
	if out.mode != "colocated" && out.mode != "pd" {
		return out, fmt.Errorf("mode must be 'colocated' or 'pd', got %q", out.mode)
	}
	var err error
	if out.evaluationInterval, err = parsePositiveDuration("evaluationInterval", c.EvaluationInterval); err != nil {
		return out, err
	}
	if out.demandWindow, err = parsePositiveDuration("demandWindow", c.DemandWindow); err != nil {
		return out, err
	}
	if out.workloadWindow, err = parsePositiveDuration("workloadWindow", c.WorkloadWindow); err != nil {
		return out, err
	}
	if out.persistenceDuration, err = parseNonNegDuration("persistenceDuration", c.PersistenceDuration); err != nil {
		return out, err
	}
	if out.warmupDuration, err = parseNonNegDuration("warmupDuration", c.WarmupDuration); err != nil {
		return out, err
	}
	vllmWinRaw := c.VLLMUncachedWindow
	if vllmWinRaw == "" {
		vllmWinRaw = "60s"
	}
	if out.vllmUncachedWindow, err = parsePositiveDuration("vllmUncachedWindow", vllmWinRaw); err != nil {
		return out, err
	}
	if out.minReplicas < 0 || out.maxReplicas < 1 || out.minReplicas > out.maxReplicas {
		return out, fmt.Errorf("invalid replica bounds: min=%d max=%d", out.minReplicas, out.maxReplicas)
	}
	if out.targetTTFTSeconds <= 0 || out.targetTPOTSeconds <= 0 {
		return out, fmt.Errorf("SLO targets must be positive: ttft=%v tpot=%v", out.targetTTFTSeconds, out.targetTPOTSeconds)
	}
	if out.initialEta <= 0 || out.initialEta > 1.0 {
		return out, fmt.Errorf("initialEta must be in (0, 1], got %v", out.initialEta)
	}
	if out.minEta <= 0 || out.maxEta > 1.0 || out.minEta > out.maxEta {
		return out, fmt.Errorf("invalid eta bounds: min=%v max=%v", out.minEta, out.maxEta)
	}
	if out.peakPrefillThroughput <= 0 {
		return out, fmt.Errorf("peakPrefillThroughput must be > 0, got %v", out.peakPrefillThroughput)
	}
	if out.maxNumSeqs <= 0 {
		return out, fmt.Errorf("maxNumSeqs must be > 0, got %d", out.maxNumSeqs)
	}
	if out.kvCacheTokenBudget <= 0 {
		return out, fmt.Errorf("kvCacheTokenBudget must be > 0, got %v", out.kvCacheTokenBudget)
	}
	if out.kvReserveFraction < 0 || out.kvReserveFraction >= 1.0 {
		return out, fmt.Errorf("kvReserveFraction must be in [0, 1), got %v", out.kvReserveFraction)
	}
	if out.headroomRPS < 0 {
		return out, fmt.Errorf("headroomRPS must be >= 0, got %v", out.headroomRPS)
	}
	if out.prefillBaseSeconds < 0 {
		return out, fmt.Errorf("prefillBaseSeconds must be >= 0, got %v", out.prefillBaseSeconds)
	}
	if out.attentionQuadCoeff < 0 {
		return out, fmt.Errorf("attentionQuadCoeff must be >= 0, got %v", out.attentionQuadCoeff)
	}
	if out.systemPrefixTokens < 0 {
		return out, fmt.Errorf("systemPrefixTokens must be >= 0, got %v", out.systemPrefixTokens)
	}
	if out.tpotBaseSeconds < 0 || out.tpotStepSlope < 0 || out.tpotMemSlope < 0 {
		return out, fmt.Errorf("TPOT parameters must be >= 0: base=%v step=%v mem=%v", out.tpotBaseSeconds, out.tpotStepSlope, out.tpotMemSlope)
	}
	if out.transferBandwidthRPS < 0 {
		return out, fmt.Errorf("transferBandwidthRPS must be >= 0, got %v", out.transferBandwidthRPS)
	}
	if out.defaultPromptTokens <= 0 || out.defaultOutputTokens <= 0 || out.defaultOutputCV2 < 0 {
		return out, fmt.Errorf("invalid default workload priors: prompt=%v output=%v cv2=%v", out.defaultPromptTokens, out.defaultOutputTokens, out.defaultOutputCV2)
	}
	if out.prefillFullness <= 0 {
		out.prefillFullness = 1.0
	}
	if out.coldReplicaCapacityFactor <= 0 || out.coldReplicaCapacityFactor > 1.0 {
		out.coldReplicaCapacityFactor = 0.5
	}
	if out.antiWindupHeadroom <= 0 {
		out.antiWindupHeadroom = 1.15
	}
	out.uncensoredResidency = c.UncensoredResidency == nil || *c.UncensoredResidency
	out.enablePrefillAntiWindup = c.EnablePrefillAntiWindup == nil || *c.EnablePrefillAntiWindup
	return out, nil
}

func parsePositiveDuration(name, raw string) (time.Duration, error) {
	d, err := time.ParseDuration(raw)
	if err != nil {
		return 0, fmt.Errorf("invalid %s %q: %w", name, raw, err)
	}
	if d <= 0 {
		return 0, fmt.Errorf("%s must be > 0, got %v", name, d)
	}
	return d, nil
}

func parseNonNegDuration(name, raw string) (time.Duration, error) {
	if raw == "" {
		return 0, nil
	}
	d, err := time.ParseDuration(raw)
	if err != nil {
		return 0, fmt.Errorf("invalid %s %q: %w", name, raw, err)
	}
	if d < 0 {
		return 0, fmt.Errorf("%s must be >= 0, got %v", name, d)
	}
	return d, nil
}

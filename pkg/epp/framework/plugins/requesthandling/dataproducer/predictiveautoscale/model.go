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
	"math"
	"sort"
	"time"
)

type arrivalSample struct {
	at       time.Time
	critical bool
}

type promptSample struct {
	at       time.Time
	prompt   float64
	uncached float64
}

type vllmSourceDelta struct {
	at           time.Time
	localCompute float64
	promptTotal  float64
}

type vllmPrefixDelta struct {
	at           time.Time
	cacheHits    float64
	cacheQueries float64
}

type completionSample struct {
	at            time.Time
	outputTokens  float64
	ttftSeconds   float64
	tpotSeconds   float64
	decodeSeconds float64
}

type activeRequest struct {
	requestID      string
	dispatchedAt   time.Time
	firstTokenAt   time.Time
	endpointID     string
	role           string
	promptTokens   float64
	uncachedTokens float64
	streamedTokens int
	critical       bool
}

type endpointSnapshot struct {
	id                 string
	role               string // "colocated", "prefill", "decode"
	firstSeen          time.Time
	runningReqs        int
	waitingReqs        int
	kvCacheUsage       float64
	kvTokenBudget      float64
	lastMetricsUpdated time.Time

	hasLocalCompute    bool
	lastLocalCompute   float64
	lastLocalComputeAt time.Time
	hasPromptTotal     bool
	lastPromptTotal    float64
	lastPromptTotalAt  time.Time
	hasCacheHits       bool
	lastCacheHits      float64
	lastCacheHitsAt    time.Time
	hasCacheQueries    bool
	lastCacheQueries   float64
	lastCacheQueriesAt time.Time
}

type targetSample struct {
	at     time.Time
	target int
}

type persistenceState struct {
	firstSeenAt time.Time
	history     []targetSample
}

// RoleDecision summarizes one evaluation tick for a single role ("colocated", "prefill", or "decode").
type RoleDecision struct {
	Role                   string             `json:"role"`
	DemandRPS              map[string]float64 `json:"demandRps"`
	CapacityRPS            float64            `json:"capacityRps"`
	RawRequiredReplicas    map[string]int     `json:"rawRequiredReplicas"`
	RequiredReplicas       map[string]int     `json:"requiredReplicas"`
	BindingWall            string             `json:"bindingWall"`
	Eta                    float64            `json:"eta"`
	EffConcurrency         float64            `json:"effConcurrency"`
	PrefillTimeSeconds     float64            `json:"prefillTimeSeconds"`
	DecodeResidencySec     float64            `json:"decodeResidencySeconds"`
	MeanPromptTokens       float64            `json:"meanPromptTokens"`
	MeanUncachedTokens     float64            `json:"meanUncachedTokens"`
	VLLMUncachedFraction   float64            `json:"vllmUncachedFraction"`
	HasVLLMUncached        bool               `json:"hasVllmUncached"`
	ApproxUncachedFraction float64            `json:"approxUncachedFraction"`
	UncensoredOutTokens    float64            `json:"uncensoredOutputTokens"`
	OutputCV2              float64            `json:"outputCv2"`
	ActiveEndpoints        int                `json:"activeEndpoints"`
	ColdEndpoints          int                `json:"coldEndpoints"`
	AntiWindupActive       bool               `json:"antiWindupActive"`
}

// EvaluationSnapshot holds the full output of one evaluation tick across all active roles.
type EvaluationSnapshot struct {
	EvaluatedAt time.Time               `json:"evaluatedAt"`
	Roles       map[string]RoleDecision `json:"roles"`
}

type engineModel struct {
	cfg              resolvedConfig
	arrivals         []arrivalSample
	admitted         []time.Time
	prompts          []promptSample
	completions      []completionSample
	vllmSourceDeltas []vllmSourceDelta
	vllmPrefixDeltas []vllmPrefixDelta
	effPrefillTokS   float64
	etaByRole        map[string]float64
	cleanTicksRole   map[string]int
	persist          map[string]*persistenceState // key: role + ":" + scope
}

func newEngineModel(cfg resolvedConfig) *engineModel {
	return &engineModel{
		cfg:            cfg,
		effPrefillTokS: cfg.peakPrefillThroughput,
		etaByRole: map[string]float64{
			"colocated": cfg.initialEta,
			"prefill":   cfg.initialEta,
			"decode":    cfg.initialEta,
		},
		cleanTicksRole: map[string]int{},
		persist:        map[string]*persistenceState{},
	}
}

func (m *engineModel) recordArrival(at time.Time, critical bool) {
	m.arrivals = append(m.arrivals, arrivalSample{at: at, critical: critical})
}

func (m *engineModel) recordAdmitted(at time.Time, promptTokens, uncachedTokens float64) {
	m.admitted = append(m.admitted, at)
	if promptTokens > 0 {
		if uncachedTokens < 0 {
			uncachedTokens = 0
		}
		if uncachedTokens > promptTokens {
			uncachedTokens = promptTokens
		}
		m.prompts = append(m.prompts, promptSample{
			at:       at,
			prompt:   promptTokens,
			uncached: uncachedTokens,
		})
	}
}

func (m *engineModel) recordPrefillObservation(uncachedTokens, ttftSeconds float64, inflightAtDispatch int) {
	if !m.cfg.onlinePrefillCalibration || uncachedTokens < 64 || ttftSeconds <= m.cfg.prefillBaseSeconds || inflightAtDispatch > 2 {
		return
	}
	netTime := ttftSeconds - m.cfg.prefillBaseSeconds
	if netTime <= 0.005 {
		return
	}
	observedTokS := uncachedTokens / netTime
	// Bound online updates to [0.2x, 3.0x] of configured prior to avoid corrupting V_P on anomalies.
	lo := m.cfg.peakPrefillThroughput * 0.2
	hi := m.cfg.peakPrefillThroughput * 3.0
	observedTokS = clampFloat(observedTokS, lo, hi)
	const alpha = 0.05
	m.effPrefillTokS = (1-alpha)*m.effPrefillTokS + alpha*observedTokS
}

func (m *engineModel) recordCompletion(sample completionSample) {
	m.completions = append(m.completions, sample)
}

func (m *engineModel) recordVLLMSourceDelta(at time.Time, localCompute, promptTotal float64) {
	if promptTotal <= 0 || localCompute < 0 {
		return
	}
	m.vllmSourceDeltas = append(m.vllmSourceDeltas, vllmSourceDelta{
		at:           at,
		localCompute: localCompute,
		promptTotal:  promptTotal,
	})
}

func (m *engineModel) recordVLLMPrefixDelta(at time.Time, cacheHits, cacheQueries float64) {
	if cacheQueries <= 0 || cacheHits < 0 {
		return
	}
	m.vllmPrefixDeltas = append(m.vllmPrefixDeltas, vllmPrefixDelta{
		at:           at,
		cacheHits:    cacheHits,
		cacheQueries: cacheQueries,
	})
}

func (m *engineModel) vllmUncachedFraction() (float64, bool) {
	var sumCompute, sumPrompt float64
	for _, d := range m.vllmSourceDeltas {
		sumCompute += d.localCompute
		sumPrompt += d.promptTotal
	}
	if sumPrompt > 0 {
		return clampFloat(sumCompute/sumPrompt, 0.0, 1.0), true
	}

	var sumHits, sumQueries float64
	for _, d := range m.vllmPrefixDeltas {
		sumHits += d.cacheHits
		sumQueries += d.cacheQueries
	}
	if sumQueries > 0 {
		return clampFloat(1.0-sumHits/sumQueries, 0.0, 1.0), true
	}
	return 0.0, false
}

func (m *engineModel) prune(now time.Time) {
	demandCutoff := now.Add(-m.cfg.demandWindow)
	idx := 0
	for idx < len(m.arrivals) && m.arrivals[idx].at.Before(demandCutoff) {
		idx++
	}
	if idx > 0 {
		m.arrivals = append(m.arrivals[:0], m.arrivals[idx:]...)
	}

	idx = 0
	for idx < len(m.admitted) && m.admitted[idx].Before(demandCutoff) {
		idx++
	}
	if idx > 0 {
		m.admitted = append(m.admitted[:0], m.admitted[idx:]...)
	}

	workCutoff := now.Add(-m.cfg.workloadWindow)
	idx = 0
	for idx < len(m.prompts) && m.prompts[idx].at.Before(workCutoff) {
		idx++
	}
	if idx > 0 {
		m.prompts = append(m.prompts[:0], m.prompts[idx:]...)
	}

	idx = 0
	for idx < len(m.completions) && m.completions[idx].at.Before(workCutoff) {
		idx++
	}
	if idx > 0 {
		m.completions = append(m.completions[:0], m.completions[idx:]...)
	}

	vllmCutoff := now.Add(-m.cfg.vllmUncachedWindow)
	idx = 0
	for idx < len(m.vllmSourceDeltas) && m.vllmSourceDeltas[idx].at.Before(vllmCutoff) {
		idx++
	}
	if idx > 0 {
		m.vllmSourceDeltas = append(m.vllmSourceDeltas[:0], m.vllmSourceDeltas[idx:]...)
	}

	idx = 0
	for idx < len(m.vllmPrefixDeltas) && m.vllmPrefixDeltas[idx].at.Before(vllmCutoff) {
		idx++
	}
	if idx > 0 {
		m.vllmPrefixDeltas = append(m.vllmPrefixDeltas[:0], m.vllmPrefixDeltas[idx:]...)
	}
}

func (m *engineModel) evaluate(
	now time.Time,
	endpoints []endpointSnapshot,
	active []*activeRequest,
) EvaluationSnapshot {
	m.prune(now)

	windowSec := m.cfg.demandWindow.Seconds()
	var totalArr, critArr, shedArr int
	for _, a := range m.arrivals {
		totalArr++
		if a.critical {
			critArr++
		} else {
			shedArr++
		}
	}
	demandByScope := map[string]float64{
		"all":       float64(totalArr) / windowSec,
		"critical":  float64(critArr) / windowSec,
		"sheddable": float64(shedArr) / windowSec,
	}
	admittedRPS := float64(len(m.admitted)) / windowSec

	meanPrompt, approxUncached := m.promptMoments()
	approxFrac := clampFloat(approxUncached/math.Max(meanPrompt, 1.0), 0.0, 1.0)
	vllmFrac, hasVLLM := m.vllmUncachedFraction()
	meanUncached := approxUncached
	if hasVLLM {
		vllmUncached := math.Max(1.0, meanPrompt*vllmFrac)
		switch m.cfg.uncachedTokenSource {
		case "vllm_exact":
			meanUncached = vllmUncached
		case "blend":
			w := m.cfg.vllmUncachedBlendWeight
			meanUncached = (1.0-w)*approxUncached + w*vllmUncached
		}
	}
	meanUncached = clampFloat(meanUncached, 1.0, math.Max(1.0, meanPrompt))
	meanOut, outCV2, obsTPOT, p90TTFT, p90TPOT := m.outputAndLatencyMoments(now, active, admittedRPS)

	// Prefill work and time E[t_pf].
	cachedTokens := math.Max(0, meanPrompt-meanUncached)
	prefillWork := meanUncached + m.cfg.attentionQuadCoeff*(cachedTokens*meanUncached+0.5*meanUncached*meanUncached)
	prefillTimeSec := m.cfg.prefillBaseSeconds + prefillWork/math.Max(m.effPrefillTokS, 1.0)

	// Partition endpoints by role.
	byRole := map[string][]endpointSnapshot{}
	for _, ep := range endpoints {
		byRole[ep.role] = append(byRole[ep.role], ep)
	}

	// Determine KV token budget B_kv from scraped vLLM endpoints if reported, else configured prior.
	kvBudget := m.cfg.kvCacheTokenBudget
	for _, ep := range endpoints {
		if (ep.role == "decode" || ep.role == "colocated") && ep.kvTokenBudget > 0 {
			kvBudget = ep.kvTokenBudget
			break
		}
	}

	// Decode three-wall concurrency n_eff = min(S_cfg, n_KV, n_TPOT(m_bar)).
	mBar := meanPrompt + 0.5*meanOut*(1.0+outCV2)
	availKV := math.Max(1.0, kvBudget*(1.0-m.cfg.kvReserveFraction)-m.cfg.systemPrefixTokens)
	nSlots := float64(m.cfg.maxNumSeqs)
	nKV := math.Max(1.0, availKV/math.Max(mBar, 1.0))
	tpotHeadroom := math.Max(1e-4, m.cfg.targetTPOTSeconds-m.cfg.tpotBaseSeconds)
	tpotSlope := math.Max(1e-9, m.cfg.tpotStepSlope+m.cfg.tpotMemSlope*mBar)
	nTPOT := math.Max(1.0, tpotHeadroom/tpotSlope)

	nEff := nSlots
	decodeWall := "slots"
	if nKV < nEff {
		nEff = nKV
		decodeWall = "kv"
	}
	if nTPOT < nEff {
		nEff = nTPOT
		decodeWall = "tpot"
	}

	tpotAtEff := m.cfg.tpotBaseSeconds + (m.cfg.tpotStepSlope+m.cfg.tpotMemSlope*mBar)*nEff
	stepTPOT := math.Min(m.cfg.targetTPOTSeconds, math.Max(obsTPOT, tpotAtEff))
	if stepTPOT <= 0 {
		stepTPOT = m.cfg.targetTPOTSeconds
	}
	decodeResidency := meanOut * stepTPOT

	// Uncensored Little's Law residency floor from live running requests.
	if m.cfg.uncensoredResidency && admittedRPS > 0.1 {
		runningCount := 0
		for _, r := range active {
			if !r.firstTokenAt.IsZero() {
				runningCount++
			}
		}
		if runningCount >= 3 {
			liveResidency := float64(runningCount) / admittedRPS
			if liveResidency > decodeResidency && liveResidency < 600.0 {
				// Smoothly honor live uncensored residency without reacting to a single outlier.
				decodeResidency = math.Max(decodeResidency, 0.85*liveResidency)
			}
		}
	}

	snap := EvaluationSnapshot{
		EvaluatedAt: now,
		Roles:       map[string]RoleDecision{},
	}

	if m.cfg.mode == "colocated" {
		colocEps := append([]endpointSnapshot{}, byRole["colocated"]...)
		colocEps = append(colocEps, byRole["decode"]...)
		capRPS := nEff / math.Max(nEff*prefillTimeSec+decodeResidency, 1e-4)
		wall := decodeWall
		if nEff*prefillTimeSec > decodeResidency {
			wall = "prefill"
		}
		eta := m.updateEta("colocated", demandByScope["all"], capRPS, colocEps, p90TTFT, p90TPOT)
		dec := m.buildRoleDecision(
			now, "colocated", demandByScope, capRPS, wall, eta,
			nEff, prefillTimeSec, decodeResidency, meanPrompt, meanUncached, vllmFrac, hasVLLM, approxFrac, meanOut, outCV2, colocEps,
		)
		snap.Roles["colocated"] = dec
		return snap
	}

	// Disaggregated P/D mode: compute decode first, then prefill with optional anti-windup.
	decEps := byRole["decode"]
	prefEps := byRole["prefill"]

	decCap := nEff / math.Max(decodeResidency, 1e-4)
	decWall := decodeWall
	if m.cfg.transferBandwidthRPS > 0 && m.cfg.transferBandwidthRPS < decCap {
		decCap = m.cfg.transferBandwidthRPS
		decWall = "transfer"
	}
	decEta := m.updateEta("decode", demandByScope["all"], decCap, decEps, p90TTFT, p90TPOT)
	decDecision := m.buildRoleDecision(
		now, "decode", demandByScope, decCap, decWall, decEta,
		nEff, prefillTimeSec, decodeResidency, meanPrompt, meanUncached, vllmFrac, hasVLLM, approxFrac, meanOut, outCV2, decEps,
	)

	prefCap := m.cfg.prefillFullness / math.Max(prefillTimeSec, 1e-4)
	prefWall := "prefill"
	if m.cfg.transferBandwidthRPS > 0 && m.cfg.transferBandwidthRPS < prefCap {
		prefCap = m.cfg.transferBandwidthRPS
		prefWall = "transfer"
	}
	prefEta := m.updateEta("prefill", demandByScope["all"], prefCap, prefEps, p90TTFT, p90TPOT)
	prefDecision := m.buildRoleDecision(
		now, "prefill", demandByScope, prefCap, prefWall, prefEta,
		nEff, prefillTimeSec, decodeResidency, meanPrompt, meanUncached, vllmFrac, hasVLLM, approxFrac, meanOut, outCV2, prefEps,
	)

	if m.cfg.enablePrefillAntiWindup {
		applyPrefillAntiWindup(m.cfg, &prefDecision, decDecision, decEps)
	}

	snap.Roles["decode"] = decDecision
	snap.Roles["prefill"] = prefDecision
	return snap
}

func (m *engineModel) buildRoleDecision(
	now time.Time,
	role string,
	demandByScope map[string]float64,
	capRPS float64,
	wall string,
	eta float64,
	nEff, prefillTimeSec, decodeResidency, meanPrompt, meanUncached, vllmFrac float64,
	hasVLLM bool,
	approxFrac, meanOut, outCV2 float64,
	eps []endpointSnapshot,
) RoleDecision {
	activeCount := len(eps)
	coldCount := 0
	if m.cfg.warmupDuration > 0 {
		for _, ep := range eps {
			if !ep.firstSeen.IsZero() && now.Sub(ep.firstSeen) < m.cfg.warmupDuration {
				coldCount++
			}
		}
	}
	currentEffective := math.Max(float64(m.cfg.minReplicas), float64(activeCount))
	coldPenalty := float64(coldCount) * (1.0 - m.cfg.coldReplicaCapacityFactor)

	rawReq := make(map[string]int, len(demandByScope))
	filteredReq := make(map[string]int, len(demandByScope))
	for scope, lambda := range demandByScope {
		effDemand := lambda
		if lambda > 0 {
			effDemand += m.cfg.headroomRPS
		}
		var raw int
		if effDemand <= 0 {
			raw = m.cfg.minReplicas
		} else {
			base := effDemand / math.Max(eta*capRPS, 1e-6)
			raw = int(math.Ceil(base + coldPenalty))
		}
		raw = clampInt(raw, m.cfg.minReplicas, m.cfg.maxReplicas)
		rawReq[scope] = raw
		filteredReq[scope] = m.applyPersistenceFilter(now, role+":"+scope, raw, int(currentEffective))
	}

	return RoleDecision{
		Role:                   role,
		DemandRPS:              demandByScope,
		CapacityRPS:            capRPS,
		RawRequiredReplicas:    rawReq,
		RequiredReplicas:       filteredReq,
		BindingWall:            wall,
		Eta:                    eta,
		EffConcurrency:         nEff,
		PrefillTimeSeconds:     prefillTimeSec,
		DecodeResidencySec:     decodeResidency,
		MeanPromptTokens:       meanPrompt,
		MeanUncachedTokens:     meanUncached,
		VLLMUncachedFraction:   vllmFrac,
		HasVLLMUncached:        hasVLLM,
		ApproxUncachedFraction: approxFrac,
		UncensoredOutTokens:    meanOut,
		OutputCV2:              outCV2,
		ActiveEndpoints:        activeCount,
		ColdEndpoints:          coldCount,
	}
}

// applyPersistenceFilter computes the trailing min_over_time(rawTarget, persistenceDuration)
// on scale-up, preventing both micro-burst false positives and baseline pre-arming
// while jumping in a single step once higher demand persists across the full window.
// Scale-downs pass straight through to HPA's bounded descent policy.
func (m *engineModel) applyPersistenceFilter(now time.Time, key string, rawTarget, currentReplicas int) int {
	if m.cfg.persistenceDuration <= 0 {
		return rawTarget
	}
	st := m.persist[key]
	if st == nil {
		st = &persistenceState{firstSeenAt: now}
		m.persist[key] = st
	}
	st.history = append(st.history, targetSample{at: now, target: rawTarget})
	cutoff := now.Add(-m.cfg.persistenceDuration)
	// Retain the latest sample at or before cutoff so the step-function value
	// active at cutoff (now - persistenceDuration) is included in min_over_time.
	keep := 0
	for keep+1 < len(st.history) && !st.history[keep+1].at.After(cutoff) {
		keep++
	}
	if keep > 0 {
		st.history = append(st.history[:0], st.history[keep:]...)
	}

	baseline := currentReplicas
	if baseline < m.cfg.minReplicas {
		baseline = m.cfg.minReplicas
	}
	if rawTarget <= baseline {
		return rawTarget
	}
	// Require at least persistenceDuration of wall-clock history since startup
	// (using firstSeenAt rather than st.history[0].at so real ticker jitter that
	// prunes the boundary sample never locks the filter at baseline forever).
	if now.Sub(st.firstSeenAt) < m.cfg.persistenceDuration {
		return baseline
	}
	sustainedMin := rawTarget
	for _, s := range st.history {
		if s.target < sustainedMin {
			sustainedMin = s.target
		}
	}
	if sustainedMin > baseline {
		return sustainedMin
	}
	return baseline
}

func (m *engineModel) updateEta(
	role string,
	demandRPS, capRPS float64,
	eps []endpointSnapshot,
	p90TTFT, p90TPOT float64,
) float64 {
	eta := m.etaByRole[role]
	if eta <= 0 {
		eta = m.cfg.initialEta
	}
	if !m.cfg.enableAIMDEta || demandRPS <= 0.05 {
		m.etaByRole[role] = eta
		return eta
	}

	var sumWaiting float64
	for _, ep := range eps {
		sumWaiting += float64(ep.waitingReqs)
	}
	avgWaiting := 0.0
	if len(eps) > 0 {
		avgWaiting = sumWaiting / float64(len(eps))
	}

	sloViolated := (p90TTFT > m.cfg.targetTTFTSeconds) || (p90TPOT > m.cfg.targetTPOTSeconds) || (avgWaiting > 1.0)
	if sloViolated {
		eta = math.Max(m.cfg.minEta, eta*0.95)
		m.cleanTicksRole[role] = 0
	} else {
		ready := math.Max(1.0, float64(len(eps)))
		util := demandRPS / math.Max(ready*capRPS, 1e-6)
		if util >= 0.55 {
			m.cleanTicksRole[role]++
			if m.cleanTicksRole[role] >= 6 {
				eta = math.Min(m.cfg.maxEta, eta+0.005)
				m.cleanTicksRole[role] = 0
			}
		} else {
			m.cleanTicksRole[role] = 0
		}
	}
	m.etaByRole[role] = eta
	return eta
}

func applyPrefillAntiWindup(
	cfg resolvedConfig,
	pref *RoleDecision,
	dec RoleDecision,
	decEps []endpointSnapshot,
) {
	decReady := len(decEps)
	if decReady < cfg.minReplicas {
		decReady = cfg.minReplicas
	}
	var sumKV, sumWait float64
	for _, ep := range decEps {
		sumKV += ep.kvCacheUsage
		sumWait += float64(ep.waitingReqs)
	}
	avgKV, avgWait := 0.0, 0.0
	if len(decEps) > 0 {
		avgKV = sumKV / float64(len(decEps))
		avgWait = sumWait / float64(len(decEps))
	}

	decodeColdStarting := dec.RequiredReplicas["all"] > decReady
	decodeBackpressured := avgKV >= cfg.decodeKVBackpressureThreshold || avgWait >= cfg.decodeQueueBackpressureThresh
	if !decodeColdStarting && !decodeBackpressured {
		return
	}

	// Cap prefill replicas to what currently ready decode replicas can drain (plus headroom).
	decodeDrainRPS := float64(decReady) * dec.CapacityRPS * dec.Eta * cfg.antiWindupHeadroom
	maxUsefulPrefill := int(math.Ceil(decodeDrainRPS / math.Max(pref.CapacityRPS*pref.Eta, 1e-6)))
	maxUsefulPrefill = clampInt(maxUsefulPrefill, cfg.minReplicas, cfg.maxReplicas)

	capped := false
	for scope, req := range pref.RequiredReplicas {
		if req > maxUsefulPrefill {
			pref.RequiredReplicas[scope] = maxUsefulPrefill
			capped = true
		}
	}
	pref.AntiWindupActive = capped
}

func (m *engineModel) promptMoments() (meanPrompt, meanUncached float64) {
	if len(m.prompts) == 0 {
		return m.cfg.defaultPromptTokens, m.cfg.defaultPromptTokens
	}
	var sumP, sumU float64
	for _, s := range m.prompts {
		sumP += s.prompt
		sumU += s.uncached
	}
	n := float64(len(m.prompts))
	return math.Max(1.0, sumP/n), math.Max(1.0, sumU/n)
}

func (m *engineModel) outputAndLatencyMoments(
	now time.Time,
	active []*activeRequest,
	admittedRPS float64,
) (meanOut, cv2, obsTPOT, p90TTFT, p90TPOT float64) {
	meanOut = m.cfg.defaultOutputTokens
	cv2 = m.cfg.defaultOutputCV2
	obsTPOT = m.cfg.tpotBaseSeconds

	var ttfts, tpots []float64
	if len(m.completions) > 0 {
		var sumOut, sumOutSq, sumTPOT float64
		tpotCount := 0
		for _, c := range m.completions {
			out := math.Max(1.0, c.outputTokens)
			sumOut += out
			sumOutSq += out * out
			if c.ttftSeconds > 0 {
				ttfts = append(ttfts, c.ttftSeconds)
			}
			if c.tpotSeconds > 0 {
				tpots = append(tpots, c.tpotSeconds)
				sumTPOT += c.tpotSeconds
				tpotCount++
			}
		}
		n := float64(len(m.completions))
		meanOut = sumOut / n
		variance := math.Max(0.0, sumOutSq/n-meanOut*meanOut)
		cv2 = clampFloat(variance/math.Max(meanOut*meanOut, 1.0), 0.0, 4.0)
		if tpotCount > 0 {
			obsTPOT = sumTPOT / float64(tpotCount)
		}
	}

	// Uncensored active-stream lower bound: catches sudden output-length shocks
	// (e.g., short chat -> long reasoning) BEFORE long requests complete.
	if m.cfg.uncensoredResidency && len(active) > 0 {
		var activeSum, activeSqSum float64
		var activeCount, runningCount int
		for _, r := range active {
			if r.firstTokenAt.IsZero() {
				continue
			}
			runningCount++
			estTok := float64(r.streamedTokens)
			if estTok < 1 {
				elapsed := now.Sub(r.firstTokenAt).Seconds()
				if elapsed > 0 && obsTPOT > 0 {
					estTok = elapsed / math.Max(obsTPOT, 0.005)
				}
			}
			if estTok > 0 {
				activeSum += estTok
				activeSqSum += estTok * estTok
				activeCount++
			}
		}
		if activeCount > 0 {
			meanActive := activeSum / float64(activeCount)
			// By renewal theory, active streams observed mid-flight average ~half their
			// final length; use a 1.5x conservative multiplier when active streams exceed
			// completed mean.
			uncensoredFloor := 1.5 * meanActive
			if uncensoredFloor > meanOut {
				meanOut = uncensoredFloor
			}
			// Incorporate active streams into CV^2 when active tail exceeds completed mean.
			if activeCount >= 2 && meanActive > 0 {
				activeVar := math.Max(0.0, activeSqSum/float64(activeCount)-meanActive*meanActive)
				activeCV2 := clampFloat(activeVar/math.Max(meanActive*meanActive, 1.0), 0.0, 4.0)
				if activeCV2 > cv2 {
					cv2 = activeCV2
				}
			}
		}
		// Secondary uncensored floor from Little's Law N_running / lambda_admitted.
		// Count only requests that have received their first token (matching liveResidency)
		// so prefill-queued requests do not inflate estimated output length.
		if admittedRPS > 0.1 && runningCount >= 3 {
			liveOut := (float64(runningCount) / admittedRPS) / math.Max(math.Max(obsTPOT, m.cfg.tpotBaseSeconds), 0.005)
			if liveOut > meanOut && liveOut < 16384 {
				meanOut = math.Max(meanOut, 0.75*liveOut)
			}
		}
	}

	p90TTFT = percentile(ttfts, 0.90)
	p90TPOT = percentile(tpots, 0.90)
	return meanOut, cv2, obsTPOT, p90TTFT, p90TPOT
}

func percentile(values []float64, p float64) float64 {
	if len(values) == 0 {
		return 0
	}
	cp := append([]float64(nil), values...)
	sort.Float64s(cp)
	idx := int(math.Ceil(p*float64(len(cp)))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(cp) {
		idx = len(cp) - 1
	}
	return cp[idx]
}

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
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

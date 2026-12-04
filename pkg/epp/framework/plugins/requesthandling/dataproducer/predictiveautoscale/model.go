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
	"time"
)

type promptSample struct {
	at       time.Time
	prompt   float64
	uncached float64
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
	promptTokens   float64
	uncachedTokens float64
	streamedTokens int
}

type endpointSnapshot struct {
	id                 string
	runningReqs        int
	waitingReqs        int
	kvCacheUsage       float64
	kvTokenBudget      float64
	lastMetricsUpdated time.Time
}

// RoleDecision summarizes one evaluation tick for a single role ("colocated").
type RoleDecision struct {
	Role               string             `json:"role"`
	DemandRPS          map[string]float64 `json:"demandRps"`
	CapacityRPS        float64            `json:"capacityRps"`
	RequiredReplicas   map[string]int     `json:"requiredReplicas"`
	BindingWall        string             `json:"bindingWall"`
	Eta                float64            `json:"eta"`
	EffConcurrency     float64            `json:"effConcurrency"`
	PrefillTimeSeconds float64            `json:"prefillTimeSeconds"`
	DecodeResidencySec float64            `json:"decodeResidencySeconds"`
	MeanPromptTokens   float64            `json:"meanPromptTokens"`
	MeanUncachedTokens float64            `json:"meanUncachedTokens"`
	MeanOutputTokens   float64            `json:"meanOutputTokens"`
	OutputCV2          float64            `json:"outputCv2"`
	ActiveEndpoints    int                `json:"activeEndpoints"`
}

// EvaluationSnapshot holds the full output of one evaluation tick across all active roles.
type EvaluationSnapshot struct {
	EvaluatedAt time.Time               `json:"evaluatedAt"`
	Roles       map[string]RoleDecision `json:"roles"`
}

type engineModel struct {
	cfg         resolvedConfig
	arrivals    []time.Time
	prompts     []promptSample
	completions []completionSample
}

func newEngineModel(cfg resolvedConfig) *engineModel {
	return &engineModel{cfg: cfg}
}

func (m *engineModel) recordArrival(at time.Time) {
	m.arrivals = append(m.arrivals, at)
}

func (m *engineModel) recordAdmitted(at time.Time, promptTokens, uncachedTokens float64) {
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

func (m *engineModel) recordCompletion(sample completionSample) {
	m.completions = append(m.completions, sample)
}

func (m *engineModel) prune(now time.Time) {
	demandCutoff := now.Add(-m.cfg.demandWindow)
	idx := 0
	for idx < len(m.arrivals) && m.arrivals[idx].Before(demandCutoff) {
		idx++
	}
	if idx > 0 {
		m.arrivals = append(m.arrivals[:0], m.arrivals[idx:]...)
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
}

func (m *engineModel) evaluate(now time.Time, endpoints []endpointSnapshot) EvaluationSnapshot {
	m.prune(now)

	windowSec := m.cfg.demandWindow.Seconds()
	demandByScope := map[string]float64{
		"all": float64(len(m.arrivals)) / windowSec,
	}

	meanPrompt, meanUncached := m.promptMoments()
	meanOut, outCV2, obsTPOT := m.outputAndLatencyMoments()

	// Prefill work and time E[t_pf].
	cachedTokens := math.Max(0, meanPrompt-meanUncached)
	prefillWork := meanUncached + m.cfg.attentionQuadCoeff*(cachedTokens*meanUncached+0.5*meanUncached*meanUncached)
	prefillTimeSec := m.cfg.prefillBaseSeconds + prefillWork/math.Max(m.cfg.peakPrefillThroughput, 1.0)

	// Determine KV token budget B_kv from scraped vLLM endpoints if reported, else configured prior.
	kvBudget := m.cfg.kvCacheTokenBudget
	for _, ep := range endpoints {
		if ep.kvTokenBudget > 0 {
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

	capRPS := nEff / math.Max(nEff*prefillTimeSec+decodeResidency, 1e-4)
	wall := decodeWall
	if nEff*prefillTimeSec > decodeResidency {
		wall = "prefill"
	}
	eta := m.cfg.initialEta

	reqByScope := make(map[string]int, len(demandByScope))
	for scope, lambda := range demandByScope {
		effDemand := lambda
		if lambda > 0 {
			effDemand += m.cfg.headroomRPS
		}
		var req int
		if effDemand <= 0 {
			req = m.cfg.minReplicas
		} else {
			req = int(math.Ceil(effDemand / math.Max(eta*capRPS, 1e-6)))
		}
		reqByScope[scope] = clampInt(req, m.cfg.minReplicas, m.cfg.maxReplicas)
	}

	return EvaluationSnapshot{
		EvaluatedAt: now,
		Roles: map[string]RoleDecision{
			"colocated": {
				Role:               "colocated",
				DemandRPS:          demandByScope,
				CapacityRPS:        capRPS,
				RequiredReplicas:   reqByScope,
				BindingWall:        wall,
				Eta:                eta,
				EffConcurrency:     nEff,
				PrefillTimeSeconds: prefillTimeSec,
				DecodeResidencySec: decodeResidency,
				MeanPromptTokens:   meanPrompt,
				MeanUncachedTokens: meanUncached,
				MeanOutputTokens:   meanOut,
				OutputCV2:          outCV2,
				ActiveEndpoints:    len(endpoints),
			},
		},
	}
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

func (m *engineModel) outputAndLatencyMoments() (meanOut, cv2, obsTPOT float64) {
	meanOut = m.cfg.defaultOutputTokens
	cv2 = m.cfg.defaultOutputCV2
	obsTPOT = m.cfg.tpotBaseSeconds

	if len(m.completions) == 0 {
		return meanOut, cv2, obsTPOT
	}
	var sumOut, sumOutSq, sumTPOT float64
	tpotCount := 0
	for _, c := range m.completions {
		out := math.Max(1.0, c.outputTokens)
		sumOut += out
		sumOutSq += out * out
		if c.tpotSeconds > 0 {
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
	return meanOut, cv2, obsTPOT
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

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

package inflightload

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

func testScoreboard(slots int, tpot time.Duration) *scoreboard {
	return newScoreboard(&ScoreboardConfig{
		Slots:  slots,
		TPOTMs: float64(tpot) / float64(time.Millisecond),
	})
}

// randomLedgerOps applies identical random dispatches, first chunks, last
// chunks, and scrapes to a scoreboard ledger and a plain ledger, calling check
// after each operation.
func randomLedgerOps(t *testing.T, rng *rand.Rand, sb, plain *ttftLedger, singleToken bool, check func(now time.Time)) {
	t.Helper()
	now := time.Unix(1_000_000, 0)
	var pending, decoding []string
	for i := 0; i < 60; i++ {
		now = now.Add(time.Duration(rng.Int63n(int64(300 * ms))))
		r := rng.Float64()
		switch {
		case r < 0.4 || len(pending) == 0:
			id := strconv.Itoa(i)
			w := time.Duration(1+rng.Int63n(2000)) * ms
			out := 1.0
			if !singleToken {
				out = float64(1 + rng.Intn(300))
			}
			sb.addWithOutput(id, now, w, out)
			plain.add(id, now, w)
			pending = append(pending, id)
		case r < 0.7:
			k := rng.Intn(len(pending))
			id := pending[k]
			pending = append(pending[:k], pending[k+1:]...)
			sb.firstToken(id, now)
			plain.firstToken(id, now)
			if singleToken {
				sb.endDecode(id)
			} else {
				decoding = append(decoding, id)
			}
		case r < 0.8 && len(decoding) > 0:
			k := rng.Intn(len(decoding))
			sb.endDecode(decoding[k])
			decoding = append(decoding[:k], decoding[k+1:]...)
		default:
			scrape := now.Add(-time.Duration(rng.Int63n(int64(50 * ms))))
			waiting, running := rng.Intn(4), rng.Intn(4)+sb.decodingLen()
			sb.reconcile(scrape, waiting, running, sb.decodingLen(), 0, now)
			plain.reconcile(scrape, waiting, running, sb.decodingLen(), 0, now)
		}
		check(now)
	}
}

// With unlimited slots and contention/KV penalties off, the scoreboard matches
// the plain ledger.
func TestScoreboard_UnlimitedSlotsEqualTheLedger(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	for trial := 0; trial < 50; trial++ {
		sb := newScoreboardLedger(testStep, testScoreboard(0, 20*ms))
		plain := newScoreboardLedger(testStep, nil)
		randomLedgerOps(t, rng, sb, plain, false, func(now time.Time) {
			w := time.Duration(1+rng.Int63n(2000)) * ms
			require.InDelta(t, float64(plain.backlog(now)+w), float64(sb.project(now, w).ttft), float64(time.Microsecond))
		})
	}
}

// With single-token outputs, no slot is held past prefill, so any slot cap
// matches the plain ledger.
func TestScoreboard_SingleTokenOutputsEqualTheLedger(t *testing.T) {
	rng := rand.New(rand.NewSource(8))
	for trial := 0; trial < 50; trial++ {
		sb := newScoreboardLedger(testStep, testScoreboard(1+rng.Intn(3), 20*ms))
		plain := newScoreboardLedger(testStep, nil)
		randomLedgerOps(t, rng, sb, plain, true, func(now time.Time) {
			w := time.Duration(1+rng.Int63n(2000)) * ms
			require.InDelta(t, float64(plain.backlog(now)+w), float64(sb.project(now, w).ttft), float64(time.Microsecond))
		})
	}
}

// Two slots held by decodes freeing at 1.1 s and 1.2 s: a request at 0.3 s is
// admitted at the earlier release (1.1 s) and streams at 1.2 s.
func TestScoreboard_FullSlotsWaitForTheEarliestCompletion(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	l := newScoreboardLedger(testStep, testScoreboard(2, 20*ms))
	for i, id := range []string{"a", "b"} {
		l.addWithOutput(id, t0, 100*ms, 51) // holds slot 50 * 20 ms = 1 s
		l.firstToken(id, t0.Add(time.Duration(i+1)*100*ms))
	}
	p := l.project(t0.Add(300*ms), 100*ms)
	assert.Equal(t, 800*ms, p.admit)
	assert.Equal(t, 900*ms, p.ttft)
	assert.Equal(t, 800*ms, p.idle)
	assert.Equal(t, 2, p.busy)
	assert.Equal(t, 2, p.slots)

	l.endDecode("a")
	assert.Equal(t, 100*ms, l.project(t0.Add(300*ms), 100*ms).ttft)
}

// One slot held by a decode freeing at 1 s, two 0.2 s prefills queued (10
// tokens out each): b starts at 1.0 s, streams at 1.2 s, and holds the slot to
// 1.38 s; c streams at 1.58 s and holds it to 1.76 s; the new request streams
// at 1.86 s.
func TestScoreboard_BacklogBehindFullSlots(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	l := newScoreboardLedger(testStep, testScoreboard(1, 20*ms))
	l.addWithOutput("a", t0, 0, 51)
	l.firstToken("a", t0)
	l.addWithOutput("b", t0, 200*ms, 10)
	l.addWithOutput("c", t0, 200*ms, 10)
	assert.Equal(t, 1860*ms, l.project(t0, 100*ms).ttft)
}

// A decode past its predicted last token holds its slot one TPOT from now.
func TestScoreboard_OverdueDecodeHoldsOneTPOT(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	l := newScoreboardLedger(testStep, testScoreboard(1, 20*ms))
	l.addWithOutput("a", t0, 100*ms, 3)
	l.firstToken("a", t0.Add(100*ms)) // predicted last token at 0.14 s
	assert.Equal(t, 120*ms, l.project(t0.Add(time.Second), 100*ms).ttft)
}

// With OverdueHoldFraction > 0, an uncapped (or higher max_tokens) decode
// retains overdueHoldFraction * hold(out) past crossover, while a decode capped
// at or below out by client max_tokens clamps to one TPOT once overdue.
func TestScoreboard_OverdueHoldFraction(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	sbCfg := &ScoreboardConfig{Slots: 1, TPOTMs: 20, OverdueHoldFraction: 0.5}

	for _, tc := range []struct {
		name      string
		out       float64
		maxOut    float64
		elapsed   time.Duration
		wantAdmit time.Duration
	}{
		{name: "uncapped before crossover", out: 51, maxOut: 0, elapsed: 400 * ms, wantAdmit: 600 * ms},
		{name: "uncapped at crossover", out: 51, maxOut: 0, elapsed: 500 * ms, wantAdmit: 500 * ms},
		{name: "uncapped overdue", out: 51, maxOut: 0, elapsed: 1500 * ms, wantAdmit: 500 * ms},
		{name: "capped at out before finish", out: 51, maxOut: 51, elapsed: 600 * ms, wantAdmit: 400 * ms},
		{name: "capped at out overdue", out: 51, maxOut: 51, elapsed: 1500 * ms, wantAdmit: 20 * ms},
		{name: "higher cap mid tail", out: 51, maxOut: 61, elapsed: 600 * ms, wantAdmit: 500 * ms},
		{name: "higher cap near max_tokens", out: 51, maxOut: 61, elapsed: 1000 * ms, wantAdmit: 200 * ms},
		{name: "higher cap past max_tokens", out: 51, maxOut: 61, elapsed: 1500 * ms, wantAdmit: 20 * ms},
	} {
		t.Run(tc.name, func(t *testing.T) {
			l := newScoreboardLedger(testStep, newScoreboard(sbCfg))
			l.addWithOutputCap("a", t0, 0, tc.out, tc.maxOut)
			l.firstToken("a", t0)
			p := l.project(t0.Add(tc.elapsed), 100*ms)
			assert.Equal(t, tc.wantAdmit, p.admit)
			assert.Equal(t, tc.wantAdmit+100*ms, p.ttft)
		})
	}
}

// ObserveSlots infers C from confirmed admission-stall episodes, ignores
// mid-step arrivals and prefill token-budget waits, recovers upward on higher
// post-stall running counts, and tracks genuine shrinkage once old episodes age out.
func TestScoreboard_ObservedSlots(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	l := newScoreboardLedger(testStep, newScoreboard(&ScoreboardConfig{Slots: 8, ObserveSlots: true}))
	at := func(k int) time.Time { return t0.Add(time.Duration(k) * 50 * ms) }
	slots := func() int {
		l.mu.Lock()
		defer l.mu.Unlock()
		return l.slotsLocked()
	}

	k := 1
	for ; k <= 10; k++ {
		l.reconcile(at(k), 0, 20, 0, 0, at(k)) // nothing waiting: no sample
	}
	assert.Equal(t, 8, slots())

	// Single-scrape mid-step arrival (< testStep = 200 ms): ignored.
	l.reconcile(at(k), 1, 2, 0, 0, at(k))
	k++
	l.reconcile(at(k), 0, 3, 0, 0, at(k))
	k++
	assert.Equal(t, 8, slots(), "mid-step arrival must not set C")

	// Long prefill spending token budget (admitted == 1 > 0): ignored.
	l.addWithOutput("pf", at(k), 2*time.Second, 1)
	l.addWithOutput("queued", at(k), 100*ms, 1)
	k++
	for i := 0; i < 10; i++ {
		l.reconcile(at(k), 1, 1, 0, 0, at(k))
		k++
	}
	assert.Equal(t, 8, slots(), "prefill token-budget wait must not set C")
	l.firstToken("pf", at(k))
	l.endDecode("pf")
	l.firstToken("queued", at(k))
	l.endDecode("queued")
	k++

	// Confirmed stall at running = 5 across >= testStep (4 intervals = 200 ms).
	for i := 0; i < 4; i++ {
		l.reconcile(at(k), 3, 5, 0, 0, at(k))
		k++
	}
	assert.Equal(t, 8, slots(), "stall shorter than step")
	l.reconcile(at(k), 3, 5, 0, 0, at(k))
	k++
	assert.Equal(t, 5, slots())

	// Brief mid-step arrival at running = 2 does not lower C.
	l.reconcile(at(k), 1, 2, 0, 0, at(k))
	k++
	assert.Equal(t, 5, slots())

	// Higher post-stall running count raises C.
	l.reconcile(at(k), 0, 7, 0, 0, at(k))
	k++
	assert.Equal(t, 7, slots())

	// Genuine shrinkage to 4 after observedSlotsWindow distinct episodes flush the window.
	for ep := 0; ep < observedSlotsWindow; ep++ {
		l.reconcile(at(k), 0, 4, 0, 0, at(k))
		k++
		for i := 0; i <= 4; i++ {
			l.reconcile(at(k), 2, 4, 0, 0, at(k))
			k++
		}
	}
	assert.Equal(t, 4, slots())
}

// Once one endpoint confirms a slot cap, sibling endpoints with no local stall
// yet use max(poolObserved, maxRunningEver).
func TestScoreboard_ObservedSlotsSharedWithColdEndpoint(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	sb := newScoreboard(&ScoreboardConfig{ObserveSlots: true})
	hot := newScoreboardLedger(testStep, sb)
	cold := newScoreboardLedger(testStep, sb)
	warm := newScoreboardLedger(testStep, sb)
	at := func(k int) time.Time { return t0.Add(time.Duration(k) * 50 * ms) }

	warm.reconcile(at(1), 0, 10, 0, 0, at(1))
	for i := 0; i <= 4; i++ {
		hot.reconcile(at(2+i), 2, 8, 0, 0, at(2+i))
	}
	assert.Equal(t, 8, hot.project(at(10), 100*ms).slots)
	assert.Equal(t, 8, cold.project(at(10), 100*ms).slots)
	assert.Equal(t, 10, warm.project(at(10), 100*ms).slots)
}

// When active decodes exceed the current slot cap, a new request waits until
// active count drops below C.
func TestScoreboard_OverCapacityHeapDrain(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	l := newScoreboardLedger(testStep, testScoreboard(2, 20*ms))
	for i, id := range []string{"a", "b", "c"} {
		l.addWithOutput(id, t0, 0, float64(50*(i+1)+1)) // free at 1 s, 2 s, 3 s
		l.firstToken(id, t0)
	}
	p := l.project(t0, 100*ms)
	assert.Equal(t, 2*time.Second, p.admit)
	assert.Equal(t, 2100*ms, p.ttft)
}

func TestScoreboard_TPOTFollowsCompletionsAndStaysPositive(t *testing.T) {
	s := testScoreboard(0, 10*ms)
	t0 := time.Unix(1_000_000, 0)
	s.observeTPOT(t0, t0.Add(time.Second), 1) // single token: no TPOT sample
	assert.Equal(t, 10*ms, s.tpot())
	for i := 0; i < 200; i++ {
		s.observeTPOT(t0, t0.Add(2*time.Second), 101) // 20 ms per token
	}
	assert.InDelta(t, float64(20*ms), float64(s.tpot()), float64(100*time.Microsecond))

	// Extreme sub-nanosecond completion samples never truncate tpot to zero.
	fast := testScoreboard(0, time.Nanosecond)
	for i := 0; i < 100; i++ {
		fast.observeTPOT(t0, t0.Add(time.Nanosecond), 1000)
	}
	assert.GreaterOrEqual(t, fast.tpot(), time.Nanosecond)
}

func TestScoreboard_ReconcileReadsDecodingAtomically(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	l := newScoreboardLedger(testStep, testScoreboard(16, 20*ms))
	l.addWithOutput("dec", t0, 50*ms, 100)
	l.firstToken("dec", t0.Add(50*ms))
	l.addWithOutput("pf", t0.Add(60*ms), 300*ms, 100)

	// Pass decoding = -1 so reconcileWithKV uses len(l.decoding) == 1 under l.mu.
	require.True(t, l.reconcileWithKV(t0.Add(100*ms), 0, 2, -1, 0.2, 0, t0.Add(100*ms)))
	q := l.queueState()
	assert.Equal(t, 1, q.decoding)
	assert.Equal(t, 1, q.admitted)
	assert.Equal(t, 0, q.queued)
}

func TestScoreboardConfigValidation(t *testing.T) {
	for _, tc := range []struct {
		name    string
		cfg     Config
		wantErr string
	}{
		{name: "negative slots", cfg: Config{TTFTEstimator: &TTFTEstimatorConfig{
			PrefillCostCurve: linearCurve(), Scoreboard: &ScoreboardConfig{Slots: -1}}}, wantErr: "scoreboard.slots"},
		{name: "observe without scrapes", cfg: Config{TTFTEstimator: &TTFTEstimatorConfig{
			PrefillCostCurve: linearCurve(), Scoreboard: &ScoreboardConfig{ObserveSlots: true}}}, wantErr: "observeSlots requires"},
		{name: "negative overdueHoldFraction", cfg: Config{TTFTEstimator: &TTFTEstimatorConfig{
			PrefillCostCurve: linearCurve(), Scoreboard: &ScoreboardConfig{Slots: 4, OverdueHoldFraction: -0.1}}}, wantErr: "scoreboard.overdueHoldFraction"},
		{name: "overdueHoldFraction above 1", cfg: Config{TTFTEstimator: &TTFTEstimatorConfig{
			PrefillCostCurve: linearCurve(), Scoreboard: &ScoreboardConfig{Slots: 4, OverdueHoldFraction: 1.1}}}, wantErr: "scoreboard.overdueHoldFraction"},
		{name: "negative decodeContentionFactor", cfg: Config{TTFTEstimator: &TTFTEstimatorConfig{
			PrefillCostCurve: linearCurve(), Scoreboard: &ScoreboardConfig{Slots: 4, DecodeContentionFactor: -0.01}}}, wantErr: "scoreboard.decodeContentionFactor"},
		{name: "negative kvHighWater", cfg: Config{TTFTEstimator: &TTFTEstimatorConfig{
			PrefillCostCurve: linearCurve(), StartTime: StartTimeEngineQueue, Scoreboard: &ScoreboardConfig{Slots: 4, KVHighWater: -0.1}}}, wantErr: "scoreboard.kvHighWater"},
		{name: "kvHighWater at 1", cfg: Config{TTFTEstimator: &TTFTEstimatorConfig{
			PrefillCostCurve: linearCurve(), StartTime: StartTimeEngineQueue, Scoreboard: &ScoreboardConfig{Slots: 4, KVHighWater: 1.0}}}, wantErr: "scoreboard.kvHighWater"},
		{name: "kvHighWater without scrapes", cfg: Config{TTFTEstimator: &TTFTEstimatorConfig{
			PrefillCostCurve: linearCurve(), Scoreboard: &ScoreboardConfig{Slots: 4, KVHighWater: 0.85}}}, wantErr: "kvHighWater requires"},
		{name: "ok", cfg: Config{TTFTEstimator: &TTFTEstimatorConfig{
			PrefillCostCurve: linearCurve(), StartTime: StartTimeEngineQueue,
			Scoreboard: &ScoreboardConfig{Slots: 256, ObserveSlots: true, TPOTMs: 12, OverdueHoldFraction: 0.5, DecodeContentionFactor: 0.05, KVHighWater: 0.85}}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			raw, err := json.Marshal(tc.cfg)
			require.NoError(t, err)
			_, err = InFlightLoadProducerFactory("sb-validate-"+strings.ReplaceAll(tc.name, " ", "-"),
				json.NewDecoder(bytes.NewReader(raw)), testutils.NewTestHandle(context.Background()))
			if tc.wantErr == "" {
				require.NoError(t, err)
			} else {
				require.ErrorContains(t, err, tc.wantErr)
			}
		})
	}
}

func dispatchWithMaxTokens(t *testing.T, p *InFlightLoadProducer, id string, inputTokens int, maxTokens int64, endpoint fwksched.Endpoint) *fwksched.InferenceRequest {
	t.Helper()
	req := makeTokenRequest(id, inputTokens)
	req.Body.MaxOutputTokens = &maxTokens
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{endpoint}}},
	}
	require.NoError(t, p.PreRequest(context.Background(), req, res))
	req.SchedulingResult = res
	return req
}

// End-to-end through the producer without ttftPredictionMetrics enabled:
// sequence slots stay held until EndOfStream and TPOT updates from completions.
func TestScoreboard_ProducerHoldsSlotsUntilLastChunk(t *testing.T) {
	p, clock := newConfiguredProducer(t, "sb-producer", Config{
		TTFTEstimator: &TTFTEstimatorConfig{
			PrefillCostCurve: linearCurve(),
			Scoreboard:       &ScoreboardConfig{Slots: 1, TPOTMs: 10},
		},
	})
	a, b := newStubSchedulingEndpoint("a"), newStubSchedulingEndpoint("b")
	dec := dispatchWithMaxTokens(t, p, "dec", 100, 101, a)
	dispatchWithMaxTokens(t, p, "pf", 300, 1, b)
	clock.advance(100 * time.Millisecond)
	p.ResponseBody(context.Background(), dec, &fwkrh.Response{StartOfStream: true}, nil)

	assert.InDelta(t, 1.1, p.estimatedTTFTSeconds(a, 100), 1e-6, "waits for the decode's slot")
	assert.InDelta(t, 0.3, p.estimatedTTFTSeconds(b, 100), 1e-6, "0.2 s of prefill left plus 0.1 s")

	clock.advance(500 * time.Millisecond)
	p.ResponseBody(context.Background(), dec, &fwkrh.Response{
		EndOfStream:      true,
		TerminationCause: fwkrh.TerminationCauseNatural,
		Usage:            fwkrequest.Usage{CompletionTokens: 51},
	}, nil)
	assert.InDelta(t, 0.1, p.estimatedTTFTSeconds(a, 100), 1e-6, "slot free at last chunk")
	assert.InDelta(t, 0.2, p.estimatedTTFTSeconds(a, 200), 1e-6, "scales with prompt tokens")
	assert.Equal(t, 10*ms, p.scoreboard.tpot())
}

// OverdueHoldFraction respects client max_tokens end to end.
func TestScoreboard_ProducerOverdueHoldRespectsClientCap(t *testing.T) {
	p, clock := newConfiguredProducer(t, "sb-overdue-producer", Config{
		TTFTEstimator: &TTFTEstimatorConfig{
			PrefillCostCurve: linearCurve(),
			Scoreboard:       &ScoreboardConfig{Slots: 1, TPOTMs: 10, OverdueHoldFraction: 0.5},
		},
	})
	heavy, capped := newStubSchedulingEndpoint("heavy"), newStubSchedulingEndpoint("capped")
	reqHeavy := dispatchWithMaxTokens(t, p, "heavy-req", 100, 5000, heavy)   // out = 1000, maxOut = 5000
	reqCapped := dispatchWithMaxTokens(t, p, "capped-req", 100, 101, capped) // out = 101, maxOut = 101
	clock.advance(100 * time.Millisecond)
	p.ResponseBody(context.Background(), reqHeavy, &fwkrh.Response{StartOfStream: true}, nil)
	p.ResponseBody(context.Background(), reqCapped, &fwkrh.Response{StartOfStream: true}, nil)

	clock.advance(12 * time.Second)
	assert.InDelta(t, 5.095, p.estimatedTTFTSeconds(heavy, 100), 1e-6)
	assert.InDelta(t, 0.11, p.estimatedTTFTSeconds(capped, 100), 1e-6)
}

func TestScoreboard_DecodeContentionPrefersLessLoadedEndpoint(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	sb := newScoreboard(&ScoreboardConfig{Slots: 256, TPOTMs: 20, DecodeContentionFactor: 0.05})
	busy := newScoreboardLedger(testStep, sb)
	cool := newScoreboardLedger(testStep, sb)
	idle := newScoreboardLedger(testStep, sb)

	for i := 0; i < 10; i++ {
		id := fmt.Sprintf("b%d", i)
		busy.addWithOutput(id, t0, 10*ms, 100)
		busy.firstToken(id, t0)
	}
	cool.addWithOutput("c0", t0, 10*ms, 100)
	cool.firstToken("c0", t0)

	// Idle pays zero contention; cool (busy=1) pays (0.5 + 0.05)*20ms = 11ms;
	// busy (busy=10) pays (0.5 + 0.5)*20ms = 20ms.
	assert.Equal(t, 50*ms, idle.project(t0, 50*ms).ttft)
	assert.Equal(t, 61*ms, cool.project(t0, 50*ms).ttft)
	assert.Equal(t, 70*ms, busy.project(t0, 50*ms).ttft)

	// When pool-wide TPOT rises to 60 ms/token, steps <= 1.0 scales with poolTPOT.
	for i := 0; i < 200; i++ {
		sb.observeTPOT(t0, t0.Add(6*time.Second), 101)
	}
	assert.Equal(t, 50*ms, idle.project(t0, 50*ms).ttft)
	assert.InDelta(t, float64(83*ms), float64(cool.project(t0, 50*ms).ttft), float64(time.Millisecond))
	assert.InDelta(t, float64(110*ms), float64(busy.project(t0, 50*ms).ttft), float64(time.Millisecond))
}

func TestScoreboard_DecodeContentionStaysLinearAtHighBusy(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	sb := newScoreboard(&ScoreboardConfig{Slots: 256, TPOTMs: 15, DecodeContentionFactor: 0.05})
	podAt20 := newScoreboardLedger(68*ms, sb) // boundary steps = 1.0
	podA := newScoreboardLedger(68*ms, sb)    // busy = 61
	podB := newScoreboardLedger(68*ms, sb)    // busy = 74

	for i := 0; i < 20; i++ {
		id := fmt.Sprintf("m%d", i)
		podAt20.addWithOutput(id, t0, 10*ms, 1000)
		podAt20.firstToken(id, t0)
	}
	for i := 0; i < 61; i++ {
		id := fmt.Sprintf("a%d", i)
		podA.addWithOutput(id, t0, 10*ms, 1000)
		podA.firstToken(id, t0)
	}
	for i := 0; i < 74; i++ {
		id := fmt.Sprintf("b%d", i)
		podB.addWithOutput(id, t0, 10*ms, 1000)
		podB.firstToken(id, t0)
	}
	for i := 0; i < 200; i++ {
		sb.observeTPOT(t0, t0.Add(8*time.Second), 101) // 80 ms/tok pool-wide
	}

	p20 := podAt20.project(t0, 20*ms)
	pA := podA.project(t0, 20*ms)
	pB := podB.project(t0, 20*ms)
	// Continuity at steps = 1.0 (active = 20): 20 ms + 1.5 * 80 ms = 140 ms.
	assert.InDelta(t, float64(140*ms), float64(p20.ttft), float64(time.Millisecond))
	// Beyond steps = 1.0, marginal growth is linear in initTPOT (15 ms):
	// active = 61 (steps = 3.05): 20 + 120 + 2.05 * 15 = 170.75 ms
	// active = 74 (steps = 3.70): 20 + 120 + 2.70 * 15 = 180.50 ms
	assert.InDelta(t, float64(170750*time.Microsecond), float64(pA.ttft), float64(time.Millisecond))
	assert.InDelta(t, float64(180500*time.Microsecond), float64(pB.ttft), float64(time.Millisecond))
	assert.Greater(t, pB.ttft, pA.ttft)
	assert.Less(t, pB.ttft, 200*ms)
}

func TestScoreboard_KVHighWaterSpillsBeforeSaturation(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	sb := newScoreboard(&ScoreboardConfig{
		Slots:                  256,
		ObserveSlots:           true,
		TPOTMs:                 20,
		OverdueHoldFraction:    0.5,
		DecodeContentionFactor: 0.05,
		KVHighWater:            0.85,
	})
	hot := newScoreboardLedger(testStep, sb)
	cool := newScoreboardLedger(testStep, sb)

	for i := 0; i < 20; i++ {
		id := fmt.Sprintf("r%d", i)
		hot.addWithOutput(id, t0, 10*ms, 101)
		hot.firstToken(id, t0)
		cool.addWithOutput(id, t0, 10*ms, 101)
		cool.firstToken(id, t0)
	}
	scrape := t0.Add(50 * ms)
	hot.reconcileWithKV(scrape, 0, 20, 20, 0.95, 0, scrape)
	cool.reconcileWithKV(scrape, 0, 20, 20, 0.65, 0, scrape)

	pHot := hot.project(t0.Add(100*ms), 10*ms)
	pCool := cool.project(t0.Add(100*ms), 10*ms)
	assert.Equal(t, 256, pHot.slots)
	assert.Equal(t, time.Duration(0), pHot.admit)
	assert.Equal(t, 256, pCool.slots)
	assert.Equal(t, time.Duration(0), pCool.admit)
	assert.Less(t, pCool.ttft, pHot.ttft)
	wantPenalty := ((0.95 - 0.85) / (1.0 - 0.85)) * float64(2*testStep)
	assert.InDelta(t, wantPenalty, float64(pHot.ttft-pCool.ttft), float64(time.Millisecond))

	// Dropping below kvHighWater clears the penalty.
	scrape2 := t0.Add(200 * ms)
	hot.reconcileWithKV(scrape2, 0, 20, 20, 0.80, 0, scrape2)
	pHotCool := hot.project(t0.Add(250*ms), 10*ms)
	assert.Equal(t, pCool.ttft, pHotCool.ttft)

	// Stale high-KV scrape past kvHighWaterMaxAge expires cleanly.
	scrape3 := t0.Add(300 * ms)
	hot.reconcileWithKV(scrape3, 0, 20, 20, 0.96, 0, scrape3)
	pStale := hot.project(scrape3.Add(kvHighWaterMaxAge+time.Second), 10*ms)
	assert.Equal(t, pCool.ttft, pStale.ttft)
}

func TestScoreboard_KVHighWaterPreservesAffinityUnderSymmetricSaturation(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	step := 68 * ms
	sb := newScoreboard(&ScoreboardConfig{
		Slots:                  256,
		ObserveSlots:           true,
		TPOTMs:                 20,
		OverdueHoldFraction:    0.5,
		DecodeContentionFactor: 0.05,
		KVHighWater:            0.85,
	})
	podA := newScoreboardLedger(step, sb)
	podB := newScoreboardLedger(step, sb)
	podCool := newScoreboardLedger(step, sb)

	for i := 0; i < 60; i++ {
		id := fmt.Sprintf("d%d", i)
		for _, l := range []*ttftLedger{podA, podB, podCool} {
			l.addWithOutput(id, t0, 10*ms, 1000)
			l.firstToken(id, t0)
		}
	}
	scrape := t0.Add(50 * ms)
	podA.reconcileWithKV(scrape, 5, 60, 60, 0.98, 0, scrape)
	podB.reconcileWithKV(scrape, 4, 60, 60, 0.95, 0, scrape)
	podCool.reconcileWithKV(scrape, 0, 60, 60, 0.70, 0, scrape)

	pA := podA.project(t0.Add(100*ms), 10*ms)
	pB := podB.project(t0.Add(100*ms), 10*ms)
	pCool := podCool.project(t0.Add(100*ms), 10*ms)

	assert.Equal(t, 256, pA.slots)
	assert.Equal(t, 256, pB.slots)
	assert.Equal(t, time.Duration(0), pA.admit)
	assert.Equal(t, time.Duration(0), pB.admit)

	assert.Greater(t, pA.ttft, pB.ttft)
	assert.Greater(t, pB.ttft, pCool.ttft)
	assert.Greater(t, pA.ttft-pCool.ttft, 50*ms)
	assert.Less(t, pA.ttft-pB.ttft, 50*ms)

	// Readings above 1.0 (including +Inf) clamp excess to 1.0.
	scrape2 := t0.Add(200 * ms)
	podA.reconcileWithKV(scrape2, 5, 60, 60, 1.05, 0, scrape2)
	assert.Equal(t, 2*step, podA.project(t0.Add(250*ms), 10*ms).ttft-pCool.ttft)

	scrapeInf := t0.Add(260 * ms)
	podA.reconcileWithKV(scrapeInf, 5, 60, 60, math.Inf(1), 0, scrapeInf)
	assert.Equal(t, 2*step, podA.project(t0.Add(270*ms), 10*ms).ttft-pCool.ttft)

	// NaN KV readings produce zero penalty.
	scrapeNaN := t0.Add(280 * ms)
	podA.reconcileWithKV(scrapeNaN, 5, 60, 60, math.NaN(), 0, scrapeNaN)
	assert.Equal(t, pCool.ttft, podA.project(t0.Add(290*ms), 10*ms).ttft)
}

func TestScoreboard_ObserveSlotsIgnoresKVPressureStall(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	l := newScoreboardLedger(testStep, newScoreboard(&ScoreboardConfig{
		Slots:        256,
		ObserveSlots: true,
		KVHighWater:  0.85,
	}))
	at := func(k int) time.Time { return t0.Add(time.Duration(k) * 50 * ms) }
	slots := func() int {
		l.mu.Lock()
		defer l.mu.Unlock()
		return l.slotsLocked()
	}

	k := 1
	for i := 0; i < 8; i++ {
		l.reconcileWithKV(at(k), 4, 15, 15, 0.78, 0, at(k))
		k++
	}
	assert.Equal(t, 256, slots())

	for i := 0; i < 8; i++ {
		l.reconcileWithKV(at(k), 20, 75, 75, 0.95, 0, at(k))
		k++
	}
	assert.Equal(t, 256, slots())

	// NaN kvUsage is ignored conservatively.
	for i := 0; i < 6; i++ {
		l.reconcileWithKV(at(k), 20, 72, 72, math.NaN(), 0, at(k))
		k++
	}
	assert.Equal(t, 256, slots())

	// Crossing 0.75 mid-episode resets without recording.
	l.reconcileWithKV(at(k), 5, 70, 70, 0.70, 0, at(k))
	k++
	l.reconcileWithKV(at(k), 5, 70, 70, 0.73, 0, at(k))
	k++
	for i := 0; i < 5; i++ {
		l.reconcileWithKV(at(k), 5, 70, 70, 0.75, 0, at(k))
		k++
	}
	assert.Equal(t, 256, slots())

	// Genuine sequence-slot stall below observeSlotsMaxKVUsage infers C = 8.
	for i := 0; i <= 4; i++ {
		l.reconcileWithKV(at(k), 3, 8, 8, 0.12, 0, at(k))
		k++
	}
	assert.Equal(t, 8, slots())
}

func TestScoreboard_ProducerDecodeContentionAndKVHighWater(t *testing.T) {
	p, clock := newConfiguredProducer(t, "sb-kv-contention-producer", Config{
		TTFTEstimator: &TTFTEstimatorConfig{
			PrefillCostCurve: linearCurve(),
			StartTime:        StartTimeEngineQueue,
			EngineStepTokens: 100, // 100 ms step -> 2*step = 200 ms
			Scoreboard: &ScoreboardConfig{
				Slots:                  256,
				ObserveSlots:           true,
				TPOTMs:                 20,
				OverdueHoldFraction:    0.5,
				DecodeContentionFactor: 0.05,
				KVHighWater:            0.85,
			},
		},
	})
	hot, cool := newStubSchedulingEndpoint("hot"), newStubSchedulingEndpoint("cool")
	for i := 0; i < 4; i++ {
		reqHot := dispatchWithMaxTokens(t, p, fmt.Sprintf("h-%d", i), 100, 200, hot)
		reqCool := dispatchWithMaxTokens(t, p, fmt.Sprintf("c-%d", i), 100, 200, cool)
		clock.advance(10 * time.Millisecond)
		p.ResponseBody(context.Background(), reqHot, &fwkrh.Response{StartOfStream: true}, nil)
		p.ResponseBody(context.Background(), reqCool, &fwkrh.Response{StartOfStream: true}, nil)
	}
	hot.metrics = &datalayer.Metrics{
		UpdateTime:          clock.now(),
		RunningRequestsSize: 4,
		KVCacheUsagePercent: 0.96,
	}
	cool.metrics = &datalayer.Metrics{
		UpdateTime:          clock.now(),
		RunningRequestsSize: 4,
		KVCacheUsagePercent: 0.50,
	}

	probe := makeTokenRequest("probe", 100)
	require.NoError(t, p.Produce(context.Background(), probe, []fwksched.Endpoint{hot, cool}))
	hotTTFT := p.estimatedTTFTSeconds(hot, 100)
	coolTTFT := p.estimatedTTFTSeconds(cool, 100)
	// hot pays smooth KV penalty ((0.96 - 0.85) / 0.15) * 200 ms = 146.7 ms
	// on top of 100 ms prefill + 14 ms contention (260.7 ms), while cool stays at 114 ms.
	assert.InDelta(t, 0.114, coolTTFT, 1e-3)
	assert.InDelta(t, 0.114+0.2*(0.96-0.85)/0.15, hotTTFT, 1e-3)
	assert.Greater(t, hotTTFT-coolTTFT, 0.1)
	assert.Less(t, hotTTFT, 0.35)
}

func TestScoreboard_TPOTForActiveScalesLinearlyAndCaps(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	sb := newScoreboard(&ScoreboardConfig{Slots: 256, TPOTMs: 15, DecodeContentionFactor: 0.05})

	// Before any active-concurrency sample (or when poolTPOT <= initTPOT),
	// tpotForActive returns poolTPOT unchanged.
	assert.Equal(t, 15*ms, sb.tpotForActive(48))
	for i := 0; i < 100; i++ {
		sb.observeTPOTWithActive(t0, t0.Add(1*time.Second), 101, 15) // 10 ms < 15 ms initTPOT
	}
	assert.Equal(t, sb.tpot(), sb.tpotForActive(48))

	// When poolTPOT rises to 50 ms at poolActive = 35:
	// slope = (50 - 15) / 35 = 1 ms/seq.
	sbHigh := newScoreboard(&ScoreboardConfig{Slots: 256, TPOTMs: 15, DecodeContentionFactor: 0.05})
	for i := 0; i < 300; i++ {
		sbHigh.observeTPOTWithActive(t0, t0.Add(5*time.Second), 101, 35) // 50 ms/tok at active=35
	}
	assert.InDelta(t, float64(35*ms), float64(sbHigh.tpotForActive(20)), float64(time.Millisecond))
	assert.InDelta(t, float64(63*ms), float64(sbHigh.tpotForActive(48)), float64(time.Millisecond))
	assert.InDelta(t, float64(150*ms), float64(sbHigh.tpotForActive(500)), float64(2*time.Millisecond))

	// Contention spread between active=20 and active=48 reflects per-endpoint
	// step scaling (+63 ms vs +21 ms under flat poolTPOT).
	pod20 := newScoreboardLedger(68*ms, sbHigh)
	pod48 := newScoreboardLedger(68*ms, sbHigh)
	for i := 0; i < 20; i++ {
		id := fmt.Sprintf("a%d", i)
		pod20.addWithOutput(id, t0, 10*ms, 1000)
		pod20.firstToken(id, t0)
	}
	for i := 0; i < 48; i++ {
		id := fmt.Sprintf("b%d", i)
		pod48.addWithOutput(id, t0, 10*ms, 1000)
		pod48.firstToken(id, t0)
	}
	p20 := pod20.project(t0, 20*ms)
	p48 := pod48.project(t0, 20*ms)
	assert.Equal(t, 20, p20.decoding)
	assert.Equal(t, 48, p48.decoding)
	assert.InDelta(t, float64(63*ms), float64(p48.ttft-p20.ttft), float64(2*time.Millisecond))
}

func TestScoreboard_ProducerStreamingTPOTConvergesBeforeEOS(t *testing.T) {
	p, clock := newConfiguredProducer(t, "sb-stream-tpot", Config{
		TTFTEstimator: &TTFTEstimatorConfig{
			PrefillCostCurve: linearCurve(),
			Scoreboard:       &ScoreboardConfig{Slots: 64, TPOTMs: 15, DecodeContentionFactor: 0.05},
		},
	})
	ep := newStubSchedulingEndpoint("a")
	reqs := make([]*fwksched.InferenceRequest, 20)
	for i := range reqs {
		reqs[i] = dispatchWithMaxTokens(t, p, fmt.Sprintf("r-%d", i), 100, 250, ep)
		p.ResponseBody(context.Background(), reqs[i], &fwkrh.Response{StartOfStream: true}, nil)
	}

	// Below minStreamingTPOTElapsed (500 ms), watermark is not consumed.
	clock.advance(200 * time.Millisecond)
	p.ResponseBody(context.Background(), reqs[0], &fwkrh.Response{StreamedEvents: 16}, nil)
	assert.Equal(t, 15*ms, p.scoreboard.tpot())

	// After 2.4 s (160 ms/token over 15 intervals), intermediate chunks at
	// StreamedEvents >= 16 update poolTPOT and poolActive long before EOS.
	clock.advance(2200 * time.Millisecond)
	for _, r := range reqs {
		p.ResponseBody(context.Background(), r, &fwkrh.Response{StreamedEvents: 18}, nil)
	}
	tpotAfter16 := p.scoreboard.tpot()
	assert.Greater(t, tpotAfter16, 80*ms, "poolTPOT should converge rapidly on streaming chunks")
	assert.InDelta(t, 20.0, math.Float64frombits(p.scoreboard.poolActiveBits.Load()), 0.5)

	// Chunks between watermarks (19..31) do not double-sample.
	p.ResponseBody(context.Background(), reqs[0], &fwkrh.Response{StreamedEvents: 25}, nil)
	assert.Equal(t, tpotAfter16, p.scoreboard.tpot())

	// Crossing the next geometric watermark (32, coalesced jump to 35) samples once.
	clock.advance(2720 * time.Millisecond) // total 5.12 s / 34 = 150.6 ms/tok
	p.ResponseBody(context.Background(), reqs[0], &fwkrh.Response{StreamedEvents: 35}, nil)
	assert.NotEqual(t, tpotAfter16, p.scoreboard.tpot())
}

func TestScoreboard_PublishEstimatedTTFTIncludesOwnAndDecoding(t *testing.T) {
	p, _ := newConfiguredProducer(t, "sb-pub-est", Config{
		TTFTEstimator: &TTFTEstimatorConfig{
			PrefillCostCurve:     linearCurve(),
			PublishEstimatedTTFT: true,
			Scoreboard:           &ScoreboardConfig{Slots: 16, TPOTMs: 20, DecodeContentionFactor: 0.05},
		},
	})
	ep := newStubSchedulingEndpoint("a")
	for i := 0; i < 3; i++ {
		r := dispatchWithMaxTokens(t, p, fmt.Sprintf("d-%d", i), 100, 200, ep)
		p.ResponseBody(context.Background(), r, &fwkrh.Response{StartOfStream: true}, nil)
	}
	probe := makeTokenRequest("probe", 100)
	require.NoError(t, p.Produce(context.Background(), probe, []fwksched.Endpoint{ep}))
	raw, ok := ep.Get(p.estimatedTTFTDk)
	require.True(t, ok)
	est := raw.(*attrconcurrency.EstimatedTTFT)
	assert.InDelta(t, 0.1, est.OwnSeconds, 1e-6)
	assert.Equal(t, 3, est.Decoding)
	assert.Greater(t, est.Seconds, est.OwnSeconds)
}

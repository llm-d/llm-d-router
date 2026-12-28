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

package internal

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	testclock "k8s.io/utils/clock/testing"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/registry"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/bandselection"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/bandselection/crossbandfairness"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/globalstrict"
	programaware "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/program-aware"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/roundrobin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/weightedfairshare"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/ordering/edf"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/ordering/fcfs"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/usagelimits"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/thunderagent"
)

// policyRig is a processor over a real FlowRegistry with real fairness, ordering and band selection policies, driven
// one dispatch cycle at a time.
type policyRig struct {
	t          *testing.T
	p          *Processor
	reg        contracts.FlowRegistry
	detector   *benchStageDetector
	clock      *testclock.FakeClock
	candidates *mocks.MockEndpointCandidates
	// order lists the request IDs the processor dispatched, in dispatch order, as their reservations record them.
	order []string
}

// recordingDetector is a benchStageDetector that records the request ID of every dispatch reservation.
type recordingDetector struct {
	*benchStageDetector
	rig *policyRig
}

func (d recordingDetector) ReserveDispatch(id string) bool {
	d.rig.order = append(d.rig.order, id)
	return true
}
func (d recordingDetector) ReleaseDispatch(string) bool { return true }

func newPolicyRig(t *testing.T, fairness, ordering string, bandSelection flowcontrol.BandSelectionPolicy, priorities ...int) *policyRig {
	t.Helper()
	ctx := t.Context()
	handle := plugin.NewEppHandle(ctx, nil, plugin.WithMetricsRecorder(prometheus.NewRegistry()))
	var (
		fp  plugin.Plugin
		err error
	)
	switch fairness {
	case globalstrict.GlobalStrictFairnessPolicyType:
		fp, err = globalstrict.GlobalStrictFairnessPolicyFactory(fairness, nil, handle)
	case roundrobin.RoundRobinFairnessPolicyType:
		fp, err = roundrobin.RoundRobinFairnessPolicyFactory(fairness, nil, handle)
	case weightedfairshare.WeightedFairShareFairnessPolicyType:
		fp, err = weightedfairshare.WeightedFairShareFairnessPolicyFactory(fairness, nil, handle)
	case programaware.ProgramAwarePluginType:
		fp, err = programaware.ProgramAwarePluginFactory(fairness, nil, handle)
	case thunderagent.ThunderAgentPluginType:
		fp, err = thunderagent.Factory(fairness, nil, handle)
	default:
		t.Fatalf("unknown fairness policy %q", fairness)
	}
	require.NoError(t, err)
	var op plugin.Plugin
	switch ordering {
	case fcfs.FCFSOrderingPolicyType:
		op, err = fcfs.FCFSOrderingPolicyFactory(ordering, nil, handle)
	case edf.EDFOrderingPolicyType:
		op, err = edf.EDFOrderingPolicyFactory(ordering, nil, handle)
	default:
		t.Fatalf("unknown ordering policy %q", ordering)
	}
	require.NoError(t, err)
	defaults := registry.PriorityBandPolicyDefaults{
		OrderingPolicy: op.(flowcontrol.OrderingPolicy),
		FairnessPolicy: fp.(flowcontrol.FairnessPolicy),
	}
	opts := make([]registry.ConfigOption, 0, len(priorities))
	for _, priority := range priorities {
		band, err := registry.NewPriorityBandConfig(priority, defaults)
		require.NoError(t, err)
		opts = append(opts, registry.WithPriorityBand(band))
	}
	cfg, err := registry.NewConfig(defaults, opts...)
	require.NoError(t, err)
	reg := registry.NewFlowRegistry(cfg, logr.Discard())
	if bandSelection == nil {
		bandSelection = bandselection.DefaultPolicy()
	}
	detector := &benchStageDetector{prefill: 0.5, decode: 0.5}
	clk := testclock.NewFakeClock(time.Now())
	candidates := &mocks.MockEndpointCandidates{Candidates: roleEndpoints(bylabel.RolePrefill, bylabel.RoleDecode)}
	r := &policyRig{t: t, reg: reg, detector: detector, clock: clk, candidates: candidates}
	r.p = NewProcessor(ctx, "rig-pool", reg, nil, recordingDetector{benchStageDetector: detector, rig: r}, candidates,
		usagelimits.DefaultPolicy(), bandSelection, clk, time.Minute, time.Hour, 100, logr.Discard(), nil)
	return r
}

// add queues a request of flow key; decodeOnly gives it a demand without prefill.
func (r *policyRig) add(id string, key flowcontrol.FlowKey, decodeOnly bool, ttl time.Duration) *FlowItem {
	r.t.Helper()
	require.NoError(r.t, r.reg.WithConnection(key, func(contracts.ActiveFlowConnection) error { return nil }))
	var req flowcontrol.FlowControlRequest = fwkfcmocks.NewMockFlowControlRequest(100, id, key)
	if decodeOnly {
		req = decodeOnlyRequest{req.(*fwkfcmocks.MockFlowControlRequest)}
	}
	item := NewItem(context.Background(), req, ttl, r.clock.Now(), r.clock, logr.Discard())
	r.p.enqueue(item)
	require.Nil(r.t, item.FinalState())
	r.clock.Step(time.Millisecond) // Distinct enqueue times keep FCFS order well defined.
	return item
}

// drain runs dispatch cycles until one dispatches nothing, and returns the IDs of the requests dispatched, in
// order. Each must have left flow control dispatched.
func (r *policyRig) drain(items ...*FlowItem) []string {
	r.t.Helper()
	from := len(r.order)
	for range 32 {
		if !r.p.dispatchCycle(r.t.Context()) {
			break
		}
	}
	order := slices.Clone(r.order[from:])
	for _, item := range items {
		if slices.Contains(order, item.OriginalRequest().ID()) {
			require.True(r.t, dispatched(item), "%s was reserved but not dispatched", item.OriginalRequest().ID())
		}
	}
	return order
}

// fairnessPolicies are the fairness policies the lane tests run against.
var fairnessPolicies = []string{
	globalstrict.GlobalStrictFairnessPolicyType,
	roundrobin.RoundRobinFairnessPolicyType,
	weightedfairshare.WeightedFairShareFairnessPolicyType,
	programaware.ProgramAwarePluginType,
	thunderagent.ThunderAgentPluginType,
}

// Every fairness and ordering policy picks over the prefill-free view of a band that prefill gates: the decode-only
// requests behind a prefill-needing head of the same flow dispatch, in the flow's own order, and the prefill-needing
// request dispatches once prefill frees.
func TestLanes_RealPolicies_PrefillGated(t *testing.T) {
	t.Parallel()
	for _, fairness := range fairnessPolicies {
		for _, ordering := range []string{fcfs.FCFSOrderingPolicyType, edf.EDFOrderingPolicyType} {
			t.Run(fairness+"/"+ordering, func(t *testing.T) {
				t.Parallel()
				r := newPolicyRig(t, fairness, ordering, nil, 0)
				a := flowcontrol.FlowKey{ID: "tenant-a", Priority: 0}
				b := flowcontrol.FlowKey{ID: "tenant-b", Priority: 0}
				full := r.add("a-full", a, false, time.Hour)
				a1 := r.add("a-1", a, true, time.Hour)
				a2 := r.add("a-2", a, true, time.Minute) // Earlier deadline: first under EDF.
				b1 := r.add("b-1", b, true, time.Hour)

				r.detector.prefill = 1.0
				order := r.drain(full, a1, a2, b1)
				assert.ElementsMatch(t, []string{"a-1", "a-2", "b-1"}, order)
				assert.False(t, dispatched(full), "the prefill-needing request waits for prefill")
				var tenantA []string
				for _, id := range order {
					if strings.HasPrefix(id, "a-") {
						tenantA = append(tenantA, id)
					}
				}
				if ordering == edf.EDFOrderingPolicyType {
					assert.Equal(t, []string{"a-2", "a-1"}, tenantA, "the lane keeps the flow's ordering policy")
				} else {
					assert.Equal(t, []string{"a-1", "a-2"}, tenantA)
				}

				r.detector.prefill = 0.5
				require.True(t, r.p.dispatchCycle(t.Context()))
				assert.True(t, dispatched(full))
			})
		}
	}
}

// Under cross-band fairness, a gated band's decode-only dispatch is charged to its band, and the higher band's
// prefill-needing request still goes first once prefill frees.
func TestLanes_CrossBandFairness_PrefillGated(t *testing.T) {
	t.Parallel()
	threshold := 0.0
	params, err := json.Marshal(map[string]any{"activationThreshold": threshold})
	require.NoError(t, err)
	policy, err := crossbandfairness.PolicyFactory("cbf", json.NewDecoder(strings.NewReader(string(params))), nil)
	require.NoError(t, err)
	r := newPolicyRig(t, globalstrict.GlobalStrictFairnessPolicyType, fcfs.FCFSOrderingPolicyType,
		policy.(flowcontrol.BandSelectionPolicy), 10, 0)
	high := flowcontrol.FlowKey{ID: "tenant", Priority: 10}
	low := flowcontrol.FlowKey{ID: "tenant", Priority: 0}
	highFull := r.add("high-full", high, false, time.Hour)
	low1 := r.add("low-1", low, true, time.Hour)
	low2 := r.add("low-2", low, true, time.Hour)
	low3 := r.add("low-3", low, true, time.Hour)

	r.detector.prefill = 1.0
	require.True(t, r.p.dispatchCycle(t.Context()))
	assert.True(t, dispatched(low1))
	assert.False(t, dispatched(highFull))

	r.detector.prefill = 0.5
	require.True(t, r.p.dispatchCycle(t.Context()))
	assert.True(t, dispatched(highFull), "the band charged for the lane dispatch is behind the higher band")
	require.True(t, r.p.dispatchCycle(t.Context()))
	require.True(t, r.p.dispatchCycle(t.Context()))
	assert.True(t, dispatched(low2))
	assert.True(t, dispatched(low3))
}

// With no endpoint that serves decode, a band that nothing gates must not let a request only decode can serve block
// the band: every fairness policy picks among the flows whose head can dispatch, so the requests that need prefill
// keep flowing, and the decode-only ones wait for a decode endpoint, then dispatch.
func TestLanes_RealPolicies_NoDecodeEndpoint(t *testing.T) {
	t.Parallel()
	for _, fairness := range fairnessPolicies {
		for _, ordering := range []string{fcfs.FCFSOrderingPolicyType, edf.EDFOrderingPolicyType} {
			t.Run(fairness+"/"+ordering, func(t *testing.T) {
				t.Parallel()
				r := newPolicyRig(t, fairness, ordering, nil, 0)
				r.candidates.Candidates = roleEndpoints(bylabel.RolePrefill)
				a := flowcontrol.FlowKey{ID: "tenant-a", Priority: 0}
				b := flowcontrol.FlowKey{ID: "tenant-b", Priority: 0}
				// The oldest request, with the earliest deadline, needs only decode: every policy would pick it first.
				probe := r.add("a-probe", a, true, time.Second)
				full := make([]*FlowItem, 0, 5)
				for i := range 4 {
					full = append(full, r.add(fmt.Sprintf("b-%d", i), b, false, time.Hour))
				}

				order := r.drain(append(full, probe)...)
				assert.Equal(t, []string{"b-0", "b-1", "b-2", "b-3"}, order)
				assert.Nil(t, probe.FinalState(), "the decode-only request waits for a decode endpoint")

				r.candidates.Candidates = roleEndpoints(bylabel.RolePrefill, bylabel.RoleDecode)
				assert.Equal(t, []string{"a-probe"}, r.drain(probe))
			})
		}
	}
}

// sustain tops flow key up to n queued requests.
func (r *policyRig) sustain(key flowcontrol.FlowKey, n int, decodeOnly bool, queued map[flowcontrol.FlowKey][]*FlowItem, seq *int) {
	r.t.Helper()
	live := queued[key][:0]
	for _, item := range queued[key] {
		if item.FinalState() == nil {
			live = append(live, item)
		}
	}
	for len(live) < n {
		*seq++
		live = append(live, r.add(fmt.Sprintf("%d/%d", key.Priority, *seq), key, decodeOnly, time.Hour))
	}
	queued[key] = live
}

// share returns the fraction of the dispatches in ids that came from priority.
func share(ids []string, priority int) float64 {
	n := 0
	for _, id := range ids {
		if strings.HasPrefix(id, fmt.Sprintf("%d/", priority)) {
			n++
		}
	}
	return float64(n) / float64(len(ids))
}

// Under cross-band fairness, two bands that both hold decode-only requests share the decode capacity prefill leaves
// open by their weights, for as long as prefill gates them, and keep sharing by weight when prefill frees and
// ordinary requests return: no band banks a claim from the gated period, so neither monopolizes the transition.
func TestLanes_CrossBandFairness_SustainedSharesAcrossTheGate(t *testing.T) {
	t.Parallel()
	params, err := json.Marshal(map[string]any{"activationThreshold": 0.0})
	require.NoError(t, err)
	policy, err := crossbandfairness.PolicyFactory("cbf", json.NewDecoder(strings.NewReader(string(params))), nil)
	require.NoError(t, err)
	r := newPolicyRig(t, globalstrict.GlobalStrictFairnessPolicyType, fcfs.FCFSOrderingPolicyType,
		policy.(flowcontrol.BandSelectionPolicy), 10, 0)
	high := flowcontrol.FlowKey{ID: "tenant", Priority: 10}
	low := flowcontrol.FlowKey{ID: "tenant", Priority: 0}
	queued := map[flowcontrol.FlowKey][]*FlowItem{}
	seq := 0
	run := func(cycles int, decodeOnly bool) []string {
		from := len(r.order)
		for range cycles {
			r.sustain(high, 2, decodeOnly, queued, &seq)
			r.sustain(low, 2, decodeOnly, queued, &seq)
			require.True(t, r.p.dispatchCycle(t.Context()))
		}
		return slices.Clone(r.order[from:])
	}

	// Linear weights give the higher of two bands 2 of every 3 opportunities.
	r.detector.prefill = 1.0
	gatedPeriod := run(300, true)
	assert.InDelta(t, 2.0/3, share(gatedPeriod, 10), 0.02, "both bands dispatch their decode-only requests by weight")

	// A prefill-needing request in the high band is held back throughout, without starving the low band's probes.
	held := r.add("10/held", high, false, time.Hour)
	run(30, true)
	assert.Nil(t, held.FinalState())

	r.detector.prefill = 0.5
	transition := run(30, false)
	assert.Contains(t, transition[:3], "10/held", "the held request goes once prefill frees")
	assert.InDelta(t, 2.0/3, share(transition, 10), 0.05, "no band repays or spends a debt from the gated period")
	after := run(300, false)
	assert.InDelta(t, 2.0/3, share(after, 10), 0.02)
}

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

package composite

import (
	"context"
	"fmt"
	"maps"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/utilization"
)

// notADetector is a plugin that does not implement flowcontrol.SaturationDetector.
type notADetector struct{}

func (n *notADetector) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "not-a-detector", Name: "not-a-detector"}
}

// stageRecorder is a saturation detector that records the stage of every evaluation.
type stageRecorder struct {
	name       string
	saturation float64
	stages     []string
}

func (r *stageRecorder) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "stage-recorder", Name: r.name}
}

func (r *stageRecorder) Saturation(ctx context.Context, _ []datalayer.Endpoint) float64 {
	r.stages = append(r.stages, flowcontrol.SaturationStageFromContext(ctx))
	return r.saturation
}

func newHandle(t *testing.T) fwkplugin.Handle {
	t.Helper()
	return fwkplugin.NewEppHandle(context.Background(), nil,
		fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
}

func mockDetector(name string, saturation float64) *fwkfcmocks.MockSaturationDetector {
	return &fwkfcmocks.MockSaturationDetector{
		TypedNameV:  fwkplugin.TypedName{Type: "mock-detector", Name: name},
		SaturationV: saturation,
	}
}

func TestFactory_ReturnsMaxOfChildren(t *testing.T) {
	handle := newHandle(t)
	handle.AddPlugin("low", mockDetector("low", 0.25))
	handle.AddPlugin("high", mockDetector("high", 0.75))

	p, err := MaxSaturationDetectorFactory("combined",
		fwkplugin.StrictDecoder([]byte(`{"detectors":["low","high"]}`)), handle)
	require.NoError(t, err)

	d, ok := p.(flowcontrol.SaturationDetector)
	require.True(t, ok)
	assert.Equal(t, MaxSaturationDetectorType, d.TypedName().Type)
	assert.Equal(t, "combined", d.TypedName().Name)
	assert.InDelta(t, 0.75, d.Saturation(context.Background(), nil), 1e-9)
}

func TestFactory_SingleChildPassesThrough(t *testing.T) {
	handle := newHandle(t)
	handle.AddPlugin("only", mockDetector("only", 1.5))

	p, err := MaxSaturationDetectorFactory("combined",
		fwkplugin.StrictDecoder([]byte(`{"detectors":["only"]}`)), handle)
	require.NoError(t, err)

	d := p.(flowcontrol.SaturationDetector)
	// Values above 1.0 (oversubscription magnitude) must pass through unclamped.
	assert.InDelta(t, 1.5, d.Saturation(context.Background(), nil), 1e-9)
}

func TestFactory_Errors(t *testing.T) {
	tests := []struct {
		name    string
		params  string
		setup   func(h fwkplugin.Handle)
		wantErr string
	}{
		{
			name:    "no detectors configured",
			params:  `{}`,
			wantErr: "at least one entry",
		},
		{
			name:    "empty detectors list",
			params:  `{"detectors":[]}`,
			wantErr: "at least one entry",
		},
		{
			name:    "missing child",
			params:  `{"detectors":["absent"]}`,
			wantErr: "plugin not found: absent",
		},
		{
			name:   "child of wrong type",
			params: `{"detectors":["wrong"]}`,
			setup: func(h fwkplugin.Handle) {
				h.AddPlugin("wrong", &notADetector{})
			},
			wantErr: "does not implement flowcontrol.SaturationDetector",
		},
		{
			name:   "duplicate child",
			params: `{"detectors":["a","a"]}`,
			setup: func(h fwkplugin.Handle) {
				h.AddPlugin("a", mockDetector("a", 0.5))
			},
			wantErr: "duplicate entry",
		},
		{
			name:    "stages entry not in detectors",
			params:  `{"detectors":["a"],"stages":{"b":["decode"]}}`,
			wantErr: "stages entry b is not listed in detectors",
		},
		{
			name:    "stages entry without stages",
			params:  `{"detectors":["a"],"stages":{"a":[]}}`,
			wantErr: "stages entry a must name at least one stage",
		},
		{
			name:    "unsupported stage",
			params:  `{"detectors":["a"],"stages":{"a":["encode"]}}`,
			wantErr: `stages entry a has unsupported stage "encode"`,
		},
		{
			name:    "unsupported_required_stage",
			params:  `{"detectors":["a"],"requiredStages":["encode"]}`,
			wantErr: `requiredStages has unsupported stage "encode"`,
		},
		{
			name:    "malformed parameters",
			params:  `{"detectors":"not-a-list"}`,
			wantErr: "failed to unmarshal",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			handle := newHandle(t)
			if tt.setup != nil {
				tt.setup(handle)
			}
			_, err := MaxSaturationDetectorFactory("combined",
				fwkplugin.StrictDecoder([]byte(tt.params)), handle)
			require.Error(t, err)
			assert.Contains(t, err.Error(), tt.wantErr)
		})
	}
}

func TestSaturation_StageScopedChildren(t *testing.T) {
	decodeConcurrency := &stageRecorder{name: "decode-concurrency", saturation: 0.9}
	prefillQueue := &stageRecorder{name: "prefill-queue", saturation: 0.3}
	unscoped := &stageRecorder{name: "unscoped", saturation: 0.1}
	handle := newHandle(t)
	for _, child := range []*stageRecorder{decodeConcurrency, prefillQueue, unscoped} {
		handle.AddPlugin(child.name, child)
	}

	p, err := MaxSaturationDetectorFactory("combined", fwkplugin.StrictDecoder([]byte(
		`{"detectors":["decode-concurrency","prefill-queue","unscoped"],`+
			`"stages":{"decode-concurrency":["decode"],"prefill-queue":["prefill"]}}`)), handle)
	require.NoError(t, err)
	d := p.(flowcontrol.SaturationDetector)

	prefillCtx := flowcontrol.WithSaturationStage(context.Background(), flowcontrol.SaturationStagePrefill)
	decodeCtx := flowcontrol.WithSaturationStage(context.Background(), flowcontrol.SaturationStageDecode)
	assert.InDelta(t, 0.3, d.Saturation(prefillCtx, nil), 1e-9)
	assert.InDelta(t, 0.9, d.Saturation(decodeCtx, nil), 1e-9)
	assert.InDelta(t, 0.9, d.Saturation(context.Background(), nil), 1e-9)

	assert.Equal(t, []string{"decode", ""}, decodeConcurrency.stages)
	assert.Equal(t, []string{"prefill", ""}, prefillQueue.stages)
	assert.Equal(t, []string{"prefill", "decode", ""}, unscoped.stages)
}

func TestSaturation_StageWithoutChildrenInScope(t *testing.T) {
	handle := newHandle(t)
	handle.AddPlugin("decode-concurrency", mockDetector("decode-concurrency", 1.2))

	p, err := MaxSaturationDetectorFactory("combined", fwkplugin.StrictDecoder([]byte(
		`{"detectors":["decode-concurrency"],"stages":{"decode-concurrency":["decode"]}}`)), handle)
	require.NoError(t, err)
	d := p.(flowcontrol.SaturationDetector)

	prefillCtx := flowcontrol.WithSaturationStage(context.Background(), flowcontrol.SaturationStagePrefill)
	assert.InDelta(t, 0.0, d.Saturation(prefillCtx, nil), 1e-9, "a stage with no child in scope must not gate")
	decodeCtx := flowcontrol.WithSaturationStage(context.Background(), flowcontrol.SaturationStageDecode)
	assert.InDelta(t, 1.2, d.Saturation(decodeCtx, nil), 1e-9)
}

func TestFactory_NilHandle(t *testing.T) {
	_, err := MaxSaturationDetectorFactory("combined",
		fwkplugin.StrictDecoder([]byte(`{"detectors":["a"]}`)), nil)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "plugin handle is required")
}

// TestNotAConsumerOrSchedulingPlugin pins two deliberate design choices:
//
//   - The composite must not implement ConsumerPlugin. Its children are plugins in the
//     configuration themselves, so their data dependencies are validated directly; declaring
//     the union here would put the keys through the data graph's layer-order check, which
//     places a plugin with no scheduling or requesthandling interface before every producer
//     and rejects otherwise valid configurations.
//   - The composite must not implement the scheduling Filter extension point: the config
//     loader only auto-injects a gating detector into scheduling profiles when it implements
//     Filter, and per-endpoint filtering belongs to the children, listed in profiles
//     explicitly.
func TestNotAConsumerOrSchedulingPlugin(t *testing.T) {
	handle := newHandle(t)
	handle.AddPlugin("only", mockDetector("only", 0.5))

	p, err := MaxSaturationDetectorFactory("combined",
		fwkplugin.StrictDecoder([]byte(`{"detectors":["only"]}`)), handle)
	require.NoError(t, err)

	_, isConsumer := p.(fwkplugin.ConsumerPlugin)
	assert.False(t, isConsumer, "composite must not declare data dependencies of its own")
	_, isFilter := p.(fwksched.Filter)
	assert.False(t, isFilter, "composite must not be auto-injected into scheduling profiles as a filter")

	children := p.(*detector).ChildDetectors()
	require.Len(t, children, 1)
	assert.InDelta(t, 0.5, children[0].Saturation(context.Background(), nil), 1e-9)
}

func TestReservationsReachStageScopedChildren(t *testing.T) {
	handle := newHandle(t)
	c, err := concurrency.ConcurrencyDetectorFactory("decode-concurrency", fwkplugin.StrictDecoder([]byte(
		`{"concurrencyMode":"requests","maxConcurrency":2}`)), handle)
	require.NoError(t, err)
	handle.AddPlugin("decode-concurrency", c)
	u, err := utilization.UtilizationDetectorFactory("prefill-queue", fwkplugin.StrictDecoder([]byte(
		`{"queueDepthThreshold":2,"kvCacheUtilThreshold":1.0}`)), handle)
	require.NoError(t, err)
	handle.AddPlugin("prefill-queue", u)

	p, err := MaxSaturationDetectorFactory("admission-split", fwkplugin.StrictDecoder([]byte(
		`{"detectors":["decode-concurrency","prefill-queue"],"stages":{"decode-concurrency":["decode"],"prefill-queue":["prefill"]}}`)), handle)
	require.NoError(t, err)

	// Flow control discovers trackers by asserting on the configured detector.
	sd := p.(flowcontrol.SaturationDetector)
	tracker, ok := sd.(flowcontrol.DispatchReservationTracker)
	require.True(t, ok, "processor must see a reservation tracker through the composite")

	decode := datalayer.NewEndpoint(&datalayer.EndpointMetadata{
		ID: types.NamespacedName{Name: "d0", Namespace: "ns"},
	}, nil)
	ctx := flowcontrol.WithSaturationStage(context.Background(), "decode")
	endpoints := []datalayer.Endpoint{decode}
	assert.InDelta(t, 0.0, sd.Saturation(ctx, endpoints), 1e-9)

	require.True(t, tracker.ReserveDispatch("r1"))
	assert.InDelta(t, 0.5, sd.Saturation(ctx, endpoints), 1e-9, "a dispatched request counts before PreRequest")
	require.True(t, tracker.ReserveDispatch("r2"))
	assert.InDelta(t, 1.0, sd.Saturation(ctx, endpoints), 1e-9)
	assert.False(t, tracker.ReserveDispatch("r2"), "duplicate reservation is rejected")

	require.True(t, tracker.ReleaseDispatch("r1"))
	require.True(t, tracker.ReleaseDispatch("r2"))
	assert.False(t, tracker.ReleaseDispatch("r2"), "duplicate release is a no-op")
	assert.InDelta(t, 0.0, sd.Saturation(ctx, endpoints), 1e-9)
}

type peerDispatches uint64

func (n peerDispatches) QueuedRequests(int) (uint64, bool)   { return 0, true }
func (n peerDispatches) DispatchingRequests() (uint64, bool) { return uint64(n), true }
func (n peerDispatches) SyncInterval() time.Duration         { return 20 * time.Millisecond }

func TestPeerDemandReachesStageScopedChildren(t *testing.T) {
	handle := newHandle(t)
	c, err := concurrency.ConcurrencyDetectorFactory("decode-concurrency", fwkplugin.StrictDecoder([]byte(
		`{"concurrencyMode":"requests","maxConcurrency":2}`)), handle)
	require.NoError(t, err)
	handle.AddPlugin("decode-concurrency", c)
	p, err := MaxSaturationDetectorFactory("admission-split", fwkplugin.StrictDecoder([]byte(
		`{"detectors":["decode-concurrency"],"stages":{"decode-concurrency":["decode"]}}`)), handle)
	require.NoError(t, err)

	consumer, ok := p.(flowcontrol.PeerDemandConsumer)
	require.True(t, ok, "flow control must see a peer demand consumer through the composite")
	consumer.SetPeerDemand(peerDispatches(1))

	decode := datalayer.NewEndpoint(&datalayer.EndpointMetadata{
		ID: types.NamespacedName{Name: "d0", Namespace: "ns"},
	}, nil)
	ctx := flowcontrol.WithSaturationStage(context.Background(), "decode")
	assert.InDelta(t, 0.5, p.(flowcontrol.SaturationDetector).Saturation(ctx, []datalayer.Endpoint{decode}), 1e-9,
		"a peer's dispatched request counts against the child's capacity")
}

func TestReservationsBoundSaturation(t *testing.T) {
	t.Parallel()

	newConcurrency := func(t *testing.T, handle fwkplugin.Handle, name, params string) fwkplugin.Plugin {
		t.Helper()
		p, err := concurrency.ConcurrencyDetectorFactory(name, fwkplugin.StrictDecoder([]byte(params)), handle)
		require.NoError(t, err)
		return p
	}
	newUtilization := func(t *testing.T, handle fwkplugin.Handle, name string) fwkplugin.Plugin {
		t.Helper()
		p, err := utilization.UtilizationDetectorFactory(name,
			fwkplugin.StrictDecoder([]byte(`{"queueDepthThreshold":2,"kvCacheUtilThreshold":0.8}`)), handle)
		require.NoError(t, err)
		return p
	}

	tests := []struct {
		name      string
		detectors string
		want      bool
	}{
		{
			name:      "all_requests_concurrency_children",
			detectors: `{"detectors":["req-a","req-b"]}`,
			want:      true,
		},
		{
			name:      "stage_scoped_requests_concurrency_children",
			detectors: `{"detectors":["req-a","req-b"],"stages":{"req-a":["prefill"],"req-b":["decode"]}}`,
			want:      true,
		},
		{
			name:      "nested_all_tracking_composite",
			detectors: `{"detectors":["nested-all-tracking","req-b"]}`,
			want:      true,
		},
		{
			name:      "mixed_concurrency_and_utilization",
			detectors: `{"detectors":["req-a","util"]}`,
			want:      false,
		},
		{
			name:      "mixed_stage_scoped_concurrency_and_utilization",
			detectors: `{"detectors":["req-a","util"],"stages":{"req-a":["decode"],"util":["prefill"]}}`,
			want:      false,
		},
		{
			name:      "mixed_requests_and_tokens_concurrency",
			detectors: `{"detectors":["req-a","tokens"]}`,
			want:      false,
		},
		{
			name:      "mixed_requests_and_hybrid_concurrency",
			detectors: `{"detectors":["req-a","hybrid"]}`,
			want:      false,
		},
		{
			name:      "utilization_only",
			detectors: `{"detectors":["util"]}`,
			want:      false,
		},
		{
			name:      "nested_mixed_composite",
			detectors: `{"detectors":["nested-mixed","req-b"]}`,
			want:      false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			handle := newHandle(t)
			handle.AddPlugin("req-a", newConcurrency(t, handle, "req-a", `{"concurrencyMode":"requests"}`))
			handle.AddPlugin("req-b", newConcurrency(t, handle, "req-b", `{"concurrencyMode":"requests"}`))
			handle.AddPlugin("tokens", newConcurrency(t, handle, "tokens", `{"concurrencyMode":"tokens"}`))
			handle.AddPlugin("hybrid", newConcurrency(t, handle, "hybrid", `{"concurrencyMode":"hybrid"}`))
			handle.AddPlugin("util", newUtilization(t, handle, "util"))

			nestedAll, err := MaxSaturationDetectorFactory("nested-all-tracking",
				fwkplugin.StrictDecoder([]byte(`{"detectors":["req-a"]}`)), handle)
			require.NoError(t, err)
			handle.AddPlugin("nested-all-tracking", nestedAll)

			nestedMixed, err := MaxSaturationDetectorFactory("nested-mixed",
				fwkplugin.StrictDecoder([]byte(`{"detectors":["req-a","util"]}`)), handle)
			require.NoError(t, err)
			handle.AddPlugin("nested-mixed", nestedMixed)

			p, err := MaxSaturationDetectorFactory("combined", fwkplugin.StrictDecoder([]byte(tc.detectors)), handle)
			require.NoError(t, err)

			bounded, ok := p.(flowcontrol.ReservationBoundedDetector)
			require.True(t, ok, "composite detector must implement ReservationBoundedDetector")
			assert.Equal(t, tc.want, bounded.ReservationsBoundSaturation())
		})
	}
}

func TestReservationsBoundSaturation_EmptyComposite(t *testing.T) {
	t.Parallel()

	d := newDetector("empty", nil, nil, nil, logr.Discard())
	assert.False(t, d.ReservationsBoundSaturation())
}

func TestFactory_RequiredStages(t *testing.T) {
	t.Parallel()
	h := newHandle(t)
	h.AddPlugin("a", mockDetector("a", 0.5))

	inner, err := MaxSaturationDetectorFactory("inner", fwkplugin.StrictDecoder([]byte(
		`{"detectors":["a"],"stages":{"a":["prefill"]},"requiredStages":["decode"]}`)), h)
	require.NoError(t, err)
	assert.Equal(t, []string{flowcontrol.SaturationStageDecode}, inner.(flowcontrol.RequiredStagesDetector).RequiredStages(),
		"scoping a child to a stage does not make the pool require it")

	h.AddPlugin("inner", inner)
	outer, err := MaxSaturationDetectorFactory("outer", fwkplugin.StrictDecoder([]byte(
		`{"detectors":["a","inner"],"requiredStages":["prefill"]}`)), h)
	require.NoError(t, err)
	assert.Equal(t, []string{flowcontrol.SaturationStagePrefill, flowcontrol.SaturationStageDecode},
		outer.(flowcontrol.RequiredStagesDetector).RequiredStages(), "a nested composite contributes its required stages")

	none, err := MaxSaturationDetectorFactory("none", fwkplugin.StrictDecoder([]byte(`{"detectors":["a"]}`)), h)
	require.NoError(t, err)
	assert.Empty(t, none.(flowcontrol.RequiredStagesDetector).RequiredStages())
}

func TestMetricsStalenessThreshold(t *testing.T) {
	t.Parallel()

	silent := mockDetector("silent", 0.5)
	short := utilization.NewDetector("short",
		utilization.Config{MetricsStalenessThreshold: 200 * time.Millisecond}, logr.Discard())
	long := utilization.NewDetector("long",
		utilization.Config{MetricsStalenessThreshold: 5 * time.Second}, logr.Discard())
	nested := newDetector("nested", []string{"silent", "long"},
		[]flowcontrol.SaturationDetector{silent, long}, [][]string{nil, {flowcontrol.SaturationStageDecode}}, logr.Discard())

	tests := []struct {
		name     string
		children []flowcontrol.SaturationDetector
		want     time.Duration
	}{
		{name: "no_children", want: 0},
		{name: "no_reporting_child", children: []flowcontrol.SaturationDetector{silent}, want: 0},
		{name: "one_child", children: []flowcontrol.SaturationDetector{short}, want: 200 * time.Millisecond},
		{name: "reporting_child_after_silent_child", children: []flowcontrol.SaturationDetector{silent, short}, want: 200 * time.Millisecond},
		{name: "largest_first", children: []flowcontrol.SaturationDetector{long, short}, want: 5 * time.Second},
		{name: "largest_last", children: []flowcontrol.SaturationDetector{short, long}, want: 5 * time.Second},
		{name: "nested_composite_with_stage_scoped_child", children: []flowcontrol.SaturationDetector{short, nested}, want: 5 * time.Second},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			d := newDetector("combined", make([]string, len(tc.children)), tc.children,
				make([][]string, len(tc.children)), logr.Discard())
			assert.Equal(t, tc.want, d.MetricsStalenessThreshold())
		})
	}
}

// fixedCapacityDetector reports the same capacity sums for any endpoints.
type fixedCapacityDetector struct {
	*fwkfcmocks.MockSaturationDetector
	requests, tokens map[flowcontrol.CapacitySource]int64
}

func (d *fixedCapacityDetector) EndpointCapacity([]datalayer.Endpoint) (map[flowcontrol.CapacitySource]int64, map[flowcontrol.CapacitySource]int64) {
	return maps.Clone(d.requests), maps.Clone(d.tokens)
}

// capacityBySource returns a capacity breakdown with every source present.
func capacityBySource(config, def int64) map[flowcontrol.CapacitySource]int64 {
	return map[flowcontrol.CapacitySource]int64{
		flowcontrol.CapacitySourceOverride: 0,
		flowcontrol.CapacitySourceEngine:   0,
		flowcontrol.CapacitySourceConfig:   config,
		flowcontrol.CapacitySourceDefault:  def,
	}
}

func TestEndpointCapacity(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name         string
		detectors    string
		endpoints    int
		wantRequests map[flowcontrol.CapacitySource]int64
		wantTokens   map[flowcontrol.CapacitySource]int64
	}{
		{
			name:         "single_reporting_child_passes_through",
			detectors:    `["conc-32","queue"]`,
			endpoints:    2,
			wantRequests: capacityBySource(64, 0),
			wantTokens:   capacityBySource(0, 2000000),
		},
		{
			name:         "smallest_total_per_unit",
			detectors:    `["conc-32","hybrid-64"]`,
			endpoints:    2,
			wantRequests: capacityBySource(64, 0),
			wantTokens:   capacityBySource(2000, 0),
		},
		{
			name:         "nested_composite_reports",
			detectors:    `["conc-32","inner"]`,
			endpoints:    2,
			wantRequests: capacityBySource(16, 0),
			wantTokens:   capacityBySource(0, 2000000),
		},
		{
			name:         "zero_total_does_not_bound",
			detectors:    `["no-request-limit","conc-32"]`,
			endpoints:    2,
			wantRequests: capacityBySource(64, 0),
			wantTokens:   capacityBySource(500, 0),
		},
		{
			name:         "empty_pool_reports_zero",
			detectors:    `["conc-32","conc-8"]`,
			endpoints:    0,
			wantRequests: capacityBySource(0, 0),
			wantTokens:   capacityBySource(0, 0),
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			h := newHandle(t)
			for name, params := range map[string]string{
				"conc-32":   `{"concurrencyMode":"requests","maxConcurrency":32}`,
				"conc-8":    `{"concurrencyMode":"requests","maxConcurrency":8}`,
				"hybrid-64": `{"concurrencyMode":"hybrid","maxConcurrency":64,"maxTokenConcurrency":1000}`,
			} {
				p, err := concurrency.ConcurrencyDetectorFactory(name, fwkplugin.StrictDecoder([]byte(params)), h)
				require.NoError(t, err)
				h.AddPlugin(name, p)
			}
			queue, err := utilization.UtilizationDetectorFactory("queue", fwkplugin.StrictDecoder([]byte(
				`{"queueDepthThreshold":2,"kvCacheUtilThreshold":1.0}`)), h)
			require.NoError(t, err)
			h.AddPlugin("queue", queue)
			h.AddPlugin("no-request-limit", &fixedCapacityDetector{
				MockSaturationDetector: mockDetector("no-request-limit", 0),
				requests:               capacityBySource(0, 0),
				tokens:                 capacityBySource(500, 0),
			})
			inner, err := MaxSaturationDetectorFactory("inner", fwkplugin.StrictDecoder([]byte(`{"detectors":["conc-8"]}`)), h)
			require.NoError(t, err)
			h.AddPlugin("inner", inner)

			p, err := MaxSaturationDetectorFactory("combined", fwkplugin.StrictDecoder([]byte(
				`{"detectors":`+tc.detectors+`}`)), h)
			require.NoError(t, err)
			// Flow control discovers the reporter by asserting on the configured detector.
			reporter, ok := p.(flowcontrol.EndpointCapacityReporter)
			require.True(t, ok, "flow control must see a capacity reporter through the composite")

			endpoints := make([]datalayer.Endpoint, 0, tc.endpoints)
			for i := range tc.endpoints {
				endpoints = append(endpoints, datalayer.NewEndpoint(&datalayer.EndpointMetadata{
					ID: types.NamespacedName{Name: fmt.Sprintf("e%d", i), Namespace: "ns"},
				}, nil))
			}
			requests, tokens := reporter.EndpointCapacity(endpoints)
			assert.Equal(t, tc.wantRequests, requests)
			assert.Equal(t, tc.wantTokens, tokens)
		})
	}
}

func TestEndpointCapacity_NoReportingChild(t *testing.T) {
	t.Parallel()
	h := newHandle(t)
	h.AddPlugin("a", mockDetector("a", 0.5))

	p, err := MaxSaturationDetectorFactory("combined", fwkplugin.StrictDecoder([]byte(`{"detectors":["a"]}`)), h)
	require.NoError(t, err)
	_, ok := p.(flowcontrol.EndpointCapacityReporter)
	assert.False(t, ok, "a composite without a reporting child must not publish a zero pool capacity")
}

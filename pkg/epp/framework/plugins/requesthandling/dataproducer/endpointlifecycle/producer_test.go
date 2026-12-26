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

package endpointlifecycle

import (
	"bytes"
	"context"
	"encoding/gob"
	"encoding/json"
	"fmt"
	"math"
	"reflect"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrlifecycle "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/lifecycle"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	lifecycleconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/endpointlifecycle/constants"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/disagg"
)

type fakeClock struct {
	mu  sync.Mutex
	now time.Time
}

func newFakeClock(start time.Time) *fakeClock { return &fakeClock{now: start} }
func (c *fakeClock) Now() time.Time           { c.mu.Lock(); defer c.mu.Unlock(); return c.now }
func (c *fakeClock) Advance(d time.Duration)  { c.mu.Lock(); c.now = c.now.Add(d); c.mu.Unlock() }

type fakeRegistrar struct {
	regs []fwkdl.PendingRegistration
}

func (r *fakeRegistrar) Register(reg fwkdl.PendingRegistration) error {
	r.regs = append(r.regs, reg)
	return nil
}

type nilAttrEndpoint struct {
	meta    *fwkdl.EndpointMetadata
	metrics *fwkdl.Metrics
}

func (e *nilAttrEndpoint) String() string                           { return e.meta.ID.String() }
func (e *nilAttrEndpoint) GetMetadata() *fwkdl.EndpointMetadata     { return e.meta }
func (e *nilAttrEndpoint) UpdateMetadata(m *fwkdl.EndpointMetadata) { e.meta = m }
func (e *nilAttrEndpoint) GetAttributes() fwkdl.AttributeMap        { return nil }
func (e *nilAttrEndpoint) GetMetrics() *fwkdl.Metrics               { return e.metrics }
func (e *nilAttrEndpoint) UpdateMetrics(m *fwkdl.Metrics)           { e.metrics = m }

func newTestEndpoint(name string) *fwkdl.ModelServer {
	return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:      types.NamespacedName{Namespace: "default", Name: name},
		Address: "10.0.0.1",
		Port:    "8000",
	}, fwkdl.NewMetrics())
}

func readLifecycle(t testing.TB, p *Producer, ep fwkdl.Endpoint) *attrlifecycle.EndpointLifecycle {
	t.Helper()
	val, ok := fwkdl.ReadAttribute[*attrlifecycle.EndpointLifecycle](ep.GetAttributes(), p.dk)
	require.True(t, ok, "expected lifecycle attribute on %s", ep.GetMetadata().ID.String())
	return val
}

func singleTargetResult(ep fwkdl.Endpoint) *fwksched.SchedulingResult {
	const profile = "decode"
	return &fwksched.SchedulingResult{
		PrimaryProfileName: profile,
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			profile: {TargetEndpoints: []fwksched.Endpoint{fwksched.NewEndpointFromSnapshot(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())}},
		},
	}
}

type stubEndpointDiscovery struct {
	name  fwkplugin.TypedName
	ready chan struct{}
	once  sync.Once
}

func newStubEndpointDiscovery(name string) *stubEndpointDiscovery {
	return &stubEndpointDiscovery{
		name:  fwkplugin.TypedName{Type: "stub-discovery", Name: name},
		ready: make(chan struct{}),
	}
}

func (d *stubEndpointDiscovery) TypedName() fwkplugin.TypedName { return d.name }
func (d *stubEndpointDiscovery) Start(ctx context.Context, _ fwkdl.DiscoveryNotifier) error {
	<-ctx.Done()
	return nil
}
func (d *stubEndpointDiscovery) Ready() <-chan struct{} { return d.ready }
func (d *stubEndpointDiscovery) markReady()             { d.once.Do(func() { close(d.ready) }) }

func newTestProducer(t testing.TB, name string, cfg Config, now func() time.Time) (*Producer, context.CancelFunc) {
	t.Helper()
	return newTestProducerWithMetrics(t, name, cfg, now, nil)
}

func newTestProducerWithMetrics(t testing.TB, name string, cfg Config, now func() time.Time, reg prometheus.Registerer) (*Producer, context.CancelFunc) {
	t.Helper()
	return newTestProducerWithHandle(t, nil, name, cfg, now, reg)
}

func newTestProducerWithHandle(t testing.TB, handle fwkplugin.Handle, name string, cfg Config, now func() time.Time, reg prometheus.Registerer) (*Producer, context.CancelFunc) {
	t.Helper()
	resolved, err := resolveConfig(cfg)
	require.NoError(t, err)
	if name == "" {
		name = lifecycleconstants.EndpointLifecycleProducerType
	}
	var metrics *lifecycleMetrics
	if reg != nil {
		metrics, err = newLifecycleMetrics(reg, name)
		require.NoError(t, err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	t.Cleanup(cancel)
	return newProducer(ctx, handle, name, resolved, now, metrics), cancel
}

func gaugeValue(p *Producer, state string) float64 {
	var m dto.Metric
	_ = p.metrics.count.WithLabelValues(p.TypedName().Name, state).Write(&m)
	return m.GetGauge().GetValue()
}

func transitionValue(p *Producer, from, to, reason string) float64 {
	var m dto.Metric
	_ = p.metrics.transitions.WithLabelValues(p.TypedName().Name, from, to, reason).Write(&m)
	return m.GetCounter().GetValue()
}

func runAll(fns ...func()) {
	var wg sync.WaitGroup
	start := make(chan struct{})
	for _, fn := range fns {
		wg.Go(func() {
			<-start
			fn()
		})
	}
	close(start)
	wg.Wait()
}

func gobRoundTrip(t *testing.T, in any) *attrlifecycle.EndpointLifecycle {
	t.Helper()
	var buf bytes.Buffer
	require.NoError(t, gob.NewEncoder(&buf).Encode(in))
	var out attrlifecycle.EndpointLifecycle
	require.NoError(t, gob.NewDecoder(&buf).Decode(&out))
	return &out
}

func gobRoundTripPtr(t *testing.T, in any) *attrlifecycle.EndpointLifecycle {
	t.Helper()
	var buf bytes.Buffer
	require.NoError(t, gob.NewEncoder(&buf).Encode(in))
	var proto *attrlifecycle.EndpointLifecycle
	target := reflect.New(reflect.TypeOf(proto))
	require.NoError(t, gob.NewDecoder(bytes.NewReader(buf.Bytes())).Decode(target.Interface()))
	out, ok := target.Elem().Interface().(*attrlifecycle.EndpointLifecycle)
	require.True(t, ok)
	require.NotNil(t, out)
	return out
}

func lifecycleEqual(a, b *attrlifecycle.EndpointLifecycle) bool {
	if a == nil || b == nil {
		return a == b
	}
	return a.State == b.State &&
		a.IsInitialSync() == b.IsInitialSync() &&
		a.EnteredAt.Equal(b.EnteredAt) &&
		a.Admissions == b.Admissions &&
		a.Completions == b.Completions &&
		a.InFlight == b.InFlight
}

func TestFactory_InvalidConfig(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name   string
		params string
		nilH   bool
	}{
		{name: "nil_handle", params: `{}`, nilH: true},
		{name: "malformed_json", params: `{not-json`},
		{name: "unknown_field", params: `{"unknown": true}`},
		{name: "zero_min_completions", params: `{"minCompletionsToActivate": 0}`},
		{name: "negative_min_completions", params: `{"minCompletionsToActivate": -3}`},
		{name: "zero_max_joining_duration", params: `{"maxJoiningDuration": "0s"}`},
		{name: "negative_max_joining_duration", params: `{"maxJoiningDuration": "-1s"}`},
		{name: "unknown_startup_active_window", params: `{"startupActiveWindow": "10s"}`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var handle fwkplugin.Handle
			if !tc.nilH {
				ctx, cancel := context.WithCancel(t.Context())
				t.Cleanup(cancel)
				handle = fwkplugin.NewEppHandle(ctx, nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
			}
			dec := fwkplugin.StrictDecoder(json.RawMessage(tc.params))
			_, err := Factory(t.Name(), dec, handle)
			require.Error(t, err)
		})
	}
}

func TestFactory_ValidationBeforeMetricsAndCollectorIsolation(t *testing.T) {
	t.Parallel()

	t.Run("invalid_config_does_not_register_metrics", func(t *testing.T) {
		t.Parallel()
		reg := prometheus.NewRegistry()
		ctx, cancel := context.WithCancel(t.Context())
		t.Cleanup(cancel)
		handle := fwkplugin.NewEppHandle(ctx, nil, fwkplugin.WithMetricsRecorder(reg))
		_, err := Factory("bad-cfg", fwkplugin.StrictDecoder(json.RawMessage(`{"minCompletionsToActivate": -1}`)), handle)
		require.Error(t, err)
		families, gatherErr := reg.Gather()
		require.NoError(t, gatherErr)
		require.Empty(t, families)
	})

	t.Run("raw_decoder_rejects_unknown_fields", func(t *testing.T) {
		t.Parallel()
		ctx, cancel := context.WithCancel(t.Context())
		t.Cleanup(cancel)
		handle := fwkplugin.NewEppHandle(ctx, nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
		rawDec := json.NewDecoder(bytes.NewBufferString(`{"extraField": 1}`))
		_, err := Factory("raw-dec", rawDec, handle)
		require.Error(t, err)
	})

	t.Run("separate_registries_are_isolated", func(t *testing.T) {
		t.Parallel()
		newInstance := func() *Producer {
			reg := prometheus.NewRegistry()
			ctx, cancel := context.WithCancel(t.Context())
			t.Cleanup(cancel)
			handle := fwkplugin.NewEppHandle(ctx, nil, fwkplugin.WithMetricsRecorder(reg))
			raw, err := Factory("same-name", fwkplugin.StrictDecoder(nil), handle)
			require.NoError(t, err)
			return raw.(*Producer)
		}
		first := newInstance()
		require.NoError(t, first.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: newTestEndpoint("ep-a")}))
		require.Equal(t, float64(1), gaugeValue(first, string(attrlifecycle.StateJoining)))

		second := newInstance()
		require.Equal(t, float64(1), gaugeValue(first, string(attrlifecycle.StateJoining)))
		require.Equal(t, float64(0), gaugeValue(second, string(attrlifecycle.StateJoining)))
	})

	t.Run("same_registry_reinstantiation_preserves_live_gauge", func(t *testing.T) {
		t.Parallel()
		reg := prometheus.NewRegistry()
		ctx, cancel := context.WithCancel(t.Context())
		t.Cleanup(cancel)
		handle := fwkplugin.NewEppHandle(ctx, nil, fwkplugin.WithMetricsRecorder(reg))
		rawA, err := Factory("reload-name", fwkplugin.StrictDecoder(nil), handle)
		require.NoError(t, err)
		first := rawA.(*Producer)
		require.NoError(t, first.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: newTestEndpoint("ep-live")}))
		require.Equal(t, float64(1), gaugeValue(first, string(attrlifecycle.StateJoining)))

		_, err = Factory("reload-name", fwkplugin.StrictDecoder(nil), handle)
		require.NoError(t, err)
		require.Equal(t, float64(1), gaugeValue(first, string(attrlifecycle.StateJoining)))
	})

	t.Run("overlapping_same_name_producers_on_shared_registry_use_delta_gauges", func(t *testing.T) {
		t.Parallel()
		reg := prometheus.NewRegistry()
		ctx, cancel := context.WithCancel(t.Context())
		t.Cleanup(cancel)
		handle := fwkplugin.NewEppHandle(ctx, nil, fwkplugin.WithMetricsRecorder(reg))
		build := func() *Producer {
			raw, err := Factory("shared-delta", fwkplugin.StrictDecoder(json.RawMessage(`{"minCompletionsToActivate":1}`)), handle)
			require.NoError(t, err)
			return raw.(*Producer)
		}
		a := build()
		b := build()
		a1 := newTestEndpoint("a-1")
		a2 := newTestEndpoint("a-2")
		b1 := newTestEndpoint("b-1")

		require.NoError(t, a.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: a1}))
		require.NoError(t, a.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: a2}))
		require.Equal(t, float64(2), gaugeValue(a, string(attrlifecycle.StateJoining)))

		require.NoError(t, b.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: b1}))
		require.Equal(t, float64(3), gaugeValue(a, string(attrlifecycle.StateJoining)))

		require.NoError(t, b.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: b1}))
		require.Equal(t, float64(2), gaugeValue(a, string(attrlifecycle.StateJoining)))

		req := &fwksched.InferenceRequest{RequestID: "promote-a1"}
		require.NoError(t, a.PreRequest(ctx, req, singleTargetResult(a1)))
		a.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, a1.GetMetadata())
		require.Equal(t, float64(1), gaugeValue(a, string(attrlifecycle.StateJoining)))
		require.Equal(t, float64(1), gaugeValue(a, string(attrlifecycle.StateActive)))

		require.NoError(t, a.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: a1}))
		require.NoError(t, a.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: a2}))
		require.Equal(t, float64(0), gaugeValue(a, string(attrlifecycle.StateJoining)))
		require.Equal(t, float64(0), gaugeValue(a, string(attrlifecycle.StateActive)))
	})

	t.Run("empty_name_normalizes_consistently", func(t *testing.T) {
		t.Parallel()
		reg := prometheus.NewRegistry()
		ctx, cancel := context.WithCancel(t.Context())
		t.Cleanup(cancel)
		handle := fwkplugin.NewEppHandle(ctx, nil, fwkplugin.WithMetricsRecorder(reg))
		raw, err := Factory("", fwkplugin.StrictDecoder(nil), handle)
		require.NoError(t, err)
		p := raw.(*Producer)
		require.Equal(t, lifecycleconstants.EndpointLifecycleProducerType, p.TypedName().Name)
		require.Equal(t, "endpoint-lifecycle:"+lifecycleconstants.EndpointLifecycleProducerType, string(p.CrossReplicaState().StateKey))
		require.Contains(t, p.Produces(), attrlifecycle.EndpointLifecycleDataKey.WithNonEmptyProducerName(lifecycleconstants.EndpointLifecycleProducerType))

		families, err := reg.Gather()
		require.NoError(t, err)
		require.NotEmpty(t, families)
		for _, m := range families[0].GetMetric() {
			for _, lp := range m.GetLabel() {
				if lp.GetName() == "producer_name" {
					require.Equal(t, lifecycleconstants.EndpointLifecycleProducerType, lp.GetValue())
				}
			}
		}
	})
}

func TestFactory_DefaultsAndMetadata(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(t.Context())
	t.Cleanup(cancel)
	handle := fwkplugin.NewEppHandle(ctx, nil)

	raw, err := Factory("lc-defaults", fwkplugin.StrictDecoder(nil), handle)
	require.NoError(t, err)
	p := raw.(*Producer)

	require.Equal(t, lifecycleconstants.EndpointLifecycleProducerType, p.TypedName().Type)
	require.Equal(t, "lc-defaults", p.TypedName().Name)
	require.Equal(t, int64(8), p.minCompletionsToActivate)
	require.Equal(t, 60*time.Second, p.maxJoiningDuration)
	require.True(t, p.syncCrossReplicaState)
	require.True(t, p.ResponseBodyEndOfStreamOnly())
	require.NoError(t, p.Produce(ctx, nil, nil))
	require.Contains(t, p.Produces(), p.dk)

	var reg fakeRegistrar
	require.NoError(t, p.RegisterDependencies(&reg))
	require.Len(t, reg.regs, 1)
	require.Equal(t, sourcenotifications.EndpointNotificationSourceType, reg.regs[0].SourceType)

	rawCustom, err := Factory("lc-custom", fwkplugin.StrictDecoder(json.RawMessage(`{"syncCrossReplicaState":false}`)), handle)
	require.NoError(t, err)
	pc := rawCustom.(*Producer)
	require.True(t, pc.CrossReplicaState().SyncDisabled)
}

func TestProducer_StateMachine(t *testing.T) {
	t.Parallel()

	t.Run("initial_discovery_snapshot_starts_active_and_post_sync_starts_joining", func(t *testing.T) {
		t.Parallel()
		disc := newStubEndpointDiscovery("disc")
		handle := fwkplugin.NewEppHandle(t.Context(), nil)
		handle.AddPlugin("disc", disc)
		p, _ := newTestProducerWithHandle(t, handle, "init-sync", Config{MinCompletionsToActivate: 8}, nil, prometheus.NewRegistry())
		var reg fakeRegistrar
		require.NoError(t, p.RegisterDependencies(&reg))

		initEP := newTestEndpoint("pod-init")
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: initEP}))
		require.Equal(t, attrlifecycle.StateActive, readLifecycle(t, p, initEP).State)
		require.Equal(t, float64(1), transitionValue(p, stateNew, string(attrlifecycle.StateActive), reasonInitialSync))

		disc.markReady()

		postEP := newTestEndpoint("pod-post")
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: postEP}))
		require.Equal(t, attrlifecycle.StateJoining, readLifecycle(t, p, postEP).State)
		require.Equal(t, float64(1), transitionValue(p, stateNew, string(attrlifecycle.StateJoining), reasonDiscovered))

		// Post-sync replacement of an initial-snapshot endpoint starts joining.
		replacementEP := newTestEndpoint("pod-init")
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: replacementEP}))
		require.Equal(t, attrlifecycle.StateGone, readLifecycle(t, p, initEP).State)
		require.Equal(t, attrlifecycle.StateJoining, readLifecycle(t, p, replacementEP).State)

		// Empty initial snapshot (Ready closed before first event) starts joining.
		emptyDisc := newStubEndpointDiscovery("empty-disc")
		emptyDisc.markReady()
		emptyHandle := fwkplugin.NewEppHandle(t.Context(), nil)
		emptyHandle.AddPlugin("empty-disc", emptyDisc)
		pEmpty, _ := newTestProducerWithHandle(t, emptyHandle, "empty-sync", Config{MinCompletionsToActivate: 8}, nil, prometheus.NewRegistry())
		firstAfterSync := newTestEndpoint("pod-first")
		require.NoError(t, pEmpty.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: firstAfterSync}))
		require.Equal(t, attrlifecycle.StateJoining, readLifecycle(t, pEmpty, firstAfterSync).State)

		// Lazy discovery resolution works without calling RegisterDependencies.
		lazyDisc := newStubEndpointDiscovery("lazy-disc")
		lazyHandle := fwkplugin.NewEppHandle(t.Context(), nil)
		lazyHandle.AddPlugin("lazy-disc", lazyDisc)
		pLazy, _ := newTestProducerWithHandle(t, lazyHandle, "lazy-sync", Config{MinCompletionsToActivate: 8}, nil, nil)
		lazyInit := newTestEndpoint("pod-lazy-init")
		require.NoError(t, pLazy.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: lazyInit}))
		require.Equal(t, attrlifecycle.StateActive, readLifecycle(t, pLazy, lazyInit).State)
		lazyDisc.markReady()
		lazyPost := newTestEndpoint("pod-lazy-post")
		require.NoError(t, pLazy.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: lazyPost}))
		require.Equal(t, attrlifecycle.StateJoining, readLifecycle(t, pLazy, lazyPost).State)
	})

	t.Run("zero_admission_endpoint_stays_joining_past_max_joining_duration", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		p, _ := newTestProducer(t, "idle-joining", Config{
			MinCompletionsToActivate: 8,
			MaxJoiningDuration:       &metav1.Duration{Duration: 60 * time.Second},
		}, clk.Now)
		ep := newTestEndpoint("pod-idle")
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
		clk.Advance(90 * time.Second)
		require.Equal(t, attrlifecycle.StateJoining, readLifecycle(t, p, ep).State)
		clk.Advance(30 * time.Second)
		require.Equal(t, attrlifecycle.StateJoining, readLifecycle(t, p, ep).State)
		raw, err := p.DumpState()
		require.NoError(t, err)
		var decoded struct {
			Endpoints []struct {
				State attrlifecycle.State `json:"state"`
			} `json:"endpoints"`
		}
		require.NoError(t, json.Unmarshal(raw, &decoded))
		require.Len(t, decoded.Endpoints, 1)
		require.Equal(t, attrlifecycle.StateJoining, decoded.Endpoints[0].State)
	})

	t.Run("joining_to_active_via_completions", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		p, _ := newTestProducer(t, "comp", Config{MinCompletionsToActivate: 3}, clk.Now)
		ep := newTestEndpoint("pod-c")
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
		res := singleTargetResult(ep)

		for i := 1; i <= 3; i++ {
			req := &fwksched.InferenceRequest{RequestID: fmt.Sprintf("req-%d", i)}
			require.NoError(t, p.PreRequest(t.Context(), req, res))
			require.Equal(t, int64(1), readLifecycle(t, p, ep).InFlight)
			p.ResponseBody(t.Context(), req, &fwkrh.Response{
				RequestID:        req.RequestID,
				EndOfStream:      true,
				TerminationCause: fwkrh.TerminationCauseNatural,
				Headers:          map[string]string{reqcommon.PseudoHeaderStatus: "200"},
			}, ep.GetMetadata())
			got := readLifecycle(t, p, ep)
			require.Equal(t, int64(0), got.InFlight)
			require.Equal(t, int64(i), got.Admissions)
			require.Equal(t, int64(i), got.Completions)
			if i < 3 {
				require.Equal(t, attrlifecycle.StateJoining, got.State)
			} else {
				require.Equal(t, attrlifecycle.StateActive, got.State)
			}
		}
	})

	t.Run("joining_to_active_via_monotonic_deadline_from_first_admission_injected_clock", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(2000, 0))
		p, _ := newTestProducerWithMetrics(t, "deadline", Config{
			MinCompletionsToActivate: 8,
			MaxJoiningDuration:       &metav1.Duration{Duration: 60 * time.Second},
		}, clk.Now, prometheus.NewRegistry())
		ep := newTestEndpoint("pod-d")
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
		clk.Advance(90 * time.Second)
		require.Equal(t, attrlifecycle.StateJoining, readLifecycle(t, p, ep).State)

		firstReq := &fwksched.InferenceRequest{RequestID: "first-admit"}
		require.NoError(t, p.PreRequest(t.Context(), firstReq, singleTargetResult(ep)))
		p.RequestAbandoned(t.Context(), firstReq)

		clk.Advance(59 * time.Second)
		require.Equal(t, attrlifecycle.StateJoining, readLifecycle(t, p, ep).State)
		clk.Advance(1 * time.Second)
		require.Equal(t, attrlifecycle.StateActive, readLifecycle(t, p, ep).State)
		require.Equal(t, float64(1), transitionValue(p, string(attrlifecycle.StateJoining), string(attrlifecycle.StateActive), reasonJoiningTimeout))
	})

	t.Run("joining_to_active_via_monotonic_deadline_from_first_admission_synctest", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			resolved, err := resolveConfig(Config{
				MinCompletionsToActivate: 8,
				MaxJoiningDuration:       &metav1.Duration{Duration: 45 * time.Second},
			})
			require.NoError(t, err)
			p := newProducer(ctx, nil, "synctest", resolved, time.Now, nil)
			ep := newTestEndpoint("pod-sync")
			require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
			time.Sleep(90 * time.Second)
			require.Equal(t, attrlifecycle.StateJoining, readLifecycle(t, p, ep).State)

			firstReq := &fwksched.InferenceRequest{RequestID: "sync-first"}
			require.NoError(t, p.PreRequest(ctx, firstReq, singleTargetResult(ep)))
			p.RequestAbandoned(ctx, firstReq)

			time.Sleep(44 * time.Second)
			require.Equal(t, attrlifecycle.StateJoining, readLifecycle(t, p, ep).State)
			time.Sleep(1 * time.Second)
			require.Equal(t, attrlifecycle.StateActive, readLifecycle(t, p, ep).State)
			cancel()
			synctest.Wait()
		})
	})

	t.Run("in_place_update_preserves_state_and_generation", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		p, _ := newTestProducer(t, "inplace", Config{MinCompletionsToActivate: 1}, clk.Now)
		ep := newTestEndpoint("pod-ip")
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
		req := &fwksched.InferenceRequest{RequestID: "r1"}
		require.NoError(t, p.PreRequest(t.Context(), req, singleTargetResult(ep)))
		p.ResponseBody(t.Context(), req, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, ep.GetMetadata())
		require.Equal(t, attrlifecycle.StateActive, readLifecycle(t, p, ep).State)

		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
		got := readLifecycle(t, p, ep)
		gen, ok := peekGeneration(ep.GetAttributes(), p.genKey)
		require.True(t, ok)
		require.Equal(t, attrlifecycle.StateActive, got.State)
		require.Equal(t, uint64(1), gen.generation)
		require.Equal(t, int64(1), got.Completions)
	})
}

func TestProducer_StaleScheduledGenerationIgnored(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name        string
		nextAddress string
	}{
		{name: "same_id_different_address", nextAddress: "10.0.0.2"},
		{name: "same_id_same_address", nextAddress: "10.0.0.1"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			p, _ := newTestProducer(t, "stale-gen-"+tc.name, Config{MinCompletionsToActivate: 1}, nil)
			oldEP := newTestEndpoint("pod")
			nextEP := newTestEndpoint("pod")
			nextEP.GetMetadata().Address = tc.nextAddress

			// Snapshot cloning attributes before Extract lacks the generation marker.
			preExtractSnap := fwksched.NewEndpoint(oldEP.GetMetadata(), oldEP.GetMetrics(), oldEP.GetAttributes())
			require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: oldEP}))
			_, hasGen := peekGeneration(preExtractSnap, p.genKey)
			require.False(t, hasGen)

			preExtractRes := &fwksched.SchedulingResult{
				PrimaryProfileName: "decode",
				ProfileResults:     map[string]*fwksched.ProfileRunResult{"decode": {TargetEndpoints: []fwksched.Endpoint{preExtractSnap}}},
			}
			require.NoError(t, p.PreRequest(t.Context(), &fwksched.InferenceRequest{RequestID: "pre-extract-old"}, preExtractRes))
			require.Equal(t, int64(0), readLifecycle(t, p, oldEP).Admissions)

			// Simulate CrossReplicaSyncer replacing p.dk on oldEP.
			fwkdl.NewSlot[*fwkdl.DynamicAttribute](p.dk).Put(oldEP.GetAttributes(), &fwkdl.DynamicAttribute{
				Get: func() fwkdl.Cloneable { return &attrlifecycle.EndpointLifecycle{State: attrlifecycle.StateJoining} },
			})
			staleResult := singleTargetResult(oldEP)

			require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: oldEP}))
			require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: nextEP}))

			// Pre-Extract snapshot must be ignored once nextEP carries a marker.
			require.NoError(t, p.PreRequest(t.Context(), &fwksched.InferenceRequest{RequestID: "pre-extract"}, preExtractRes))
			require.Equal(t, int64(0), readLifecycle(t, p, nextEP).Admissions)

			// Legitimate request on nextEP survives an in-place metadata update.
			current := &fwksched.InferenceRequest{RequestID: "live"}
			currentRes := singleTargetResult(nextEP)
			updatedMeta := nextEP.GetMetadata().Clone()
			updatedMeta.Labels = map[string]string{"updated": "true"}
			nextEP.UpdateMetadata(updatedMeta)
			require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: nextEP}))
			require.NoError(t, p.PreRequest(t.Context(), current, currentRes))

			// Stale snapshot from oldEP must not charge or promote nextEP.
			stale := &fwksched.InferenceRequest{RequestID: "old"}
			require.NoError(t, p.PreRequest(t.Context(), stale, staleResult))
			before := readLifecycle(t, p, nextEP)
			p.ResponseBody(t.Context(), stale, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, oldEP.GetMetadata())
			after := readLifecycle(t, p, nextEP)
			require.Equal(t, int64(1), before.InFlight)
			require.Equal(t, int64(1), after.Admissions)
			require.Equal(t, int64(0), after.Completions)
			require.Equal(t, int64(1), after.InFlight)
			require.Equal(t, attrlifecycle.StateJoining, after.State)

			p.RequestAbandoned(t.Context(), current)
			require.Equal(t, int64(0), readLifecycle(t, p, nextEP).InFlight)
		})
	}
}

func TestProducer_ConcurrentScheduleReplaceNoMisattribution(t *testing.T) {
	t.Parallel()

	p, _ := newTestProducer(t, "overlap", Config{MinCompletionsToActivate: 1}, nil)
	var wrong int
	for i := range 64 {
		a := newTestEndpoint("x")
		b := newTestEndpoint("x")
		b.GetMetadata().Address = "10.0.0.2"
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: a}))
		result := singleTargetResult(a)
		old := &fwksched.InferenceRequest{RequestID: fmt.Sprintf("old-%d", i)}
		start := make(chan struct{})
		admitted := make(chan struct{})
		updated := make(chan struct{})
		var wg sync.WaitGroup
		wg.Go(func() {
			<-start
			_ = p.PreRequest(t.Context(), old, result)
			close(admitted)
		})
		wg.Go(func() {
			<-start
			_ = p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: a})
			_ = p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: b})
			close(updated)
		})
		wg.Go(func() {
			<-updated
			<-admitted
			p.ResponseBody(t.Context(), old, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, a.GetMetadata())
		})
		close(start)
		wg.Wait()
		s := readLifecycle(t, p, b)
		if s.Completions > 0 || s.Admissions > 0 {
			wrong++
		}
		require.Zero(t, s.InFlight)
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: b}))
	}
	require.Zero(t, wrong, "replacement endpoint must never be credited by stale snapshot")
}

type delayedUpdateFactory struct {
	*datalayer.Runtime
	once    sync.Once
	entered chan struct{}
	proceed chan struct{}
}

func (d *delayedUpdateFactory) UpdateEndpoint(ctx context.Context, ep fwkdl.Endpoint) {
	first := false
	d.once.Do(func() {
		first = true
		close(d.entered)
	})
	if first {
		<-d.proceed
	}
	d.Runtime.UpdateEndpoint(ctx, ep)
}

func dumpTotalEndpoints(t *testing.T, p *Producer) int {
	t.Helper()
	raw, err := p.DumpState()
	require.NoError(t, err)
	var decoded struct {
		TotalEndpoints int `json:"totalEndpoints"`
	}
	require.NoError(t, json.Unmarshal(raw, &decoded))
	return decoded.TotalEndpoints
}

func TestProducer_DelayedUpdateDoesNotDisplaceOrResurrect(t *testing.T) {
	t.Parallel()

	t.Run("delayed_update_after_replace", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		p, _ := newTestProducerWithMetrics(t, "delayed-replace", Config{MinCompletionsToActivate: 8}, nil, prometheus.NewRegistry())
		rt := datalayer.NewRuntime(time.Second)
		require.NoError(t, p.RegisterDependencies(rt))
		require.NoError(t, rt.Configure(nil, logr.Discard()))
		factory := &delayedUpdateFactory{
			Runtime: rt,
			entered: make(chan struct{}),
			proceed: make(chan struct{}),
		}
		ds := datastore.NewDatastore(ctx, factory)
		meta := newTestEndpoint("reused").GetMetadata()
		ds.EndpointUpsert(ctx, meta)
		oldEP := ds.PodList(datastore.AllPodsPredicate)[0]
		stale := singleTargetResult(oldEP)

		update := meta.Clone()
		update.Labels = map[string]string{"version": "2"}
		done := make(chan struct{})
		go func() {
			defer close(done)
			ds.EndpointUpsert(ctx, update)
		}()
		<-factory.entered
		ds.EndpointDelete(meta.ID)
		replacement := meta.Clone()
		replacement.Address = "10.0.0.99"
		ds.EndpointUpsert(ctx, replacement)
		current := ds.PodList(datastore.AllPodsPredicate)[0]
		close(factory.proceed)
		<-done

		require.NotSame(t, oldEP, current)
		require.Same(t, current, ds.PodList(datastore.AllPodsPredicate)[0])

		staleReq := &fwksched.InferenceRequest{RequestID: "stale"}
		require.NoError(t, p.PreRequest(ctx, staleReq, stale))
		p.ResponseBody(ctx, staleReq, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, oldEP.GetMetadata())
		liveReq := &fwksched.InferenceRequest{RequestID: "live"}
		require.NoError(t, p.PreRequest(ctx, liveReq, singleTargetResult(current)))
		p.ResponseBody(ctx, liveReq, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, current.GetMetadata())

		oldState := readLifecycle(t, p, oldEP)
		curState := readLifecycle(t, p, current)
		require.Equal(t, attrlifecycle.StateGone, oldState.State)
		require.Equal(t, attrlifecycle.StateJoining, curState.State)
		require.Equal(t, int64(1), curState.Admissions)
		require.Equal(t, int64(1), curState.Completions)
		require.Zero(t, curState.InFlight)

		ds.EndpointDelete(meta.ID)
		require.Zero(t, dumpTotalEndpoints(t, p))
		require.Equal(t, float64(0), gaugeValue(p, string(attrlifecycle.StateJoining)))
	})

	t.Run("delayed_update_after_pod_pool_port_change", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		p, _ := newTestProducerWithMetrics(t, "delayed-pool", Config{MinCompletionsToActivate: 8}, nil, prometheus.NewRegistry())
		rt := datalayer.NewRuntime(time.Second)
		require.NoError(t, p.RegisterDependencies(rt))
		require.NoError(t, rt.Configure(nil, logr.Discard()))
		factory := &delayedUpdateFactory{
			Runtime: rt,
			entered: make(chan struct{}),
			proceed: make(chan struct{}),
		}
		pool := datalayer.NewEndpointPool("default", "test")
		pool.TargetPorts = []int{8000}
		ds := datastore.NewDatastore(ctx, factory).WithEndpointPool(pool)

		pod := &corev1.Pod{}
		pod.Name = "pod"
		pod.Namespace = "default"
		pod.Status.PodIP = "10.0.0.1"
		pod.Status.Conditions = []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionTrue}}
		require.NoError(t, ds.PodUpdateOrAddIfNotExist(ctx, pod))
		oldEP := ds.PodList(datastore.AllPodsPredicate)[0]
		stale := singleTargetResult(oldEP)

		updated := pod.DeepCopy()
		updated.Labels = map[string]string{"version": "2"}
		client := fake.NewClientBuilder().WithObjects(updated.DeepCopy()).Build()
		newPool := datalayer.NewEndpointPool("default", "test")
		newPool.TargetPorts = []int{9000}

		done := make(chan error, 1)
		go func() {
			done <- ds.PodUpdateOrAddIfNotExist(ctx, updated)
		}()
		<-factory.entered
		err := ds.PoolSet(ctx, client, newPool)
		close(factory.proceed)
		require.NoError(t, <-done)
		require.NoError(t, err)

		eps := ds.PodList(datastore.AllPodsPredicate)
		require.Len(t, eps, 1)
		current := eps[0]
		require.Equal(t, "9000", current.GetMetadata().Port)
		require.NotSame(t, oldEP, current)

		staleReq := &fwksched.InferenceRequest{RequestID: "old-port"}
		require.NoError(t, p.PreRequest(ctx, staleReq, stale))
		p.ResponseBody(ctx, staleReq, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, oldEP.GetMetadata())
		liveReq := &fwksched.InferenceRequest{RequestID: "live-port"}
		require.NoError(t, p.PreRequest(ctx, liveReq, singleTargetResult(current)))
		p.ResponseBody(ctx, liveReq, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, current.GetMetadata())

		require.Equal(t, attrlifecycle.StateGone, readLifecycle(t, p, oldEP).State)
		curState := readLifecycle(t, p, current)
		require.Equal(t, attrlifecycle.StateJoining, curState.State)
		require.Equal(t, int64(1), curState.Admissions)
		require.Equal(t, int64(1), curState.Completions)
		require.Zero(t, curState.InFlight)

		ds.PodDelete("pod")
		require.Empty(t, ds.PodList(datastore.AllPodsPredicate))
		require.Zero(t, dumpTotalEndpoints(t, p))
		require.Equal(t, float64(0), gaugeValue(p, string(attrlifecycle.StateJoining)))
	})

	t.Run("delayed_update_after_delete_without_replacement", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		p, _ := newTestProducerWithMetrics(t, "delayed-delete", Config{MinCompletionsToActivate: 8}, nil, prometheus.NewRegistry())
		oldEP := newTestEndpoint("ep-gone")
		require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: oldEP}))
		require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: oldEP}))
		require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: oldEP}))

		require.Equal(t, attrlifecycle.StateGone, readLifecycle(t, p, oldEP).State)
		require.Zero(t, dumpTotalEndpoints(t, p))
		require.Equal(t, float64(0), gaugeValue(p, string(attrlifecycle.StateJoining)))
		require.NoError(t, p.PreRequest(ctx, &fwksched.InferenceRequest{RequestID: "after-delete"}, singleTargetResult(oldEP)))
		require.Zero(t, readLifecycle(t, p, oldEP).Admissions)
	})
}

func TestProducer_NilAttributesStaleGenerationIgnored(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name        string
		nextAddress string
	}{
		{name: "different_address", nextAddress: "10.0.0.9"},
		{name: "same_address", nextAddress: "10.0.0.1"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			p, _ := newTestProducer(t, "nil-stale-"+tc.name, Config{MinCompletionsToActivate: 8}, nil)
			a := &nilAttrEndpoint{meta: newTestEndpoint("pod").GetMetadata(), metrics: fwkdl.NewMetrics()}
			b := &nilAttrEndpoint{meta: newTestEndpoint("pod").GetMetadata(), metrics: fwkdl.NewMetrics()}
			b.meta.Address = tc.nextAddress

			require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: a}))
			require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: a}))
			oldRes := singleTargetResult(a)
			require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: a}))
			require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: b}))
			require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: b}))

			staleReq := &fwksched.InferenceRequest{RequestID: "stale"}
			require.NoError(t, p.PreRequest(t.Context(), staleReq, oldRes))
			p.ResponseBody(t.Context(), staleReq, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, a.GetMetadata())
			got := p.CrossReplicaState().Read("default/pod").(*attrlifecycle.EndpointLifecycle)
			require.Zero(t, got.Admissions)
			require.Zero(t, got.Completions)
			require.Zero(t, got.InFlight)

			liveReq := &fwksched.InferenceRequest{RequestID: "live"}
			require.NoError(t, p.PreRequest(t.Context(), liveReq, singleTargetResult(b)))
			p.ResponseBody(t.Context(), liveReq, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, b.GetMetadata())
			got = p.CrossReplicaState().Read("default/pod").(*attrlifecycle.EndpointLifecycle)
			require.Equal(t, int64(1), got.Admissions)
			require.Equal(t, int64(1), got.Completions)
			require.Zero(t, got.InFlight)
		})
	}
}

func TestProducer_StaleOccurrenceDoesNotMaskLiveDuplicate(t *testing.T) {
	t.Parallel()

	t.Run("same_profile_encode", func(t *testing.T) {
		t.Parallel()
		p, _ := newTestProducer(t, "mixed-gen-encode", Config{MinCompletionsToActivate: 8}, nil)
		a := newTestEndpoint("x")
		b := newTestEndpoint("x")
		d := newTestEndpoint("decode")
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: d}))
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: a}))
		stale := singleTargetResult(a).PrimaryEndpoint()
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: a}))
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: b}))
		live := singleTargetResult(b).PrimaryEndpoint()

		res := singleTargetResult(d)
		res.ProfileResults["encode"] = &fwksched.ProfileRunResult{TargetEndpoints: []fwksched.Endpoint{stale, live}}
		req := &fwksched.InferenceRequest{RequestID: "mixed-encode"}
		require.NoError(t, p.PreRequest(t.Context(), req, res))
		p.ResponseBody(t.Context(), req, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, d.GetMetadata())

		got := readLifecycle(t, p, b)
		require.Equal(t, int64(1), got.Admissions)
		require.Equal(t, int64(1), got.Completions)
		require.Zero(t, got.InFlight)
	})

	t.Run("same_profile_sole_secondary_vision_without_header", func(t *testing.T) {
		t.Parallel()
		p, _ := newTestProducer(t, "mixed-gen-vision", Config{MinCompletionsToActivate: 8}, nil)
		a := newTestEndpoint("x")
		b := newTestEndpoint("x")
		d := newTestEndpoint("decode")
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: d}))
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: a}))
		stale := singleTargetResult(a).PrimaryEndpoint()
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: a}))
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: b}))
		live := singleTargetResult(b).PrimaryEndpoint()

		res := singleTargetResult(d)
		res.ProfileResults["vision"] = &fwksched.ProfileRunResult{TargetEndpoints: []fwksched.Endpoint{stale, live}}
		req := &fwksched.InferenceRequest{RequestID: "mixed-vision"}
		require.NoError(t, p.PreRequest(t.Context(), req, res))
		p.ResponseBody(t.Context(), req, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, d.GetMetadata())

		got := readLifecycle(t, p, b)
		require.Equal(t, int64(1), got.Admissions)
		require.Equal(t, int64(1), got.Completions)
		require.Zero(t, got.InFlight)
	})

	t.Run("cross_profile", func(t *testing.T) {
		t.Parallel()
		for i := range 20 {
			p, _ := newTestProducer(t, fmt.Sprintf("mixed-gen-cross-%d", i), Config{MinCompletionsToActivate: 8}, nil)
			a := newTestEndpoint("x")
			b := newTestEndpoint("x")
			require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: a}))
			stale := singleTargetResult(a).PrimaryEndpoint()
			require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: a}))
			require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: b}))
			live := singleTargetResult(b).PrimaryEndpoint()

			res := &fwksched.SchedulingResult{
				PrimaryProfileName: "decode",
				PrefillProfileName: "prefill",
				ProfileResults: map[string]*fwksched.ProfileRunResult{
					"decode":  {TargetEndpoints: []fwksched.Endpoint{live}},
					"prefill": {TargetEndpoints: []fwksched.Endpoint{stale}},
				},
			}
			if i%2 == 1 {
				res.ProfileResults["decode"].TargetEndpoints[0] = stale
				res.ProfileResults["prefill"].TargetEndpoints[0] = live
			}
			req := &fwksched.InferenceRequest{RequestID: "mixed-cross"}
			require.NoError(t, p.PreRequest(t.Context(), req, res))
			p.ResponseBody(t.Context(), req, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, b.GetMetadata())

			got := readLifecycle(t, p, b)
			require.Equal(t, int64(1), got.Admissions)
			require.Equal(t, int64(1), got.Completions)
			require.Zero(t, got.InFlight)
		}
	})
}

func TestProducer_CustomDisaggRolesAndSecondaryFallback(t *testing.T) {
	t.Parallel()

	p, _ := newTestProducer(t, "custom-disagg", Config{MinCompletionsToActivate: 1}, nil)
	eps := map[string]*fwkdl.ModelServer{}
	mk := func(name string) *fwksched.ProfileRunResult {
		pr := &fwksched.ProfileRunResult{}
		for i := range 2 {
			k := fmt.Sprintf("%s%d", name, i)
			ep := newTestEndpoint(k)
			ep.GetMetadata().Address = fmt.Sprintf("10.0.0.%d", len(eps)+1)
			eps[k] = ep
			require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
			pr.TargetEndpoints = append(pr.TargetEndpoints, singleTargetResult(ep).PrimaryEndpoint())
		}
		return pr
	}

	handler := disagg.NewDisaggProfileHandler("gen", "prompt", "vision", nil, nil)
	req := &fwksched.InferenceRequest{RequestID: "custom", Headers: map[string]string{}}
	result, err := handler.ProcessResults(t.Context(), req, map[string]*fwksched.ProfileRunResult{
		"gen":    mk("gen"),
		"prompt": mk("prompt"),
		"vision": mk("vision"),
		"other":  mk("other"),
	})
	require.NoError(t, err)
	require.NotContains(t, result.ProfileResults, "other")
	require.NoError(t, handler.PreRequest(t.Context(), req, result))
	require.Contains(t, req.Headers[routing.EncoderEndpointsHeader], ",")
	require.NotContains(t, req.Headers[routing.PrefillEndpointHeader], ",")

	require.NoError(t, p.PreRequest(t.Context(), req, result))
	p.ResponseBody(t.Context(), req, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, eps["gen0"].GetMetadata())
	for k, ep := range eps {
		got := readLifecycle(t, p, ep)
		want := int64(0)
		switch k {
		case "gen0", "prompt0", "vision0", "vision1":
			want = 1
		}
		require.Equal(t, want, got.Admissions, k)
		require.Equal(t, want, got.Completions, k)
		require.Zero(t, got.InFlight, k)
	}

	// Custom secondary profile not listed in EncoderEndpointsHeader counts index 0 only.
	req.RequestID = "custom-fallback"
	result.ProfileResults["reserve"] = mk("reserve")
	require.NoError(t, p.PreRequest(t.Context(), req, result))
	p.ResponseBody(t.Context(), req, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, eps["gen0"].GetMetadata())
	require.Equal(t, int64(1), readLifecycle(t, p, eps["reserve0"]).Admissions)
	require.Equal(t, int64(1), readLifecycle(t, p, eps["reserve0"]).Completions)
	require.Equal(t, int64(0), readLifecycle(t, p, eps["reserve1"]).Admissions)
	require.Equal(t, int64(0), readLifecycle(t, p, eps["reserve1"]).Completions)

	// Multiple secondary profiles without EncoderEndpointsHeader keep reserve1 at 0.
	noHeaderMultiReq := &fwksched.InferenceRequest{RequestID: "custom-fallback-no-header"}
	require.NoError(t, p.PreRequest(t.Context(), noHeaderMultiReq, result))
	p.ResponseBody(t.Context(), noHeaderMultiReq, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, eps["gen0"].GetMetadata())
	require.Equal(t, int64(2), readLifecycle(t, p, eps["reserve0"]).Admissions)
	require.Equal(t, int64(2), readLifecycle(t, p, eps["reserve0"]).Completions)
	require.Equal(t, int64(0), readLifecycle(t, p, eps["reserve1"]).Admissions)
	require.Equal(t, int64(0), readLifecycle(t, p, eps["reserve1"]).Completions)

	// Sole secondary custom encoder profile ("vision") fans out without EncoderEndpointsHeader.
	soleVisionReq := &fwksched.InferenceRequest{RequestID: "sole-vision-no-header"}
	soleVisionRes := &fwksched.SchedulingResult{
		PrimaryProfileName: "gen",
		PrefillProfileName: "prompt",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"gen":    mk("svgen"),
			"prompt": mk("svprompt"),
			"vision": mk("svvision"),
		},
	}
	require.NoError(t, p.PreRequest(t.Context(), soleVisionReq, soleVisionRes))
	p.ResponseBody(t.Context(), soleVisionReq, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, eps["svgen0"].GetMetadata())
	require.Equal(t, int64(1), readLifecycle(t, p, eps["svgen0"]).Completions)
	require.Equal(t, int64(0), readLifecycle(t, p, eps["svgen1"]).Completions)
	require.Equal(t, int64(1), readLifecycle(t, p, eps["svprompt0"]).Completions)
	require.Equal(t, int64(0), readLifecycle(t, p, eps["svprompt1"]).Completions)
	require.Equal(t, int64(1), readLifecycle(t, p, eps["svvision0"]).Completions)
	require.Equal(t, int64(1), readLifecycle(t, p, eps["svvision1"]).Completions)

	// Default "prefill" profile counts index 0 only when PrefillProfileName is empty.
	defaultPrefillReq := &fwksched.InferenceRequest{RequestID: "default-prefill-no-header"}
	defaultPrefillRes := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"decode":  mk("dpdec"),
			"prefill": mk("dppre"),
		},
	}
	require.NoError(t, p.PreRequest(t.Context(), defaultPrefillReq, defaultPrefillRes))
	p.ResponseBody(t.Context(), defaultPrefillReq, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, eps["dpdec0"].GetMetadata())
	require.Equal(t, int64(1), readLifecycle(t, p, eps["dpdec0"]).Completions)
	require.Equal(t, int64(0), readLifecycle(t, p, eps["dpdec1"]).Completions)
	require.Equal(t, int64(1), readLifecycle(t, p, eps["dppre0"]).Completions)
	require.Equal(t, int64(0), readLifecycle(t, p, eps["dppre1"]).Completions)

	// Without EncoderEndpointsHeader and multiple secondary profiles, only "encode" fans out.
	noHeaderReq := &fwksched.InferenceRequest{RequestID: "nil-headers"}
	noHeaderRes := &fwksched.SchedulingResult{
		PrimaryProfileName: "gen",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"encode":    mk("enc"),
			"secondary": mk("sec"),
		},
	}
	require.NoError(t, p.PreRequest(t.Context(), noHeaderReq, noHeaderRes))
	p.ResponseBody(t.Context(), noHeaderReq, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, eps["enc0"].GetMetadata())
	require.Equal(t, int64(1), readLifecycle(t, p, eps["enc0"]).Completions)
	require.Equal(t, int64(1), readLifecycle(t, p, eps["enc1"]).Completions)
	require.Equal(t, int64(1), readLifecycle(t, p, eps["sec0"]).Completions)
	require.Equal(t, int64(0), readLifecycle(t, p, eps["sec1"]).Completions)
}

func TestProducer_EncoderFanoutAndFallbackAccounting(t *testing.T) {
	t.Parallel()

	p, _ := newTestProducer(t, "fanout", Config{MinCompletionsToActivate: 1}, nil)
	decPrimary := newTestEndpoint("decode-1")
	decFallback := newTestEndpoint("decode-fb")
	prefillPrimary := newTestEndpoint("prefill-1")
	prefillFallback := newTestEndpoint("prefill-fb")
	encA := newTestEndpoint("enc-a")
	encB := newTestEndpoint("enc-b")
	for _, ep := range []*fwkdl.ModelServer{decPrimary, decFallback, prefillPrimary, prefillFallback, encA, encB} {
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
	}
	snap := func(ep *fwkdl.ModelServer) fwksched.Endpoint {
		return fwksched.NewEndpointFromSnapshot(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())
	}
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		PrefillProfileName: "prefill-custom",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"decode":         {TargetEndpoints: []fwksched.Endpoint{snap(decPrimary), snap(decFallback)}},
			"prefill-custom": {TargetEndpoints: []fwksched.Endpoint{snap(prefillPrimary), snap(prefillFallback)}},
			"encode":         {TargetEndpoints: []fwksched.Endpoint{snap(encA), snap(encB), snap(encA)}},
		},
	}
	req := &fwksched.InferenceRequest{RequestID: "fanout-1"}
	require.NoError(t, p.PreRequest(t.Context(), req, res))
	for _, ep := range []*fwkdl.ModelServer{decPrimary, prefillPrimary, encA, encB} {
		got := readLifecycle(t, p, ep)
		require.Equal(t, int64(1), got.Admissions, ep.GetMetadata().ID.String())
		require.Equal(t, int64(1), got.InFlight, ep.GetMetadata().ID.String())
	}
	for _, ep := range []*fwkdl.ModelServer{decFallback, prefillFallback} {
		got := readLifecycle(t, p, ep)
		require.Equal(t, int64(0), got.Admissions, ep.GetMetadata().ID.String())
		require.Equal(t, int64(0), got.InFlight, ep.GetMetadata().ID.String())
	}

	p.ResponseBody(t.Context(), req, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, decPrimary.GetMetadata())
	for _, ep := range []*fwkdl.ModelServer{decPrimary, prefillPrimary, encA, encB} {
		got := readLifecycle(t, p, ep)
		require.Equal(t, int64(0), got.InFlight, ep.GetMetadata().ID.String())
		require.Equal(t, int64(1), got.Completions, ep.GetMetadata().ID.String())
		require.Equal(t, attrlifecycle.StateActive, got.State, ep.GetMetadata().ID.String())
	}
}

func TestProducer_InPlaceUpdatePreservesWrapperAndNilAttributesSafe(t *testing.T) {
	t.Parallel()

	p, _ := newTestProducer(t, "wrapper", Config{MinCompletionsToActivate: 8}, nil)
	ep := newTestEndpoint("pod-wrap")
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))

	sentinel := &attrlifecycle.EndpointLifecycle{State: attrlifecycle.StateActive, Completions: 42}
	fwkdl.NewSlot[*fwkdl.DynamicAttribute](p.dk).Put(ep.GetAttributes(), &fwkdl.DynamicAttribute{
		Get: func() fwkdl.Cloneable { return sentinel },
	})
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
	require.Equal(t, int64(42), readLifecycle(t, p, ep).Completions)

	// Custom Endpoint returning nil from GetAttributes must not panic anywhere.
	nilEP := &nilAttrEndpoint{
		meta:    &fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "nil-attr"}, Address: "10.0.0.9", Port: "8000"},
		metrics: fwkdl.NewMetrics(),
	}
	require.NotPanics(t, func() {
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: nilEP}))
		req := &fwksched.InferenceRequest{RequestID: "nil-attr-req"}
		require.NoError(t, p.PreRequest(t.Context(), req, &fwksched.SchedulingResult{
			PrimaryProfileName: "decode",
			ProfileResults:     map[string]*fwksched.ProfileRunResult{"decode": {TargetEndpoints: []fwksched.Endpoint{fwksched.NewEndpointFromSnapshot(nilEP.GetMetadata(), nilEP.GetMetrics(), nil)}}},
		}))
		p.ResponseBody(t.Context(), req, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, nilEP.GetMetadata())
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: nilEP}))
	})
}

func TestProducer_FailureAndAbandonmentAccounting(t *testing.T) {
	t.Parallel()

	t.Run("empty_request_id_skipped", func(t *testing.T) {
		t.Parallel()
		p, _ := newTestProducer(t, "empty-id", Config{MinCompletionsToActivate: 2}, nil)
		ep := newTestEndpoint("pod-1")
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
		req := &fwksched.InferenceRequest{RequestID: ""}
		require.NoError(t, p.PreRequest(t.Context(), req, singleTargetResult(ep)))
		got := readLifecycle(t, p, ep)
		require.Equal(t, int64(0), got.Admissions)
		require.Equal(t, int64(0), got.InFlight)
	})

	t.Run("request_abandoned_releases_inflight_without_completion", func(t *testing.T) {
		t.Parallel()
		p, _ := newTestProducer(t, "abandon", Config{MinCompletionsToActivate: 2}, nil)
		ep := newTestEndpoint("pod-1")
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
		req := &fwksched.InferenceRequest{RequestID: "req-abandoned"}
		require.NoError(t, p.PreRequest(t.Context(), req, singleTargetResult(ep)))
		require.Equal(t, int64(1), readLifecycle(t, p, ep).InFlight)

		p.RequestAbandoned(t.Context(), req)
		p.RequestAbandoned(t.Context(), req)
		p.ResponseBody(t.Context(), req, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, ep.GetMetadata())
		got := readLifecycle(t, p, ep)
		require.Equal(t, int64(0), got.InFlight)
		require.Equal(t, int64(1), got.Admissions)
		require.Equal(t, int64(0), got.Completions)
		require.Equal(t, attrlifecycle.StateJoining, got.State)
	})

	t.Run("error_status_responses_do_not_increment_completions", func(t *testing.T) {
		t.Parallel()
		cases := []struct {
			name    string
			headers map[string]string
			wantInc int64
		}{
			{name: "http_100", headers: map[string]string{reqcommon.PseudoHeaderStatus: "100"}},
			{name: "http_302", headers: map[string]string{reqcommon.PseudoHeaderStatus: "302"}},
			{name: "http_400", headers: map[string]string{reqcommon.PseudoHeaderStatus: "400"}},
			{name: "http_429", headers: map[string]string{reqcommon.HeaderStatus: "429"}},
			{name: "http_500", headers: map[string]string{reqcommon.PseudoHeaderStatus: "500"}},
			{name: "http_502", headers: map[string]string{reqcommon.PseudoHeaderStatus: "502"}},
			{name: "http_503", headers: map[string]string{reqcommon.PseudoHeaderStatus: "503"}},
			{name: "non_numeric_status", headers: map[string]string{reqcommon.PseudoHeaderStatus: "bad"}},
			{name: "grpc_unavailable_with_http_200", headers: map[string]string{reqcommon.PseudoHeaderStatus: "200", grpcframe.HeaderStatus: "14"}},
			{name: "http_200", headers: map[string]string{reqcommon.PseudoHeaderStatus: "200"}, wantInc: 1},
			{name: "http_201", headers: map[string]string{reqcommon.PseudoHeaderStatus: "201"}, wantInc: 1},
			{name: "missing_status", headers: nil, wantInc: 1},
			{name: "grpc_ok_with_http_200", headers: map[string]string{reqcommon.PseudoHeaderStatus: "200", grpcframe.HeaderStatus: grpcframe.StatusOK}, wantInc: 1},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				p, _ := newTestProducer(t, "status-"+tc.name, Config{MinCompletionsToActivate: 8}, nil)
				ep := newTestEndpoint("pod-s")
				require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
				req := &fwksched.InferenceRequest{RequestID: "r-" + tc.name}
				require.NoError(t, p.PreRequest(t.Context(), req, singleTargetResult(ep)))
				p.ResponseBody(t.Context(), req, &fwkrh.Response{
					EndOfStream:      true,
					TerminationCause: fwkrh.TerminationCauseNatural,
					Headers:          tc.headers,
				}, ep.GetMetadata())
				got := readLifecycle(t, p, ep)
				require.Equal(t, int64(0), got.InFlight)
				require.Equal(t, tc.wantInc, got.Completions)
			})
		}
	})

	t.Run("non_natural_termination_does_not_increment_completions", func(t *testing.T) {
		t.Parallel()
		cases := []struct {
			name  string
			cause fwkrh.TerminationCause
			sos   bool
		}{
			{name: "disconnect_start_of_stream", cause: fwkrh.TerminationCauseClientDisconnect, sos: true},
			{name: "disconnect_mid_stream", cause: fwkrh.TerminationCauseClientDisconnect, sos: false},
			{name: "error", cause: fwkrh.TerminationCauseError, sos: true},
			{name: "evicted", cause: fwkrh.TerminationCauseEvicted, sos: false},
			{name: "not_observed", cause: fwkrh.TerminationCauseNotObserved, sos: true},
			{name: "answered", cause: fwkrh.TerminationCauseAnswered, sos: true},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				p, _ := newTestProducer(t, "term-"+tc.name, Config{MinCompletionsToActivate: 8}, nil)
				ep := newTestEndpoint("pod-t")
				require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
				req := &fwksched.InferenceRequest{RequestID: "r-" + tc.name}
				require.NoError(t, p.PreRequest(t.Context(), req, singleTargetResult(ep)))
				p.ResponseBody(t.Context(), req, &fwkrh.Response{
					StartOfStream:    tc.sos,
					EndOfStream:      true,
					TerminationCause: tc.cause,
				}, ep.GetMetadata())
				got := readLifecycle(t, p, ep)
				require.Equal(t, int64(0), got.InFlight)
				require.Equal(t, int64(0), got.Completions)
			})
		}
	})

	t.Run("skip_response_processing_and_on_evicted_single_decrement", func(t *testing.T) {
		t.Parallel()
		p, _ := newTestProducer(t, "evict", Config{MinCompletionsToActivate: 8}, nil)
		ep1 := newTestEndpoint("pod-e")
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep1}))
		req := &fwksched.InferenceRequest{RequestID: "req-skip"}
		require.NoError(t, p.PreRequest(t.Context(), req, singleTargetResult(ep1)))
		require.Equal(t, int64(1), readLifecycle(t, p, ep1).InFlight)

		p.pluginState.Delete(req.RequestID)
		p.pluginState.Delete(req.RequestID)
		got := readLifecycle(t, p, ep1)
		require.Equal(t, int64(0), got.InFlight)
		require.Equal(t, int64(0), got.Completions)

		// Endpoint flap while request is in flight must not decrement replacement generation.
		req2 := &fwksched.InferenceRequest{RequestID: "req-flap"}
		require.NoError(t, p.PreRequest(t.Context(), req2, singleTargetResult(ep1)))
		ep2 := newTestEndpoint("pod-e")
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep2}))
		p.ResponseBody(t.Context(), req2, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, ep2.GetMetadata())
		require.Equal(t, int64(0), readLifecycle(t, p, ep2).InFlight)
		require.Equal(t, int64(0), readLifecycle(t, p, ep2).Completions)
		require.Equal(t, int64(0), readLifecycle(t, p, ep1).InFlight)
	})
}

func TestProducer_ReleaseOnceWithConcurrentLiveRequest(t *testing.T) {
	t.Parallel()

	p, _ := newTestProducer(t, "release-once", Config{MinCompletionsToActivate: 8}, nil)
	ep := newTestEndpoint("pod-live")
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
	res := singleTargetResult(ep)

	keep := &fwksched.InferenceRequest{RequestID: "keep"}
	require.NoError(t, p.PreRequest(t.Context(), keep, res))
	for i := range 64 {
		r := &fwksched.InferenceRequest{RequestID: fmt.Sprintf("r-%d", i)}
		require.NoError(t, p.PreRequest(t.Context(), r, res))
		entry, err := fwkplugin.ReadPluginStateKey[*lifecycleRequestEntry](p.pluginState, r.RequestID, requestStateKey)
		require.NoError(t, err)
		before := readLifecycle(t, p, ep).Completions
		if i == 0 {
			p.ResponseBody(t.Context(), r, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, ep.GetMetadata())
		} else {
			runAll(
				func() { p.pluginState.Delete(r.RequestID) },
				func() { entry.OnEvicted(r.RequestID, requestStateKey) },
				func() { p.RequestAbandoned(t.Context(), r) },
				func() {
					p.ResponseBody(t.Context(), r, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, ep.GetMetadata())
				},
				func() {
					p.ResponseBody(t.Context(), r, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, ep.GetMetadata())
				},
				func() {
					p.ResponseBody(t.Context(), r, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNotObserved}, nil)
				},
			)
		}
		got := readLifecycle(t, p, ep)
		require.Equal(t, int64(1), got.InFlight)
		delta := got.Completions - before
		require.True(t, delta == 0 || delta == 1, "unexpected completion delta %d", delta)
	}
	p.RequestAbandoned(t.Context(), keep)
	require.Equal(t, int64(0), readLifecycle(t, p, ep).InFlight)
}

func TestProducer_StaleDeletePointerIdentityGuard(t *testing.T) {
	t.Parallel()

	p, _ := newTestProducer(t, "stale-del", Config{MinCompletionsToActivate: 8}, nil)
	ep1 := newTestEndpoint("pod-flap")
	ep2 := newTestEndpoint("pod-flap")

	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep1}))
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep2}))
	require.Equal(t, attrlifecycle.StateGone, readLifecycle(t, p, ep1).State)
	require.Equal(t, attrlifecycle.StateJoining, readLifecycle(t, p, ep2).State)
	gen, ok := peekGeneration(ep2.GetAttributes(), p.genKey)
	require.True(t, ok)
	require.Equal(t, uint64(2), gen.generation)

	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: ep1}))
	require.Equal(t, attrlifecycle.StateJoining, readLifecycle(t, p, ep2).State)
	gen, ok = peekGeneration(ep2.GetAttributes(), p.genKey)
	require.True(t, ok)
	require.Equal(t, uint64(2), gen.generation)

	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: ep2}))
	require.Equal(t, attrlifecycle.StateGone, readLifecycle(t, p, ep2).State)
}

func TestProducer_CrossReplicaAggregation(t *testing.T) {
	t.Parallel()

	t1 := time.Date(2026, 12, 26, 12, 0, 0, 0, time.UTC)
	t2 := t1.Add(5 * time.Second)
	t3 := t1.Add(10 * time.Second)
	clk := newFakeClock(t1)
	reg := prometheus.NewRegistry()
	p1, _ := newTestProducerWithMetrics(t, "cr-1", Config{MinCompletionsToActivate: 8}, clk.Now, reg)
	p2, _ := newTestProducer(t, "cr-2", Config{MinCompletionsToActivate: 8}, clk.Now)

	spec := p1.CrossReplicaState()
	empty, ok := spec.Aggregate(nil).(*attrlifecycle.EndpointLifecycle)
	require.True(t, ok)
	require.Equal(t, attrlifecycle.EndpointLifecycle{}, *empty)

	ep1 := newTestEndpoint("pod-cr")
	ep2 := newTestEndpoint("pod-cr")
	require.NoError(t, p1.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep1}))
	clk.Advance(5 * time.Second)
	require.NoError(t, p2.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep2}))

	for i := range 4 {
		req := &fwksched.InferenceRequest{RequestID: fmt.Sprintf("p1-%d", i)}
		require.NoError(t, p1.PreRequest(t.Context(), req, singleTargetResult(ep1)))
		p1.ResponseBody(t.Context(), req, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, ep1.GetMetadata())
	}
	for i := range 5 {
		req := &fwksched.InferenceRequest{RequestID: fmt.Sprintf("p2-%d", i)}
		require.NoError(t, p2.PreRequest(t.Context(), req, singleTargetResult(ep2)))
		p2.ResponseBody(t.Context(), req, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, ep2.GetMetadata())
	}

	v1 := gobRoundTrip(t, spec.Read("default/pod-cr"))
	v2 := gobRoundTrip(t, p2.CrossReplicaState().Read("default/pod-cr"))
	merged := spec.Aggregate([]any{v1, v2}).(*attrlifecycle.EndpointLifecycle)
	require.Equal(t, attrlifecycle.StateActive, merged.State)
	require.Equal(t, int64(9), merged.Admissions)
	require.Equal(t, int64(9), merged.Completions)
	require.True(t, merged.EnteredAt.IsZero())

	// Aggregate is pure: local state, gauges, and DumpState stay local.
	require.Equal(t, attrlifecycle.StateJoining, readLifecycle(t, p1, ep1).State)
	require.Equal(t, float64(1), gaugeValue(p1, string(attrlifecycle.StateJoining)))
	require.Equal(t, float64(0), gaugeValue(p1, string(attrlifecycle.StateActive)))
	require.Equal(t, float64(0), transitionValue(p1, string(attrlifecycle.StateJoining), string(attrlifecycle.StateActive), reasonCompletions))

	// Deleted/unknown replica returns empty State and must not poison live peer.
	unknown := gobRoundTrip(t, p1.CrossReplicaState().Read("default/missing"))
	require.Empty(t, unknown.State)
	withMissing := spec.Aggregate([]any{unknown, v1}).(*attrlifecycle.EndpointLifecycle)
	require.Equal(t, attrlifecycle.StateJoining, withMissing.State)
	require.Equal(t, int64(4), withMissing.Completions)

	// 3-replica all-joining threshold-crossing associativity.
	j1 := &attrlifecycle.EndpointLifecycle{State: attrlifecycle.StateJoining, EnteredAt: t1, Admissions: 1, Completions: 1}
	j2 := &attrlifecycle.EndpointLifecycle{State: attrlifecycle.StateJoining, EnteredAt: t2, Admissions: 4, Completions: 4}
	j3 := &attrlifecycle.EndpointLifecycle{State: attrlifecycle.StateJoining, EnteredAt: t3, Admissions: 4, Completions: 4}
	g1 := spec.Aggregate([]any{j1, spec.Aggregate([]any{j2, j3})}).(*attrlifecycle.EndpointLifecycle)
	g2 := spec.Aggregate([]any{spec.Aggregate([]any{j1, j2}), j3}).(*attrlifecycle.EndpointLifecycle)
	g3 := spec.Aggregate([]any{j2, spec.Aggregate([]any{j1, j3})}).(*attrlifecycle.EndpointLifecycle)
	require.Equal(t, g1, g2)
	require.Equal(t, g1, g3)
	require.Equal(t, attrlifecycle.StateActive, g1.State)
	require.Equal(t, int64(9), g1.Completions)
	require.True(t, g1.EnteredAt.IsZero())

	// Mixed native-active + threshold-crossing joining associativity.
	a := &attrlifecycle.EndpointLifecycle{State: attrlifecycle.StateJoining, EnteredAt: t1, Admissions: 4, Completions: 4}
	b := &attrlifecycle.EndpointLifecycle{State: attrlifecycle.StateActive, EnteredAt: t2, Admissions: 6, Completions: 2}
	c := &attrlifecycle.EndpointLifecycle{State: attrlifecycle.StateJoining, EnteredAt: t3, Admissions: 4, Completions: 4}
	left := spec.Aggregate([]any{spec.Aggregate([]any{a, c}), b}).(*attrlifecycle.EndpointLifecycle)
	right := spec.Aggregate([]any{a, spec.Aggregate([]any{b, c})}).(*attrlifecycle.EndpointLifecycle)
	require.Equal(t, left, right)
	require.Equal(t, attrlifecycle.StateActive, left.State)
	require.True(t, left.EnteredAt.Equal(t2))

	// Negative gob values clamp to 0.
	neg := gobRoundTrip(t, &attrlifecycle.EndpointLifecycle{State: attrlifecycle.StateJoining, Admissions: -4, Completions: -4, InFlight: -4})
	clamped := spec.Aggregate([]any{&attrlifecycle.EndpointLifecycle{State: attrlifecycle.StateJoining, Admissions: 2, Completions: 1, InFlight: 1}, neg}).(*attrlifecycle.EndpointLifecycle)
	require.Equal(t, int64(2), clamped.Admissions)
	require.Equal(t, int64(1), clamped.Completions)
	require.Equal(t, int64(1), clamped.InFlight)

	// Signed int64 overflow saturates at math.MaxInt64.
	huge := &attrlifecycle.EndpointLifecycle{State: attrlifecycle.StateActive, Admissions: math.MaxInt64 - 1, Completions: math.MaxInt64 - 1, InFlight: math.MaxInt64 - 1}
	sat := spec.Aggregate([]any{huge, &attrlifecycle.EndpointLifecycle{State: attrlifecycle.StateActive, Admissions: 10, Completions: 10, InFlight: 10}}).(*attrlifecycle.EndpointLifecycle)
	require.Equal(t, int64(math.MaxInt64), sat.Admissions)
	require.Equal(t, int64(math.MaxInt64), sat.Completions)
	require.Equal(t, int64(math.MaxInt64), sat.InFlight)
}

func TestProducer_CrossReplicaInitialSyncProvenance(t *testing.T) {
	t.Parallel()

	tBoot := time.Date(2026, 12, 30, 12, 0, 0, 0, time.UTC)
	tJoin := tBoot.Add(-30 * time.Second)
	tConf := tBoot.Add(-60 * time.Second)
	tDrain := tBoot.Add(10 * time.Second)
	tGone := tBoot.Add(20 * time.Second)

	clk := newFakeClock(tBoot)
	disc := newStubEndpointDiscovery("disc")
	handle := fwkplugin.NewEppHandle(t.Context(), nil)
	handle.AddPlugin("disc", disc)
	reg := prometheus.NewRegistry()
	pRestart, _ := newTestProducerWithHandle(t, handle, "init-cr", Config{MinCompletionsToActivate: 8}, clk.Now, reg)
	var registrar fakeRegistrar
	require.NoError(t, pRestart.RegisterDependencies(&registrar))

	epInit := newTestEndpoint("pod-new")
	require.NoError(t, pRestart.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epInit}))
	spec := pRestart.CrossReplicaState()

	// Initial-sync provenance survives gob wire round-trip (both value and pointer-prototype decode).
	rawInit := spec.Read("default/pod-new").(*attrlifecycle.EndpointLifecycle)
	require.Equal(t, attrlifecycle.StateActive, rawInit.State)
	require.True(t, rawInit.IsInitialSync())
	wireInit := gobRoundTripPtr(t, rawInit)
	require.Equal(t, attrlifecycle.StateActive, wireInit.State)
	require.True(t, wireInit.IsInitialSync())
	require.True(t, wireInit.EnteredAt.Equal(tBoot))

	// Restarting EPP alone reports StateActive while keeping initial-sync rank.
	solo := spec.Aggregate([]any{wireInit}).(*attrlifecycle.EndpointLifecycle)
	require.Equal(t, attrlifecycle.StateActive, solo.State)
	require.True(t, solo.IsInitialSync())
	require.True(t, solo.EnteredAt.Equal(tBoot))

	// Two restarting EPPs report StateActive and retain initial-sync rank against a 3rd joining peer.
	init2Val := (&attrlifecycle.EndpointLifecycle{
		State:       attrlifecycle.StateActive,
		EnteredAt:   tBoot.Add(5 * time.Second),
		Admissions:  2,
		Completions: 1,
		InFlight:    1,
	}).WithInitialSync()
	wireInit2 := gobRoundTripPtr(t, &init2Val)
	twoInit := spec.Aggregate([]any{wireInit, wireInit2}).(*attrlifecycle.EndpointLifecycle)
	require.Equal(t, attrlifecycle.StateActive, twoInit.State)
	require.True(t, twoInit.IsInitialSync())
	require.True(t, twoInit.EnteredAt.Equal(tBoot))

	// Restarting EPP + peer Joining stays Joining with Joining peer's EnteredAt and summed counters.
	joining := gobRoundTripPtr(t, &attrlifecycle.EndpointLifecycle{
		State:       attrlifecycle.StateJoining,
		EnteredAt:   tJoin,
		Admissions:  5,
		Completions: 4,
		InFlight:    2,
	})
	withJoin := spec.Aggregate([]any{wireInit, joining}).(*attrlifecycle.EndpointLifecycle)
	require.Equal(t, attrlifecycle.StateJoining, withJoin.State)
	require.False(t, withJoin.IsInitialSync())
	require.True(t, withJoin.EnteredAt.Equal(tJoin))
	require.Equal(t, int64(5), withJoin.Admissions)
	require.Equal(t, int64(4), withJoin.Completions)
	require.Equal(t, int64(2), withJoin.InFlight)

	// Associative 3-way (twoInit + joining) keeps Joining state and Joining peer's EnteredAt.
	leftTwoInitJoin := spec.Aggregate([]any{twoInit, joining}).(*attrlifecycle.EndpointLifecycle)
	rightTwoInitJoin := spec.Aggregate([]any{wireInit, spec.Aggregate([]any{wireInit2, joining})}).(*attrlifecycle.EndpointLifecycle)
	require.True(t, lifecycleEqual(leftTwoInitJoin, rightTwoInitJoin))
	require.Equal(t, attrlifecycle.StateJoining, leftTwoInitJoin.State)
	require.True(t, leftTwoInitJoin.EnteredAt.Equal(tJoin))
	require.Equal(t, int64(7), leftTwoInitJoin.Admissions)
	require.Equal(t, int64(5), leftTwoInitJoin.Completions)
	require.Equal(t, int64(3), leftTwoInitJoin.InFlight)

	// Combined completions reaching threshold promote Joining + initial_sync to confirmed Active with zero EnteredAt.
	initWithCompVal := (&attrlifecycle.EndpointLifecycle{
		State:       attrlifecycle.StateActive,
		EnteredAt:   tBoot,
		Admissions:  4,
		Completions: 4,
		InFlight:    1,
	}).WithInitialSync()
	initWithComp := gobRoundTripPtr(t, &initWithCompVal)
	promoted := spec.Aggregate([]any{initWithComp, joining}).(*attrlifecycle.EndpointLifecycle)
	require.Equal(t, attrlifecycle.StateActive, promoted.State)
	require.False(t, promoted.IsInitialSync())
	require.True(t, promoted.EnteredAt.IsZero())
	require.Equal(t, int64(9), promoted.Admissions)
	require.Equal(t, int64(8), promoted.Completions)
	require.Equal(t, int64(3), promoted.InFlight)

	// initial_sync + confirmed Active (and 3-way with Joining) yields confirmed Active with confirmed EnteredAt.
	confirmed := gobRoundTripPtr(t, &attrlifecycle.EndpointLifecycle{
		State:       attrlifecycle.StateActive,
		EnteredAt:   tConf,
		Admissions:  3,
		Completions: 2,
	})
	initPlusConf := spec.Aggregate([]any{wireInit, confirmed}).(*attrlifecycle.EndpointLifecycle)
	require.Equal(t, attrlifecycle.StateActive, initPlusConf.State)
	require.False(t, initPlusConf.IsInitialSync())
	require.True(t, initPlusConf.EnteredAt.Equal(tConf))

	threeWayConf := spec.Aggregate([]any{wireInit, joining, confirmed}).(*attrlifecycle.EndpointLifecycle)
	require.Equal(t, attrlifecycle.StateActive, threeWayConf.State)
	require.False(t, threeWayConf.IsInitialSync())
	require.True(t, threeWayConf.EnteredAt.Equal(tConf))

	// initial_sync loses to Draining and Gone.
	draining := gobRoundTripPtr(t, &attrlifecycle.EndpointLifecycle{State: attrlifecycle.StateDraining, EnteredAt: tDrain})
	withDrain := spec.Aggregate([]any{wireInit, draining}).(*attrlifecycle.EndpointLifecycle)
	require.Equal(t, attrlifecycle.StateDraining, withDrain.State)
	require.False(t, withDrain.IsInitialSync())
	require.True(t, withDrain.EnteredAt.Equal(tDrain))

	gone := gobRoundTripPtr(t, &attrlifecycle.EndpointLifecycle{State: attrlifecycle.StateGone, EnteredAt: tGone})
	withGone := spec.Aggregate([]any{wireInit, gone}).(*attrlifecycle.EndpointLifecycle)
	require.Equal(t, attrlifecycle.StateGone, withGone.State)
	require.False(t, withGone.IsInitialSync())
	require.True(t, withGone.EnteredAt.Equal(tGone))

	// Local confirmation: error completions and < threshold completions keep initialSync true;
	// reaching minCompletionsToActivate clears initialSync without altering EnteredAt or metrics.
	errReq := &fwksched.InferenceRequest{RequestID: "init-err"}
	require.NoError(t, pRestart.PreRequest(t.Context(), errReq, singleTargetResult(epInit)))
	pRestart.ResponseBody(t.Context(), errReq, &fwkrh.Response{
		EndOfStream:      true,
		TerminationCause: fwkrh.TerminationCauseNatural,
		Headers:          map[string]string{reqcommon.PseudoHeaderStatus: "500"},
	}, epInit.GetMetadata())
	require.True(t, readLifecycle(t, pRestart, epInit).IsInitialSync())

	for i := range 7 {
		req := &fwksched.InferenceRequest{RequestID: fmt.Sprintf("init-ok-%d", i)}
		require.NoError(t, pRestart.PreRequest(t.Context(), req, singleTargetResult(epInit)))
		pRestart.ResponseBody(t.Context(), req, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, epInit.GetMetadata())
	}
	require.True(t, readLifecycle(t, pRestart, epInit).IsInitialSync())
	zeroJoining := gobRoundTripPtr(t, &attrlifecycle.EndpointLifecycle{State: attrlifecycle.StateJoining, EnteredAt: tJoin})
	beforeConfirm := spec.Aggregate([]any{spec.Read("default/pod-new"), zeroJoining}).(*attrlifecycle.EndpointLifecycle)
	require.Equal(t, attrlifecycle.StateJoining, beforeConfirm.State)
	require.True(t, beforeConfirm.EnteredAt.Equal(tJoin))

	// 8th natural non-error completion confirms local state.
	req8 := &fwksched.InferenceRequest{RequestID: "init-ok-7"}
	require.NoError(t, pRestart.PreRequest(t.Context(), req8, singleTargetResult(epInit)))
	pRestart.ResponseBody(t.Context(), req8, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, epInit.GetMetadata())
	confirmedLocal := gobRoundTripPtr(t, spec.Read("default/pod-new"))
	require.Equal(t, attrlifecycle.StateActive, confirmedLocal.State)
	require.False(t, confirmedLocal.IsInitialSync())
	require.True(t, confirmedLocal.EnteredAt.Equal(tBoot))
	require.Equal(t, float64(1), gaugeValue(pRestart, string(attrlifecycle.StateActive)))
	require.Equal(t, float64(1), transitionValue(pRestart, stateNew, string(attrlifecycle.StateActive), reasonInitialSync))
	require.Equal(t, float64(0), transitionValue(pRestart, string(attrlifecycle.StateActive), string(attrlifecycle.StateActive), reasonCompletions))

	// Confirmed local state now outranks a peer's Joining state (with 0 peer completions).
	afterConfirm := spec.Aggregate([]any{confirmedLocal, zeroJoining}).(*attrlifecycle.EndpointLifecycle)
	require.Equal(t, attrlifecycle.StateActive, afterConfirm.State)
	require.False(t, afterConfirm.IsInitialSync())
	require.True(t, afterConfirm.EnteredAt.Equal(tBoot))
}

func TestProducer_CrossReplicaAlgebraicInvariants(t *testing.T) {
	t.Parallel()

	t1 := time.Date(2026, 12, 30, 10, 0, 0, 0, time.UTC)
	t2 := t1.Add(5 * time.Second)
	t3 := t1.Add(10 * time.Second)
	t4 := t1.Add(15 * time.Second)

	p, _ := newTestProducer(t, "cr-alg", Config{MinCompletionsToActivate: 8}, nil)
	spec := p.CrossReplicaState()
	agg := func(vals ...*attrlifecycle.EndpointLifecycle) *attrlifecycle.EndpointLifecycle {
		in := make([]any, len(vals))
		for i, v := range vals {
			in[i] = v
		}
		return spec.Aggregate(in).(*attrlifecycle.EndpointLifecycle)
	}

	init0 := (&attrlifecycle.EndpointLifecycle{State: attrlifecycle.StateActive, EnteredAt: t1}).WithInitialSync()
	init5 := (&attrlifecycle.EndpointLifecycle{State: attrlifecycle.StateActive, EnteredAt: t2, Admissions: 5, Completions: 5, InFlight: 1}).WithInitialSync()
	init9 := (&attrlifecycle.EndpointLifecycle{State: attrlifecycle.StateActive, EnteredAt: t3, Admissions: 9, Completions: 9}).WithInitialSync()

	states := []*attrlifecycle.EndpointLifecycle{
		{},
		&init0,
		&init5,
		&init9,
		{State: attrlifecycle.StateJoining, EnteredAt: t1},
		{State: attrlifecycle.StateJoining, EnteredAt: t2, Admissions: 4, Completions: 4, InFlight: 2},
		{State: attrlifecycle.StateActive},
		{State: attrlifecycle.StateActive, EnteredAt: t3, Admissions: 2, Completions: 1},
		{State: attrlifecycle.StateDraining, EnteredAt: t4},
		{State: attrlifecycle.StateGone, EnteredAt: t4.Add(time.Second)},
	}

	// Zero-counter idempotency: agg(x, x) == x.
	for _, x := range states {
		if x.Admissions == 0 && x.Completions == 0 && x.InFlight == 0 {
			got := agg(x, x)
			require.True(t, lifecycleEqual(x, got), "idempotency failed for %+v: got %+v", x, got)
		}
	}

	// Commutativity and unary idempotency over all pairs.
	for i, a := range states {
		for j, b := range states {
			fwd := agg(a, b)
			rev := agg(b, a)
			require.True(t, lifecycleEqual(fwd, rev), "commutativity failed for (%d,%d): fwd=%+v rev=%+v", i, j, fwd, rev)
			reagg := agg(fwd)
			require.True(t, lifecycleEqual(fwd, reagg), "unary idempotency failed for (%d,%d): fwd=%+v agg(fwd)=%+v", i, j, fwd, reagg)
		}
	}

	// Strict 3-replica associativity over all triples.
	for i, a := range states {
		for j, b := range states {
			ab := agg(a, b)
			for k, c := range states {
				left := agg(ab, c)
				right := agg(a, agg(b, c))
				flat := agg(a, b, c)
				require.True(t, lifecycleEqual(left, right), "associativity L!=R for (%d,%d,%d): L=%+v R=%+v", i, j, k, left, right)
				require.True(t, lifecycleEqual(left, flat), "associativity L!=flat for (%d,%d,%d): L=%+v flat=%+v", i, j, k, left, flat)
			}
		}
	}
}

func TestProducer_DumpState(t *testing.T) {
	t.Parallel()

	p, _ := newTestProducer(t, "dump", Config{MinCompletionsToActivate: 8}, nil)
	for i := 124; i >= 0; i-- {
		ep := newTestEndpoint(fmt.Sprintf("pod-%03d", i))
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
	}
	raw, err := p.DumpState()
	require.NoError(t, err)
	var decoded struct {
		Endpoints []struct {
			Endpoint string `json:"endpoint"`
			State    string `json:"state"`
		} `json:"endpoints"`
		TotalEndpoints int  `json:"totalEndpoints"`
		MaxEndpoints   int  `json:"maxEndpoints"`
		Truncated      bool `json:"truncated"`
	}
	require.NoError(t, json.Unmarshal(raw, &decoded))
	require.Equal(t, 125, decoded.TotalEndpoints)
	require.Equal(t, fwkplugin.MaxDebugDumpEndpoints, decoded.MaxEndpoints)
	require.True(t, decoded.Truncated)
	require.Len(t, decoded.Endpoints, fwkplugin.MaxDebugDumpEndpoints)
	names := make([]string, len(decoded.Endpoints))
	for i, ep := range decoded.Endpoints {
		names[i] = ep.Endpoint
	}
	require.True(t, slices.IsSorted(names))
	require.Equal(t, "default/pod-000", names[0])
}

func TestProducer_MetricsLowCardinality(t *testing.T) {
	t.Parallel()

	reg := prometheus.NewRegistry()
	ctx, cancel := context.WithCancel(t.Context())
	t.Cleanup(cancel)
	handle := fwkplugin.NewEppHandle(ctx, nil, fwkplugin.WithMetricsRecorder(reg))
	clk := newFakeClock(time.Unix(1000, 0))
	raw, err := Factory("lc-metrics", fwkplugin.StrictDecoder(json.RawMessage(`{"minCompletionsToActivate":1}`)), handle)
	require.NoError(t, err)
	p := raw.(*Producer)
	p.now = clk.Now

	ep := newTestEndpoint("pod-m")
	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
	req := &fwksched.InferenceRequest{RequestID: "rm-1"}
	require.NoError(t, p.PreRequest(ctx, req, singleTargetResult(ep)))
	p.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, ep.GetMetadata())
	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: ep}))

	families, err := reg.Gather()
	require.NoError(t, err)
	byName := make(map[string]*dto.MetricFamily, len(families))
	for _, f := range families {
		byName[f.GetName()] = f
	}
	require.Len(t, byName, 2)
	require.Contains(t, byName, "llm_d_epp_endpoint_lifecycle_count")
	require.Contains(t, byName, "llm_d_epp_endpoint_lifecycle_transitions_total")

	assertLabels := func(f *dto.MetricFamily, want []string) {
		for _, m := range f.GetMetric() {
			got := make([]string, 0, len(m.GetLabel()))
			for _, lp := range m.GetLabel() {
				got = append(got, lp.GetName())
			}
			require.Equal(t, want, got)
		}
	}
	assertLabels(byName["llm_d_epp_endpoint_lifecycle_count"], []string{"producer_name", "state"})
	assertLabels(byName["llm_d_epp_endpoint_lifecycle_transitions_total"], []string{"from_state", "producer_name", "reason", "to_state"})

	var transSum float64
	for _, m := range byName["llm_d_epp_endpoint_lifecycle_transitions_total"].GetMetric() {
		transSum += m.GetCounter().GetValue()
	}
	require.Equal(t, float64(3), transSum) // new->joining, joining->active, active->gone
}

func TestProducer_ConcurrentReadWrite(t *testing.T) {
	t.Parallel()

	p, _ := newTestProducer(t, "conc", Config{MinCompletionsToActivate: 4}, nil)
	ep := newTestEndpoint("pod-conc")
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
	res := singleTargetResult(ep)
	spec := p.CrossReplicaState()

	stop := make(chan struct{})
	var readersWG sync.WaitGroup
	for range 8 {
		readersWG.Go(func() {
			for {
				select {
				case <-stop:
					return
				default:
					_, _ = fwkdl.ReadAttribute[*attrlifecycle.EndpointLifecycle](ep.GetAttributes(), p.dk)
					_ = spec.Read("default/pod-conc")
					_, _ = p.DumpState()
				}
			}
		})
	}
	var seq atomic.Int64
	var writersWG sync.WaitGroup
	for w := range 4 {
		writersWG.Go(func() {
			for i := range 200 {
				id := fmt.Sprintf("w%d-r%d-%d", w, i, seq.Add(1))
				req := &fwksched.InferenceRequest{RequestID: id}
				_ = p.PreRequest(t.Context(), req, res)
				if i%5 == 0 {
					p.RequestAbandoned(t.Context(), req)
				} else {
					p.ResponseBody(t.Context(), req, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, ep.GetMetadata())
				}
			}
		})
	}
	writersWG.Wait()
	close(stop)
	readersWG.Wait()
	require.Equal(t, int64(0), readLifecycle(t, p, ep).InFlight)
}

func BenchmarkDynamicAttributeRead(b *testing.B) {
	ctx, cancel := context.WithCancel(log.IntoContext(b.Context(), logr.Discard()))
	b.Cleanup(cancel)
	resolvedActive, err := resolveConfig(Config{MinCompletionsToActivate: 8})
	if err != nil {
		b.Fatal(err)
	}
	activeHandle := fwkplugin.NewEppHandle(ctx, nil)
	activeHandle.AddPlugin("disc", newStubEndpointDiscovery("disc"))
	activeP := newProducer(ctx, activeHandle, "bench-active", resolvedActive, nil, nil)
	activeEP := newTestEndpoint("pod-active")
	_ = activeP.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: activeEP})

	resolvedJoining, err := resolveConfig(Config{MinCompletionsToActivate: 8})
	if err != nil {
		b.Fatal(err)
	}
	joiningP := newProducer(ctx, nil, "bench-joining", resolvedJoining, nil, nil)
	joiningEP := newTestEndpoint("pod-joining")
	_ = joiningP.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: joiningEP})
	// Arm joiningEP deadline once so joining_get benchmarks the deadline-check branch.
	armReq := &fwksched.InferenceRequest{RequestID: "bench-arm"}
	_ = joiningP.PreRequest(ctx, armReq, singleTargetResult(joiningEP))
	joiningP.RequestAbandoned(ctx, armReq)

	b.Run("active_get", func(b *testing.B) {
		attrs := activeEP.GetAttributes()
		b.ReportAllocs()
		for b.Loop() {
			v, _ := attrs.Get(activeP.dk)
			_ = v
		}
	})
	b.Run("active_peek", func(b *testing.B) {
		peeker := activeEP.GetAttributes().(interface {
			Peek(fwkplugin.DataKey) (fwkdl.Cloneable, bool)
		})
		b.ReportAllocs()
		for b.Loop() {
			v, _ := peeker.Peek(activeP.dk)
			_ = v
		}
	})
	b.Run("joining_get", func(b *testing.B) {
		attrs := joiningEP.GetAttributes()
		b.ReportAllocs()
		for b.Loop() {
			v, _ := attrs.Get(joiningP.dk)
			_ = v
		}
	})
	// NewOverlayAttributes and Produce are hoisted outside b.Loop so the
	// benchmark isolates overlay read-through cost with zero overlay map state.
	b.Run("overlay_get_zero_overlay_allocs", func(b *testing.B) {
		overlay := fwkdl.NewOverlayAttributes(activeEP.GetAttributes())
		schedEP := fwksched.NewEndpoint(activeEP.GetMetadata(), fwkdl.NewMetrics(), overlay)
		_ = activeP.Produce(ctx, &fwksched.InferenceRequest{}, []fwksched.Endpoint{schedEP})
		b.ReportAllocs()
		for b.Loop() {
			v, _ := overlay.Get(activeP.dk)
			_ = v
		}
	})
}

func BenchmarkPreRequestAndEndOfStream(b *testing.B) {
	ctx, cancel := context.WithCancel(log.IntoContext(b.Context(), logr.Discard()))
	b.Cleanup(cancel)
	resolved, err := resolveConfig(Config{MinCompletionsToActivate: 8})
	if err != nil {
		b.Fatal(err)
	}
	p := newProducer(ctx, nil, "bench-cycle", resolved, nil, nil)
	ep := newTestEndpoint("pod-cycle")
	_ = p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep})
	res := singleTargetResult(ep)
	req := &fwksched.InferenceRequest{RequestID: "bench-req"}
	resp := &fwkrh.Response{RequestID: "bench-req", EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}
	md := ep.GetMetadata()
	b.ReportAllocs()
	for b.Loop() {
		_ = p.PreRequest(ctx, req, res)
		p.ResponseBody(ctx, req, resp, md)
	}
}

// BenchmarkProducer_ParallelReadWrite splits b.RunParallel workers 2:1 between
// attribute readers and PreRequest+EOS writers so b.ReportAllocs reflects only
// benchmarked operations with no unthrottled background goroutine allocations.
func BenchmarkProducer_ParallelReadWrite(b *testing.B) {
	ctx, cancel := context.WithCancel(log.IntoContext(b.Context(), logr.Discard()))
	b.Cleanup(cancel)
	resolved, err := resolveConfig(Config{MinCompletionsToActivate: 8})
	if err != nil {
		b.Fatal(err)
	}
	p := newProducer(ctx, nil, "bench-rw", resolved, nil, nil)
	ep := newTestEndpoint("pod-rw")
	_ = p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep})
	res := singleTargetResult(ep)
	md := ep.GetMetadata()
	attrs := ep.GetAttributes()
	var workerSeq atomic.Int64

	b.ReportAllocs()
	b.RunParallel(func(pb *testing.PB) {
		workerID := workerSeq.Add(1)
		if workerID%3 != 0 {
			for pb.Next() {
				v, _ := attrs.Get(p.dk)
				_ = v
			}
			return
		}
		reqID := fmt.Sprintf("worker-%d", workerID)
		req := &fwksched.InferenceRequest{RequestID: reqID}
		resp := &fwkrh.Response{RequestID: reqID, EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}
		for pb.Next() {
			_ = p.PreRequest(ctx, req, res)
			p.ResponseBody(ctx, req, resp, md)
		}
	})
}

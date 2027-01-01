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

package disagg

import (
	"context"
	"encoding/json"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	k8stypes "k8s.io/apimachinery/pkg/types"
	testclock "k8s.io/utils/clock/testing"
	"k8s.io/utils/ptr"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
)

const testNixlHealthDeciderName = "nixl-health"

// countingPDDecider returns allow and counts its calls.
type countingPDDecider struct {
	allow bool
	calls int
}

func (m *countingPDDecider) TypedName() plugin.TypedName { return plugin.TypedName{} }

func (m *countingPDDecider) disaggregate(_ context.Context, _ *scheduling.InferenceRequest, _ scheduling.Endpoint) bool {
	m.calls++
	return m.allow
}

func makeDecodeEndpoint(name string) scheduling.Endpoint {
	return makeEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: name}, "10.0.0.1", testPodPort, nil)
}

func setFailedTransfers(ep scheduling.Endpoint, value float64) {
	ep.Put(attrmetrics.NixlFailedTransfersDataKey, attrmetrics.ScalarMetricValue(value))
}

func durationParam(d time.Duration) *metav1.Duration {
	return &metav1.Duration{Duration: d}
}

// nixlHealthConfig returns a configuration with the given threshold and the
// default window and decline durations.
func nixlHealthConfig(threshold int) NixlHealthPDDeciderConfig {
	return NixlHealthPDDeciderConfig{FailedTransfersThreshold: ptr.To(threshold)}
}

func newTestNixlHealthDecider(t *testing.T, inner deciderPlugin, config NixlHealthPDDeciderConfig) (*NixlHealthPDDecider, *testclock.FakeClock) {
	t.Helper()
	d, err := NewNixlHealthPDDecider(inner, config)
	require.NoError(t, err)
	clock := testclock.NewFakeClock(time.Unix(1_000_000, 0))
	d.clock = clock
	return d, clock
}

func TestNixlHealthPDDeciderFactory(t *testing.T) {
	handle := handleWithDeciders(t.Context())

	tests := []struct {
		name   string
		params string
		want   nixlHealthSettings
	}{
		{
			name:   "defaults",
			params: `{"decider": "prefix-based-pd-decider"}`,
			want: nixlHealthSettings{
				threshold:          defaultNixlFailedTransfersThreshold,
				window:             defaultNixlFailureWindow,
				declineDuration:    defaultNixlDeclineDuration,
				maxDeclineDuration: defaultNixlMaxDeclineDuration,
			},
		},
		{
			name: "explicit_parameters",
			params: `{"decider": "always-disagg-pd-decider", "failedTransfersThreshold": 2, "window": "30s",
				"declineDuration": "10s", "maxDeclineDuration": "40s"}`,
			want: nixlHealthSettings{
				threshold:          2,
				window:             30 * time.Second,
				declineDuration:    10 * time.Second,
				maxDeclineDuration: 40 * time.Second,
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p, err := NixlHealthPDDeciderPluginFactory(testNixlHealthDeciderName,
				plugin.StrictDecoder(json.RawMessage(tt.params)), handle)
			require.NoError(t, err)
			d, ok := p.(*NixlHealthPDDecider)
			require.True(t, ok)
			assert.Equal(t, plugin.TypedName{Type: NixlHealthPDDeciderPluginType, Name: testNixlHealthDeciderName}, d.TypedName())
			assert.Equal(t, tt.want, d.settings)
		})
	}
}

func TestNixlHealthPDDeciderFactory_Errors(t *testing.T) {
	handle := handleWithDeciders(t.Context())
	// A plugin that exists but is not a PD decider.
	notDecider, err := HandlerFactory("h", nil, handle)
	require.NoError(t, err)
	handle.AddPlugin(PrefixBasedPDDeciderPluginType+"-handler", notDecider)

	tests := []struct {
		name   string
		params string
	}{
		{name: "missing_decider", params: `{}`},
		{name: "unknown_decider", params: `{"decider": "no-such-plugin"}`},
		{name: "decider_is_not_a_pd_decider", params: `{"decider": "` + PrefixBasedPDDeciderPluginType + `-handler"}`},
		{name: "zero_threshold", params: `{"decider": "prefix-based-pd-decider", "failedTransfersThreshold": 0}`},
		{name: "negative_threshold", params: `{"decider": "prefix-based-pd-decider", "failedTransfersThreshold": -1}`},
		{name: "zero_window", params: `{"decider": "prefix-based-pd-decider", "window": "0s"}`},
		{name: "zero_decline_duration", params: `{"decider": "prefix-based-pd-decider", "declineDuration": "0s"}`},
		{name: "max_below_decline_duration", params: `{"decider": "prefix-based-pd-decider", "declineDuration": "1m", "maxDeclineDuration": "30s"}`},
		{name: "decline_duration_above_default_max", params: `{"decider": "prefix-based-pd-decider", "declineDuration": "10m"}`},
		{name: "unknown_field", params: `{"decider": "prefix-based-pd-decider", "threshold": 3}`},
		{name: "invalid_json", params: `{"decider": `},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p, err := NixlHealthPDDeciderPluginFactory(testNixlHealthDeciderName,
				plugin.StrictDecoder(json.RawMessage(tt.params)), handle)
			assert.Error(t, err)
			assert.Nil(t, p)
		})
	}
}

func TestNixlHealthPDDeciderConfigParser_DeclaresDeciderDependency(t *testing.T) {
	cfg, err := NixlHealthPDDeciderConfigParser(
		plugin.StrictDecoder(json.RawMessage(`{"decider": "prefix-based-pd-decider"}`)), nil)
	require.NoError(t, err)
	parsed, ok := cfg.(NixlHealthPDDeciderConfig)
	require.True(t, ok)
	assert.Equal(t, "prefix-based-pd-decider", parsed.Decider)
}

func TestNixlHealthPDDecider_DelegatesWhenCounterAbsent(t *testing.T) {
	for _, allow := range []bool{true, false} {
		t.Run(fmt.Sprintf("allow_%t", allow), func(t *testing.T) {
			inner := &countingPDDecider{allow: allow}
			d, _ := newTestNixlHealthDecider(t, inner, nixlHealthConfig(1))

			assert.Equal(t, allow, d.disaggregate(t.Context(), completionsRequest(testLongPrompt), makeDecodeEndpoint("pod1")))
			assert.Equal(t, 1, inner.calls)
		})
	}
}

func TestNixlHealthPDDecider_DelegatesForNilEndpoint(t *testing.T) {
	inner := &countingPDDecider{allow: true}
	d, _ := newTestNixlHealthDecider(t, inner, nixlHealthConfig(1))

	assert.True(t, d.disaggregate(t.Context(), completionsRequest(testLongPrompt), nil))
	assert.Equal(t, 1, inner.calls)
}

// Failures counted before the decider first evaluated the endpoint are history,
// not a current failure rate.
func TestNixlHealthPDDecider_FirstObservationIsBaseline(t *testing.T) {
	inner := &countingPDDecider{allow: true}
	d, _ := newTestNixlHealthDecider(t, inner, nixlHealthConfig(1))
	ep := makeDecodeEndpoint("pod1")
	setFailedTransfers(ep, 44)

	assert.True(t, d.disaggregate(t.Context(), completionsRequest(testLongPrompt), ep))
	assert.True(t, d.disaggregate(t.Context(), completionsRequest(testLongPrompt), ep))
}

func TestNixlHealthPDDecider_ThresholdWithinWindow(t *testing.T) {
	ctx := t.Context()
	inner := &countingPDDecider{allow: true}
	d, clock := newTestNixlHealthDecider(t, inner, nixlHealthConfig(3))
	ep := makeDecodeEndpoint("pod1")
	req := completionsRequest(testLongPrompt)

	setFailedTransfers(ep, 10)
	require.True(t, d.disaggregate(ctx, req, ep), "baseline")

	clock.Step(10 * time.Second)
	setFailedTransfers(ep, 12)
	assert.True(t, d.disaggregate(ctx, req, ep), "2 failures in the window are below the threshold of 3")

	clock.Step(10 * time.Second)
	setFailedTransfers(ep, 13)
	callsBefore := inner.calls
	assert.False(t, d.disaggregate(ctx, req, ep), "3 failures in the window reach the threshold")
	assert.Equal(t, callsBefore, inner.calls, "the wrapped decider is not consulted while declining")

	clock.Step(10 * time.Second)
	assert.False(t, d.disaggregate(ctx, req, ep), "the decline lasts without new increases")
}

func TestNixlHealthPDDecider_FailuresAgeOutOfWindow(t *testing.T) {
	ctx := t.Context()
	inner := &countingPDDecider{allow: true}
	d, clock := newTestNixlHealthDecider(t, inner, nixlHealthConfig(2))
	ep := makeDecodeEndpoint("pod1")
	req := completionsRequest(testLongPrompt)

	setFailedTransfers(ep, 0)
	require.True(t, d.disaggregate(ctx, req, ep))

	clock.Step(time.Second)
	setFailedTransfers(ep, 1)
	require.True(t, d.disaggregate(ctx, req, ep))

	clock.Step(30 * time.Second)
	require.True(t, d.disaggregate(ctx, req, ep))

	clock.Step(31 * time.Second)
	setFailedTransfers(ep, 2)
	assert.True(t, d.disaggregate(ctx, req, ep), "the first failure aged out, leaving one")

	clock.Step(time.Second)
	setFailedTransfers(ep, 3)
	assert.False(t, d.disaggregate(ctx, req, ep), "two failures 1s apart reach the threshold")
}

func TestNixlHealthPDDecider_DeclineEndsAfterDeclineDuration(t *testing.T) {
	ctx := t.Context()
	inner := &countingPDDecider{allow: true}
	d, clock := newTestNixlHealthDecider(t, inner, nixlHealthConfig(1))
	ep := makeDecodeEndpoint("pod1")
	req := completionsRequest(testLongPrompt)

	setFailedTransfers(ep, 0)
	require.True(t, d.disaggregate(ctx, req, ep))
	clock.Step(time.Second)
	setFailedTransfers(ep, 1)
	require.False(t, d.disaggregate(ctx, req, ep))

	clock.Step(defaultNixlDeclineDuration - time.Nanosecond)
	assert.False(t, d.disaggregate(ctx, req, ep), "still declining just before the decline ends")

	clock.Step(time.Nanosecond)
	callsBefore := inner.calls
	assert.True(t, d.disaggregate(ctx, req, ep), "the decline ended")
	assert.Equal(t, callsBefore+1, inner.calls, "the wrapped decider decides again")
}

// A decline that starts within the window after the previous one ended lasts
// one declineDuration longer, up to maxDeclineDuration. A decline that starts
// later starts over at declineDuration.
func TestNixlHealthPDDecider_ConsecutiveDeclinesGrow(t *testing.T) {
	ctx := t.Context()
	inner := &countingPDDecider{allow: true}
	d, clock := newTestNixlHealthDecider(t, inner, NixlHealthPDDeciderConfig{
		FailedTransfersThreshold: ptr.To(1),
		Window:                   durationParam(time.Minute),
		DeclineDuration:          durationParam(30 * time.Second),
		MaxDeclineDuration:       durationParam(70 * time.Second),
	})
	ep := makeDecodeEndpoint("pod1")
	req := completionsRequest(testLongPrompt)
	setFailedTransfers(ep, 0)
	require.True(t, d.disaggregate(ctx, req, ep), "baseline")

	tests := []struct {
		name string
		// gap is the time from the end of the previous decline to the failure
		// that starts the next. The endpoint is evaluated halfway through it.
		gap  time.Duration
		want time.Duration
	}{
		{name: "first_decline", gap: time.Second, want: 30 * time.Second},
		{name: "second_consecutive_decline", gap: time.Second, want: 60 * time.Second},
		{name: "third_consecutive_decline_is_capped", gap: time.Second, want: 70 * time.Second},
		{name: "capped_decline_stays_capped", gap: time.Minute, want: 70 * time.Second},
		{name: "decline_after_a_quiet_window_starts_over", gap: time.Minute + time.Second, want: 30 * time.Second},
	}
	failures := 0.0
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			clock.Step(tt.gap / 2)
			require.True(t, d.disaggregate(ctx, req, ep), "not declining between declines")
			clock.Step(tt.gap - tt.gap/2)
			failures++
			setFailedTransfers(ep, failures)
			require.False(t, d.disaggregate(ctx, req, ep), "the failure starts a decline")

			clock.Step(tt.want - time.Nanosecond)
			assert.False(t, d.disaggregate(ctx, req, ep), "still declining just before %s", tt.want)
			clock.Step(time.Nanosecond)
			assert.True(t, d.disaggregate(ctx, req, ep), "the decline ended after %s", tt.want)
		})
	}
}

// While declining, the decode endpoint makes no NIXL transfers for this
// decider, so an increase seen then comes from transfers that started before
// the decline.
func TestNixlHealthPDDecider_IncreasesWhileDecliningAreNotCounted(t *testing.T) {
	tests := []struct {
		name string
		// observeDuringDecline evaluates the endpoint once more before the decline ends.
		observeDuringDecline bool
	}{
		{name: "seen_during_the_decline", observeDuringDecline: true},
		{name: "first_seen_when_the_decline_ends", observeDuringDecline: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := t.Context()
			d, clock := newTestNixlHealthDecider(t, &countingPDDecider{allow: true}, nixlHealthConfig(2))
			ep := makeDecodeEndpoint("pod1")
			req := completionsRequest(testLongPrompt)
			setFailedTransfers(ep, 0)
			require.True(t, d.disaggregate(ctx, req, ep))
			clock.Step(time.Second)
			setFailedTransfers(ep, 2)
			require.False(t, d.disaggregate(ctx, req, ep))

			setFailedTransfers(ep, 7)
			if tt.observeDuringDecline {
				clock.Step(time.Second)
				require.False(t, d.disaggregate(ctx, req, ep))
			}
			clock.Step(defaultNixlDeclineDuration)
			assert.True(t, d.disaggregate(ctx, req, ep), "the decline ended")

			clock.Step(time.Second)
			setFailedTransfers(ep, 8)
			assert.True(t, d.disaggregate(ctx, req, ep), "one failure after the decline is below the threshold of 2")
		})
	}
}

// A counter that goes down means the engine restarted. The failures counted
// before the restart are dropped and the post-restart count is new failures.
func TestNixlHealthPDDecider_CounterReset(t *testing.T) {
	ctx := t.Context()
	inner := &countingPDDecider{allow: true}
	d, clock := newTestNixlHealthDecider(t, inner, nixlHealthConfig(3))
	ep := makeDecodeEndpoint("pod1")
	req := completionsRequest(testLongPrompt)

	setFailedTransfers(ep, 40)
	require.True(t, d.disaggregate(ctx, req, ep))
	clock.Step(time.Second)
	setFailedTransfers(ep, 43)
	require.False(t, d.disaggregate(ctx, req, ep))

	clock.Step(time.Second)
	setFailedTransfers(ep, 0)
	assert.True(t, d.disaggregate(ctx, req, ep), "a restart ends the decline")

	clock.Step(time.Second)
	setFailedTransfers(ep, 2)
	assert.True(t, d.disaggregate(ctx, req, ep), "2 failures after the restart")

	clock.Step(time.Second)
	setFailedTransfers(ep, 1)
	assert.True(t, d.disaggregate(ctx, req, ep), "a second restart that already failed once")
	clock.Step(time.Second)
	setFailedTransfers(ep, 3)
	assert.False(t, d.disaggregate(ctx, req, ep), "1 failure at the restart plus 2 after it reach the threshold")
}

func TestNixlHealthPDDecider_RestartResetsDeclineLength(t *testing.T) {
	ctx := t.Context()
	d, clock := newTestNixlHealthDecider(t, &countingPDDecider{allow: true}, nixlHealthConfig(1))
	ep := makeDecodeEndpoint("pod1")
	req := completionsRequest(testLongPrompt)
	setFailedTransfers(ep, 0)
	require.True(t, d.disaggregate(ctx, req, ep))

	clock.Step(time.Second)
	setFailedTransfers(ep, 1)
	require.False(t, d.disaggregate(ctx, req, ep), "first decline")
	clock.Step(defaultNixlDeclineDuration)
	require.True(t, d.disaggregate(ctx, req, ep), "the first decline ended")
	clock.Step(time.Second)
	setFailedTransfers(ep, 2)
	require.False(t, d.disaggregate(ctx, req, ep), "second decline, twice as long")

	clock.Step(time.Second)
	setFailedTransfers(ep, 0)
	require.True(t, d.disaggregate(ctx, req, ep), "the restart ends the decline")
	clock.Step(time.Second)
	setFailedTransfers(ep, 1)
	require.False(t, d.disaggregate(ctx, req, ep), "a decline after the restart")

	clock.Step(defaultNixlDeclineDuration)
	assert.True(t, d.disaggregate(ctx, req, ep), "the decline after the restart lasts declineDuration")
}

func TestNixlHealthPDDecider_EndpointsAreIndependent(t *testing.T) {
	ctx := t.Context()
	d, clock := newTestNixlHealthDecider(t, &countingPDDecider{allow: true}, nixlHealthConfig(1))
	failing := makeDecodeEndpoint("pod1")
	healthy := makeDecodeEndpoint("pod2")
	req := completionsRequest(testLongPrompt)

	setFailedTransfers(failing, 0)
	setFailedTransfers(healthy, 0)
	require.True(t, d.disaggregate(ctx, req, failing))
	require.True(t, d.disaggregate(ctx, req, healthy))

	clock.Step(time.Second)
	setFailedTransfers(failing, 5)
	assert.False(t, d.disaggregate(ctx, req, failing))
	assert.True(t, d.disaggregate(ctx, req, healthy))
}

// The history of an endpoint that is not evaluated for a window, such as a
// replaced pod, is dropped, unless its last decline ended within the window.
func TestNixlHealthPDDecider_ForgetsIdleEndpoints(t *testing.T) {
	ctx := t.Context()
	d, clock := newTestNixlHealthDecider(t, &countingPDDecider{allow: true}, NixlHealthPDDeciderConfig{
		FailedTransfersThreshold: ptr.To(1),
		DeclineDuration:          durationParam(2 * time.Minute),
		MaxDeclineDuration:       durationParam(2 * time.Minute),
	})
	req := completionsRequest(testLongPrompt)

	gone := makeDecodeEndpoint("replaced-pod")
	setFailedTransfers(gone, 7)
	require.True(t, d.disaggregate(ctx, req, gone))

	declined := makeDecodeEndpoint("declined-pod")
	setFailedTransfers(declined, 0)
	require.True(t, d.disaggregate(ctx, req, declined))
	clock.Step(time.Second)
	setFailedTransfers(declined, 1)
	require.False(t, d.disaggregate(ctx, req, declined), "declining until 2m1s")

	active := makeDecodeEndpoint("pod1")
	setFailedTransfers(active, 0)
	tracked := func(ep scheduling.Endpoint) bool {
		d.mu.RLock()
		defer d.mu.RUnlock()
		_, ok := d.endpoints[ep.GetMetadata().ID]
		return ok
	}

	clock.Step(time.Minute)
	require.True(t, d.disaggregate(ctx, req, active))
	assert.False(t, tracked(gone), "idle for a window")
	assert.True(t, tracked(declined), "declining")

	clock.Step(90 * time.Second)
	require.True(t, d.disaggregate(ctx, req, active))
	assert.True(t, tracked(declined), "the decline ended less than a window ago")

	clock.Step(time.Minute)
	require.True(t, d.disaggregate(ctx, req, active))
	assert.False(t, tracked(declined), "the decline ended more than a window ago")
	assert.True(t, tracked(active))
}

func TestNixlHealthPDDecider_CountsDeclinedRequests(t *testing.T) {
	ctx := t.Context()
	d, clock := newTestNixlHealthDecider(t, &countingPDDecider{allow: true}, nixlHealthConfig(1))
	d.WithName("counts-declined-requests")
	counter := LlmdNixlHealthDeclinedCount.WithLabelValues("counts-declined-requests")
	before := testutil.ToFloat64(counter)
	ep := makeDecodeEndpoint("pod1")
	req := completionsRequest(testLongPrompt)

	setFailedTransfers(ep, 0)
	require.True(t, d.disaggregate(ctx, req, ep))
	assert.InDelta(t, before, testutil.ToFloat64(counter), 0)

	clock.Step(time.Second)
	setFailedTransfers(ep, 1)
	require.False(t, d.disaggregate(ctx, req, ep))
	require.False(t, d.disaggregate(ctx, req, ep))
	assert.InDelta(t, before+2, testutil.ToFloat64(counter), 0)
}

// The scheduler evaluates requests concurrently; run under -race.
func TestNixlHealthPDDecider_ConcurrentRequests(t *testing.T) {
	ctx := t.Context()
	d, err := NewNixlHealthPDDecider(newAlwaysDisaggPDDecider(), nixlHealthConfig(1))
	require.NoError(t, err)
	endpoints := []scheduling.Endpoint{makeDecodeEndpoint("pod1"), makeDecodeEndpoint("pod2")}

	var wg sync.WaitGroup
	for worker := range 8 {
		wg.Go(func() {
			for i := range 100 {
				ep := endpoints[(worker+i)%len(endpoints)]
				setFailedTransfers(ep, float64(i/10))
				d.disaggregate(ctx, completionsRequest(testLongPrompt), ep)
			}
		})
	}
	wg.Wait()
}

// pausingEndpoint pauses the first Get after pause is set, once the value is
// read, until resume is closed. The decider must read through it outside its
// lock, or the other request in the test waits on that lock forever.
type pausingEndpoint struct {
	scheduling.Endpoint
	pause  atomic.Bool
	read   chan struct{}
	resume chan struct{}
}

func (e *pausingEndpoint) Get(key plugin.DataKey) (fwkdl.Cloneable, bool) {
	value, ok := e.Endpoint.Get(key)
	if e.pause.CompareAndSwap(true, false) {
		close(e.read)
		<-e.resume
	}
	return value, ok
}

// A request that read the counter before a scrape can reach the decider after
// another request recorded the scraped value. Only a counter that went down in
// a newer scrape is a restart. Each request gets its own endpoint over the
// shared attributes, as the director builds them.
func TestNixlHealthPDDecider_StaleCounterRead(t *testing.T) {
	tests := []struct {
		name string
		// scraped is the counter of the scrape that lands while the first
		// request holds the value 1000.
		scraped float64
		allow   bool
	}{
		{name: "newer_scrape_reports_one_failure", scraped: 1001, allow: true},
		{name: "newer_scrape_reports_a_restart", scraped: 6, allow: false},
		{name: "newer_scrape_reports_a_restart_below_the_threshold", scraped: 2, allow: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := t.Context()
			d, clock := newTestNixlHealthDecider(t, &countingPDDecider{allow: true}, nixlHealthConfig(5))
			meta := &fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Namespace: "default", Name: "pod1"}, Address: "10.0.0.1", Port: testPodPort}
			live := fwkdl.NewAttributes()
			endpoint := func() scheduling.Endpoint { return scheduling.NewEndpointFromSnapshot(meta, fwkdl.NewMetrics(), live) }
			scrape := func(value float64) {
				fwkdl.NewSlot[attrmetrics.ScalarMetricValue](attrmetrics.NixlFailedTransfersDataKey).Put(live, attrmetrics.ScalarMetricValue(value))
			}
			req := completionsRequest(testLongPrompt)
			scrape(1000)
			require.True(t, d.disaggregate(ctx, req, endpoint()), "baseline")

			clock.Step(time.Second)
			slow := &pausingEndpoint{Endpoint: endpoint(), read: make(chan struct{}), resume: make(chan struct{})}
			slow.pause.Store(true)
			stale := make(chan bool)
			go func() { stale <- d.disaggregate(ctx, req, slow) }()
			<-slow.read
			scrape(tt.scraped)
			assert.Equal(t, tt.allow, d.disaggregate(ctx, req, endpoint()), "the request that read %v", tt.scraped)
			close(slow.resume)
			assert.Equal(t, tt.allow, <-stale, "the request that read 1000")

			clock.Step(time.Second)
			assert.Equal(t, tt.allow, d.disaggregate(ctx, req, endpoint()), "the next request")
		})
	}
}

func TestNixlHealthPDDecider_DataDeclarations(t *testing.T) {
	prefixDecider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{
		NonCachedTokens:             4,
		PrefixMatchInfoProducerName: "precise-prefix-cache-producer",
	})
	require.NoError(t, err)

	tests := []struct {
		name          string
		inner         deciderPlugin
		wantProduces  map[plugin.DataKey]any
		wantPrefixKey plugin.DataKey
	}{
		{
			name:          "wraps_a_decider_with_declarations",
			inner:         prefixDecider,
			wantProduces:  prefixDecider.Produces(),
			wantPrefixKey: prefixDecider.prefixMatchInfoDataKey(),
		},
		{
			name:          "wraps_a_decider_without_declarations",
			inner:         newAlwaysDisaggPDDecider(),
			wantPrefixKey: attrprefix.PrefixCacheMatchInfoDataKey,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			d, err := NewNixlHealthPDDecider(tt.inner, nixlHealthConfig(1))
			require.NoError(t, err)

			assert.Equal(t, plugin.DataDependencies{
				Optional: map[plugin.DataKey]any{attrmetrics.NixlFailedTransfersDataKey: attrmetrics.ScalarMetricValue(0)},
			}, d.Consumes())
			assert.Equal(t, tt.wantProduces, d.Produces())
			assert.Equal(t, tt.wantPrefixKey, d.prefixMatchInfoDataKey())
		})
	}
}

// The handler declares the optional NIXL key, which confines what the decider
// reads, along with the prefix producer the wrapped decider reads.
func TestHandler_Consumes_NixlHealthDecider(t *testing.T) {
	prefixDecider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{
		NonCachedTokens:             4,
		PrefixMatchInfoProducerName: "precise-prefix-cache-producer",
	})
	require.NoError(t, err)
	d, err := NewNixlHealthPDDecider(prefixDecider, nixlHealthConfig(1))
	require.NoError(t, err)

	h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, defaultEncodeProfile, d, nil)
	consumed := h.Consumes()
	assert.Contains(t, consumed.Required, prefixDecider.prefixMatchInfoDataKey())
	assert.NotContains(t, consumed.Required, attrprefix.PrefixCacheMatchInfoDataKey)
	assert.Contains(t, consumed.Required, tokenproducer.TokenizedPromptDataKey)
	assert.Contains(t, consumed.Optional, attrmetrics.NixlFailedTransfersDataKey)
}

type tokenizedPromptTestProducer struct{}

func (p *tokenizedPromptTestProducer) TypedName() plugin.TypedName {
	return plugin.TypedName{Type: "token-producer", Name: "token-producer"}
}

func (p *tokenizedPromptTestProducer) Produces() map[plugin.DataKey]any {
	return map[plugin.DataKey]any{tokenproducer.TokenizedPromptDataKey: fwkrequest.TokenizedRequest{}}
}

func (p *tokenizedPromptTestProducer) Produce(_ context.Context, _ *scheduling.InferenceRequest, _ []scheduling.Endpoint) error {
	return nil
}

type prefixMatchTestProducer struct{}

func (p *prefixMatchTestProducer) TypedName() plugin.TypedName {
	return plugin.TypedName{Type: "approx-prefix-cache-producer", Name: "approx-prefix-cache-producer"}
}

func (p *prefixMatchTestProducer) Produces() map[plugin.DataKey]any {
	return map[plugin.DataKey]any{attrprefix.PrefixCacheMatchInfoDataKey: attrprefix.PrefixCacheMatchInfo{}}
}

func (p *prefixMatchTestProducer) Produce(_ context.Context, _ *scheduling.InferenceRequest, _ []scheduling.Endpoint) error {
	return nil
}

// The decider runs only inside the handler, so the startup data graph must
// accept it alongside the request-control producers of what it reads.
func TestNixlHealthPDDecider_DataGraphAcceptsConfiguration(t *testing.T) {
	prefixDecider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{NonCachedTokens: 4})
	require.NoError(t, err)
	d, err := NewNixlHealthPDDecider(prefixDecider, nixlHealthConfig(1))
	require.NoError(t, err)
	h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, defaultEncodeProfile, d, nil)

	_, err = datalayer.ValidateAndOrderDataDependencies([]plugin.Plugin{
		&tokenizedPromptTestProducer{}, &prefixMatchTestProducer{}, prefixDecider, d.WithName(testNixlHealthDeciderName), h,
	})
	require.NoError(t, err)
}

// A declining decode endpoint completes decode-only. The skip is a decline, so
// the request does not fail the way a required prefill with no endpoint does.
func TestHandler_PD_NixlFailingDecodeEndpointServesDecodeOnly(t *testing.T) {
	ctx := t.Context()
	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile:  &mockProfile{},
		DefaultPrefillProfile: &mockProfile{},
	}
	d, clock := newTestNixlHealthDecider(t, newAlwaysDisaggPDDecider(), nixlHealthConfig(1))
	h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, defaultEncodeProfile, d, nil)

	decodeResults := map[string]*scheduling.ProfileRunResult{defaultDecodeProfile: makeProfileRunResult("pod1")}
	decodeEndpoint := decodeResults[defaultDecodeProfile].TargetEndpoints[0]

	setFailedTransfers(decodeEndpoint, 0)
	got := h.Pick(ctx, completionsRequest(testLongPrompt), profiles, decodeResults)
	require.ElementsMatch(t, []string{DefaultPrefillProfile}, profileNames(got), "healthy endpoint runs prefill")

	clock.Step(time.Second)
	setFailedTransfers(decodeEndpoint, 1)
	req := completionsRequest(testLongPrompt)
	decodeResults = map[string]*scheduling.ProfileRunResult{defaultDecodeProfile: decodeResults[defaultDecodeProfile]}
	got = h.Pick(ctx, req, profiles, decodeResults)
	assert.ElementsMatch(t, []string{}, profileNames(got), "declining endpoint skips prefill")

	res, err := h.ProcessResults(ctx, req, decodeResults)
	require.NoError(t, err)
	assert.Contains(t, res.ProfileResults, defaultDecodeProfile)
	assert.NotContains(t, res.ProfileResults, DefaultPrefillProfile)
}

// The handler factory resolves the wrapper like any other PD decider.
func TestHandlerFactory_NixlHealthDecider(t *testing.T) {
	handle := handleWithDeciders(t.Context())
	d, err := NixlHealthPDDeciderPluginFactory(testNixlHealthDeciderName,
		plugin.StrictDecoder(json.RawMessage(`{"decider": "prefix-based-pd-decider"}`)), handle)
	require.NoError(t, err)
	handle.AddPlugin(testNixlHealthDeciderName, d)

	p, err := HandlerFactory("h", plugin.StrictDecoder(json.RawMessage(
		`{"deciders": {"prefill": "`+testNixlHealthDeciderName+`"}}`)), handle)
	require.NoError(t, err)
	h, ok := p.(*Handler)
	require.True(t, ok)
	assert.Same(t, d, h.pdDecider)
}

// BenchmarkNixlHealthPDDecider_UnchangedCounter measures a decision for
// endpoints whose counter did not change since the previous decision, which is
// every decision while NIXL transfers succeed.
func BenchmarkNixlHealthPDDecider_UnchangedCounter(b *testing.B) {
	d, err := NewNixlHealthPDDecider(newAlwaysDisaggPDDecider(), nixlHealthConfig(5))
	require.NoError(b, err)
	endpoints := make([]scheduling.Endpoint, 8)
	for i := range endpoints {
		endpoints[i] = makeDecodeEndpoint(fmt.Sprintf("pod%d", i))
		setFailedTransfers(endpoints[i], 3)
	}
	ctx := b.Context()
	req := completionsRequest(testLongPrompt)
	for _, ep := range endpoints {
		d.disaggregate(ctx, req, ep)
	}

	b.ReportAllocs()
	b.RunParallel(func(pb *testing.PB) {
		i := 0
		for pb.Next() {
			d.disaggregate(ctx, req, endpoints[i%len(endpoints)])
			i++
		}
	})
}

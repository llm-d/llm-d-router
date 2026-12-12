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

package kvcache //nolint:testpackage // tests pin the tracker's clock

import (
	"fmt"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel/trace"
)

// fixedNow pins the tracker's clock so ages are exact rather than racing the
// test's own runtime.
func fixedNow(f *EventFreshness, at time.Time) {
	f.now = func() time.Time { return at }
}

func sampledSpanContext(t *testing.T, traceByte, spanByte byte) trace.SpanContext {
	t.Helper()
	var traceID trace.TraceID
	var spanID trace.SpanID
	traceID[15] = traceByte
	spanID[7] = spanByte
	return trace.NewSpanContext(trace.SpanContextConfig{
		TraceID:    traceID,
		SpanID:     spanID,
		TraceFlags: trace.FlagsSampled,
	})
}

func TestEventFreshnessObserveReportsStalestPod(t *testing.T) {
	now := time.Now()
	f := NewEventFreshness(0)
	fixedNow(f, now)

	f.Record("pod-a", now.Add(-2*time.Second), trace.SpanContext{})
	f.Record("pod-b", now.Add(-9*time.Second), trace.SpanContext{})
	// Outside the candidate set, so it must not raise the reported age.
	f.Record("pod-c", now.Add(-time.Hour), trace.SpanContext{})

	obs := f.Observe([]string{"pod-a", "pod-b"})
	assert.Equal(t, 2, obs.Known)
	assert.Equal(t, 9*time.Second, obs.MaxAge)

	age, known := f.AgeFor("pod-a")
	assert.True(t, known)
	assert.Equal(t, 2*time.Second, age)

	_, known = f.AgeFor("pod-missing")
	assert.False(t, known, "a pod that applied nothing has no age")
}

// An empty candidate set means scoring did not restrict the pods, so the whole
// tracker is the set.
func TestEventFreshnessObserveEmptySetReadsEveryPod(t *testing.T) {
	now := time.Now()
	f := NewEventFreshness(0)
	fixedNow(f, now)

	f.Record("pod-a", now.Add(-time.Second), trace.SpanContext{})
	f.Record("pod-b", now.Add(-5*time.Second), trace.SpanContext{})

	obs := f.Observe(nil)
	assert.Equal(t, 2, obs.Known)
	assert.Equal(t, 5*time.Second, obs.MaxAge)
}

// A pod with no recorded event is absent from the count, which is what keeps
// scoring from reporting an age of zero for an index it never heard about.
func TestEventFreshnessObserveSkipsUnknownPods(t *testing.T) {
	f := NewEventFreshness(0)
	obs := f.Observe([]string{"pod-a"})
	assert.Zero(t, obs.Known)
	assert.Zero(t, obs.MaxAge)
	assert.Empty(t, obs.Links)
}

// Batches can reach the index out of order; the freshest one describes it.
func TestEventFreshnessKeepsNewestTimestamp(t *testing.T) {
	now := time.Now()
	f := NewEventFreshness(0)
	fixedNow(f, now)

	f.Record("pod-a", now.Add(-time.Second), trace.SpanContext{})
	f.Record("pod-a", now.Add(-time.Minute), trace.SpanContext{})

	age, known := f.AgeFor("pod-a")
	require.True(t, known)
	assert.Equal(t, time.Second, age, "an older batch must not age the entry")
}

func TestEventFreshnessForgetDropsPod(t *testing.T) {
	now := time.Now()
	f := NewEventFreshness(0)
	fixedNow(f, now)

	f.Record("pod-a", now.Add(-time.Second), trace.SpanContext{})
	f.Forget("pod-a")

	_, known := f.AgeFor("pod-a")
	assert.False(t, known)
	assert.Zero(t, f.Observe([]string{"pod-a"}).Known)
}

// Only a sampled span can be linked to, so an unsampled one is not kept and
// scoring reports the age without a link.
func TestEventFreshnessLinksOnlySampledSpans(t *testing.T) {
	now := time.Now()
	f := NewEventFreshness(0)
	fixedNow(f, now)

	unsampled := trace.NewSpanContext(trace.SpanContextConfig{
		TraceID: sampledSpanContext(t, 1, 1).TraceID(),
		SpanID:  sampledSpanContext(t, 1, 1).SpanID(),
	})
	f.Record("pod-a", now.Add(-time.Second), unsampled)
	f.Record("pod-b", now.Add(-time.Second), sampledSpanContext(t, 2, 2))

	obs := f.Observe([]string{"pod-a", "pod-b"})
	assert.Equal(t, 2, obs.Known, "both pods report an age")
	require.Len(t, obs.Links, 1, "only the sampled span is linkable")
	assert.Equal(t, sampledSpanContext(t, 2, 2).SpanID(), obs.Links[0].SpanContext.SpanID())
}

func TestEventFreshnessCapsLinks(t *testing.T) {
	now := time.Now()
	f := NewEventFreshness(0)
	fixedNow(f, now)

	pods := make([]string, 0, maxFreshnessLinks+10)
	for i := range maxFreshnessLinks + 10 {
		pod := fmt.Sprintf("pod-%d", i)
		pods = append(pods, pod)
		f.Record(pod, now.Add(-time.Second), sampledSpanContext(t, byte(i+1), byte(i+1)))
	}

	obs := f.Observe(pods)
	assert.Equal(t, maxFreshnessLinks+10, obs.Known, "every pod still reports an age")
	assert.Len(t, obs.Links, maxFreshnessLinks)
}

// The tracker is bounded, and the pod whose newest event is oldest is the one
// least likely to still be publishing.
func TestEventFreshnessEvictsOldestAtLimit(t *testing.T) {
	now := time.Now()
	f := NewEventFreshness(2)
	fixedNow(f, now)

	f.Record("pod-old", now.Add(-time.Hour), trace.SpanContext{})
	f.Record("pod-recent", now.Add(-time.Second), trace.SpanContext{})
	f.Record("pod-new", now, trace.SpanContext{})

	_, known := f.AgeFor("pod-old")
	assert.False(t, known, "the stalest entry is evicted at the limit")
	_, known = f.AgeFor("pod-recent")
	assert.True(t, known)
	_, known = f.AgeFor("pod-new")
	assert.True(t, known)

	// Updating a pod already held is not a new entry, so it evicts nothing.
	f.Record("pod-recent", now, trace.SpanContext{})
	_, known = f.AgeFor("pod-new")
	assert.True(t, known)
}

func TestEventFreshnessIgnoresIncompleteRecords(t *testing.T) {
	f := NewEventFreshness(0)
	f.Record("", time.Now(), trace.SpanContext{})
	f.Record("pod-a", time.Time{}, trace.SpanContext{})

	assert.Zero(t, f.Observe(nil).Known, "a pod or timestamp the engine did not set records nothing")
}

// The pipeline writes the tracker before anything wires it, so every method
// has to tolerate a nil receiver rather than make each call site test for it.
func TestEventFreshnessNilIsUsable(t *testing.T) {
	var f *EventFreshness

	assert.NotPanics(t, func() {
		f.Record("pod-a", time.Now(), trace.SpanContext{})
		f.Forget("pod-a")
	})
	obs := f.Observe([]string{"pod-a"})
	assert.Zero(t, obs.Known)
	assert.Empty(t, obs.Links)
	_, known := f.AgeFor("pod-a")
	assert.False(t, known)
}

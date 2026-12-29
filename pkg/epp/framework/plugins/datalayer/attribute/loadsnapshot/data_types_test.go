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

package loadsnapshot

import (
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

func TestLoadSnapshotCloneFreshnessAndPeek(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	orig := &LoadSnapshot{
		ObservedAt:                 now,
		StalenessTTL:               3 * time.Second,
		Sequence:                   42,
		Present:                    FieldRunningReqs | FieldWaitingUncachedTokens | FieldTotalPrefillUncachedTokens | FieldTotalPrefillBusyMicros,
		RunningReqs:                2,
		WaitingUncachedTokens:      4096,
		TotalPrefillUncachedTokens: 120000,
		TotalPrefillBusyMicros:     3000000,
	}

	assert.True(t, orig.Has(FieldRunningReqs))
	assert.True(t, orig.Has(FieldTotalPrefillUncachedTokens|FieldTotalPrefillBusyMicros))
	assert.False(t, orig.Has(FieldTotalDecodeSteps))

	assert.True(t, orig.FreshAt(now.Add(2*time.Second)))
	assert.False(t, orig.FreshAt(now.Add(4*time.Second)))
	assert.True(t, orig.FreshWithin(now.Add(5*time.Second), 6*time.Second))
	assert.False(t, orig.FreshWithin(now.Add(5*time.Second), 0))

	cloned, ok := orig.Clone().(*LoadSnapshot)
	require.True(t, ok)
	require.NotSame(t, orig, cloned)
	assert.True(t, orig.ObservedAt.Equal(cloned.ObservedAt))
	assert.Equal(t, orig.StalenessTTL, cloned.StalenessTTL)
	assert.Equal(t, orig.Sequence, cloned.Sequence)
	assert.Equal(t, orig.Present, cloned.Present)
	assert.Equal(t, orig.RunningReqs, cloned.RunningReqs)
	assert.Equal(t, orig.WaitingUncachedTokens, cloned.WaitingUncachedTokens)
	assert.Equal(t, orig.TotalPrefillUncachedTokens, cloned.TotalPrefillUncachedTokens)
	assert.Equal(t, orig.TotalPrefillBusyMicros, cloned.TotalPrefillBusyMicros)
	cloned.WaitingUncachedTokens = 9999
	assert.Equal(t, int64(4096), orig.WaitingUncachedTokens)

	// Peek through scheduling.Endpoint and ScoredEndpoint wrapper.
	attrs := fwkdl.NewAttributes()
	fwkdl.NewSlot[*LoadSnapshot](LoadSnapshotDataKey).Put(attrs, orig)
	ep := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, fwkdl.NewMetrics(), attrs)
	got, ok := Peek(ep, LoadSnapshotDataKey)
	require.True(t, ok)
	assert.Equal(t, int64(4096), got.WaitingUncachedTokens)

	scored := &fwksched.ScoredEndpoint{Endpoint: ep, Score: 1.0}
	gotScored, ok := Peek(scored, LoadSnapshotDataKey)
	require.True(t, ok)
	assert.Equal(t, uint64(42), gotScored.Sequence)

	var nilSnap *LoadSnapshot
	assert.Nil(t, nilSnap.Clone())
	assert.False(t, nilSnap.Has(FieldRunningReqs))
	assert.False(t, nilSnap.FreshAt(now))
	_, ok = Peek(nil, LoadSnapshotDataKey)
	assert.False(t, ok)
}

func BenchmarkLoadSnapshotDynamicAttributePeekParallel(b *testing.B) {
	var ptr atomic.Pointer[LoadSnapshot]
	ptr.Store(&LoadSnapshot{
		ObservedAt:            time.Now(),
		StalenessTTL:          3 * time.Second,
		Sequence:              42,
		Present:               FieldRunningReqs | FieldWaitingUncachedTokens,
		RunningReqs:           4,
		WaitingUncachedTokens: 4096,
	})
	attrs := fwkdl.NewAttributes()
	fwkdl.NewSlot[*fwkdl.DynamicAttribute](LoadSnapshotDataKey).Put(attrs, &fwkdl.DynamicAttribute{
		Get: func() fwkdl.Cloneable {
			snap := ptr.Load()
			if snap == nil {
				return nil
			}
			return snap
		},
	})
	ep := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, fwkdl.NewMetrics(), attrs)

	b.ReportAllocs()
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		var sink int64
		for pb.Next() {
			if snap, ok := Peek(ep, LoadSnapshotDataKey); ok {
				sink += snap.WaitingUncachedTokens
			}
		}
		_ = sink
	})
}

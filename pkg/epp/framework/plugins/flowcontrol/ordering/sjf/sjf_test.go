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

package sjf

import (
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
)

var testFlowKey = flowcontrol.FlowKey{ID: "test-flow", Priority: 0}

func TestSJFPolicy_Name(t *testing.T) {
	t.Parallel()
	policy := newSJFPolicy(defaultConfig())
	assert.Equal(t, SJFOrderingPolicyType, policy.Name())
	assert.Equal(t, "custom", newSJFPolicy(defaultConfig()).withName("custom").Name())
}

func TestSJF_Less(t *testing.T) {
	t.Parallel()
	// The delay far exceeds the arrival gaps below, so requests under referenceBytes are ordered by size.
	policy := newSJFPolicy(Config{MaxDelaySeconds: 3600, ReferenceBytes: 10_000})

	now := time.Now()

	small := mocks.NewMockQueueItemAccessor(100, "small", testFlowKey)
	small.EnqueueTimeV = now.Add(2 * time.Second) // arrived last, but smallest

	large := mocks.NewMockQueueItemAccessor(10_000, "large", testFlowKey)
	large.EnqueueTimeV = now

	sameSizeEarly := mocks.NewMockQueueItemAccessor(500, "sameSizeEarly", testFlowKey)
	sameSizeEarly.EnqueueTimeV = now

	sameSizeLate := mocks.NewMockQueueItemAccessor(500, "sameSizeLate", testFlowKey)
	sameSizeLate.EnqueueTimeV = now.Add(time.Second)

	noRequest := noRequestItem{&mocks.MockQueueItemAccessor{EnqueueTimeV: now.Add(time.Second)}}

	testCases := []struct {
		name     string
		a        flowcontrol.QueueItemAccessor
		b        flowcontrol.QueueItemAccessor
		expected bool // true if a should be dispatched before b
	}{
		{"smaller before larger despite later arrival", small, large, true},
		{"larger after smaller", large, small, false},

		{"same size: earlier arrival first", sameSizeEarly, sameSizeLate, true},
		{"same size: later arrival second", sameSizeLate, sameSizeEarly, false},
		{"identical item is not less than itself", sameSizeEarly, sameSizeEarly, false},

		{"item without request gets the full delay", large, noRequest, true},
		{"item without request after a full-delay item that arrived earlier", noRequest, large, false},

		{"a is nil -> b wins", nil, small, false},
		{"b is nil -> a wins", small, nil, true},
		{"both nil -> false", nil, nil, false},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, tc.expected, policy.Less(tc.a, tc.b))
		})
	}
}

func TestSJFOrderingPolicyFactory(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name    string
		params  string
		want    Config
		wantErr string
	}{
		{name: "valid", params: `{"maxDelaySeconds": 2, "referenceBytes": 65536}`,
			want: Config{MaxDelaySeconds: 2, ReferenceBytes: 65536}},
		{name: "no parameters uses defaults", want: Config{MaxDelaySeconds: 2, ReferenceBytes: 65536}},
		{name: "maxDelaySeconds alone defaults referenceBytes", params: `{"maxDelaySeconds": 5}`,
			want: Config{MaxDelaySeconds: 5, ReferenceBytes: 65536}},
		{name: "referenceBytes alone defaults maxDelaySeconds", params: `{"referenceBytes": 10}`,
			want: Config{MaxDelaySeconds: 2, ReferenceBytes: 10}},
		{name: "zero maxDelaySeconds is FCFS", params: `{"maxDelaySeconds": 0}`,
			want: Config{MaxDelaySeconds: 0, ReferenceBytes: 65536}},
		{name: "negative maxDelaySeconds", params: `{"maxDelaySeconds": -1, "referenceBytes": 10}`,
			wantErr: "maxDelaySeconds must be >= 0"},
		{name: "zero referenceBytes", params: `{"maxDelaySeconds": 2, "referenceBytes": 0}`,
			wantErr: "referenceBytes must be > 0"},
		{name: "negative referenceBytes", params: `{"maxDelaySeconds": 2, "referenceBytes": -1}`,
			wantErr: "invalid config"},
		{name: "maxDelaySeconds overflows time.Duration", params: `{"maxDelaySeconds": 1e10, "referenceBytes": 10}`,
			wantErr: "maxDelaySeconds is too large"},
		{name: "malformed", params: `{"maxDelaySeconds": "2s"}`, wantErr: "invalid config"},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var decoder *json.Decoder
			if tc.params != "" {
				decoder = json.NewDecoder(strings.NewReader(tc.params))
			}
			p, err := SJFOrderingPolicyFactory("sjf", decoder, nil)
			if tc.wantErr != "" {
				require.ErrorContains(t, err, tc.wantErr)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, tc.want, p.(*SJFPolicy).cfg)
		})
	}
}

func TestSJF_Less_MaxDelay(t *testing.T) {
	t.Parallel()
	// A request at referenceBytes or larger is delayed by the full 2s; smaller ones proportionally.
	policy := newSJFPolicy(Config{MaxDelaySeconds: 2, ReferenceBytes: 1000})

	now := time.Now()
	item := func(size uint64, enqueue time.Time) flowcontrol.QueueItemAccessor {
		i := mocks.NewMockQueueItemAccessor(size, "item", testFlowKey)
		i.EnqueueTimeV = enqueue
		return i
	}

	small := item(100, now)                                // key: now + 0.2s
	largeWaitedShort := item(1000, now.Add(-time.Second))  // key: now + 1s
	largeWaitedLong := item(1000, now.Add(-3*time.Second)) // key: now - 1s
	oversized := item(5000, now)                           // clamped to referenceBytes: key now + 2s
	atReference := item(1000, now)                         // key: now + 2s
	halfSizeLate := item(500, now.Add(time.Second))        // key: now + 2s

	testCases := []struct {
		name     string
		a        flowcontrol.QueueItemAccessor
		b        flowcontrol.QueueItemAccessor
		expected bool
	}{
		{"small before large that waited less than the size delay", small, largeWaitedShort, true},
		{"large that waited less than the size delay after small", largeWaitedShort, small, false},
		{"large that waited past the size delay before small", largeWaitedLong, small, true},
		{"small after large that waited past the size delay", small, largeWaitedLong, false},
		{"delay is capped at referenceBytes", oversized, atReference, false},
		{"delay is capped at referenceBytes (reverse)", atReference, oversized, false},
		{"equal delayed arrival breaks ties by earlier enqueue time", atReference, halfSizeLate, true},
		{"equal delayed arrival breaks ties by earlier enqueue time (reverse)", halfSizeLate, atReference, false},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, tc.expected, policy.Less(tc.a, tc.b))
		})
	}
}

func TestSJF_Less_ZeroMaxDelayIsFCFS(t *testing.T) {
	t.Parallel()
	policy := newSJFPolicy(Config{MaxDelaySeconds: 0, ReferenceBytes: 1000})

	now := time.Now()
	large := mocks.NewMockQueueItemAccessor(10_000, "large", testFlowKey)
	large.EnqueueTimeV = now
	small := mocks.NewMockQueueItemAccessor(100, "small", testFlowKey)
	small.EnqueueTimeV = now.Add(time.Millisecond)

	assert.True(t, policy.Less(large, small), "earlier large request should dispatch first")
	assert.False(t, policy.Less(small, large), "later small request should not pass an earlier large one")
}

// noRequestItem is a queue item whose OriginalRequest is nil, which the shared mock never returns.
type noRequestItem struct {
	*mocks.MockQueueItemAccessor
}

func (noRequestItem) OriginalRequest() flowcontrol.FlowControlRequest { return nil }

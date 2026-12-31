/*
Copyright 2026 The Kubernetes Authors.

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

package ordering

import (
	"encoding/json"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

func TestPriorityThenTimeOrdering_Less(t *testing.T) {
	t.Parallel()
	policy := &PriorityThenTimeOrdering{name: "test"}

	now := time.Now()

	itemLowestPriOld := &flowcontrol.EvictionItem{RequestID: "req-lowest-old", Priority: -10, DispatchTime: now.Add(-2 * time.Second)}
	itemLowPriOld := &flowcontrol.EvictionItem{RequestID: "req-low-old", Priority: -2, DispatchTime: now.Add(-time.Second)}
	itemLowPriNew := &flowcontrol.EvictionItem{RequestID: "req-low-new", Priority: -2, DispatchTime: now}
	itemLowPriNewPeer := &flowcontrol.EvictionItem{RequestID: "req-low-new-peer", Priority: -2, DispatchTime: now}
	itemMidPri := &flowcontrol.EvictionItem{RequestID: "req-mid", Priority: 0, DispatchTime: now}
	itemHighPri := &flowcontrol.EvictionItem{RequestID: "req-high", Priority: 5, DispatchTime: now}

	testCases := []struct {
		name     string
		a, b     *flowcontrol.EvictionItem
		expected bool
	}{
		{"lower priority evicted first", itemLowPriOld, itemMidPri, true},
		{"higher priority not evicted first", itemHighPri, itemMidPri, false},
		{"more_negative_sheddable_priority_beats_newer_dispatch", itemLowestPriOld, itemLowPriNew, true},
		{"less_negative_sheddable_priority_loses_to_more_negative", itemLowPriNew, itemLowestPriOld, false},
		{"same priority newer evicted first", itemLowPriNew, itemLowPriOld, true},
		{"same priority older not evicted first", itemLowPriOld, itemLowPriNew, false},
		{"equal_priority_and_dispatch_time_returns_false", itemLowPriNew, itemLowPriNewPeer, false},
		{"same item no preference", itemMidPri, itemMidPri, false},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, tc.expected, policy.Less(tc.a, tc.b))
		})
	}
}

func TestPriorityThenTimeOrderingFactory(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		inputName string
		dec       *json.Decoder
		wantName  string
	}{
		{name: "nil_decoder_custom_name", inputName: "my-ordering", dec: nil, wantName: "my-ordering"},
		{name: "nil_bytes_default_name", inputName: "", dec: plugin.StrictDecoder(nil), wantName: PriorityThenTimeOrderingType},
		{name: "empty_json_object", inputName: "my-ordering", dec: plugin.StrictDecoder([]byte(`{}`)), wantName: "my-ordering"},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			p, err := PriorityThenTimeOrderingFactory(tc.inputName, tc.dec, nil)
			require.NoError(t, err)

			o, ok := p.(*PriorityThenTimeOrdering)
			require.True(t, ok)
			assert.Equal(t, tc.wantName, o.TypedName().Name)
			assert.Equal(t, PriorityThenTimeOrderingType, o.TypedName().Type)
		})
	}
}

func TestPriorityThenTimeOrderingFactory_InvalidParameters(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		rawConfig string
		wantErr   string
	}{
		{name: "unknown_field", rawConfig: `{"tieBreaker": "oldest"}`, wantErr: `unknown field "tieBreaker"`},
		{name: "malformed_json", rawConfig: `{not-json`, wantErr: "invalid character"},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			p, err := PriorityThenTimeOrderingFactory("my-ordering", plugin.StrictDecoder([]byte(tc.rawConfig)), nil)
			require.ErrorContains(t, err, PriorityThenTimeOrderingType+" takes no parameters")
			require.ErrorContains(t, err, tc.wantErr)
			assert.Nil(t, p)
		})
	}
}

func BenchmarkPriorityThenTimeOrdering_Less(b *testing.B) {
	policy := &PriorityThenTimeOrdering{name: PriorityThenTimeOrderingType}
	now := time.Now()
	pairs := [2][2]flowcontrol.EvictionItem{
		{
			{Priority: -10, DispatchTime: now.Add(-time.Second)},
			{Priority: -5, DispatchTime: now},
		},
		{
			{Priority: -10, DispatchTime: now},
			{Priority: -10, DispatchTime: now.Add(-time.Second)},
		},
	}
	var lessCount, i int
	for b.Loop() {
		pair := &pairs[i&1]
		if policy.Less(&pair[0], &pair[1]) {
			lessCount++
		}
		i++
	}
	if lessCount < 0 {
		b.Fatal("unreachable")
	}
}

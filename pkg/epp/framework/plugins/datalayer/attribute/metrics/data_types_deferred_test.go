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

package metrics

import (
	"testing"

	"github.com/stretchr/testify/assert"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

func TestEffectiveWaitingQueueSize(t *testing.T) {
	withDeferred := func(deferred float64) fwkdl.AttributeMap {
		attrs := fwkdl.NewAttributes()
		fwkdl.NewSlot[ScalarMetricValue](plugin.NewDataKey("DeferredQueueSize", "core-metrics-extractor")).Put(attrs, ScalarMetricValue(deferred))
		return attrs
	}
	tests := []struct {
		name    string
		waiting int
		attrs   fwkdl.AttributeMap
		want    float64
	}{
		{name: "no_attribute", waiting: 3, attrs: fwkdl.NewAttributes(), want: 3},
		{name: "none_deferred", waiting: 3, attrs: withDeferred(0), want: 3},
		{name: "part_deferred", waiting: 3, attrs: withDeferred(1), want: 2},
		{name: "all_deferred", waiting: 2, attrs: withDeferred(2), want: 0},
		{name: "deferred_above_waiting", waiting: 2, attrs: withDeferred(3), want: 2},
		{name: "negative_deferred", waiting: 2, attrs: withDeferred(-1), want: 2},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.InDelta(t, tt.want, EffectiveWaitingQueueSize(tt.waiting, tt.attrs), 0)
		})
	}
}

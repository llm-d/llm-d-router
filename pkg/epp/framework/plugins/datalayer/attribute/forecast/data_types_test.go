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

package forecast

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func testForecast() *TTFTForecast {
	return &TTFTForecast{
		Curves: []Curve{
			{CachedTokens: 0, NewTokens: []int{16, 8192, 8193}, Seconds: []float64{1.0, 1.4, 1.8}, IdleSeconds: []float64{0.4, 0.4, 0.8}},
			{CachedTokens: 100000, NewTokens: []int{16, 8192, 8193}, Seconds: []float64{2.0, 2.4, 2.8}, IdleSeconds: []float64{0.6, 0.6, 1.0}},
		},
	}
}

func TestAt(t *testing.T) {
	f := testForecast()
	tests := []struct {
		name                  string
		newTokens, cached     int
		wantSeconds, wantIdle float64
	}{
		{"on a knot", 8192, 0, 1.4, 0.4},
		{"between knots", 4104, 0, 1.2, 0.4},
		{"one token past a step boundary", 8193, 0, 1.8, 0.8},
		{"below the first knot", 1, 0, 1.0, 0.4},
		{"above the last knot", 50000, 0, 1.8, 0.8},
		{"between cached lengths", 16, 25000, 1.25, 0.45},
		{"above the last cached length", 16, 400000, 2.0, 0.6},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			seconds, idle, ok := f.At(tt.newTokens, tt.cached)
			require.True(t, ok)
			assert.InDelta(t, tt.wantSeconds, seconds, 1e-9)
			assert.InDelta(t, tt.wantIdle, idle, 1e-9)
		})
	}
}

func TestAtWithoutCurves(t *testing.T) {
	_, _, ok := (&TTFTForecast{}).At(100, 0)
	assert.False(t, ok)
	_, _, ok = (*TTFTForecast)(nil).At(100, 0)
	assert.False(t, ok)
}

func TestCloneIsIndependent(t *testing.T) {
	f := testForecast()
	clone := f.Clone().(*TTFTForecast)
	clone.Curves[0].Seconds[0] = 9
	assert.Equal(t, 1.0, f.Curves[0].Seconds[0])
}

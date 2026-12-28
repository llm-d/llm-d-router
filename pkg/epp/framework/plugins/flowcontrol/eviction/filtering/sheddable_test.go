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

package filtering

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

func TestSheddableFilter_Accept(t *testing.T) {
	t.Parallel()
	f := &SheddableFilter{name: "test"}

	tests := []struct {
		name     string
		priority int
		want     bool
	}{
		{name: "negative priority is sheddable", priority: -1, want: true},
		{name: "very negative priority is sheddable", priority: -100, want: true},
		{name: "zero priority is not sheddable", priority: 0, want: false},
		{name: "positive priority is not sheddable", priority: 1, want: false},
		{name: "high priority is not sheddable", priority: 100, want: false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			item := &flowcontrol.EvictionItem{Priority: tt.priority}
			assert.Equal(t, tt.want, f.Accept(item))
		})
	}
}

func TestSheddableFilterFactory(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		inputName string
		dec       *json.Decoder
		wantName  string
	}{
		{name: "nil_decoder_custom_name", inputName: "my-filter", dec: nil, wantName: "my-filter"},
		{name: "nil_bytes_default_name", inputName: "", dec: plugin.StrictDecoder(nil), wantName: SheddableFilterType},
		{name: "empty_json_object", inputName: "my-filter", dec: plugin.StrictDecoder([]byte(`{}`)), wantName: "my-filter"},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			p, err := SheddableFilterFactory(tc.inputName, tc.dec, nil)
			require.NoError(t, err)

			f, ok := p.(*SheddableFilter)
			require.True(t, ok)
			assert.Equal(t, tc.wantName, f.TypedName().Name)
			assert.Equal(t, SheddableFilterType, f.TypedName().Type)
		})
	}
}

func TestSheddableFilterFactory_InvalidParameters(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		rawConfig string
		wantErr   string
	}{
		{name: "unknown_field", rawConfig: `{"threshold": 0}`, wantErr: `unknown field "threshold"`},
		{name: "malformed_json", rawConfig: `{not-json`, wantErr: "invalid character"},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			p, err := SheddableFilterFactory("my-filter", plugin.StrictDecoder([]byte(tc.rawConfig)), nil)
			require.ErrorContains(t, err, SheddableFilterType+" takes no parameters")
			require.ErrorContains(t, err, tc.wantErr)
			assert.Nil(t, p)
		})
	}
}

func BenchmarkSheddableFilter_Accept(b *testing.B) {
	f := &SheddableFilter{name: SheddableFilterType}
	items := [2]flowcontrol.EvictionItem{
		{Priority: -1},
		{Priority: 0},
	}
	var accepted, i int
	for b.Loop() {
		if f.Accept(&items[i&1]) {
			accepted++
		}
		i++
	}
	if accepted < 0 {
		b.Fatal("unreachable")
	}
}

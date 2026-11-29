/*
Copyright 2025 The Kubernetes Authors.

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

package semconv

import (
	"testing"

	"go.opentelemetry.io/otel/attribute"
)

func TestLLMDSemanticConventions(t *testing.T) {
	tests := []struct {
		name     string
		got      attribute.KeyValue
		wantKey  string
		wantType attribute.Type
	}{
		{
			name:     "LLMDEPPAPISurface",
			got:      LLMDEPPAPISurface("messages"),
			wantKey:  "llm_d.epp.api_surface",
			wantType: attribute.STRING,
		},
		{
			name:     "LLMDECProxyEncoderCount",
			got:      LLMDECProxyEncoderCount(3),
			wantKey:  "llm_d.ec_proxy.encoder_count",
			wantType: attribute.INT64,
		},
		{
			name:     "LLMDECProxyEncodeDisaggregationUsed",
			got:      LLMDECProxyEncodeDisaggregationUsed(true),
			wantKey:  "llm_d.ec_proxy.encode_disaggregation_used",
			wantType: attribute.BOOL,
		},
		{
			name:     "LLMDPDProxyDecodeDurationMs",
			got:      LLMDPDProxyDecodeDurationMs(80.0),
			wantKey:  "llm_d.pd_proxy.decode.duration_ms",
			wantType: attribute.FLOAT64,
		},
		{
			name:     "LLMDEPPPickerTopEndpoints",
			got:      LLMDEPPPickerTopEndpoints([]string{"pod-1", "pod-2"}),
			wantKey:  "llm_d.epp.picker.top_endpoints",
			wantType: attribute.STRINGSLICE,
		},
		{
			name:     "LLMDEPPPickerTopScores",
			got:      LLMDEPPPickerTopScores([]float64{1.0, 0.5}),
			wantKey:  "llm_d.epp.picker.top_scores",
			wantType: attribute.FLOAT64SLICE,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if string(tt.got.Key) != tt.wantKey {
				t.Errorf("got key %q, want %q", tt.got.Key, tt.wantKey)
			}
			if tt.got.Value.Type() != tt.wantType {
				t.Errorf("got type %v, want %v", tt.got.Value.Type(), tt.wantType)
			}
		})
	}
}

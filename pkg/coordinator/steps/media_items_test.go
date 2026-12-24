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

package steps

import (
	"net/http/httptest"
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// TestMediaItemsObservedOncePerGenerateRequest runs replace-media-urls and
// render on one token-in request with one image.
func TestMediaItemsObservedOncePerGenerateRequest(t *testing.T) {
	coordmetrics.Reset()
	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))

	replaceStep, err := NewReplaceMediaURLsStep(nil, map[string]any{})
	require.NoError(t, err)
	renderStep, err := NewRenderStep(nil, map[string]any{})
	require.NoError(t, err)
	reqCtx := &pipeline.RequestContext{
		OriginalPath:   reqcommon.PathVLLMGenerate,
		ResponseWriter: httptest.NewRecorder(),
		Body: map[string]any{
			"token_ids": []any{1.0, 2.0, 3.0},
			"features": map[string]any{
				"mm_hashes":       map[string]any{"image": []any{"hash"}},
				"mm_placeholders": map[string]any{"image": []any{map[string]any{"offset": 0.0, "length": 2.0}}},
				"kwargs_data":     map[string]any{"image": []any{"AAAA"}},
			},
		},
	}
	require.NoError(t, replaceStep.Execute(t.Context(), reqCtx))
	require.NoError(t, renderStep.Execute(t.Context(), reqCtx))

	families, err := reg.Gather()
	require.NoError(t, err)
	got := map[string][2]float64{}
	for _, family := range families {
		if family.GetName() != "llm_d_coordinator_media_items" {
			continue
		}
		for _, m := range family.GetMetric() {
			h := m.GetHistogram()
			got[m.GetLabel()[0].GetValue()] = [2]float64{float64(h.GetSampleCount()), h.GetSampleSum()}
		}
	}
	require.Equal(t, map[string][2]float64{"image": {1, 1}, "other": {1, 0}}, got, "count and sum by media_type")
}

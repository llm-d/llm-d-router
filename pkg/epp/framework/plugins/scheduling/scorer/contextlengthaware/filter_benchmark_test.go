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

package contextlengthaware

import (
	"encoding/json"
	"strconv"
	"testing"

	"github.com/go-logr/logr"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

func BenchmarkContextLengthAwareFilter(b *testing.B) {
	for _, config := range []struct {
		name   string
		params string
	}{
		{"default", `{"enableFiltering":true}`},
		{"escape", `{"enableFiltering":true,"escapeProbability":1}`},
	} {
		plugin, err := Factory("bench", fwkplugin.StrictDecoder(json.RawMessage(config.params)), nil)
		if err != nil {
			b.Fatal(err)
		}
		filter := plugin.(scheduling.Filter)
		for _, input := range []struct {
			name       string
			rangeLabel string
		}{
			{"matching", "0-128"},
			{"longer", "129-256"},
			{"unlabeled", ""},
		} {
			b.Run(config.name+"/"+input.name, func(b *testing.B) {
				candidates := make([]scheduling.Endpoint, 128)
				for i := range candidates {
					var labels map[string]string
					if input.rangeLabel != "" {
						labels = map[string]string{DefaultContextLengthLabel: input.rangeLabel}
					}
					candidates[i] = createEndpoint(types.NamespacedName{Name: strconv.Itoa(i)}, "", labels)
				}
				request := createHundredTokenRequest()
				ctx := log.IntoContext(b.Context(), logr.Discard())
				b.ReportAllocs()
				for b.Loop() {
					filter.Filter(ctx, request, candidates)
				}
			})
		}
	}
}

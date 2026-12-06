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
	"context"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"
	"sigs.k8s.io/yaml"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

// The Collector configuration reads EPP metric and label names as strings, so
// renaming one breaks the GenAI mapping without a compile error.
var genAICollectorConfigPath = filepath.Join("..", "..", "..", "config", "observability", "otel-collector", "genai-metrics.yaml")

var (
	// extract_sum_metric names its output <source>.genai_usage before the rename.
	ottlSourceMetric = regexp.MustCompile(`metric\.name == "(llm_d_epp_[a-z_]+)(?:\.genai_usage)?"`)
	ottlGenAIMetric  = regexp.MustCompile(`metric\.name == "(gen_ai\.[a-z_.]+)"`)
	ottlCopy         = regexp.MustCompile(`copy_metric\(name="(gen_ai\.[a-z_.]+)".*where metric\.name == "(llm_d_epp_[a-z_]+)"`)
	// Source labels have no dot; the GenAI attributes the mapping writes do.
	ottlSourceLabel = regexp.MustCompile(`datapoint\.attributes\["([a-z_]+)"\]`)
	ottlAPISurface  = regexp.MustCompile(`datapoint\.attributes\["api_surface"\] == "([a-z_]+)"`)
	ottlDeleted     = regexp.MustCompile(`delete_key\(datapoint\.attributes, "([a-z_]+)"\)`)
)

func TestGenAICollectorConfigMatchesEPPMetrics(t *testing.T) {
	raw, err := os.ReadFile(genAICollectorConfigPath)
	require.NoError(t, err)
	var config struct {
		Receivers  map[string]any `json:"receivers"`
		Processors map[string]any `json:"processors"`
	}
	require.NoError(t, yaml.Unmarshal(raw, &config))
	var ottl []string
	collectStrings(config.Processors, &ottl)
	require.NotEmpty(t, ottl)

	// Labels the scrape relabeling adds. OTTL statements may read them, and each
	// must be deleted before export so the llm_d_epp_* series match the EPP.
	added := map[string]bool{}
	collectTargetLabels(config.Receivers, added)
	require.NotEmpty(t, added)
	deleted := map[string]bool{}
	for _, s := range ottl {
		for _, m := range ottlDeleted.FindAllStringSubmatch(s, -1) {
			deleted[m[1]] = true
		}
	}
	require.Equal(t, added, deleted, "every scrape-added label must be deleted before export")

	copies := map[string]string{}
	sources := map[string]bool{}
	for _, s := range ottl {
		if m := ottlCopy.FindStringSubmatch(s); m != nil {
			copies[m[1]] = m[2]
		}
		for _, m := range ottlSourceMetric.FindAllStringSubmatch(s, -1) {
			sources[m[1]] = true
		}
	}

	require.NotEmpty(t, sources)
	require.NotEmpty(t, copies)

	exported := exportedLabels(t)
	for source := range sources {
		_, ok := exported[source]
		require.True(t, ok, "the Collector configuration reads %s, which the EPP does not export", source)
	}

	// A statement that names metrics reads labels only from those metrics;
	// one that names none applies to every copy.
	for _, s := range ottl {
		scope := map[string]bool{}
		for _, m := range ottlSourceMetric.FindAllStringSubmatch(s, -1) {
			scope[m[1]] = true
		}
		for _, m := range ottlGenAIMetric.FindAllStringSubmatch(s, -1) {
			if source, ok := copies[m[1]]; ok {
				scope[source] = true
			}
		}
		if len(scope) == 0 {
			scope = sources
		}
		for _, m := range ottlSourceLabel.FindAllStringSubmatch(s, -1) {
			for source := range scope {
				if exported[source][m[1]] {
					continue
				}
				require.True(t, added[m[1]], "%q reads label %q, which neither %s nor a scrape relabel provides", s, m[1], source)
			}
		}
	}

	all := map[string]bool{}
	for api := reqcommon.APIType(0); api.Surface() != reqcommon.APISurfaceUnknown; api++ {
		all[api.Surface().String()] = true
	}
	// The GenAI conventions define no operation name for text-to-speech.
	excluded := map[string]bool{reqcommon.APITypeAudioSpeech.Surface().String(): true}
	required := map[string]bool{}
	for surface := range all {
		if !excluded[surface] {
			required[surface] = true
		}
	}
	mapped := map[string]bool{}
	for _, s := range ottl {
		for _, m := range ottlAPISurface.FindAllStringSubmatch(s, -1) {
			require.True(t, all[m[1]], "the Collector configuration maps api_surface %q, which the EPP never reports", m[1])
			mapped[m[1]] = true
		}
	}
	require.Equal(t, required, mapped, "every api_surface the GenAI conventions cover must map to a gen_ai.operation.name")
}

// collectTargetLabels records the labels relabel_configs write, skipping
// built-in target labels, which Prometheus consumes rather than exports.
func collectTargetLabels(node any, out map[string]bool) {
	switch v := node.(type) {
	case []any:
		for _, item := range v {
			collectTargetLabels(item, out)
		}
	case map[string]any:
		for key, item := range v {
			if key == "target_label" {
				if name, ok := item.(string); ok && !strings.HasPrefix(name, "__") {
					out[name] = true
				}
				continue
			}
			collectTargetLabels(item, out)
		}
	}
}

func collectStrings(node any, out *[]string) {
	switch v := node.(type) {
	case string:
		*out = append(*out, v)
	case []any:
		for _, item := range v {
			collectStrings(item, out)
		}
	case map[string]any:
		for _, item := range v {
			collectStrings(item, out)
		}
	}
}

// exportedLabels records one observation in each request metric the mapping
// can read and returns the label names of every gathered family.
func exportedLabels(t *testing.T) map[string]map[string]bool {
	t.Helper()
	Reset()
	t.Cleanup(Reset)
	ctx := context.Background()
	surface := reqcommon.APITypeChatCompletions.Surface()
	received := time.Now()
	RecordRequestLatencies(ctx, "m", "m", surface, "f", "0", received, received.Add(time.Second))
	RecordRequestTTFT(ctx, "m", "m", surface, "f", "0", true, received, received.Add(time.Millisecond))
	RecordInterTokenLatency(ctx, "m", "m", surface, "f", "0", 0.01)
	RecordInputTokens("m", "m", surface, "f", "0", 1)
	RecordOutputTokens("m", "m", surface, "f", "0", 1)
	RecordPromptCachedTokens("m", "m", surface, "f", "0", 1)

	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	labels := map[string]map[string]bool{}
	for _, family := range families {
		if len(family.GetMetric()) == 0 {
			continue
		}
		names := map[string]bool{}
		for _, pair := range family.GetMetric()[0].GetLabel() {
			names[pair.GetName()] = true
		}
		labels[family.GetName()] = names
	}
	return labels
}

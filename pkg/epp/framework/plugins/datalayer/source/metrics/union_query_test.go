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
	"slices"
	"strings"
	"testing"

	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// Without engine readers, or when readers key engines by different labels, every endpoint gets
// the union query of the declared families; the required families come per endpoint from the
// readers (none without readers).
func TestBuildEngineQueriesUnionModeQueryAndRequiredFamilies(t *testing.T) {
	reader := func(labelKey string, family string) engineReader {
		return engineReader{
			labelKey:         labelKey,
			all:              []string{family},
			defaults:         []string{family},
			byEngine:         map[string][]string{"vllm": {family}},
			requiredDefaults: []string{family},
			requiredByEngine: map[string][]string{"vllm": {family}},
		}
	}
	declared := []string{"a_metric", "b_metric"}
	unionEnc := buildNameQueryValues(declared).Encode()

	tests := []struct {
		name         string
		readers      []engineReader
		wantRequired []string
	}{
		{name: "no_engine_readers", readers: nil},
		{name: "readers_with_different_label_keys", readers: []engineReader{reader("a", "a_metric"), reader("b", "b_metric")}, wantRequired: []string{"a_metric", "b_metric"}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			q := buildEngineQueries(declared, nil, tc.readers, 0)
			require.NotNil(t, q)
			for _, labels := range []map[string]string{nil, {"a": "vllm"}, {"b": "vllm"}, {"a": "vllm", "b": "vllm"}} {
				got := q.lookup(&fwkdl.EndpointMetadata{Labels: labels})
				assert.Equal(t, unionEnc, got.encoded, "labels %v", labels)
				assert.Nil(t, got.required, "labels %v", labels)
				meta := &fwkdl.EndpointMetadata{Labels: labels}
				served := PrometheusMetricMap{}
				for _, name := range tc.wantRequired {
					served[name] = nil
				}
				found, total := q.requiredFound(meta, served)
				assert.Equal(t, len(tc.wantRequired), total, "labels %v", labels)
				assert.Equal(t, total, found, "labels %v", labels)
			}
		})
	}
}

// The over-budget line is logged only for a query that is used: a union over the budget is
// built only without engine readers or when their label keys differ.
func TestBuildEngineQueriesLogsBudgetFallbackOnlyForUsedQueries(t *testing.T) {
	vllm := namesWithEncodedLen(t, "vllm", 5000)
	sglang := namesWithEncodedLen(t, "sglang", 5000)
	declared := slices.Concat(vllm, sglang)
	reader := func(labelKey string) engineReader {
		return engineReader{
			labelKey: labelKey, all: declared, defaults: vllm,
			byEngine:         map[string][]string{"sglang": sglang},
			requiredDefaults: vllm[:1],
			requiredByEngine: map[string][]string{"sglang": sglang[:1]},
		}
	}
	tests := []struct {
		name     string
		readers  []engineReader
		wantLogs int
	}{
		{name: "readers_sharing_a_label_key", readers: []engineReader{reader("engine")}},
		{name: "no_engine_readers", wantLogs: 1},
		{name: "readers_with_different_label_keys", readers: []engineReader{reader("a"), reader("b")}, wantLogs: 1},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var logs int
			saved := log.Log
			t.Cleanup(func() { log.Log = saved })
			log.Log = funcr.New(func(_, args string) {
				if strings.Contains(args, "exceeds the size budget") {
					logs++
				}
			}, funcr.Options{Verbosity: logutil.TRACE})

			buildEngineQueries(declared, nil, tc.readers, len("/metrics?"))
			assert.Equal(t, tc.wantLogs, logs)
		})
	}
}

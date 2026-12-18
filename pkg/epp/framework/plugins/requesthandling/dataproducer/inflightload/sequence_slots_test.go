/*
Copyright 2026 The Kubernetes Authors.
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

package inflightload

import (
	"testing"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/stretchr/testify/require"
)

func slotTestResult(role string) *fwksched.SchedulingResult {
	model := datalayer.NewEndpoint(&datalayer.EndpointMetadata{
		ID:     datalayer.ID{Namespace: "test", Name: "slot-requests"},
		Labels: map[string]string{bylabel.RoleLabel: role},
	}, nil)
	target := fwksched.NewEndpointFromSnapshot(model.GetMetadata(), model.GetMetrics(), model.GetAttributes())
	return &fwksched.SchedulingResult{
		PrimaryProfileName: "primary",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"primary": {TargetEndpoints: []fwksched.Endpoint{target}},
		},
	}
}

func TestRequestedSequenceSlots(t *testing.T) {
	t.Parallel()
	colocated := slotTestResult("")
	prefill := slotTestResult(bylabel.RolePrefill)
	cases := []struct {
		name   string
		path   string
		body   string
		result *fwksched.SchedulingResult
		want   int64
	}{
		{name: "single_prompt_default", path: reqcommon.PathCompletions, body: `{"prompt":"one"}`, result: colocated, want: 1},
		{name: "batched_text", path: reqcommon.PathCompletions, body: `{"prompt":["a","b","c"],"n":4}`, result: colocated, want: 12},
		{name: "best_of_exceeds_choices", path: reqcommon.PathCompletions, body: `{"prompt":"one","n":2,"best_of":4}`, result: colocated},
		{name: "best_of_default_choices", path: reqcommon.PathCompletions, body: `{"prompt":"one","best_of":4}`, result: colocated},
		{name: "null_best_of", path: reqcommon.PathCompletions, body: `{"prompt":"one","n":2,"best_of":null}`, result: colocated, want: 2},
		{name: "single_token_array", path: reqcommon.PathCompletions, body: `{"prompt":[1,2,3],"n":2}`, result: colocated, want: 2},
		{name: "batched_token_arrays", path: reqcommon.PathCompletions, body: `{"prompt":[[1,2,3],[4]],"n":3}`, result: colocated, want: 6},
		{name: "chat_choices", path: reqcommon.PathChatCompletions, body: `{"messages":[{"role":"user","content":"hello"}],"n":4}`, result: colocated, want: 4},
		{name: "fractional_choices", path: reqcommon.PathCompletions, body: `{"prompt":"one","n":1.4}`, result: colocated},
		{name: "oversized_fanout", path: reqcommon.PathCompletions, body: `{"prompt":["one","two"],"n":2147483647}`, result: colocated},
		{name: "prefill_only", path: reqcommon.PathCompletions, body: `{"prompt":"one"}`, result: prefill},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			parsed, err := openai.NewOpenAIParser().ParseRequest(t.Context(), []byte(tc.body), map[string]string{":path": tc.path})
			require.NoError(t, err)
			require.Equal(t, tc.want, requestedSequenceSlots(parsed.Body, tc.result))
		})
	}
}

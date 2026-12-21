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

package epp

import (
	"encoding/json"
	"fmt"
	"testing"

	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	requtil "github.com/llm-d/llm-d-router/pkg/epp/util/request"
	fwkepp "github.com/llm-d/llm-d-router/test/framework/epp"
	eppharness "github.com/llm-d/llm-d-router/test/framework/epp/harness"
)

// vllmPriorityConfig is the shared test configuration with
// requestHandler.propagatePriority set to propagate.
func vllmPriorityConfig(propagate bool) string {
	return fmt.Sprintf(`
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - type: queue-scorer
  - type: openai-parser
  - type: mock-metrics-source
  - type: core-metrics-extractor
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: queue-scorer
requestHandler:
  propagatePriority: %t
  parsers:
  - pluginRef: openai-parser
dataLayer:
  injectDefaults: false
  sources:
  - pluginRef: mock-metrics-source
`, propagate)
}

// TestVllmPriorityHeader_FollowsPropagatePriority sends a client
// X-Vllm-Priority, which vLLM reads ahead of the body priority. With
// propagatePriority on, EPP owns the body priority, so it removes the header;
// with it off, the client body priority reaches vLLM unchanged, so the header
// is forwarded too.
func TestVllmPriorityHeader_FollowsPropagatePriority(t *testing.T) {
	body, err := json.Marshal(map[string]any{
		"max_tokens": 100, "model": modelMyModelTarget, "prompt": "priority", "temperature": 0, "priority": 5,
	})
	require.NoError(t, err)

	// The Decisions API body has no priority field, so EPP leaves it unchanged.
	decisions := `{"model":"` + modelMyModelTarget + `","input":"Charged twice",` +
		`"questions":[{"type":"predicate","name":"urgent","instructions":"Is it urgent?"}]}`

	for _, tt := range []struct {
		name        string
		propagate   bool
		path        string
		body        string
		wantRemoved bool
	}{
		{name: "propagatePriority on removes the client header", propagate: true, body: string(body), wantRemoved: true},
		{name: "propagatePriority off forwards the client header", propagate: false, body: string(body), wantRemoved: false},
		{name: "propagatePriority on removes it when the body is left unchanged", propagate: true, path: "/v1/decisions", body: decisions, wantRemoved: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			h := eppharness.NewTestHarness(t.Context(), t, eppharness.WithStandardMode(), eppharness.WithConfigText(vllmPriorityConfig(tt.propagate))).WithBaseResources()
			h.WithPods([]eppharness.PodState{eppharness.P(0, 0, 0.1)}).WaitForSync(1, modelMyModel).WaitForReadyPodsMetric(1)

			headers := map[string]string{
				reqcommon.RequestIDHeaderKey: "vllm-priority",
				metadata.ObjectiveKey:        modelMyModel,
				metadata.ModelNameRewriteKey: modelMyModelTarget,
				"X-Vllm-Priority":            "-2147483648",
			}
			if tt.path != "" {
				headers[":path"] = tt.path
			}
			requests := fwkepp.ReqRaw(headers, tt.body)
			client, err := extProcPb.NewExternalProcessorClient(h.GRPCConn()).Process(t.Context())
			require.NoError(t, err)
			responses, err := fwkepp.StreamedRequest(t, client, requests, 2)
			require.NoError(t, err)
			require.Len(t, responses, 2, "the request must be routed")

			mutation := responses[0].GetRequestHeaders().GetResponse().GetHeaderMutation()
			require.Empty(t, headerValue(mutation.GetSetHeaders(), requtil.VllmPriorityHeader), "EPP must not set the header")
			if tt.wantRemoved {
				require.Contains(t, mutation.GetRemoveHeaders(), requtil.VllmPriorityHeader)
			} else {
				require.NotContains(t, mutation.GetRemoveHeaders(), requtil.VllmPriorityHeader)
			}
		})
	}
}

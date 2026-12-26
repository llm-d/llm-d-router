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

package disaggregatedsetrollout

import (
	"testing"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// The old revision lost every decode Pod mid-rollout, so admission must not count its two idle prefill Pods.
func TestServedEndpointsLeavesOutUncoveredRevision(t *testing.T) {
	screener := newTestScreener(validConfig())
	seedCounts(t, screener, map[string]map[string]int{"old": {"prefill": 2}, "new": {"prefill": 1, "decode": 1}})
	ep := func(name, revision string) fwkdl.Endpoint {
		return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Name: name, Labels: revLabels(revision)}, nil)
	}
	endpoints := []fwkdl.Endpoint{ep("old-p0", "old"), ep("old-p1", "old"), ep("new-p0", "new"), ep("unlabeled", ""), nil}

	got := screener.ServedEndpoints(endpoints)
	if len(got) != 1 || got[0].GetMetadata().Name != "new-p0" {
		t.Fatalf("want only new-p0, got %v", got)
	}

	cfg := validConfig()
	cfg.RevisionGating = &RevisionGating{Mode: GatingModeDisabled}
	if got := newTestScreener(cfg).ServedEndpoints(endpoints); len(got) != len(endpoints) {
		t.Fatalf("without gating every endpoint is served, got %d of %d", len(got), len(endpoints))
	}
}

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

package engine

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"

	apixv1 "github.com/llm-d/llm-d-router/apix/v1"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

type objectiveStore map[string]int32

func (s objectiveStore) ObjectiveSet(o *apixv1.InferenceObjective) { s[o.Name] = *o.Spec.Priority }

func writeObjectivesFile(t *testing.T, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "objectives.yaml")
	require.NoError(t, os.WriteFile(path, []byte(content), 0o644))
	return path
}

func TestLoadObjectivesFile(t *testing.T) {
	path := writeObjectivesFile(t, `objectives:
  - name: interactive
    priority: 10
  - name: batch
    priority: -1
  - name: unset
`)
	store := objectiveStore{}
	priorities, err := LoadObjectivesFile(path, store)
	require.NoError(t, err)
	require.Equal(t, objectiveStore{"interactive": 10, "batch": -1, "unset": 0}, store)
	require.Equal(t, map[int]struct{}{10: {}, -1: {}, 0: {}}, priorities)

	priorities, err = LoadObjectivesFile("", store)
	require.NoError(t, err)
	require.Empty(t, priorities)
}

func TestLoadObjectivesFileErrors(t *testing.T) {
	for name, tc := range map[string]struct{ content, err string }{
		"missing_name":     {"objectives:\n  - priority: 1\n", "objective 0: name is required"},
		"duplicate_name":   {"objectives:\n  - name: o\n  - name: o\n    priority: 1\n", `objective 1: duplicate name "o"`},
		"unknown_field":    {"objectives:\n  - name: o\n    weight: 1\n", "unknown field"},
		"invalid_priority": {"objectives:\n  - name: o\n    priority: high\n", "cannot unmarshal string"},
		"manifest":         {"apiVersion: llm-d.ai/v1\nkind: InferenceObjective\nmetadata:\n  name: o\n", "unknown field"},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := LoadObjectivesFile(writeObjectivesFile(t, tc.content), objectiveStore{})
			require.ErrorContains(t, err, tc.err)
		})
	}
	_, err := LoadObjectivesFile(filepath.Join(t.TempDir(), "missing.yaml"), objectiveStore{})
	require.ErrorIs(t, err, os.ErrNotExist)
}

type recordingBandPlane struct {
	submitted map[int]struct{}
}

func (p *recordingBandPlane) SubmitDesiredPriorities(priorities map[int]struct{}) {
	p.submitted = priorities
}

type recordingBackgroundBandPlane struct {
	contracts.FlowRegistryBackground
	recordingBandPlane
	called  bool
	applied map[int]struct{}
}

func (p *recordingBackgroundBandPlane) ApplyDesiredPriorities(priorities map[int]struct{}) {
	p.called = true
	p.applied = priorities
}

func TestProvisionObjectiveBands(t *testing.T) {
	priorities := map[int]struct{}{10: {}}
	want := map[int]struct{}{10: {}, metadata.SheddableAdmissionPriority: {}}

	// A nil plane is a no-op when flow control is disabled.
	ProvisionObjectiveBands(nil, priorities)

	// Even without objectives, the sheddable band is provisioned synchronously.
	bg := &recordingBackgroundBandPlane{}
	ProvisionObjectiveBands(bg, nil)
	require.True(t, bg.called)
	require.Equal(t, map[int]struct{}{metadata.SheddableAdmissionPriority: {}}, bg.applied)

	// FlowRegistryBackground applies synchronously.
	bg.called = false
	ProvisionObjectiveBands(bg, priorities)
	require.True(t, bg.called)
	require.Equal(t, want, bg.applied)
	require.Nil(t, bg.submitted)
	require.Equal(t, map[int]struct{}{10: {}}, priorities, "caller-owned priorities must not be mutated")

	// Plain PriorityBandControlPlane falls back to SubmitDesiredPriorities.
	plain := &recordingBandPlane{}
	ProvisionObjectiveBands(plain, priorities)
	require.Equal(t, want, plain.submitted)
}

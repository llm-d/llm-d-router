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

package pod

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
)

func podContainers(containers ...corev1.Container) *corev1.Pod {
	return &corev1.Pod{Spec: corev1.PodSpec{Containers: containers}}
}

func podArgs(args ...string) *corev1.Pod { return podContainers(corev1.Container{Args: args}) }

func TestContainerDataParallelStartRank(t *testing.T) {
	withInit := podArgs("-dpr=2")
	withInit.Spec.InitContainers = []corev1.Container{{Name: "init", Args: []string{"-dpr=9"}}}
	for _, tc := range []struct {
		name       string
		pod        *corev1.Pod
		wantRank   int
		wantParsed bool
	}{
		{"nil_pod", nil, 0, false},
		{"no_containers", &corev1.Pod{}, 0, false},
		{"long_flag_equals", podArgs("--data-parallel-size=8", "--data-parallel-start-rank=2"), 2, true},
		{"long_flag_separate_token", podArgs("--data-parallel-start-rank", "4"), 4, true},
		{"long_flag_underscores", podArgs("--data_parallel_start_rank=6"), 6, true},
		{"short_flag_separate_token", podArgs("-dpr", "6"), 6, true},
		{"short_flag_equals_zero", podArgs("-dpr=0"), 0, true},
		{"command_only", podContainers(corev1.Container{Command: []string{"vllm serve -dpr 2"}}), 2, true},
		{"repeated_flag_last_wins", podContainers(corev1.Container{
			Command: []string{"vllm serve --data-parallel-start-rank 2"}, Args: []string{"-dpr", "8"}}), 8, true},
		{"second_container_provides_flag", podContainers(corev1.Container{Name: "sidecar", Args: []string{"--port=8000"}},
			corev1.Container{Name: "vllm", Args: []string{"--data-parallel-start-rank", "4"}}), 4, true},
		{"negative_or_non_int_ignored", podArgs("--data-parallel-start-rank", "-1", "-dpr=abc"), 0, false},
		{"missing_value_before_next_flag", podArgs("--data-parallel-start-rank", "--port", "8000"), 0, false},
		{"later_shell_variable_clears_earlier_value", podContainers(corev1.Container{
			Command: []string{"vllm serve --data-parallel-start-rank=0"}, Args: []string{"--data-parallel-start-rank=$START_RANK"}}), 0, false},
		{"later_negative_clears_earlier_value", podArgs("-dpr=2", "-dpr=-1"), 0, false},
		{"later_separate_negative_clears_earlier_value", podArgs("-dpr", "2", "-dpr", "-1"), 0, false},
		{"later_missing_value_before_flag_clears_earlier_value", podArgs("-dpr=2", "--data-parallel-start-rank", "--port", "8000"), 0, false},
		{"later_trailing_missing_value_clears_earlier_value", podArgs("-dpr=2", "-dpr"), 0, false},
		{"later_empty_inline_clears_earlier_value", podArgs("-dpr=2", "-dpr="), 0, false},
		{"later_valid_after_invalid_succeeds", podArgs("-dpr=$START_RANK", "-dpr=4"), 4, true},
		{"multiple_containers_same_value_accepted", podContainers(corev1.Container{Name: "sidecar", Args: []string{"-dpr=2"}},
			corev1.Container{Name: "vllm", Args: []string{"--data-parallel-start-rank=2"}}), 2, true},
		{"init_container_ignored", withInit, 2, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, ok, err := ContainerDataParallelStartRank(tc.pod)
			require.NoError(t, err)
			assert.Equal(t, tc.wantParsed, ok)
			assert.Equal(t, tc.wantRank, got)
		})
	}
}

func TestContainerDataParallelStartRank_ConflictingContainers(t *testing.T) {
	pod := podContainers(corev1.Container{Name: "sidecar", Args: []string{"-dpr=0"}},
		corev1.Container{Name: "vllm", Args: []string{"--data-parallel-start-rank=2"}})
	got, ok, err := ContainerDataParallelStartRank(pod)
	require.ErrorIs(t, err, ErrConflictingDataParallelStartRank)
	assert.False(t, ok)
	assert.Zero(t, got)
}

func TestDataParallelGroupKey(t *testing.T) {
	for _, tc := range []struct {
		name   string
		labels map[string]string
		want   string
	}{
		{"no_lws_labels", map[string]string{"app": "vllm"}, ""},
		{"lws_name_and_group_index", map[string]string{LWSNameLabel: "prefill", LWSGroupIndexLabel: "1"}, "prefill/1"},
		{"group_index_only", map[string]string{LWSGroupIndexLabel: "0"}, "/0"},
	} {
		t.Run(tc.name, func(t *testing.T) { assert.Equal(t, tc.want, DataParallelGroupKey(tc.labels)) })
	}
}

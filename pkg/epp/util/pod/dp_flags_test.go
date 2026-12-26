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

func TestContainerDataParallelStartRank(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name       string
		pod        *corev1.Pod
		wantRank   int
		wantParsed bool
	}{
		{
			name: "nil_pod",
			pod:  nil,
		},
		{
			name: "no_containers",
			pod:  &corev1.Pod{},
		},
		{
			name: "long_flag_equals",
			pod: &corev1.Pod{
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Args: []string{"--data-parallel-size=8", "--data-parallel-start-rank=2"},
					}},
				},
			},
			wantRank:   2,
			wantParsed: true,
		},
		{
			name: "long_flag_separate_token",
			pod: &corev1.Pod{
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Args: []string{"--data-parallel-start-rank", "4"},
					}},
				},
			},
			wantRank:   4,
			wantParsed: true,
		},
		{
			name: "long_flag_underscores",
			pod: &corev1.Pod{
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Args: []string{"--data_parallel_start_rank=6"},
					}},
				},
			},
			wantRank:   6,
			wantParsed: true,
		},
		{
			name: "short_flag_separate_token",
			pod: &corev1.Pod{
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Args: []string{"-dpr", "6"},
					}},
				},
			},
			wantRank:   6,
			wantParsed: true,
		},
		{
			name: "short_flag_equals_zero",
			pod: &corev1.Pod{
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Args: []string{"-dpr=0"},
					}},
				},
			},
			wantRank:   0,
			wantParsed: true,
		},
		{
			name: "repeated_flag_last_wins",
			pod: &corev1.Pod{
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Command: []string{"vllm serve --data-parallel-start-rank 2"},
						Args:    []string{"-dpr", "8"},
					}},
				},
			},
			wantRank:   8,
			wantParsed: true,
		},
		{
			name: "second_container_provides_flag",
			pod: &corev1.Pod{
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{
						{Name: "sidecar", Args: []string{"--port=8000"}},
						{Name: "vllm", Args: []string{"--data-parallel-start-rank", "4"}},
					},
				},
			},
			wantRank:   4,
			wantParsed: true,
		},
		{
			name: "negative_or_non_int_ignored",
			pod: &corev1.Pod{
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Args: []string{"--data-parallel-start-rank", "-1", "-dpr=abc"},
					}},
				},
			},
		},
		{
			name: "missing_value_before_next_flag",
			pod: &corev1.Pod{
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Args: []string{"--data-parallel-start-rank", "--port", "8000"},
					}},
				},
			},
		},
		{
			name: "later_shell_variable_clears_earlier_value",
			pod: &corev1.Pod{
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Command: []string{"vllm serve --data-parallel-start-rank=0"},
						Args:    []string{"--data-parallel-start-rank=$START_RANK"},
					}},
				},
			},
		},
		{
			name: "later_negative_clears_earlier_value",
			pod: &corev1.Pod{
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Args: []string{"-dpr=2", "-dpr=-1"},
					}},
				},
			},
		},
		{
			name: "later_separate_negative_clears_earlier_value",
			pod: &corev1.Pod{
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Args: []string{"-dpr", "2", "-dpr", "-1"},
					}},
				},
			},
		},
		{
			name: "later_missing_value_before_flag_clears_earlier_value",
			pod: &corev1.Pod{
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Args: []string{"-dpr=2", "--data-parallel-start-rank", "--port", "8000"},
					}},
				},
			},
		},
		{
			name: "later_trailing_missing_value_clears_earlier_value",
			pod: &corev1.Pod{
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Args: []string{"-dpr=2", "-dpr"},
					}},
				},
			},
		},
		{
			name: "later_empty_inline_clears_earlier_value",
			pod: &corev1.Pod{
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Args: []string{"-dpr=2", "-dpr="},
					}},
				},
			},
		},
		{
			name: "later_valid_after_invalid_succeeds",
			pod: &corev1.Pod{
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Args: []string{"-dpr=$START_RANK", "-dpr=4"},
					}},
				},
			},
			wantRank:   4,
			wantParsed: true,
		},
		{
			name: "multiple_containers_same_value_accepted",
			pod: &corev1.Pod{
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{
						{Name: "sidecar", Args: []string{"-dpr=2"}},
						{Name: "vllm", Args: []string{"--data-parallel-start-rank=2"}},
					},
				},
			},
			wantRank:   2,
			wantParsed: true,
		},
		{
			name: "init_container_ignored",
			pod: &corev1.Pod{
				Spec: corev1.PodSpec{
					InitContainers: []corev1.Container{
						{Name: "init", Args: []string{"-dpr=9"}},
					},
					Containers: []corev1.Container{
						{Name: "vllm", Args: []string{"-dpr=2"}},
					},
				},
			},
			wantRank:   2,
			wantParsed: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got, ok, err := ContainerDataParallelStartRank(tc.pod)
			require.NoError(t, err)
			assert.Equal(t, tc.wantParsed, ok)
			assert.Equal(t, tc.wantRank, got)
		})
	}
}

func TestContainerDataParallelStartRank_ConflictingContainers(t *testing.T) {
	t.Parallel()

	pod := &corev1.Pod{
		Spec: corev1.PodSpec{
			Containers: []corev1.Container{
				{Name: "sidecar", Args: []string{"-dpr=0"}},
				{Name: "vllm", Args: []string{"--data-parallel-start-rank=2"}},
			},
		},
	}
	got, ok, err := ContainerDataParallelStartRank(pod)
	require.ErrorIs(t, err, ErrConflictingDataParallelStartRank)
	assert.False(t, ok)
	assert.Zero(t, got)
}

func TestDataParallelGroupKey(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name   string
		labels map[string]string
		want   string
	}{
		{
			name:   "no_lws_labels",
			labels: map[string]string{"app": "vllm"},
			want:   "",
		},
		{
			name: "lws_name_and_group_index",
			labels: map[string]string{
				LWSNameLabel:       "prefill",
				LWSGroupIndexLabel: "1",
			},
			want: "prefill/1",
		},
		{
			name: "group_index_only",
			labels: map[string]string{
				LWSGroupIndexLabel: "0",
			},
			want: "/0",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, tc.want, DataParallelGroupKey(tc.labels))
		})
	}
}

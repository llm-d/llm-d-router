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

package request

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestGRPCMethodAllowlistAllows(t *testing.T) {
	configured, err := NewGRPCMethodAllowlist([]string{"/vllm.Control/GetModelInfo"})
	require.NoError(t, err)

	tests := []struct {
		name string
		list GRPCMethodAllowlist
		path string
		want bool
	}{
		{name: "zero_value_allows_health_check", path: "/grpc.health.v1.Health/Check", want: true},
		{name: "zero_value_allows_health_watch", path: "/grpc.health.v1.Health/Watch", want: true},
		{name: "zero_value_allows_sglang_health_check", path: "/sglang.api.v1.SglangService/HealthCheck", want: true},
		{name: "zero_value_allows_vllm_engine_health_check", path: "/vllm.grpc.engine.VllmEngine/HealthCheck", want: true},
		{name: "zero_value_denies_vllm_engine_abort", path: "/vllm.grpc.engine.VllmEngine/Abort", want: false},
		{name: "zero_value_denies_control_method", path: "/vllm.Control/Shutdown", want: false},
		{name: "zero_value_denies_configurable_method", path: "/vllm.Control/GetModelInfo", want: false},
		{name: "zero_value_denies_sglang_abort", path: "/sglang.api.v1.SglangService/Abort", want: false},
		{name: "configured_method_is_allowed", list: configured, path: "/vllm.Control/GetModelInfo", want: true},
		{name: "configured_list_keeps_health_check", list: configured, path: "/grpc.health.v1.Health/Check", want: true},
		{name: "configured_list_denies_other_method", list: configured, path: "/vllm.Control/Shutdown", want: false},
		{name: "trailing_slash_does_not_match", list: configured, path: "/vllm.Control/GetModelInfo/", want: false},
		{name: "query_does_not_match", path: "/grpc.health.v1.Health/Check?x=1", want: false},
		{name: "leading_space_does_not_match", path: " /grpc.health.v1.Health/Check", want: false},
		{name: "path_prefix_does_not_match", path: "/prefix/grpc.health.v1.Health/Check", want: false},
		{name: "method_suffix_does_not_match", list: configured, path: "/vllm.Control/GetModelInfoAndShutdown", want: false},
		{name: "empty_path_is_denied", path: "", want: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			require.Equal(t, tt.want, tt.list.Allows(tt.path))
		})
	}
}

func TestNewGRPCMethodAllowlistRejectsMalformedMethods(t *testing.T) {
	tests := []struct {
		name   string
		method string
	}{
		{name: "missing_leading_slash", method: "vllm.Control/GetModelInfo"},
		{name: "missing_method_name", method: "/vllm.Control"},
		{name: "empty_method_name", method: "/vllm.Control/"},
		{name: "empty_service", method: "//GetModelInfo"},
		{name: "extra_segment", method: "/vllm.Control/GetModelInfo/x"},
		{name: "query", method: "/vllm.Control/GetModelInfo?x=1"},
		{name: "space", method: "/vllm.Control/Get ModelInfo"},
		{name: "empty", method: ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := NewGRPCMethodAllowlist([]string{"/vllm.Control/ListLoras", tt.method})
			require.Error(t, err)
		})
	}
}

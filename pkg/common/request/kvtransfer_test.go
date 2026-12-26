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
	"reflect"
	"testing"
)

func TestRemoteDecoderParams(t *testing.T) {
	got := RemoteDecoderParams("k")
	want := map[string]any{"remote_decoder": map[string]any{"kv_request_id": "k"}}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("RemoteDecoderParams() = %v, want %v", got, want)
	}
}

func TestRemotePrefillerParams(t *testing.T) {
	got := RemotePrefillerParams("k", "10.0.0.7", 7779)
	want := map[string]any{"remote_prefiller": map[string]any{"kv_request_id": "k", "remote_host": "10.0.0.7", "remote_port": 7779}}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("RemotePrefillerParams() = %v, want %v", got, want)
	}
}

func TestP2PPeerParams(t *testing.T) {
	got := P2PPeerParams("k", "10.0.0.7", 7779)
	want := map[string]any{"kv_request_id": "k", "remote_host": "10.0.0.7", "remote_port": 7779}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("P2PPeerParams() = %v, want %v", got, want)
	}
	if len(got) != 3 {
		t.Errorf("P2PPeerParams() has %d keys, want 3", len(got))
	}
}

func TestNIXLHasRemoteBlockIDs(t *testing.T) {
	cases := []struct {
		name   string
		params map[string]any
		want   bool
	}{
		{name: "nil_params"},
		{name: "other_fields_only", params: map[string]any{"remote_host": "h", "remote_port": float64(1)}},
		{name: "null", params: map[string]any{"remote_block_ids": nil}},
		{name: "empty_array", params: map[string]any{"remote_block_ids": []any{}}},
		{name: "blocks", params: map[string]any{"remote_block_ids": []any{float64(1)}}, want: true},
		// vLLM groups blocks per KV cache group and reads the outer list's truthiness.
		{name: "empty_group", params: map[string]any{"remote_block_ids": []any{[]any{}}}, want: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := NIXLHasRemoteBlockIDs(tc.params); got != tc.want {
				t.Fatalf("NIXLHasRemoteBlockIDs(%v) = %v, want %v", tc.params, got, tc.want)
			}
		})
	}
}

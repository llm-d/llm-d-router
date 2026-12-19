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

package kv

import (
	"context"
	"reflect"
	"testing"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

func TestMoRIIOKV_Params(t *testing.T) {
	c, err := Build(MoRIIO, nil)
	if err != nil {
		t.Fatalf("Build(%q): %v", MoRIIO, err)
	}
	if c.Name() != MoRIIO {
		t.Fatalf("Name() = %q, want %q", c.Name(), MoRIIO)
	}

	reqCtx := &pipeline.RequestContext{}
	wantPrefill := map[string]any{
		reqcommon.FieldDoRemoteDecode:  true,
		reqcommon.FieldDoRemotePrefill: false,
		reqcommon.FieldRemoteEngineID:  nil,
		reqcommon.FieldRemoteBlockIDs:  nil,
		reqcommon.FieldRemoteHost:      nil,
		reqcommon.FieldRemotePort:      nil,
	}
	if got := c.PreparePrefillKVParams(context.Background(), reqCtx); !reflect.DeepEqual(got, wantPrefill) {
		t.Errorf("prefill params:\n got=%v\nwant=%v", got, wantPrefill)
	}

	// The vLLM MoRI-IO READ producer returns its peer metadata on the prefill
	// response. Decode forwards it verbatim and only flips the direction flags.
	prefillResponse := map[string]any{
		reqcommon.FieldDoRemotePrefill: true,
		reqcommon.FieldDoRemoteDecode:  false,
		reqcommon.FieldRemoteBlockIDs:  []any{[]any{float64(7), float64(8)}},
		reqcommon.FieldRemoteEngineID:  "engine-prefill",
		reqcommon.FieldRemoteHost:      "10.0.0.7",
		"remote_handshake_port":        float64(6301),
		"remote_notify_port":           float64(61005),
		"remote_dp_rank":               float64(3),
		"remote_dp_rank_override":      true,
		"remote_dp_size":               float64(8),
		"remote_dp_size_local":         float64(8),
		"tp_size":                      float64(1),
		"transfer_id":                  "tx-abc",
	}
	reqCtx.KVTransferParams = prefillResponse
	wantDecode := map[string]any{
		reqcommon.FieldDoRemotePrefill: true,
		reqcommon.FieldDoRemoteDecode:  false,
		reqcommon.FieldRemoteBlockIDs:  []any{[]any{float64(7), float64(8)}},
		reqcommon.FieldRemoteEngineID:  "engine-prefill",
		reqcommon.FieldRemoteHost:      "10.0.0.7",
		"remote_handshake_port":        float64(6301),
		"remote_notify_port":           float64(61005),
		"remote_dp_rank":               float64(3),
		"remote_dp_rank_override":      true,
		"remote_dp_size":               float64(8),
		"remote_dp_size_local":         float64(8),
		"tp_size":                      float64(1),
		"transfer_id":                  "tx-abc",
	}
	if got := c.PrepareDecodeKVParams(context.Background(), reqCtx); !reflect.DeepEqual(got, wantDecode) {
		t.Errorf("decode params:\n got=%v\nwant=%v", got, wantDecode)
	}
	// PrepareDecodeKVParams must not mutate the prefill response stored on the
	// request context; the context is shared with later pipeline bookkeeping.
	if prefillResponse[reqcommon.FieldDoRemotePrefill] != true || prefillResponse[reqcommon.FieldDoRemoteDecode] != false {
		t.Fatalf("prefill response mutated: %v", prefillResponse)
	}
}

func TestMoRIIOKV_NoHandoffWithoutRemoteBlocks(t *testing.T) {
	c, err := Build(MoRIIO, nil)
	if err != nil {
		t.Fatal(err)
	}
	cases := map[string]map[string]any{
		"nil params":          nil,
		"no remote_block_ids": {"transfer_id": "tx-abc"},
		"null blocks":         {reqcommon.FieldRemoteBlockIDs: nil},
		"empty blocks":        {reqcommon.FieldRemoteBlockIDs: []any{}},
	}
	for name, params := range cases {
		t.Run(name, func(t *testing.T) {
			reqCtx := &pipeline.RequestContext{KVTransferParams: params}
			if got := c.PrepareDecodeKVParams(context.Background(), reqCtx); len(got) != 0 {
				t.Fatalf("decode params = %v, want an empty map", got)
			}
		})
	}
}

//go:build ignore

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

// gen_corpus.go writes every .msgpack fixture in this directory. Each fixture
// is one KV-event batch encoded the way the engine named by its sidecar
// encodes it at the sidecar's pinned commit: the batch is a positional msgpack
// array, each event is a tagged msgpack map whose keys follow the emitter's
// field declaration order, and optional fields left at their defaults are
// omitted. README.md names the emitter lines each layout mirrors.
//
// Usage, from this directory:
//
//	go run gen_corpus.go
//
// The output is deterministic: rerunning it writes byte-identical files, so a
// layout change on a pin bump shows up as a fixture diff.
package main

import (
	"bytes"
	"fmt"
	"os"

	"github.com/vmihailenco/msgpack/v5"
)

const canonicalBlockSize = 16

// field is one key/value pair of a tagged event map, in emitter declaration
// order.
type field struct {
	key   string
	value any
}

// event is one tagged map in a batch's events array.
type event struct {
	tag    string
	fields []field
}

// fixture is one stored batch. dpRank is encoded as a third batch element when
// set; vLLM's EventBatch omits a nil trailing data_parallel_rank while
// SGLang's publisher always sets attn_dp_rank.
type fixture struct {
	name   string
	events []event
	dpRank *int
}

func tokens(n int) []uint32 {
	ts := make([]uint32, n)
	for i := range ts {
		ts[i] = 1 + uint32(i)
	}
	return ts
}

// Hash bases sit above 2^60 so every block hash encodes as a full-width
// msgpack integer, as live engine hashes do.
const (
	vllmHashBase   = uint64(1)<<60 + 101
	sglangHashBase = int64(1)<<60 + 501
)

func vllmHashes(n int) []uint64 {
	hs := make([]uint64, n)
	for i := range hs {
		hs[i] = vllmHashBase + uint64(i)
	}
	return hs
}

func sglangHashes(n int) []int64 {
	hs := make([]int64, n)
	for i := range hs {
		hs[i] = sglangHashBase + int64(i)
	}
	return hs
}

// vllmBlockStored lists the BlockStored fields vLLM publishes for a dense GPU
// store of a text-only request: the fields without defaults carry nil when
// unset, and unset optional fields are omitted, so group identity fields
// appear only when stamped.
func vllmBlockStored(hashes []uint64, numTokens int, specKind string, slidingWindow *int) event {
	fields := []field{
		{"block_hashes", hashes},
		{"parent_block_hash", nil},
		{"token_ids", tokens(numTokens)},
		{"block_size", canonicalBlockSize},
		{"lora_id", nil},
		{"medium", "GPU"},
		{"lora_name", nil},
		{"group_idx", 0},
		{"kv_cache_spec_kind", specKind},
	}
	if slidingWindow != nil {
		fields = append(fields, field{"kv_cache_spec_sliding_window", *slidingWindow})
	}
	return event{tag: "BlockStored", fields: fields}
}

// vllmGroupStored lists the BlockStored fields vLLM publishes when a request of a hybrid
// model caches its blocks [first, last) in one cache group. The event names only the
// last `named` blocks, the ones that a later request can reuse, while token_ids covers
// the whole range. extra_keys holds one nil per named block for a text prompt.
func vllmGroupStored(first, last, named, groupIdx int, specKind string, slidingWindow *int) event {
	hashes := vllmHashes(last)
	var parent any
	if first > 0 {
		parent = hashes[first-1]
	}
	fields := []field{
		{"block_hashes", hashes[last-named:]},
		{"parent_block_hash", parent},
		{"token_ids", tokens(last * canonicalBlockSize)[first*canonicalBlockSize:]},
		{"block_size", canonicalBlockSize},
		{"lora_id", nil},
		{"medium", "GPU"},
		{"lora_name", nil},
	}
	if named > 0 {
		fields = append(fields, field{"extra_keys", make([]any, named)})
	}
	fields = append(fields, field{"group_idx", groupIdx}, field{"kv_cache_spec_kind", specKind})
	if slidingWindow != nil {
		fields = append(fields, field{"kv_cache_spec_sliding_window", *slidingWindow})
	}
	return event{tag: "BlockStored", fields: fields}
}

func vllmBlockRemoved(hashes []uint64) event {
	return event{tag: "BlockRemoved", fields: []field{
		{"block_hashes", hashes},
		{"medium", "GPU"},
		{"group_idx", 0},
	}}
}

// vllmOffloadPlaceholderStored lists the BlockStored fields the offloading
// connector publishes for one offloaded block when self-describing payloads
// are disabled: a location-only placeholder naming the block hash with no
// tokens and block_size 0, group_idx stamped and the kv_cache_spec fields
// left unset. The medium is a parameter at the emitter, so it is one here.
func vllmOffloadPlaceholderStored(hash uint64, groupIdx int, medium string) event {
	return event{tag: "BlockStored", fields: []field{
		{"block_hashes", []uint64{hash}},
		{"parent_block_hash", nil},
		{"token_ids", tokens(0)},
		{"block_size", 0},
		{"lora_id", nil},
		{"medium", medium},
		{"lora_name", nil},
		{"group_idx", groupIdx},
	}}
}

// sglangBlockStored lists the BlockStored fields SGLang publishes for a dense
// GPU store with no LoRA, cache salt or session.
func sglangBlockStored(hashes []int64, numTokens int) event {
	return event{tag: "BlockStored", fields: []field{
		{"block_hashes", hashes},
		{"parent_block_hash", nil},
		{"token_ids", tokens(numTokens)},
		{"block_size", canonicalBlockSize},
		{"lora_id", nil},
		{"medium", "GPU"},
	}}
}

func sglangBlockRemoved(hashes []int64) event {
	return event{tag: "BlockRemoved", fields: []field{
		{"block_hashes", hashes},
		{"medium", "GPU"},
	}}
}

func allBlocksCleared() event {
	return event{tag: "AllBlocksCleared"}
}

func fixtures() []fixture {
	slidingWindow, twoBlockWindow := 1024, 2*canonicalBlockSize
	sglangRank := 0
	return []fixture{
		{
			name:   "vllm_grouped_store_full_attention",
			events: []event{vllmBlockStored(vllmHashes(4), 4*canonicalBlockSize, "full_attention", nil)},
		},
		{
			name:   "vllm_grouped_store_sliding_window",
			events: []event{vllmBlockStored(vllmHashes(4), 4*canonicalBlockSize, "sliding_window", &slidingWindow)},
		},
		{
			name: "vllm_hybrid_store_sliding_window",
			events: []event{
				vllmGroupStored(0, 4, 4, 0, "full_attention", nil),
				vllmGroupStored(0, 4, 2, 1, "sliding_window", &twoBlockWindow),
				vllmGroupStored(4, 5, 1, 0, "full_attention", nil),
				vllmGroupStored(4, 5, 0, 1, "sliding_window", &twoBlockWindow),
			},
		},
		{
			name: "vllm_hybrid_store_mamba",
			events: []event{
				vllmGroupStored(0, 4, 4, 0, "full_attention", nil),
				vllmGroupStored(0, 4, 1, 1, "mamba", nil),
				vllmGroupStored(4, 5, 1, 0, "full_attention", nil),
				vllmGroupStored(4, 5, 0, 1, "mamba", nil),
			},
		},
		{
			name: "vllm_store_then_removed_tail",
			events: []event{
				vllmBlockStored(vllmHashes(4), 4*canonicalBlockSize, "full_attention", nil),
				vllmBlockRemoved(vllmHashes(4)[2:]),
			},
		},
		{
			name: "vllm_store_then_all_blocks_cleared",
			events: []event{
				vllmBlockStored(vllmHashes(2), 2*canonicalBlockSize, "full_attention", nil),
				allBlocksCleared(),
			},
		},
		{
			name: "vllm_store_gpu_cpu",
			events: []event{
				vllmBlockStored(vllmHashes(2), 2*canonicalBlockSize, "full_attention", nil),
				vllmOffloadPlaceholderStored(vllmHashes(2)[0], 0, "CPU"),
				vllmOffloadPlaceholderStored(vllmHashes(2)[1], 0, "CPU"),
			},
		},
		{
			name: "vllm_store_gpu_cpu_then_all_blocks_cleared",
			events: []event{
				vllmBlockStored(vllmHashes(2), 2*canonicalBlockSize, "full_attention", nil),
				vllmOffloadPlaceholderStored(vllmHashes(2)[0], 0, "CPU"),
				vllmOffloadPlaceholderStored(vllmHashes(2)[1], 0, "CPU"),
				allBlocksCleared(),
			},
		},
		{
			name:   "sglang_store",
			events: []event{sglangBlockStored(sglangHashes(2), 2*canonicalBlockSize)},
			dpRank: &sglangRank,
		},
		{
			name: "sglang_store_then_removed_tail",
			events: []event{
				sglangBlockStored(sglangHashes(4), 4*canonicalBlockSize),
				sglangBlockRemoved(sglangHashes(4)[2:]),
			},
			dpRank: &sglangRank,
		},
		{
			name: "sglang_store_then_all_blocks_cleared",
			events: []event{
				sglangBlockStored(sglangHashes(2), 2*canonicalBlockSize),
				allBlocksCleared(),
			},
			dpRank: &sglangRank,
		},
	}
}

func encodeValue(enc *msgpack.Encoder, v any) error {
	switch v := v.(type) {
	case nil:
		return enc.EncodeNil()
	case string:
		return enc.EncodeString(v)
	case int:
		return enc.EncodeInt(int64(v))
	case uint64:
		return enc.EncodeUint(v)
	case []any:
		if err := enc.EncodeArrayLen(len(v)); err != nil {
			return err
		}
		for _, elem := range v {
			if err := encodeValue(enc, elem); err != nil {
				return err
			}
		}
		return nil
	case []uint64:
		if err := enc.EncodeArrayLen(len(v)); err != nil {
			return err
		}
		for _, n := range v {
			if err := enc.EncodeUint(n); err != nil {
				return err
			}
		}
		return nil
	case []int64:
		if err := enc.EncodeArrayLen(len(v)); err != nil {
			return err
		}
		for _, n := range v {
			if err := enc.EncodeInt(n); err != nil {
				return err
			}
		}
		return nil
	case []uint32:
		if err := enc.EncodeArrayLen(len(v)); err != nil {
			return err
		}
		for _, n := range v {
			if err := enc.EncodeUint(uint64(n)); err != nil {
				return err
			}
		}
		return nil
	default:
		return fmt.Errorf("unsupported fixture value type %T", v)
	}
}

func encodeEvent(enc *msgpack.Encoder, ev event) error {
	if err := enc.EncodeMapLen(len(ev.fields) + 1); err != nil {
		return err
	}
	if err := enc.EncodeString("type"); err != nil {
		return err
	}
	if err := enc.EncodeString(ev.tag); err != nil {
		return err
	}
	for _, f := range ev.fields {
		if err := enc.EncodeString(f.key); err != nil {
			return err
		}
		if err := encodeValue(enc, f.value); err != nil {
			return err
		}
	}
	return nil
}

// fixtureTimestamp is the ts field of every batch. The pool only reports a
// processing-lag metric from it, so a fixed synthetic value keeps the bytes
// stable.
const fixtureTimestamp = 1700000000.0

func encodeBatch(f fixture) ([]byte, error) {
	var buf bytes.Buffer
	enc := msgpack.NewEncoder(&buf)
	batchLen := 2
	if f.dpRank != nil {
		batchLen = 3
	}
	if err := enc.EncodeArrayLen(batchLen); err != nil {
		return nil, err
	}
	if err := enc.EncodeFloat64(fixtureTimestamp); err != nil {
		return nil, err
	}
	if err := enc.EncodeArrayLen(len(f.events)); err != nil {
		return nil, err
	}
	for _, ev := range f.events {
		if err := encodeEvent(enc, ev); err != nil {
			return nil, err
		}
	}
	if f.dpRank != nil {
		if err := enc.EncodeInt(int64(*f.dpRank)); err != nil {
			return nil, err
		}
	}
	return buf.Bytes(), nil
}

func main() {
	for _, f := range fixtures() {
		payload, err := encodeBatch(f)
		if err != nil {
			fmt.Fprintf(os.Stderr, "encode %s: %v\n", f.name, err)
			os.Exit(1)
		}
		name := f.name + ".msgpack"
		if err := os.WriteFile(name, payload, 0o644); err != nil {
			fmt.Fprintf(os.Stderr, "write %s: %v\n", name, err)
			os.Exit(1)
		}
		fmt.Printf("wrote %s (%d bytes)\n", name, len(payload))
	}
}

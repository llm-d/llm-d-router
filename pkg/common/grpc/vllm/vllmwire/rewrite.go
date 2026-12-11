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

package vllmwire

import (
	"math/bits"

	"google.golang.org/protobuf/encoding/protowire"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/protoscan"
)

// RewritePriority returns a new frame with GenerateRequest.priority set to
// priority, dropping any client value. When the client sent no priority and
// priority is 0 it returns frame itself without a copy. frame is a full
// 5-byte-prefixed gRPC frame, as is the result.
func RewritePriority(frame []byte, priority int32) ([]byte, error) {
	// Proto3 int32 encodes negative values as 10-byte sign-extended varints.
	value := uint64(int64(priority)) //#nosec G115 -- two's complement is the protobuf int32 encoding
	return protoscan.ReplaceVarintField(frame, reqPriority, value, true)
}

// RewriteModel returns a new frame with GenerateRequest.model replaced by
// model. An empty model drops the field.
func RewriteModel(frame []byte, model string) ([]byte, error) {
	return protoscan.ReplaceBytesField(frame, reqModel, model)
}

// RewriteLoraName returns a new frame with GenerateRequest.lora_name
// replaced by name. An empty name drops the field.
func RewriteLoraName(frame []byte, name string) ([]byte, error) {
	return protoscan.ReplaceBytesField(frame, reqLoraName, name)
}

// DropTransferParams returns a new frame without kv.kv_transfer_params,
// kv.ec_transfer_params, kv.kv_transfer_params_json, or
// kv.ec_transfer_params_json, along with the canonical names of the dropped
// fields in schema order. A kv message that held only these fields is removed.
// When the request carries none of them, it returns frame and a nil slice
// without allocating.
func DropTransferParams(frame []byte) ([]byte, []string, error) {
	payload, err := grpcframe.ParsePayload(frame)
	if err != nil {
		return nil, nil, err
	}
	if grpcframe.HeaderLen+len(payload) != len(frame) {
		return nil, nil, grpcframe.ErrMalformed
	}
	size := 0
	var seen uint
	err = protoscan.ForEachField(payload, func(num protowire.Number, wt protowire.Type, value, field []byte) error {
		if num != reqKV || wt != protowire.BytesType {
			size += len(field)
			return nil
		}
		kept, kvSeen, err := scanKVWithoutTransferParams(value)
		if err != nil {
			return err
		}
		if kvSeen == 0 {
			size += len(field)
			return nil
		}
		seen |= kvSeen
		if kept > 0 {
			size += protowire.SizeTag(reqKV) + protowire.SizeBytes(kept)
		}
		return nil
	})
	if err != nil {
		return nil, nil, err
	}
	if seen == 0 {
		return frame, nil, nil
	}
	out := make([]byte, grpcframe.HeaderLen, grpcframe.HeaderLen+size)
	err = protoscan.ForEachField(payload, func(num protowire.Number, wt protowire.Type, value, field []byte) error {
		if num != reqKV || wt != protowire.BytesType {
			out = append(out, field...)
			return nil
		}
		kept, kvSeen, err := scanKVWithoutTransferParams(value)
		if err != nil {
			return err
		}
		if kvSeen == 0 {
			out = append(out, field...)
			return nil
		}
		if kept == 0 {
			return nil
		}
		out = protowire.AppendTag(out, reqKV, protowire.BytesType)
		out = protoscan.AppendLen(out, kept)
		return protoscan.ForEachField(value, func(num protowire.Number, _ protowire.Type, _, field []byte) error {
			if clientTransferFieldIndex(num) < 0 {
				out = append(out, field...)
			}
			return nil
		})
	})
	if err != nil {
		return nil, nil, err
	}
	out, err = grpcframe.FinishFrame(out)
	if err != nil {
		return nil, nil, err
	}
	return out, droppedTransferParamNames(seen), nil
}

func scanKVWithoutTransferParams(kvBody []byte) (kept int, seen uint, err error) {
	err = protoscan.ForEachField(kvBody, func(num protowire.Number, _ protowire.Type, _, field []byte) error {
		if idx := clientTransferFieldIndex(num); idx >= 0 {
			seen |= 1 << idx
			return nil
		}
		kept += len(field)
		return nil
	})
	return kept, seen, err
}

func droppedTransferParamNames(seen uint) []string {
	dropped := make([]string, 0, bits.OnesCount(seen))
	for i, f := range clientTransferParamFields {
		if seen&(1<<i) != 0 {
			dropped = append(dropped, f.name)
		}
	}
	return dropped
}

// DropKVHints returns frame without GenerateRequest.kv_hints and whether
// frame had the field. It drops every occurrence, since the engine merges
// repeated kv_hints. When frame has none it returns frame itself without a
// copy.
func DropKVHints(frame []byte) ([]byte, bool, error) {
	out, err := protoscan.ReplaceBytesField(frame, reqKVHints, "")
	if err != nil {
		return nil, false, err
	}
	return out, len(out) != len(frame), nil
}

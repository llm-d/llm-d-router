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
// kv.ec_transfer_params_json, and reports whether the request carried any of
// them. A kv message that held only these fields is removed. When the request
// carries none of them, the result is frame itself.
func DropTransferParams(frame []byte) ([]byte, bool, error) {
	payload, err := grpcframe.ParsePayload(frame)
	if err != nil {
		return nil, false, err
	}
	if grpcframe.HeaderLen+len(payload) != len(frame) {
		return nil, false, grpcframe.ErrMalformed
	}
	size := 0
	dropped := false
	err = protoscan.ForEachField(payload, func(num protowire.Number, wt protowire.Type, value, field []byte) error {
		if num != reqKV || wt != protowire.BytesType {
			size += len(field)
			return nil
		}
		kept, err := protoscan.SizeWithout(value, clientTransferParamFields...)
		if err != nil {
			return err
		}
		if kept == len(value) {
			size += len(field)
			return nil
		}
		dropped = true
		if kept > 0 {
			size += protowire.SizeTag(reqKV) + protowire.SizeBytes(kept)
		}
		return nil
	})
	if err != nil {
		return nil, false, err
	}
	if !dropped {
		return frame, false, nil
	}
	out := make([]byte, grpcframe.HeaderLen, grpcframe.HeaderLen+size)
	err = protoscan.ForEachField(payload, func(num protowire.Number, wt protowire.Type, value, field []byte) error {
		if num != reqKV || wt != protowire.BytesType {
			out = append(out, field...)
			return nil
		}
		kept, err := protoscan.SizeWithout(value, clientTransferParamFields...)
		if err != nil {
			return err
		}
		if kept == len(value) {
			out = append(out, field...)
			return nil
		}
		if kept == 0 {
			return nil
		}
		out = protowire.AppendTag(out, reqKV, protowire.BytesType)
		out = protoscan.AppendLen(out, kept)
		out, err = protoscan.AppendWithout(out, value, clientTransferParamFields...)
		return err
	})
	if err != nil {
		return nil, false, err
	}
	out, err = grpcframe.FinishFrame(out)
	return out, true, err
}

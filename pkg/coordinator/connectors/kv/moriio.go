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

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// moriioKV implements the MoRI-IO READ protocol. The prefill request declares
// that decode will pull its KV blocks. The prefill engine returns the transfer
// metadata (transfer_id, remote_engine_id, remote_block_ids, the prefill host
// and MoRI-IO handshake/notify ports, and the DP rank it ran on), and the
// decode request forwards that metadata with do_remote_prefill set.
//
// READ needs no coordinator-side peer address or DP-rank selection: the
// prefill response carries them. WRITE is deliberately not implemented here.
// A WRITE prefill request must name the decode endpoint and rank before
// prefill runs, while the coordinator's pipeline selects decode only after
// prefill completes. See docs/coordinator_architecture.md.
type moriioKV struct{}

func (moriioKV) Name() string { return MoRIIO }

func (moriioKV) PreparePrefillKVParams(ctx context.Context, _ *pipeline.RequestContext) map[string]any {
	// This is the same shape as kv-nixl's prefill request. In READ mode the
	// MoRI-IO producer holds the computed blocks until the consumer pulls them;
	// vLLM fills in transfer_id and the remote_* addressing fields on the
	// response. The sidecar's READ path uses this shape too.
	params := map[string]any{
		reqcommon.FieldDoRemoteDecode:  true,
		reqcommon.FieldDoRemotePrefill: false,
		reqcommon.FieldRemoteEngineID:  nil,
		reqcommon.FieldRemoteBlockIDs:  nil,
		reqcommon.FieldRemoteHost:      nil,
		reqcommon.FieldRemotePort:      nil,
	}
	log.FromContext(ctx).WithName(loggerName).V(logutil.TRACE).Info("preparing prefill kv params", "params", params)
	return params
}

func (moriioKV) PrepareDecodeKVParams(ctx context.Context, reqCtx *pipeline.RequestContext) map[string]any {
	logger := log.FromContext(ctx).WithName(loggerName)
	// Without remote_block_ids there is no producer handoff for the decode
	// engine to pull. Let decode compute the prompt itself, as kv-nixl does.
	if !NIXLHasRemoteBlockIDs(reqCtx.KVTransferParams) {
		logger.V(logutil.TRACE).Info("no prefill kv_transfer_params.remote_block_ids; decode computes the prompt")
		return map[string]any{}
	}
	out := make(map[string]any, len(reqCtx.KVTransferParams)+2)
	for k, v := range reqCtx.KVTransferParams {
		out[k] = v
	}
	out[reqcommon.FieldDoRemoteDecode] = false
	out[reqcommon.FieldDoRemotePrefill] = true
	logger.V(logutil.TRACE).Info("preparing decode kv params", "params", out)
	return out
}

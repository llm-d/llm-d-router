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

package steps

import (
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// holdsPrefillKV reports whether the decode call for reqCtx pulls KV that a
// prefill worker holds for it until the call arrives. It reads the handoff the
// prefill step left for the decode connector, so it follows every pairing the
// pipeline builder accepts (validateHandoffs):
//   - kv-nixl, or kv-sglang forwarding kv-nixl params: prefill returned
//     remote_block_ids. Without them decode recomputes the prompt.
//   - kv-sglang: prefill set a bootstrap room for decode to join.
//   - kv-offloading: a kv-offloading prefill named its P2P peer.
//
// kv-shared-storage and kv-none hold nothing for decode (kvHandoffReplaySafe),
// and a decode connector after a prefill on a connector it does not read
// pulls nothing either.
func holdsPrefillKV(conn kv.Connector, reqCtx *pipeline.RequestContext) bool {
	if !reqCtx.PrefillRan || kvHandoffReplaySafe(conn) {
		return false
	}
	params := reqCtx.KVTransferParams
	switch conn.Name() {
	case kv.NIXL:
		return reqcommon.NIXLHasRemoteBlockIDs(params)
	case kv.SGLang:
		_, room := params[reqcommon.FieldBootstrapRoom]
		return room || reqcommon.NIXLHasRemoteBlockIDs(params)
	case kv.Offloading:
		return reqCtx.PrefillPeer != nil
	}
	return false
}

// continuationHeaders returns the header that marks the decode call for reqCtx
// as a continuation of its prefill, or nil when the call pulls no held KV.
// EPP can admit a marked call without queuing it behind new requests (see
// routing.DecodeContinuationHeader).
func continuationHeaders(conn kv.Connector, reqCtx *pipeline.RequestContext) map[string]string {
	if !holdsPrefillKV(conn, reqCtx) {
		return nil
	}
	return map[string]string{routing.DecodeContinuationHeader: "true"}
}

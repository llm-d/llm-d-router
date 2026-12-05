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

package pipeline

import "github.com/google/uuid"

// BeginMooncakeHandoff starts a new handoff owned by reqCtx, replacing any
// handoff a previous prefill attempt left behind so a retried prefill cannot
// inherit its predecessor's transfer ID. Ownership is the context pointer, so
// a handoff one prefill step prepared cannot be claimed or consumed by
// another request.
func BeginMooncakeHandoff(reqCtx *RequestContext) *MooncakeHandoff {
	handoff := &MooncakeHandoff{TransferID: "xfer-" + uuid.NewString(), owner: reqCtx}
	reqCtx.MooncakeHandoff = handoff
	return handoff
}

// MooncakeHandoffForPrefill returns the handoff this request's prefill
// response describes. A handoff another request owns, or one already consumed
// or abandoned, is reported as absent rather than attributed to this response.
func MooncakeHandoffForPrefill(reqCtx *RequestContext) *MooncakeHandoff {
	handoff := reqCtx.MooncakeHandoff
	if handoff == nil || handoff.owner != reqCtx {
		return nil
	}
	return handoff
}

// ConsumeMooncakeHandoff returns the handoff the prefill step of this request
// prepared and releases it, so one prefill response can hand off to exactly
// one decode request. A handoff another request owns, one that never completed
// its prefill, or one already consumed yields nil.
func ConsumeMooncakeHandoff(reqCtx *RequestContext) *MooncakeHandoff {
	handoff := MooncakeHandoffForPrefill(reqCtx)
	if handoff == nil {
		return nil
	}
	reqCtx.MooncakeHandoff = nil
	handoff.owner = nil
	if handoff.EngineID == "" || handoff.BootstrapAddress == "" {
		return nil
	}
	return handoff
}

// AbandonMooncakeHandoff drops a handoff whose prefill did not produce served
// worker metadata, leaving no partially filled handoff for decode to consume.
// A handoff another request owns stays where it is.
func AbandonMooncakeHandoff(reqCtx *RequestContext) {
	handoff := MooncakeHandoffForPrefill(reqCtx)
	if handoff == nil {
		return
	}
	reqCtx.MooncakeHandoff = nil
	handoff.owner = nil
}

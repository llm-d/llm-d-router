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

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// noneKV is for non-disaggregated deployments, such as steps [render, decode]:
// no KV moves between pods, so both remote flags are false. A fresh map is
// returned per call because the steps add prompt_token_ids to it.
type noneKV struct{}

func (noneKV) Name() string { return None }

func (noneKV) PreparePrefillKVParams(context.Context, *pipeline.RequestContext) map[string]any {
	return noRemoteKVParams()
}

func (noneKV) PrepareDecodeKVParams(context.Context, *pipeline.RequestContext) map[string]any {
	return noRemoteKVParams()
}

func noRemoteKVParams() map[string]any {
	return map[string]any{reqcommon.FieldDoRemoteDecode: false, reqcommon.FieldDoRemotePrefill: false}
}

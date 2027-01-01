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
	"cmp"
	"context"
	"slices"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// preTokenizedPrompt builds and caches the immutable full-prompt PromptTokens
// for reqCtx so in-process EPP token-producer calls skip JSON decoding and
// duplicate /render RPCs. It returns nil when reqCtx carries no token IDs or
// when /v1/completions sets truncate_prompt_tokens (where a client-supplied
// token array skips /render and remains un-truncated).
func preTokenizedPrompt(reqCtx *pipeline.RequestContext) *reqcommon.PromptTokens {
	if reqCtx == nil || len(reqCtx.TokenIDs) == 0 {
		return nil
	}
	if reqCtx.PreTokenized != nil {
		return reqCtx.PreTokenized
	}
	if reqcommon.DetectAPIType(reqCtx.OriginalPath) == reqcommon.APITypeCompletions &&
		bodyFieldSet(reqCtx.Body, reqcommon.FieldTruncatePromptTokens) {
		return nil
	}

	var features []reqcommon.MultiModalFeature
	if len(reqCtx.MultimodalEntries) > 0 {
		features = make([]reqcommon.MultiModalFeature, 0, len(reqCtx.MultimodalEntries))
		for _, entry := range reqCtx.MultimodalEntries {
			if entry.Placeholder.Offset < 0 || entry.Placeholder.Length <= 0 {
				continue
			}
			features = append(features, reqcommon.MultiModalFeature{
				Modality: entry.Modality,
				Hash:     entry.Hash,
				Offset:   entry.Placeholder.Offset,
				Length:   entry.Placeholder.Length,
			})
		}
		if len(features) == 0 {
			features = nil
		} else if !slices.IsSortedFunc(features, compareMultiModalFeatureOffset) {
			slices.SortFunc(features, compareMultiModalFeatureOffset)
		}
	}

	pt := &reqcommon.PromptTokens{
		TokenIDs:           reqCtx.TokenIDs,
		MultiModalFeatures: features,
	}
	reqCtx.PreTokenized = pt
	return pt
}

func compareMultiModalFeatureOffset(a, b reqcommon.MultiModalFeature) int {
	return cmp.Compare(a.Offset, b.Offset)
}

func withPreTokenizedPrompt(ctx context.Context, gwClient *gateway.Client, reqCtx *pipeline.RequestContext) context.Context {
	if !gwClient.IsInProcess() {
		return ctx
	}
	return reqcommon.WithPreTokenizedPrompt(ctx, preTokenizedPrompt(reqCtx))
}

// withPrefillPreTokenizedPrompt attaches the full rendered prompt for in-process
// prefill calls. The token_ids of a content_parts body are collapsed: with the
// placeholder spans in headers the EPP expands them to that same prompt. Without
// them, or when the prompt is too long to expand, it routes on the collapsed one,
// as in remote-gateway mode.
func withPrefillPreTokenizedPrompt(ctx context.Context, gwClient *gateway.Client, reqCtx *pipeline.RequestContext, body map[string]any, headers map[string]string) context.Context {
	if !gwClient.IsInProcess() {
		return ctx
	}
	if body["content_parts"] != nil &&
		(headers[reqcommon.MMPlaceholderSpansHeaderKey] == "" || len(reqCtx.TokenIDs) > reqcommon.MaxExpandedPromptTokens) {
		return reqcommon.WithPreTokenizedPrompt(ctx, nil)
	}
	return reqcommon.WithPreTokenizedPrompt(ctx, preTokenizedPrompt(reqCtx))
}

func withEncodePreTokenizedPrompt(ctx context.Context, gwClient *gateway.Client, reqCtx *pipeline.RequestContext, index int, body map[string]any) context.Context {
	if !gwClient.IsInProcess() {
		return ctx
	}
	return reqcommon.WithPreTokenizedPrompt(ctx, encodePreTokenizedPrompt(reqCtx, index, body))
}

// encodePreTokenizedPrompt returns the per-entry PromptTokens for an encode
// sub-request when the wire body carries matching expanded token_ids and
// features (worker_format=tokens with kwargs_data). It returns nil for
// passthrough bodies (which EPP renders through the chat template) and
// content_parts bodies (which carry collapsed placeholders and no features),
// preserving routing parity with remote-gateway mode without extra slicing.
func encodePreTokenizedPrompt(reqCtx *pipeline.RequestContext, index int, body map[string]any) *reqcommon.PromptTokens {
	if reqCtx == nil || index < 0 || index >= len(reqCtx.MultimodalEntries) {
		return nil
	}
	if body["features"] == nil {
		return nil
	}
	entry := reqCtx.MultimodalEntries[index]
	if entry.Placeholder.Offset < 0 || entry.Placeholder.Length <= 0 {
		return nil
	}
	tokenIDs, ok := body["token_ids"].([]uint32)
	if !ok || len(tokenIDs) != 1+entry.Placeholder.Length {
		return nil
	}
	return &reqcommon.PromptTokens{
		TokenIDs: tokenIDs,
		MultiModalFeatures: []reqcommon.MultiModalFeature{{
			Modality: entry.Modality,
			Hash:     entry.Hash,
			Offset:   1,
			Length:   entry.Placeholder.Length,
		}},
	}
}

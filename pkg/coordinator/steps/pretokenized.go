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

func withPreTokenizedPrompt(ctx context.Context, reqCtx *pipeline.RequestContext) context.Context {
	return reqcommon.WithPreTokenizedPrompt(ctx, preTokenizedPrompt(reqCtx))
}

// encodePreTokenizedPrompt builds the per-entry sliced PromptTokens for an
// encode sub-request (BOS plus the entry's placeholder span, with one
// multimodal feature starting at offset 1). It returns nil when render has not
// populated full token IDs, index is out of range, or the entry has no valid
// placeholder span.
func (s *EncodeStep) encodePreTokenizedPrompt(reqCtx *pipeline.RequestContext, index int, body map[string]any) *reqcommon.PromptTokens {
	if reqCtx == nil || len(reqCtx.TokenIDs) == 0 || index < 0 || index >= len(reqCtx.MultimodalEntries) {
		return nil
	}
	entry := reqCtx.MultimodalEntries[index]
	if entry.Placeholder.Offset < 0 || entry.Placeholder.Length <= 0 {
		return nil
	}
	var tokenIDs []uint32
	if bodyIDs, ok := body["token_ids"].([]uint32); ok && len(bodyIDs) == 1+entry.Placeholder.Length {
		tokenIDs = bodyIDs
	} else {
		var err error
		tokenIDs, err = s.buildEncodeTokenIDs(reqCtx.TokenIDs, entry)
		if err != nil || len(tokenIDs) == 0 {
			return nil
		}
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

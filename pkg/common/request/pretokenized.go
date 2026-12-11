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

package request

import "context"

// MultiModalFeature holds the metadata needed to score a single multimodal
// item within a PromptTokens slice. Items are ordered by Offset within
// TokenIDs.
type MultiModalFeature struct {
	// Modality identifies the type of content.
	Modality Modality
	// Hash is the content hash of the item, used for cache reuse across requests.
	Hash string
	// Offset is the index of the first placeholder token for this item
	// in the owning PromptTokens.TokenIDs slice.
	Offset int
	// Length is the number of placeholder tokens this item occupies.
	Length int
	// DurationSeconds is the clip length, in seconds, that the token producer
	// resolved for an uploaded audio item. Zero when it was not resolved.
	DurationSeconds float64
}

// PromptTokens bundles the token IDs and multimodal features for a single
// prompt. When carried on a context across an in-process boundary (for example,
// from the Coordinator render step to EPP's token-producer), callers must treat
// PromptTokens and its slices as immutable because multiple pipeline steps may
// share one value.
type PromptTokens struct {
	// TokenIDs holds the token IDs for this prompt.
	TokenIDs []uint32
	// MultiModalFeatures holds multimodal items for this prompt, ordered by
	// token position. Nil if the prompt contains no multimodal content.
	MultiModalFeatures []MultiModalFeature
}

type preTokenizedPromptKey struct{}

// WithPreTokenizedPrompt returns a context carrying prompt for downstream
// in-process consumers. Passing nil or a prompt with no token IDs clears any
// inherited PromptTokens (returning ctx unchanged when none is present).
func WithPreTokenizedPrompt(ctx context.Context, prompt *PromptTokens) context.Context {
	if prompt == nil || len(prompt.TokenIDs) == 0 {
		if PreTokenizedPromptFromContext(ctx) == nil {
			return ctx
		}
		return context.WithValue(ctx, preTokenizedPromptKey{}, (*PromptTokens)(nil))
	}
	return context.WithValue(ctx, preTokenizedPromptKey{}, prompt)
}

// PreTokenizedPromptFromContext returns the PromptTokens stored on ctx,
// or nil when none is present or its TokenIDs slice is empty.
func PreTokenizedPromptFromContext(ctx context.Context) *PromptTokens {
	if ctx == nil {
		return nil
	}
	prompt, _ := ctx.Value(preTokenizedPromptKey{}).(*PromptTokens)
	if prompt == nil || len(prompt.TokenIDs) == 0 {
		return nil
	}
	return prompt
}

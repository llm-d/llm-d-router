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

// PreTokenizedFeature identifies one multimodal item within a
// PreTokenizedPrompt. Items are ordered by Offset within TokenIDs.
type PreTokenizedFeature struct {
	Modality Modality
	Hash     string
	Offset   int
	Length   int
}

// PreTokenizedPrompt carries an already-rendered single-prompt tokenization
// across an in-process boundary (for example, from the Coordinator render step
// to EPP's token-producer via request context).
//
// Callers must treat PreTokenizedPrompt and its slices as immutable once
// attached to a context because multiple pipeline steps may share one value.
type PreTokenizedPrompt struct {
	TokenIDs           []uint32
	MultiModalFeatures []PreTokenizedFeature
}

type preTokenizedPromptKey struct{}

// WithPreTokenizedPrompt returns a context carrying prompt for downstream
// in-process consumers. Passing nil or a prompt with no token IDs clears any
// inherited PreTokenizedPrompt (returning ctx unchanged when none is present).
func WithPreTokenizedPrompt(ctx context.Context, prompt *PreTokenizedPrompt) context.Context {
	if prompt == nil || len(prompt.TokenIDs) == 0 {
		if PreTokenizedPromptFromContext(ctx) == nil {
			return ctx
		}
		return context.WithValue(ctx, preTokenizedPromptKey{}, (*PreTokenizedPrompt)(nil))
	}
	return context.WithValue(ctx, preTokenizedPromptKey{}, prompt)
}

// PreTokenizedPromptFromContext returns the PreTokenizedPrompt stored on ctx,
// or nil when none is present or its TokenIDs slice is empty.
func PreTokenizedPromptFromContext(ctx context.Context) *PreTokenizedPrompt {
	if ctx == nil {
		return nil
	}
	prompt, _ := ctx.Value(preTokenizedPromptKey{}).(*PreTokenizedPrompt)
	if prompt == nil || len(prompt.TokenIDs) == 0 {
		return nil
	}
	return prompt
}

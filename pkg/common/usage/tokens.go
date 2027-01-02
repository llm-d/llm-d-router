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

package usage

import (
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

// Tokens holds the token counts of a usage block. HasCachedTokens
// distinguishes an explicit cached count, including 0, which records a cache
// miss, from an absent one.
type Tokens struct {
	PromptTokens     int
	CompletionTokens int
	TotalTokens      int
	CachedTokens     int
	HasCachedTokens  bool
}

// OpenAITokens reads the counts of an OpenAI-style usage block. The chat and
// completions APIs report prompt_tokens, completion_tokens and
// prompt_tokens_details; the Responses API reports input_tokens, output_tokens
// and input_tokens_details. total_tokens has the same name in both.
func OpenAITokens(fields map[string]any) Tokens {
	var t Tokens
	for _, key := range []string{reqcommon.FieldPromptTokens, reqcommon.FieldInputTokens} {
		if v, ok := fields[key]; ok && v != nil {
			t.PromptTokens, _ = Count(v)
			break
		}
	}
	for _, key := range []string{reqcommon.FieldCompletionTokens, reqcommon.FieldOutputTokens} {
		if v, ok := fields[key]; ok && v != nil {
			t.CompletionTokens, _ = Count(v)
			break
		}
	}
	for _, key := range []string{reqcommon.FieldPromptTokensDetails, reqcommon.FieldInputTokensDetails} {
		if details, ok := fields[key].(map[string]any); ok {
			if cached, ok := details[reqcommon.FieldCachedTokens]; ok {
				t.CachedTokens, _ = Count(cached)
				t.HasCachedTokens = true
			}
		}
	}
	if v, ok := fields[reqcommon.FieldTotalTokens]; ok && v != nil {
		t.TotalTokens, _ = Count(v)
	}
	return t
}

// MergeTokens folds the counts of one usage block into the counts accumulated
// for a response. A zero is read as unreported and leaves the accumulated
// value alone, and a later zero cached count only fills in a cached count that
// is still unknown.
func MergeTokens(dst *Tokens, src Tokens) {
	if src.PromptTokens != 0 {
		dst.PromptTokens = src.PromptTokens
	}
	if src.CompletionTokens != 0 {
		dst.CompletionTokens = src.CompletionTokens
	}
	if src.HasCachedTokens && (src.CachedTokens != 0 || !dst.HasCachedTokens) {
		dst.HasCachedTokens = true
		dst.CachedTokens = src.CachedTokens
	}
	if src.PromptTokens != 0 && src.CompletionTokens != 0 && src.TotalTokens != 0 {
		dst.TotalTokens = src.TotalTokens
		return
	}
	dst.TotalTokens = dst.PromptTokens + dst.CompletionTokens
}

// MessagesInput holds the three Messages API input counts. input_tokens counts
// only the tokens that were neither read from nor written to the prompt cache,
// so the prompt the server processed is input_tokens + cache_read_input_tokens
// + cache_creation_input_tokens.
//
// Each count is updated only by a positive value, so a later event that omits
// or zeroes a count keeps the count an earlier event reported. The exception is
// an input_tokens of 0 beside a positive cache count: the whole prompt was read
// from or written to the cache, so the 0 replaces the earlier count.
type MessagesInput struct {
	Uncached      int
	CacheRead     int
	CacheCreation int
	// UncachedZero is set when Uncached is a reported 0 that replaces an
	// earlier count.
	UncachedZero bool
}

// Add records the input counts of a Messages API usage block. It reports
// whether the block carries cache_read_input_tokens, including 0.
func (in *MessagesInput) Add(block map[string]any) (hasCacheRead bool) {
	uncached, hasUncached := Count(block[reqcommon.FieldInputTokens])
	cacheRead, hasCacheRead := Count(block[reqcommon.FieldCacheReadInputTokens])
	cacheCreation, _ := Count(block[reqcommon.FieldCacheCreationInputTokens])
	in.Merge(MessagesInput{
		Uncached:      uncached,
		CacheRead:     cacheRead,
		CacheCreation: cacheCreation,
		UncachedZero:  hasUncached && uncached == 0 && (cacheRead > 0 || cacheCreation > 0),
	})
	return hasCacheRead
}

// Merge folds the counts of src into in.
func (in *MessagesInput) Merge(src MessagesInput) {
	if src.Uncached > 0 || src.UncachedZero {
		in.Uncached = src.Uncached
		in.UncachedZero = src.UncachedZero
	}
	if src.CacheRead > 0 {
		in.CacheRead = src.CacheRead
	}
	if src.CacheCreation > 0 {
		in.CacheCreation = src.CacheCreation
	}
}

// PromptTokens returns the prompt the server processed, the sum of the three
// counts.
func (in MessagesInput) PromptTokens() int {
	return in.Uncached + in.CacheRead + in.CacheCreation
}

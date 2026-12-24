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

import (
	"encoding/binary"
)

// Markers that separate a text prompt prefix from a token-ID prompt prefix, so
// the two can never produce the same written bytes.
var (
	promptPrefixText   = []byte{'s'}
	promptPrefixTokens = []byte{'t'}
)

// WritePromptPrefix writes the cache salt and the start of a single completions
// or generate prompt: the first tokens token IDs of a pre-tokenized prompt, or
// the first chars characters (Unicode code points) of a text prompt. A prompt
// shorter than its limit is written in full. A limit of zero leaves that kind
// of prompt unkeyed.
//
// It returns false for every other request type, for multi-prompt completions
// (a batch of prompts is not one session), for prompt embeddings, for generate
// requests that carry multimodal features, and for an empty prompt; w then
// holds partial output and must be discarded.
//
// Unlike WriteConversationPrefix, this prefix has no turn boundary: the
// operator chooses a length that reaches past any shared system prompt but
// stays within the first turn.
func (b *InferenceRequestBody) WritePromptPrefix(w PrefixWriter, tokens, chars int) bool {
	switch {
	case b == nil:
		return false
	case b.Completions != nil:
		return b.Completions.writePromptPrefix(w, tokens, chars)
	case b.Generate != nil:
		return b.Generate.writePromptPrefix(w, tokens, chars)
	default:
		return false
	}
}

func (r *CompletionsRequest) writePromptPrefix(w PrefixWriter, tokens, chars int) bool {
	if r.HasPromptEmbeds {
		return false
	}
	p := r.Prompt
	switch {
	case p.Raw != "":
		return writeTextPromptPrefix(w, r.CacheSalt, p.Raw, chars)
	case len(p.Strings) == 1:
		return writeTextPromptPrefix(w, r.CacheSalt, p.Strings[0], chars)
	case len(p.TokenIDs) == 1:
		return writeTokenPromptPrefix(w, r.CacheSalt, p.TokenIDs[0], tokens)
	default:
		return false
	}
}

func (r *GenerateRequest) writePromptPrefix(w PrefixWriter, tokens, chars int) bool {
	if r.Features != nil {
		return false
	}
	if len(r.TokenIDs) > 0 {
		return writeTokenPromptPrefix(w, r.CacheSalt, r.TokenIDs, tokens)
	}
	return writeTextPromptPrefix(w, r.CacheSalt, r.Text, chars)
}

func writeTextPromptPrefix(w PrefixWriter, salt, text string, chars int) bool {
	if chars <= 0 || text == "" {
		return false
	}
	writePrefixField(w, salt)
	_, _ = w.Write(promptPrefixText)
	// Ranging over a string steps one code point at a time, so the cut never
	// splits a multi-byte character; an invalid byte counts as one character.
	end := len(text)
	for i := range text {
		if chars == 0 {
			end = i
			break
		}
		chars--
	}
	_, _ = w.WriteString(text[:end])
	return true
}

func writeTokenPromptPrefix(w PrefixWriter, salt string, ids []uint32, tokens int) bool {
	if tokens <= 0 || len(ids) == 0 {
		return false
	}
	writePrefixField(w, salt)
	_, _ = w.Write(promptPrefixTokens)
	if len(ids) > tokens {
		ids = ids[:tokens]
	}
	var buf [4]byte
	for _, id := range ids {
		binary.LittleEndian.PutUint32(buf[:], id)
		_, _ = w.Write(buf[:])
	}
	return true
}

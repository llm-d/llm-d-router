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

// OutputTokens reads the generated token count out of a response's usage
// block, which callers pass as the decoded value of the response's "usage"
// field: completion_tokens on the chat, completions and generate routes, and
// output_tokens on Responses and Messages. Unlike a prompt count, no cache
// bucket is subtracted from it, so the reported number stands on its own. It
// reports false when no output count is present.
func OutputTokens(block any) (int, bool) {
	fields, ok := block.(map[string]any)
	if !ok {
		return 0, false
	}
	if n, ok := Count(fields[reqcommon.FieldCompletionTokens]); ok {
		return n, true
	}
	return Count(fields[reqcommon.FieldOutputTokens])
}

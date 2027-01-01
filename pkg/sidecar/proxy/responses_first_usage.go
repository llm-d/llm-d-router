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

package proxy

import (
	"net/http"
	"strconv"

	"github.com/felixge/httpsnoop"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/usage"
)

const (
	prefillInputTokensHeader      = "x-llm-d-usage-input-tokens"       //#nosec G101 -- HTTP response header name
	prefillCachedTokensHeader     = "x-llm-d-usage-cached-tokens"      //#nosec G101 -- HTTP response header name
	prefillCacheWriteTokensHeader = "x-llm-d-usage-cache-write-tokens" //#nosec G101 -- HTTP response header name
)

type prefillUsageHeaders struct {
	inputTokens      *int
	cachedTokens     *int
	cacheWriteTokens *int
}

func prefillUsageForAPI(apiType reqcommon.APIType, block any) *prefillUsageHeaders {
	var inputField string
	switch apiType {
	case reqcommon.APITypeChatCompletions:
		inputField = reqcommon.FieldPromptTokens
	case reqcommon.APITypeResponses:
		inputField = reqcommon.FieldInputTokens
	default:
		return nil
	}

	counts := &prefillUsageHeaders{}
	fields, _ := block.(map[string]any)
	if n, ok := usage.Count(fields[inputField]); ok {
		counts.inputTokens = &n
	}
	counts.cachedTokens, counts.cacheWriteTokens = usage.CacheCounts(block)
	return counts
}

func (counts *prefillUsageHeaders) wrap(w http.ResponseWriter) http.ResponseWriter {
	if counts == nil {
		return w
	}
	return httpsnoop.Wrap(w, httpsnoop.Hooks{
		WriteHeader: func(next httpsnoop.WriteHeaderFunc) httpsnoop.WriteHeaderFunc {
			return func(status int) {
				headers := w.Header()
				streamingSuccess := status >= http.StatusOK && status < http.StatusMultipleChoices &&
					reqcommon.IsEventStream(headers.Get(reqcommon.HeaderContentType))

				for _, field := range [...]struct {
					name   string
					tokens *int
				}{
					{prefillInputTokensHeader, counts.inputTokens},
					{prefillCachedTokensHeader, counts.cachedTokens},
					{prefillCacheWriteTokensHeader, counts.cacheWriteTokens},
				} {
					// Only the prefiller's reported counts belong in these headers.
					headers.Del(field.name)
					if streamingSuccess && field.tokens != nil {
						headers.Set(field.name, strconv.Itoa(*field.tokens))
					}
				}
				next(status)
			}
		},
	})
}

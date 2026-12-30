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
	"fmt"
	"regexp"
	"strings"
)

// HTTPPathAllowlist restricts passthrough to client APIs and explicit operator
// extensions. Its zero value allows the built-in routes.
type HTTPPathAllowlist struct {
	extra map[string]struct{}
}

// NewHTTPPathAllowlist accepts exact paths, without a query or a wildcard.
func NewHTTPPathAllowlist(paths []string) (HTTPPathAllowlist, error) {
	var list HTTPPathAllowlist
	if len(paths) == 0 {
		return list, nil
	}
	list.extra = make(map[string]struct{}, len(paths))
	for _, path := range paths {
		if len(path) > 1024 || !IsLiteralHTTPPath(path) {
			return HTTPPathAllowlist{}, fmt.Errorf("invalid client HTTP path %q: expected a literal absolute path of at most 1024 bytes", path)
		}
		list.extra[path] = struct{}{}
	}
	return list, nil
}

var literalPath = regexp.MustCompile(`^(/|(/[A-Za-z0-9._~!$&'()+,;=:@-]+)+/?)$`)

// IsLiteralHTTPPath rejects ambiguous paths before parser suffix matching.
// Both callers check the escaped path without the query.
func IsLiteralHTTPPath(path string) bool {
	return literalPath.MatchString(path) && !strings.Contains(path, "/./") && !strings.Contains(path, "/../") &&
		!strings.HasSuffix(path, "/.") && !strings.HasSuffix(path, "/..")
}

// Keep resource IDs to a single segment, except model IDs, which can contain
// slashes (Qwen/Qwen3-0.6B). The suffixes name the supported operations for
// each resource, not arbitrary paths below a prefix.
const resourceID = `[A-Za-z0-9_~-][A-Za-z0-9._~-]*`

var clientResource = regexp.MustCompile(`^/v1/(` + strings.Join([]string{
	`models/` + resourceID + `(/` + resourceID + `)*`,
	`requests/` + resourceID,
	`(videos|files)/` + resourceID + `(/content)?`,
	`responses/` + resourceID + `(/(input_items|cancel))?`,
	`conversations/` + resourceID + `(/items(/` + resourceID + `)?)?`,
	`chat/completions/` + resourceID + `(/messages)?`,
	`messages/batches/` + resourceID + `(/(results|cancel))?`,
}, "|") + `)$`)

// Allows reports whether the escaped path, excluding its query, is a client
// route. Payload-agnostic EPP deployments have no parser claims to rely on.
func (a HTTPPathAllowlist) Allows(path string) bool {
	if _, ok := a.extra[path]; ok {
		return true
	}
	switch strings.TrimSuffix(path, "/") {
	case PathChatCompletions, PathCompletions, PathResponses, PathMessages,
		PathVLLMGenerate, PathSGLangGenerate, PathConversations, PathModels,
		PathEmbeddings, PathAudioSpeech, PathAudioGenerate, PathAudioTranscriptions,
		PathAudioTranslations, PathImagesGenerations, PathImagesEdits, PathVideos, PathVideosSync,
		PathChatCompletions + "/render", PathCompletions + "/render", PathMessages + "/render",
		PathMessages + "/count_tokens", PathMessages + "/batches",
		"/v1/files", "/v1/decisions", "/v1/systemone", "/v1/realtime",
		"/rerank", "/v1/rerank", "/v2/rerank", "/score", "/v1/score", "/pooling", "/classify", "/v1/classify",
		"/health", "/healthz", "/readyz", "/openai/v1/models":
		return true
	}
	return clientResource.MatchString(path)
}

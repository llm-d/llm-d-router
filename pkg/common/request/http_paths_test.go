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
	"testing"

	"github.com/stretchr/testify/require"
)

func TestHTTPPathAllowlist(t *testing.T) {
	list, err := NewHTTPPathAllowlist([]string{"/v1/example"})
	require.NoError(t, err)
	for _, tt := range []struct {
		name string
		path string
		want bool
	}{
		{name: "inference", path: PathChatCompletions, want: true},
		{name: "system_one", path: "/v1/systemone", want: true},
		{name: "render", path: "/v1/messages/render", want: true},
		{name: "video_status", path: "/v1/videos/job-1", want: true},
		{name: "video_content", path: "/v1/videos/job-1/content", want: true},
		{name: "video_unknown_action", path: "/v1/videos/job-1/other"},
		{name: "rerank", path: "/rerank", want: true},
		{name: "rerank_v1", path: "/v1/rerank", want: true},
		{name: "rerank_v2", path: "/v2/rerank", want: true},
		{name: "score", path: "/score", want: true},
		{name: "score_v1", path: "/v1/score", want: true},
		{name: "pooling", path: "/pooling", want: true},
		{name: "classify", path: "/classify", want: true},
		{name: "classify_v1", path: "/v1/classify", want: true},
		{name: "rerank_nested", path: "/v1/rerank/other"},
		{name: "unrelated", path: "/v1/other"},
		{name: "probe", path: "/health_generate"},
		{name: "extension", path: "/v1/example", want: true},
		{name: "extension_suffix", path: "/v1/example/"},
		{name: "nested_extension", path: "/v1/example/other"},
		{name: "dot_segment", path: "/v1/videos/../content"},
		{name: "escaped_id", path: "/v1/videos/a%2Fb"},
		{name: "model_id", path: "/v1/models/gpt-4.1", want: true},
		{name: "model_id_with_slash", path: "/v1/models/Qwen/Qwen3-0.6B", want: true},
		{name: "model_id_with_two_slashes", path: "/v1/models/org/name/adapter", want: true},
		{name: "model_id_dot_segment", path: "/v1/models/Qwen/../Qwen3-0.6B"},
		{name: "model_id_empty_segment", path: "/v1/models/Qwen//Qwen3-0.6B"},
		{name: "model_id_escaped_slash", path: "/v1/models/Qwen%2FQwen3-0.6B"},
		{name: "request_id_with_slash", path: "/v1/requests/a/b"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			require.Equal(t, tt.want, list.Allows(tt.path))
		})
	}
}

func TestHTTPPathAllowlistInvalidExtensions(t *testing.T) {
	for _, path := range []string{"", "relative", "/v1/*", "/../x", "/x/.", "/a//b", "/a%2fb", "/x?q=1", "/x#fragment"} {
		_, err := NewHTTPPathAllowlist([]string{path})
		require.Error(t, err, "path %q", path)
	}
}

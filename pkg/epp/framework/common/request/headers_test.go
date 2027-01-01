/*
Copyright 2025 The Kubernetes Authors.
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

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

func TestGetRequestPath(t *testing.T) {
	tests := []struct {
		name    string
		headers map[string]string
		want    string
	}{
		{
			name:    "primary path header",
			headers: map[string]string{":path": "/foo"},
			want:    "/foo",
		},
		{
			name:    "x-original-path header",
			headers: map[string]string{"x-original-path": "/bar"},
			want:    "/bar",
		},
		{
			name:    "x-forwarded-path header",
			headers: map[string]string{"x-forwarded-path": "/baz"},
			want:    "/baz",
		},
		{
			name:    "query parameters stripped from :path",
			headers: map[string]string{":path": "/v1/messages?beta=true"},
			want:    "/v1/messages",
		},
		{
			name:    "query parameters stripped from x-original-path",
			headers: map[string]string{"x-original-path": "/v1/messages?foo=bar&baz=1"},
			want:    "/v1/messages",
		},
		{
			name:    "query parameters stripped from x-forwarded-path",
			headers: map[string]string{"x-forwarded-path": "/v1/chat/completions?stream=true"},
			want:    "/v1/chat/completions",
		},
		{
			name:    "fallback to completions",
			headers: map[string]string{},
			want:    "/v1/completions",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := GetRequestPath(tt.headers); got != tt.want {
				t.Errorf("GetRequestPath() = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestMatchPathSuffix(t *testing.T) {
	tests := []struct {
		name   string
		path   string
		suffix string
		want   bool
	}{
		{
			name:   "exact match",
			path:   "chat/completions",
			suffix: "chat/completions",
			want:   true,
		},
		{
			name:   "custom method suffix is its own boundary",
			path:   "/v1/projects/p/locations/l/endpoints/e:predict",
			suffix: ":predict",
			want:   true,
		},
		{
			name:   "custom method suffix does not match a longer method",
			path:   "/v1/projects/p/locations/l/endpoints/e:streamRawPredict",
			suffix: ":rawPredict",
			want:   false,
		},
		{
			name:   "custom method suffix needs the colon",
			path:   "/v1/projects/p/locations/l/endpoints/epredict",
			suffix: ":predict",
			want:   false,
		},
		{
			name:   "exact match with leading slash in path",
			path:   "/chat/completions",
			suffix: "chat/completions",
			want:   true,
		},
		{
			name:   "exact match with leading slash in suffix",
			path:   "chat/completions",
			suffix: "/chat/completions",
			want:   true,
		},
		{
			name:   "exact match with leading slash in both",
			path:   "/chat/completions",
			suffix: "/chat/completions",
			want:   true,
		},
		{
			name:   "suffix match with slash boundary",
			path:   "/v1/chat/completions",
			suffix: "chat/completions",
			want:   true,
		},
		{
			name:   "suffix match with dot boundary (gRPC)",
			path:   "/google.cloud.aiplatform.v1beta1.PredictionService/ChatCompletions",
			suffix: "PredictionService/ChatCompletions",
			want:   true,
		},
		{
			name:   "no match",
			path:   "/v1/chat/completions",
			suffix: "embeddings",
			want:   false,
		},
		{
			name:   "trailing slash in path",
			path:   "/v1/chat/completions/",
			suffix: "chat/completions",
			want:   true,
		},
		{
			name:   "trailing slash in suffix",
			path:   "/v1/chat/completions",
			suffix: "chat/completions/",
			want:   true,
		},
		{
			name:   "no_boundary_underscore",
			path:   "/vertex_generate",
			suffix: "generate",
			want:   false,
		},
		{
			name:   "no_boundary_health_generate",
			path:   "/health_generate",
			suffix: "generate",
			want:   false,
		},
		{
			name:   "no_boundary_word_prefix",
			path:   "/regenerate",
			suffix: "generate",
			want:   false,
		},
		{
			name:   "empty_suffix_does_not_match",
			path:   "/generate",
			suffix: "",
			want:   false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := MatchPathSuffix(tt.path, tt.suffix); got != tt.want {
				t.Errorf("MatchPathSuffix(%q, %q) = %v, want %v", tt.path, tt.suffix, got, tt.want)
			}
		})
	}
}

func TestHeaderValue(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name    string
		headers map[string]string
		key     string
		want    string
		wantOK  bool
	}{
		{
			name:   "nil_map",
			key:    reqcommon.HeaderContentType,
			wantOK: false,
		},
		{
			name:    "empty_map",
			headers: map[string]string{},
			key:     reqcommon.HeaderContentType,
			wantOK:  false,
		},
		{
			name:    "exact_case_hit",
			headers: map[string]string{":status": "200", reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream},
			key:     reqcommon.HeaderContentType,
			want:    reqcommon.MediaTypeEventStream,
			wantOK:  true,
		},
		{
			name:    "exact_case_empty_value",
			headers: map[string]string{reqcommon.HeaderContentType: ""},
			key:     reqcommon.HeaderContentType,
			want:    "",
			wantOK:  true,
		},
		{
			name:    "case_insensitive_hit",
			headers: map[string]string{"Content-Type": "application/json"},
			key:     reqcommon.HeaderContentType,
			want:    "application/json",
			wantOK:  true,
		},
		{
			name:    "exact_case_wins_over_mixed_case",
			headers: map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream, "Content-Type": "application/json"},
			key:     reqcommon.HeaderContentType,
			want:    reqcommon.MediaTypeEventStream,
			wantOK:  true,
		},
		{
			name:    "exact_case_empty_wins_over_mixed_case",
			headers: map[string]string{reqcommon.HeaderContentType: "", "Content-Type": "application/json"},
			key:     reqcommon.HeaderContentType,
			want:    "",
			wantOK:  true,
		},
		{
			name:    "missing_key",
			headers: map[string]string{":status": "200", "server": "uvicorn"},
			key:     reqcommon.HeaderContentType,
			wantOK:  false,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			// Repeat to catch non-deterministic map iteration if the exact-case lookup is bypassed.
			for range 64 {
				got, ok := HeaderValue(tc.headers, tc.key)
				if got != tc.want || ok != tc.wantOK {
					t.Fatalf("HeaderValue(%q) = (%q, %v), want (%q, %v)", tc.key, got, ok, tc.want, tc.wantOK)
				}
			}
		})
	}
}

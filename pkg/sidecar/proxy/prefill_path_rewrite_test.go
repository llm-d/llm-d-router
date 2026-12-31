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
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

const (
	vertexEndpoint = "/v1/projects/1/locations/us-central1/endpoints/1"
	vertexChat     = vertexEndpoint + "/chat/completions"
)

func TestPrefillerProxyHandler_PathRewrites(t *testing.T) {
	chatExact := PathRewrite{Type: PathMatchExact, From: "/v1/chat/completions", To: vertexChat}
	v1Prefix := PathRewrite{Type: PathMatchPrefix, From: "/v1", To: vertexEndpoint}
	// apiPrefix also matches /v1/chat/completions but rewrites it to another
	// path than chatExact does, so the rule-order rows depend on the order.
	apiPrefix := PathRewrite{Type: PathMatchPrefix, From: "/v1", To: "/api/v1"}

	tests := []struct {
		name       string
		rules      []PathRewrite
		requestURI string
		wantURI    string
	}{
		{"exact_replaces_the_path", []PathRewrite{chatExact}, "/v1/chat/completions", vertexChat},
		{"query_string_kept", []PathRewrite{chatExact}, "/v1/chat/completions?stream=false", vertexChat + "?stream=false"},
		{"exact_does_not_match_a_longer_path", []PathRewrite{chatExact}, "/v1/chat/completions/x", "/v1/chat/completions/x"},
		{"exact_does_not_match_a_trailing_slash", []PathRewrite{chatExact}, "/v1/chat/completions/", "/v1/chat/completions/"},
		{"type_is_case_insensitive", []PathRewrite{{Type: "exact", From: "/v1/chat/completions", To: vertexChat}}, "/v1/chat/completions", vertexChat},
		{"prefix_replaces_the_prefix", []PathRewrite{v1Prefix}, "/v1/completions", vertexEndpoint + "/completions"},
		{"prefix_matches_the_prefix_itself", []PathRewrite{v1Prefix}, "/v1", vertexEndpoint},
		{"prefix_matches_whole_path_elements_only", []PathRewrite{v1Prefix}, "/v10/completions", "/v10/completions"},
		{"prefix_ignores_trailing_slashes", []PathRewrite{{Type: PathMatchPrefix, From: "/v1/", To: vertexEndpoint + "/"}}, "/v1/messages", vertexEndpoint + "/messages"},
		{"root_prefix_matches_every_path", []PathRewrite{{Type: PathMatchPrefix, From: "/", To: "/api"}}, "/generate", "/api/generate"},
		{"first_match_wins", []PathRewrite{chatExact, apiPrefix}, "/v1/chat/completions", vertexChat},
		{"later_rule_applies_when_earlier_ones_miss", []PathRewrite{chatExact, apiPrefix}, "/v1/messages", "/api/v1/messages"},
		{"shadowed_rule_never_applies", []PathRewrite{apiPrefix, chatExact}, "/v1/chat/completions", "/api/v1/chat/completions"},
		{"no_match_keeps_the_path", []PathRewrite{chatExact, v1Prefix}, "/generate", "/generate"},
		{"no_rules_keep_the_path", nil, "/v1/chat/completions", "/v1/chat/completions"},
		// From and To are decoded paths.
		{"from_matches_the_decoded_path", []PathRewrite{{Type: PathMatchExact, From: "/v1/a/b", To: "/c"}}, "/v1/a%2Fb", "/c"},
		{"to_is_escaped_when_sent", []PathRewrite{{Type: PathMatchExact, From: "/v1/chat/completions", To: "/v1/a b"}}, "/v1/chat/completions", "/v1/a%20b"},
		{"colon_in_to_sent_as_is", []PathRewrite{{Type: PathMatchExact, From: "/v1/predict", To: vertexEndpoint + ":rawPredict"}}, "/v1/predict", vertexEndpoint + ":rawPredict"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var gotURI string
			backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				gotURI = r.URL.RequestURI()
				_, _ = io.Copy(io.Discard, r.Body)
				w.WriteHeader(http.StatusOK)
			}))
			defer backend.Close()

			s := NewProxy(Config{PrefillerPathRewrites: tt.rules})
			s.logger = log.Log
			h, err := s.prefillerProxyHandler(strings.TrimPrefix(backend.URL, "http://"))
			require.NoError(t, err)

			req := httptest.NewRequest(http.MethodPost, tt.requestURI, strings.NewReader(`{}`))
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)

			require.Equal(t, http.StatusOK, rec.Code)
			require.Equal(t, tt.wantURI, gotURI, "prefill request URI")
			require.Equal(t, tt.requestURI, req.URL.RequestURI(), "caller's request was modified")
		})
	}
}

func TestParsePathRewrite(t *testing.T) {
	tests := []struct {
		name    string
		in      string
		want    PathRewrite
		wantErr bool
	}{
		{"exact", "exact:/v1/chat/completions=" + vertexChat, PathRewrite{Type: "exact", From: "/v1/chat/completions", To: vertexChat}, false},
		{"prefix", "prefix:/v1=" + vertexEndpoint, PathRewrite{Type: "prefix", From: "/v1", To: vertexEndpoint}, false},
		{"to_splits_at_the_first_equals", "exact:/a=/b=c", PathRewrite{Type: "exact", From: "/a", To: "/b=c"}, false},
		{"colon_in_to_kept", "exact:/v1/predict=" + vertexEndpoint + ":rawPredict", PathRewrite{Type: "exact", From: "/v1/predict", To: vertexEndpoint + ":rawPredict"}, false},
		{"missing_type", "/v1/chat/completions=" + vertexChat, PathRewrite{}, true},
		{"missing_equals", "exact:/v1/chat/completions", PathRewrite{}, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parsePathRewrite(tt.in)
			if tt.wantErr {
				require.Error(t, err)
				return
			}
			require.NoError(t, err)
			require.Equal(t, tt.want, got)
		})
	}
}

func TestValidatePathRewrites(t *testing.T) {
	tests := []struct {
		name    string
		rules   []PathRewrite
		wantErr string
	}{
		{"none", nil, ""},
		{"exact_then_prefix", []PathRewrite{{PathMatchExact, "/v1/chat/completions", vertexChat}, {PathMatchPrefix, "/v1", vertexEndpoint}}, ""},
		{"type_is_case_insensitive", []PathRewrite{{"prefix", "/v1", vertexEndpoint}}, ""},
		// A rule an earlier one shadows is accepted; it never applies.
		{"shadowed_rule_accepted", []PathRewrite{{PathMatchPrefix, "/v1", vertexEndpoint}, {PathMatchExact, "/v1/chat/completions", vertexChat}}, ""},
		{"colon_accepted", []PathRewrite{{PathMatchExact, "/v1/predict", vertexEndpoint + ":rawPredict"}}, ""},
		{"unknown_type", []PathRewrite{{"regex", "/v1", vertexEndpoint}}, "type must be"},
		{"missing_type", []PathRewrite{{"", "/v1", vertexEndpoint}}, "type must be"},
		{"relative_from", []PathRewrite{{PathMatchExact, "v1/chat/completions", vertexChat}}, "must start with"},
		{"relative_to", []PathRewrite{{PathMatchExact, "/v1/chat/completions", "chat"}}, "must start with"},
		{"question_mark_in_from", []PathRewrite{{PathMatchExact, "/v1/chat/completions?stream=true", vertexChat}}, "must not contain"},
		{"question_mark_in_to", []PathRewrite{{PathMatchExact, "/v1/predict", vertexEndpoint + ":predict?alt=json"}}, "must not contain"},
		{"hash_in_from", []PathRewrite{{PathMatchPrefix, "/v1#x", vertexEndpoint}}, "must not contain"},
		{"hash_in_to", []PathRewrite{{PathMatchPrefix, "/v1", vertexEndpoint + "#x"}}, "must not contain"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := validatePathRewrites(tt.rules)
			if tt.wantErr == "" {
				require.NoError(t, err)
				return
			}
			require.ErrorContains(t, err, tt.wantErr)
		})
	}
}

func TestPrefillerPathRewriteFlags(t *testing.T) {
	opts, fs := newTestOptions(t)
	require.NoError(t, fs.Parse([]string{
		"--" + prefillerPathRewrite + "=exact:/v1/chat/completions=" + vertexChat,
		"--" + prefillerPathRewrite + "=prefix:/v1=" + vertexEndpoint,
	}))
	require.NoError(t, opts.Complete())
	require.NoError(t, opts.Validate())
	require.Equal(t, []PathRewrite{
		{Type: "exact", From: "/v1/chat/completions", To: vertexChat},
		{Type: "prefix", From: "/v1", To: vertexEndpoint},
	}, opts.PrefillerPathRewrites)
}

func TestPrefillerPathRewriteFlagsInvalid(t *testing.T) {
	t.Run("malformed", func(t *testing.T) {
		opts, fs := newTestOptions(t)
		require.NoError(t, fs.Parse([]string{"--" + prefillerPathRewrite + "=/v1/chat/completions"}))
		require.ErrorContains(t, opts.Complete(), prefillerPathRewrite)
	})
	t.Run("unknown_type", func(t *testing.T) {
		opts, fs := newTestOptions(t)
		require.NoError(t, fs.Parse([]string{"--" + prefillerPathRewrite + "=regex:/v1=/x"}))
		require.NoError(t, opts.Complete())
		require.ErrorContains(t, opts.Validate(), "type must be")
	})
}

func TestPrefillerPathRewritesYAML(t *testing.T) {
	opts, fs := newTestOptions(t)
	yaml := "{prefiller-path-rewrites: [{type: Exact, from: /v1/chat/completions, to: " + vertexChat + "}]}"
	setFlag(t, fs, inlineConfiguration, &yaml)
	require.NoError(t, fs.Parse(nil))
	require.NoError(t, opts.Complete())
	require.NoError(t, opts.Validate())
	require.Equal(t, []PathRewrite{{Type: PathMatchExact, From: "/v1/chat/completions", To: vertexChat}}, opts.PrefillerPathRewrites)
}

func TestPrefillerPathRewriteFlagBeatsYAML(t *testing.T) {
	opts, fs := newTestOptions(t)
	yaml := "{prefiller-path-rewrites: [{type: Prefix, from: /v1, to: /yaml}]}"
	setFlag(t, fs, inlineConfiguration, &yaml)
	require.NoError(t, fs.Parse([]string{"--" + prefillerPathRewrite + "=exact:/v1/chat/completions=" + vertexChat}))
	require.NoError(t, opts.Complete())
	require.Equal(t, []PathRewrite{{Type: "exact", From: "/v1/chat/completions", To: vertexChat}}, opts.PrefillerPathRewrites)
}

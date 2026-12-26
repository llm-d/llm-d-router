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

package parsing

import (
	"context"
	"strings"
	"testing"

	"github.com/go-logr/logr"
	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/passthrough"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanggrpc"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanghttp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vertexai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmgrpc"
	pb "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmgrpc/api/gen"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmhttp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllminference"
)

// testParser is a simple mock parser for testing routing logic.
type testParser struct {
	name     string
	paths    []string
	segments []string
}

func (tp *testParser) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: tp.name, Name: tp.name}
}
func (tp *testParser) Claims() fwkrh.Claims {
	return fwkrh.Claims{
		Paths:        tp.paths,
		PathSegments: tp.segments,
		Protocols:    nil,
	}
}
func (tp *testParser) ParseRequest(ctx context.Context, body []byte, headers map[string]string) (*fwkrh.ParseResult, error) {
	return nil, nil //nolint:nilnil
}
func (tp *testParser) ParseResponse(ctx context.Context, body []byte, headers map[string]string, endofStream bool) (*fwkrh.ParsedResponse, error) {
	return nil, nil //nolint:nilnil
}

func TestParserRegistry(t *testing.T) {
	openai := &testParser{name: "openai", paths: []string{"v1/chat/completions", "v1/completions"}}
	anthropic := &testParser{name: "anthropic", paths: []string{"v1/messages"}}
	vertex := &testParser{name: "vertex", paths: []string{"PredictionService/ChatCompletions"}}
	registry := NewParserRegistry([]fwkrh.Parser{openai, anthropic, vertex}, logr.Discard())

	tests := []struct {
		name        string
		requestPath string
		wantParser  string
		expectError bool
	}{
		{
			name:        "exact match openai chat completions",
			requestPath: "/v1/chat/completions",
			wantParser:  "openai",
		},
		{
			name:        "exact match anthropic messages",
			requestPath: "/v1/messages",
			wantParser:  "anthropic",
		},
		{
			name:        "suffix match vertex chat completions",
			requestPath: "/google.cloud.aiplatform.v1beta1.PredictionService/ChatCompletions",
			wantParser:  "vertex",
		},
		{
			name:        "suffix match vertex chat completions different version",
			requestPath: "/google.cloud.aiplatform.v1.PredictionService/ChatCompletions",
			wantParser:  "vertex",
		},
		{
			name:        "path with trailing slash normalize match",
			requestPath: "/v1/messages/",
			wantParser:  "anthropic",
		},
		{
			name:        "no suffix match returns error",
			requestPath: "/unknown/path",
			expectError: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parser, err := registry.Resolve(tt.requestPath)
			if (err != nil) != tt.expectError {
				t.Errorf("Resolve(%q) error = %v, expectError %v", tt.requestPath, err, tt.expectError)
				return
			}
			if tt.expectError {
				return
			}
			if parser.TypedName().Name != tt.wantParser {
				t.Errorf("Resolve(%q) resolved parser = %q, want %q", tt.requestPath, parser.TypedName().Name, tt.wantParser)
			}
		})
	}
}

func TestParserRegistryVideoPaths(t *testing.T) {
	registry := NewParserRegistry([]fwkrh.Parser{
		openai.NewOpenAIParser(),
		anthropic.NewAnthropicParser(),
		vllmhttp.NewVllmHTTPParser(),
		passthrough.NewPassthroughParser(),
	}, logr.Discard())
	for _, tc := range []struct {
		path, want string
	}{
		{"/v1/videos", openai.OpenAIParserType},
		{"/v1/videos/sync", openai.OpenAIParserType},
		{"/openai/v1/videos", openai.OpenAIParserType},
		{"/v1/videos/", openai.OpenAIParserType},
		{"/v1/images/edits", openai.OpenAIParserType},
		{"/v1/audio/transcriptions", openai.OpenAIParserType},
		{"/v1/audio/translations", openai.OpenAIParserType},
		{"/openai/v1/audio/transcriptions", openai.OpenAIParserType},
		{"/v1/messages", anthropic.AnthropicParserType},
		{"/inference/v1/generate", vllmhttp.VllmHTTPParserType},
		{"/v1/videos/video-123/content", passthrough.PassthroughParserType},
	} {
		t.Run(tc.path, func(t *testing.T) {
			parser, err := registry.Resolve(tc.path)
			if err != nil {
				t.Fatal(err)
			}
			if got := parser.TypedName().Type; got != tc.want {
				t.Errorf("Resolve(%q) = %q, want %q", tc.path, got, tc.want)
			}
		})
	}
}

func TestParserRegistryPriority(t *testing.T) {
	// Both plugins claim `v1/chat/completions`
	openai := &testParser{name: "openai", paths: []string{"v1/chat/completions"}}
	custom := &testParser{name: "custom", paths: []string{"v1/chat/completions"}}

	// 1. OpenAI configured first
	registry1 := NewParserRegistry([]fwkrh.Parser{openai, custom}, logr.Discard())
	parser1, err := registry1.Resolve("/v1/chat/completions")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if parser1.TypedName().Name != "openai" {
		t.Errorf("expected openai to take precedence, got %s", parser1.TypedName().Name)
	}

	// 2. Custom configured first
	registry2 := NewParserRegistry([]fwkrh.Parser{custom, openai}, logr.Discard())
	parser2, err := registry2.Resolve("/v1/chat/completions")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if parser2.TypedName().Name != "custom" {
		t.Errorf("expected custom to take precedence, got %s", parser2.TypedName().Name)
	}
}

func TestParserRegistryWithPassthrough(t *testing.T) {
	openai := &testParser{name: "openai", paths: []string{"v1/chat/completions", "v1/completions"}}
	passthrough := &testParser{name: "passthrough", paths: nil}
	registry := NewParserRegistry([]fwkrh.Parser{openai, passthrough}, logr.Discard())

	tests := []struct {
		name        string
		requestPath string
		wantParser  string
		expectError bool
	}{
		{
			name:        "specific match wins over passthrough",
			requestPath: "/v1/completions",
			wantParser:  "openai",
		},
		{
			name:        "passthrough match",
			requestPath: "/unknown/path",
			wantParser:  "passthrough",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parser, err := registry.Resolve(tt.requestPath)
			if (err != nil) != tt.expectError {
				t.Errorf("Resolve(%q) error = %v, expectError %v", tt.requestPath, err, tt.expectError)
				return
			}
			if tt.expectError {
				return
			}
			if parser.TypedName().Name != tt.wantParser {
				t.Errorf("Resolve(%q) resolved parser = %q, want %q", tt.requestPath, parser.TypedName().Name, tt.wantParser)
			}
		})
	}
}

func TestParserRegistryLongestSuffixWins(t *testing.T) {
	sglang := &testParser{name: "sglang", paths: []string{"generate"}}
	vllm := &testParser{name: "vllm", paths: []string{"inference/v1/generate"}}

	// SGLang registered first — vLLM must still win on /inference/v1/generate.
	registry := NewParserRegistry([]fwkrh.Parser{sglang, vllm}, logr.Discard())

	tests := []struct {
		name        string
		requestPath string
		wantParser  string
	}{
		{
			name:        "longer suffix wins regardless of registration order",
			requestPath: "/inference/v1/generate",
			wantParser:  "vllm",
		},
		{
			name:        "short suffix still matches its own path",
			requestPath: "/generate",
			wantParser:  "sglang",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parser, err := registry.Resolve(tt.requestPath)
			if err != nil {
				t.Fatalf("Resolve(%q) unexpected error: %v", tt.requestPath, err)
			}
			if parser.TypedName().Name != tt.wantParser {
				t.Errorf("Resolve(%q) = %q, want %q", tt.requestPath, parser.TypedName().Name, tt.wantParser)
			}
		})
	}
}

func TestParserRegistryDuplicateTypes(t *testing.T) {
	p1 := &testParser{name: "openai", paths: []string{"v1/chat/completions"}}
	p2 := &testParser{name: "openai", paths: []string{"v1/completions"}}

	registry := NewParserRegistry([]fwkrh.Parser{p1, p2}, logr.Discard())
	parsers := registry.Parsers()
	if len(parsers) != 1 {
		t.Errorf("expected 1 parser after skipping duplicate type, got %d", len(parsers))
	}
	if parsers[0] != p1 {
		t.Errorf("expected first parser to be kept, got %v", parsers[0])
	}

	_, err := registry.Resolve("/v1/completions")
	if err == nil {
		t.Error("expected error resolving path for skipped parser type, but succeeded")
	}
}

func TestParserRegistrySGLangHTTPPaths(t *testing.T) {
	registry := NewParserRegistry([]fwkrh.Parser{
		openai.NewOpenAIParser(),
		anthropic.NewAnthropicParser(),
		sglanghttp.NewSGLangHTTPParser(),
		passthrough.NewPassthroughParser(),
	}, logr.Discard())

	for _, tc := range []struct {
		name string
		path string
		want string
	}{
		{name: "generate", path: "/generate", want: sglanghttp.SGLangHTTPParserType},
		{name: "generate_trailing_slash", path: "/generate/", want: sglanghttp.SGLangHTTPParserType},
		{name: "prefixed_generate", path: "/proxy/generate", want: sglanghttp.SGLangHTTPParserType},
		{name: "vertex_generate_falls_through", path: "/vertex_generate", want: passthrough.PassthroughParserType},
		{name: "health_generate_falls_through", path: "/health_generate", want: passthrough.PassthroughParserType},
		{name: "regenerate_falls_through", path: "/regenerate", want: passthrough.PassthroughParserType},
		{name: "openai_audio_generate_wins", path: "/v1/audio/generate", want: openai.OpenAIParserType},
	} {
		t.Run(tc.name, func(t *testing.T) {
			parser, err := registry.Resolve(tc.path)
			if err != nil {
				t.Fatalf("Resolve(%q) error = %v", tc.path, err)
			}
			if got := parser.TypedName().Type; got != tc.want {
				t.Errorf("Resolve(%q) = %q, want %q", tc.path, got, tc.want)
			}
		})
	}
}

// The parser lists are the ones that the Helm charts render for gRPC pools.
func TestParserRegistryAllowsGRPCMethod(t *testing.T) {
	vllmRegistry := NewParserRegistry([]fwkrh.Parser{
		vllminference.NewVllmInferenceParser(), vllmgrpc.NewVllmGRPCParser(), passthrough.NewPassthroughParser(),
	}, logr.Discard())
	sglangRegistry := NewParserRegistry([]fwkrh.Parser{
		sglanggrpc.NewSGLangGRPCParser(), passthrough.NewPassthroughParser(),
	}, logr.Discard())
	extended := NewParserRegistry([]fwkrh.Parser{
		vllminference.NewVllmInferenceParser(), passthrough.NewPassthroughParser(),
	}, logr.Discard())
	methods, err := reqcommon.NewGRPCMethodAllowlist([]string{"/vllm.Control/GetModelInfo"})
	require.NoError(t, err)
	extended.SetGRPCMethodAllowlist(methods)

	tests := []struct {
		name     string
		registry *ParserRegistry
		path     string
		want     bool
	}{
		{name: "vllm_generate_is_claimed", registry: vllmRegistry, path: "/vllm.Inference/Generate", want: true},
		{name: "vllm_generate_stream_is_claimed", registry: vllmRegistry, path: "/vllm.Inference/GenerateStream", want: true},
		{name: "vllm_health_check_is_listed", registry: vllmRegistry, path: "/grpc.health.v1.Health/Check", want: true},
		{name: "vllm_engine_generate_is_claimed", registry: vllmRegistry, path: pb.VllmEngine_Generate_FullMethodName, want: true},
		{name: "vllm_engine_health_check_is_listed", registry: vllmRegistry, path: pb.VllmEngine_HealthCheck_FullMethodName, want: true},
		{name: "vllm_engine_abort_is_denied", registry: vllmRegistry, path: pb.VllmEngine_Abort_FullMethodName, want: false},
		{name: "vllm_control_shutdown_is_denied", registry: vllmRegistry, path: "/vllm.Control/Shutdown", want: false},
		{name: "vllm_control_load_lora_is_denied", registry: vllmRegistry, path: "/vllm.Control/LoadLora", want: false},
		{name: "vllm_control_get_model_info_is_denied_by_default", registry: vllmRegistry, path: "/vllm.Control/GetModelInfo", want: false},
		{name: "sglang_generate_is_claimed", registry: sglangRegistry, path: "/sglang.api.v1.SglangService/Generate", want: true},
		{name: "sglang_health_check_is_listed", registry: sglangRegistry, path: "/sglang.api.v1.SglangService/HealthCheck", want: true},
		{name: "sglang_abort_is_denied", registry: sglangRegistry, path: "/sglang.api.v1.SglangService/Abort", want: false},
		{name: "configured_method_is_allowed", registry: extended, path: "/vllm.Control/GetModelInfo", want: true},
		{name: "configured_list_denies_other_methods", registry: extended, path: "/vllm.Control/Shutdown", want: false},
		{name: "nil_registry_denies", registry: nil, path: "/grpc.health.v1.Health/Check", want: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			require.Equal(t, tt.want, tt.registry.AllowsGRPCMethod(tt.path))
		})
	}
}

func TestParserRegistryPathSegments(t *testing.T) {
	// The segment parser is registered last, and its segment is shorter than every
	// suffix below: neither order nor length may decide the result.
	openai := &testParser{name: "openai", paths: []string{"v1/chat/completions", "v1/completions", "v1/embeddings"}}
	vertex := &testParser{name: "vertex", paths: []string{"predict"}, segments: []string{"invoke"}}
	passthrough := &testParser{name: "passthrough"}
	registry := NewParserRegistry([]fwkrh.Parser{openai, vertex, passthrough}, logr.Discard())

	const endpoint = "/v1/projects/p/locations/l/endpoints/e"
	tests := []struct {
		name        string
		requestPath string
		wantParser  string
	}{
		{"segment followed by a container path", endpoint + "/invoke/predict", "vertex"},
		{"segment beats a longer suffix claim", endpoint + "/invoke/v1/completions", "vertex"},
		{"segment beats an exact suffix claim", endpoint + "/invoke/v1/chat/completions", "vertex"},
		{"segment under a deployed model", endpoint + "/deployedModels/1/invoke/v2/models/m:infer", "vertex"},
		{"segment with a query string", endpoint + "/invoke/generate?alt=sse", "vertex"},
		{"segment with nothing after it", endpoint + "/invoke", "passthrough"},
		{"segment with only a trailing slash", endpoint + "/invoke/", "passthrough"},
		{"segment as part of a longer name", endpoint + "/reinvoke/x", "passthrough"},
		{"suffix claims are unaffected", "/v1/chat/completions", "openai"},
		{"suffix claim on the segment parser", endpoint + "/predict", "vertex"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parser, err := registry.Resolve(tt.requestPath)
			require.NoError(t, err)
			require.Equal(t, tt.wantParser, parser.TypedName().Name, "Resolve(%q)", tt.requestPath)
		})
	}

	t.Run("a segment-only parser is not a fallback", func(t *testing.T) {
		r := NewParserRegistry([]fwkrh.Parser{&testParser{name: "seg", segments: []string{"invoke"}}, openai}, logr.Discard())
		parser, err := r.Resolve("/v1/chat/completions")
		require.NoError(t, err)
		require.Equal(t, "openai", parser.TypedName().Name)
		_, err = r.Resolve("/unclaimed")
		require.Error(t, err)
	})

	t.Run("segment claims authorize HTTP paths", func(t *testing.T) {
		require.True(t, registry.AllowsHTTPPath(endpoint+"/invoke/predict"))
		require.False(t, registry.AllowsHTTPPath(endpoint+"/invoke"))
	})

	t.Run("earliest matching segment wins across parsers", func(t *testing.T) {
		a := &testParser{name: "a", segments: []string{"models"}}
		b := &testParser{name: "b", segments: []string{"invoke"}}
		r := NewParserRegistry([]fwkrh.Parser{a, b}, logr.Discard())
		parser, err := r.Resolve("/x/invoke/v1/models/m")
		require.NoError(t, err)
		require.Equal(t, "b", parser.TypedName().Name)
	})
}

func TestParserRegistryClaimWarnings(t *testing.T) {
	newRegistry := func(parsers ...fwkrh.Parser) []string {
		var logs []string
		logger := funcr.New(func(prefix, args string) { logs = append(logs, args) }, funcr.Options{})
		NewParserRegistry(parsers, logger)
		return logs
	}
	contains := func(logs []string, substr string) bool {
		for _, l := range logs {
			if strings.Contains(l, substr) {
				return true
			}
		}
		return false
	}

	t.Run("identical suffix claims across parsers", func(t *testing.T) {
		logs := newRegistry(
			&testParser{name: "openai", paths: []string{"/v1/chat/completions"}},
			&testParser{name: "vertex", paths: []string{"v1/chat/completions/"}},
		)
		require.True(t, contains(logs, "duplicates another parser's claim"), "logs: %v", logs)
		require.True(t, contains(logs, `"firstParser"="openai"`), "logs: %v", logs)
	})

	t.Run("identical segment claims across parsers", func(t *testing.T) {
		logs := newRegistry(
			&testParser{name: "a", segments: []string{"invoke"}},
			&testParser{name: "b", segments: []string{"/invoke/"}},
		)
		require.True(t, contains(logs, `"kind"="segment"`), "logs: %v", logs)
	})

	t.Run("a segment and a suffix with the same text do not conflict", func(t *testing.T) {
		logs := newRegistry(
			&testParser{name: "a", segments: []string{"generate"}},
			&testParser{name: "b", paths: []string{"generate"}},
		)
		require.False(t, contains(logs, "duplicates"), "logs: %v", logs)
	})

	t.Run("multi-segment claims are rejected", func(t *testing.T) {
		logs := newRegistry(&testParser{name: "a", segments: []string{"v1/invoke"}})
		require.True(t, contains(logs, "invalid path segment claim"), "logs: %v", logs)
	})
}

// TestParserRegistryVertexAIREST resolves the reviewers' examples with the real
// parsers: invoke paths stay with the Vertex AI REST parser whatever their tail.
func TestParserRegistryVertexAIREST(t *testing.T) {
	const endpoint = "/v1/projects/p/locations/l/endpoints/e"
	registry := NewParserRegistry([]fwkrh.Parser{
		vertexai.NewVertexAIRESTParser(),
		openai.NewOpenAIParser(),
		passthrough.NewPassthroughParser(),
	}, logr.Discard())

	for path, want := range map[string]string{
		endpoint + ":predict":                    vertexai.VertexAIRESTParserType,
		endpoint + ":rawPredict":                 vertexai.VertexAIRESTParserType,
		endpoint + ":streamRawPredict":           vertexai.VertexAIRESTParserType,
		endpoint + "/invoke/predict":             vertexai.VertexAIRESTParserType,
		endpoint + "/invoke/v1/completions":      vertexai.VertexAIRESTParserType,
		endpoint + "/invoke/v1/embeddings":       vertexai.VertexAIRESTParserType,
		endpoint + "/invoke/v1/chat/completions": vertexai.VertexAIRESTParserType,
		"/v1/completions":                        openai.OpenAIParserType,
		"/v1/embeddings":                         openai.OpenAIParserType,
	} {
		parser, err := registry.Resolve(path)
		require.NoError(t, err, path)
		require.Equal(t, want, parser.TypedName().Type, "Resolve(%q)", path)
	}
}

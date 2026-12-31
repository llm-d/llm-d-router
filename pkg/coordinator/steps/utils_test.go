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

package steps

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"net/http/httptest"
	"net/url"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/go-logr/logr/funcr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"

	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/ec"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

const testHash = "abc123"

// promptTokenIDsCase is a request shape and whether a step built with params
// sends the rendered IDs in kv_transfer_params.prompt_token_ids for it.
type promptTokenIDsCase struct {
	name    string
	params  map[string]any
	path    string
	tokens  []uint32
	entries []pipeline.MultimodalEntry
	extra   map[string]any
	want    bool
}

// promptTokenIDsCases covers the sendsPromptTokenIDs rule that the prefill,
// decode and conditional-decode steps share.
func promptTokenIDsCases() []promptTokenIDsCase {
	image := []pipeline.MultimodalEntry{{Modality: reqcommon.ModalityImage, Hash: testImageHash}}
	forward := map[string]any{ParamForwardPromptTokenIDs: true}
	return []promptTokenIDsCase{
		{name: "chat", params: forward, path: reqcommon.PathChatCompletions, tokens: []uint32{1, 2, 3}, want: true},
		{name: "responses", params: forward, path: reqcommon.PathResponses, tokens: []uint32{1, 2, 3}, want: true},
		{name: "messages", params: forward, path: reqcommon.PathMessages, tokens: []uint32{1, 2, 3}, want: true},
		{name: "multimodal", params: forward, path: reqcommon.PathChatCompletions, tokens: []uint32{1, 2, 3}, entries: image},
		{name: "echo", params: forward, path: reqcommon.PathChatCompletions, tokens: []uint32{1, 2, 3}, extra: map[string]any{reqcommon.FieldEcho: json.RawMessage("true")}},
		{name: "return_prompt_text", params: forward, path: reqcommon.PathChatCompletions, tokens: []uint32{1, 2, 3}, extra: map[string]any{reqcommon.FieldReturnPromptText: json.RawMessage("true")}},
		{name: "return_prompt_text_on_responses", params: forward, path: reqcommon.PathResponses, tokens: []uint32{1, 2, 3}, extra: map[string]any{reqcommon.FieldReturnPromptText: json.RawMessage("true")}, want: true},
		{name: "not_rendered", params: forward, path: reqcommon.PathChatCompletions},
		{name: "generate", params: forward, path: reqcommon.PathVLLMGenerate, tokens: []uint32{1, 2, 3}},
		{name: "completions", params: forward, path: reqcommon.PathCompletions, tokens: []uint32{1, 2, 3}},
		{name: "off_by_default", params: map[string]any{}, path: reqcommon.PathChatCompletions, tokens: []uint32{1, 2, 3}},
		{name: "off", params: map[string]any{ParamForwardPromptTokenIDs: false}, path: reqcommon.PathChatCompletions, tokens: []uint32{1, 2, 3}},
	}
}

type completionsPromptCase struct {
	name            string
	prompt          any
	tokens          []uint32
	extra           map[string]any
	wantForward     bool
	invalidWireJSON bool
}

// completionsPromptCases covers the forwardsCompletionsTokenIDs rule shared
// by the render, decode, and conditional-decode steps.
func completionsPromptCases() []completionsPromptCase {
	tokens := []uint32{1, 2, 3}
	return []completionsPromptCase{
		{name: "unset", prompt: "hello", tokens: tokens, wantForward: true},
		{name: "echo_false", prompt: "hello", tokens: tokens, extra: map[string]any{reqcommon.FieldEcho: false}, wantForward: true},
		{name: "echo_null", prompt: "hello", tokens: tokens, extra: map[string]any{reqcommon.FieldEcho: nil}, wantForward: true},
		{name: "echo_true", prompt: "hello", tokens: tokens, extra: map[string]any{reqcommon.FieldEcho: true}},
		{name: "echo_string_true", prompt: "hello", tokens: tokens, extra: map[string]any{reqcommon.FieldEcho: "true"}},
		{name: "echo_int_one", prompt: "hello", tokens: tokens, extra: map[string]any{reqcommon.FieldEcho: 1}},
		{name: "echo_raw_true", prompt: "hello", tokens: tokens, extra: map[string]any{reqcommon.FieldEcho: json.RawMessage("true")}},
		{name: "echo_raw_null", prompt: "hello", tokens: tokens, extra: map[string]any{reqcommon.FieldEcho: json.RawMessage(" null ")}, wantForward: true},
		{name: "echo_raw_false", prompt: "hello", tokens: tokens, extra: map[string]any{reqcommon.FieldEcho: json.RawMessage("false")}, wantForward: true},
		{name: "echo_raw_malformed", prompt: "hello", tokens: tokens, extra: map[string]any{reqcommon.FieldEcho: json.RawMessage("{")}, invalidWireJSON: true},
		{name: "suffix_null", prompt: "hello", tokens: tokens, extra: map[string]any{reqcommon.FieldSuffix: nil}, wantForward: true},
		{name: "suffix_raw_null", prompt: "hello", tokens: tokens, extra: map[string]any{reqcommon.FieldSuffix: json.RawMessage(" null ")}, wantForward: true},
		{name: "suffix_string", prompt: "hello", tokens: tokens, extra: map[string]any{reqcommon.FieldSuffix: " end"}},
		{name: "suffix_empty_string", prompt: "hello", tokens: tokens, extra: map[string]any{reqcommon.FieldSuffix: ""}},
		{name: "suffix_number", prompt: "hello", tokens: tokens, extra: map[string]any{reqcommon.FieldSuffix: 123}},
		{name: "suffix_raw_string", prompt: "hello", tokens: tokens, extra: map[string]any{reqcommon.FieldSuffix: json.RawMessage(`" end"`)}},
		{name: "suffix_raw_malformed", prompt: "hello", tokens: tokens, extra: map[string]any{reqcommon.FieldSuffix: json.RawMessage("{")}, invalidWireJSON: true},
		{name: "echo_and_suffix", prompt: "hello", tokens: tokens, extra: map[string]any{reqcommon.FieldEcho: true, reqcommon.FieldSuffix: " end"}},
		{name: "pretokenized_echo_true", prompt: []any{float64(4), float64(5)}, tokens: []uint32{9, 8, 7}, extra: map[string]any{reqcommon.FieldEcho: true}},
		{name: "no_tokens", prompt: "hello"},
	}
}

// wireCompletionsPromptCases returns the cases from completionsPromptCases
// whose bodies can be serialized as valid JSON.
func wireCompletionsPromptCases() []completionsPromptCase {
	var out []completionsPromptCase
	for _, tc := range completionsPromptCases() {
		if !tc.invalidWireJSON {
			out = append(out, tc)
		}
	}
	return out
}

func TestForwardsCompletionsTokenIDs(t *testing.T) {
	for _, tc := range completionsPromptCases() {
		t.Run(tc.name, func(t *testing.T) {
			body := map[string]any{"model": "m", reqcommon.FieldPrompt: tc.prompt}
			maps.Copy(body, tc.extra)
			reqCtx := &pipeline.RequestContext{
				OriginalPath: reqcommon.PathCompletions,
				TokenIDs:     tc.tokens,
				Body:         body,
			}
			if got := forwardsCompletionsTokenIDs(reqCtx); got != tc.wantForward {
				t.Fatalf("forwardsCompletionsTokenIDs() = %v, want %v", got, tc.wantForward)
			}
		})
	}
}

// testKwargs is a base64 tensor blob standing in for a real (non-cache-hit)
// kwargs_data entry.
const testKwargs = "dGVuc29y"

// Per-image stand-ins used across prefill/render feature tests.
const (
	testKwargsA   = "dGVuc29yLWE="
	testKwargsB   = "dGVuc29yLWI="
	testMetadataA = "bWV0YS1h"
	testMetadataB = "bWV0YS1i"
)

func TestReadErrorBody_CapsOversizedBody(t *testing.T) {
	body := readErrorBody(strings.NewReader(strings.Repeat("a", maxErrorBodySize*4)))
	if len(body) != maxErrorBodySize {
		t.Fatalf("expected body capped to %d bytes, got %d", maxErrorBodySize, len(body))
	}
}

func TestReadErrorBody_ReturnsSmallBodyVerbatim(t *testing.T) {
	body := readErrorBody(strings.NewReader("overloaded"))
	if string(body) != "overloaded" {
		t.Fatalf("expected %q, got %q", "overloaded", string(body))
	}
}

func TestParseWorkerFormat(t *testing.T) {
	valid := []struct {
		name   string
		params map[string]any
		want   string
	}{
		{name: "unset_defaults_to_passthrough", params: nil, want: config.WorkerFormatPassthrough},
		{name: "empty_string_defaults_to_passthrough", params: map[string]any{config.ParamWorkerFormat: ""}, want: config.WorkerFormatPassthrough},
		{name: "passthrough", params: map[string]any{config.ParamWorkerFormat: config.WorkerFormatPassthrough}, want: config.WorkerFormatPassthrough},
		{name: "tokens", params: map[string]any{config.ParamWorkerFormat: config.WorkerFormatTokens}, want: config.WorkerFormatTokens},
		{name: "deprecated_true", params: map[string]any{config.ParamUseOpenAIFormat: true}, want: config.WorkerFormatPassthrough},
		{name: "deprecated_false", params: map[string]any{config.ParamUseOpenAIFormat: false}, want: config.WorkerFormatTokens},
		{name: "deprecated_nil_defaults_to_passthrough", params: map[string]any{config.ParamUseOpenAIFormat: nil}, want: config.WorkerFormatPassthrough},
	}
	for _, tt := range valid {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parseWorkerFormat(tt.params)
			if err != nil {
				t.Fatalf("parseWorkerFormat(%v) error = %v", tt.params, err)
			}
			if got != tt.want {
				t.Errorf("parseWorkerFormat(%v) = %q, want %q", tt.params, got, tt.want)
			}
		})
	}

	invalid := []struct {
		name   string
		params map[string]any
	}{
		{name: "unknown_value", params: map[string]any{config.ParamWorkerFormat: "openai"}},
		{name: "non_string_worker_format", params: map[string]any{config.ParamWorkerFormat: true}},
		{name: "non_bool_deprecated_key", params: map[string]any{config.ParamUseOpenAIFormat: "false"}},
		{name: "both_keys_set", params: map[string]any{config.ParamWorkerFormat: config.WorkerFormatPassthrough, config.ParamUseOpenAIFormat: true}},
	}
	for _, tt := range invalid {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := parseWorkerFormat(tt.params); err == nil {
				t.Fatalf("parseWorkerFormat(%v) error = nil, want failure", tt.params)
			}
		})
	}
}

func TestResolveFormat(t *testing.T) {
	tests := []struct {
		name         string
		workerFormat string
		path         string
		want         reqcommon.APIType
	}{
		{name: "chat_completions_passthrough", workerFormat: config.WorkerFormatPassthrough, path: reqcommon.PathChatCompletions, want: reqcommon.APITypeChatCompletions},
		{name: "chat_completions_empty_defaults_to_passthrough", workerFormat: "", path: reqcommon.PathChatCompletions, want: reqcommon.APITypeChatCompletions},
		{name: "chat_completions_tokens_collapses_to_generate", workerFormat: config.WorkerFormatTokens, path: reqcommon.PathChatCompletions, want: reqcommon.APITypeVLLMGenerate},
		{name: "completions_ignores_worker_format", workerFormat: config.WorkerFormatTokens, path: reqcommon.PathCompletions, want: reqcommon.APITypeCompletions},
		{name: "generate", workerFormat: config.WorkerFormatPassthrough, path: reqcommon.PathVLLMGenerate, want: reqcommon.APITypeVLLMGenerate},
		{name: "responses_passthrough", workerFormat: config.WorkerFormatPassthrough, path: reqcommon.PathResponses, want: reqcommon.APITypeResponses},
		{name: "responses_tokens_collapses_to_generate", workerFormat: config.WorkerFormatTokens, path: reqcommon.PathResponses, want: reqcommon.APITypeVLLMGenerate},
		{name: "messages_passthrough", workerFormat: config.WorkerFormatPassthrough, path: reqcommon.PathMessages, want: reqcommon.APITypeMessages},
		{name: "messages_tokens_collapses_to_generate", workerFormat: config.WorkerFormatTokens, path: reqcommon.PathMessages, want: reqcommon.APITypeVLLMGenerate},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := resolveFormat(tt.workerFormat, tt.path); got != tt.want {
				t.Errorf("resolveFormat(%q, %q) = %v, want %v", tt.workerFormat, tt.path, got, tt.want)
			}
		})
	}
}

func TestExtractTokenIDs(t *testing.T) {
	tests := []struct {
		name    string
		input   any
		want    []uint32
		wantErr bool
	}{
		{name: "valid", input: []any{float64(1), float64(2345), float64(6789)}, want: []uint32{1, 2345, 6789}},
		{name: "nil", input: nil, wantErr: true},
		{name: "not_array", input: "hello", wantErr: true},
		{name: "empty_array", input: []any{}, wantErr: true},
		{name: "negative_token", input: []any{float64(-1)}, wantErr: true},
		{name: "non_integer_token", input: []any{float64(1.5)}, wantErr: true},
		{name: "overflow_float_token", input: []any{float64(1e19)}, wantErr: true},
		{name: "token_above_uint32", input: []any{float64(5000000000)}, wantErr: true},
		{name: "string_element", input: []any{"abc"}, wantErr: true},
		{name: "bool_element", input: []any{true}, wantErr: true},
		{name: "json_number", input: []any{json.Number("1"), json.Number("2345")}, want: []uint32{1, 2345}},
		{name: "json_number_non_integer", input: []any{json.Number("1.5")}, wantErr: true},
		{name: "json_number_overflow", input: []any{json.Number("9223372036854775808")}, wantErr: true},
		{name: "float_at_2_pow_63", input: []any{float64(1 << 63)}, wantErr: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := extractTokenIDs(tc.input)
			if tc.wantErr {
				if err == nil {
					t.Fatal("expected error, got nil")
				}
				if !errors.Is(err, pipeline.ErrBadRequest) {
					t.Fatalf("expected ErrBadRequest, got %v", err)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if len(got) != len(tc.want) {
				t.Fatalf("expected len %d, got len %d: %v", len(tc.want), len(got), got)
			}
			for i := range tc.want {
				if got[i] != tc.want[i] {
					t.Fatalf("index %d: expected %d, got %d", i, tc.want[i], got[i])
				}
			}
		})
	}
}

func TestExtractMultimodalEntries(t *testing.T) {
	t.Run("nil_features_returns_nil", func(t *testing.T) {
		entries, err := extractMultimodalEntries(nil)
		if err != nil {
			t.Fatal(err)
		}
		if entries != nil {
			t.Fatalf("expected nil, got %v", entries)
		}
	})

	t.Run("no_mm_hashes_returns_nil", func(t *testing.T) {
		entries, err := extractMultimodalEntries(map[string]any{})
		if err != nil {
			t.Fatal(err)
		}
		if entries != nil {
			t.Fatalf("expected nil, got %v", entries)
		}
	})

	t.Run("valid_single_image", func(t *testing.T) {
		features := map[string]any{
			"mm_hashes": map[string]any{"image": []any{testHash}},
			"mm_placeholders": map[string]any{"image": []any{
				map[string]any{"offset": float64(1), "length": float64(3)},
			}},
			"kwargs_data": map[string]any{"image": []any{"tensordata"}},
		}
		entries, err := extractMultimodalEntries(features)
		if err != nil {
			t.Fatal(err)
		}
		if len(entries) != 1 {
			t.Fatalf("expected 1 entry, got %d", len(entries))
		}
		e := entries[0]
		if e.Hash != testHash {
			t.Errorf("hash: expected %s, got %v", testHash, e.Hash)
		}
		if e.Placeholder.Offset != 1 {
			t.Errorf("offset: expected 1, got %v", e.Placeholder.Offset)
		}
		if e.Placeholder.Length != 3 {
			t.Errorf("length: expected 3, got %v", e.Placeholder.Length)
		}
		if e.KwargsData != "tensordata" {
			t.Errorf("kwargs: expected tensordata, got %v", e.KwargsData)
		}
	})

	t.Run("valid_two_images", func(t *testing.T) {
		features := map[string]any{
			"mm_hashes": map[string]any{"image": []any{"hash1", "hash2"}},
			"mm_placeholders": map[string]any{"image": []any{
				map[string]any{"offset": float64(1), "length": float64(3)},
				map[string]any{"offset": float64(5), "length": float64(2)},
			}},
			"kwargs_data": map[string]any{"image": []any{"d1", "d2"}},
		}
		entries, err := extractMultimodalEntries(features)
		if err != nil {
			t.Fatal(err)
		}
		if len(entries) != 2 {
			t.Fatalf("expected 2 entries, got %d", len(entries))
		}
		want := []pipeline.MultimodalEntry{
			{Modality: reqcommon.ModalityImage, Hash: "hash1", KwargsData: "d1", Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 3}},
			{Modality: reqcommon.ModalityImage, Hash: "hash2", KwargsData: "d2", Placeholder: pipeline.PlaceholderRange{Offset: 5, Length: 2}},
		}
		for i, w := range want {
			if !reflect.DeepEqual(entries[i], w) {
				t.Errorf("entry %d: expected %+v, got %+v", i, w, entries[i])
			}
		}
	})

	t.Run("length_mismatch_placeholders", func(t *testing.T) {
		features := map[string]any{
			"mm_hashes": map[string]any{"image": []any{"hash1", "hash2"}},
			"mm_placeholders": map[string]any{"image": []any{
				map[string]any{"offset": float64(1), "length": float64(3)},
			}},
			"kwargs_data": map[string]any{"image": []any{"d1", "d2"}},
		}
		_, err := extractMultimodalEntries(features)
		if err == nil {
			t.Fatal("expected error for mismatched placeholder count")
		}
		if !errors.Is(err, pipeline.ErrBadRequest) {
			t.Errorf("expected ErrBadRequest, got %v", err)
		}
	})

	t.Run("length_mismatch_kwargs", func(t *testing.T) {
		features := map[string]any{
			"mm_hashes": map[string]any{"image": []any{"hash1", "hash2"}},
			"mm_placeholders": map[string]any{"image": []any{
				map[string]any{"offset": float64(1), "length": float64(3)},
				map[string]any{"offset": float64(4), "length": float64(3)},
			}},
			"kwargs_data": map[string]any{"image": []any{"d1"}},
		}
		_, err := extractMultimodalEntries(features)
		if err == nil {
			t.Fatal("expected error for mismatched kwargs count")
		}
		if !errors.Is(err, pipeline.ErrBadRequest) {
			t.Errorf("expected ErrBadRequest, got %v", err)
		}
	})

	t.Run("mm_metadata_on_inbound_is_ignored", func(t *testing.T) {
		// On the inbound generate leg this parser runs exactly when EncodeStep
		// is skipped (both switch on the same DetectAPIType of the request
		// path), so the client-supplied metadata has no consumer: ECTransferParams
		// stays empty and prefill's per-entry choice falls back to kwargs_data.
		// The field is therefore neither parsed nor rejected -- a client that
		// sends it must not break, and must not gain anything either.
		features := map[string]any{
			"mm_hashes": map[string]any{"image": []any{"hash1", "hash2"}},
			"mm_placeholders": map[string]any{"image": []any{
				map[string]any{"offset": float64(1), "length": float64(3)},
				map[string]any{"offset": float64(5), "length": float64(2)},
			}},
			"kwargs_data": map[string]any{"image": []any{"d1", "d2"}},
			"mm_metadata": map[string]any{"image": []any{"m1", nil}},
		}
		entries, err := extractMultimodalEntries(features)
		if err != nil {
			t.Fatal(err)
		}
		for i, e := range entries {
			if e.MMMetadata != "" {
				t.Fatalf("entry %d metadata: got %q, want empty: inbound metadata must stay unread", i, e.MMMetadata)
			}
		}
	})

	t.Run("absent_kwargs_resolves_from_cache", func(t *testing.T) {
		features := map[string]any{
			"mm_hashes": map[string]any{"image": []any{testHash}},
			"mm_placeholders": map[string]any{"image": []any{
				map[string]any{"offset": float64(1), "length": float64(3)},
			}},
		}
		entries, err := extractMultimodalEntries(features)
		if err != nil {
			t.Fatal(err)
		}
		if len(entries) != 1 {
			t.Fatalf("expected 1 entry, got %d", len(entries))
		}
		if entries[0].Hash != testHash {
			t.Errorf("hash: expected %s, got %v", testHash, entries[0].Hash)
		}
		if entries[0].KwargsData != "" {
			t.Errorf("kwargs: expected empty (resolve from cache), got %q", entries[0].KwargsData)
		}
	})

	t.Run("mixed_batch_null_kwargs_item", func(t *testing.T) {
		features := map[string]any{
			"mm_hashes": map[string]any{"image": []any{"hash1", "hash2"}},
			"mm_placeholders": map[string]any{"image": []any{
				map[string]any{"offset": float64(1), "length": float64(3)},
				map[string]any{"offset": float64(4), "length": float64(3)},
			}},
			"kwargs_data": map[string]any{"image": []any{testKwargs, nil}},
		}
		entries, err := extractMultimodalEntries(features)
		if err != nil {
			t.Fatal(err)
		}
		if len(entries) != 2 {
			t.Fatalf("expected 2 entries, got %d", len(entries))
		}
		if entries[0].KwargsData != testKwargs {
			t.Errorf("entry 0 kwargs: expected dGVuc29y, got %q", entries[0].KwargsData)
		}
		if entries[1].KwargsData != "" {
			t.Errorf("entry 1 kwargs: expected empty (cache hit), got %q", entries[1].KwargsData)
		}
	})

	t.Run("kwargs_wrong_type", func(t *testing.T) {
		features := map[string]any{
			"mm_hashes": map[string]any{"image": []any{"hash1"}},
			"mm_placeholders": map[string]any{"image": []any{
				map[string]any{"offset": float64(1), "length": float64(3)},
			}},
			"kwargs_data": map[string]any{"image": []any{float64(42)}},
		}
		_, err := extractMultimodalEntries(features)
		if err == nil {
			t.Fatal("expected error for non-string kwargs item")
		}
		if !errors.Is(err, pipeline.ErrBadRequest) {
			t.Errorf("expected ErrBadRequest, got %v", err)
		}
	})

	// A present but malformed field must fail loudly, not be silently coerced to
	// absent (which would process a multimodal request as text-only).
	t.Run("mm_hashes_not_object", func(t *testing.T) {
		_, err := extractMultimodalEntries(map[string]any{"mm_hashes": "garbage"})
		if !errors.Is(err, pipeline.ErrBadRequest) {
			t.Errorf("expected ErrBadRequest, got %v", err)
		}
	})

	t.Run("mm_hashes_image_not_array", func(t *testing.T) {
		features := map[string]any{"mm_hashes": map[string]any{"image": "garbage"}}
		_, err := extractMultimodalEntries(features)
		if !errors.Is(err, pipeline.ErrBadRequest) {
			t.Errorf("expected ErrBadRequest, got %v", err)
		}
	})

	t.Run("mm_hashes_non_image_modality_requires_placeholders", func(t *testing.T) {
		// The extractor walks every modality in mm_hashes, so a response
		// carrying audio hashes must supply matching placeholders.
		features := map[string]any{"mm_hashes": map[string]any{"audio": []any{testHash}}}
		_, err := extractMultimodalEntries(features)
		if !errors.Is(err, pipeline.ErrBadRequest) {
			t.Errorf("expected ErrBadRequest for audio hashes without placeholders, got %v", err)
		}
	})

	t.Run("mm_placeholders_not_object", func(t *testing.T) {
		features := map[string]any{
			"mm_hashes":       map[string]any{"image": []any{testHash}},
			"mm_placeholders": "garbage",
		}
		_, err := extractMultimodalEntries(features)
		if !errors.Is(err, pipeline.ErrBadRequest) {
			t.Errorf("expected ErrBadRequest, got %v", err)
		}
	})

	// mm_placeholders is required once mm_hashes[image] is set; its absence must
	// fail loudly rather than being processed as a text-only request.
	t.Run("mm_placeholders_absent", func(t *testing.T) {
		features := map[string]any{"mm_hashes": map[string]any{"image": []any{testHash}}}
		_, err := extractMultimodalEntries(features)
		if !errors.Is(err, pipeline.ErrBadRequest) {
			t.Errorf("expected ErrBadRequest, got %v", err)
		}
	})

	t.Run("kwargs_data_not_object", func(t *testing.T) {
		features := map[string]any{
			"mm_hashes": map[string]any{"image": []any{testHash}},
			"mm_placeholders": map[string]any{"image": []any{
				map[string]any{"offset": float64(1), "length": float64(3)},
			}},
			"kwargs_data": "garbage",
		}
		_, err := extractMultimodalEntries(features)
		if !errors.Is(err, pipeline.ErrBadRequest) {
			t.Errorf("expected ErrBadRequest, got %v", err)
		}
	})

	// A wrong-typed element inside an otherwise well-formed parallel array must
	// fail loudly, not be coerced. These exercise the per-element type asserts.
	t.Run("mm_hashes_element_not_string", func(t *testing.T) {
		features := map[string]any{
			"mm_hashes": map[string]any{"image": []any{float64(42)}},
			"mm_placeholders": map[string]any{"image": []any{
				map[string]any{"offset": float64(1), "length": float64(3)},
			}},
		}
		_, err := extractMultimodalEntries(features)
		if !errors.Is(err, pipeline.ErrBadRequest) {
			t.Errorf("expected ErrBadRequest, got %v", err)
		}
	})

	t.Run("mm_placeholders_element_not_object", func(t *testing.T) {
		features := map[string]any{
			"mm_hashes":       map[string]any{"image": []any{testHash}},
			"mm_placeholders": map[string]any{"image": []any{"not-an-object"}},
		}
		_, err := extractMultimodalEntries(features)
		if !errors.Is(err, pipeline.ErrBadRequest) {
			t.Errorf("expected ErrBadRequest, got %v", err)
		}
	})

	// A negative offset or length must be rejected here: EncodeStep indexes
	// token_ids[offset] and allocates make([]int, 1+length), so a negative value
	// panics downstream. This guard is the only thing preventing that, so it is
	// exercised directly. Do not weaken reqcommon.NonNegativeInt to a plain int parse.
	for _, tc := range []struct {
		name   string
		offset float64
		length float64
	}{
		{"negative_offset", -1, 3},
		{"negative_length", 1, -3},
	} {
		t.Run(tc.name, func(t *testing.T) {
			features := map[string]any{
				"mm_hashes": map[string]any{"image": []any{testHash}},
				"mm_placeholders": map[string]any{"image": []any{
					map[string]any{"offset": tc.offset, "length": tc.length},
				}},
			}
			_, err := extractMultimodalEntries(features)
			if !errors.Is(err, pipeline.ErrBadRequest) {
				t.Errorf("expected ErrBadRequest, got %v", err)
			}
		})
	}
}

func TestValidatePlaceholderBounds(t *testing.T) {
	entry := func(offset, length int) pipeline.MultimodalEntry {
		return pipeline.MultimodalEntry{
			Modality:    reqcommon.ModalityImage,
			Placeholder: pipeline.PlaceholderRange{Offset: offset, Length: length},
		}
	}

	tests := []struct {
		name       string
		entries    []pipeline.MultimodalEntry
		tokenCount int
		wantErr    bool
	}{
		{name: "empty_entries", entries: nil, tokenCount: 4},
		{name: "span_fills_prompt", entries: []pipeline.MultimodalEntry{entry(0, 4)}, tokenCount: 4},
		{name: "boundary_offset_plus_length_equals_count", entries: []pipeline.MultimodalEntry{entry(1, 3)}, tokenCount: 4},
		{name: "zero_length_in_range", entries: []pipeline.MultimodalEntry{entry(3, 0)}, tokenCount: 4},
		{name: "offset_at_count", entries: []pipeline.MultimodalEntry{entry(4, 0)}, tokenCount: 4, wantErr: true},
		{name: "offset_beyond_count", entries: []pipeline.MultimodalEntry{entry(5, 1)}, tokenCount: 4, wantErr: true},
		{name: "span_one_past_end", entries: []pipeline.MultimodalEntry{entry(2, 3)}, tokenCount: 4, wantErr: true},
		{name: "length_overflows_prompt", entries: []pipeline.MultimodalEntry{entry(0, 9007199254740992)}, tokenCount: 4, wantErr: true},
		{name: "second_entry_out_of_range", entries: []pipeline.MultimodalEntry{entry(0, 2), entry(10, 1)}, tokenCount: 4, wantErr: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := validatePlaceholderBounds(tc.entries, tc.tokenCount)
			if tc.wantErr {
				if err == nil {
					t.Fatal("expected error, got nil")
				}
				if !errors.Is(err, pipeline.ErrBadRequest) {
					t.Errorf("expected ErrBadRequest, got %v", err)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
		})
	}
}

// mmImageKwargs extracts features["kwargs_data"].image as a []any, marshaling
// through JSON so the test sees exactly what the encoder/decoder receives on the
// wire (where the cache-hit sentinel must be null, never "").
func mmImageKwargs(t *testing.T, features map[string]any) []any {
	t.Helper()
	raw, err := json.Marshal(features["kwargs_data"])
	if err != nil {
		t.Fatalf("marshal kwargs_data: %v", err)
	}
	var decoded map[string][]any
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("unmarshal kwargs_data: %v", err)
	}
	return decoded[string(reqcommon.ModalityImage)]
}

func TestBuildPrefillMMFeatures_CacheHitSentinelSerializesAsNull(t *testing.T) {
	// The empty-string KwargsData is the "resolve from cache" sentinel. On the
	// wire it must be JSON null, not "": vLLM decodes "" as an inline tensor and
	// fails with "Input data was truncated", while null means a cache-hit item.
	entry := func(kwargs string) pipeline.MultimodalEntry {
		return pipeline.MultimodalEntry{Modality: reqcommon.ModalityImage, Hash: testHash, KwargsData: kwargs}
	}

	t.Run("all cache-hit -> all null", func(t *testing.T) {
		// nil ecTransferParams: every entry lacks an EC descriptor, so the
		// per-entry decision keeps them on kwargs_data (as null sentinels).
		features := buildPrefillMMFeatures([]pipeline.MultimodalEntry{entry(""), entry("")}, nil)
		items := mmImageKwargs(t, features)
		if len(items) != 2 {
			t.Fatalf("expected 2 kwargs_data entries, got %d: %v", len(items), items)
		}
		for i, it := range items {
			if it != nil {
				t.Errorf("kwargs_data[%d] = %#v, want null", i, it)
			}
		}
		// Regression guard: the raw JSON must contain null, not "".
		raw, _ := json.Marshal(features["kwargs_data"])
		if strings.Contains(string(raw), `""`) {
			t.Errorf("kwargs_data emitted empty string instead of null: %s", raw)
		}
	})

	t.Run("mixed batch keeps inline, nulls cache hits", func(t *testing.T) {
		features := buildPrefillMMFeatures([]pipeline.MultimodalEntry{entry(testKwargs), entry("")}, nil)
		items := mmImageKwargs(t, features)
		if len(items) != 2 || items[0] != testKwargs || items[1] != nil {
			t.Fatalf("expected [\"dGVuc29y\", null], got %#v", items)
		}
	})
}

func TestBuildPrefillMMFeatures_PerEntryDecision(t *testing.T) {
	entry := func(hash, kwargs, metadata string) pipeline.MultimodalEntry {
		return pipeline.MultimodalEntry{
			Modality:    reqcommon.ModalityImage,
			Hash:        hash,
			KwargsData:  kwargs,
			MMMetadata:  metadata,
			Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 3},
		}
	}
	ec := func(hashes ...string) map[string]any {
		m := make(map[string]any, len(hashes))
		for _, h := range hashes {
			m[h] = map[string]any{"peer_port": 5501}
		}
		return m
	}

	t.Run("empty entries returns nil", func(t *testing.T) {
		if got := buildPrefillMMFeatures(nil, nil); got != nil {
			t.Errorf("expected nil for empty entries, got %#v", got)
		}
	})

	t.Run("all entries covered -> all metadata, all kwargs null", func(t *testing.T) {
		features := buildPrefillMMFeatures([]pipeline.MultimodalEntry{
			entry("h1", testKwargsA, testMetadataA),
			entry("h2", testKwargsB, testMetadataB),
		}, ec("h1", "h2"))
		kw := mmImageField(t, features, "kwargs_data")
		md := mmImageField(t, features, "mm_metadata")
		if len(kw) != 2 || kw[0] != nil || kw[1] != nil {
			t.Errorf("expected kwargs_data=[null,null], got %#v", kw)
		}
		if len(md) != 2 || md[0] != testMetadataA || md[1] != testMetadataB {
			t.Errorf("expected mm_metadata=[A,B], got %#v", md)
		}
	})

	t.Run("no EC -> all kwargs, all metadata null", func(t *testing.T) {
		features := buildPrefillMMFeatures([]pipeline.MultimodalEntry{
			entry("h1", testKwargsA, testMetadataA),
			entry("h2", testKwargsB, ""),
		}, ec())
		kw := mmImageField(t, features, "kwargs_data")
		md := mmImageField(t, features, "mm_metadata")
		if len(kw) != 2 || kw[0] != testKwargsA || kw[1] != testKwargsB {
			t.Errorf("expected kwargs_data=[A,B], got %#v", kw)
		}
		if len(md) != 2 || md[0] != nil || md[1] != nil {
			t.Errorf("expected mm_metadata=[null,null], got %#v", md)
		}
	})

	t.Run("partial EC -> per-entry split with complementary nulls", func(t *testing.T) {
		// Regression for the partial-coverage case: one encode sub-request
		// returned no descriptor (nixlEC.MergeEncodeResponse logs a warning
		// and continues). The covered entry ships mm_metadata with a null
		// kwargs_data slot; the uncovered entry ships kwargs_data with a
		// null mm_metadata slot. vLLM's per-item merge reassembles each.
		features := buildPrefillMMFeatures([]pipeline.MultimodalEntry{
			entry("h1", testKwargsA, testMetadataA),
			entry("h2", testKwargsB, testMetadataB),
		}, ec("h1"))
		kw := mmImageField(t, features, "kwargs_data")
		md := mmImageField(t, features, "mm_metadata")
		if len(kw) != 2 || kw[0] != nil || kw[1] != testKwargsB {
			t.Errorf("expected kwargs_data=[null,B], got %#v", kw)
		}
		if len(md) != 2 || md[0] != testMetadataA || md[1] != nil {
			t.Errorf("expected mm_metadata=[A,null], got %#v", md)
		}
	})

	t.Run("partial metadata -> covered-but-empty entry falls back to kwargs", func(t *testing.T) {
		features := buildPrefillMMFeatures([]pipeline.MultimodalEntry{
			entry("h1", testKwargsA, testMetadataA),
			entry("h2", testKwargsB, ""),
		}, ec("h1", "h2"))
		kw := mmImageField(t, features, "kwargs_data")
		md := mmImageField(t, features, "mm_metadata")
		if len(kw) != 2 || kw[0] != nil || kw[1] != testKwargsB {
			t.Errorf("expected kwargs_data=[null,B], got %#v", kw)
		}
		if len(md) != 2 || md[0] != testMetadataA || md[1] != nil {
			t.Errorf("expected mm_metadata=[A,null], got %#v", md)
		}
	})

	t.Run("both fields absent (cache-hit everywhere) -> all null in both arrays", func(t *testing.T) {
		features := buildPrefillMMFeatures([]pipeline.MultimodalEntry{
			entry("h1", "", ""),
			entry("h2", "", ""),
		}, ec("h1", "h2"))
		kw := mmImageField(t, features, "kwargs_data")
		md := mmImageField(t, features, "mm_metadata")
		if len(kw) != 2 || kw[0] != nil || kw[1] != nil {
			t.Errorf("expected kwargs_data=[null,null], got %#v", kw)
		}
		if len(md) != 2 || md[0] != nil || md[1] != nil {
			t.Errorf("expected mm_metadata=[null,null], got %#v", md)
		}
	})

	t.Run("mm_hashes and mm_placeholders parallel to per-entry arrays", func(t *testing.T) {
		features := buildPrefillMMFeatures([]pipeline.MultimodalEntry{
			entry("h1", testKwargsA, testMetadataA),
			entry("h2", testKwargsB, testMetadataB),
		}, ec("h1"))
		hashes := features["mm_hashes"].(map[reqcommon.Modality][]string)[reqcommon.ModalityImage]
		if len(hashes) != 2 || hashes[0] != "h1" || hashes[1] != "h2" {
			t.Errorf("unexpected mm_hashes: %#v", hashes)
		}
		placeholders := features["mm_placeholders"].(map[reqcommon.Modality][]any)[reqcommon.ModalityImage]
		if len(placeholders) != 2 {
			t.Fatalf("expected 2 placeholders, got %d", len(placeholders))
		}
	})
}

// mmImageField reads features[field].image as []any after a JSON round-trip,
// so the test sees the on-wire shape (the cache-hit sentinel must be null,
// not ""). Reused across kwargs_data and mm_metadata assertions.
func mmImageField(t *testing.T, features map[string]any, field string) []any {
	t.Helper()
	raw, err := json.Marshal(features[field])
	if err != nil {
		t.Fatalf("marshal %s: %v", field, err)
	}
	var decoded map[string][]any
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("unmarshal %s: %v", field, err)
	}
	return decoded[string(reqcommon.ModalityImage)]
}

// The invariant guard render runs before the pipeline reads entries. An
// untagged entry is an error rather than defaulted, because every reader keys
// per-modality pairing on the field and a default would splice into another
// modality's index sequence. Not ErrBadRequest: both producers set the field, so
// reaching the guard means a coordinator bug.
func TestValidateEntryModalities(t *testing.T) {
	entries := []pipeline.MultimodalEntry{
		{Modality: reqcommon.ModalityImage, Hash: "h1"},
		{Hash: "h2"},
	}
	err := validateEntryModalities(entries)
	if err == nil {
		t.Fatal("expected an error for an entry with no modality")
	}
	if !strings.Contains(err.Error(), "h2") {
		t.Errorf("error should name the offending entry, got %v", err)
	}
	if errors.Is(err, pipeline.ErrBadRequest) {
		t.Error("an entry with no modality is a coordinator bug, not ErrBadRequest")
	}

	entries[1].Modality = reqcommon.ModalityAudio
	if err := validateEntryModalities(entries); err != nil {
		t.Errorf("expected no error for fully tagged entries, got %v", err)
	}
	if err := validateEntryModalities(nil); err != nil {
		t.Errorf("expected no error for no entries, got %v", err)
	}
}

// A synthetic response carrying both image and audio feature slices must come
// back tagged with the right modality, in deterministic order (sorted by
// modality key).
func TestExtractMultimodalEntries_MultiModalityResponse(t *testing.T) {
	features := map[string]any{
		"mm_hashes": map[string]any{
			string(reqcommon.ModalityImage): []any{"img-a", "img-b"},
			string(reqcommon.ModalityAudio): []any{"aud-a"},
		},
		"mm_placeholders": map[string]any{
			string(reqcommon.ModalityImage): []any{
				map[string]any{"offset": float64(1), "length": float64(2)},
				map[string]any{"offset": float64(4), "length": float64(2)},
			},
			string(reqcommon.ModalityAudio): []any{
				map[string]any{"offset": float64(7), "length": float64(5)},
			},
		},
		"kwargs_data": map[string]any{
			string(reqcommon.ModalityImage): []any{"k-img-a", "k-img-b"},
			string(reqcommon.ModalityAudio): []any{"k-aud-a"},
		},
	}
	entries, err := extractMultimodalEntries(features)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(entries) != 3 {
		t.Fatalf("expected 3 entries (2 image + 1 audio), got %d", len(entries))
	}
	// Modalities sorted alphabetically -> audio before image.
	if entries[0].Modality != reqcommon.ModalityAudio {
		t.Errorf("entries[0].Modality = %q, want %q", entries[0].Modality, reqcommon.ModalityAudio)
	}
	if entries[0].Hash != "aud-a" {
		t.Errorf("entries[0].Hash = %q, want aud-a", entries[0].Hash)
	}
	if entries[1].Modality != reqcommon.ModalityImage || entries[1].Hash != "img-a" {
		t.Errorf("entries[1] = (%q, %q), want (image, img-a)", entries[1].Modality, entries[1].Hash)
	}
	if entries[2].Modality != reqcommon.ModalityImage || entries[2].Hash != "img-b" {
		t.Errorf("entries[2] = (%q, %q), want (image, img-b)", entries[2].Modality, entries[2].Hash)
	}
}

// A modality that mm_hashes leaves out: dropping it would strip the item from
// the prefill and decode bodies while its placeholder tokens stay in token_ids.
func TestExtractMultimodalEntries_UnhashedModalityRejected(t *testing.T) {
	placeholder := func(offset, length int) any {
		return map[string]any{"offset": float64(offset), "length": float64(length)}
	}

	tests := []struct {
		name     string
		features map[string]any
	}{
		{
			name: "mm_placeholders_only",
			features: map[string]any{
				"mm_hashes": map[string]any{string(reqcommon.ModalityImage): []any{"img-a"}},
				"mm_placeholders": map[string]any{
					string(reqcommon.ModalityImage): []any{placeholder(1, 2)},
					string(reqcommon.ModalityAudio): []any{placeholder(4, 2)},
				},
			},
		},
		{
			name: "kwargs_data_only",
			features: map[string]any{
				"mm_hashes":       map[string]any{string(reqcommon.ModalityImage): []any{"img-a"}},
				"mm_placeholders": map[string]any{string(reqcommon.ModalityImage): []any{placeholder(1, 2)}},
				"kwargs_data": map[string]any{
					string(reqcommon.ModalityImage): []any{"k-img-a"},
					string(reqcommon.ModalityAudio): []any{"k-aud-a"},
				},
			},
		},
		{
			name: "no_mm_hashes_at_all",
			features: map[string]any{
				"mm_placeholders": map[string]any{string(reqcommon.ModalityAudio): []any{placeholder(1, 2)}},
			},
		},
		{
			name: "empty_hash_list_with_placeholder",
			features: map[string]any{
				"mm_hashes":       map[string]any{string(reqcommon.ModalityAudio): []any{}},
				"mm_placeholders": map[string]any{string(reqcommon.ModalityAudio): []any{placeholder(1, 2)}},
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			entries, err := extractMultimodalEntries(tc.features)
			if err == nil {
				t.Fatalf("expected an error, got entries %v", entries)
			}
			if !errors.Is(err, pipeline.ErrBadRequest) {
				t.Fatalf("expected ErrBadRequest, got %v", err)
			}
		})
	}
}

// A features map naming a modality with the empty string. The key becomes
// MultimodalEntry.Modality and features is client-supplied on the generate path,
// so this is the boundary that has to reject it, as a client error: otherwise a
// client could manufacture the untagged entry every reader treats as a bug.
//
// The null cases pin the check's position. A null value is a skip for a named
// modality, and while that skip ran first an empty key paired with null returned
// before the key was judged, so {"": null} was accepted while {"": []} was
// refused. The subtests cover both shapes in each field carrying modality keys.
func TestExtractMultimodalEntries_EmptyModalityKeyRejected(t *testing.T) {
	placeholder := func(offset, length int) any {
		return map[string]any{"offset": float64(offset), "length": float64(length)}
	}

	for _, tc := range []struct {
		name     string
		features map[string]any
	}{
		{
			name: "mm_hashes",
			features: map[string]any{
				"mm_hashes":       map[string]any{"": []any{"img-a"}},
				"mm_placeholders": map[string]any{"": []any{placeholder(1, 2)}},
			},
		},
		{
			name: "alongside_a_named_modality",
			features: map[string]any{
				"mm_hashes": map[string]any{
					string(reqcommon.ModalityImage): []any{"img-a"},
					"":                              []any{"ghost"},
				},
				"mm_placeholders": map[string]any{
					string(reqcommon.ModalityImage): []any{placeholder(1, 2)},
					"":                              []any{placeholder(4, 2)},
				},
			},
		},
		{
			name:     "mm_hashes_null_value",
			features: map[string]any{"mm_hashes": map[string]any{"": nil}},
		},
		{
			// The named modality is fully formed in every field, so the empty
			// key is the only thing left to object to. Otherwise the request
			// fails for a missing mm_placeholders[image] and the subtest would
			// pass whatever order the checks run in.
			name: "mm_placeholders_null_value",
			features: map[string]any{
				"mm_hashes": map[string]any{string(reqcommon.ModalityImage): []any{"img-a"}},
				"mm_placeholders": map[string]any{
					string(reqcommon.ModalityImage): []any{placeholder(1, 2)},
					"":                              nil,
				},
			},
		},
		{
			name: "kwargs_data_null_value",
			features: map[string]any{
				"mm_hashes":       map[string]any{string(reqcommon.ModalityImage): []any{"img-a"}},
				"mm_placeholders": map[string]any{string(reqcommon.ModalityImage): []any{placeholder(1, 2)}},
				"kwargs_data":     map[string]any{"": nil},
			},
		},
		{
			name: "null_value_alongside_a_named_modality",
			features: map[string]any{
				"mm_hashes": map[string]any{
					string(reqcommon.ModalityImage): []any{"img-a"},
					"":                              nil,
				},
				"mm_placeholders": map[string]any{
					string(reqcommon.ModalityImage): []any{placeholder(1, 2)},
				},
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			entries, err := extractMultimodalEntries(tc.features)
			if err == nil {
				t.Fatalf("expected an error, got entries %v", entries)
			}
			if !errors.Is(err, pipeline.ErrBadRequest) {
				t.Fatalf("expected ErrBadRequest, got %v", err)
			}
		})
	}
}

// The other half of the branch above: a null value under a NAMED modality means
// the modality is absent, so it is skipped rather than refused and the keys
// beside it still produce their entries.
func TestExtractMultimodalEntries_NamedModalityWithNullValueSkipped(t *testing.T) {
	entries, err := extractMultimodalEntries(map[string]any{
		"mm_hashes": map[string]any{
			string(reqcommon.ModalityImage): []any{"img-a"},
			string(reqcommon.ModalityAudio): nil,
		},
		"mm_placeholders": map[string]any{
			string(reqcommon.ModalityImage): []any{map[string]any{"offset": float64(1), "length": float64(2)}},
		},
	})
	if err != nil {
		t.Fatalf("a named modality with a null value must be skipped, not refused: %v", err)
	}
	if len(entries) != 1 {
		t.Fatalf("expected the image entry alone, got %v", entries)
	}
	if entries[0].Modality != reqcommon.ModalityImage {
		t.Errorf("entry modality = %q, want %q", entries[0].Modality, reqcommon.ModalityImage)
	}
}

// A modality declared with no items: every field agrees on zero, so there is
// nothing to drop and nothing to reject.
func TestExtractMultimodalEntries_EmptyModalityListAccepted(t *testing.T) {
	for _, tc := range []struct {
		name     string
		features map[string]any
	}{
		{
			name:     "placeholders_absent",
			features: map[string]any{"mm_hashes": map[string]any{string(reqcommon.ModalityAudio): []any{}}},
		},
		{
			name: "placeholders_also_empty",
			features: map[string]any{
				"mm_hashes":       map[string]any{string(reqcommon.ModalityAudio): []any{}},
				"mm_placeholders": map[string]any{string(reqcommon.ModalityAudio): []any{}},
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			entries, err := extractMultimodalEntries(tc.features)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if len(entries) != 0 {
				t.Fatalf("expected no entries, got %v", entries)
			}
		})
	}
}

func TestGatewayHeaders(t *testing.T) {
	reqCtx := &pipeline.RequestContext{
		RequestID: "req-1",
		OriginalHeaders: http.Header{
			"X-Custom":       {"v"},
			"X-Request-Id":   {"client-id"},
			"Content-Length": {"12"},
		},
	}

	headers := gatewayHeaders(reqCtx, gateway.PhaseEncode)

	want := map[string]string{
		"x-custom":                    "v",
		reqcommon.RequestIDHeaderKey:  "req-1",
		reqcommon.EPPProfileHeaderKey: gateway.PhaseEncode,
	}
	if len(headers) != len(want) {
		t.Errorf("headers = %v, want %v", headers, want)
	}
	for k, v := range want {
		if headers[k] != v {
			t.Errorf("%s = %q, want %q", k, headers[k], v)
		}
	}

	headers["x-added"] = "1"
	if _, present := gatewayHeaders(reqCtx, gateway.PhaseEncode)["x-added"]; present {
		t.Error("a change to the returned map is visible in the next call")
	}
}

func TestGatewayHeaders_NoClientHeaders(t *testing.T) {
	headers := gatewayHeaders(&pipeline.RequestContext{RequestID: "req-1"}, gateway.PhasePrefill)
	if headers[reqcommon.RequestIDHeaderKey] != "req-1" || headers[reqcommon.EPPProfileHeaderKey] != gateway.PhasePrefill {
		t.Errorf("headers = %v, want the request id and the prefill profile", headers)
	}
}

func TestCheckStatus(t *testing.T) {
	tests := []struct {
		name     string
		status   int
		body     string
		wantBody string
		wantErr  bool
	}{
		{name: "ok", status: http.StatusOK, body: "answer"},
		{name: "client error", status: http.StatusBadRequest, body: "bad prompt", wantBody: "bad prompt", wantErr: true},
		{name: "server error", status: http.StatusServiceUnavailable, body: "overloaded", wantBody: "overloaded", wantErr: true},
		{name: "success status other than 200", status: http.StatusAccepted, wantErr: true},
		{name: "empty error body", status: http.StatusBadGateway, wantErr: true},
		{
			name:     "oversized error body",
			status:   http.StatusInternalServerError,
			body:     strings.Repeat("a", maxErrorBodySize*2),
			wantBody: strings.Repeat("a", maxErrorBodySize),
			wantErr:  true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			resp := &http.Response{StatusCode: tt.status, Body: io.NopCloser(strings.NewReader(tt.body))}

			err := checkStatus(RenderStepName, resp)
			if !tt.wantErr {
				if err != nil {
					t.Fatalf("checkStatus: %v", err)
				}
				// The body of a 200 response stays unread for the caller.
				if body, _ := io.ReadAll(resp.Body); string(body) != tt.body {
					t.Errorf("response body = %q, want %q", body, tt.body)
				}
				return
			}
			var upstream *pipeline.UpstreamError
			if !errors.As(err, &upstream) {
				t.Fatalf("error = %v, want a pipeline.UpstreamError", err)
			}
			if upstream.Step != RenderStepName || upstream.StatusCode != tt.status || upstream.Body != tt.wantBody {
				t.Errorf("error = {Step: %q, StatusCode: %d, len(Body): %d}, want {%q, %d, %d}",
					upstream.Step, upstream.StatusCode, len(upstream.Body), RenderStepName, tt.status, len(tt.wantBody))
			}
		})
	}
}

// testGatewayRequest is the base request of the postToGateway tests.
var testGatewayRequest = gatewayRequest{
	step:     PrefillStepName,
	upstream: coordmetrics.UpstreamPrefill,
	path:     reqcommon.PathCompletions,
	body:     [][]byte{[]byte(`{}`)},
}

// captureLogger returns a logger and a function that returns the lines that
// the logger recorded. The lock permits the concurrent encode sub-requests.
func captureLogger(verbosity int) (logr.Logger, func() []string) {
	var mu sync.Mutex
	var records []string
	logger := funcr.New(func(_, args string) {
		mu.Lock()
		defer mu.Unlock()
		records = append(records, args)
	}, funcr.Options{Verbosity: verbosity})
	return logger, func() []string {
		mu.Lock()
		defer mu.Unlock()
		return slices.Clone(records)
	}
}

func countRecords(records []string, substrs ...string) int {
	n := 0
	for _, record := range records {
		missing := func(substr string) bool { return !strings.Contains(record, substr) }
		if !slices.ContainsFunc(substrs, missing) {
			n++
		}
	}
	return n
}

func TestPostToGateway_ReturnsResponse(t *testing.T) {
	var gotPath, gotBody, gotHeader string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		gotPath, gotBody, gotHeader = r.URL.Path, string(body), r.Header.Get("x-custom")
		_, _ = w.Write([]byte("answer"))
	}))
	defer server.Close()

	req := testGatewayRequest
	req.body = [][]byte{[]byte(`{"model":`), []byte(`"m"}`)}
	req.headers = map[string]string{"x-custom": "v"}
	resp, err := postToGateway(context.Background(), logr.Discard(), gateway.New(config.GatewayConfig{Address: server.URL}), req)
	if err != nil {
		t.Fatalf("postToGateway: %v", err)
	}
	defer resp.Body.Close()

	if gotPath != reqcommon.PathCompletions || gotBody != `{"model":"m"}` || gotHeader != "v" {
		t.Errorf("gateway got path=%q body=%q x-custom=%q", gotPath, gotBody, gotHeader)
	}
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read response body: %v", err)
	}
	if string(body) != "answer" {
		t.Errorf("response body = %q, want %q", body, "answer")
	}
}

func TestPostToGateway_DebugRecord(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	defer server.Close()
	gwClient := gateway.New(config.GatewayConfig{Address: server.URL})

	tests := []struct {
		name        string
		verbosity   int
		logMsg      string
		body        [][]byte
		headers     map[string]string
		wantMsg     string
		wantKeys    []string
		wantRecords int
	}{
		{
			name:        "message from the caller",
			verbosity:   logutil.DEBUG,
			logMsg:      "sub-request body",
			body:        [][]byte{[]byte(`{"model":`), []byte(`"m"}`)},
			headers:     map[string]string{reqcommon.EPPProfileHeaderKey: gateway.PhaseEncode},
			wantMsg:     "sub-request body",
			wantKeys:    []string{`"index"=2`, `"path"="` + reqcommon.PathCompletions + `"`, `"bodyLen"=13`},
			wantRecords: 1,
		},
		{name: "below debug", verbosity: logutil.VERBOSE, logMsg: "request body", wantMsg: "request body"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			logger, records := captureLogger(tt.verbosity)

			req := testGatewayRequest
			req.logMsg, req.body, req.headers = tt.logMsg, tt.body, tt.headers
			resp, err := postToGateway(context.Background(), logger.WithValues("index", 2), gwClient, req)
			if err != nil {
				t.Fatalf("postToGateway: %v", err)
			}
			resp.Body.Close()

			want := append([]string{fmt.Sprintf(`"msg"=%q`, tt.wantMsg)}, tt.wantKeys...)
			if got := countRecords(records(), want...); got != tt.wantRecords {
				t.Errorf("%d records contain %v, want %d, records=%v", got, want, tt.wantRecords, records())
			}
		})
	}
}

func TestPostToGateway_StatusIsUpstreamError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer server.Close()

	req := testGatewayRequest
	req.step = "encode[2]"
	resp, err := postToGateway(context.Background(), logr.Discard(), gateway.New(config.GatewayConfig{Address: server.URL}), req)
	if resp != nil {
		resp.Body.Close()
		t.Error("expected no response with an error")
	}
	var upstream *pipeline.UpstreamError
	if !errors.As(err, &upstream) {
		t.Fatalf("error = %v, want a pipeline.UpstreamError", err)
	}
	if upstream.Step != req.step || upstream.StatusCode != http.StatusServiceUnavailable {
		t.Errorf("error = {Step: %q, StatusCode: %d}, want {%q, %d}",
			upstream.Step, upstream.StatusCode, req.step, http.StatusServiceUnavailable)
	}
}

func TestPostToGateway_TransportError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	gwClient := gateway.New(config.GatewayConfig{Address: server.URL})
	server.Close()

	cancelled, cancel := context.WithCancel(t.Context())
	cancel()
	expired, stop := context.WithDeadline(t.Context(), time.Time{})
	defer stop()
	for _, tt := range []struct {
		name string
		ctx  context.Context
	}{
		{"gateway_unreachable", t.Context()},
		{"context_cancelled", cancelled},
		{"context_expired", expired},
	} {
		t.Run(tt.name, func(t *testing.T) {
			resp, err := postToGateway(tt.ctx, logr.Discard(), gwClient, testGatewayRequest)
			if resp != nil {
				resp.Body.Close()
				t.Error("expected no response with an error")
			}
			var upstream *pipeline.UpstreamError
			if !errors.As(err, &upstream) || upstream.Step != testGatewayRequest.step || upstream.StatusCode != 0 {
				t.Fatalf("expected a status-less upstream error for %s, got %v", testGatewayRequest.step, err)
			}
			if cause := tt.ctx.Err(); cause != nil && !errors.Is(err, cause) {
				t.Errorf("error %v does not wrap %v", err, cause)
			}
			if pipeline.IsClientCancellation(tt.ctx, err) != (tt.ctx.Err() != nil) {
				t.Errorf("incorrect cancellation classification for %v", err)
			}
		})
	}
}

const capturedRevision = "ready-revision"

// newCapturedRevisionRequestContext returns a request context that has
// captured DisaggregatedRevisionHeaderKey from an earlier step's response.
func newCapturedRevisionRequestContext(t *testing.T) *pipeline.RequestContext {
	t.Helper()
	p, err := pipeline.NewWithForwardResponseHeaders(nil, []string{reqcommon.DisaggregatedRevisionHeaderKey})
	if err != nil {
		t.Fatalf("NewWithForwardResponseHeaders: %v", err)
	}
	reqCtx := &pipeline.RequestContext{
		RequestID:    "req-routing-auth",
		OriginalPath: reqcommon.PathChatCompletions,
	}
	if err := p.Execute(t.Context(), reqCtx); err != nil {
		t.Fatalf("Execute: %v", err)
	}
	reqCtx.CaptureResponseHeaders(http.Header{
		http.CanonicalHeaderKey(reqcommon.DisaggregatedRevisionHeaderKey): {capturedRevision},
	})
	return reqCtx
}

func TestGatewayHeaders_IncludesCapturedRoutingAuthMetadata(t *testing.T) {
	reqCtx := newCapturedRevisionRequestContext(t)

	headers := gatewayHeaders(reqCtx, gateway.PhaseDecode)

	if got := headers[reqcommon.DisaggregatedRevisionHeaderKey]; got != capturedRevision {
		t.Fatalf("%s = %q, want %q", reqcommon.DisaggregatedRevisionHeaderKey, got, capturedRevision)
	}
	want := url.Values{reqcommon.DisaggregatedRevisionHeaderKey: {capturedRevision}}.Encode()
	if got := headers[reqcommon.TrustedRoutingAuthHeaderKey]; got != want {
		t.Fatalf("%s = %q, want %q", reqcommon.TrustedRoutingAuthHeaderKey, got, want)
	}
}

// isEmbedMask is the per-position mask the is_embed tests send: a 6-position
// video span with 4 embeddings and 2 timestamp text tokens. Uneven counts so a
// count of the false entries differs from the true ones.
var isEmbedMask = []bool{false, true, true, true, true, false}

// emittedVideoPlaceholder round-trips features through JSON, as the wire does,
// and returns the raw fields of mm_placeholders.video[0].
func emittedVideoPlaceholder(t *testing.T, features any) map[string]json.RawMessage {
	t.Helper()
	raw, err := json.Marshal(features)
	if err != nil {
		t.Fatalf("marshal features: %v", err)
	}
	var got struct {
		MMPlaceholders map[string][]map[string]json.RawMessage `json:"mm_placeholders"`
	}
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatalf("unmarshal features %s: %v", raw, err)
	}
	if len(got.MMPlaceholders["video"]) != 1 {
		t.Fatalf("want one video placeholder, got %s", raw)
	}
	return got.MMPlaceholders["video"][0]
}

// assertIsEmbed checks the emitted is_embed key: absent when want is nil,
// since vLLM reads an absent mask as "every position takes an embedding".
func assertIsEmbed(t *testing.T, p map[string]json.RawMessage, want []bool) {
	t.Helper()
	rawMask, ok := p["is_embed"]
	if want == nil {
		if ok {
			t.Errorf("is_embed = %s, want key absent", rawMask)
		}
		return
	}
	if !ok {
		t.Fatalf("is_embed missing from emitted placeholder %v, want %v", p, want)
	}
	// Compare the raw JSON: decoding into []bool would read a null entry as false.
	wantJSON, err := json.Marshal(want)
	if err != nil {
		t.Fatal(err)
	}
	if string(rawMask) != string(wantJSON) {
		t.Errorf("is_embed = %s, want %s", rawMask, wantJSON)
	}
}

// clientVideoFeatures is a client's tokens-in features with one 6-position
// video span; isEmbed is the raw JSON of the mask, or "" to leave it out.
func clientVideoFeatures(t *testing.T, isEmbed string) map[string]any {
	t.Helper()
	placeholder := `{"offset":4,"length":6}`
	if isEmbed != "" {
		placeholder = `{"offset":4,"length":6,"is_embed":` + isEmbed + `}`
	}
	var f map[string]any
	if err := json.Unmarshal([]byte(`{"mm_hashes":{"video":["vidhash"]},"mm_placeholders":{"video":[`+placeholder+`]},"kwargs_data":{"video":["KW"]}}`), &f); err != nil {
		t.Fatalf("unmarshal features: %v", err)
	}
	return f
}

// A client's tokens-in is_embed mask reaches the prefill features unchanged; a
// null or absent mask sends no key, so the entry has offset and length only.
func TestClientIsEmbedMaskReachesPrefill(t *testing.T) {
	for _, tc := range []struct {
		name    string
		isEmbed string
		want    []bool
	}{
		{name: "mask_forwarded", isEmbed: `[false,true,true,true,true,false]`, want: isEmbedMask},
		{name: "null_mask_sends_no_key", isEmbed: `null`},
		{name: "absent_mask_sends_no_key", isEmbed: ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			entries, err := extractMultimodalEntries(clientVideoFeatures(t, tc.isEmbed))
			if err != nil {
				t.Fatalf("extractMultimodalEntries: %v", err)
			}
			assertIsEmbed(t, emittedVideoPlaceholder(t, buildPrefillMMFeatures(entries, nil)), tc.want)
		})
	}
}

// The coordinator requires exactly length JSON booleans (vLLM checks the same
// length), so it answers 400 at parse time instead of forwarding a bad mask.
func TestClientIsEmbedMaskRejected(t *testing.T) {
	for _, tc := range []struct {
		name    string
		isEmbed string
		errText string
	}{
		{name: "shorter_than_length", isEmbed: `[false,false,true,true,false]`, errText: "has 5 entries, want length 6"},
		{name: "longer_than_length", isEmbed: `[false,true,true,true,true,false,true]`, errText: "has 7 entries, want length 6"},
		{name: "non_bool_entry", isEmbed: `[true,"x",true,true,false,true]`, errText: "entry 1 must be a boolean"},
		{name: "null_entry", isEmbed: `[null,false,true,true,false,true]`, errText: "entry 0 must be a boolean"},
		{name: "not_an_array", isEmbed: `"x"`, errText: "must be an array of booleans or null"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := extractMultimodalEntries(clientVideoFeatures(t, tc.isEmbed))
			if !errors.Is(err, pipeline.ErrBadRequest) {
				t.Errorf("err = %v, want ErrBadRequest", err)
			}
			if err == nil || !strings.Contains(err.Error(), "is_embed") || !strings.Contains(err.Error(), tc.errText) {
				t.Errorf("err = %v, want it to name is_embed and contain %q", err, tc.errText)
			}
		})
	}
}

// newVideoRenderStep returns a RenderStep whose render server answers with one
// 6-position video span carrying the given is_embed mask.
func newVideoRenderStep(t *testing.T, isEmbed any) pipeline.Step {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"token_ids": []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
			"features": map[string]any{
				"mm_hashes":       map[reqcommon.Modality][]string{reqcommon.ModalityVideo: {"vidhash"}},
				"mm_placeholders": map[reqcommon.Modality][]any{reqcommon.ModalityVideo: {map[string]any{"offset": 4, "length": 6, "is_embed": isEmbed}}},
				"kwargs_data":     map[reqcommon.Modality][]string{reqcommon.ModalityVideo: {"KW"}},
			},
		})
	}))
	t.Cleanup(server.Close)
	step, err := NewRenderStep(nil, map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	step.(*RenderStep).SetServiceAddress(server.URL)
	return step
}

func newVideoRenderRequest() *pipeline.RequestContext {
	return &pipeline.RequestContext{
		OriginalPath:      reqcommon.PathChatCompletions,
		Body:              map[string]any{"model": testModelName, "messages": []any{}},
		Model:             testModelName,
		MultimodalEntries: []pipeline.MultimodalEntry{{Modality: reqcommon.ModalityVideo}},
	}
}

// Render's is_embed mask survives the render step and reaches the encode and
// prefill worker bodies; encode re-bases the span to offset 1. A null mask
// sends no key.
func TestRenderIsEmbedMaskReachesPrefillAndEncode(t *testing.T) {
	for _, tc := range []struct {
		name    string
		isEmbed any
		want    []bool
	}{
		{name: "mask_forwarded", isEmbed: isEmbedMask, want: isEmbedMask},
		{name: "null_mask_sends_no_key", isEmbed: nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var mu sync.Mutex
			bodies := map[string]map[string]any{}
			worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var body map[string]any
				_ = json.NewDecoder(r.Body).Decode(&body)
				phase := r.Header.Get(reqcommon.EPPProfileHeaderKey)
				mu.Lock()
				bodies[phase] = body
				mu.Unlock()
				if phase == gateway.PhaseEncode {
					_ = json.NewEncoder(w).Encode(map[string]any{"ec_transfer_params": map[string]any{"vidhash": map[string]any{"peer_port": 5501}}})
					return
				}
				_ = json.NewEncoder(w).Encode(map[string]any{"kv_transfer_params": map[string]any{"peer_port": 6001}})
			}))
			t.Cleanup(worker.Close)
			gw := gateway.New(config.GatewayConfig{Address: worker.URL})
			params := map[string]any{config.ParamWorkerFormat: config.WorkerFormatTokens, ParamECConnector: ec.NIXL}
			encode, err := NewEncodeStep(gw, params)
			if err != nil {
				t.Fatal(err)
			}
			prefill, err := NewPrefillStep(gw, params)
			if err != nil {
				t.Fatal(err)
			}

			reqCtx := newVideoRenderRequest()
			reqCtx.RequestID = "req-video"
			reqCtx.KVTransferParams = map[string]any{}
			for _, step := range []pipeline.Step{newVideoRenderStep(t, tc.isEmbed), encode, prefill} {
				if err := step.Execute(t.Context(), reqCtx); err != nil {
					t.Fatalf("execute: %v", err)
				}
			}

			for _, phase := range []struct {
				name   string
				offset string
			}{{gateway.PhaseEncode, "1"}, {gateway.PhasePrefill, "4"}} {
				body, ok := bodies[phase.name]
				if !ok {
					t.Fatalf("no %s request reached the worker", phase.name)
				}
				p := emittedVideoPlaceholder(t, body["features"])
				if string(p["offset"]) != phase.offset || string(p["length"]) != "6" {
					t.Errorf("%s span = (offset %s, length %s), want (%s, 6)", phase.name, p["offset"], p["length"], phase.offset)
				}
				assertIsEmbed(t, p, tc.want)
			}
		})
	}
}

// The DEBUG log carries each span and how many positions take an embedding, not
// the mask, which has one element per video token.
func TestRenderDebugLogSummarizesPlaceholders(t *testing.T) {
	for _, tc := range []struct {
		name    string
		isEmbed any
		embeds  int
	}{
		{name: "mask", isEmbed: isEmbedMask, embeds: 4},
		{name: "no_mask", isEmbed: nil, embeds: 6},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var spans []map[string]int
			logger := funcr.NewJSON(func(line string) {
				var entry struct {
					Msg            string           `json:"msg"`
					MMPlaceholders []map[string]int `json:"mm_placeholders"`
				}
				if err := json.Unmarshal([]byte(line), &entry); err != nil {
					t.Errorf("log line %s: %v", line, err)
				}
				if entry.Msg == "response" {
					spans = entry.MMPlaceholders
				}
			}, funcr.Options{Verbosity: logutil.DEBUG})
			if err := newVideoRenderStep(t, tc.isEmbed).Execute(log.IntoContext(t.Context(), logger), newVideoRenderRequest()); err != nil {
				t.Fatal(err)
			}
			want := []map[string]int{{"offset": 4, "length": 6, "embeds": tc.embeds}}
			if !reflect.DeepEqual(spans, want) {
				t.Errorf("logged mm_placeholders = %v, want %v", spans, want)
			}
		})
	}
}

// A render response whose mask does not match its span length fails the
// request in the coordinator rather than reaching a worker. It is an upstream
// fault, so it is not a client ErrBadRequest.
func TestRenderIsEmbedMaskInvalidFails(t *testing.T) {
	for _, tc := range []struct {
		name    string
		isEmbed any
		errText string
	}{
		{name: "shorter_than_length", isEmbed: isEmbedMask[:5], errText: "is_embed has 5 entries, want length 6"},
		{name: "longer_than_length", isEmbed: append(append([]bool{}, isEmbedMask...), true), errText: "is_embed has 7 entries, want length 6"},
		{name: "null_entry", isEmbed: []any{nil, false, true, true, false, true}, errText: "is_embed entry 0 must be a boolean"},
		{name: "not_an_array", isEmbed: "x", errText: "is_embed must be an array of booleans or null"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := newVideoRenderStep(t, tc.isEmbed).Execute(t.Context(), newVideoRenderRequest())
			if err == nil || !strings.Contains(err.Error(), tc.errText) {
				t.Fatalf("err = %v, want it to contain %q", err, tc.errText)
			}
			if errors.Is(err, pipeline.ErrBadRequest) {
				t.Errorf("err = %v, want a non-ErrBadRequest failure", err)
			}
		})
	}
}

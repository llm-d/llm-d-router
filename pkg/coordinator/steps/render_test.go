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
	"math"
	"net"
	"net/http"
	"net/http/httptest"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"

	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

func TestRenderStep_ParsesFullResponse(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != reqcommon.PathChatCompletions+"/render" {
			t.Fatalf("unexpected path: %s", r.URL.Path)
		}
		if r.Header.Get("Content-Type") != "application/json" {
			t.Fatalf("expected application/json content type")
		}

		body, _ := io.ReadAll(r.Body)
		var parsed map[string]any
		_ = json.Unmarshal(body, &parsed)
		if parsed["model"] != "gpt-4o" {
			t.Fatalf("expected model gpt-4o, got %v", parsed["model"])
		}

		_ = json.NewEncoder(w).Encode(map[string]any{
			"token_ids": []int{1, 32000, 32000, 32000, 32000, 32000, 32000, 2345, 6789},
			"features": map[string]any{
				"mm_hashes":       map[reqcommon.Modality][]string{reqcommon.ModalityImage: {"vllm-hash-a", "vllm-hash-b"}},
				"mm_placeholders": map[reqcommon.Modality][]any{reqcommon.ModalityImage: {map[string]any{"offset": 1, "length": 3, "is_embed": []bool{true, false, true}}, map[string]any{"offset": 4, "length": 3, "is_embed": []bool{false, true, true}}}},
				"kwargs_data":     map[reqcommon.Modality][]string{reqcommon.ModalityImage: {testKwargsA, testKwargsB}},
				"mm_metadata":     map[reqcommon.Modality][]string{reqcommon.ModalityImage: {testMetadataA, testMetadataB}},
			},
		})
	}))
	defer server.Close()

	step, err := NewRenderStep(nil, map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	step.(*RenderStep).SetServiceAddress(server.URL)

	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathChatCompletions,
		Body:         map[string]any{"model": "gpt-4o", "messages": []any{}},
		Model:        "gpt-4o",
		MultimodalEntries: []pipeline.MultimodalEntry{
			{Modality: reqcommon.ModalityImage},
			{Modality: reqcommon.ModalityImage},
		},
	}

	err = step.Execute(context.Background(), reqCtx)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// Verify token_ids were stored
	if len(reqCtx.TokenIDs) != 9 {
		t.Fatalf("expected 9 token_ids, got %d", len(reqCtx.TokenIDs))
	}
	if reqCtx.TokenIDs[0] != 1 {
		t.Fatalf("expected BOS=1, got %d", reqCtx.TokenIDs[0])
	}

	// Verify hashes from render response
	if reqCtx.MultimodalEntries[0].Hash != "vllm-hash-a" {
		t.Fatalf("expected hash vllm-hash-a, got %s", reqCtx.MultimodalEntries[0].Hash)
	}
	if reqCtx.MultimodalEntries[1].Hash != "vllm-hash-b" {
		t.Fatalf("expected hash vllm-hash-b, got %s", reqCtx.MultimodalEntries[1].Hash)
	}

	// Verify kwargs_data
	if reqCtx.MultimodalEntries[0].KwargsData != testKwargsA {
		t.Fatalf("expected kwargs_data for entry 0, got %s", reqCtx.MultimodalEntries[0].KwargsData)
	}
	if reqCtx.MultimodalEntries[1].KwargsData != testKwargsB {
		t.Fatalf("expected kwargs_data for entry 1, got %s", reqCtx.MultimodalEntries[1].KwargsData)
	}
	if reqCtx.MultimodalEntries[0].MMMetadata != testMetadataA || reqCtx.MultimodalEntries[1].MMMetadata != testMetadataB {
		t.Fatalf("unexpected mm_metadata: %q / %q", reqCtx.MultimodalEntries[0].MMMetadata, reqCtx.MultimodalEntries[1].MMMetadata)
	}

	// Verify placeholders
	for i, want := range []pipeline.PlaceholderRange{
		{Offset: 1, Length: 3, IsEmbed: []bool{true, false, true}},
		{Offset: 4, Length: 3, IsEmbed: []bool{false, true, true}},
	} {
		if got := reqCtx.MultimodalEntries[i].Placeholder; !reflect.DeepEqual(got, want) {
			t.Errorf("placeholder for entry %d = %+v, want %+v", i, got, want)
		}
	}
}

func TestRenderStep_MismatchedMMMetadata_DegradesInsteadOfFailing(t *testing.T) {
	// mm_metadata is an optimization-only field: the response already carries
	// the kwargs_data fallback, so a renderer that emits a mismatched metadata
	// array costs the optimization, not the request.
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"token_ids": []int{1, 32000, 2345, 6789},
			"features": map[string]any{
				"mm_hashes":       map[reqcommon.Modality][]string{reqcommon.ModalityImage: {"vllm-hash-a", "vllm-hash-b"}},
				"mm_placeholders": map[reqcommon.Modality][]any{reqcommon.ModalityImage: {map[string]any{"offset": 1, "length": 1}, map[string]any{"offset": 2, "length": 1}}},
				"kwargs_data":     map[reqcommon.Modality][]string{reqcommon.ModalityImage: {testKwargsA, testKwargsB}},
				// One metadata item for two entries: wrong shape, must degrade.
				"mm_metadata": map[reqcommon.Modality][]string{reqcommon.ModalityImage: {testMetadataA}},
			},
		})
	}))
	defer server.Close()

	step, _ := NewRenderStep(nil, map[string]any{})
	step.(*RenderStep).SetServiceAddress(server.URL)

	reqCtx := &pipeline.RequestContext{
		OriginalPath:      reqcommon.PathChatCompletions,
		Body:              map[string]any{"model": "gpt-4o", "messages": []any{}},
		Model:             "gpt-4o",
		MultimodalEntries: []pipeline.MultimodalEntry{{Modality: reqcommon.ModalityImage}, {Modality: reqcommon.ModalityImage}},
	}

	if err := step.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("expected the request to succeed with degraded mm_metadata, got %v", err)
	}
	// The degradation drops the whole metadata array: no entry may keep a
	// half-populated metadata slot, since prefill's per-entry choice would
	// then ship mm_metadata without a matching EC guarantee.
	for i, e := range reqCtx.MultimodalEntries {
		if e.MMMetadata != "" {
			t.Fatalf("entry %d metadata: got %q, want empty after degradation", i, e.MMMetadata)
		}
		if e.KwargsData != testKwargsA && e.KwargsData != testKwargsB {
			t.Fatalf("entry %d lost its kwargs_data fallback: %q", i, e.KwargsData)
		}
	}
}

// The chat-completions path with entries in three modalities: each must be
// filled from the response slot matching its modality and per-modality
// position. render.go's multi-modality walker has no other coverage here.
func TestRenderStep_ChatCompletions_MultipleModalities(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"token_ids": []int{1, 32000, 32000, 32000, 51000, 51000, 71000, 71000, 71000},
			"features": map[string]any{
				"mm_hashes": map[reqcommon.Modality][]string{reqcommon.ModalityImage: {"img-hash"},
					reqcommon.ModalityAudio: {"aud-hash"},
					reqcommon.ModalityVideo: {"vid-hash"},
				},
				"mm_placeholders": map[reqcommon.Modality][]any{reqcommon.ModalityImage: {map[string]any{"offset": 1, "length": 3}},
					reqcommon.ModalityAudio: {map[string]any{"offset": 4, "length": 2}},
					reqcommon.ModalityVideo: {map[string]any{"offset": 6, "length": 3}},
				},
				"kwargs_data": map[reqcommon.Modality][]string{reqcommon.ModalityImage: {"aW1n"},
					reqcommon.ModalityAudio: {"YXVk"},
					reqcommon.ModalityVideo: {"dmlk"},
				},
			},
		})
	}))
	defer server.Close()

	step, err := NewRenderStep(nil, map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	step.(*RenderStep).SetServiceAddress(server.URL)

	// Pre-populated in walker order (image, audio, video), as replace_media_urls
	// would produce for a request mixing the three.
	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathChatCompletions,
		Body:         map[string]any{"model": "test-model", "messages": []any{}},
		Model:        "test-model",
		MultimodalEntries: []pipeline.MultimodalEntry{
			{Modality: reqcommon.ModalityImage},
			{Modality: reqcommon.ModalityAudio},
			{Modality: reqcommon.ModalityVideo},
		},
	}

	if err := step.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	want := []struct {
		hash     string
		kwargs   string
		modality reqcommon.Modality
		offset   int
		length   int
	}{
		{"img-hash", "aW1n", reqcommon.ModalityImage, 1, 3},
		{"aud-hash", "YXVk", reqcommon.ModalityAudio, 4, 2},
		{"vid-hash", "dmlk", reqcommon.ModalityVideo, 6, 3},
	}
	for i, w := range want {
		got := reqCtx.MultimodalEntries[i]
		if got.Hash != w.hash || got.KwargsData != w.kwargs ||
			got.Modality != w.modality ||
			got.Placeholder.Offset != w.offset || got.Placeholder.Length != w.length {
			t.Errorf("entry %d = %+v, want hash=%q kwargs=%q modality=%q offset=%d length=%d",
				i, got, w.hash, w.kwargs, w.modality, w.offset, w.length)
		}
	}
}

// Covers the two response checks on this path and the difference between them:
// the aggregate check sums the per-modality slices against the entry count, so
// it catches a wrong total but not a right total sorted into the wrong
// modalities, which is the per-entry guard's job.
//
// Every case but the last keeps all three totals equal to the entry count, so
// only the per-entry guard can reject them, each misfiling a different field.
// short_modality_slice pins the comparison itself: a guard weakened to test only
// for an empty slice would answer it with the previous entry's hash. A malformed
// render response is the service's fault, so these are plain errors.
func TestRenderStep_ChatCompletions_RejectsWrongModalitySplit(t *testing.T) {
	placeholder := func(offset, length int) any {
		return map[string]any{"offset": offset, "length": length}
	}
	imageAudio := []pipeline.MultimodalEntry{{Modality: reqcommon.ModalityImage}, {Modality: reqcommon.ModalityAudio}}

	for _, tc := range []struct {
		name     string
		entries  []pipeline.MultimodalEntry
		features map[string]any
		wantMsg  string
	}{
		{
			// Both hashes tagged audio. Totals are 2, so the aggregate check
			// passes, but the image entry finds an absent (nil) image slice.
			name:    "hashes_under_wrong_modality",
			entries: imageAudio,
			features: map[string]any{
				"mm_hashes":       map[reqcommon.Modality][]string{reqcommon.ModalityAudio: {"aud-hash", "img-hash"}},
				"mm_placeholders": map[reqcommon.Modality][]any{reqcommon.ModalityAudio: {placeholder(1, 3), placeholder(4, 2)}},
				"kwargs_data":     map[reqcommon.Modality][]string{reqcommon.ModalityAudio: {"YXVk", "aW1n"}},
			},
			wantMsg: string(reqcommon.ModalityImage),
		},
		{
			// Two image entries but one image hash, and the audio slice absorbs
			// the extra. Totals are 3, and the image slice is present and one
			// short, so rejecting requires comparing idx against its length.
			name: "short_modality_slice",
			entries: []pipeline.MultimodalEntry{
				{Modality: reqcommon.ModalityImage}, {Modality: reqcommon.ModalityImage}, {Modality: reqcommon.ModalityAudio},
			},
			features: map[string]any{
				"mm_hashes": map[reqcommon.Modality][]string{reqcommon.ModalityImage: {"img-hash"},
					reqcommon.ModalityAudio: {"aud-hash", "extra-hash"},
				},
				"mm_placeholders": map[reqcommon.Modality][]any{reqcommon.ModalityImage: {placeholder(1, 3)},
					reqcommon.ModalityAudio: {placeholder(4, 2), placeholder(6, 2)},
				},
				"kwargs_data": map[reqcommon.Modality][]string{reqcommon.ModalityImage: {"aW1n"},
					reqcommon.ModalityAudio: {"YXVk", "ZXh0"},
				},
			},
			wantMsg: string(reqcommon.ModalityImage),
		},
		{
			// Hashes and placeholders split correctly; kwargs_data puts both
			// items under image, so the audio entry runs out on kwargs alone.
			name:    "kwargs_split_disagrees",
			entries: imageAudio,
			features: map[string]any{
				"mm_hashes": map[reqcommon.Modality][]string{reqcommon.ModalityImage: {"img-hash"},
					reqcommon.ModalityAudio: {"aud-hash"},
				},
				"mm_placeholders": map[reqcommon.Modality][]any{reqcommon.ModalityImage: {placeholder(1, 3)},
					reqcommon.ModalityAudio: {placeholder(4, 2)},
				},
				"kwargs_data": map[reqcommon.Modality][]string{reqcommon.ModalityImage: {"aW1n", "YXVk"}},
			},
			wantMsg: string(reqcommon.ModalityAudio),
		},
		{
			// Three hashes for two entries: the aggregate check rejects this
			// before the per-entry walk starts.
			name:    "total_count_mismatch",
			entries: imageAudio,
			features: map[string]any{
				"mm_hashes": map[reqcommon.Modality][]string{reqcommon.ModalityImage: {"img-hash", "extra-hash"},
					reqcommon.ModalityAudio: {"aud-hash"},
				},
				"mm_placeholders": map[reqcommon.Modality][]any{reqcommon.ModalityImage: {placeholder(1, 3)},
					reqcommon.ModalityAudio: {placeholder(4, 2)},
				},
				"kwargs_data": map[reqcommon.Modality][]string{reqcommon.ModalityImage: {"aW1n"},
					reqcommon.ModalityAudio: {"YXVk"},
				},
			},
			wantMsg: "mm_hashes",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				_ = json.NewEncoder(w).Encode(map[string]any{
					"token_ids": []int{1, 32000, 32000, 32000, 51000, 51000},
					"features":  tc.features,
				})
			}))
			defer server.Close()

			step, err := NewRenderStep(nil, map[string]any{})
			if err != nil {
				t.Fatal(err)
			}
			step.(*RenderStep).SetServiceAddress(server.URL)

			reqCtx := &pipeline.RequestContext{
				OriginalPath: reqcommon.PathChatCompletions,
				Body:         map[string]any{"model": "test-model", "messages": []any{}},
				Model:        "test-model",
				// Cloned: Execute fills entries in place as it walks, and the
				// two-entry fixture is shared between cases.
				MultimodalEntries: slices.Clone(tc.entries),
			}

			err = step.Execute(context.Background(), reqCtx)
			if err == nil {
				t.Fatalf("expected an error, got entries %+v", reqCtx.MultimodalEntries)
			}
			if !strings.Contains(err.Error(), tc.wantMsg) {
				t.Errorf("error %q should name %q", err, tc.wantMsg)
			}
			if errors.Is(err, pipeline.ErrBadRequest) {
				t.Errorf("a malformed render response is not a client error, got %v", err)
			}
		})
	}
}

// mm_metadata degrades instead of failing, so this case cannot live in
// TestRenderStep_ChatCompletions_RejectsWrongModalitySplit. Two image entries
// and one audio entry, with all three metadata items filed under image: the
// totals match, which is the shape the aggregate check does not catch. Pairing
// must follow this modality's slice, and a length mismatch drops metadata
// rather than attaching another modality's blob. The sibling fields stay on
// their own modality slots.
func TestRenderStep_ChatCompletions_MMMetadataWrongModalityDegrades(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"token_ids": []int{1, 32000, 32000, 32000, 51000, 51000},
			"features": map[string]any{
				"mm_hashes": map[reqcommon.Modality][]string{
					reqcommon.ModalityImage: {"img-hash-0", "img-hash-1"},
					reqcommon.ModalityAudio: {"aud-hash"},
				},
				"mm_placeholders": map[reqcommon.Modality][]any{
					reqcommon.ModalityImage: {
						map[string]any{"offset": 1, "length": 3},
						map[string]any{"offset": 4, "length": 3},
					},
					reqcommon.ModalityAudio: {
						map[string]any{"offset": 7, "length": 2},
					},
				},
				"kwargs_data": map[reqcommon.Modality][]string{
					reqcommon.ModalityImage: {"aW1nMA", "aW1nMQ"},
					reqcommon.ModalityAudio: {"YXVk"},
				},
				"mm_metadata": map[reqcommon.Modality][]string{
					reqcommon.ModalityImage: {"AUD-META", "img-meta0", "img-meta1"},
				},
			},
		})
	}))
	defer server.Close()

	step, err := NewRenderStep(nil, map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	step.(*RenderStep).SetServiceAddress(server.URL)

	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathChatCompletions,
		Body:         map[string]any{"model": "test-model", "messages": []any{}},
		Model:        "test-model",
		MultimodalEntries: []pipeline.MultimodalEntry{
			{Modality: reqcommon.ModalityImage},
			{Modality: reqcommon.ModalityImage},
			{Modality: reqcommon.ModalityAudio},
		},
	}

	if err := step.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("expected the request to succeed with degraded mm_metadata, got %v", err)
	}

	want := []struct {
		hash       string
		kwargs     string
		modality   reqcommon.Modality
		offset     int
		length     int
		mmMetadata string
	}{
		{hash: "img-hash-0", kwargs: "aW1nMA", modality: reqcommon.ModalityImage, offset: 1, length: 3, mmMetadata: ""},
		{hash: "img-hash-1", kwargs: "aW1nMQ", modality: reqcommon.ModalityImage, offset: 4, length: 3, mmMetadata: ""},
		{hash: "aud-hash", kwargs: "YXVk", modality: reqcommon.ModalityAudio, offset: 7, length: 2, mmMetadata: ""},
	}
	for i, w := range want {
		got := reqCtx.MultimodalEntries[i]
		if got.Hash != w.hash || got.KwargsData != w.kwargs || got.Modality != w.modality ||
			got.Placeholder.Offset != w.offset || got.Placeholder.Length != w.length ||
			got.MMMetadata != w.mmMetadata {
			t.Errorf("entry %d = %+v, want hash=%q kwargs=%q modality=%q offset=%d length=%d mm_metadata=%q",
				i, got, w.hash, w.kwargs, w.modality, w.offset, w.length, w.mmMetadata)
		}
	}
}

// One mispaired modality voids the whole mm_metadata map: the renderer broke
// the field's contract, so a correctly-shaped sibling modality does not keep
// its slice either. The aggregate length check passes here (the ghost video
// key offsets audio's shortfall), so only the per-modality check catches it.
func TestRenderStep_ChatCompletions_MMMetadataOneBadModalityVoidsAll(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"token_ids": []int{1, 32000, 32000, 32000, 51000, 51000},
			"features": map[string]any{
				"mm_hashes": map[reqcommon.Modality][]string{
					reqcommon.ModalityImage: {"img-hash"},
					reqcommon.ModalityAudio: {"aud-hash-0", "aud-hash-1"},
				},
				"mm_placeholders": map[reqcommon.Modality][]any{
					reqcommon.ModalityImage: {map[string]any{"offset": 1, "length": 3}},
					reqcommon.ModalityAudio: {
						map[string]any{"offset": 4, "length": 3},
						map[string]any{"offset": 7, "length": 2},
					},
				},
				"kwargs_data": map[reqcommon.Modality][]string{
					reqcommon.ModalityImage: {"aW1n"},
					reqcommon.ModalityAudio: {"YXVkMA", "YXVkMQ"},
				},
				"mm_metadata": map[reqcommon.Modality][]string{
					// image pairs correctly, audio is short, the ghost video
					// key keeps the aggregate total at 3 == len(entries).
					reqcommon.ModalityImage: {"img-meta"},
					reqcommon.ModalityAudio: {"aud-meta"},
					reqcommon.ModalityVideo: {"vid-meta"},
				},
			},
		})
	}))
	defer server.Close()

	step, err := NewRenderStep(nil, map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	step.(*RenderStep).SetServiceAddress(server.URL)

	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathChatCompletions,
		Body:         map[string]any{"model": "test-model", "messages": []any{}},
		Model:        "test-model",
		MultimodalEntries: []pipeline.MultimodalEntry{
			{Modality: reqcommon.ModalityImage},
			{Modality: reqcommon.ModalityAudio},
			{Modality: reqcommon.ModalityAudio},
		},
	}

	if err := step.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("expected the request to succeed with degraded mm_metadata, got %v", err)
	}

	for i, e := range reqCtx.MultimodalEntries {
		if e.MMMetadata != "" {
			t.Errorf("entry %d (modality %s) kept mm_metadata %q; one mispaired modality must void the whole map",
				i, e.Modality, e.MMMetadata)
		}
	}
}

func TestRenderStep_RunsEvenWithNoMultimodal(t *testing.T) {
	var called bool
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		called = true
		_ = json.NewEncoder(w).Encode(map[string]any{
			"token_ids": []int{1, 2345, 6789},
			"features": map[string]any{
				"mm_hashes":       map[reqcommon.Modality][]string{reqcommon.ModalityImage: {}},
				"mm_placeholders": map[reqcommon.Modality][]any{reqcommon.ModalityImage: {}},
				"kwargs_data":     map[reqcommon.Modality][]string{reqcommon.ModalityImage: {}},
			},
		})
	}))
	defer server.Close()

	step, _ := NewRenderStep(nil, map[string]any{})
	step.(*RenderStep).SetServiceAddress(server.URL)

	reqCtx := &pipeline.RequestContext{
		OriginalPath:      reqcommon.PathChatCompletions,
		Body:              map[string]any{"model": "test"},
		MultimodalEntries: nil,
	}

	err := step.Execute(context.Background(), reqCtx)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !called {
		t.Fatal("render should be called even without multimodal entries")
	}
	if len(reqCtx.TokenIDs) != 3 {
		t.Fatalf("expected 3 token_ids, got %d", len(reqCtx.TokenIDs))
	}
}

// renderStubCountingCalls answers every render request with token_ids and no
// features, and counts the requests it receives.
func renderStubCountingCalls(t *testing.T, calls *atomic.Int32) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"token_ids":[1,2,3]}`))
	}))
	t.Cleanup(server.Close)
	return server
}

// A request that carries media reaches render with no replace-media-urls step
// ahead of it, so MultimodalEntries is empty. render must refuse before calling
// the renderer, and say how to fix the pipeline, instead of failing on the
// renderer's mm_hashes count.
func TestRenderStep_MediaWithoutReplaceMediaURLs_FailsBeforeRender(t *testing.T) {
	const (
		dataURI  = "data:image/png;base64,aGk="
		imageURL = "https://example.com/cat.png"
	)
	rawChat := json.RawMessage(`[{"role":"user","content":[` +
		`{"type":"text","text":"describe this"},` +
		`{"type":"image_url","image_url":{"url":"` + dataURI + `"}}]}]`)

	for _, tc := range []struct {
		name         string
		path         string
		body         map[string]any
		payload      string
		wantCount    int
		wantLocation string
	}{
		{
			name: "chat_data_uri_decoded",
			path: reqcommon.PathChatCompletions,
			body: map[string]any{"model": "test", "messages": []any{
				map[string]any{"role": "user", "content": []any{
					map[string]any{"type": "text", "text": "describe this"},
					map[string]any{"type": "image_url", "image_url": map[string]any{"url": dataURI}},
				}},
			}},
			payload:      dataURI,
			wantCount:    1,
			wantLocation: "message 0 content part 1",
		},
		{
			name:         "chat_data_uri_raw_message",
			path:         reqcommon.PathChatCompletions,
			body:         map[string]any{"model": "test", "messages": rawChat},
			payload:      dataURI,
			wantCount:    1,
			wantLocation: "message 0 content part 1",
		},
		{
			name: "chat_http_url",
			path: reqcommon.PathChatCompletions,
			body: map[string]any{"model": "test", "messages": []any{
				map[string]any{"role": "user", "content": []any{
					map[string]any{"type": "image_url", "image_url": map[string]any{"url": imageURL}},
				}},
			}},
			payload:      imageURL,
			wantCount:    1,
			wantLocation: "message 0 content part 0",
		},
		{
			name: "chat_untyped_shorthand",
			path: reqcommon.PathChatCompletions,
			body: map[string]any{"model": "test", "messages": []any{
				map[string]any{"role": "user", "content": []any{
					map[string]any{"image_url": imageURL},
				}},
			}},
			payload:      imageURL,
			wantCount:    1,
			wantLocation: "message 0 content part 0",
		},
		{
			name: "chat_input_audio",
			path: reqcommon.PathChatCompletions,
			body: map[string]any{"model": "test", "messages": []any{
				map[string]any{"role": "user", "content": []any{
					map[string]any{"type": "input_audio", "input_audio": map[string]any{"data": "aGk=", "format": "wav"}},
				}},
			}},
			payload:      "aGk=",
			wantCount:    1,
			wantLocation: "message 0 content part 0",
		},
		{
			name: "chat_two_images",
			path: reqcommon.PathChatCompletions,
			body: map[string]any{"model": "test", "messages": []any{
				map[string]any{"role": "user", "content": []any{
					map[string]any{"type": "image_url", "image_url": map[string]any{"url": dataURI}},
					map[string]any{"type": "image_url", "image_url": map[string]any{"url": imageURL}},
				}},
			}},
			payload:      dataURI,
			wantCount:    2,
			wantLocation: "message 0 content part 0",
		},
		{
			name: "responses_input_image",
			path: reqcommon.PathResponses,
			body: map[string]any{"model": "test", "input": []any{
				map[string]any{"role": "user", "content": []any{
					map[string]any{"type": "input_image", "image_url": imageURL},
				}},
			}},
			payload:      imageURL,
			wantCount:    1,
			wantLocation: "input item 0 content part 0",
		},
		{
			name: "messages_image_block",
			path: reqcommon.PathMessages,
			body: map[string]any{"model": "test", "max_tokens": 10, "messages": []any{
				map[string]any{"role": "user", "content": []any{
					map[string]any{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/png", "data": "aGk="}},
				}},
			}},
			payload:      "aGk=",
			wantCount:    1,
			wantLocation: "message 0 content part 0",
		},
		{
			name: "responses_input_image_raw_message",
			path: reqcommon.PathResponses,
			body: map[string]any{
				"model": "test",
				"input": json.RawMessage(`[{"role":"user","content":[{"type":"input_image","image_url":"` + dataURI + `"}]}]`),
			},
			payload:      dataURI,
			wantCount:    1,
			wantLocation: "input item 0 content part 0",
		},
		{
			name: "messages_image_block_raw_message",
			path: reqcommon.PathMessages,
			body: map[string]any{
				"model":    "test",
				"messages": json.RawMessage(`[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"iVBORw0KGgoAAAA"}}]}]`),
			},
			payload:      "iVBORw0KGgoAAAA",
			wantCount:    1,
			wantLocation: "message 0 content part 0",
		},
		{
			name: "chat_escaped_media_key_raw_message",
			path: reqcommon.PathChatCompletions,
			body: map[string]any{
				"model":    "test",
				"messages": json.RawMessage(`[{"role":"user","content":[{"type":"image\u005furl","image\u005furl":{"url":"` + dataURI + `"}}]}]`),
			},
			payload:      dataURI,
			wantCount:    1,
			wantLocation: "message 0 content part 0",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Answers as vLLM's renderer does for a request with one image.
			// Without the guard this response becomes "returned 1 mm_hashes but
			// expected 0".
			var calls atomic.Int32
			server := renderStubCountingCalls(t, &calls)

			step, err := NewRenderStep(nil, map[string]any{})
			if err != nil {
				t.Fatal(err)
			}
			step.(*RenderStep).SetServiceAddress(server.URL)

			// MultimodalEntries is nil: no replace-media-urls step ran.
			reqCtx := &pipeline.RequestContext{OriginalPath: tc.path, Body: tc.body}

			err = step.Execute(context.Background(), reqCtx)
			if err == nil {
				t.Fatal("expected an error for a media request with no registered multimodal entries")
			}
			if !strings.Contains(err.Error(), "replace-media-urls") {
				t.Errorf("error should name the missing step, got: %v", err)
			}
			if want := fmt.Sprintf("carries %d media part", tc.wantCount); !strings.Contains(err.Error(), want) {
				t.Errorf("error should report the part count (%q), got: %v", want, err)
			}
			if !strings.Contains(err.Error(), tc.wantLocation) {
				t.Errorf("error should locate the first media part (%q), got: %v", tc.wantLocation, err)
			}
			if errors.Is(err, pipeline.ErrBadRequest) {
				t.Errorf("a pipeline gap is not the client's fault, got ErrBadRequest: %v", err)
			}
			if strings.Contains(err.Error(), tc.payload) {
				t.Errorf("error must not echo the media payload, got: %v", err)
			}
			if got := calls.Load(); got != 0 {
				t.Errorf("render service called %d time(s), want 0", got)
			}
		})
	}
}

// Requests that do not positively show a media part reach the renderer as
// before, with or without a replace-media-urls step.
func TestRenderStep_NoMediaWithoutEntries_CallsRender(t *testing.T) {
	for _, tc := range []struct {
		name string
		path string
		body map[string]any
	}{
		{
			name: "chat_text_only_raw_message",
			path: reqcommon.PathChatCompletions,
			body: map[string]any{"model": "test", "messages": json.RawMessage(
				`[{"role":"user","content":[{"type":"text","text":"describe this"}]}]`)},
		},
		{
			name: "chat_text_only_decoded",
			path: reqcommon.PathChatCompletions,
			body: map[string]any{"model": "test", "messages": []any{
				map[string]any{"role": "user", "content": []any{
					map[string]any{"type": "text", "text": "describe this"},
				}},
			}},
		},
		{
			name: "chat_string_content",
			path: reqcommon.PathChatCompletions,
			body: map[string]any{"model": "test", "messages": []any{
				map[string]any{"role": "user", "content": "describe this"},
			}},
		},
		{
			// The byte gate matches the quoted token inside the text, the walker
			// finds no media part.
			name: "chat_text_naming_a_media_type",
			path: reqcommon.PathChatCompletions,
			body: map[string]any{"model": "test", "messages": json.RawMessage(
				`[{"role":"user","content":[{"type":"text","text":"send an \"image_url\" part"}]}]`)},
		},
		{
			// Valid JSON that the byte gate matches but that is not an array of
			// items, so promptItems cannot walk it.
			name: "chat_messages_not_an_array",
			path: reqcommon.PathChatCompletions,
			body: map[string]any{"model": "test", "messages": json.RawMessage(`{"type":"image_url"}`)},
		},
		{
			name: "responses_string_input",
			path: reqcommon.PathResponses,
			body: map[string]any{"model": "test", "input": "describe this"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			server := renderStubCountingCalls(t, &calls)

			step, err := NewRenderStep(nil, map[string]any{})
			if err != nil {
				t.Fatal(err)
			}
			step.(*RenderStep).SetServiceAddress(server.URL)

			reqCtx := &pipeline.RequestContext{OriginalPath: tc.path, Body: tc.body}

			if err := step.Execute(context.Background(), reqCtx); err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got := calls.Load(); got != 1 {
				t.Errorf("render service called %d time(s), want 1", got)
			}
		})
	}
}

func TestRenderStep_Responses_CallsRender(t *testing.T) {
	var called bool
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		called = true
		if r.URL.Path != reqcommon.PathResponses+"/render" {
			t.Fatalf("unexpected path: %s", r.URL.Path)
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"token_ids": []int{1, 2345, 6789},
			"features": map[string]any{
				"mm_hashes":       map[reqcommon.Modality][]string{reqcommon.ModalityImage: {}},
				"mm_placeholders": map[reqcommon.Modality][]any{reqcommon.ModalityImage: {}},
				"kwargs_data":     map[reqcommon.Modality][]string{reqcommon.ModalityImage: {}},
			},
		})
	}))
	defer server.Close()

	step, _ := NewRenderStep(nil, map[string]any{})
	step.(*RenderStep).SetServiceAddress(server.URL)

	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathResponses,
		Body:         map[string]any{"model": "test", "input": "describe this"},
	}

	err := step.Execute(context.Background(), reqCtx)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !called {
		t.Fatal("render should be called for a responses request")
	}
	if len(reqCtx.TokenIDs) != 3 {
		t.Fatalf("expected 3 token_ids, got %d", len(reqCtx.TokenIDs))
	}
}

func TestRenderStep_Messages_CallsRender(t *testing.T) {
	var receivedBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != reqcommon.PathMessages+"/render" {
			t.Fatalf("unexpected path: %s", r.URL.Path)
		}
		_ = json.NewDecoder(r.Body).Decode(&receivedBody)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"token_ids": []int{1, 32000, 32000, 2345},
			"features": map[string]any{
				"mm_hashes":       map[reqcommon.Modality][]string{reqcommon.ModalityImage: {"vllm-hash-a"}},
				"mm_placeholders": map[reqcommon.Modality][]any{reqcommon.ModalityImage: {map[string]any{"offset": 1, "length": 2}}},
				"kwargs_data":     map[reqcommon.Modality][]string{reqcommon.ModalityImage: {"dGVuc29yLWE="}},
			},
		})
	}))
	defer server.Close()

	step, _ := NewRenderStep(nil, map[string]any{})
	step.(*RenderStep).SetServiceAddress(server.URL)

	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathMessages,
		Body: map[string]any{"model": "test", "max_tokens": 10, "messages": []any{
			map[string]any{"role": "user", "content": []any{
				map[string]any{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/png", "data": "aGk="}},
			}},
		}},
		MultimodalEntries: []pipeline.MultimodalEntry{{Modality: reqcommon.ModalityImage}},
	}

	if err := step.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if receivedBody["max_tokens"] != float64(10) {
		t.Fatalf("expected the client's Messages body forwarded to render, got %v", receivedBody)
	}
	if len(reqCtx.TokenIDs) != 4 {
		t.Fatalf("expected 4 token_ids, got %d", len(reqCtx.TokenIDs))
	}
	got := reqCtx.MultimodalEntries[0]
	if got.Hash != "vllm-hash-a" || got.KwargsData != "dGVuc29yLWE=" || got.Placeholder.Offset != 1 || got.Placeholder.Length != 2 {
		t.Fatalf("unexpected multimodal entry: %+v", got)
	}
}

func TestRenderStep_CompletionsTokenArray_SkipsRender(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, _ *http.Request) {
		t.Fatal("render service should not be called for token array prompt")
	}))
	defer server.Close()

	step, _ := NewRenderStep(nil, map[string]any{})
	step.(*RenderStep).SetServiceAddress(server.URL)

	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathCompletions,
		Body: map[string]any{
			"model":  "test",
			"prompt": []any{float64(1), float64(2345), float64(6789)},
		},
	}

	err := step.Execute(context.Background(), reqCtx)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(reqCtx.TokenIDs) != 3 {
		t.Fatalf("expected 3 token_ids, got %d", len(reqCtx.TokenIDs))
	}
	if reqCtx.TokenIDs[0] != 1 || reqCtx.TokenIDs[1] != 2345 || reqCtx.TokenIDs[2] != 6789 {
		t.Fatalf("unexpected token_ids: %v", reqCtx.TokenIDs)
	}
}

func TestRenderStep_CompletionsTokenArray_AboveUint32Rejected(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, _ *http.Request) {
		t.Errorf("render service should not be called for an invalid token array prompt")
	}))
	defer server.Close()

	step, _ := NewRenderStep(nil, map[string]any{})
	step.(*RenderStep).SetServiceAddress(server.URL)

	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathCompletions,
		Body: map[string]any{
			"model":  "test",
			"prompt": []any{float64(1), float64(5000000000)},
		},
	}

	err := step.Execute(context.Background(), reqCtx)
	if err == nil {
		t.Fatal("expected error for a token ID above the uint32 range")
	}
	if !errors.Is(err, pipeline.ErrBadRequest) {
		t.Fatalf("above-range token ID should be a client error: %v", err)
	}
}

func TestRenderStep_OtherAPIs_SkipRender(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		t.Errorf("render service should not be called for %s", reqcommon.PathSGLangGenerate)
	}))
	defer server.Close()

	step, _ := NewRenderStep(nil, map[string]any{})
	step.(*RenderStep).SetServiceAddress(server.URL)

	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathSGLangGenerate,
		Body:         map[string]any{"model": "test", "text": "hello"},
	}

	if err := step.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(reqCtx.TokenIDs) != 0 {
		t.Fatalf("expected no token_ids, got %v", reqCtx.TokenIDs)
	}
}

func TestRenderStep_CompletionsTextPrompt_CallsRender(t *testing.T) {
	var receivedPath string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		receivedPath = r.URL.Path
		_ = json.NewEncoder(w).Encode([]map[string]any{
			{"token_ids": []int{1, 2345, 6789}},
		})
	}))
	defer server.Close()

	step, _ := NewRenderStep(nil, map[string]any{})
	step.(*RenderStep).SetServiceAddress(server.URL)

	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathCompletions,
		Body: map[string]any{
			"model":  "test",
			"prompt": "Hello, world!",
		},
	}

	err := step.Execute(context.Background(), reqCtx)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if receivedPath != reqcommon.PathCompletions+"/render" {
		t.Fatalf("expected %s/render, got %s", reqcommon.PathCompletions, receivedPath)
	}
	if len(reqCtx.TokenIDs) != 3 {
		t.Fatalf("expected 3 token_ids, got %d", len(reqCtx.TokenIDs))
	}
	promptTokens, ok := reqCtx.Body["prompt"].([]uint32)
	if !ok {
		t.Fatalf("expected prompt to be replaced with []uint32, got %T", reqCtx.Body["prompt"])
	}
	if len(promptTokens) != 3 || promptTokens[0] != 1 {
		t.Fatalf("unexpected prompt tokens: %v", promptTokens)
	}
}

func TestRenderStep_CompletionsTextPrompt_PreservesPrompt(t *testing.T) {
	for _, tc := range wireCompletionsPromptCases() {
		promptText, isString := tc.prompt.(string)
		if !isString || len(tc.tokens) == 0 {
			continue
		}
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != reqcommon.PathCompletions+"/render" {
					t.Errorf("unexpected path: %s", r.URL.Path)
				}
				calls.Add(1)
				_ = json.NewEncoder(w).Encode([]map[string]any{
					{"token_ids": tc.tokens},
				})
			}))
			defer server.Close()

			step, err := NewRenderStep(nil, map[string]any{})
			if err != nil {
				t.Fatal(err)
			}
			step.(*RenderStep).SetServiceAddress(server.URL)

			body := map[string]any{"model": "test", reqcommon.FieldPrompt: promptText}
			maps.Copy(body, tc.extra)
			reqCtx := &pipeline.RequestContext{
				OriginalPath: reqcommon.PathCompletions,
				Body:         body,
			}

			if err := step.Execute(t.Context(), reqCtx); err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got := calls.Load(); got != 1 {
				t.Fatalf("render calls = %d, want 1", got)
			}
			if !slices.Equal(reqCtx.TokenIDs, tc.tokens) {
				t.Fatalf("TokenIDs = %v, want %v", reqCtx.TokenIDs, tc.tokens)
			}
			if tc.wantForward {
				got, ok := reqCtx.Body[reqcommon.FieldPrompt].([]uint32)
				if !ok || !slices.Equal(got, tc.tokens) {
					t.Fatalf("prompt = %#v, want []uint32 %v", reqCtx.Body[reqcommon.FieldPrompt], tc.tokens)
				}
				return
			}
			got, ok := reqCtx.Body[reqcommon.FieldPrompt].(string)
			if !ok || got != promptText {
				t.Fatalf("prompt = %#v, want %q", reqCtx.Body[reqcommon.FieldPrompt], promptText)
			}
		})
	}
}

func TestRenderStep_CompletionsTokenArray_EchoTrueSkipsRender(t *testing.T) {
	var calls atomic.Int32
	server := renderStubCountingCalls(t, &calls)

	step, err := NewRenderStep(nil, map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	step.(*RenderStep).SetServiceAddress(server.URL)

	origPrompt := []any{float64(4), float64(5)}
	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathCompletions,
		Body: map[string]any{
			"model":               "test",
			reqcommon.FieldPrompt: origPrompt,
			reqcommon.FieldEcho:   true,
		},
	}

	if err := step.Execute(t.Context(), reqCtx); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got := calls.Load(); got != 0 {
		t.Fatalf("render calls = %d, want 0", got)
	}
	if !slices.Equal(reqCtx.TokenIDs, []uint32{4, 5}) {
		t.Fatalf("TokenIDs = %v, want [4 5]", reqCtx.TokenIDs)
	}
	got, ok := reqCtx.Body[reqcommon.FieldPrompt].([]any)
	if !ok || !slices.Equal(got, origPrompt) {
		t.Fatalf("prompt = %#v, want %#v", reqCtx.Body[reqcommon.FieldPrompt], origPrompt)
	}
}

func TestRenderStep_CompletionsEcho_EnforcesMaxTotalTokens(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		_ = json.NewEncoder(w).Encode([]map[string]any{
			{"token_ids": []int{1, 2, 3, 4, 5}},
		})
	}))
	defer server.Close()

	step, err := NewRenderStep(nil, map[string]any{"max_total_tokens": 3})
	if err != nil {
		t.Fatal(err)
	}
	step.(*RenderStep).SetServiceAddress(server.URL)

	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathCompletions,
		Body: map[string]any{
			"model":               "test",
			reqcommon.FieldPrompt: "hello",
			reqcommon.FieldEcho:   true,
		},
	}

	err = step.Execute(t.Context(), reqCtx)
	if !errors.Is(err, pipeline.ErrBadRequest) {
		t.Fatalf("err = %v, want ErrBadRequest", err)
	}
	if got := calls.Load(); got != 1 {
		t.Fatalf("render calls = %d, want 1", got)
	}
	if got := reqCtx.Body[reqcommon.FieldPrompt]; got != "hello" {
		t.Fatalf("prompt = %#v, want %q", got, "hello")
	}
}

func TestRenderStep_RejectsTooManyTotalTokens_ChatCompletions(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"token_ids": []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
			"features": map[string]any{
				"mm_hashes":       map[reqcommon.Modality][]string{reqcommon.ModalityImage: {}},
				"mm_placeholders": map[reqcommon.Modality][]any{reqcommon.ModalityImage: {}},
				"kwargs_data":     map[reqcommon.Modality][]string{reqcommon.ModalityImage: {}},
			},
		})
	}))
	defer server.Close()

	step, _ := NewRenderStep(nil, map[string]any{"max_total_tokens": 5})
	step.(*RenderStep).SetServiceAddress(server.URL)

	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathChatCompletions,
		Body:         map[string]any{"model": "test"},
	}

	err := step.Execute(context.Background(), reqCtx)
	if err == nil {
		t.Fatal("expected error for exceeding max_total_tokens")
	}
	if !strings.Contains(err.Error(), "too many total tokens") {
		t.Fatalf("unexpected error: %v", err)
	}
	if !strings.Contains(err.Error(), "got 10") || !strings.Contains(err.Error(), "max 5") {
		t.Fatalf("error should include counts: %v", err)
	}
}

func TestRenderStep_RejectsTooManyTotalTokens_CompletionsString(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode([]map[string]any{
			{"token_ids": []int{1, 2, 3, 4, 5, 6, 7}},
		})
	}))
	defer server.Close()

	step, _ := NewRenderStep(nil, map[string]any{"max_total_tokens": 4})
	step.(*RenderStep).SetServiceAddress(server.URL)

	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathCompletions,
		Body:         map[string]any{"model": "test", "prompt": "some text"},
	}

	err := step.Execute(context.Background(), reqCtx)
	if err == nil {
		t.Fatal("expected error for exceeding max_total_tokens")
	}
	if !strings.Contains(err.Error(), "too many total tokens") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestRenderStep_RejectsTooManyTotalTokens_CompletionsTokenArray(t *testing.T) {
	step, _ := NewRenderStep(nil, map[string]any{"max_total_tokens": 2})
	step.(*RenderStep).SetServiceAddress("http://unused")

	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathCompletions,
		Body:         map[string]any{"model": "test", "prompt": []any{float64(1), float64(2), float64(3)}},
	}

	err := step.Execute(context.Background(), reqCtx)
	if err == nil {
		t.Fatal("expected error for exceeding max_total_tokens on token-array prompt")
	}
	if !strings.Contains(err.Error(), "too many total tokens") {
		t.Fatalf("unexpected error: %v", err)
	}
	if !errors.Is(err, pipeline.ErrBadRequest) {
		t.Fatalf("token-limit rejection should be a client error: %v", err)
	}
}

func TestRenderStep_UpstreamErrorCarriesStatus(t *testing.T) {
	// A 5xx is retried once; a 4xx is the request's fault and is not.
	for _, tc := range []struct {
		status    int
		wantCalls int32
	}{
		{status: http.StatusBadRequest, wantCalls: 1},
		{status: http.StatusInternalServerError, wantCalls: 2},
	} {
		status := tc.status
		var calls atomic.Int32
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			calls.Add(1)
			w.WriteHeader(status)
		}))

		step, _ := NewRenderStep(nil, nil)
		step.(*RenderStep).SetServiceAddress(server.URL)

		reqCtx := &pipeline.RequestContext{
			OriginalPath: reqcommon.PathChatCompletions,
			Body:         map[string]any{"model": "test"},
		}

		err := step.Execute(context.Background(), reqCtx)
		server.Close()
		if err == nil {
			t.Fatalf("expected error when render service returns %d", status)
		}
		if errors.Is(err, pipeline.ErrBadRequest) {
			t.Fatalf("upstream failure must not be a coordinator-side bad request: %v", err)
		}
		var upstream *pipeline.UpstreamError
		if !errors.As(err, &upstream) {
			t.Fatalf("expected an UpstreamError, got %v", err)
		}
		if upstream.StatusCode != status {
			t.Fatalf("expected status %d, got %d", status, upstream.StatusCode)
		}
		if upstream.Step != RenderStepName {
			t.Fatalf("expected step %q, got %q", RenderStepName, upstream.Step)
		}
		if got := calls.Load(); got != tc.wantCalls {
			t.Fatalf("status %d: expected %d render calls, got %d", status, tc.wantCalls, got)
		}
	}
}

func TestRenderStep_RetriesTransientFailure(t *testing.T) {
	for _, tc := range []struct {
		name string
		fail func(w http.ResponseWriter, r *http.Request)
	}{
		{name: "server_error", fail: func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusServiceUnavailable) }},
		{name: "dropped_connection", fail: func(w http.ResponseWriter, _ *http.Request) {
			conn, _, err := http.NewResponseController(w).Hijack()
			if err == nil {
				_ = conn.Close()
			}
		}},
		{name: "attempt_timeout", fail: func(_ http.ResponseWriter, r *http.Request) { <-r.Context().Done() }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				body, _ := io.ReadAll(r.Body)
				if calls.Add(1) == 1 {
					tc.fail(w, r)
					return
				}
				if !strings.Contains(string(body), `"model":"test"`) {
					w.WriteHeader(http.StatusTeapot)
					return
				}
				_ = json.NewEncoder(w).Encode(map[string]any{"token_ids": []int{1, 2, 3}})
			}))
			defer server.Close()

			step, err := NewRenderStep(nil, map[string]any{"timeout": "100ms"})
			if err != nil {
				t.Fatal(err)
			}
			step.(*RenderStep).SetServiceAddress(server.URL)
			reqCtx := &pipeline.RequestContext{
				OriginalPath: reqcommon.PathChatCompletions,
				Body:         map[string]any{"model": "test"},
			}

			if err := step.Execute(t.Context(), reqCtx); err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got := calls.Load(); got != 2 {
				t.Fatalf("expected 2 render calls, got %d", got)
			}
			if len(reqCtx.TokenIDs) != 3 {
				t.Fatalf("expected 3 token_ids, got %d", len(reqCtx.TokenIDs))
			}
		})
	}
}

func TestRenderStep_UnreachableServiceIsUnavailable(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := "http://" + ln.Addr().String()
	_ = ln.Close()

	step, err := NewRenderStep(nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	step.(*RenderStep).SetServiceAddress(addr)
	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathChatCompletions,
		Body:         map[string]any{"model": "test"},
	}

	err = step.Execute(t.Context(), reqCtx)
	if !errors.Is(err, pipeline.ErrServiceUnavailable) {
		t.Fatalf("expected ErrServiceUnavailable, got %v", err)
	}
	var upstream *pipeline.UpstreamError
	if !errors.As(err, &upstream) || upstream.Step != RenderStepName {
		t.Fatalf("expected an UpstreamError for step %q, got %v", RenderStepName, err)
	}
}

func TestRenderStep_DroppedConnectionIsNotUnavailable(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		conn, _, err := http.NewResponseController(w).Hijack()
		if err == nil {
			_ = conn.Close()
		}
	}))
	defer server.Close()

	step, err := NewRenderStep(nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	step.(*RenderStep).SetServiceAddress(server.URL)
	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathChatCompletions,
		Body:         map[string]any{"model": "test"},
	}

	err = step.Execute(t.Context(), reqCtx)
	if err == nil || errors.Is(err, pipeline.ErrServiceUnavailable) {
		t.Fatalf("expected a non-ErrServiceUnavailable error, got %v", err)
	}
	if got := calls.Load(); got != 2 {
		t.Fatalf("expected 2 render calls, got %d", got)
	}
}

func TestRenderStep_NonPositiveTimeoutKeepsDialing(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{"token_ids": []int{1, 2, 3}})
	}))
	defer server.Close()

	step, err := NewRenderStep(nil, map[string]any{"timeout": "-1s"})
	if err != nil {
		t.Fatal(err)
	}
	step.(*RenderStep).SetServiceAddress(server.URL)
	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathChatCompletions,
		Body:         map[string]any{"model": "test"},
	}

	if err := step.Execute(t.Context(), reqCtx); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestRenderStep_RejectsTooManyPlaceholderTokens(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"token_ids": []int{1, 100, 100, 100, 100, 100, 100, 100, 200},
			"features": map[string]any{
				"mm_hashes":       map[reqcommon.Modality][]string{reqcommon.ModalityImage: {"h0", "h1"}},
				"mm_placeholders": map[reqcommon.Modality][]any{reqcommon.ModalityImage: {map[string]any{"offset": 1, "length": 4}, map[string]any{"offset": 5, "length": 3}}},
				"kwargs_data":     map[reqcommon.Modality][]string{reqcommon.ModalityImage: {"AAAA", "AAAA"}},
			},
		})
	}))
	defer server.Close()

	step, _ := NewRenderStep(nil, map[string]any{"max_total_placeholder_tokens": 5})
	step.(*RenderStep).SetServiceAddress(server.URL)

	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathChatCompletions,
		Body:         map[string]any{"model": "test"},
		MultimodalEntries: []pipeline.MultimodalEntry{
			{Modality: reqcommon.ModalityImage},
			{Modality: reqcommon.ModalityImage},
		},
	}

	err := step.Execute(context.Background(), reqCtx)
	if err == nil {
		t.Fatal("expected error for exceeding max_total_placeholder_tokens")
	}
	if !strings.Contains(err.Error(), "too many placeholder tokens") {
		t.Fatalf("unexpected error: %v", err)
	}
	if !strings.Contains(err.Error(), "got 7") || !strings.Contains(err.Error(), "max 5") {
		t.Fatalf("error should include counts: %v", err)
	}
}

func TestRenderStep_AllowsAtPlaceholderLimit(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"token_ids": []int{1, 100, 100, 100, 200},
			"features": map[string]any{
				"mm_hashes":       map[reqcommon.Modality][]string{reqcommon.ModalityImage: {"h0"}},
				"mm_placeholders": map[reqcommon.Modality][]any{reqcommon.ModalityImage: {map[string]any{"offset": 1, "length": 3}}},
				"kwargs_data":     map[reqcommon.Modality][]string{reqcommon.ModalityImage: {"AAAA"}},
			},
		})
	}))
	defer server.Close()

	step, _ := NewRenderStep(nil, map[string]any{"max_total_placeholder_tokens": 3})
	step.(*RenderStep).SetServiceAddress(server.URL)

	reqCtx := &pipeline.RequestContext{
		OriginalPath:      reqcommon.PathChatCompletions,
		Body:              map[string]any{"model": "test"},
		MultimodalEntries: []pipeline.MultimodalEntry{{Modality: reqcommon.ModalityImage}},
	}

	if err := step.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("unexpected error at limit: %v", err)
	}
}

func TestRenderStep_PlaceholderLimitOverflow(t *testing.T) {
	step, err := NewRenderStep(nil, map[string]any{"max_total_placeholder_tokens": 5})
	if err != nil {
		t.Fatalf("NewRenderStep: %v", err)
	}
	rs := step.(*RenderStep)

	// Two lengths whose sum overflows int and wraps negative. Without the
	// overflow guard, total > max is false and the limit is silently bypassed.
	entries := []pipeline.MultimodalEntry{
		{Modality: reqcommon.ModalityImage, Placeholder: pipeline.PlaceholderRange{Length: math.MaxInt}},
		{Modality: reqcommon.ModalityImage, Placeholder: pipeline.PlaceholderRange{Length: math.MaxInt}},
	}
	err = rs.checkPlaceholderLimit(entries)
	if err == nil {
		t.Fatal("expected error for overflowing placeholder length sum")
	}
	if !errors.Is(err, pipeline.ErrBadRequest) {
		t.Fatalf("expected ErrBadRequest, got %v", err)
	}
	if !strings.Contains(err.Error(), "too many placeholder tokens") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestRenderStep_RejectsNegativeLimits(t *testing.T) {
	if _, err := NewRenderStep(nil, map[string]any{"max_total_tokens": -1}); err == nil {
		t.Fatal("expected error for negative max_total_tokens")
	}
	if _, err := NewRenderStep(nil, map[string]any{"max_total_placeholder_tokens": -1}); err == nil {
		t.Fatal("expected error for negative max_total_placeholder_tokens")
	}
}

func TestRenderStep_ServiceError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte("internal error"))
	}))
	defer server.Close()

	step, _ := NewRenderStep(nil, map[string]any{})
	step.(*RenderStep).SetServiceAddress(server.URL)

	reqCtx := &pipeline.RequestContext{
		OriginalPath:      reqcommon.PathChatCompletions,
		Body:              map[string]any{"model": "test"},
		MultimodalEntries: []pipeline.MultimodalEntry{{Modality: reqcommon.ModalityImage}},
	}

	err := step.Execute(context.Background(), reqCtx)
	if err == nil {
		t.Fatal("expected error for 500 response")
	}
}

func TestRenderStep_GenerateFormat_TextOnly(t *testing.T) {
	step, err := NewRenderStep(nil, map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathVLLMGenerate,
		Body: map[string]any{
			"model":     "test-model",
			"token_ids": []any{float64(1), float64(2345), float64(6789)},
		},
	}

	if err := step.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(reqCtx.TokenIDs) != 3 {
		t.Fatalf("expected 3 token IDs, got %d: %v", len(reqCtx.TokenIDs), reqCtx.TokenIDs)
	}
	if reqCtx.TokenIDs[0] != 1 || reqCtx.TokenIDs[1] != 2345 || reqCtx.TokenIDs[2] != 6789 {
		t.Fatalf("unexpected token IDs: %v", reqCtx.TokenIDs)
	}
	if len(reqCtx.MultimodalEntries) != 0 {
		t.Fatalf("expected no multimodal entries, got %d", len(reqCtx.MultimodalEntries))
	}
}

func TestRenderStep_GenerateFormat_Multimodal(t *testing.T) {
	step, err := NewRenderStep(nil, map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathVLLMGenerate,
		Body: map[string]any{
			"model":     "test-model",
			"token_ids": []any{float64(1), float64(32000), float64(32000), float64(32000), float64(2)},
			"features": map[string]any{
				"mm_hashes": map[string]any{"image": []any{"abc123"}},
				"mm_placeholders": map[string]any{"image": []any{
					map[string]any{"offset": float64(1), "length": float64(3)},
				}},
				"kwargs_data": map[string]any{"image": []any{"dGVuc29y"}},
			},
		},
	}

	if err := step.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(reqCtx.TokenIDs) != 5 {
		t.Fatalf("expected 5 token IDs, got %d", len(reqCtx.TokenIDs))
	}
	if len(reqCtx.MultimodalEntries) != 1 {
		t.Fatalf("expected 1 multimodal entry, got %d", len(reqCtx.MultimodalEntries))
	}
	e := reqCtx.MultimodalEntries[0]
	if e.Hash != "abc123" || e.Placeholder.Offset != 1 || e.Placeholder.Length != 3 || e.KwargsData != "dGVuc29y" {
		t.Errorf("unexpected entry: %+v", e)
	}
}

func TestRenderStep_GenerateFormat_MultipleImages(t *testing.T) {
	step, err := NewRenderStep(nil, map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathVLLMGenerate,
		Body: map[string]any{
			"model":     "test-model",
			"token_ids": []any{float64(1), float64(32000), float64(32000), float64(3), float64(41000), float64(41000), float64(2)},
			"features": map[string]any{
				"mm_hashes": map[string]any{"image": []any{"abc123", "def456"}},
				"mm_placeholders": map[string]any{"image": []any{
					map[string]any{"offset": float64(1), "length": float64(2), "is_embed": []any{true, false}},
					map[string]any{"offset": float64(4), "length": float64(2), "is_embed": []any{false, true}},
				}},
				"kwargs_data": map[string]any{"image": []any{"dGVuc29yMA==", "dGVuc29yMQ=="}},
			},
		},
	}

	if err := step.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(reqCtx.MultimodalEntries) != 2 {
		t.Fatalf("expected 2 multimodal entries, got %d", len(reqCtx.MultimodalEntries))
	}
	want := []pipeline.MultimodalEntry{
		{Modality: reqcommon.ModalityImage, Hash: "abc123", KwargsData: "dGVuc29yMA==", Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 2, IsEmbed: []bool{true, false}}},
		{Modality: reqcommon.ModalityImage, Hash: "def456", KwargsData: "dGVuc29yMQ==", Placeholder: pipeline.PlaceholderRange{Offset: 4, Length: 2, IsEmbed: []bool{false, true}}},
	}
	for i, w := range want {
		if !reflect.DeepEqual(reqCtx.MultimodalEntries[i], w) {
			t.Errorf("entry %d: expected %+v, got %+v", i, w, reqCtx.MultimodalEntries[i])
		}
	}
}

// The generate path with image, audio, and video features in one request. The
// render step walks modalities alphabetically (audio, image, video), so each
// entry comes back tagged with the right modality and its slot's values.
func TestRenderStep_GenerateFormat_MultipleModalities(t *testing.T) {
	step, err := NewRenderStep(nil, map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathVLLMGenerate,
		Body: map[string]any{
			"model": "test-model",
			// 10 tokens, three non-overlapping placeholder spans below.
			"token_ids": []any{
				float64(1), float64(51000), float64(51000),
				float64(3), float64(32000), float64(32000), float64(32000),
				float64(4), float64(71000), float64(71000),
			},
			"features": map[string]any{
				"mm_hashes": map[string]any{
					"audio": []any{"aud-hash"},
					"image": []any{"img-hash"},
					"video": []any{"vid-hash"},
				},
				"mm_placeholders": map[string]any{
					"audio": []any{map[string]any{"offset": float64(1), "length": float64(2), "is_embed": []any{true, false}}},
					"image": []any{map[string]any{"offset": float64(4), "length": float64(3), "is_embed": []any{true, false, true}}},
					"video": []any{map[string]any{"offset": float64(8), "length": float64(2), "is_embed": []any{false, true}}},
				},
				"kwargs_data": map[string]any{
					"audio": []any{"YXVkaW8="},
					"image": []any{"aW1hZ2U="},
					"video": []any{"dmlkZW8="},
				},
			},
		},
	}

	if err := step.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(reqCtx.MultimodalEntries) != 3 {
		t.Fatalf("expected 3 multimodal entries, got %d", len(reqCtx.MultimodalEntries))
	}
	want := []pipeline.MultimodalEntry{
		{Modality: reqcommon.ModalityAudio, Hash: "aud-hash", KwargsData: "YXVkaW8=", Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 2, IsEmbed: []bool{true, false}}},
		{Modality: reqcommon.ModalityImage, Hash: "img-hash", KwargsData: "aW1hZ2U=", Placeholder: pipeline.PlaceholderRange{Offset: 4, Length: 3, IsEmbed: []bool{true, false, true}}},
		{Modality: reqcommon.ModalityVideo, Hash: "vid-hash", KwargsData: "dmlkZW8=", Placeholder: pipeline.PlaceholderRange{Offset: 8, Length: 2, IsEmbed: []bool{false, true}}},
	}
	for i, w := range want {
		if !reflect.DeepEqual(reqCtx.MultimodalEntries[i], w) {
			t.Errorf("entry %d: expected %+v, got %+v", i, w, reqCtx.MultimodalEntries[i])
		}
	}
}

func TestRenderStep_GenerateFormat_MalformedFeatures(t *testing.T) {
	for _, tc := range []struct {
		name     string
		features any
	}{
		{"string", "not-an-object"},
		{"array", []any{"a", "b"}},
		{"number", float64(42)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			step, _ := NewRenderStep(nil, map[string]any{})
			reqCtx := &pipeline.RequestContext{
				OriginalPath: reqcommon.PathVLLMGenerate,
				Body: map[string]any{
					"model":     "test-model",
					"token_ids": []any{float64(1), float64(2), float64(3)},
					"features":  tc.features,
				},
			}
			err := step.Execute(context.Background(), reqCtx)
			if err == nil {
				t.Fatal("expected error for malformed features")
			}
			if !errors.Is(err, pipeline.ErrBadRequest) {
				t.Errorf("expected ErrBadRequest, got %v", err)
			}
		})
	}
}

func TestRenderStep_GenerateFormat_PlaceholderOutOfBounds(t *testing.T) {
	for _, tc := range []struct {
		name   string
		offset float64
		length float64
	}{
		{"offset_out_of_range", 5, 1},
		{"length_exceeds_prompt", 1, 9007199254740992},
	} {
		t.Run(tc.name, func(t *testing.T) {
			step, _ := NewRenderStep(nil, map[string]any{})
			reqCtx := &pipeline.RequestContext{
				OriginalPath: reqcommon.PathVLLMGenerate,
				Body: map[string]any{
					"model":     "test-model",
					"token_ids": []any{float64(1), float64(32000), float64(32000), float64(2)},
					"features": map[string]any{
						"mm_hashes": map[string]any{"image": []any{"abc123"}},
						"mm_placeholders": map[string]any{"image": []any{
							map[string]any{"offset": tc.offset, "length": tc.length},
						}},
						"kwargs_data": map[string]any{"image": []any{"dGVuc29y"}},
					},
				},
			}
			err := step.Execute(context.Background(), reqCtx)
			if err == nil {
				t.Fatal("expected error for out-of-bounds placeholder")
			}
			if !errors.Is(err, pipeline.ErrBadRequest) {
				t.Errorf("expected ErrBadRequest, got %v", err)
			}
		})
	}
}

func TestRenderStep_GenerateFormat_InvalidSamplingParams(t *testing.T) {
	for _, tc := range []struct {
		name           string
		samplingParams any
	}{
		{"array", []any{float64(1), float64(2)}},
		{"string", "greedy"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			step, _ := NewRenderStep(nil, map[string]any{})
			reqCtx := &pipeline.RequestContext{
				OriginalPath: reqcommon.PathVLLMGenerate,
				Body: map[string]any{
					"model":           "test-model",
					"token_ids":       []any{float64(1), float64(2), float64(3)},
					"sampling_params": tc.samplingParams,
				},
			}
			err := step.Execute(context.Background(), reqCtx)
			if err == nil {
				t.Fatal("expected error for non-object sampling_params")
			}
			if !errors.Is(err, pipeline.ErrBadRequest) {
				t.Errorf("expected ErrBadRequest, got %v", err)
			}
		})
	}
}

func TestRenderStep_GenerateFormat_NullFeatures(t *testing.T) {
	step, _ := NewRenderStep(nil, map[string]any{})
	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathVLLMGenerate,
		Body: map[string]any{
			"model":     "test-model",
			"token_ids": []any{float64(1), float64(2), float64(3)},
			"features":  nil,
		},
	}
	if err := step.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("unexpected error for null features: %v", err)
	}
	if len(reqCtx.MultimodalEntries) != 0 {
		t.Fatalf("expected no multimodal entries, got %d", len(reqCtx.MultimodalEntries))
	}
}

func TestRenderStep_GenerateFormat_MissingTokenIDs(t *testing.T) {
	step, _ := NewRenderStep(nil, map[string]any{})
	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathVLLMGenerate,
		Body:         map[string]any{"model": "test-model"},
	}
	err := step.Execute(context.Background(), reqCtx)
	if err == nil {
		t.Fatal("expected error for missing token_ids")
	}
	if !errors.Is(err, pipeline.ErrBadRequest) {
		t.Errorf("expected ErrBadRequest, got %v", err)
	}
}

// Covers validateEntryModalities at its one call site, not the guard itself
// (utils_test.go does that). The chat-completions path is the one that matters:
// its entries arrive from replace_media_urls and render fills each from the slot
// for its Modality, so an untagged entry would look under the empty key. On the
// generate path extractMultimodalEntries rejects that earlier. The render
// service fails the test if called: the guard must reject first.
func TestRenderStep_EntryWithoutModalityFails(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, _ *http.Request) {
		t.Error("render must not reach the rendering service with an untagged entry")
	}))
	defer server.Close()

	step, err := NewRenderStep(nil, map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	step.(*RenderStep).SetServiceAddress(server.URL)

	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathChatCompletions,
		Model:        "test-model",
		Body:         map[string]any{"model": "test-model", "messages": []any{}},
		MultimodalEntries: []pipeline.MultimodalEntry{
			{Modality: reqcommon.ModalityImage},
			{},
		},
	}

	err = step.Execute(context.Background(), reqCtx)
	if err == nil {
		t.Fatal("expected an error for an entry with no modality")
	}
	// A coordinator-side invariant break, so a 5xx rather than blaming the client.
	if errors.Is(err, pipeline.ErrBadRequest) {
		t.Errorf("expected a non-ErrBadRequest failure, got %v", err)
	}
}

// A render response whose per-image feature arrays disagree with the entry
// count fails the request. applyRenderResponse copies them onto entries by
// index, so a short array would leave an entry carrying another image's hash
// and kwargs. Each case shortens one array and leaves its siblings correct, so
// all three guards are reached independently. Run on the Responses path
// because applyRenderResponse is shared with chat completions.
func TestRenderStep_RejectsFeatureCountMismatch(t *testing.T) {
	const entries = 2
	fullHashes := []string{"vllm-hash-a", "vllm-hash-b"}
	fullPlaceholders := []any{map[string]any{"offset": 1, "length": 3}, map[string]any{"offset": 4, "length": 3}}
	fullKwargs := []string{"dGVuc29yLWE=", "dGVuc29yLWI="}

	for _, tc := range []struct {
		name         string
		hashes       []string
		placeholders []any
		kwargs       []string
	}{
		{name: "mm_hashes short", hashes: fullHashes[:1], placeholders: fullPlaceholders, kwargs: fullKwargs},
		{name: "mm_placeholders short", hashes: fullHashes, placeholders: fullPlaceholders[:1], kwargs: fullKwargs},
		{name: "kwargs_data short", hashes: fullHashes, placeholders: fullPlaceholders, kwargs: fullKwargs[:1]},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				_ = json.NewEncoder(w).Encode(map[string]any{
					"token_ids": []int{1, 32000, 32000, 32000, 32000, 32000, 32000, 2345},
					"features": map[string]any{
						"mm_hashes":       map[reqcommon.Modality][]string{reqcommon.ModalityImage: tc.hashes},
						"mm_placeholders": map[reqcommon.Modality][]any{reqcommon.ModalityImage: tc.placeholders},
						"kwargs_data":     map[reqcommon.Modality][]string{reqcommon.ModalityImage: tc.kwargs},
					},
				})
			}))
			defer server.Close()

			step, err := NewRenderStep(nil, map[string]any{})
			if err != nil {
				t.Fatal(err)
			}
			step.(*RenderStep).SetServiceAddress(server.URL)

			// Tagged image entries, so the request reaches the count checks:
			// validateEntryModalities rejects an untagged entry first, and
			// would fail these cases for an unrelated reason.
			mmEntries := make([]pipeline.MultimodalEntry, entries)
			for i := range mmEntries {
				mmEntries[i].Modality = reqcommon.ModalityImage
			}
			reqCtx := &pipeline.RequestContext{
				OriginalPath:      reqcommon.PathResponses,
				Body:              map[string]any{"model": "test", "input": "describe these"},
				MultimodalEntries: mmEntries,
			}

			if err := step.Execute(context.Background(), reqCtx); err == nil {
				t.Fatal("expected an error for a feature array shorter than the entry count")
			}
		})
	}
}

func TestRenderStep_RetriesLargeSegmentedBody(t *testing.T) {
	rawMessages := json.RawMessage(`[{"role":"user","content":"` + strings.Repeat("r", 64*1024) + `"}]`)
	var bodies []string
	var contentLengths []int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		bodies = append(bodies, string(b))
		contentLengths = append(contentLengths, r.ContentLength)
		if len(bodies) == 1 {
			w.WriteHeader(http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"token_ids":[1,2,3]}`))
	}))
	defer srv.Close()

	step, err := NewRenderStep(nil, map[string]any{"address": srv.URL})
	if err != nil {
		t.Fatalf("NewRenderStep: %v", err)
	}
	reqCtx := &pipeline.RequestContext{
		RequestID:    "req-render-retry",
		OriginalPath: reqcommon.PathChatCompletions,
		Body: map[string]any{
			"messages": rawMessages,
			"model":    "llama-3",
		},
	}
	if err := step.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("Execute: %v", err)
	}
	if len(bodies) != 2 {
		t.Fatalf("attempts = %d, want 2", len(bodies))
	}
	want, err := reqcommon.MarshalRequestBody(reqCtx.Body)
	if err != nil {
		t.Fatalf("MarshalRequestBody: %v", err)
	}
	for i := range 2 {
		if bodies[i] != string(want) {
			t.Errorf("attempt %d body length = %d, want %d", i+1, len(bodies[i]), len(want))
		}
		if contentLengths[i] != int64(len(want)) {
			t.Errorf("attempt %d Content-Length = %d, want %d", i+1, contentLengths[i], len(want))
		}
	}
}

func TestRenderStepRejectsRedirect(t *testing.T) {
	target := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		t.Error("unexpected request to redirect target")
	}))
	defer target.Close()
	source := httptest.NewServer(http.RedirectHandler(target.URL, http.StatusTemporaryRedirect))
	defer source.Close()

	step, err := NewRenderStep(nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	step.(*RenderStep).SetServiceAddress(source.URL)
	err = step.Execute(t.Context(), &pipeline.RequestContext{
		OriginalPath: reqcommon.PathChatCompletions,
		Model:        "m",
		Body:         map[string]any{"model": "m", "messages": []any{}},
	})
	var upstream *pipeline.UpstreamError
	if !errors.As(err, &upstream) || upstream.StatusCode != http.StatusTemporaryRedirect {
		t.Fatalf("expected upstream redirect error, got %v", err)
	}
}

func TestRenderStepRawTokenLimits(t *testing.T) {
	for _, tc := range []struct {
		name, path, field string
		limit             int
	}{
		{"generate_at_limit", reqcommon.PathVLLMGenerate, "token_ids", 3},
		{"generate_above_limit", reqcommon.PathVLLMGenerate, "token_ids", 2},
		{"completions_at_limit", reqcommon.PathCompletions, reqcommon.FieldPrompt, 3},
		{"completions_above_limit", reqcommon.PathCompletions, reqcommon.FieldPrompt, 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body, err := reqcommon.DecodeRequestBodyWithTokenIDs([]byte(`{"`+tc.field+`":[1,2.0,3e0]}`), map[string]struct{}{tc.field: {}})
			if err != nil {
				t.Fatal(err)
			}
			if _, ok := body[tc.field].(reqcommon.RawTokenIDs); !ok {
				t.Fatalf("token field decoded as %T", body[tc.field])
			}
			step, err := NewRenderStep(nil, map[string]any{"max_total_tokens": tc.limit})
			if err != nil {
				t.Fatal(err)
			}
			req := &pipeline.RequestContext{OriginalPath: tc.path, Body: body}
			err = step.Execute(t.Context(), req)
			if tc.limit < 3 {
				if !errors.Is(err, pipeline.ErrBadRequest) || !strings.Contains(err.Error(), "too many total tokens: got 3, max 2") || req.TokenIDs != nil {
					t.Fatalf("tokens = %v, error = %v", req.TokenIDs, err)
				}
				return
			}
			if err != nil || !slices.Equal(req.TokenIDs, []uint32{1, 2, 3}) {
				t.Fatalf("tokens = %v, error = %v", req.TokenIDs, err)
			}
		})
	}
}

func TestRenderStepDecodedTokenArrayErrors(t *testing.T) {
	tests := []struct {
		name, path, field, wantError string
	}{
		{"generate_reports_index", reqcommon.PathVLLMGenerate, "token_ids", "token id at index 1"},
		{"completions_checks_limit_first", reqcommon.PathCompletions, reqcommon.FieldPrompt, "too many total tokens: got 2, max 1"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			body, err := reqcommon.DecodeRequestBody([]byte(`{"`+tc.field+`":[1,-1]}`), map[string]struct{}{tc.field: {}})
			if err != nil {
				t.Fatal(err)
			}
			step, err := NewRenderStep(nil, map[string]any{"max_total_tokens": 1})
			if err != nil {
				t.Fatal(err)
			}
			req := &pipeline.RequestContext{OriginalPath: tc.path, Body: body}
			err = step.Execute(t.Context(), req)
			if !errors.Is(err, pipeline.ErrBadRequest) {
				t.Fatalf("error = %v, want ErrBadRequest", err)
			}
			if !strings.Contains(err.Error(), tc.wantError) {
				t.Fatalf("error = %v, want %q", err, tc.wantError)
			}
			if req.TokenIDs != nil {
				t.Fatalf("token IDs = %v, want nil", req.TokenIDs)
			}
		})
	}
}

func TestRenderStepRejectsBeforeAllocatingTokenIDs(t *testing.T) {
	for _, tc := range []struct{ name, path, field string }{
		{"generate", reqcommon.PathVLLMGenerate, "token_ids"},
		{"completions", reqcommon.PathCompletions, reqcommon.FieldPrompt},
	} {
		t.Run(tc.name, func(t *testing.T) {
			raw := []byte(`{"` + tc.field + `":[` + strings.Repeat("1,", 262143) + "1]}")
			body, err := reqcommon.DecodeRequestBodyWithTokenIDs(raw, map[string]struct{}{tc.field: {}})
			if err != nil {
				t.Fatal(err)
			}
			step, err := NewRenderStep(nil, map[string]any{"max_total_tokens": 1})
			if err != nil {
				t.Fatal(err)
			}
			req := &pipeline.RequestContext{OriginalPath: tc.path, Body: body}
			var before, after runtime.MemStats
			runtime.ReadMemStats(&before)
			err = step.Execute(t.Context(), req)
			runtime.ReadMemStats(&after)
			if !errors.Is(err, pipeline.ErrBadRequest) {
				t.Fatalf("error = %v", err)
			}
			if n := after.TotalAlloc - before.TotalAlloc; n > 512<<10 {
				t.Fatalf("over-limit request allocated %d bytes, want less than the 1 MiB ID slice", n)
			}
		})
	}
}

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
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr"
	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/ec"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

func TestSGLangHTTPPrefillRan(t *testing.T) {
	release := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set(routing.PrefillEndpointHeader, "127.0.0.1:8000")
		if err := http.NewResponseController(w).Flush(); err != nil {
			t.Error(err)
			return
		}
		select {
		case <-release:
		case <-r.Context().Done():
			return
		}
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	defer server.Close()
	defer close(release)

	step, err := NewPrefillStep(gateway.New(config.GatewayConfig{Address: server.URL}), map[string]any{ParamKVConnector: kv.SGLang})
	if err != nil {
		t.Fatal(err)
	}
	req := &pipeline.RequestContext{OriginalPath: reqcommon.PathSGLangGenerate, Body: map[string]any{}}
	defer req.ClosePrefillStream()
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	logger := funcr.NewJSON(func(string) {}, funcr.Options{Verbosity: logutil.TRACE})
	if err := step.Execute(log.IntoContext(ctx, logger), req); err != nil {
		t.Fatal(err)
	}
	if ctx.Err() != nil {
		t.Fatal("prefill waited for the response body at TRACE")
	}
	if !req.PrefillRan {
		t.Fatal("expected PrefillRan after successful SGLang HTTP prefill")
	}
}

func TestSGLangHTTPPrefillResponseErrors(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
	}{
		{"upstream_failure", http.StatusServiceUnavailable},
		{"missing_endpoint", http.StatusOK},
	} {
		t.Run(tc.name, func(t *testing.T) {
			transport := &http.Transport{}
			transport.RegisterProtocol("http", roundTripperFunc(func(r *http.Request) (*http.Response, error) {
				defer r.Body.Close()
				rec := httptest.NewRecorder()
				rec.WriteHeader(tc.status)
				return rec.Result(), nil
			}))
			step, err := NewPrefillStep(gateway.NewWithTransport(transport, "http://worker"), map[string]any{ParamKVConnector: kv.SGLang})
			if err != nil {
				t.Fatal(err)
			}
			req := &pipeline.RequestContext{OriginalPath: reqcommon.PathSGLangGenerate, Body: map[string]any{}}
			err = step.Execute(t.Context(), req)
			if req.PrefillRan {
				t.Fatal("unexpected PrefillRan after failed SGLang HTTP prefill")
			}
			if err == nil || req.SGLangHTTPPrefillStream != nil {
				t.Fatalf("unexpected prefill result: %v", err)
			}
			var upstream *pipeline.UpstreamError
			if tc.status != http.StatusOK && (!errors.As(err, &upstream) || upstream.StatusCode != tc.status) {
				t.Fatalf("expected upstream status %d, got %v", tc.status, err)
			}
		})
	}
}

func TestSGLangHTTPPrefillGrace(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		transport := &http.Transport{}
		transport.RegisterProtocol("http", roundTripperFunc(func(r *http.Request) (*http.Response, error) {
			defer r.Body.Close()
			rec := httptest.NewRecorder()
			_, _ = io.WriteString(rec, `{"text":"ok"}`)
			return rec.Result(), nil
		}))
		step, err := NewDecodeStep(gateway.NewWithTransport(transport, "http://worker"), map[string]any{ParamKVConnector: kv.SGLang})
		if err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		prefill, closePrefill := context.WithCancel(t.Context())
		defer closePrefill()
		req := &pipeline.RequestContext{
			OriginalPath: reqcommon.PathSGLangGenerate, Body: map[string]any{}, ResponseWriter: httptest.NewRecorder(),
			SGLangHTTPPrefillStream: pipeline.NewSGLangPrefillStream(closePrefill, context.AfterFunc(ctx, closePrefill)),
		}
		if err := step.Execute(ctx, req); err != nil {
			t.Fatal(err)
		}
		cancel()
		time.Sleep(sglangPrefillGrace - time.Nanosecond)
		if prefill.Err() != nil {
			t.Fatal("prefill closed before grace expired")
		}
		time.Sleep(time.Nanosecond)
		synctest.Wait()
		if prefill.Err() == nil {
			t.Fatal("prefill still open after grace expired")
		}
	})
}

func TestSGLangPrefillOversizedLine(t *testing.T) {
	line := strings.Repeat("x", reqcommon.MaxPrefillResponseBytes+1)
	err := drainSGLangPrefill(strings.NewReader(line))
	if !errors.Is(err, bufio.ErrTooLong) {
		t.Fatalf("expected line size error, got %v", err)
	}
}

func TestSGLangPrefillMissingDone(t *testing.T) {
	if err := drainSGLangPrefill(strings.NewReader("data: {}\n\n")); err == nil {
		t.Fatal("accepted EOF without [DONE]")
	}
}

func TestPrefillStep_SendsCorrectGenerateRequest(t *testing.T) {
	var prefillBody map[string]any

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/inference/v1/generate" {
			t.Fatalf("unexpected path: %s", r.URL.Path)
		}
		if r.Header.Get(reqcommon.EPPProfileHeaderKey) != gateway.PhasePrefill {
			t.Fatalf("expected x-llm-d-epp-profile: prefill, got %q", r.Header.Get(reqcommon.EPPProfileHeaderKey))
		}

		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &prefillBody)

		_ = json.NewEncoder(w).Encode(map[string]any{
			"kv_transfer_params": map[string]any{
				"block_id":  "block-xyz",
				"peer_host": "10.0.0.5",
				"peer_port": 6001,
			},
		})
	}))
	defer server.Close()

	gwClient := gateway.New(config.GatewayConfig{Address: server.URL})

	step, err := NewPrefillStep(gwClient, map[string]any{
		config.ParamWorkerFormat: config.WorkerFormatTokens,
		ParamECConnector:         ec.NIXL,
	})
	if err != nil {
		t.Fatal(err)
	}

	reqCtx := &pipeline.RequestContext{
		RequestID: "req-1",
		Model:     "llama-3",
		TokenIDs:  []uint32{1, 32000, 32000, 32000, 32000, 32000, 32000, 2345},
		MultimodalEntries: []pipeline.MultimodalEntry{
			{Modality: reqcommon.ModalityImage, Hash: "hash-a", KwargsData: testKwargsA, Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 3, IsEmbed: []bool{false, true, true}}},
			{Modality: reqcommon.ModalityImage, Hash: "hash-b", KwargsData: testKwargsB, Placeholder: pipeline.PlaceholderRange{Offset: 4, Length: 3, IsEmbed: []bool{true, true, false}}},
		},
		ECTransferParams: []map[string]any{
			{"hash-a": map[string]any{"peer_host": "10.0.0.1", "peer_port": 5501, "size_bytes": 1228800, "nixl_agent_metadata_b64": "bml4..."}},
			{"hash-b": map[string]any{"peer_host": "10.0.0.1", "peer_port": 5502, "size_bytes": 1228800, "nixl_agent_metadata_b64": "QWdlbnQ..."}},
		},
		KVTransferParams: make(map[string]any),
	}

	err = step.Execute(context.Background(), reqCtx)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// Verify request_id
	if prefillBody["request_id"] != "req-1" {
		t.Fatalf("expected request_id=req-1, got %v", prefillBody["request_id"])
	}

	// Verify model
	if prefillBody["model"] != "llama-3" {
		t.Fatalf("expected model=llama-3, got %v", prefillBody["model"])
	}

	// Verify token_ids
	tokenIDs, ok := prefillBody["token_ids"].([]any)
	if !ok || len(tokenIDs) != 8 {
		t.Fatalf("expected 8 token_ids, got %v", prefillBody["token_ids"])
	}

	// Verify features
	features, ok := prefillBody["features"].(map[string]any)
	if !ok {
		t.Fatal("expected features in prefill request")
	}
	mmHashes, _ := features["mm_hashes"].(map[string]any)
	imageHashes, _ := mmHashes[string(reqcommon.ModalityImage)].([]any)
	if len(imageHashes) != 2 {
		t.Fatalf("expected 2 mm_hashes, got %d", len(imageHashes))
	}
	if imageHashes[0] != "hash-a" || imageHashes[1] != "hash-b" {
		t.Fatalf("unexpected mm_hashes: %v", imageHashes)
	}

	// Verify each placeholder keeps its own is_embed mask
	wantPlaceholders := map[string]any{"image": []any{
		map[string]any{"offset": 1.0, "length": 3.0, "is_embed": []any{false, true, true}},
		map[string]any{"offset": 4.0, "length": 3.0, "is_embed": []any{true, true, false}},
	}}
	if got := features["mm_placeholders"]; !reflect.DeepEqual(got, wantPlaceholders) {
		t.Fatalf("mm_placeholders = %v, want %v", got, wantPlaceholders)
	}

	// Verify kwargs_data carries per-image base64 tensors
	kwargsData, ok := features["kwargs_data"].(map[string]any)
	if !ok {
		t.Fatalf("expected kwargs_data map in prefill, got %T", features["kwargs_data"])
	}
	imageKwargs, _ := kwargsData[string(reqcommon.ModalityImage)].([]any)
	if len(imageKwargs) != 2 || imageKwargs[0] != testKwargsA || imageKwargs[1] != testKwargsB {
		t.Fatalf("expected kwargs_data.image=[%s,%s], got %v", testKwargsA, testKwargsB, imageKwargs)
	}

	// Verify sampling_params carries only the capped generation fields, not the
	// transfer params (those are top level in generate format).
	samplingParams, ok := prefillBody["sampling_params"].(map[string]any)
	if !ok {
		t.Fatal("expected sampling_params in body")
	}
	if samplingParams["max_tokens"] != float64(1) {
		t.Fatalf("expected sampling_params.max_tokens=1, got %v", samplingParams["max_tokens"])
	}
	// The request body is built from RequestContext, so this guards against the branch
	// starting to forward client sampling_params.
	if _, ok := samplingParams["min_tokens"]; ok {
		t.Fatalf("expected sampling_params.min_tokens to be stripped, got %v", samplingParams["min_tokens"])
	}
	// The transfer params are no longer nested under extra_args.
	if _, ok := samplingParams["extra_args"]; ok {
		t.Fatalf("expected no sampling_params.extra_args in generate format, got %v", samplingParams["extra_args"])
	}

	// Verify kv_transfer_params is a top-level field in generate format.
	kvParams, ok := prefillBody["kv_transfer_params"].(map[string]any)
	if !ok {
		t.Fatal("expected top-level kv_transfer_params in generate format")
	}
	if kvParams["do_remote_decode"] != true {
		t.Fatalf("expected kv_transfer_params.do_remote_decode=true, got %v", kvParams["do_remote_decode"])
	}

	// Verify ec_transfer_params is a top-level flat map keyed by mm_hash.
	ecParams, ok := prefillBody["ec_transfer_params"].(map[string]any)
	if !ok {
		t.Fatal("expected top-level ec_transfer_params in generate format")
	}
	if len(ecParams) != 2 {
		t.Fatalf("expected 2 ec_transfer_params entries, got %d: %v", len(ecParams), ecParams)
	}
	for _, want := range []string{"hash-a", "hash-b"} {
		if _, ok := ecParams[want]; !ok {
			t.Errorf("missing hash %q in ec_transfer_params: %v", want, ecParams)
		}
	}

	// Verify response populated KVTransferParams
	if reqCtx.KVTransferParams["block_id"] != "block-xyz" {
		t.Fatalf("expected block_id=block-xyz, got %v", reqCtx.KVTransferParams["block_id"])
	}
}

func TestPrefillStep_GenerateUsesMMMetadataWhenECPresent(t *testing.T) {
	var prefillBody map[string]any

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &prefillBody)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"kv_transfer_params": map[string]any{"block_id": "block-xyz"},
		})
	}))
	defer server.Close()

	gwClient := gateway.New(config.GatewayConfig{Address: server.URL})
	step, err := NewPrefillStep(gwClient, map[string]any{
		config.ParamWorkerFormat: config.WorkerFormatTokens,
		ParamECConnector:         ec.NIXL,
	})
	if err != nil {
		t.Fatal(err)
	}

	reqCtx := &pipeline.RequestContext{
		RequestID: "req-meta",
		Model:     "llama-3",
		TokenIDs:  []uint32{1, 32000, 32000, 2345},
		MultimodalEntries: []pipeline.MultimodalEntry{
			{Modality: reqcommon.ModalityImage, Hash: "hash-a", KwargsData: testKwargsA, MMMetadata: testMetadataA, Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 2}},
		},
		ECTransferParams: []map[string]any{
			{"hash-a": map[string]any{"peer_host": "10.0.0.1", "peer_port": 5501, "size_bytes": 1228800, "nixl_agent_metadata_b64": "bml4..."}},
		},
		KVTransferParams: make(map[string]any),
	}

	if err := step.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	features, ok := prefillBody["features"].(map[string]any)
	if !ok {
		t.Fatal("expected features in prefill request")
	}

	// The covered entry ships mm_metadata[i] with a null kwargs_data[i] slot.
	// Both fields stay present so vLLM's per-item merge can reassemble the
	// entry from whichever side is non-null.
	kw, ok := features["kwargs_data"].(map[string]any)
	if !ok {
		t.Fatalf("expected kwargs_data present (with null entry), got %T", features["kwargs_data"])
	}
	kwItems, _ := kw[string(reqcommon.ModalityImage)].([]any)
	if len(kwItems) != 1 || kwItems[0] != nil {
		t.Fatalf("expected kwargs_data.image=[null], got %#v", kwItems)
	}

	md, ok := features["mm_metadata"].(map[string]any)
	if !ok {
		t.Fatalf("expected mm_metadata map, got %T", features["mm_metadata"])
	}
	items, _ := md[string(reqcommon.ModalityImage)].([]any)
	if len(items) != 1 || items[0] != testMetadataA {
		t.Fatalf("unexpected mm_metadata: %#v", items)
	}
}

// TestPrefillStep_GenerateFallsBackToKwargsWhenNoEC pins the per-entry "no
// EC" decision: an entry whose encoder returned no descriptor falls back to
// kwargs_data regardless of whether the render supplied metadata, and
// mm_metadata[i] is null.
func TestPrefillStep_GenerateFallsBackToKwargsWhenNoEC(t *testing.T) {
	var prefillBody map[string]any

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &prefillBody)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"kv_transfer_params": map[string]any{"block_id": "block-xyz"},
		})
	}))
	defer server.Close()

	step, err := NewPrefillStep(gateway.New(config.GatewayConfig{Address: server.URL}), map[string]any{
		config.ParamWorkerFormat: config.WorkerFormatTokens,
		ParamECConnector:         ec.NIXL,
	})
	if err != nil {
		t.Fatal(err)
	}

	reqCtx := &pipeline.RequestContext{
		RequestID: "req-no-ec",
		Model:     "llama-3",
		TokenIDs:  []uint32{1, 32000, 32000, 2345},
		MultimodalEntries: []pipeline.MultimodalEntry{
			{Modality: reqcommon.ModalityImage, Hash: "hash-a", KwargsData: testKwargsA, MMMetadata: testMetadataA, Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 2}},
		},
		KVTransferParams: make(map[string]any),
	}

	if err := step.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	features, ok := prefillBody["features"].(map[string]any)
	if !ok {
		t.Fatal("expected features in prefill request")
	}

	kw, ok := features["kwargs_data"].(map[string]any)
	if !ok {
		t.Fatalf("expected kwargs_data present, got %T", features["kwargs_data"])
	}
	kwItems, _ := kw[string(reqcommon.ModalityImage)].([]any)
	if len(kwItems) != 1 || kwItems[0] != testKwargsA {
		t.Fatalf("expected kwargs_data.image=[%q], got %#v", testKwargsA, kwItems)
	}

	md, ok := features["mm_metadata"].(map[string]any)
	if !ok {
		t.Fatalf("expected mm_metadata present (with null entry), got %T", features["mm_metadata"])
	}
	mdItems, _ := md[string(reqcommon.ModalityImage)].([]any)
	if len(mdItems) != 1 || mdItems[0] != nil {
		t.Fatalf("expected mm_metadata.image=[null], got %#v", mdItems)
	}
}

// TestPrefillStep_GeneratePartialECCoverage_SplitsPerEntry covers the partial
// EC coverage case: one encode sub-request returned a descriptor for hash-a
// but not for hash-b (nixlEC.MergeEncodeResponse logs a warning and continues
// rather than failing on a missing descriptor). Per entry, hash-a ships
// mm_metadata with a null kwargs_data slot, and hash-b ships kwargs_data with
// a null mm_metadata slot. Both fields are present so vLLM's per-item zip
// merge (merge_mm_kwargs_items) reconstructs each entry from the side that
// carries data.
func TestPrefillStep_GeneratePartialECCoverage_SplitsPerEntry(t *testing.T) {
	var prefillBody map[string]any

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &prefillBody)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"kv_transfer_params": map[string]any{"block_id": "block-xyz"},
		})
	}))
	defer server.Close()

	step, err := NewPrefillStep(gateway.New(config.GatewayConfig{Address: server.URL}), map[string]any{
		config.ParamWorkerFormat: config.WorkerFormatTokens,
		ParamECConnector:         ec.NIXL,
	})
	if err != nil {
		t.Fatal(err)
	}

	reqCtx := &pipeline.RequestContext{
		RequestID: "req-partial",
		Model:     "llama-3",
		TokenIDs:  []uint32{1, 32000, 32000, 32000, 32000, 32000, 2345},
		MultimodalEntries: []pipeline.MultimodalEntry{
			{Modality: reqcommon.ModalityImage, Hash: "hash-a", KwargsData: testKwargsA, MMMetadata: testMetadataA, Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 3}},
			{Modality: reqcommon.ModalityImage, Hash: "hash-b", KwargsData: testKwargsB, MMMetadata: testMetadataB, Placeholder: pipeline.PlaceholderRange{Offset: 4, Length: 3}},
		},
		// A is covered, B is not: encode returned a descriptor for A only.
		ECTransferParams: []map[string]any{
			{"hash-a": map[string]any{"peer_host": "10.0.0.1", "peer_port": 5501, "size_bytes": 1228800}},
		},
		KVTransferParams: make(map[string]any),
	}

	if err := step.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	features, ok := prefillBody["features"].(map[string]any)
	if !ok {
		t.Fatal("expected features in prefill request")
	}

	kw, _ := features["kwargs_data"].(map[string]any)[string(reqcommon.ModalityImage)].([]any)
	if len(kw) != 2 {
		t.Fatalf("expected 2 kwargs_data entries, got %d", len(kw))
	}
	if kw[0] != nil {
		t.Errorf("kwargs_data[0] = %#v, want null (covered by EC+metadata)", kw[0])
	}
	if kw[1] != testKwargsB {
		t.Errorf("kwargs_data[1] = %#v, want %q (no EC coverage)", kw[1], testKwargsB)
	}

	md, _ := features["mm_metadata"].(map[string]any)[string(reqcommon.ModalityImage)].([]any)
	if len(md) != 2 {
		t.Fatalf("expected 2 mm_metadata entries, got %d", len(md))
	}
	if md[0] != testMetadataA {
		t.Errorf("mm_metadata[0] = %#v, want %q", md[0], testMetadataA)
	}
	if md[1] != nil {
		t.Errorf("mm_metadata[1] = %#v, want null (no EC coverage)", md[1])
	}
}

// An entry whose descriptor has no peer_host keeps its tensors: the encoder
// cannot serve that encoding, so mm_metadata alone would leave prefill without
// encoder input.
func TestPrefillStep_GenerateUnavailableDescriptorKeepsKwargs(t *testing.T) {
	var prefillBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &prefillBody)
		_ = json.NewEncoder(w).Encode(map[string]any{"kv_transfer_params": map[string]any{}})
	}))
	defer server.Close()

	step, err := NewPrefillStep(gateway.New(config.GatewayConfig{Address: server.URL}), map[string]any{
		config.ParamWorkerFormat: config.WorkerFormatTokens,
		ParamECConnector:         ec.NIXL,
	})
	require.NoError(t, err)

	usable := map[string]any{"peer_host": "10.0.0.1", "peer_port": float64(5501)}
	reqCtx := &pipeline.RequestContext{
		RequestID: "req-unavailable",
		Model:     "llama-3",
		TokenIDs:  []uint32{1, 32000, 32000, 32000, 32000, 32000, 32000, 2345},
		MultimodalEntries: []pipeline.MultimodalEntry{
			{Modality: reqcommon.ModalityImage, Hash: "hash-a", KwargsData: testKwargsA, MMMetadata: testMetadataA, Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 3}},
			{Modality: reqcommon.ModalityImage, Hash: "hash-b", KwargsData: testKwargsB, MMMetadata: testMetadataB, Placeholder: pipeline.PlaceholderRange{Offset: 4, Length: 3}},
		},
		ECTransferParams: []map[string]any{
			{"hash-a": usable},
			{"hash-b": map[string]any{"modality": "image", "item_indices": []any{0}, "metadata": map[string]any{}}},
		},
	}
	require.NoError(t, step.Execute(t.Context(), reqCtx))

	features, _ := prefillBody["features"].(map[string]any)
	require.Equal(t, map[string]any{"image": []any{nil, testKwargsB}}, features["kwargs_data"])
	require.Equal(t, map[string]any{"image": []any{testMetadataA, nil}}, features["mm_metadata"])
	require.Equal(t, map[string]any{"hash-a": usable}, prefillBody[reqcommon.FieldECTransferParams])
}

// With mm_payload: none, an entry whose descriptor has no peer_host has no
// EC coverage, so prefill gets the client's media even though render returned
// mm_metadata.
func TestPrefillStep_MMPayloadNoneUnavailableDescriptorFallsBackToContentParts(t *testing.T) {
	var prefillBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &prefillBody)
		_ = json.NewEncoder(w).Encode(map[string]any{"kv_transfer_params": map[string]any{}})
	}))
	defer server.Close()

	step, err := NewPrefillStep(gateway.New(config.GatewayConfig{Address: server.URL}), map[string]any{
		config.ParamWorkerFormat: config.WorkerFormatTokens,
		ParamECConnector:         ec.NIXL,
	})
	require.NoError(t, err)

	reqCtx := renderWithMetadata(t)
	reqCtx.ECTransferParams = []map[string]any{
		{"h-img": map[string]any{"modality": "image", "item_indices": []any{0}, "metadata": map[string]any{}}},
	}
	require.NoError(t, step.Execute(t.Context(), reqCtx))

	require.NotContains(t, prefillBody, "features")
	require.Len(t, prefillBody["content_parts"], 1)
	require.Equal(t, []any{float64(1), float64(9), float64(2)}, prefillBody["token_ids"])
	require.NotContains(t, prefillBody, reqcommon.FieldECTransferParams)
}

// With mm_payload: none and partial EC coverage, prefill falls back to
// content_parts with collapsed token_ids while forwarding usable descriptors.
func TestPrefillStep_MMPayloadNonePartialUnavailableForwardsUsable(t *testing.T) {
	var prefillBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &prefillBody)
		_ = json.NewEncoder(w).Encode(map[string]any{"kv_transfer_params": map[string]any{}})
	}))
	defer server.Close()

	step, err := NewPrefillStep(gateway.New(config.GatewayConfig{Address: server.URL}), map[string]any{
		config.ParamWorkerFormat: config.WorkerFormatTokens,
		ParamECConnector:         ec.NIXL,
	})
	require.NoError(t, err)

	usable := map[string]any{"peer_host": "10.0.0.1", "peer_port": float64(5501)}
	reqCtx := &pipeline.RequestContext{
		RequestID:    "req-partial-none",
		OriginalPath: reqcommon.PathChatCompletions,
		Model:        "m",
		MMPayload:    mmPayloadNone,
		TokenIDs:     []uint32{1, 9, 9, 9, 10, 9, 9, 9, 2},
		Body: map[string]any{
			"model": "m",
			"messages": []any{map[string]any{
				"role": "user",
				"content": []any{
					map[string]any{"type": "image_url", "image_url": map[string]any{"url": testImageURL}},
					map[string]any{"type": "image_url", "image_url": map[string]any{"url": testImageURL}},
				},
			}},
		},
		MultimodalEntries: []pipeline.MultimodalEntry{
			{Modality: reqcommon.ModalityImage, Hash: "hash-a", MMMetadata: vllmGridThwMetadata, Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 3}},
			{Modality: reqcommon.ModalityImage, Hash: "hash-b", MMMetadata: vllmGridThwMetadata, Placeholder: pipeline.PlaceholderRange{Offset: 5, Length: 3}},
		},
		ECTransferParams: []map[string]any{
			{"hash-a": usable},
			{"hash-b": map[string]any{"modality": "image", "item_indices": []any{1}, "metadata": map[string]any{"image_grid_thw": []any{float64(1), float64(16), float64(16)}}}},
		},
	}
	require.NoError(t, step.Execute(t.Context(), reqCtx))

	require.NotContains(t, prefillBody, "features")
	require.Len(t, prefillBody["content_parts"], 2)
	require.Equal(t, []any{float64(1), float64(9), float64(10), float64(9), float64(2)}, prefillBody["token_ids"])
	require.Equal(t, map[string]any{"hash-a": usable}, prefillBody[reqcommon.FieldECTransferParams])
}

func TestPrefillStep_PassthroughUnavailableOmitsECTransferParams(t *testing.T) {
	var prefillBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &prefillBody)
		_ = json.NewEncoder(w).Encode(map[string]any{"kv_transfer_params": map[string]any{}})
	}))
	defer server.Close()

	step, err := NewPrefillStep(gateway.New(config.GatewayConfig{Address: server.URL}), map[string]any{
		ParamECConnector: ec.NIXL,
	})
	require.NoError(t, err)

	reqCtx := &pipeline.RequestContext{
		RequestID:    "req-passthrough-unavailable",
		OriginalPath: reqcommon.PathChatCompletions,
		Model:        "m",
		Body: map[string]any{
			"model": "m",
			"messages": []any{map[string]any{
				"role":    "user",
				"content": []any{map[string]any{"type": "image_url", "image_url": map[string]any{"url": testImageURL}}},
			}},
		},
		ECTransferParams: []map[string]any{
			{"hash-a": map[string]any{"modality": "image", "item_indices": []any{0}, "metadata": map[string]any{}}},
		},
	}
	require.NoError(t, step.Execute(t.Context(), reqCtx))

	require.Contains(t, prefillBody, reqcommon.FieldMessages)
	require.NotContains(t, prefillBody, reqcommon.FieldECTransferParams)
}

func TestPrefillStep_CompletionsFormat(t *testing.T) {
	var prefillBody map[string]any

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != reqcommon.PathCompletions {
			t.Fatalf("unexpected path: %s", r.URL.Path)
		}
		if r.Header.Get(reqcommon.EPPProfileHeaderKey) != gateway.PhasePrefill {
			t.Fatalf("expected x-llm-d-epp-profile: prefill, got %q", r.Header.Get(reqcommon.EPPProfileHeaderKey))
		}
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &prefillBody)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"kv_transfer_params": map[string]any{"block_id": "block-1", "peer_host": "10.0.0.5", "peer_port": 6001},
		})
	}))
	defer server.Close()

	gwClient := gateway.New(config.GatewayConfig{Address: server.URL})
	step, err := NewPrefillStep(gwClient, map[string]any{})
	if err != nil {
		t.Fatal(err)
	}

	reqCtx := &pipeline.RequestContext{
		RequestID:         "req-compl",
		OriginalPath:      reqcommon.PathCompletions,
		Model:             "test-model",
		TokenIDs:          []uint32{1, 2345, 6789},
		Body:              map[string]any{reqcommon.FieldPrompt: "hello", reqcommon.FieldSuffix: " end"},
		MultimodalEntries: nil,
		KVTransferParams:  make(map[string]any),
	}

	err = step.Execute(context.Background(), reqCtx)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if _, ok := prefillBody["token_ids"]; ok {
		t.Fatal("completions format should not have token_ids field")
	}
	prompt, ok := prefillBody["prompt"].([]any)
	if !ok || len(prompt) != 3 {
		t.Fatalf("expected prompt with 3 token_ids, got %v", prefillBody["prompt"])
	}
	if _, ok := prefillBody[reqcommon.FieldSuffix]; ok {
		t.Fatal("prefill sent suffix alongside rendered token IDs")
	}
	if prefillBody["request_id"] != "req-compl" {
		t.Fatalf("expected request_id, got %v", prefillBody["request_id"])
	}
	// The request body is built from RequestContext, so this guards against the branch
	// starting to forward client limits.
	if prefillBody["max_tokens"] != float64(1) {
		t.Fatalf("expected max_tokens=1, got %v", prefillBody["max_tokens"])
	}
	if _, ok := prefillBody["min_tokens"]; ok {
		t.Fatalf("expected min_tokens to be stripped, got %v", prefillBody["min_tokens"])
	}
	// The legacy Completions API does not define max_completion_tokens.
	if _, ok := prefillBody["max_completion_tokens"]; ok {
		t.Fatalf("completions request carries max_completion_tokens=%v", prefillBody["max_completion_tokens"])
	}
	// Completions format has top-level kv_transfer_params
	kvParams, ok := prefillBody["kv_transfer_params"].(map[string]any)
	if !ok {
		t.Fatal("expected kv_transfer_params in completions format")
	}
	if kvParams["do_remote_decode"] != true {
		t.Fatalf("expected do_remote_decode=true, got %v", kvParams["do_remote_decode"])
	}
}

func TestPrefillStep_CompletionsFormat_NoRenderedTokens(t *testing.T) {
	var prefillBody map[string]any

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &prefillBody)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"kv_transfer_params": map[string]any{"block_id": "block-1", "peer_host": "10.0.0.5", "peer_port": 6001},
		})
	}))
	defer server.Close()

	gwClient := gateway.New(config.GatewayConfig{Address: server.URL})
	step, err := NewPrefillStep(gwClient, map[string]any{})
	if err != nil {
		t.Fatal(err)
	}

	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-compl",
		OriginalPath:     reqcommon.PathCompletions,
		Model:            "test-model",
		TokenIDs:         nil,
		Body:             map[string]any{"prompt": "Hello", reqcommon.FieldSuffix: json.RawMessage(`" world"`)},
		KVTransferParams: make(map[string]any),
	}

	if err := step.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if prefillBody["prompt"] != "Hello" {
		t.Fatalf("expected original prompt to pass through, got %v", prefillBody["prompt"])
	}
	if got := prefillBody[reqcommon.FieldSuffix]; got != " world" {
		t.Fatalf("prefill suffix = %v, want %q", got, " world")
	}
}

// A declared Content-Length longer than the 503 body cuts the TRACE pre-read
// short; the step must still report the 503.
func TestPrefillStep_UpstreamStatusSurvivesInterruptedTraceRead(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Length", "100")
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = io.WriteString(w, `{"error":"overloaded`)
	}))
	defer server.Close()

	step, err := NewPrefillStep(gateway.New(config.GatewayConfig{Address: server.URL}), map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-trace",
		OriginalPath:     reqcommon.PathCompletions,
		Model:            "test-model",
		Body:             map[string]any{"prompt": "Hello"},
		KVTransferParams: make(map[string]any),
	}

	logger := funcr.NewJSON(func(string) {}, funcr.Options{Verbosity: logutil.TRACE})
	err = step.Execute(log.IntoContext(context.Background(), logger), reqCtx)
	var upstream *pipeline.UpstreamError
	if !errors.As(err, &upstream) || upstream.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("expected UpstreamError 503, got %v", err)
	}
}

func TestPrefillStep_RejectsIncompleteResponseAfterMetadata(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Length", "3")
		_, _ = io.WriteString(w, "{}")
	}))
	defer server.Close()

	step, err := NewPrefillStep(gateway.New(config.GatewayConfig{Address: server.URL}), nil)
	if err != nil {
		t.Fatal(err)
	}
	reqCtx := &pipeline.RequestContext{
		RequestID:    "req-incomplete",
		OriginalPath: reqcommon.PathCompletions,
		Model:        "test-model",
		Body:         map[string]any{"prompt": "Hello"},
	}
	if err := step.Execute(t.Context(), reqCtx); !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Fatalf("expected incomplete response error, got %v", err)
	}
}

func TestPrefillStep_ChatCompletionsFormat(t *testing.T) {
	var prefillBody map[string]any

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != reqcommon.PathChatCompletions {
			t.Fatalf("unexpected path: %s", r.URL.Path)
		}
		if r.Header.Get(reqcommon.EPPProfileHeaderKey) != gateway.PhasePrefill {
			t.Fatalf("expected x-llm-d-epp-profile: prefill, got %q", r.Header.Get(reqcommon.EPPProfileHeaderKey))
		}
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &prefillBody)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"kv_transfer_params": map[string]any{"block_id": "block-2", "peer_host": "10.0.0.5", "peer_port": 6001},
		})
	}))
	defer server.Close()

	gwClient := gateway.New(config.GatewayConfig{Address: server.URL})
	step, err := NewPrefillStep(gwClient, map[string]any{
		ParamECConnector: ec.NIXL,
	})
	if err != nil {
		t.Fatal(err)
	}

	reqCtx := &pipeline.RequestContext{
		RequestID:    "req-chat",
		OriginalPath: reqcommon.PathChatCompletions,
		Model:        "test-model",
		TokenIDs:     []uint32{1, 32000, 32000, 32000, 2345},
		Body: map[string]any{
			"model":  "test-model",
			"stream": false,
			"messages": []any{
				map[string]any{"role": "user", "content": "hello"},
			},
		},
		MultimodalEntries: []pipeline.MultimodalEntry{
			{Modality: reqcommon.ModalityImage, Hash: "hash-a", KwargsData: "dGVuc29y", Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 3}},
		},
		ECTransferParams: []map[string]any{
			{"hash-a": map[string]any{"peer_host": "10.0.0.1", "peer_port": 5501, "size_bytes": 1228800, "nixl_agent_metadata_b64": "bml4..."}},
		},
		KVTransferParams: make(map[string]any),
	}

	err = step.Execute(context.Background(), reqCtx)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if prefillBody["model"] != "test-model" {
		t.Fatalf("expected model from original body, got %v", prefillBody["model"])
	}
	if _, ok := prefillBody["messages"]; !ok {
		t.Fatal("expected messages from original body in chat format")
	}

	// Verify no tokens field (dead field, never consumed downstream)
	if _, ok := prefillBody["tokens"]; ok {
		t.Fatal("chat format should not have a tokens field")
	}

	// Verify ec_transfer_params is forwarded in chat format
	ecParams, ok := prefillBody["ec_transfer_params"].(map[string]any)
	if !ok {
		t.Fatal("expected ec_transfer_params in chat format prefill body")
	}
	ecEntry, ok := ecParams["hash-a"].(map[string]any)
	if !ok || len(ecEntry) == 0 {
		t.Errorf("ec_transfer_params[hash-a] missing or empty: %v", ecParams["hash-a"])
	}

	// Verify top-level kv_transfer_params
	if _, ok := prefillBody["kv_transfer_params"]; !ok {
		t.Fatal("expected kv_transfer_params in chat format")
	}
	// Verify no top-level token_ids
	if _, ok := prefillBody["token_ids"]; ok {
		t.Fatal("chat format should not have top-level token_ids")
	}
	if _, ok := prefillBody["request_id"]; ok {
		t.Fatal("chat format should not have request_id (uses original body)")
	}
}

func TestPrefillStep_ResponsesFormat(t *testing.T) {
	var prefillBody map[string]any

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != reqcommon.PathResponses {
			t.Fatalf("unexpected path: %s", r.URL.Path)
		}
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &prefillBody)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"kv_transfer_params": map[string]any{"block_id": "block-3"},
		})
	}))
	defer server.Close()

	gwClient := gateway.New(config.GatewayConfig{Address: server.URL})
	step, err := NewPrefillStep(gwClient, map[string]any{
		ParamECConnector: ec.NIXL,
	})
	if err != nil {
		t.Fatal(err)
	}

	reqCtx := &pipeline.RequestContext{
		RequestID:    "req-responses",
		OriginalPath: reqcommon.PathResponses,
		Model:        "test-model",
		TokenIDs:     []uint32{1, 2345},
		Body: map[string]any{
			"model":             "test-model",
			"input":             "hello",
			"max_output_tokens": 800,
			"store":             true,
		},
		KVTransferParams: make(map[string]any),
	}

	err = step.Execute(context.Background(), reqCtx)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if prefillBody["model"] != "test-model" {
		t.Fatalf("expected model from original body, got %v", prefillBody["model"])
	}
	if _, ok := prefillBody["input"]; !ok {
		t.Fatal("expected input from original body in responses format")
	}
	// Verify no tokens field (dead field, never consumed downstream)
	if _, ok := prefillBody["tokens"]; ok {
		t.Fatal("prefill request should not have a tokens field")
	}
	if _, ok := prefillBody["kv_transfer_params"]; !ok {
		t.Fatal("expected kv_transfer_params in responses format")
	}
	// The Responses API caps output on max_output_tokens, so the client value
	// is rewritten rather than left to run the prefiller to completion.
	if prefillBody["max_output_tokens"] != float64(1) {
		t.Fatalf("expected max_output_tokens=1, got %v", prefillBody["max_output_tokens"])
	}
	// store defaults to true in the Responses schema, so a prefill step that
	// forwarded it would ask a store-enabled worker to retain its output.
	if prefillBody["store"] != false {
		t.Fatalf("expected store=false, got %v", prefillBody["store"])
	}
	// The Responses API defines neither field, so capping them would put an
	// unknown field on the wire.
	if _, ok := prefillBody["max_tokens"]; ok {
		t.Fatalf("responses request carries max_tokens=%v", prefillBody["max_tokens"])
	}
	if _, ok := prefillBody["max_completion_tokens"]; ok {
		t.Fatalf("responses request carries max_completion_tokens=%v", prefillBody["max_completion_tokens"])
	}
}

func TestPrefillStep_MessagesFormat(t *testing.T) {
	var prefillBody map[string]any

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != reqcommon.PathMessages {
			t.Fatalf("unexpected path: %s", r.URL.Path)
		}
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &prefillBody)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"kv_transfer_params": map[string]any{"block_id": "block-4"},
		})
	}))
	defer server.Close()

	gwClient := gateway.New(config.GatewayConfig{Address: server.URL})
	step, err := NewPrefillStep(gwClient, map[string]any{
		ParamKVConnector: kv.NIXL,
		ParamECConnector: ec.NIXL,
	})
	if err != nil {
		t.Fatal(err)
	}

	reqCtx := &pipeline.RequestContext{
		RequestID:    "req-messages",
		OriginalPath: reqcommon.PathMessages,
		Model:        "test-model",
		Body: map[string]any{
			"model":      "test-model",
			"max_tokens": 800,
			"stream":     true,
			"thinking":   map[string]any{"type": "enabled", "budget_tokens": 512},
			"messages":   []any{map[string]any{"role": "user", "content": "hello"}},
		},
		ECTransferParams: []map[string]any{{"hash-x": map[string]any{"peer_host": "10.0.0.1"}}},
		KVTransferParams: make(map[string]any),
	}

	if err := step.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if _, ok := prefillBody["messages"].([]any); !ok {
		t.Fatal("expected the client's messages array in the prefill body")
	}
	if prefillBody["max_tokens"] != float64(1) {
		t.Fatalf("expected max_tokens=1, got %v", prefillBody["max_tokens"])
	}
	if prefillBody["stream"] != false {
		t.Fatalf("expected stream=false, got %v", prefillBody["stream"])
	}
	// The Messages API defines no max_completion_tokens, so capping it would put
	// an unknown field on the wire.
	if _, ok := prefillBody["max_completion_tokens"]; ok {
		t.Fatalf("messages request carries max_completion_tokens=%v", prefillBody["max_completion_tokens"])
	}
	// An enabled thinking is dropped from the one-token leg (see CapSingleToken);
	// kv_transfer_params still marks the leg as a remote-decode prefill.
	if thinking, ok := prefillBody["thinking"]; ok {
		t.Fatalf("messages prefill carries thinking=%v", thinking)
	}
	kvParams, ok := prefillBody["kv_transfer_params"].(map[string]any)
	if !ok || kvParams["do_remote_decode"] != true {
		t.Fatalf("expected kv_transfer_params with do_remote_decode=true, got %v", prefillBody["kv_transfer_params"])
	}
	if _, ok := prefillBody["ec_transfer_params"]; !ok {
		t.Fatal("expected ec_transfer_params in the prefill body")
	}
	if reqCtx.KVTransferParams["block_id"] != "block-4" {
		t.Fatalf("expected the prefill response's kv_transfer_params kept, got %v", reqCtx.KVTransferParams)
	}
}

func TestPrefillStep_ChatCompletionsFormat_ForcesNonStreaming(t *testing.T) {
	var prefillBody map[string]any

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != reqcommon.PathChatCompletions {
			t.Fatalf("unexpected path: %s", r.URL.Path)
		}
		if r.Header.Get(reqcommon.EPPProfileHeaderKey) != gateway.PhasePrefill {
			t.Fatalf("expected x-llm-d-epp-profile: prefill, got %q", r.Header.Get(reqcommon.EPPProfileHeaderKey))
		}
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &prefillBody)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"kv_transfer_params": map[string]any{"block_id": "block-3"},
		})
	}))
	defer server.Close()

	gwClient := gateway.New(config.GatewayConfig{Address: server.URL})
	step, err := NewPrefillStep(gwClient, map[string]any{})
	if err != nil {
		t.Fatal(err)
	}

	reqCtx := &pipeline.RequestContext{
		RequestID:    "req-chat-stream",
		OriginalPath: reqcommon.PathChatCompletions,
		Model:        "test-model",
		Body: map[string]any{
			"model":          "test-model",
			"stream":         true,
			"stream_options": map[string]any{"include_usage": true},
			"messages": []any{
				map[string]any{"role": "user", "content": "hello"},
			},
		},
		KVTransferParams: make(map[string]any),
	}

	if err := step.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if prefillBody["stream"] != false {
		t.Fatalf("expected prefill request to force stream=false, got %v", prefillBody["stream"])
	}
	if _, ok := prefillBody["stream_options"]; ok {
		t.Fatalf("expected stream_options to be stripped from prefill request, got %v", prefillBody["stream_options"])
	}
}

// TestPrefillStep_ChatCompletionsFormat_CapsMaxCompletionTokens is a
// regression test: buildPrefillBody used to clone the client's body and only
// overwrite max_tokens, so a client-supplied max_completion_tokens survived
// at its original, uncapped value alongside the newly-capped max_tokens=1.
func TestPrefillStep_ChatCompletionsFormat_CapsMaxCompletionTokens(t *testing.T) {
	var prefillBody map[string]any

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &prefillBody)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"kv_transfer_params": map[string]any{"block_id": "block-4"},
		})
	}))
	defer server.Close()

	gwClient := gateway.New(config.GatewayConfig{Address: server.URL})
	step, err := NewPrefillStep(gwClient, map[string]any{})
	if err != nil {
		t.Fatal(err)
	}

	reqCtx := &pipeline.RequestContext{
		RequestID:    "req-chat-max-completion-tokens",
		OriginalPath: reqcommon.PathChatCompletions,
		Model:        "test-model",
		Body: map[string]any{
			"model":                 "test-model",
			"max_completion_tokens": 100,
			"messages": []any{
				map[string]any{"role": "user", "content": "hello"},
			},
		},
		KVTransferParams: make(map[string]any),
	}

	if err := step.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if prefillBody["max_tokens"] != float64(1) {
		t.Fatalf("expected prefill request max_tokens=1, got %v", prefillBody["max_tokens"])
	}
	if prefillBody["max_completion_tokens"] != float64(1) {
		t.Fatalf("expected prefill request max_completion_tokens capped to 1, got %v", prefillBody["max_completion_tokens"])
	}
}

// TestPrefillStep_ChatCompletionsFormat_StripsClientMinTokens covers the one
// coordinator path where a client-supplied min_tokens reaches the capped body:
// chat-completions clones reqCtx.Body, while the generate and completions requests
// build fresh bodies that never carry it. reqcommon.CapSingleToken documents why
// min_tokens is stripped.
func TestPrefillStep_ChatCompletionsFormat_StripsClientMinTokens(t *testing.T) {
	var prefillBody map[string]any

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &prefillBody)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"kv_transfer_params": map[string]any{"block_id": "block-5"},
		})
	}))
	defer server.Close()

	gwClient := gateway.New(config.GatewayConfig{Address: server.URL})
	step, err := NewPrefillStep(gwClient, map[string]any{})
	if err != nil {
		t.Fatal(err)
	}

	reqCtx := &pipeline.RequestContext{
		RequestID:    "req-chat-min-tokens",
		OriginalPath: reqcommon.PathChatCompletions,
		Model:        "test-model",
		Body: map[string]any{
			"model":      "test-model",
			"min_tokens": 50,
			"max_tokens": 200,
			"messages": []any{
				map[string]any{"role": "user", "content": "hello"},
			},
		},
		KVTransferParams: make(map[string]any),
	}

	if err := step.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if prefillBody["max_tokens"] != float64(1) {
		t.Fatalf("expected prefill request max_tokens=1, got %v", prefillBody["max_tokens"])
	}
	if _, ok := prefillBody["min_tokens"]; ok {
		t.Fatalf("expected client min_tokens to be stripped, got %v", prefillBody["min_tokens"])
	}
}

// TestSharedStorage_OmitsECTransferParams_InPrefillBody verifies that the
// ec-shared-storage EC connector never emits an ec_transfer_params field on
// the prefill body, in every prefill wire format (chat-completions,
// completions, generate). A regression that set the field unconditionally
// would send "ec_transfer_params": null and silently break ec-shared-storage
// deployments, where the consumer reads embeddings from shared storage.
func TestSharedStorage_OmitsECTransferParams_InPrefillBody(t *testing.T) {
	cases := []struct {
		name         string
		workerFormat string
		originalPath string
		body         map[string]any
	}{
		{
			name:         "ChatCompletions",
			workerFormat: config.WorkerFormatPassthrough,
			originalPath: reqcommon.PathChatCompletions,
			body: map[string]any{
				"model":    "m",
				"messages": []any{map[string]any{"role": "user", "content": "hi"}},
			},
		},
		{name: "Completions", workerFormat: config.WorkerFormatPassthrough, originalPath: reqcommon.PathCompletions},
		{name: "Generate", workerFormat: config.WorkerFormatTokens, originalPath: reqcommon.PathChatCompletions},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var raw []byte
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				raw, _ = io.ReadAll(r.Body)
				_ = json.NewEncoder(w).Encode(map[string]any{"kv_transfer_params": map[string]any{}})
			}))
			defer server.Close()

			step, err := NewPrefillStep(gateway.New(config.GatewayConfig{Address: server.URL}), map[string]any{
				config.ParamWorkerFormat: tc.workerFormat,
				ParamECConnector:         ec.SharedStorage,
			})
			if err != nil {
				t.Fatalf("NewPrefillStep: %v", err)
			}

			reqCtx := &pipeline.RequestContext{
				RequestID:        "req",
				OriginalPath:     tc.originalPath,
				Model:            "m",
				TokenIDs:         []uint32{1, 2, 3},
				Body:             tc.body,
				KVTransferParams: make(map[string]any),
			}
			if err := step.Execute(context.Background(), reqCtx); err != nil {
				t.Fatalf("Execute: %v", err)
			}

			var parsed map[string]any
			if err := json.Unmarshal(raw, &parsed); err != nil {
				t.Fatalf("unmarshal prefill body: %v", err)
			}
			if _, ok := parsed["ec_transfer_params"]; ok {
				t.Errorf("ec-shared-storage must not set ec_transfer_params; body=%s", raw)
			}
		})
	}
}

// TestPrefillStep_ConflictingECParams_RejectsRequest verifies the load-bearing
// "reject the request" contract end to end: when two encode responses carry
// conflicting descriptors for the same mm_hash, PrefillStep.Execute must fail
// and never reach the gateway. The unit-level conflict test
// (TestNIXL_MergeAndPrepare_DuplicateHashes_Conflict) covers the connector in
// isolation; this confirms the error propagates through the step boundary.
func TestPrefillStep_ConflictingECParams_RejectsRequest(t *testing.T) {
	gatewayHit := false
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gatewayHit = true
		_ = json.NewEncoder(w).Encode(map[string]any{"kv_transfer_params": map[string]any{}})
	}))
	defer server.Close()

	step, err := NewPrefillStep(gateway.New(config.GatewayConfig{Address: server.URL}), map[string]any{
		config.ParamWorkerFormat: config.WorkerFormatTokens,
		ParamECConnector:         ec.NIXL,
	})
	if err != nil {
		t.Fatal(err)
	}

	reqCtx := &pipeline.RequestContext{
		RequestID: "req-conflict",
		Model:     "test-model",
		TokenIDs:  []uint32{1, 2345},
		MultimodalEntries: []pipeline.MultimodalEntry{
			{Modality: reqcommon.ModalityImage, Hash: "hash-a", Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 1}},
		},
		ECTransferParams: []map[string]any{
			{"hash-a": map[string]any{"peer_host": "10.0.0.1", "peer_port": 5501}},
			{"hash-a": map[string]any{"peer_host": "10.0.0.1", "peer_port": 5599}},
		},
		KVTransferParams: make(map[string]any),
	}

	if err := step.Execute(context.Background(), reqCtx); err == nil {
		t.Fatal("expected Execute to fail on conflicting ec_transfer_params descriptors")
	}
	if gatewayHit {
		t.Error("conflicting descriptors must reject the request before contacting the gateway")
	}
}

// TestPrefillStep_CapturesPeerTopologyHeader verifies that the x-llm-d-peer-topology
// response header set by the prefill EPP's topology-stamp-handler is captured
// into reqCtx.PeerTopology for later forwarding to the decode request.
func TestPrefillStep_CapturesPeerTopologyHeader(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set(reqcommon.PeerTopologyHeaderKey, "host=node12,zone=us-east1-a")
		_ = json.NewEncoder(w).Encode(map[string]any{})
	}))
	defer server.Close()

	gwClient := gateway.New(config.GatewayConfig{Address: server.URL})

	step, err := NewPrefillStep(gwClient, map[string]any{})
	if err != nil {
		t.Fatal(err)
	}

	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-1",
		Model:            "test",
		OriginalPath:     reqcommon.PathVLLMGenerate,
		TokenIDs:         []uint32{1, 2345},
		KVTransferParams: make(map[string]any),
	}

	if err := step.Execute(context.Background(), reqCtx); err != nil {
		t.Fatal(err)
	}
	if got, want := reqCtx.PeerTopology, "host=node12,zone=us-east1-a"; got != want {
		t.Fatalf("reqCtx.PeerTopology = %q, want %q", got, want)
	}
}

// runPrefillWithP2PAddress runs the prefill step against a gateway whose
// response carries p2pAddress on the prefill P2P header, or no header when
// p2pAddress is empty.
func runPrefillWithP2PAddress(t *testing.T, connector, p2pAddress string) (*pipeline.RequestContext, error) {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		if p2pAddress != "" {
			w.Header().Set(routing.KVCachePrefillHeader, p2pAddress)
		}
		_ = json.NewEncoder(w).Encode(map[string]any{})
	}))
	defer server.Close()

	gwClient := gateway.New(config.GatewayConfig{Address: server.URL})
	params := map[string]any{}
	if connector != "" {
		params[ParamKVConnector] = connector
	}
	step, err := NewPrefillStep(gwClient, params)
	if err != nil {
		t.Fatal(err)
	}
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-1",
		Model:            "test",
		OriginalPath:     reqcommon.PathVLLMGenerate,
		TokenIDs:         []uint32{1, 2345},
		KVTransferParams: make(map[string]any),
	}
	return reqCtx, step.Execute(context.Background(), reqCtx)
}

// A connector that reads the prefill response (kv-offloading) gets the
// header, and its error fails the request before decode is sent.
func TestPrefillStep_ReadsPrefillResponseForConnector(t *testing.T) {
	reqCtx, err := runPrefillWithP2PAddress(t, kv.Offloading, "10.0.0.7:7779")
	if err != nil {
		t.Fatal(err)
	}
	if p := reqCtx.PrefillPeer; p == nil || p.Host != "10.0.0.7" || p.Port != 7779 {
		t.Fatalf("read %+v, want 10.0.0.7:7779", p)
	}

	if _, err := runPrefillWithP2PAddress(t, kv.Offloading, ""); err == nil {
		t.Fatal("expected error without the prefill response header")
	}
}

// Other connectors never read the header, malformed or not.
func TestPrefillStep_OtherConnectors_IgnorePrefillResponseHeaders(t *testing.T) {
	reqCtx, err := runPrefillWithP2PAddress(t, kv.NIXL, "10.0.0.7")
	if err != nil {
		t.Fatal(err)
	}
	if reqCtx.PrefillPeer != nil {
		t.Fatalf("read %+v, want nil", reqCtx.PrefillPeer)
	}
}

// A 503 is not run again, also with a re-run left, and the client gets the 503.
func TestPrefillStep_GatewayError(t *testing.T) {
	const drainRejectBody = `{"error":{"message":"Server is shutting down. Please retry on another instance.","type":"ServiceUnavailableError","code":503}}`
	tests := []struct {
		name      string
		maxReruns int
	}{
		{name: "reruns_disabled", maxReruns: 0},
		{name: "rerun_left", maxReruns: 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gwClient, attempts := newPrefillGateway(t, 1, http.StatusServiceUnavailable, drainRejectBody)
			reqCtx := &pipeline.RequestContext{
				RequestID:    "req-1",
				Model:        "test",
				OriginalPath: reqcommon.PathVLLMGenerate,
				TokenIDs:     []uint32{1, 2345},
				MultimodalEntries: []pipeline.MultimodalEntry{
					{Modality: reqcommon.ModalityImage, Hash: "h1", Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 1}},
				},
				ECTransferParams: []map[string]any{
					{"h1": map[string]any{"peer_port": 5501, "size_bytes": 1228800, "nixl_agent_metadata_b64": "bml4..."}},
				},
				KVTransferParams: make(map[string]any),
			}

			err := newPrefillOnlyPipeline(t, gwClient, tt.maxReruns).Execute(rerunTestContext(t), reqCtx)

			var upstream *pipeline.UpstreamError
			require.ErrorAs(t, err, &upstream)
			require.Equal(t, http.StatusServiceUnavailable, upstream.StatusCode)
			require.EqualValues(t, 1, attempts.Load())
		})
	}
}

func TestPrefillStep_UnsupportedFormat(t *testing.T) {
	step, err := NewPrefillStep(gateway.New(config.GatewayConfig{}), map[string]any{})
	if err != nil {
		t.Fatal(err)
	}

	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-1",
		Model:            "test",
		Body:             map[string]any{},
		KVTransferParams: make(map[string]any),
	}

	body, _, err := step.(*PrefillStep).buildPrefillBody(context.Background(), reqCtx, reqcommon.APIType(99))
	if err == nil {
		t.Fatalf("expected error for unsupported format, got body %v", body)
	}
	if want := "unsupported request format APIType(99): no coordinator route serves it"; err.Error() != want {
		t.Fatalf("expected error %q, got %q", want, err.Error())
	}
}

// TestPrefillStep_CoercesInvalidKVTransferParams verifies that a prefill
// response whose kv_transfer_params is not a usable JSON object (non-object
// type, explicit null, empty object, or absent) is coerced to no transfer
// params rather than failing the prefill step, mirroring the EC NIXL
// connector's ecParamsFromResponse. Each case must succeed and leave
// KVTransferParams empty.
//
// For the kv-nixl connector a missing handshake is also surfaced with a
// warning, because decode will recompute the whole prompt. The
// kv-shared-storage connector returns no params by design, so no warning is
// expected there.
func TestPrefillStep_CoercesInvalidKVTransferParams(t *testing.T) {
	cases := []struct {
		name     string
		body     map[string]any
		kvConn   string
		wantWarn bool
	}{
		{name: "NonObjectString", body: map[string]any{"kv_transfer_params": "not-an-object"}, kvConn: kv.NIXL, wantWarn: true},
		{name: "NonObjectArray", body: map[string]any{"kv_transfer_params": []any{1, 2}}, kvConn: kv.NIXL, wantWarn: true},
		{name: "ExplicitNull", body: map[string]any{"kv_transfer_params": nil}, kvConn: kv.NIXL, wantWarn: true},
		{name: "EmptyObject", body: map[string]any{"kv_transfer_params": map[string]any{}}, kvConn: kv.NIXL, wantWarn: true},
		{name: "FieldAbsent", body: map[string]any{"other": "field"}, kvConn: kv.NIXL, wantWarn: true},
		{name: "SharedStorageNull", body: map[string]any{"kv_transfer_params": nil}, kvConn: kv.SharedStorage, wantWarn: false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_ = json.NewEncoder(w).Encode(tc.body)
			}))
			defer server.Close()

			step, err := NewPrefillStep(gateway.New(config.GatewayConfig{Address: server.URL}), map[string]any{
				config.ParamWorkerFormat: config.WorkerFormatTokens,
				ParamKVConnector:         tc.kvConn,
				ParamECConnector:         ec.NIXL,
			})
			if err != nil {
				t.Fatal(err)
			}

			sink := &logCaptureSink{}
			ctx := log.IntoContext(context.Background(), logr.New(sink))

			reqCtx := &pipeline.RequestContext{
				RequestID:        "req-1",
				Model:            "test-model",
				TokenIDs:         []uint32{1, 2345},
				KVTransferParams: make(map[string]any),
			}

			if err := step.Execute(ctx, reqCtx); err != nil {
				t.Fatalf("invalid kv_transfer_params should be coerced, not fail the prefill: %v", err)
			}
			if len(reqCtx.KVTransferParams) != 0 {
				t.Fatalf("expected no kv_transfer_params recorded, got %v", reqCtx.KVTransferParams)
			}
			gotWarn := countLogMsgs(sink.infos, "prefill returned no kv_transfer_params.remote_block_ids")
			if tc.wantWarn && gotWarn == 0 {
				t.Fatalf("expected a warning log for missing kv_transfer_params with %s, infos=%v", tc.kvConn, sink.infos)
			}
			if !tc.wantWarn && gotWarn > 0 {
				t.Fatalf("did not expect a warning log for %s, infos=%v", tc.kvConn, sink.infos)
			}
		})
	}
}

func TestPrefillStep_DebugRequestRecord(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{"kv_transfer_params": nil})
	}))
	defer server.Close()

	step, err := NewPrefillStep(gateway.New(config.GatewayConfig{Address: server.URL}), map[string]any{
		config.ParamWorkerFormat: config.WorkerFormatTokens,
		ParamKVConnector:         kv.SharedStorage,
		ParamECConnector:         ec.NIXL,
	})
	if err != nil {
		t.Fatal(err)
	}

	logger, records := captureLogger(logutil.DEBUG)
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-1",
		Model:            "test-model",
		TokenIDs:         []uint32{1, 2345},
		KVTransferParams: make(map[string]any),
		OriginalHeaders:  http.Header{"Authorization": {"Bearer secret"}},
	}
	if err := step.Execute(log.IntoContext(context.Background(), logger), reqCtx); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	want := []string{
		`"msg"="request body"`,
		`"path"="` + reqcommon.PathVLLMGenerate + `"`,
		`"bodyLen"=`,
		`"authorization"="[REDACTED]"`,
		`"x-request-id"="req-1"`,
	}
	if got := countRecords(records(), want...); got != 1 {
		t.Errorf("%d records contain %v, want 1, records=%v", got, want, records())
	}
	if got := countRecords(records(), "Bearer secret"); got != 0 {
		t.Errorf("%d records contain the authorization value, want 0, records=%v", got, records())
	}
}

// countLogMsgs counts the captured info lines whose message contains substr.
func countLogMsgs(infos []capturedLog, substr string) int {
	n := 0
	for _, c := range infos {
		if strings.Contains(c.msg, substr) {
			n++
		}
	}
	return n
}

// TestPrefillStep_FreshBodyForwardsCacheSaltAndPriority covers the formats
// whose prefill body is built from RequestContext rather than cloned:
// vLLM salts the first block hash with cache_salt, so a prefill without it
// shares cache blocks with unsalted requests.
func TestPrefillStep_FreshBodyForwardsCacheSaltAndPriority(t *testing.T) {
	step, err := NewPrefillStep(gateway.New(config.GatewayConfig{}), map[string]any{})
	if err != nil {
		t.Fatal(err)
	}

	for _, tc := range []struct {
		name   string
		format reqcommon.APIType
		body   map[string]any
	}{
		{"completions with salt and priority", reqcommon.APITypeCompletions, map[string]any{"prompt": "hi", reqcommon.FieldCacheSalt: "s", reqcommon.FieldPriority: -5}},
		{"generate with salt and priority", reqcommon.APITypeVLLMGenerate, map[string]any{reqcommon.FieldCacheSalt: "s", reqcommon.FieldPriority: -5}},
		{"completions without salt or priority", reqcommon.APITypeCompletions, map[string]any{"prompt": "hi"}},
		{"generate without salt or priority", reqcommon.APITypeVLLMGenerate, map[string]any{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reqCtx := &pipeline.RequestContext{
				RequestID:        "req-salt",
				Model:            "test",
				TokenIDs:         []uint32{1, 2},
				Body:             tc.body,
				KVTransferParams: make(map[string]any),
			}
			body, _, err := step.(*PrefillStep).buildPrefillBody(context.Background(), reqCtx, tc.format)
			if err != nil {
				t.Fatal(err)
			}
			for _, field := range []string{reqcommon.FieldCacheSalt, reqcommon.FieldPriority} {
				want, inClient := tc.body[field]
				got, inPrefill := body[field]
				if inClient != inPrefill || got != want {
					t.Errorf("%s: prefill has %v (present=%v), client sent %v (present=%v)", field, got, inPrefill, want, inClient)
				}
			}
		})
	}
}

// With forward_prompt_token_ids set, chat-shaped prefill requests in the
// OpenAI format carry the rendered token IDs in
// kv_transfer_params.prompt_token_ids next to the connector's fields.
// Multimodal, echo, unrendered and non-chat requests, and requests with the
// parameter unset, carry none.
func TestPrefillStep_PromptTokenIDsInKVParams(t *testing.T) {
	for _, tc := range promptTokenIDsCases() {
		t.Run(tc.name, func(t *testing.T) {
			var sent map[string]any
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_ = json.NewDecoder(r.Body).Decode(&sent)
				_ = json.NewEncoder(w).Encode(map[string]any{"kv_transfer_params": map[string]any{}})
			}))
			defer server.Close()

			step, err := NewPrefillStep(gateway.New(config.GatewayConfig{Address: server.URL}), tc.params)
			if err != nil {
				t.Fatal(err)
			}
			reqCtx := &pipeline.RequestContext{
				OriginalPath:      tc.path,
				TokenIDs:          tc.tokens,
				MultimodalEntries: tc.entries,
				Body:              map[string]any{"model": testModelName},
			}
			maps.Copy(reqCtx.Body, tc.extra)
			if err := step.Execute(t.Context(), reqCtx); err != nil {
				t.Fatal(err)
			}
			kvParams, _ := sent[reqcommon.FieldKVTransferParams].(map[string]any)
			got, ok := kvParams[reqcommon.FieldPromptTokenIDs]
			if ok != tc.want {
				t.Fatalf("prompt_token_ids present = %v, want %v (params %v)", ok, tc.want, kvParams)
			}
			if tc.want && fmt.Sprint(got) != fmt.Sprint(tc.tokens) {
				t.Fatalf("prompt_token_ids = %v, want %v", got, tc.tokens)
			}
			if kvParams[reqcommon.FieldDoRemoteDecode] != true {
				t.Fatalf("do_remote_decode = %v, want true", kvParams[reqcommon.FieldDoRemoteDecode])
			}
			if _, onClientBody := reqCtx.Body[reqcommon.FieldKVTransferParams]; onClientBody {
				t.Fatal("prefill must not write kv_transfer_params to reqCtx.Body")
			}
		})
	}
}

func TestPrefillStep_ForwardPromptTokenIDs_RejectsInvalidParams(t *testing.T) {
	tests := []struct {
		name   string
		params map[string]any
	}{
		{name: "non_bool", params: map[string]any{ParamForwardPromptTokenIDs: "yes"}},
		{name: "tokens_in_format", params: map[string]any{ParamForwardPromptTokenIDs: true, config.ParamWorkerFormat: config.WorkerFormatTokens}},
		{name: "deprecated_tokens_in_format", params: map[string]any{ParamForwardPromptTokenIDs: true, config.ParamUseOpenAIFormat: false}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := NewPrefillStep(gateway.New(config.GatewayConfig{Address: "http://unused"}), tc.params); err == nil {
				t.Fatal("expected an error")
			}
		})
	}
}

func TestPrefillStep_PreservesRawFieldsUnescaped(t *testing.T) {
	var sent []byte
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sent, _ = io.ReadAll(r.Body)
		_ = json.NewEncoder(w).Encode(map[string]any{"kv_transfer_params": map[string]any{}})
	}))
	defer server.Close()

	step, err := NewPrefillStep(gateway.New(config.GatewayConfig{Address: server.URL}), map[string]any{
		config.ParamWorkerFormat: config.WorkerFormatPassthrough,
	})
	if err != nil {
		t.Fatal(err)
	}

	const rawMessages = `[{"role":"user","content":"<b>a&b</b>"}]`
	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathChatCompletions,
		Body: map[string]any{
			"model":    testModelName,
			"messages": json.RawMessage(rawMessages),
		},
	}
	if err := step.Execute(t.Context(), reqCtx); err != nil {
		t.Fatalf("Execute: %v", err)
	}
	wantSubstr := `"messages":` + rawMessages
	if !strings.Contains(string(sent), wantSubstr) {
		t.Fatalf("prefill wire body did not preserve unescaped raw messages:\n got: %s\nwant substring: %s", sent, wantSubstr)
	}
}

func TestPrefillStep_RejectsOversizedResponse(t *testing.T) {
	padding := strings.Repeat(" ", reqcommon.MaxPrefillResponseBytes)
	for _, tc := range []struct {
		name, prefix, suffix string
	}{
		{"within_json", "{", "}"},
		{"after_json", "{}", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				_, _ = io.WriteString(w, tc.prefix)
				_, _ = io.WriteString(w, padding)
				_, _ = io.WriteString(w, tc.suffix)
			}))
			defer server.Close()
			step, err := NewPrefillStep(gateway.New(config.GatewayConfig{Address: server.URL}), nil)
			if err != nil {
				t.Fatal(err)
			}
			reqCtx := &pipeline.RequestContext{
				RequestID: "req-limit", OriginalPath: reqcommon.PathCompletions,
				Model: testModelName, Body: map[string]any{"prompt": "Hello"},
			}
			var limit *http.MaxBytesError
			if err := step.Execute(t.Context(), reqCtx); !errors.As(err, &limit) {
				t.Fatalf("expected response limit error, got %v", err)
			}
		})
	}
}

// TestPrefillStep_CompletionsTokenizesPromptLikeDecode checks that the fresh
// completions prefill body carries every client field vLLM uses to build the
// prompt, with the values decode forwards: decode pulls the prefill KV, so a
// prefill that tokenizes the prompt differently hands decode KV computed for
// another token sequence.
func TestPrefillStep_CompletionsTokenizesPromptLikeDecode(t *testing.T) {
	prefill, err := NewPrefillStep(gateway.New(config.GatewayConfig{}), map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	decode, err := NewDecodeStep(gateway.New(config.GatewayConfig{}), map[string]any{})
	if err != nil {
		t.Fatal(err)
	}

	for _, tc := range []struct {
		name     string
		tokenIDs []uint32
		body     map[string]any
		// omitsTruncate marks a truncate_prompt_tokens that prefill must not
		// forward (-1, see copyCompletionsPromptFields).
		omitsTruncate bool
	}{
		{"unrendered_truncate_prompt_tokens", nil, map[string]any{"prompt": "hi", "truncate_prompt_tokens": float64(4096)}, false},
		{"unrendered_truncate_prompt_tokens_minus_one", nil, map[string]any{"prompt": "hi", "truncate_prompt_tokens": json.RawMessage(`-1`)}, true},
		{"unrendered_truncate_prompt_tokens_minus_one_float", nil, map[string]any{"prompt": "hi", "truncate_prompt_tokens": float64(-1)}, true},
		{"unrendered_truncate_prompt_tokens_minus_one_json_number", nil, map[string]any{"prompt": "hi", "truncate_prompt_tokens": json.Number("-1")}, true},
		{"unrendered_truncation_side", nil, map[string]any{"prompt": "hi", "truncate_prompt_tokens": float64(8), "truncation_side": "right"}, false},
		{"unrendered_add_special_tokens", nil, map[string]any{"prompt": "hi", "add_special_tokens": false}, false},
		{"unrendered_prompt_embeds", nil, map[string]any{"prompt_embeds": "ZW1iZWRz"}, false},
		{"unrendered_suffix", nil, map[string]any{"prompt": "hi", reqcommon.FieldSuffix: " end"}, false},
		{"unrendered_empty_suffix", nil, map[string]any{"prompt": "hi", reqcommon.FieldSuffix: ""}, false},
		{"token_prompt_with_truncate_prompt_tokens", []uint32{1, 2, 3}, map[string]any{"prompt": []any{1.0, 2.0, 3.0}, "truncate_prompt_tokens": float64(2)}, false},
		{"no_prompt_shaping_fields", nil, map[string]any{"prompt": "hi"}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			newReqCtx := func() *pipeline.RequestContext {
				return &pipeline.RequestContext{
					RequestID:        "req-compl",
					OriginalPath:     reqcommon.PathCompletions,
					Model:            "test",
					TokenIDs:         tc.tokenIDs,
					Body:             maps.Clone(tc.body),
					KVTransferParams: make(map[string]any),
				}
			}
			prefillBody, _, err := prefill.(*PrefillStep).buildPrefillBody(context.Background(), newReqCtx(), reqcommon.APITypeCompletions)
			if err != nil {
				t.Fatal(err)
			}
			decodeCtx := newReqCtx()
			if err := decode.(*DecodeStep).prepareDecodeBody(context.Background(), decodeCtx); err != nil {
				t.Fatal(err)
			}
			// Prefill always writes prompt, as null when the client sent only
			// prompt_embeds; vLLM reads a null prompt as absent, so compare its value.
			// fmt.Sprint also matches a token prompt across slice types.
			if got, want := prefillBody[reqcommon.FieldPrompt], decodeCtx.Body[reqcommon.FieldPrompt]; fmt.Sprint(got) != fmt.Sprint(want) {
				t.Errorf("prompt: prefill has %v, decode has %v", got, want)
			}
			for _, field := range []string{reqcommon.FieldPromptEmbeds, reqcommon.FieldTruncatePromptTokens, reqcommon.FieldTruncationSide, reqcommon.FieldAddSpecialTokens, reqcommon.FieldSuffix} {
				got, inPrefill := prefillBody[field]
				want, inDecode := decodeCtx.Body[field]
				if field == reqcommon.FieldTruncatePromptTokens && tc.omitsTruncate {
					if inPrefill || !inDecode {
						t.Errorf("%s: prefill has %v (present=%v), want absent; decode present=%v, want present", field, got, inPrefill, inDecode)
					}
					continue
				}
				if inPrefill != inDecode || got != want {
					t.Errorf("%s: prefill has %v (present=%v), decode has %v (present=%v)", field, got, inPrefill, want, inDecode)
				}
			}
		})
	}
}

// TestPrefillStep_GenerateSendsPromptLikeDecode checks that the generate
// prefill body carries the prompt fields decode forwards, with or without a
// render step: decode pulls the prefill KV, so a prefill built from another
// prompt hands decode KV for the wrong token sequence.
func TestPrefillStep_GenerateSendsPromptLikeDecode(t *testing.T) {
	prefill, err := NewPrefillStep(gateway.New(config.GatewayConfig{}), map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	decode, err := NewDecodeStep(gateway.New(config.GatewayConfig{}), map[string]any{})
	if err != nil {
		t.Fatal(err)
	}

	features := map[string]any{
		"mm_hashes":       map[string]any{"image": []any{"hash-a"}},
		"mm_placeholders": map[string]any{"image": []any{map[string]any{"offset": float64(1), "length": float64(3)}}},
		"kwargs_data":     map[string]any{"image": []any{testKwargsA}},
	}
	for _, tc := range []struct {
		name     string
		tokenIDs []uint32
		body     map[string]any
	}{
		{"unrendered_text_only", nil, map[string]any{"token_ids": []any{101.0, 102.0, 103.0}}},
		{"unrendered_features", nil, map[string]any{"token_ids": []any{1.0, 9.0, 9.0, 9.0, 2.0}, "features": features}},
		{"unrendered_content_parts", nil, map[string]any{"token_ids": []any{1.0, 9.0, 2.0}, "content_parts": json.RawMessage(`[{"type":"image_url","url":"data:image/png;base64,AAAA"}]`)}},
		{"rendered_text_only", []uint32{101, 102, 103}, map[string]any{"token_ids": []any{101.0, 102.0, 103.0}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			newReqCtx := func() *pipeline.RequestContext {
				body := map[string]any{"model": "test", "sampling_params": map[string]any{"max_tokens": 16.0}}
				maps.Copy(body, tc.body)
				return &pipeline.RequestContext{
					RequestID:        "req-gen",
					OriginalPath:     reqcommon.PathVLLMGenerate,
					Model:            "test",
					TokenIDs:         tc.tokenIDs,
					Body:             body,
					KVTransferParams: make(map[string]any),
				}
			}
			prefillBody, _, err := prefill.(*PrefillStep).buildPrefillBody(context.Background(), newReqCtx(), reqcommon.APITypeVLLMGenerate)
			if err != nil {
				t.Fatal(err)
			}
			decodeCtx := newReqCtx()
			if err := decode.(*DecodeStep).prepareDecodeBody(context.Background(), decodeCtx); err != nil {
				t.Fatal(err)
			}
			// Compared as JSON: prefill may hold rendered []uint32 where decode
			// holds the client's decoded numbers.
			for _, field := range []string{"token_ids", "features", "content_parts"} {
				got, inPrefill := prefillBody[field]
				want, inDecode := decodeCtx.Body[field]
				gotJSON, err := json.Marshal(got)
				if err != nil {
					t.Fatal(err)
				}
				wantJSON, err := json.Marshal(want)
				if err != nil {
					t.Fatal(err)
				}
				if inPrefill != inDecode || string(gotJSON) != string(wantJSON) {
					t.Errorf("%s: prefill has %s (present=%v), decode has %s (present=%v)", field, gotJSON, inPrefill, wantJSON, inDecode)
				}
			}
		})
	}
}

func TestSGLangPrefillEventStatus(t *testing.T) {
	for _, tc := range []struct {
		name, event string
		status      int
	}{
		{"long_line", `{"text":"` + strings.Repeat("x", 1<<20) + `"}`, 0},
		{"abort", `{"meta_info":{"finish_reason":{"type":"abort","status_code":400}}}`, 400},
		{"error", `{"error":{"code":422}}`, 422},
		{"batch", `{"index":0,"meta_info":{"finish_reason":{"type":"abort","status_code":400}}}`, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := drainSGLangPrefill(strings.NewReader("data: " + tc.event + "\n\ndata: [DONE]\n\n"))
			if tc.status == 0 && err == nil {
				return
			}
			var upstream *pipeline.UpstreamError
			if !errors.As(err, &upstream) || upstream.StatusCode != tc.status {
				t.Fatalf("got %v, want status %d", err, tc.status)
			}
		})
	}
}

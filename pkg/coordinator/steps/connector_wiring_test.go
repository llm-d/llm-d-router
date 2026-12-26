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
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// TestPrefillStep_ConnectorShapesPrefillBody verifies that the connector
// selected via params controls the kv_transfer_params shape on the prefill
// request. In generate format, kv_transfer_params is a top-level field.
func TestPrefillStep_ConnectorShapesPrefillBody(t *testing.T) {
	cases := []struct {
		connector  string
		wantFields map[string]any
		// wantKeys are fields that must be present, whatever their value.
		wantKeys   []string
		denyFields []string
	}{
		{
			connector: kv.NIXL,
			wantFields: map[string]any{
				"do_remote_decode":  true,
				"do_remote_prefill": false,
				"remote_engine_id":  nil,
				"remote_block_ids":  nil,
				"remote_host":       nil,
				"remote_port":       nil,
			},
		},
		{
			connector: kv.MoRIIO,
			wantFields: map[string]any{
				"do_remote_decode":  true,
				"do_remote_prefill": false,
				"remote_engine_id":  nil,
				"remote_block_ids":  nil,
				"remote_host":       nil,
				"remote_port":       nil,
			},
		},
		{
			connector:  kv.SharedStorage,
			wantFields: map[string]any{"do_remote_decode": true, "do_remote_prefill": false},
			denyFields: []string{"remote_engine_id", "remote_host", "remote_block_ids", "remote_port"},
		},
		{
			connector:  kv.Offloading,
			wantKeys:   []string{reqcommon.FieldRemoteDecoder},
			denyFields: []string{"do_remote_decode", "do_remote_prefill", reqcommon.FieldRemotePrefiller, reqcommon.FieldRemoteKVSource},
		},
	}

	for _, tc := range cases {
		t.Run(tc.connector, func(t *testing.T) {
			var captured map[string]any
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				body, _ := io.ReadAll(r.Body)
				var parsed map[string]any
				_ = json.Unmarshal(body, &parsed)
				// In generate format, kv_transfer_params is a top-level field.
				captured, _ = parsed["kv_transfer_params"].(map[string]any)
				// kv-offloading reads the prefill pod from the response header.
				w.Header().Set(routing.KVCachePrefillHeader, "10.0.0.7:7777")
				_ = json.NewEncoder(w).Encode(map[string]any{"kv_transfer_params": map[string]any{}})
			}))
			defer srv.Close()

			gwClient := gateway.New(config.GatewayConfig{Address: srv.URL})
			step, err := NewPrefillStep(gwClient, map[string]any{
				config.ParamWorkerFormat: config.WorkerFormatTokens,
				ParamKVConnector:         tc.connector,
			})
			if err != nil {
				t.Fatalf("NewPrefillStep: %v", err)
			}

			reqCtx := &pipeline.RequestContext{
				RequestID:        "req",
				Model:            "m",
				TokenIDs:         []uint32{1, 2},
				KVTransferParams: make(map[string]any),
			}
			if err := step.Execute(context.Background(), reqCtx); err != nil {
				t.Fatalf("Execute: %v", err)
			}

			if captured == nil {
				t.Fatal("kv_transfer_params not found at top level of prefill body")
			}
			for f, want := range tc.wantFields {
				got, ok := captured[f]
				if !ok {
					t.Errorf("missing field %q; got %v", f, captured)
					continue
				}
				if !reflect.DeepEqual(got, want) {
					t.Errorf("field %q = %v, want %v", f, got, want)
				}
			}
			for _, f := range tc.wantKeys {
				if _, ok := captured[f]; !ok {
					t.Errorf("missing field %q; got %v", f, captured)
				}
			}
			for _, f := range tc.denyFields {
				if _, ok := captured[f]; ok {
					t.Errorf("unexpected field %q; got %v", f, captured)
				}
			}
		})
	}
}

// TestDecodeStep_ConnectorShapesDecodeBody verifies the per-connector
// kv_transfer_params shape sent on the decode request. kv-nixl forwards all
// prefill response fields and overrides do_remote_decode/do_remote_prefill;
// kv-shared-storage emits only the two flags.
func TestDecodeStep_ConnectorShapesDecodeBody(t *testing.T) {
	// nixlPrefillResponse simulates the kv_transfer_params returned by a
	// nixl prefill worker (remote addressing fields filled in).
	nixlPrefillResponse := map[string]any{
		"do_remote_decode":  true,
		"do_remote_prefill": false,
		"remote_engine_id":  "e95b1c63-2ba6-4f26-96d0-9338d40a2560",
		"remote_block_ids":  []any{[]any{float64(1)}},
		"remote_request_id": "generate-tokens-550e8400-e29b-41d4-a716-446655440000",
		"remote_host":       "10.130.5.242",
		"remote_port":       float64(5557),
		"tp_size":           float64(2),
	}
	moriioPrefillResponse := map[string]any{
		"do_remote_prefill":       true,
		"do_remote_decode":        false,
		"remote_engine_id":        "engine-prefill",
		"remote_block_ids":        []any{[]any{float64(1)}},
		"remote_host":             "10.130.5.242",
		"remote_handshake_port":   float64(6301),
		"remote_notify_port":      float64(61005),
		"remote_dp_rank":          float64(3),
		"remote_dp_rank_override": true,
		"remote_dp_size":          float64(8),
		"remote_dp_size_local":    float64(8),
		"tp_size":                 float64(1),
		"transfer_id":             "tx-abc",
	}

	cases := []struct {
		connector       string
		prefillResponse map[string]any
		wantFields      map[string]any
		denyFields      []string
	}{
		{
			connector:       kv.NIXL,
			prefillResponse: nixlPrefillResponse,
			wantFields: map[string]any{
				"do_remote_decode":  false,
				"do_remote_prefill": true,
				"remote_engine_id":  "e95b1c63-2ba6-4f26-96d0-9338d40a2560",
				"remote_request_id": "generate-tokens-550e8400-e29b-41d4-a716-446655440000",
				"remote_host":       "10.130.5.242",
				"remote_port":       float64(5557),
				"tp_size":           float64(2),
			},
		},
		{
			connector:       kv.MoRIIO,
			prefillResponse: moriioPrefillResponse,
			wantFields: map[string]any{
				"do_remote_decode":        false,
				"do_remote_prefill":       true,
				"remote_engine_id":        "engine-prefill",
				"remote_block_ids":        []any{[]any{float64(1)}},
				"remote_host":             "10.130.5.242",
				"remote_handshake_port":   float64(6301),
				"remote_notify_port":      float64(61005),
				"remote_dp_rank":          float64(3),
				"remote_dp_rank_override": true,
				"remote_dp_size":          float64(8),
				"remote_dp_size_local":    float64(8),
				"tp_size":                 float64(1),
				"transfer_id":             "tx-abc",
			},
		},
		{
			connector:       kv.SharedStorage,
			prefillResponse: map[string]any{"ignored": "field"},
			wantFields:      map[string]any{"do_remote_decode": false, "do_remote_prefill": true},
			denyFields:      []string{"remote_engine_id", "remote_host", "remote_block_ids", "remote_port", "ignored"},
		},
		{
			// kv-offloading ignores the prefill response's kv_transfer_params and
			// names the prefill pod captured from the response headers.
			connector:       kv.Offloading,
			prefillResponse: map[string]any{"ignored": "field"},
			wantFields: map[string]any{
				reqcommon.FieldRemotePrefiller: map[string]any{
					reqcommon.FieldKVRequestID: "K",
					reqcommon.FieldRemoteHost:  "10.0.0.7",
					reqcommon.FieldRemotePort:  float64(7779),
				},
			},
			denyFields: []string{"do_remote_decode", "do_remote_prefill", "ignored", reqcommon.FieldRemoteDecoder, reqcommon.FieldRemoteKVSource},
		},
		{
			connector:  kv.None,
			wantFields: map[string]any{"do_remote_decode": false, "do_remote_prefill": false},
			denyFields: []string{"remote_engine_id", "remote_host", "remote_block_ids", "remote_port", reqcommon.FieldRemotePrefiller},
		},
	}

	for _, tc := range cases {
		t.Run(tc.connector, func(t *testing.T) {
			var captured map[string]any
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				body, _ := io.ReadAll(r.Body)
				var parsed map[string]any
				_ = json.Unmarshal(body, &parsed)
				captured, _ = parsed["kv_transfer_params"].(map[string]any)
				_ = json.NewEncoder(w).Encode(map[string]any{
					"choices": []map[string]any{{"message": map[string]any{"role": "assistant", "content": "ok"}}},
				})
			}))
			defer srv.Close()

			gwClient := gateway.New(config.GatewayConfig{Address: srv.URL})
			step, err := NewDecodeStep(gwClient, map[string]any{ParamKVConnector: tc.connector})
			if err != nil {
				t.Fatalf("NewDecodeStep: %v", err)
			}

			recorder := httptest.NewRecorder()
			reqCtx := &pipeline.RequestContext{
				RequestID:        "req",
				OriginalPath:     reqcommon.PathChatCompletions,
				Model:            "m",
				KVTransferParams: tc.prefillResponse,
				KVRequestID:      "K",
				PrefillPeer:      &pipeline.P2PPeer{Host: "10.0.0.7", Port: 7779},
				Body:             map[string]any{"model": "m"},
				ResponseWriter:   recorder,
			}
			if err := step.Execute(context.Background(), reqCtx); err != nil {
				t.Fatalf("Execute: %v", err)
			}

			if captured == nil {
				t.Fatal("kv_transfer_params not sent to gateway")
			}
			for k, want := range tc.wantFields {
				if got := captured[k]; !reflect.DeepEqual(got, want) {
					t.Errorf("field %q = %v, want %v", k, got, want)
				}
			}
			for _, f := range tc.denyFields {
				if _, ok := captured[f]; ok {
					t.Errorf("unexpected field %q; got %v", f, captured)
				}
			}
		})
	}
}

func TestPrefillStep_UnknownConnectorRejected(t *testing.T) {
	gwClient := gateway.New(config.GatewayConfig{})
	if _, err := NewPrefillStep(gwClient, map[string]any{ParamKVConnector: "bogus"}); err == nil {
		t.Fatal("expected error for unknown connector")
	}
}

func TestDecodeStep_UnknownConnectorRejected(t *testing.T) {
	gwClient := gateway.New(config.GatewayConfig{})
	if _, err := NewDecodeStep(gwClient, map[string]any{ParamKVConnector: "bogus"}); err == nil {
		t.Fatal("expected error for unknown connector")
	}
}

func TestDecodeStep_WorkerFormatOverrideRejected(t *testing.T) {
	gwClient := gateway.New(config.GatewayConfig{})
	tests := []struct {
		name   string
		params map[string]any
	}{
		{name: "worker_format", params: map[string]any{config.ParamWorkerFormat: config.WorkerFormatTokens}},
		{name: "deprecated_use_openai_format", params: map[string]any{config.ParamUseOpenAIFormat: false}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := NewDecodeStep(gwClient, tt.params); err == nil {
				t.Fatalf("expected error overriding %s", tt.name)
			}
		})
	}
}

func TestConditionalDecodeStep_WorkerFormatOverrideRejected(t *testing.T) {
	gwClient := gateway.New(config.GatewayConfig{})
	tests := []struct {
		name   string
		params map[string]any
	}{
		{name: "worker_format", params: map[string]any{config.ParamWorkerFormat: config.WorkerFormatPassthrough}},
		{name: "deprecated_use_openai_format", params: map[string]any{config.ParamUseOpenAIFormat: true}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := NewConditionalDecodeStep(gwClient, tt.params); err == nil {
				t.Fatalf("expected error overriding %s", tt.name)
			}
		})
	}
}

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

package kv

import (
	"context"
	"net/http"
	"reflect"
	"strings"
	"testing"

	"github.com/go-logr/logr/funcr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

func TestSGLangKV_Params(t *testing.T) {
	c, err := Build(SGLang, nil)
	if err != nil {
		t.Fatalf("Build(%q): %v", SGLang, err)
	}
	if c.Name() != SGLang {
		t.Fatalf("Name() = %q, want %q", c.Name(), SGLang)
	}

	reqCtx := &pipeline.RequestContext{
		KVTransferParams: map[string]any{
			reqcommon.FieldBootstrapHost: "10.0.0.42",
			reqcommon.FieldBootstrapPort: 8998,
			reqcommon.FieldBootstrapRoom: int64(12345),
		},
	}

	prefill := c.PreparePrefillKVParams(context.Background(), reqCtx)
	if len(prefill) != 2 {
		t.Errorf("prefill params = %v, want only bootstrap port and room", prefill)
	}
	if prefill[reqcommon.FieldBootstrapPort] != defaultSGLangBootstrapPort {
		t.Errorf("prefill: %s = %v, want %d", reqcommon.FieldBootstrapPort, prefill[reqcommon.FieldBootstrapPort], defaultSGLangBootstrapPort)
	}
	room, ok := prefill[reqcommon.FieldBootstrapRoom].(int64)
	if !ok || room < 0 || room >= 1<<53 {
		t.Errorf("prefill: %s = %v (%T), want int64 in [0, 2^53)", reqcommon.FieldBootstrapRoom, prefill[reqcommon.FieldBootstrapRoom], prefill[reqcommon.FieldBootstrapRoom])
	}

	wantDecode := map[string]any{
		reqcommon.FieldBootstrapHost: "10.0.0.42",
		reqcommon.FieldBootstrapPort: 8998,
		reqcommon.FieldBootstrapRoom: int64(12345),
	}
	if got := c.PrepareDecodeKVParams(context.Background(), reqCtx); !reflect.DeepEqual(got, wantDecode) {
		t.Errorf("decode params:\n got=%v\nwant=%v", got, wantDecode)
	}
}

func TestBuild_UnknownReturnsError(t *testing.T) {
	if _, err := Build("does-not-exist", nil); err == nil {
		t.Fatal("expected error for unknown connector")
	}
}

func TestBuild_EmptyReturnsDefault(t *testing.T) {
	c, err := Build("", nil)
	if err != nil {
		t.Fatal(err)
	}
	if c.Name() != DefaultKVConnectorName {
		t.Fatalf("default = %q, want %q", c.Name(), DefaultKVConnectorName)
	}
}

func TestConnectors_KVParams(t *testing.T) {
	nixlPrefill := map[string]any{
		"do_remote_decode":  true,
		"do_remote_prefill": false,
		"remote_engine_id":  nil,
		"remote_block_ids":  nil,
		"remote_host":       nil,
		"remote_port":       nil,
	}
	cases := []struct {
		name           string
		connector      string
		decodeIncoming map[string]any
		wantPrefill    map[string]any
		wantDecode     map[string]any
	}{
		{
			name:      NIXL,
			connector: NIXL,
			decodeIncoming: map[string]any{
				"remote_block_ids": []any{[]any{float64(7)}},
				"remote_host":      "10.0.0.42",
				"remote_port":      float64(7777),
			},
			wantPrefill: nixlPrefill,
			wantDecode: map[string]any{
				"do_remote_decode":  false,
				"do_remote_prefill": true,
				"remote_block_ids":  []any{[]any{float64(7)}},
				"remote_host":       "10.0.0.42",
				"remote_port":       float64(7777),
			},
		},
		{
			name:        NIXL + " without prefill params",
			connector:   NIXL,
			wantPrefill: nixlPrefill,
			wantDecode:  map[string]any{},
		},
		{
			name:           NIXL + " with empty remote_block_ids",
			connector:      NIXL,
			decodeIncoming: map[string]any{"remote_block_ids": []any{}, "remote_host": "10.0.0.42"},
			wantPrefill:    nixlPrefill,
			wantDecode:     map[string]any{},
		},
		{
			name:           SharedStorage,
			connector:      SharedStorage,
			decodeIncoming: map[string]any{"ignored": "field"},
			wantPrefill:    map[string]any{"do_remote_decode": true, "do_remote_prefill": false},
			wantDecode:     map[string]any{"do_remote_decode": false, "do_remote_prefill": true},
		},
		{
			name:           None,
			connector:      None,
			decodeIncoming: map[string]any{"ignored": "field"},
			wantPrefill:    map[string]any{"do_remote_decode": false, "do_remote_prefill": false},
			wantDecode:     map[string]any{"do_remote_decode": false, "do_remote_prefill": false},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			c, err := Build(tc.connector, nil)
			if err != nil {
				t.Fatalf("Build(%q): %v", tc.connector, err)
			}
			if c.Name() != tc.connector {
				t.Fatalf("Name() = %q, want %q", c.Name(), tc.connector)
			}

			reqCtx := &pipeline.RequestContext{KVTransferParams: tc.decodeIncoming}

			if got := c.PreparePrefillKVParams(context.Background(), reqCtx); !reflect.DeepEqual(got, tc.wantPrefill) {
				t.Errorf("prefill params:\n got=%v\nwant=%v", got, tc.wantPrefill)
			}
			if got := c.PrepareDecodeKVParams(context.Background(), reqCtx); !reflect.DeepEqual(got, tc.wantDecode) {
				t.Errorf("decode params:\n got=%v\nwant=%v", got, tc.wantDecode)
			}
		})
	}
}

func TestNIXLHasRemoteBlockIDs(t *testing.T) {
	cases := []struct {
		name   string
		params map[string]any
		want   bool
	}{
		{name: "nil params"},
		{name: "other fields only", params: map[string]any{"remote_host": "h", "remote_port": float64(1)}},
		{name: "null", params: map[string]any{"remote_block_ids": nil}},
		{name: "empty array", params: map[string]any{"remote_block_ids": []any{}}},
		{name: "blocks", params: map[string]any{"remote_block_ids": []any{float64(1)}}, want: true},
		// vLLM groups blocks per KV cache group and reads the outer list's truthiness.
		{name: "empty group", params: map[string]any{"remote_block_ids": []any{[]any{}}}, want: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := NIXLHasRemoteBlockIDs(tc.params); got != tc.want {
				t.Fatalf("NIXLHasRemoteBlockIDs(%v) = %v, want %v", tc.params, got, tc.want)
			}
		})
	}
}

func TestOffloadingKV_Params(t *testing.T) {
	c, err := Build(Offloading, nil)
	if err != nil {
		t.Fatalf("Build(%q): %v", Offloading, err)
	}
	if c.Name() != Offloading {
		t.Fatalf("Name() = %q, want %q", c.Name(), Offloading)
	}

	reqCtx := &pipeline.RequestContext{
		// The prefill response's kv_transfer_params play no part in the protocol.
		KVTransferParams: map[string]any{"ignored": "field"},
	}

	// Prefill: remote_decoder with a fresh kv_request_id, stored on the context.
	prefill := c.PreparePrefillKVParams(context.Background(), reqCtx)
	if reqCtx.KVRequestID == "" {
		t.Fatal("prefill: KVRequestID not stored on the request context")
	}
	wantPrefill := map[string]any{
		reqcommon.FieldRemoteDecoder: map[string]any{reqcommon.FieldKVRequestID: reqCtx.KVRequestID},
	}
	if !reflect.DeepEqual(prefill, wantPrefill) {
		t.Errorf("prefill params:\n got=%v\nwant=%v", prefill, wantPrefill)
	}

	// Decode: remote_prefiller with the same kv_request_id and the prefill pod
	// read from the response headers.
	reqCtx.PrefillPeer = &pipeline.P2PPeer{Host: "10.0.0.42", Port: 7779}
	wantDecode := map[string]any{
		reqcommon.FieldRemotePrefiller: map[string]any{
			reqcommon.FieldKVRequestID: reqCtx.KVRequestID,
			reqcommon.FieldRemoteHost:  "10.0.0.42",
			reqcommon.FieldRemotePort:  7779,
		},
	}
	if got := c.PrepareDecodeKVParams(context.Background(), reqCtx); !reflect.DeepEqual(got, wantDecode) {
		t.Errorf("decode params:\n got=%v\nwant=%v", got, wantDecode)
	}
}

func TestOffloadingKV_DistinctKVRequestIDPerRequest(t *testing.T) {
	c, _ := Build(Offloading, nil)
	first := &pipeline.RequestContext{}
	second := &pipeline.RequestContext{}
	c.PreparePrefillKVParams(context.Background(), first)
	c.PreparePrefillKVParams(context.Background(), second)
	if first.KVRequestID == second.KVRequestID {
		t.Fatalf("kv_request_id %q reused across requests", first.KVRequestID)
	}
}

// prefillResponseHeaders carries the header the EPP request-header-copy-handler
// copies from p2p-source-producer's request headers onto the prefill response.
func prefillResponseHeaders(p2pAddress string) http.Header {
	h := http.Header{}
	if p2pAddress != "" {
		h.Set(routing.KVCachePrefillHeader, p2pAddress)
	}
	return h
}

// The prefill pod's P2P tier host and port are read from the prefill
// response header.
func TestOffloadingKV_ReadPrefillResponse(t *testing.T) {
	cases := map[string]struct {
		p2pAddress string
		wantHost   string
		wantPort   int
	}{
		"ipv4": {p2pAddress: "10.0.0.7:7779", wantHost: "10.0.0.7", wantPort: 7779},
		// routing.ParseHostPort covers the other values; this one shows the
		// connector uses it, as the sidecar does.
		"surrounding whitespace": {p2pAddress: " 10.0.0.7:7779 ", wantHost: "10.0.0.7", wantPort: 7779},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			reqCtx := &pipeline.RequestContext{}
			if err := (offloadingKV{}).ReadPrefillResponse(reqCtx, prefillResponseHeaders(tc.p2pAddress)); err != nil {
				t.Fatal(err)
			}
			want := &pipeline.P2PPeer{Host: tc.wantHost, Port: tc.wantPort}
			if !reflect.DeepEqual(reqCtx.PrefillPeer, want) {
				t.Fatalf("read %+v, want %+v", reqCtx.PrefillPeer, want)
			}
		})
	}
}

// Without the header a decode request could not pull, so the read fails.
func TestOffloadingKV_ReadPrefillResponse_Rejects(t *testing.T) {
	const missing = "has no " + routing.KVCachePrefillHeader + " header"
	const malformed = "is not a host:port with a TCP port"
	cases := map[string]struct {
		headers http.Header
		wantMsg string
	}{
		"no header":       {headers: prefillResponseHeaders(""), wantMsg: missing},
		"whitespace only": {headers: prefillResponseHeaders("  "), wantMsg: missing},
		"malformed":       {headers: prefillResponseHeaders("10.0.0.7"), wantMsg: malformed},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			reqCtx := &pipeline.RequestContext{}
			err := (offloadingKV{}).ReadPrefillResponse(reqCtx, tc.headers)
			if err == nil {
				t.Fatal("expected error")
			}
			if !strings.Contains(err.Error(), tc.wantMsg) {
				t.Fatalf("error %q does not contain %q", err, tc.wantMsg)
			}
			// Only a missing header points at the EPP plugins.
			if mentionsEPP := strings.Contains(err.Error(), "request-header-copy-handler"); mentionsEPP != (tc.wantMsg == missing) {
				t.Fatalf("error %q: mentions EPP plugins = %v", err, mentionsEPP)
			}
			if reqCtx.PrefillPeer != nil {
				t.Fatalf("context set on error: %+v", reqCtx.PrefillPeer)
			}
		})
	}
}

// logCapture returns a context whose logger appends each Info line to the
// returned slice.
func logCapture() (context.Context, *[]string) {
	var lines []string
	logger := funcr.New(func(_, args string) { lines = append(lines, args) }, funcr.Options{})
	return log.IntoContext(context.Background(), logger), &lines
}

// A pipeline without a prefill step leaves kv_transfer_params to the EPP
// p2p-source-producer: the decode params are an empty object, not nil, and
// one Info line names the cause, since TRACE is off in deployments. A prefill
// request prepared without its response read has no peer to name, so it is
// the same case rather than a remote_prefiller block with an empty host.
func TestOffloadingKV_NoPrefillPeer_EmptyDecodeParams(t *testing.T) {
	c, _ := Build(Offloading, nil)
	noPrefill := &pipeline.RequestContext{}
	prefillNotRead := &pipeline.RequestContext{}
	c.PreparePrefillKVParams(context.Background(), prefillNotRead)
	for name, reqCtx := range map[string]*pipeline.RequestContext{"no prefill": noPrefill, "prefill response not read": prefillNotRead} {
		t.Run(name, func(t *testing.T) {
			ctx, lines := logCapture()
			got := c.PrepareDecodeKVParams(ctx, reqCtx)
			if got == nil || len(got) != 0 {
				t.Errorf("decode params = %v, want an empty map", got)
			}
			if len(*lines) != 1 || !strings.Contains((*lines)[0], "no prefill P2P peer") {
				t.Errorf("log lines = %v, want one naming the missing peer", *lines)
			}
		})
	}
}

// A decode request that names its prefill peer is the normal path, so it logs
// nothing at the default level.
func TestOffloadingKV_PrefillPeer_NoInfoLog(t *testing.T) {
	c, _ := Build(Offloading, nil)
	ctx, lines := logCapture()
	c.PrepareDecodeKVParams(ctx, &pipeline.RequestContext{KVRequestID: "K", PrefillPeer: &pipeline.P2PPeer{Host: "10.0.0.7", Port: 7779}})
	if len(*lines) != 0 {
		t.Errorf("log lines = %v, want none", *lines)
	}
}

func TestBuildSGLangPreservesParams(t *testing.T) {
	params := map[string]any{"bootstrap_port": "9200"}
	if _, err := Build(SGLang, params); err != nil {
		t.Fatal(err)
	}
	if got := params["bootstrap_port"]; got != "9200" {
		t.Fatalf("Build mutated bootstrap_port to %#v", got)
	}
}

// TestBuild_KVConnectorParams builds each connector from a
// kv_connector_params map: kv-sglang decodes bootstrap_port strictly and
// advertises it to prefill pods; every other connector takes no parameters.
func TestBuild_KVConnectorParams(t *testing.T) {
	tests := []struct {
		name        string
		connector   string
		params      map[string]any
		env         string
		wantPort    int // checked only for kv-sglang
		errContains string
	}{
		{name: "sglang_nil_params_default", connector: SGLang, params: nil, wantPort: defaultSGLangBootstrapPort},
		{name: "sglang_empty_params_default", connector: SGLang, params: map[string]any{}, wantPort: defaultSGLangBootstrapPort},
		{name: "sglang_port_9100", connector: SGLang, params: map[string]any{"bootstrap_port": 9100}, wantPort: 9100},
		{name: "sglang_integral_float64_port", connector: SGLang, params: map[string]any{"bootstrap_port": float64(9100)}, wantPort: 9100},
		{name: "sglang_min_port", connector: SGLang, params: map[string]any{"bootstrap_port": 1}, wantPort: 1},
		{name: "sglang_max_port", connector: SGLang, params: map[string]any{"bootstrap_port": 65535}, wantPort: 65535},
		{name: "sglang_nil_params_uses_env", connector: SGLang, params: nil, env: "9300", wantPort: 9300},
		{name: "sglang_empty_params_uses_env", connector: SGLang, params: map[string]any{}, env: "9300", wantPort: 9300},
		{name: "sglang_null_port_uses_env", connector: SGLang, params: map[string]any{"bootstrap_port": nil}, env: "9300", wantPort: 9300},
		{name: "sglang_param_beats_env", connector: SGLang, params: map[string]any{"bootstrap_port": 9100}, env: "9300", wantPort: 9100},
		{name: "sglang_invalid_env_default", connector: SGLang, params: nil, env: "abc", wantPort: defaultSGLangBootstrapPort},
		{name: "sglang_port_0_rejected", connector: SGLang, params: map[string]any{"bootstrap_port": 0}, errContains: "kv_connector_params.bootstrap_port must be 1-65535"},
		{name: "sglang_negative_port_rejected", connector: SGLang, params: map[string]any{"bootstrap_port": -1}, errContains: "kv_connector_params.bootstrap_port must be 1-65535"},
		{name: "sglang_port_65536_rejected", connector: SGLang, params: map[string]any{"bootstrap_port": 65536}, errContains: "kv_connector_params.bootstrap_port must be 1-65535"},
		{name: "sglang_nonnumeric_port_rejected", connector: SGLang, params: map[string]any{"bootstrap_port": "abc"}, errContains: "kv_connector_params"},
		{name: "sglang_fractional_port_rejected", connector: SGLang, params: map[string]any{"bootstrap_port": 9100.5}, errContains: "kv_connector_params"},
		{name: "sglang_bool_port_rejected", connector: SGLang, params: map[string]any{"bootstrap_port": true}, errContains: "kv_connector_params"},
		{name: "sglang_unknown_key_rejected", connector: SGLang, params: map[string]any{"bootstrap_prot": 9100}, errContains: `unknown field "bootstrap_prot"`},
		{name: "nixl_nil_params", connector: NIXL, params: nil},
		{name: "nixl_empty_params", connector: NIXL, params: map[string]any{}},
		{name: "nixl_params_rejected", connector: NIXL, params: map[string]any{"bootstrap_port": 9100}, errContains: "kv-nixl takes no parameters, got [bootstrap_port]"},
		{name: "shared_storage_nil_params", connector: SharedStorage, params: nil},
		{name: "shared_storage_empty_params", connector: SharedStorage, params: map[string]any{}},
		{name: "shared_storage_params_rejected", connector: SharedStorage, params: map[string]any{"x": 1}, errContains: SharedStorage + " takes no parameters, got [x]"},
		{name: "default_connector_params_rejected", connector: "", params: map[string]any{"x": 1}, errContains: DefaultKVConnectorName + " takes no parameters"},
		{name: "offloading_nil_params", connector: Offloading, params: nil},
		{name: "offloading_params_keys_sorted", connector: Offloading, params: map[string]any{"b": 1, "a": 2}, errContains: Offloading + " takes no parameters, got [a b]"},
		{name: "none_nil_params", connector: None, params: nil},
		{name: "none_params_rejected", connector: None, params: map[string]any{"bootstrap_port": 9100}, errContains: None + " takes no parameters, got [bootstrap_port]"},
		{name: "unknown_connector_rejected", connector: "does-not-exist", params: nil, errContains: `unknown kv_connector: "does-not-exist"`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv(envSGLangBootstrapPort, tt.env)
			c, err := Build(tt.connector, tt.params)
			if tt.errContains != "" {
				if err == nil || !strings.Contains(err.Error(), tt.errContains) {
					t.Fatalf("Build(%q, %v) error = %v, want it to contain %q", tt.connector, tt.params, err, tt.errContains)
				}
				return
			}
			if err != nil {
				t.Fatalf("Build(%q, %v): %v", tt.connector, tt.params, err)
			}
			if tt.connector != SGLang {
				return
			}
			got := c.PreparePrefillKVParams(context.Background(), &pipeline.RequestContext{})[reqcommon.FieldBootstrapPort]
			if got != tt.wantPort {
				t.Errorf("%s = %v, want %d", reqcommon.FieldBootstrapPort, got, tt.wantPort)
			}
		})
	}
}

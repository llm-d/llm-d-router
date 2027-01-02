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
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
	"github.com/llm-d/llm-d-router/test/sidecar/mock"
)

const retainAction = `{"action_id":"r","action_type":"cpu.retain","action_version":"1.0","payload":{"lease_id":"s"}}`

// hintedRequest returns a request with source, one retain action and, when drop
// is set, the action that drops pulled CPU copies.
func hintedRequest(t *testing.T, prompt string, source map[string]any, drop bool) string {
	t.Helper()
	body := map[string]any{}
	require.NoError(t, json.Unmarshal([]byte(`{"model":"m","max_tokens":5,`+prompt+`}`), &body))
	body[reqcommon.FieldKVTransferParams] = map[string]any{reqcommon.FieldRemoteKVSource: source}
	body[reqcommon.FieldKVHints] = json.RawMessage(`{"protocol_version":"0.1","message_id":"m","actions":[` + retainAction + `]}`)
	if drop {
		require.True(t, reqcommon.AddDropPulledCopyHint(body))
	}
	raw, err := json.Marshal(body)
	require.NoError(t, err)
	return string(raw)
}

func kvHintActionTypes(request map[string]any) []string {
	hints, _ := request[reqcommon.FieldKVHints].(map[string]any)
	actions, _ := hints["actions"].([]any)
	types := make([]string, 0, len(actions))
	for _, action := range actions {
		fields, _ := action.(map[string]any)
		actionType, _ := fields["action_type"].(string)
		types = append(types, actionType)
	}
	return types
}

// startHandler serves the sidecar's inference handler in front of decoder.
func startHandler(t *testing.T, apiType reqcommon.APIType, cfg Config, decoder http.Handler) string {
	t.Helper()
	backend := httptest.NewServer(decoder)
	t.Cleanup(backend.Close)
	decoderURL, err := url.Parse(backend.URL)
	require.NoError(t, err)
	cfg.Port, cfg.DecoderURL = "0", decoderURL
	srv := NewProxy(cfg)
	srv.allowlistValidator = &AllowlistValidator{enabled: false}
	srv.decoderProxy = srv.createDecoderProxyHandler(decoderURL, false)
	proxy := httptest.NewServer(srv.disaggregatedPrefillHandler(apiType))
	t.Cleanup(proxy.Close)
	return proxy.URL
}

func post(t *testing.T, target, body string, headers map[string]string) {
	t.Helper()
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, target, strings.NewReader(body))
	require.NoError(t, err)
	req.Header.Set("Content-Type", "application/json")
	for name, value := range headers {
		req.Header.Set(name, value)
	}
	resp, err := http.DefaultClient.Do(req)
	require.NoError(t, err)
	defer resp.Body.Close()
	answer, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	require.Equal(t, http.StatusOK, resp.StatusCode, string(answer))
}

// The EPP writes the kv_hints action that drops pulled CPU copies next to
// remote_kv_source. It covers every copy a request fetches from another tier,
// so only the request that pulls from the source may carry it.
func TestDropPulledCopyActionFollowsThePull(t *testing.T) {
	const (
		chat       = `"messages":[{"role":"user","content":"Hello"}]`
		twoPrompts = `"prompt":["a","b"]`
	)
	source := map[string]any{
		reqcommon.FieldKVRequestID: "k2",
		reqcommon.FieldRemoteHost:  "10.9.9.9",
		reqcommon.FieldRemotePort:  7778,
	}
	malformed := map[string]any{reqcommon.FieldRemoteHost: "10.9.9.9"}
	retain := []string{"cpu.retain"}
	retainAndDrop := []string{"cpu.retain", "cpu.invalidate"}

	tests := []struct {
		name    string
		cfg     Config
		prompt  string
		source  map[string]any
		prefill bool
		// optionOff leaves the action out, as the EPP does by default.
		optionOff bool
		// wantPrefill is nil when no prefill request is sent.
		wantPrefill []string
		wantDecode  []string
	}{
		{
			name:        "nixl_prefill",
			cfg:         Config{KVConnector: constants.KVConnectorNIXLV2, EnableP2PPull: true},
			source:      source,
			prefill:     true,
			wantPrefill: retainAndDrop,
			wantDecode:  retain,
		},
		{
			name:        "nixl_prefill_option_off",
			cfg:         Config{KVConnector: constants.KVConnectorNIXLV2, EnableP2PPull: true},
			source:      source,
			prefill:     true,
			optionOff:   true,
			wantPrefill: retain,
			wantDecode:  retain,
		},
		{
			name:       "decode_only_option_off",
			cfg:        Config{KVConnector: constants.KVConnectorOffloading},
			source:     source,
			optionOff:  true,
			wantDecode: retain,
		},
		{
			name: "moriio_prefill_dispatched_with_decode",
			cfg: Config{KVConnector: constants.KVConnectorNIXLV2, EnableP2PPull: true, MoRIIOWriteMode: true, MoRIIOParallelDispatch: true,
				MoRIIODecodePodIP: "127.0.0.1", MoRIIODecodeNotifyPort: 61005, MoRIIODecodeHandshakePort: 6301,
				MoRIIOPrefillNotifyPort: 61006, MoRIIOPrefillHandshakePort: 6302, MoRIIOTPSize: 1, MoRIIODPSize: 1},
			source:      source,
			prefill:     true,
			wantPrefill: retainAndDrop,
			wantDecode:  retain,
		},
		{
			// The decoder reads the prompt from the CPU tier of the prefiller.
			name:        "offloading_prefill",
			cfg:         Config{KVConnector: constants.KVConnectorOffloading},
			source:      source,
			prefill:     true,
			wantPrefill: retain,
			wantDecode:  retain,
		},
		{
			name:        "malformed_source",
			cfg:         Config{KVConnector: constants.KVConnectorNIXLV2, EnableP2PPull: true},
			source:      malformed,
			prefill:     true,
			wantPrefill: retain,
			wantDecode:  retain,
		},
		{
			name:        "nixl_without_p2p_pull",
			cfg:         Config{KVConnector: constants.KVConnectorNIXLV2},
			source:      source,
			prefill:     true,
			wantPrefill: retain,
			wantDecode:  retain,
		},
		{
			name:        "shared_storage",
			cfg:         Config{KVConnector: constants.KVConnectorSharedStorage},
			source:      source,
			prefill:     true,
			wantPrefill: retain,
			wantDecode:  retain,
		},
		{
			name:        "sglang",
			cfg:         Config{KVConnector: constants.KVConnectorSGLang},
			source:      source,
			prefill:     true,
			wantPrefill: retain,
			wantDecode:  retain,
		},
		{
			name:       "several_prompts_skip_prefill",
			cfg:        Config{KVConnector: constants.KVConnectorNIXLV2},
			prompt:     twoPrompts,
			source:     source,
			prefill:    true,
			wantDecode: retain,
		},
		{
			name:       "decode_only",
			cfg:        Config{KVConnector: constants.KVConnectorOffloading},
			source:     source,
			wantDecode: retainAndDrop,
		},
		{
			name:       "decode_only_malformed_source",
			cfg:        Config{KVConnector: constants.KVConnectorOffloading},
			source:     malformed,
			wantDecode: retain,
		},
		{
			name:       "decode_only_without_p2p_pull",
			cfg:        Config{KVConnector: constants.KVConnectorNIXLV2},
			source:     source,
			wantDecode: retain,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			decoder := &mock.ChatCompletionHandler{Connector: tc.cfg.KVConnector, Role: mock.RoleDecode, MoRIIOWriteMode: tc.cfg.MoRIIOWriteMode}
			prefiller := &mock.ChatCompletionHandler{Connector: tc.cfg.KVConnector, Role: mock.RolePrefill, MoRIIOWriteMode: tc.cfg.MoRIIOWriteMode}
			prefillBackend := httptest.NewServer(prefiller)
			t.Cleanup(prefillBackend.Close)

			apiType, path, prompt := reqcommon.APITypeChatCompletions, reqcommon.PathChatCompletions, chat
			if tc.prompt != "" {
				apiType, path, prompt = reqcommon.APITypeCompletions, reqcommon.PathCompletions, tc.prompt
			}
			headers := map[string]string{routing.KVCacheSourceHeader: "10.9.9.9:7778"}
			if tc.prefill {
				prefillHostPort := strings.TrimPrefix(prefillBackend.URL, "http://")
				headers[routing.PrefillEndpointHeader] = prefillHostPort
				headers[routing.KVCachePrefillHeader] = prefillP2PHostPort(prefillHostPort)
			}
			post(t, startHandler(t, apiType, tc.cfg, decoder)+path, hintedRequest(t, prompt, tc.source, !tc.optionOff), headers)

			if tc.wantPrefill != nil {
				// SGLang does not wait for the prefill request.
				require.Eventually(t, func() bool { return len(prefiller.GetCompletionRequests()) > 0 }, 5*time.Second, 5*time.Millisecond)
			}
			for _, request := range prefiller.GetCompletionRequests() {
				assert.Equal(t, tc.wantPrefill, kvHintActionTypes(request), "prefill")
			}
			require.NotEmpty(t, decoder.GetCompletionRequests())
			for _, request := range decoder.GetCompletionRequests() {
				assert.Equal(t, tc.wantDecode, kvHintActionTypes(request), "decode")
			}
		})
	}
}

// Only the first chunk of a chunked decode pulls.
func TestDropPulledCopyActionOnFirstDecodeChunk(t *testing.T) {
	requests := make(chan map[string]any, 2)
	responses := make(chan string, 2)
	responses <- chatResponse("a b", "length", 5, 2)
	responses <- chatResponse("c", "stop", 7, 1)
	target := startHandler(t, reqcommon.APITypeChatCompletions,
		Config{KVConnector: constants.KVConnectorNIXLV2, EnableP2PPull: true, DecodeChunkSize: 2},
		http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var request map[string]any
			if err := json.NewDecoder(r.Body).Decode(&request); err != nil || len(responses) == 0 {
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			requests <- request
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, <-responses)
		}))
	source := map[string]any{reqcommon.FieldKVRequestID: "k2", reqcommon.FieldRemoteHost: "10.9.9.9", reqcommon.FieldRemotePort: 7778}
	post(t, target+reqcommon.PathChatCompletions, hintedRequest(t, `"messages":[{"role":"user","content":"Hello"}]`, source, true),
		map[string]string{routing.KVCacheSourceHeader: "10.9.9.9:7778"})

	require.Len(t, requests, 2)
	assert.Equal(t, []string{"cpu.retain", "cpu.invalidate"}, kvHintActionTypes(<-requests))
	assert.Equal(t, []string{"cpu.retain"}, kvHintActionTypes(<-requests))
}

// A body without the action keeps its bytes when the sidecar ignores the source.
func TestIgnoredSourceForwardsOtherBodiesUnchanged(t *testing.T) {
	for name, body := range map[string]string{
		"no_action":   `{"model": "m",  "messages": [], "kv_hints": {"protocol_version": "0.1", "message_id": "m", "actions": [` + retainAction + `]}}`,
		"not_go_json": `{"model": "m", "temperature": NaN, "kv_hints": null}`,
	} {
		t.Run(name, func(t *testing.T) {
			got := make(chan string, 1)
			target := startHandler(t, reqcommon.APITypeChatCompletions, Config{KVConnector: constants.KVConnectorSharedStorage},
				http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
					raw, _ := io.ReadAll(r.Body)
					got <- string(raw)
				}))
			post(t, target+reqcommon.PathChatCompletions, body, map[string]string{routing.KVCacheSourceHeader: "10.9.9.9:7778"})
			assert.Equal(t, body, <-got)
		})
	}
}

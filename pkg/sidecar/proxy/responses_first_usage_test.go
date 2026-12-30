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
	"bufio"
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

func TestNIXLHTTPPrefillUsageHeaders(t *testing.T) {
	const (
		inputHeader   = "X-Llm-D-Usage-Input-Tokens"
		cachedHeader  = "X-Llm-D-Usage-Cached-Tokens"
		writtenHeader = "X-Llm-D-Usage-Cache-Write-Tokens"
		startEvent    = "event: response.created\n"
		startData     = `data: {"type":"response.created","response":{"id":"resp_1","usage":null},"sequence_number":0}` + "\n\n"
		finishData    = `data: {"type":"response.completed","response":{"usage":{"input_tokens":128,"input_tokens_details":{"cached_tokens":99,"cache_write_tokens":88},"output_tokens":2,"total_tokens":130}}}` + "\n\n"
	)
	tests := []struct {
		name        string
		chat        bool
		parallel    bool
		prefillBody string
		wantHeaders http.Header
		chatFirst   string
		finish      string
	}{
		{
			name:        "nixl_serial_all_counts",
			prefillBody: `{"kv_transfer_params":{"remote_block_ids":[1]},"usage":{"input_tokens":128,"input_tokens_details":{"cached_tokens":0,"cache_write_tokens":32}}}`,
			wantHeaders: http.Header{inputHeader: {"128"}, cachedHeader: {"0"}, writtenHeader: {"32"}},
			finish:      `{"type":"response.completed","response":{"usage":{"input_tokens":128,"input_tokens_details":{"cached_tokens":0,"cache_write_tokens":32},"output_tokens":2,"total_tokens":130}}}`,
		},
		{
			name:        "nixl_serial_missing_transfer_params",
			prefillBody: `{"usage":{"input_tokens":128,"input_tokens_details":{"cached_tokens":0,"cache_write_tokens":32}}}`,
			finish:      strings.TrimSpace(strings.TrimPrefix(finishData, "data: ")),
		},
		{
			name:        "nixl_serial_empty_transfer_params",
			prefillBody: `{"kv_transfer_params":{},"usage":{"input_tokens":128,"input_tokens_details":{"cached_tokens":0,"cache_write_tokens":32}}}`,
			finish:      strings.TrimSpace(strings.TrimPrefix(finishData, "data: ")),
		},
		{
			name:        "nixl_parallel_partial_counts",
			parallel:    true,
			prefillBody: `{"kv_transfer_params":{"remote_request_id":"test"},"usage":{"input_tokens":128,"input_tokens_details":{"cache_write_tokens":0}}}`,
			wantHeaders: http.Header{inputHeader: {"128"}, writtenHeader: {"0"}},
			finish:      `{"type":"response.completed","response":{"usage":{"input_tokens":128,"input_tokens_details":{"cached_tokens":99,"cache_write_tokens":0},"output_tokens":2,"total_tokens":130}}}`,
		},
		{
			name:        "nixl_parallel_missing_counts",
			parallel:    true,
			prefillBody: `{"kv_transfer_params":{"remote_request_id":"test"},"usage":{"input_tokens":null,"input_tokens_details":null}}`,
			finish:      strings.TrimSpace(strings.TrimPrefix(finishData, "data: ")),
		},
		{
			name:        "nixl_parallel_input_only_without_transfer_echo",
			parallel:    true,
			prefillBody: `{"usage":{"input_tokens":0}}`,
			wantHeaders: http.Header{inputHeader: {"0"}},
			finish:      strings.TrimSpace(strings.TrimPrefix(finishData, "data: ")),
		},
		{
			name:        "nixl_parallel_usage_without_transfer_echo",
			parallel:    true,
			prefillBody: `{"usage":{"input_tokens":128,"input_tokens_details":{"cached_tokens":0,"cache_write_tokens":32}}}`,
			wantHeaders: http.Header{inputHeader: {"128"}, cachedHeader: {"0"}, writtenHeader: {"32"}},
			finish:      `{"type":"response.completed","response":{"usage":{"input_tokens":128,"input_tokens_details":{"cached_tokens":0,"cache_write_tokens":32},"output_tokens":2,"total_tokens":130}}}`,
		},
		{
			name:        "chat_serial_continuous_usage",
			chat:        true,
			prefillBody: `{"kv_transfer_params":{"remote_block_ids":[1]},"usage":{"prompt_tokens":128,"prompt_tokens_details":{"cached_tokens":0,"created_cache_tokens":32}}}`,
			wantHeaders: http.Header{inputHeader: {"128"}, cachedHeader: {"0"}, writtenHeader: {"32"}},
			chatFirst:   `{"choices":[{"delta":{"role":"assistant"}}],"usage":{"prompt_tokens":128,"prompt_tokens_details":{"cached_tokens":0,"created_cache_tokens":32}}}`,
			finish:      `{"choices":[],"usage":{"prompt_tokens":128,"prompt_tokens_details":{"cached_tokens":0,"created_cache_tokens":32},"completion_tokens":2,"total_tokens":130}}`,
		},
		{
			name:        "chat_parallel_partial_counts",
			chat:        true,
			parallel:    true,
			prefillBody: `{"kv_transfer_params":{"remote_request_id":"test"},"usage":{"prompt_tokens":128,"prompt_tokens_details":{"created_cache_tokens":0}}}`,
			wantHeaders: http.Header{inputHeader: {"128"}, writtenHeader: {"0"}},
			chatFirst:   `{"choices":[{"delta":{"role":"assistant"}}],"usage":{"prompt_tokens":128,"prompt_tokens_details":{"cached_tokens":99,"created_cache_tokens":0}}}`,
			finish:      `{"choices":[],"usage":{"prompt_tokens":128,"prompt_tokens_details":{"cached_tokens":99,"created_cache_tokens":0},"completion_tokens":2,"total_tokens":130}}`,
		},
	}
	prefillHeaders := []string{inputHeader, cachedHeader, writtenHeader}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			path, request := reqcommon.PathResponses, `{"model":"m","input":"hello","stream":true}`
			firstEvent, firstData, finalData := startEvent, startData, finishData
			if tt.chat {
				path = reqcommon.PathChatCompletions
				request = `{"model":"m","messages":[{"role":"user","content":"hello"}],"stream":true,"stream_options":{"continuous_usage_stats":true}}`
				firstEvent = ""
				firstData = `data: {"choices":[{"delta":{"role":"assistant"}}],"usage":{"prompt_tokens":128,"prompt_tokens_details":{"cached_tokens":99,"created_cache_tokens":88}}}` + "\n\n"
				finalData = `data: {"choices":[],"usage":{"prompt_tokens":128,"prompt_tokens_details":{"cached_tokens":99,"created_cache_tokens":88},"completion_tokens":2,"total_tokens":130}}` + "\n\n"
			}

			decodeStarted := make(chan struct{})
			releaseFinish := make(chan struct{})
			decode := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				for _, name := range prefillHeaders {
					w.Header().Set(name, "999")
				}
				_, _ = io.WriteString(w, firstEvent+firstData[:45])
				_ = http.NewResponseController(w).Flush()
				_, _ = io.WriteString(w, firstData[45:])
				_ = http.NewResponseController(w).Flush()
				close(decodeStarted)
				select {
				case <-releaseFinish:
					_, _ = io.WriteString(w, finalData)
				case <-r.Context().Done():
				}
			}))
			defer decode.Close()

			prefill := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if tt.parallel {
					select {
					case <-decodeStarted:
					case <-r.Context().Done():
						return
					}
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, tt.prefillBody)
			}))
			defer prefill.Close()

			decodeURL, err := url.Parse(decode.URL)
			require.NoError(t, err)
			s := NewProxy(Config{
				DecoderURL: decodeURL, KVConnector: constants.KVConnectorNIXLV2,
				MoRIIOWriteMode: tt.parallel, MoRIIOParallelDispatch: tt.parallel,
				MoRIIODecodePodIP: decodeURL.Hostname(), MoRIIODecodeNotifyPort: 61005,
				MoRIIODecodeHandshakePort: 6301, MoRIIOPrefillNotifyPort: 61006,
				MoRIIOPrefillHandshakePort: 6302, MoRIIOTPSize: 1, MoRIIODPSize: 1,
			})
			s.allowlistValidator = &AllowlistValidator{}
			router := httptest.NewServer(s.createRoutes())
			defer router.Close()

			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			r, err := http.NewRequestWithContext(ctx, http.MethodPost, router.URL+path, strings.NewReader(request))
			require.NoError(t, err)
			r.Header.Set(routing.PrefillEndpointHeader, strings.TrimPrefix(prefill.URL, "http://"))
			resp, err := router.Client().Do(r)
			require.NoError(t, err)
			defer resp.Body.Close()
			require.Equal(t, http.StatusOK, resp.StatusCode)
			for _, name := range prefillHeaders {
				require.Equal(t, tt.wantHeaders.Values(name), resp.Header.Values(name), name)
			}

			events := bufio.NewReader(resp.Body)
			if firstEvent != "" {
				event, err := events.ReadString('\n')
				require.NoError(t, err)
				require.Equal(t, firstEvent, event)
			}
			data, err := events.ReadString('\n')
			require.NoError(t, err)
			if tt.chat {
				require.JSONEq(t, tt.chatFirst, strings.TrimPrefix(data, "data: "))
			} else {
				require.Equal(t, strings.TrimSuffix(startData, "\n"), data)
			}

			close(releaseFinish)
			tail, err := io.ReadAll(events)
			require.NoError(t, err)
			require.JSONEq(t, tt.finish, strings.TrimPrefix(strings.TrimSpace(string(tail)), "data: "))
		})
	}
}

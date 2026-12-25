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
	"context"
	"net/http"
	"net/http/httptest"
	"net/http/httptrace"
	"net/textproto"
	"net/url"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

// TestStampFailedStage covers the response header that names the stage whose
// failure produced the response, or whether prefill completed when none did.
func TestStampFailedStage(t *testing.T) {
	tests := []struct {
		name        string
		stages      func(ctx context.Context)
		preset      string
		writeStatus bool
		want        string
	}{
		{
			name: "a response written after prefill failed carries the stage",
			stages: func(ctx context.Context) {
				observeStageDuration(ctx, routing.StagePrefill, time.Millisecond)
				observeStageError(ctx, routing.StagePrefill)
			},
			writeStatus: true,
			want:        routing.StagePrefill,
		},
		{
			name:   "a response written without a status carries the stage too",
			stages: func(ctx context.Context) { observeStageError(ctx, routing.StagePrefill) },
			want:   routing.StagePrefill,
		},
		{
			name:        "a decoder response with no failed stage carries none",
			stages:      markDecoderCalled,
			writeStatus: true,
			want:        routing.StageNone,
		},
		{
			name: "a response written before the decoder was called is unattributed",
			stages: func(ctx context.Context) {
				observeStageDuration(ctx, routing.StagePrefill, time.Millisecond)
			},
			writeStatus: true,
			want:        routing.StageUnattributed,
		},
		{
			name: "a decoder response after prefill completed carries none-prefilled",
			stages: func(ctx context.Context) {
				observeStageDuration(ctx, routing.StagePrefill, time.Millisecond)
				markDecoderCalled(ctx)
			},
			writeStatus: true,
			want:        routing.StageNonePrefilled,
		},
		{
			name: "a failed stage wins over a completed prefill",
			stages: func(ctx context.Context) {
				observeStageDuration(ctx, routing.StagePrefill, time.Millisecond)
				observeStageError(ctx, routing.StageDecode)
			},
			writeStatus: true,
			want:        routing.StageDecode,
		},
		{
			name:        "a value set before the sidecar wrote the response is dropped",
			stages:      markDecoderCalled,
			preset:      routing.StageDecode,
			writeStatus: true,
			want:        routing.StageNone,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, summary := withRequestSummary(context.Background())
			recorder := httptest.NewRecorder()
			if tt.preset != "" {
				recorder.Header().Set(routing.FailedStageHeader, tt.preset)
			}
			w := stampFailedStage(recorder, summary)
			tt.stages(ctx)
			if tt.writeStatus {
				w.WriteHeader(http.StatusServiceUnavailable)
			} else {
				_, err := w.Write([]byte("body"))
				require.NoError(t, err)
			}
			assert.Equal(t, tt.want, recorder.Header().Get(routing.FailedStageHeader))
		})
	}
}

// TestStampFailedStageInformationalStatus covers which 1xx statuses take the
// stamp: a non-final 1xx drops a preset value and leaves the stamp for the
// final status, and 101 is a final status.
func TestStampFailedStageInformationalStatus(t *testing.T) {
	tests := []struct {
		name   string
		status int
		want   string
	}{
		{name: "early_hints", status: http.StatusEarlyHints, want: ""},
		{name: "switching_protocols", status: http.StatusSwitchingProtocols, want: routing.StageNone},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, summary := withRequestSummary(context.Background())
			markDecoderCalled(ctx)
			recorder := httptest.NewRecorder()
			recorder.Header().Set(routing.FailedStageHeader, routing.StageDecode)
			w := stampFailedStage(recorder, summary)
			w.WriteHeader(tt.status)
			assert.Equal(t, tt.want, recorder.Header().Get(routing.FailedStageHeader))
		})
	}
}

// TestStampFailedStageThroughHandler drives the shared-storage connector
// through disaggregatedPrefillHandler, so the stamp reflects a real connector's
// ordering: a stage is marked before the error response is written.
func TestStampFailedStageThroughHandler(t *testing.T) {
	decodeURL, err := url.Parse("http://decoder:8000")
	require.NoError(t, err)

	t.Run("prefill failure", func(t *testing.T) {
		prefill := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(http.StatusServiceUnavailable)
		}))
		defer prefill.Close()

		srv := NewProxy(Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
		srv.logger = log.Log
		srv.allowlistValidator = &AllowlistValidator{}

		req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions,
			strings.NewReader(`{"model":"m","messages":[]}`))
		req.Header.Set(routing.PrefillEndpointHeader, strings.TrimPrefix(prefill.URL, "http://"))
		recorder := httptest.NewRecorder()
		srv.disaggregatedPrefillHandler(reqcommon.APITypeChatCompletions)(recorder, req)

		require.Equal(t, http.StatusServiceUnavailable, recorder.Code)
		assert.Equal(t, routing.StagePrefill, recorder.Header().Get(routing.FailedStageHeader))
	})

	t.Run("prefill success", func(t *testing.T) {
		prefill := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{}`))
		}))
		defer prefill.Close()

		srv := NewProxy(Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
		srv.logger = log.Log
		srv.allowlistValidator = &AllowlistValidator{}
		srv.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			markDecoderCalled(r.Context())
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"choices":[{"finish_reason":"stop"}]}`))
		})

		req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions,
			strings.NewReader(`{"model":"m","messages":[]}`))
		req.Header.Set(routing.PrefillEndpointHeader, strings.TrimPrefix(prefill.URL, "http://"))
		recorder := httptest.NewRecorder()
		srv.disaggregatedPrefillHandler(reqcommon.APITypeChatCompletions)(recorder, req)

		require.Equal(t, http.StatusOK, recorder.Code)
		assert.Equal(t, routing.StageNonePrefilled, recorder.Header().Get(routing.FailedStageHeader))
	})

	t.Run("decode-first success drops a model-server value", func(t *testing.T) {
		prefill := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(http.StatusServiceUnavailable)
		}))
		defer prefill.Close()

		srv := NewProxy(Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
		srv.logger = log.Log
		srv.allowlistValidator = &AllowlistValidator{}
		srv.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			markDecoderCalled(r.Context())
			// A value the decoder set must not survive the sidecar's stamp.
			w.Header().Set(routing.FailedStageHeader, routing.StagePrefill)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"choices":[{"finish_reason":"stop"}]}`))
		})

		req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions,
			strings.NewReader(`{"model":"m","messages":[],"cache_hit_threshold":0.5}`))
		req.Header.Set(routing.PrefillEndpointHeader, strings.TrimPrefix(prefill.URL, "http://"))
		recorder := httptest.NewRecorder()
		srv.disaggregatedPrefillHandler(reqcommon.APITypeChatCompletions)(recorder, req)

		require.Equal(t, http.StatusOK, recorder.Code)
		assert.Equal(t, routing.StageNone, recorder.Header().Get(routing.FailedStageHeader))
	})
}

// TestStampFailedStageRank covers which stages stay attributed when
// --moriio-dp-size above 1 makes the sidecar pick the data-parallel ranks.
func TestStampFailedStageRank(t *testing.T) {
	const ok, down = http.StatusOK, http.StatusServiceUnavailable
	tests := []struct {
		name                    string
		dpSize                  int
		readMode, parallel      bool
		prefillRank, decodeRank string // the EPP's rank headers; "" sends none
		prefill, decode         int    // response statuses; 0 refuses the connection
		want                    string
	}{
		{"single_dp_keeps_the_picked_ranks", 1, false, false, "1", "1", down, ok, routing.StagePrefill},
		{"write_prefill_failure", 2, false, false, "1", "1", down, ok, routing.StageUnattributed},
		{"write_decode_failure", 2, false, false, "1", "1", ok, down, routing.StageUnattributed},
		{"write_success", 2, false, false, "1", "1", ok, ok, routing.StageUnattributed},
		{"write_parallel_prefill_failure", 2, false, true, "1", "1", down, ok, routing.StageUnattributed},
		{"write_parallel_decode_failure", 2, false, true, "1", "1", ok, down, routing.StageUnattributed},
		{"read_prefill_failure", 2, true, false, "1", "1", down, ok, routing.StageUnattributed},
		{"read_keeps_the_picked_decode_rank", 2, true, false, "1", "1", ok, down, routing.StageNone},
		{"read_prefill_failure_decode_rank_only", 2, true, false, routing.NoDataParallelRank, "1", down, ok, routing.StagePrefill},
		{"read_success_decode_rank_only", 2, true, false, routing.NoDataParallelRank, "1", ok, ok, routing.StageNonePrefilled},
		{"write_prefill_failure_decode_rank_only", 2, false, false, routing.NoDataParallelRank, "1", down, ok, routing.StageUnattributed},
		{"write_decode_failure_prefill_rank_only", 2, false, false, "1", "", ok, down, routing.StageNone},
		{"no_rank_endpoint_client_sets_a_rank", 2, false, false, "", "1", down, ok, routing.StagePrefill},
		{"unreachable_decoder", 1, false, false, "", "", ok, 0, routing.StageNonePrefilled},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			backend := func(status int) *httptest.Server {
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					w.WriteHeader(status)
					_, _ = w.Write([]byte(`{}`))
				}))
				if status == 0 {
					srv.Close()
				}
				t.Cleanup(srv.Close)
				return srv
			}
			decodeURL, err := url.Parse(backend(tt.decode).URL)
			require.NoError(t, err)
			srv := NewProxy(Config{
				DecoderURL: decodeURL, KVConnector: constants.KVConnectorNIXLV2,
				MoRIIOWriteMode: !tt.readMode, MoRIIOParallelDispatch: tt.parallel, MoRIIODPSize: tt.dpSize,
			})
			srv.logger = log.Log
			srv.allowlistValidator = &AllowlistValidator{}
			srv.decoderProxy = srv.createDecoderProxyHandler(decodeURL, false)

			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions,
				strings.NewReader(chatCompletionsRequestBody))
			req.Header.Set(routing.PrefillEndpointHeader, strings.TrimPrefix(backend(tt.prefill).URL, "http://"))
			if tt.prefillRank != "" {
				req.Header.Set(routing.PrefillDataParallelRankHeader, tt.prefillRank)
			}
			if tt.decodeRank != "" {
				req.Header.Set(routing.DataParallelRankHeader, tt.decodeRank)
			}
			recorder := httptest.NewRecorder()
			srv.disaggregatedPrefillHandler(reqcommon.APITypeChatCompletions)(recorder, req)
			assert.Equal(t, tt.want, recorder.Header().Get(routing.FailedStageHeader), "status %d", recorder.Code)
		})
	}
}

// TestStampFailedStageAfterInformationalStatus covers a decoder that sends a
// 1xx informational response before its final status. The final status follows
// the 1xx (RFC 9110, section 15.2), so the sidecar's value goes on the final
// response. The client sees the decoder's value on neither the 1xx nor the
// final response.
func TestStampFailedStageAfterInformationalStatus(t *testing.T) {
	prefill := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{}`))
	}))
	defer prefill.Close()
	decoder := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Link", "</style.css>; rel=preload")
		w.Header().Set(routing.FailedStageHeader, routing.StagePrefill)
		w.WriteHeader(http.StatusEarlyHints)
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer decoder.Close()

	decodeURL, err := url.Parse(decoder.URL)
	require.NoError(t, err)
	srv := NewProxy(Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
	srv.logger = log.Log
	srv.allowlistValidator = &AllowlistValidator{}
	srv.decoderProxy = srv.createDecoderProxyHandler(decodeURL, false)
	front := httptest.NewServer(srv.disaggregatedPrefillHandler(reqcommon.APITypeChatCompletions))
	defer front.Close()

	var informational []int
	var hints, informationalStages []string
	ctx := httptrace.WithClientTrace(t.Context(), &httptrace.ClientTrace{
		Got1xxResponse: func(code int, header textproto.MIMEHeader) error {
			informational = append(informational, code)
			hints = append(hints, header.Values("Link")...)
			informationalStages = append(informationalStages, header.Values(routing.FailedStageHeader)...)
			return nil
		},
	})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, front.URL+reqcommon.PathChatCompletions,
		strings.NewReader(`{"model":"m","messages":[]}`))
	require.NoError(t, err)
	req.Header.Set(routing.PrefillEndpointHeader, strings.TrimPrefix(prefill.URL, "http://"))
	resp, err := front.Client().Do(req)
	require.NoError(t, err)
	defer resp.Body.Close()

	require.Equal(t, http.StatusServiceUnavailable, resp.StatusCode)
	assert.Equal(t, []int{http.StatusEarlyHints}, informational)
	assert.Equal(t, []string{"</style.css>; rel=preload"}, hints)
	assert.Empty(t, informationalStages)
	assert.Equal(t, []string{routing.StageNonePrefilled}, resp.Header.Values(routing.FailedStageHeader))
}

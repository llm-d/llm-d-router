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
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"
	"testing/iotest"

	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
)

// Fail the first prefill and the first decode on one logical request. Every
// successful prefill names the same host, but issues different block handles.
// Comparing the decode payloads catches reuse of a previous grant even when
// both attempts target the same worker and the client receives a valid reply.
func TestRouterJourneySharedRetryBudget(t *testing.T) {
	for _, budget := range []int{1, 2} {
		t.Run(fmt.Sprintf("budget_%d", budget), func(t *testing.T) {
			client, worker := newHTTPRerunGateway(func(w http.ResponseWriter, phase string, attempt int) error {
				if attempt == 1 {
					return errRefused
				}
				if phase == gateway.PhasePrefill {
					_, _ = fmt.Fprintf(w, `{"kv_transfer_params":{"remote_host":"same-worker","remote_block_ids":[%d]}}`, attempt+70)
				} else {
					_, _ = io.WriteString(w, rerunTextReply)
				}
				return nil
			})
			p := newRerunPipeline(t, client, budget, PrefillStepName, DecodeStepName)
			req, rec := newHTTPRerunRequest(reqcommon.PathCompletions, map[string]any{
				"model": "m", "prompt": "elm", "max_tokens": 11, "cache_salt": "scope-a", "priority": -4,
			})
			req.TokenIDs = []uint32{17, 43, 82}
			err := p.Execute(rerunTestContext(t), req)
			prefills := worker.requests(gateway.PhasePrefill)
			decodes := worker.requests(gateway.PhaseDecode)
			require.Len(t, prefills, budget+1)
			require.Len(t, decodes, budget)
			for _, legs := range [][]map[string]any{prefills, decodes} {
				for _, leg := range legs {
					require.Equal(t, "scope-a", leg["cache_salt"])
					require.Equal(t, float64(-4), leg["priority"])
					require.Equal(t, "m", leg["model"])
				}
			}
			for _, leg := range prefills {
				require.Equal(t, []any{float64(17), float64(43), float64(82)}, leg["prompt"])
				if grant, ok := leg[reqcommon.FieldKVTransferParams].(map[string]any); ok {
					require.Nil(t, grant["remote_block_ids"])
				}
			}
			for i, leg := range decodes {
				require.Equal(t, []any{float64(17), float64(43), float64(82)}, leg["prompt"])
				require.Equal(t, float64(11), leg["max_tokens"])
				grant, ok := leg[reqcommon.FieldKVTransferParams].(map[string]any)
				require.True(t, ok)
				require.Equal(t, "same-worker", grant["remote_host"])
				require.Equal(t, []any{float64(72 + i)}, grant["remote_block_ids"])
			}
			if budget == 1 {
				require.Error(t, err)
				require.Equal(t, http.StatusBadGateway, rec.Code)
				require.NotContains(t, rec.Body.String(), `"ok"`)
				return
			}
			require.NoError(t, err)
			require.Equal(t, http.StatusOK, rec.Code)
			require.JSONEq(t, rerunTextReply, rec.Body.String())
		})
	}
}

// A refusal before any headers is retryable. A disconnect after one event
// must truncate the original response, never start a second token stream.
func TestRouterJourneyResponseCommit(t *testing.T) {
	const frame = "data: {\"id\":\"r\",\"choices\":[{\"index\":0,\"text\":\"alpha\"}]}\n\n"
	const done = "data: [DONE]\n\n"
	for _, mode := range []string{"success", "refused_before_headers", "broken_before_token", "broken_after_token"} {
		t.Run(mode, func(t *testing.T) {
			calls := 0
			client := gateway.NewWithRoundTripper(roundTripperFunc(func(r *http.Request) (*http.Response, error) {
				calls++
				if calls == 1 && mode == "refused_before_headers" {
					return nil, errRefused
				}
				var stream io.Reader = strings.NewReader(frame + done)
				if mode == "broken_before_token" && calls == 1 {
					stream = iotest.ErrReader(io.ErrUnexpectedEOF)
				}
				if mode == "broken_after_token" && calls == 1 {
					stream = io.MultiReader(strings.NewReader(frame), iotest.ErrReader(io.ErrUnexpectedEOF))
				}
				return &http.Response{
					Request: r, StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {"text/event-stream"}},
					Body: io.NopCloser(stream), ContentLength: -1,
				}, nil
			}), "http://gateway")
			p := newRerunPipeline(t, client, 2, DecodeStepName)
			req, rec := newHTTPRerunRequest(reqcommon.PathCompletions, map[string]any{"model": "m", "prompt": "oak", "stream": true})
			// ReverseProxy propagates stream interruption to the HTTP server
			// via ErrAbortHandler only when invoked inside a server context.
			ctx := context.WithValue(rerunTestContext(t), http.ServerContextKey, &http.Server{})
			if strings.HasPrefix(mode, "broken_") {
				// A server may abort with ErrAbortHandler or propagate an error.
				var interrupted bool
				func() {
					defer func() {
						if v := recover(); v != nil {
							require.Equal(t, http.ErrAbortHandler, v)
							interrupted = true
						}
					}()
					interrupted = p.Execute(ctx, req) != nil
				}()
				require.True(t, interrupted)
				require.Equal(t, 1, calls)
				want := ""
				if mode == "broken_after_token" {
					want = frame
				}
				require.Equal(t, want, rec.Body.String())
			} else {
				require.NoError(t, p.Execute(ctx, req))
				want := 1
				if mode == "refused_before_headers" {
					want = 2
				}
				require.Equal(t, want, calls)
				require.Equal(t, frame+done, rec.Body.String())
			}
			require.Equal(t, http.StatusOK, rec.Code)
		})
	}
}

// A worker response after a refused dial belongs to the client. Even with
// budget left, another attempt would hide the reason the worker rejected it.
func TestRouterJourneyWorkerRejection(t *testing.T) {
	for _, code := range []int{http.StatusBadRequest, http.StatusTooManyRequests, http.StatusServiceUnavailable} {
		t.Run(fmt.Sprint(code), func(t *testing.T) {
			const reason = `{"error":{"message":"worker refused request"}}`
			client, worker := newHTTPRerunGateway(func(w http.ResponseWriter, phase string, attempt int) error {
				if attempt == 1 {
					return errRefused
				}
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(code)
				_, _ = io.WriteString(w, reason)
				return nil
			})
			p := newRerunPipeline(t, client, 2, DecodeStepName)
			req, rec := newHTTPRerunRequest(reqcommon.PathCompletions, map[string]any{"model": "m", "prompt": "oak"})
			_ = p.Execute(rerunTestContext(t), req)
			require.Len(t, worker.requests(gateway.PhaseDecode), 2)
			require.Equal(t, code, rec.Code)
			require.JSONEq(t, reason, rec.Body.String())
		})
	}
}

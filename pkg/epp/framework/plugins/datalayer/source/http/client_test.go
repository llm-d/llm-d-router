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

package http

import (
	"io"
	"net/http"
	"net/http/httptest"
	"net/http/httptrace"
	"net/url"
	"strconv"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestGetConnectionReuseAfterError(t *testing.T) {
	const parseLimit = 8 << 20 // Filtered metrics scrape limit.
	for _, tc := range []struct {
		name      string
		status    int
		bodySize  int
		wantReuse bool
	}{
		{"small_status_error", http.StatusServiceUnavailable, 80, true},
		{"small_tail_after_parser_error", http.StatusOK, parseLimit + 80, true},
		{"large_status_error", http.StatusServiceUnavailable, 1 << 20, false},
		{"large_tail_after_parser_error", http.StatusOK, parseLimit + (1 << 20), false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/fail" {
					w.Header().Set("Content-Length", strconv.Itoa(tc.bodySize))
					w.WriteHeader(tc.status)
					_, _ = io.WriteString(w, strings.Repeat("x", tc.bodySize))
				}
			}))
			defer srv.Close()
			cl := client{Client: http.Client{Transport: srv.Client().Transport}}
			target, err := url.Parse(srv.URL + "/fail")
			require.NoError(t, err)
			_, err = cl.Get(t.Context(), target, nil, func(body io.Reader) (any, error) {
				_, err := io.CopyN(io.Discard, body, parseLimit)
				require.NoError(t, err)
				return nil, io.ErrUnexpectedEOF
			})
			if tc.status == http.StatusOK {
				require.ErrorIs(t, err, io.ErrUnexpectedEOF)
			} else {
				require.ErrorContains(t, err, "unexpected status code 503")
			}

			var reused bool
			ctx := httptrace.WithClientTrace(t.Context(), &httptrace.ClientTrace{
				GotConn: func(info httptrace.GotConnInfo) { reused = info.Reused },
			})
			target.Path = "/ok"
			_, err = cl.Get(ctx, target, nil, func(body io.Reader) (any, error) { return io.ReadAll(body) })
			require.NoError(t, err)
			require.Equal(t, tc.wantReuse, reused)
		})
	}
}

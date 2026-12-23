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

package runner

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	fwknet "github.com/llm-d/llm-d-router/test/framework/net"
)

const literalConfigDebugPath = "/debug/config"

func TestSetup_ConfigDebugRegistration(t *testing.T) {
	caFile := writeMetricsClientCA(t)
	tests := []struct {
		name          string
		auth          bool
		clientCA      string
		wantStatus    int
		wantAnonymous int
	}{
		{name: "no_auth", wantStatus: http.StatusNotFound, wantAnonymous: http.StatusNotFound},
		{name: "mtls_only", clientCA: caFile, wantStatus: http.StatusNotFound, wantAnonymous: http.StatusNotFound},
		{name: "metrics_endpoint_auth", auth: true, wantStatus: http.StatusOK, wantAnonymous: http.StatusUnauthorized},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			metrics := setupMetricsOptions(t, tt.auth, tt.clientCA)
			require.Equal(t, tt.auth, metrics.FilterProvider != nil)
			mux := http.NewServeMux()
			for path, handler := range metrics.ExtraHandlers {
				mux.Handle(path, handler)
			}
			rec := httptest.NewRecorder()
			mux.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, literalConfigDebugPath, nil))
			require.Equal(t, tt.wantStatus, rec.Code)
			if tt.wantStatus == http.StatusOK {
				var got struct {
					Config struct {
						Plugins []struct {
							Parameters any `json:"parameters"`
						} `json:"plugins"`
					} `json:"config"`
				}
				require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &got))
				require.NotEmpty(t, got.Config.Plugins)
				for _, plugin := range got.Config.Plugins {
					require.Equal(t, "[REDACTED]", plugin.Parameters)
				}
			}

			metrics.SecureServing = false
			status, _ := doLogLevelRequest(t, http.MethodGet, "http://"+startMetricsServer(t, metrics)+literalConfigDebugPath, "")
			require.Equal(t, tt.wantAnonymous, status)
		})
	}
}

func TestServeMetrics_DoesNotExposeConfigDebug(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	port, err := fwknet.GetFreePort()
	require.NoError(t, err)
	errCh := make(chan error, 1)
	go func() {
		errCh <- serveMetrics(ctx, fmt.Sprintf("127.0.0.1:%d", port), false, emptyPluginHandle{}, nil, nil)
	}()
	t.Cleanup(func() {
		cancel()
		require.NoError(t, <-errCh)
	})

	client := &http.Client{Timeout: 2 * time.Second}
	status := func(path string) int {
		resp, err := client.Get(fmt.Sprintf("http://127.0.0.1:%d%s", port, path))
		if err != nil {
			return 0
		}
		_ = resp.Body.Close()
		return resp.StatusCode
	}
	require.Eventually(t, func() bool { return status("/metrics") == http.StatusOK }, 2*time.Second, 20*time.Millisecond)
	require.Equal(t, http.StatusNotFound, status(literalConfigDebugPath))
}

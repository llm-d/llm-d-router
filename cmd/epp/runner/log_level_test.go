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
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/x509"
	"encoding/json"
	"encoding/pem"
	"fmt"
	"io"
	"math/big"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"k8s.io/client-go/rest"
	ctrl "sigs.k8s.io/controller-runtime"
	metricsserver "sigs.k8s.io/controller-runtime/pkg/metrics/server"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwknet "github.com/llm-d/llm-d-router/test/framework/net"
)

const literalLogLevelPath = "/debug/logging/level"

func writeMetricsClientCA(t *testing.T) string {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	require.NoError(t, err)
	tmpl := &x509.Certificate{
		SerialNumber:          big.NewInt(1),
		IsCA:                  true,
		BasicConstraintsValid: true,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	require.NoError(t, err)
	path := filepath.Join(t.TempDir(), "ca.crt")
	require.NoError(t, os.WriteFile(path, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}), 0o600))
	return path
}

func setupMetricsOptions(t *testing.T, auth bool, clientCA string) metricsserver.Options {
	t.Helper()
	server, _ := newDrainTestBackend(t, &atomic.Bool{})
	opts := newDrainTestOptions(server)
	opts.MetricsEndpointAuth = auth
	if clientCA != "" {
		opts.MetricsCertDir = filepath.Dir(clientCA)
		opts.MetricsClientCAFile = clientCA
	}
	var metrics metricsserver.Options
	setupDrainTestRunnerWithManager(t.Context(), t, opts, func(o *ctrl.Options) {
		o.Metrics.BindAddress = "127.0.0.1:0"
		if o.Metrics.ExtraHandlers == nil {
			o.Metrics.ExtraHandlers = make(map[string]http.Handler)
		}
		metrics = o.Metrics
	})
	return metrics
}

func doLogLevelRequest(t *testing.T, method, url, body string) (int, []byte) {
	t.Helper()

	req, err := http.NewRequestWithContext(t.Context(), method, url, strings.NewReader(body))
	require.NoError(t, err)
	if body != "" {
		req.Header.Set("Content-Type", "application/json")
	}
	client := &http.Client{Timeout: 2 * time.Second}
	resp, err := client.Do(req)
	require.NoError(t, err)
	defer func() { require.NoError(t, resp.Body.Close()) }()

	bodyBytes, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	return resp.StatusCode, bodyBytes
}

func TestMetricsServer_LogLevelAuthRequired(t *testing.T) {
	opts := newMetricsServerOptions(":0", true)
	opts.ExtraHandlers = map[string]http.Handler{
		literalLogLevelPath: logutil.NewLogLevelHandler(zap.NewAtomicLevelAt(zapcore.Level(-logutil.DEFAULT)), logutil.NewTestLogger()),
	}
	addr := startMetricsServer(t, opts)
	url := "http://" + addr + literalLogLevelPath

	getStatus, _ := doLogLevelRequest(t, http.MethodGet, url, "")
	require.Equal(t, http.StatusUnauthorized, getStatus)

	putStatus, _ := doLogLevelRequest(t, http.MethodPut, url, `{"verbosity":4}`)
	require.Equal(t, http.StatusUnauthorized, putStatus)
}

func TestMetricsServer_LogLevelAuthorized(t *testing.T) {
	type levelBody struct {
		Level     string `json:"level"`
		Verbosity *int   `json:"verbosity"`
		ZapLevel  int    `json:"zapLevel"`
	}

	t.Run("get_allowed_put_denied", func(t *testing.T) {
		lvl := zap.NewAtomicLevelAt(zapcore.Level(-logutil.DEFAULT))
		opts := newMetricsServerOptions(":0", true)
		opts.FilterProvider = func(*rest.Config, *http.Client) (metricsserver.Filter, error) {
			return func(_ logr.Logger, next http.Handler) (http.Handler, error) {
				return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if r.Method == http.MethodPut {
						http.Error(w, "forbidden", http.StatusForbidden)
						return
					}
					next.ServeHTTP(w, r)
				}), nil
			}, nil
		}
		opts.ExtraHandlers = map[string]http.Handler{
			literalLogLevelPath: logutil.NewLogLevelHandler(lvl, logutil.NewTestLogger()),
		}
		addr := startMetricsServer(t, opts)
		url := "http://" + addr + literalLogLevelPath

		status, body := doLogLevelRequest(t, http.MethodGet, url, "")
		require.Equal(t, http.StatusOK, status)
		var got levelBody
		require.NoError(t, json.Unmarshal(body, &got))
		require.NotNil(t, got.Verbosity)
		require.Equal(t, logutil.DEFAULT, *got.Verbosity)

		putStatus, _ := doLogLevelRequest(t, http.MethodPut, url, `{"verbosity":4}`)
		require.Equal(t, http.StatusForbidden, putStatus)
		require.Equal(t, zapcore.Level(-logutil.DEFAULT), lvl.Level())
	})

	t.Run("get_and_put_allowed", func(t *testing.T) {
		lvl := zap.NewAtomicLevelAt(zapcore.Level(-logutil.DEFAULT))
		opts := newMetricsServerOptions(":0", true)
		opts.FilterProvider = passThroughFilter
		opts.ExtraHandlers = map[string]http.Handler{
			literalLogLevelPath: logutil.NewLogLevelHandler(lvl, logutil.NewTestLogger()),
		}
		addr := startMetricsServer(t, opts)
		url := "http://" + addr + literalLogLevelPath

		putStatus, putBody := doLogLevelRequest(t, http.MethodPut, url, `{"verbosity":4}`)
		require.Equal(t, http.StatusOK, putStatus)
		var got levelBody
		require.NoError(t, json.Unmarshal(putBody, &got))
		require.NotNil(t, got.Verbosity)
		require.Equal(t, logutil.DEBUG, *got.Verbosity)
		require.Equal(t, zapcore.Level(-logutil.DEBUG), lvl.Level())

		getStatus, getBody := doLogLevelRequest(t, http.MethodGet, url, "")
		require.Equal(t, http.StatusOK, getStatus)
		var readBack levelBody
		require.NoError(t, json.Unmarshal(getBody, &readBack))
		require.NotNil(t, readBack.Verbosity)
		require.Equal(t, logutil.DEBUG, *readBack.Verbosity)
	})
}

func TestSetup_LogLevelRegistration(t *testing.T) {
	caFile := writeMetricsClientCA(t)
	tests := []struct {
		name       string
		auth       bool
		clientCA   string
		wantStatus int
	}{
		{name: "no_auth", wantStatus: http.StatusNotFound},
		{name: "mtls_only", clientCA: caFile, wantStatus: http.StatusNotFound},
		{name: "metrics_endpoint_auth", auth: true, wantStatus: http.StatusOK},
		{name: "metrics_endpoint_auth_with_mtls", auth: true, clientCA: caFile, wantStatus: http.StatusOK},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			metrics := setupMetricsOptions(t, tt.auth, tt.clientCA)
			require.Equal(t, tt.auth, metrics.FilterProvider != nil)
			require.Equal(t, tt.clientCA != "", metrics.SecureServing)
			require.Equal(t, tt.clientCA != "", len(metrics.TLSOpts) > 0)
			_, registered := metrics.ExtraHandlers[literalLogLevelPath]
			require.Equal(t, tt.auth, registered)

			mux := http.NewServeMux()
			for path, handler := range metrics.ExtraHandlers {
				mux.Handle(path, handler)
			}
			rec := httptest.NewRecorder()
			mux.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, literalLogLevelPath, nil))
			require.Equal(t, tt.wantStatus, rec.Code)
		})
	}
}

func TestServeMetrics_DoesNotExposeLogLevel(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	port, err := fwknet.GetFreePort()
	require.NoError(t, err)
	errCh := make(chan error, 1)
	go func() {
		errCh <- serveMetrics(ctx, fmt.Sprintf("127.0.0.1:%d", port), false, emptyPluginHandle{}, nil, nil)
	}()

	baseURL := fmt.Sprintf("http://127.0.0.1:%d", port)
	client := &http.Client{Timeout: 2 * time.Second}
	require.Eventually(t, func() bool {
		resp, reqErr := client.Get(baseURL + "/metrics")
		if reqErr != nil {
			return false
		}
		_ = resp.Body.Close()
		return resp.StatusCode == http.StatusOK
	}, 2*time.Second, 20*time.Millisecond, "metrics server should serve /metrics")

	getStatus, _ := doLogLevelRequest(t, http.MethodGet, baseURL+literalLogLevelPath, "")
	require.Equal(t, http.StatusNotFound, getStatus)

	putStatus, _ := doLogLevelRequest(t, http.MethodPut, baseURL+literalLogLevelPath, `{"verbosity":4}`)
	require.Equal(t, http.StatusNotFound, putStatus)

	cancel()
	require.NoError(t, <-errCh)
}

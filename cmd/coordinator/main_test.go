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

package main

import (
	"bufio"
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/pem"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	tlsutil "github.com/llm-d/llm-d-router/internal/tls"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/server"
	fwknet "github.com/llm-d/llm-d-router/test/framework/net"
)

func newTestServer(t *testing.T, listenAddr string) *server.Server {
	t.Helper()
	srv, err := server.New(config.ServerConfig{
		ListenAddr:      listenAddr,
		ShutdownTimeout: time.Second,
		ReadTimeout:     time.Second,
	}, pipeline.New(nil), gateway.NewWithTransport(nil, "http://gateway-stub.invalid"))
	require.NoError(t, err)
	return srv
}

// waitForHealthz polls /healthz. A successful TCP dial precedes
// http.Server.Serve dispatching, and srv.Shutdown on an unstarted
// http.Server returns nil, so the socket alone is not a readiness signal.
func waitForHealthz(t *testing.T, addr string, timeout time.Duration) {
	t.Helper()
	client := &http.Client{Timeout: 200 * time.Millisecond}
	require.Eventually(t, func() bool {
		resp, err := client.Get("http://" + addr + "/healthz")
		if err != nil {
			return false
		}
		defer resp.Body.Close()
		return resp.StatusCode == http.StatusOK
	}, timeout, 20*time.Millisecond, "coordinator /healthz on %s never returned 200", addr)
}

func writeMetricsCertificate(t *testing.T, dir string) {
	t.Helper()

	cert, err := tlsutil.CreateSelfSignedTLSCertificate(logr.Discard())
	require.NoError(t, err)

	keyDER, err := x509.MarshalPKCS8PrivateKey(cert.PrivateKey)
	require.NoError(t, err)

	certPEM := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: cert.Certificate[0]})
	keyPEM := pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: keyDER})
	require.NoError(t, os.WriteFile(filepath.Join(dir, "tls.crt"), certPEM, 0o600))
	require.NoError(t, os.WriteFile(filepath.Join(dir, "tls.key"), keyPEM, 0o600))
}

// TestMain lets a test start the test binary as the coordinator.
func TestMain(m *testing.M) {
	if os.Getenv("RUN_COORDINATOR_MAIN") != "" {
		main()
		return
	}
	os.Exit(m.Run())
}

const validPipeline = "pipeline:\n  kv_connector: kv-nixl\n  steps:\n    - type: prefill\n    - type: decode\n"

// validateConfig runs the coordinator with --validate-config on a file with body.
func validateConfig(t *testing.T, body string) (string, error) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "coordinator.yaml")
	require.NoError(t, os.WriteFile(path, []byte(body), 0o600))
	cmd := exec.CommandContext(t.Context(), os.Args[0], "--validate-config", "--config", path)
	cmd.Env = append(os.Environ(), "RUN_COORDINATOR_MAIN=1")
	out, err := cmd.CombinedOutput()
	return string(out), err
}

func TestValidateConfigFlag(t *testing.T) {
	out, err := validateConfig(t, "gateway:\n  address: http://gateway\n  auth_secret_file: /not/mounted/here\n"+validPipeline)
	require.NoError(t, err, "%s", out)
	assert.Contains(t, out, "configuration is valid")
}

func TestValidateConfigFlagErrors(t *testing.T) {
	for _, tc := range []struct {
		name string
		body string
		want string
	}{
		{name: "unknown_key", body: "gateways:\n  address: http://gateway\n" + validPipeline, want: "unknown config keys: gateways"},
		{name: "unknown_connector", body: strings.Replace(validPipeline, "kv-nixl", "kv-nixls", 1), want: "unknown kv_connector"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			out, err := validateConfig(t, tc.body)
			var exit *exec.ExitError
			require.ErrorAs(t, err, &exit)
			assert.Equal(t, 1, exit.ExitCode())
			assert.Contains(t, out, tc.want)
		})
	}
}

func TestServeMetricsHTTP(t *testing.T) {
	lis, err := fwknet.ReserveListener()
	require.NoError(t, err)
	port := lis.Addr().(*net.TCPAddr).Port

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	errCh := make(chan error, 1)
	go func() { errCh <- serveMetrics(ctx, port, "", lis) }()

	client := &http.Client{Timeout: 2 * time.Second}
	require.Eventually(t, func() bool {
		resp, err := client.Get("http://127.0.0.1:" + strconv.Itoa(port) + "/metrics")
		if err != nil {
			return false
		}
		defer resp.Body.Close()
		return resp.StatusCode == http.StatusOK
	}, 2*time.Second, 20*time.Millisecond)

	cancel()
	require.NoError(t, <-errCh)
}

// TestServeMetricsHTTP_NilListener covers the lis == nil branch that main()
// always takes in production, where serveMetrics binds port itself instead
// of serving on a caller-supplied listener.
func TestServeMetricsHTTP_NilListener(t *testing.T) {
	port, err := fwknet.GetFreePort()
	require.NoError(t, err)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	errCh := make(chan error, 1)
	go func() { errCh <- serveMetrics(ctx, port, "", nil) }()

	client := &http.Client{Timeout: 2 * time.Second}
	require.Eventually(t, func() bool {
		resp, err := client.Get("http://127.0.0.1:" + strconv.Itoa(port) + "/metrics")
		if err != nil {
			return false
		}
		defer resp.Body.Close()
		return resp.StatusCode == http.StatusOK
	}, 2*time.Second, 20*time.Millisecond)

	cancel()
	require.NoError(t, <-errCh)
}

func TestServeMetricsHTTPS(t *testing.T) {
	certDir := t.TempDir()
	writeMetricsCertificate(t, certDir)
	lis, err := fwknet.ReserveListener()
	require.NoError(t, err)
	port := lis.Addr().(*net.TCPAddr).Port

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	errCh := make(chan error, 1)
	go func() { errCh <- serveMetrics(ctx, port, certDir, lis) }()

	client := &http.Client{
		Timeout:   2 * time.Second,
		Transport: &http.Transport{TLSClientConfig: &tls.Config{InsecureSkipVerify: true}}, //#nosec -- test certificate
	}
	require.Eventually(t, func() bool {
		resp, err := client.Get("https://127.0.0.1:" + strconv.Itoa(port) + "/metrics")
		if err != nil {
			return false
		}
		defer resp.Body.Close()
		return resp.StatusCode == http.StatusOK
	}, 2*time.Second, 20*time.Millisecond)

	resp, err := (&http.Client{Timeout: 500 * time.Millisecond}).Get("http://127.0.0.1:" + strconv.Itoa(port) + "/metrics")
	require.NoError(t, err)
	require.NoError(t, resp.Body.Close())
	require.Equal(t, http.StatusBadRequest, resp.StatusCode)

	cancel()
	require.NoError(t, <-errCh)
}

func TestServeMetricsInvalidTLSFiles(t *testing.T) {
	tests := []struct {
		name  string
		write bool
	}{
		{name: "missing"},
		{name: "invalid", write: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			certDir := t.TempDir()
			if tt.write {
				require.NoError(t, os.WriteFile(filepath.Join(certDir, "tls.crt"), []byte("invalid"), 0o600))
				require.NoError(t, os.WriteFile(filepath.Join(certDir, "tls.key"), []byte("invalid"), 0o600))
			}
			// TLS cert/key loading fails before any bind is attempted, so a bare
			// port number carries no bind race here.
			port, err := fwknet.GetFreePort()
			require.NoError(t, err)

			err = serveMetrics(context.Background(), port, certDir, nil)
			require.ErrorIs(t, err, errMetricsTLS)
		})
	}
}

// With MetricsPort <= 0 no metrics goroutine joins the errgroup, so the only
// exit path is context cancellation. run must return nil once the
// coordinator server drains.
func TestRun_MetricsDisabled_DrainsCleanlyOnCancel(t *testing.T) {
	lis, err := fwknet.ReserveListener()
	require.NoError(t, err)
	listenAddr := lis.Addr().String()

	cfg := config.ServerConfig{
		ListenAddr:      listenAddr,
		ShutdownTimeout: time.Second,
		ReadTimeout:     time.Second,
		MetricsPort:     0,
	}
	srv := newTestServer(t, listenAddr)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	done := make(chan error, 1)
	go func() { done <- run(ctx, srv, cfg, lis) }()

	waitForHealthz(t, listenAddr, 2*time.Second)
	cancel()

	select {
	case err := <-done:
		require.NoError(t, err)
	case <-time.After(5 * time.Second):
		t.Fatal("run did not return within 5s after cancel")
	}
}

// TestRun_NilListener_DrainsCleanlyOnCancel covers the lis == nil branch that
// main() always takes in production, where run binds cfg.ListenAddr itself
// instead of serving on a caller-supplied listener.
func TestRun_NilListener_DrainsCleanlyOnCancel(t *testing.T) {
	port, err := fwknet.GetFreePort()
	require.NoError(t, err)
	listenAddr := "127.0.0.1:" + strconv.Itoa(port)

	cfg := config.ServerConfig{
		ListenAddr:      listenAddr,
		ShutdownTimeout: time.Second,
		ReadTimeout:     time.Second,
		MetricsPort:     0,
	}
	srv := newTestServer(t, listenAddr)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	done := make(chan error, 1)
	go func() { done <- run(ctx, srv, cfg, nil) }()

	waitForHealthz(t, listenAddr, 2*time.Second)
	cancel()

	select {
	case err := <-done:
		require.NoError(t, err)
	case <-time.After(5 * time.Second):
		t.Fatal("run did not return within 5s after cancel")
	}
}

// A bind failure in the metrics goroutine must fault the errgroup and drain
// the coordinator server; run's returned error surfaces the metrics-server
// failure, and the coordinator socket must no longer accept connections.
func TestRun_MetricsPortCollision_DrainsCoordinatorServer(t *testing.T) {
	// Bind the wildcard the same way serveMetrics does so the collision is
	// guaranteed on macOS as well as Linux. fwknet.ReserveListener binds only
	// 127.0.0.1, which does not shadow [::]:<port> on macOS.
	blocker, err := net.Listen("tcp", ":0") //#nosec -- 0.0.0.0 needed for multi-NIC test
	require.NoError(t, err)
	t.Cleanup(func() { _ = blocker.Close() })
	blockedPort := blocker.Addr().(*net.TCPAddr).Port

	lis, err := fwknet.ReserveListener()
	require.NoError(t, err)
	listenAddr := lis.Addr().String()

	cfg := config.ServerConfig{
		ListenAddr:      listenAddr,
		ShutdownTimeout: time.Second,
		ReadTimeout:     time.Second,
		MetricsPort:     blockedPort,
	}
	srv := newTestServer(t, listenAddr)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	done := make(chan error, 1)
	go func() { done <- run(ctx, srv, cfg, lis) }()

	select {
	case err := <-done:
		require.Error(t, err)
		require.Contains(t, err.Error(), "metrics server:")
	case <-time.After(5 * time.Second):
		t.Fatal("run did not return within 5s")
	}

	conn, dialErr := net.DialTimeout("tcp", listenAddr, 100*time.Millisecond)
	if dialErr == nil {
		_ = conn.Close()
		t.Fatalf("coordinator server at %s still accepts connections after run returned", listenAddr)
	}
}

// A bind failure of the coordinator server must stop the metrics server too;
// otherwise run would never return.
func TestRun_ListenAddrCollision_StopsMetricsServer(t *testing.T) {
	blocker, err := fwknet.ReserveListener()
	require.NoError(t, err)
	t.Cleanup(func() { _ = blocker.Close() })
	listenAddr := blocker.Addr().String()
	metricsPort, err := fwknet.GetFreePort()
	require.NoError(t, err)

	cfg := config.ServerConfig{
		ListenAddr:      listenAddr,
		ShutdownTimeout: time.Second,
		ReadTimeout:     time.Second,
		MetricsPort:     metricsPort,
	}
	srv := newTestServer(t, listenAddr)

	done := make(chan error, 1)
	go func() { done <- run(context.Background(), srv, cfg, nil) }()

	select {
	case err := <-done:
		require.ErrorContains(t, err, "coordinator server:")
	case <-time.After(5 * time.Second):
		t.Fatal("run did not return within 5s")
	}
	_, err = scrapeMetrics(metricsPort)
	require.Error(t, err, "metrics server must be shut down before run returns")
}

func TestRun_InvalidMetricsTLSDrainsCoordinatorServer(t *testing.T) {
	// The metrics server fails loading its TLS cert/key before ever binding
	// metricsPort, so a bare port number carries no bind race for it.
	metricsPort, err := fwknet.GetFreePort()
	require.NoError(t, err)
	lis, err := fwknet.ReserveListener()
	require.NoError(t, err)
	listenAddr := lis.Addr().String()

	cfg := config.ServerConfig{
		ListenAddr:      listenAddr,
		ShutdownTimeout: time.Second,
		ReadTimeout:     time.Second,
		MetricsPort:     metricsPort,
		MetricsCertDir:  t.TempDir(),
	}
	srv := newTestServer(t, listenAddr)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- run(ctx, srv, cfg, lis) }()

	select {
	case err := <-done:
		require.ErrorIs(t, err, errMetricsTLS)
	case <-time.After(5 * time.Second):
		t.Fatal("run did not return within 5s")
	}

	conn, dialErr := net.DialTimeout("tcp", listenAddr, 100*time.Millisecond)
	if dialErr == nil {
		_ = conn.Close()
		t.Fatalf("coordinator server at %s still accepts connections after run returned", listenAddr)
	}
}

// On SIGTERM with a positive DrainTimeout the coordinator keeps accepting for
// the drain window, reports not ready, and closes each connection after its
// next response so pooled clients reconnect to another replica.
func TestRun_DrainTimeout_ServesWithConnectionCloseThenShutsDown(t *testing.T) {
	lis, err := fwknet.ReserveListener()
	require.NoError(t, err)
	listenAddr := lis.Addr().String()

	const drain = 500 * time.Millisecond
	cfg := config.ServerConfig{
		ListenAddr:      listenAddr,
		ShutdownTimeout: time.Second,
		DrainTimeout:    drain,
		ReadTimeout:     time.Second,
	}
	srv := newTestServer(t, listenAddr)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- run(ctx, srv, cfg, lis) }()
	waitForHealthz(t, listenAddr, 2*time.Second)

	// An idle keep-alive connection opened before SIGTERM.
	conn, err := net.Dial("tcp", listenAddr)
	require.NoError(t, err)
	defer conn.Close()
	br := bufio.NewReader(conn)
	get := func(path string) (status int, closeConn bool) {
		t.Helper()
		_, err := fmt.Fprintf(conn, "GET %s HTTP/1.1\r\nHost: x\r\n\r\n", path)
		require.NoError(t, err)
		resp, err := http.ReadResponse(br, nil)
		require.NoError(t, err)
		_ = resp.Body.Close()
		return resp.StatusCode, resp.Close
	}
	status, _ := get("/healthz")
	require.Equal(t, http.StatusOK, status)

	start := time.Now()
	cancel()
	time.Sleep(50 * time.Millisecond)

	status, closeConn := get("/readyz")
	require.Equal(t, http.StatusServiceUnavailable, status)
	require.True(t, closeConn, "draining response must carry Connection: close")

	fresh, err := http.Get("http://" + listenAddr + "/healthz")
	require.NoError(t, err, "listener must stay open during the drain window")
	_ = fresh.Body.Close()
	require.Equal(t, http.StatusOK, fresh.StatusCode)

	select {
	case err := <-done:
		require.NoError(t, err)
		require.GreaterOrEqual(t, time.Since(start), drain)
	case <-time.After(5 * time.Second):
		t.Fatal("run did not return within 5s after cancel")
	}
}

// scrapeMetrics returns the /metrics body served on port.
func scrapeMetrics(port int) (string, error) {
	client := &http.Client{Timeout: 2 * time.Second, Transport: &http.Transport{DisableKeepAlives: true}}
	resp, err := client.Get("http://127.0.0.1:" + strconv.Itoa(port) + "/metrics")
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("status %d: %s", resp.StatusCode, body)
	}
	return string(body), nil
}

// stepFunc is a pipeline step that answers the request itself.
type stepFunc func(ctx context.Context, reqCtx *pipeline.RequestContext) error

func (stepFunc) Name() string { return "test" }

func (f stepFunc) Execute(ctx context.Context, reqCtx *pipeline.RequestContext) error {
	return f(ctx, reqCtx)
}

// A request served in the drain window is counted like any other, so /metrics
// must stay scrapeable for as long as the coordinator accepts requests.
func TestRun_DrainTimeout_ExportsMetricsOfRequestsServedWhileDraining(t *testing.T) {
	require.NoError(t, coordmetrics.Register(ctrlmetrics.Registry))
	coordmetrics.Reset()
	t.Cleanup(coordmetrics.Reset)

	lis, err := fwknet.ReserveListener()
	require.NoError(t, err)
	listenAddr := lis.Addr().String()
	metricsPort, err := fwknet.GetFreePort()
	require.NoError(t, err)

	cfg := config.ServerConfig{
		ListenAddr:      listenAddr,
		ShutdownTimeout: time.Second,
		DrainTimeout:    2 * time.Second,
		ReadTimeout:     time.Second,
		MetricsPort:     metricsPort,
	}
	step := stepFunc(func(_ context.Context, reqCtx *pipeline.RequestContext) error {
		reqCtx.ResponseWriter.WriteHeader(http.StatusOK)
		return nil
	})
	srv, err := server.New(cfg, pipeline.New([]pipeline.Step{step}),
		gateway.NewWithTransport(nil, "http://gateway-stub.invalid"))
	require.NoError(t, err)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- run(ctx, srv, cfg, lis) }()
	waitForHealthz(t, listenAddr, 5*time.Second)
	require.Eventually(t, func() bool {
		_, err := scrapeMetrics(metricsPort)
		return err == nil
	}, 2*time.Second, 20*time.Millisecond, "metrics server never came up")

	cancel()
	client := &http.Client{Timeout: 2 * time.Second}
	require.Eventually(t, func() bool {
		resp, err := client.Get("http://" + listenAddr + "/readyz")
		if err != nil {
			return false
		}
		defer resp.Body.Close()
		return resp.StatusCode == http.StatusServiceUnavailable
	}, 2*time.Second, 10*time.Millisecond, "coordinator never started draining")

	resp, err := client.Post("http://"+listenAddr+reqcommon.PathCompletions, "application/json",
		strings.NewReader(`{"model":"drain-model","prompt":"hi"}`))
	require.NoError(t, err, "listener must stay open during the drain window")
	_ = resp.Body.Close()
	require.Equal(t, http.StatusOK, resp.StatusCode)

	metrics, err := scrapeMetrics(metricsPort)
	require.NoError(t, err, "/metrics must stay up while the coordinator serves the drain window")
	require.Contains(t, metrics, `llm_d_coordinator_request_total{model_name="drain-model"} 1`)

	select {
	case err := <-done:
		require.NoError(t, err)
	case <-time.After(5 * time.Second):
		t.Fatal("run did not return within 5s after cancel")
	}
	_, err = scrapeMetrics(metricsPort)
	require.Error(t, err, "metrics server must be shut down before run returns")
}

// With no drain window, Shutdown still waits up to ShutdownTimeout for
// in-flight requests, and /metrics must outlast that wait.
func TestRun_MetricsStayUpWhileInFlightRequestsFinish(t *testing.T) {
	lis, err := fwknet.ReserveListener()
	require.NoError(t, err)
	listenAddr := lis.Addr().String()
	metricsPort, err := fwknet.GetFreePort()
	require.NoError(t, err)

	cfg := config.ServerConfig{
		ListenAddr:      listenAddr,
		ShutdownTimeout: 10 * time.Second,
		ReadTimeout:     time.Second,
		MetricsPort:     metricsPort,
	}
	started, release := make(chan struct{}), make(chan struct{})
	step := stepFunc(func(ctx context.Context, reqCtx *pipeline.RequestContext) error {
		close(started)
		select {
		case <-release:
			reqCtx.ResponseWriter.WriteHeader(http.StatusOK)
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	})
	srv, err := server.New(cfg, pipeline.New([]pipeline.Step{step}),
		gateway.NewWithTransport(nil, "http://gateway-stub.invalid"))
	require.NoError(t, err)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- run(ctx, srv, cfg, lis) }()
	waitForHealthz(t, listenAddr, 5*time.Second)
	require.Eventually(t, func() bool {
		_, err := scrapeMetrics(metricsPort)
		return err == nil
	}, 2*time.Second, 20*time.Millisecond, "metrics server never came up")

	reqDone := make(chan error, 1)
	go func() {
		client := &http.Client{Timeout: 10 * time.Second}
		resp, err := client.Post("http://"+listenAddr+reqcommon.PathCompletions, "application/json",
			strings.NewReader(`{"model":"m","prompt":"hi"}`))
		if err == nil {
			_ = resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				err = fmt.Errorf("status %d", resp.StatusCode)
			}
		}
		reqDone <- err
	}()
	select {
	case <-started:
	case <-time.After(5 * time.Second):
		t.Fatal("request never reached the pipeline")
	}

	cancel()
	require.Eventually(t, func() bool {
		conn, err := net.Dial("tcp", listenAddr)
		if err != nil {
			return true
		}
		_ = conn.Close()
		return false
	}, 2*time.Second, 10*time.Millisecond, "coordinator never closed its listener")

	_, scrapeErr := scrapeMetrics(metricsPort)
	close(release)
	require.NoError(t, <-reqDone, "in-flight request must complete during shutdown")
	select {
	case err := <-done:
		require.NoError(t, err)
	case <-time.After(5 * time.Second):
		t.Fatal("run did not return within 5s after the last request finished")
	}
	require.NoError(t, scrapeErr, "/metrics must stay up while in-flight requests finish")
}

func TestNewGatewayClient_TrustedCallerAuth(t *testing.T) {
	const testKey = "test-coordinator-main-secret-001"

	verifier, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte(testKey)}, 0)
	require.NoError(t, err)

	type captured struct {
		profile string
		authHdr string
		body    []byte
	}
	gotCh := make(chan captured, 1)
	gw := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, readErr := io.ReadAll(r.Body)
		if readErr != nil {
			t.Errorf("read request body: %v", readErr)
			return
		}
		gotCh <- captured{
			profile: r.Header.Get(reqcommon.EPPProfileHeaderKey),
			authHdr: r.Header.Get(reqcommon.TrustedCallerAuthHeaderKey),
			body:    body,
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer gw.Close()

	t.Run("env_secret_signs_requests_and_logs_without_secret", func(t *testing.T) {
		t.Setenv("TEST_COORD_MAIN_CALLER_SECRET", testKey)
		logBuf := &strings.Builder{}
		client, err := newGatewayClient(config.GatewayConfig{
			Address:       gw.URL,
			AuthSecretEnv: "TEST_COORD_MAIN_CALLER_SECRET",
		}, logutil.NewTestLoggerWithWriter(logBuf))
		require.NoError(t, err)

		resp, err := client.Post(t.Context(), "/v1/chat/completions", []byte(`{"model":"m"}`), map[string]string{
			reqcommon.EPPProfileHeaderKey: gateway.PhasePrefill,
		})
		require.NoError(t, err)
		_ = resp.Body.Close()

		got := <-gotCh
		require.NoError(t, verifier.Verify(got.authHdr, got.profile, got.body))
		require.Contains(t, logBuf.String(), "gateway trusted caller authentication enabled")
		require.NotContains(t, logBuf.String(), testKey)
	})

	t.Run("file_secret_signs_requests", func(t *testing.T) {
		secretPath := filepath.Join(t.TempDir(), "secret")
		require.NoError(t, os.WriteFile(secretPath, []byte(testKey+"\n"), 0o600))
		client, err := newGatewayClient(config.GatewayConfig{
			Address:        gw.URL,
			AuthSecretFile: secretPath,
		}, logr.Discard())
		require.NoError(t, err)

		resp, err := client.Post(t.Context(), "/v1/chat/completions", []byte(`{"model":"m"}`), map[string]string{
			reqcommon.EPPProfileHeaderKey: gateway.PhaseDecode,
		})
		require.NoError(t, err)
		_ = resp.Body.Close()

		got := <-gotCh
		require.NoError(t, verifier.Verify(got.authHdr, got.profile, got.body))
	})

	t.Run("unconfigured_omits_auth_header", func(t *testing.T) {
		logBuf := &strings.Builder{}
		client, err := newGatewayClient(config.GatewayConfig{
			Address: gw.URL,
		}, logutil.NewTestLoggerWithWriter(logBuf))
		require.NoError(t, err)

		resp, err := client.Post(t.Context(), "/v1/chat/completions", []byte(`{}`), map[string]string{
			reqcommon.EPPProfileHeaderKey:        gateway.PhasePrefill,
			reqcommon.TrustedCallerAuthHeaderKey: "v1=0.forged",
		})
		require.NoError(t, err)
		_ = resp.Body.Close()

		got := <-gotCh
		require.Empty(t, got.authHdr)
		require.Contains(t, logBuf.String(), "gateway trusted caller authentication disabled")
		require.NotContains(t, logBuf.String(), "gateway trusted caller authentication enabled")
	})

	t.Run("missing_env_returns_error", func(t *testing.T) {
		_, err := newGatewayClient(config.GatewayConfig{
			Address:       gw.URL,
			AuthSecretEnv: "TEST_COORD_MAIN_UNSET_SECRET_4824",
		}, logr.Discard())
		require.ErrorContains(t, err, "is not set")
	})

	t.Run("short_secret_returns_error", func(t *testing.T) {
		t.Setenv("TEST_COORD_MAIN_SHORT_SECRET", "too-short")
		_, err := newGatewayClient(config.GatewayConfig{
			Address:       gw.URL,
			AuthSecretEnv: "TEST_COORD_MAIN_SHORT_SECRET",
		}, logr.Discard())
		require.ErrorContains(t, err, "at least 32 bytes")
	})
}

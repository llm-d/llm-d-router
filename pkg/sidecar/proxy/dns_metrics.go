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
	"crypto/tls"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promhttp"
	"golang.org/x/sync/errgroup"
	crmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	"github.com/llm-d/llm-d-router/pkg/common"
	"github.com/llm-d/llm-d-router/pkg/sidecar/metrics"
)

// envMoRIIOMetricsAddr is a backward-compatible fallback for enabling the
// Prometheus scrape endpoint. When set to a listen address (e.g. ":9090") and
// the --metrics-port flag is unset, the sidecar serves the shared
// controller-runtime metrics registry (which carries the moriio_dns_* and
// llm_d_disagg_sidecar_* counters) at /metrics on that address. The
// --metrics-port flag takes precedence. Empty (with no flag) disables it.
// Kept on a separate address so it never clashes with the data-plane proxy
// port.
const envMoRIIOMetricsAddr = "MORIIO_METRICS_ADDR"

// moriioDNSSubsystem is the Prometheus subsystem prefix for the MoRI-IO
// request-path DNS re-resolution metrics. Full names are
// moriio_dns_reresolve_total, moriio_dns_ip_changed_total, and
// moriio_dns_lookup_failures_total.
const moriioDNSSubsystem = "moriio_dns"

var (
	// dnsReresolveTotal counts successful request-path DNS re-resolutions of
	// MoRI-IO peer host specs (one per actual lookup, not per request; lookups
	// coalesced by singleflight count once).
	dnsReresolveTotal = prometheus.NewCounter(prometheus.CounterOpts{
		Subsystem: moriioDNSSubsystem,
		Name:      "reresolve_total",
		Help:      "Total successful request-path re-resolutions of MoRI-IO peer DNS names.",
	})

	// dnsIPChangedTotal counts re-resolutions where the resolved IP differed
	// from the previously cached IP (peer pod likely restarted at a new IP).
	dnsIPChangedTotal = prometheus.NewCounter(prometheus.CounterOpts{
		Subsystem: moriioDNSSubsystem,
		Name:      "ip_changed_total",
		Help:      "Total times a MoRI-IO peer DNS name re-resolved to a different IP than the cached value.",
	})

	// dnsLookupFailuresTotal counts failed request-path DNS lookups (which then
	// fall back to the last-known-good IP or, on cold start, the raw spec).
	dnsLookupFailuresTotal = prometheus.NewCounter(prometheus.CounterOpts{
		Subsystem: moriioDNSSubsystem,
		Name:      "lookup_failures_total",
		Help:      "Total failed MoRI-IO peer DNS lookups on the request path.",
	})

	registerDNSMetricsOnce sync.Once
)

// registerDNSMetrics registers the MoRI-IO DNS re-resolution counters on the
// controller-runtime metrics registry (the same registry the rest of the
// process exposes at /metrics). Guarded by a sync.Once so repeated resolver
// construction (including in tests) never double-registers.
func registerDNSMetrics() {
	registerDNSMetricsOnce.Do(func() {
		crmetrics.Registry.MustRegister(
			dnsReresolveTotal,
			dnsIPChangedTotal,
			dnsLookupFailuresTotal,
		)
	})
}

// metricsAddr returns the listen address for the /metrics endpoint, or "" when
// disabled. The --metrics-port flag (Config.MetricsPort) takes precedence; the
// MORIIO_METRICS_ADDR env var is a backward-compatible fallback.
func (s *Server) metricsAddr() string {
	if s.config.MetricsPort > 0 {
		return fmt.Sprintf(":%d", s.config.MetricsPort)
	}
	return strings.TrimSpace(os.Getenv(envMoRIIOMetricsAddr))
}

// maybeStartMetrics starts an opt-in Prometheus /metrics HTTP server when a
// metrics address is configured (via --metrics-port or MORIIO_METRICS_ADDR) or
// a MetricsListener is injected, registering the goroutine on grp so it shares
// the server lifecycle and shuts down with ctx. When neither is set (the
// default) it is a no-op and the counters simply go unscraped. A metrics
// server failure propagates to grp and stops the sidecar: the failures
// reachable here (an unusable --metrics-cert-dir, an address already in use)
// are startup misconfigurations, so failing immediately surfaces them during
// rollout instead of leaving the sidecar serving traffic with no /metrics
// endpoint.
func (s *Server) maybeStartMetrics(ctx context.Context, grp *errgroup.Group) {
	if s.MetricsListener == nil && s.metricsAddr() == "" {
		return
	}
	grp.Go(func() error {
		return s.serveMetrics(ctx)
	})
}

// serveMetrics serves the shared controller-runtime metrics registry at
// /metrics until ctx is cancelled, then shuts the server down gracefully.
// When MetricsListener is set, that listener is used; otherwise the address
// from metricsAddr() is bound with net.Listen. Registration of the
// moriio_dns_* and llm_d_disagg_sidecar_* counters is ensured here so they
// are present even if no resolver has been constructed yet. The metrics
// server uses HTTP by default. When --metrics-cert-dir is set, or
// metrics-cert-dir is set in the sidecar YAML, it serves /metrics over HTTPS
// using tls.crt and tls.key from that directory, with no fallback to HTTP.
// The handler negotiates OpenMetrics, which is the only exposition format
// carrying exemplars; a scraper that does not ask for it keeps receiving the
// classic text format.
// Startup and serving errors are returned to maybeStartMetrics. The shutdown
// goroutine logs shutdown errors.
func (s *Server) serveMetrics(ctx context.Context) error {
	registerDNSMetrics()
	metrics.Register()

	mux := http.NewServeMux()
	mux.Handle("/metrics", promhttp.HandlerFor(crmetrics.Registry, promhttp.HandlerOpts{EnableOpenMetrics: true}))
	mux.HandleFunc("POST /drain", func(w http.ResponseWriter, r *http.Request) {
		s.drain.serve(w, r, s.logger)
	})
	if s.config.EnableHeldDrain {
		mux.HandleFunc("POST /drain/hold/{attempt}", func(w http.ResponseWriter, r *http.Request) {
			s.drain.held(w, r, s.logger, false)
		})
		mux.HandleFunc("POST /drain/release/{attempt}", func(w http.ResponseWriter, r *http.Request) {
			s.drain.held(w, r, s.logger, true)
		})
	}
	server := &http.Server{
		Handler:           mux,
		ReadHeaderTimeout: 10 * time.Second,
	}

	serveTLS := s.config.MetricsCertDir != ""
	if serveTLS {
		tlsConfig, err := s.metricsTLSConfig(ctx)
		if err != nil {
			return err
		}
		server.TLSConfig = tlsConfig
	}

	ln := s.MetricsListener
	if ln == nil {
		var err error
		ln, err = net.Listen("tcp", s.metricsAddr())
		if err != nil {
			return err
		}
	}

	go func() {
		<-ctx.Done()
		shutdownCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 10*time.Second)
		defer cancel()
		if err := server.Shutdown(shutdownCtx); err != nil {
			s.logger.Error(err, "failed to gracefully shut down metrics server")
		}
	}()

	s.logger.Info("starting metrics server", "addr", ln.Addr().String(), "tls", serveTLS)
	var err error
	if serveTLS {
		err = server.ServeTLS(ln, "", "")
	} else {
		err = server.Serve(ln)
	}
	if err != nil && err != http.ErrServerClosed {
		return err
	}
	return nil
}

// metricsTLSConfig loads tls.crt and tls.key from Config.MetricsCertDir for
// the HTTPS metrics server. Changes to either file take effect without
// restarting the sidecar.
func (s *Server) metricsTLSConfig(ctx context.Context) (*tls.Config, error) {
	certFile := filepath.Join(s.config.MetricsCertDir, "tls.crt")
	keyFile := filepath.Join(s.config.MetricsCertDir, "tls.key")
	cert, err := tls.LoadX509KeyPair(certFile, keyFile)
	if err != nil {
		return nil, fmt.Errorf("metrics TLS: load key pair from cert %q and key %q: %w", certFile, keyFile, err)
	}

	reloader, err := common.NewCertReloader(ctx, s.config.MetricsCertDir, &cert)
	if err != nil {
		return nil, fmt.Errorf("metrics TLS: start certificate reloader: %w", err)
	}

	return &tls.Config{
		MinVersion: tls.VersionTLS12,
		GetCertificate: func(*tls.ClientHelloInfo) (*tls.Certificate, error) {
			return reloader.Get(), nil
		},
	}, nil
}

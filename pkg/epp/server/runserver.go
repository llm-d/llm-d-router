/*
Copyright 2025 The Kubernetes Authors.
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

package server

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"errors"
	"fmt"
	"net"
	"path/filepath"
	"runtime/debug"
	"sync/atomic"
	"time"

	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/go-logr/logr"
	"golang.org/x/sync/errgroup"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials"
	_ "google.golang.org/grpc/encoding/gzip" // Register gzip compressor for gRPC.
	"google.golang.org/grpc/health"
	healthgrpc "google.golang.org/grpc/health/grpc_health_v1"
	"google.golang.org/grpc/keepalive"
	"google.golang.org/grpc/status"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/manager"

	"github.com/llm-d/llm-d-router/internal/runnable"
	tlsutil "github.com/llm-d/llm-d-router/internal/tls"
	"github.com/llm-d/llm-d-router/pkg/common"
	"github.com/llm-d/llm-d-router/pkg/epp/controller"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	"github.com/llm-d/llm-d-router/pkg/epp/handlers"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

var errEngineNotConfigured = errors.New("engine is not configured")

// ExtProcServerRunner provides methods to manage an external process server.
type ExtProcServerRunner struct {
	GrpcPort uint16
	// GrpcListener is an optional pre-bound listener for the ext_proc server.
	// When set, GrpcPort is ignored. Reserving the port in advance of this
	// runnable starting closes the window in which another process can take a
	// port that was selected but not yet bound.
	GrpcListener            net.Listener
	ControllerCfg           controller.ControllerConfig
	SecureServing           bool
	HealthChecking          bool
	CertPath                string
	EnableCertReload        bool
	TLSMinVersion           uint16
	TLSCipherSuites         []uint16
	ClientCAs               *x509.CertPool
	GRPCMaxRecvMsgSize      int
	GRPCMaxSendMsgSize      int
	RequestBodyTimeout      time.Duration
	EnableGRPCStreamMetrics bool

	// Engine supplies the transport-neutral runtime state and session factory
	// for SetupWithManager and AsRunnable.
	Engine *engine.Engine

	// keepaliveTime and keepaliveTimeout are overridden only by tests.
	keepaliveTime    time.Duration
	keepaliveTimeout time.Duration

	serving atomic.Bool
}

// NewExtProcServerRunner builds a transport-only ext_proc runner from opts,
// controllerCfg, and eng. It is the single place that maps *Options transport
// settings onto ExtProcServerRunner. GrpcListener stays optional for callers
// that pre-bind a socket.
func NewExtProcServerRunner(
	opts *Options,
	controllerCfg controller.ControllerConfig,
	eng *engine.Engine,
) *ExtProcServerRunner {
	return &ExtProcServerRunner{
		GrpcPort:                opts.GRPCPort,
		ControllerCfg:           controllerCfg,
		SecureServing:           opts.SecureServing,
		HealthChecking:          opts.HealthChecking,
		CertPath:                opts.CertPath,
		EnableCertReload:        opts.EnableCertReload,
		TLSMinVersion:           opts.TLSMinVersionValue(),
		TLSCipherSuites:         opts.TLSCipherSuiteValues(),
		ClientCAs:               opts.ClientCAPool(),
		GRPCMaxRecvMsgSize:      opts.GRPCMaxRecvMsgSize,
		GRPCMaxSendMsgSize:      opts.GRPCMaxSendMsgSize,
		RequestBodyTimeout:      opts.RequestBodyTimeout,
		EnableGRPCStreamMetrics: opts.EnableGRPCStreamMetrics,
		Engine:                  eng,
		keepaliveTime:           grpcKeepaliveTime,
		keepaliveTimeout:        grpcKeepaliveTimeout,
	}
}

// NewDefaultExtProcServerRunner creates a runner backed by a default Engine
// with no attached datastore or director, for transport-level tests.
func NewDefaultExtProcServerRunner() *ExtProcServerRunner {
	opts := NewOptions()
	if opts.PoolNamespace == "" {
		opts.PoolNamespace = engine.DefaultPoolNamespace
	}
	eng := engine.NewWithDependencies(engine.Dependencies{Config: opts.Config})
	return NewExtProcServerRunner(opts, controller.NewDefaultControllerConfig(), eng)
}

// SetupWithManager registers the engine's manager runnables and Kubernetes
// reconcilers on mgr.
func (r *ExtProcServerRunner) SetupWithManager(mgr ctrl.Manager) error {
	if r.Engine == nil {
		return errEngineNotConfigured
	}
	return r.Engine.SetupWithManager(mgr, r.ControllerCfg)
}

// Keepalive closes dead ext_proc connections so their streams end and release in-flight load.
const (
	grpcKeepaliveTime    = 30 * time.Second // ping the proxy after this long without activity
	grpcKeepaliveTimeout = 20 * time.Second // close the connection if the ping is not acknowledged
	grpcKeepaliveMinTime = 10 * time.Second // fastest client ping rate the server accepts
)

func keepaliveServerOptions(pingAfter, ackTimeout time.Duration) []grpc.ServerOption {
	return []grpc.ServerOption{
		grpc.KeepaliveParams(keepalive.ServerParameters{Time: pingAfter, Timeout: ackTimeout}),
		KeepaliveEnforcementPolicy(),
	}
}

// KeepaliveEnforcementPolicy accepts the proxy's HTTP/2 keepalive pings, including on idle
// connections. The default policy drops clients that ping more often than every 5 minutes.
func KeepaliveEnforcementPolicy() grpc.ServerOption {
	return grpc.KeepaliveEnforcementPolicy(keepalive.EnforcementPolicy{
		MinTime:             grpcKeepaliveMinTime,
		PermitWithoutStream: true,
	})
}

// Serving reports whether the ext-proc gRPC server has finished its setup (TLS
// credentials, gRPC server, listener) and is serving.
func (r *ExtProcServerRunner) Serving() bool { return r.serving.Load() }

// AsRunnable returns a Runnable that can be used to start the ext-proc gRPC server.
// The runnable implements LeaderElectionRunnable with leader election disabled.
func (r *ExtProcServerRunner) AsRunnable(logger logr.Logger) manager.Runnable {
	return runnable.NoLeaderElection(manager.RunnableFunc(func(ctx context.Context) error {
		if r.Engine == nil {
			return errEngineNotConfigured
		}
		eng := r.Engine

		var srv *grpc.Server
		var creds credentials.TransportCredentials
		if r.SecureServing {
			var cert tls.Certificate
			var err error
			if r.CertPath != "" {
				certFile, keyFile := filepath.Join(r.CertPath, "tls.crt"), filepath.Join(r.CertPath, "tls.key")
				cert, err = tls.LoadX509KeyPair(certFile, keyFile)
				if err != nil {
					return fmt.Errorf("load key pair from cert %q and key %q: %w", certFile, keyFile, err)
				}
			} else {
				cert, err = tlsutil.CreateSelfSignedTLSCertificate(logger)
				if err != nil {
					return fmt.Errorf("create self-signed certificate: %w", err)
				}
			}

			if r.CertPath != "" && r.EnableCertReload {
				reloader, err := common.NewCertReloader(ctx, r.CertPath, &cert)
				if err != nil {
					return fmt.Errorf("start certificate reloader: %w", err)
				}
				tlsCfg := &tls.Config{
					GetCertificate: func(_ *tls.ClientHelloInfo) (*tls.Certificate, error) {
						return reloader.Get(), nil
					},
					NextProtos: []string{"h2"},
				}
				r.applyTLSOverrides(tlsCfg)
				creds = credentials.NewTLS(tlsCfg)
			} else {
				tlsCfg := &tls.Config{
					Certificates: []tls.Certificate{cert},
					NextProtos:   []string{"h2"},
				}
				r.applyTLSOverrides(tlsCfg)
				creds = credentials.NewTLS(tlsCfg)
			}
		}

		logger.Info("server TLS", "tls", r.SecureServing, "cert_path", r.CertPath, "client_ca", r.ClientCAs != nil)

		var grpcOpts []grpc.ServerOption
		if creds != nil {
			grpcOpts = append(grpcOpts, grpc.Creds(creds))
		}
		if r.GRPCMaxRecvMsgSize > 0 {
			grpcOpts = append(grpcOpts, grpc.MaxRecvMsgSize(r.GRPCMaxRecvMsgSize))
		}
		if r.GRPCMaxSendMsgSize > 0 {
			grpcOpts = append(grpcOpts, grpc.MaxSendMsgSize(r.GRPCMaxSendMsgSize))
		}
		if r.EnableGRPCStreamMetrics {
			metrics.RegisterGRPCStreamMetrics()
			grpcOpts = append(grpcOpts, grpc.ChainStreamInterceptor(streamMetricsInterceptor))
		}
		// Register inside streamMetricsInterceptor so recovered panics record as Internal
		// while StreamingServer.Process defers unwind before recovery.
		grpcOpts = append(grpcOpts, grpc.ChainStreamInterceptor(streamRecoveryInterceptor(logger)))
		grpcOpts = append(grpcOpts, keepaliveServerOptions(r.keepaliveTime, r.keepaliveTimeout)...)
		if bodyLimit := eng.RequestBodyMemoryLimit(); bodyLimit > 0 {
			streamWin, connWin := grpcReceiveWindows(bodyLimit)
			grpcOpts = append(grpcOpts,
				grpc.InitialWindowSize(streamWin),
				grpc.InitialConnWindowSize(connWin),
			)
		}
		// Note: gzip compressor is registered via blank import above.

		srv = grpc.NewServer(grpcOpts...)

		// Cap pooled request buffers at 64 KiB so concurrent multi-MB uploads do not
		// leave hundreds of MiB retained in sync.Pool between GC cycles.
		const maxPooledRequestBufferSize = 64 << 10
		poolCap := maxPooledRequestBufferSize
		if r.GRPCMaxRecvMsgSize > 0 && r.GRPCMaxRecvMsgSize < poolCap {
			poolCap = r.GRPCMaxRecvMsgSize
		}
		extProcServer := handlers.NewStreamingServerWithEngine(eng, poolCap, r.RequestBodyTimeout)
		extProcPb.RegisterExternalProcessorServer(srv, extProcServer)

		if r.HealthChecking {
			healthcheck := health.NewServer()
			healthgrpc.RegisterHealthServer(srv,
				healthcheck,
			)
			svcName := extProcPb.ExternalProcessor_ServiceDesc.ServiceName
			logger.Info("Setting ExternalProcessor service status to SERVING", "serviceName", svcName)
			healthcheck.SetServingStatus(svcName, healthgrpc.HealthCheckResponse_SERVING)
		}

		// Bind only after TLS setup, so the port refuses connections until the
		// server can answer them.
		lis := r.GrpcListener
		if lis == nil {
			var err error
			lis, err = net.Listen("tcp", fmt.Sprintf(":%d", r.GrpcPort))
			if err != nil {
				return fmt.Errorf("ext-proc gRPC server failed to listen - %w", err)
			}
		}
		// Readiness depends on this flag.
		r.serving.Store(true)
		defer r.serving.Store(false)
		runCtx, cancelRun := context.WithCancel(ctx)
		defer cancelRun()
		eg, egCtx := errgroup.WithContext(runCtx)
		eg.Go(func() error {
			return eng.Start(egCtx)
		})
		eg.Go(func() error {
			defer cancelRun()
			return runnable.GRPCServerOnListener("ext-proc", srv, lis).Start(egCtx)
		})
		return eg.Wait()
	}))
}

// grpcReceiveWindows bounds HTTP/2 transport receive windows from the shared
// request-body budget and disables grpc-go BDP auto-inflation so concurrent
// large uploads cannot queue unbounded wire buffers before budget checks run.
func grpcReceiveWindows(bodyLimit int64) (streamWin, connWin int32) {
	const (
		minWindow    int64 = 256 << 10 // 256 KiB
		maxStreamWin int64 = 1 << 20   // 1 MiB
		maxConnWin   int64 = 16 << 20  // 16 MiB
	)
	cw := min(max(bodyLimit/8, minWindow), maxConnWin)
	sw := min(cw, maxStreamWin)
	return int32(sw), int32(cw) //#nosec G115 -- both values are bounded in [256 KiB, 16 MiB]
}

// applyTLSOverrides sets MinVersion, CipherSuites and client certificate
// verification on cfg. MinVersion is a literal so gosec/CodeQL can resolve it
// statically; the configured value applies only as an upgrade.
func (r *ExtProcServerRunner) applyTLSOverrides(cfg *tls.Config) {
	cfg.MinVersion = tls.VersionTLS12
	if r.TLSMinVersion > tls.VersionTLS12 {
		cfg.MinVersion = r.TLSMinVersion
	}
	if len(r.TLSCipherSuites) > 0 {
		cfg.CipherSuites = r.TLSCipherSuites
	}
	if r.ClientCAs != nil {
		cfg.ClientCAs = r.ClientCAs
		cfg.ClientAuth = tls.RequireAndVerifyClientCert
	}
}

// streamRecoveryInterceptor recovers synchronous panics on ext_proc streams so
// one failing request returns Internal instead of exiting the EPP process.
// Co-registered streams (such as health Watch) pass through and stay fail-stop.
func streamRecoveryInterceptor(logger logr.Logger) grpc.StreamServerInterceptor {
	return func(srv any, ss grpc.ServerStream, info *grpc.StreamServerInfo, handler grpc.StreamHandler) (err error) {
		if info.FullMethod != extProcPb.ExternalProcessor_Process_FullMethodName {
			return handler(srv, ss)
		}
		defer func() {
			if r := recover(); r != nil {
				logger.Error(fmt.Errorf("%v", r), "ext_proc stream panicked",
					"method", info.FullMethod, "stack", string(debug.Stack()))
				err = status.Error(codes.Internal, "internal error")
			}
		}()
		return handler(srv, ss)
	}
}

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
	"fmt"
	"net"
	"path/filepath"
	"sync/atomic"
	"time"

	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/go-logr/logr"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials"
	_ "google.golang.org/grpc/encoding/gzip" // Register gzip compressor for gRPC.
	"google.golang.org/grpc/health"
	healthgrpc "google.golang.org/grpc/health/grpc_health_v1"
	"google.golang.org/grpc/keepalive"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/manager"

	"github.com/llm-d/llm-d-router/internal/runnable"
	tlsutil "github.com/llm-d/llm-d-router/internal/tls"
	"github.com/llm-d/llm-d-router/pkg/common"
	"github.com/llm-d/llm-d-router/pkg/common/hosting"
	"github.com/llm-d/llm-d-router/pkg/epp/controller"
	datalayerlogger "github.com/llm-d/llm-d-router/pkg/epp/datalayer/logger"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/handlers"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
)

// ExtProcServerRunner provides methods to manage an external process server.
type ExtProcServerRunner struct {
	GrpcPort uint16
	// GrpcListener is an optional pre-bound listener for the ext_proc server.
	// When set, GrpcPort is ignored. Reserving the port in advance of this
	// runnable starting closes the window in which another process can take a
	// port that was selected but not yet bound.
	GrpcListener                     net.Listener
	GKNN                             common.GKNN
	ControllerCfg                    ControllerConfig
	Datastore                        datastore.Datastore
	SecureServing                    bool
	HealthChecking                   bool
	CertPath                         string
	EnableCertReload                 bool
	TLSMinVersion                    uint16
	TLSCipherSuites                  []uint16
	ClientCAs                        *x509.CertPool
	RefreshPrometheusMetricsInterval time.Duration
	MetricsStalenessThreshold        time.Duration
	Director                         *requestcontrol.Director
	ParserRegistry                   *handlers.ParserRegistry
	SaturationDetector               fwkfc.SaturationDetector
	PriorityBandControlPlane         contracts.PriorityBandControlPlane
	GRPCMaxRecvMsgSize               int
	GRPCMaxSendMsgSize               int
	MaxRequestBodySize               int
	RequestBodyMemoryLimit           int64
	RequestBodyTimeout               time.Duration
	EnableGRPCStreamMetrics          bool
	EmitEndpointScores               bool
	TraceBaggageKeys                 []string
	EnableToolCallingTelemetry       bool

	// EvictChannelLookup, when set, enables the ext_proc server to terminate in-flight requests
	// selected for eviction by flow control. See docs/flow-control-eviction.md.
	EvictChannelLookup handlers.EvictChannelLookup

	// Responders, when set, let EPP answer a request itself instead of routing it to a model
	// server. Each is asked in turn before an endpoint is selected, and the first one to
	// return a response ends the exchange.
	Responders []fwkrh.Responder
	// ForwardInputControlHeaders passes the client's input-control headers to the
	// chosen endpoint. A multi-cluster hub sets it: its endpoints are cluster EPPs
	// that apply the objective and fairness ID in their own flow control.
	ForwardInputControlHeaders bool

	// keepaliveTime and keepaliveTimeout are overridden only by tests.
	keepaliveTime    time.Duration
	keepaliveTimeout time.Duration

	serving atomic.Bool
}

// NewExtProcServerRunner builds a runner from the runtime options plus the dependencies the
// caller has already constructed. It is the single place that maps *Options onto
// ExtProcServerRunner: adding an option here reaches every ext_proc server, instead of only
// whichever call site the author happened to edit.
//
// GrpcListener and EvictChannelLookup stay the caller's job -- both are optional and only
// some call sites have one.
func NewExtProcServerRunner(
	opts *Options,
	gknn common.GKNN,
	controllerCfg ControllerConfig,
	ds datastore.Datastore,
	director *requestcontrol.Director,
	parserRegistry *handlers.ParserRegistry,
	saturationDetector fwkfc.SaturationDetector,
	priorityBandControlPlane contracts.PriorityBandControlPlane,
) *ExtProcServerRunner {
	return &ExtProcServerRunner{
		GrpcPort:                         opts.GRPCPort,
		GKNN:                             gknn,
		ControllerCfg:                    controllerCfg,
		Datastore:                        ds,
		SecureServing:                    opts.SecureServing,
		HealthChecking:                   opts.HealthChecking,
		CertPath:                         opts.CertPath,
		EnableCertReload:                 opts.EnableCertReload,
		TLSMinVersion:                    opts.TLSMinVersionValue(),
		TLSCipherSuites:                  opts.TLSCipherSuiteValues(),
		ClientCAs:                        opts.ClientCAPool(),
		RefreshPrometheusMetricsInterval: opts.RefreshPrometheusMetricsInterval,
		MetricsStalenessThreshold:        opts.MetricsStalenessThreshold,
		Director:                         director,
		ParserRegistry:                   parserRegistry,
		SaturationDetector:               saturationDetector,
		PriorityBandControlPlane:         priorityBandControlPlane,
		GRPCMaxRecvMsgSize:               opts.GRPCMaxRecvMsgSize,
		GRPCMaxSendMsgSize:               opts.GRPCMaxSendMsgSize,
		MaxRequestBodySize:               opts.MaxRequestBodySize,
		RequestBodyMemoryLimit:           opts.RequestBodyMemoryLimit,
		RequestBodyTimeout:               opts.RequestBodyTimeout,
		EnableGRPCStreamMetrics:          opts.EnableGRPCStreamMetrics,
		EmitEndpointScores:               opts.EmitEndpointScores,
		TraceBaggageKeys:                 opts.TraceBaggageKeys,
		EnableToolCallingTelemetry:       opts.EnableToolCallingTelemetry,
		keepaliveTime:                    grpcKeepaliveTime,
		keepaliveTimeout:                 grpcKeepaliveTimeout,
	}
}

// NewDefaultExtProcServerRunner creates a runner with default values.
// Note: Dependencies like Datastore, Director, ParserRegistry, SaturationDetector, and
// PriorityBandControlPlane need to be set separately, hence the nil arguments below.
func NewDefaultExtProcServerRunner() *ExtProcServerRunner {
	opts := NewOptions()
	if opts.PoolNamespace == "" {
		opts.PoolNamespace = DefaultPoolNamespace
	}

	gknn := common.GKNN{
		NamespacedName: types.NamespacedName{Name: opts.PoolName, Namespace: opts.PoolNamespace},
		GroupKind: schema.GroupKind{
			Group: opts.PoolGroup,
			Kind:  "InferencePool",
		},
	}
	return NewExtProcServerRunner(opts, gknn, ControllerConfig{
		startCrdReconcilers:       true,
		hasInferenceObjective:     true,
		hasInferenceModelRewrites: true,
		InferenceObjectiveGV:      inferenceAPIGV,
		InferenceModelRewriteGV:   inferenceAPIGV,
	}, nil, nil, nil, nil, nil)
}

// SetupWithManager sets up the runner with the given manager.
func (r *ExtProcServerRunner) SetupWithManager(mgr ctrl.Manager) error {
	// Create the controllers and register them with the manager
	// When PopulateNonLeaderDatastore is set the reconcilers run on every
	// replica (not just the leader) so non-leaders keep a populated datastore.
	runOnNonLeaders := r.ControllerCfg.PopulateNonLeaderDatastore
	if r.ControllerCfg.startCrdReconcilers {
		if err := (&controller.InferencePoolReconciler{
			Datastore:       r.Datastore,
			Reader:          mgr.GetClient(),
			RunOnNonLeaders: runOnNonLeaders,
		}).SetupWithManager(mgr); err != nil {
			return fmt.Errorf("failed setting up InferencePoolReconciler - %w", err)
		}

		if r.ControllerCfg.hasInferenceObjective {
			if err := (&controller.InferenceObjectiveReconciler{
				Datastore:                r.Datastore,
				Reader:                   mgr.GetClient(),
				PoolGKNN:                 r.GKNN,
				PriorityBandControlPlane: r.PriorityBandControlPlane,
				RunOnNonLeaders:          runOnNonLeaders,
				PrimaryV1:                r.ControllerCfg.hasV1InferenceObjective,
				WatchV1Alpha2:            r.ControllerCfg.SecondaryObjectiveGV == inferenceAPIGV,
			}).SetupWithManager(mgr); err != nil {
				return fmt.Errorf("failed setting up InferenceObjectiveReconciler - %w", err)
			}
		}
		if r.ControllerCfg.hasInferenceModelRewrites {
			if err := (&controller.InferenceModelRewriteReconciler{
				Datastore:       r.Datastore,
				Reader:          mgr.GetClient(),
				PoolGKNN:        r.GKNN,
				RunOnNonLeaders: runOnNonLeaders,
			}).SetupWithManager(mgr); err != nil {
				return fmt.Errorf("failed setting up InferenceModelRewriteReconciler - %w", err)
			}
		}
	}

	if err := (&controller.PodReconciler{
		Datastore:       r.Datastore,
		Reader:          mgr.GetClient(),
		RunOnNonLeaders: runOnNonLeaders,
	}).SetupWithManager(mgr); err != nil {
		return fmt.Errorf("failed setting up PodReconciler - %w", err)
	}
	return nil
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
		datalayerlogger.StartMetricsLogger(ctx, r.Datastore, r.RefreshPrometheusMetricsInterval, r.MetricsStalenessThreshold)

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
		if h := hosting.From(ctx); h != hosting.Real() {
			grpcOpts = append(grpcOpts, grpc.ChainStreamInterceptor(hostingStreamInterceptor(h)))
		}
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
		grpcOpts = append(grpcOpts, keepaliveServerOptions(r.keepaliveTime, r.keepaliveTimeout)...)
		if r.RequestBodyMemoryLimit > 0 {
			streamWin, connWin := grpcReceiveWindows(r.RequestBodyMemoryLimit)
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
		extProcServer := handlers.NewStreamingServer(r.Datastore, r.Director, r.ParserRegistry, poolCap)
		extProcServer.SetEmitEndpointScores(r.EmitEndpointScores)
		extProcServer.SetTraceBaggageKeys(r.TraceBaggageKeys)
		extProcServer.SetToolCallingTelemetryEnabled(r.EnableToolCallingTelemetry)
		extProcServer.SetMaxRequestBodySize(r.MaxRequestBodySize)
		extProcServer.SetRequestBodyMemoryLimit(r.RequestBodyMemoryLimit)
		extProcServer.SetRequestBodyTimeout(r.RequestBodyTimeout)
		extProcServer.SetResponders(r.Responders)
		extProcServer.SetForwardInputControlHeaders(r.ForwardInputControlHeaders)
		if r.EvictChannelLookup != nil {
			extProcServer.SetEvictChannelLookup(r.EvictChannelLookup)
		}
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
		return runnable.GRPCServerOnListener("ext-proc", srv, lis).Start(ctx)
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

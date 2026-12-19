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

package server_test

import (
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"math/big"
	"net"
	"os"
	"path/filepath"
	"reflect"
	"sync"
	"testing"
	"time"

	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	envoyTypePb "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/spf13/pflag"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/manager"

	"github.com/llm-d/llm-d-router/pkg/common"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/controller"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
	"github.com/llm-d/llm-d-router/pkg/epp/server"
)

func TestRunnable(t *testing.T) {
	// Make sure AsRunnable() does not use leader election.
	runner := server.NewDefaultExtProcServerRunner().AsRunnable(logutil.NewTestLogger())
	r, ok := runner.(manager.LeaderElectionRunnable)
	if !ok {
		t.Fatal("runner is not LeaderElectionRunnable")
	}
	if r.NeedLeaderElection() {
		t.Error("runner returned NeedLeaderElection = true, expected false")
	}
}

func TestNewDefaultRunnerStaysV1Alpha2Staged(t *testing.T) {
	r := server.NewDefaultExtProcServerRunner()
	require.Equal(t, controller.NewDefaultControllerConfig(), r.ControllerCfg)
}

// writeCAFile writes a self-signed CA certificate to a temp file and returns its path.
func writeCAFile(t *testing.T) string {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	require.NoError(t, err)
	tmpl := &x509.Certificate{
		SerialNumber:          big.NewInt(1),
		Subject:               pkix.Name{CommonName: "test-ca"},
		IsCA:                  true,
		BasicConstraintsValid: true,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	require.NoError(t, err)
	path := filepath.Join(t.TempDir(), "ca.crt")
	require.NoError(t, os.WriteFile(path, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}), 0o600))
	return path
}

// stubDatastore and stubBands are non-nil placeholders: the factory only stores these
// dependencies, so an embedded nil interface is enough to make the field observably set.
type stubDatastore struct{ datastore.Datastore }
type stubBands struct {
	contracts.PriorityBandControlPlane
}

// TestNewExtProcServerRunnerPopulatesEveryField fails the day a field is added to
// ExtProcServerRunner without being wired through the constructor -- the drift that let
// a new Options flag reach only one of the two hand-written composite literals.
func TestNewExtProcServerRunnerPopulatesEveryField(t *testing.T) {
	// Fields the caller sets after construction, not the factory.
	callerSet := map[string]bool{"GrpcListener": true, "EvictChannelLookup": true, "Responders": true, "ForwardInputControlHeaders": true, "Engine": true, "serving": true}

	opts := server.NewOptions()
	// AddFlags registers the logging flag set that Complete() dereferences.
	opts.AddFlags(pflag.NewFlagSet("t", pflag.ContinueOnError))
	opts.GRPCPort, opts.CertPath = 19002, "/tmp/certs"
	opts.SecureServing, opts.HealthChecking, opts.EnableCertReload = true, true, true
	opts.EnableGRPCStreamMetrics, opts.EmitEndpointScores, opts.EnableToolCallingTelemetry = true, true, true
	opts.TLSMinVersion, opts.TLSCipherSuites = "VersionTLS13", []string{"TLS_AES_128_GCM_SHA256"}
	opts.TraceBaggageKeys = []string{"workload.id"}
	opts.ClientCAFile = writeCAFile(t)
	opts.RefreshPrometheusMetricsInterval, opts.MetricsStalenessThreshold = 7*time.Second, 11*time.Second
	opts.RequestBodyTimeout = 19 * time.Second
	require.NoError(t, opts.Complete()) // parses the TLS strings and the client CA into the unexported fields
	// Set after Complete(): the *Str flags are empty, so Complete() leaves these alone.
	opts.GRPCMaxRecvMsgSize, opts.GRPCMaxSendMsgSize, opts.MaxRequestBodySize = 4<<20, 5<<20, 6<<20
	opts.RequestBodyMemoryLimit = 128 << 20

	ds, sd := &stubDatastore{}, &fwkfcmocks.MockSaturationDetector{}
	director, registry, bands := &requestcontrol.Director{}, &parsing.ParserRegistry{}, &stubBands{}
	r := server.NewExtProcServerRunner(opts,
		common.GKNN{NamespacedName: types.NamespacedName{Name: "pool", Namespace: "ns"}},
		controller.NewControllerConfig(true), ds, director, registry, sd, bands)

	v := reflect.ValueOf(r).Elem() // not a copy: the runner holds an atomic.Bool
	fields := reflect.VisibleFields(v.Type())
	require.NotEmpty(t, fields) // never vacuous
	for _, f := range fields {
		// FieldByIndex, not Field(i): VisibleFields flattens promoted fields.
		if !callerSet[f.Name] && v.FieldByIndex(f.Index).IsZero() {
			t.Errorf("%s left zero by NewExtProcServerRunner", f.Name)
		}
	}

	// IsZero cannot see two fields wired to each other's source, so pin every field that
	// shares its type with another one: the three ints, the two uint16s, the two durations,
	// and each dependency. The bools cannot be told apart by value and are covered by
	// TestNewExtProcServerRunnerMapsEachBoolOption below.
	require.Equal(t, 4<<20, r.GRPCMaxRecvMsgSize)
	require.Equal(t, 5<<20, r.GRPCMaxSendMsgSize)
	require.Equal(t, 6<<20, r.MaxRequestBodySize)
	require.Equal(t, int64(128<<20), r.RequestBodyMemoryLimit)
	require.Equal(t, uint16(19002), r.GrpcPort)
	require.Equal(t, uint16(tls.VersionTLS13), r.TLSMinVersion)
	require.Equal(t, 7*time.Second, r.RefreshPrometheusMetricsInterval)
	require.Equal(t, 11*time.Second, r.MetricsStalenessThreshold)
	require.Equal(t, 19*time.Second, r.RequestBodyTimeout)
	require.Same(t, ds, r.Datastore)
	require.Same(t, director, r.Director)
	require.Same(t, registry, r.ParserRegistry)
	require.Same(t, sd, r.SaturationDetector)
	require.Same(t, bands, r.PriorityBandControlPlane)
}

// boolOptions pairs each boolean Options field the factory reads with the runner field it
// must land in.
var boolOptions = []struct {
	name string
	set  func(*server.Options, bool)
	get  func(*server.ExtProcServerRunner) bool
}{
	{"SecureServing",
		func(o *server.Options, v bool) { o.SecureServing = v },
		func(r *server.ExtProcServerRunner) bool { return r.SecureServing }},
	{"HealthChecking",
		func(o *server.Options, v bool) { o.HealthChecking = v },
		func(r *server.ExtProcServerRunner) bool { return r.HealthChecking }},
	{"EnableCertReload",
		func(o *server.Options, v bool) { o.EnableCertReload = v },
		func(r *server.ExtProcServerRunner) bool { return r.EnableCertReload }},
	{"EnableGRPCStreamMetrics",
		func(o *server.Options, v bool) { o.EnableGRPCStreamMetrics = v },
		func(r *server.ExtProcServerRunner) bool { return r.EnableGRPCStreamMetrics }},
	{"EmitEndpointScores",
		func(o *server.Options, v bool) { o.EmitEndpointScores = v },
		func(r *server.ExtProcServerRunner) bool { return r.EmitEndpointScores }},
	{"EnableToolCallingTelemetry",
		func(o *server.Options, v bool) { o.EnableToolCallingTelemetry = v },
		func(r *server.ExtProcServerRunner) bool { return r.EnableToolCallingTelemetry }},
}

// TestNewExtProcServerRunnerMapsEachBoolOption sets one boolean option at a time and
// asserts exactly one runner field follows. Every bool holding the same value cannot
// distinguish a swapped pair, which is the wiring mistake the all-true sweep above misses.
func TestNewExtProcServerRunnerMapsEachBoolOption(t *testing.T) {
	for _, tc := range boolOptions {
		t.Run(tc.name, func(t *testing.T) {
			opts := server.NewOptions()
			for _, o := range boolOptions {
				o.set(opts, false) // NewOptions defaults SecureServing to true
			}
			tc.set(opts, true)

			r := server.NewExtProcServerRunner(opts, common.GKNN{},
				controller.NewControllerConfig(true), nil, nil, nil, nil, nil)

			for _, o := range boolOptions {
				require.Equal(t, o.name == tc.name, o.get(r), "runner field %s", o.name)
			}
		})
	}
}

type refreshingDatastore struct {
	datastore.Datastore
	once      sync.Once
	refreshed chan struct{}
}

func (d *refreshingDatastore) PoolGet() (*datalayer.EndpointPool, error) {
	d.once.Do(func() { close(d.refreshed) })
	return d.Datastore.PoolGet()
}

func TestExtProcServerRunnerUsesEngine(t *testing.T) {
	t.Cleanup(func() { metrics.SetRequestBodyBufferedBytesProvider(nil) })

	lis, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	defer func() { _ = lis.Close() }()

	refreshed := make(chan struct{})
	eng := engine.NewWithDependencies(engine.Dependencies{
		Config: engine.Config{
			RequestBodyMemoryLimit:           128,
			RefreshPrometheusMetricsInterval: 5 * time.Millisecond,
			MetricsStalenessThreshold:        time.Second,
		},
		Datastore: &refreshingDatastore{
			Datastore: datastore.NewDatastore(t.Context(), nil),
			refreshed: refreshed,
		},
		Logger: logutil.NewTestLogger(),
	})
	require.True(t, eng.RequestBodyBudget().TryReserve(128))
	defer eng.RequestBodyBudget().Release(128)

	r := server.NewDefaultExtProcServerRunner()
	r.SecureServing = false
	r.GrpcListener = lis
	r.ControllerCfg = controller.NewControllerConfig(false)
	// Fallback construction would reject a 2-byte body with 413 instead of 429 from eng's exhausted budget.
	r.MaxRequestBodySize = 1
	r.Engine = eng

	require.NoError(t, r.SetupWithManager(nil))

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	done := make(chan error, 1)
	go func() {
		done <- r.AsRunnable(logutil.NewTestLogger()).Start(ctx)
	}()

	require.Eventually(t, r.Serving, 5*time.Second, 5*time.Millisecond)
	select {
	case <-refreshed:
	case err := <-done:
		t.Fatalf("runner exited before starting engine metrics loop: %v", err)
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for engine metrics refresh")
	}

	conn, err := grpc.NewClient(lis.Addr().String(), grpc.WithTransportCredentials(insecure.NewCredentials()))
	require.NoError(t, err)
	defer func() { _ = conn.Close() }()

	streamCtx, cancelStream := context.WithTimeout(ctx, 5*time.Second)
	defer cancelStream()
	stream, err := extProcPb.NewExternalProcessorClient(conn).Process(streamCtx)
	require.NoError(t, err)
	require.NoError(t, stream.Send(&extProcPb.ProcessingRequest{
		Request: &extProcPb.ProcessingRequest_RequestHeaders{
			RequestHeaders: &extProcPb.HttpHeaders{
				Headers: &configPb.HeaderMap{
					Headers: []*configPb.HeaderValue{
						{Key: ":method", RawValue: []byte("POST")},
						{Key: ":path", RawValue: []byte(reqcommon.PathCompletions)},
						{Key: "content-length", RawValue: []byte("2")},
					},
				},
				EndOfStream: false,
			},
		},
	}))
	resp, err := stream.Recv()
	require.NoError(t, err)
	require.Equal(t, envoyTypePb.StatusCode_TooManyRequests, resp.GetImmediateResponse().GetStatus().GetCode())

	cancelStream()
	cancel()
	require.NoError(t, <-done)
	require.False(t, r.Serving())
}

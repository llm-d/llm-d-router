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
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/meta"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/client-go/rest"
	ctrl "sigs.k8s.io/controller-runtime"

	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
	fwknet "github.com/llm-d/llm-d-router/test/framework/net"
)

// TestSetup_MetricsServerUsesBindAddress checks the controller-runtime metrics
// server is configured with --metrics-bind-address, not only --metrics-port.
func TestSetup_MetricsServerUsesBindAddress(t *testing.T) {
	ctx := t.Context()
	opts := runserver.NewOptions()
	opts.PoolName = testPoolName
	opts.PoolNamespace = "test-ns"
	opts.EndpointSelector = labels.Everything()
	opts.EndpointTargetPorts = []int{8000}
	opts.SecureServing = false
	opts.GRPCHealthPort = 0
	opts.MetricsBindAddress = "127.0.0.1"
	opts.MetricsPort = 9090
	opts.ConfigText = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: random-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: random-picker
`

	r := NewRunner()
	servingCtx, cancelServing := context.WithCancel(context.WithoutCancel(ctx))
	r.cancelServing = cancelServing
	t.Cleanup(r.stopServing)
	mapper := meta.NewDefaultRESTMapper([]schema.GroupVersion{corev1.SchemeGroupVersion})
	mapper.Add(corev1.SchemeGroupVersion.WithKind("Pod"), meta.RESTScopeNamespace)
	var bindAddress string
	_, ds, err := r.setup(ctx, servingCtx, &rest.Config{Host: "http://127.0.0.1"}, opts, []func(*ctrl.Options){
		func(o *ctrl.Options) {
			bindAddress = o.Metrics.BindAddress
			skipNameValidation := true
			o.Controller.SkipNameValidation = &skipNameValidation
			o.Metrics.BindAddress = "0"
			o.MapperProvider = func(*rest.Config, *http.Client) (meta.RESTMapper, error) {
				return mapper, nil
			}
		},
	})
	require.NoError(t, err)
	t.Cleanup(ds.Clear)

	assert.Equal(t, "127.0.0.1:9090", bindAddress)
}

// TestRunWithFileDiscovery_MetricsServerUsesBindAddress checks the standalone
// metrics server listens on --metrics-bind-address. 192.0.2.1 (TEST-NET-1) is
// not assigned to the host, so binding it fails with an error naming it; a
// wildcard bind would succeed instead.
func TestRunWithFileDiscovery_MetricsServerUsesBindAddress(t *testing.T) {
	endpointsPath := filepath.Join(t.TempDir(), "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpointsPath, []byte("endpoints: []\n"), 0o644))

	grpcListener, err := fwknet.ReserveListener()
	require.NoError(t, err)
	defer grpcListener.Close()
	healthListener, err := fwknet.ReserveListener()
	require.NoError(t, err)
	defer healthListener.Close()

	opts := runserver.NewOptions()
	opts.GRPCPort = uint16(grpcListener.Addr().(*net.TCPAddr).Port)         //#nosec -- port is an OS-assigned ephemeral TCP port, always <= 65535
	opts.GRPCHealthPort = uint16(healthListener.Addr().(*net.TCPAddr).Port) //#nosec -- port is an OS-assigned ephemeral TCP port, always <= 65535
	opts.MetricsBindAddress = "192.0.2.1"
	opts.MetricsPort = 0
	opts.SecureServing = false
	opts.HealthChecking = true
	opts.PoolName = testPoolName
	opts.PoolNamespace = "test-ns"
	opts.ConfigText = fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - name: file-discovery
    type: file-discovery
    parameters:
      path: %q
      watchFile: false
  - name: random-picker
    type: random-picker
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: random-picker
dataLayer:
  discovery:
    endpoints:
      pluginRef: file-discovery
`, endpointsPath)

	r := NewRunner()
	r.grpcListener = grpcListener
	r.healthListener = healthListener
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)

	runErr := make(chan error, 1)
	go func() { runErr <- r.runWithFileDiscovery(ctx, opts, rawConfig) }()

	select {
	case err := <-runErr:
		require.ErrorContains(t, err, "metrics server: listen tcp 192.0.2.1:0")
	case <-time.After(10 * time.Second):
		t.Fatal("metrics server did not try to bind --metrics-bind-address")
	}
}

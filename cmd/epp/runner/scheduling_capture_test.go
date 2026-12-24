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
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/require"
	ctrl "sigs.k8s.io/controller-runtime"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

// TestSetup_SchedulingCaptureRecordsRequest checks the wiring behind
// --enable-scheduling-capture: a capture started on the metrics server records
// the decisions of the engine that serves requests.
func TestSetup_SchedulingCaptureRecordsRequest(t *testing.T) {
	ctx := t.Context()
	server, _ := newDrainTestBackend(t, &atomic.Bool{})
	opts := newDrainTestOptions(server)
	opts.FeatureGates = []string{"flowControl=false"}
	opts.EnableSchedulingCapture = true
	handlers := map[string]http.Handler{}
	r, _, _ := setupDrainTestRunnerWithManager(ctx, t, opts, func(o *ctrl.Options) {
		o.Metrics.BindAddress = "127.0.0.1:0"
		o.Metrics.ExtraHandlers = handlers
	})
	call := func(method, path string) string {
		t.Helper()
		require.Contains(t, handlers, path)
		rec := httptest.NewRecorder()
		handlers[path].ServeHTTP(rec, httptest.NewRequest(method, path, nil))
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
		return rec.Body.String()
	}

	call(http.MethodPost, runserver.SchedulingCaptureStartPath)
	session := r.serverRunner.Engine.NewSession(ctx)
	_, err := session.OnRequestHeaders(ctx, engine.RequestHeadersInput{
		Method:  http.MethodPost,
		Path:    reqcommon.PathCompletions,
		Headers: map[string]string{":method": http.MethodPost, ":path": reqcommon.PathCompletions, "content-type": "application/json"},
		HasBody: true,
	})
	require.NoError(t, err)
	_, err = session.OnRequestBody(ctx, []byte(`{"model":"m","prompt":"p"}`), nil)
	require.NoError(t, err)
	session.Close(ctx)
	call(http.MethodPost, runserver.SchedulingCaptureStopPath)

	records := call(http.MethodGet, runserver.SchedulingCaptureRecordsPath)
	require.Equal(t, 1, strings.Count(records, "\n"), records)
	require.Contains(t, records, `"endpoint":"test-ns/model-server"`)
}

// TestRunWithFileDiscovery_RejectsSchedulingCapture checks that
// --enable-scheduling-capture stops startup on the file-discovery path, whose
// metrics server has no authentication, instead of serving the endpoints.
func TestRunWithFileDiscovery_RejectsSchedulingCapture(t *testing.T) {
	endpointsPath := filepath.Join(t.TempDir(), "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpointsPath, []byte("endpoints: []\n"), 0o600))

	opts := runserver.NewOptions()
	opts.EnableSchedulingCapture = true
	opts.ConfigText = fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - name: file-discovery
    type: file-discovery
    parameters:
      path: %q
      watchFile: false
dataLayer:
  injectDefaults: false
  discovery:
    endpoints:
      pluginRef: file-discovery
`, endpointsPath)

	r := NewRunner()
	rawConfig, err := r.parseConfigurationPhaseOne(t.Context(), opts)
	require.NoError(t, err)

	err = r.runWithFileDiscovery(t.Context(), opts, rawConfig)
	require.ErrorContains(t, err, `flag "enable-scheduling-capture" is not supported in file-discovery mode`)
}

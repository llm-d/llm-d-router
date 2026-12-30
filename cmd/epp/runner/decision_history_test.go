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
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/spf13/pflag"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwknet "github.com/llm-d/llm-d-router/test/framework/net"
)

func TestSetup_RecordsFirstDecisionWithoutConfigWatch(t *testing.T) {
	server, _ := newDrainTestBackend(t, &atomic.Bool{})
	opts := newDrainTestOptions(server)
	fs := pflag.NewFlagSet(t.Name(), pflag.ContinueOnError)
	opts.AddFlags(fs)
	require.NoError(t, fs.Parse(nil))
	opts.SchedulingDecisionsHistory = 10
	opts.SchedulingDecisionsTopEndpoints = 2
	opts.WatchConfigFile = false
	opts.PoolName = ""
	t.Setenv("POD_NAME", "test-pool-0")
	opts.ConfigText = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: random-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: random-picker
`
	require.NoError(t, opts.Validate())

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	r, ep := setupDrainTestRunner(ctx, t, opts)
	require.Eventually(t, func() bool {
		return !ep.GetMetrics().UpdateTime.IsZero()
	}, time.Second, opts.RefreshMetricsInterval)

	lis, err := fwknet.ReserveListener()
	require.NoError(t, err)
	t.Cleanup(func() { _ = lis.Close() })
	_, done := startDrainTestServer(ctx, t, r, lis, 0)
	stream, res := sendDrainTestRequest(t, lis, "first-decision-no-watch")
	requireDrainTestRoute(t, stream, res, server)
	require.NoError(t, stream.CloseSend())

	handler := r.serverRunner.Engine.AdminHandlers()[engine.SchedulingDecisionsDebugPath]
	require.NotNil(t, handler)
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, engine.SchedulingDecisionsDebugPath, nil))
	require.Equal(t, http.StatusOK, rec.Code)

	var payload struct {
		Decisions []struct {
			TargetEndpoint string `json:"targetEndpoint"`
		} `json:"decisions"`
	}
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &payload))
	require.Len(t, payload.Decisions, 1)
	require.Equal(t, "test-ns/model-server", payload.Decisions[0].TargetEndpoint)

	cancel()
	require.NoError(t, <-done)
}

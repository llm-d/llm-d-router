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
	"io"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	extproc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	envoytype "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	fwkepp "github.com/llm-d/llm-d-router/test/framework/epp"
	fwknet "github.com/llm-d/llm-d-router/test/framework/net"
)

func TestPriorityClassFileDiscovery(t *testing.T) {
	for _, mode := range []string{"legacy", "queued"} {
		t.Run(mode, func(t *testing.T) {
			var saturated atomic.Bool
			saturated.Store(true)
			model, modelScrapes := newDrainTestBackend(t, &saturated)
			opts := newDrainTestOptions(model)
			discoveryPlugin, discoveryConfig := drainTestFileDiscoveryConfig(t, model)
			var gates, flowControl string
			if mode == "queued" {
				gates = "featureGates:\n- flowControl\n"
				flowControl = "flowControl:\n  maxRequests: 1\n"
			}
			opts.ConfigText = fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
%splugins:
%s- type: random-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: random-picker
dataLayer:
%s%s`, gates, discoveryPlugin, discoveryConfig, flowControl)
			metricsPort, err := fwknet.GetFreePort()
			require.NoError(t, err)
			opts.MetricsBindAddress = "127.0.0.1"
			opts.MetricsPort = uint16(metricsPort) //#nosec -- OS-assigned ephemeral TCP port
			listener, err := fwknet.ReserveListener()
			require.NoError(t, err)
			t.Cleanup(func() { _ = listener.Close() })
			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
			defer cancel()
			_, stopped := startFileDiscoveryDrainTest(ctx, t, opts, listener)

			client, err := grpc.NewClient(listener.Addr().String(), grpc.WithTransportCredentials(insecure.NewCredentials()))
			require.NoError(t, err)
			t.Cleanup(func() { _ = client.Close() })
			epp := extproc.NewExternalProcessorClient(client)
			tenant := "priority-class-file-discovery-" + mode
			metricsURL := "http://" + opts.MetricsAddr() + "/metrics"
			httpClient := &http.Client{Timeout: time.Second}
			t.Cleanup(httpClient.CloseIdleConnections)

			require.Eventually(t, func() bool { return modelScrapes.Load() >= 2 }, 3*time.Second, opts.RefreshMetricsInterval)
			sheddable := sendPriorityClassWireRequest(ctx, t, epp, tenant, metadata.PriorityClassSheddable)
			var critical extproc.ExternalProcessor_ProcessClient
			if mode == "queued" {
				// Observe the shared queue at capacity before submitting critical
				// work. Only the sheddable stream can release that queue slot.
				require.Eventually(t, func() bool {
					return strings.Contains(readPriorityClassMetrics(ctx, httpClient, metricsURL),
						`llm_d_epp_flow_control_global_capacity_utilization_requests{inference_pool="test-pool"} 1`)
				}, 3*time.Second, 20*time.Millisecond)
				critical = sendPriorityClassWireRequest(ctx, t, epp, tenant, metadata.PriorityClassCritical)
			}
			dropped, err := sheddable.Recv()
			require.NoError(t, err)
			require.Equal(t, envoytype.StatusCode_TooManyRequests, dropped.GetImmediateResponse().GetStatus().GetCode())
			responseHeaders := map[string]string{}
			for _, header := range dropped.GetImmediateResponse().GetHeaders().GetSetHeaders() {
				responseHeaders[header.GetHeader().GetKey()] = string(header.GetHeader().GetRawValue())
			}
			require.Equal(t, string(errcommon.RequestDroppedReasonSaturated), responseHeaders[errcommon.RequestDroppedReasonHeaderKey])
			require.Equal(t, metadata.PriorityClassSheddable, responseHeaders[errcommon.RequestDroppedPriorityClassHeaderKey])

			saturated.Store(false)
			lastScrape := modelScrapes.Load()
			require.Eventually(t, func() bool { return modelScrapes.Load() >= lastScrape+2 }, 3*time.Second, opts.RefreshMetricsInterval)
			if critical != nil {
				requirePriorityClassWireRoute(t, critical)
			}
			requirePriorityClassWireRoute(t, sendPriorityClassWireRequest(ctx, t, epp, tenant, metadata.PriorityClassSheddable))
			requirePriorityClassWireRoute(t, sendPriorityClassWireRequest(ctx, t, epp, tenant, "medium"))

			scrape := readPriorityClassMetrics(ctx, httpClient, metricsURL)
			require.Contains(t, scrape, fmt.Sprintf(`llm_d_epp_requests_total{fairness_id=%q,priority_class="sheddable"}`, tenant))
			require.Contains(t, scrape, fmt.Sprintf(`llm_d_epp_priority_class_shed_total{fairness_id=%q,priority_class="sheddable"}`, tenant))
			require.Contains(t, scrape, `llm_d_epp_priority_class_unknown_total{reason="invalid"}`)

			cancel()
			if err := waitErr(t, stopped); err != nil {
				require.ErrorIs(t, err, context.Canceled)
			}
		})
	}
}

func sendPriorityClassWireRequest(ctx context.Context, t *testing.T, epp extproc.ExternalProcessorClient, tenant, class string) extproc.ExternalProcessor_ProcessClient {
	t.Helper()
	stream, err := epp.Process(ctx)
	require.NoError(t, err)
	t.Cleanup(func() { _ = stream.CloseSend() })
	for _, request := range fwkepp.ReqRaw(map[string]string{
		":path":                    "/v1/completions",
		"content-type":             "application/json",
		metadata.FlowFairnessIDKey: tenant,
		metadata.PriorityClassKey:  class,
	}, `{"model":"test-model","prompt":"hello"}`) {
		require.NoError(t, stream.Send(request))
	}
	return stream
}

func requirePriorityClassWireRoute(t *testing.T, stream extproc.ExternalProcessor_ProcessClient) {
	t.Helper()
	headers, err := stream.Recv()
	require.NoError(t, err)
	require.NotNil(t, headers.GetRequestHeaders(), "expected route headers, got %v", headers)
	body, err := stream.Recv()
	require.NoError(t, err)
	require.NotNil(t, body.GetRequestBody())
	require.NoError(t, stream.CloseSend())
}

func readPriorityClassMetrics(ctx context.Context, client *http.Client, url string) string {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return ""
	}
	resp, err := client.Do(req)
	if err != nil {
		return ""
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil || resp.StatusCode != http.StatusOK {
		return ""
	}
	return string(body)
}

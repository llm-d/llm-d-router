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
	"fmt"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/rest"
	metricsserver "sigs.k8s.io/controller-runtime/pkg/metrics/server"

	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/sessionstate"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentidentity"
	fwknet "github.com/llm-d/llm-d-router/test/framework/net"
)

func seedRunnerSession(ctx context.Context, t *testing.T, sessionID string, complete bool) (fwkplugin.Handle, *sessionstate.Producer) {
	t.Helper()
	handle := fwkplugin.NewEppHandle(ctx, nil)
	plg, err := sessionstate.Factory(
		sessionstate.SessionStateProducerType,
		fwkplugin.StrictDecoder(json.RawMessage(`{"evictionTtlSeconds":0,"summaryRefreshSeconds":0}`)),
		handle,
	)
	require.NoError(t, err)
	producer := plg.(*sessionstate.Producer)
	handle.AddPlugin(sessionstate.SessionStateProducerType, producer)

	req := &fwksched.InferenceRequest{
		RequestID:        "req-1",
		RequestSizeBytes: 256,
	}
	req.PutAttribute(agentidentity.AgentIdentityKey, sessionID)
	require.NoError(t, producer.RequestHeader(ctx, req))
	ep := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		ID: types.NamespacedName{Namespace: "default", Name: "pod-a"},
	}, fwkdl.NewMetrics(), fwkdl.NewAttributes())
	require.NoError(t, producer.PreRequest(ctx, req, &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{ep}},
		},
	}))
	if complete {
		producer.ResponseBody(ctx, req, &fwkrh.Response{
			EndOfStream:      true,
			TerminationCause: fwkrh.TerminationCauseNatural,
			Usage:            fwkrequest.Usage{PromptTokens: 60, CompletionTokens: 20, TotalTokens: 80},
		}, ep.GetMetadata())
	}
	return handle, producer
}

// TestServeMetrics_SessionsAPIOptIn verifies the sessions API is disabled by
// default on the standalone metrics server and serves GET/POST when enabled.
func TestServeMetrics_SessionsAPIOptIn(t *testing.T) {
	tests := []struct {
		name       string
		enabled    bool
		wantStatus int
	}{
		{name: "disabled by default", enabled: false, wantStatus: http.StatusNotFound},
		{name: "enabled", enabled: true, wantStatus: http.StatusOK},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			handle, producer := seedRunnerSession(ctx, t, "sess-1", true)
			var sessionsAPI http.Handler
			if tc.enabled {
				sessionsAPI = engine.NewSessionsAPIHandler(handle)
			}
			port, err := fwknet.GetFreePort()
			require.NoError(t, err)
			errCh := make(chan error, 1)
			go func() { errCh <- serveMetrics(ctx, fmt.Sprintf(":%d", port), false, handle, nil, sessionsAPI) }() //#nosec -- port is an OS-assigned ephemeral TCP port, always <= 65535

			base := fmt.Sprintf("http://127.0.0.1:%d", port)
			client := &http.Client{Timeout: 2 * time.Second}
			var status int
			require.Eventually(t, func() bool {
				resp, err := client.Get(base + "/v1/sessions/sess-1")
				if err != nil {
					return false
				}
				defer resp.Body.Close()
				status = resp.StatusCode
				return true
			}, 2*time.Second, 20*time.Millisecond, "metrics server should accept connections")
			assert.Equal(t, tc.wantStatus, status)

			if tc.enabled {
				// Archive succeeds and commits state change.
				resp, err := client.Post(base+"/v1/sessions/sess-1:archive", "application/json", nil)
				require.NoError(t, err)
				resp.Body.Close()
				assert.Equal(t, http.StatusOK, resp.StatusCode)

				st, exists := producer.Lookup("sess-1")
				require.True(t, exists)
				assert.Equal(t, sessionstate.LifecycleStatusArchived, st.Status)

				// Repeating archive returns 409 Conflict.
				conflictResp, err := client.Post(base+"/v1/sessions/sess-1:archive", "application/json", nil)
				require.NoError(t, err)
				conflictResp.Body.Close()
				assert.Equal(t, http.StatusConflict, conflictResp.StatusCode)
			}

			cancel()
			require.NoError(t, <-errCh)
		})
	}
}

// TestSessionsAPI_AuthParityWithEndpointsAPI verifies that the sessions API
// mounts on controller-runtime's metrics server under the exact same
// authentication and authorization filter as /v1/endpoints.
func TestSessionsAPI_AuthParityWithEndpointsAPI(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	handle, producer := seedRunnerSession(ctx, t, "sess-auth", true)
	ds := datastore.NewDatastore(ctx, nil)

	// 1. Real metrics-endpoint-auth filter rejects unauthenticated requests to
	// both /v1/endpoints and /v1/sessions/* with identical 401 Unauthorized.
	optsAuth := newMetricsServerOptions(":0", true)
	optsAuth.ExtraHandlers = map[string]http.Handler{
		engine.EndpointsAPIPath: engine.NewEndpointsAPIHandler(ds, func() bool { return true }),
		engine.SessionsAPIPath:  engine.NewSessionsAPIHandler(handle),
	}
	authAddr := startMetricsServer(t, optsAuth)

	client := &http.Client{Timeout: 2 * time.Second}
	endpointsResp, err := client.Get("http://" + authAddr + engine.EndpointsAPIPath)
	require.NoError(t, err)
	endpointsResp.Body.Close()

	sessionsGetResp, err := client.Get("http://" + authAddr + "/v1/sessions/sess-auth")
	require.NoError(t, err)
	sessionsGetResp.Body.Close()

	sessionsPostResp, err := client.Post("http://"+authAddr+"/v1/sessions/sess-auth:archive", "application/json", nil)
	require.NoError(t, err)
	sessionsPostResp.Body.Close()

	assert.Equal(t, http.StatusUnauthorized, endpointsResp.StatusCode)
	assert.Equal(t, endpointsResp.StatusCode, sessionsGetResp.StatusCode)
	assert.Equal(t, endpointsResp.StatusCode, sessionsPostResp.StatusCode)

	// Session state must remain unmutated after rejected POST.
	st, exists := producer.Lookup("sess-auth")
	require.True(t, exists)
	assert.Equal(t, sessionstate.LifecycleStatusIdle, st.Status)

	// 2. Bearer-enforcing filter parity: unauthenticated requests return 401,
	// authorized requests succeed, and CAS conflicts return 409.
	optsBearer := newMetricsServerOptions(":0", true)
	optsBearer.FilterProvider = func(*rest.Config, *http.Client) (metricsserver.Filter, error) {
		return func(_ logr.Logger, next http.Handler) (http.Handler, error) {
			return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Header.Get("Authorization") != "Bearer valid-token" {
					http.Error(w, "unauthorized", http.StatusUnauthorized)
					return
				}
				next.ServeHTTP(w, r)
			}), nil
		}, nil
	}
	optsBearer.ExtraHandlers = map[string]http.Handler{
		engine.EndpointsAPIPath: engine.NewEndpointsAPIHandler(ds, func() bool { return true }),
		engine.SessionsAPIPath:  engine.NewSessionsAPIHandler(handle),
	}
	bearerAddr := startMetricsServer(t, optsBearer)

	// Missing and invalid bearer tokens are rejected with 401 on both /v1/endpoints and /v1/sessions/*.
	unauthEndpointsResp, err := client.Get("http://" + bearerAddr + engine.EndpointsAPIPath)
	require.NoError(t, err)
	unauthEndpointsResp.Body.Close()
	assert.Equal(t, http.StatusUnauthorized, unauthEndpointsResp.StatusCode)

	unauthSessionResp, err := client.Get("http://" + bearerAddr + "/v1/sessions/sess-auth")
	require.NoError(t, err)
	unauthSessionResp.Body.Close()
	assert.Equal(t, http.StatusUnauthorized, unauthSessionResp.StatusCode)

	badTokenReq, err := http.NewRequestWithContext(ctx, http.MethodPost,
		"http://"+bearerAddr+"/v1/sessions/sess-auth:transition",
		strings.NewReader(`{"expectedStatus":"idle","newStatus":"archived","reason":"HarnessArchived"}`))
	require.NoError(t, err)
	badTokenReq.Header.Set("Authorization", "Bearer wrong-token")
	badTokenResp, err := client.Do(badTokenReq)
	require.NoError(t, err)
	badTokenResp.Body.Close()
	assert.Equal(t, http.StatusUnauthorized, badTokenResp.StatusCode)

	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		"http://"+bearerAddr+"/v1/sessions/sess-auth:transition",
		strings.NewReader(`{"expectedStatus":"idle","newStatus":"archived","reason":"HarnessArchived"}`))
	require.NoError(t, err)
	req.Header.Set("Authorization", "Bearer valid-token")
	resp, err := client.Do(req)
	require.NoError(t, err)
	resp.Body.Close()
	assert.Equal(t, http.StatusOK, resp.StatusCode)

	st, exists = producer.Lookup("sess-auth")
	require.True(t, exists)
	assert.Equal(t, sessionstate.LifecycleStatusArchived, st.Status)

	// Repeating the transition through the authenticated server returns 409 Conflict.
	conflictReq, err := http.NewRequestWithContext(ctx, http.MethodPost,
		"http://"+bearerAddr+"/v1/sessions/sess-auth:transition",
		strings.NewReader(`{"expectedStatus":"idle","newStatus":"archived","reason":"HarnessArchived"}`))
	require.NoError(t, err)
	conflictReq.Header.Set("Authorization", "Bearer valid-token")
	conflictResp, err := client.Do(conflictReq)
	require.NoError(t, err)
	defer conflictResp.Body.Close()
	assert.Equal(t, http.StatusConflict, conflictResp.StatusCode)

	var conflictBody struct {
		Error   string `json:"error"`
		Session struct {
			Status sessionstate.LifecycleStatus `json:"status"`
		} `json:"session"`
	}
	require.NoError(t, json.NewDecoder(conflictResp.Body).Decode(&conflictBody))
	assert.NotEmpty(t, conflictBody.Error)
	assert.Equal(t, sessionstate.LifecycleStatusArchived, conflictBody.Session.Status)
}

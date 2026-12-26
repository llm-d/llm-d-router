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

package engine

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/sessionstate"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentidentity"
)

func newSessionsAPITestFixture(t *testing.T) (fwkplugin.Handle, *sessionstate.Producer) {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	handle := fwkplugin.NewEppHandle(ctx, nil)
	plg, err := sessionstate.Factory(
		sessionstate.SessionStateProducerType,
		fwkplugin.StrictDecoder(json.RawMessage(`{"evictionTtlSeconds":0,"summaryRefreshSeconds":0}`)),
		handle,
	)
	require.NoError(t, err)
	producer, ok := plg.(*sessionstate.Producer)
	require.True(t, ok)
	handle.AddPlugin(sessionstate.SessionStateProducerType, producer)
	return handle, producer
}

func driveSessionTurn(
	t *testing.T,
	p *sessionstate.Producer,
	sessionID, reqID, endpointName string,
	complete bool,
	hasToolCalls bool,
) {
	t.Helper()
	req := &fwksched.InferenceRequest{
		RequestID:        reqID,
		RequestSizeBytes: 400,
	}
	req.PutAttribute(agentidentity.AgentIdentityKey, sessionID)
	require.NoError(t, p.RequestHeader(context.Background(), req))

	ep := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		ID: types.NamespacedName{Namespace: "default", Name: endpointName},
	}, fwkdl.NewMetrics(), fwkdl.NewAttributes())
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{ep}},
		},
	}
	require.NoError(t, p.PreRequest(context.Background(), req, res))
	if !complete {
		return
	}
	p.ResponseBody(context.Background(), req, &fwkrh.Response{
		EndOfStream:      true,
		TerminationCause: fwkrh.TerminationCauseNatural,
		HasToolCalls:     hasToolCalls,
		Usage: fwkrequest.Usage{
			PromptTokens:     100,
			CompletionTokens: 20,
			TotalTokens:      120,
		},
	}, ep.GetMetadata())
}

func TestSessionsAPI_GET(t *testing.T) {
	t.Parallel()

	handle, producer := newSessionsAPITestFixture(t)
	driveSessionTurn(t, producer, "sess-1", "req-1", "pod-a", true, true)
	driveSessionTurn(t, producer, "sess-2", "req-2", "pod-b", true, false)
	driveSessionTurn(t, producer, "sess/1", "req-4", "pod-a", true, false)
	driveSessionTurn(t, producer, "urn:sess:1", "req-5", "pod-a", true, false)
	driveSessionTurn(t, producer, "sess:archive", "req-6", "pod-a", true, false)

	handler := NewSessionsAPIHandler(handle)

	t.Run("GET returns the addressed session only", func(t *testing.T) {
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/sessions/sess-1", nil))
		require.Equal(t, http.StatusOK, rec.Code)
		assert.Equal(t, "application/json", rec.Header().Get("Content-Type"))

		var got sessionAPIResponse
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &got))
		assert.Equal(t, "sess-1", got.SessionID)
		assert.Equal(t, sessionstate.LifecycleStatusActing, got.Status)
		assert.Equal(t, "default/pod-a", got.Endpoint)
		assert.Equal(t, []string{"default/pod-a"}, got.VisitedEndpoints)
		assert.Equal(t, int64(120), got.ContextTokens)
		assert.NotNil(t, got.LastResponseAt)

		recB := httptest.NewRecorder()
		handler.ServeHTTP(recB, httptest.NewRequest(http.MethodGet, "/v1/sessions/sess-2", nil))
		require.Equal(t, http.StatusOK, recB.Code)
		var gotB sessionAPIResponse
		require.NoError(t, json.Unmarshal(recB.Body.Bytes(), &gotB))
		assert.Equal(t, "sess-2", gotB.SessionID)
		assert.Equal(t, sessionstate.LifecycleStatusIdle, gotB.Status)
		assert.Equal(t, "default/pod-b", gotB.Endpoint)
	})

	t.Run("percent-encoded slashes and colons on GET", func(t *testing.T) {
		recSlash := httptest.NewRecorder()
		handler.ServeHTTP(recSlash, httptest.NewRequest(http.MethodGet, "/v1/sessions/sess%2F1", nil))
		require.Equal(t, http.StatusOK, recSlash.Code)
		var gotSlash sessionAPIResponse
		require.NoError(t, json.Unmarshal(recSlash.Body.Bytes(), &gotSlash))
		assert.Equal(t, "sess/1", gotSlash.SessionID)

		recLiteralColon := httptest.NewRecorder()
		handler.ServeHTTP(recLiteralColon, httptest.NewRequest(http.MethodGet, "/v1/sessions/urn:sess:1", nil))
		require.Equal(t, http.StatusOK, recLiteralColon.Code)
		var gotColon sessionAPIResponse
		require.NoError(t, json.Unmarshal(recLiteralColon.Body.Bytes(), &gotColon))
		assert.Equal(t, "urn:sess:1", gotColon.SessionID)

		recEscapedColon := httptest.NewRecorder()
		handler.ServeHTTP(recEscapedColon, httptest.NewRequest(http.MethodGet, "/v1/sessions/sess%3Aarchive", nil))
		require.Equal(t, http.StatusOK, recEscapedColon.Code)
		var gotEscaped sessionAPIResponse
		require.NoError(t, json.Unmarshal(recEscapedColon.Body.Bytes(), &gotEscaped))
		assert.Equal(t, "sess:archive", gotEscaped.SessionID)
	})

	t.Run("missing session and malformed paths return 404", func(t *testing.T) {
		for _, path := range []string{
			"/v1/sessions/missing",
			"/v1/sessions/",
			"/v1/sessions/a/b",
			"/v1/sessions//sess-1",
			"/v1/sessions/%20",
		} {
			rec := httptest.NewRecorder()
			handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, path, nil))
			assert.Equal(t, http.StatusNotFound, rec.Code, "path %s", path)
		}

		// Invalid percent escape (%ZZ) returns 404 without panicking.
		recInvalid := httptest.NewRecorder()
		reqInvalid := &http.Request{
			Method: http.MethodGet,
			URL:    &url.URL{Path: "/v1/sessions/%ZZ", RawPath: "/v1/sessions/%ZZ"},
		}
		handler.ServeHTTP(recInvalid, reqInvalid)
		assert.Equal(t, http.StatusNotFound, recInvalid.Code)
	})

	t.Run("non-GET on base resource returns 405", func(t *testing.T) {
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/sessions/sess-1", nil))
		assert.Equal(t, http.StatusMethodNotAllowed, rec.Code)
		assert.Equal(t, http.MethodGet, rec.Header().Get("Allow"))
	})

	t.Run("missing session producer returns 503", func(t *testing.T) {
		emptyHandle := fwkplugin.NewEppHandle(context.Background(), nil)
		rec := httptest.NewRecorder()
		NewSessionsAPIHandler(emptyHandle).ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/sessions/sess-1", nil))
		assert.Equal(t, http.StatusServiceUnavailable, rec.Code)
	})
}

func TestSessionsAPI_Archive(t *testing.T) {
	t.Parallel()

	handle, producer := newSessionsAPITestFixture(t)
	driveSessionTurn(t, producer, "sess-idle", "req-1", "pod-a", true, false)
	driveSessionTurn(t, producer, "sess-idle-other", "req-2", "pod-a", true, false)
	driveSessionTurn(t, producer, "sess-running", "req-3", "pod-a", false, false)
	driveSessionTurn(t, producer, "sess/1", "req-4", "pod-a", true, false)

	handler := NewSessionsAPIHandler(handle)

	t.Run("POST archive transitions idle session and leaves other sessions untouched", func(t *testing.T) {
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/sessions/sess-idle:archive", nil))
		require.Equal(t, http.StatusOK, rec.Code)

		var got sessionAPIResponse
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &got))
		assert.Equal(t, sessionstate.LifecycleStatusArchived, got.Status)

		// Another idle session stays idle.
		stateB, ok := producer.Lookup("sess-idle-other")
		require.True(t, ok)
		assert.Equal(t, sessionstate.LifecycleStatusIdle, stateB.Status)

		// Re-archiving an already archived session returns 409 Conflict.
		rec2 := httptest.NewRecorder()
		handler.ServeHTTP(rec2, httptest.NewRequest(http.MethodPost, "/v1/sessions/sess-idle:archive", nil))
		assert.Equal(t, http.StatusConflict, rec2.Code)
	})

	t.Run("POST archive on running session returns 409 Conflict with current state", func(t *testing.T) {
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/sessions/sess-running:archive", nil))
		require.Equal(t, http.StatusConflict, rec.Code)

		var conflict sessionConflictResponse
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &conflict))
		assert.NotEmpty(t, conflict.Error)
		assert.Equal(t, sessionstate.LifecycleStatusRunning, conflict.Session.Status)
		assert.Equal(t, int64(1), conflict.Session.InFlightRequests)
	})

	t.Run("POST archive on unknown session returns 404", func(t *testing.T) {
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/sessions/unknown:archive", nil))
		assert.Equal(t, http.StatusNotFound, rec.Code)
	})

	t.Run("POST with unknown or empty action or whitespace segment returns 404", func(t *testing.T) {
		for _, path := range []string{
			"/v1/sessions/sess-idle:unknown",
			"/v1/sessions/sess-idle:",
			"/v1/sessions/%20:archive",
		} {
			rec := httptest.NewRecorder()
			handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, path, nil))
			assert.Equal(t, http.StatusNotFound, rec.Code, "path %s", path)
		}
	})

	t.Run("POST archive decodes a percent-encoded session segment", func(t *testing.T) {
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/sessions/sess%2F1:archive", nil))
		require.Equal(t, http.StatusOK, rec.Code)
		var got sessionAPIResponse
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &got))
		assert.Equal(t, "sess/1", got.SessionID)
		assert.Equal(t, sessionstate.LifecycleStatusArchived, got.Status)
	})

	t.Run("GET on archive endpoint returns 405", func(t *testing.T) {
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/sessions/sess-idle:archive", nil))
		assert.Equal(t, http.StatusMethodNotAllowed, rec.Code)
		assert.Equal(t, http.MethodPost, rec.Header().Get("Allow"))
	})
}

func TestSessionsAPI_Transition(t *testing.T) {
	t.Parallel()

	handle, producer := newSessionsAPITestFixture(t)
	driveSessionTurn(t, producer, "sess-acting", "req-1", "pod-a", true, true)
	driveSessionTurn(t, producer, "sess-running", "req-2", "pod-a", false, false)

	handler := NewSessionsAPIHandler(handle)

	t.Run("acting -> idle succeeds and stale expectedStatus returns 409", func(t *testing.T) {
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodPost, "/v1/sessions/sess-acting:transition",
			strings.NewReader(`{"expectedStatus":"acting","newStatus":"idle","reason":"ToolCallTimeout"}`))
		handler.ServeHTTP(rec, req)
		require.Equal(t, http.StatusOK, rec.Code)

		var got sessionAPIResponse
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &got))
		assert.Equal(t, sessionstate.LifecycleStatusIdle, got.Status)

		// Repeating the same CAS transition now fails with 409 Conflict.
		recConflict := httptest.NewRecorder()
		reqConflict := httptest.NewRequest(http.MethodPost, "/v1/sessions/sess-acting:transition",
			strings.NewReader(`{"expectedStatus":"acting","newStatus":"idle"}`))
		handler.ServeHTTP(recConflict, reqConflict)
		require.Equal(t, http.StatusConflict, recConflict.Code)

		var conflict sessionConflictResponse
		require.NoError(t, json.Unmarshal(recConflict.Body.Bytes(), &conflict))
		assert.Equal(t, sessionstate.LifecycleStatusIdle, conflict.Session.Status)

		// Transition idle -> archived with omitted reason defaults to HarnessArchived.
		recArchive := httptest.NewRecorder()
		reqArchive := httptest.NewRequest(http.MethodPost, "/v1/sessions/sess-acting:transition",
			strings.NewReader(`{"expectedStatus":"idle","newStatus":"archived"}`))
		handler.ServeHTTP(recArchive, reqArchive)
		require.Equal(t, http.StatusOK, recArchive.Code)
		var archived sessionAPIResponse
		require.NoError(t, json.Unmarshal(recArchive.Body.Bytes(), &archived))
		assert.Equal(t, sessionstate.LifecycleStatusArchived, archived.Status)
	})

	t.Run("running session returns 409 Conflict", func(t *testing.T) {
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodPost, "/v1/sessions/sess-running:transition",
			strings.NewReader(`{"expectedStatus":"idle","newStatus":"archived"}`))
		handler.ServeHTTP(rec, req)
		assert.Equal(t, http.StatusConflict, rec.Code)
	})

	t.Run("invalid payloads and illegal transitions return 400", func(t *testing.T) {
		badBodies := []string{
			`not-json`,
			`{"expectedStatus":"idle","newStatus":"archived","extra":1}`,
			`{"expectedStatus":"idle","newStatus":"archived"}{}`,
			`{"expectedStatus":"running","newStatus":"idle"}`,
			`{"expectedStatus":"idle","newStatus":"acting"}`,
			`{"expectedStatus":"archived","newStatus":"idle"}`,
			`{"expectedStatus":"idle","newStatus":"archived","reason":"UnknownReason"}`,
			`{"expectedStatus":"acting","newStatus":"idle","reason":"HarnessArchived"}`,
			`{"expectedStatus":"acting","newStatus":"idle","reason":"InactivityTimeout"}`,
			`{"expectedStatus":"idle","newStatus":"archived","reason":"ToolCallTimeout"}`,
		}
		for _, body := range badBodies {
			rec := httptest.NewRecorder()
			req := httptest.NewRequest(http.MethodPost, "/v1/sessions/sess-acting:transition", strings.NewReader(body))
			handler.ServeHTTP(rec, req)
			assert.Equal(t, http.StatusBadRequest, rec.Code, "body %s", body)
		}
	})

	t.Run("oversized body returns 413", func(t *testing.T) {
		oversized := `{"expectedStatus":"idle","newStatus":"archived","extra":"` + strings.Repeat("a", maxSessionsAPIRequestBytes+1) + `"}`
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodPost, "/v1/sessions/sess-acting:transition", strings.NewReader(oversized))
		handler.ServeHTTP(rec, req)
		assert.Equal(t, http.StatusRequestEntityTooLarge, rec.Code)

		trailingOversized := `{"expectedStatus":"idle","newStatus":"archived"}` + strings.Repeat(" ", maxSessionsAPIRequestBytes) + `{}`
		rec2 := httptest.NewRecorder()
		req2 := httptest.NewRequest(http.MethodPost, "/v1/sessions/sess-acting:transition", strings.NewReader(trailingOversized))
		handler.ServeHTTP(rec2, req2)
		assert.Equal(t, http.StatusRequestEntityTooLarge, rec2.Code)
	})

	t.Run("unknown session returns 404", func(t *testing.T) {
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodPost, "/v1/sessions/missing:transition",
			strings.NewReader(`{"expectedStatus":"idle","newStatus":"archived"}`))
		handler.ServeHTTP(rec, req)
		assert.Equal(t, http.StatusNotFound, rec.Code)
	})
}

type testSessionEventSubscriber struct {
	typedName fwkplugin.TypedName
	mu        sync.Mutex
	events    []sessionstate.SessionEvent
}

func (s *testSessionEventSubscriber) TypedName() fwkplugin.TypedName {
	return s.typedName
}

func (s *testSessionEventSubscriber) OnSessionEvent(_ context.Context, ev sessionstate.SessionEvent) {
	s.mu.Lock()
	s.events = append(s.events, ev)
	s.mu.Unlock()
}

func (s *testSessionEventSubscriber) snapshot() []sessionstate.SessionEvent {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]sessionstate.SessionEvent, len(s.events))
	copy(out, s.events)
	return out
}

func TestSessionsAPI_EmitsSessionEvents(t *testing.T) {
	t.Parallel()

	handle, producer := newSessionsAPITestFixture(t)
	sub := &testSessionEventSubscriber{
		typedName: fwkplugin.TypedName{Type: "test-session-sub", Name: "test-session-sub"},
	}
	handle.AddPlugin("test-session-sub", sub)

	driveSessionTurn(t, producer, "sess-events", "req-1", "pod-a", true, true)
	require.Eventually(t, func() bool {
		return len(sub.snapshot()) == 3
	}, 2*time.Second, 10*time.Millisecond)

	handler := NewSessionsAPIHandler(handle)

	// Transition Acting -> Idle via HTTP API emits SessionStatusChanged(ToolCallTimeout).
	recTransition := httptest.NewRecorder()
	reqTransition := httptest.NewRequest(http.MethodPost, "/v1/sessions/sess-events:transition",
		strings.NewReader(`{"expectedStatus":"acting","newStatus":"idle","reason":"ToolCallTimeout"}`))
	handler.ServeHTTP(recTransition, reqTransition)
	require.Equal(t, http.StatusOK, recTransition.Code)

	require.Eventually(t, func() bool {
		return len(sub.snapshot()) == 4
	}, 2*time.Second, 10*time.Millisecond)
	transitionEv := sub.snapshot()[3]
	assert.Equal(t, sessionstate.EventSessionStatusChanged, transitionEv.Type)
	assert.Equal(t, sessionstate.ReasonToolCallTimeout, transitionEv.Reason)
	assert.Equal(t, "sess-events", transitionEv.SessionID)
	assert.Equal(t, sessionstate.LifecycleStatusActing, transitionEv.PrevStatus)
	assert.Equal(t, sessionstate.LifecycleStatusIdle, transitionEv.CurrStatus)
	assert.Equal(t, sessionstate.LifecycleStatusIdle, transitionEv.Snapshot.Status)

	// Archive Idle -> Archived via HTTP API emits SessionStatusChanged(HarnessArchived).
	recArchive := httptest.NewRecorder()
	handler.ServeHTTP(recArchive, httptest.NewRequest(http.MethodPost, "/v1/sessions/sess-events:archive", nil))
	require.Equal(t, http.StatusOK, recArchive.Code)

	require.Eventually(t, func() bool {
		return len(sub.snapshot()) == 5
	}, 2*time.Second, 10*time.Millisecond)
	archiveEv := sub.snapshot()[4]
	assert.Equal(t, sessionstate.EventSessionStatusChanged, archiveEv.Type)
	assert.Equal(t, sessionstate.ReasonHarnessArchived, archiveEv.Reason)
	assert.Equal(t, "sess-events", archiveEv.SessionID)
	assert.Equal(t, sessionstate.LifecycleStatusIdle, archiveEv.PrevStatus)
	assert.Equal(t, sessionstate.LifecycleStatusArchived, archiveEv.CurrStatus)
	assert.Equal(t, sessionstate.LifecycleStatusArchived, archiveEv.Snapshot.Status)

	// Conflict (409) must not emit any event; verify via a subsequent sentinel session event.
	recConflict := httptest.NewRecorder()
	handler.ServeHTTP(recConflict, httptest.NewRequest(http.MethodPost, "/v1/sessions/sess-events:archive", nil))
	require.Equal(t, http.StatusConflict, recConflict.Code)

	driveSessionTurn(t, producer, "sess-sentinel", "req-sentinel", "pod-a", true, false)
	require.Eventually(t, func() bool {
		events := sub.snapshot()
		return len(events) > 5 && events[len(events)-1].SessionID == "sess-sentinel"
	}, 2*time.Second, 10*time.Millisecond)
	for _, ev := range sub.snapshot()[5:] {
		assert.Equal(t, "sess-sentinel", ev.SessionID, "409 conflict must not emit events for %+v", "sess-events")
	}
}

func TestSessionsAPI_DeterministicPluginResolution(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	handle := fwkplugin.NewEppHandle(ctx, nil)
	plgAlpha, err := sessionstate.Factory(
		"alpha-custom",
		fwkplugin.StrictDecoder(json.RawMessage(`{"evictionTtlSeconds":0,"summaryRefreshSeconds":0}`)),
		handle,
	)
	require.NoError(t, err)
	plgZeta, err := sessionstate.Factory(
		"zeta-custom",
		fwkplugin.StrictDecoder(json.RawMessage(`{"evictionTtlSeconds":0,"summaryRefreshSeconds":0}`)),
		handle,
	)
	require.NoError(t, err)

	alphaProducer := plgAlpha.(*sessionstate.Producer)
	handle.AddPlugin("zeta-custom", plgZeta)
	handle.AddPlugin("alpha-custom", plgAlpha)
	driveSessionTurn(t, alphaProducer, "only-in-alpha", "req-alpha", "pod-a", true, false)

	handler := NewSessionsAPIHandler(handle)
	for range 20 {
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/sessions/only-in-alpha", nil))
		require.Equal(t, http.StatusOK, rec.Code)
	}
}

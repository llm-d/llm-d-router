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
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"time"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/sessionstate"
)

// SessionsAPIPath serves session state lookups and compare-and-swap lifecycle
// control endpoints on the metrics server. Registered only when
// --enable-sessions-api is set.
const SessionsAPIPath = "/v1/sessions/"

const (
	sessionActionArchive       = "archive"
	sessionActionTransition    = "transition"
	maxSessionsAPIRequestBytes = 64 << 10
)

type sessionTransitionRequest struct {
	ExpectedStatus sessionstate.LifecycleStatus    `json:"expectedStatus"`
	NewStatus      sessionstate.LifecycleStatus    `json:"newStatus"`
	Reason         sessionstate.SessionEventReason `json:"reason,omitempty"`
}

type sessionAPIResponse struct {
	SessionID           string                       `json:"sessionId"`
	Status              sessionstate.LifecycleStatus `json:"status"`
	Endpoint            string                       `json:"endpoint,omitempty"`
	VisitedEndpoints    []string                     `json:"visitedEndpoints"`
	TurnsTaken          int64                        `json:"turnsTaken"`
	InFlightRequests    int64                        `json:"inFlightRequests"`
	InFlightRequestIDs  []string                     `json:"inFlightRequestIds"`
	CompletedRequests   int64                        `json:"completedRequests"`
	ContextTokens       int64                        `json:"contextTokens"`
	InFlightTokens      int64                        `json:"inFlightTokens"`
	TotalInputTokens    int64                        `json:"totalInputTokens"`
	TotalOutputTokens   int64                        `json:"totalOutputTokens"`
	TotalCachedTokens   int64                        `json:"totalCachedTokens"`
	LastFinishReason    string                       `json:"lastFinishReason,omitempty"`
	LastTurnHadToolCall bool                         `json:"lastTurnHadToolCall"`
	LastSeenAt          time.Time                    `json:"lastSeenAt"`
	LastResponseAt      *time.Time                   `json:"lastResponseAt,omitempty"`
	LastStateChangeAt   time.Time                    `json:"lastStateChangeAt"`
}

type sessionConflictResponse struct {
	Error   string             `json:"error"`
	Session sessionAPIResponse `json:"session"`
}

// NewSessionsAPIHandler returns an HTTP handler serving:
//   - GET  /v1/sessions/{session}
//   - POST /v1/sessions/{session}:archive
//   - POST /v1/sessions/{session}:transition
//
// The session segment is percent-decoded, so session IDs containing "/" or
// ":" must be escaped. All writes go through SessionWriter compare-and-swap methods and
// return 409 Conflict when the precondition fails or a turn is in flight.
func NewSessionsAPIHandler(plugins fwkplugin.HandlePlugins) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		identity, action, ok := parseSessionsAPIPath(r.Method, r.URL.EscapedPath())
		if !ok {
			http.Error(w, "invalid sessions API path", http.StatusNotFound)
			return
		}

		switch action {
		case "":
			if r.Method != http.MethodGet {
				w.Header().Set("Allow", http.MethodGet)
				http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
				return
			}
		case sessionActionArchive, sessionActionTransition:
			if r.Method != http.MethodPost {
				w.Header().Set("Allow", http.MethodPost)
				http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
				return
			}
		default:
			http.Error(w, "unknown session action", http.StatusNotFound)
			return
		}

		reader, writer, configured := resolveSessionPlugin(plugins)
		if !configured {
			http.Error(w, "session state producer is not configured", http.StatusServiceUnavailable)
			return
		}

		switch action {
		case "":
			handleSessionGet(w, reader, identity)
		case sessionActionArchive:
			handleSessionArchive(w, writer, identity)
		case sessionActionTransition:
			handleSessionTransition(w, r, writer, identity)
		}
	})
}

func handleSessionGet(w http.ResponseWriter, reader sessionstate.SessionReader, identity string) {
	state, exists := reader.Lookup(identity)
	if !exists {
		http.Error(w, "session not found", http.StatusNotFound)
		return
	}
	writeSessionJSON(w, http.StatusOK, toSessionAPIResponse(state))
}

func handleSessionArchive(w http.ResponseWriter, writer sessionstate.SessionWriter, identity string) {
	state, archived := writer.Archive(identity)
	if archived {
		writeSessionJSON(w, http.StatusOK, toSessionAPIResponse(state))
		return
	}
	if state.SessionID == "" {
		http.Error(w, "session not found", http.StatusNotFound)
		return
	}
	writeSessionJSON(w, http.StatusConflict, sessionConflictResponse{
		Error:   "session cannot be archived in its current state",
		Session: toSessionAPIResponse(state),
	})
}

func handleSessionTransition(w http.ResponseWriter, r *http.Request, writer sessionstate.SessionWriter, identity string) {
	if r.Body == nil {
		http.Error(w, "request body is required", http.StatusBadRequest)
		return
	}
	limited := http.MaxBytesReader(w, r.Body, maxSessionsAPIRequestBytes)
	dec := json.NewDecoder(limited)
	dec.DisallowUnknownFields()

	var req sessionTransitionRequest
	if err := dec.Decode(&req); err != nil {
		var maxBytesErr *http.MaxBytesError
		if errors.As(err, &maxBytesErr) {
			http.Error(w, "request body too large", http.StatusRequestEntityTooLarge)
			return
		}
		http.Error(w, fmt.Sprintf("invalid transition request: %v", err), http.StatusBadRequest)
		return
	}
	if err := dec.Decode(&struct{}{}); err != io.EOF {
		var maxBytesErr *http.MaxBytesError
		if errors.As(err, &maxBytesErr) {
			http.Error(w, "request body too large", http.StatusRequestEntityTooLarge)
			return
		}
		http.Error(w, "request body must contain a single JSON object", http.StatusBadRequest)
		return
	}
	if !sessionstate.IsLegalControlTransition(req.ExpectedStatus, req.NewStatus) {
		http.Error(w, fmt.Sprintf("illegal session status transition from %q to %q", req.ExpectedStatus, req.NewStatus), http.StatusBadRequest)
		return
	}
	reason, validReason := resolveTransitionAPIReason(req.NewStatus, req.Reason)
	if !validReason {
		http.Error(w, fmt.Sprintf("unsupported transition reason %q", req.Reason), http.StatusBadRequest)
		return
	}

	state, transitioned := writer.TransitionStatus(identity, req.ExpectedStatus, req.NewStatus, reason)
	if transitioned {
		writeSessionJSON(w, http.StatusOK, toSessionAPIResponse(state))
		return
	}
	if state.SessionID == "" {
		http.Error(w, "session not found", http.StatusNotFound)
		return
	}
	writeSessionJSON(w, http.StatusConflict, sessionConflictResponse{
		Error:   "session status conflict or turn in flight",
		Session: toSessionAPIResponse(state),
	})
}

func resolveTransitionAPIReason(newStatus sessionstate.LifecycleStatus, requested sessionstate.SessionEventReason) (sessionstate.SessionEventReason, bool) {
	switch newStatus {
	case sessionstate.LifecycleStatusIdle:
		if requested == "" || requested == sessionstate.ReasonToolCallTimeout {
			return sessionstate.ReasonToolCallTimeout, true
		}
		return "", false
	case sessionstate.LifecycleStatusArchived:
		if requested == "" {
			return sessionstate.ReasonHarnessArchived, true
		}
		if requested == sessionstate.ReasonHarnessArchived || requested == sessionstate.ReasonInactivityTimeout {
			return requested, true
		}
		return "", false
	default:
		return "", false
	}
}

func parseSessionsAPIPath(method, escapedPath string) (identity, action string, ok bool) {
	if !strings.HasPrefix(escapedPath, SessionsAPIPath) {
		return "", "", false
	}
	rest := strings.TrimPrefix(escapedPath, SessionsAPIPath)
	if rest == "" {
		return "", "", false
	}

	if strings.Contains(rest, "/") {
		return "", "", false
	}
	rawTarget := rest

	rawSession := rawTarget
	if method == http.MethodGet {
		switch {
		case strings.HasSuffix(rawTarget, ":"+sessionActionArchive):
			action = sessionActionArchive
			rawSession = strings.TrimSuffix(rawTarget, ":"+sessionActionArchive)
		case strings.HasSuffix(rawTarget, ":"+sessionActionTransition):
			action = sessionActionTransition
			rawSession = strings.TrimSuffix(rawTarget, ":"+sessionActionTransition)
		}
	} else if idx := strings.LastIndex(rawTarget, ":"); idx >= 0 {
		rawSession = rawTarget[:idx]
		action = rawTarget[idx+1:]
		if action == "" {
			return "", "", false
		}
	}

	sessionID, err := url.PathUnescape(rawSession)
	if err != nil || strings.TrimSpace(sessionID) == "" {
		return "", "", false
	}
	return sessionID, action, true
}

func resolveSessionPlugin(plugins fwkplugin.HandlePlugins) (sessionstate.SessionReader, sessionstate.SessionWriter, bool) {
	if plugins == nil {
		return nil, nil, false
	}
	if plg := plugins.Plugin(sessionstate.SessionStateProducerType); plg != nil {
		reader, rOK := plg.(sessionstate.SessionReader)
		writer, wOK := plg.(sessionstate.SessionWriter)
		if rOK && wOK {
			return reader, writer, true
		}
	}
	all := plugins.GetAllPluginsWithNames()
	names := make([]string, 0, len(all))
	for name := range all {
		names = append(names, name)
	}
	slices.Sort(names)
	for _, name := range names {
		plg := all[name]
		reader, rOK := plg.(sessionstate.SessionReader)
		writer, wOK := plg.(sessionstate.SessionWriter)
		if rOK && wOK {
			return reader, writer, true
		}
	}
	return nil, nil, false
}

func toSessionAPIResponse(state sessionstate.SessionState) sessionAPIResponse {
	visited := slices.Clone(state.VisitedEndpoints)
	if visited == nil {
		visited = []string{}
	}
	inflightIDs := slices.Clone(state.InFlightRequestIDs)
	if inflightIDs == nil {
		inflightIDs = []string{}
	}
	resp := sessionAPIResponse{
		SessionID:           state.SessionID,
		Status:              state.Status,
		Endpoint:            state.Endpoint,
		VisitedEndpoints:    visited,
		TurnsTaken:          state.TurnsTaken,
		InFlightRequests:    state.InFlightRequests,
		InFlightRequestIDs:  inflightIDs,
		CompletedRequests:   state.CompletedRequests,
		ContextTokens:       state.ContextTokens,
		InFlightTokens:      state.InFlightTokens,
		TotalInputTokens:    state.TotalInputTokens,
		TotalOutputTokens:   state.TotalOutputTokens,
		TotalCachedTokens:   state.TotalCachedTokens,
		LastFinishReason:    state.LastFinishReason,
		LastTurnHadToolCall: state.LastTurnHadToolCall,
		LastSeenAt:          state.LastSeenAt,
		LastStateChangeAt:   state.LastStateChangeAt,
	}
	if !state.LastResponseAt.IsZero() {
		t := state.LastResponseAt
		resp.LastResponseAt = &t
	}
	return resp
}

func writeSessionJSON(w http.ResponseWriter, status int, value any) {
	payload, err := json.Marshal(value)
	if err != nil {
		http.Error(w, fmt.Sprintf("failed to encode session response: %v", err), http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(payload)
}

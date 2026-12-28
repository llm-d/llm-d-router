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

package logging

import (
	"bytes"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/go-logr/logr"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	crzap "sigs.k8s.io/controller-runtime/pkg/log/zap"
)

type logLevelEvent struct {
	Body     string `json:"body"`
	Logger   string `json:"logger"`
	Previous string `json:"previous"`
	Current  string `json:"current"`
	ZapLevel int    `json:"zapLevel"`
}

func parseLogLevelEvents(t *testing.T, raw string) []logLevelEvent {
	t.Helper()
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return nil
	}
	lines := strings.Split(trimmed, "\n")
	events := make([]logLevelEvent, 0, len(lines))
	for _, line := range lines {
		var ev logLevelEvent
		if err := json.Unmarshal([]byte(line), &ev); err != nil {
			t.Fatalf("unmarshal log line %q: %v", line, err)
		}
		events = append(events, ev)
	}
	return events
}

func TestLogLevelHandler_Get(t *testing.T) {
	t.Parallel()

	if LogLevelDebugPath != "/debug/logging/level" {
		t.Fatalf("LogLevelDebugPath = %q, want %q", LogLevelDebugPath, "/debug/logging/level")
	}

	tests := []struct {
		name     string
		initial  zapcore.Level
		wantJSON string
	}{
		{name: "default_v2", initial: zapcore.Level(-DEFAULT), wantJSON: `{"level":"default","verbosity":2,"zapLevel":-2}`},
		{name: "info_v0", initial: zapcore.InfoLevel, wantJSON: `{"level":"info","verbosity":0,"zapLevel":0}`},
		{name: "v1", initial: zapcore.Level(-1), wantJSON: `{"level":"v1","verbosity":1,"zapLevel":-1}`},
		{name: "verbose_v3", initial: zapcore.Level(-VERBOSE), wantJSON: `{"level":"verbose","verbosity":3,"zapLevel":-3}`},
		{name: "debug_v4", initial: zapcore.Level(-DEBUG), wantJSON: `{"level":"debug","verbosity":4,"zapLevel":-4}`},
		{name: "trace_v5", initial: zapcore.Level(-TRACE), wantJSON: `{"level":"trace","verbosity":5,"zapLevel":-5}`},
		{name: "v6", initial: zapcore.Level(-6), wantJSON: `{"level":"v6","verbosity":6,"zapLevel":-6}`},
		{name: "warn", initial: zapcore.WarnLevel, wantJSON: `{"level":"warn","zapLevel":1}`},
		{name: "error", initial: zapcore.ErrorLevel, wantJSON: `{"level":"error","zapLevel":2}`},
		{name: "min_int8", initial: zapcore.Level(math.MinInt8), wantJSON: `{"level":"v128","verbosity":128,"zapLevel":-128}`},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			lvl := zap.NewAtomicLevelAt(tt.initial)
			h := NewLogLevelHandler(lvl, logr.Discard())

			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/debug/logging/level", nil))

			if rec.Code != http.StatusOK {
				t.Fatalf("status = %d, want %d (body: %s)", rec.Code, http.StatusOK, rec.Body.String())
			}
			if got := rec.Header().Get("Content-Type"); got != "application/json" {
				t.Fatalf("Content-Type = %q, want %q", got, "application/json")
			}
			if got := strings.TrimSpace(rec.Body.String()); got != tt.wantJSON {
				t.Fatalf("body = %s, want %s", got, tt.wantJSON)
			}
		})
	}
}

func TestLogLevelHandler_PutSuccess(t *testing.T) {
	t.Parallel()

	const baseMaxBody = `{"verbosity":4}`
	maxSizeValidBody := baseMaxBody + strings.Repeat(" ", maxLogLevelRequestBytes-len(baseMaxBody))

	tests := []struct {
		name         string
		initial      zapcore.Level
		contentType  string
		body         string
		wantLevel    zapcore.Level
		wantJSON     string
		wantPrevious string
		wantCurrent  string
	}{
		{
			name:         "verbosity_0",
			initial:      zapcore.Level(-DEFAULT),
			contentType:  "application/json",
			body:         `{"verbosity":0}`,
			wantLevel:    zapcore.InfoLevel,
			wantJSON:     `{"level":"info","verbosity":0,"zapLevel":0}`,
			wantPrevious: "default",
			wantCurrent:  "info",
		},
		{
			name:         "verbosity_2",
			initial:      zapcore.InfoLevel,
			contentType:  "application/json",
			body:         `{"verbosity":2}`,
			wantLevel:    zapcore.Level(-DEFAULT),
			wantJSON:     `{"level":"default","verbosity":2,"zapLevel":-2}`,
			wantPrevious: "info",
			wantCurrent:  "default",
		},
		{
			name:         "verbosity_3",
			initial:      zapcore.Level(-DEFAULT),
			contentType:  "application/json",
			body:         `{"verbosity":3}`,
			wantLevel:    zapcore.Level(-VERBOSE),
			wantJSON:     `{"level":"verbose","verbosity":3,"zapLevel":-3}`,
			wantPrevious: "default",
			wantCurrent:  "verbose",
		},
		{
			name:         "verbosity_4",
			initial:      zapcore.Level(-DEFAULT),
			contentType:  "application/json",
			body:         `{"verbosity":4}`,
			wantLevel:    zapcore.Level(-DEBUG),
			wantJSON:     `{"level":"debug","verbosity":4,"zapLevel":-4}`,
			wantPrevious: "default",
			wantCurrent:  "debug",
		},
		{
			name:         "verbosity_5",
			initial:      zapcore.Level(-DEFAULT),
			contentType:  "application/json",
			body:         `{"verbosity":5}`,
			wantLevel:    zapcore.Level(-TRACE),
			wantJSON:     `{"level":"trace","verbosity":5,"zapLevel":-5}`,
			wantPrevious: "default",
			wantCurrent:  "trace",
		},
		{
			name:         "verbosity_10",
			initial:      zapcore.Level(-DEFAULT),
			contentType:  "application/json",
			body:         `{"verbosity":10}`,
			wantLevel:    zapcore.Level(-MaxVerbosity),
			wantJSON:     `{"level":"v10","verbosity":10,"zapLevel":-10}`,
			wantPrevious: "default",
			wantCurrent:  "v10",
		},
		{
			name:         "level_info",
			initial:      zapcore.Level(-DEFAULT),
			contentType:  "application/json",
			body:         `{"level":"info"}`,
			wantLevel:    zapcore.InfoLevel,
			wantJSON:     `{"level":"info","verbosity":0,"zapLevel":0}`,
			wantPrevious: "default",
			wantCurrent:  "info",
		},
		{
			name:         "level_warn",
			initial:      zapcore.Level(-DEFAULT),
			contentType:  "application/json",
			body:         `{"level":"warn"}`,
			wantLevel:    zapcore.WarnLevel,
			wantJSON:     `{"level":"warn","zapLevel":1}`,
			wantPrevious: "default",
			wantCurrent:  "warn",
		},
		{
			name:         "level_error",
			initial:      zapcore.Level(-DEFAULT),
			contentType:  "application/json",
			body:         `{"level":"error"}`,
			wantLevel:    zapcore.ErrorLevel,
			wantJSON:     `{"level":"error","zapLevel":2}`,
			wantPrevious: "default",
			wantCurrent:  "error",
		},
		{
			name:         "level_mixed_case_whitespace",
			initial:      zapcore.Level(-DEFAULT),
			contentType:  "application/json",
			body:         `{"level":"  WaRn  "}`,
			wantLevel:    zapcore.WarnLevel,
			wantJSON:     `{"level":"warn","zapLevel":1}`,
			wantPrevious: "default",
			wantCurrent:  "warn",
		},
		{
			name:         "valid_verbosity_null_level",
			initial:      zapcore.Level(-DEFAULT),
			contentType:  "application/json",
			body:         `{"verbosity":4,"level":null}`,
			wantLevel:    zapcore.Level(-DEBUG),
			wantJSON:     `{"level":"debug","verbosity":4,"zapLevel":-4}`,
			wantPrevious: "default",
			wantCurrent:  "debug",
		},
		{
			name:         "null_verbosity_valid_level",
			initial:      zapcore.Level(-DEFAULT),
			contentType:  "application/json",
			body:         `{"verbosity":null,"level":"info"}`,
			wantLevel:    zapcore.InfoLevel,
			wantJSON:     `{"level":"info","verbosity":0,"zapLevel":0}`,
			wantPrevious: "default",
			wantCurrent:  "info",
		},
		{
			name:         "duplicate_verbosity_invalid_first",
			initial:      zapcore.Level(-DEFAULT),
			contentType:  "application/json",
			body:         `{"verbosity":12,"verbosity":5}`,
			wantLevel:    zapcore.Level(-TRACE),
			wantJSON:     `{"level":"trace","verbosity":5,"zapLevel":-5}`,
			wantPrevious: "default",
			wantCurrent:  "trace",
		},
		{
			name:         "duplicate_verbosity_both_valid",
			initial:      zapcore.Level(-DEFAULT),
			contentType:  "application/json",
			body:         `{"verbosity":4,"verbosity":5}`,
			wantLevel:    zapcore.Level(-TRACE),
			wantJSON:     `{"level":"trace","verbosity":5,"zapLevel":-5}`,
			wantPrevious: "default",
			wantCurrent:  "trace",
		},
		{
			name:         "case_variant_level_keys",
			initial:      zapcore.Level(-DEFAULT),
			contentType:  "application/json",
			body:         `{"Level":"error","level":"info"}`,
			wantLevel:    zapcore.InfoLevel,
			wantJSON:     `{"level":"info","verbosity":0,"zapLevel":0}`,
			wantPrevious: "default",
			wantCurrent:  "info",
		},
		{
			name:         "uppercase_verbosity_key",
			initial:      zapcore.Level(-DEFAULT),
			contentType:  "application/json",
			body:         `{"Verbosity":4}`,
			wantLevel:    zapcore.Level(-DEBUG),
			wantJSON:     `{"level":"debug","verbosity":4,"zapLevel":-4}`,
			wantPrevious: "default",
			wantCurrent:  "debug",
		},
		{
			name:         "content_type_with_charset",
			initial:      zapcore.Level(-DEFAULT),
			contentType:  "application/json; charset=utf-8",
			body:         `{"verbosity":4}`,
			wantLevel:    zapcore.Level(-DEBUG),
			wantJSON:     `{"level":"debug","verbosity":4,"zapLevel":-4}`,
			wantPrevious: "default",
			wantCurrent:  "debug",
		},
		{
			name:         "absent_content_type",
			initial:      zapcore.Level(-DEFAULT),
			body:         `{"verbosity":4}`,
			wantLevel:    zapcore.Level(-DEBUG),
			wantJSON:     `{"level":"debug","verbosity":4,"zapLevel":-4}`,
			wantPrevious: "default",
			wantCurrent:  "debug",
		},
		{
			name:         "max_size_valid_body",
			initial:      zapcore.Level(-DEFAULT),
			contentType:  "application/json",
			body:         maxSizeValidBody,
			wantLevel:    zapcore.Level(-DEBUG),
			wantJSON:     `{"level":"debug","verbosity":4,"zapLevel":-4}`,
			wantPrevious: "default",
			wantCurrent:  "debug",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			var buf bytes.Buffer
			lvl := zap.NewAtomicLevelAt(tt.initial)
			logger := NewLogger("test-service", crzap.WriteTo(&buf), crzap.Level(lvl)).WithName("logging")
			h := NewLogLevelHandler(lvl, logger)

			req := httptest.NewRequest(http.MethodPut, "/debug/logging/level", strings.NewReader(tt.body))
			if tt.contentType != "" {
				req.Header.Set("Content-Type", tt.contentType)
			}
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)

			if rec.Code != http.StatusOK {
				t.Fatalf("status = %d, want %d (body: %s)", rec.Code, http.StatusOK, rec.Body.String())
			}
			if got := rec.Header().Get("Content-Type"); got != "application/json" {
				t.Fatalf("Content-Type = %q, want %q", got, "application/json")
			}
			if got := strings.TrimSpace(rec.Body.String()); got != tt.wantJSON {
				t.Fatalf("body = %s, want %s", got, tt.wantJSON)
			}
			if got := lvl.Level(); got != tt.wantLevel {
				t.Fatalf("level = %v, want %v", got, tt.wantLevel)
			}

			events := parseLogLevelEvents(t, buf.String())
			if len(events) != 1 {
				t.Fatalf("log event count = %d, want 1 (raw: %s)", len(events), buf.String())
			}
			ev := events[0]
			if ev.Body != "runtime log level updated" || ev.Logger != "logging" || ev.Previous != tt.wantPrevious || ev.Current != tt.wantCurrent || ev.ZapLevel != int(tt.wantLevel) {
				t.Fatalf("log event = %+v, want previous=%q current=%q zapLevel=%d", ev, tt.wantPrevious, tt.wantCurrent, int(tt.wantLevel))
			}
		})
	}
}

func TestLogLevelHandler_MutedTransitions(t *testing.T) {
	t.Parallel()

	var buf bytes.Buffer
	lvl := zap.NewAtomicLevelAt(zapcore.WarnLevel)
	logger := NewLogger("test-service", crzap.WriteTo(&buf), crzap.Level(lvl))
	h := NewLogLevelHandler(lvl, logger)
	for _, level := range []zapcore.Level{zapcore.ErrorLevel, zapcore.WarnLevel, zapcore.WarnLevel, zapcore.InfoLevel} {
		body := `{"level":"` + level.String() + `"}`
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(http.MethodPut, LogLevelDebugPath, strings.NewReader(body)))
		if rec.Code != http.StatusOK || lvl.Level() != level {
			t.Fatalf("PUT %s returned %d, level = %v", body, rec.Code, lvl.Level())
		}
	}
	events := parseLogLevelEvents(t, buf.String())
	if len(events) != 1 || events[0].Previous != "warn" || events[0].Current != "info" {
		t.Fatalf("got %+v, want only the change from warn to info", events)
	}
}

func TestLogLevelHandler_PutErrors(t *testing.T) {
	t.Parallel()

	oversized := `{"level":"` + strings.Repeat("a", maxLogLevelRequestBytes+16) + `"}`
	oversizedMalformed := "!" + strings.Repeat(" ", maxLogLevelRequestBytes)
	oversizedTrailing := `{"verbosity":2}{}` + strings.Repeat(" ", maxLogLevelRequestBytes)
	tests := []struct {
		name         string
		headers      []string
		body         string
		wantStatus   int
		wantContains string
	}{
		{name: "negative_verbosity", headers: []string{"application/json"}, body: `{"verbosity":-1}`, wantStatus: http.StatusBadRequest},
		{name: "verbosity_above_max", headers: []string{"application/json"}, body: `{"verbosity":11}`, wantStatus: http.StatusBadRequest},
		{name: "empty_level", headers: []string{"application/json"}, body: `{"level":""}`, wantStatus: http.StatusBadRequest},
		{name: "ambiguous_debug_level", headers: []string{"application/json"}, body: `{"level":"debug"}`, wantStatus: http.StatusBadRequest, wantContains: `{"verbosity": 4}`},
		{name: "dpanic_level", headers: []string{"application/json"}, body: `{"level":"dpanic"}`, wantStatus: http.StatusBadRequest},
		{name: "panic_level", headers: []string{"application/json"}, body: `{"level":"panic"}`, wantStatus: http.StatusBadRequest},
		{name: "fatal_level", headers: []string{"application/json"}, body: `{"level":"fatal"}`, wantStatus: http.StatusBadRequest},
		{name: "default_level", headers: []string{"application/json"}, body: `{"level":"default"}`, wantStatus: http.StatusBadRequest},
		{name: "get_response", headers: []string{"application/json"}, body: `{"level":"default","verbosity":2,"zapLevel":-2}`, wantStatus: http.StatusBadRequest},
		{name: "null_body", headers: []string{"application/json"}, body: `null`, wantStatus: http.StatusBadRequest},
		{name: "both_null", headers: []string{"application/json"}, body: `{"verbosity":null,"level":null}`, wantStatus: http.StatusBadRequest},
		{name: "verbosity_exponent", headers: []string{"application/json"}, body: `{"verbosity":1e0}`, wantStatus: http.StatusBadRequest},
		{name: "verbosity_array", headers: []string{"application/json"}, body: `{"verbosity":[4]}`, wantStatus: http.StatusBadRequest},
		{name: "trailing_garbage", headers: []string{"application/json"}, body: `{"verbosity":2}x`, wantStatus: http.StatusBadRequest},
		{name: "unknown_level", headers: []string{"application/json"}, body: `{"level":"trace"}`, wantStatus: http.StatusBadRequest},
		{name: "both_fields_set", headers: []string{"application/json"}, body: `{"verbosity":4,"level":"info"}`, wantStatus: http.StatusBadRequest},
		{name: "null_verbosity", headers: []string{"application/json"}, body: `{"verbosity":null}`, wantStatus: http.StatusBadRequest},
		{name: "null_level", headers: []string{"application/json"}, body: `{"level":null}`, wantStatus: http.StatusBadRequest},
		{name: "neither_field_set", headers: []string{"application/json"}, body: `{}`, wantStatus: http.StatusBadRequest},
		{name: "unknown_field", headers: []string{"application/json"}, body: `{"foo":1}`, wantStatus: http.StatusBadRequest},
		{name: "unknown_field_with_valid_verbosity", headers: []string{"application/json"}, body: `{"verbosity":4,"foo":7}`, wantStatus: http.StatusBadRequest},
		{name: "verbosity_bool", headers: []string{"application/json"}, body: `{"verbosity":true}`, wantStatus: http.StatusBadRequest},
		{name: "verbosity_float", headers: []string{"application/json"}, body: `{"verbosity":4.5}`, wantStatus: http.StatusBadRequest},
		{name: "verbosity_float_whole", headers: []string{"application/json"}, body: `{"verbosity":4.0}`, wantStatus: http.StatusBadRequest},
		{name: "verbosity_string", headers: []string{"application/json"}, body: `{"verbosity":"4"}`, wantStatus: http.StatusBadRequest},
		{name: "level_number", headers: []string{"application/json"}, body: `{"level":4}`, wantStatus: http.StatusBadRequest},
		{name: "non_object_array", headers: []string{"application/json"}, body: `[4]`, wantStatus: http.StatusBadRequest},
		{name: "trailing_json", headers: []string{"application/json"}, body: `{"verbosity":2}{}`, wantStatus: http.StatusBadRequest},
		{name: "invalid_json", headers: []string{"application/json"}, body: `{not-json`, wantStatus: http.StatusBadRequest},
		{name: "empty_body", headers: []string{"application/json"}, body: ``, wantStatus: http.StatusBadRequest},
		{name: "body_too_large", headers: []string{"application/json"}, body: oversized, wantStatus: http.StatusRequestEntityTooLarge},
		{name: "oversized_malformed", headers: []string{"application/json"}, body: oversizedMalformed, wantStatus: http.StatusRequestEntityTooLarge},
		{name: "oversized_trailing", headers: []string{"application/json"}, body: oversizedTrailing, wantStatus: http.StatusRequestEntityTooLarge},
		{name: "unsupported_content_type", headers: []string{"application/x-www-form-urlencoded"}, body: `level=info`, wantStatus: http.StatusUnsupportedMediaType},
		{name: "malformed_content_type", headers: []string{"application/json; ;"}, body: `{"verbosity":2}`, wantStatus: http.StatusUnsupportedMediaType},
		{name: "explicit_empty_content_type", headers: []string{""}, body: `{"verbosity":2}`, wantStatus: http.StatusUnsupportedMediaType},
		{name: "multiple_content_type_headers", headers: []string{"application/json", "text/plain"}, body: `{"verbosity":2}`, wantStatus: http.StatusUnsupportedMediaType},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			lvl := zap.NewAtomicLevelAt(zapcore.Level(-DEFAULT))
			h := NewLogLevelHandler(lvl, logr.Discard())

			req := httptest.NewRequest(http.MethodPut, "/debug/logging/level", strings.NewReader(tt.body))
			if tt.headers != nil {
				req.Header["Content-Type"] = tt.headers
			}
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)

			if rec.Code != tt.wantStatus {
				t.Fatalf("status = %d, want %d (body: %s)", rec.Code, tt.wantStatus, rec.Body.String())
			}
			if ct := rec.Header().Get("Content-Type"); ct != "text/plain; charset=utf-8" {
				t.Fatalf("Content-Type = %q, want %q", ct, "text/plain; charset=utf-8")
			}
			if tt.wantContains != "" && !strings.Contains(rec.Body.String(), tt.wantContains) {
				t.Fatalf("body = %q, want substring %q", rec.Body.String(), tt.wantContains)
			}
			if got := lvl.Level(); got != zapcore.Level(-DEFAULT) {
				t.Fatalf("level mutated on error: got %v, want %v", got, zapcore.Level(-DEFAULT))
			}
		})
	}
}

func TestLogLevelHandler_MethodNotAllowed(t *testing.T) {
	t.Parallel()

	methods := []string{http.MethodPost, http.MethodDelete, http.MethodPatch, http.MethodHead}
	for _, method := range methods {
		t.Run(strings.ToLower(method), func(t *testing.T) {
			t.Parallel()

			h := NewLogLevelHandler(zap.NewAtomicLevelAt(zapcore.Level(-DEFAULT)), logr.Discard())
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, httptest.NewRequest(method, "/debug/logging/level", nil))

			if rec.Code != http.StatusMethodNotAllowed {
				t.Fatalf("status = %d, want %d", rec.Code, http.StatusMethodNotAllowed)
			}
			if got := rec.Header().Get("Allow"); got != "GET, PUT" {
				t.Fatalf("Allow = %q, want %q", got, "GET, PUT")
			}
			if ct := rec.Header().Get("Content-Type"); ct != "text/plain; charset=utf-8" {
				t.Fatalf("Content-Type = %q, want %q", ct, "text/plain; charset=utf-8")
			}
		})
	}
}

func TestLogLevelHandler_DynamicLoggerTransition(t *testing.T) {
	t.Parallel()

	var buf bytes.Buffer
	// Start at InfoLevel without dev mode so controller-runtime installs its production sampler.
	lvl := zap.NewAtomicLevelAt(zapcore.InfoLevel)
	logger := NewLogger("test-service", crzap.WriteTo(&buf), crzap.Level(lvl))
	h := NewLogLevelHandler(lvl, logger)

	putVerbosity := func(body string) {
		t.Helper()
		req := httptest.NewRequest(http.MethodPut, "/debug/logging/level", strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("PUT %s status = %d, body = %s", body, rec.Code, rec.Body.String())
		}
	}

	putVerbosity(`{"verbosity":2}`)
	buf.Reset()
	logger.V(DEFAULT).Info("default_phase_1")
	logger.V(DEBUG).Info("debug_phase_1")
	logger.V(TRACE).Info("trace_phase_1")
	out := buf.String()
	if !strings.Contains(out, "default_phase_1") || strings.Contains(out, "debug_phase_1") || strings.Contains(out, "trace_phase_1") {
		t.Fatalf("phase 1 output unexpected: %s", out)
	}

	putVerbosity(`{"verbosity":5}`)
	buf.Reset()
	logger.V(DEFAULT).Info("default_phase_2")
	logger.V(DEBUG).Info("debug_phase_2")
	logger.V(TRACE).Info("trace_phase_2")
	out = buf.String()
	if !strings.Contains(out, "default_phase_2") || !strings.Contains(out, "debug_phase_2") || !strings.Contains(out, "trace_phase_2") {
		t.Fatalf("phase 2 output unexpected: %s", out)
	}

	putVerbosity(`{"verbosity":2}`)
	buf.Reset()
	logger.V(DEFAULT).Info("default_phase_3")
	logger.V(DEBUG).Info("debug_phase_3")
	logger.V(TRACE).Info("trace_phase_3")
	out = buf.String()
	if !strings.Contains(out, "default_phase_3") || strings.Contains(out, "debug_phase_3") || strings.Contains(out, "trace_phase_3") {
		t.Fatalf("phase 3 output unexpected: %s", out)
	}
}

func TestLogLevelHandler_ConcurrentAccess(t *testing.T) {
	t.Parallel()

	var buf bytes.Buffer
	lvl := zap.NewAtomicLevelAt(zapcore.Level(-DEFAULT))
	// Keep every transition visible to check serialization, including changes between warn and error.
	logger := NewLogger("test-service", crzap.WriteTo(&buf), crzap.UseDevMode(true))
	hotLogger := NewLogger("test-service", crzap.WriteTo(io.Discard), crzap.Level(lvl))
	h := NewLogLevelHandler(lvl, logger)

	payloads := []string{
		`{"verbosity":0}`,
		`{"verbosity":2}`,
		`{"verbosity":3}`,
		`{"verbosity":4}`,
		`{"verbosity":5}`,
		`{"level":"warn"}`,
		`{"level":"error"}`,
	}

	var wg sync.WaitGroup
	for i := range 8 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for j := range 60 {
				body := payloads[(id+j)%len(payloads)]
				req := httptest.NewRequest(http.MethodPut, "/debug/logging/level", strings.NewReader(body))
				req.Header.Set("Content-Type", "application/json")
				rec := httptest.NewRecorder()
				h.ServeHTTP(rec, req)
				if rec.Code != http.StatusOK {
					t.Errorf("PUT %s status = %d", body, rec.Code)
				}
			}
		}(i)
	}
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 80 {
				rec := httptest.NewRecorder()
				h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/debug/logging/level", nil))
				if rec.Code != http.StatusOK {
					t.Errorf("GET status = %d", rec.Code)
					return
				}
				var resp logLevelResponse
				if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
					t.Errorf("unmarshal GET response: %v", err)
					return
				}
				if resp.Level != formatLogLevel(zapcore.Level(resp.ZapLevel)) {
					t.Errorf("inconsistent GET response level=%q zapLevel=%d", resp.Level, resp.ZapLevel)
					return
				}
				if (resp.Verbosity == nil) != (resp.ZapLevel > 0) {
					t.Errorf("inconsistent GET verbosity=%v zapLevel=%d", resp.Verbosity, resp.ZapLevel)
					return
				}
				if resp.Verbosity != nil && *resp.Verbosity != -resp.ZapLevel {
					t.Errorf("mismatched GET verbosity=%d zapLevel=%d", *resp.Verbosity, resp.ZapLevel)
					return
				}
			}
		}()
	}
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 100 {
				_ = hotLogger.V(DEBUG).Enabled()
				hotLogger.V(TRACE).Info("concurrent trace line")
			}
		}()
	}
	wg.Wait()

	events := parseLogLevelEvents(t, buf.String())
	if len(events) == 0 {
		t.Fatal("expected at least one log event from concurrent PUT updates")
	}
	if events[0].Previous != "default" {
		t.Fatalf("first log event previous = %q, want %q", events[0].Previous, "default")
	}
	for i, ev := range events {
		if ev.Body != "runtime log level updated" {
			t.Fatalf("event %d body = %q, want %q", i, ev.Body, "runtime log level updated")
		}
		if ev.Previous == ev.Current {
			t.Fatalf("event %d recorded no-op transition %q -> %q", i, ev.Previous, ev.Current)
		}
		if formatLogLevel(zapcore.Level(ev.ZapLevel)) != ev.Current {
			t.Fatalf("event %d current=%q does not match zapLevel=%d", i, ev.Current, ev.ZapLevel)
		}
		if i > 0 && ev.Previous != events[i-1].Current {
			t.Fatalf("log chain broke at event %d: previous=%q, prev event current=%q", i, ev.Previous, events[i-1].Current)
		}
	}
	if got, want := events[len(events)-1].Current, formatLogLevel(lvl.Level()); got != want {
		t.Fatalf("last logged level=%q does not match final level=%q", got, want)
	}
}

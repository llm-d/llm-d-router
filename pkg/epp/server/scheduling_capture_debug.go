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

package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strconv"
	"time"

	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/capture"
)

// Paths of the scheduling capture endpoints on the metrics server.
const (
	SchedulingCaptureStartPath   = "/debug/capture/start"
	SchedulingCaptureStatusPath  = "/debug/capture/status"
	SchedulingCaptureRecordsPath = "/debug/capture/records"
	SchedulingCaptureStopPath    = "/debug/capture/stop"
)

// SetupSchedulingCaptureHandlers registers the scheduling capture endpoints
// that control recorder, which the director samples scheduling decisions
// with (engine.WithCaptureRecorder).
func SetupSchedulingCaptureHandlers(registrar engine.MetricsHandlerRegistrar, recorder *capture.Recorder) error {
	if registrar == nil {
		return errors.New("metrics handler registrar is not configured")
	}
	if recorder == nil {
		return errors.New("scheduling capture recorder is not configured")
	}
	for _, h := range []struct {
		path    string
		handler http.Handler
	}{
		{SchedulingCaptureStartPath, newCaptureStartHandler(recorder)},
		{SchedulingCaptureStatusPath, newCaptureStatusHandler(recorder)},
		{SchedulingCaptureRecordsPath, newCaptureRecordsHandler(recorder)},
		{SchedulingCaptureStopPath, newCaptureStopHandler(recorder)},
	} {
		if err := registrar.AddMetricsServerExtraHandler(h.path, h.handler); err != nil {
			return fmt.Errorf("registering %s: %w", h.path, err)
		}
	}
	return nil
}

// newCaptureStartHandler starts a capture. The query parameters sampleRate,
// duration, maxBytes, blockSize and prefixMatchInfoProducerName replace the
// capture package's defaults, within its limits.
func newCaptureStartHandler(recorder *capture.Recorder) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !captureMethodAllowed(w, r, http.MethodPost) {
			return
		}
		cfg, err := parseCaptureConfig(r.URL.Query())
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		session, err := recorder.Start(cfg)
		switch {
		case errors.Is(err, capture.ErrRunning):
			http.Error(w, err.Error(), http.StatusConflict)
			return
		case err != nil:
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		writeCaptureStatus(w, session.Status())
	})
}

func newCaptureStatusHandler(recorder *capture.Recorder) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if captureMethodAllowed(w, r, http.MethodGet) {
			writeCaptureStatus(w, recorder.Status())
		}
	})
}

// newCaptureRecordsHandler streams the most recent capture's records as
// NDJSON. On a running capture it writes records until the capture stops,
// and closing the connection stops the capture.
func newCaptureRecordsHandler(recorder *capture.Recorder) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !captureMethodAllowed(w, r, http.MethodGet) {
			return
		}
		session := recorder.Last()
		if session == nil {
			http.Error(w, "no capture has run", http.StatusNotFound)
			return
		}
		w.Header().Set("Content-Type", "application/x-ndjson")
		w.WriteHeader(http.StatusOK)
		if flusher, ok := w.(http.Flusher); ok {
			flusher.Flush()
		}
		// An error means the client went away; the response has started, so
		// there is nothing left to report to it.
		_ = session.WriteRecords(r.Context(), w)
	})
}

func newCaptureStopHandler(recorder *capture.Recorder) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !captureMethodAllowed(w, r, http.MethodPost) {
			return
		}
		session := recorder.Stop()
		if session == nil {
			http.Error(w, "no capture has run", http.StatusNotFound)
			return
		}
		writeCaptureStatus(w, session.Status())
	})
}

func captureMethodAllowed(w http.ResponseWriter, r *http.Request, method string) bool {
	if r.Method == method {
		return true
	}
	w.Header().Set("Allow", method)
	http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
	return false
}

// parseCaptureConfig reads the start parameters. A parameter that is given
// must be positive; one that is not given keeps its default.
func parseCaptureConfig(query url.Values) (capture.Config, error) {
	var cfg capture.Config
	for name, values := range query {
		value := values[len(values)-1]
		var err error
		switch name {
		case "sampleRate":
			cfg.SampleRate, err = strconv.ParseFloat(value, 64)
			if err == nil && cfg.SampleRate <= 0 {
				err = errors.New("must be positive")
			}
		case "duration":
			cfg.Duration, err = time.ParseDuration(value)
			if err == nil && cfg.Duration <= 0 {
				err = errors.New("must be positive")
			}
		case "maxBytes":
			cfg.MaxBytes, err = strconv.ParseInt(value, 10, 64)
			if err == nil && cfg.MaxBytes <= 0 {
				err = errors.New("must be positive")
			}
		case "blockSize":
			cfg.BlockSize, err = strconv.Atoi(value)
			if err == nil && cfg.BlockSize <= 0 {
				err = errors.New("must be positive")
			}
		case "prefixMatchInfoProducerName":
			cfg.PrefixProducer = value
			if value == "" {
				err = errors.New("must not be empty")
			}
		default:
			err = errors.New("unknown parameter")
		}
		if err != nil {
			return cfg, fmt.Errorf("%s=%q: %w", name, value, err)
		}
	}
	return cfg, nil
}

func writeCaptureStatus(w http.ResponseWriter, status capture.Status) {
	payload, err := json.Marshal(status)
	if err != nil {
		http.Error(w, fmt.Sprintf("failed to encode capture status: %v", err), http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(payload)
}

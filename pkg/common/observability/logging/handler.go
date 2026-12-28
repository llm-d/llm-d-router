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
	"errors"
	"fmt"
	"io"
	"mime"
	"net/http"
	"strconv"
	"strings"
	"sync"

	"github.com/go-logr/logr"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
)

const (
	// LogLevelDebugPath serves the runtime log-level endpoint on the metrics/admin server.
	LogLevelDebugPath = "/debug/logging/level"
	// MaxVerbosity bounds runtime verbosity updates to avoid int8 wraparound and unbounded output.
	MaxVerbosity = 10

	maxLogLevelRequestBytes = 1024
)

type logLevelResponse struct {
	Level     string `json:"level"`
	Verbosity *int   `json:"verbosity,omitempty"`
	ZapLevel  int    `json:"zapLevel"`
}

// NewLogLevelHandler serves GET and PUT for the shared log level.
// It logs a change before SetLevel for thresholds above info and afterward
// for info or more verbose levels. With EPP's logger, changes between warn
// and error suppress the stdout INFO line. EPP authorizes each PUT by caller
// identity through Kubernetes SubjectAccessReview, which can be cached.
func NewLogLevelHandler(lvl zap.AtomicLevel, logger logr.Logger) http.Handler {
	var mu sync.Mutex
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Method {
		case http.MethodGet:
			writeLogLevelResponse(w, newLogLevelResponse(lvl.Level()))
		case http.MethodPut:
			if !validateContentType(r.Header) {
				http.Error(w, "content type must be application/json", http.StatusUnsupportedMediaType)
				return
			}

			body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxLogLevelRequestBytes))
			if err != nil {
				var maxBytesErr *http.MaxBytesError
				if errors.As(err, &maxBytesErr) {
					http.Error(w, "request body too large", http.StatusRequestEntityTooLarge)
					return
				}
				http.Error(w, "failed to read request body", http.StatusBadRequest)
				return
			}

			next, err := decodeLogLevelBody(body)
			if err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}

			mu.Lock()
			prev := lvl.Level()
			if next <= zapcore.InfoLevel {
				lvl.SetLevel(next)
				if prev != next {
					logger.Info("runtime log level updated",
						"previous", formatLogLevel(prev),
						"current", formatLogLevel(next),
						"zapLevel", int(next),
					)
				}
			} else {
				if prev != next {
					logger.Info("runtime log level updated",
						"previous", formatLogLevel(prev),
						"current", formatLogLevel(next),
						"zapLevel", int(next),
					)
				}
				lvl.SetLevel(next)
			}
			mu.Unlock()

			writeLogLevelResponse(w, newLogLevelResponse(next))
		default:
			w.Header().Set("Allow", http.MethodGet+", "+http.MethodPut)
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		}
	})
}

func validateContentType(header http.Header) bool {
	values := header.Values("Content-Type")
	if len(values) == 0 {
		return true
	}
	if len(values) != 1 || strings.TrimSpace(values[0]) == "" {
		return false
	}
	mediaType, _, err := mime.ParseMediaType(values[0])
	return err == nil && mediaType == "application/json"
}

type logLevelRequest struct {
	Verbosity *int    `json:"verbosity"`
	Level     *string `json:"level"`
}

func decodeLogLevelBody(body []byte) (zapcore.Level, error) {
	var req logLevelRequest
	dec := json.NewDecoder(bytes.NewReader(body))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&req); err != nil {
		return 0, fmt.Errorf("invalid JSON body: %w", err)
	}
	if err := dec.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		return 0, errors.New("request body must contain a single JSON object")
	}
	if (req.Verbosity == nil) == (req.Level == nil) {
		return 0, errors.New("must specify exactly one of verbosity or level")
	}
	if req.Verbosity != nil {
		v := *req.Verbosity
		if v < 0 || v > MaxVerbosity {
			return 0, fmt.Errorf("verbosity must be between 0 and %d, got %d", MaxVerbosity, v)
		}
		return zapcore.Level(int8(-v)), nil //#nosec G115 -- v is bounded in [0, MaxVerbosity]
	}
	return parseNamedLogLevel(*req.Level)
}

func writeLogLevelResponse(w http.ResponseWriter, resp logLevelResponse) {
	payload, err := json.Marshal(resp)
	if err != nil {
		http.Error(w, fmt.Sprintf("failed to encode log level: %v", err), http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(payload)
}

func newLogLevelResponse(l zapcore.Level) logLevelResponse {
	resp := logLevelResponse{
		Level:    formatLogLevel(l),
		ZapLevel: int(l),
	}
	if l <= 0 {
		v := -int(l)
		resp.Verbosity = &v
	}
	return resp
}

func formatLogLevel(l zapcore.Level) string {
	switch l {
	case zapcore.Level(-DEFAULT):
		return "default"
	case zapcore.Level(-VERBOSE):
		return "verbose"
	case zapcore.Level(-DEBUG):
		return "debug"
	case zapcore.Level(-TRACE):
		return "trace"
	default:
		if l < 0 {
			return "v" + strconv.Itoa(-int(l))
		}
		return l.String()
	}
}

func parseNamedLogLevel(raw string) (zapcore.Level, error) {
	s := strings.ToLower(strings.TrimSpace(raw))
	switch s {
	case "info":
		return zapcore.InfoLevel, nil
	case "warn":
		return zapcore.WarnLevel, nil
	case "error":
		return zapcore.ErrorLevel, nil
	case "debug":
		return 0, errors.New(`level "debug" is ambiguous between logging.DEBUG (verbosity 4) and zap debug (verbosity 1); use {"verbosity": 4} or {"verbosity": 1}`)
	case "dpanic", "panic", "fatal":
		return 0, fmt.Errorf("level %q is not allowed at runtime; maximum allowed level is error", s)
	case "":
		return 0, errors.New("level must not be empty")
	default:
		return 0, fmt.Errorf("unsupported level %q: allowed values are info, warn, error, or verbosity 0..%d", s, MaxVerbosity)
	}
}

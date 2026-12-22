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

package http

import (
	"testing"
	"time"

	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/assert"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
)

func TestRedactScrapeURL(t *testing.T) {
	tests := []struct {
		name, in, want string
	}{
		{name: "plain", in: "http://10.0.0.1:8000/metrics", want: "http://10.0.0.1:8000/metrics"},
		{name: "query_dropped", in: "http://h:8000/metrics?token=s3cret&a=b", want: "http://h:8000/metrics"},
		{name: "userinfo_dropped", in: "https://user:pw@h/metrics", want: "https://h/metrics"},
		{name: "fragment_dropped", in: "http://h/metrics#frag", want: "http://h/metrics"},
		{name: "malformed", in: "http://[::1/metrics?token=x", want: ""},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, redactScrapeURL(tc.in))
		})
	}
}

// The fallback is logged once per transition into fallback, and only when DEFAULT logs are on.
func TestRecordFilterFallbackLogsNewTransitionOnly(t *testing.T) {
	const key = "http://10.0.0.1:8000/metrics"
	t0 := time.Unix(0, 0)
	tests := []struct {
		name      string
		verbosity int
		records   []time.Time
		wantLogs  int
	}{
		{name: "first_fallback_logs", verbosity: logging.DEFAULT, records: []time.Time{t0}, wantLogs: 1},
		{name: "repeat_within_reprobe_window_logs_once", verbosity: logging.DEFAULT, records: []time.Time{t0, t0.Add(time.Second), t0.Add(2 * time.Second)}, wantLogs: 1},
		{name: "fallback_after_expiry_logs_again", verbosity: logging.DEFAULT, records: []time.Time{t0, t0.Add(filterFallbackReprobeInterval)}, wantLogs: 2},
		{name: "default_verbosity_off_skips_log", verbosity: logging.DEFAULT - 1, records: []time.Time{t0}, wantLogs: 0},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			logs := 0
			ctx := log.IntoContext(t.Context(), funcr.New(func(_, _ string) { logs++ }, funcr.Options{Verbosity: tc.verbosity}))
			s := &HTTPDataSource[any]{}
			for _, now := range tc.records {
				s.recordFilterFallback(ctx, key, now, "test")
			}
			assert.Equal(t, tc.wantLogs, logs)
		})
	}
}

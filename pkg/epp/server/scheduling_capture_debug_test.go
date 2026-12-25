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
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/capture"
)

// captureTestRegistrar serves the registered handlers on mux.
type captureTestRegistrar struct{ mux *http.ServeMux }

func (r captureTestRegistrar) AddMetricsServerExtraHandler(path string, handler http.Handler) error {
	r.mux.Handle(path, handler)
	return nil
}

func newCaptureTestServer(t *testing.T) (*httptest.Server, *capture.Recorder) {
	t.Helper()
	registrar := captureTestRegistrar{mux: http.NewServeMux()}
	recorder := &capture.Recorder{}
	require.NoError(t, SetupSchedulingCaptureHandlers(registrar, recorder))
	server := httptest.NewServer(registrar.mux)
	t.Cleanup(server.Close)
	t.Cleanup(func() { recorder.Stop() })
	return server, recorder
}

// captureResponse is the part of a debug-capture response the tests check;
// doCaptureRequest reads and closes the body itself.
type captureResponse struct {
	StatusCode int
	Header     http.Header
}

func doCaptureRequest(t *testing.T, server *httptest.Server, method, path string) (captureResponse, string) {
	t.Helper()
	request, err := http.NewRequestWithContext(t.Context(), method, server.URL+path, nil)
	require.NoError(t, err)
	response, err := server.Client().Do(request)
	require.NoError(t, err)
	defer response.Body.Close()
	body, err := io.ReadAll(response.Body)
	require.NoError(t, err)
	return captureResponse{StatusCode: response.StatusCode, Header: response.Header}, string(body)
}

func decodeCaptureStatus(t *testing.T, body string) capture.Status {
	t.Helper()
	var status capture.Status
	require.NoError(t, json.Unmarshal([]byte(body), &status))
	return status
}

func TestSchedulingCaptureHandlers_Lifecycle(t *testing.T) {
	server, recorder := newCaptureTestServer(t)

	response, body := doCaptureRequest(t, server, http.MethodGet, SchedulingCaptureStatusPath)
	require.Equal(t, http.StatusOK, response.StatusCode)
	require.Equal(t, capture.StateIdle, decodeCaptureStatus(t, body).State)
	response, _ = doCaptureRequest(t, server, http.MethodGet, SchedulingCaptureRecordsPath)
	require.Equal(t, http.StatusNotFound, response.StatusCode)
	response, _ = doCaptureRequest(t, server, http.MethodPost, SchedulingCaptureStopPath)
	require.Equal(t, http.StatusNotFound, response.StatusCode)

	response, body = doCaptureRequest(t, server, http.MethodPost,
		SchedulingCaptureStartPath+"?duration=1m&blockSize=16&prefixMatchInfoProducerName=precise-prefix-cache-producer")
	require.Equal(t, http.StatusOK, response.StatusCode)
	status := decodeCaptureStatus(t, body)
	require.Equal(t, capture.StateRunning, status.State)
	require.Equal(t, "1m0s", status.Duration)
	require.Equal(t, 16, status.BlockSize)
	require.Equal(t, "precise-prefix-cache-producer", status.PrefixProducer)
	response, _ = doCaptureRequest(t, server, http.MethodPost, SchedulingCaptureStartPath)
	require.Equal(t, http.StatusConflict, response.StatusCode)

	recorder.Sample().Hold([]capture.Record{{
		SchemaVersion: capture.SchemaVersion,
		RequestID:     "request-1",
		Profile:       "default",
		Endpoint:      "ns/pod-a",
		HashScheme:    capture.HashSchemePrefixHash,
		BlockSize:     16,
		BlockHashes:   []uint64{7},
	}}, "default").Finish(nil)

	response, body = doCaptureRequest(t, server, http.MethodPost, SchedulingCaptureStopPath)
	require.Equal(t, http.StatusOK, response.StatusCode)
	status = decodeCaptureStatus(t, body)
	require.Equal(t, capture.StateStopped, status.State)
	require.Equal(t, capture.StopRequested, status.StopReason)

	response, body = doCaptureRequest(t, server, http.MethodGet, SchedulingCaptureRecordsPath)
	require.Equal(t, http.StatusOK, response.StatusCode)
	require.Equal(t, "application/x-ndjson", response.Header.Get("Content-Type"))
	lines := strings.Split(strings.TrimSuffix(body, "\n"), "\n")
	require.Len(t, lines, 1)
	var record capture.Record
	require.NoError(t, json.Unmarshal([]byte(lines[0]), &record))
	require.Equal(t, "request-1", record.RequestID)

	_, body = doCaptureRequest(t, server, http.MethodGet, SchedulingCaptureStatusPath)
	require.Equal(t, int64(1), decodeCaptureStatus(t, body).Records)
}

func TestSchedulingCaptureStart_RejectsBadParameters(t *testing.T) {
	tests := []struct {
		name  string
		query string
	}{
		{name: "zero_sample_rate", query: "sampleRate=0"},
		{name: "sample_rate_above_one", query: "sampleRate=2"},
		{name: "negative_duration", query: "duration=-1s"},
		{name: "duration_without_unit", query: "duration=300"},
		{name: "zero_max_bytes", query: "maxBytes=0"},
		{name: "block_size_not_a_number", query: "blockSize=sixteen"},
		{name: "duration_above_limit", query: "duration=61m"},
		{name: "max_bytes_above_limit", query: "maxBytes=52428801"},
		{name: "block_size_below_limit", query: "blockSize=8"},
		{name: "empty_prefix_producer", query: "prefixMatchInfoProducerName="},
		{name: "unknown_parameter", query: "rate=0.5"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server, recorder := newCaptureTestServer(t)
			response, _ := doCaptureRequest(t, server, http.MethodPost, SchedulingCaptureStartPath+"?"+tt.query)
			require.Equal(t, http.StatusBadRequest, response.StatusCode)
			require.Nil(t, recorder.Last())
		})
	}
}

func TestSchedulingCaptureHandlers_MethodNotAllowed(t *testing.T) {
	tests := []struct {
		name   string
		method string
		path   string
		allow  string
	}{
		{name: "get_start", method: http.MethodGet, path: SchedulingCaptureStartPath, allow: http.MethodPost},
		{name: "post_status", method: http.MethodPost, path: SchedulingCaptureStatusPath, allow: http.MethodGet},
		{name: "post_records", method: http.MethodPost, path: SchedulingCaptureRecordsPath, allow: http.MethodGet},
		{name: "get_stop", method: http.MethodGet, path: SchedulingCaptureStopPath, allow: http.MethodPost},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server, _ := newCaptureTestServer(t)
			response, _ := doCaptureRequest(t, server, tt.method, tt.path)
			require.Equal(t, http.StatusMethodNotAllowed, response.StatusCode)
			require.Equal(t, tt.allow, response.Header.Get("Allow"))
		})
	}
}

func TestSchedulingCaptureRecords_ClientGoneStopsCapture(t *testing.T) {
	server, recorder := newCaptureTestServer(t)
	started, _ := doCaptureRequest(t, server, http.MethodPost, SchedulingCaptureStartPath)
	require.Equal(t, http.StatusOK, started.StatusCode)

	ctx, cancel := context.WithCancel(t.Context())
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, server.URL+SchedulingCaptureRecordsPath, nil)
	require.NoError(t, err)
	response, err := server.Client().Do(request)
	require.NoError(t, err)
	require.Equal(t, http.StatusOK, response.StatusCode)
	cancel()
	_ = response.Body.Close()

	select {
	case <-recorder.Last().Done():
	case <-time.After(10 * time.Second):
		t.Fatal("capture kept running after its reader went away")
	}
	require.Equal(t, capture.StopClientGone, recorder.Status().StopReason)
}

func TestSetupSchedulingCaptureHandlers_RequiresRegistrarAndRecorder(t *testing.T) {
	require.Error(t, SetupSchedulingCaptureHandlers(nil, &capture.Recorder{}))
	require.Error(t, SetupSchedulingCaptureHandlers(captureTestRegistrar{mux: http.NewServeMux()}, nil))
}

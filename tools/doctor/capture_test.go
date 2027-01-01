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

package main

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/http/httputil"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/capture"
)

const captureToken = "s3cr3t"

// testReplica is a router replica whose engine serves the capture endpoints.
type testReplica struct {
	recorder *capture.Recorder
	address  string
}

func newTestReplica(t *testing.T) testReplica {
	t.Helper()
	endpoints := filepath.Join(t.TempDir(), "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpoints, []byte("endpoints: []\n"), 0o600))
	cfg := engine.DefaultConfig()
	cfg.ConfigText = fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - type: file-discovery
    parameters:
      path: %q
  - type: random-picker
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: random-picker
dataLayer:
  discovery:
    endpoints:
      pluginRef: file-discovery
`, endpoints)
	recorder := &capture.Recorder{}
	eng, err := engine.New(t.Context(), cfg, nil, engine.WithLogger(logr.Discard()), engine.WithCaptureRecorder(recorder))
	require.NoError(t, err)
	mux := http.NewServeMux()
	for path, handler := range eng.AdminHandlers() {
		mux.Handle(path, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Header.Get("Authorization") != "Bearer "+captureToken {
				http.Error(w, "Unauthorized", http.StatusUnauthorized)
				return
			}
			handler.ServeHTTP(w, r)
		}))
	}
	server := httptest.NewServer(mux)
	t.Cleanup(server.Close)
	return testReplica{recorder: recorder, address: strings.TrimPrefix(server.URL, "http://")}
}

// record adds a record to the replica's capture once the capture runs.
func (r testReplica) record(t *testing.T, records ...capture.Record) {
	t.Helper()
	var session *capture.Session
	require.Eventually(t, func() bool { session = r.recorder.Sample(); return session != nil }, 10*time.Second, time.Millisecond)
	for _, rec := range records {
		session.Hold([]capture.Record{rec}, rec.Profile).Finish(nil)
	}
}

func captureArgs(t *testing.T, dir string, replicas []testReplica, extra ...string) []string {
	t.Helper()
	token := filepath.Join(t.TempDir(), "token")
	require.NoError(t, os.WriteFile(token, []byte(captureToken+"\n"), 0o600))
	addresses := make([]string, len(replicas))
	for i, r := range replicas {
		addresses[i] = r.address
	}
	return append([]string{"--replicas", strings.Join(addresses, ","), "--token-file", token, "--out", dir}, extra...)
}

func recordsOf(t *testing.T, dir string, r testReplica) []capture.Record {
	t.Helper()
	records, err := readCapture(filepath.Join(dir, fileName(r.address)+".ndjson"))
	require.NoError(t, err)
	return records
}

func TestCaptureWritesTheRecordsOfEachReplica(t *testing.T) {
	replicas := []testReplica{newTestReplica(t), newTestReplica(t)}
	dir := filepath.Join(t.TempDir(), "captures")
	args := captureArgs(t, dir, replicas, "--duration", "1h", "--block-size", "16")
	var out bytes.Buffer
	done := make(chan error, 1)
	go func() { done <- captureReplicas(t.Context(), args, &out) }()
	replicas[0].record(t, record(0, "e1", both, 1), record(2, "e1", both, 3))
	replicas[1].record(t, record(1, "e2", both, 2))
	for _, r := range replicas {
		require.Equal(t, 16, r.recorder.Status().BlockSize)
		r.recorder.Stop()
	}
	require.NoError(t, <-done)

	require.Len(t, recordsOf(t, dir, replicas[0]), 2)
	require.Len(t, recordsOf(t, dir, replicas[1]), 1)
	require.Contains(t, out.String(), "capturing on 2 replicas for up to 1h0m0s")
	require.Regexp(t, replicas[0].address+` +2 +0 +0 +requested +`+dir, out.String())
	require.Regexp(t, replicas[1].address+` +1 +0 +0 +requested +`+dir, out.String())
}

func TestCaptureInterruptKeepsTheRecords(t *testing.T) {
	replicas := []testReplica{newTestReplica(t), newTestReplica(t)}
	dir := t.TempDir()
	args := captureArgs(t, dir, replicas)
	ctx, interrupt := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() { done <- captureReplicas(ctx, args, io.Discard) }()
	for i, r := range replicas {
		r.record(t, record(i, "e1", both, 1))
	}
	interrupt()
	require.NoError(t, <-done)

	for _, r := range replicas {
		require.Len(t, recordsOf(t, dir, r), 1)
		require.Equal(t, capture.StopRequested, r.recorder.Status().StopReason)
	}
}

func TestCaptureStopsWhenOneReplicaCannotStart(t *testing.T) {
	replicas := []testReplica{newTestReplica(t), newTestReplica(t)}
	other, err := replicas[1].recorder.Start(capture.Config{})
	require.NoError(t, err)

	err = captureReplicas(t.Context(), captureArgs(t, t.TempDir(), replicas), io.Discard)
	require.ErrorContains(t, err, replicas[1].address+": start: 409 Conflict: a capture is running")
	require.Equal(t, capture.StopRequested, replicas[0].recorder.Status().StopReason)
	require.Equal(t, capture.StateRunning, other.Status().State, "the capture of another client goes on")
}

func TestCaptureStopsAReplicaThatRefusesItsRecords(t *testing.T) {
	replica := newTestReplica(t)
	target, err := url.Parse("http://" + replica.address)
	require.NoError(t, err)
	proxy := httputil.NewSingleHostReverseProxy(target)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/records") {
			http.Error(w, "Forbidden", http.StatusForbidden)
			return
		}
		proxy.ServeHTTP(w, r)
	}))
	t.Cleanup(server.Close)
	refusing := testReplica{recorder: replica.recorder, address: strings.TrimPrefix(server.URL, "http://")}

	err = captureReplicas(t.Context(), captureArgs(t, t.TempDir(), []testReplica{refusing}), io.Discard)
	require.ErrorContains(t, err, refusing.address+": records: 403 Forbidden")
	require.Equal(t, capture.StopRequested, refusing.recorder.Status().StopReason)
}

func TestCaptureKeepsWholeRecordsWhenTheConnectionBreaks(t *testing.T) {
	flushed := make(chan error, 1)
	mux := http.NewServeMux()
	mux.HandleFunc("POST /debug/capture/start", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, `{"state":"running","duration":"5m0s"}`)
	})
	mux.HandleFunc("GET /debug/capture/records", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, `{"profile":"default"}`+"\n"+`{"prof`)
		flushed <- http.NewResponseController(w).Flush()
		panic(http.ErrAbortHandler)
	})
	server := httptest.NewServer(mux)
	t.Cleanup(server.Close)
	dir := t.TempDir()

	err := captureReplicas(t.Context(), []string{"--replicas", server.URL, "--out", dir}, io.Discard)
	require.NoError(t, <-flushed)
	require.ErrorContains(t, err, server.URL+": records:")
	require.Len(t, recordsOf(t, dir, testReplica{address: strings.TrimPrefix(server.URL, "http://")}), 1)
}

func TestCaptureArgumentErrors(t *testing.T) {
	for name, tc := range map[string]struct {
		args    []string
		wantErr string
	}{
		"no_replicas":    {args: nil, wantErr: "usage:"},
		"extra_argument": {args: []string{"--replicas", "a:1", "b:1"}, wantErr: "usage:"},
		"no_host":        {args: []string{"--replicas", "a:1,"}, wantErr: `replica "" has no host`},
		"listed_twice":   {args: []string{"--replicas", "a:1,http://a:1"}, wantErr: `replica "http://a:1" is listed twice`},
		"no_token_file":  {args: []string{"--replicas", "a:1", "--token-file", "missing"}, wantErr: "missing"},
	} {
		t.Run(name, func(t *testing.T) {
			require.ErrorContains(t, run(append([]string{"capture"}, tc.args...), io.Discard), tc.wantErr)
		})
	}
}

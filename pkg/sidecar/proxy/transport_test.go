/*
Copyright 2025 The llm-d Authors.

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

package proxy

import (
	"context"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/grpc/test/bufconn"
)

// newProxyTransport must inject W3C trace context into outbound requests so that
// EPP -> routing-proxy -> vLLM share a single trace.
func TestNewProxyTransportInjectsTraceContext(t *testing.T) {
	otel.SetTextMapPropagator(propagation.NewCompositeTextMapPropagator(propagation.TraceContext{}, propagation.Baggage{}))

	var gotTraceparent string
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotTraceparent = r.Header.Get("traceparent")
		w.WriteHeader(http.StatusOK)
	}))
	defer backend.Close()

	s := NewProxy(Config{})
	client := &http.Client{Transport: s.newProxyTransport("http", false, false)}

	traceID, err := trace.TraceIDFromHex("0123456789abcdef0123456789abcdef")
	if err != nil {
		t.Fatalf("parse trace ID: %v", err)
	}
	spanID, err := trace.SpanIDFromHex("0123456789abcdef")
	if err != nil {
		t.Fatalf("parse span ID: %v", err)
	}
	sc := trace.NewSpanContext(trace.SpanContextConfig{
		TraceID:    traceID,
		SpanID:     spanID,
		TraceFlags: trace.FlagsSampled,
		Remote:     true,
	})
	ctx := trace.ContextWithSpanContext(context.Background(), sc)

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, backend.URL, nil)
	if err != nil {
		t.Fatalf("build request: %v", err)
	}
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("do request: %v", err)
	}
	_ = resp.Body.Close()

	if gotTraceparent == "" {
		t.Fatal("expected traceparent header to be injected into outbound request, got none")
	}
	if !strings.Contains(gotTraceparent, traceID.String()) {
		t.Fatalf("expected outbound traceparent to carry trace ID %s, got %q", traceID, gotTraceparent)
	}
}

// A POST sent on a connection as the server closes it fails with a 502, so the
// sidecar must close an idle connection before vLLM does.
func TestNewProxyTransportClosesIdleConnectionBeforeVLLM(t *testing.T) {
	const vllmKeepAlive = 5 * time.Second

	synctest.Test(t, func(t *testing.T) {
		listener := bufconn.Listen(4096)
		closed := make(chan struct{})
		server := &http.Server{
			Handler:     http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}),
			IdleTimeout: vllmKeepAlive,
			ConnState: func(_ net.Conn, state http.ConnState) {
				if state == http.StateClosed {
					close(closed)
				}
			},
		}
		go func() { _ = server.Serve(listener) }()
		defer func() { _ = server.Close() }()

		// synctest needs an in-memory network. newProxyTransport clones
		// http.DefaultTransport, so swap the dialer in for that call only.
		s := NewProxy(Config{})
		defaultTransport := http.DefaultTransport
		http.DefaultTransport = &http.Transport{
			DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) { return listener.DialContext(ctx) },
		}
		client := &http.Client{Transport: s.newProxyTransport("http", false)}
		http.DefaultTransport = defaultTransport

		resp, err := client.Post("http://vllm/v1/completions", "application/json", strings.NewReader("{}"))
		if err != nil {
			t.Fatalf("do request: %v", err)
		}
		_ = resp.Body.Close()

		// The deadline is short of the server's own timeout, so only the
		// sidecar can close the connection in time.
		select {
		case <-closed:
		case <-time.After(vllmKeepAlive - time.Millisecond):
			t.Fatal("sidecar left the idle connection open")
		}
	})
}

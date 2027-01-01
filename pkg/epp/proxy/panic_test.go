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

package proxy

import (
	"context"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/usage"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
)

type panicDirector struct {
	*director
	at  string
	ctx context.Context
}

func (d *panicDirector) HandleRequest(ctx context.Context, rc *requestcontrol.RequestContext, body *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	d.ctx = ctx
	if d.at == "request" {
		panic(d.at)
	}
	return d.director.HandleRequest(ctx, rc, body)
}

func (d *panicDirector) HandleResponseHeader(ctx context.Context, rc *requestcontrol.RequestContext) *requestcontrol.RequestContext {
	if d.at == "headers" {
		panic(d.at)
	}
	return d.director.HandleResponseHeader(ctx, rc)
}

func (d *panicDirector) HandleResponseBody(ctx context.Context, rc *requestcontrol.RequestContext, end bool) *requestcontrol.RequestContext {
	if (!end && d.at == "chunk") || (end && d.at == "finish") {
		panic(d.at)
	}
	return d.director.HandleResponseBody(ctx, rc, end)
}

type panicBody struct {
	io.Reader
	at     string
	closes int
}

func (b *panicBody) Read(p []byte) (int, error) {
	if b.at == "read" {
		b.at = "" // A second read during Close would drain the body.
		panic("read")
	}
	return b.Reader.Read(p)
}

func (b *panicBody) Write(p []byte) (int, error) {
	if b.at == "write" {
		panic(b.at)
	}
	return len(p), nil
}

func (b *panicBody) Close() error {
	b.closes++
	if b.at == "close" {
		panic(b.at)
	}
	return nil
}

func TestRoundTrip_Panic(t *testing.T) {
	for _, tc := range []struct {
		name          string
		at            string
		read          bool
		finishOnClose bool
		wantCloses    int
	}{
		{name: "before_send", at: "request"},
		{name: "during_upload", at: "transport"},
		{name: "after_upload", at: "transport_closed"},
		{name: "during_retry", at: "retry"},
		{name: "response_headers", at: "headers", wantCloses: 1},
		{name: "upstream_read", at: "read", read: true, wantCloses: 1},
		{name: "stream_chunk", at: "chunk", read: true, wantCloses: 1},
		{name: "finish_on_read", at: "finish", read: true, wantCloses: 1},
		{name: "drain", at: "read", wantCloses: 1},
		{name: "finish_on_close", at: "finish", read: true, finishOnClose: true, wantCloses: 1},
		{name: "upstream_close", at: "close", wantCloses: 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			exporter := recordPanicTelemetry(t)
			d := &panicDirector{director: &director{pod: podEndpoint(t, "127.0.0.1:8000")}, at: tc.at}
			eng := engine.NewWithDependencies(engine.Dependencies{
				Config:         engine.Config{RequestBodyMemoryLimit: int64(len(chatBody))},
				Director:       d,
				ParserRegistry: newRegistry(t),
			})
			body := &panicBody{Reader: strings.NewReader(streamEvent + streamEvent), at: tc.at}
			pod := podFunc(func(r *http.Request) (*http.Response, error) {
				assert.Equal(t, int64(len(chatBody)), eng.RequestBodyBudget().UsedBytes())
				if tc.at == "transport" {
					panic(tc.at)
				}
				_ = r.Body.Close()
				if tc.at == "retry" {
					if _, err := r.GetBody(); err != nil {
						return nil, err
					}
					panic(tc.at)
				}
				if tc.at == "transport_closed" {
					panic(tc.at)
				}
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
					Body:       body,
				}, nil
			})
			rt := NewRoundTripper(eng, Config{PodTransport: pod, HeaderTimeout: time.Minute, TrustToken: trustToken})
			req := newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody)
			req.GetBody = nil // Keep the reservation with the upload.
			if tc.finishOnClose {
				req = req.WithContext(usage.WithSSEResponseObserver(req.Context(), usage.NewSSEResponseObserver()))
				req.Header.Set(reqcommon.TrustedCallerAuthHeaderKey, trustToken)
			}
			require.PanicsWithValue(t, tc.at, func() {
				resp, err := rt.RoundTrip(req)
				require.NoError(t, err)
				defer resp.Body.Close()
				if tc.read {
					_, _ = io.ReadAll(resp.Body)
				}
			})
			assert.Equal(t, tc.wantCloses, body.closes)
			assert.Zero(t, eng.RequestBodyBudget().UsedBytes())
			assert.ErrorIs(t, d.ctx.Err(), context.Canceled)
			assertPanicTelemetry(t, exporter, true)
		})
	}
}

func recordPanicTelemetry(t *testing.T) *tracetest.InMemoryExporter {
	t.Helper()
	metrics.Register()
	metrics.Reset()
	t.Cleanup(metrics.Reset)
	prev := otel.GetTracerProvider()
	exporter := tracetest.NewInMemoryExporter()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSyncer(exporter))
	otel.SetTracerProvider(provider)
	t.Cleanup(func() {
		otel.SetTracerProvider(prev)
		require.NoError(t, provider.Shutdown(context.Background()))
	})

	return exporter
}

func assertPanicTelemetry(t *testing.T, exporter *tracetest.InMemoryExporter, wantOutcome bool) {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	outcomes := map[[2]string]float64{}
	counts := map[string]float64{}
	for _, f := range families {
		if f.GetName() != "llm_d_epp_request_outcome_total" && f.GetName() != "llm_d_epp_request_error_total" {
			continue
		}
		for _, m := range f.GetMetric() {
			labels := map[string]string{}
			for _, l := range m.GetLabel() {
				labels[l.GetName()] = l.GetValue()
			}
			if f.GetName() == "llm_d_epp_request_outcome_total" {
				outcomes[[2]string{labels["outcome"], labels["reason"]}] += m.GetCounter().GetValue()
			} else {
				counts[labels["error_code"]] += m.GetCounter().GetValue()
			}
		}
	}
	if wantOutcome {
		assert.Equal(t, map[[2]string]float64{{engine.OutcomeFailed, errcommon.Internal}: 1}, outcomes)
	} else {
		assert.Empty(t, outcomes)
	}
	assert.Equal(t, map[string]float64{errcommon.Internal: 1}, counts)
	var requests tracetest.SpanStubs
	for _, span := range exporter.GetSpans() {
		if span.Name == "request" {
			requests = append(requests, span)
		}
	}
	require.Len(t, requests, 1)
	assert.Equal(t, codes.Error, requests[0].Status.Code)
}

func TestRoundTrip_RequestClosePanic(t *testing.T) {
	exporter := recordPanicTelemetry(t)
	eng := newEngine(t, &director{}, engine.Config{RequestBodyMemoryLimit: int64(len(chatBody))})
	rt := NewRoundTripper(eng, Config{PodTransport: &countingTransport{}})
	req := newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody)
	req.GetBody = nil
	req.Body = &panicBody{Reader: req.Body, at: "close"}
	require.PanicsWithValue(t, "close", func() {
		if resp, _ := rt.RoundTrip(req); resp != nil {
			_ = resp.Body.Close()
		}
	})
	assert.Zero(t, eng.RequestBodyBudget().UsedBytes())
	assertPanicTelemetry(t, exporter, false)
}

func TestRoundTrip_SessionClosePanic(t *testing.T) {
	d := &panicDirector{director: &director{pod: podEndpoint(t, "127.0.0.1:8000"), answer: http.StatusNoContent}, at: "finish"}
	eng := engine.NewWithDependencies(engine.Dependencies{
		Config:         engine.Config{RequestBodyMemoryLimit: int64(len(chatBody))},
		Director:       d,
		ParserRegistry: newRegistry(t),
	})
	rt := NewRoundTripper(eng, Config{PodTransport: &countingTransport{}})
	req := newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody)
	require.PanicsWithValue(t, "finish", func() {
		if resp, _ := rt.RoundTrip(req); resp != nil {
			_ = resp.Body.Close()
		}
	})
	assert.Zero(t, eng.RequestBodyBudget().UsedBytes())
	assert.ErrorIs(t, d.ctx.Err(), context.Canceled)
}

func TestSkipBody_Panic(t *testing.T) {
	for _, at := range []string{"read", "write", "close"} {
		t.Run(at, func(t *testing.T) {
			exporter := recordPanicTelemetry(t)
			body := &panicBody{Reader: http.NoBody, at: at}
			var out *http.Request
			pod := podFunc(func(r *http.Request) (*http.Response, error) {
				out = r
				return &http.Response{StatusCode: http.StatusSwitchingProtocols, Body: body}, nil
			})
			d := &director{pod: podEndpoint(t, "127.0.0.1:8000")}
			rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: pod})
			req := newRequest(t.Context(), t, http.MethodGet, wsPath+"?model=m", nil)
			req.Header.Set("Upgrade", "websocket")
			req.Header.Set("Connection", "Upgrade")
			resp, err := rt.RoundTrip(req)
			require.NoError(t, err)
			rw, ok := resp.Body.(io.ReadWriteCloser)
			require.True(t, ok)
			require.PanicsWithValue(t, at, func() {
				switch at {
				case "read":
					_, _ = rw.Read(make([]byte, 1))
				case "write":
					_, _ = rw.Write([]byte("ping"))
				case "close":
					_ = rw.Close()
				}
			})
			assert.ErrorIs(t, out.Context().Err(), context.Canceled)
			ends, _ := d.ended()
			assert.Equal(t, 1, ends)
			assert.Equal(t, 1, body.closes)
			if at != "close" {
				require.NoError(t, resp.Body.Close())
				assert.Equal(t, 1, body.closes)
			}
			assertPanicTelemetry(t, exporter, false)
		})
	}
}

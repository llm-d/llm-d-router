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

package modelhealth

import (
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
	"k8s.io/client-go/rest/fake"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrmodels "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/models"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

func TestInvalidConfig(t *testing.T) {
	handle := fwkplugin.NewEppHandle(t.Context(), nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
	for _, config := range []string{`{"maxObservationAge":"3s"}`, `{"maxConcurrentProbes":65}`, `{"requestTimeout":"25h"}`, `{"inactivityInterval":"0s"}`, `{"scheme":"ftp"}`} {
		_, err := Factory(t.Name(), json.NewDecoder(strings.NewReader(config)), handle)
		require.Error(t, err, config)
	}
}

const validReply = `{"object":"chat.completion","model":"m","choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`

func TestProbe(t *testing.T) {
	for _, tc := range []struct {
		name       string
		status     int
		body, want string
		key        string
	}{
		{"success", 200, validReply, "success", ""},
		{"authenticated", 200, validReply, "success", "secret"},
		{"redirect", 302, validReply, "http-error", "secret"},
		{"wrong_object", 200, strings.Replace(validReply, "chat.completion", "unknown", 1), "invalid-response", ""},
		{"wrong_model", 200, strings.Replace(validReply, `"m"`, `"wrong"`, 1), "invalid-response", ""},
		{"error", 200, `{"error":{},` + validReply[1:], "invalid-response", ""},
		{"empty_choice", 200, `{"object":"chat.completion","model":"m","choices":[{}]}`, "invalid-response", ""},
		{"large", 200, strings.Repeat(" ", maxProbeBodyBytes+1), "response-too-large", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv(reqcommon.VLLMAPIKeyEnvVar, tc.key)
			var wantAuth []string
			if tc.key != "" {
				wantAuth = []string{"Bearer " + tc.key}
			}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/unexpected" {
					_, _ = io.WriteString(w, validReply)
					return
				}
				if r.Method != http.MethodPost || r.URL.Path != reqcommon.PathChatCompletions || !slices.Equal(r.Header.Values("Authorization"), wantAuth) {
					w.WriteHeader(http.StatusUnauthorized)
					return
				}
				w.Header().Set("Location", "/unexpected")
				w.WriteHeader(tc.status)
				_, _ = io.WriteString(w, tc.body)
			}))
			defer srv.Close()
			host, port, err := net.SplitHostPort(srv.Listener.Addr().String())
			require.NoError(t, err)
			p := newMonitor(t, "{}")
			require.Equal(t, tc.want, p.probe(t.Context(), &fwkdl.EndpointMetadata{Address: host, Port: port}, "m"))
		})
	}
}

func newMonitor(t *testing.T, config string) *Monitor {
	t.Helper()
	handle := fwkplugin.NewEppHandle(t.Context(), nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
	plugin, err := Factory(t.Name(), json.NewDecoder(strings.NewReader(config)), handle)
	require.NoError(t, err)
	return plugin.(*Monitor)
}

func addEndpoint(t *testing.T, p *Monitor, name string) *fwkdl.ModelServer {
	t.Helper()
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: fwkdl.ID{Name: name}, Address: name, Port: "8000"}, nil)
	ep.GetAttributes().Put(attrmodels.ModelsAttributeKey, attrmodels.ModelDataCollection{{ID: "m"}})
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
	return ep
}

func TestProbeLifecycle(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		p := newMonitor(t, `{"maxConcurrentProbes":1,"inactivityInterval":"100ms","requestTimeout":"100ms","maxObservationAge":"1s"}`)
		started := make(chan *http.Request, 4)
		succeed := make(chan struct{}, 1)
		stall := make(chan struct{})
		p.client.Transport = fake.CreateHTTPClient(func(r *http.Request) (*http.Response, error) {
			started <- r
			select {
			case <-r.Context().Done():
			case <-succeed:
				return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(validReply))}, nil
			case <-stall:
				<-t.Context().Done()
			}
			return nil, r.Context().Err()
		}).Transport
		advance := func(d time.Duration) {
			time.Sleep(d)
			synctest.Wait()
		}

		// Both endpoints are due before the first request times out.
		endpoints := map[string]*fwkdl.ModelServer{"a": addEndpoint(t, p, "a"), "b": addEndpoint(t, p, "b")}
		advance(900 * time.Millisecond)
		require.Len(t, started, 1)
		first := <-started
		removed := endpoints[first.URL.Hostname()]
		require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: removed}))
		require.ErrorIs(t, first.Context().Err(), context.Canceled)
		_, ok := removed.GetAttributes().Get(p.key)
		require.False(t, ok)
		advance(20 * time.Millisecond)
		require.Len(t, started, 1)
		other := <-started
		require.NotEqual(t, first.URL.Hostname(), other.URL.Hostname())
		ep := addEndpoint(t, p, other.URL.Hostname())
		require.ErrorIs(t, other.Context().Err(), context.Canceled)

		// The replacement times out once, then retries with fresh idle load.
		health := func() *InferenceHealth {
			h, ok := fwkdl.ReadAttribute[*InferenceHealth](ep.GetAttributes(), p.key)
			require.True(t, ok)
			return h
		}
		advance(1050 * time.Millisecond)
		require.Len(t, started, 1)
		failed := health()
		require.Equal(t, "timeout", failed.Reason)
		samples := fwkdl.NewScalarSampleUpdate(nil, "vllm", time.Now(), 0)
		samples.Observe(fwkdl.ScalarFieldRunningRequestsSize, 0)
		ep.UpdateMetrics(&fwkdl.Metrics{ScalarSamples: samples.Result()})
		succeed <- struct{}{}
		advance(time.Until(failed.ObservedAt.Add(250 * time.Millisecond)))
		require.Len(t, started, 2)
		require.True(t, health().Up)
		require.GreaterOrEqual(t, health().ObservedAt.Sub(failed.ObservedAt), 200*time.Millisecond)
		require.Equal(t, 1, testutil.CollectAndCount(healthUp))

		// A stalled transport leaves the previous observation to expire.
		close(stall)
		advance(time.Second)
		require.Equal(t, "stale", health().Reason)
		require.Zero(t, testutil.CollectAndCount(healthUp))
		ep.GetAttributes().Put(attrmodels.ModelsAttributeKey, attrmodels.ModelDataCollection{{ID: "new"}})
		require.Equal(t, "unobserved", health().Reason)
		ep.GetAttributes().Put(attrmodels.ModelsAttributeKey, attrmodels.ModelDataCollection{{ID: "m"}, {ID: "new"}})
		require.Equal(t, "model-unavailable", health().Reason)
	})
}

func TestBusyProbeBackoff(t *testing.T) {
	p := newMonitor(t, `{"maxObservationAge":"3m"}`)
	now := time.Now()
	md := &fwkdl.EndpointMetadata{ID: fwkdl.ID{Name: "busy"}}
	s := &endpointState{endpoint: fwkdl.NewEndpoint(md, nil), metadata: md, discoveredAt: now, health: InferenceHealth{Model: "m"}}
	defer healthUp.DeleteLabelValues(p.labels(s)...)
	for _, delay := range []time.Duration{time.Minute, 2 * time.Minute, p.maxDelay} {
		s.jitter = 0
		require.False(t, p.due(s, now.Add(delay-time.Nanosecond)))
		s.jitter = 0.1
		require.False(t, p.due(s, now.Add(delay)))
		require.True(t, p.due(s, now.Add(delay*11/10)))
		now = now.Add(delay * 11 / 10)
		p.observeLocked(s, "timeout", now)
	}
}

func TestBusinessOutputSupersedesProbe(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		p := newMonitor(t, "{}")
		started := make(chan struct{}, 1)
		p.client.Transport = fake.CreateHTTPClient(func(r *http.Request) (*http.Response, error) {
			started <- struct{}{}
			<-r.Context().Done()
			return nil, r.Context().Err()
		}).Transport
		ep := addEndpoint(t, p, "worker")
		req := &fwksched.InferenceRequest{TargetModel: "other"}
		resp := &fwkrh.Response{
			EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural,
			Headers:     map[string]string{reqcommon.PseudoHeaderStatus: "200"},
			ReqMetadata: map[string]any{metadata.DestinationEndpointNamespace: map[string]any{metadata.DestinationEndpointServedKey: "worker:8000"}},
		}
		resp.Usage.CompletionTokens = 1
		output := func() {
			resp.ReceivedTimestamp = time.Now()
			p.ResponseBody(t.Context(), req, resp, ep.GetMetadata())
		}
		output()
		req.TargetModel = "m"
		resp.TerminationCause = fwkrh.TerminationCauseClientDisconnect
		output()
		resp.TerminationCause = fwkrh.TerminationCauseNatural
		resp.EndOfStream = false
		output()
		require.Zero(t, testutil.CollectAndCount(healthUp))
		resp.EndOfStream = true
		output()
		time.Sleep(30 * time.Second)
		output()
		time.Sleep(50 * time.Second)
		synctest.Wait()
		require.Empty(t, started)
		select {
		case <-started:
		case <-time.After(7 * time.Second):
			t.Fatal("probe did not leave time for its timeout before expiry")
		}
		output()
		time.Sleep(4 * time.Second)
		synctest.Wait()
		h, ok := fwkdl.ReadAttribute[*InferenceHealth](ep.GetAttributes(), p.key)
		require.True(t, ok)
		require.Equal(t, "business-output", h.Reason)
		require.True(t, h.Known && h.Up)
		require.True(t, h.ObservedAt.Equal(resp.ReceivedTimestamp))
	})
}

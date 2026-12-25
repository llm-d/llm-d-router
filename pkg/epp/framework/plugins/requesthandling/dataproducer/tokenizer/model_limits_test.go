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

package tokenizer

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

func TestDiscoveredModelLimits(t *testing.T) {
	var limit atomic.Int64
	limit.Store(265088)
	var bad atomic.Bool
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		require.Equal(t, "/v1/models", r.URL.Path)
		if bad.Load() {
			http.Error(w, "unavailable", http.StatusServiceUnavailable)
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"data": []any{map[string]any{"id": "glm", "max_model_len": limit.Load()}}})
	}))
	defer server.Close()
	host, port, _ := net.SplitHostPort(server.Listener.Addr().String())
	p, err := newDiscoveredEndpointPicker(&endpointDiscoveryConfig{DiscoverModelLimits: true, MinModelLen: 250000, ContextLimitLabel: "render-limit"})
	require.NoError(t, err)
	ep := discoveredEndpointWithRank("a", host, port, 0, map[string]string{"render-limit": "265088"})
	require.NoError(t, p.Upsert(ep.GetMetadata()))
	_, err = p.Pick("")
	require.Error(t, err, "unknown capacity must not be selectable")
	p.refreshModelLimits(context.Background(), server.Client(), "glm")
	_, err = p.Pick("")
	require.NoError(t, err)
	limit.Store(240000)
	p.refreshModelLimits(context.Background(), server.Client(), "glm")
	_, err = p.Pick("")
	require.Error(t, err, "shrunk capacity must be excluded")
	limit.Store(300000)
	p.refreshModelLimits(context.Background(), server.Client(), "glm")
	_, err = p.Pick("")
	require.NoError(t, err)
	bad.Store(true)
	p.refreshModelLimits(context.Background(), server.Client(), "glm")
	_, err = p.Pick("")
	require.Error(t, err, "failed metadata refresh must not retain an unverified target")
	p.Delete(ep.GetMetadata())
	require.Empty(t, p.capabilities)
}

func TestModelLimitLabelValidation(t *testing.T) {
	for _, v := range []string{"", "0", "-1", "not-a-number"} {
		p, err := newDiscoveredEndpointPicker(&endpointDiscoveryConfig{ContextLimitLabel: "limit", MinModelLen: 200000})
		require.NoError(t, err)
		ep := discoveredEndpointWithRank("a", "127.0.0.1", "8000", 0, map[string]string{"limit": v})
		require.Error(t, p.Upsert(ep.GetMetadata()))
	}
	p, err := newDiscoveredEndpointPicker(&endpointDiscoveryConfig{ContextLimitLabel: "limit", MinModelLen: 300000})
	require.NoError(t, err)
	ep := discoveredEndpointWithRank("a", "127.0.0.1", "8000", 0, map[string]string{"limit": "265088"})
	require.NoError(t, p.Upsert(ep.GetMetadata()))
	_, err = p.Pick("")
	require.Error(t, err)
}

func TestRenderOnlyBudgetPreservesPayload(t *testing.T) {
	for _, completions := range []bool{false, true} {
		for _, enabled := range []bool{false, true} {
			t.Run(fmt.Sprintf("completions=%t/prefillOnly=%t", completions, enabled), func(t *testing.T) {
				payload := fwkrequest.PayloadMap{"max_tokens": 32000, "max_completion_tokens": 32000, "min_tokens": 5}
				path := chatRenderPath
				if completions {
					payload["prompt"] = "unchanged"
					path = completionsRenderPath
				} else {
					payload["messages"] = []any{map[string]any{"role": "user", "content": "unchanged"}}
				}
				before, err := json.Marshal(payload)
				require.NoError(t, err)
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					var body map[string]any
					if !assert.NoError(t, json.NewDecoder(r.Body).Decode(&body)) {
						return
					}
					assert.Equal(t, path, r.URL.Path)
					wantMax, wantMin := float64(32000), float64(5)
					if enabled {
						wantMax, wantMin = 1, 0
					}
					assert.Equal(t, wantMax, body["max_tokens"])
					assert.Equal(t, wantMax, body["max_completion_tokens"])
					assert.Equal(t, wantMin, body["min_tokens"])
					if completions {
						assert.Equal(t, "unchanged", body["prompt"])
					} else {
						assert.Equal(t, payload["messages"], body["messages"])
					}
					w.Header().Set("Content-Type", "application/json")
					if completions {
						_, _ = w.Write([]byte(`[{"token_ids":[1,2,3]}]`))
					} else {
						_, _ = w.Write([]byte(`{"token_ids":[1,2,3]}`))
					}
				}))
				defer server.Close()
				r, err := newVLLMHTTPRenderer(&vllmConfig{URL: server.URL, PrefillOnly: enabled})
				require.NoError(t, err)
				if completions {
					_, _, err = r.Render(context.Background(), payload)
				} else {
					_, _, err = r.RenderChat(context.Background(), payload)
				}
				require.NoError(t, err)
				after, err := json.Marshal(payload)
				require.NoError(t, err)
				require.Equal(t, before, after)
			})
		}
	}
}

func TestModelLimitProbeDeadline(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { <-r.Context().Done() }))
	defer server.Close()
	host, port, _ := net.SplitHostPort(server.Listener.Addr().String())
	p, _ := newDiscoveredEndpointPicker(&endpointDiscoveryConfig{DiscoverModelLimits: true})
	require.NoError(t, p.Upsert(discoveredEndpoint("a", host, port).GetMetadata()))
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	p.refreshModelLimits(ctx, server.Client(), "glm")
	_, err := p.Pick("")
	require.Error(t, err)
}

func TestRenderOnlyBudgetPreservesTruncation(t *testing.T) {
	for _, path := range []string{chatRenderPath, completionsRenderPath} {
		for _, truncate := range []any{float64(-1), json.Number("-1"), 100} {
			t.Run(fmt.Sprintf("%s/truncate=%v", path, truncate), func(t *testing.T) {
				payload := fwkrequest.PayloadMap{"max_tokens": 20, "max_completion_tokens": 20, "min_tokens": 5, "truncate_prompt_tokens": truncate}
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					var body map[string]any
					if !assert.NoError(t, json.NewDecoder(r.Body).Decode(&body)) {
						return
					}
					assert.Equal(t, float64(20), body["max_tokens"])
					assert.Equal(t, float64(20), body["max_completion_tokens"])
					assert.Equal(t, float64(5), body["min_tokens"])
					_, _ = w.Write([]byte(`{}`))
				}))
				defer server.Close()
				renderer, err := newVLLMHTTPRenderer(&vllmConfig{URL: server.URL, PrefillOnly: true})
				require.NoError(t, err)
				var out map[string]any
				require.NoError(t, renderer.postJSON(t.Context(), path, payload, time.Second, &out))
			})
		}
	}
}

func TestRenderOnlyBudgetKeepsRawEnvelopeContent(t *testing.T) {
	const tools = `[{"type":"function","function":{"name":"lookup","parameters":{"z":{"type":"string"},"a":{"type":"integer"}}}}]`
	for _, tc := range []struct {
		name     string
		payload  string
		wantMax  string
		wantMin  string
		wantComp string
	}{
		{"caps budget", `{"model":"adapter","messages":[{"role":"user","content":"hi"}],"tools":` + tools + `,"max_tokens":32000,"max_completion_tokens":32000,"min_tokens":5}`, "1", "0", "1"},
		{"null truncation caps budget", `{"model":"adapter","tools":` + tools + `,"max_tokens":32000,"truncate_prompt_tokens":null}`, "1", "", ""},
		{"truncation keeps budget", `{"model":"adapter","tools":` + tools + `,"max_tokens":32000,"min_tokens":5,"truncate_prompt_tokens":-1}`, "32000", "5", ""},
		{"adds budget when absent", `{"model":"adapter","tools":` + tools + `}`, "1", "", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			out, err := renderOnlyBudget(chatRenderPath, []byte(tc.payload))
			require.NoError(t, err)
			var envelope map[string]json.RawMessage
			require.NoError(t, json.Unmarshal(out, &envelope))
			assert.Equal(t, tc.wantMax, string(envelope["max_tokens"]))
			assert.Equal(t, tc.wantMin, string(envelope["min_tokens"]))
			assert.Equal(t, tc.wantComp, string(envelope["max_completion_tokens"]))
			assert.Equal(t, tools, string(envelope["tools"]), "nested key order must survive")
			assert.Equal(t, `"adapter"`, string(envelope["model"]))
		})
	}
	_, err := renderOnlyBudget(chatRenderPath, []byte(`[1,2]`))
	require.Error(t, err)
}

func TestRenderOnlyBudgetAppliesToRawPayload(t *testing.T) {
	var seen map[string]json.RawMessage
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, chatRenderPath, r.URL.Path)
		assert.NoError(t, json.NewDecoder(r.Body).Decode(&seen))
		_, _ = w.Write([]byte(`{"token_ids":[1,2,3]}`))
	}))
	defer server.Close()
	renderer, err := newVLLMHTTPRenderer(&vllmConfig{URL: server.URL, PrefillOnly: true})
	require.NoError(t, err)
	raw := fwkrequest.RawPayload(`{"model":"adapter","messages":[{"role":"user","content":"hi"}],"max_tokens":32000}`)
	tokens, _, err := renderer.RenderChat(context.Background(), raw)
	require.NoError(t, err)
	assert.Equal(t, []uint32{1, 2, 3}, tokens)
	assert.Equal(t, "1", string(seen["max_tokens"]))
	assert.Equal(t, `[{"role":"user","content":"hi"}]`, string(seen["messages"]))
}

func TestRenderOnlyBudgetCapsResponsesOutput(t *testing.T) {
	for _, tc := range []struct {
		name    string
		payload string
		want    string
	}{
		{"caps budget", `{"model":"adapter","input":"hi","max_output_tokens":1020}`, "1"},
		{"disabled truncation caps budget", `{"model":"adapter","input":"hi","max_output_tokens":1020,"truncation":"disabled"}`, "1"},
		{"auto truncation keeps budget", `{"model":"adapter","input":"hi","max_output_tokens":1020,"truncation":"auto"}`, "1020"},
		{"null truncation keeps budget", `{"model":"adapter","input":"hi","max_output_tokens":1020,"truncation":null}`, "1020"},
		{"leaves budget absent", `{"model":"adapter","input":"hi"}`, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var seen map[string]json.RawMessage
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				assert.Equal(t, responsesRenderPath, r.URL.Path)
				assert.NoError(t, json.NewDecoder(r.Body).Decode(&seen))
				_, _ = w.Write([]byte(`{"token_ids":[1,2,3]}`))
			}))
			defer server.Close()
			renderer, err := newVLLMHTTPRenderer(&vllmConfig{URL: server.URL, PrefillOnly: true})
			require.NoError(t, err)
			_, _, err = renderer.RenderResponses(t.Context(), fwkrequest.RawPayload(tc.payload))
			require.NoError(t, err)
			assert.Equal(t, tc.want, string(seen["max_output_tokens"]))
			assert.Equal(t, `"hi"`, string(seen["input"]))
		})
	}
}

func TestRenderOnlyBudgetDropsEnabledMessagesThinking(t *testing.T) {
	const enabled = `{"type":"enabled","budget_tokens":1024}`
	for _, tc := range []struct {
		name     string
		path     string
		thinking string
		want     string
	}{
		{"drops enabled", messagesRenderPath, enabled, ""},
		{"keeps disabled", messagesRenderPath, `{"type":"disabled"}`, `{"type":"disabled"}`},
		{"keeps adaptive", messagesRenderPath, `{"type":"adaptive"}`, `{"type":"adaptive"}`},
		{"chat keeps thinking", chatRenderPath, enabled, enabled},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var seen map[string]json.RawMessage
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				assert.Equal(t, tc.path, r.URL.Path)
				assert.NoError(t, json.NewDecoder(r.Body).Decode(&seen))
				_, _ = w.Write([]byte(`{"token_ids":[1,2,3]}`))
			}))
			defer server.Close()
			renderer, err := newVLLMHTTPRenderer(&vllmConfig{URL: server.URL, PrefillOnly: true})
			require.NoError(t, err)
			payload := fwkrequest.RawPayload(`{"model":"adapter","messages":[{"role":"user","content":"hi"}],"max_tokens":1500,"thinking":` + tc.thinking + `}`)
			if tc.path == messagesRenderPath {
				_, _, err = renderer.RenderMessages(t.Context(), payload)
			} else {
				_, _, err = renderer.RenderChat(t.Context(), payload)
			}
			require.NoError(t, err)
			assert.Equal(t, "1", string(seen["max_tokens"]))
			assert.Equal(t, tc.want, string(seen["thinking"]))
		})
	}
}

func TestModelLimitsProbeSharedRendererOnce(t *testing.T) {
	var calls atomic.Int64
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		_, _ = w.Write([]byte(`{"data":[{"id":"glm","max_model_len":300000}]}`))
	}))
	defer server.Close()
	host, port, err := net.SplitHostPort(server.Listener.Addr().String())
	require.NoError(t, err)
	p, err := newDiscoveredEndpointPicker(&endpointDiscoveryConfig{DiscoverModelLimits: true})
	require.NoError(t, err)
	a := discoveredEndpointWithRank("a", host, port, 0, nil)
	b := discoveredEndpointWithRank("b", host, port, 1, nil)
	require.NoError(t, p.Upsert(a.GetMetadata()))
	require.NoError(t, p.Upsert(b.GetMetadata()))

	p.refreshModelLimits(t.Context(), server.Client(), "glm")
	require.Equal(t, int64(1), calls.Load())
	for _, c := range p.capabilities {
		assert.Equal(t, 300000, c.observed)
	}
}

func TestModelLimitEndpointReplacement(t *testing.T) {
	p, err := newDiscoveredEndpointPicker(&endpointDiscoveryConfig{DiscoverModelLimits: true})
	require.NoError(t, err)
	h := newEndpointDiscoveryHandler(plugin.TypedName{Type: PluginType, Name: "test"}, p)
	old := discoveredEndpoint("a", "127.0.0.1", "8000")
	replacement := discoveredEndpoint("a", "127.0.0.1", "8000")
	require.NoError(t, h.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: old}))
	c := p.capabilities[old.GetMetadata().ID.String()]
	c.observed, c.refreshed = 300000, time.Now()
	require.NoError(t, h.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: old}))
	_, err = p.Pick("")
	require.NoError(t, err, "same-object updates must preserve observations")
	require.NoError(t, h.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: replacement}))
	require.NoError(t, h.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: old}))
	_, err = p.Pick("")
	require.Error(t, err, "replacement must be probed before selection")
	require.NotSame(t, c, p.capabilities[replacement.GetMetadata().ID.String()], "in-flight probes must lose their generation")
}

func TestModelLimitStaleProbeCannotResurrectDeletedEndpoint(t *testing.T) {
	started, release := make(chan struct{}), make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		close(started)
		<-release
		_, _ = w.Write([]byte(`{"data":[{"id":"glm","max_model_len":300000}]}`))
	}))
	defer server.Close()
	host, port, _ := net.SplitHostPort(server.Listener.Addr().String())
	p, _ := newDiscoveredEndpointPicker(&endpointDiscoveryConfig{DiscoverModelLimits: true})
	ep := discoveredEndpoint("a", host, port)
	require.NoError(t, p.Upsert(ep.GetMetadata()))
	done := make(chan struct{})
	go func() { p.refreshModelLimits(context.Background(), server.Client(), "glm"); close(done) }()
	<-started
	p.Delete(ep.GetMetadata())
	require.NoError(t, p.Upsert(ep.GetMetadata()))
	close(release)
	<-done
	_, err := p.Pick("")
	require.Error(t, err)
}

func TestReadModelLimitRejectsWrongModelAndInvalidMetadata(t *testing.T) {
	for _, body := range []string{`{"data":[{"id":"other","max_model_len":300000}]}`, `{"data":[{"id":"glm","max_model_len":0}]}`, `{"data":[{"id":"glm","max_model_len":"300000"}]}`, "invalid"} {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { _, _ = w.Write([]byte(body)) }))
		_, err := readModelLimit(context.Background(), server.Client(), server.URL, "glm")
		require.Error(t, err)
		server.Close()
	}
}

func TestModelLimitEligibility(t *testing.T) {
	now := time.Now()
	for _, tc := range []struct {
		name       string
		config     endpointDiscoveryConfig
		capability renderCapability
		want       bool
	}{
		{"defaults", endpointDiscoveryConfig{}, renderCapability{}, true},
		{"unknown", endpointDiscoveryConfig{DiscoverModelLimits: true}, renderCapability{}, false},
		{"fresh", endpointDiscoveryConfig{DiscoverModelLimits: true, MinModelLen: 100}, renderCapability{observed: 100, refreshed: now}, true},
		{"stale", endpointDiscoveryConfig{DiscoverModelLimits: true}, renderCapability{observed: 100, refreshed: now.Add(-modelLimitFreshness - time.Second)}, false},
		{"label bounds observed", endpointDiscoveryConfig{DiscoverModelLimits: true, MinModelLen: 100}, renderCapability{declared: 99, observed: 200, refreshed: now}, false},
		{"observed bounds label", endpointDiscoveryConfig{DiscoverModelLimits: true, MinModelLen: 100}, renderCapability{declared: 200, observed: 99, refreshed: now}, false},
		{"label only", endpointDiscoveryConfig{MinModelLen: 100, ContextLimitLabel: "limit"}, renderCapability{declared: 100}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p, err := newDiscoveredEndpointPicker(&tc.config)
			require.NoError(t, err)
			require.Equal(t, tc.want, p.eligible(&tc.capability, now))
		})
	}
	for _, cfg := range []endpointDiscoveryConfig{{MinModelLen: -1}, {MinModelLen: 100}} {
		_, err := newDiscoveredEndpointPicker(&cfg)
		require.Error(t, err)
	}
}

func TestOmitMMKwargs(t *testing.T) {
	for _, tc := range []struct{ name, payload, want string }{
		{"appends", `{"model":"m","messages":[]}`, `{"model":"m","messages":[],"return_mm_kwargs":false,"mm_payload":"none"}`},
		{"empty object", `{ }`, `{ "return_mm_kwargs":false,"mm_payload":"none"}`},
		{"trailing space", "{\"model\":\"m\"}\n", "{\"model\":\"m\",\"return_mm_kwargs\":false,\"mm_payload\":\"none\"}\n"},
		{"client values lose", `{"return_mm_kwargs":true,"mm_payload":"tensors"}`, `{"return_mm_kwargs":true,"mm_payload":"tensors","return_mm_kwargs":false,"mm_payload":"none"}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			out, err := omitMMKwargs([]byte(tc.payload))
			require.NoError(t, err)
			assert.Equal(t, tc.want, string(out))
		})
	}
	for _, bad := range []string{`[1,2]`, ``, `"x"`} {
		_, err := omitMMKwargs([]byte(bad))
		require.Error(t, err, bad)
	}
}

func TestOmitMMKwargsAppliesToRawPayload(t *testing.T) {
	var seen map[string]json.RawMessage
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.NoError(t, json.NewDecoder(r.Body).Decode(&seen))
		_, _ = w.Write([]byte(`{"token_ids":[1,2,3]}`))
	}))
	defer server.Close()
	renderer, err := newVLLMHTTPRenderer(&vllmConfig{URL: server.URL, PrefillOnly: true, OmitMMKwargs: true})
	require.NoError(t, err)
	raw := fwkrequest.RawPayload(`{"model":"adapter","messages":[{"role":"user","content":"hi"}],"max_tokens":32000}`)
	_, _, err = renderer.RenderChat(context.Background(), raw)
	require.NoError(t, err)
	assert.Equal(t, "false", string(seen["return_mm_kwargs"]))
	assert.Equal(t, `"none"`, string(seen["mm_payload"]))
	assert.Equal(t, "1", string(seen["max_tokens"]))
	assert.Equal(t, `[{"role":"user","content":"hi"}]`, string(seen["messages"]))
}

func TestOmitMMKwargsCap(t *testing.T) {
	t.Run("valid_sizes", func(t *testing.T) {
		for _, tc := range []struct {
			name       string
			payloadLen int
			wantCap    int
		}{
			{"zero", 0, len(omitMMKwargsFields) + 1},
			{"small", 16, 16 + len(omitMMKwargsFields) + 1},
			{"max_allowed", maxOmitMMKwargsPayloadBytes, math.MaxInt},
		} {
			t.Run(tc.name, func(t *testing.T) {
				got, err := omitMMKwargsCap(tc.payloadLen)
				require.NoError(t, err)
				assert.Equal(t, tc.wantCap, got)
			})
		}
	})
	t.Run("invalid_sizes", func(t *testing.T) {
		for _, tc := range []struct {
			name       string
			payloadLen int
		}{
			{"one_over_max", maxOmitMMKwargsPayloadBytes + 1},
			{"max_int", math.MaxInt},
			{"negative", -1},
		} {
			t.Run(tc.name, func(t *testing.T) {
				got, err := omitMMKwargsCap(tc.payloadLen)
				require.Error(t, err)
				assert.Zero(t, got)
			})
		}
	})
}

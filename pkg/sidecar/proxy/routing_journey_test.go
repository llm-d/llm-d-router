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
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/endpointhealth"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/disagg"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

// The scheduler, load producer, sidecar dispatch and connector are real.
// The gateway header copy, worker HTTP handlers and response callbacks are simulated.
type routingJourney struct {
	prefill, decode fwksched.Endpoint
	load            *inflightload.InFlightLoadProducer
}

func newRoutingJourney(t *testing.T) routingJourney {
	t.Helper()
	endpoint := func(role, address string) fwksched.Endpoint {
		return fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:      k8stypes.NamespacedName{Namespace: "default", Name: role},
			Address: address, Port: "8000", Labels: map[string]string{bylabel.RoleLabel: role},
		}, &fwkdl.Metrics{}, fwkdl.NewAttributes())
	}
	handle := plugin.NewEppHandle(t.Context(), nil, plugin.WithMetricsRecorder(prometheus.NewRegistry()))
	producer, err := inflightload.InFlightLoadProducerFactory(t.Name(), json.NewDecoder(strings.NewReader("{}")), handle)
	require.NoError(t, err)
	return routingJourney{endpoint(bylabel.RolePrefill, "127.0.0.5"), endpoint(bylabel.RoleDecode, "127.0.0.6"), producer.(*inflightload.InFlightLoadProducer)}
}

func (j routingJourney) schedule(t *testing.T, id, body, mode string, available bool, prompts ...[]uint32) (*fwksched.InferenceRequest, error) {
	t.Helper()
	const prefill = fwksched.DefaultPrefillProfile
	h := disagg.NewDisaggProfileHandler("decode", prefill, "", &disagg.AlwaysDisaggPDDecider{}, nil)
	if mode == "local" {
		h = disagg.NewDisaggProfileHandler("decode", prefill, "", nil, nil)
	}
	if mode == "prefill_first" {
		h = disagg.NewDisaggProfileHandler("decode", prefill, "", nil, nil).WithStageOrder(disagg.StageOrderPrefillFirst)
	}
	profiles := map[string]fwksched.SchedulerProfile{
		"decode": scheduling.NewSchedulerProfile().WithFilters(bylabel.NewDecodeRole()).WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints)),
		prefill:  scheduling.NewSchedulerProfile().WithFilters(bylabel.NewPrefillRole()).WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints)),
	}
	scheduler := scheduling.NewSchedulerWithConfig(scheduling.NewSchedulerConfig(h, profiles))
	var payload fwkrequest.PayloadMap
	var parsed fwkrequest.CompletionsRequest
	require.NoError(t, json.Unmarshal([]byte(body), &payload))
	require.NoError(t, json.Unmarshal([]byte(body), &parsed))
	req := &fwksched.InferenceRequest{RequestID: id, TargetModel: "m", Headers: map[string]string{":path": reqcommon.PathCompletions},
		Body: &fwkrequest.InferenceRequestBody{Completions: &parsed, Payload: payload}}
	if len(prompts) > 0 {
		req.Body.TokenizedRequest = fwkrequest.NewTokenizedRequest(prompts)
	}
	pods := []fwksched.Endpoint{j.decode}
	if available {
		pods = append(pods, j.prefill)
	}
	result, err := scheduler.Schedule(t.Context(), req, pods)
	if err != nil {
		return nil, err
	}
	require.NoError(t, h.PreRequest(t.Context(), req, result))
	require.NoError(t, j.load.PreRequest(t.Context(), req, result))
	req.SchedulingResult = result
	return req, nil
}

func (j routingJourney) checkLoad(t *testing.T, p, d int64) {
	t.Helper()
	for _, v := range []struct {
		endpoint fwksched.Endpoint
		expected int64
	}{{j.prefill, p}, {j.decode, d}} {
		id := v.endpoint.GetMetadata().ID.String()
		requests, tokens := j.load.LocalInFlightLoad(id)
		require.Equal(t, v.expected, requests, id)
		if requests == 0 {
			require.Zero(t, tokens, id)
		}
	}
}

const journeyBody = `{"model":"m","prompt":"oak","cache_salt":"partition-a","max_tokens":9}`

// The next scheduling decision sees both counters during streaming. A final
// zero would hide a duplicate callback that released the other request.
func TestRouterJourneyOverlappingReservations(t *testing.T) {
	for _, order := range []string{"decode_first", "prefill_first"} {
		t.Run(order, func(t *testing.T) {
			j := newRoutingJourney(t)
			first, err := j.schedule(t, "A", journeyBody, order, true, []uint32{1, 2})
			require.NoError(t, err)
			second, err := j.schedule(t, "B", strings.Replace(journeyBody, "oak", "pine", 1), order, true, []uint32{5, 6, 7})
			require.NoError(t, err)
			check := func(p, d, pTokens, dTokens int64) {
				t.Helper()
				j.checkLoad(t, p, d)
				_, gotP := j.load.LocalInFlightLoad(j.prefill.GetMetadata().ID.String())
				_, gotD := j.load.LocalInFlightLoad(j.decode.GetMetadata().ID.String())
				require.Equal(t, pTokens, gotP, "prefill tokens")
				require.Equal(t, dTokens, gotD, "decode tokens")
			}
			check(2, 2, 5, 5)
			// One request is streaming while the other still owns both reservations.
			start := &fwkrh.Response{StartOfStream: true}
			end := &fwkrh.Response{EndOfStream: true}
			j.load.ResponseBody(t.Context(), first, start, nil)
			check(1, 2, 3, 3)
			j.load.ResponseBody(t.Context(), first, start, nil)
			check(1, 2, 3, 3)
			j.load.ResponseBody(t.Context(), first, end, nil)
			check(1, 1, 3, 3)
			j.load.ResponseBody(t.Context(), first, end, nil)
			j.load.ResponseBody(t.Context(), first, start, nil)
			check(1, 1, 3, 3)
			j.load.ResponseBody(t.Context(), second, end, nil)
			check(0, 0, 0, 0)
		})
	}
}

// A prefill header records the scheduler's decision. Only the worker requests
// show whether the connector honored it and forwarded the same prompt.
func TestRouterJourneyDispatch(t *testing.T) {
	for _, tc := range []struct {
		name, mode, connector string
		noPrefill, fail       bool
	}{
		{"nixl", "decode_first", constants.KVConnectorNIXLV2, false, false},
		{"prefill_first", "prefill_first", constants.KVConnectorNIXLV2, false, false},
		{"mooncake", "decode_first", constants.KVConnectorMooncake, false, false},
		{"prefill_failure", "decode_first", constants.KVConnectorNIXLV2, false, true},
		{"required_unavailable", "decode_first", constants.KVConnectorNIXLV2, true, false},
		{"local_with_prefill_available", "local", constants.KVConnectorNIXLV2, false, false},
		{"optional_local", "local", constants.KVConnectorNIXLV2, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			j := newRoutingJourney(t)
			req, err := j.schedule(t, t.Name(), journeyBody, tc.mode, !tc.noPrefill)
			if tc.noPrefill && tc.mode != "local" {
				require.ErrorContains(t, err, "prefill")
				return
			}
			require.NoError(t, err)
			if tc.mode == "local" {
				j.checkLoad(t, 0, 1)
			} else {
				j.checkLoad(t, 1, 1)
			}
			result := j.serve(t, req, journeyBody, tc.connector, tc.mode != "local", tc.fail)
			result.Body.Close()
		})
	}
}

func (j routingJourney) serve(t *testing.T, req *fwksched.InferenceRequest, body, connector string, remote, fail bool) *http.Response {
	t.Helper()
	host := func(p fwksched.Endpoint) string {
		return net.JoinHostPort(p.GetMetadata().Address, p.GetMetadata().Port)
	}
	target := host(j.prefill)
	if remote {
		require.Equal(t, target, req.Headers[routing.PrefillEndpointHeader])
	} else {
		require.Empty(t, req.Headers[routing.PrefillEndpointHeader])
	}
	server := NewProxy(Config{DecoderURL: &url.URL{Scheme: "http", Host: host(j.decode)}, KVConnector: connector})
	server.allowlistValidator = &AllowlistValidator{}
	server.mooncakeEngineIDs.Add(target, map[string]string{"0": "engine-a"})
	// Mooncake dispatches concurrently. A real decoder waits for the transfer.
	available := make(chan struct{}, 1)
	var mu sync.Mutex
	sent := map[string][]map[string]any{}
	worker := func(role string) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var payload map[string]any
			if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
				t.Error(err)
				http.Error(w, "invalid request", 400)
				return
			}
			mu.Lock()
			sent[role] = append(sent[role], payload)
			mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			if role == "prefill" {
				select {
				case available <- struct{}{}:
				default:
				}
				if fail {
					w.WriteHeader(http.StatusServiceUnavailable)
					_, _ = io.WriteString(w, `{"error":{"message":"no capacity"}}`)
					return
				}
				_, _ = io.WriteString(w, `{"kv_transfer_params":{"remote_host":"producer-a","remote_block_ids":[41,73]}}`)
				return
			}
			if connector == constants.KVConnectorMooncake && payload[reqcommon.FieldKVTransferParams] != nil {
				select {
				case <-available:
				case <-time.After(5 * time.Second):
					t.Error("decode requested transfer but no prefill arrived")
					return
				}
			}
			_, _ = io.WriteString(w, `{"id":"from-decode","choices":[{"text":"answer"}]}`)
		})
	}
	server.prefillerProxies.Add(target, worker("prefill"))
	// Keep the actual proxy transport that records the decode handoff.
	decoder := server.createDecoderProxyHandler(server.config.DecoderURL, false)
	decoder.Transport = headerTimeoutTransport{next: roundTripperFunc(func(q *http.Request) (*http.Response, error) {
		out := httptest.NewRecorder()
		worker("decode").ServeHTTP(out, q)
		reply := out.Result()
		reply.Request = q
		return reply, nil
	})}
	server.decoderProxy = decoder
	r := httptest.NewRequestWithContext(t.Context(), http.MethodPost, reqcommon.PathCompletions, strings.NewReader(body))
	for k, v := range req.Headers {
		if !strings.HasPrefix(k, ":") {
			r.Header.Set(k, v)
		}
	}
	w := httptest.NewRecorder()
	server.disaggregatedPrefillHandler(reqcommon.APITypeCompletions)(w, r)

	mu.Lock()
	defer mu.Unlock()
	t.Logf("HTTP %d, prefill calls %d, decode calls %d", w.Code, len(sent["prefill"]), len(sent["decode"]))
	if remote {
		require.Len(t, sent["prefill"], 1, "selected and charged prefill must receive the request")
	} else {
		require.Empty(t, sent["prefill"])
	}
	if fail {
		require.Empty(t, sent["decode"])
		require.Equal(t, routing.StagePrefill, w.Header().Get(routing.FailedStageHeader))
		require.Equal(t, http.StatusServiceUnavailable, w.Code)
		require.Contains(t, w.Body.String(), "no capacity")
		return w.Result()
	}
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	require.JSONEq(t, `{"id":"from-decode","choices":[{"text":"answer"}]}`, w.Body.String())
	require.Len(t, sent["decode"], 1)
	var input map[string]any
	require.NoError(t, json.Unmarshal([]byte(body), &input))
	for role, calls := range sent {
		for _, key := range []string{"model", "prompt", "cache_salt"} {
			require.Equal(t, input[key], calls[0][key], "%s %s", role, key)
		}
	}
	decode := sent["decode"][0]
	require.Equal(t, input["max_tokens"], decode["max_tokens"])
	if !remote {
		require.Nil(t, decode[reqcommon.FieldKVTransferParams])
		return w.Result()
	}
	prefill := sent["prefill"][0]
	require.Equal(t, float64(1), prefill["max_tokens"])
	kv, ok := decode[reqcommon.FieldKVTransferParams].(map[string]any)
	require.True(t, ok)
	if connector == constants.KVConnectorNIXLV2 {
		require.Equal(t, "producer-a", kv["remote_host"])
		require.Equal(t, []any{float64(41), float64(73)}, kv["remote_block_ids"])
	} else {
		issued, ok := prefill[reqcommon.FieldKVTransferParams].(map[string]any)
		require.True(t, ok)
		require.NotEmpty(t, issued[requestFieldTransferID])
		require.Equal(t, issued[requestFieldTransferID], kv[requestFieldTransferID])
		require.Equal(t, "engine-a", kv["remote_engine_id"])
	}
	return w.Result()
}

// Replay the actual sidecar response headers into the EPP filter. Delay only
// their delivery to the filter, then withhold or deliver the response body.
func TestRouterJourneyHealthHandoff(t *testing.T) {
	for _, mode := range []string{"stalled", "progress", "completed"} {
		t.Run(mode, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				j := newRoutingJourney(t)
				req, err := j.schedule(t, t.Name(), journeyBody, "decode_first", true)
				require.NoError(t, err)
				filter, err := endpointhealth.Factory("health", json.NewDecoder(strings.NewReader(
					`{"pollFailureThreshold":0,"responseFailureThreshold":0,"stallDuration":"5s","stallMinRequests":1}`)), nil)
				require.NoError(t, err)
				health := filter.(*endpointhealth.EndpointHealthFilter)
				require.NoError(t, health.PreRequest(t.Context(), req, req.SchedulingResult))
				peer := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "peer"},
					Address: "127.0.0.7", Port: "8000"}, &fwkdl.Metrics{}, fwkdl.NewAttributes())
				candidates := func() []fwksched.Endpoint {
					return health.Filter(t.Context(), req, []fwksched.Endpoint{j.decode, peer})
				}
				time.Sleep(20 * time.Second)
				require.Len(t, candidates(), 2, "decode blamed during remote prefill")
				result := j.serve(t, req, journeyBody, constants.KVConnectorNIXLV2, true, false)
				defer result.Body.Close()
				h := journeyHeaders(result)
				require.Equal(t, routing.StageNonePrefilled, h[routing.FailedStageHeader])
				event := &fwkrh.Response{RequestID: req.RequestID, Headers: h}
				health.ResponseHeader(t.Context(), req, event, j.decode.GetMetadata())
				time.Sleep(4 * time.Second)
				require.Len(t, candidates(), 2)
				if mode != "stalled" {
					event.EndOfStream = mode == "completed"
					event.TerminationCause = fwkrh.TerminationCauseNatural
					health.ResponseBody(t.Context(), req, event, j.decode.GetMetadata())
				}
				time.Sleep(2 * time.Second)
				if mode == "progress" {
					for range 3 {
						require.Len(t, candidates(), 2, "output must renew progress")
						health.ResponseBody(t.Context(), req, event, j.decode.GetMetadata())
						time.Sleep(4 * time.Second)
					}
					require.Len(t, candidates(), 2)
					time.Sleep(2 * time.Second)
				}
				if mode == "completed" {
					time.Sleep(10 * time.Second)
					require.Len(t, candidates(), 2)
					return
				}
				kept := candidates()
				require.Len(t, kept, 1)
				require.Equal(t, peer.GetMetadata().ID, kept[0].GetMetadata().ID)
			})
		})
	}
}

func journeyHeaders(result *http.Response) map[string]string {
	h := map[string]string{reqcommon.PseudoHeaderStatus: strconv.Itoa(result.StatusCode)}
	for k := range result.Header {
		h[strings.ToLower(k)] = result.Header.Get(k)
	}
	return h
}

// A 503 from the prefill leg must never quarantine a healthy decode pod.
func TestRouterJourneyFailureAttribution(t *testing.T) {
	j := newRoutingJourney(t)
	req, err := j.schedule(t, t.Name(), journeyBody, "decode_first", true)
	require.NoError(t, err)
	filter, err := endpointhealth.Factory("health", json.NewDecoder(strings.NewReader(
		`{"pollFailureThreshold":0,"responseFailureThreshold":1,"responseFailureCodes":[503],"stallDuration":"0s"}`)), nil)
	require.NoError(t, err)
	health := filter.(*endpointhealth.EndpointHealthFilter)
	require.NoError(t, health.PreRequest(t.Context(), req, req.SchedulingResult))
	result := j.serve(t, req, journeyBody, constants.KVConnectorNIXLV2, true, true)
	defer result.Body.Close()
	event := &fwkrh.Response{RequestID: req.RequestID, Headers: journeyHeaders(result)}
	health.ResponseHeader(t.Context(), req, event, j.decode.GetMetadata())
	kept := health.Filter(t.Context(), req, []fwksched.Endpoint{j.decode, j.prefill})
	require.Len(t, kept, 1)
	require.Equal(t, j.decode.GetMetadata().ID, kept[0].GetMetadata().ID)
}

// The first prompt can be streaming while the other is still prefilling.
// Each selected profile has its own reservation on this combined worker.
func TestRouterJourneySharedWorkerBatch(t *testing.T) {
	j := newRoutingJourney(t)
	j.decode.GetMetadata().Labels[bylabel.RoleLabel] = bylabel.RolePrefillDecode
	const body = `{"model":"m","prompt":["oak","elm"],"max_tokens":9}`
	req, err := j.schedule(t, "batch", body, "decode_first", false, []uint32{1, 2}, []uint32{3, 4, 5})
	require.NoError(t, err)
	check := func(wantRequests, wantTokens int64) {
		t.Helper()
		requests, tokens := j.load.LocalInFlightLoad(j.decode.GetMetadata().ID.String())
		require.Equal(t, wantRequests, requests)
		require.Equal(t, wantTokens, tokens)
	}
	check(2, 10)
	j.load.ResponseBody(t.Context(), req, &fwkrh.Response{StartOfStream: true, BatchPrefill: fwkrh.BatchPrefillPending}, nil)
	check(2, 10)
	j.load.ResponseBody(t.Context(), req, &fwkrh.Response{BatchPrefill: fwkrh.BatchPrefillDone}, nil)
	check(1, 0)
	j.load.ResponseBody(t.Context(), req, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNotObserved}, nil)
	check(0, 0)
}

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

package e2eprediction

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/pdroutepredictor/api"
)

func testEndpoint(name, address, group string, now time.Time) scheduling.Endpoint {
	samples := datalayer.NewScalarSampleUpdate(nil, "test", now, 0)
	samples.Observe(datalayer.ScalarFieldRunningRequestsSize, 0)
	samples.Observe(datalayer.ScalarFieldWaitingQueueSize, 0)
	attributes := datalayer.NewAttributes()
	attributes.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(2, 8, 16))
	return scheduling.NewEndpoint(&datalayer.EndpointMetadata{
		ID:      datalayer.ID{Name: name},
		Address: address,
		Port:    "8000",
		Labels:  map[string]string{vendorLabel: name, kvGroupLabel: group, serialNIXLLabel: "true"},
	}, &datalayer.Metrics{UpdateTime: now, ScalarSamples: samples.Result()}, attributes)
}

func TestProcessResults(t *testing.T) {
	for _, tc := range []struct {
		name, base, winner, wantDecode, wantPrefill   string
		incompatible, stale, missingBaseline, timeout bool
	}{
		{name: "amd_to_nvidia", base: api.AMD, winner: api.APND, wantDecode: api.NVIDIA, wantPrefill: api.AMD},
		{name: "nvidia_to_amd", base: api.NVIDIA, winner: api.NPAD, wantDecode: api.AMD, wantPrefill: api.NVIDIA},
		{name: "whole_request_can_switch", base: api.NVIDIA, winner: api.AMD, wantDecode: api.AMD},
		{name: "kv_group_mismatch", base: api.AMD, winner: api.APND, wantDecode: api.AMD, incompatible: true},
		{name: "stale_load_excludes_candidate", base: api.AMD, winner: api.APND, wantDecode: api.AMD, stale: true},
		{name: "missing_baseline_prediction", base: api.AMD, winner: api.APND, wantDecode: api.AMD, missingBaseline: true},
		{name: "predictor_timeout", base: api.AMD, winner: api.APND, wantDecode: api.AMD, timeout: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			predictor := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var batch api.Batch
				if err := json.NewDecoder(r.Body).Decode(&batch); err != nil {
					http.Error(w, "invalid batch", http.StatusBadRequest)
					return
				}
				if tc.timeout {
					<-r.Context().Done()
					return
				}
				reply := api.Predictions{ByID: map[string]api.Prediction{}}
				for _, candidate := range batch.Candidates {
					if tc.missingBaseline && candidate.Features.Route == tc.base {
						continue
					}
					p := api.Prediction{TTFT: 50, TPOT: 12}
					if candidate.Features.Route == tc.winner {
						p.TPOT = 2
					}
					reply.ByID[candidate.ID] = p
				}
				_ = json.NewEncoder(w).Encode(reply)
			}))
			defer predictor.Close()
			limit := 100
			if tc.timeout {
				limit = 10
			}
			h := &Handler{
				config:   config{PredictorURL: predictor.URL, Model: "test-model", Runtime: "test-runtime", PredictionTimeoutMillis: limit, MetricsMaxAgeSeconds: 10},
				client:   predictor.Client(),
				verified: map[string]bool{api.APND: true, api.NPAD: true},
			}
			now := time.Now()
			nvidiaTime, nvidiaGroup := now, "test-kv"
			if tc.incompatible {
				nvidiaGroup = "another-kv"
			}
			if tc.stale {
				nvidiaTime = now.Add(-time.Minute)
			}
			amd := testEndpoint(api.AMD, "192.0.2.1", "test-kv", now)
			nvidia := testEndpoint(api.NVIDIA, "192.0.2.2", nvidiaGroup, nvidiaTime)
			base := amd
			if tc.base == api.NVIDIA {
				base = nvidia
			}
			budget := int64(256)
			req := &scheduling.InferenceRequest{
				RequestID:   "test-request",
				TargetModel: "test-model",
				Headers:     map[string]string{":path": "/v1/chat/completions", routing.LegacyPrefillEndpointHeader: "untrusted"},
				Body: &fwkrequest.InferenceRequestBody{
					MaxOutputTokens:  &budget,
					TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, 128)}}},
				},
			}
			results := map[string]*scheduling.ProfileRunResult{
				baselineProfile:  {TargetEndpoints: []scheduling.Endpoint{base}},
				candidateProfile: {ScoredCandidates: []scheduling.ScoredEndpoint{{Endpoint: amd}, {Endpoint: nvidia}}},
			}
			result, err := h.ProcessResults(t.Context(), req, results)
			if err != nil {
				t.Fatal(err)
			}
			if got := result.PrimaryEndpoint().GetMetadata().ID.Name; got != tc.wantDecode {
				t.Fatalf("decode selected %q, want %q", got, tc.wantDecode)
			}
			if err := h.PreRequest(t.Context(), req, result); err != nil {
				t.Fatal(err)
			}
			prefill := result.PrefillProfile().FirstEndpoint()
			gotHeader := req.Headers[routing.PrefillEndpointHeader]
			if tc.wantPrefill == "" {
				if prefill != nil || gotHeader != "" || req.Headers[routing.LegacyPrefillEndpointHeader] != "" {
					t.Fatal("whole request carries a prefill endpoint")
				}
			} else if prefill == nil || prefill.GetMetadata().ID.Name != tc.wantPrefill ||
				gotHeader != address(prefill) || req.Headers[routing.PDExecutionHeader] != routing.PDExecutionRequested {
				t.Fatalf("incorrect prefill routing headers: %v", req.Headers)
			}
		})
	}
}

func TestResponseBodyFeedback(t *testing.T) {
	for _, tc := range []struct {
		name, status             string
		cause                    requesthandling.TerminationCause
		completed, receipt, want bool
	}{
		{"confirmed_success", "200", requesthandling.TerminationCauseNatural, true, true, true},
		{"no_handoff_receipt", "200", requesthandling.TerminationCauseNatural, true, false, false},
		{"truncated_stream", "200", requesthandling.TerminationCauseNatural, false, true, false},
		{"upstream_error", "502", requesthandling.TerminationCauseNatural, true, true, false},
		{"client_disconnect", "200", requesthandling.TerminationCauseClientDisconnect, true, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := &Handler{feedback: make(chan api.Observation, 1), stateKey: plugin.NewDataKey("observation", "test")}
			start := time.Now()
			p := testEndpoint(api.AMD, "192.0.2.1", "test-kv", start)
			d := testEndpoint(api.NVIDIA, "192.0.2.2", "test-kv", start)
			req := &scheduling.InferenceRequest{RequestID: "test-request", SchedulingResult: selected(d, p)}
			req.PutAttribute(h.stateKey, api.Observation{
				RequestID: req.RequestID,
				Features:  api.Features{Model: "test-model", Runtime: "test", Route: api.APND, Input: 128, Budget: 256},
			})
			resp := &requesthandling.Response{
				Headers:     map[string]string{":status": tc.status},
				Usage:       fwkrequest.Usage{CompletionTokens: 16},
				EndOfStream: true, Streaming: true, StreamCompleted: tc.completed, TerminationCause: tc.cause,
				ReceivedTimestamp:       start,
				GeneratedTokenTimestamp: start.Add(100 * time.Millisecond),
				CompleteTimestamp:       start.Add(time.Second),
			}
			if tc.receipt {
				resp.Headers[routing.PDExecutionHeader] = routing.PDExecutionConfirmed
			}
			h.ResponseBody(t.Context(), req, resp, d.GetMetadata())
			select {
			case o := <-h.feedback:
				if !tc.want || o.Output != 16 || o.TTFT != 100 || o.E2E != 1000 {
					t.Fatalf("unexpected observation: %+v", o)
				}
			default:
				if tc.want {
					t.Fatal("missing observation")
				}
			}
		})
	}
}

func TestInvalidPredictorConfiguration(t *testing.T) {
	handle := plugin.NewEppHandle(t.Context(), nil)
	_, err := Factory(Type, json.NewDecoder(strings.NewReader(`{"predictorURL":"https://predictor.example.test/extra","model":"test","runtime":"test"}`)), handle)
	if err == nil {
		t.Fatal("expected predictor URL with a path to be rejected")
	}
}

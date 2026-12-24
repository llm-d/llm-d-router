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

package requestcontrol

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"testing"

	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fcconfig "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	fctypes "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

// reservationLedger is a flow controller that dispatches every request at once and counts, per request ID, the
// dispatch reservations it took and the releases it received.
type reservationLedger struct {
	mu         sync.Mutex
	reserved   map[string]int
	released   map[string]int
	decodeOnly map[string]bool
}

func newReservationLedger() *reservationLedger {
	return &reservationLedger{reserved: map[string]int{}, released: map[string]int{}, decodeOnly: map[string]bool{}}
}

func (l *reservationLedger) EnqueueAndWait(_ context.Context, req flowcontrol.FlowControlRequest) (fctypes.QueueOutcome, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.reserved[req.ID()]++
	l.decodeOnly[req.ID()] = !flowcontrol.NeedsStage(req, flowcontrol.SaturationStagePrefill)
	return fctypes.QueueOutcomeDispatched, nil
}

func (l *reservationLedger) ReleaseDispatchReservation(requestID string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.released[requestID]++
}

// freshResultScheduler returns a new scheduling result per request, as a real scheduler does: the Director edits
// the result it is given.
type freshResultScheduler func() *fwksched.SchedulingResult

func (f freshResultScheduler) Schedule(context.Context, *fwksched.InferenceRequest, []fwksched.Endpoint) (*fwksched.SchedulingResult, error) {
	return f(), nil
}

// TestDirector_DecodeOnlyProbeMissReleasesAccounting runs concurrent conditional-decode probes admitted on decode
// capacity alone, half answered as cache misses, and checks that each releases its dispatch reservation exactly once
// and its in-flight load at end of stream, whichever way the gate decided.
func TestDirector_DecodeOnlyProbeMissReleasesAccounting(t *testing.T) {
	metrics.Register()
	metrics.Reset()
	t.Cleanup(metrics.Reset)

	podID := types.NamespacedName{Name: "pod1", Namespace: "default"}
	endpointID := podID.String()
	dir, ctx := newSinglePodDirectorWith(t, freshResultScheduler(func() *fwksched.SchedulingResult {
		endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "192.168.1.100", Port: "8000", ID: podID},
			nil, fwkdl.NewAttributes())
		return &fwksched.SchedulingResult{
			PrimaryProfileName: "decode",
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"decode": {TargetEndpoints: []fwksched.Endpoint{endpoint}},
			},
		}
	}), NewConfig())
	ledger := newReservationLedger()
	dir.admissionController = NewFlowControlAdmissionController(ledger, "test-pool", dir.endpointCandidates,
		WithDecodeOnlyAdmission(&fcconfig.DecodeOnlyAdmission{ShortPromptTokens: 100, NonCachedTokens: 256}))

	plugin, err := inflightload.InFlightLoadProducerFactory("inflight-load-producer", nil, testutils.NewTestHandle(ctx))
	require.NoError(t, err)
	producer := plugin.(*inflightload.InFlightLoadProducer)
	const missHeader = "x-test-cache-miss"
	gate := &mockPreRequestPlugin{
		name: "gate",
		modifyFn: func(r *fwksched.InferenceRequest) {
			decision := fwkrh.ConditionalDecodeForward
			if r.Headers[missHeader] == "true" {
				decision = fwkrh.ConditionalDecodeMiss
			}
			fwkrh.PutConditionalDecodeDecision(r, decision)
		},
		produces: map[fwkplugin.DataKey]any{fwkrh.ConditionalDecodeHandledAttributeKey: fwkrh.ConditionalDecodeForward},
	}
	dir.requestControlPlugins = *NewConfig().WithPreRequestPlugins(gate, producer).WithResponseStreamingPlugins(producer)

	body, err := json.Marshal(map[string]any{"model": "m", "prompt": "p"})
	require.NoError(t, err)
	promptCtx := reqcommon.WithPreTokenizedPrompt(ctx, &reqcommon.PromptTokens{TokenIDs: make([]uint32, 10)})

	const n = 64
	reqCtxs := make([]*RequestContext, n)
	var wg sync.WaitGroup
	for i := range n {
		wg.Go(func() {
			id := fmt.Sprintf("probe-%d", i)
			headers := map[string]string{
				reqcommon.RequestIDHeaderKey: id,
				":path":                      "/v1/completions",
				routing.PreferHeader:         routing.PreferIfAvailable,
				missHeader:                   strconv.FormatBool(i%2 == 1),
			}
			reqCtx := &RequestContext{
				Request:  &Request{ID: id, Headers: headers, RawBody: body},
				Response: &Response{Headers: map[string]string{}},
				Parser:   openai.NewOpenAIParser(),
			}
			parsed, err := reqCtx.Parser.ParseRequest(ctx, body, headers)
			if !assert.NoError(t, err) {
				return
			}
			reqCtxs[i], err = dir.HandleRequest(promptCtx, reqCtx, parsed.Body)
			assert.NoError(t, err)
		})
	}
	wg.Wait()
	require.Equal(t, int64(n), producer.GetRequests(endpointID), "every probe, forwarded or answered, holds load until its end of stream")

	for i, reqCtx := range reqCtxs {
		require.NotNil(t, reqCtx)
		require.Equal(t, DecodeOnlyClassShort, reqCtx.DecodeOnlyAdmissionClass)
		if i%2 == 1 {
			require.Equal(t, http.StatusNoContent, reqCtx.AnswerStatus)
			reqCtx.TerminationCause = fwkrh.TerminationCauseAnswered
		} else {
			require.Zero(t, reqCtx.AnswerStatus)
		}
	}
	for _, reqCtx := range reqCtxs {
		wg.Go(func() { dir.HandleResponseBody(ctx, reqCtx, true) })
	}
	wg.Wait()

	require.Equal(t, int64(0), producer.GetRequests(endpointID), "in-flight load leaked")
	ledger.mu.Lock()
	defer ledger.mu.Unlock()
	require.Len(t, ledger.reserved, n)
	for id, reserved := range ledger.reserved {
		assert.Equal(t, 1, reserved, "request %s reserved once", id)
		assert.Equal(t, 1, ledger.released[id], "request %s must release its dispatch reservation exactly once", id)
		assert.True(t, ledger.decodeOnly[id], "request %s was not submitted as decode-only", id)
	}

	want := fmt.Sprintf(`
# HELP llm_d_epp_flow_control_decode_only_requests_total [ALPHA] Total number of conditional-decode probes submitted to Flow Control on decode capacity alone, by class and outcome.
# TYPE llm_d_epp_flow_control_decode_only_requests_total counter
llm_d_epp_flow_control_decode_only_requests_total{class="short",inference_pool="test-pool",outcome="miss"} %d
llm_d_epp_flow_control_decode_only_requests_total{class="short",inference_pool="test-pool",outcome="served"} %d
`, n/2, n/2)
	require.NoError(t, promtestutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(want),
		"llm_d_epp_flow_control_decode_only_requests_total"))
}

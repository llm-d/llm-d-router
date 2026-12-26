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

package thunderagent

import (
	"context"
	"encoding/json"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	clocktesting "k8s.io/utils/clock/testing"

	eppdatalayer "github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/sessionstate"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentidentity"
	"github.com/llm-d/llm-d-router/test/utils"
)

type stubPrefixPeeker struct {
	mu      sync.RWMutex
	name    string
	blkSize int
	held    map[string]map[uint64]struct{}
}

func (p *stubPrefixPeeker) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: p.name, Name: p.name}
}

func (p *stubPrefixPeeker) PeekPrefixMatch(hashes []uint64, endpointID string) (int, int, bool) {
	p.mu.RLock()
	defer p.mu.RUnlock()
	set := p.held[endpointID]
	matched := 0
	for _, h := range hashes {
		if _, ok := set[h]; !ok {
			break
		}
		matched++
	}
	return matched, p.blkSize, true
}

// manualRefreshProducerParams disables the background summary refresh and
// eviction so a test controls when eviction credits are computed.
const manualRefreshProducerParams = `{"evictionTtlSeconds":0,"summaryRefreshSeconds":0}`

func setupSessionTestRig(t *testing.T, thunderParams string, registerExtras func(fwkplugin.Handle) []fwkplugin.Plugin) (
	context.Context,
	*agentidentity.Plugin,
	*sessionstate.Producer,
	*ThunderAgent,
	*eppdatalayer.Runtime,
) {
	t.Helper()
	return setupSessionTestRigWithProducer(t, manualRefreshProducerParams, thunderParams, registerExtras)
}

func setupSessionTestRigWithProducer(t *testing.T, producerParams, thunderParams string, registerExtras func(fwkplugin.Handle) []fwkplugin.Plugin) (
	context.Context,
	*agentidentity.Plugin,
	*sessionstate.Producer,
	*ThunderAgent,
	*eppdatalayer.Runtime,
) {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	handle := utils.NewTestHandle(ctx)
	idPlg, err := agentidentity.PluginFactory(
		agentidentity.PluginType,
		json.NewDecoder(strings.NewReader(`{"additionalSessionHeaders":["x-session-id"]}`)),
		handle,
	)
	require.NoError(t, err)
	idProvider := idPlg.(*agentidentity.Plugin)
	handle.AddPlugin(idProvider.TypedName().Name, idProvider)

	if registerExtras != nil {
		for _, plg := range registerExtras(handle) {
			handle.AddPlugin(plg.TypedName().Name, plg)
		}
	}

	prodPlg, err := sessionstate.Factory(
		sessionstate.SessionStateProducerType,
		fwkplugin.StrictDecoder(json.RawMessage(producerParams)),
		handle,
	)
	require.NoError(t, err)
	producer := prodPlg.(*sessionstate.Producer)
	handle.AddPlugin(producer.TypedName().Name, producer)

	taPlg, err := Factory(ThunderAgentPluginType, fwkplugin.StrictDecoder(json.RawMessage(thunderParams)), handle)
	require.NoError(t, err)
	agent := taPlg.(*ThunderAgent)
	handle.AddPlugin(agent.TypedName().Name, agent)

	runtime := eppdatalayer.NewRuntime(0)
	require.NoError(t, producer.RegisterDependencies(runtime))
	require.NoError(t, runtime.Configure(nil, logr.Discard()))

	return ctx, idProvider, producer, agent, runtime
}

func makeSessionReq(ctx context.Context, t *testing.T, idProvider *agentidentity.Plugin, producer *sessionstate.Producer, reqID, session, thread string, sizeBytes int) *fwksched.InferenceRequest {
	t.Helper()
	headers := map[string]string{"x-session-id": session}
	if thread != "" {
		headers[agentidentity.StandardThreadHeader] = thread
	}
	req := &fwksched.InferenceRequest{
		RequestID:        reqID,
		Headers:          headers,
		RequestSizeBytes: sizeBytes,
	}
	require.NoError(t, idProvider.RequestHeader(ctx, req))
	require.NoError(t, producer.RequestHeader(ctx, req))
	return req
}

func queueForReq(req *fwksched.InferenceRequest, session string, enqueue time.Time) *fwkfcmocks.MockFlowQueueAccessor {
	fcReq := fwkfcmocks.NewMockFlowControlRequest(uint64(req.RequestSizeBytes), req.RequestID, fwkfc.FlowKey{ID: session})
	fcReq.InferenceRequestV = req
	return &fwkfcmocks.MockFlowQueueAccessor{
		LenV:     1,
		FlowKeyV: fwkfc.FlowKey{ID: session},
		PeekV: &fwkfcmocks.MockQueueItemAccessor{
			EnqueueTimeV:     enqueue,
			OriginalRequestV: fcReq,
		},
	}
}

func completeSessionTurn(
	ctx context.Context,
	t *testing.T,
	idProvider *agentidentity.Plugin,
	producer *sessionstate.Producer,
	ep fwkdl.Endpoint,
	reqID, session, thread string,
	totalTokens int,
	hasToolCalls bool,
) {
	t.Helper()
	req := makeSessionReq(ctx, t, idProvider, producer, reqID, session, thread, 400)
	schedEp := fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{schedEp}},
		},
	}
	require.NoError(t, producer.PreRequest(ctx, req, res))
	producer.ResponseBody(ctx, req, &fwkrh.Response{
		EndOfStream:      true,
		TerminationCause: fwkrh.TerminationCauseNatural,
		HasToolCalls:     hasToolCalls,
		Usage:            fwkrequest.Usage{TotalTokens: totalTokens},
	}, ep.GetMetadata())
}

// ThunderAgent treats the endpoint's ArchivedTokens as free capacity without
// pausing active sessions or inflating the working set.
func TestArchivedTokensFreeCapacity(t *testing.T) {
	ctx, idProvider, producer, agent, runtime := setupSessionTestRig(
		t,
		`{"fallbackCapacityTokens": 1000, "idleGracePeriod": "5m"}`,
		nil,
	)
	epA := runtime.NewEndpoint(ctx, &fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-a"}})
	require.NotNil(t, epA)

	completeSessionTurn(ctx, t, idProvider, producer, epA, "r-act", "s-act", "", 400, true)
	completeSessionTurn(ctx, t, idProvider, producer, epA, "r-idle", "s-idle", "", 200, false)
	completeSessionTurn(ctx, t, idProvider, producer, epA, "r-arch", "s-arch", "", 350, false)

	_, ok := producer.Archive("s-arch")
	require.True(t, ok)

	require.Equal(t, 0.0, agent.Saturation(ctx, []fwkdl.Endpoint{epA}))
	snap := agent.snapshot()
	require.Equal(t, float64(600), snap.endpoints["default/pod-a"].workingSet)

	// New 400-token session fits inside the remaining 400 room (1000 - 600)
	// because the 350 archived tokens count as free capacity; neither s-act nor
	// s-idle is paused even inside idleGracePeriod.
	newReq := makeSessionReq(ctx, t, idProvider, producer, "r-new", "s-new", "", 1600)
	qNew := queueForReq(newReq, "s-new", time.Now())
	picked, err := agent.Pick(ctx, bandOf(qNew))
	require.NoError(t, err)
	require.Equal(t, qNew, picked)
	require.Equal(t, float64(0), testutil.ToFloat64(agent.metrics.pauses))

	// A 500-token session exceeds the 400 room (acting + idle are inside grace).
	tooBigReq := makeSessionReq(ctx, t, idProvider, producer, "r-big", "s-big", "", 2000)
	qBig := queueForReq(tooBigReq, "s-big", time.Now())
	picked, err = agent.Pick(ctx, bandOf(qBig))
	require.NoError(t, err)
	require.Nil(t, picked)
}

// When an archived session wakes up with a new turn, its footprint reclaims
// room if needed instead of blowing past the pod capacity.
func TestArchivedSessionWakingUpReclaimsRoom(t *testing.T) {
	ctx, idProvider, producer, agent, runtime := setupSessionTestRig(
		t,
		`{"fallbackCapacityTokens": 1000, "idleGracePeriod": "0s"}`,
		nil,
	)
	epA := runtime.NewEndpoint(ctx, &fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-a"}})
	require.NotNil(t, epA)

	completeSessionTurn(ctx, t, idProvider, producer, epA, "r-idle", "s-idle", "", 400, false)
	completeSessionTurn(ctx, t, idProvider, producer, epA, "r-arch", "s-arch", "", 700, false)
	_, ok := producer.Archive("s-arch")
	require.True(t, ok)

	require.Equal(t, 0.0, agent.Saturation(ctx, []fwkdl.Endpoint{epA}))

	wakeReq := makeSessionReq(ctx, t, idProvider, producer, "r-wake", "s-arch", "", 400)
	qWake := queueForReq(wakeReq, "s-arch", time.Now())
	picked, err := agent.Pick(ctx, bandOf(qWake))
	require.NoError(t, err)
	require.Equal(t, qWake, picked)
	require.Equal(t, float64(1), testutil.ToFloat64(agent.metrics.pauses))

	agent.mu.Lock()
	_, idlePaused := agent.local["s-idle"]
	agent.mu.Unlock()
	require.True(t, idlePaused)
}

// A P/D turn charges only the decode pod it is bound to, and blocks the KV
// index evicted from a quiescent session free room once the summary refresh
// joins the session against the prefix producer. A new turn of the session
// clears the credit.
func TestJoinedInFlightAndResidencyViews(t *testing.T) {
	peeker := &stubPrefixPeeker{
		name:    "stub-prefix-peeker",
		blkSize: 100,
		held: map[string]map[uint64]struct{}{
			"default/pod-a": {1: {}, 2: {}, 3: {}, 4: {}, 5: {}, 6: {}, 7: {}, 8: {}},
		},
	}
	var loadProd *inflightload.InFlightLoadProducer
	ctx, idProvider, producer, agent, runtime := setupSessionTestRig(
		t,
		`{"fallbackCapacityTokens": 1000, "idleGracePeriod": "5m"}`,
		func(h fwkplugin.Handle) []fwkplugin.Plugin {
			loadProdPlg, err := inflightload.InFlightLoadProducerFactory(inflightload.InFlightLoadProducerType, nil, h)
			require.NoError(t, err)
			loadProd = loadProdPlg.(*inflightload.InFlightLoadProducer)
			return []fwkplugin.Plugin{loadProd, peeker}
		},
	)
	epA := runtime.NewEndpoint(ctx, &fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-a"}})
	epPrefill := runtime.NewEndpoint(ctx, &fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "prefill-a"}})
	require.NotNil(t, epA)
	require.NotNil(t, epPrefill)

	// Start a P/D turn on s1 (200 prompt tokens on each of prefill and decode).
	req := makeSessionReq(ctx, t, idProvider, producer, "r-pd", "s1", "", 800)
	req.Body = &fwkrequest.InferenceRequestBody{
		TokenizedRequest: fwkrequest.NewTokenizedRequest([][]uint32{make([]uint32, 200)}),
	}
	schedDecode := fwksched.NewEndpoint(epA.GetMetadata(), epA.GetMetrics(), epA.GetAttributes())
	schedPrefill := fwksched.NewEndpoint(epPrefill.GetMetadata(), epPrefill.GetMetrics(), epPrefill.GetAttributes())
	schedRes := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		PrefillProfileName: "prefill",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"prefill": {TargetEndpoints: []fwksched.Endpoint{schedPrefill}},
			"decode":  {TargetEndpoints: []fwksched.Endpoint{schedDecode}},
		},
	}
	req.SchedulingResult = schedRes
	require.NoError(t, loadProd.PreRequest(ctx, req, schedRes))
	require.NoError(t, producer.PreRequest(ctx, req, schedRes))

	require.Equal(t, 0.0, agent.Saturation(ctx, []fwkdl.Endpoint{epA, epPrefill}))
	require.Equal(t, float64(200), agent.snapshot().endpoints["default/pod-a"].workingSet)
	require.Equal(t, float64(0), agent.snapshot().endpoints["default/prefill-a"].workingSet)

	loadProd.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, epPrefill.GetMetadata())
	require.Equal(t, float64(200), agent.snapshot().endpoints["default/pod-a"].workingSet)

	// Complete the turn with 8 resident KV blocks (800 tokens).
	eos := &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}
	loadProd.ResponseBody(ctx, req, eos, epA.GetMetadata())
	producer.ResponseBody(ctx, req, eos, epA.GetMetadata())
	seedReq := makeSessionReq(ctx, t, idProvider, producer, "r-seed-blocks", "s1", "", 3200)
	seedReq.PutAttribute(attrprefix.PromptBlockHashesDataKey, attrprefix.PromptBlockHashes{
		ProducerName:    peeker.TypedName().Name,
		BlockSizeTokens: 100,
		Hashes:          []uint64{1, 2, 3, 4, 5, 6, 7, 8},
	})
	seedRes := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{schedDecode}},
		},
	}
	require.NoError(t, producer.PreRequest(ctx, seedReq, seedRes))
	producer.ResponseBody(ctx, seedReq, &fwkrh.Response{
		EndOfStream:      true,
		TerminationCause: fwkrh.TerminationCauseNatural,
		Usage:            fwkrequest.Usage{TotalTokens: 800},
	}, epA.GetMetadata())
	require.Equal(t, float64(800), agent.snapshot().endpoints["default/pod-a"].workingSet)

	producer.RefreshEndpointSummaries()
	require.Equal(t, float64(800), agent.snapshot().endpoints["default/pod-a"].workingSet)

	// Evict 6 blocks from pod-a's KV index: after the refresh joins s1 against
	// the peeker, its footprint drops from 800 to 200, letting a 700-token
	// newcomer fit without pausing s1.
	peeker.mu.Lock()
	peeker.held["default/pod-a"] = map[uint64]struct{}{1: {}, 2: {}}
	peeker.mu.Unlock()
	require.Equal(t, float64(800), agent.snapshot().endpoints["default/pod-a"].workingSet)
	producer.RefreshEndpointSummaries()
	require.Equal(t, float64(200), agent.snapshot().endpoints["default/pod-a"].workingSet)
	newReq := makeSessionReq(ctx, t, idProvider, producer, "r-fit", "s-new", "", 2800)
	qNew := queueForReq(newReq, "s-new", time.Now())
	picked, err := agent.Pick(ctx, bandOf(qNew))
	require.NoError(t, err)
	require.Equal(t, qNew, picked)
	require.Equal(t, float64(0), testutil.ToFloat64(agent.metrics.pauses))

	// s1's next turn clears the credit, so its full working set counts again.
	nextReq := makeSessionReq(ctx, t, idProvider, producer, "r-next", "s1", "", 400)
	require.NoError(t, producer.PreRequest(ctx, nextReq, seedRes))
	view, ok := sessionstate.PeekEndpointSessions(epA)
	require.True(t, ok)
	require.Equal(t, int64(0), view.EvictedTokens())
	require.Equal(t, int64(800), view.TotalContextTokens())
}

// ThunderAgent subscribes to SessionEvent notifications from
// session-state-producer so pause and reservation overlays clear reactively
// without a background polling loop.
func TestSessionEventSubscriptionReactsWithoutPolling(t *testing.T) {
	ctx, idProvider, producer, agent, runtime := setupSessionTestRig(
		t,
		`{"fallbackCapacityTokens": 1000, "idleGracePeriod": "0s"}`,
		nil,
	)
	epA := runtime.NewEndpoint(ctx, &fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-a"}})
	epB := runtime.NewEndpoint(ctx, &fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-b"}})
	require.NotNil(t, epA)
	require.NotNil(t, epB)

	completeSessionTurn(ctx, t, idProvider, producer, epA, "r1", "s1", "", 600, false)
	completeSessionTurn(ctx, t, idProvider, producer, epB, "r2", "s2", "", 600, false)
	require.Equal(t, 0.0, agent.Saturation(ctx, []fwkdl.Endpoint{epA, epB}))

	// Pause s1 and s2 locally.
	agent.mu.Lock()
	agent.local["s1"] = &localSession{endpointHint: "default/pod-a", paused: true, pausedAtTurns: 1}
	agent.local["s2"] = &localSession{endpointHint: "default/pod-b", paused: true, pausedAtTurns: 1}
	agent.mu.Unlock()

	// Dispatching a new turn for s1 emits EventSessionStatusChanged; ThunderAgent
	// clears s1's pause overlay and increments resumes asynchronously without
	// calling Saturation().
	req := makeSessionReq(ctx, t, idProvider, producer, "r1-next", "s1", "", 400)
	schedEpA := fwksched.NewEndpoint(epA.GetMetadata(), epA.GetMetrics(), epA.GetAttributes())
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{schedEpA}},
		},
	}
	require.NoError(t, producer.PreRequest(ctx, req, res))

	require.Eventually(t, func() bool {
		agent.mu.Lock()
		defer agent.mu.Unlock()
		return agent.local["s1"] == nil && testutil.ToFloat64(agent.metrics.resumes) == 1
	}, 2*time.Second, 10*time.Millisecond)

	// Removing pod-b emits EventSessionFootprintTransferred (ReasonEndpointRemoved);
	// ThunderAgent clears s2's pause without incrementing resumes.
	runtime.ReleaseEndpoint(epB)
	require.Eventually(t, func() bool {
		agent.mu.Lock()
		defer agent.mu.Unlock()
		return agent.local["s2"] == nil
	}, 2*time.Second, 10*time.Millisecond)
	require.Equal(t, float64(1), testutil.ToFloat64(agent.metrics.resumes))
}

// Parallel subagent threads carrying thread-id keep independent committed
// footprints in sessionstate so ThunderAgent sizes the session across active
// threads rather than clobbering the main thread with a smaller child turn.
func TestSubagentWorkingSetEndToEnd(t *testing.T) {
	ctx, idProvider, producer, agent, runtime := setupSessionTestRig(
		t,
		`{"fallbackCapacityTokens": 1000, "idleGracePeriod": "5m"}`,
		nil,
	)
	epA := runtime.NewEndpoint(ctx, &fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-a"}})
	require.NotNil(t, epA)

	completeSessionTurn(ctx, t, idProvider, producer, epA, "r-main", "s1", "main", 600, false)
	completeSessionTurn(ctx, t, idProvider, producer, epA, "r-suba", "s1", "sub-a", 200, false)
	completeSessionTurn(ctx, t, idProvider, producer, epA, "r-subb", "s1", "sub-b", 50, false)

	require.Equal(t, 0.0, agent.Saturation(ctx, []fwkdl.Endpoint{epA}))
	require.Equal(t, float64(850), agent.snapshot().endpoints["default/pod-a"].workingSet)

	// A 200-token newcomer must hold because 850 + 200 > 1000.
	newReq := makeSessionReq(ctx, t, idProvider, producer, "r-new", "s-new", "", 800)
	qNew := queueForReq(newReq, "s-new", time.Now())
	picked, err := agent.Pick(ctx, bandOf(qNew))
	require.NoError(t, err)
	require.Nil(t, picked)
}

// defaultParamsRig builds the rig with session-state-producer defaults
// (background summary refresh on) and ThunderAgent defaults except capacity,
// and returns a fake clock that drives ThunderAgent's idle grace period.
func defaultParamsRig(t *testing.T, thunderParams string) (
	context.Context,
	*agentidentity.Plugin,
	*sessionstate.Producer,
	*ThunderAgent,
	*eppdatalayer.Runtime,
	*clocktesting.FakePassiveClock,
) {
	t.Helper()
	ctx, idProvider, producer, agent, runtime := setupSessionTestRigWithProducer(t, `{}`, thunderParams, nil)
	require.Positive(t, agent.idleGracePeriod)
	clk := clocktesting.NewFakePassiveClock(time.Now())
	agent.clock = clk
	return ctx, idProvider, producer, agent, runtime, clk
}

func podEndpoint(ctx context.Context, t *testing.T, runtime *eppdatalayer.Runtime, name string) fwkdl.Endpoint {
	t.Helper()
	ep := runtime.NewEndpoint(ctx, &fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: name}})
	require.NotNil(t, ep)
	return ep
}

func dispatchSessionTurn(ctx context.Context, t *testing.T, producer *sessionstate.Producer, req *fwksched.InferenceRequest, ep fwkdl.Endpoint) {
	t.Helper()
	schedEp := fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())
	require.NoError(t, producer.PreRequest(ctx, req, &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{schedEp}}},
	}))
}

func workingSet(agent *ThunderAgent, pod string) float64 {
	ep, ok := agent.snapshot().endpoints["default/"+pod]
	if !ok {
		return -1
	}
	return ep.workingSet
}

// The endpoint working set follows every session transition as it happens,
// with no refresh tick: a finished turn keeps its footprint, a waking archived
// session adds its own size without displacing others, and a session that
// moves or whose pod leaves stops counting on the old pod.
func TestEndpointLoadTracksLifecycleTransitions(t *testing.T) {
	ctx, idProvider, producer, agent, runtime, _ := defaultParamsRig(t, `{"fallbackCapacityTokens": 10000}`)
	epA := podEndpoint(ctx, t, runtime, "pod-a")
	epB := podEndpoint(ctx, t, runtime, "pod-b")
	agent.Saturation(ctx, []fwkdl.Endpoint{epA, epB})

	completeSessionTurn(ctx, t, idProvider, producer, epA, "r-act", "s-act", "", 400, true)
	completeSessionTurn(ctx, t, idProvider, producer, epA, "r-arch", "s-arch", "", 700, false)
	_, ok := producer.Archive("s-arch")
	require.True(t, ok)
	require.Equal(t, float64(400), workingSet(agent, "pod-a"))

	// Archived -> running adds s-arch's 700 on top of s-act's 400.
	wake := makeSessionReq(ctx, t, idProvider, producer, "r-wake", "s-arch", "", 400)
	dispatchSessionTurn(ctx, t, producer, wake, epA)
	require.Equal(t, float64(1100), workingSet(agent, "pod-a"))

	// Running -> idle keeps the committed footprint.
	producer.ResponseBody(ctx, wake, &fwkrh.Response{
		EndOfStream:      true,
		TerminationCause: fwkrh.TerminationCauseNatural,
		Usage:            fwkrequest.Usage{TotalTokens: 750},
	}, epA.GetMetadata())
	require.Equal(t, float64(1150), workingSet(agent, "pod-a"))

	// s-act moves to pod-b.
	completeSessionTurn(ctx, t, idProvider, producer, epB, "r-act2", "s-act", "", 450, false)
	require.Equal(t, float64(750), workingSet(agent, "pod-a"))
	require.Equal(t, float64(450), workingSet(agent, "pod-b"))

	// pod-b leaves the pool; nothing stays charged anywhere for s-act.
	runtime.ReleaseEndpoint(epB)
	agent.Saturation(ctx, []fwkdl.Endpoint{epA})
	require.Equal(t, float64(750), workingSet(agent, "pod-a"))
	require.Equal(t, float64(-1), workingSet(agent, "pod-b"))
}

// A waking archived session holds no room, so it dispatches only once its pod
// has room for it; sessions inside the idle grace period are not paused for it.
func TestArchivedSessionWakingUpOnFullPodHolds(t *testing.T) {
	ctx, idProvider, producer, agent, runtime, clk := defaultParamsRig(t, `{"fallbackCapacityTokens": 1000}`)
	epA := podEndpoint(ctx, t, runtime, "pod-a")

	completeSessionTurn(ctx, t, idProvider, producer, epA, "r-idle", "s-idle", "", 400, false)
	completeSessionTurn(ctx, t, idProvider, producer, epA, "r-busy", "s-busy", "", 500, false)
	completeSessionTurn(ctx, t, idProvider, producer, epA, "r-arch", "s-arch", "", 700, false)
	_, ok := producer.Archive("s-arch")
	require.True(t, ok)
	agent.Saturation(ctx, []fwkdl.Endpoint{epA})
	require.Equal(t, float64(900), workingSet(agent, "pod-a"))

	wake := makeSessionReq(ctx, t, idProvider, producer, "r-wake", "s-arch", "", 400)
	qWake := queueForReq(wake, "s-arch", clk.Now())
	require.Nil(t, pick(t, agent, qWake))
	require.Equal(t, float64(0), testutil.ToFloat64(agent.metrics.pauses))

	// Past the grace period, the idle sessions give up their room.
	clk.SetTime(clk.Now().Add(agent.idleGracePeriod + time.Second))
	agent.Saturation(ctx, []fwkdl.Endpoint{epA})
	require.Equal(t, qWake, pick(t, agent, qWake))
	require.Equal(t, float64(2), testutil.ToFloat64(agent.metrics.pauses))
	require.Equal(t, float64(700), workingSet(agent, "pod-a"))
}

// A paused session's first subagent turn is sized across the main thread and
// the new child thread (#4977), so it waits until reclaiming makes that room.
func TestPausedSubagentTurnSizedAcrossThreads(t *testing.T) {
	ctx, idProvider, producer, agent, runtime, clk := defaultParamsRig(t, `{"fallbackCapacityTokens": 40000}`)
	epA := podEndpoint(ctx, t, runtime, "pod-a")

	completeSessionTurn(ctx, t, idProvider, producer, epA, "r-s0", "s0", "", 4000, false)
	completeSessionTurn(ctx, t, idProvider, producer, epA, "r-main", "s1", "main", 32000, false)
	agent.Saturation(ctx, []fwkdl.Endpoint{epA})
	agent.mu.Lock()
	agent.local["s1"] = &localSession{endpointHint: "default/pod-a", paused: true, pausedAtTurns: 1}
	agent.mu.Unlock()
	require.Equal(t, float64(4000), workingSet(agent, "pod-a"))

	// The child estimates 8000 (32000 bytes / 4): 32000 + 8000 > 36000 room.
	child := makeSessionReq(ctx, t, idProvider, producer, "r-sub", "s1", "sub-a", 32000)
	qChild := queueForReq(child, "s1", clk.Now())
	require.Nil(t, pick(t, agent, qChild))

	clk.SetTime(clk.Now().Add(agent.idleGracePeriod + time.Second))
	agent.Saturation(ctx, []fwkdl.Endpoint{epA})
	require.Equal(t, qChild, pick(t, agent, qChild))
	require.Equal(t, float64(1), testutil.ToFloat64(agent.metrics.pauses))
	require.Equal(t, float64(40000), workingSet(agent, "pod-a"))
}

// An admitted session spawning its first subagent reclaims room for the child
// thread's growth on top of the main thread (#4977).
func TestAdmittedSubagentSpawnReclaimsForGrowth(t *testing.T) {
	ctx, idProvider, producer, agent, runtime, clk := defaultParamsRig(t, `{"fallbackCapacityTokens": 40000}`)
	epA := podEndpoint(ctx, t, runtime, "pod-a")

	completeSessionTurn(ctx, t, idProvider, producer, epA, "r-s0", "s0", "", 8000, false)
	completeSessionTurn(ctx, t, idProvider, producer, epA, "r-main", "s1", "main", 32000, false)
	agent.Saturation(ctx, []fwkdl.Endpoint{epA})
	clk.SetTime(clk.Now().Add(agent.idleGracePeriod + time.Second))
	agent.Saturation(ctx, []fwkdl.Endpoint{epA})

	child := makeSessionReq(ctx, t, idProvider, producer, "r-sub", "s1", "sub-a", 32000) // +8000
	qChild := queueForReq(child, "s1", clk.Now())
	require.Equal(t, qChild, pick(t, agent, qChild))
	require.Equal(t, float64(1), testutil.ToFloat64(agent.metrics.pauses))
	agent.mu.Lock()
	require.True(t, agent.local["s0"].paused)
	agent.mu.Unlock()
	require.Equal(t, float64(40000), workingSet(agent, "pod-a"))
}

// Only tokenized prompts on the candidate's bound pod grow its projection
// beyond the registry's byte estimate; a P/D prefill target is not charged,
// and a smaller tokenized count never subtracts.
func TestInFlightCorrectionChargesOnlyBoundEndpoint(t *testing.T) {
	l := newTestLedger(testConfig())
	l.pod("pod-b", 0, 0)
	l.prime(l.pods["default/pod-b"])
	l.startTurn("s1", "pod-b", 800) // InFlightTokens 200

	classify := func(targets ...inflightload.RequestTargetLoad) float64 {
		c := candidate{id: "s1", thread: "s1", sizeBytes: 400}
		c.state, c.hasState = *l.sessions["s1"], true
		c.inFlightView = sessionstate.SessionInFlightView{
			FromLoadReader: true,
			Requests:       []sessionstate.SessionInFlightRequest{{RequestID: "r1", Targets: targets}},
		}
		c.hasInFlight = true
		l.agent.mu.Lock()
		defer l.agent.mu.Unlock()
		l.agent.classifyLocked(&c, l.now())
		return c.tokens
	}
	// The byte-estimate projection is 200 in flight + 100 for this turn; the
	// 300 tokenized on the bound pod add 100, the prefill target adds nothing.
	require.Equal(t, float64(300+100), classify(
		inflightload.RequestTargetLoad{EndpointID: "default/prefill-a", PromptTokens: 300},
		inflightload.RequestTargetLoad{EndpointID: "default/pod-b", PromptTokens: 300},
	))
	require.Equal(t, float64(300), classify(
		inflightload.RequestTargetLoad{EndpointID: "default/pod-b", PromptTokens: 150},
	))
}

// Events are delivered asynchronously: a stale event must not clear a newer
// pause, and archiving a paused session clears its pause.
func TestSessionEventsUseLiveStateAndArchiveClearsPause(t *testing.T) {
	ctx, idProvider, producer, agent, runtime := setupSessionTestRig(t, `{"fallbackCapacityTokens": 1000}`, nil)
	epA := podEndpoint(ctx, t, runtime, "pod-a")
	completeSessionTurn(ctx, t, idProvider, producer, epA, "r1", "s1", "", 300, false)
	completeSessionTurn(ctx, t, idProvider, producer, epA, "r2", "s1", "", 300, false)
	agent.Saturation(ctx, []fwkdl.Endpoint{epA})
	agent.mu.Lock()
	agent.local["s1"] = &localSession{endpointHint: "default/pod-a", paused: true, pausedAtTurns: 2}
	agent.mu.Unlock()

	// A stale endpoint-removed snapshot from before the session re-bound.
	agent.OnSessionEvent(ctx, sessionstate.SessionEvent{
		Type:      sessionstate.EventSessionFootprintTransferred,
		Reason:    sessionstate.ReasonEndpointRemoved,
		SessionID: "s1",
		Snapshot:  sessionstate.SessionState{SessionID: "s1", TurnsTaken: 1},
	})
	agent.mu.Lock()
	require.NotNil(t, agent.local["s1"])
	require.True(t, agent.local["s1"].paused)
	agent.mu.Unlock()

	_, ok := producer.Archive("s1")
	require.True(t, ok)
	require.Eventually(t, func() bool {
		agent.mu.Lock()
		defer agent.mu.Unlock()
		return agent.local["s1"] == nil
	}, 2*time.Second, 10*time.Millisecond)
	require.Equal(t, 0, agent.snapshot().paused)
}

// Pausing a session whose blocks were partly evicted releases only the tokens
// it still holds, matching what the endpoint rollup charged for it.
func TestPausedSessionReleasesOnlyResidentTokens(t *testing.T) {
	peeker := &stubPrefixPeeker{
		name:    "stub-prefix-peeker",
		blkSize: 100,
		held:    map[string]map[uint64]struct{}{"default/pod-a": {1: {}, 2: {}, 3: {}, 4: {}, 5: {}, 6: {}, 7: {}, 8: {}}},
	}
	ctx, idProvider, producer, agent, runtime := setupSessionTestRig(t, `{"fallbackCapacityTokens": 1000}`,
		func(fwkplugin.Handle) []fwkplugin.Plugin { return []fwkplugin.Plugin{peeker} })
	epA := podEndpoint(ctx, t, runtime, "pod-a")

	req := makeSessionReq(ctx, t, idProvider, producer, "r1", "s1", "", 400)
	req.PutAttribute(attrprefix.PromptBlockHashesDataKey, attrprefix.PromptBlockHashes{
		ProducerName:    peeker.TypedName().Name,
		BlockSizeTokens: 100,
		Hashes:          []uint64{1, 2, 3, 4, 5, 6, 7, 8},
	})
	dispatchSessionTurn(ctx, t, producer, req, epA)
	producer.ResponseBody(ctx, req, &fwkrh.Response{
		EndOfStream:      true,
		TerminationCause: fwkrh.TerminationCauseNatural,
		Usage:            fwkrequest.Usage{TotalTokens: 800},
	}, epA.GetMetadata())
	completeSessionTurn(ctx, t, idProvider, producer, epA, "r-other", "s-other", "", 300, false)
	agent.Saturation(ctx, []fwkdl.Endpoint{epA})
	producer.RefreshEndpointSummaries()
	require.Equal(t, float64(800+300), workingSet(agent, "pod-a"))
	peeker.mu.Lock()
	peeker.held["default/pod-a"] = map[uint64]struct{}{1: {}, 2: {}}
	peeker.mu.Unlock()
	producer.RefreshEndpointSummaries()
	require.Equal(t, float64(200+300), workingSet(agent, "pod-a"))

	agent.mu.Lock()
	agent.local["s1"] = &localSession{endpointHint: "default/pod-a", paused: true, pausedAtTurns: 1}
	agent.mu.Unlock()
	require.Equal(t, float64(300), workingSet(agent, "pod-a"))
}

// Only blocks that were resident and are gone lower the working set. The hashes
// can cover less of the prompt than the engine holds, and new blocks reach the
// prefix index late.
func TestEvictionCreditCountsOnlyEvictedBlocks(t *testing.T) {
	const tokens = 800
	tests := []struct {
		name   string
		hashes int
		// held is the number of leading blocks indexed at each refresh.
		held []int
		want []float64
	}{
		{name: "hashes_cover_part_of_prompt", hashes: 2, held: []int{2}, want: []float64{tokens}},
		{name: "hashes_cover_more_than_reported_usage", hashes: 10, held: []int{10, 5}, want: []float64{tokens, tokens / 2}},
		{name: "blocks_not_yet_indexed", hashes: 8, held: []int{0, 3, 8}, want: []float64{tokens, tokens, tokens}},
		{name: "evicted_after_partial_index", hashes: 8, held: []int{4, 2}, want: []float64{tokens, tokens * 3 / 4}},
		{name: "partial_hashes_evicted", hashes: 2, held: []int{2, 0, 2}, want: []float64{tokens, 0, tokens}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			peeker := &stubPrefixPeeker{name: "stub-prefix-peeker", blkSize: 100, held: map[string]map[uint64]struct{}{}}
			ctx, idProvider, producer, agent, runtime := setupSessionTestRig(t, `{"fallbackCapacityTokens": 1000}`,
				func(fwkplugin.Handle) []fwkplugin.Plugin { return []fwkplugin.Plugin{peeker} })
			epA := podEndpoint(ctx, t, runtime, "pod-a")

			hashes := make([]uint64, tc.hashes)
			for i := range hashes {
				hashes[i] = uint64(i + 1)
			}
			req := makeSessionReq(ctx, t, idProvider, producer, "r1", "s1", "", 400)
			req.PutAttribute(attrprefix.PromptBlockHashesDataKey, attrprefix.PromptBlockHashes{
				ProducerName:    peeker.TypedName().Name,
				BlockSizeTokens: 100,
				Hashes:          hashes,
			})
			dispatchSessionTurn(ctx, t, producer, req, epA)
			producer.ResponseBody(ctx, req, &fwkrh.Response{
				EndOfStream:      true,
				TerminationCause: fwkrh.TerminationCauseNatural,
				Usage:            fwkrequest.Usage{TotalTokens: tokens},
			}, epA.GetMetadata())
			agent.Saturation(ctx, []fwkdl.Endpoint{epA})

			for i, held := range tc.held {
				set := make(map[uint64]struct{}, held)
				for _, h := range hashes[:held] {
					set[h] = struct{}{}
				}
				peeker.mu.Lock()
				peeker.held["default/pod-a"] = set
				peeker.mu.Unlock()
				producer.RefreshEndpointSummaries()
				require.Equal(t, tc.want[i], workingSet(agent, "pod-a"), "refresh %d", i)
			}
		})
	}
}

// Every pod is full and only pod-0 has a reclaimable session. A session that is
// placed like a new one can take that room although it was bound to pod-1.
func TestPickScansOtherPodsForUnplacedSession(t *testing.T) {
	newRig := func(t *testing.T) *benchRig {
		r := newBenchRig(t, 2, 2, benchTurnTokens, 0)
		dispatchSessionTurn(r.ctx, t, r.producer, r.newReq("s1"), r.eps[1])
		return r
	}

	t.Run("rejected_on_bound_pod", func(t *testing.T) {
		r := newRig(t)
		req := r.newReq("s")
		dispatchSessionTurn(r.ctx, t, r.producer, req, r.eps[1])
		r.producer.ResponseBody(r.ctx, req, &fwkrh.Response{
			EndOfStream: true,
			Headers:     map[string]string{":status": "400"},
		}, r.eps[1].GetMetadata())

		q := r.queueOf("s")
		require.Equal(t, q, pick(t, r.agent, q))
		require.True(t, rigPaused(r, "s0"))
	})

	t.Run("bound_pod_left_the_pool", func(t *testing.T) {
		r := newRig(t)
		q := r.queueOf("s1")
		r.agent.mu.Lock()
		r.agent.deleteEndpointLocked("default/pod-1")
		r.agent.mu.Unlock()

		require.Equal(t, q, pick(t, r.agent, q))
		require.True(t, rigPaused(r, "s0"))
	})
}

// A pod replaced while Pick reads session facts leaves no view for one cycle.
// The gate waits for the next cycle instead of admitting everything.
func TestFitsHoldsWhilePodViewsAreMissing(t *testing.T) {
	r := newBenchRig(t, 1, 1, benchTurnTokens, 0)
	r.agent.mu.Lock()
	defer r.agent.mu.Unlock()
	require.False(t, r.agent.fitsLocked(&candidate{id: "new", class: classNew, tokens: 1}, nil))
	require.True(t, r.agent.fitsLocked(&candidate{id: "new", class: classNew, tokens: 1, starving: true}, nil))
}

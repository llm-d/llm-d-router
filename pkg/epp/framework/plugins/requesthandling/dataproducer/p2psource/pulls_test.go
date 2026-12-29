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

package p2psource

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	"github.com/llm-d/llm-d-router/test/utils"
)

// pullTokens is the size of a pull from pull: pod-b caches two blocks more
// than pod-a.
const pullTokens = 2 * testBlockSize

func resetPullMetrics() {
	inFlightPulls.Reset()
	inFlightPullTokens.Reset()
}

// newTrackingProducer builds a producer through the factory with
// trackInFlightPulls set and fresh gauges, and adds pod-b, the source pull and
// pullBlocks pull from.
func newTrackingProducer(t *testing.T, name string) *trackingProducer {
	t.Helper()
	resetPullMetrics()
	t.Cleanup(resetPullMetrics)
	ctx, cancel := context.WithCancel(utils.NewTestContext(t))
	t.Cleanup(cancel)
	dec := json.NewDecoder(strings.NewReader(`{"trackInFlightPulls": true}`))
	plug, err := PluginFactory(name, dec, utils.NewTestHandle(ctx))
	require.NoError(t, err)
	p := plug.(*trackingProducer)
	extract(t, p, fwkdl.EventAddOrUpdate, sourceEndpoint())
	return p
}

// pull runs Produce and PreRequest for a request whose best source, pod-b,
// out-caches the computing pod, pod-a, so the source is written.
func pull(t *testing.T, p *Producer, requestID string) *scheduling.InferenceRequest {
	t.Helper()
	return pullBlocks(t, p, requestID, 3)
}

// pullBlocks is pull with pod-b caching sourceBlocks blocks against pod-a's
// one.
func pullBlocks(t *testing.T, p *Producer, requestID string, sourceBlocks int) *scheduling.InferenceRequest {
	t.Helper()
	ctx := utils.NewTestContext(t)
	computing := endpoint(p, "pod-a", "10.0.0.1", 1)
	req := &scheduling.InferenceRequest{RequestID: requestID, Headers: map[string]string{}, Body: bodyWith(map[string]any{})}
	require.NoError(t, p.Produce(ctx, req, []scheduling.Endpoint{computing, endpoint(p, "pod-b", "10.0.0.2", sourceBlocks)}))
	require.NoError(t, p.PreRequest(ctx, req, decodeOnly(computing)))
	assertSource(t, req, "10.0.0.2", defaultP2PConnectorPort)
	return req
}

func chunk(start, end bool) *fwkrh.Response {
	return &fwkrh.Response{StartOfStream: start, EndOfStream: end}
}

// requirePulls checks the gauges for want pulls from pull.
func requirePulls(t *testing.T, producerName string, want int) {
	t.Helper()
	requireLoad(t, producerName, want, want*pullTokens)
}

// requireLoad checks the gauges: one pod-b series each with the given pulls
// and tokens. A source whose pulls are all released keeps its series at 0.
func requireLoad(t *testing.T, producerName string, pulls, tokens int) {
	t.Helper()
	expected := fmt.Sprintf(`
# HELP llm_d_epp_p2p_inflight_pulls [ALPHA] Current number of P2P KV cache pulls directed at each source endpoint, as tracked by the p2p-source-producer.
# TYPE llm_d_epp_p2p_inflight_pulls gauge
llm_d_epp_p2p_inflight_pulls{endpoint_name="pod-b",namespace="",producer_name=%q} %d
`, producerName, pulls)
	require.NoError(t, promtestutil.CollectAndCompare(inFlightPulls, strings.NewReader(expected), "llm_d_epp_p2p_inflight_pulls"))
	expected = fmt.Sprintf(`
# HELP llm_d_epp_p2p_inflight_pull_tokens [ALPHA] Current number of prompt tokens in the P2P KV cache pulls directed at each source endpoint, as tracked by the p2p-source-producer.
# TYPE llm_d_epp_p2p_inflight_pull_tokens gauge
llm_d_epp_p2p_inflight_pull_tokens{endpoint_name="pod-b",namespace="",producer_name=%q} %d
`, producerName, tokens)
	require.NoError(t, promtestutil.CollectAndCompare(inFlightPullTokens, strings.NewReader(expected), "llm_d_epp_p2p_inflight_pull_tokens"))
}

// requireNoSeries checks that neither gauge has a series.
func requireNoSeries(t *testing.T) {
	t.Helper()
	require.Equal(t, 0, promtestutil.CollectAndCount(inFlightPulls))
	require.Equal(t, 0, promtestutil.CollectAndCount(inFlightPullTokens))
}

// sourceEndpoint builds a datalayer endpoint for pod-b, the source pull and
// pullBlocks pull from. Each call returns a distinct endpoint, as a pod
// recreated under the same name gets.
func sourceEndpoint() fwkdl.Endpoint {
	return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: fwkdl.ID{Name: "pod-b"}, Address: "10.0.0.2", Port: "8080"}, nil)
}

func extract(t *testing.T, p *trackingProducer, eventType fwkdl.EventType, ep fwkdl.Endpoint) {
	t.Helper()
	require.NoError(t, p.Extract(utils.NewTestContext(t), fwkdl.EndpointEvent{Type: eventType, Endpoint: ep}))
}

type recordingRegistrar struct {
	registrations []fwkdl.PendingRegistration
}

func (r *recordingRegistrar) Register(registration fwkdl.PendingRegistration) error {
	r.registrations = append(r.registrations, registration)
	return nil
}

// Only a tracking producer takes the response and abandonment hooks and the
// endpoint lifecycle events.
func TestPluginFactory_TrackInFlightPulls(t *testing.T) {
	var on plugin.Plugin = newTrackingProducer(t, "test")
	assert.Implements(t, (*fwkrh.ResponseBodyProcessor)(nil), on)
	assert.Implements(t, (*fwkrh.RequestAbandoned)(nil), on)
	assert.Implements(t, (*fwkdl.EndpointExtractor)(nil), on)

	off, err := PluginFactory("test", nil, nil)
	require.NoError(t, err)
	assert.Nil(t, off.(*Producer).pulls)
	_, ok := off.(fwkrh.ResponseBodyProcessor)
	assert.False(t, ok)
	_, ok = off.(fwkrh.RequestAbandoned)
	assert.False(t, ok)
	_, ok = off.(fwkdl.Registrant)
	assert.False(t, ok)

	_, err = PluginFactory("test", json.NewDecoder(strings.NewReader(`{"trackInFlightPulls": true}`)), nil)
	require.Error(t, err)
}

func TestProduce_StashesSourceID(t *testing.T) {
	ctx := utils.NewTestContext(t)
	p := New("test", Config{})
	req := &scheduling.InferenceRequest{RequestID: "req-id"}
	require.NoError(t, p.Produce(ctx, req, []scheduling.Endpoint{
		endpoint(p, "pod-a", "10.0.0.1", 1),
		endpoint(p, "pod-b", "10.0.0.2", 3),
	}))

	best, ok := scheduling.ReadRequestAttribute[*bestMatchPeer](req, p.attrKey())
	require.True(t, ok)
	assert.Equal(t, "pod-b", best.id.Name)
}

// A streamed request's pull is released at its first response chunk; later
// chunks, the end of stream and an abandonment do not release it again.
func TestInFlightPulls_ReleasedAtFirstChunk(t *testing.T) {
	ctx := utils.NewTestContext(t)
	p := newTrackingProducer(t, "p2p")

	first := pull(t, p.Producer, "req-1")
	second := pull(t, p.Producer, "req-2")
	requirePulls(t, "p2p", 2)

	p.ResponseBody(ctx, first, chunk(true, false), nil)
	requirePulls(t, "p2p", 1)

	p.ResponseBody(ctx, first, chunk(false, false), nil)
	p.ResponseBody(ctx, first, chunk(false, true), nil)
	p.RequestAbandoned(ctx, first)
	requirePulls(t, "p2p", 1)

	p.ResponseBody(ctx, second, chunk(true, true), nil)
	requirePulls(t, "p2p", 0)
}

// Each pull adds its own size to the token gauge, and a release removes the
// size of the pull it releases.
func TestInFlightPulls_TokensPerPull(t *testing.T) {
	ctx := utils.NewTestContext(t)
	p := newTrackingProducer(t, "test")

	small := pullBlocks(t, p.Producer, "req-small", 3)
	large := pullBlocks(t, p.Producer, "req-large", 4)
	requireLoad(t, "test", 2, 5*testBlockSize)

	p.ResponseBody(ctx, large, chunk(true, false), nil)
	requireLoad(t, "test", 1, 2*testBlockSize)

	p.RequestAbandoned(ctx, small)
	requirePulls(t, "test", 0)
}

// A request that ends without a first chunk is released at end of stream.
func TestInFlightPulls_ReleasedAtEndOfStream(t *testing.T) {
	ctx := utils.NewTestContext(t)
	p := newTrackingProducer(t, "test")

	req := pull(t, p.Producer, "req-eos")
	requirePulls(t, "test", 1)

	p.ResponseBody(ctx, req, chunk(false, true), nil)
	requirePulls(t, "test", 0)
}

func TestInFlightPulls_ReleasedOnAbandon(t *testing.T) {
	ctx := utils.NewTestContext(t)
	p := newTrackingProducer(t, "test")

	req := pull(t, p.Producer, "req-abandoned")
	requirePulls(t, "test", 1)

	p.RequestAbandoned(ctx, req)
	requirePulls(t, "test", 0)
}

// A pull whose request gets no response chunk and is never abandoned stays
// counted while the request's ctx is alive, and the janitor releases it once
// the ctx has ended and the staleness threshold has passed.
func TestInFlightPulls_ReleasedByJanitor(t *testing.T) {
	p := newTrackingProducer(t, "test")
	janitorCtx, stopJanitor := context.WithCancel(context.Background())
	t.Cleanup(stopJanitor)
	p.pulls.state = plugin.NewPluginState(janitorCtx,
		plugin.WithStalenessThreshold(50*time.Millisecond), plugin.WithCleanupInterval(10*time.Millisecond))

	reqCtx, endRequest := context.WithCancel(utils.NewTestContext(t))
	t.Cleanup(endRequest)
	computing := endpoint(p.Producer, "pod-a", "10.0.0.1", 1)
	req := &scheduling.InferenceRequest{RequestID: "req-silent", Headers: map[string]string{}, Body: bodyWith(map[string]any{})}
	require.NoError(t, p.Produce(reqCtx, req, []scheduling.Endpoint{computing, endpoint(p.Producer, "pod-b", "10.0.0.2", 3)}))
	require.NoError(t, p.PreRequest(reqCtx, req, decodeOnly(computing)))
	requirePulls(t, "test", 1)

	// Several janitor sweeps past the threshold, no chunks.
	time.Sleep(150 * time.Millisecond)
	requirePulls(t, "test", 1)

	endRequest()
	require.Eventually(t, func() bool {
		p.pulls.mu.Lock()
		defer p.pulls.mu.Unlock()
		load := p.pulls.loads[fwkdl.ID{Name: "pod-b"}]
		return load == nil || load.pulls == 0
	}, time.Second, 10*time.Millisecond, "the janitor releases the pull of an ended request")
	requirePulls(t, "test", 0)
}

// A source whose pulls are all released keeps both series at 0 through an
// update of its endpoint, and loses them when the endpoint is deleted.
func TestInFlightPulls_KeptAtZeroUntilSourceDeleted(t *testing.T) {
	ctx := utils.NewTestContext(t)
	p := newTrackingProducer(t, "test")
	source := sourceEndpoint()
	extract(t, p, fwkdl.EventAddOrUpdate, source)

	req := pull(t, p.Producer, "req-1")
	p.ResponseBody(ctx, req, chunk(true, false), nil)
	requirePulls(t, "test", 0)

	extract(t, p, fwkdl.EventAddOrUpdate, source)
	requirePulls(t, "test", 0)

	extract(t, p, fwkdl.EventDelete, source)
	requireNoSeries(t)
}

// A second PreRequest for the same request does not count the pull twice.
func TestInFlightPulls_OnePullPerRequest(t *testing.T) {
	ctx := utils.NewTestContext(t)
	p := newTrackingProducer(t, "test")

	req := pull(t, p.Producer, "req-twice")
	require.NoError(t, p.PreRequest(ctx, req, decodeOnly(endpoint(p.Producer, "pod-a", "10.0.0.1", 1))))
	requirePulls(t, "test", 1)

	p.ResponseBody(ctx, req, chunk(true, false), nil)
	requirePulls(t, "test", 0)
}

// Without a source header there is no pull to count.
func TestInFlightPulls_NoHeaderNoCount(t *testing.T) {
	ctx := utils.NewTestContext(t)
	p := newTrackingProducer(t, "test")

	computing := endpoint(p.Producer, "pod-a", "10.0.0.1", 3)
	req := &scheduling.InferenceRequest{RequestID: "req-local", Headers: map[string]string{}, Body: bodyWith(map[string]any{})}
	require.NoError(t, p.Produce(ctx, req, []scheduling.Endpoint{computing, endpoint(p.Producer, "pod-b", "10.0.0.2", 3)}))
	require.NoError(t, p.PreRequest(ctx, req, decodeOnly(computing)))
	require.NotContains(t, req.Headers, routing.KVCacheSourceHeader)

	requireNoSeries(t)
}

// With tracking off, a pull is not counted.
func TestInFlightPulls_Off(t *testing.T) {
	resetPullMetrics()
	p, err := PluginFactory("test", nil, nil)
	require.NoError(t, err)

	pull(t, p.(*Producer), "req-off")
	requireNoSeries(t)
}

// With ttftByDecision also set, the one response hook releases the pull at the
// first chunk and records the TTFT at the end of the stream; an abandoned
// request still releases its pull.
func TestInFlightPulls_WithTTFTByDecision(t *testing.T) {
	resetMetrics()
	t.Cleanup(resetMetrics)
	resetPullMetrics()
	t.Cleanup(resetPullMetrics)
	ctx, cancel := context.WithCancel(utils.NewTestContext(t))
	t.Cleanup(cancel)
	dec := json.NewDecoder(strings.NewReader(`{"trackInFlightPulls": true, "ttftByDecision": true}`))
	built, err := PluginFactory("p2p", dec, utils.NewTestHandle(ctx))
	require.NoError(t, err)
	p, ok := built.(*trackingProducer)
	require.True(t, ok, "both options keep the pull release hooks")
	extract(t, p, fwkdl.EventAddOrUpdate, sourceEndpoint())

	received := time.Unix(1000, 0)
	end := &fwkrh.Response{
		EndOfStream: true, Streaming: true, TerminationCause: fwkrh.TerminationCauseNatural,
		ReceivedTimestamp: received, FirstTokenTimestamp: received.Add(1500 * time.Millisecond),
	}

	req := pull(t, p.Producer, "req-1")
	requirePulls(t, "p2p", 1)

	p.ResponseBody(ctx, req, chunk(true, false), nil)
	requirePulls(t, "p2p", 0)
	assert.Empty(t, histogramObserved(t, requestTTFT, "outcome"), "no TTFT before the stream ends")

	p.ResponseBody(ctx, req, end, nil)
	assert.Equal(t, map[string][2]float64{"pulled": {1, 1.5}}, histogramObserved(t, requestTTFT, "outcome"),
		"TTFT count and sum by outcome")
	_, err = plugin.ReadPluginStateKey[*decisionState](p.pluginState, "req-1", decisionStateKey)
	require.Error(t, err, "the decision is released at the end of the stream")
	requirePulls(t, "p2p", 0)

	abandoned := pull(t, p.Producer, "req-2")
	requirePulls(t, "p2p", 1)
	p.RequestAbandoned(ctx, abandoned)
	requirePulls(t, "p2p", 0)
}

// A tracking producer subscribes to endpoint lifecycle events, adding an
// endpoint-notification-source when none is configured.
func TestInFlightPulls_RegisterDependencies(t *testing.T) {
	p := newTrackingProducer(t, "test")
	registrar := &recordingRegistrar{}
	require.NoError(t, p.RegisterDependencies(registrar))
	require.Len(t, registrar.registrations, 1)
	registration := registrar.registrations[0]
	assert.Equal(t, p.TypedName(), registration.Owner)
	assert.Equal(t, sourcenotifications.EndpointNotificationSourceType, registration.SourceType)
	assert.Same(t, p, registration.Extractor)
	assert.NotNil(t, registration.DefaultSource)
}

// Deleting a source drops its pulls and both series while a request still
// holds a pull from it, and that request's later release changes nothing.
func TestInFlightPulls_DroppedWithDeletedSource(t *testing.T) {
	ctx := utils.NewTestContext(t)
	p := newTrackingProducer(t, "test")
	source := sourceEndpoint()
	extract(t, p, fwkdl.EventAddOrUpdate, source)

	req := pull(t, p.Producer, "req-1")
	requirePulls(t, "test", 1)

	extract(t, p, fwkdl.EventDelete, source)
	requireNoSeries(t)

	p.ResponseBody(ctx, req, chunk(true, false), nil)
	requireNoSeries(t)
}

// An endpoint that replaces a deleted source under the same ID starts at
// zero, and a release of a pull from the deleted source does not decrement
// it.
func TestInFlightPulls_ReplacedSourceStartsAtZero(t *testing.T) {
	ctx := utils.NewTestContext(t)
	p := newTrackingProducer(t, "test")
	old := sourceEndpoint()
	extract(t, p, fwkdl.EventAddOrUpdate, old)
	stale := pullBlocks(t, p.Producer, "req-old", 4)
	requireLoad(t, "test", 1, 3*testBlockSize)

	extract(t, p, fwkdl.EventDelete, old)
	replacement := sourceEndpoint()
	extract(t, p, fwkdl.EventAddOrUpdate, replacement)
	requireNoSeries(t)

	live := pull(t, p.Producer, "req-new")
	requirePulls(t, "test", 1)

	p.ResponseBody(ctx, stale, chunk(true, false), nil)
	requirePulls(t, "test", 1)

	p.ResponseBody(ctx, live, chunk(true, false), nil)
	requirePulls(t, "test", 0)
}

// When a replacement's add arrives before the old endpoint's delete, the add
// drops the old endpoint's pulls and the late delete is ignored, so the
// replacement keeps its own pulls. An update of the same endpoint keeps them
// too.
func TestInFlightPulls_StaleDeleteIgnored(t *testing.T) {
	ctx := utils.NewTestContext(t)
	p := newTrackingProducer(t, "test")
	old := sourceEndpoint()
	extract(t, p, fwkdl.EventAddOrUpdate, old)
	stale := pull(t, p.Producer, "req-old")
	requirePulls(t, "test", 1)

	replacement := sourceEndpoint()
	extract(t, p, fwkdl.EventAddOrUpdate, replacement)
	requireNoSeries(t)
	live := pull(t, p.Producer, "req-new")
	extract(t, p, fwkdl.EventAddOrUpdate, replacement)
	requirePulls(t, "test", 1)

	extract(t, p, fwkdl.EventDelete, old)
	requirePulls(t, "test", 1)
	p.RequestAbandoned(ctx, stale)
	requirePulls(t, "test", 1)

	extract(t, p, fwkdl.EventDelete, replacement)
	requireNoSeries(t)
	p.ResponseBody(ctx, live, chunk(true, false), nil)
	requireNoSeries(t)

	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventDelete}))
}

// A pull whose source is deleted or replaced between Produce and PreRequest
// is not counted: the deleted source gets no series back, and the
// replacement's load is not touched.
func TestInFlightPulls_LateAcquireNotCounted(t *testing.T) {
	ctx := utils.NewTestContext(t)
	p := newTrackingProducer(t, "test")
	computing := endpoint(p.Producer, "pod-a", "10.0.0.1", 1)
	produce := func(requestID string) *scheduling.InferenceRequest {
		req := &scheduling.InferenceRequest{RequestID: requestID, Headers: map[string]string{}, Body: bodyWith(map[string]any{})}
		require.NoError(t, p.Produce(ctx, req, []scheduling.Endpoint{computing, endpoint(p.Producer, "pod-b", "10.0.0.2", 3)}))
		return req
	}
	preRequest := func(req *scheduling.InferenceRequest) {
		require.NoError(t, p.PreRequest(ctx, req, decodeOnly(computing)))
		assertSource(t, req, "10.0.0.2", defaultP2PConnectorPort)
	}

	deleted := sourceEndpoint()
	extract(t, p, fwkdl.EventAddOrUpdate, deleted)
	late := produce("req-deleted")
	extract(t, p, fwkdl.EventDelete, deleted)
	preRequest(late)
	requireNoSeries(t)
	p.ResponseBody(ctx, late, chunk(true, false), nil)
	requireNoSeries(t)

	replaced := sourceEndpoint()
	extract(t, p, fwkdl.EventAddOrUpdate, replaced)
	late = produce("req-replaced")
	extract(t, p, fwkdl.EventAddOrUpdate, sourceEndpoint())
	preRequest(late)
	requireNoSeries(t)

	live := produce("req-live")
	preRequest(live)
	requirePulls(t, "test", 1)
	p.ResponseBody(ctx, late, chunk(true, false), nil)
	requirePulls(t, "test", 1)
	p.ResponseBody(ctx, live, chunk(true, false), nil)
	requirePulls(t, "test", 0)
}

// A source deleted or replaced before Produce picks it from the scheduler's
// older candidates is not counted: the pull dials an address the tracker no
// longer holds.
func TestInFlightPulls_StaleCandidateNotCounted(t *testing.T) {
	p := newTrackingProducer(t, "test")
	old := sourceEndpoint()
	extract(t, p, fwkdl.EventAddOrUpdate, old)
	extract(t, p, fwkdl.EventDelete, old)
	pull(t, p.Producer, "req-deleted")
	requireNoSeries(t)

	replacement := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: fwkdl.ID{Name: "pod-b"}, Address: "10.0.0.3", Port: "8080"}, nil)
	extract(t, p, fwkdl.EventAddOrUpdate, replacement)
	pull(t, p.Producer, "req-replaced")
	requireNoSeries(t)
}

// The datastore changes an endpoint's data parallel rank in place. A pull that
// dials the old rank's port is not counted against the endpoint's new rank.
func TestInFlightPulls_RankChangeNotCounted(t *testing.T) {
	changeRank := func(ep fwkdl.Endpoint) {
		md := ep.GetMetadata().Clone()
		md.RankIndex = 4
		ep.UpdateMetadata(md)
	}

	t.Run("before_produce", func(t *testing.T) {
		p := newTrackingProducer(t, "test")
		source := sourceEndpoint()
		extract(t, p, fwkdl.EventAddOrUpdate, source)
		changeRank(source)
		pull(t, p.Producer, "req")
		requireNoSeries(t)
	})

	t.Run("between_produce_and_pre_request", func(t *testing.T) {
		ctx := utils.NewTestContext(t)
		p := newTrackingProducer(t, "test")
		source := sourceEndpoint()
		extract(t, p, fwkdl.EventAddOrUpdate, source)
		computing := endpoint(p.Producer, "pod-a", "10.0.0.1", 1)
		req := &scheduling.InferenceRequest{RequestID: "req", Headers: map[string]string{}, Body: bodyWith(map[string]any{})}
		require.NoError(t, p.Produce(ctx, req, []scheduling.Endpoint{computing, endpoint(p.Producer, "pod-b", "10.0.0.2", 3)}))
		changeRank(source)
		require.NoError(t, p.PreRequest(ctx, req, decodeOnly(computing)))
		assertSource(t, req, "10.0.0.2", defaultP2PConnectorPort)
		requireNoSeries(t)
	})
}

// Both gauges are registered, and a second registration is not an error.
func TestRegisterPullMetrics(t *testing.T) {
	registry := prometheus.NewRegistry()
	require.NoError(t, registerPullMetrics(registry))
	require.NoError(t, registerPullMetrics(registry))
	assert.True(t, registry.Unregister(inFlightPulls))
	assert.True(t, registry.Unregister(inFlightPullTokens))
}

func TestPullEntryClone(t *testing.T) {
	e := &pullEntry{source: fwkdl.ID{Name: "pod-b"}, load: &pullLoad{pulls: 1, tokens: pullTokens}, tokens: pullTokens}
	clone := e.Clone().(*pullEntry)
	assert.Equal(t, e, clone)
	assert.Same(t, e.load, clone.load, "a clone releases into the load the pull was counted in")
}

// newPressureProducer builds a producer through the factory from params, with
// fresh gauges, and adds pod-b, the source loadSource pulls from.
func newPressureProducer(t *testing.T, params string) *trackingProducer {
	t.Helper()
	resetPullMetrics()
	t.Cleanup(resetPullMetrics)
	handle := plugin.NewEppHandle(t.Context(), nil, plugin.WithMetricsRecorder(prometheus.NewRegistry()))
	plug, err := PluginFactory("test", json.NewDecoder(strings.NewReader(params)), handle)
	require.NoError(t, err)
	p := plug.(*trackingProducer)
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: sourceEndpoint()}))
	return p
}

// pullFrom runs Produce over sources and PreRequest for a request computed on
// pod-a, which caches one block and has the given requests waiting.
func pullFrom(t *testing.T, p *trackingProducer, requestID string, waiting int, sources ...scheduling.Endpoint) *scheduling.InferenceRequest {
	t.Helper()
	computing := endpointWithLoad(p.Producer, "pod-a", "10.0.0.1", 1, waiting)
	req := &scheduling.InferenceRequest{RequestID: requestID, Headers: map[string]string{}, Body: bodyWith(map[string]any{})}
	require.NoError(t, p.Produce(t.Context(), req, sources))
	require.NoError(t, p.PreRequest(t.Context(), req, decodeOnly(computing)))
	return req
}

// loadSource leaves n pulls of pullTokens tokens from pod-b unreleased, each to
// a computing pod with the given requests waiting, and returns their requests.
func loadSource(t *testing.T, p *trackingProducer, n, waiting int) []*scheduling.InferenceRequest {
	t.Helper()
	reqs := make([]*scheduling.InferenceRequest, n)
	for i := range reqs {
		reqs[i] = pullFrom(t, p, fmt.Sprintf("load-%d", i), waiting, endpoint(p.Producer, "pod-b", "10.0.0.2", 3))
	}
	requirePulls(t, "test", n)
	return reqs
}

// pickCounts sends n requests over pod-b, caching four blocks, and pod-c, one
// block short, and counts the source header of each. A request's own pull is
// released before the next request.
func pickCounts(t *testing.T, p *trackingProducer, n int) map[string]int {
	t.Helper()
	sources := []scheduling.Endpoint{endpoint(p.Producer, "pod-b", "10.0.0.2", 4), endpoint(p.Producer, "pod-c", "10.0.0.3", 3)}
	picks := map[string]int{}
	for i := range n {
		req := pullFrom(t, p, fmt.Sprintf("req-%d", i), 0, sources...)
		picks[req.Headers[routing.KVCacheSourceHeader]]++
		p.ResponseBody(t.Context(), req, chunk(true, false), nil)
	}
	return picks
}

// With pullPressureTokens, nine pulls on pod-b weigh as nine waiting requests,
// so pod-c, idle and one block short, takes most picks. Without it the two
// split the picks.
func TestProduce_PullPressure_IdleSourceOneBlockShortWins(t *testing.T) {
	off := newPressureProducer(t, `{"trackInFlightPulls": true}`)
	loadSource(t, off, 9, 0)
	picks := pickCounts(t, off, 400)
	assert.Greater(t, picks["10.0.0.2:7777"], 120, "without pullPressureTokens the pulls do not change the weight: %v", picks)
	assert.Greater(t, picks["10.0.0.3:7777"], 120, "%v", picks)

	on := newPressureProducer(t, fmt.Sprintf(`{"trackInFlightPulls": true, "pullPressureTokens": %d}`, pullTokens))
	loadSource(t, on, 9, 0)
	picks = pickCounts(t, on, 400)
	assert.Less(t, picks["10.0.0.2:7777"], 100, "a source serving pulls must lose most picks: %v", picks)
	assert.Greater(t, picks["10.0.0.3:7777"], 300, "%v", picks)
}

// Only unreleased pulls to computing pods with no requests waiting weigh
// against pod-b. In the other cases the same requests pick the same sources as
// with no pulls at all.
func TestProduce_PullPressure_PullsThatDoNotWeigh(t *testing.T) {
	params := fmt.Sprintf(`{"trackInFlightPulls": true, "pullPressureTokens": %d}`, pullTokens)
	noPulls := pickCounts(t, newPressureProducer(t, params), 400)
	for _, tc := range []struct {
		name    string
		waiting int
		release bool
	}{
		{"computing_pod_has_requests_waiting", 3, false},
		{"released", 0, true},
		{"released_with_requests_waiting", 3, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := newPressureProducer(t, params)
			reqs := loadSource(t, p, 9, tc.waiting)
			if tc.release {
				for _, req := range reqs {
					p.ResponseBody(t.Context(), req, chunk(true, false), nil)
				}
				requirePulls(t, "test", 0)
			}
			assert.Equal(t, noPulls, pickCounts(t, p, 400))
		})
	}
}

// With costModel.pullWaitMicrosecondsPerToken, pod-b's ranked pull tokens add
// more than one block's recompute to its rank, so pod-c, idle and one block
// short, is the only candidate. Without it the two are within one block.
func TestProduce_CostModel_PullWaitPrefersIdleSourceOneBlockShort(t *testing.T) {
	const costModel = `"prefillMicrosecondsPerToken": 19, "transferMicrosecondsPerToken": 3.9`
	off := newPressureProducer(t, `{"trackInFlightPulls": true, "costModel": {`+costModel+`}}`)
	loadSource(t, off, 8, 0)
	picks := pickCounts(t, off, 100)
	assert.Positive(t, picks["10.0.0.2:7777"], "without pullWaitMicrosecondsPerToken pod-b stays a candidate: %v", picks)
	assert.Positive(t, picks["10.0.0.3:7777"], "pod-c is within one block: %v", picks)

	on := newPressureProducer(t, `{"trackInFlightPulls": true, "costModel": {`+costModel+`, "pullWaitMicrosecondsPerToken": 3.9}}`)
	loadSource(t, on, 8, 0)
	picks = pickCounts(t, on, 100)
	assert.Equal(t, map[string]int{"10.0.0.3:7777": 100}, picks)
}

// releasingEndpoint runs release when its metrics are read, which is between
// the read of the ranked pull tokens and the pick.
type releasingEndpoint struct {
	scheduling.Endpoint
	release func()
}

func (e releasingEndpoint) GetMetrics() *fwkdl.Metrics {
	e.release()
	return e.Endpoint.GetMetrics()
}

// A pull that ends while a source is picked does not change the pull tokens
// that the decision reports: they are the ones the source was picked with.
func TestProduce_ReportsThePullTokensOfThePick(t *testing.T) {
	p := newPressureProducer(t, `{"trackInFlightPulls": true, "pullPressureTokens": 512}`)
	pulls := loadSource(t, p, 2, 0)
	source := releasingEndpoint{Endpoint: endpoint(p.Producer, "pod-b", "10.0.0.2", 4), release: func() {
		for _, req := range pulls {
			p.ResponseBody(t.Context(), req, chunk(true, false), nil)
		}
	}}
	req := &scheduling.InferenceRequest{RequestID: "req"}
	require.NoError(t, p.Produce(t.Context(), req, []scheduling.Endpoint{source}))
	requirePulls(t, "test", 0)

	best, ok := scheduling.ReadRequestAttribute[*bestMatchPeer](req, p.attrKey())
	require.True(t, ok)
	assert.Equal(t, 2*pullTokens, best.pullTokens)
}

func TestPluginFactory_PullPressureValidation(t *testing.T) {
	const costModel = `"prefillMicrosecondsPerToken": 19, "transferMicrosecondsPerToken": 3.9`
	const needsTracking = "pullPressureTokens and costModel.pullWaitMicrosecondsPerToken require trackInFlightPulls"
	for _, tc := range []struct{ name, params, wantErr string }{
		{"pressure_without_tracking", `{"pullPressureTokens": 512}`, needsTracking},
		{"pull_wait_without_tracking", `{"costModel": {` + costModel + `, "pullWaitMicrosecondsPerToken": 1}}`, needsTracking},
		{"negative_pressure", `{"trackInFlightPulls": true, "pullPressureTokens": -1}`, "pullPressureTokens must be >= 0, got -1"},
		{"negative_pull_wait", `{"trackInFlightPulls": true, "costModel": {` + costModel + `, "pullWaitMicrosecondsPerToken": -1}}`,
			"costModel wait constants must be >= 0"},
		{"pressure_with_cost_model", `{"trackInFlightPulls": true, "pullPressureTokens": 512, "costModel": {` + costModel + `}}`,
			"pullPressureTokens has no effect with costModel, set costModel.pullWaitMicrosecondsPerToken"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			handle := plugin.NewEppHandle(t.Context(), nil, plugin.WithMetricsRecorder(prometheus.NewRegistry()))
			_, err := PluginFactory("test", json.NewDecoder(strings.NewReader(tc.params)), handle)
			assert.EqualError(t, err, PluginType+": "+tc.wantErr)
		})
	}
}

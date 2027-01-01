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

package inflightload

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"

	datagraph "github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	extractormetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

const testEngineLoadAttrKey = "PrefillPendingTokens"

func newEngineLoadTestProducerWithHandle(t testing.TB, handle fwkplugin.Handle, cfg Config) *InFlightLoadProducer {
	t.Helper()
	raw, err := json.Marshal(cfg)
	require.NoError(t, err)
	rawPlugin, err := InFlightLoadProducerFactory("inflight-load-producer", json.NewDecoder(bytes.NewReader(raw)), handle)
	require.NoError(t, err)
	return rawPlugin.(*InFlightLoadProducer)
}

func newEngineLoadTestProducer(ctx context.Context, t testing.TB, cfg Config) *InFlightLoadProducer {
	t.Helper()
	return newEngineLoadTestProducerWithHandle(t, testutils.NewTestHandle(ctx), cfg)
}

func newModelServerWithRole(name, role string) *datalayer.ModelServer {
	var labels map[string]string
	if role != "" {
		labels = map[string]string{bylabel.RoleLabel: role}
	}
	return datalayer.NewEndpoint(&datalayer.EndpointMetadata{
		ID:     types.NamespacedName{Name: name, Namespace: "default"},
		Labels: labels,
	}, datalayer.NewMetrics())
}

func setEngineLoadSample(ep datalayer.Endpoint, key string, value float64, scrapeTime time.Time) {
	m := datalayer.NewMetrics()
	u := datalayer.NewScalarSampleUpdate(nil, "test", scrapeTime, 1)
	u.ObserveCustom(key, value)
	m.ScalarSamples = u.Result()
	m.UpdateTime = scrapeTime
	ep.UpdateMetrics(m)
}

func readInFlightLoad(t testing.TB, ep datalayer.Endpoint, key fwkplugin.DataKey) *attrconcurrency.InFlightLoad {
	t.Helper()
	raw, ok := ep.GetAttributes().Get(key)
	require.True(t, ok, "expected InFlightLoad dynamic attribute on endpoint")
	load, ok := raw.(*attrconcurrency.InFlightLoad)
	require.True(t, ok, "expected *InFlightLoad value")
	return load
}

func makePrefillSchedulingResult(ep datalayer.Endpoint) *fwksched.SchedulingResult {
	schedEp := fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())
	return &fwksched.SchedulingResult{
		PrimaryProfileName: "prefill",
		PrefillProfileName: "prefill",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"prefill": {
				TargetEndpoints: []fwksched.Endpoint{schedEp},
			},
		},
	}
}

// stubPeerSyncer implements datalayer.CrossReplicaSyncer for integration tests
// through datalayer.Runtime and crossReplicaPublisher.
type stubPeerSyncer struct {
	peerLoad *attrconcurrency.InFlightLoad
}

func (s *stubPeerSyncer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "stub-syncer", Name: "stub-syncer"}
}

func (s *stubPeerSyncer) Set(_ context.Context, _ datalayer.CrossReplicaSpec, _ string) error {
	return nil
}

func (s *stubPeerSyncer) Get(_ context.Context, spec datalayer.CrossReplicaSpec, endpointID string) (any, bool, error) {
	local := spec.Read(endpointID)
	return spec.Aggregate([]any{local, s.peerLoad}), true, nil
}

func (s *stubPeerSyncer) Delete(_ context.Context, _ datalayer.StateKey, _ string) error {
	return nil
}

func (s *stubPeerSyncer) GetOrSet(_ context.Context, _ datalayer.StateKey, _ string, _ any) (any, bool, error) {
	return nil, false, datalayer.ErrCoordinationUnsupported
}

func TestInFlightLoadProducer_EngineLoadConfigValid(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name              string
		cfg               Config
		wantMaxAge        time.Duration
		wantSyncInProduce bool
	}{
		{
			name: "default_max_age_and_sync_enabled",
			cfg: Config{
				EngineLoadAttributeKey: testEngineLoadAttrKey,
			},
			wantMaxAge:        defaultEngineLoadMaxAge,
			wantSyncInProduce: true,
		},
		{
			name: "explicit_max_age_and_sync_disabled",
			cfg: Config{
				EngineLoadAttributeKey: testEngineLoadAttrKey,
				EngineLoadMaxAge:       &metav1.Duration{Duration: 3 * time.Second},
				SyncCrossReplicaState:  ptr.To(false),
			},
			wantMaxAge:        3 * time.Second,
			wantSyncInProduce: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ctx, cancel := context.WithCancel(context.Background())
			t.Cleanup(cancel)

			raw, err := json.Marshal(tc.cfg)
			require.NoError(t, err)
			plugin, err := InFlightLoadProducerFactory("inflight-load-producer", json.NewDecoder(bytes.NewReader(raw)), testutils.NewTestHandle(ctx))
			require.NoError(t, err)
			p := plugin.(*InFlightLoadProducer)
			require.Equal(t, tc.wantMaxAge, p.engineLoadMaxAge)
			require.NotNil(t, p.engineLedger)

			deps := p.Consumes()
			sampleKey := attrmetrics.CustomScalarSampleDataKey(tc.cfg.EngineLoadAttributeKey)
			require.Contains(t, deps.Optional, sampleKey)
			require.NotContains(t, deps.Required, sampleKey)

			produced := p.Produces()
			if tc.wantSyncInProduce {
				require.Contains(t, produced, p.syncDK)
				require.Equal(t, p.syncDK, p.CrossReplicaState().AttributeKey)
				require.False(t, p.CrossReplicaState().SyncDisabled)
			} else {
				require.NotContains(t, produced, p.syncDK)
				require.Equal(t, p.dk, p.CrossReplicaState().AttributeKey)
				require.True(t, p.CrossReplicaState().SyncDisabled)
			}
		})
	}
}

func TestInFlightLoadProducer_EngineLoadConfigInvalid(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		cfg  Config
	}{
		{
			name: "blank_whitespace_key",
			cfg:  Config{EngineLoadAttributeKey: "   "},
		},
		{
			name: "leading_trailing_whitespace_key",
			cfg:  Config{EngineLoadAttributeKey: " PrefillPendingTokens "},
		},
		{
			name: "reserved_scalar_sample_prefix",
			cfg:  Config{EngineLoadAttributeKey: "ScalarSample:WaitingQueueSize"},
		},
		{
			name: "reserved_custom_scalar_sample_prefix",
			cfg:  Config{EngineLoadAttributeKey: "CustomScalarSample:PrefillPendingTokens"},
		},
		{
			name: "max_age_without_attribute_key",
			cfg:  Config{EngineLoadMaxAge: &metav1.Duration{Duration: 2 * time.Second}},
		},
		{
			name: "zero_max_age",
			cfg: Config{
				EngineLoadAttributeKey: testEngineLoadAttrKey,
				EngineLoadMaxAge:       &metav1.Duration{Duration: 0},
			},
		},
		{
			name: "negative_max_age",
			cfg: Config{
				EngineLoadAttributeKey: testEngineLoadAttrKey,
				EngineLoadMaxAge:       &metav1.Duration{Duration: -500 * time.Millisecond},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ctx, cancel := context.WithCancel(context.Background())
			t.Cleanup(cancel)

			raw, err := json.Marshal(tc.cfg)
			require.NoError(t, err)
			_, err = InFlightLoadProducerFactory("inflight-load-producer", json.NewDecoder(bytes.NewReader(raw)), testutils.NewTestHandle(ctx))
			require.Error(t, err)
		})
	}
}

func TestInFlightLoadProducer_EngineLoadDataGraphIntegration(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	extractorCfg := `{"engineConfigs":[{"name":"sglang","customMetrics":[{"attributeKey":"` + testEngineLoadAttrKey + `","metricSpec":"sglang:num_prefill_tokens"}]}]}`
	extractor, err := extractormetrics.CoreMetricsExtractorFactory(
		extractormetrics.MetricsExtractorType,
		json.NewDecoder(bytes.NewReader([]byte(extractorCfg))),
		nil,
	)
	require.NoError(t, err)

	producer := newEngineLoadTestProducer(ctx, t, Config{
		EngineLoadAttributeKey: testEngineLoadAttrKey,
	})
	disabled := newEngineLoadTestProducer(ctx, t, Config{})

	require.Equal(t, producer.syncDK, producer.CrossReplicaState().AttributeKey)
	require.Equal(t, disabled.dk, disabled.CrossReplicaState().AttributeKey)

	_, err = datagraph.ValidateAndOrderDataDependencies([]fwkplugin.Plugin{
		extractor,
		producer,
		&tokenStubProducer{},
	})
	require.NoError(t, err)
}

func TestInFlightLoadProducer_EngineLoadReconcileAndBurst(t *testing.T) {
	t.Parallel()

	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer func() {
			cancel()
			synctest.Wait()
		}()

		p := newEngineLoadTestProducer(ctx, t, Config{
			EngineLoadAttributeKey: testEngineLoadAttrKey,
		})
		ep := newModelServerWithRole("prefill-0", bylabel.RolePrefill)
		eid := ep.GetMetadata().ID.String()

		require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{
			Type:     datalayer.EventAddOrUpdate,
			Endpoint: ep,
		}))

		// Seed drifted router counter (20,000) vs fresh engine gauge (5,000).
		p.tokenTracker.add(eid, 20000)
		t0 := time.Now()
		setEngineLoadSample(ep, testEngineLoadAttrKey, 5000, t0)
		require.Equal(t, int64(5000), readInFlightLoad(t, ep, p.dk).Tokens)

		// Same-tick dispatch right after reconcile causally follows scrape t0
		// and stays visible as a post-scrape burst.
		req0 := makeTokenRequest("req-same-tick", 500)
		res0 := makePrefillSchedulingResult(ep)
		require.NoError(t, p.PreRequest(ctx, req0, res0))
		require.Equal(t, int64(5500), readInFlightLoad(t, ep, p.dk).Tokens)

		// Post-scrape burst after clock advances.
		time.Sleep(100 * time.Millisecond)
		req1 := makeTokenRequest("req-burst-1", 1000)
		res1 := makePrefillSchedulingResult(ep)
		require.NoError(t, p.PreRequest(ctx, req1, res1))

		req2 := makeTokenRequest("req-burst-2", 2000)
		res2 := makePrefillSchedulingResult(ep)
		require.NoError(t, p.PreRequest(ctx, req2, res2))
		require.Equal(t, int64(8500), readInFlightLoad(t, ep, p.dk).Tokens)

		// Early release (StartOfStream) of a post-scrape dispatch drops Tokens immediately.
		req1.SchedulingResult = res1
		p.ResponseBody(ctx, req1, &fwkrh.Response{StartOfStream: true}, nil)
		require.Equal(t, int64(7500), readInFlightLoad(t, ep, p.dk).Tokens)

		// Next scrape advances ScrapeTime and retires all pre-scrape nodes (req0, req2).
		time.Sleep(100 * time.Millisecond)
		t1 := time.Now()
		setEngineLoadSample(ep, testEngineLoadAttrKey, 4000, t1)
		require.Equal(t, int64(4000), readInFlightLoad(t, ep, p.dk).Tokens)

		// Dispatch a live post-scrape request (+500 -> 4500) BEFORE releasing the
		// already-retired req2 (+2000) so any double-subtraction bug would drop
		// live post from 500 to 0.
		time.Sleep(10 * time.Millisecond)
		reqLive := makeTokenRequest("req-live-after-t1", 500)
		resLive := makePrefillSchedulingResult(ep)
		require.NoError(t, p.PreRequest(ctx, reqLive, resLive))
		require.Equal(t, int64(4500), readInFlightLoad(t, ep, p.dk).Tokens)

		req2.SchedulingResult = res2
		p.ResponseBody(ctx, req2, &fwkrh.Response{EndOfStream: true}, nil)
		require.Equal(t, int64(4500), readInFlightLoad(t, ep, p.dk).Tokens,
			"releasing an already-retired pre-scrape dispatch must not subtract from live post")

		// Release reqLive via releaseTokensEarly (the same path kvevents uses).
		p.releaseTokensEarly(resLive.ProfileResults["prefill"].TargetEndpoints[0], reqLive.RequestID, "prefill")
		require.Equal(t, int64(4000), readInFlightLoad(t, ep, p.dk).Tokens)

		// Fresh zero and -0.0 gauges anchor idle pod cleanly to 0 + subsequent burst.
		time.Sleep(100 * time.Millisecond)
		setEngineLoadSample(ep, testEngineLoadAttrKey, math.Copysign(0, -1), time.Now())
		require.Equal(t, int64(0), readInFlightLoad(t, ep, p.dk).Tokens)

		time.Sleep(10 * time.Millisecond)
		req3 := makeTokenRequest("req-post-zero", 300)
		res3 := makePrefillSchedulingResult(ep)
		require.NoError(t, p.PreRequest(ctx, req3, res3))
		require.Equal(t, int64(300), readInFlightLoad(t, ep, p.dk).Tokens)

		// Janitor / PluginState.Delete eviction path (OnEvicted) releases postScrape.
		p.PluginState.Delete(req3.RequestID)
		require.Equal(t, int64(0), readInFlightLoad(t, ep, p.dk).Tokens)

		// Fractional rounding check.
		time.Sleep(10 * time.Millisecond)
		setEngineLoadSample(ep, testEngineLoadAttrKey, 123.6, time.Now())
		require.Equal(t, int64(124), readInFlightLoad(t, ep, p.dk).Tokens)

		time.Sleep(10 * time.Millisecond)
		setEngineLoadSample(ep, testEngineLoadAttrKey, 123.4, time.Now())
		require.Equal(t, int64(123), readInFlightLoad(t, ep, p.dk).Tokens)

		// Clean up remaining requests.
		req0.SchedulingResult = res0
		p.ResponseBody(ctx, req0, &fwkrh.Response{EndOfStream: true}, nil)
		p.PluginState.Delete(reqLive.RequestID)
	})
}

func TestInFlightLoadProducer_EngineLoadMultiProfileAndCloneRelease(t *testing.T) {
	t.Parallel()

	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer func() {
			cancel()
			synctest.Wait()
		}()

		p := newEngineLoadTestProducer(ctx, t, Config{
			EngineLoadAttributeKey: testEngineLoadAttrKey,
		})
		ep := newModelServerWithRole("shared-ep", bylabel.RolePrefill)
		require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{
			Type:     datalayer.EventAddOrUpdate,
			Endpoint: ep,
		}))
		setEngineLoadSample(ep, testEngineLoadAttrKey, 1000, time.Now())
		require.Equal(t, int64(1000), readInFlightLoad(t, ep, p.dk).Tokens)

		// Dispatch a request targeting the same endpoint under two profiles.
		time.Sleep(10 * time.Millisecond)
		schedEp := fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())
		req := makeTokenRequest("req-multi-profile", 400)
		res := &fwksched.SchedulingResult{
			PrimaryProfileName: "decode",
			PrefillProfileName: "prefill",
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"prefill": {TargetEndpoints: []fwksched.Endpoint{schedEp}},
				"decode":  {TargetEndpoints: []fwksched.Endpoint{schedEp}},
			},
		}
		require.NoError(t, p.PreRequest(ctx, req, res))
		require.Equal(t, int64(1800), readInFlightLoad(t, ep, p.dk).Tokens)

		// Verify addedTokensEntry.Clone() shares postScrape idempotently: releasing
		// a clone and then the original decrements postScrape at most once.
		key := fwkplugin.StateKey(addedTokensKey(ep.GetMetadata().ID.String(), "prefill"))
		entry, err := fwkplugin.ReadPluginStateKey[*addedTokensEntry](p.PluginState, req.RequestID, key)
		require.NoError(t, err)
		cloned := entry.Clone().(*addedTokensEntry)
		cloned.releaseTokens()
		require.Equal(t, int64(1400), readInFlightLoad(t, ep, p.dk).Tokens)

		// EndOfStream releases both profiles; the already-unlinked prefill node must
		// not double-subtract, leaving Tokens back at 1000.
		req.SchedulingResult = res
		p.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
		require.Equal(t, int64(1000), readInFlightLoad(t, ep, p.dk).Tokens)
	})
}

func TestInFlightLoadProducer_EngineLoadFallbackAndFaultSemantics(t *testing.T) {
	t.Parallel()

	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer func() {
			cancel()
			synctest.Wait()
		}()

		// Use non-default maxAge (3s) so hardcoded 2s behavior would fail this test.
		const customMaxAge = 3 * time.Second
		p := newEngineLoadTestProducer(ctx, t, Config{
			EngineLoadAttributeKey: testEngineLoadAttrKey,
			EngineLoadMaxAge:       &metav1.Duration{Duration: customMaxAge},
		})
		ep := newModelServerWithRole("prefill-fault", bylabel.RolePrefill)
		eid := ep.GetMetadata().ID.String()

		require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{
			Type:     datalayer.EventAddOrUpdate,
			Endpoint: ep,
		}))

		// Router tracks 12,000 tokens.
		p.tokenTracker.add(eid, 12000)

		// 1. Absent sample falls back to router-tracked tokens.
		require.Equal(t, int64(12000), readInFlightLoad(t, ep, p.dk).Tokens)

		// 2. Zero ScrapeTime falls back.
		setEngineLoadSample(ep, testEngineLoadAttrKey, 4000, time.Time{})
		require.Equal(t, int64(12000), readInFlightLoad(t, ep, p.dk).Tokens)

		// 3. Fresh valid sample anchors.
		t0 := time.Now()
		setEngineLoadSample(ep, testEngineLoadAttrKey, 4000, t0)
		require.Equal(t, int64(4000), readInFlightLoad(t, ep, p.dk).Tokens)

		// Dispatch a post-scrape request while anchored (+700 -> anchored 4700, raw 12700).
		time.Sleep(100 * time.Millisecond)
		reqPost := makeTokenRequest("req-survives-bad-samples", 700)
		resPost := makePrefillSchedulingResult(ep)
		require.NoError(t, p.PreRequest(ctx, reqPost, resPost))
		require.Equal(t, int64(4700), readInFlightLoad(t, ep, p.dk).Tokens)

		// 4. Invalid samples (negative including small negative -0.1, NaN, +/-Inf,
		// >= float64(MaxInt64)) must fall back to router-tracked tokens (12700)
		// rather than clamping to 0, without mutating post.
		invalidValues := []struct {
			name string
			val  float64
		}{
			{name: "small negative -0.1", val: -0.1},
			{name: "large negative -500", val: -500},
			{name: "NaN", val: math.NaN()},
			{name: "+Inf", val: math.Inf(1)},
			{name: "-Inf", val: math.Inf(-1)},
			{name: "float64(MaxInt64)", val: float64(math.MaxInt64)},
			{name: "huge overflow 1e30", val: 1e30},
		}
		for _, iv := range invalidValues {
			time.Sleep(10 * time.Millisecond)
			setEngineLoadSample(ep, testEngineLoadAttrKey, iv.val, time.Now())
			require.Equal(t, int64(12700), readInFlightLoad(t, ep, p.dk).Tokens, "invalid sample %s should fall back", iv.name)
		}

		// 5. base + post int64 overflow (Nextafter(MaxInt64, 0) = 2^63-1024;
		// adding 2000 post tokens overflows int64) must fall back cleanly instead
		// of saturating to MaxInt64 and wrapping downstream scorers negative.
		reqBigPost := makeTokenRequest("req-overflow-post", 2000)
		resBigPost := makePrefillSchedulingResult(ep)
		require.NoError(t, p.PreRequest(ctx, reqBigPost, resBigPost))
		// Keep ScrapeTime == t0 so reqPost (700) and reqBigPost (2000) stay in post (2700 > 1024).
		setEngineLoadSample(ep, testEngineLoadAttrKey, math.Nextafter(float64(math.MaxInt64), 0), t0)
		require.Equal(t, int64(14700), readInFlightLoad(t, ep, p.dk).Tokens,
			"base+post int64 overflow must fall back to router-tracked tokens without retiring post")
		// Release reqBigPost and restore (4000, t0): proves reqPost (+700) survived intact.
		reqBigPost.SchedulingResult = resBigPost
		p.ResponseBody(ctx, reqBigPost, &fwkrh.Response{EndOfStream: true}, nil)
		setEngineLoadSample(ep, testEngineLoadAttrKey, 4000, t0)
		require.Equal(t, int64(4700), readInFlightLoad(t, ep, p.dk).Tokens)

		// 6. Preempted reader with an older ScrapeTime (< lastScrapeTime t0) returns
		// the fresher anchored value (4700) while lastScrapeTime is still fresh,
		// rather than spiking back to drifted raw tokens (12700).
		setEngineLoadSample(ep, testEngineLoadAttrKey, 1000, t0.Add(-50*time.Millisecond))
		require.Equal(t, int64(4700), readInFlightLoad(t, ep, p.dk).Tokens)

		// Restore (4000, t0) and verify exact maxAge boundary:
		// age == 3s is fresh; age == 3s + 1ns is stale.
		setEngineLoadSample(ep, testEngineLoadAttrKey, 4000, t0)
		remaining := customMaxAge - time.Since(t0)
		require.Positive(t, remaining)
		time.Sleep(remaining) // exact age == 3s (> default 2s)
		require.Equal(t, int64(4700), readInFlightLoad(t, ep, p.dk).Tokens,
			"sample at exact custom maxAge boundary must remain fresh")

		time.Sleep(time.Nanosecond) // age == 3s + 1ns
		require.Equal(t, int64(12700), readInFlightLoad(t, ep, p.dk).Tokens,
			"sample 1ns past custom maxAge must fall back")

		// 7. Slightly future ScrapeTime (concurrent scrape racing ahead of reader's
		// time.Now()) is accepted as fresh and recovers cleanly after staleness.
		tFuture := time.Now().Add(5 * time.Millisecond)
		setEngineLoadSample(ep, testEngineLoadAttrKey, 2500, tFuture)
		require.Equal(t, int64(2500), readInFlightLoad(t, ep, p.dk).Tokens)

		reqPost.SchedulingResult = resPost
		p.ResponseBody(ctx, reqPost, &fwkrh.Response{EndOfStream: true}, nil)
	})
}

func TestEngineLoadCheckedAddInt64(t *testing.T) {
	t.Parallel()

	sum, ok := checkedAddInt64(100, 50)
	require.True(t, ok)
	require.Equal(t, int64(150), sum)

	_, ok = checkedAddInt64(math.MaxInt64-10, 50)
	require.False(t, ok)

	_, ok = checkedAddInt64(math.MaxInt64, 1)
	require.False(t, ok)

	_, ok = checkedAddInt64(-1, 5)
	require.False(t, ok)
}

func TestInFlightLoadProducer_EngineLoadRoleEligible(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name                     string
		role                     string
		addEstimatedOutputTokens bool
	}{
		{name: "prefill_no_output", role: bylabel.RolePrefill, addEstimatedOutputTokens: false},
		{name: "prefill_with_output", role: bylabel.RolePrefill, addEstimatedOutputTokens: true},
		{name: "encode_prefill_no_output", role: bylabel.RoleEncodePrefill, addEstimatedOutputTokens: false},
		{name: "encode_prefill_with_output", role: bylabel.RoleEncodePrefill, addEstimatedOutputTokens: true},
		{name: "monolithic_unlabeled_no_output", role: "", addEstimatedOutputTokens: false},
		{name: "prefill_decode_no_output", role: bylabel.RolePrefillDecode, addEstimatedOutputTokens: false},
		{name: "encode_prefill_decode_no_output", role: bylabel.RoleEncodePrefillDecode, addEstimatedOutputTokens: false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			synctest.Test(t, func(t *testing.T) {
				ctx, cancel := context.WithCancel(context.Background())
				defer func() {
					cancel()
					synctest.Wait()
				}()

				p := newEngineLoadTestProducer(ctx, t, Config{
					EngineLoadAttributeKey:   testEngineLoadAttrKey,
					AddEstimatedOutputTokens: tc.addEstimatedOutputTokens,
				})
				ep := newModelServerWithRole("ep", tc.role)
				eid := ep.GetMetadata().ID.String()

				require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{
					Type:     datalayer.EventAddOrUpdate,
					Endpoint: ep,
				}))
				p.tokenTracker.add(eid, 8000)
				setEngineLoadSample(ep, testEngineLoadAttrKey, 0, time.Now())

				require.Equal(t, int64(0), readInFlightLoad(t, ep, p.dk).Tokens)
			})
		})
	}
}

func TestInFlightLoadProducer_EngineLoadRoleIneligible(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name                     string
		role                     string
		addEstimatedOutputTokens bool
	}{
		{name: "decode_no_output", role: bylabel.RoleDecode, addEstimatedOutputTokens: false},
		{name: "decode_with_output", role: bylabel.RoleDecode, addEstimatedOutputTokens: true},
		{name: "encode_no_output", role: bylabel.RoleEncode, addEstimatedOutputTokens: false},
		{name: "encode_with_output", role: bylabel.RoleEncode, addEstimatedOutputTokens: true},
		{name: "unknown_role_no_output", role: "custom-stage", addEstimatedOutputTokens: false},
		{name: "monolithic_unlabeled_with_output", role: "", addEstimatedOutputTokens: true},
		{name: "prefill_decode_with_output", role: bylabel.RolePrefillDecode, addEstimatedOutputTokens: true},
		{name: "encode_prefill_decode_with_output", role: bylabel.RoleEncodePrefillDecode, addEstimatedOutputTokens: true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			synctest.Test(t, func(t *testing.T) {
				ctx, cancel := context.WithCancel(context.Background())
				defer func() {
					cancel()
					synctest.Wait()
				}()

				p := newEngineLoadTestProducer(ctx, t, Config{
					EngineLoadAttributeKey:   testEngineLoadAttrKey,
					AddEstimatedOutputTokens: tc.addEstimatedOutputTokens,
				})
				ep := newModelServerWithRole("ep", tc.role)
				eid := ep.GetMetadata().ID.String()

				require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{
					Type:     datalayer.EventAddOrUpdate,
					Endpoint: ep,
				}))
				p.tokenTracker.add(eid, 8000)
				setEngineLoadSample(ep, testEngineLoadAttrKey, 0, time.Now())

				require.Equal(t, int64(8000), readInFlightLoad(t, ep, p.dk).Tokens,
					"ineligible endpoint must retain router-tracked tokens")
				p.engineLedger.mu.RLock()
				_, hasLedger := p.engineLedger.endpoints[eid]
				p.engineLedger.mu.RUnlock()
				require.False(t, hasLedger, "ineligible endpoint must not eagerly allocate a ledger entry")
			})
		})
	}
}

func TestInFlightLoadProducer_EngineLoadRoleUpdateRecomputesEligibility(t *testing.T) {
	t.Parallel()

	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer func() {
			cancel()
			synctest.Wait()
		}()

		p := newEngineLoadTestProducer(ctx, t, Config{
			EngineLoadAttributeKey:   testEngineLoadAttrKey,
			AddEstimatedOutputTokens: true,
		})
		ep := newModelServerWithRole("ep-relabel", bylabel.RoleDecode)
		eid := ep.GetMetadata().ID.String()

		require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{
			Type:     datalayer.EventAddOrUpdate,
			Endpoint: ep,
		}))
		p.tokenTracker.add(eid, 8000)
		setEngineLoadSample(ep, testEngineLoadAttrKey, 1500, time.Now())
		require.Equal(t, int64(8000), readInFlightLoad(t, ep, p.dk).Tokens)

		// Relabel decode -> prefill: starts anchoring.
		ep.UpdateMetadata(&datalayer.EndpointMetadata{
			ID:     ep.GetMetadata().ID,
			Labels: map[string]string{bylabel.RoleLabel: bylabel.RolePrefill},
		})
		require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{
			Type:     datalayer.EventAddOrUpdate,
			Endpoint: ep,
		}))
		require.Equal(t, int64(1500), readInFlightLoad(t, ep, p.dk).Tokens)

		// Relabel prefill -> decode: stops anchoring immediately.
		ep.UpdateMetadata(&datalayer.EndpointMetadata{
			ID:     ep.GetMetadata().ID,
			Labels: map[string]string{bylabel.RoleLabel: bylabel.RoleDecode},
		})
		require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{
			Type:     datalayer.EventAddOrUpdate,
			Endpoint: ep,
		}))
		require.Equal(t, int64(8000), readInFlightLoad(t, ep, p.dk).Tokens)
	})
}

func TestInFlightLoadProducer_EngineLoadCrossReplicaRuntimeIntegration(t *testing.T) {
	t.Parallel()

	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer func() {
			cancel()
			synctest.Wait()
		}()

		syncer := &stubPeerSyncer{
			peerLoad: &attrconcurrency.InFlightLoad{
				Requests:             3,
				Tokens:               9000,
				PendingRequests:      2,
				CompletionsPerSecond: 1.5,
			},
		}
		handle := testutils.NewTestHandle(ctx)
		p := newEngineLoadTestProducerWithHandle(t, handle, Config{
			EngineLoadAttributeKey: testEngineLoadAttrKey,
		})
		// Match configloader ordering: syncer is set on handle after plugin construction.
		handle.SetCrossReplicaSyncer(syncer)

		// Wire through real datalayer.Runtime so crossReplicaPublisher.handleEndpointEvent
		// installs p.syncDK right after p.Extract installs p.dk.
		rt := datagraph.NewRuntime(50 * time.Millisecond)
		require.NoError(t, p.RegisterDependencies(rt))
		require.NoError(t, rt.Configure(&datagraph.Config{Syncer: syncer}, logr.Discard()))

		prefillEp := rt.NewEndpoint(ctx, &datalayer.EndpointMetadata{
			ID:     types.NamespacedName{Name: "prefill-synced", Namespace: "default"},
			Labels: map[string]string{bylabel.RoleLabel: bylabel.RolePrefill},
		})
		decodeEp := rt.NewEndpoint(ctx, &datalayer.EndpointMetadata{
			ID:     types.NamespacedName{Name: "decode-synced", Namespace: "default"},
			Labels: map[string]string{bylabel.RoleLabel: bylabel.RoleDecode},
		})

		// 1. Eligible prefill pod: fresh engine sample (4000) + local post-scrape burst (600).
		t0 := time.Now()
		setEngineLoadSample(prefillEp, testEngineLoadAttrKey, 4000, t0)
		time.Sleep(50 * time.Millisecond)

		req := makeTokenRequest("req-local", 600)
		res := makePrefillSchedulingResult(prefillEp)
		require.NoError(t, p.PreRequest(ctx, req, res))

		got := readInFlightLoad(t, prefillEp, p.dk)
		require.Equal(t, int64(4600), got.Tokens, "anchored Tokens must be engineBase + localPostScrape without adding peer tokens")
		require.Equal(t, int64(4), got.Requests, "synced Requests (1 local + 3 peer) must be preserved")
		require.Equal(t, int64(3), got.PendingRequests, "synced PendingRequests (1 local + 2 peer) must be preserved")
		require.InDelta(t, 1.5, got.CompletionsPerSecond, 1e-9, "synced CompletionsPerSecond must be preserved")

		// 2. Ineligible decode pod: engine gauge 0 must NOT wipe synced local + peer Tokens.
		p.tokenTracker.add(decodeEp.GetMetadata().ID.String(), 1200)
		setEngineLoadSample(decodeEp, testEngineLoadAttrKey, 0, time.Now())
		gotDecode := readInFlightLoad(t, decodeEp, p.dk)
		require.Equal(t, int64(10200), gotDecode.Tokens, "decode pod must retain synced local + peer Tokens (1200 + 9000)")
		require.Equal(t, int64(3), gotDecode.Requests)

		// 3. Once prefill sample goes stale (> default 2s), fall back to full local + peer Tokens (600 + 9000 = 9600).
		time.Sleep(2100 * time.Millisecond)
		stale := readInFlightLoad(t, prefillEp, p.dk)
		require.Equal(t, int64(9600), stale.Tokens, "stale fallback must restore local + peer Tokens")
		require.Equal(t, int64(4), stale.Requests)

		req.SchedulingResult = res
		p.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
		rt.ReleaseEndpoint(prefillEp)
		rt.ReleaseEndpoint(decodeEp)
	})
}

// TestInFlightLoadProducer_EngineLoadCrossReplicaIncludesReservations reads
// the load between a pick-time reservation and its dispatch, with an engine
// load sample and cross-replica sync both active. The anchored Tokens must
// include this replica's reservation; otherwise a pick-time re-score on this
// replica misses the pick just made. After PreRequest converts the
// reservation into a dispatch, the tokens must be counted once, not twice.
func TestInFlightLoadProducer_EngineLoadCrossReplicaIncludesReservations(t *testing.T) {
	t.Parallel()

	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer func() {
			cancel()
			synctest.Wait()
		}()

		syncer := &stubPeerSyncer{
			peerLoad: &attrconcurrency.InFlightLoad{Requests: 3, Tokens: 9000, PendingRequests: 2},
		}
		handle := testutils.NewTestHandle(ctx)
		p := newEngineLoadTestProducerWithHandle(t, handle, Config{
			EngineLoadAttributeKey: testEngineLoadAttrKey,
		})
		handle.SetCrossReplicaSyncer(syncer)

		rt := datagraph.NewRuntime(50 * time.Millisecond)
		require.NoError(t, p.RegisterDependencies(rt))
		require.NoError(t, rt.Configure(&datagraph.Config{Syncer: syncer}, logr.Discard()))

		prefillEp := rt.NewEndpoint(ctx, &datalayer.EndpointMetadata{
			ID:     types.NamespacedName{Name: "prefill-reserved", Namespace: "default"},
			Labels: map[string]string{bylabel.RoleLabel: bylabel.RolePrefill},
		})
		setEngineLoadSample(prefillEp, testEngineLoadAttrKey, 4000, time.Now())
		time.Sleep(50 * time.Millisecond)

		res := makePrefillSchedulingResult(prefillEp)
		schedEp := res.ProfileResults["prefill"].TargetEndpoints[0]
		schedEp.Put(p.uncachedRequestTokensDk, &attrconcurrency.UncachedRequestTokens{Tokens: 600})

		// Picked and reserved, not yet dispatched.
		p.ReserveProfileResult(ctx, "req-reserved", "prefill", res.ProfileResults["prefill"])
		reserved := readInFlightLoad(t, prefillEp, p.dk)
		require.Equal(t, int64(4600), reserved.Tokens,
			"anchored Tokens must add this replica's reservation (engine 4000 + reserved 600)")
		require.Equal(t, int64(4), reserved.Requests, "synced Requests: 1 reservation + 3 peer")

		// Dispatched: the reservation becomes a post-scrape dispatch.
		req := makeTokenRequest("req-reserved", 600)
		require.NoError(t, p.PreRequest(ctx, req, res))
		dispatched := readInFlightLoad(t, prefillEp, p.dk)
		require.Equal(t, int64(4600), dispatched.Tokens,
			"after dispatch the 600 tokens must be counted once (post-scrape dispatch, no reservation)")
		require.Equal(t, int64(4), dispatched.Requests, "synced Requests: 1 dispatched + 3 peer")

		req.SchedulingResult = res
		p.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
		rt.ReleaseEndpoint(prefillEp)
	})
}

func TestInFlightLoadProducer_EngineLoadFlapAndMaxAgePruning(t *testing.T) {
	t.Parallel()

	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer func() {
			cancel()
			synctest.Wait()
		}()

		p := newEngineLoadTestProducer(ctx, t, Config{
			EngineLoadAttributeKey: testEngineLoadAttrKey,
			EngineLoadMaxAge:       &metav1.Duration{Duration: 2 * time.Second},
		})

		// 1. Flap safety: dispatch reqA on epA, delete epA, recreate epB under same ID.
		epA := newModelServerWithRole("prefill-flap", bylabel.RolePrefill)
		require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: epA}))
		reqA := makeTokenRequest("req-before-flap", 1000)
		resA := makePrefillSchedulingResult(epA)
		require.NoError(t, p.PreRequest(ctx, reqA, resA))

		require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventDelete, Endpoint: epA}))

		epB := newModelServerWithRole("prefill-flap", bylabel.RolePrefill)
		require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: epB}))
		setEngineLoadSample(epB, testEngineLoadAttrKey, 2000, time.Now())

		time.Sleep(20 * time.Millisecond)
		reqB := makeTokenRequest("req-after-flap", 500)
		resB := makePrefillSchedulingResult(epB)
		require.NoError(t, p.PreRequest(ctx, reqB, resB))
		require.Equal(t, int64(2500), readInFlightLoad(t, epB, p.dk).Tokens)

		// Late release of reqA must hit the orphaned ledger from epA, leaving epB intact.
		reqA.SchedulingResult = resA
		p.ResponseBody(ctx, reqA, &fwkrh.Response{StartOfStream: true, EndOfStream: true}, nil)
		require.Equal(t, int64(2500), readInFlightLoad(t, epB, p.dk).Tokens)

		reqB.SchedulingResult = resB
		p.ResponseBody(ctx, reqB, &fwkrh.Response{EndOfStream: true}, nil)
		require.Equal(t, int64(2000), readInFlightLoad(t, epB, p.dk).Tokens)

		// 2. MaxAge pruning bounds the dispatch list when scrapes stall on a silent endpoint.
		epSilent := newModelServerWithRole("prefill-silent", bylabel.RolePrefill)
		eidSilent := epSilent.GetMetadata().ID.String()
		require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: epSilent}))

		reqOld := makeTokenRequest("req-old", 1000)
		resOld := makePrefillSchedulingResult(epSilent)
		require.NoError(t, p.PreRequest(ctx, reqOld, resOld))

		time.Sleep(2100 * time.Millisecond) // exceeds maxAge (2s)
		reqFresh := makeTokenRequest("req-fresh", 400)
		resFresh := makePrefillSchedulingResult(epSilent)
		require.NoError(t, p.PreRequest(ctx, reqFresh, resFresh))

		ledger := p.engineLedger.getOrCreate(eidSilent)
		ledger.mu.Lock()
		gotPost := ledger.post
		count := 0
		for n := ledger.head; n != nil; n = n.next {
			count++
		}
		ledger.mu.Unlock()
		require.Equal(t, 1, count, "expired dispatch older than maxAge must be pruned")
		require.Equal(t, int64(400), gotPost)

		// Releasing already-pruned reqOld must NOT subtract from live reqFresh (+400).
		reqOld.SchedulingResult = resOld
		p.ResponseBody(ctx, reqOld, &fwkrh.Response{EndOfStream: true}, nil)
		ledger.mu.Lock()
		gotPostAfterOldRelease := ledger.post
		ledger.mu.Unlock()
		require.Equal(t, int64(400), gotPostAfterOldRelease,
			"releasing a maxAge-pruned dispatch must not subtract from live post")

		reqFresh.SchedulingResult = resFresh
		p.ResponseBody(ctx, reqFresh, &fwkrh.Response{EndOfStream: true}, nil)
		ledger.mu.Lock()
		require.Equal(t, int64(0), ledger.post)
		require.Nil(t, ledger.head)
		ledger.mu.Unlock()
	})
}

func TestInFlightLoadProducer_EngineLoadConcurrentStress(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	p := newEngineLoadTestProducer(ctx, t, Config{
		EngineLoadAttributeKey: testEngineLoadAttrKey,
	})
	ep := newModelServerWithRole("prefill-stress", bylabel.RolePrefill)
	eid := ep.GetMetadata().ID.String()
	require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{
		Type:     datalayer.EventAddOrUpdate,
		Endpoint: ep,
	}))
	setEngineLoadSample(ep, testEngineLoadAttrKey, 1000, time.Now())

	var wg sync.WaitGroup
	// Concurrent readers (use assert rather than require inside goroutines).
	for range 8 {
		wg.Go(func() {
			for range 200 {
				raw, ok := ep.GetAttributes().Get(p.dk)
				if !assert.True(t, ok) {
					return
				}
				load, ok := raw.(*attrconcurrency.InFlightLoad)
				if !assert.True(t, ok) {
					return
				}
				assert.GreaterOrEqual(t, load.Tokens, int64(0))
			}
		})
	}
	// Concurrent scrape updater.
	wg.Go(func() {
		for i := range 200 {
			setEngineLoadSample(ep, testEngineLoadAttrKey, float64(1000+i), time.Now())
		}
	})
	// Concurrent PreRequest + ResponseBody lifecycle.
	for g := range 8 {
		wg.Go(func() {
			for j := range 50 {
				req := makeTokenRequest(fmt.Sprintf("stress-%d-%d", g, j), 256)
				res := makePrefillSchedulingResult(ep)
				assert.NoError(t, p.PreRequest(ctx, req, res))
				req.SchedulingResult = res
				p.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true, EndOfStream: true}, nil)
			}
		})
	}
	wg.Wait()

	// Verify final drained state has zero leaked post-scrape tokens or nodes.
	ledger := p.engineLedger.getOrCreate(eid)
	ledger.mu.Lock()
	require.Equal(t, int64(0), ledger.post, "all completed stress requests must drain post to 0")
	require.Nil(t, ledger.head, "all completed stress requests must drain dispatch list")
	require.Nil(t, ledger.tail)
	ledger.mu.Unlock()
}

func BenchmarkInFlightLoadProducer_Get(b *testing.B) {
	const numEndpoints = 8

	setup := func(b *testing.B, cfg Config, withSyncer bool, sampleAge time.Duration, postDispatches int) (*InFlightLoadProducer, []*datalayer.ModelServer) {
		b.Helper()
		ctx, cancel := context.WithCancel(context.Background())
		b.Cleanup(cancel)

		handle := testutils.NewTestHandle(ctx)
		p := newEngineLoadTestProducerWithHandle(b, handle, cfg)
		var syncer *stubPeerSyncer
		if withSyncer {
			syncer = &stubPeerSyncer{
				peerLoad: &attrconcurrency.InFlightLoad{Requests: 2, Tokens: 4000, PendingRequests: 1, CompletionsPerSecond: 1.0},
			}
			handle.SetCrossReplicaSyncer(syncer)
		}

		eps := make([]*datalayer.ModelServer, numEndpoints)
		scrapeTime := time.Now().Add(-sampleAge)
		for i := range numEndpoints {
			ep := newModelServerWithRole(fmt.Sprintf("prefill-%d", i), bylabel.RolePrefill)
			require.NoError(b, p.Extract(ctx, datalayer.EndpointEvent{
				Type:     datalayer.EventAddOrUpdate,
				Endpoint: ep,
			}))
			if withSyncer {
				spec := p.CrossReplicaState()
				eid := ep.GetMetadata().ID.String()
				datalayer.NewSlot[*datalayer.DynamicAttribute](spec.AttributeKey).Put(ep.GetAttributes(), &datalayer.DynamicAttribute{
					Get: func() datalayer.Cloneable {
						val, _, _ := syncer.Get(ctx, spec, eid)
						return val.(datalayer.Cloneable)
					},
				})
			}
			if cfg.EngineLoadAttributeKey != "" {
				setEngineLoadSample(ep, cfg.EngineLoadAttributeKey, float64(2000+i*100), scrapeTime)
				// Prime the reconciledView cache for steady-state benchmarks.
				_, _ = ep.GetAttributes().Get(p.dk)
				for j := range postDispatches {
					req := makeTokenRequest(fmt.Sprintf("bench-%d-%d", i, j), 128)
					res := makePrefillSchedulingResult(ep)
					require.NoError(b, p.PreRequest(ctx, req, res))
				}
			}
			eps[i] = ep
		}
		return p, eps
	}

	b.Run("disabled", func(b *testing.B) {
		p, eps := setup(b, Config{}, false, 0, 0)
		b.ReportAllocs()
		i := 0
		for b.Loop() {
			_, _ = eps[i%numEndpoints].GetAttributes().Get(p.dk)
			i++
		}
	})

	b.Run("engine_load_fresh_steady_0_post", func(b *testing.B) {
		p, eps := setup(b, Config{
			EngineLoadAttributeKey: testEngineLoadAttrKey,
			EngineLoadMaxAge:       &metav1.Duration{Duration: time.Hour},
		}, false, 100*time.Millisecond, 0)
		b.ReportAllocs()
		i := 0
		for b.Loop() {
			_, _ = eps[i%numEndpoints].GetAttributes().Get(p.dk)
			i++
		}
	})

	b.Run("engine_load_fresh_steady_64_post", func(b *testing.B) {
		p, eps := setup(b, Config{
			EngineLoadAttributeKey: testEngineLoadAttrKey,
			EngineLoadMaxAge:       &metav1.Duration{Duration: time.Hour},
		}, false, 100*time.Millisecond, 64)
		b.ReportAllocs()
		i := 0
		for b.Loop() {
			_, _ = eps[i%numEndpoints].GetAttributes().Get(p.dk)
			i++
		}
	})

	b.Run("engine_load_stale_fallback", func(b *testing.B) {
		p, eps := setup(b, Config{
			EngineLoadAttributeKey: testEngineLoadAttrKey,
			EngineLoadMaxAge:       &metav1.Duration{Duration: 2 * time.Second},
		}, false, 5*time.Second, 0)
		b.ReportAllocs()
		i := 0
		for b.Loop() {
			_, _ = eps[i%numEndpoints].GetAttributes().Get(p.dk)
			i++
		}
	})

	b.Run("engine_load_syncer_active_fresh", func(b *testing.B) {
		p, eps := setup(b, Config{
			EngineLoadAttributeKey: testEngineLoadAttrKey,
			EngineLoadMaxAge:       &metav1.Duration{Duration: time.Hour},
		}, true, 100*time.Millisecond, 16)
		b.ReportAllocs()
		i := 0
		for b.Loop() {
			_, _ = eps[i%numEndpoints].GetAttributes().Get(p.dk)
			i++
		}
	})

	b.Run("engine_load_fresh_steady_parallel", func(b *testing.B) {
		p, eps := setup(b, Config{
			EngineLoadAttributeKey: testEngineLoadAttrKey,
			EngineLoadMaxAge:       &metav1.Duration{Duration: time.Hour},
		}, false, 100*time.Millisecond, 16)
		b.ReportAllocs()
		b.ResetTimer()
		b.RunParallel(func(pb *testing.PB) {
			i := 0
			for pb.Next() {
				_, _ = eps[i%numEndpoints].GetAttributes().Get(p.dk)
				i++
			}
		})
	})
}

func BenchmarkEndpointEngineLoad_ReconcileAdvance(b *testing.B) {
	ledger := &endpointEngineLoad{}
	baseTime := time.Now()
	b.ReportAllocs()
	i := 0
	for b.Loop() {
		ts := baseTime.Add(time.Duration(i+1) * time.Nanosecond)
		_, _ = ledger.reconcile(datalayer.ScalarSample{
			Value:      float64(2000 + i),
			ScrapeTime: ts,
		}, ts, time.Hour)
		i++
	}
}

func BenchmarkInFlightLoadProducer_PreRequestAndRelease(b *testing.B) {
	run := func(b *testing.B, cfg Config) {
		ctx, cancel := context.WithCancel(context.Background())
		b.Cleanup(cancel)

		p := newEngineLoadTestProducer(ctx, b, cfg)
		ep := newModelServerWithRole("prefill-bench", bylabel.RolePrefill)
		require.NoError(b, p.Extract(ctx, datalayer.EndpointEvent{
			Type:     datalayer.EventAddOrUpdate,
			Endpoint: ep,
		}))
		if cfg.EngineLoadAttributeKey != "" {
			setEngineLoadSample(ep, cfg.EngineLoadAttributeKey, 2000, time.Now())
			_, _ = ep.GetAttributes().Get(p.dk)
		}
		res := makePrefillSchedulingResult(ep)
		req := makeTokenRequest("bench-req", 512)
		req.SchedulingResult = res
		eos := &fwkrh.Response{StartOfStream: true, EndOfStream: true}

		b.ReportAllocs()
		for b.Loop() {
			_ = p.PreRequest(ctx, req, res)
			p.ResponseBody(ctx, req, eos, nil)
		}
	}

	b.Run("disabled", func(b *testing.B) {
		run(b, Config{})
	})
	b.Run("engine_load_enabled", func(b *testing.B) {
		run(b, Config{
			EngineLoadAttributeKey: testEngineLoadAttrKey,
			EngineLoadMaxAge:       &metav1.Duration{Duration: time.Hour},
		})
	})
}

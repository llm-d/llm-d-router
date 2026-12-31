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

package metrics

import (
	"bytes"
	"encoding/gob"
	"maps"
	"reflect"
	"slices"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/google/go-cmp/cmp"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
)

const exchangedID = "ns/pod-a"

// exchangingReplica is the extractor of one replica with one live endpoint, and
// the bytes its syncer holds of each peer's value for that endpoint.
type exchangingReplica struct {
	*Extractor
	endpoint *fwkdl.ModelServer
	held     map[*Extractor][]byte
}

type registrarFunc func(fwkdl.PendingRegistration) error

func (f registrarFunc) Register(p fwkdl.PendingRegistration) error { return f(p) }

func newExchangingReplica(t testing.TB) exchangingReplica {
	t.Helper()
	extractor, err := newCoreMetricsExtractorPlugin(t.Context(), "core", &modelServerExtractorParams{
		SyncCrossReplicaState: true,
		DefaultEngine:         "engine",
		EngineConfigs: []engineConfigParams{{
			Name:                      "engine",
			QueuedRequestsSpec:        defaultTotalQueuedRequestsMetric,
			DeferredRequestsSpec:      "vllm:deferred",
			RunningRequestsSpec:       defaultTotalRunningRequestsMetric,
			KVUsageSpec:               defaultKvCacheUsagePercentageMetric,
			LoRASpec:                  "vllm:lora_requests_info",
			CacheInfoSpec:             "vllm:cache_config_info",
			CacheTotalTokensSpec:      "vllm:capacity",
			CacheOffloadDetectionSpec: "vllm:offloaded",
			CustomMetrics:             []customMetricConfigParams{{AttributeKey: sampleOptionalKey, MetricSpec: sampleOptionalMetric, Optional: true}},
		}},
	})
	require.NoError(t, err)
	r := exchangingReplica{
		Extractor: extractor,
		endpoint:  fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: fwkdl.ID{Namespace: "ns", Name: "pod-a"}}, nil),
		held:      make(map[*Extractor][]byte),
	}
	require.NoError(t, extractor.RegisterDependencies(registrarFunc(func(p fwkdl.PendingRegistration) error {
		return p.Extractor.(fwkdl.EndpointExtractor).Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: r.endpoint})
	})))
	return r
}

func labeledFamily(labels map[string]string) *dto.MetricFamily {
	family := gaugeFamily(1)
	for name, value := range labels {
		family.Metric[0].Label = append(family.Metric[0].Label, &dto.LabelPair{Name: &name, Value: &value})
	}
	return family
}

func scraped(queue float64, optional ...float64) sourcemetrics.PrometheusMetricMap {
	families := sourcemetrics.PrometheusMetricMap{
		defaultTotalQueuedRequestsMetric:    gaugeFamily(queue),
		"vllm:deferred":                     gaugeFamily(1),
		defaultTotalRunningRequestsMetric:   gaugeFamily(2),
		defaultKvCacheUsagePercentageMetric: gaugeFamily(0.4),
		"vllm:cache_config_info": labeledFamily(map[string]string{
			CacheConfigBlockSizeInfoMetricName: "16", CacheConfigPrefixMatchUnitMetricName: "64", CacheConfigNumGPUBlocksMetricName: "900",
		}),
	}
	for _, value := range optional {
		families[sampleOptionalMetric] = gaugeFamily(value)
	}
	return families
}

func (r exchangingReplica) poll(t testing.TB, families sourcemetrics.PrometheusMetricMap) error {
	t.Helper()
	return r.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: families, Endpoint: r.endpoint})
}

func (r exchangingReplica) scrape(t testing.TB, queue float64, optional ...float64) {
	t.Helper()
	require.NoError(t, r.poll(t, scraped(queue, optional...)))
}

// receive takes what peer publishes now and prepares the aggregate of all peers,
// as a syncer does on arrival. It decodes every value again, as the redis-syncer
// does when any of them changed.
func (r exchangingReplica) receive(peer exchangingReplica) (any, error) {
	if value := peer.CrossReplicaState().Read(exchangedID); value == nil {
		delete(r.held, peer.Extractor)
	} else {
		data, err := value.(fwkdl.EncodedValue).Encoded()
		if err != nil {
			return nil, err
		}
		r.held[peer.Extractor] = data
	}
	return r.aggregate(slices.Collect(maps.Keys(r.held))...)
}

// aggregate combines the values held of the peers, in that order.
func (r exchangingReplica) aggregate(peers ...*Extractor) (any, error) {
	state := r.CrossReplicaState()
	values := make([]any, 0, len(peers))
	for _, peer := range peers {
		value := state.Aggregate(nil)
		if err := gob.NewDecoder(bytes.NewReader(r.held[peer])).Decode(value); err != nil {
			return nil, err
		}
		values = append(values, value)
	}
	return state.Aggregate(values), nil
}

func (r exchangingReplica) hear(t testing.TB, peer exchangingReplica) any {
	t.Helper()
	aggregate, err := r.receive(peer)
	require.NoError(t, err)
	return aggregate
}

func (r exchangingReplica) sync(t testing.TB, peer exchangingReplica) {
	t.Helper()
	require.NoError(t, r.ImportCrossReplica(t.Context(), exchangedID, r.hear(t, peer)))
}

// label moves the endpoint to the mapping of another engine.
func (r exchangingReplica) label(engine string) {
	metadata := *r.endpoint.GetMetadata()
	metadata.Labels = map[string]string{DefaultEngineTypeLabelKey: engine}
	r.endpoint.UpdateMetadata(&metadata)
}

func (r exchangingReplica) queue() int { return r.endpoint.GetMetrics().WaitingQueueSize }

func (r exchangingReplica) publishes() bool { return r.CrossReplicaState().Read(exchangedID) != nil }

func TestImportedScrapeReadsAsALocalOne(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		owner, peer := newExchangingReplica(t), newExchangingReplica(t)
		owner.scrape(t, 5, 7)
		time.Sleep(160 * time.Millisecond)
		owner.scrape(t, 6) // without the optional metric
		time.Sleep(30 * time.Millisecond)
		arrived := peer.hear(t, owner)
		time.Sleep(60 * time.Millisecond) // in the import queue
		require.NoError(t, peer.ImportCrossReplica(t.Context(), exchangedID, arrived))

		want, got := owner.endpoint.GetMetrics(), peer.endpoint.GetMetrics()
		assert.True(t, got.UpdateTime.Equal(want.UpdateTime))
		for field, value := range map[fwkdl.ScalarField]float64{
			fwkdl.ScalarFieldWaitingQueueSize:    6,
			fwkdl.ScalarFieldRunningRequestsSize: 2,
			fwkdl.ScalarFieldKVCacheUsagePercent: 0.4,
		} {
			sample := scalarSample(t, peer.endpoint, field)
			assert.InDelta(t, value, sample.Value, 0, field)
			assert.True(t, sample.ScrapeTime.Equal(got.UpdateTime), "load-aware-scorer needs both times equal")
		}
		assert.Equal(t, 250*time.Millisecond, time.Since(customSample(t, peer.endpoint, sampleOptionalKey).ScrapeTime), "a metric missing from the last scrape keeps its age")
		assert.Equal(t, want.WaitingQueueSize, got.WaitingQueueSize)
		assert.Equal(t, want.RunningRequestsSize, got.RunningRequestsSize)
		assert.InDelta(t, want.KVCacheUsagePercent, got.KVCacheUsagePercent, 0)
		assert.ElementsMatch(t, owner.endpoint.GetAttributes().Keys(), peer.endpoint.GetAttributes().Keys())
		for _, key := range owner.endpoint.GetAttributes().Keys() {
			wantValue, _ := owner.endpoint.GetAttributes().Get(key)
			gotValue, _ := peer.endpoint.GetAttributes().Get(key)
			assert.Equal(t, wantValue, gotValue, key)
		}

		assertScalarMetric(t, peer.endpoint, "EffectiveWaitingQueueSize", 5)

		// The next local scrape continues the imported samples, and publishes only
		// what this replica scraped.
		peer.scrape(t, 8)
		assert.InDelta(t, 7, customSample(t, peer.endpoint, sampleOptionalKey).Value, 0)
		assert.False(t, peer.CrossReplicaState().Read(exchangedID).(*scrape).Values[builtinMetrics].Valid)
	})
}

// TestEveryMetricIsExchanged fails for a field added to Metrics until the scrape
// here sets it and scrape carries it.
func TestEveryMetricIsExchanged(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		owner, peer := newExchangingReplica(t), newExchangingReplica(t)
		families := scraped(5, 9)
		families["vllm:lora_requests_info"] = labeledFamily(map[string]string{
			LoraInfoRunningAdaptersMetricName: "a,b", LoraInfoWaitingAdaptersMetricName: "c", LoraInfoMaxAdaptersMetricName: "4",
		})
		families["vllm:capacity"] = gaugeFamily(4096)
		families["vllm:offloaded"] = gaugeFamily(8)
		require.NoError(t, owner.poll(t, families))
		want, fields := owner.endpoint.GetMetrics(), reflect.TypeFor[fwkdl.Metrics]()
		for i := range fields.NumField() {
			require.False(t, reflect.ValueOf(*want).Field(i).IsZero(), "scrape %s here", fields.Field(i).Name)
		}

		peer.sync(t, owner)
		got := *peer.endpoint.GetMetrics()
		assert.Equal(t, want.ScalarSamples.String(), got.ScalarSamples.String())
		got.ScalarSamples = want.ScalarSamples // they name the mapping of their own replica
		assert.Empty(t, cmp.Diff(want, &got))

		// A scrape without these metrics keeps them.
		time.Sleep(50 * time.Millisecond)
		owner.scrape(t, 6)
		started := newExchangingReplica(t)
		started.sync(t, owner)
		got = *started.endpoint.GetMetrics()
		got.ScalarSamples = owner.endpoint.GetMetrics().ScalarSamples
		assert.Empty(t, cmp.Diff(owner.endpoint.GetMetrics(), &got))
	})
}

func TestScrapeIsEncodedOnce(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		owner, peer := newExchangingReplica(t), newExchangingReplica(t)
		owner.scrape(t, 5)
		peer.sync(t, owner)
		applied, first := peer.endpoint.GetMetrics(), peer.held[owner.Extractor]
		for range 50 {
			time.Sleep(15 * time.Millisecond)
			peer.sync(t, owner)
			require.Equal(t, first, peer.held[owner.Extractor], "published again without a change")
		}

		time.Sleep(time.Minute)
		peer.sync(t, owner)
		assert.NotEqual(t, first, peer.held[owner.Extractor], "with its current age")
		assert.Same(t, applied, peer.endpoint.GetMetrics(), "the same scrape is not applied again")

		time.Sleep(50 * time.Second)
		started := newExchangingReplica(t)
		started.sync(t, owner)
		age := time.Since(applied.UpdateTime)
		assert.GreaterOrEqual(t, time.Since(started.endpoint.GetMetrics().UpdateTime), age/2, "a replica that starts later sees that the scrape is old")

		owner.scrape(t, 6)
		peer.sync(t, owner)
		assert.Equal(t, 6, peer.queue())
	})
}

func TestNewestScrapeWins(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		a, b := newExchangingReplica(t), newExchangingReplica(t)
		require.False(t, a.publishes(), "nothing scraped")
		a.scrape(t, 1)
		time.Sleep(50 * time.Millisecond)
		b.scrape(t, 2)
		time.Sleep(50 * time.Millisecond)

		b.sync(t, a)
		assert.Equal(t, 2, b.queue(), "b scraped later")
		require.True(t, b.publishes())

		a.sync(t, b)
		assert.Equal(t, 2, a.queue())
		assert.False(t, a.publishes(), "an import is not published again")

		time.Sleep(time.Millisecond)
		a.scrape(t, 3)
		assert.True(t, a.publishes())
	})
}

func TestStoppedOwnerGivesWay(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		stopped, owner, reader := newExchangingReplica(t), newExchangingReplica(t), newExchangingReplica(t)
		stopped.scrape(t, 1)
		time.Sleep(time.Millisecond)
		reader.sync(t, stopped)
		for queue := 2; queue < 50; queue++ {
			time.Sleep(50 * time.Millisecond)
			owner.scrape(t, float64(queue))
			time.Sleep(20 * time.Millisecond)
			reader.sync(t, stopped) // its value is never withdrawn
			reader.sync(t, owner)
			require.Equal(t, queue, reader.queue())
		}
	})
}

func TestImportQueueDoesNotMakeAScrapeYounger(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		owner, reader := newExchangingReplica(t), newExchangingReplica(t)
		owner.scrape(t, 1)
		time.Sleep(5 * time.Millisecond)
		arrived := reader.hear(t, owner)
		time.Sleep(300 * time.Millisecond)
		reader.scrape(t, 17)
		time.Sleep(10 * time.Millisecond)
		require.NoError(t, reader.ImportCrossReplica(t.Context(), exchangedID, arrived))
		assert.Equal(t, 17, reader.queue())
		assert.True(t, reader.publishes())
	})
}

func TestWithdrawalDoesNotBringBackAnOlderScrape(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		a, b, reader := newExchangingReplica(t), newExchangingReplica(t), newExchangingReplica(t)
		a.scrape(t, 1)
		reader.sync(t, a)
		time.Sleep(20 * time.Millisecond)
		b.scrape(t, 13)
		reader.sync(t, b)
		b.exchange.registered(exchangedID).published.Store(nil)
		reader.sync(t, b)
		require.Len(t, reader.held, 1)
		assert.Equal(t, 13, reader.queue())
	})
}

func TestRestartedPublisherIsANewOne(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		before, after, reader := newExchangingReplica(t), newExchangingReplica(t), newExchangingReplica(t)
		for queue := range 5 {
			before.scrape(t, float64(queue))
			reader.sync(t, before)
			time.Sleep(time.Millisecond)
		}
		after.scrape(t, 9)
		reader.sync(t, after)
		assert.Equal(t, 9, reader.queue(), "its sequence starts over")

		receipts := reader.exchange.registered(exchangedID).receipts
		assert.Len(t, receipts, 2)
		time.Sleep(2 * receiptTTL)
		third := newExchangingReplica(t)
		third.scrape(t, 10)
		delete(reader.held, before.Extractor)
		delete(reader.held, after.Extractor)
		reader.sync(t, third)
		assert.Len(t, receipts, 1, "publishers that are gone are forgotten")
	})
}

func TestHeldScrapeOfAStoppedOwnerStaysOld(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		stopped, owner, reader := newExchangingReplica(t), newExchangingReplica(t), newExchangingReplica(t)
		stopped.scrape(t, 1)
		reader.sync(t, stopped)
		time.Sleep(2 * receiptTTL) // a stateTTL has no upper bound
		owner.scrape(t, 2)
		time.Sleep(time.Millisecond)
		data, err := owner.CrossReplicaState().Read(exchangedID).(fwkdl.EncodedValue).Encoded()
		require.NoError(t, err)
		reader.held[owner.Extractor] = data

		peers, err := reader.aggregate(owner.Extractor, stopped.Extractor)
		require.NoError(t, err)
		require.NoError(t, reader.ImportCrossReplica(t.Context(), exchangedID, peers))
		assert.Equal(t, 2, reader.queue())
	})
}

func TestLateArrivalOfAnEarlierScrapeIsIgnored(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		owner, reader := newExchangingReplica(t), newExchangingReplica(t)
		owner.scrape(t, 1)
		earlier := owner.CrossReplicaState().Read(exchangedID).(*scrape).fetchedAt(time.Time{})
		time.Sleep(20 * time.Millisecond)
		owner.scrape(t, 2)
		reader.hear(t, owner)
		assert.Zero(t, reader.CrossReplicaState().Aggregate([]any{earlier}).(*scrape).Sequence)
	})
}

func TestLocalScrapeBeforeAnAppliedOneIsIgnored(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		owner, reader := newExchangingReplica(t), newExchangingReplica(t)
		cached := time.Now()
		time.Sleep(20 * time.Millisecond)
		owner.scrape(t, 17)
		reader.sync(t, owner)
		applied := reader.endpoint.GetMetrics()
		require.NoError(t, reader.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: scraped(2), Endpoint: reader.endpoint, ScrapeTime: cached}))
		assert.Same(t, applied, reader.endpoint.GetMetrics())
		assertScalarMetric(t, reader.endpoint, WaitingQueueSizeKey, 17)
		assert.False(t, reader.publishes())
	})
}

func TestMissingMetricKeepsItsLastObservation(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		owner, reader := newExchangingReplica(t), newExchangingReplica(t)
		families := scraped(42)
		families["vllm:capacity"] = gaugeFamily(4096)
		require.NoError(t, reader.poll(t, families))
		queue := scalarSample(t, reader.endpoint, fwkdl.ScalarFieldWaitingQueueSize)

		time.Sleep(100 * time.Millisecond)
		require.Error(t, owner.poll(t, sourcemetrics.PrometheusMetricMap{defaultKvCacheUsagePercentageMetric: gaugeFamily(0.9)}))
		reader.sync(t, owner)

		got := reader.endpoint.GetMetrics()
		assert.InDelta(t, 0.9, got.KVCacheUsagePercent, 0)
		assert.True(t, got.UpdateTime.Equal(time.Now()))
		assert.Equal(t, 42, got.WaitingQueueSize)
		assert.Equal(t, queue, scalarSample(t, reader.endpoint, fwkdl.ScalarFieldWaitingQueueSize))
		assertScalarMetric(t, reader.endpoint, WaitingQueueSizeKey, 42)
		assert.Equal(t, 4096, got.KvCacheMaxTokenCapacity)
	})
}

func TestEarlierScrapeFillsMissingMetrics(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		owner, reader := newExchangingReplica(t), newExchangingReplica(t)
		owner.scrape(t, 5)
		time.Sleep(10 * time.Millisecond)
		require.Error(t, reader.poll(t, sourcemetrics.PrometheusMetricMap{defaultKvCacheUsagePercentageMetric: gaugeFamily(0.9)}))
		scrapedAt := time.Now()
		reader.sync(t, owner)

		got := reader.endpoint.GetMetrics()
		assert.Equal(t, 5, got.WaitingQueueSize)
		assert.Equal(t, 10*time.Millisecond, scrapedAt.Sub(scalarSample(t, reader.endpoint, fwkdl.ScalarFieldWaitingQueueSize).ScrapeTime))
		assert.InDelta(t, 0.9, got.KVCacheUsagePercent, 0)
		assert.True(t, got.UpdateTime.Equal(scrapedAt))
		assert.True(t, reader.publishes(), "its own scrape is the later one")
	})
}

func TestSharedFetchIsPublishedOnce(t *testing.T) {
	r := newExchangingReplica(t)
	in := fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: scraped(1), Endpoint: r.endpoint, ScrapeTime: time.Now()}
	require.NoError(t, r.Extract(t.Context(), in))
	published := r.CrossReplicaState().Read(exchangedID)
	require.NoError(t, r.Extract(t.Context(), in))
	assert.Same(t, published, r.CrossReplicaState().Read(exchangedID))
}

func TestScrapeOfAnotherMappingIsIgnored(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		owner, reader := newExchangingReplica(t), newExchangingReplica(t)
		owner.scrape(t, 5, 7)
		reader.label("vllm-omni")
		reader.sync(t, owner)
		assert.False(t, reader.endpoint.GetMetrics().Updated())
		assert.Empty(t, reader.endpoint.GetAttributes().Keys())
	})
}

func TestMappingSwitchWithdrawsTheScrape(t *testing.T) {
	omni := sourcemetrics.PrometheusMetricMap{"vllm_omni:num_requests_waiting": gaugeFamily(7), "vllm_omni:num_requests_running": gaugeFamily(1)}
	for name, seen := range map[string]func(t *testing.T, r, peer exchangingReplica){
		"by an import":     func(t *testing.T, r, peer exchangingReplica) { r.sync(t, peer) },
		"by a failed poll": func(t *testing.T, r, _ exchangingReplica) { require.Error(t, r.poll(t, nil)) },
	} {
		t.Run(name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				r, peer := newExchangingReplica(t), newExchangingReplica(t)
				peer.label("vllm-omni")
				require.NoError(t, peer.poll(t, omni))
				time.Sleep(time.Millisecond)
				r.scrape(t, 1) // later than the peer's
				require.True(t, r.publishes())
				r.label("vllm-omni")
				seen(t, r, peer)
				assert.False(t, r.publishes(), "a scrape of the previous mapping")
			})
		})
	}
}

func TestImportBeforeTheEndpointEventIsRetried(t *testing.T) {
	r, peer := newExchangingReplica(t), newExchangingReplica(t)
	peer.scrape(t, 1)
	arrived := r.hear(t, peer)
	events := endpointEvents{r.Extractor}
	require.NoError(t, events.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: r.endpoint}))
	require.ErrorIs(t, r.ImportCrossReplica(t.Context(), exchangedID, arrived), errEndpointNotReady)

	require.NoError(t, events.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: r.endpoint}))
	require.NoError(t, r.ImportCrossReplica(t.Context(), exchangedID, arrived))
	assert.Equal(t, 1, r.queue())
}

func TestMappingIdentityFollowsTheConfiguration(t *testing.T) {
	identity := func(queue string, filterByRank bool) uint64 {
		mapping, err := NewMapping(queue, "running", "", "", "")
		require.NoError(t, err)
		registry := NewMappingRegistry()
		require.NoError(t, registry.Register("engine", mapping))
		x, err := newExchange(registry, filterByRank)
		require.NoError(t, err)
		return x.mappings[mapping]
	}
	same := identity(`queue{a="1",b="2"}`, false)
	assert.Equal(t, same, identity(`queue{b="2",a="1"}`, false))
	assert.NotEqual(t, same, identity(`queue{a="1"}`, false))
	assert.NotEqual(t, same, identity(`queue{a="1",b="2"}`, true))
}

func TestPublishedScrapeDoesNotChange(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newExchangingReplica(t)
		r.scrape(t, 1, 7)
		published := r.CrossReplicaState().Read(exchangedID).(*scrape)
		time.Sleep(10 * time.Millisecond)
		r.scrape(t, 2)
		next := r.CrossReplicaState().Read(exchangedID).(*scrape)
		assert.Equal(t, observation{Valid: true, Value: 1}, published.Values[waitingQueue])
		assert.Equal(t, observation{Valid: true, Value: 7}, published.Values[builtinMetrics])
		assert.Equal(t, observation{Valid: true, Value: 2}, next.Values[waitingQueue])
		assert.Equal(t, observation{Valid: true, Value: 7, Before: 10 * time.Millisecond}, next.Values[builtinMetrics])
	})
}

func TestReplicaPublishesItsOwnObservations(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		a, b := newExchangingReplica(t), newExchangingReplica(t)
		withAdapter := func(name string, optional float64) sourcemetrics.PrometheusMetricMap {
			families := scraped(1, optional)
			families["vllm:lora_requests_info"] = labeledFamily(map[string]string{LoraInfoRunningAdaptersMetricName: name})
			return families
		}
		require.NoError(t, a.poll(t, withAdapter("a", 7)))
		time.Sleep(10 * time.Millisecond)
		require.NoError(t, b.poll(t, withAdapter("b", 8)))
		a.sync(t, b)
		time.Sleep(10 * time.Millisecond)
		a.scrape(t, 2)
		require.Contains(t, a.endpoint.GetMetrics().ActiveModels, "b")
		published := a.CrossReplicaState().Read(exchangedID).(*scrape)
		assert.Equal(t, observation{Valid: true, Value: 7, Before: 20 * time.Millisecond}, published.Values[builtinMetrics])
		assert.Equal(t, observation{Valid: true, Before: 20 * time.Millisecond}, published.Values[adapters])
		assert.Equal(t, map[string]int{"a": 0}, published.ActiveModels)
	})
}

// slowEndpoint does not write metrics before release is closed.
type slowEndpoint struct {
	*fwkdl.ModelServer
	writing, release chan struct{}
}

func (e slowEndpoint) UpdateMetrics(m *fwkdl.Metrics) {
	close(e.writing)
	<-e.release
	e.ModelServer.UpdateMetrics(m)
}

func TestSlowImportBlocksNothingElse(t *testing.T) {
	r, peer := newExchangingReplica(t), newExchangingReplica(t)
	peer.scrape(t, 2)
	slow := slowEndpoint{r.endpoint, make(chan struct{}), make(chan struct{})}
	other := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: fwkdl.ID{Namespace: "ns", Name: "pod-b"}}, nil)
	for _, endpoint := range []fwkdl.Endpoint{slow, other} {
		require.NoError(t, endpointEvents{r.Extractor}.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: endpoint}))
	}
	imported := make(chan error, 1)
	arrived := r.hear(t, peer)
	go func() { imported <- r.ImportCrossReplica(t.Context(), exchangedID, arrived) }()
	<-slow.writing

	timeout := time.AfterFunc(10*time.Second, func() { close(slow.release) })
	require.NoError(t, r.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: scraped(3), Endpoint: other}))
	assert.NotNil(t, r.CrossReplicaState().Read("ns/pod-b"))
	r.publishes()
	r.hear(t, peer)
	if !timeout.Stop() {
		t.Fatal("a scrape of another endpoint, a Read or an arriving value waited for the import")
	}
	close(slow.release)
	require.NoError(t, <-imported)
	assert.Equal(t, 2, r.queue())
}

func TestScrapesAndImportsRunConcurrently(t *testing.T) {
	a, b := newExchangingReplica(t), newExchangingReplica(t)
	var wg sync.WaitGroup
	for _, pair := range [][2]exchangingReplica{{a, b}, {b, a}} {
		local, peer := pair[0], pair[1]
		wg.Go(func() {
			for i := range 300 {
				if err := local.poll(t, scraped(float64(i), float64(i))); err != nil {
					t.Error(err)
				}
			}
		})
		wg.Go(func() {
			for range 300 {
				peers, err := local.receive(peer)
				if err != nil {
					t.Error(err)
					return
				}
				in := peers.(*scrape)
				if in.Sequence != 0 && in.Values[waitingQueue].Value != in.Values[builtinMetrics].Value {
					t.Errorf("a scrape mixes two polls: %+v", in.Values)
				}
				if err := local.ImportCrossReplica(t.Context(), exchangedID, in); err != nil {
					t.Error(err)
				}
			}
		})
	}
	wg.Wait()
	for _, r := range []exchangingReplica{a, b} {
		sample := scalarSample(t, r.endpoint, fwkdl.ScalarFieldWaitingQueueSize)
		assert.InDelta(t, r.queue(), sample.Value, 0)
		assertScalarMetric(t, r.endpoint, WaitingQueueSizeKey, sample.Value)
	}
}

func TestScrapesStayLocalByDefault(t *testing.T) {
	plugin, err := CoreMetricsExtractorFactory("core", nil, nil)
	require.NoError(t, err)
	extractor := plugin.(*Extractor)
	assert.True(t, extractor.CrossReplicaState().SyncDisabled)
	require.NoError(t, extractor.RegisterDependencies(registrarFunc(func(fwkdl.PendingRegistration) error {
		t.Error("registered for endpoint events")
		return nil
	})))
}

func TestReplacedEndpointStartsWithoutScrapes(t *testing.T) {
	r := newExchangingReplica(t)
	r.scrape(t, 1)
	require.True(t, r.publishes())
	replacement := fwkdl.NewEndpoint(r.endpoint.GetMetadata(), nil)
	events := endpointEvents{r.Extractor}
	require.NoError(t, events.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: replacement}))
	assert.False(t, r.publishes())
	r.scrape(t, 2)
	assert.False(t, r.publishes(), "a late scrape of the old object")
	assert.False(t, replacement.GetMetrics().Updated())
	require.NoError(t, events.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: r.endpoint}))
	assert.Contains(t, r.exchange.endpoints, exchangedID, "a late delete of the old object keeps the new one")
	require.NoError(t, events.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: replacement}))
	assert.Empty(t, r.exchange.endpoints)
}

var _ fwkplugin.Plugin = endpointEvents{}

func BenchmarkExchangeScrape(b *testing.B) {
	owner, peer := newExchangingReplica(b), newExchangingReplica(b)
	owner.scrape(b, 5, 7)
	spec := owner.CrossReplicaState()
	b.Run("publish", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			data, err := spec.Read(exchangedID).(*scrape).Encoded()
			if err != nil {
				b.Fatal(err)
			}
			b.ReportMetric(float64(len(data)), "bytes")
		}
	})
	b.Run("encode", func(b *testing.B) {
		s := spec.Read(exchangedID).(*scrape)
		b.ReportAllocs()
		for b.Loop() {
			s.encoded = nil
			if _, err := s.Encoded(); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("receive", func(b *testing.B) {
		data, err := spec.Read(exchangedID).(*scrape).Encoded()
		require.NoError(b, err)
		b.ReportAllocs()
		sequence := uint64(0)
		for b.Loop() {
			in := &scrape{}
			if err := gob.NewDecoder(bytes.NewReader(data)).Decode(in); err != nil {
				b.Fatal(err)
			}
			sequence++
			in.Sequence = sequence
			if err := peer.ImportCrossReplica(b.Context(), exchangedID, peer.CrossReplicaState().Aggregate([]any{in})); err != nil {
				b.Fatal(err)
			}
		}
	})
	for _, bc := range []struct {
		name    string
		replica exchangingReplica
	}{{"scrape shared", owner}, {"scrape local", owner.local(b)}} {
		b.Run(bc.name, func(b *testing.B) {
			families := scraped(5, 7)
			b.ReportAllocs()
			for b.Loop() {
				if err := bc.replica.poll(b, families); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// local returns a replica that shares nothing.
func (r exchangingReplica) local(t testing.TB) exchangingReplica {
	t.Helper()
	extractor := newExchangingReplica(t).Extractor
	extractor.exchange = nil
	return exchangingReplica{Extractor: extractor, endpoint: fwkdl.NewEndpoint(r.endpoint.GetMetadata(), nil)}
}

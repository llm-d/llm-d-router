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
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
)

// exchangingReplica is the extractor of one replica with one live endpoint.
type exchangingReplica struct {
	*Extractor
	endpoint *fwkdl.ModelServer
}

const exchangedID = "ns/pod-a"

type registrarFunc func(fwkdl.PendingRegistration) error

func (f registrarFunc) Register(p fwkdl.PendingRegistration) error { return f(p) }

func newExchangingReplica(t testing.TB) exchangingReplica {
	t.Helper()
	extractor, err := newCoreMetricsExtractorPlugin(t.Context(), "core", &modelServerExtractorParams{
		SyncCrossReplicaState: true,
		DefaultEngine:         "engine",
		EngineConfigs: []engineConfigParams{{
			Name:                 "engine",
			QueuedRequestsSpec:   defaultTotalQueuedRequestsMetric,
			DeferredRequestsSpec: "vllm:deferred",
			RunningRequestsSpec:  defaultTotalRunningRequestsMetric,
			KVUsageSpec:          defaultKvCacheUsagePercentageMetric,
			CustomMetrics:        []customMetricConfigParams{{AttributeKey: sampleOptionalKey, MetricSpec: sampleOptionalMetric, Optional: true}},
		}},
	})
	require.NoError(t, err)
	r := exchangingReplica{Extractor: extractor, endpoint: fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: fwkdl.ID{Namespace: "ns", Name: "pod-a"}}, nil)}
	require.NoError(t, extractor.RegisterDependencies(registrarFunc(func(p fwkdl.PendingRegistration) error {
		return p.Extractor.(fwkdl.EndpointExtractor).Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: r.endpoint})
	})))
	return r
}

func (r exchangingReplica) scrape(t testing.TB, queue float64, optional ...float64) {
	t.Helper()
	families := sourcemetrics.PrometheusMetricMap{
		defaultTotalQueuedRequestsMetric:    gaugeFamily(queue),
		"vllm:deferred":                     gaugeFamily(1),
		defaultTotalRunningRequestsMetric:   gaugeFamily(2),
		defaultKvCacheUsagePercentageMetric: gaugeFamily(0.4),
	}
	for _, value := range optional {
		families[sampleOptionalMetric] = gaugeFamily(value)
	}
	require.NoError(t, r.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: families, Endpoint: r.endpoint}))
}

// publish returns the encoded scrape the replica publishes, or nil if it holds none.
func (r exchangingReplica) publish(t testing.TB) []byte {
	t.Helper()
	value := r.CrossReplicaState().Read(exchangedID)
	if value == nil {
		return nil
	}
	var buf bytes.Buffer
	require.NoError(t, gob.NewEncoder(&buf).Encode(value))
	return buf.Bytes()
}

// receive imports an encoded scrape as a syncer hands it over. skew is how far
// the publisher's clock is ahead of this replica's.
func (r exchangingReplica) receive(t testing.TB, data []byte, skew time.Duration) {
	t.Helper()
	in := r.CrossReplicaState().Aggregate(nil).(*scrape)
	require.NoError(t, gob.NewDecoder(bytes.NewReader(data)).Decode(in))
	on := in.Metrics.UpdateTime
	in.Metrics.UpdateTime = on.Add(skew)
	in.Metrics.ScalarSamples = fwkdl.RebaseScalarSamples(in.Metrics.ScalarSamples, 0, on, on.Add(skew))
	require.NoError(t, r.ImportCrossReplica(t.Context(), exchangedID, r.CrossReplicaState().Aggregate([]any{in})))
}

func TestImportedScrapeReadsAsALocalOne(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		owner, peer := newExchangingReplica(t), newExchangingReplica(t)
		owner.scrape(t, 5, 7)
		time.Sleep(50 * time.Millisecond)
		owner.scrape(t, 6) // without the optional metric
		time.Sleep(30 * time.Millisecond)
		published := owner.publish(t)
		time.Sleep(20 * time.Millisecond)
		peer.receive(t, published, -time.Hour)

		want, got := owner.endpoint.GetMetrics(), peer.endpoint.GetMetrics()
		assert.WithinDuration(t, time.Now(), got.UpdateTime, 30*time.Millisecond, "dated by the age at publication, whatever the owner's clock says")
		assert.True(t, got.UpdateTime.After(want.UpdateTime), "never older than the real scrape")
		for field, value := range map[fwkdl.ScalarField]float64{
			fwkdl.ScalarFieldWaitingQueueSize:    6,
			fwkdl.ScalarFieldRunningRequestsSize: 2,
			fwkdl.ScalarFieldKVCacheUsagePercent: 0.4,
		} {
			sample := scalarSample(t, peer.endpoint, field)
			assert.InDelta(t, value, sample.Value, 0, field)
			assert.True(t, sample.ScrapeTime.Equal(got.UpdateTime), "load-aware-scorer needs both times equal")
		}
		assert.Equal(t, 50*time.Millisecond, got.UpdateTime.Sub(customSample(t, peer.endpoint, sampleOptionalKey).ScrapeTime), "a metric missing from the last scrape keeps its age")
		assert.Equal(t, want.WaitingQueueSize, got.WaitingQueueSize)
		assert.Equal(t, want.RunningRequestsSize, got.RunningRequestsSize)
		assert.InDelta(t, want.KVCacheUsagePercent, got.KVCacheUsagePercent, 0)
		assert.ElementsMatch(t, owner.endpoint.GetAttributes().Keys(), peer.endpoint.GetAttributes().Keys())
		for _, key := range owner.endpoint.GetAttributes().Keys() {
			wantValue, _ := owner.endpoint.GetAttributes().Get(key)
			gotValue, _ := peer.endpoint.GetAttributes().Get(key)
			assert.Equal(t, wantValue, gotValue, key)
		}

		// The next local scrape continues the imported samples.
		time.Sleep(time.Millisecond)
		peer.scrape(t, 8)
		assert.InDelta(t, 7, customSample(t, peer.endpoint, sampleOptionalKey).Value, 0)
	})
}

func TestUnchangedPeerScrapeGoesStale(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		owner, peer := newExchangingReplica(t), newExchangingReplica(t)
		owner.scrape(t, 5)
		peer.receive(t, owner.publish(t), 0)
		imported := peer.endpoint.GetMetrics().UpdateTime

		time.Sleep(200 * time.Millisecond)
		again := owner.publish(t)
		time.Sleep(20 * time.Millisecond) // a longer wait for the import dates it later
		peer.receive(t, again, 0)
		assert.True(t, peer.endpoint.GetMetrics().UpdateTime.Equal(imported), "publishing the same scrape again does not refresh it")
		owner.scrape(t, 6)
		peer.receive(t, owner.publish(t), 0)
		assert.Equal(t, 6, peer.endpoint.GetMetrics().WaitingQueueSize)
	})
}

func TestNewestScrapeWins(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		a, b := newExchangingReplica(t), newExchangingReplica(t)
		require.Nil(t, a.publish(t), "nothing scraped")
		a.scrape(t, 1)
		time.Sleep(50 * time.Millisecond)
		b.scrape(t, 2)
		time.Sleep(50 * time.Millisecond)

		b.receive(t, a.publish(t), 0)
		assert.Equal(t, 2, b.endpoint.GetMetrics().WaitingQueueSize, "b scraped later")
		require.NotNil(t, b.publish(t))

		a.receive(t, b.publish(t), 0)
		assert.Equal(t, 2, a.endpoint.GetMetrics().WaitingQueueSize)
		assert.Nil(t, a.publish(t), "an import is not published again")

		time.Sleep(time.Millisecond)
		a.scrape(t, 3)
		assert.NotNil(t, a.publish(t))
	})
}

func TestYoungestScrapeIgnoresClocks(t *testing.T) {
	at := time.Now()
	old := &scrape{Metrics: fwkdl.Metrics{UpdateTime: at.Add(time.Hour)}, Age: 400 * time.Millisecond}
	young := &scrape{Metrics: fwkdl.Metrics{UpdateTime: at}, Age: 20 * time.Millisecond}
	assert.Same(t, young, youngest([]any{old, young, &scrape{}}))
	assert.Equal(t, &scrape{}, youngest(nil))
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
	require.NotNil(t, r.publish(t))
	replacement := fwkdl.NewEndpoint(r.endpoint.GetMetadata(), nil)
	events := endpointEvents{r.Extractor}
	require.NoError(t, events.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: replacement}))
	assert.Nil(t, r.publish(t))
	require.NoError(t, events.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: r.endpoint}))
	assert.Contains(t, r.exchange.endpoints, exchangedID, "a late delete of the old object keeps the new one")
	require.NoError(t, events.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: replacement}))
	assert.Empty(t, r.exchange.endpoints)
}

var _ fwkplugin.Plugin = endpointEvents{}

func BenchmarkExchangeScrape(b *testing.B) {
	owner, peer := newExchangingReplica(b), newExchangingReplica(b)
	owner.scrape(b, 5, 7)
	b.Run("publish", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			b.ReportMetric(float64(len(owner.publish(b))), "bytes")
		}
	})
	b.Run("receive", func(b *testing.B) {
		data := owner.publish(b)
		b.ReportAllocs()
		skew := time.Duration(0)
		for b.Loop() {
			skew += time.Millisecond
			peer.receive(b, data, skew)
		}
	})
}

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

package orcaload_test

import (
	"bytes"
	"encoding/gob"
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrloadsnapshot "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/loadsnapshot"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/orcaload"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

const (
	formatHeader = "endpoint-load-metrics-format"
	reportHeader = "endpoint-load-metrics"

	// vLLM's Rust frontend writes this report (vllm-project/vllm#75160).
	rustReport = "TEXT named_metrics.num_requests_running=4, named_metrics.num_requests_waiting=3, " +
		"named_metrics.kv_cache_usage_perc=0.25, named_metrics.step_latency_ms=12.5, named_metrics.prefill_tokens_queued=300"
	idleReport = "TEXT named_metrics.num_requests_running=0, named_metrics.num_requests_waiting=0, named_metrics.kv_cache_usage_perc=0"
)

// newEndpoint returns an endpoint whose scrape shows one engine.
func newEndpoint(name string, labels map[string]string) fwkdl.Endpoint {
	return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID: k8stypes.NamespacedName{Namespace: "default", Name: name}, Address: "10.0.0.1", Labels: labels,
	}, &fwkdl.Metrics{KVCacheUsageSeries: 1})
}

func newSource(t testing.TB, parameters string) *orcaload.Source {
	t.Helper()
	plugin, err := orcaload.Factory("", json.NewDecoder(strings.NewReader(parameters)), nil)
	require.NoError(t, err)
	return plugin.(*orcaload.Source)
}

func add(t testing.TB, s *orcaload.Source, endpoints ...fwkdl.Endpoint) {
	t.Helper()
	for _, endpoint := range endpoints {
		require.NoError(t, s.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: endpoint}))
	}
}

func schedulable(endpoint fwkdl.Endpoint) fwksched.Endpoint {
	return fwksched.NewEndpoint(endpoint.GetMetadata(), endpoint.GetMetrics(), endpoint.GetAttributes())
}

// ask runs the request hook for a request to endpoint and returns the headers that
// the model server gets.
func ask(t testing.TB, s *orcaload.Source, endpoint fwkdl.Endpoint, client map[string]string) map[string]string {
	t.Helper()
	request := &fwksched.InferenceRequest{Headers: client}
	require.NoError(t, s.PreRequest(t.Context(), request, &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{schedulable(endpoint)}}},
	}))
	return request.Headers
}

func answer(t testing.TB, s *orcaload.Source, endpoint fwkdl.Endpoint, report string) {
	t.Helper()
	s.ResponseHeader(t.Context(), nil, &fwkrh.Response{Headers: map[string]string{reportHeader: report}}, endpoint.GetMetadata())
}

func latest(s *orcaload.Source, endpoint fwkdl.Endpoint) *attrloadsnapshot.LoadSnapshot {
	for key := range s.Produces() {
		snapshot, _ := attrloadsnapshot.Peek(schedulable(endpoint), key)
		return snapshot
	}
	return nil
}

func TestSourceReadsReport(t *testing.T) {
	const all = attrloadsnapshot.FieldRunningReqs | attrloadsnapshot.FieldWaitingReqs | attrloadsnapshot.FieldKVCacheUsage
	for _, tc := range []struct {
		name, report string
		want         attrloadsnapshot.LoadSnapshot
	}{
		{
			name: "vllm_rust", report: rustReport,
			want: attrloadsnapshot.LoadSnapshot{Present: all, RunningReqs: 4, WaitingReqs: 3, KVCacheUsage: 0.25},
		},
		{
			name: "vllm_python", report: "TEXT named_metrics.kv_cache_usage_perc=0.5, named_metrics.num_requests_waiting=2.0",
			want: attrloadsnapshot.LoadSnapshot{Present: all &^ attrloadsnapshot.FieldRunningReqs, WaitingReqs: 2, KVCacheUsage: 0.5},
		},
		{
			name: "idle", report: "text named_metrics.num_requests_running=0",
			want: attrloadsnapshot.LoadSnapshot{Present: attrloadsnapshot.FieldRunningReqs},
		},
		{
			name: "usage_above_one", report: "TEXT named_metrics.kv_cache_usage_perc=1.02",
			want: attrloadsnapshot.LoadSnapshot{Present: attrloadsnapshot.FieldKVCacheUsage, KVCacheUsage: 1},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, endpoint := newSource(t, `{"stalenessTTL": "2s"}`), newEndpoint("pod", nil)
			add(t, s, endpoint)
			answer(t, s, endpoint, tc.report)

			got := latest(s, endpoint)
			require.NotNil(t, got)
			tc.want.ObservedAt, tc.want.StalenessTTL = got.ObservedAt, 2*time.Second
			assert.Equal(t, tc.want, *got)
		})
	}
}

func TestSourceIgnoresReport(t *testing.T) {
	for name, report := range map[string]string{
		"json":            `JSON {"named_metrics":{"num_requests_running":4}}`,
		"no_known_metric": "TEXT cpu_utilization=0.3, named_metrics.step_latency_ms=12.5",
		"no_metrics":      "TEXT",
		"no_header":       "",
		"negative":        "TEXT named_metrics.num_requests_running=-1",
		"not_a_number":    "TEXT named_metrics.num_requests_running=NaN",
		"infinite":        "TEXT named_metrics.num_requests_waiting=Inf",
		"no_value":        "TEXT named_metrics.num_requests_running",
	} {
		t.Run(name, func(t *testing.T) {
			s, endpoint := newSource(t, `{}`), newEndpoint("pod", nil)
			add(t, s, endpoint)
			answer(t, s, endpoint, report)
			assert.Nil(t, latest(s, endpoint))
			answer(t, s, endpoint, rustReport)
			answer(t, s, endpoint, report)
			assert.NotNil(t, latest(s, endpoint), "the last report stays")
		})
	}
}

func TestSourcePublishesTheReportOfTheEndpointThatAnswered(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s, first, second := newSource(t, `{"stalenessTTL": "2s"}`), newEndpoint("first", nil), newEndpoint("second", nil)
		add(t, s, first, second)
		assert.Equal(t, "TEXT", ask(t, s, first, map[string]string{})[formatHeader])
		assert.Nil(t, latest(s, first), "no report before the first response")

		answer(t, s, first, rustReport)
		assert.EqualValues(t, 3, latest(s, first).WaitingReqs)
		assert.Nil(t, latest(s, second))
		time.Sleep(2 * time.Second)
		assert.True(t, latest(s, first).FreshAt(time.Now()))
		time.Sleep(time.Nanosecond)
		assert.False(t, latest(s, first).FreshAt(time.Now()))

		answer(t, s, first, idleReport)
		assert.Zero(t, latest(s, first).WaitingReqs)
		assert.True(t, latest(s, first).FreshAt(time.Now()))
	})
}

// When the picked endpoint refuses the connection, the proxy goes on to the next
// one, and the hook still gets the picked endpoint.
func TestSourceIgnoresTheReportOfAnotherEndpoint(t *testing.T) {
	s, endpoint := newSource(t, `{}`), fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID: k8stypes.NamespacedName{Namespace: "default", Name: "picked"}, Address: "10.0.0.1", Port: "8000",
	}, &fwkdl.Metrics{KVCacheUsageSeries: 1})
	add(t, s, endpoint)
	serve := func(address string) {
		s.ResponseHeader(t.Context(), nil, &fwkrh.Response{
			Headers:     map[string]string{reportHeader: rustReport},
			ReqMetadata: map[string]any{metadata.DestinationEndpointNamespace: map[string]any{metadata.DestinationEndpointServedKey: address}},
		}, endpoint.GetMetadata())
	}

	serve("10.0.0.2:8000")
	assert.Nil(t, latest(s, endpoint))
	serve("10.0.0.1:8000")
	assert.EqualValues(t, 3, latest(s, endpoint).WaitingReqs)
}

func TestSourceAsksOnlyWhereItReads(t *testing.T) {
	s := newSource(t, `{"podLabelSelector": "engine=vllm"}`)
	vllm, sglang := newEndpoint("vllm", map[string]string{"engine": "vllm"}), newEndpoint("sglang", map[string]string{"engine": "sglang"})
	add(t, s, vllm, sglang)

	assert.Empty(t, ask(t, s, sglang, map[string]string{}))
	answer(t, s, sglang, rustReport)
	assert.Nil(t, latest(s, sglang))
	assert.Equal(t, "JSON", ask(t, s, vllm, map[string]string{formatHeader: "JSON"})[formatHeader], "a client that asks for a report keeps its format")
}

// Two engines behind one port at 95% and 5%: the scrape takes the maximum, and
// vLLM's Rust frontend reports the mean.
func TestSourceReadsOnlyEndpointsWithOneEngine(t *testing.T) {
	const twoEngines = "TEXT named_metrics.num_requests_waiting=0, named_metrics.kv_cache_usage_perc=0.5"
	for _, tc := range []struct {
		name   string
		series int
		want   bool
	}{
		{name: "not_scraped_yet", series: 0},
		{name: "one_engine", series: 1, want: true},
		{name: "two_engines", series: 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, endpoint := newSource(t, `{}`), newEndpoint("pod", nil)
			add(t, s, endpoint)
			endpoint.UpdateMetrics(&fwkdl.Metrics{KVCacheUsagePercent: 0.95, KVCacheUsageSeries: tc.series})

			assert.Equal(t, tc.want, ask(t, s, endpoint, map[string]string{})[formatHeader] != "")
			answer(t, s, endpoint, twoEngines)
			assert.Equal(t, tc.want, latest(s, endpoint) != nil)
		})
	}
}

func TestSourceFollowsTheEndpoints(t *testing.T) {
	s := newSource(t, `{"podLabelSelector": "engine=vllm"}`)
	vllm := map[string]string{"engine": "vllm"}
	old, recreated := newEndpoint("pod", vllm), newEndpoint("pod", vllm)

	add(t, s, old)
	answer(t, s, old, rustReport)
	add(t, s, old)
	require.NotNil(t, latest(s, old), "an update keeps the report")

	add(t, s, recreated)
	assert.Nil(t, latest(s, old))
	assert.Nil(t, latest(s, recreated), "a new endpoint starts without a report")
	answer(t, s, recreated, rustReport)
	require.NoError(t, s.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: old}))
	assert.NotNil(t, latest(s, recreated), "a late delete leaves the new endpoint alone")

	require.NoError(t, s.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: recreated}))
	assert.Nil(t, latest(s, recreated))
	answer(t, s, recreated, rustReport)
	assert.Nil(t, latest(s, recreated), "a late response does not bring the endpoint back")

	add(t, s, old)
	answer(t, s, old, rustReport)
	require.NotNil(t, latest(s, old))
	old.GetMetadata().Labels = map[string]string{"engine": "other"}
	add(t, s, old)
	assert.Nil(t, latest(s, old), "an endpoint that stops matching loses its report")
}

func TestSourceConcurrentUse(t *testing.T) {
	s, endpoint := newSource(t, `{}`), newEndpoint("pod", nil)
	id := endpoint.GetMetadata().ID.String()
	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() {
			for range 50 {
				_ = s.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: endpoint})
				s.ResponseHeader(t.Context(), nil, &fwkrh.Response{Headers: map[string]string{reportHeader: rustReport}}, endpoint.GetMetadata())
				state := s.CrossReplicaState()
				_ = s.ImportCrossReplica(t.Context(), id, state.Aggregate([]any{state.Read(id)}))
				latest(s, endpoint)
				_ = s.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: endpoint})
			}
		})
	}
	wg.Wait()
	assert.Nil(t, latest(s, endpoint))
}

func TestFactoryRejectsInvalidParameters(t *testing.T) {
	for name, parameters := range map[string]string{
		"zero_ttl":     `{"stalenessTTL": "0s"}`,
		"bad_selector": `{"podLabelSelector": "a in"}`,
		"wrong_type":   `{"podLabelSelector": 1}`,
	} {
		t.Run(name, func(t *testing.T) {
			_, err := orcaload.Factory("load", json.NewDecoder(strings.NewReader(parameters)), nil)
			assert.ErrorContains(t, err, `plugin "load"`)
		})
	}
}

// replicas returns n sources that follow one endpoint each, all with the same ID.
func replicas(t *testing.T, n int, parameters string) ([]*orcaload.Source, []fwkdl.Endpoint) {
	t.Helper()
	sources, endpoints := make([]*orcaload.Source, n), make([]fwkdl.Endpoint, n)
	for i := range n {
		sources[i], endpoints[i] = newSource(t, parameters), newEndpoint("pod", nil)
		add(t, sources[i], endpoints[i])
	}
	return sources, endpoints
}

// encoded returns what a source publishes for the endpoint of replicas.
func encoded(t *testing.T, s *orcaload.Source) []byte {
	t.Helper()
	data, err := s.CrossReplicaState().Read("default/pod").(fwkdl.EncodedValue).Encoded()
	require.NoError(t, err)
	return data
}

// share sends what the sources in from publish to another one, as a syncer does.
func share(t *testing.T, to *orcaload.Source, from ...*orcaload.Source) {
	t.Helper()
	shareEdited(t, func(reflect.Value) {}, to, from...)
}

// shareEdited is share with a change to the decoded reports of each source.
func shareEdited(t *testing.T, edit func(reports reflect.Value), to *orcaload.Source, from ...*orcaload.Source) {
	t.Helper()
	state := to.CrossReplicaState()
	values := make([]any, 0, len(from))
	for _, s := range from {
		value := reflect.New(reflect.TypeOf(state.Aggregate(nil)))
		require.NoError(t, gob.NewDecoder(bytes.NewReader(encoded(t, s))).DecodeValue(value))
		edit(value.Elem().Elem().FieldByName("Reports"))
		values = append(values, value.Elem().Interface())
	}
	require.NoError(t, to.ImportCrossReplica(t.Context(), "default/pod", state.Aggregate(values)))
}

func TestReplicaReadsTheReportOfAPeer(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sources, endpoints := replicas(t, 3, `{"stalenessTTL": "2s"}`)
		answered := time.Now()
		answer(t, sources[0], endpoints[0], rustReport)
		time.Sleep(300 * time.Millisecond)
		share(t, sources[2], sources[0], sources[1])

		got := latest(sources[2], endpoints[2])
		require.NotNil(t, got)
		assert.True(t, got.ObservedAt.Equal(answered), "observed at %s, answered at %s", got.ObservedAt, answered)
		assert.Equal(t, 2*time.Second, got.StalenessTTL)
		assert.EqualValues(t, 4, got.RunningReqs)
		assert.EqualValues(t, 3, got.WaitingReqs)
		assert.InDelta(t, 0.25, got.KVCacheUsage, 0)
		assert.True(t, got.Has(attrloadsnapshot.FieldRunningReqs|attrloadsnapshot.FieldWaitingReqs|attrloadsnapshot.FieldKVCacheUsage))
	})
}

func TestReplicaKeepsTheNewestReport(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sources, endpoints := replicas(t, 3, `{}`)
		running := func() int64 { return latest(sources[2], endpoints[2]).RunningReqs }
		for i, report := range []string{"1", "2", "3"} {
			answer(t, sources[i], endpoints[i], "TEXT named_metrics.num_requests_running="+report)
			time.Sleep(100 * time.Millisecond)
		}
		share(t, sources[2], sources[0], sources[1])
		assert.EqualValues(t, 3, running(), "its own report is newer than both")

		answer(t, sources[0], endpoints[0], "TEXT named_metrics.num_requests_running=4")
		time.Sleep(100 * time.Millisecond)
		share(t, sources[2], sources[0], sources[1])
		assert.EqualValues(t, 4, running())
		observed := latest(sources[2], endpoints[2]).ObservedAt

		time.Sleep(500 * time.Millisecond)
		share(t, sources[2], sources[0])
		assert.True(t, latest(sources[2], endpoints[2]).ObservedAt.Equal(observed), "a report that arrives again is not renewed")
	})
}

// running is a report of a number of running requests.
func running(requests int) string {
	return fmt.Sprintf("TEXT named_metrics.num_requests_running=%d", requests)
}

// A syncer can deliver an encoded report late, for example after a reconnect. Its age
// is the one it had when it was encoded.
func TestLateReportDoesNotReplaceANewerOne(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sources, endpoints := replicas(t, 2, `{}`)
		peer, own := sources[0], sources[1]
		load := func() *attrloadsnapshot.LoadSnapshot { return latest(own, endpoints[1]) }

		answer(t, peer, endpoints[0], running(1))
		time.Sleep(10 * time.Millisecond)
		encoded(t, peer)
		time.Sleep(300 * time.Millisecond)
		answer(t, own, endpoints[1], running(2))
		time.Sleep(200 * time.Millisecond)
		share(t, own, peer)
		assert.EqualValues(t, 2, load().RunningReqs, "the first report from this peer is 510 ms old")

		for i := range 3 {
			time.Sleep(time.Second)
			answer(t, peer, endpoints[0], running(10+i))
			time.Sleep(10 * time.Millisecond)
			share(t, own, peer)
			require.EqualValues(t, 10+i, load().RunningReqs, "a report that comes in time is newer")
		}

		answer(t, peer, endpoints[0], running(20))
		encoded(t, peer)
		time.Sleep(100 * time.Millisecond)
		answer(t, own, endpoints[1], running(30))
		time.Sleep(300 * time.Millisecond)
		share(t, own, peer)
		assert.EqualValues(t, 30, load().RunningReqs, "the connection was away for 400 ms")

		time.Sleep(3 * time.Second)
		require.False(t, load().FreshAt(time.Now()))
		answered := time.Now()
		answer(t, peer, endpoints[0], running(40))
		encoded(t, peer)
		time.Sleep(400 * time.Millisecond)
		share(t, own, peer)
		assert.EqualValues(t, 40, load().RunningReqs)
		assert.WithinDuration(t, answered, load().ObservedAt, 2*time.Millisecond)
	})
}

// The time of a peer's report is late by the quickest delivery, which takes 5 ms here.
func TestReplicaPrefersItsOwnReportOfAboutTheSameTime(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sources, endpoints := replicas(t, 2, `{}`)
		peer, own := sources[0], sources[1]
		share5msLater := func() {
			encoded(t, peer)
			time.Sleep(5 * time.Millisecond)
			share(t, own, peer)
		}
		answer(t, peer, endpoints[0], running(1))
		share5msLater()

		time.Sleep(100 * time.Millisecond)
		answer(t, peer, endpoints[0], running(2))
		answer(t, own, endpoints[1], running(3))
		share5msLater()
		assert.EqualValues(t, 3, latest(own, endpoints[1]).RunningReqs)

		time.Sleep(6 * time.Millisecond)
		answer(t, peer, endpoints[0], running(4))
		share5msLater()
		assert.EqualValues(t, 4, latest(own, endpoints[1]).RunningReqs)
	})
}

// The peer's clock loses 50 ppm, which is 3 ms per minute.
func TestReportOfAPeerWithASlowClock(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sources, endpoints := replicas(t, 2, `{}`)
		for minute := range int64(120) {
			time.Sleep(time.Minute)
			answered := time.Now()
			answer(t, sources[0], endpoints[0], running(1))
			shareEdited(t, func(reports reflect.Value) {
				read := reports.Index(0).FieldByName("Read")
				read.SetInt(read.Int() - minute*int64(3*time.Millisecond))
			}, sources[1], sources[0])
			require.WithinDuration(t, answered, latest(sources[1], endpoints[1]).ObservedAt, 5*time.Millisecond)
		}
	})
}

// A peer can leave the exchange for a moment and come back with the same encoding.
func TestSameReportAfterAGapKeepsItsTime(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sources, endpoints := replicas(t, 2, `{"stalenessTTL": "600ms"}`)
		answered := time.Now()
		answer(t, sources[0], endpoints[0], rustReport)
		time.Sleep(10 * time.Millisecond)
		share(t, sources[1], sources[0])
		time.Sleep(290 * time.Millisecond)
		share(t, sources[1])
		assert.NotNil(t, latest(sources[1], endpoints[1]), "an empty exchange says nothing about the engine")
		time.Sleep(210 * time.Millisecond)
		share(t, sources[1], sources[0])
		assert.WithinDuration(t, answered, latest(sources[1], endpoints[1]).ObservedAt, time.Millisecond)
	})
}

func TestImportSkipsAnEndpointWithSeveralEngines(t *testing.T) {
	sources, endpoints := replicas(t, 2, `{}`)
	answer(t, sources[0], endpoints[0], rustReport)
	endpoints[1].UpdateMetrics(&fwkdl.Metrics{KVCacheUsageSeries: 2})
	share(t, sources[1], sources[0])
	assert.Nil(t, latest(sources[1], endpoints[1]))
}

// The runtime imports the same reports again after an error, and not after a success.
func TestImportFailsUntilTheEndpointIsScraped(t *testing.T) {
	peers, scraped := replicas(t, 1, `{}`)
	answer(t, peers[0], scraped[0], rustReport)
	state := peers[0].CrossReplicaState()
	reports := state.Aggregate([]any{state.Read("default/pod")})
	s, endpoint := newSource(t, `{}`), newEndpoint("pod", nil)
	endpoint.UpdateMetrics(&fwkdl.Metrics{})

	require.Error(t, s.ImportCrossReplica(t.Context(), "default/pod", reports), "not added yet")
	require.NoError(t, s.ImportCrossReplica(t.Context(), "default/pod", state.Aggregate(nil)), "nothing to import")
	add(t, s, endpoint)
	require.Error(t, s.ImportCrossReplica(t.Context(), "default/pod", reports), "not scraped yet")
	endpoint.UpdateMetrics(&fwkdl.Metrics{KVCacheUsageSeries: 1})
	require.NoError(t, s.ImportCrossReplica(t.Context(), "default/pod", reports))
	assert.NotNil(t, latest(s, endpoint))
}

func TestAnEndpointThatGetsASecondEngineIsNoLongerShared(t *testing.T) {
	sources, endpoints := replicas(t, 2, `{}`)
	answer(t, sources[0], endpoints[0], rustReport)
	endpoints[0].UpdateMetrics(&fwkdl.Metrics{KVCacheUsageSeries: 2})
	share(t, sources[1], sources[0])
	assert.Nil(t, latest(sources[1], endpoints[1]))
}

func TestPublishedReport(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sources, endpoints := replicas(t, 3, `{"stalenessTTL": "3s"}`)
		answered := time.Now()
		answer(t, sources[0], endpoints[0], rustReport)
		first := encoded(t, sources[0])
		time.Sleep(900 * time.Millisecond)
		assert.Equal(t, first, encoded(t, sources[0]), "an unchanged report is no change to the peers")

		time.Sleep(1600 * time.Millisecond)
		share(t, sources[1], sources[0])
		assert.WithinDuration(t, answered, latest(sources[1], endpoints[1]).ObservedAt, time.Second, "a replica that joins late reads the current age")

		time.Sleep(time.Second)
		share(t, sources[2], sources[0])
		assert.Nil(t, latest(sources[2], endpoints[2]), "a report leaves with its lease")
	})
}

func TestImportSkipsAnEndpointThatIsNotFollowed(t *testing.T) {
	sources, endpoints := replicas(t, 1, `{}`)
	answer(t, sources[0], endpoints[0], rustReport)
	other, endpoint := newSource(t, `{"podLabelSelector": "engine=vllm"}`), newEndpoint("pod", nil)
	add(t, other, endpoint)
	share(t, other, sources[0])
	assert.Nil(t, latest(other, endpoint))
	assert.Error(t, other.ImportCrossReplica(t.Context(), "default/pod", 1))
}

func TestSyncCrossReplicaState(t *testing.T) {
	assert.False(t, newSource(t, `{}`).CrossReplicaState().SyncDisabled)
	assert.True(t, newSource(t, `{"syncCrossReplicaState": false}`).CrossReplicaState().SyncDisabled)
}

// BenchmarkResponseHeader measures what one response adds: reading the report
// and publishing it.
func BenchmarkResponseHeader(b *testing.B) {
	s, endpoint := newSource(b, `{}`), newEndpoint("pod", nil)
	add(b, s, endpoint)
	response := &fwkrh.Response{Headers: map[string]string{reportHeader: rustReport}}
	b.ReportAllocs()
	for b.Loop() {
		s.ResponseHeader(b.Context(), nil, response, endpoint.GetMetadata())
	}
}

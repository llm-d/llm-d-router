/*
Copyright 2026 The Kubernetes Authors.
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
	"encoding/gob"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"
)

func TestBookedSequenceSlotsLifecycle(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	producer := newSlotTestProducer(t, true)
	id := datalayer.ID{Namespace: "test", Name: "slot-lifecycle"}
	endpoint := datalayer.NewEndpoint(&datalayer.EndpointMetadata{ID: id}, nil)
	require.NoError(t, producer.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: endpoint}))
	target := fwksched.NewEndpointFromSnapshot(endpoint.GetMetadata(), endpoint.GetMetrics(), endpoint.GetAttributes())
	result := &fwksched.SchedulingResult{
		PrimaryProfileName: "primary",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"primary": {TargetEndpoints: []fwksched.Endpoint{target}},
		},
	}
	req := parseSlotRequest(t, "sequence-slot-req", reqcommon.PathCompletions, `{"prompt":["one","two"],"n":3}`, result)

	read := func() (*int64, *datalayer.ScalarSample) {
		t.Helper()
		data, err := producer.DumpState()
		require.NoError(t, err)
		var state struct {
			Endpoints []struct {
				BookedSequenceSlots *int64
				EngineRunning       *datalayer.ScalarSample
			}
		}
		require.NoError(t, json.Unmarshal(data, &state))
		require.Len(t, state.Endpoints, 1)
		return state.Endpoints[0].BookedSequenceSlots, state.Endpoints[0].EngineRunning
	}

	require.NoError(t, producer.PreRequest(ctx, req, result))
	require.NoError(t, producer.PreRequest(ctx, req, result))
	booked, engine := read()
	require.NotNil(t, booked)
	require.EqualValues(t, 6, *booked)
	require.Nil(t, engine)

	scrapeTime := time.Unix(100, 0).UTC()
	samples := datalayer.NewScalarSampleUpdate(nil, "engine", scrapeTime, 0)
	samples.Observe(datalayer.ScalarFieldRunningRequestsSize, 2)
	endpoint.UpdateMetrics(&datalayer.Metrics{RunningRequestsSize: 2, UpdateTime: scrapeTime, ScalarSamples: samples.Result()})
	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
	booked, engine = read()
	require.EqualValues(t, 6, *booked)
	require.Equal(t, &datalayer.ScalarSample{Value: 2, ScrapeTime: scrapeTime}, engine)

	// A successful later scrape did not observe the running metric.
	endpoint.UpdateMetrics(&datalayer.Metrics{UpdateTime: scrapeTime.Add(time.Second), ScalarSamples: samples.Result()})
	producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
	producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
	booked, engine = read()
	require.Zero(t, *booked)
	require.Equal(t, &datalayer.ScalarSample{Value: 2, ScrapeTime: scrapeTime}, engine)
}

func newSlotTestProducer(t testing.TB, enabled bool) *InFlightLoadProducer {
	t.Helper()
	handle := fwkplugin.NewEppHandle(t.Context(), nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
	params := strings.NewReader(fmt.Sprintf(`{"trackSequenceSlots":%t}`, enabled))
	plugin, err := InFlightLoadProducerFactory("slot-observer", json.NewDecoder(params), handle)
	require.NoError(t, err)
	return plugin.(*InFlightLoadProducer)
}

func parseSlotRequest(t testing.TB, id, path, body string, result *fwksched.SchedulingResult) *fwksched.InferenceRequest {
	t.Helper()
	parsed, err := openai.NewOpenAIParser().ParseRequest(t.Context(), []byte(body), map[string]string{":path": path})
	require.NoError(t, err)
	return &fwksched.InferenceRequest{RequestID: id, Body: parsed.Body, SchedulingResult: result}
}

func registerSlotTestEndpoint(t testing.TB, producer *InFlightLoadProducer, id datalayer.ID, role string) (*datalayer.ModelServer, *fwksched.SchedulingResult) {
	t.Helper()
	model := datalayer.NewEndpoint(&datalayer.EndpointMetadata{ID: id, Labels: map[string]string{bylabel.RoleLabel: role}}, nil)
	require.NoError(t, producer.Extract(t.Context(), datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: model}))
	target := fwksched.NewEndpointFromSnapshot(model.GetMetadata(), model.GetMetrics(), model.GetAttributes())
	result := &fwksched.SchedulingResult{
		PrimaryProfileName: "primary",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"primary": {TargetEndpoints: []fwksched.Endpoint{target}},
		},
	}
	return model, result
}

func TestRequestedSequenceSlots(t *testing.T) {
	t.Parallel()
	id := datalayer.ID{Namespace: "test", Name: "slot-requests"}
	producer := newSlotTestProducer(t, true)
	_, colocated := registerSlotTestEndpoint(t, producer, id, "")
	id.Name = "slot-requests-prefill"
	_, prefill := registerSlotTestEndpoint(t, producer, id, bylabel.RolePrefill)
	cases := []struct {
		name   string
		path   string
		body   string
		result *fwksched.SchedulingResult
		want   int64
	}{
		{name: "single_prompt_default", path: reqcommon.PathCompletions, body: `{"prompt":"one"}`, result: colocated, want: 1},
		{name: "batched_text", path: reqcommon.PathCompletions, body: `{"prompt":["a","b","c"],"n":4}`, result: colocated, want: 12},
		{name: "best_of_exceeds_choices", path: reqcommon.PathCompletions, body: `{"prompt":"one","n":2,"best_of":4}`, result: colocated},
		{name: "best_of_default_choices", path: reqcommon.PathCompletions, body: `{"prompt":"one","best_of":4}`, result: colocated},
		{name: "null_best_of", path: reqcommon.PathCompletions, body: `{"prompt":"one","n":2,"best_of":null}`, result: colocated, want: 2},
		{name: "single_token_array", path: reqcommon.PathCompletions, body: `{"prompt":[1,2,3],"n":2}`, result: colocated, want: 2},
		{name: "batched_token_arrays", path: reqcommon.PathCompletions, body: `{"prompt":[[1,2,3],[4]],"n":3}`, result: colocated, want: 6},
		{name: "chat_choices", path: reqcommon.PathChatCompletions, body: `{"messages":[{"role":"user","content":"hello"}],"n":4}`, result: colocated, want: 4},
		{name: "fractional_choices", path: reqcommon.PathCompletions, body: `{"prompt":"one","n":1.4}`, result: colocated},
		{name: "oversized_fanout", path: reqcommon.PathCompletions, body: `{"prompt":["one","two"],"n":2147483647}`, result: colocated},
		{name: "prefill_only", path: reqcommon.PathCompletions, body: `{"prompt":"one"}`, result: prefill},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := parseSlotRequest(t, tc.name, tc.path, tc.body, tc.result)
			require.Equal(t, tc.want, requestedSequenceSlots(req.Body, tc.result))
		})
	}
}

func TestBookedSequenceSlotsEndpointReplacement(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	producer := newSlotTestProducer(t, true)
	id := datalayer.ID{Namespace: "test", Name: "slot-replacement"}
	oldEndpoint, oldResult := registerSlotTestEndpoint(t, producer, id, "")
	oldRequest := parseSlotRequest(t, "slot-old", reqcommon.PathCompletions, `{"prompt":"old","n":2}`, oldResult)
	require.NoError(t, producer.PreRequest(ctx, oldRequest, oldResult))

	require.NoError(t, producer.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventDelete, Endpoint: oldEndpoint}))
	_, newResult := registerSlotTestEndpoint(t, producer, id, "")
	newRequest := parseSlotRequest(t, "slot-new", reqcommon.PathCompletions, `{"prompt":"new","n":3}`, newResult)
	require.NoError(t, producer.PreRequest(ctx, newRequest, newResult))

	// An update or dispatch racing retirement can still hold the old endpoint.
	require.NoError(t, producer.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: oldEndpoint}))
	lateRequest := parseSlotRequest(t, "slot-late", reqcommon.PathCompletions, `{"prompt":"late","n":9}`, oldResult)
	require.NoError(t, producer.PreRequest(ctx, lateRequest, oldResult))
	producer.ResponseBody(ctx, oldRequest, &fwkrh.Response{EndOfStream: true}, nil)
	producer.ResponseBody(ctx, lateRequest, &fwkrh.Response{EndOfStream: true}, nil)
	read := producer.CrossReplicaState().Read
	require.EqualValues(t, 3, read(id.String()).(*attrconcurrency.InFlightLoad).BookedSequenceSlots)

	// PluginState eviction is also the teardown path used by the janitor.
	producer.PluginState.Delete(newRequest.RequestID)
	require.Zero(t, read(id.String()).(*attrconcurrency.InFlightLoad).BookedSequenceSlots)
}

func TestBookedSequenceSlotsConcurrentRetries(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	producer := newSlotTestProducer(t, true)
	id := datalayer.ID{Namespace: "test", Name: "slot-retries"}
	_, result := registerSlotTestEndpoint(t, producer, id, "")
	req := parseSlotRequest(t, "slot-retry", reqcommon.PathCompletions, `{"prompt":"retry","n":6}`, result)

	var workers sync.WaitGroup
	for range 8 {
		workers.Go(func() {
			if err := producer.PreRequest(ctx, req, result); err != nil {
				t.Error(err)
			}
		})
	}
	workers.Wait()
	read := producer.CrossReplicaState().Read
	require.EqualValues(t, 6, read(id.String()).(*attrconcurrency.InFlightLoad).BookedSequenceSlots)
	for range 8 {
		workers.Go(func() {
			producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
		})
	}
	workers.Wait()
	require.Zero(t, read(id.String()).(*attrconcurrency.InFlightLoad).BookedSequenceSlots)
}

func TestBookedSequenceSlotsReplicaExchange(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	id := datalayer.ID{Namespace: "test", Name: "slot-replicas"}
	a := newSlotTestProducer(t, true)
	b := newSlotTestProducer(t, true)
	_, resultA := registerSlotTestEndpoint(t, a, id, "")
	_, resultB := registerSlotTestEndpoint(t, b, id, "")
	requestA := parseSlotRequest(t, "slot-a", reqcommon.PathCompletions, `{"prompt":["a","b"],"n":2}`, resultA)
	requestB := parseSlotRequest(t, "slot-b", reqcommon.PathCompletions, `{"prompt":"c","n":3}`, resultB)
	require.NoError(t, a.PreRequest(ctx, requestA, resultA))
	require.NoError(t, b.PreRequest(ctx, requestB, resultB))

	specA := a.CrossReplicaState()
	specB := b.CrossReplicaState()
	readReplicaB := func() *attrconcurrency.InFlightLoad {
		t.Helper()
		var wire bytes.Buffer
		require.NoError(t, gob.NewEncoder(&wire).Encode(specA.Read(id.String())))
		var peer attrconcurrency.InFlightLoad
		require.NoError(t, gob.NewDecoder(&wire).Decode(&peer))
		return specB.Aggregate([]any{specB.Read(id.String()), &peer}).(*attrconcurrency.InFlightLoad)
	}

	observed := readReplicaB()
	require.EqualValues(t, 7, observed.BookedSequenceSlots)
	require.EqualValues(t, 2, observed.Requests)

	a.ResponseBody(ctx, requestA, &fwkrh.Response{EndOfStream: true}, nil)
	observed = readReplicaB()
	require.EqualValues(t, 3, observed.BookedSequenceSlots)

	disabled := newSlotTestProducer(t, false).CrossReplicaState()
	disabledView := disabled.Aggregate([]any{observed}).(*attrconcurrency.InFlightLoad)
	require.Zero(t, disabledView.BookedSequenceSlots)
	require.EqualValues(t, 1, disabledView.Requests)
}

func TestBookedSequenceSlotsWireCompatibility(t *testing.T) {
	t.Parallel()
	type oldLoad struct {
		Requests int64
		Tokens   int64
	}
	var wire bytes.Buffer
	require.NoError(t, gob.NewEncoder(&wire).Encode(&oldLoad{Requests: 1, Tokens: 7}))
	var current attrconcurrency.InFlightLoad
	require.NoError(t, gob.NewDecoder(&wire).Decode(&current))
	require.EqualValues(t, 1, current.Requests)
	require.EqualValues(t, 7, current.Tokens)
	require.Zero(t, current.BookedSequenceSlots)

	current.BookedSequenceSlots = 4
	require.NoError(t, gob.NewEncoder(&wire).Encode(&current))
	var older oldLoad
	require.NoError(t, gob.NewDecoder(&wire).Decode(&older))
	require.Equal(t, oldLoad{Requests: 1, Tokens: 7}, older)
}

func BenchmarkBookedSequenceSlots(b *testing.B) {
	for _, enabled := range []bool{false, true} {
		b.Run(fmt.Sprintf("enabled_%t", enabled), func(b *testing.B) {
			ctx := b.Context()
			producer := newSlotTestProducer(b, enabled)
			id := datalayer.ID{Namespace: "test", Name: "slot-bench"}
			_, result := registerSlotTestEndpoint(b, producer, id, "")
			req := parseSlotRequest(b, "slot-bench-req", reqcommon.PathCompletions, `{"prompt":["one","two"],"n":3}`, result)
			response := &fwkrh.Response{EndOfStream: true}
			b.ReportAllocs()
			for b.Loop() {
				if err := producer.PreRequest(ctx, req, result); err != nil {
					b.Fatal(err)
				}
				producer.ResponseBody(ctx, req, response, nil)
			}
		})
	}
}

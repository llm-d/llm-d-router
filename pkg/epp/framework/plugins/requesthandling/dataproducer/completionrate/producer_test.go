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

package completionrate

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
)

func newTestProducer(t testing.TB) *Producer {
	t.Helper()
	p, err := Factory(CompletionRateProducerType, nil, nil)
	require.NoError(t, err)
	return p.(*Producer)
}

func fullEndpointName(name string) string {
	return types.NamespacedName{Name: name, Namespace: "default"}.String()
}

func makeSchedulingResult(endpointName string) *fwksched.SchedulingResult {
	return &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {
				TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint(endpointName)},
			},
		},
	}
}

type stubSchedulingEndpoint struct {
	fwksched.Endpoint
	metadata *datalayer.EndpointMetadata
	attr     datalayer.AttributeMap
}

func newStubSchedulingEndpoint(name string) *stubSchedulingEndpoint {
	return &stubSchedulingEndpoint{
		metadata: &datalayer.EndpointMetadata{ID: types.NamespacedName{Name: name, Namespace: "default"}},
		attr:     datalayer.NewAttributes(),
	}
}

func (f *stubSchedulingEndpoint) GetMetadata() *datalayer.EndpointMetadata   { return f.metadata }
func (f *stubSchedulingEndpoint) UpdateMetadata(*datalayer.EndpointMetadata) {}
func (f *stubSchedulingEndpoint) GetMetrics() *datalayer.Metrics             { return nil }
func (f *stubSchedulingEndpoint) UpdateMetrics(*datalayer.Metrics)           {}
func (f *stubSchedulingEndpoint) GetAttributes() datalayer.AttributeMap      { return f.attr }
func (f *stubSchedulingEndpoint) String() string                             { return "" }
func (f *stubSchedulingEndpoint) Put(key fwkplugin.DataKey, val datalayer.Cloneable) {
	f.attr.Put(key, val)
}
func (f *stubSchedulingEndpoint) Get(key fwkplugin.DataKey) (datalayer.Cloneable, bool) {
	return f.attr.Get(key)
}
func (f *stubSchedulingEndpoint) Keys() []fwkplugin.DataKey { return f.attr.Keys() }

func TestProducer_CompletionRate(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	ctx := context.Background()
	endpoint := newStubSchedulingEndpoint("rate-endpoint")
	endpointID := fullEndpointName("rate-endpoint")
	require.NoError(t, producer.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: endpoint}))

	completionsPerSecond := func() float64 {
		val, ok := endpoint.Get(producer.dk)
		require.True(t, ok)
		return val.(*attrconcurrency.CompletionRate).CompletionsPerSecond
	}

	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{endpoint}},
		},
	}
	req := &fwksched.InferenceRequest{RequestID: "rate-req"}
	req.SchedulingResult = res

	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
	require.Zero(t, completionsPerSecond(), "a request that has not ended is not a completion")

	producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
	require.InDelta(t, 1.0/completionFallbackWindowSeconds, completionsPerSecond(), 1e-9)

	require.NoError(t, producer.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventDelete, Endpoint: endpoint}))
	require.Zero(t, producer.completionTracker.rate(endpointID, time.Now()), "deleting an endpoint clears its rate")

	late := &fwksched.InferenceRequest{RequestID: "rate-req-late"}
	late.SchedulingResult = res
	producer.ResponseBody(ctx, late, &fwkrh.Response{EndOfStream: true}, nil)
	require.Zero(t, producer.completionTracker.rate(endpointID, time.Now()), "a completion after delete does not recreate the window")
}

// TestProducer_CompletionRate_AbortedStream verifies that a request
// whose stream ends early (client disconnect or error) counts as a completion:
// the director runs the end-of-stream hooks for it with the termination cause.
func TestProducer_CompletionRate_AbortedStream(t *testing.T) {
	t.Parallel()

	for _, cause := range []fwkrh.TerminationCause{fwkrh.TerminationCauseClientDisconnect, fwkrh.TerminationCauseError} {
		t.Run(string(cause), func(t *testing.T) {
			t.Parallel()
			producer := newTestProducer(t)
			ctx := context.Background()
			endpoint := newStubSchedulingEndpoint("aborted-endpoint")
			endpointID := fullEndpointName("aborted-endpoint")
			require.NoError(t, producer.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: endpoint}))

			res := makeSchedulingResult("aborted-endpoint")
			req := &fwksched.InferenceRequest{RequestID: "aborted-req"}
			req.SchedulingResult = res

			producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true, EndOfStream: true, TerminationCause: cause}, nil)
			require.InDelta(t, 1.0/completionFallbackWindowSeconds, producer.completionTracker.rate(endpointID, time.Now()), 1e-9)
		})
	}
}

// TestProducer_CompletionRate_PD verifies that a prefill endpoint completes
// its part of a request at the first chunk and a decode endpoint at end of stream.
func TestProducer_CompletionRate_PD(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	ctx := context.Background()
	prefillID := fullEndpointName("prefill-endpoint")
	decodeID := fullEndpointName("decode-endpoint")

	producer.completionTracker.add(prefillID)
	producer.completionTracker.add(decodeID)

	req := &fwksched.InferenceRequest{RequestID: "rate-req-pd"}
	res := &fwksched.SchedulingResult{
		PrefillProfileName: "prefill",
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"prefill": {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("prefill-endpoint")}},
			"decode":  {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("decode-endpoint")}},
		},
	}
	req.SchedulingResult = res

	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
	require.InDelta(t, 1.0/completionFallbackWindowSeconds, producer.completionTracker.rate(prefillID, time.Now()), 1e-9)
	require.Zero(t, producer.completionTracker.rate(decodeID, time.Now()))

	producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
	require.InDelta(t, 1.0/completionFallbackWindowSeconds, producer.completionTracker.rate(prefillID, time.Now()), 1e-9)
	require.InDelta(t, 1.0/completionFallbackWindowSeconds, producer.completionTracker.rate(decodeID, time.Now()), 1e-9)
}

// TestProducer_CompletionRate_NotObserved verifies that a request on a
// route that skips response processing is not counted as a completion on any
// endpoint. The director closes such
// a stream at dispatch with one ResponseBody call that is both the start and the
// end of the stream.
func TestProducer_CompletionRate_NotObserved(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	ctx := context.Background()
	prefillID := fullEndpointName("prefill-endpoint")
	decodeID := fullEndpointName("decode-endpoint")

	producer.completionTracker.add(prefillID)
	producer.completionTracker.add(decodeID)

	req := &fwksched.InferenceRequest{RequestID: "rate-req-not-observed"}
	res := &fwksched.SchedulingResult{
		PrefillProfileName: "prefill",
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"prefill": {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("prefill-endpoint")}},
			"decode":  {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("decode-endpoint")}},
		},
	}
	req.SchedulingResult = res

	producer.ResponseBody(ctx, req, &fwkrh.Response{
		StartOfStream:    true,
		EndOfStream:      true,
		TerminationCause: fwkrh.TerminationCauseNotObserved,
	}, nil)

	require.Zero(t, producer.completionTracker.rate(prefillID, time.Now()), "an unobserved request is not a prefill completion")
	require.Zero(t, producer.completionTracker.rate(decodeID, time.Now()), "an unobserved request is not a completion")
}

// TestProducer_CompletionRate_PDAbortedBeforeFirstChunk verifies that a
// P/D request that ends before its first chunk counts a completion on both
// endpoints. The director marks its only ResponseBody call as both the start and
// the end of the stream.
func TestProducer_CompletionRate_PDAbortedBeforeFirstChunk(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	ctx := context.Background()
	prefillID := fullEndpointName("prefill-endpoint")
	decodeID := fullEndpointName("decode-endpoint")

	producer.completionTracker.add(prefillID)
	producer.completionTracker.add(decodeID)

	req := &fwksched.InferenceRequest{RequestID: "rate-req-pd-aborted"}
	res := &fwksched.SchedulingResult{
		PrefillProfileName: "prefill",
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"prefill": {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("prefill-endpoint")}},
			"decode":  {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("decode-endpoint")}},
		},
	}
	req.SchedulingResult = res

	producer.ResponseBody(ctx, req, &fwkrh.Response{
		StartOfStream: true, EndOfStream: true, TerminationCause: fwkrh.TerminationCauseClientDisconnect,
	}, nil)
	require.InDelta(t, 1.0/completionFallbackWindowSeconds, producer.completionTracker.rate(prefillID, time.Now()), 1e-9)
	require.InDelta(t, 1.0/completionFallbackWindowSeconds, producer.completionTracker.rate(decodeID, time.Now()), 1e-9)
}

// TestProducer_CompletionRate_ProfilesSameEndpoint verifies that a request
// whose profiles target the same endpoint counts as one completion there.
func TestProducer_CompletionRate_ProfilesSameEndpoint(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	ctx := context.Background()
	endpointID := fullEndpointName("shared-endpoint")
	producer.completionTracker.add(endpointID)

	req := &fwksched.InferenceRequest{RequestID: "rate-req-shared"}
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "a",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"a": {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("shared-endpoint")}},
			"b": {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("shared-endpoint")}},
		},
	}
	req.SchedulingResult = res

	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true, EndOfStream: true}, nil)
	require.InDelta(t, 1.0/completionFallbackWindowSeconds, producer.completionTracker.rate(endpointID, time.Now()), 1e-9)
}

// TestProducer_CompletionRate_PDSameEndpoint verifies that a request
// whose prefill and decode profiles target the same endpoint counts once there,
// at end of stream.
func TestProducer_CompletionRate_PDSameEndpoint(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	ctx := context.Background()
	endpointID := fullEndpointName("shared-endpoint")
	producer.completionTracker.add(endpointID)

	req := &fwksched.InferenceRequest{RequestID: "rate-req-pd-shared"}
	res := &fwksched.SchedulingResult{
		PrefillProfileName: "prefill",
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"prefill": {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("shared-endpoint")}},
			"decode":  {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("shared-endpoint")}},
		},
	}
	req.SchedulingResult = res

	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
	require.Zero(t, producer.completionTracker.rate(endpointID, time.Now()))

	producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
	require.InDelta(t, 1.0/completionFallbackWindowSeconds, producer.completionTracker.rate(endpointID, time.Now()), 1e-9)
}

// The cross-replica spec publishes the local rate under the producer's own key
// and sums the replicas' rates.
func TestProducer_CrossReplicaState(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	endpointID := fullEndpointName("synced-endpoint")
	producer.completionTracker.add(endpointID)
	producer.completionTracker.record(endpointID, time.Now())

	spec := producer.CrossReplicaState()
	require.Equal(t, producer.dk, spec.AttributeKey)
	require.False(t, spec.SyncDisabled)
	local := spec.Read(endpointID).(*attrconcurrency.CompletionRate)
	require.InDelta(t, 1.0/completionFallbackWindowSeconds, local.CompletionsPerSecond, 1e-9)

	total := spec.Aggregate([]any{
		&attrconcurrency.CompletionRate{CompletionsPerSecond: 1},
		&attrconcurrency.CompletionRate{CompletionsPerSecond: 2.5},
	}).(*attrconcurrency.CompletionRate)
	require.InDelta(t, 3.5, total.CompletionsPerSecond, 1e-9)

	p, err := Factory(CompletionRateProducerType, json.NewDecoder(strings.NewReader(`{"syncCrossReplicaState": false}`)), nil)
	require.NoError(t, err)
	require.True(t, p.(*Producer).CrossReplicaState().SyncDisabled)
}

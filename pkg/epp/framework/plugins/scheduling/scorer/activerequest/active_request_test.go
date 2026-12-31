/*
Copyright 2025 The llm-d Authors.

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

package activerequest

import (
	"testing"

	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

// Test helper functions

func float64Ptr(v float64) *float64 { return &v }

type stubEndpoint struct {
	metadata *datalayer.EndpointMetadata
	metrics  *datalayer.Metrics
	attr     datalayer.AttributeMap
}

func newStubEndpoint(name string, queueSize int) *stubEndpoint {
	return &stubEndpoint{
		metadata: &datalayer.EndpointMetadata{ID: k8stypes.NamespacedName{Name: name, Namespace: "default"}},
		metrics: &datalayer.Metrics{
			WaitingQueueSize: queueSize,
		},
		attr: datalayer.NewAttributes(),
	}
}

func (f *stubEndpoint) GetMetadata() *datalayer.EndpointMetadata           { return f.metadata }
func (f *stubEndpoint) UpdateMetadata(*datalayer.EndpointMetadata)         {}
func (f *stubEndpoint) GetMetrics() *datalayer.Metrics                     { return f.metrics }
func (f *stubEndpoint) UpdateMetrics(*datalayer.Metrics)                   {}
func (f *stubEndpoint) GetAttributes() datalayer.AttributeMap              { return f.attr }
func (f *stubEndpoint) String() string                                     { return f.metadata.ID.String() }
func (f *stubEndpoint) Put(key fwkplugin.DataKey, val datalayer.Cloneable) { f.attr.Put(key, val) }
func (f *stubEndpoint) Get(key fwkplugin.DataKey) (datalayer.Cloneable, bool) {
	return f.attr.Get(key)
}
func (f *stubEndpoint) Keys() []fwkplugin.DataKey     { return f.attr.Keys() }
func (f *stubEndpoint) Clone() datalayer.AttributeMap { return f.attr.Clone() }

func newTestEndpoint(name string, queueSize int) scheduling.Endpoint {
	return newStubEndpoint(name, queueSize)
}

func newTestEndpointWithLoad(name string, requests int64) scheduling.Endpoint {
	ep := newStubEndpoint(name, 0)
	ep.Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{Requests: requests})
	return ep
}

func TestActiveRequestScorer_Score(t *testing.T) {
	tests := []struct {
		name      string
		endpoints func() []scheduling.Endpoint
		want      []float64
	}{
		{
			name: "no load attribute set",
			endpoints: func() []scheduling.Endpoint {
				return []scheduling.Endpoint{
					newTestEndpoint("pod-a", 2),
					newTestEndpoint("pod-b", 0),
					newTestEndpoint("pod-c", 15),
				}
			},
			want: []float64{1.0, 1.0, 1.0},
		},
		{
			name: "all endpoints have different request counts",
			endpoints: func() []scheduling.Endpoint {
				return []scheduling.Endpoint{
					newTestEndpointWithLoad("pod-a", 3),
					newTestEndpointWithLoad("pod-b", 0),
					newTestEndpointWithLoad("pod-c", 6),
				}
			},
			want: []float64{0.5, 1.0, 0.0},
		},
		{
			name: "some endpoints have load data",
			endpoints: func() []scheduling.Endpoint {
				return []scheduling.Endpoint{
					newTestEndpointWithLoad("pod-a", 4),
					newTestEndpoint("pod-b", 0),
					newTestEndpointWithLoad("pod-c", 1),
				}
			},
			want: []float64{0.0, 1.0, 0.75},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			ctx := testutils.NewTestContext(t)
			scorer := NewActiveRequest(ctx, nil)
			endpoints := test.endpoints()

			got := scorer.Score(ctx, nil, endpoints)

			for i, endpoint := range endpoints {
				score, ok := got[endpoint]
				assert.True(t, ok, "expected score for endpoint %v", endpoint)
				assert.Equal(t, test.want[i], score)
			}
		})
	}
}

type countingEndpoint struct {
	scheduling.Endpoint
	metadataReads int
}

func (e *countingEndpoint) GetMetadata() *datalayer.EndpointMetadata {
	e.metadataReads++
	return e.Endpoint.GetMetadata()
}

func TestActiveRequestScorer_TraceLogging(t *testing.T) {
	ep := &countingEndpoint{Endpoint: newTestEndpointWithLoad("pod-a", 3)}
	endpoints := []scheduling.Endpoint{ep}
	var lines []string
	record := func(line string) { lines = append(lines, line) }
	debugLogger := funcr.NewJSON(record, funcr.Options{Verbosity: logutil.DEBUG})
	ctx := log.IntoContext(t.Context(), debugLogger)
	scorer := NewActiveRequest(ctx, nil)
	scorer.Score(ctx, nil, endpoints)
	assert.Zero(t, ep.metadataReads)
	require.Empty(t, lines)

	traceLogger := funcr.NewJSON(record, funcr.Options{Verbosity: logutil.TRACE})
	scorer.Score(log.IntoContext(t.Context(), traceLogger), nil, endpoints)
	require.Len(t, lines, 2)
	assert.Contains(t, lines[0], `"endpointCounts":{"default/pod-a":3}`)
	assert.Contains(t, lines[1], `"scores":{"default/pod-a":0}`)
}

func TestActiveRequestScorer_UsesInFlightLoadProducerLifecycle(t *testing.T) {
	ctx := testutils.NewTestContext(t)

	producerPlugin, err := inflightload.InFlightLoadProducerFactory(inflightload.InFlightLoadProducerType, nil, testutils.NewTestHandle(ctx))
	require.NoError(t, err)
	producer := producerPlugin.(*inflightload.InFlightLoadProducer)
	scorer := NewActiveRequest(ctx, nil)

	podA := newTestEndpoint("pod-a", 0)
	podB := newTestEndpoint("pod-b", 0)
	endpoints := []scheduling.Endpoint{podA, podB}

	// Simulate Extract to inject the dynamic attribute
	err = producer.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: podA.(datalayer.Endpoint)})
	require.NoError(t, err)
	err = producer.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: podB.(datalayer.Endpoint)})
	require.NoError(t, err)

	req := &scheduling.InferenceRequest{RequestID: "req-1", RequestSizeBytes: 4}
	result := &scheduling.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*scheduling.ProfileRunResult{
			"default": {TargetEndpoints: []scheduling.Endpoint{podA}},
		},
	}

	_ = producer.PreRequest(ctx, req, result)
	require.NoError(t, producer.Produce(ctx, req, endpoints))

	require.Equal(t, int64(1), inFlightRequests(t, podA))
	require.Equal(t, int64(0), inFlightRequests(t, podB))
	scores := scorer.Score(ctx, req, endpoints)
	assert.Equal(t, 0.0, scores[podA])
	assert.Equal(t, 1.0, scores[podB])

	req.SchedulingResult = result
	producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
	require.NoError(t, producer.Produce(ctx, req, endpoints))

	require.Equal(t, int64(0), inFlightRequests(t, podA))
	require.Equal(t, int64(0), inFlightRequests(t, podB))
	scores = scorer.Score(ctx, req, endpoints)
	assert.Equal(t, 1.0, scores[podA])
	assert.Equal(t, 1.0, scores[podB])
}

func TestNewActiveRequestScorer_DeprecatedRequestTimeoutIgnored(t *testing.T) {
	ctx := testutils.NewTestContext(t)

	params := &Parameters{RequestTimeout: "invalid"}
	scorer := NewActiveRequest(ctx, params)

	assert.NotNil(t, scorer, "Expected scorer to be created even with deprecated timeout")
}

func TestActiveRequestScorer_Consumes(t *testing.T) {
	ctx := testutils.NewTestContext(t)

	scorer := NewActiveRequest(ctx, nil)
	consumes := scorer.Consumes()

	require.Len(t, consumes.Required, 1)
	assert.Equal(t, attrconcurrency.InFlightLoad{}, consumes.Required[attrconcurrency.InFlightLoadDataKey])
}

func TestActiveRequestScorer_TypedName(t *testing.T) {
	ctx := testutils.NewTestContext(t)

	scorer := NewActiveRequest(ctx, nil)

	assert.Equal(t, ActiveRequestType, scorer.TypedName().Type)
}

func TestActiveRequestScorer_WithName(t *testing.T) {
	ctx := testutils.NewTestContext(t)

	scorer := NewActiveRequest(ctx, nil)
	testName := "test-scorer"

	scorer = scorer.WithName(testName)

	assert.Equal(t, testName, scorer.TypedName().Name)
}

func TestActiveRequest_IdleThresholdAndMaxBusyScore(t *testing.T) {
	ctx := testutils.NewTestContext(t)

	t.Run("binary mode: idleThreshold=0, maxBusyScore=0", func(t *testing.T) {
		params := &Parameters{
			IdleThreshold: 0,
			MaxBusyScore:  float64Ptr(0.0),
		}
		scorer := NewActiveRequest(ctx, params)

		podA := newTestEndpoint("pod-a", 0)
		podB := newTestEndpoint("pod-b", 0)

		// Both idle, so both score 1.0.
		scores := scorer.Score(ctx, nil, []scheduling.Endpoint{podA, podB})
		assert.Equal(t, 1.0, scores[podA])
		assert.Equal(t, 1.0, scores[podB])

		podA.Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{Requests: 1})

		scores = scorer.Score(ctx, nil, []scheduling.Endpoint{podA, podB})
		assert.Equal(t, 0.0, scores[podA], "Busy pod scores 0.0 in binary mode")
		assert.Equal(t, 1.0, scores[podB], "Idle pod scores 1.0")
	})

	t.Run("hybrid mode: idleThreshold=1, maxBusyScore=0.5", func(t *testing.T) {
		params := &Parameters{
			IdleThreshold: 1,
			MaxBusyScore:  float64Ptr(0.5),
		}
		scorer := NewActiveRequest(ctx, params)

		podA := newTestEndpointWithLoad("pod-a", 1)
		podB := newTestEndpointWithLoad("pod-b", 2)
		podC := newTestEndpoint("pod-c", 0)

		scores := scorer.Score(ctx, nil, []scheduling.Endpoint{podA, podB, podC})
		assert.Equal(t, 1.0, scores[podA], "Pod with 1 request is idle (threshold=1)")
		assert.Equal(t, 0.0, scores[podB], "Pod with 2 requests (busiest) scores 0.0")
		assert.Equal(t, 1.0, scores[podC], "Pod with 0 requests is idle")
	})
}

// TestActiveRequest_DefaultParamsProduceContinuousScores guards against the
// regression where an unset MaxBusyScore (Go zero-value 0.0) silently put the
// scorer into binary mode, returning 0.0 for every non-idle pod.
func TestActiveRequest_DefaultParamsProduceContinuousScores(t *testing.T) {
	ctx := testutils.NewTestContext(t)
	scorer := NewActiveRequest(ctx, &Parameters{})

	podLight := newTestEndpointWithLoad("pod-light", 3)
	podHeavy := newTestEndpointWithLoad("pod-heavy", 11)

	scores := scorer.Score(ctx, nil, []scheduling.Endpoint{podLight, podHeavy})

	assert.InDelta(t, 0.7272, scores[podLight], 0.001,
		"light pod must get a non-zero score when no parameters are configured")
	assert.Equal(t, 0.0, scores[podHeavy])
}

func inFlightRequests(t *testing.T, endpoint scheduling.Endpoint) int64 {
	t.Helper()

	val, ok := endpoint.Get(attrconcurrency.InFlightLoadDataKey)
	require.True(t, ok)
	load, ok := val.(*attrconcurrency.InFlightLoad)
	require.True(t, ok)
	return load.Requests
}

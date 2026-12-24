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
	"fmt"
	"strconv"
	"testing"

	uberzap "go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"
	crzap "sigs.k8s.io/controller-runtime/pkg/log/zap"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
)

const (
	benchChunksPerOp = 10
	// maxAllocsPerResponse caps allocations per response; a failure is a
	// regression to investigate, not a number to raise.
	maxAllocsPerResponse = 65
	// maxAllocsToSchedulerEndpoints100 caps allocations per toSchedulerEndpoints
	// call for 100 endpoints regardless of attribute count (201 = 1 slice +
	// 100 endpoints + 100 copy-on-write attribute overlays); a failure is a
	// regression to investigate, not a number to raise.
	maxAllocsToSchedulerEndpoints100 = 205
	// maxAllocsPrepareRequestNoScores caps allocations per prepareRequest call
	// when EmitEndpointScores is false, regardless of scored candidate count.
	// Investigate a failure as a regression instead of raising the ceiling.
	maxAllocsPrepareRequestNoScores = 8
)

// newStreamingDirectorFixture builds a Director with one streaming plugin and
// a production-verbosity logger (DEBUG/TRACE disabled) so the benchmark
// measures the allocation cost production actually pays.
func newStreamingDirectorFixture(name string) (*Director, *testResponseStreaming, context.Context) {
	plugin := newTestResponseStreaming(name)
	director := NewDirectorWithConfig(nil, &mockScheduler{}, nil, nil,
		NewConfig().WithResponseStreamingPlugins(plugin), "")
	// Info level leaves V(DEBUG) and V(TRACE) disabled, as in production. A
	// discarding logger would hide the cost of deriving one, which is exactly
	// what this benchmark exists to track.
	logger := crzap.New(crzap.Level(uberzap.NewAtomicLevelAt(zapcore.InfoLevel)))
	ctx := log.IntoContext(context.Background(), logger)
	return director, plugin, ctx
}

func newStreamingRequestContext(requestID string) *RequestContext {
	return &RequestContext{
		Request: &Request{
			Headers: map[string]string{reqcommon.RequestIDHeaderKey: requestID},
		},
		Response: &Response{
			Headers: map[string]string{},
		},
		TargetPod: &fwkdl.EndpointMetadata{
			ID: types.NamespacedName{Namespace: "ns", Name: "pod"},
		},
		Usage: fwkrequest.Usage{},
	}
}

// streamOneResponse runs one full response and resets state for reuse.
func streamOneResponse(ctx context.Context, director *Director, reqCtx *RequestContext, plugin *testResponseStreaming) {
	for chunk := 0; chunk < benchChunksPerOp; chunk++ {
		director.HandleResponseBody(ctx, reqCtx, false)
	}
	director.HandleResponseBody(ctx, reqCtx, true)

	reqCtx.ResponseBodyStarted = false
	plugin.mu.Lock()
	plugin.respsOnStreaming = plugin.respsOnStreaming[:0]
	plugin.targetPodsOnStreaming = plugin.targetPodsOnStreaming[:0]
	plugin.mu.Unlock()
}

func TestHandleResponseBodyAllocs(t *testing.T) {
	director, plugin, ctx := newStreamingDirectorFixture("alloc-plugin")
	reqCtx := newStreamingRequestContext("alloc-request")

	avg := testing.AllocsPerRun(100, func() {
		streamOneResponse(ctx, director, reqCtx, plugin)
	})
	if avg > maxAllocsPerResponse {
		t.Errorf("HandleResponseBody allocations regressed: got %.0f, ceiling %d", avg, maxAllocsPerResponse)
	}
}

// BenchmarkHandleResponseBody measures the per-response cost of
// Director.HandleResponseBody with one streaming plugin registered.
// Each operation simulates 10 intermediate chunks followed by one
// end-of-stream chunk.
//
// Run:
//
//	go test -run='^$' -bench=BenchmarkHandleResponseBody -benchmem -count=10 \
//	    ./pkg/epp/requestcontrol/ | tee bench.out
//	benchstat bench.out
func BenchmarkHandleResponseBody(b *testing.B) {
	director, plugin, ctx := newStreamingDirectorFixture("bench-plugin")
	reqCtx := newStreamingRequestContext("bench-request")

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		streamOneResponse(ctx, director, reqCtx, plugin)
	}
}

func TestToSchedulerEndpointsAllocs(t *testing.T) {
	director := &Director{}
	for _, attrs := range []int{0, 8, 16} {
		endpoints := makeBenchmarkDatastoreEndpoints(100, attrs)
		t.Run(fmt.Sprintf("endpoints=100/attrs=%d", attrs), func(t *testing.T) {
			avg := testing.AllocsPerRun(100, func() {
				_ = director.toSchedulerEndpoints(endpoints)
			})
			if avg > maxAllocsToSchedulerEndpoints100 {
				t.Errorf("toSchedulerEndpoints allocations regressed: got %.0f, ceiling %d",
					avg, maxAllocsToSchedulerEndpoints100)
			}
		})
	}
}

// BenchmarkToSchedulerEndpoints measures the per-request construction of the
// scheduler endpoint snapshot. Director.HandleRequest builds this slice once
// per request before scheduling, so its cost is paid on every inference
// request.
//
// Run:
//
//	go test -run='^$' -bench=BenchmarkToSchedulerEndpoints -benchmem -count=10 \
//	    ./pkg/epp/requestcontrol/ | tee bench.out
//	benchstat bench.out
func BenchmarkToSchedulerEndpoints(b *testing.B) {
	for _, n := range []int{5, 25, 100} {
		for _, attrs := range []int{0, 8, 16} {
			endpoints := makeBenchmarkDatastoreEndpoints(n, attrs)
			director := &Director{}
			b.Run(fmt.Sprintf("endpoints=%d/attrs=%d", n, attrs), func(b *testing.B) {
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					_ = director.toSchedulerEndpoints(endpoints)
				}
			})
		}
	}
}

// makeBenchmarkDatastoreEndpoints builds datastore endpoints with the metadata
// and metrics shapes the request path copies: labels, two model maps, a
// populated metrics snapshot, and attrs scalar metric attributes.
func makeBenchmarkDatastoreEndpoints(n, attrs int) []fwkdl.Endpoint {
	endpoints := make([]fwkdl.Endpoint, n)
	for i := 0; i < n; i++ {
		endpoints[i] = fwkdl.NewEndpoint(
			&fwkdl.EndpointMetadata{
				ID:      types.NamespacedName{Namespace: "ns", Name: fmt.Sprintf("pod%d", i)},
				Address: "10.0.0.1",
				Port:    "8000",
				Labels:  map[string]string{"app": "vllm", "role": "decode"},
			},
			&fwkdl.Metrics{
				ActiveModels:        map[string]int{"baseline": 1},
				WaitingModels:       map[string]int{},
				WaitingQueueSize:    i % 8,
				KVCacheUsagePercent: float64(i%10) / 10,
				RunningRequestsSize: i % 4,
			},
		)
		for j := 0; j < attrs; j++ {
			endpoints[i].GetAttributes().Put(
				attrmetrics.ScalarMetricDataKey(fmt.Sprintf("metric_%d", j)),
				attrmetrics.ScalarMetricValue(float64(j)))
		}
	}
	return endpoints
}

func makeBenchmarkSchedulingResult(scoredCandidates int) *fwksched.SchedulingResult {
	scored := make([]fwksched.ScoredEndpoint, scoredCandidates)
	for i := range scored {
		ep := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:      types.NamespacedName{Namespace: "ns", Name: fmt.Sprintf("pod%d", i)},
			Address: fmt.Sprintf("10.0.%d.%d", i/250, i%250+1),
			Port:    "8000",
		}, nil, nil)
		scored[i] = fwksched.ScoredEndpoint{
			Endpoint: ep,
			Score:    float64(scoredCandidates-i) / float64(scoredCandidates),
		}
	}
	return &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {
				TargetEndpoints:  []fwksched.Endpoint{scored[0].Endpoint},
				ScoredCandidates: scored,
			},
		},
	}
}

func TestResponseResultWithoutScores(t *testing.T) {
	result := makeBenchmarkSchedulingResult(1)
	result.ProfileResults[result.PrimaryProfileName].ScoredCandidates = nil
	result.ProfileResults["skipped"] = nil

	if got := responseResult(result); got != result {
		t.Fatal("a result without candidate scores can be reused")
	}

	profile := result.ProfileResults[result.PrimaryProfileName]
	scores := make([]fwksched.ScoredEndpoint, 1)
	profile.ScoredCandidates = scores[:0:0]
	got := responseResult(result)
	if got.ProfileResults[result.PrimaryProfileName].ScoredCandidates != nil || profile.ScoredCandidates == nil {
		t.Fatal("a clipped slice must be detached without modifying the source")
	}
}

// Keep the result live as it would be on the request during a response.
var benchmarkResponseResult *fwksched.SchedulingResult

func BenchmarkResponseResult(b *testing.B) {
	for n := 0; n <= 3; n++ {
		result := makeBenchmarkSchedulingResult(128)
		if n == 0 {
			result.ProfileResults[result.PrimaryProfileName].ScoredCandidates = nil
		}
		for i := 1; i < n; i++ {
			result.ProfileResults[strconv.Itoa(i)] = makeBenchmarkSchedulingResult(128).ProfileResults["default"]
		}
		b.Run(fmt.Sprintf("scored_profiles=%d", n), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				benchmarkResponseResult = responseResult(result)
			}
			benchmarkResponseResult = nil
		})
	}
}

func TestPrepareRequestAllocs(t *testing.T) {
	director := &Director{}
	logger := crzap.New(crzap.Level(uberzap.NewAtomicLevelAt(zapcore.InfoLevel)))
	ctx := log.IntoContext(t.Context(), logger)
	result := makeBenchmarkSchedulingResult(100)
	reqCtx := &RequestContext{
		Request:           &Request{Headers: map[string]string{}},
		SchedulingRequest: &fwksched.InferenceRequest{Headers: map[string]string{}},
	}

	avg := testing.AllocsPerRun(100, func() {
		reqCtx.TargetEndpointScores = nil
		if _, err := director.prepareRequest(ctx, reqCtx, result); err != nil {
			t.Fatalf("prepareRequest failed: %v", err)
		}
	})
	if reqCtx.TargetEndpointScores != nil {
		t.Errorf("expected nil TargetEndpointScores when EmitEndpointScores is false, got %d entries", len(reqCtx.TargetEndpointScores))
	}
	if avg > maxAllocsPrepareRequestNoScores {
		t.Errorf("prepareRequest allocations regressed: got %.0f, ceiling %d", avg, maxAllocsPrepareRequestNoScores)
	}
}

// BenchmarkPrepareRequest measures Director.prepareRequest cost across scored
// candidate counts with EmitEndpointScores disabled and enabled.
//
// Run:
//
//	go test -run='^$' -bench=BenchmarkPrepareRequest -benchmem -count=10 \
//	    ./pkg/epp/requestcontrol/ | tee bench.out
//	benchstat bench.out
func BenchmarkPrepareRequest(b *testing.B) {
	director := &Director{}
	logger := crzap.New(crzap.Level(uberzap.NewAtomicLevelAt(zapcore.InfoLevel)))
	ctx := log.IntoContext(b.Context(), logger)

	for _, emitScores := range []bool{false, true} {
		for _, n := range []int{5, 25, 100} {
			result := makeBenchmarkSchedulingResult(n)
			reqCtx := &RequestContext{
				EmitEndpointScores: emitScores,
				Request:            &Request{Headers: map[string]string{}},
				SchedulingRequest:  &fwksched.InferenceRequest{Headers: map[string]string{}},
			}
			b.Run(fmt.Sprintf("emit_scores=%t/candidates=%d", emitScores, n), func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					reqCtx.TargetEndpointScores = nil
					if _, err := director.prepareRequest(ctx, reqCtx, result); err != nil {
						b.Fatalf("prepareRequest failed: %v", err)
					}
				}
			})
		}
	}
}

type benchDataProducer struct {
	name string
}

func (p *benchDataProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "bench-producer", Name: p.name}
}

func (p *benchDataProducer) Produces() map[fwkplugin.DataKey]any { return nil }

func (p *benchDataProducer) Produce(context.Context, *fwksched.InferenceRequest, []fwksched.Endpoint) error {
	return nil
}

// BenchmarkRunDataProducers measures Director.runDataProducers across
// sequential DataProducer chains and candidate endpoint counts.
//
// Run:
//
//	go test -run='^$' -bench=BenchmarkRunDataProducers -benchmem -count=5 \
//	    ./pkg/epp/requestcontrol/ | tee bench.out
//	benchstat bench.out
func BenchmarkRunDataProducers(b *testing.B) {
	director := &Director{}
	logger := crzap.New(crzap.Level(uberzap.NewAtomicLevelAt(zapcore.InfoLevel)))
	ctx := log.IntoContext(b.Context(), logger)

	for _, numProducers := range []int{2, 4} {
		plugins := make([]fwkrh.DataProducer, numProducers)
		reg := make([]fwkplugin.Plugin, numProducers)
		for i := range numProducers {
			p := &benchDataProducer{name: fmt.Sprintf("p%d", i)}
			plugins[i] = p
			reg[i] = p
		}
		datalayer.RegisterScopeSpecs(reg)

		for _, numEndpoints := range []int{25, 100} {
			endpoints := director.toSchedulerEndpoints(makeBenchmarkDatastoreEndpoints(numEndpoints, 0))
			request := &fwksched.InferenceRequest{RequestID: "bench-req"}
			request.InitializeAttributeStore()
			missing := map[string]struct{}{}

			b.Run(fmt.Sprintf("producers=%d/endpoints=%d", numProducers, numEndpoints), func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					if err := director.runDataProducers(ctx, fwkrh.DataProducerExtensionPoint, plugins, request, endpoints, missing); err != nil {
						b.Fatalf("runDataProducers failed: %v", err)
					}
				}
			})
		}
	}
}

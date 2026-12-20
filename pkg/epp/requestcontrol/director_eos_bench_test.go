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
	"runtime"
	"sync/atomic"
	"testing"

	uberzap "go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"sigs.k8s.io/controller-runtime/pkg/log"
	crzap "sigs.k8s.io/controller-runtime/pkg/log/zap"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// eosOnlyLegacyPlugin models an EOS-only ResponseBodyProcessor BEFORE the
// ResponseBodyEndOfStreamOnly capability interface: it returns immediately on
// intermediate chunks, yet Director still allocates the per-request queue,
// 100-slot channel, and goroutine and dispatches every chunk.
type eosOnlyLegacyPlugin struct {
	typedName         fwkplugin.TypedName
	calls             atomic.Int64
	eosCalls          atomic.Int64
	lastStartOfStream atomic.Bool
}

var _ fwkrh.ResponseBodyProcessor = (*eosOnlyLegacyPlugin)(nil)

func newEOSOnlyLegacyPlugin(name string) *eosOnlyLegacyPlugin {
	return &eosOnlyLegacyPlugin{
		typedName: fwkplugin.TypedName{Type: "eos-only-legacy", Name: name},
	}
}

func (p *eosOnlyLegacyPlugin) TypedName() fwkplugin.TypedName {
	return p.typedName
}

func (p *eosOnlyLegacyPlugin) ResponseBody(_ context.Context, _ *fwksched.InferenceRequest, response *fwkrh.Response, _ *fwkdl.EndpointMetadata) {
	p.calls.Add(1)
	if response == nil || !response.EndOfStream {
		return
	}
	p.lastStartOfStream.Store(response.StartOfStream)
	p.eosCalls.Add(1)
}

// eosOnlyNoopPlugin is a minimal ResponseBodyProcessor that declares
// ResponseBodyEndOfStreamOnly() == true so Director skips intermediate-chunk
// queuing and invokes it synchronously at EndOfStream.
type eosOnlyNoopPlugin struct {
	typedName         fwkplugin.TypedName
	calls             atomic.Int64
	eosCalls          atomic.Int64
	lastStartOfStream atomic.Bool
}

var (
	_ fwkrh.ResponseBodyProcessor       = (*eosOnlyNoopPlugin)(nil)
	_ fwkrh.ResponseBodyEndOfStreamOnly = (*eosOnlyNoopPlugin)(nil)
)

func newEOSOnlyNoopPlugin(name string) *eosOnlyNoopPlugin {
	return &eosOnlyNoopPlugin{
		typedName: fwkplugin.TypedName{Type: "eos-only-noop", Name: name},
	}
}

func (p *eosOnlyNoopPlugin) TypedName() fwkplugin.TypedName {
	return p.typedName
}

func (p *eosOnlyNoopPlugin) ResponseBodyEndOfStreamOnly() bool {
	return true
}

func (p *eosOnlyNoopPlugin) ResponseBody(_ context.Context, _ *fwksched.InferenceRequest, response *fwkrh.Response, _ *fwkdl.EndpointMetadata) {
	p.calls.Add(1)
	if response == nil || !response.EndOfStream {
		return
	}
	p.lastStartOfStream.Store(response.StartOfStream)
	p.eosCalls.Add(1)
}

type eosBenchMode int

const (
	eosModeBaseline eosBenchMode = iota
	eosModeCurrentBeforeFix
	eosModeAfterEOSOnlyFix
)

type eosCounter interface {
	fwkrh.ResponseBodyProcessor
	eosCount() int64
	resetCounts()
}

func (p *eosOnlyLegacyPlugin) eosCount() int64 { return p.eosCalls.Load() }
func (p *eosOnlyLegacyPlugin) resetCounts()    { p.calls.Store(0); p.eosCalls.Store(0) }
func (p *eosOnlyNoopPlugin) eosCount() int64   { return p.eosCalls.Load() }
func (p *eosOnlyNoopPlugin) resetCounts()      { p.calls.Store(0); p.eosCalls.Store(0) }

func newProductionLoggerContext() context.Context {
	logger := crzap.New(crzap.Level(uberzap.NewAtomicLevelAt(zapcore.InfoLevel)))
	return log.IntoContext(context.Background(), logger)
}

func newEOSBenchDirector(mode eosBenchMode) (*Director, eosCounter, context.Context) {
	cfg := NewConfig()
	var plugin eosCounter
	switch mode {
	case eosModeCurrentBeforeFix:
		plugin = newEOSOnlyLegacyPlugin("eos-legacy")
	case eosModeAfterEOSOnlyFix:
		plugin = newEOSOnlyNoopPlugin("eos-noop")
	}
	if plugin != nil {
		datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{plugin})
		cfg.WithResponseStreamingPlugins(plugin)
	}
	director := NewDirectorWithConfig(nil, &mockScheduler{}, nil, nil, cfg, "")
	return director, plugin, newProductionLoggerContext()
}

// BenchmarkHandleResponseBody_EOSOnly compares Director.HandleResponseBody
// across 10, 100, and 500 intermediate chunks (+1 EndOfStream) with:
//   - baseline_0_plugins:  0 ResponseBodyProcessor plugins registered
//   - current_before_fix:  1 EOS-only plugin without ResponseBodyEndOfStreamOnly
//   - after_eos_only_fix:  1 EOS-only plugin with ResponseBodyEndOfStreamOnly
func BenchmarkHandleResponseBody_EOSOnly(b *testing.B) {
	chunkCounts := []int{10, 100, 500}
	modes := []struct {
		name string
		mode eosBenchMode
	}{
		{name: "baseline_0_plugins", mode: eosModeBaseline},
		{name: "current_before_fix", mode: eosModeCurrentBeforeFix},
		{name: "after_eos_only_fix", mode: eosModeAfterEOSOnlyFix},
	}

	for _, chunks := range chunkCounts {
		for _, m := range modes {
			b.Run(fmt.Sprintf("chunks=%d/%s", chunks, m.name), func(b *testing.B) {
				director, plugin, ctx := newEOSBenchDirector(m.mode)
				reqCtx := newStreamingRequestContext("bench-eos-req")
				reqCtx.SchedulingRequest = &fwksched.InferenceRequest{RequestID: "bench-eos-req"}

				b.ReportAllocs()
				var iters int64
				for b.Loop() {
					for range chunks {
						director.HandleResponseBody(ctx, reqCtx, false)
					}
					director.HandleResponseBody(ctx, reqCtx, true)
					reqCtx.ResponseBodyStarted = false
					iters++
				}

				totalCalls := float64(chunks + 1)
				nsPerChunk := float64(b.Elapsed().Nanoseconds()) / float64(iters) / totalCalls
				b.ReportMetric(nsPerChunk, "ns/chunk")

				if plugin != nil && plugin.eosCount() != iters {
					b.Fatalf("expected %d EOS calls, got %d", iters, plugin.eosCount())
				}
			})
		}
	}
}

// BenchmarkHandleResponseBody_EOSOnlyConcurrentInFlight measures retained heap
// and live goroutine count while 1,000 streaming requests are concurrently
// in flight (each having sent intermediate chunks, before EndOfStream).
func BenchmarkHandleResponseBody_EOSOnlyConcurrentInFlight(b *testing.B) {
	const streams = 1000
	modes := []struct {
		name string
		mode eosBenchMode
	}{
		{name: "current_before_fix", mode: eosModeCurrentBeforeFix},
		{name: "after_eos_only_fix", mode: eosModeAfterEOSOnlyFix},
	}

	for _, m := range modes {
		b.Run(fmt.Sprintf("streams=%d/%s", streams, m.name), func(b *testing.B) {
			director, _, ctx := newEOSBenchDirector(m.mode)
			reqCtxs := make([]*RequestContext, streams)
			for i := range reqCtxs {
				rc := newStreamingRequestContext(fmt.Sprintf("inflight-%d", i))
				rc.SchedulingRequest = &fwksched.InferenceRequest{RequestID: rc.Request.ID}
				reqCtxs[i] = rc
			}

			b.ReportAllocs()
			var totalGoroutinesDelta, totalHeapDelta float64
			var iters int64
			for b.Loop() {
				b.StopTimer()
				runtime.GC()
				runtime.GC()
				baseG := runtime.NumGoroutine()
				var m0, m1 runtime.MemStats
				runtime.ReadMemStats(&m0)
				b.StartTimer()

				// Open all streams with 10 intermediate chunks each.
				for _, rc := range reqCtxs {
					for range 10 {
						director.HandleResponseBody(ctx, rc, false)
					}
				}

				b.StopTimer()
				runtime.GC()
				runtime.GC()
				peakG := runtime.NumGoroutine()
				runtime.ReadMemStats(&m1)
				if peakG > baseG {
					totalGoroutinesDelta += float64(peakG - baseG)
				}
				if m1.HeapAlloc > m0.HeapAlloc {
					totalHeapDelta += float64(m1.HeapAlloc - m0.HeapAlloc)
				}
				b.StartTimer()

				// Complete all streams at EndOfStream.
				for _, rc := range reqCtxs {
					director.HandleResponseBody(ctx, rc, true)
					rc.ResponseBodyStarted = false
				}
				iters++
			}

			b.ReportMetric(totalGoroutinesDelta/float64(iters), "goroutines_delta")
			b.ReportMetric(totalHeapDelta/float64(iters), "inflight_heap_B")
		})
	}
}

func TestDirector_HandleResponseBody_EndOfStreamOnlySemantics(t *testing.T) {
	t.Run("eos_only_skips_queue_and_preserves_start_of_stream", func(t *testing.T) {
		director, counter, ctx := newEOSBenchDirector(eosModeAfterEOSOnlyFix)
		plugin := counter.(*eosOnlyNoopPlugin)

		// Streamed response: 5 intermediate chunks followed by EOS.
		reqCtx := newStreamingRequestContext("streamed-eos-only")
		reqCtx.SchedulingRequest = &fwksched.InferenceRequest{RequestID: "streamed-eos-only"}
		for range 5 {
			director.HandleResponseBody(ctx, reqCtx, false)
		}
		// Queue must not have been created.
		var queueCount int
		director.responseBodyQueues.Range(func(_, _ any) bool {
			queueCount++
			return true
		})
		if queueCount != 0 {
			t.Fatalf("expected 0 responseBodyQueues for EOS-only plugins, got %d", queueCount)
		}
		if plugin.calls.Load() != 0 {
			t.Fatalf("expected 0 ResponseBody calls before EOS, got %d", plugin.calls.Load())
		}

		director.HandleResponseBody(ctx, reqCtx, true)
		if plugin.calls.Load() != 1 || plugin.eosCalls.Load() != 1 {
			t.Fatalf("expected 1 call/1 eosCall, got calls=%d eosCalls=%d", plugin.calls.Load(), plugin.eosCalls.Load())
		}
		if plugin.lastStartOfStream.Load() {
			t.Fatal("expected StartOfStream=false at EndOfStream after intermediate chunks")
		}

		// Single-chunk / pre-first-token abort: EOS is the first body call.
		abortCtx := newStreamingRequestContext("single-eos-only")
		abortCtx.SchedulingRequest = &fwksched.InferenceRequest{RequestID: "single-eos-only"}
		director.HandleResponseBody(ctx, abortCtx, true)
		if plugin.calls.Load() != 2 || plugin.eosCalls.Load() != 2 {
			t.Fatalf("expected 2 calls/2 eosCalls, got calls=%d eosCalls=%d", plugin.calls.Load(), plugin.eosCalls.Load())
		}
		if !plugin.lastStartOfStream.Load() {
			t.Fatal("expected StartOfStream=true when EndOfStream is the first body call")
		}
	})

	t.Run("mixed_per_chunk_and_eos_only", func(t *testing.T) {
		perChunk := newTestResponseStreaming("per-chunk")
		eosOnly := newEOSOnlyNoopPlugin("eos-only")
		datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{perChunk, eosOnly})

		cfg := NewConfig().WithResponseStreamingPlugins(perChunk, eosOnly)
		director := NewDirectorWithConfig(nil, &mockScheduler{}, nil, nil, cfg, "")
		ctx := newProductionLoggerContext()

		reqCtx := newStreamingRequestContext("mixed-req")
		reqCtx.SchedulingRequest = &fwksched.InferenceRequest{RequestID: "mixed-req"}
		for range 4 {
			director.HandleResponseBody(ctx, reqCtx, false)
		}
		director.HandleResponseBody(ctx, reqCtx, true)

		perChunk.mu.Lock()
		gotPerChunk := len(perChunk.respsOnStreaming)
		perChunk.mu.Unlock()
		if gotPerChunk != 5 {
			t.Fatalf("expected per-chunk plugin to receive 5 calls, got %d", gotPerChunk)
		}
		if eosOnly.calls.Load() != 1 || eosOnly.eosCalls.Load() != 1 {
			t.Fatalf("expected EOS-only plugin to receive exactly 1 call (EOS), got calls=%d eosCalls=%d",
				eosOnly.calls.Load(), eosOnly.eosCalls.Load())
		}
	})

	t.Run("add_plugins_and_order_plugins_recomputes_per_chunk_indices", func(t *testing.T) {
		perChunk := newTestResponseStreaming("per-chunk-ordered")
		eosOnly := newEOSOnlyNoopPlugin("eos-only-ordered")
		datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{perChunk, eosOnly})

		cfg := NewConfig()
		cfg.AddPlugins(perChunk, eosOnly)
		// Reverse order so perChunk moves from index 0 to index 1.
		cfg.OrderPlugins([]string{eosOnly.TypedName().String(), perChunk.TypedName().String()})
		director := NewDirectorWithConfig(nil, &mockScheduler{}, nil, nil, cfg, "")
		ctx := newProductionLoggerContext()

		reqCtx := newStreamingRequestContext("ordered-mixed-req")
		reqCtx.SchedulingRequest = &fwksched.InferenceRequest{RequestID: "ordered-mixed-req"}
		for range 3 {
			director.HandleResponseBody(ctx, reqCtx, false)
		}
		director.HandleResponseBody(ctx, reqCtx, true)

		perChunk.mu.Lock()
		gotPerChunk := len(perChunk.respsOnStreaming)
		perChunk.mu.Unlock()
		if gotPerChunk != 4 {
			t.Fatalf("expected per-chunk plugin to receive 4 calls after reorder, got %d", gotPerChunk)
		}
		if eosOnly.calls.Load() != 1 || eosOnly.eosCalls.Load() != 1 {
			t.Fatalf("expected EOS-only plugin to receive 1 call after reorder, got calls=%d eosCalls=%d",
				eosOnly.calls.Load(), eosOnly.eosCalls.Load())
		}
	})
}

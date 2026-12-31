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

package requestcontrol_test

import (
	"context"
	"net"
	"net/http"
	"strconv"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"k8s.io/apimachinery/pkg/types"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/controller"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/eviction"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/eviction/filtering"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/eviction/ordering"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
	"github.com/llm-d/llm-d-router/pkg/epp/server"
)

type panicPriorityOrdering struct {
	ordering.PriorityThenTimeOrdering
	poisonPriority int
	pairA          int
	pairB          int
	pairPanics     atomic.Int32
}

func (p *panicPriorityOrdering) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "panic-priority-ordering", Name: "test"}
}

func (p *panicPriorityOrdering) Less(a, b *fwkfc.EvictionItem) bool {
	if a.Priority == p.poisonPriority || b.Priority == p.poisonPriority {
		panic("poison ordering panic")
	}
	if (a.Priority == p.pairA && b.Priority == p.pairB) || (a.Priority == p.pairB && b.Priority == p.pairA) {
		p.pairPanics.Add(1)
		panic("pair ordering panic")
	}
	return p.PriorityThenTimeOrdering.Less(a, b)
}

// perChunkStreamingSpy omits ResponseBodyEndOfStreamOnly so Director allocates
// the per-request async responseBodyQueue goroutine on intermediate chunks.
type perChunkStreamingSpy struct {
	mu     sync.Mutex
	chunks map[string]int
	eos    map[string]int
}

func (*perChunkStreamingSpy) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "streaming-spy", Name: "test"}
}

func (s *perChunkStreamingSpy) ResponseBody(_ context.Context, req *fwksched.InferenceRequest, resp *fwkrh.Response, _ *fwkdl.EndpointMetadata) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if resp.EndOfStream {
		s.eos[req.RequestID]++
		return
	}
	s.chunks[req.RequestID]++
}

func (s *perChunkStreamingSpy) counts(requestID string) (chunks, eos int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.chunks[requestID], s.eos[requestID]
}

type reservationLog struct {
	mu     sync.Mutex
	order  []string
	counts map[string]int
}

func (r *reservationLog) record(requestID string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.order = append(r.order, requestID)
	r.counts[requestID]++
}

func (r *reservationLog) snapshot() ([]string, map[string]int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	order := append([]string(nil), r.order...)
	counts := make(map[string]int, len(r.counts))
	for k, v := range r.counts {
		counts[k] = v
	}
	return order, counts
}

func evictionPanicMetricCount(extensionPoint, pluginType, pluginName string) (float64, error) {
	families, err := ctrlmetrics.Registry.Gather()
	if err != nil {
		return 0, err
	}
	for _, f := range families {
		if f.GetName() != "llm_d_epp_plugin_panics_total" {
			continue
		}
		for _, m := range f.GetMetric() {
			var extPoint, pType, pName string
			for _, l := range m.GetLabel() {
				switch l.GetName() {
				case "extension_point":
					extPoint = l.GetValue()
				case "plugin_type":
					pType = l.GetValue()
				case "plugin_name":
					pName = l.GetValue()
				}
			}
			if extPoint == extensionPoint && pType == pluginType && pName == pluginName {
				return m.GetCounter().GetValue(), nil
			}
		}
	}
	return 0, nil
}

type evictionExtProcHarness struct {
	client       extProcPb.ExternalProcessorClient
	srvCtx       context.Context
	evictor      *eviction.RequestEvictor
	policy       *panicPriorityOrdering
	streamSpy    *perChunkStreamingSpy
	reservations *reservationLog
}

func newEvictionExtProcHarness(t *testing.T, policy *panicPriorityOrdering) *evictionExtProcHarness {
	t.Helper()
	t.Cleanup(func() { metrics.SetRequestBodyBufferedBytesProvider(nil) })

	endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		Address: "192.168.1.100",
		Port:    "8000",
		ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
	}, nil, fwkdl.NewAttributes())
	scheduler := requestcontrol.NewMockScheduler(&fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"decode": {TargetEndpoints: []fwksched.Endpoint{endpoint}},
		},
	})
	admit := requestcontrol.NewMockAdmissionPlugin("admit", nil)
	priorityPlugin := &headerPriorityPlugin{}
	streamSpy := &perChunkStreamingSpy{
		chunks: make(map[string]int),
		eos:    make(map[string]int),
	}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{priorityPlugin, admit, streamSpy})

	cfg := requestcontrol.NewConfig().
		WithAdmissionPlugins(admit).
		WithRequestHeaderPlugins(priorityPlugin).
		WithResponseStreamingPlugins(streamSpy)
	director, _ := requestcontrol.NewSinglePodDirectorWith(t, scheduler, cfg)

	reservations := &reservationLog{counts: make(map[string]int)}
	requestcontrol.WithMockAdmissionRelease(director, reservations.record)

	evictor := eviction.NewRequestEvictor(policy, &filtering.SheddableFilter{}, eviction.NewImmediateResponseEvictor())
	director.SetRequestEvictor(evictor)

	parsers := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard())
	eng := engine.NewWithDependencies(engine.Dependencies{
		Config:         engine.Config{MetricsStalenessThreshold: time.Second},
		Director:       director,
		ParserRegistry: parsers,
		EvictionLookup: evictor.EvictionRegistry(),
		Logger:         logr.Discard(),
	})

	lis, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	t.Cleanup(func() { _ = lis.Close() })

	opts := server.NewOptions()
	opts.SecureServing = false
	runner := server.NewExtProcServerRunner(opts, controller.NewControllerConfig(false), eng)
	runner.GrpcListener = lis

	srvCtx, cancelSrv := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() {
		done <- runner.AsRunnable(logr.Discard()).Start(srvCtx)
	}()
	t.Cleanup(func() {
		cancelSrv()
		require.NoError(t, <-done)
	})
	require.Eventually(t, runner.Serving, 5*time.Second, 5*time.Millisecond)

	conn, err := grpc.NewClient(lis.Addr().String(), grpc.WithTransportCredentials(insecure.NewCredentials()))
	require.NoError(t, err)
	t.Cleanup(func() { _ = conn.Close() })

	return &evictionExtProcHarness{
		client:       extProcPb.NewExternalProcessorClient(conn),
		srvCtx:       srvCtx,
		evictor:      evictor,
		policy:       policy,
		streamSpy:    streamSpy,
		reservations: reservations,
	}
}

func (h *evictionExtProcHarness) startRouted(t *testing.T, priority int) (extProcPb.ExternalProcessor_ProcessClient, context.CancelFunc) {
	t.Helper()
	const reqBody = `{"model":"model","max_tokens":8,"stream":true,"messages":[{"role":"user","content":"hi"}]}`
	sCtx, cancel := context.WithTimeout(h.srvCtx, 5*time.Second)
	t.Cleanup(cancel)
	stream, err := h.client.Process(sCtx)
	require.NoError(t, err)
	require.NoError(t, stream.Send(&extProcPb.ProcessingRequest{
		Request: &extProcPb.ProcessingRequest_RequestHeaders{
			RequestHeaders: &extProcPb.HttpHeaders{
				Headers: &configPb.HeaderMap{
					Headers: []*configPb.HeaderValue{
						{Key: ":method", RawValue: []byte(http.MethodPost)},
						{Key: ":path", RawValue: []byte(reqcommon.PathChatCompletions)},
						{Key: testPriorityHeader, RawValue: []byte(strconv.Itoa(priority))},
					},
				},
			},
		},
	}))
	require.NoError(t, stream.Send(&extProcPb.ProcessingRequest{
		Request: &extProcPb.ProcessingRequest_RequestBody{
			RequestBody: &extProcPb.HttpBody{Body: []byte(reqBody), EndOfStream: true},
		},
	}))
	for {
		resp, rErr := stream.Recv()
		require.NoError(t, rErr)
		if resp.GetRequestBody() != nil {
			return stream, cancel
		}
	}
}

// TestExtProc_EvictionOrderingPanicIsolation verifies through the real ext_proc
// server, engine, director, and RequestEvictor that EvictionQueue isolates
// ordering-policy panics without failing the stream, restores heap order,
// increments plugin_panics_total, and still delivers EndOfStream to per-chunk
// response-streaming plugins (draining the async responseBodyQueue).
func TestExtProc_EvictionOrderingPanicIsolation(t *testing.T) {
	metrics.Register()

	t.Run("track_panic_keeps_request_running", func(t *testing.T) {
		before, err := evictionPanicMetricCount("EvictionOrderingPolicy", "panic-priority-ordering", "test")
		require.NoError(t, err)

		h := newEvictionExtProcHarness(t, &panicPriorityOrdering{poisonPriority: -20})
		_, cancelRoot := h.startRouted(t, -10)
		_, cancelOther := h.startRouted(t, -5)
		_, cancelPoison := h.startRouted(t, -20)

		// poison compared against root(-10) and panicked; both stay in flight
		// and non-evictable, leaving other(-5) at the root of the eviction heap.
		inFlight, evictable := h.evictor.Stats()
		assert.Equal(t, 3, inFlight)
		assert.Equal(t, 1, evictable)
		prio, ok := h.evictor.PeekVictimPriority()
		assert.True(t, ok)
		assert.Equal(t, -5, prio)

		after, err := evictionPanicMetricCount("EvictionOrderingPolicy", "panic-priority-ordering", "test")
		require.NoError(t, err)
		assert.Equal(t, before+1, after)

		order, counts := h.reservations.snapshot()
		require.Len(t, order, 3)
		for _, id := range order {
			assert.Equal(t, 1, counts[id])
		}

		cancelPoison()
		cancelOther()
		cancelRoot()
		require.Eventually(t, func() bool {
			inf, ev := h.evictor.Stats()
			return inf == 0 && ev == 0
		}, 5*time.Second, 10*time.Millisecond)
	})

	for _, tt := range []struct {
		name           string
		completeByBody bool
	}{
		{name: "untrack_pair_panic_disconnect"},
		{name: "untrack_pair_panic_response_body", completeByBody: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			h := newEvictionExtProcHarness(t, &panicPriorityOrdering{pairA: -5, pairB: -4})
			sRoot, cancelRoot := h.startRouted(t, -10)
			_, cancelC1 := h.startRouted(t, -5)
			_, cancelC2 := h.startRouted(t, -4)
			_, cancelY := h.startRouted(t, -3)
			_, cancelX := h.startRouted(t, -2)

			order, _ := h.reservations.snapshot()
			require.Len(t, order, 5)
			rootID := order[0]

			// Send response headers and two chunks so Director creates an async
			// responseBodyQueue goroutine for root before EndOfStream.
			require.NoError(t, sRoot.Send(&extProcPb.ProcessingRequest{
				Request: &extProcPb.ProcessingRequest_ResponseHeaders{
					ResponseHeaders: &extProcPb.HttpHeaders{
						Headers: &configPb.HeaderMap{
							Headers: []*configPb.HeaderValue{
								{Key: ":status", RawValue: []byte("200")},
								{Key: reqcommon.HeaderContentType, RawValue: []byte(reqcommon.MediaTypeEventStream)},
							},
						},
					},
				},
			}))
			resp, err := sRoot.Recv()
			require.NoError(t, err)
			require.NotNil(t, resp.GetResponseHeaders())

			for _, chunk := range []string{
				"data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
				"data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n",
			} {
				require.NoError(t, sRoot.Send(&extProcPb.ProcessingRequest{
					Request: &extProcPb.ProcessingRequest_ResponseBody{
						ResponseBody: &extProcPb.HttpBody{Body: []byte(chunk)},
					},
				}))
				resp, err = sRoot.Recv()
				require.NoError(t, err)
				require.NotNil(t, resp.GetResponseBody())
			}

			if tt.completeByBody {
				require.NoError(t, sRoot.Send(&extProcPb.ProcessingRequest{
					Request: &extProcPb.ProcessingRequest_ResponseBody{
						ResponseBody: &extProcPb.HttpBody{Body: []byte("data: [DONE]\n\n"), EndOfStream: true},
					},
				}))
				resp, err = sRoot.Recv()
				require.NoError(t, err)
				require.NotNil(t, resp.GetResponseBody())
			} else {
				cancelRoot()
			}

			// Removing root compares c1(-5) with c2(-4) and panics. Both stay in flight
			// as non-evictable, y(-3) rises ahead of x(-2), and the async response queue
			// drains so the per-chunk streaming plugin receives EndOfStream once.
			require.EventuallyWithT(t, func(c *assert.CollectT) {
				inf, ev := h.evictor.Stats()
				chunks, eos := h.streamSpy.counts(rootID)
				prio, ok := h.evictor.PeekVictimPriority()
				assert.Equal(c, 4, inf)
				assert.Equal(c, 2, ev)
				assert.True(c, ok)
				assert.Equal(c, -3, prio)
				assert.Equal(c, int32(1), h.policy.pairPanics.Load())
				assert.Nil(c, h.evictor.EvictionRegistry().Get(rootID))
				assert.Equal(c, 2, chunks)
				assert.Equal(c, 1, eos)
			}, 5*time.Second, 10*time.Millisecond)

			cancelX()
			cancelY()
			cancelC2()
			cancelC1()
			require.EventuallyWithT(t, func(c *assert.CollectT) {
				inf, ev := h.evictor.Stats()
				assert.Zero(c, inf)
				assert.Zero(c, ev)
			}, 5*time.Second, 10*time.Millisecond)

			_, cancelAfter := h.startRouted(t, -1)
			cancelAfter()
			require.EventuallyWithT(t, func(c *assert.CollectT) {
				inf, ev := h.evictor.Stats()
				assert.Zero(c, inf)
				assert.Zero(c, ev)
			}, 5*time.Second, 10*time.Millisecond)
		})
	}
}

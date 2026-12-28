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
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
	"k8s.io/apimachinery/pkg/types"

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

type cleanupCountingEvictor struct {
	*eviction.ImmediateResponseEvictor
	mu      sync.Mutex
	cleaned map[string]int
}

func (e *cleanupCountingEvictor) Cleanup(requestID string) {
	e.mu.Lock()
	e.cleaned[requestID]++
	e.mu.Unlock()
	e.ImmediateResponseEvictor.Cleanup(requestID)
}

func (e *cleanupCountingEvictor) count(requestID string) int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.cleaned[requestID]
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

func TestExtProc_EvictionOrderingPanicUnwind(t *testing.T) {
	const (
		prioFirst  = -10
		prioA      = -5
		prioB      = -4
		prioPoison = -20
		prioAfter  = -3
		reqBody    = `{"model":"model","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`
	)

	tests := []struct {
		name           string
		completeByBody bool
	}{
		{name: "disconnect"},
		{name: "response_body", completeByBody: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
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
			datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{priorityPlugin, admit})

			cfg := requestcontrol.NewConfig().
				WithAdmissionPlugins(admit).
				WithRequestHeaderPlugins(priorityPlugin)
			director, _ := requestcontrol.NewSinglePodDirectorWith(t, scheduler, cfg)

			reservations := &reservationLog{counts: make(map[string]int)}
			requestcontrol.WithMockAdmissionRelease(director, reservations.record)

			policy := &panicPriorityOrdering{poisonPriority: prioPoison, pairA: prioA, pairB: prioB}
			spyEvictor := &cleanupCountingEvictor{
				ImmediateResponseEvictor: eviction.NewImmediateResponseEvictor(),
				cleaned:                  make(map[string]int),
			}
			evictor := eviction.NewRequestEvictor(policy, &filtering.SheddableFilter{}, spyEvictor)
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
			defer func() { _ = lis.Close() }()

			opts := server.NewOptions()
			opts.SecureServing = false
			runner := server.NewExtProcServerRunner(opts, controller.NewControllerConfig(false), eng)
			runner.GrpcListener = lis

			srvCtx, cancelSrv := context.WithCancel(t.Context())
			defer cancelSrv()
			done := make(chan error, 1)
			go func() {
				done <- runner.AsRunnable(logr.Discard()).Start(srvCtx)
			}()
			require.Eventually(t, runner.Serving, 5*time.Second, 5*time.Millisecond)

			conn, err := grpc.NewClient(lis.Addr().String(), grpc.WithTransportCredentials(insecure.NewCredentials()))
			require.NoError(t, err)
			defer func() { _ = conn.Close() }()
			client := extProcPb.NewExternalProcessorClient(conn)

			sendRequest := func(priority int) (extProcPb.ExternalProcessor_ProcessClient, context.CancelFunc) {
				t.Helper()
				sCtx, cancel := context.WithTimeout(srvCtx, 5*time.Second)
				stream, sErr := client.Process(sCtx)
				require.NoError(t, sErr)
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
				return stream, cancel
			}

			waitRouted := func(stream extProcPb.ExternalProcessor_ProcessClient) {
				t.Helper()
				for {
					resp, rErr := stream.Recv()
					require.NoError(t, rErr)
					if resp.GetRequestBody() != nil {
						return
					}
				}
			}

			// 1. Seed the root entry (first).
			sFirst, cancelFirst := sendRequest(prioFirst)
			defer cancelFirst()
			waitRouted(sFirst)
			inFlight, evictable := evictor.Stats()
			require.Equal(t, 1, inFlight)
			require.Equal(t, 1, evictable)

			order, counts := reservations.snapshot()
			require.Len(t, order, 1)
			firstID := order[0]
			assert.Equal(t, 1, counts[firstID])

			// 2. A request that panics inside EvictionQueue.Track returns Internal,
			// rolls back the queue and registry, and releases its dispatch reservation.
			sPoison, cancelPoison := sendRequest(prioPoison)
			defer cancelPoison()
			_, err = sPoison.Recv()
			require.Equal(t, codes.Internal, status.Code(err))

			inFlight, evictable = evictor.Stats()
			assert.Equal(t, 1, inFlight)
			assert.Equal(t, 1, evictable)
			order, counts = reservations.snapshot()
			require.Len(t, order, 2)
			poisonID := order[1]
			assert.Equal(t, 1, counts[poisonID])
			assert.Nil(t, evictor.EvictionRegistry().Get(poisonID))

			// 3. Subsequent requests route cleanly without touching the rolled-back entry.
			// Both sit below first, so inserting them never compares a with b.
			sA, cancelA := sendRequest(prioA)
			defer cancelA()
			waitRouted(sA)
			sB, cancelB := sendRequest(prioB)
			defer cancelB()
			waitRouted(sB)
			inFlight, evictable = evictor.Stats()
			require.Equal(t, 3, inFlight)
			require.Equal(t, 3, evictable)

			// 4. Ending first forces heap.Fix to compare a with b and panic.
			// Both the stream goroutine (ResponseBody/Session.Close) and context.AfterFunc
			// must keep the server alive and drop first cleanly.
			if tt.completeByBody {
				require.NoError(t, sFirst.Send(&extProcPb.ProcessingRequest{
					Request: &extProcPb.ProcessingRequest_ResponseHeaders{
						ResponseHeaders: &extProcPb.HttpHeaders{
							Headers: &configPb.HeaderMap{
								Headers: []*configPb.HeaderValue{{Key: ":status", RawValue: []byte("200")}},
							},
						},
					},
				}))
				require.NoError(t, sFirst.Send(&extProcPb.ProcessingRequest{
					Request: &extProcPb.ProcessingRequest_ResponseBody{
						ResponseBody: &extProcPb.HttpBody{Body: []byte(`{}`), EndOfStream: true},
					},
				}))
				for {
					_, rErr := sFirst.Recv()
					if rErr != nil {
						require.Equal(t, codes.Internal, status.Code(rErr))
						break
					}
				}
			} else {
				cancelFirst()
			}

			require.Eventually(t, func() bool {
				inf, ev := evictor.Stats()
				return inf == 2 && ev == 2 &&
					evictor.EvictionRegistry().Get(firstID) == nil &&
					spyEvictor.count(firstID) >= 1 &&
					policy.pairPanics.Load() >= 1
			}, 5*time.Second, 10*time.Millisecond)

			// 5. Remaining streams drain cleanly and a later request still succeeds.
			cancelB()
			cancelA()
			require.Eventually(t, func() bool {
				inf, ev := evictor.Stats()
				return inf == 0 && ev == 0
			}, 5*time.Second, 10*time.Millisecond)

			sAfter, cancelAfter := sendRequest(prioAfter)
			defer cancelAfter()
			waitRouted(sAfter)
			cancelAfter()
			require.Eventually(t, func() bool {
				inf, ev := evictor.Stats()
				return inf == 0 && ev == 0
			}, 5*time.Second, 10*time.Millisecond)

			order, _ = reservations.snapshot()
			assert.Len(t, order, 5)

			cancelSrv()
			require.NoError(t, <-done)
		})
	}
}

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

package steps

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/types/known/structpb"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// lifecycleWait bounds every wait below. Each is released by an event, so the
// timeout fires only when the behaviour under test is broken.
const lifecycleWait = 5 * time.Second

// clientTokens is the token prompt a token client sends. The coordinator
// forwards it to both worker legs without tokenizing, so the same ids must
// reach prefill and decode.
var clientTokens = []uint32{1, 32000, 2}

// vllmPDFixture runs the prefill and decode steps against one h2c gateway
// whose per-phase handlers the test supplies, mirroring sglangPDFixture. The
// steps are driven directly, so the request context outlives them and the
// test decides when it ends.
type vllmPDFixture struct {
	prefill *PrefillStep
	decode  *DecodeStep
	calls   *phaseRecorder
}

// phaseRecorder records, per phase, the request the worker received and
// whether that worker's request context ended before its handler returned.
type phaseRecorder struct {
	mu        sync.Mutex
	requests  map[string]*vllmpb.GenerateRequest
	cancelled map[string]bool
}

func newPhaseRecorder() *phaseRecorder {
	return &phaseRecorder{
		requests:  map[string]*vllmpb.GenerateRequest{},
		cancelled: map[string]bool{},
	}
}

func (p *phaseRecorder) record(phase string, req *vllmpb.GenerateRequest) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.requests[phase] = proto.Clone(req).(*vllmpb.GenerateRequest)
}

func (p *phaseRecorder) markCancelled(phase string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.cancelled[phase] = true
}

func (p *phaseRecorder) request(phase string) *vllmpb.GenerateRequest {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.requests[phase]
}

func (p *phaseRecorder) wasCancelled(phase string) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.cancelled[phase]
}

func newVLLMPDFixture(t *testing.T, prefill, decode func(http.ResponseWriter, *http.Request, *vllmpb.GenerateRequest)) *vllmPDFixture {
	t.Helper()
	calls := newPhaseRecorder()

	srv := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		phase := r.Header.Get(reqcommon.EPPProfileHeaderKey)
		var genReq vllmpb.GenerateRequest
		grpctest.ReadRequest(t, r, &genReq)
		calls.record(phase, &genReq)

		switch phase {
		case gateway.PhasePrefill:
			prefill(w, r, &genReq)
		case gateway.PhaseDecode:
			decode(w, r, &genReq)
		default:
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		if r.Context().Err() != nil {
			calls.markCancelled(phase)
		}
	}))

	gw := gateway.New(config.GatewayConfig{Address: srv.URL})
	p, err := NewPrefillStep(gw, map[string]any{ParamKVConnector: kv.NIXL})
	require.NoError(t, err)
	d, err := NewDecodeStep(gw, map[string]any{ParamKVConnector: kv.NIXL})
	require.NoError(t, err)
	return &vllmPDFixture{prefill: p.(*PrefillStep), decode: d.(*DecodeStep), calls: calls}
}

// run drives prefill then decode for a token client and returns the client
// response recorder.
func (f *vllmPDFixture) run(ctx context.Context, t *testing.T, stream bool) (*httptest.ResponseRecorder, error) {
	t.Helper()
	rec := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-vllm-pd",
		OriginalHeaders:  http.Header{},
		KVTransferParams: map[string]any{},
		Stream:           stream,
		ResponseWriter:   rec,
		GRPC: &pipeline.VLLMGRPCRequest{
			Req: scanTestVLLMRequest(t, &vllmpb.GenerateRequest{
				Prompt:   &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: clientTokens}},
				Stopping: &vllmpb.StoppingCriteria{MaxNewTokens: 16},
			}),
		},
	}
	if err := f.prefill.Execute(ctx, reqCtx); err != nil {
		return rec, err
	}
	return rec, f.decode.Execute(ctx, reqCtx)
}

// writeVLLMPrefillOK answers a prefill leg with the kv handoff the decode leg
// needs.
func writeVLLMPrefillOK(t *testing.T, w http.ResponseWriter) {
	t.Helper()
	kvStruct, err := structpb.NewStruct(map[string]any{"remote_host": "10.9.0.2", "remote_port": 6666})
	require.NoError(t, err)
	grpctest.WriteFrames(t, w, &vllmpb.GenerateResponse{
		Outputs: &vllmpb.SequenceOutput{
			FinishInfo: &vllmpb.FinishInfo{
				FinishReason:     vllmpb.FinishInfo_LENGTH,
				NumOutputTokens:  1,
				KvTransferParams: kvStruct,
			},
		},
	})
}

// decodeFrame builds one decode output frame. The final frame carries
// FinishInfo with reason STOP, which is how a worker reports that generation
// ended on its own rather than being cut short.
func decodeFrame(ids []uint32, final bool) *vllmpb.GenerateResponse {
	out := &vllmpb.SequenceOutput{TokenIds: ids, NumTokens: uint32(len(ids))}
	if final {
		out.FinishInfo = &vllmpb.FinishInfo{
			FinishReason:    vllmpb.FinishInfo_STOP,
			NumOutputTokens: uint32(len(ids)),
		}
	}
	return &vllmpb.GenerateResponse{Outputs: out}
}

// A: a unary token request runs both legs and forwards the client's token ids
// to each, unchanged.
func TestVLLMGRPC_PD_UnaryGenerateForwardsClientTokens(t *testing.T) {
	f := newVLLMPDFixture(t,
		func(w http.ResponseWriter, _ *http.Request, _ *vllmpb.GenerateRequest) {
			writeVLLMPrefillOK(t, w)
		},
		func(w http.ResponseWriter, _ *http.Request, _ *vllmpb.GenerateRequest) {
			grpctest.WriteFrames(t, w, decodeFrame([]uint32{42}, true))
		},
	)

	_, err := f.run(t.Context(), t, false)
	require.NoError(t, err)

	for _, phase := range []string{gateway.PhasePrefill, gateway.PhaseDecode} {
		req := f.calls.request(phase)
		require.NotNil(t, req, "phase %s did not run", phase)
		require.Equal(t, clientTokens, req.GetTokenIds().GetIds(), "phase %s must receive the client tokens", phase)
		require.Empty(t, req.GetText(), "a token client must not be re-rendered to text")
	}
	require.False(t, f.calls.wasCancelled(gateway.PhaseDecode), "a completed decode is not a cancellation")
}

// B: a streaming token request delivers the worker's frames in order and ends
// on the final frame.
func TestVLLMGRPC_PD_StreamingGenerateDeliversFramesInOrder(t *testing.T) {
	f := newVLLMPDFixture(t,
		func(w http.ResponseWriter, _ *http.Request, _ *vllmpb.GenerateRequest) {
			writeVLLMPrefillOK(t, w)
		},
		func(w http.ResponseWriter, _ *http.Request, _ *vllmpb.GenerateRequest) {
			grpctest.WriteFrames(t, w,
				decodeFrame([]uint32{7}, false),
				decodeFrame([]uint32{8}, false),
				decodeFrame([]uint32{9}, true),
			)
		},
	)

	rec, err := f.run(t.Context(), t, true)
	require.NoError(t, err)

	frames := grpctest.ReadFrames(t, rec.Body)
	ids := make([]uint32, 0, len(frames))
	for _, framed := range frames {
		var resp vllmpb.GenerateResponse
		grpctest.Unmarshal(t, framed, &resp)
		ids = append(ids, resp.GetOutputs().GetTokenIds()...)
	}
	require.Equal(t, []uint32{7, 8, 9}, ids, "frames must reach the client in worker order")
	require.False(t, f.calls.wasCancelled(gateway.PhaseDecode))
}

// C: when the client goes away mid-generation, the decode worker's stream ends
// rather than running to completion.
func TestVLLMGRPC_PD_ClientDisconnectEndsDecodeStream(t *testing.T) {
	stop := make(chan struct{})
	decodeOpen := make(chan struct{})
	decodeEnded := make(chan struct{})

	f := newVLLMPDFixture(t,
		func(w http.ResponseWriter, _ *http.Request, _ *vllmpb.GenerateRequest) {
			writeVLLMPrefillOK(t, w)
		},
		func(w http.ResponseWriter, r *http.Request, _ *vllmpb.GenerateRequest) {
			// One frame, then hold the stream open so the disconnect lands
			// while the worker is still generating.
			grpctest.WriteFrames(t, w, decodeFrame([]uint32{7}, false))
			close(decodeOpen)
			select {
			case <-r.Context().Done():
				close(decodeEnded)
			case <-stop:
			}
		},
	)
	releaseOnCleanup(t, stop)

	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() {
		_, err := f.run(ctx, t, true)
		done <- err
	}()

	select {
	case <-decodeOpen:
	case <-time.After(lifecycleWait):
		t.Fatal("decode worker never received the request")
	}

	cancel() // the client goes away

	select {
	case <-decodeEnded:
	case <-time.After(lifecycleWait):
		t.Fatal("decode worker stream was not ended after the client disconnected")
	}
	select {
	case <-done:
	case <-time.After(lifecycleWait):
		t.Fatal("decode step did not return after the client disconnected")
	}
	require.True(t, f.calls.wasCancelled(gateway.PhaseDecode),
		"the decode worker must observe the cancellation, not just the client")
}

// D: a decode failure reaches the caller, emits no output tokens, and is not
// retried into another leg. The vLLM prefill leg completes before decode runs,
// so there is no lingering prefill stream to release here, unlike SGLang.
func TestVLLMGRPC_PD_DecodeErrorIsReportedAndNoFurtherPhaseRuns(t *testing.T) {
	var decodeCalls atomic.Int32

	f := newVLLMPDFixture(t,
		func(w http.ResponseWriter, _ *http.Request, _ *vllmpb.GenerateRequest) {
			writeVLLMPrefillOK(t, w)
		},
		func(w http.ResponseWriter, _ *http.Request, _ *vllmpb.GenerateRequest) {
			decodeCalls.Add(1)
			w.WriteHeader(http.StatusServiceUnavailable)
		},
	)

	rec, err := f.run(t.Context(), t, true)
	require.Error(t, err, "a decode failure must reach the caller")
	require.Equal(t, int32(1), decodeCalls.Load(), "a failed decode must not be retried into another leg")
	require.NotNil(t, f.calls.request(gateway.PhasePrefill), "prefill runs before decode")
	require.False(t, f.calls.wasCancelled(gateway.PhaseDecode), "a worker error is not a cancellation")

	for _, framed := range grpctest.ReadFrames(t, rec.Body) {
		var resp vllmpb.GenerateResponse
		grpctest.Unmarshal(t, framed, &resp)
		require.Empty(t, resp.GetOutputs().GetTokenIds(), "a failed decode must not emit output tokens")
	}
}

// E: the invariant that separates the two terminal outcomes. A stop string is
// successful completion, so nothing in the path may cancel a worker.
func TestVLLMGRPC_PD_StopStringCompletesWithoutCancel(t *testing.T) {
	f := newVLLMPDFixture(t,
		func(w http.ResponseWriter, _ *http.Request, _ *vllmpb.GenerateRequest) {
			writeVLLMPrefillOK(t, w)
		},
		func(w http.ResponseWriter, _ *http.Request, req *vllmpb.GenerateRequest) {
			require.Equal(t, []string{"<<END>>"}, req.GetStopping().GetStopStrings(),
				"the stop string must reach the decode worker")
			grpctest.WriteFrames(t, w, decodeFrame([]uint32{5}, true))
		},
	)

	rec := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-vllm-stop",
		OriginalHeaders:  http.Header{},
		KVTransferParams: map[string]any{},
		Stream:           true,
		ResponseWriter:   rec,
		GRPC: &pipeline.VLLMGRPCRequest{
			Req: scanTestVLLMRequest(t, &vllmpb.GenerateRequest{
				Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: clientTokens}},
				Stopping: &vllmpb.StoppingCriteria{
					MaxNewTokens: 16,
					StopStrings:  []string{"<<END>>"},
				},
			}),
		},
	}
	require.NoError(t, f.prefill.Execute(t.Context(), reqCtx))
	require.NoError(t, f.decode.Execute(t.Context(), reqCtx))

	var last *vllmpb.GenerateResponse
	for _, framed := range grpctest.ReadFrames(t, rec.Body) {
		var resp vllmpb.GenerateResponse
		grpctest.Unmarshal(t, framed, &resp)
		last = proto.Clone(&resp).(*vllmpb.GenerateResponse)
	}
	require.NotNil(t, last, "the client must receive a final frame")
	require.Equal(t, vllmpb.FinishInfo_STOP, last.GetOutputs().GetFinishInfo().GetFinishReason())

	require.False(t, f.calls.wasCancelled(gateway.PhaseDecode), "stop-string completion must not cancel decode")
	require.False(t, f.calls.wasCancelled(gateway.PhasePrefill), "stop-string completion must not cancel prefill")
}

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

// Use the external test package so the real requestcontrol.Director can import handlers.
package handlers_test

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"runtime"
	"sync"
	"testing"
	"time"

	corepb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extproc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/single"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/loadaware"
	"github.com/llm-d/llm-d-router/pkg/epp/handlers"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
	"github.com/llm-d/llm-d-router/test/utils/openaibench"
)

const (
	agenticLongChunks = 512
	agenticFrameBytes = 16 << 10
	agenticWinner     = "10.0.0.2:8000"
)

func newAgenticServer(ctx context.Context) extproc.ExternalProcessorServer {
	// Only the source of endpoint metrics is synthetic; datastore, admission,
	// candidate discovery, scoring and picking all use production implementations.
	factory := &datalayer.FakeEndpointFactory{
		NewEndpointFn: func(_ context.Context, md *fwkdl.EndpointMetadata) fwkdl.Endpoint {
			m := fwkdl.NewMetrics()
			m.UpdateTime = time.Now()
			if md.ID.Name == "busy" {
				m.WaitingQueueSize = 32
			}
			samples := fwkdl.NewScalarSampleUpdate(nil, "vllm", m.UpdateTime, 0)
			samples.Observe(fwkdl.ScalarFieldWaitingQueueSize, float64(m.WaitingQueueSize))
			m.ScalarSamples = samples.Result()
			return fwkdl.NewEndpoint(md, m)
		},
	}
	ds := datastore.NewDatastore(ctx, factory).WithEndpointPool(datalayer.NewEndpointPool("bench", "agentic"))
	for i, name := range []string{"busy", "idle"} {
		ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{
			ID:      k8stypes.NamespacedName{Namespace: "bench", Name: name},
			Address: fmt.Sprintf("10.0.0.%d", i+1),
			Port:    "8000",
		})
	}
	profile := scheduling.NewSchedulerProfile().WithName("default").
		WithScorers(scheduling.NewWeightedScorer(loadaware.NewLoadAware(ctx, loadaware.QueueThresholdDefault).WithName("load"), 1)).
		WithPicker(maxscore.NewMaxScorePicker(1))
	scheduler := scheduling.NewSchedulerWithConfig(scheduling.NewSchedulerConfig(
		single.NewSingleProfileHandler(), map[string]fwksched.SchedulerProfile{"default": profile}))
	candidates := requestcontrol.NewDatastoreEndpointCandidates(ds)
	// The default priority is non-sheddable, so legacy admission needs no saturation detector.
	director := requestcontrol.NewDirectorWithConfig(ds, scheduler, requestcontrol.NewLegacyAdmissionController(nil, candidates),
		candidates, requestcontrol.NewConfig(), "agentic")
	registry := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard())
	return handlers.NewStreamingServerWithEngine(engine.NewWithDependencies(engine.Dependencies{Datastore: ds, Director: director, ParserRegistry: registry}), 64<<10, 0)
}

type agenticFixture struct {
	body []byte
	head *extproc.ProcessingRequest
	// HTTP response header followed by SSE frames. These messages are read-only.
	response []*extproc.ProcessingRequest
}

func agenticHeaders(pairs ...string) *extproc.HttpHeaders {
	h := &corepb.HeaderMap{}
	for i := 0; i < len(pairs); i += 2 {
		h.Headers = append(h.Headers, &corepb.HeaderValue{Key: pairs[i], RawValue: []byte(pairs[i+1])})
	}
	return &extproc.HttpHeaders{Headers: h}
}

func newAgenticFixture(tb testing.TB, chunks int) *agenticFixture {
	tb.Helper()
	body := openaibench.AgenticChat32K(tb, map[string]any{"stream_options": map[string]bool{"include_usage": true}})
	head := &extproc.ProcessingRequest{Request: &extproc.ProcessingRequest_RequestHeaders{
		RequestHeaders: agenticHeaders(":method", "POST", ":path", reqcommon.PathChatCompletions, "content-type", "application/json"),
	}}
	responses := make([]*extproc.ProcessingRequest, chunks+1)
	responses[0] = &extproc.ProcessingRequest{Request: &extproc.ProcessingRequest_ResponseHeaders{
		ResponseHeaders: agenticHeaders(":status", "200", "content-type", reqcommon.MediaTypeEventStream),
	}}
	data := func(choices, usage string) []byte {
		return fmt.Appendf(nil, "data: {\"id\":\"chatcmpl-bench\",\"object\":\"chat.completion.chunk\",\"created\":1740002445,\"model\":%q,\"choices\":%s,\"usage\":%s}\n\n", openaibench.Model, choices, usage)
	}
	content := data(`[{"index":0,"delta":{"content":" token"},"finish_reason":null}]`, "null")
	finish := data(`[{"index":0,"delta":{},"finish_reason":"stop"}]`, "null")
	usage := data("[]", fmt.Sprintf(`{"prompt_tokens":32768,"completion_tokens":%d,"total_tokens":%d}`, chunks-3, 32768+chunks-3))
	for i := range chunks {
		piece := content
		switch i {
		case chunks - 3:
			piece = finish
		case chunks - 2:
			piece = usage
		case chunks - 1:
			piece = []byte("data: [DONE]\n\n")
		}
		responses[i+1] = &extproc.ProcessingRequest{Request: &extproc.ProcessingRequest_ResponseBody{
			ResponseBody: &extproc.HttpBody{Body: piece, EndOfStream: i == chunks-1},
		}}
	}
	return &agenticFixture{body: body, head: head, response: responses}
}

// agenticReplay replaces only the Envoy/gRPC transport. It does not invoke the
// parser, Director or Scheduler itself. Request frames are private because
// Process clears their Body fields; response frames and input bytes are shared.
type agenticReplay struct {
	extproc.ExternalProcessor_ProcessServer
	ctx   context.Context
	f     *agenticFixture
	in    []*extproc.ProcessingRequest
	i     int
	sent  int
	final bool
	// Verification-only response capture; disabled during measurement.
	verify   bool
	outbound bytes.Buffer
	endpoint string
	// Heap probe only: run up to a fixed response checkpoint, then stop Recv.
	pauseAt int
	paused  chan struct{}
	resume  <-chan struct{}
}

func newAgenticReplay(ctx context.Context, f *agenticFixture) *agenticReplay {
	s := &agenticReplay{ctx: ctx, f: f}
	for start := 0; start < len(f.body); start += agenticFrameBytes {
		s.in = append(s.in, &extproc.ProcessingRequest{Request: &extproc.ProcessingRequest_RequestBody{
			RequestBody: &extproc.HttpBody{EndOfStream: start+agenticFrameBytes >= len(f.body)},
		}})
	}
	s.reset()
	return s
}

func (s *agenticReplay) Context() context.Context { return s.ctx }

func (s *agenticReplay) reset() {
	s.i, s.sent, s.final = 0, 0, false
	for i, frame := range s.in {
		start := i * agenticFrameBytes
		frame.GetRequestBody().Body = s.f.body[start:min(start+agenticFrameBytes, len(s.f.body))]
	}
}

func (s *agenticReplay) Recv() (*extproc.ProcessingRequest, error) {
	i := s.i
	s.i++
	switch {
	case i == 0:
		return s.f.head, nil
	case i <= len(s.in):
		return s.in[i-1], nil
	}
	j := i - len(s.in) - 1
	if j >= len(s.f.response) {
		return nil, io.EOF
	}
	if s.pauseAt > 0 && j == s.pauseAt+1 {
		select {
		case <-s.resume:
		case <-s.ctx.Done():
			return nil, s.ctx.Err()
		}
	}
	return s.f.response[j], nil
}

func (s *agenticReplay) Send(resp *extproc.ProcessingResponse) error {
	if immediate := resp.GetImmediateResponse(); immediate != nil {
		return fmt.Errorf("unexpected immediate response: %s", immediate.GetStatus())
	}
	if frame := resp.GetResponseBody().GetResponse().GetBodyMutation().GetStreamedResponse(); frame != nil {
		s.sent++
		s.final = frame.GetEndOfStream()
		if s.verify {
			want := s.f.response[s.sent].GetResponseBody()
			if !bytes.Equal(frame.GetBody(), want.GetBody()) || s.final != want.GetEndOfStream() {
				return fmt.Errorf("response frame %d changed", s.sent)
			}
		}
		if s.pauseAt > 0 && s.sent == s.pauseAt {
			close(s.paused)
		}
	}
	if s.verify {
		if body := resp.GetRequestBody().GetResponse().GetBodyMutation().GetStreamedResponse(); body != nil {
			s.outbound.Write(body.GetBody())
		}
		if h := resp.GetRequestHeaders().GetResponse().GetHeaderMutation(); h != nil {
			for _, v := range h.GetSetHeaders() {
				if v.GetHeader().GetKey() == metadata.DestinationEndpointKey {
					s.endpoint = string(v.GetHeader().GetRawValue())
				}
			}
		}
	}
	return nil
}

func runAgentic(tb testing.TB, server extproc.ExternalProcessorServer, s *agenticReplay) {
	tb.Helper()
	if err := server.Process(s); err != nil {
		tb.Fatal(err)
	}
	if s.sent != len(s.f.response)-1 || !s.final {
		tb.Fatalf("incomplete stream: sent=%d eos=%t", s.sent, s.final)
	}
}

// TestProcessAgenticWholeRequest verifies the same pipeline the benchmark uses.
// The request/response parser histograms are emitted by Process itself.
func TestProcessAgenticWholeRequest(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)
	ctx := log.IntoContext(t.Context(), logr.Discard())
	server := newAgenticServer(ctx)
	fixture := newAgenticFixture(t, agenticLongChunks)
	s := newAgenticReplay(ctx, fixture)
	s.verify = true
	runAgentic(t, server, s)
	require.Equal(t, agenticWinner, s.endpoint)
	require.True(t, bytes.Equal(fixture.body, s.outbound.Bytes()), "forwarded request does not match source")
	for stage, want := range map[string]uint64{fwkrh.RequestParsingExtensionPoint: 1, fwkrh.ResponseParsingExtensionPoint: agenticLongChunks} {
		obs := eppmetrics.PluginProcessingLatencyObserver(stage, openai.OpenAIParserType, openai.OpenAIParserType)
		m := &dto.Metric{}
		require.NoError(t, obs.(prometheus.Metric).Write(m))
		require.Equal(t, want, m.GetHistogram().GetSampleCount(), stage)
	}
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	var outputTokens float64
	for _, family := range families {
		if family.GetName() == "llm_d_epp_request_output_tokens" {
			for _, m := range family.GetMetric() {
				outputTokens += m.GetHistogram().GetSampleSum()
			}
		}
	}
	require.Equal(t, float64(agenticLongChunks-3), outputTokens)
	t.Logf("routed to %s; %d request bytes, one request parse, %d SSE parses, %.0f output tokens", s.endpoint, len(fixture.body), s.sent, outputTokens)
}

// BenchmarkProcessAgentic measures serial whole requests. Body generation,
// frame construction and server setup are outside timing; the small replay
// reset is inside so every Process call gets fresh request-body fields.
func BenchmarkProcessAgentic(b *testing.B) {
	eppmetrics.Register()
	ctx := log.IntoContext(b.Context(), logr.Discard())
	server := newAgenticServer(ctx)
	for _, chunks := range []int{64, agenticLongChunks} {
		b.Run(fmt.Sprintf("chunks=%d", chunks), func(b *testing.B) {
			fixture := newAgenticFixture(b, chunks)
			s := newAgenticReplay(ctx, fixture)
			runAgentic(b, server, s) // warm metric series and buffers
			b.ReportAllocs()
			for b.Loop() {
				s.reset()
				runAgentic(b, server, s)
			}
			b.StopTimer()
			b.ReportMetric(agenticRetainedHeap(b, server, fixture, chunks), "retained-B/stream")
		})
	}
}

// agenticRetainedHeap samples streams at the response midpoint with fixture
// and transport objects live at both heap readings.
func agenticRetainedHeap(b *testing.B, server extproc.ExternalProcessorServer, fixture *agenticFixture, chunks int) float64 {
	b.Helper()
	const streams = 64
	ctx, cancel := context.WithTimeout(log.IntoContext(b.Context(), logr.Discard()), 30*time.Second)
	defer cancel()

	inputs := make([]*agenticReplay, streams)
	resume := make(chan struct{})
	release := sync.OnceFunc(func() { close(resume) })
	errs := make(chan error, streams)
	var wg sync.WaitGroup
	defer func() { release(); wg.Wait() }()
	for i := range inputs {
		inputs[i] = newAgenticReplay(ctx, fixture)
		inputs[i].pauseAt = chunks / 2
		inputs[i].paused = make(chan struct{})
		inputs[i].resume = resume
	}
	heap := func() int64 {
		runtime.GC()
		runtime.GC()
		var m runtime.MemStats
		runtime.ReadMemStats(&m)
		return int64(m.HeapAlloc)
	}
	base := heap()
	for _, s := range inputs {
		wg.Go(func() { errs <- server.Process(s) })
		select {
		case <-s.paused:
		case err := <-errs:
			b.Fatalf("Process exited before the half-stream checkpoint: %v", err)
		case <-ctx.Done():
			b.Fatal(ctx.Err())
		}
	}
	live := heap()
	release()
	wg.Wait()
	for _, s := range inputs {
		require.NoError(b, <-errs)
		require.Equal(b, chunks, s.sent)
		require.True(b, s.final)
		s.reset()
	}
	runtime.KeepAlive(inputs)
	return float64(live-base) / streams
}

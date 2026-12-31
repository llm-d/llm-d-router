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

package multimodalbench

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"math/rand/v2"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel/trace"
	"sigs.k8s.io/controller-runtime/pkg/log"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/proxy"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

// parityPromptTokens is the prompt length that the mock render service reports.
const parityPromptTokens = 8

// TestMetricParity sends random SSE streams through both topologies and compares
// what the EPP records for each of them in the llm_d_epp_* metrics. In its two
// modes the Coordinator scans the stream too, and in the linked topology the EPP
// takes usage and error status from that scan: a streaming client with the
// prompt token parity check, and force_stream.
//
// The test runs when PARITY_STREAMS is the number of streams per mode.
// PARITY_FROM is the seed of the first one.
func TestMetricParity(t *testing.T) {
	streams, _ := strconv.Atoi(os.Getenv("PARITY_STREAMS"))
	if streams == 0 {
		t.Skip("PARITY_STREAMS is not set")
	}
	from, _ := strconv.Atoi(os.Getenv("PARITY_FROM"))
	metrics.Register()
	log.SetLogger(logr.Discard())

	for _, mode := range []struct {
		name        string
		forceStream bool
	}{
		{name: "streaming_client"},
		{name: "force_stream", forceStream: true},
	} {
		t.Run(mode.name, func(t *testing.T) {
			extProc := startParityHarness(t, topologyExtProc, mode.forceStream)
			linked := startParityHarness(t, topologyLinked, mode.forceStream)
			differ := 0
			for seed := from; seed < from+streams; seed++ {
				stream := randomStream(rand.New(rand.NewPCG(uint64(seed), 0)))
				want, got := extProc.send(t, stream), linked.send(t, stream)
				if mode.forceStream && stream.interrupted {
					// The Coordinator stops reading at the error event. How much of
					// the rest the EPP has seen by then differs, and with it the
					// samples of the histograms.
					deleteHistograms(want)
					deleteHistograms(got)
				}
				if diff := diffSeries(want, got); len(diff) > 0 {
					differ++
					t.Errorf("PARITY_FROM=%d: %s\n  %s", seed, stream.about, strings.Join(diff, "\n  "))
				}
			}
			t.Logf("%d of %d streams differ", differ, streams)
		})
	}
}

// parityHarness is one topology with a worker that answers with stream.
type parityHarness struct {
	forceStream bool
	baseURL     string
	client      *http.Client
	stream      atomic.Pointer[sseStream]
	call        atomic.Pointer[parityCall]
}

// parityCall is one call of the EPP to the worker.
type parityCall struct {
	reqCtx   *requestcontrol.RequestContext
	read     chan struct{} // closed when the EPP has read the whole stream
	readOnce sync.Once
}

// parityDirector lets the worker end its response after the EPP has read the
// stream. The end could otherwise arrive together with the first token, and the
// EPP records no TPOT sample then.
type parityDirector struct {
	benchDirector
	h *parityHarness
}

func (d *parityDirector) HandleRequest(ctx context.Context, reqCtx *requestcontrol.RequestContext, body *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	d.h.call.Store(&parityCall{reqCtx: reqCtx, read: make(chan struct{})})
	return d.benchDirector.HandleRequest(ctx, reqCtx, body)
}

func (d *parityDirector) HandleResponseBody(_ context.Context, reqCtx *requestcontrol.RequestContext, _ bool) *requestcontrol.RequestContext {
	size := 0
	for _, write := range d.h.stream.Load().writes {
		size += len(write)
	}
	if call := d.h.call.Load(); call.reqCtx == reqCtx && reqCtx.ResponseSize >= size {
		call.readOnce.Do(func() { close(call.read) })
	}
	return reqCtx
}

// send posts a request that the worker answers with stream, and returns what the
// EPP recorded for it.
func (h *parityHarness) send(t *testing.T, stream *sseStream) map[string]float64 {
	t.Helper()
	h.stream.Store(stream)
	before := eppSeries(t)
	resp, err := h.client.Post(h.baseURL+stream.path, reqcommon.ContentTypeJSON, strings.NewReader(stream.request(!h.forceStream)))
	require.NoError(t, err)
	_, _ = io.Copy(io.Discard, resp.Body)
	require.NoError(t, resp.Body.Close())

	recorded := func(t require.TestingT) map[string]float64 {
		series := eppSeries(t)
		for key, value := range before {
			series[key] -= value
		}
		return series
	}
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		// The EPP records the outcome of a call last, after the client has its
		// response. force_stream makes a second call when it gives up the first.
		var calls, outcomes float64
		for key, value := range recorded(c) {
			switch {
			case strings.HasPrefix(key, "request_total{"):
				calls += value
			case strings.HasPrefix(key, "request_outcome_total{"):
				outcomes += value
			}
		}
		assert.Positive(c, calls)
		assert.InDelta(c, calls, outcomes, 0)
	}, 5*time.Second, time.Millisecond)
	// Gather does not read the metrics at one point in time, so the snapshot with
	// the outcome can lack series that the EPP recorded just before it.
	return recorded(t)
}

func startParityHarness(t *testing.T, topo topologyKind, forceStream bool) *parityHarness {
	t.Helper()
	h := &parityHarness{forceStream: forceStream, client: &http.Client{Transport: &http.Transport{}, Timeout: benchRequestTimeout}}
	t.Cleanup(h.client.CloseIdleConnections)
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
		for _, chunk := range h.stream.Load().writes {
			_, _ = io.WriteString(w, chunk)
			w.(http.Flusher).Flush()
		}
		select {
		case <-h.call.Load().read:
		case <-r.Context().Done():
		}
	}))
	t.Cleanup(worker.Close)
	render := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		var rendered any = map[string]any{"token_ids": make([]int, parityPromptTokens)}
		if strings.HasPrefix(r.URL.Path, reqcommon.PathCompletions) {
			rendered = []any{rendered}
		}
		w.Header().Set("Content-Type", reqcommon.ContentTypeJSON)
		_ = json.NewEncoder(w).Encode(rendered)
	}))
	t.Cleanup(render.Close)

	host, port, err := net.SplitHostPort(worker.Listener.Addr().String())
	require.NoError(t, err)
	eng := engine.NewWithDependencies(engine.Dependencies{
		Director:       &parityDirector{benchDirector: benchDirector{pod: &fwkdl.EndpointMetadata{Address: host, Port: port}}, h: h},
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser(), anthropic.NewAnthropicParser()}, logr.Discard()),
		SpanKind:       trace.SpanKindServer,
		Config:         engine.DefaultConfig(),
	})
	podTransport := &http.Transport{}
	t.Cleanup(podTransport.CloseIdleConnections)
	var gwClient *gateway.Client
	if topo == topologyExtProc {
		gw := startExtProcGateway(t, eng, podTransport)
		gwClient = gateway.New(config.GatewayConfig{Address: gw.httpServer.URL, Timeout: benchRequestTimeout})
	} else {
		// The EPP uses the scan of a trusted caller only, as in cmd/router.
		const trustToken = "in-process"
		rt := proxy.NewRoundTripper(eng, proxy.Config{PodTransport: podTransport, HeaderTimeout: benchRequestTimeout, TrustToken: trustToken})
		gwClient = gateway.NewWithRoundTripper(rt, "http://in-process", gateway.WithInProcessTrustToken(trustToken))
	}
	h.baseURL = startCoordinator(t, &config.Config{
		Server: config.ServerConfig{MaxRequestBodySize: benchMaxBodyMB},
		Pipeline: config.PipelineConfig{
			KVConnector: kv.None,
			ForceStream: forceStream,
			Steps:       []config.StepConfig{{Type: "render", Params: map[string]any{"address": render.URL}}, {Type: "decode"}},
		},
	}, gwClient)
	return h
}

// sseStream is what the worker sends for one request.
type sseStream struct {
	path        string
	about       string // what the stream looks like, for the failure message
	interrupted bool   // by an error event
	writes      []string
}

// request returns the client's request for a stream of the API at s.path.
func (s *sseStream) request(streaming bool) string {
	prompt := `"messages":[{"role":"user","content":"hi"}]`
	switch s.path {
	case reqcommon.PathCompletions:
		prompt = `"prompt":"hi"`
	case reqcommon.PathResponses:
		prompt = `"input":"hi"`
	case reqcommon.PathMessages:
		// force_stream sizes its buffer by this limit. It has to hold a frame of
		// 100 KiB.
		prompt += `,"max_tokens":8192`
	}
	return fmt.Sprintf(`{"model":%q,"stream":%t,%s}`, benchModelName, streaming, prompt)
}

// randomStream picks an API, the usage that the stream reports, whether an error
// event interrupts it, the size of its largest frame, and how the frames are cut
// into writes.
func randomStream(r *rand.Rand) *sseStream {
	u := usageFrames{
		prompt: pick(r, parityPromptTokens, parityPromptTokens, parityPromptTokens, parityPromptTokens+3),
		cached: pick(r, -1, 0, 4, parityPromptTokens),
		when:   pick(r, "at_the_end", "at_the_end", "in_every_chunk", "null_until_the_end", "never"),
		texts:  slices.Repeat([]string{"tok"}, 1+r.IntN(5)),
	}
	size := pick(r, 3, 3, 3, 3, 3, 3, 100<<10, 1<<20, 4<<20+100, 9<<20)
	u.texts[len(u.texts)-1] = strings.Repeat("x", size)

	s := &sseStream{path: pick(r, reqcommon.PathChatCompletions, reqcommon.PathCompletions, reqcommon.PathResponses, reqcommon.PathMessages)}
	var frames []string
	var errorFrame string
	switch s.path {
	case reqcommon.PathResponses:
		frames = u.responses(pick(r, "completed", "completed", "incomplete", "failed"))
		errorFrame = event("error", `{"type":"error","sequence_number":2,"code":"server_error","message":"broken","param":null}`)
	case reqcommon.PathMessages:
		frames = u.messages()
		errorFrame = event("error", `{"type":"error","error":{"type":"`+pick(r, "api_error", "overloaded_error", "rate_limit_error")+`","message":"broken"}}`)
	default:
		frames = u.openAI(s.path == reqcommon.PathChatCompletions)
		errorFrame = fmt.Sprintf("data: {\"error\":{\"message\":\"broken\",\"type\":\"InternalServerError\",\"param\":null,\"code\":%d}}\n\n", pick(r, 400, 429, 500, 503))
	}

	shape := pick(r, "whole", "whole", "whole", "error_then_rest", "error_then_end")
	if shape != "whole" {
		s.interrupted = true
		at := 1 + r.IntN(len(frames)-1)
		rest := frames[at:]
		if shape == "error_then_end" {
			rest = nil
		}
		frames = slices.Concat(frames[:at], []string{errorFrame}, rest)
	}
	newline := pick(r, "lf", "lf", "lf", "crlf")
	if newline == "crlf" {
		for i, frame := range frames {
			frames[i] = strings.ReplaceAll(frame, "\n", "\r\n")
		}
	}
	end := pick(r, "blank_line", "blank_line", "blank_line", "no_newline")
	if end == "no_newline" {
		last := len(frames) - 1
		frames[last] = strings.TrimRight(frames[last], "\r\n")
	}
	cut := pick(r, "one_write", "one_write_per_frame", "random_cuts")
	switch body := strings.Join(frames, ""); cut {
	case "one_write":
		s.writes = []string{body}
	case "one_write_per_frame":
		s.writes = frames
	case "random_cuts":
		for len(body) > 0 {
			n := min(len(body), 1+r.IntN(max(len(body)/4, 40)))
			s.writes = append(s.writes, body[:n])
			body = body[n:]
		}
	}
	s.about = fmt.Sprintf("%s, usage %s (prompt %d, cached %d, output %d), %s, frame of %d bytes, %s, %s, %s",
		s.path, u.when, u.prompt, u.cached, len(u.texts), shape, size, newline, end, cut)
	return s
}

func pick[T any](r *rand.Rand, of ...T) T { return of[r.IntN(len(of))] }

func event(name, data string) string { return "event: " + name + "\ndata: " + data + "\n\n" }

// usageFrames builds the frames of a stream with one output token per text.
type usageFrames struct {
	prompt int
	cached int    // -1 leaves the cached tokens out
	when   string // which frames carry usage
	texts  []string
}

func (u usageFrames) openAI(chat bool) []string {
	object, field := "text_completion", `"text":"%s"`
	if chat {
		object, field = "chat.completion.chunk", `"delta":{"content":"%s"}`
	}
	usage := func(tokens int) string {
		details := ""
		if u.cached >= 0 {
			details = fmt.Sprintf(`,"prompt_tokens_details":{"cached_tokens":%d}`, u.cached)
		}
		return fmt.Sprintf(`,"usage":{"prompt_tokens":%d,"completion_tokens":%d,"total_tokens":%d%s}`, u.prompt, tokens, u.prompt+tokens, details)
	}
	frame := func(choices, usage string) string {
		return `data: {"id":"c","object":"` + object + `","created":1,"model":"m","choices":[` + choices + `]` + usage + "}\n\n"
	}
	choice := func(text, finish string) string {
		return fmt.Sprintf(`{"index":0,`+field+`,"finish_reason":%s}`, text, finish)
	}
	var frames []string
	for i, text := range u.texts {
		reported := ""
		switch u.when {
		case "in_every_chunk":
			reported = usage(i + 1)
		case "null_until_the_end":
			reported = `,"usage":null`
		}
		frames = append(frames, frame(choice(text, "null"), reported))
	}
	frames = append(frames, frame(choice("", `"stop"`), ""))
	if u.when == "at_the_end" || u.when == "null_until_the_end" {
		frames = append(frames, frame("", usage(len(u.texts))))
	}
	return append(frames, "data: [DONE]\n\n")
}

func (u usageFrames) responses(status string) []string {
	frames := []string{
		event("response.created", `{"type":"response.created","sequence_number":0,"response":{"id":"r","object":"response","created_at":1,"status":"in_progress","model":"m","output":[]}}`),
		event("response.output_item.added", `{"type":"response.output_item.added","sequence_number":1,"output_index":0,"item":{"id":"i","type":"message","role":"assistant","status":"in_progress","content":[]}}`),
	}
	for i, text := range u.texts {
		frames = append(frames, event("response.output_text.delta", fmt.Sprintf(`{"type":"response.output_text.delta","sequence_number":%d,"item_id":"i","output_index":0,"content_index":0,"delta":"%s"}`, i+2, text)))
	}
	suffix := ""
	if status == "failed" {
		suffix = `,"error":{"code":"server_error","message":"broken"}`
	}
	if u.when != "never" {
		details := ""
		if u.cached >= 0 {
			details = fmt.Sprintf(`,"input_tokens_details":{"cached_tokens":%d}`, u.cached)
		}
		suffix += fmt.Sprintf(`,"usage":{"input_tokens":%d%s,"output_tokens":%d,"total_tokens":%d}`, u.prompt, details, len(u.texts), u.prompt+len(u.texts))
	}
	return append(frames, event("response."+status, `{"type":"response.`+status+`","sequence_number":99,"response":{"id":"r","object":"response","created_at":1,"status":"`+status+`","model":"m","output":[{"id":"i","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"tok","annotations":[]}]}]`+suffix+`}}`))
}

func (u usageFrames) messages() []string {
	input := fmt.Sprintf(`"input_tokens":%d`, u.prompt)
	if u.cached >= 0 {
		input = fmt.Sprintf(`"input_tokens":%d,"cache_read_input_tokens":%d`, u.prompt-u.cached, u.cached)
	}
	frames := []string{
		event("message_start", `{"type":"message_start","message":{"id":"m","type":"message","role":"assistant","content":[],"model":"m","stop_reason":null,"stop_sequence":null,"usage":{`+input+`,"output_tokens":0}}}`),
		event("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`),
	}
	for _, text := range u.texts {
		frames = append(frames, event("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"`+text+`"}}`))
	}
	usage := ""
	if u.when != "never" {
		usage = fmt.Sprintf(`,"usage":{"output_tokens":%d}`, len(u.texts))
	}
	return append(frames,
		event("content_block_stop", `{"type":"content_block_stop","index":0}`),
		event("message_delta", `{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null}`+usage+`}`),
		event("message_stop", `{"type":"message_stop"}`))
}

// eppSeries returns the llm_d_epp_* counters and histograms of the requests to
// benchModelName: the value of a counter, the sample count of a histogram, and
// the sum of a histogram that does not measure time. streaming_itl is left out,
// because its samples depend on how the bytes are cut into chunks.
func eppSeries(t require.TestingT) map[string]float64 {
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	series := map[string]float64{}
	for _, family := range families {
		name, ok := strings.CutPrefix(family.GetName(), "llm_d_epp_")
		if !ok || strings.Contains(name, "streaming_itl") {
			continue
		}
		for _, metric := range family.GetMetric() {
			labels := make([]string, len(metric.GetLabel()))
			for i, label := range metric.GetLabel() {
				labels[i] = label.GetName() + "=" + label.GetValue()
			}
			if !slices.Contains(labels, "model_name="+benchModelName) {
				continue
			}
			key := name + "{" + strings.Join(labels, ",") + "}"
			switch {
			case metric.GetCounter() != nil:
				series[key] = metric.GetCounter().GetValue()
			case metric.GetHistogram() != nil:
				series[key+" count"] = float64(metric.GetHistogram().GetSampleCount())
				if !strings.HasSuffix(name, "_seconds") {
					series[key+" sum"] = metric.GetHistogram().GetSampleSum()
				}
			}
		}
	}
	return series
}

// deleteHistograms leaves only the counters of eppSeries in series.
func deleteHistograms(series map[string]float64) {
	maps.DeleteFunc(series, func(key string, _ float64) bool { return !strings.HasSuffix(key, "}") })
}

func diffSeries(extProc, linked map[string]float64) []string {
	keys := maps.Clone(extProc)
	maps.Copy(keys, linked)
	var diff []string
	for _, key := range slices.Sorted(maps.Keys(keys)) {
		if extProc[key] != linked[key] {
			diff = append(diff, fmt.Sprintf("%s: ext_proc %v, linked %v", key, extProc[key], linked[key]))
		}
	}
	return diff
}

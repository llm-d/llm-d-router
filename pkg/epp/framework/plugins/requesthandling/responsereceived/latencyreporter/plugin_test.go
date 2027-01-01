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

package latencyreporter

import (
	"context"
	"encoding/json"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/disagg"
)

const testConfig = `{"promptBuckets": [1024, 8192]}`

func newTestPlugin(t *testing.T, raw string) *Plugin {
	t.Helper()
	got, err := PluginFactory("latency", fwkplugin.StrictDecoder(json.RawMessage(raw)), nil)
	require.NoError(t, err)
	return got.(*Plugin)
}

type reqSpec struct {
	priority      int
	prompt        int
	completion    int
	ttft          time.Duration
	decode        time.Duration
	streaming     bool
	status        string
	endStatus     string
	endGRPCStatus string
	cause         fwkrh.TerminationCause
	scheduling    *fwksched.SchedulingResult
}

func run(p *Plugin, id string, s reqSpec) {
	req := &fwksched.InferenceRequest{
		RequestID:        id,
		TargetModel:      "m",
		Headers:          map[string]string{},
		Objectives:       fwksched.RequestObjectives{Priority: s.priority},
		SchedulingResult: s.scheduling,
	}
	status := s.status
	if status == "" {
		status = "200"
	}
	p.ResponseHeader(context.Background(), req, &fwkrh.Response{Headers: map[string]string{":status": status}}, nil)

	received := time.Unix(1000, 0)
	cause := s.cause
	if cause == "" {
		cause = fwkrh.TerminationCauseNatural
	}
	resp := &fwkrh.Response{
		EndOfStream:         true,
		TerminationCause:    cause,
		ReceivedTimestamp:   received,
		FirstTokenTimestamp: received.Add(s.ttft),
		CompleteTimestamp:   received.Add(s.ttft + s.decode),
		Streaming:           s.streaming,
	}
	if s.endStatus != "" || s.endGRPCStatus != "" {
		resp.Headers = map[string]string{}
		if s.endStatus != "" {
			resp.Headers[":status"] = s.endStatus
		}
		if s.endGRPCStatus != "" {
			resp.Headers["grpc-status"] = s.endGRPCStatus
		}
	}
	resp.Usage.PromptTokens = s.prompt
	resp.Usage.CompletionTokens = s.completion
	p.ResponseBody(context.Background(), req, resp, nil)
}

func count(prio, bucket, path string, streaming bool, outcome string) float64 {
	return promtestutil.ToFloat64(latencyRequests.WithLabelValues(prio, bucket, path, strconv.FormatBool(streaming), outcome))
}

// histogram returns the sample count and sum of one histogram series.
func histogram(t *testing.T, vec *prometheus.HistogramVec, labels ...string) (uint64, float64) {
	t.Helper()
	m := &dto.Metric{}
	require.NoError(t, vec.WithLabelValues(labels...).(prometheus.Histogram).Write(m))
	return m.GetHistogram().GetSampleCount(), m.GetHistogram().GetSampleSum()
}

func TestFactory_InvalidConfig(t *testing.T) {
	cases := map[string]string{
		"unsorted buckets":  `{"promptBuckets":[8192,1024]}`,
		"dup buckets":       `{"promptBuckets":[1024,1024]}`,
		"nonpositive bound": `{"promptBuckets":[0,1024]}`,
		"unknown field":     `{"targets":[]}`,
	}
	for name, raw := range cases {
		t.Run(name, func(t *testing.T) {
			_, err := PluginFactory("latency", fwkplugin.StrictDecoder(json.RawMessage(raw)), nil)
			require.Error(t, err)
		})
	}
}

func TestFactory_NoParameters(t *testing.T) {
	got, err := PluginFactory("latency", nil, nil)
	require.NoError(t, err)
	p := got.(*Plugin)
	assert.Equal(t, "all", p.bucket(50000))
	assert.Equal(t, "", p.prefillProfile)
}

// An unset prefillProfileName follows the profile the scheduling result names; an
// explicit one still wins.
func TestPath_PrefillProfileNameResolution(t *testing.T) {
	result := func(prefill string) *fwksched.SchedulingResult {
		return &fwksched.SchedulingResult{
			PrefillProfileName: prefill,
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"decode":       {TargetEndpoints: []fwksched.Endpoint{nil}},
				"prefill-h200": {TargetEndpoints: []fwksched.Endpoint{nil}},
			},
		}
	}

	following := newTestPlugin(t, testConfig)
	assert.Equal(t, pathRemote, following.path(&fwksched.InferenceRequest{SchedulingResult: result("prefill-h200")}))
	assert.Equal(t, pathLocal, following.path(&fwksched.InferenceRequest{SchedulingResult: result("")}))

	pinned := newTestPlugin(t, `{"prefillProfileName": "decode"}`)
	assert.Equal(t, pathRemote, pinned.path(&fwksched.InferenceRequest{SchedulingResult: result("prefill-h200")}))
}

func TestBucketLabels(t *testing.T) {
	p := newTestPlugin(t, testConfig)
	assert.Equal(t, "le1024", p.bucket(0))
	assert.Equal(t, "le1024", p.bucket(1024))
	assert.Equal(t, "le8192", p.bucket(1025))
	assert.Equal(t, "gt8192", p.bucket(8193))
}

func TestOutcomeAndPath(t *testing.T) {
	p := newTestPlugin(t, testConfig)
	tests := []struct {
		name        string
		spec        reqSpec
		bucket      string
		path        string
		wantOutcome string
	}{
		{
			name:        "completed stream",
			spec:        reqSpec{prompt: 100, completion: 101, ttft: 200 * time.Millisecond, decode: 2 * time.Second, streaming: true},
			bucket:      "le1024",
			path:        pathLocal,
			wantOutcome: outcomeCompleted,
		},
		{
			name:        "long prompt lands in the top bucket",
			spec:        reqSpec{prompt: 20000, completion: 2, ttft: 3 * time.Second, streaming: true},
			bucket:      "gt8192",
			path:        pathLocal,
			wantOutcome: outcomeCompleted,
		},
		{
			name:        "server error is failed",
			spec:        reqSpec{prompt: 100, status: "503"},
			bucket:      "le1024",
			path:        pathLocal,
			wantOutcome: outcomeFailed,
		},
		{
			name:        "client error is failed",
			spec:        reqSpec{prompt: 100, status: "404"},
			bucket:      "le1024",
			path:        pathLocal,
			wantOutcome: outcomeFailed,
		},
		{
			name:        "2xx other than 200 is completed",
			spec:        reqSpec{prompt: 100, status: "202"},
			bucket:      "le1024",
			path:        pathLocal,
			wantOutcome: outcomeCompleted,
		},
		{
			name:        "streamed error event is failed",
			spec:        reqSpec{prompt: 100, ttft: 100 * time.Millisecond, streaming: true, endStatus: "500"},
			bucket:      "le1024",
			path:        pathLocal,
			wantOutcome: outcomeFailed,
		},
		{
			name:        "streamed success is completed",
			spec:        reqSpec{prompt: 100, ttft: 100 * time.Millisecond, streaming: true, endStatus: "200"},
			bucket:      "le1024",
			path:        pathLocal,
			wantOutcome: outcomeCompleted,
		},
		{
			name:        "padded_success_status",
			spec:        reqSpec{prompt: 100, status: " 200 "},
			bucket:      "le1024",
			path:        pathLocal,
			wantOutcome: outcomeCompleted,
		},
		{
			name:        "grpc_error_trailer_is_failed",
			spec:        reqSpec{prompt: 100, ttft: 100 * time.Millisecond, streaming: true, endStatus: "200", endGRPCStatus: "14", cause: fwkrh.TerminationCauseError},
			bucket:      "le1024",
			path:        pathLocal,
			wantOutcome: outcomeFailed,
		},
		{
			name:        "grpc_ok_trailer_is_completed",
			spec:        reqSpec{prompt: 100, ttft: 100 * time.Millisecond, streaming: true, endStatus: "200", endGRPCStatus: "0"},
			bucket:      "le1024",
			path:        pathLocal,
			wantOutcome: outcomeCompleted,
		},
		{
			name:        "client disconnect is cancelled",
			spec:        reqSpec{prompt: 100, cause: fwkrh.TerminationCauseClientDisconnect},
			bucket:      "le1024",
			path:        pathLocal,
			wantOutcome: outcomeCancelled,
		},
		{
			name:        "error status wins over a disconnect",
			spec:        reqSpec{prompt: 100, status: "500", cause: fwkrh.TerminationCauseClientDisconnect},
			bucket:      "le1024",
			path:        pathLocal,
			wantOutcome: outcomeFailed,
		},
		{
			name:        "eviction wins over the status",
			spec:        reqSpec{prompt: 100, status: "500", cause: fwkrh.TerminationCauseEvicted},
			bucket:      "le1024",
			path:        pathLocal,
			wantOutcome: outcomeEvicted,
		},
		{
			name:        "stream error is failed",
			spec:        reqSpec{prompt: 100, cause: fwkrh.TerminationCauseError},
			bucket:      "le1024",
			path:        pathLocal,
			wantOutcome: outcomeFailed,
		},
		{
			name: "remote prefill path",
			spec: reqSpec{prompt: 100, ttft: 100 * time.Millisecond, scheduling: &fwksched.SchedulingResult{ProfileResults: map[string]*fwksched.ProfileRunResult{
				"decode":  {TargetEndpoints: []fwksched.Endpoint{nil}},
				"prefill": {TargetEndpoints: []fwksched.Endpoint{nil}},
			}}},
			bucket:      "le1024",
			path:        pathRemote,
			wantOutcome: outcomeCompleted,
		},
		{
			name: "decode-only result is the local path",
			spec: reqSpec{prompt: 100, ttft: 100 * time.Millisecond, scheduling: &fwksched.SchedulingResult{ProfileResults: map[string]*fwksched.ProfileRunResult{
				"decode": {TargetEndpoints: []fwksched.Endpoint{nil}},
			}}},
			bucket:      "le1024",
			path:        pathLocal,
			wantOutcome: outcomeCompleted,
		},
	}
	for i, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			// A distinct priority per case keeps the counter series isolated.
			prio := 200 + i
			tc.spec.priority = prio
			before := count(strconv.Itoa(prio), tc.bucket, tc.path, tc.spec.streaming, tc.wantOutcome)
			run(p, "req-"+strconv.Itoa(prio), tc.spec)
			assert.Equal(t, before+1, count(strconv.Itoa(prio), tc.bucket, tc.path, tc.spec.streaming, tc.wantOutcome))
		})
	}
}

// A request the EPP answered itself was not dispatched, so no outcome counts it.
func TestAnsweredRequestIsNotCounted(t *testing.T) {
	p := newTestPlugin(t, `{}`)
	const prio = "350"
	outcomes := []string{outcomeCompleted, outcomeFailed, outcomeCancelled, outcomeEvicted}
	before := map[string]float64{}
	for _, o := range outcomes {
		before[o] = count(prio, "le1024", pathLocal, false, o)
	}
	run(p, "req-answered", reqSpec{priority: 350, prompt: 100, cause: fwkrh.TerminationCauseAnswered})
	for _, o := range outcomes {
		assert.InDelta(t, before[o], count(prio, "le1024", pathLocal, false, o), 1e-9, "outcome %q", o)
	}
}

type stubProfile struct{}

func (stubProfile) Run(context.Context, *fwksched.InferenceRequest, []fwksched.Endpoint) (*fwksched.ProfileRunResult, error) {
	return &fwksched.ProfileRunResult{}, nil
}

// disaggResult builds the real disagg profile handler and decider through their factories, as
// the EPP does from a config file, schedules a request through it, and returns what
// ProcessResults hands the request. Each picked profile gets a one-endpoint result, the way the
// scheduler records it.
func disaggResult(t *testing.T, deciderFactory fwkplugin.FactoryFunc) *fwksched.SchedulingResult {
	t.Helper()
	handle := fwkplugin.NewEppHandle(context.Background(), nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
	decider, err := deciderFactory("pd-decider", nil, handle)
	require.NoError(t, err)
	handle.AddPlugin("pd-decider", decider)
	raw, err := disagg.HandlerFactory("disagg", fwkplugin.StrictDecoder(json.RawMessage(`{"deciders":{"prefill":"pd-decider"}}`)), handle)
	require.NoError(t, err)
	handler := raw.(fwksched.ProfileHandler)

	profiles := map[string]fwksched.SchedulerProfile{"decode": stubProfile{}, "prefill": stubProfile{}}
	endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}, nil, fwkdl.NewAttributes())
	request := &fwksched.InferenceRequest{RequestID: "disagg"}

	results := map[string]*fwksched.ProfileRunResult{}
	for picked := handler.Pick(context.Background(), request, profiles, results); len(picked) > 0; picked = handler.Pick(context.Background(), request, profiles, results) {
		for name := range picked {
			results[name] = &fwksched.ProfileRunResult{TargetEndpoints: []fwksched.Endpoint{endpoint}}
		}
	}
	res, err := handler.ProcessResults(context.Background(), request, results)
	require.NoError(t, err)
	return res
}

// TestPathFromDisaggProfileHandler labels results produced by the real handler, so the test
// cannot pass on a result shape the handler never produces.
func TestPathFromDisaggProfileHandler(t *testing.T) {
	p := newTestPlugin(t, testConfig)

	tests := []struct {
		name    string
		decider fwkplugin.FactoryFunc
		want    string
	}{
		{name: "decider sends prefill to a prefill pod", decider: disagg.AlwaysDisaggPDDeciderPluginFactory, want: pathRemote},
		// With no parameters the prefix-based decider has nonCachedTokens 0 and always declines.
		{name: "decider declines remote prefill", decider: disagg.PrefixBasedPDDeciderPluginFactory, want: pathLocal},
	}
	for i, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			prio := 300 + i
			before := count(strconv.Itoa(prio), "le1024", tc.want, false, outcomeCompleted)
			run(p, "req-disagg-"+strconv.Itoa(prio), reqSpec{priority: prio, prompt: 100, ttft: time.Millisecond, scheduling: disaggResult(t, tc.decider)})
			assert.Equal(t, before+1, count(strconv.Itoa(prio), "le1024", tc.want, false, outcomeCompleted))
		})
	}
}

// TestLatencyObservations checks the recorded TTFT and TPOT values. A distinct priority keeps the
// histogram series isolated from other tests.
func TestLatencyObservations(t *testing.T) {
	p := newTestPlugin(t, testConfig)

	t.Run("streamed request records TTFT and mean TPOT", func(t *testing.T) {
		n0, s0 := histogram(t, latencyTTFT, "71", "le1024", pathLocal, "true")
		m0, u0 := histogram(t, latencyTPOT, "71", pathLocal)
		// 101 output tokens over 2s after the first token: TPOT = 2s / 100 = 20ms.
		run(p, "obs-stream", reqSpec{priority: 71, prompt: 100, completion: 101, ttft: 250 * time.Millisecond, decode: 2 * time.Second, streaming: true})
		n1, s1 := histogram(t, latencyTTFT, "71", "le1024", pathLocal, "true")
		m1, u1 := histogram(t, latencyTPOT, "71", pathLocal)
		assert.Equal(t, n0+1, n1)
		assert.InDelta(t, 0.25, s1-s0, 1e-9)
		assert.Equal(t, m0+1, m1)
		assert.InDelta(t, 0.02, u1-u0, 1e-9)
	})

	t.Run("non-streaming request records TTFT only", func(t *testing.T) {
		m0, _ := histogram(t, latencyTPOT, "72", pathLocal)
		n0, _ := histogram(t, latencyTTFT, "72", "le1024", pathLocal, "false")
		run(p, "obs-unary", reqSpec{priority: 72, prompt: 100, completion: 500, ttft: 300 * time.Millisecond, decode: 30 * time.Second})
		m1, _ := histogram(t, latencyTPOT, "72", pathLocal)
		n1, _ := histogram(t, latencyTTFT, "72", "le1024", pathLocal, "false")
		assert.Equal(t, n0+1, n1)
		assert.Equal(t, m0, m1)
	})

	t.Run("non-streaming request stays out of the streaming series", func(t *testing.T) {
		st0, _ := histogram(t, latencyTTFT, "75", "le1024", pathLocal, "true")
		un0, _ := histogram(t, latencyTTFT, "75", "le1024", pathLocal, "false")
		c0 := count("75", "le1024", pathLocal, false, outcomeCompleted)
		run(p, "obs-split", reqSpec{priority: 75, prompt: 100, completion: 500, ttft: 30 * time.Second})
		st1, _ := histogram(t, latencyTTFT, "75", "le1024", pathLocal, "true")
		un1, _ := histogram(t, latencyTTFT, "75", "le1024", pathLocal, "false")
		assert.Equal(t, st0, st1)
		assert.Equal(t, un0+1, un1)
		assert.Equal(t, c0+1, count("75", "le1024", pathLocal, false, outcomeCompleted))
	})

	t.Run("failed request records no latency", func(t *testing.T) {
		n0, _ := histogram(t, latencyTTFT, "73", "le1024", pathLocal, "false")
		run(p, "obs-failed", reqSpec{priority: 73, prompt: 100, ttft: 100 * time.Millisecond, status: "500"})
		n1, _ := histogram(t, latencyTTFT, "73", "le1024", pathLocal, "false")
		assert.Equal(t, n0, n1)
	})

	t.Run("cancelled request records no latency", func(t *testing.T) {
		n0, _ := histogram(t, latencyTTFT, "74", "le1024", pathLocal, "false")
		run(p, "obs-cancelled", reqSpec{priority: 74, prompt: 100, ttft: 100 * time.Millisecond, cause: fwkrh.TerminationCauseClientDisconnect})
		n1, _ := histogram(t, latencyTTFT, "74", "le1024", pathLocal, "false")
		assert.Equal(t, n0, n1)
	})

	t.Run("non-positive decode duration records TTFT only", func(t *testing.T) {
		n0, s0 := histogram(t, latencyTTFT, "76", "le1024", pathLocal, "true")
		m0, _ := histogram(t, latencyTPOT, "76", pathLocal)
		c0 := count("76", "le1024", pathLocal, true, outcomeCompleted)
		run(p, "obs-decode-neg", reqSpec{priority: 76, prompt: 100, completion: 10, ttft: 100 * time.Millisecond, decode: -50 * time.Millisecond, streaming: true})
		run(p, "obs-decode-zero", reqSpec{priority: 76, prompt: 100, completion: 10, ttft: 100 * time.Millisecond, decode: 0, streaming: true})
		n1, s1 := histogram(t, latencyTTFT, "76", "le1024", pathLocal, "true")
		m1, _ := histogram(t, latencyTPOT, "76", pathLocal)
		assert.Equal(t, n0+2, n1)
		assert.InDelta(t, 0.2, s1-s0, 1e-9)
		assert.Equal(t, m0, m1)
		assert.Equal(t, c0+2, count("76", "le1024", pathLocal, true, outcomeCompleted))
	})

	t.Run("non-positive TTFT duration records neither TTFT nor TPOT", func(t *testing.T) {
		n0, _ := histogram(t, latencyTTFT, "77", "le1024", pathLocal, "true")
		m0, _ := histogram(t, latencyTPOT, "77", pathLocal)
		c0 := count("77", "le1024", pathLocal, true, outcomeCompleted)
		run(p, "obs-ttft-neg", reqSpec{priority: 77, prompt: 100, completion: 10, ttft: -100 * time.Millisecond, decode: 200 * time.Millisecond, streaming: true})
		run(p, "obs-ttft-zero", reqSpec{priority: 77, prompt: 100, completion: 10, ttft: 0, decode: 200 * time.Millisecond, streaming: true})
		run(p, "obs-both-zero", reqSpec{priority: 77, prompt: 100, completion: 10, ttft: 0, decode: 0, streaming: true})
		n1, _ := histogram(t, latencyTTFT, "77", "le1024", pathLocal, "true")
		m1, _ := histogram(t, latencyTPOT, "77", pathLocal)
		assert.Equal(t, n0, n1)
		assert.Equal(t, m0, m1)
		assert.Equal(t, c0+3, count("77", "le1024", pathLocal, true, outcomeCompleted))
	})
}

func TestPriorityFilter(t *testing.T) {
	p := newTestPlugin(t, `{"priorities": [100]}`)

	before := count("10", "all", pathLocal, false, outcomeCompleted)
	run(p, "req-filtered", reqSpec{priority: 10, prompt: 100, ttft: time.Millisecond})
	assert.Equal(t, before, count("10", "all", pathLocal, false, outcomeCompleted), "an unlisted priority is not recorded")
	_, held := p.statuses.Load("req-filtered")
	assert.False(t, held, "per-request status is released at end of stream")

	before = count("100", "all", pathLocal, false, outcomeCompleted)
	run(p, "req-listed", reqSpec{priority: 100, prompt: 100, ttft: time.Millisecond})
	assert.Equal(t, before+1, count("100", "all", pathLocal, false, outcomeCompleted))
}

func TestNoPriorityFilterRecordsEveryPriority(t *testing.T) {
	p := newTestPlugin(t, testConfig)
	before := count("-5", "le1024", pathLocal, false, outcomeCompleted)
	run(p, "req-anyprio", reqSpec{priority: -5, prompt: 100, ttft: time.Millisecond})
	assert.Equal(t, before+1, count("-5", "le1024", pathLocal, false, outcomeCompleted))
}

func TestConsumes(t *testing.T) {
	defaults := map[string]string{
		tokenizer.TokenizedPromptDataKey.String(): tokenizer.PluginType,
	}
	factories := map[string]fwkplugin.FactoryFunc{
		tokenizer.PluginType: tokenizer.PluginFactory,
	}

	t.Run("no_prompt_buckets", func(t *testing.T) {
		got, err := PluginFactory("latency", nil, nil)
		require.NoError(t, err)
		consumer, ok := got.(fwkplugin.ConsumerPlugin)
		require.True(t, ok, "Plugin must implement ConsumerPlugin")
		assert.Equal(t, fwkplugin.DataDependencies{}, consumer.Consumes())

		handle := fwkplugin.NewEppHandle(t.Context(), nil)
		handle.AddPlugin(got.TypedName().Name, got)
		require.NoError(t, datalayer.CreateMissingDataProducers(t.Context(), defaults, factories, handle))
		assert.Nil(t, handle.Plugin(tokenizer.PluginType))
		_, err = datalayer.ValidateAndOrderDataDependencies(handle.GetAllPlugins())
		require.NoError(t, err)
	})

	t.Run("with_prompt_buckets", func(t *testing.T) {
		p := newTestPlugin(t, testConfig)
		var plg fwkplugin.Plugin = p
		consumer, ok := plg.(fwkplugin.ConsumerPlugin)
		require.True(t, ok, "Plugin must implement ConsumerPlugin")
		assert.Equal(t, fwkplugin.DataDependencies{
			Required: map[fwkplugin.DataKey]any{
				tokenizer.TokenizedPromptDataKey: fwkrequest.TokenizedRequest{},
			},
		}, consumer.Consumes())

		handle := fwkplugin.NewEppHandle(t.Context(), nil)
		handle.AddPlugin(p.TypedName().Name, p)
		require.NoError(t, datalayer.CreateMissingDataProducers(t.Context(), defaults, factories, handle))
		tokPlugin := handle.Plugin(tokenizer.PluginType)
		require.NotNil(t, tokPlugin, "default token-producer should be auto-created")
		_, err := datalayer.ValidateAndOrderDataDependencies(handle.GetAllPlugins())
		require.NoError(t, err)

		producer := tokPlugin.(fwkrh.DataProducer)
		req := &fwksched.InferenceRequest{
			RequestID:   "req-tokenized-fallback",
			TargetModel: "m",
			Headers:     map[string]string{},
			Objectives:  fwksched.RequestObjectives{Priority: 401},
			Body: &fwkrequest.InferenceRequestBody{
				ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: strings.Repeat("abcd", 2000)}}}),
				Payload:         fwkrequest.PayloadMap{},
			},
		}
		require.NoError(t, producer.Produce(t.Context(), req, nil))
		require.NotNil(t, req.Body.TokenizedRequest)
		require.Greater(t, req.Body.TokenizedRequest.TokenCount(), 1024)

		before := count("401", "le8192", pathLocal, true, outcomeCancelled)
		p.ResponseHeader(t.Context(), req, &fwkrh.Response{Headers: map[string]string{":status": "200"}}, nil)
		p.ResponseBody(t.Context(), req, &fwkrh.Response{
			EndOfStream:      true,
			TerminationCause: fwkrh.TerminationCauseClientDisconnect,
			Streaming:        true,
		}, nil)
		assert.Equal(t, before+1, count("401", "le8192", pathLocal, true, outcomeCancelled))
	})
}

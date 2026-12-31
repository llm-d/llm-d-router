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
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/single"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/capture"
)

func captureTestEndpoint(name string) fwksched.Endpoint {
	return fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		ID: types.NamespacedName{Namespace: "ns", Name: name},
	}, nil, fwkdl.NewAttributes())
}

// captureTestRequest returns a request whose prompt has numTokens tokens.
func captureTestRequest(numTokens int) *fwksched.InferenceRequest {
	tokens := make([]uint32, numTokens)
	for i := range tokens {
		tokens[i] = uint32(i)
	}
	return &fwksched.InferenceRequest{
		RequestID:   "request-1",
		TargetModel: "model",
		Headers:     map[string]string{},
		Body: &fwkrequest.InferenceRequestBody{
			Model:            "model",
			TokenizedRequest: fwkrequest.NewTokenizedRequest([][]uint32{tokens}),
		},
	}
}

func singleProfileResult(picked fwksched.Endpoint, candidates ...fwksched.Endpoint) *fwksched.SchedulingResult {
	scored := make([]fwksched.ScoredEndpoint, len(candidates))
	for i, candidate := range candidates {
		scored[i] = fwksched.ScoredEndpoint{Endpoint: candidate, Score: 0.5}
	}
	return &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{picked}, ScoredCandidates: scored},
		},
	}
}

// sendCaptured sends request through a director that schedules with scheduler
// and samples into recorder. The caller ends the response.
func sendCaptured(t *testing.T, recorder *capture.Recorder, scheduler Scheduler,
	request *fwksched.InferenceRequest) (*Director, context.Context, *RequestContext) {
	t.Helper()
	director, ctx := newSinglePodDirectorWith(t, scheduler, NewConfig())
	director.SetCaptureRecorder(recorder)
	reqCtx, err := director.HandleRequest(ctx, &RequestContext{
		Request:  &Request{ID: request.RequestID, Headers: request.Headers},
		Response: &Response{Headers: map[string]string{}},
	}, request.Body)
	require.NoError(t, err)
	return director, ctx, reqCtx
}

// captureRequest sends request as sendCaptured does and ends its response with
// usage.
func captureRequest(t *testing.T, recorder *capture.Recorder, scheduler Scheduler,
	request *fwksched.InferenceRequest, usage fwkrequest.Usage) {
	t.Helper()
	director, ctx, reqCtx := sendCaptured(t, recorder, scheduler, request)
	reqCtx.Usage = usage
	director.HandleResponseBody(ctx, reqCtx, true)
	require.Nil(t, reqCtx.Capture)
}

// readCapture reads a stopped capture's NDJSON.
func readCapture(t *testing.T, session *capture.Session) ([]byte, []capture.Record) {
	t.Helper()
	var out bytes.Buffer
	require.NoError(t, session.WriteRecords(t.Context(), &out))
	var records []capture.Record
	scanner := bufio.NewScanner(bytes.NewReader(out.Bytes()))
	for scanner.Scan() {
		var record capture.Record
		require.NoError(t, json.Unmarshal(scanner.Bytes(), &record))
		records = append(records, record)
	}
	require.NoError(t, scanner.Err())
	return out.Bytes(), records
}

func TestHandleRequest_CapturesEachProfile(t *testing.T) {
	var recorder capture.Recorder
	session, err := recorder.Start(capture.Config{BlockSize: 16})
	require.NoError(t, err)

	// 40 tokens in blocks of 16: the third block is partial.
	request := captureTestRequest(40)
	decodeA, decodeB, prefill := captureTestEndpoint("decode-a"), captureTestEndpoint("decode-b"), captureTestEndpoint("prefill-a")
	decodeA.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(2, 3, 16))
	result := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		PrefillProfileName: "prefill",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"decode": {
				TargetEndpoints: []fwksched.Endpoint{decodeA},
				ScoredCandidates: []fwksched.ScoredEndpoint{
					{Endpoint: decodeB, Score: 0.2},
					{Endpoint: decodeA, Score: 0.9},
				},
			},
			"prefill": {
				TargetEndpoints:  []fwksched.Endpoint{prefill},
				ScoredCandidates: []fwksched.ScoredEndpoint{{Endpoint: prefill, Score: 1}},
			},
		},
	}

	captureRequest(t, &recorder, &mockScheduler{scheduleResults: result}, request,
		fwkrequest.Usage{PromptTokens: 40, PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 32}})
	recorder.Stop()

	_, records := readCapture(t, session)
	perPrompt := prefixhash.GetBlockHashes(t.Context(), request, 16, math.MaxInt)
	require.Len(t, perPrompt, 1)
	require.Len(t, perPrompt[0], 3)
	wantHashes := make([]uint64, len(perPrompt[0]))
	for i, h := range perPrompt[0] {
		wantHashes[i] = uint64(h)
	}

	require.Len(t, records, 2)
	decode, prefillRecord := records[0], records[1]
	require.Equal(t, capture.SchemaVersion, decode.SchemaVersion)
	require.Equal(t, "request-1", decode.RequestID)
	require.Equal(t, "decode", decode.Profile)
	require.Equal(t, []string{"ns/decode-a", "ns/decode-b"}, decode.Candidates)
	require.Equal(t, "ns/decode-a", decode.Endpoint)
	require.Equal(t, capture.HashSchemePrefixHash, decode.HashScheme)
	require.Equal(t, 16, decode.BlockSize)
	require.Equal(t, wantHashes, decode.BlockHashes)
	require.Equal(t, ptr.To(32), decode.PredictedCachedTokens)
	require.Nil(t, decode.EngineCachedTokens)

	require.Equal(t, "prefill", prefillRecord.Profile)
	require.Equal(t, []string{"ns/prefill-a"}, prefillRecord.Candidates)
	require.Equal(t, "ns/prefill-a", prefillRecord.Endpoint)
	require.Equal(t, wantHashes, prefillRecord.BlockHashes)
	require.Nil(t, prefillRecord.PredictedCachedTokens)
	require.Equal(t, ptr.To(32), prefillRecord.EngineCachedTokens)
}

func TestHandleRequest_CapturesPredictionBoundedByPrompt(t *testing.T) {
	var recorder capture.Recorder
	session, err := recorder.Start(capture.Config{BlockSize: 16})
	require.NoError(t, err)

	// Three blocks match, but the last holds eight of the prompt's 40 tokens.
	request := captureTestRequest(40)
	endpoint := captureTestEndpoint("pod-a")
	endpoint.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(3, 3, 16))
	captureRequest(t, &recorder, &mockScheduler{scheduleResults: singleProfileResult(endpoint, endpoint)}, request, fwkrequest.Usage{})
	recorder.Stop()

	_, records := readCapture(t, session)
	require.Len(t, records, 1)
	require.Equal(t, ptr.To(40), records[0].PredictedCachedTokens)
	require.Nil(t, records[0].EngineCachedTokens)
}

// Every configured prefix producer publishes its own match. The capture reads
// the default producer's, or that of the producer it was started with.
func TestHandleRequest_CapturesPredictionOfOneProducer(t *testing.T) {
	for _, tt := range []struct {
		name     string
		producer string
		want     *int
	}{
		{"default_producer", "", ptr.To(16)},
		{"named_producer", "precise-prefix-cache-producer", ptr.To(32)},
		{"unknown_producer", "other", nil},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var recorder capture.Recorder
			session, err := recorder.Start(capture.Config{BlockSize: 16, PrefixProducer: tt.producer})
			require.NoError(t, err)

			endpoint := captureTestEndpoint("pod-a")
			// The last one's key sorts first.
			for i, producer := range []string{"approx-prefix-cache-producer", "precise-prefix-cache-producer", "a-burst"} {
				endpoint.Put(attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(producer),
					attrprefix.NewPrefixCacheMatchInfo(i+1, 3, 16))
			}
			captureRequest(t, &recorder, &mockScheduler{scheduleResults: singleProfileResult(endpoint, endpoint)},
				captureTestRequest(48), fwkrequest.Usage{})
			recorder.Stop()

			_, records := readCapture(t, session)
			require.Len(t, records, 1)
			require.Equal(t, tt.want, records[0].PredictedCachedTokens)
		})
	}
}

// ttftProducer is a latency producer that predicts the same TTFT for every
// endpoint.
type ttftProducer struct {
	name   string
	ttftMs float64
}

func (p ttftProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "ttft-producer", Name: p.name}
}

func (p ttftProducer) key() fwkplugin.DataKey {
	return attrlatency.LatencyPredictionInfoDataKey.WithNonEmptyProducerName(p.name)
}

func (p ttftProducer) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{p.key(): attrlatency.LatencyPredictionInfo{}}
}

func (p ttftProducer) Consumes() fwkplugin.DataDependencies { return fwkplugin.DataDependencies{} }

func (p ttftProducer) Produce(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) error {
	for _, endpoint := range endpoints {
		endpoint.Put(p.key(), ttftInfo(p.ttftMs))
	}
	return nil
}

func ttftInfo(ttftMs float64) *attrlatency.LatencyPredictionInfo {
	return attrlatency.NewLatencyPredictionInfo(true, true, 0, 0, ttftMs, 0, 0)
}

// TestHandleRequest_CapturesEstimatesOfProducersNoPluginReads runs a request
// through the director and a scheduler. No plugin consumes the producers'
// estimates, and the record still has both next to the measured TTFT.
func TestHandleRequest_CapturesEstimatesOfProducersNoPluginReads(t *testing.T) {
	scheduler := scheduling.NewSchedulerWithConfig(scheduling.NewSchedulerConfig(single.NewSingleProfileHandler(),
		map[string]fwksched.SchedulerProfile{
			"default": scheduling.NewSchedulerProfile().WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints)),
		}))
	director, ctx := newSinglePodDirectorWith(t, scheduler, NewConfig().WithDataProducerPlugins(
		ttftProducer{name: "model", ttftMs: 120}, ttftProducer{name: "steps", ttftMs: 80}))
	var recorder capture.Recorder
	session, err := recorder.Start(capture.Config{})
	require.NoError(t, err)
	director.SetCaptureRecorder(&recorder)

	body := []byte(`{"model":"m","prompt":"p","stream":true}`)
	reqCtx := &RequestContext{
		Request:  &Request{ID: "request-1", Headers: map[string]string{":path": "/v1/completions"}, RawBody: body},
		Response: &Response{Headers: map[string]string{":status": "200"}},
		Parser:   openai.NewOpenAIParser(),
	}
	parsed, err := reqCtx.Parser.ParseRequest(ctx, body, reqCtx.Request.Headers)
	require.NoError(t, err)
	_, err = director.HandleRequest(ctx, reqCtx, parsed.Body)
	require.NoError(t, err)
	reqCtx.ModelServerStreaming = true
	reqCtx.FirstTokenTimestamp = time.Now().Add(100 * time.Millisecond)
	director.HandleResponseBody(ctx, reqCtx, true)
	recorder.Stop()

	_, records := readCapture(t, session)
	require.Len(t, records, 1)
	require.Equal(t, "default/pod1-rank-0", records[0].Endpoint)
	require.Equal(t, map[string]float64{"model": 120, "steps": 80}, records[0].TTFTEstimatesMs)
	require.NotNil(t, records[0].TTFTMs)
	require.InDelta(t, reqCtx.FirstTokenTimestamp.Sub(records[0].Time).Seconds()*1000, *records[0].TTFTMs, 0.001)
}

func TestHandleResponseBody_CapturesTTFTOnPrefillRecord(t *testing.T) {
	var recorder capture.Recorder
	session, err := recorder.Start(capture.Config{})
	require.NoError(t, err)

	// The estimate for the prefill endpoint is the one the measured TTFT
	// belongs to, and prefill is not the primary profile.
	decode, prefill, other := captureTestEndpoint("decode"), captureTestEndpoint("prefill"), captureTestEndpoint("other")
	key := attrlatency.LatencyPredictionInfoDataKey
	prefill.Put(key, ttftInfo(250))
	other.Put(key, ttftInfo(10))
	// JSON has no NaN or infinity: the record keeps the estimates it can hold.
	prefill.Put(key.WithNonEmptyProducerName("inf"), ttftInfo(math.Inf(1)))
	prefill.Put(key.WithNonEmptyProducerName("nan"), ttftInfo(math.NaN()))
	result := singleProfileResult(decode, decode)
	result.PrefillProfileName = "prefill"
	result.ProfileResults["prefill"] = &fwksched.ProfileRunResult{
		TargetEndpoints:  []fwksched.Endpoint{prefill},
		ScoredCandidates: []fwksched.ScoredEndpoint{{Endpoint: other}, {Endpoint: prefill}},
	}

	director, ctx, reqCtx := sendCaptured(t, &recorder, &mockScheduler{scheduleResults: result}, captureTestRequest(16))
	reqCtx.ModelServerStreaming = true
	reqCtx.FirstTokenTimestamp = time.Now().Add(time.Second)
	director.HandleResponseBody(ctx, reqCtx, true)
	recorder.Stop()

	_, records := readCapture(t, session)
	require.Len(t, records, 2)
	require.Equal(t, "default", records[0].Profile)
	require.Nil(t, records[0].TTFTEstimatesMs)
	require.Nil(t, records[0].TTFTMs)
	require.Equal(t, "prefill", records[1].Profile)
	require.Equal(t, map[string]float64{"predicted-latency-producer": 250}, records[1].TTFTEstimatesMs)
	require.NotNil(t, records[1].TTFTMs)
}

func TestHandleResponseBody_CapturesTTFTOfStreamedSuccess(t *testing.T) {
	for _, tc := range []struct {
		name        string
		whole       bool // sent whole rather than streamed
		empty       bool // ended before its first bytes
		status      string
		streamError int
		grpcStatus  string
		cause       fwkrh.TerminationCause
		wantTTFT    bool
	}{
		{name: "streamed", status: "200", wantTTFT: true},
		{name: "grpc_stream", status: "200", grpcStatus: "0", wantTTFT: true},
		{name: "cut_off_after_first_token", status: "200", cause: fwkrh.TerminationCauseClientDisconnect, wantTTFT: true},
		{name: "cut_off_before_first_token", status: "200", empty: true, cause: fwkrh.TerminationCauseClientDisconnect},
		{name: "sent_whole", status: "200", whole: true},
		{name: "error_status", status: "503"},
		{name: "error_event_in_stream", status: "200", streamError: 400},
		{name: "grpc_error_in_trailers", status: "200", grpcStatus: "13"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var recorder capture.Recorder
			session, err := recorder.Start(capture.Config{})
			require.NoError(t, err)
			endpoint := captureTestEndpoint("pod-a")

			director, ctx, reqCtx := sendCaptured(t, &recorder, &mockScheduler{scheduleResults: singleProfileResult(endpoint, endpoint)},
				captureTestRequest(16))
			reqCtx.Response.Headers[":status"] = tc.status
			reqCtx.ResponseStreamErrorStatus = tc.streamError
			reqCtx.ResponseGRPCStatus = tc.grpcStatus
			reqCtx.TerminationCause = tc.cause
			reqCtx.ModelServerStreaming = !tc.whole
			if !tc.empty {
				reqCtx.FirstTokenTimestamp = time.Now().Add(time.Second)
			}
			director.HandleResponseBody(ctx, reqCtx, true)
			recorder.Stop()

			_, records := readCapture(t, session)
			require.Len(t, records, 1)
			require.Equal(t, tc.wantTTFT, records[0].TTFTMs != nil)
		})
	}
}

func TestHandleRequest_CapturesNoPromptHeadersOrSessionID(t *testing.T) {
	const (
		promptText = "summarize the kestrel quarterly numbers"
		sessionID  = "session-7f3a9c"
		authHeader = "Bearer sk-test-4c2d"
	)
	var recorder capture.Recorder
	session, err := recorder.Start(capture.Config{BlockSize: 16})
	require.NoError(t, err)

	request := captureTestRequest(32)
	request.Headers = map[string]string{"x-session-id": sessionID, "authorization": authHeader}
	request.Body.Completions = &fwkrequest.CompletionsRequest{
		Prompt: fwkrequest.Prompt{Raw: promptText, Strings: []string{promptText}},
	}
	endpoint := captureTestEndpoint("pod-a")
	endpoint.Put(attrlatency.LatencyPredictionInfoDataKey, ttftInfo(120))
	director, ctx, reqCtx := sendCaptured(t, &recorder, &mockScheduler{scheduleResults: singleProfileResult(endpoint, endpoint)}, request)
	reqCtx.Usage = fwkrequest.Usage{PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 4}}
	reqCtx.ModelServerStreaming = true
	reqCtx.FirstTokenTimestamp = time.Now().Add(time.Second)
	director.HandleResponseBody(ctx, reqCtx, true)
	recorder.Stop()

	raw, records := readCapture(t, session)
	require.Len(t, records, 1)
	require.Equal(t, ptr.To(4), records[0].EngineCachedTokens)
	for _, secret := range []string{promptText, "kestrel", sessionID, authHeader, "sk-test"} {
		require.NotContains(t, string(raw), secret)
	}
	// A record holds only these fields. A new field needs a privacy review,
	// then an entry here.
	var fields map[string]json.RawMessage
	require.NoError(t, json.Unmarshal(bytes.TrimSpace(raw), &fields))
	allowed := []string{
		"schemaVersion", "time", "requestID", "profile", "candidates", "endpoint",
		"hashScheme", "blockSize", "blockHashes", "predictedCachedTokens", "engineCachedTokens",
		"ttftEstimatesMs", "ttftMs",
	}
	for name := range fields {
		require.Contains(t, allowed, name)
	}
}

func TestCaptureDecision_WithoutCaptureAllocatesNothing(t *testing.T) {
	ctx := t.Context()
	request := captureTestRequest(16)
	endpoint := captureTestEndpoint("pod-a")
	result := singleProfileResult(endpoint, endpoint)
	for name, recorder := range map[string]*capture.Recorder{"disabled": nil, "idle": {}} {
		director := &Director{captureRecorder: recorder}
		allocs := testing.AllocsPerRun(100, func() {
			_ = director.captureDecision(ctx, request, result)
		})
		require.Zero(t, allocs, name)
	}
}

// BenchmarkCaptureDecision measures what the capture adds to a scheduling
// decision: with the capture endpoints disabled, enabled with no capture
// running, and with a capture at sample rate 1 recording a 2,048-token prompt
// picked from 16 candidates, its records written when the response ends.
//
// Run:
//
//	go test -run='^$' -bench=BenchmarkCaptureDecision -benchmem -count=10 \
//	    ./pkg/epp/requestcontrol/ | tee bench.out
//	benchstat bench.out
func BenchmarkCaptureDecision(b *testing.B) {
	ctx := context.Background()
	request := captureTestRequest(2048)
	candidates := make([]fwksched.Endpoint, 16)
	for i := range candidates {
		candidates[i] = captureTestEndpoint(fmt.Sprintf("pod-%02d", i))
		candidates[i].Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(i, 32, 64))
	}
	result := singleProfileResult(candidates[0], candidates...)

	for _, bc := range []struct {
		name     string
		recorder *capture.Recorder
	}{
		{name: "disabled"},
		{name: "idle", recorder: &capture.Recorder{}},
	} {
		director := &Director{captureRecorder: bc.recorder}
		b.Run(bc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				_ = director.captureDecision(ctx, request, result)
			}
		})
	}
	b.Run("rate_1", func(b *testing.B) {
		var recorder capture.Recorder
		defer recorder.Stop()
		director := &Director{captureRecorder: &recorder}
		b.ReportAllocs()
		for b.Loop() {
			pending := director.captureDecision(ctx, request, result)
			if pending == nil { // no capture yet, or the last one is full
				_, err := recorder.Start(capture.Config{})
				require.NoError(b, err)
				continue
			}
			pending.Finish(nil)
		}
	})
}

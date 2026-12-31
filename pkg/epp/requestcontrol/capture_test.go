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
	"slices"
	"testing"

	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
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

// captureRequest sends request through a director that schedules with scheduler
// and samples into recorder, and ends its response with usage.
func captureRequest(t *testing.T, recorder *capture.Recorder, scheduler Scheduler,
	request *fwksched.InferenceRequest, usage fwkrequest.Usage) {
	t.Helper()
	director, ctx := newSinglePodDirectorWith(t, scheduler, NewConfig())
	director.SetCaptureRecorder(recorder)
	reqCtx, err := director.HandleRequest(ctx, &RequestContext{
		Request:  &Request{ID: request.RequestID, Headers: request.Headers},
		Response: &Response{Headers: map[string]string{}},
	}, request.Body)
	require.NoError(t, err)
	reqCtx.Usage = usage
	director.HandleResponseBody(ctx, reqCtx, true)
	require.Nil(t, reqCtx.Capture)
}

// captureDecision samples a decision whose result is known, so that no
// scheduler runs in between.
func captureDecision(ctx context.Context, d *Director, request *fwksched.InferenceRequest, result *fwksched.SchedulingResult) *capture.Pending {
	_, sample := d.sampleDecision(ctx, request)
	return sample.hold(ctx, request, result)
}

// nameScorer scores endpoints by name and leaves out the ones it does not know.
type nameScorer struct {
	name   string
	scores map[string]float64
}

func (s nameScorer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "test-scorer", Name: s.name}
}

func (nameScorer) Category() fwksched.ScorerCategory { return fwksched.Balance }

func (s nameScorer) Score(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	out := map[fwksched.Endpoint]float64{}
	for _, endpoint := range endpoints {
		if score, ok := s.scores[endpoint.GetMetadata().ID.Name]; ok {
			out[endpoint] = score
		}
	}
	return out
}

// endpointsScheduler schedules every request over its own endpoints and keeps
// the result.
type endpointsScheduler struct {
	Scheduler
	endpoints []fwksched.Endpoint
	result    *fwksched.SchedulingResult
}

func (s *endpointsScheduler) Schedule(ctx context.Context, request *fwksched.InferenceRequest, _ []fwksched.Endpoint) (_ *fwksched.SchedulingResult, err error) {
	s.result, err = s.Scheduler.Schedule(ctx, request, s.endpoints)
	return s.result, err
}

func scoringTestScheduler(scorers ...*scheduling.WeightedScorer) *scheduling.Scheduler {
	return scheduling.NewSchedulerWithConfig(scheduling.NewSchedulerConfig(single.NewSingleProfileHandler(),
		map[string]fwksched.SchedulerProfile{
			"default": scheduling.NewSchedulerProfile().WithScorers(scorers...).WithPicker(maxscore.NewMaxScorePicker(1)),
		}))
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
	// mockScheduler reports no profile run to the collector.
	require.Empty(t, decode.Picker)
	require.Empty(t, decode.Scorers)

	require.Equal(t, "prefill", prefillRecord.Profile)
	require.Equal(t, []string{"ns/prefill-a"}, prefillRecord.Candidates)
	require.Equal(t, "ns/prefill-a", prefillRecord.Endpoint)
	require.Equal(t, wantHashes, prefillRecord.BlockHashes)
	require.Nil(t, prefillRecord.PredictedCachedTokens)
	require.Equal(t, ptr.To(32), prefillRecord.EngineCachedTokens)
}

// The scores in a record must add up to the scheduler's own weighted score of
// every candidate, or a replay re-picks from other numbers.
func TestHandleRequest_CapturesScoresOfEveryCandidate(t *testing.T) {
	var recorder capture.Recorder
	session, err := recorder.Start(capture.Config{})
	require.NoError(t, err)
	scheduler := &endpointsScheduler{
		Scheduler: scoringTestScheduler(
			scheduling.NewWeightedScorer(nameScorer{"affinity", map[string]float64{"pod-a": 0.25, "pod-b": 1.5, "pod-c": 0.75, "pod-d": math.Inf(1)}}, 2),
			scheduling.NewWeightedScorer(nameScorer{"queue", map[string]float64{"pod-a": 1, "pod-b": -1, "pod-d": math.NaN()}}, 0.5),
		),
		endpoints: []fwksched.Endpoint{captureTestEndpoint("pod-c"), captureTestEndpoint("pod-a"), captureTestEndpoint("pod-d"), captureTestEndpoint("pod-b")},
	}
	captureRequest(t, &recorder, scheduler, captureTestRequest(4), fwkrequest.Usage{})
	recorder.Stop()

	_, records := readCapture(t, session)
	require.Len(t, records, 1)
	record := records[0]
	require.Equal(t, maxscore.MaxScorePickerType, record.Picker)
	require.Equal(t, []capture.Scorer{{Name: "affinity/test-scorer", Weight: 2}, {Name: "queue/test-scorer", Weight: 0.5}}, record.Scorers)
	require.Equal(t, []string{"ns/pod-a", "ns/pod-b", "ns/pod-c", "ns/pod-d"}, record.Candidates)
	require.Equal(t, [][]float64{{0.25, 1}, {1.5, -1}, {0.75, 0}, {1, 0}}, record.Scores)

	for _, scored := range scheduler.result.ProfileResults["default"].ScoredCandidates {
		row := record.Scores[slices.Index(record.Candidates, endpointID(scored.Endpoint))]
		sum := 0.0
		for j, score := range row {
			sum += min(max(score, 0), 1) * record.Scorers[j].Weight
		}
		require.InDelta(t, scored.Score, sum, 1e-9, endpointID(scored.Endpoint))
	}
}

// rerunHandler picks its profiles twice and calls between before the second run.
type rerunHandler struct {
	fwksched.ProfileHandler
	between func()
	picks   int
}

func (h *rerunHandler) Pick(_ context.Context, _ *fwksched.InferenceRequest, profiles map[string]fwksched.SchedulerProfile,
	_ map[string]*fwksched.ProfileRunResult) map[string]fwksched.SchedulerProfile {
	h.picks++
	switch h.picks {
	case 1:
		return profiles
	case 2:
		h.between()
		return profiles
	default:
		return nil
	}
}

// The result of a profile that ran twice is that of the second run, so the
// record holds the scores of that run.
func TestHandleRequest_CapturesScoresOfTheLastRun(t *testing.T) {
	var recorder capture.Recorder
	session, err := recorder.Start(capture.Config{})
	require.NoError(t, err)
	scorer := nameScorer{"affinity", map[string]float64{"pod-a": 0.25}}
	handler := &rerunHandler{ProfileHandler: single.NewSingleProfileHandler(), between: func() { scorer.scores["pod-a"] = 0.75 }}
	scheduler := &endpointsScheduler{
		Scheduler: scheduling.NewSchedulerWithConfig(scheduling.NewSchedulerConfig(handler, map[string]fwksched.SchedulerProfile{
			"default": scheduling.NewSchedulerProfile().WithScorers(scheduling.NewWeightedScorer(scorer, 1)).WithPicker(maxscore.NewMaxScorePicker(1)),
		})),
		endpoints: []fwksched.Endpoint{captureTestEndpoint("pod-a")},
	}
	captureRequest(t, &recorder, scheduler, captureTestRequest(4), fwkrequest.Usage{})
	recorder.Stop()

	_, records := readCapture(t, session)
	require.Len(t, records, 1)
	require.Equal(t, [][]float64{{0.75}}, records[0].Scores)
}

func TestHandleRequest_CapturesPickerWithoutScorers(t *testing.T) {
	var recorder capture.Recorder
	session, err := recorder.Start(capture.Config{})
	require.NoError(t, err)
	scheduler := &endpointsScheduler{Scheduler: scoringTestScheduler(), endpoints: []fwksched.Endpoint{captureTestEndpoint("pod-a")}}
	captureRequest(t, &recorder, scheduler, captureTestRequest(4), fwkrequest.Usage{})
	recorder.Stop()

	_, records := readCapture(t, session)
	require.Len(t, records, 1)
	require.Equal(t, maxscore.MaxScorePickerType, records[0].Picker)
	require.Empty(t, records[0].Scorers)
	require.Empty(t, records[0].Scores)
}

// Decode picks the pod, prefill finds none, and the handler fails the attempt.
// Neither record names an endpoint, because the request went nowhere.
func TestHandleRequest_CapturesFailedAttempt(t *testing.T) {
	var recorder capture.Recorder
	session, err := recorder.Start(capture.Config{BlockSize: 16})
	require.NoError(t, err)
	profile := func(role fwksched.Filter) fwksched.SchedulerProfile {
		return scheduling.NewSchedulerProfile().WithFilters(role).WithPicker(maxscore.NewMaxScorePicker(1))
	}
	director, ctx := newSinglePodDirectorWith(t, scheduling.NewSchedulerWithConfig(scheduling.NewSchedulerConfig(single.NewSingleProfileHandler(),
		map[string]fwksched.SchedulerProfile{"decode": profile(bylabel.NewDecodeRole()), "prefill": profile(bylabel.NewPrefillRole())})), NewConfig())
	director.SetCaptureRecorder(&recorder)
	request := captureTestRequest(16)
	_, err = director.HandleRequest(ctx, &RequestContext{
		Request: &Request{ID: request.RequestID, Headers: request.Headers},
	}, request.Body)
	require.Error(t, err)
	recorder.Stop()

	require.Equal(t, int64(1), session.Status().Decisions)
	_, records := readCapture(t, session)
	require.Len(t, records, 2)
	for i, name := range []string{"decode", "prefill"} {
		require.Equal(t, name, records[i].Profile)
		require.Empty(t, records[i].Endpoint)
		require.Len(t, records[i].BlockHashes, 1)
	}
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
	captureRequest(t, &recorder, &mockScheduler{scheduleResults: singleProfileResult(endpoint, endpoint)}, request,
		fwkrequest.Usage{PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 4}})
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
		"scorers", "scores", "picker",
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
			_ = captureDecision(ctx, director, request, result)
		})
		require.Zero(t, allocs, name)
	}
}

// BenchmarkCaptureDecision measures what the capture adds to a scheduling
// decision with four scorers: with the capture endpoints disabled, enabled with
// no capture running, and with a capture at sample rate 1 recording a
// 2,048-token prompt, its records written when the response ends.
//
// Run:
//
//	go test -run='^$' -bench=BenchmarkCaptureDecision -benchmem -count=10 \
//	    ./pkg/epp/requestcontrol/ | tee bench.out
//	benchstat bench.out
func BenchmarkCaptureDecision(b *testing.B) {
	ctx := context.Background()
	request := captureTestRequest(2048)
	for _, pods := range []int{16, 128} {
		candidates := make([]fwksched.Endpoint, pods)
		scores := make(map[string]float64, pods)
		for i := range candidates {
			name := fmt.Sprintf("pod-%03d", i)
			candidates[i] = captureTestEndpoint(name)
			candidates[i].Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(i%32, 32, 64))
			scores[name] = float64(i) / float64(pods)
		}
		scorers := make([]*scheduling.WeightedScorer, 4)
		for i := range scorers {
			scorers[i] = scheduling.NewWeightedScorer(nameScorer{fmt.Sprintf("scorer-%d", i), scores}, 1)
		}
		scheduler := scoringTestScheduler(scorers...)
		decide := func(b *testing.B, director *Director) *capture.Pending {
			scheduleCtx, sample := director.sampleDecision(ctx, request)
			result, err := scheduler.Schedule(scheduleCtx, request, candidates)
			require.NoError(b, err)
			return sample.hold(ctx, request, result)
		}

		for _, bc := range []struct {
			name     string
			recorder *capture.Recorder
		}{
			{name: "disabled"},
			{name: "idle", recorder: &capture.Recorder{}},
		} {
			director := &Director{captureRecorder: bc.recorder}
			b.Run(fmt.Sprintf("%s/pods=%d", bc.name, pods), func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					_ = decide(b, director)
				}
			})
		}
		b.Run(fmt.Sprintf("rate_1/pods=%d", pods), func(b *testing.B) {
			var recorder capture.Recorder
			defer recorder.Stop()
			director := &Director{captureRecorder: &recorder}
			b.ReportAllocs()
			for b.Loop() {
				pending := decide(b, director)
				if pending == nil { // no capture yet, or the last one is full
					_, err := recorder.Start(capture.Config{})
					require.NoError(b, err)
					continue
				}
				pending.Finish(nil)
			}
		})
	}
}

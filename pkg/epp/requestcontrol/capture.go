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
	"maps"
	"math"
	"slices"
	"time"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/capture"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/decisionhistory"
)

// SetCaptureRecorder sets the recorder that samples scheduling decisions for
// the scheduling capture endpoints.
func (d *Director) SetCaptureRecorder(recorder *capture.Recorder) {
	d.captureRecorder = recorder
}

// decisionSample is a scheduling decision that the running capture records.
type decisionSample struct {
	session   *capture.Session
	collector *decisionhistory.Collector
}

// sampleDecision returns the context to schedule request with, and the sample
// that records the decision, or nil when no capture runs or the capture skips
// it. It samples before the scheduler runs, so that only sampled decisions pay
// for collecting the scores of every candidate.
func (d *Director) sampleDecision(ctx context.Context, request *fwksched.InferenceRequest) (context.Context, *decisionSample) {
	session := d.captureRecorder.Sample()
	if session == nil {
		return ctx, nil
	}
	collector := decisionhistory.NewCollector(request.RequestID, request.TargetModel)
	return decisionhistory.ContextWithCollector(ctx, collector), &decisionSample{session: session, collector: collector}
}

// hold returns the records of the sampled decision, to be written when the
// response ends, or nil on a nil sample.
func (s *decisionSample) hold(ctx context.Context, request *fwksched.InferenceRequest, result *fwksched.SchedulingResult) *capture.Pending {
	if s == nil {
		return nil
	}
	matchKey := attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(s.session.PrefixProducer())
	records := decisionRecords(ctx, request, result, s.collector.Profiles(), s.session.BlockSize(), matchKey, time.Now())
	return s.session.Hold(records, cachedTokensProfile(result))
}

// fail writes the records of a sampled decision that found no endpoint: one
// without an endpoint for each profile that ran. No response follows it.
func (s *decisionSample) fail(ctx context.Context, request *fwksched.InferenceRequest) {
	if s == nil {
		return
	}
	runs := map[string]*fwksched.ProfileRunResult{}
	for _, run := range s.collector.Profiles() {
		runs[run.Profile] = nil
	}
	s.hold(ctx, request, &fwksched.SchedulingResult{ProfileResults: runs}).Finish(nil)
}

// cachedTokensProfile names the profile whose pick the response's cached
// tokens describe. When the request ran prefill, that is the prefill profile:
// decode's own count would include the blocks it received, so the response
// carries prefill's. Otherwise it is the primary profile.
func cachedTokensProfile(result *fwksched.SchedulingResult) string {
	if result.PrefillProfile().FirstEndpoint() != nil {
		return result.PrefillProfileName
	}
	return result.PrimaryProfileName
}

// decisionRecords returns one record per profile of result, in profile name
// order, with the scores from runs and the prefix match under matchKey as the
// prediction. A profile whose run failed has a record without an endpoint.
func decisionRecords(ctx context.Context, request *fwksched.InferenceRequest, result *fwksched.SchedulingResult,
	runs []decisionhistory.ProfileDecision, blockSize int, matchKey fwkplugin.DataKey, now time.Time) []capture.Record {
	hashes, promptTokens := captureBlockHashes(ctx, request, blockSize)
	names := slices.Sorted(maps.Keys(result.ProfileResults))
	records := make([]capture.Record, 0, len(names))
	for _, name := range names {
		record := capture.Record{
			SchemaVersion: capture.SchemaVersion,
			Time:          now,
			RequestID:     request.RequestID,
			Profile:       name,
			HashScheme:    capture.HashSchemePrefixHash,
			BlockSize:     blockSize,
			BlockHashes:   hashes,
		}
		if run := result.ProfileResults[name]; run != nil {
			record.Candidates = candidateIDs(run.ScoredCandidates)
			addScores(&record, runs)
			if picked := run.FirstEndpoint(); picked != nil {
				record.Endpoint = endpointID(picked)
				record.PredictedCachedTokens = predictedCachedTokens(picked, matchKey, promptTokens)
			}
		}
		records = append(records, record)
	}
	return records
}

// addScores adds the picker, the scorers and every candidate's scores to the
// record of a profile that has a result. A profile handler can run a profile
// more than once; its result is that of the last run.
func addScores(record *capture.Record, runs []decisionhistory.ProfileDecision) {
	i := len(runs) - 1
	for i >= 0 && runs[i].Profile != record.Profile {
		i--
	}
	if i < 0 {
		return
	}
	run := runs[i]
	record.Picker = run.Picker
	n := len(run.Scorers)
	if n == 0 {
		return
	}
	record.Scorers = make([]capture.Scorer, n)
	for j, scorer := range run.Scorers {
		name := fwkplugin.TypedName{Type: scorer.Type, Name: scorer.Name}.String()
		record.Scorers[j] = capture.Scorer{Name: name, Weight: scorer.Weight}
	}
	scores := make(map[string]map[string]float64, len(run.TopEndpoints))
	for _, endpoint := range run.TopEndpoints {
		scores[endpoint.Endpoint] = endpoint.ScorerScores
	}
	// The rows share one array.
	record.Scores = make([][]float64, len(record.Candidates))
	rows := make([]float64, n*len(record.Candidates))
	for c, candidate := range record.Candidates {
		row := rows[c*n : (c+1)*n]
		for j, scorer := range record.Scorers {
			row[j] = scores[candidate][scorer.Name]
		}
		record.Scores[c] = row
	}
}

// captureBlockHashes hashes the tokenized prompt in blocks of blockSize tokens
// and returns the hashes with the prompt's token count. The hashes are those
// the approximate prefix producer matches at the same block size. A request
// without tokens, or with more than one prompt, gets none: a record holds one
// prompt.
func captureBlockHashes(ctx context.Context, request *fwksched.InferenceRequest, blockSize int) ([]uint64, int) {
	perPrompt, promptTokens := prefixhash.GetBlockHashesWithPromptTokens(ctx, request, blockSize, math.MaxInt)
	if len(perPrompt) != 1 {
		return nil, 0
	}
	hashes := make([]uint64, len(perPrompt[0]))
	for i, h := range perPrompt[0] {
		hashes[i] = uint64(h)
	}
	return hashes, promptTokens[0]
}

// predictedCachedTokens returns the prefix, in tokens, that the match under
// matchKey says is cached on endpoint, bounded by the prompt's tokens when
// they are known, or nil when endpoint has no such match.
func predictedCachedTokens(endpoint fwksched.Endpoint, matchKey fwkplugin.DataKey, promptTokens int) *int {
	match, ok := fwkdl.ReadAttribute[*attrprefix.PrefixCacheMatchInfo](endpoint, matchKey)
	if !ok || match == nil {
		return nil
	}
	tokens := match.CachedBlockCount() * match.BlockSizeTokens()
	if promptTokens > 0 {
		tokens = min(tokens, promptTokens)
	}
	return &tokens
}

// candidateIDs returns the IDs of the endpoints the picker chose from, sorted.
func candidateIDs(scored []fwksched.ScoredEndpoint) []string {
	ids := make([]string, 0, len(scored))
	for _, candidate := range scored {
		if id := endpointID(candidate.Endpoint); id != "" {
			ids = append(ids, id)
		}
	}
	slices.Sort(ids)
	return ids
}

func endpointID(endpoint fwksched.Endpoint) string {
	if endpoint == nil {
		return ""
	}
	if metadata := endpoint.GetMetadata(); metadata != nil {
		return metadata.ID.String()
	}
	return ""
}

// engineCachedTokens returns the cached prompt tokens the response reported,
// or nil when it reported none.
func engineCachedTokens(usage fwkrequest.Usage) *int {
	if usage.PromptTokenDetails == nil {
		return nil
	}
	tokens := usage.PromptTokenDetails.CachedTokens
	return &tokens
}

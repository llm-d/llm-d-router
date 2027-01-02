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
)

// SetCaptureRecorder sets the recorder that samples scheduling decisions for
// the scheduling capture endpoints.
func (d *Director) SetCaptureRecorder(recorder *capture.Recorder) {
	d.captureRecorder = recorder
}

// captureDecision returns the records of a scheduling decision that the
// running capture samples, to be written when the response ends, or nil when
// no capture runs or the capture skips the decision.
func (d *Director) captureDecision(ctx context.Context, request *fwksched.InferenceRequest, result *fwksched.SchedulingResult) *capture.Pending {
	session := d.captureRecorder.Sample()
	if session == nil {
		return nil
	}
	matchKey := attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(session.PrefixProducer())
	records := decisionRecords(ctx, request, result, session.BlockSize(), matchKey, time.Now())
	return session.Hold(records, cachedTokensProfile(result))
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
// order, with the prefix match under matchKey as the prediction. A profile
// whose run failed has a record without an endpoint.
func decisionRecords(ctx context.Context, request *fwksched.InferenceRequest, result *fwksched.SchedulingResult,
	blockSize int, matchKey fwkplugin.DataKey, now time.Time) []capture.Record {
	hashes, promptTokens := captureBlockHashes(ctx, request, blockSize)
	names := slices.Sorted(maps.Keys(result.ProfileResults))
	records := make([]capture.Record, 0, len(names))
	for _, name := range names {
		record := capture.Record{
			SchemaVersion: capture.SchemaVersion,
			Time:          now,
			RequestID:     request.RequestID,
			Profile:       name,
			Filters:       removingFilters(request, name),
			HashScheme:    capture.HashSchemePrefixHash,
			BlockSize:     blockSize,
			BlockHashes:   hashes,
		}
		if run := result.ProfileResults[name]; run != nil {
			record.Candidates = candidateIDs(run.ScoredCandidates)
			if picked := run.FirstEndpoint(); picked != nil {
				record.Endpoint = endpointID(picked)
				record.PredictedCachedTokens = predictedCachedTokens(picked, matchKey, promptTokens)
			}
		}
		records = append(records, record)
	}
	return records
}

// removingFilters returns the filters of profile that removed endpoints, in the
// order they ran.
func removingFilters(request *fwksched.InferenceRequest, profile string) []capture.Filter {
	results, _ := fwksched.ReadRequestAttribute[[]fwksched.FilterResult](request, fwksched.FilterResultsKey(profile))
	var filters []capture.Filter
	for _, result := range results {
		if len(result.Removed) == 0 {
			continue
		}
		removed := make([]string, len(result.Removed))
		for i, id := range result.Removed {
			removed[i] = id.String()
		}
		slices.Sort(removed)
		filters = append(filters, capture.Filter{Name: result.Name, Removed: removed})
	}
	return filters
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

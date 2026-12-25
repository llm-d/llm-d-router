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

package tokenizer

import (
	"context"
	"errors"
	"fmt"
	"math"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// EstimatePrompt returns the TokenizedRequest Produce would attach to request,
// without attaching it. It serves callers that run before Produce, such as
// admission-time classification, and uses the same estimate configuration,
// x-llm-d-* request headers, and request-supplied token IDs that Produce uses.
//
// When maxTokens is positive, each prompt holds at most maxTokens token IDs and
// the bytes past the cap are not packed. counts holds each prompt's
// untruncated length. The returned TokenizedRequest never aliases a slice
// header of request.Body, though it may share token ID arrays with it.
//
// It returns an error when the plugin's backend is not the estimate backend,
// and a nil TokenizedRequest when Produce would attach none.
func (p *Plugin) EstimatePrompt(ctx context.Context, request *scheduling.InferenceRequest, maxTokens int) (*fwkrequest.TokenizedRequest, []int, error) {
	backend, ok := p.backend.(estimateBackend)
	if !ok {
		return nil, nil, fmt.Errorf("token-producer backend %q does not estimate", p.backendName)
	}
	if request == nil || request.Body == nil {
		return nil, nil, errors.New("request body is nil")
	}
	body := request.Body
	if body.RenderRequest || (body.Completions != nil && body.Completions.HasPromptEmbeds) {
		return nil, nil, nil
	}
	if body.TokenizedRequest != nil {
		tp, counts := truncatePrompts(body.TokenizedRequest, maxTokens)
		if tp.CacheSalt == "" {
			tp.CacheSalt = CacheSaltFromBody(body)
		}
		return tp, counts, nil
	}
	var tp *fwkrequest.TokenizedRequest
	var counts []int
	if arrays, _ := clientPromptTokenIDs(body); arrays != nil {
		tp, counts = truncatePrompts(fwkrequest.NewTokenizedRequest(arrays), maxTokens)
	} else {
		var err error
		tp, counts, err = backend.produceCapped(withMMMetadata(ctx, parseMMMetadataHeaders(request.Headers)), body, maxTokens)
		if err != nil && !errors.Is(err, errUnsupportedBody) {
			return nil, nil, err
		}
		if tp == nil || (tp.TokenCount() == 0 && !hasMultiModalFeatures(tp)) {
			return nil, nil, nil
		}
	}
	tp.CacheSalt = CacheSaltFromBody(body)
	return tp, counts, nil
}

// produceCapped is produce with each prompt holding at most maxTokens token
// IDs. counts holds each prompt's untruncated length. Bytes past the cap are
// never packed, and the kept IDs equal the leading IDs produce returns.
func (b estimateBackend) produceCapped(ctx context.Context, body *fwkrequest.InferenceRequestBody, maxTokens int) (*fwkrequest.TokenizedRequest, []int, error) {
	var counts []int
	// The packer multiplies the cap by BytesPerToken.
	b.maxTokens = min(maxTokens, math.MaxInt/fwkrequest.BytesPerToken)
	b.counts = &counts
	tp, err := b.produce(ctx, body)
	if err != nil || tp == nil {
		return nil, nil, err
	}
	// Token ID inputs pass through produce without being packed.
	if len(counts) != len(tp.Prompts) {
		capped, lengths := truncatePrompts(tp, maxTokens)
		return capped, lengths, nil
	}
	return tp, counts, nil
}

// truncatePrompts returns a copy of tr whose prompts hold at most maxTokens
// token IDs, sharing tr's ID arrays, and each prompt's untruncated length.
func truncatePrompts(tr *fwkrequest.TokenizedRequest, maxTokens int) (*fwkrequest.TokenizedRequest, []int) {
	out := *tr
	out.Prompts = make([]fwkrequest.PromptTokens, len(tr.Prompts))
	counts := make([]int, len(tr.Prompts))
	for i, p := range tr.Prompts {
		counts[i] = len(p.TokenIDs)
		if maxTokens > 0 && len(p.TokenIDs) > maxTokens {
			p.TokenIDs = p.TokenIDs[:maxTokens]
		}
		out.Prompts[i] = p
	}
	return &out, counts
}

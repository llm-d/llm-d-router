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

// Package disagg provides profile handler plugins for the epp.
package disagg

import (
	"context"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// deciderPlugin decides whether the disaggregated stage should run for the request.
type deciderPlugin interface {
	plugin.Plugin
	disaggregate(ctx context.Context, request *scheduling.InferenceRequest, endpoint scheduling.Endpoint) bool
}

// prefillPickDecider is implemented by PD deciders that also judge the endpoint
// the prefill profile picked, which is not known yet when disaggregate runs.
type prefillPickDecider interface {
	// acceptPrefillPick reports whether prefillEndpoint should prefill the
	// request. If not, decodeEndpoint prefills it.
	acceptPrefillPick(ctx context.Context, decodeEndpoint, prefillEndpoint scheduling.Endpoint) bool
}

// acceptPrefillPick asks decider about the prefill endpoint. A decider without
// an opinion on it accepts every pick.
func acceptPrefillPick(ctx context.Context, decider deciderPlugin, decodeEndpoint, prefillEndpoint scheduling.Endpoint) bool {
	d, ok := decider.(prefillPickDecider)
	return !ok || d.acceptPrefillPick(ctx, decodeEndpoint, prefillEndpoint)
}

// cachedMediaCounter is implemented by encode deciders that know which media items an
// endpoint has in its prefix cache.
type cachedMediaCounter interface {
	// cachedMediaItems returns how many media items of the request, from the first, the
	// endpoint has cached, and how many the request has.
	cachedMediaItems(request *scheduling.InferenceRequest, endpoint scheduling.Endpoint) (cached, total int)
}

// prefixMatchInfoConsumer is implemented by deciders that read PrefixCacheMatchInfo
// from endpoint attributes. The profile handler declares the decider's key in its own
// Consumes() so the data layer wires the producer the decider reads.
type prefixMatchInfoConsumer interface {
	prefixMatchInfoDataKey() plugin.DataKey
}

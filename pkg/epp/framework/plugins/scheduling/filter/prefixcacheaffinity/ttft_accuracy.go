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

package prefixcacheaffinity

import (
	"context"
	"maps"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// ttftEstimate is the TTFT the load gate estimated for one endpoint, and when.
type ttftEstimate struct {
	ttft time.Duration
	at   time.Time
}

// ttftEstimates holds a request's TTFT estimates by endpoint, stored on the
// request by Filter and read at the first response chunk.
type ttftEstimates map[fwkdl.ID]ttftEstimate

// recordingPlugin is the filter with recordTTFTAccuracy set. Only it and
// pairedRecordingPlugin implement ResponseBody, so a filter that does not
// record adds no per-chunk hook.
type recordingPlugin struct {
	*Plugin
}

// pairedRecordingPlugin is the filter with both p2pSourceProducerName and
// recordTTFTAccuracy set.
type pairedRecordingPlugin struct {
	*pairedPlugin
}

// Produces declares the TTFT estimates Filter stores on the request;
// ResponseBody reads them back.
func (p *recordingPlugin) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{p.ttftEstimatesDataKey: ttftEstimates(nil)}
}

func (p *recordingPlugin) ResponseBody(ctx context.Context, request *fwksched.InferenceRequest, response *fwkrh.Response, target *fwkdl.EndpointMetadata) {
	p.recordTTFTAccuracy(ctx, request, response, target)
}

// Produces declares the pairing outcome and the TTFT estimates.
func (p *pairedRecordingPlugin) Produces() map[fwkplugin.DataKey]any {
	produces := maps.Clone(p.pairedPlugin.Produces())
	produces[p.ttftEstimatesDataKey] = ttftEstimates(nil)
	return produces
}

func (p *pairedRecordingPlugin) ResponseBody(ctx context.Context, request *fwksched.InferenceRequest, response *fwkrh.Response, target *fwkdl.EndpointMetadata) {
	p.recordTTFTAccuracy(ctx, request, response, target)
}

// recordTTFTAccuracy records in the TTFT histograms, at the first response
// chunk, the stored estimate for the endpoint that served the request and the
// time since that estimate. A stream that ends at its first call with a cause
// other than natural carried no response (a not-observed route, or an error or
// disconnect before the first chunk) and is not recorded.
func (p *Plugin) recordTTFTAccuracy(_ context.Context, request *fwksched.InferenceRequest, response *fwkrh.Response, target *fwkdl.EndpointMetadata) {
	if request == nil || response == nil || target == nil || !response.StartOfStream {
		return
	}
	if response.EndOfStream && response.TerminationCause != fwkrh.TerminationCauseNatural {
		return
	}
	estimates, ok := fwksched.ReadRequestAttribute[ttftEstimates](request, p.ttftEstimatesDataKey)
	if !ok {
		return
	}
	if e, ok := estimates[target.ID]; ok {
		recordTTFT(p.typedName, request.TargetModel, e.ttft, time.Since(e.at))
	}
}

// storeTTFTEstimates stores estimates on the request, keeping the endpoints an
// earlier run of this instance for the same request stored, as a second
// scheduling profile does. For an endpoint in both, the later estimate is kept.
func (p *Plugin) storeTTFTEstimates(request *fwksched.InferenceRequest, estimates ttftEstimates) {
	if len(estimates) == 0 || request == nil {
		return
	}
	if prev, ok := fwksched.ReadRequestAttribute[ttftEstimates](request, p.ttftEstimatesDataKey); ok {
		for id, e := range prev {
			if _, seen := estimates[id]; !seen {
				estimates[id] = e
			}
		}
	}
	request.PutAttribute(p.ttftEstimatesDataKey, estimates)
}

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

package inflightload

import (
	"context"
	"strconv"

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

// latencyPredictionInfo builds the LatencyPredictionInfo published for an
// endpoint from the TTFT estimate (seconds) and the request's TTFT SLO in ms
// (0 when unset). Headroom is SLO - estimate; with no SLO header it is
// -estimate so latency-scorer ranks endpoints by lowest estimated TTFT. TPOT
// is reported as 0 with zero headroom and valid=true.
func (p *InFlightLoadProducer) latencyPredictionInfo(endpoint fwksched.Endpoint, seconds, ttftSLOMs float64) *attrlatency.LatencyPredictionInfo {
	ttftMs := seconds * 1000
	dispatched := int(p.requestTracker.get(endpoint.GetMetadata().ID.String()))
	return attrlatency.NewLatencyPredictionInfo(
		ttftMs < ttftSLOMs, true,
		ttftSLOMs-ttftMs, 0,
		ttftMs, 0,
		dispatched,
	)
}

// ttftSLOFromHeaders reads the request's TTFT SLO in ms from the
// x-llm-d-slo-ttft-ms header (or its deprecated x-slo-ttft-ms alias). Missing
// or invalid values return 0 (no SLO).
func ttftSLOFromHeaders(ctx context.Context, request *fwksched.InferenceRequest) float64 {
	v, ok := metadata.GetLowerCaseHeaderValue(request.Headers, metadata.TTFTSLOHeaderKey)
	if !ok {
		return 0
	}
	f, err := strconv.ParseFloat(v, 64)
	if err != nil || !metadata.IsFiniteFloat(f) || f < 0 {
		log.FromContext(ctx).V(logutil.DEBUG).Info("Ignoring invalid TTFT SLO header", "value", v)
		return 0
	}
	return f
}

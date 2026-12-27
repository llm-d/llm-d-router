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

package latency

import (
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	observerconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/latencyobserver/constants"
)

// The observer publishes its time-per-output-token curve once per load axis, so a
// consumer picks the coordinate it interpolates on. Both rest on the same
// observations; only the bucketing differs. Values are seconds per output token,
// measured as the decode span of a completed request over its token count.
var (
	// TPOTPercentilesByRequestsDataKey carries the curve bucketed by the requests
	// an endpoint has committed to.
	TPOTPercentilesByRequestsDataKey = plugin.NewDataKey("TPOTPercentilesByRequestsDataKey", observerconstants.LatencyObserverProducerType)

	// TPOTPercentilesByTokensDataKey carries the curve bucketed by the tokens an
	// endpoint has committed to, which tracks the KV cache the running requests
	// occupy rather than their count.
	TPOTPercentilesByTokensDataKey = plugin.NewDataKey("TPOTPercentilesByTokensDataKey", observerconstants.LatencyObserverProducerType)
)

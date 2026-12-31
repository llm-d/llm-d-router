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

package metrics

import (
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// DeferredQueueSizeKey holds the queued requests that wait on a KV transfer in
// progress. The core metrics extractor publishes it for engine configs with a
// deferredRequestsSpec.
const DeferredQueueSizeKey = "DeferredQueueSize"

var DeferredQueueSizeDataKey = ScalarMetricDataKey(DeferredQueueSizeKey)

// EffectiveWaitingQueueSizeKey holds the result of EffectiveWaitingQueueSize.
// The core metrics extractor publishes it once the waiting queue was scraped,
// for engine configs with and without a deferredRequestsSpec.
const EffectiveWaitingQueueSizeKey = "EffectiveWaitingQueueSize"

// EffectiveWaitingQueueSize returns the waiting queue less the
// DeferredQueueSize attribute. An endpoint without the attribute keeps the
// full waiting queue, and so does one with a count that is negative or above
// its waiting queue: such a count comes from series scraped out of step.
//
// A plugin that reads through a scoped endpoint gets the attribute only when
// its Consumes() lists DeferredQueueSizeDataKey.
func EffectiveWaitingQueueSize(waiting int, attrs fwkdl.AttributeMap) float64 {
	queued := float64(waiting)
	if deferred, ok := ReadScalarMetricValue(attrs, DeferredQueueSizeDataKey); ok && deferred >= 0 && float64(deferred) <= queued {
		queued -= float64(deferred)
	}
	return queued
}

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

package utilization

import (
	"math"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
)

// endpointThresholds returns the queue depth and KV cache thresholds of one endpoint.
func (d *Detector) endpointThresholds(attrs datalayer.AttributeMap) (queue float64, kv float64) {
	queue, kv = float64(d.config.QueueDepthThreshold), d.config.KVCacheUtilThreshold
	if d.config.QueueDepthThresholdAttribute != "" {
		queue = d.attributeThreshold(attrs, d.queueThresholdKey, d.config.QueueDepthThresholdAttribute, queue, math.MaxFloat64)
	}
	if d.config.KVCacheUtilThresholdAttribute != "" {
		kv = d.attributeThreshold(attrs, d.kvThresholdKey, d.config.KVCacheUtilThresholdAttribute, kv, 1.0)
	}
	return queue, kv
}

func (d *Detector) attributeThreshold(attrs datalayer.AttributeMap, key fwkplugin.DataKey, name string, fallback, maximum float64) float64 {
	if attrs != nil {
		if v, ok := attrmetrics.ReadScalarMetricValue(attrs, key); ok {
			value := float64(v)
			// An absent threshold must not remove overload protection.
			if value > 0 && value <= maximum && !math.IsInf(value, 1) {
				return value
			}
		}
	}
	if !d.loggedThresholdFallback.Load() && d.loggedThresholdFallback.CompareAndSwap(false, true) {
		d.logger.V(logutil.DEFAULT).Info("Endpoint threshold attribute is missing or invalid; using the detector threshold",
			"attribute", name, "threshold", fallback)
	}
	return fallback
}

func (d *Detector) routingLimitsFor(queue, kv float64) (qLimit, kvLimit float64) {
	return queueLimit(queue, d.config.Headroom), min(1.0, kv*(1.0+d.config.Headroom))
}

func (d *Detector) hasThresholdAttributes() bool {
	return d.config.QueueDepthThresholdAttribute != "" || d.config.KVCacheUtilThresholdAttribute != ""
}

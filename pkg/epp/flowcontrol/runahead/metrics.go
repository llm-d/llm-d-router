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

package runahead

import (
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// PrometheusObserver records run-ahead decisions into the llm_d_epp Prometheus metrics.
type PrometheusObserver struct {
	inferencePool string
	stage         string
}

var _ Observer = (*PrometheusObserver)(nil)

// NewPrometheusObserver returns an Observer bound to a single pool and stage label pair.
func NewPrometheusObserver(inferencePool, stage string) *PrometheusObserver {
	return &PrometheusObserver{
		inferencePool: inferencePool,
		stage:         stage,
	}
}

// Observe updates the run-ahead gauges and increments the adjustment counter on limit changes.
func (o *PrometheusObserver) Observe(decision Decision) {
	eppmetrics.RecordFlowControlRunAheadState(
		o.inferencePool,
		o.stage,
		decision.Limit,
		decision.LittlesLawCap,
		decision.DecodeRate,
		decision.Degraded,
	)
	if decision.Changed && decision.Reason != "" && decision.Reason != ReasonHold {
		eppmetrics.IncFlowControlRunAheadAdjustment(o.inferencePool, o.stage, string(decision.Reason))
	}
}

// Close removes the Prometheus series owned by this observer's pool and stage.
func (o *PrometheusObserver) Close() {
	eppmetrics.DeleteFlowControlRunAheadSeries(o.inferencePool, o.stage)
}

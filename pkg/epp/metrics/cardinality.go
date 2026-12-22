/*
Copyright 2025 The llm-d Authors.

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
	"sync"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
)

// Model name labels are populated from the request body, which is not validated
// against a closed set of served models. Prometheus *Vec types never evict label
// combinations, so an unbounded number of distinct model names would grow the time
// series set without limit and exhaust memory.
//
// Names configured through InferenceModelRewrite rules (exact-match sources and
// rewrite targets) and names reported by model servers are pinned: they always
// emit their real label and do not count against the cap, so a flood of
// unconfigured names cannot displace a served model into the overflow bucket.
// Model-server-reported names are pinned up to maxServedModelLabels.
const maxModelLabelValues = 1000

// Pinned names are exempt from the cap; bound the names reported by model
// servers separately so a server reporting many distinct names cannot grow the
// pinned set without limit.
const maxServedModelLabels = 1000

var modelLabelLimiter = metricsutil.NewBoundedLabel(maxModelLabelValues)

var servedModelPins struct {
	sync.Mutex
	count int
}

// PreAdmitModelLabels pins the given model names so they always emit their real
// label value on model-labeled metrics, regardless of how many unconfigured
// names have been admitted. The datastore calls this when InferenceModelRewrite
// rules are loaded or updated.
func PreAdmitModelLabels(names ...string) {
	for _, n := range names {
		modelLabelLimiter.Pin(n)
	}
}

// PreAdmitServedModelLabels pins model names reported by model servers, up to
// maxServedModelLabels distinct names. Names pinned through PreAdmitModelLabels
// are not limited by this cap.
func PreAdmitServedModelLabels(names ...string) {
	for _, n := range names {
		servedModelPins.Lock()
		if servedModelPins.count < maxServedModelLabels && modelLabelLimiter.Pin(n) {
			servedModelPins.count++
		}
		servedModelPins.Unlock()
	}
}

// boundModel caps a single request-derived model-name label.
func boundModel(modelName string) string {
	return modelLabelLimiter.Bound(modelName)
}

// BoundModelName caps a request-derived model-name label with the same limiter
// as the EPP request metrics. Plugins that emit a model_name label call this so
// their series share one cap and keep the names pinned by PreAdmitModelLabels.
func BoundModelName(modelName string) string {
	return modelLabelLimiter.Bound(modelName)
}

// BoundModelNameWithOverflow is BoundModelName that also reports whether the name
// folded to OverflowValue. Set-value gauges skip overflowed names, since one shared
// overflow series would only hold whichever request wrote last.
func BoundModelNameWithOverflow(modelName string) (string, bool) {
	return modelLabelLimiter.BoundWithOverflow(modelName)
}

// boundModels caps the model-name labels shared by request metrics.
func boundModels(modelName, targetModelName string) (string, string) {
	return modelLabelLimiter.Bound(modelName), modelLabelLimiter.Bound(targetModelName)
}

// Individual limits still allow the product of every model, target and fairness
// ID. Share admissions across recorders so a request keeps the same labels
// from dispatch through completion.
type requestCombination struct {
	model, target, fairnessID string
}

const maxRequestCombinations = 1023

var requestCombinations = struct {
	sync.RWMutex
	seen map[requestCombination]struct{}
}{seen: make(map[requestCombination]struct{})}

func boundRequestLabels(model, target, fairnessID string) (string, string, string) {
	model, modelPinned := modelLabelLimiter.BoundWithPinned(model)
	target, targetPinned := modelLabelLimiter.BoundWithPinned(target)
	fairnessID, fairnessPinned := metricsutil.BoundFairnessIDWithPinned(fairnessID)
	key := requestCombination{model, target, fairnessID}

	// A pinned dimension keeps its own value, without exempting any
	// unconfigured dimensions in the same request from the limit.
	aggregate := key
	if model != "" && !modelPinned {
		aggregate.model = metricsutil.OverflowValue
	}
	if target != "" && !targetPinned {
		aggregate.target = metricsutil.OverflowValue
	}
	if fairnessID != "" && !fairnessPinned {
		aggregate.fairnessID = metricsutil.OverflowValue
	}
	if key == aggregate {
		return model, target, fairnessID
	}

	l := &requestCombinations
	l.RLock()
	_, seen := l.seen[key]
	full := len(l.seen) >= maxRequestCombinations
	l.RUnlock()
	if seen {
		return model, target, fairnessID
	}
	if full {
		return aggregate.model, aggregate.target, aggregate.fairnessID
	}

	l.Lock()
	defer l.Unlock()
	if _, ok := l.seen[key]; !ok {
		if len(l.seen) >= maxRequestCombinations {
			return aggregate.model, aggregate.target, aggregate.fairnessID
		}
		l.seen[key] = struct{}{}
	}
	return model, target, fairnessID
}

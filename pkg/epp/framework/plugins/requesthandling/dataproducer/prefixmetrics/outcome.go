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

package prefixmetrics

import (
	"slices"

	"k8s.io/apimachinery/pkg/util/sets"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	p2psourceconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/p2psource/constants"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/prefixcacheaffinity"
)

// OutcomeKey identifies a prefix producer's observation for the director.
func OutcomeKey(name string) plugin.DataKey {
	return plugin.NewDataKey("prefix-cache-outcome", name)
}

// Outcome carries the prediction until the P2P producer makes its decision.
type Outcome struct {
	Prediction
	BlockSize int
	// BestHolders is populated only when filtering lowered the maximum.
	BestHolders sets.Set[fwkdl.ID]
	// AliasMatchKey is the default key under which the producer publishes its
	// matches as well. Empty for a producer that publishes only its own key.
	AliasMatchKey plugin.DataKey
}

// AddHolder tracks candidates tied for the maximum before filtering.
func (o *Outcome) AddHolder(id fwkdl.ID, tokens int) {
	if tokens != o.BestAvailable {
		return
	}
	if o.BestHolders == nil {
		o.BestHolders = sets.New[fwkdl.ID]()
	}
	o.BestHolders.Insert(id)
}

// RecordOutcomes joins predictions and decisions after all PreRequest hooks.
// The dependency on prefix matches orders P2P after the prefix producer.
func RecordOutcomes(request *fwksched.InferenceRequest, result *fwksched.SchedulingResult, hooks []fwkrh.PreRequest) {
	profile, role := PredictionTarget(result)
	if profile == nil || request == nil {
		return
	}
	name := result.PrimaryProfileName
	if role == RolePrefill {
		name = result.PrefillProfileName
	}
	filters, _ := fwksched.ReadRequestAttribute[[]fwksched.FilterResult](request, fwksched.FilterResultsKey(name))
	for _, hook := range hooks {
		producer := hook.TypedName().Name
		o, ok := fwksched.ReadRequestAttribute[Outcome](request, OutcomeKey(producer))
		if !ok {
			continue
		}
		filter := o.filteredBy(filters)
		var affinity string
		if filter == "" && o.BestAvailable-o.Selected > o.BlockSize {
			for _, f := range filters {
				if decision := prefixcacheaffinity.Decision(request, f.Name); decision != "" {
					affinity = decision
				}
			}
		}
		o.record(producer, role, filter, affinity, pullDecision(request, hooks, producer, role, o.AliasMatchKey))
	}
}

// pullDecision returns the decision of the P2P producer that read the matches of
// producer, under its own key or under aliasKey unless that is empty.
func pullDecision(request *fwksched.InferenceRequest, hooks []fwkrh.PreRequest, producer, role string, aliasKey plugin.DataKey) attrprefix.P2PSourceDecision {
	matchKey := attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(producer)
	var decision attrprefix.P2PSourceDecision
	for _, hook := range hooks {
		id := hook.TypedName()
		if id.Type != p2psourceconstants.P2PSourcePluginType {
			continue
		}
		key := attrprefix.P2PSourceDecisionDataKey.WithNonEmptyProducerName(id.Name)
		d, ok := fwksched.ReadRequestAttribute[attrprefix.P2PSourceDecision](request, key)
		matched := d.PrefixMatchKey == matchKey || (aliasKey != (plugin.DataKey{}) && d.PrefixMatchKey == aliasKey)
		if ok && matched && d.EndpointRole == role {
			decision = d
		}
	}
	return decision
}

func (o Outcome) filteredBy(filters []fwksched.FilterResult) string {
	if o.BestPredicted >= o.BestAvailable {
		return ""
	}
	// A tie keeps the maximum available until the last holder leaves.
	for _, filter := range slices.Backward(filters) {
		for _, id := range filter.Removed {
			if o.BestHolders.Has(id) {
				return filter.Name
			}
		}
	}
	return ""
}

func (o Outcome) record(name, role, filter, affinity string, decision attrprefix.P2PSourceDecision) {
	const none = "none"
	hit := min(max(0, o.Selected), o.PromptTokens)
	best := min(max(hit, o.BestAvailable), o.PromptTokens)
	gap := best - hit
	pulled := 0
	if decision.Outcome == p2psourceconstants.OutcomePulled {
		pulled = min(max(0, decision.PulledTokens), gap)
	}
	outcome, reason, recovery := "best", none, none
	switch {
	case best == 0:
		outcome = "cold"
	case gap > max(o.BlockSize, 0):
		outcome = "missed_best"
		reason = missReason(filter, affinity)
		switch decision.Outcome {
		case "":
			recovery = none
		case p2psourceconstants.OutcomePulled, p2psourceconstants.OutcomeDeclined:
			recovery = decision.Outcome
		case p2psourceconstants.OutcomeBelowFloor:
			recovery = "below_floor"
		default:
			recovery = "no_pullable_lead"
		}
	}
	outcomeRequests.WithLabelValues(name, role, outcome, reason, recovery).Inc()
	for _, part := range []struct {
		name   string
		tokens int
	}{
		{"hit", hit},
		{p2psourceconstants.OutcomePulled, pulled},
		{"lost", gap - pulled},
		{GPUMissUncached, o.PromptTokens - best},
	} {
		if part.tokens > 0 {
			outcomeTokens.WithLabelValues(name, role, outcome, reason, recovery, part.name).Add(float64(part.tokens))
		}
	}
}

func missReason(filter, affinity string) string {
	if filter != "" {
		return GPUMissFiltered + ":" + filter
	}
	switch affinity {
	case prefixcacheaffinity.OutcomeSticky, prefixcacheaffinity.OutcomeNoMatch, prefixcacheaffinity.OutcomeLoadOverride:
		return GPUMissNotPicked + ":" + affinity
	default:
		return GPUMissNotPicked + ":other"
	}
}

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

package selectivekv

import (
	"errors"
	"time"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	attrrestorecost "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/restorecost"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
)

const (
	// restoreCostMaxAge bounds the age of a measured restore cost. A policy that
	// stops the loads from a slow tier also stops their measurement; past this age
	// the token threshold decides, so a long prefix loads and is measured.
	restoreCostMaxAge = time.Minute
	// restoreCostMinBytes is the least data behind a restore cost: a few hundred
	// tokens of KV. Smaller transfers mostly measure their own start.
	restoreCostMinBytes = 64 << 20
)

// CostModelConfig holds the constants of the cost policy, which loads an
// external prefix when
//
//	transferFixed + sum over tiers(tokens * restore) < tokens * prefill
//
// where restore is the time per token measured on the endpoint for that tier.
type CostModelConfig struct {
	// PrefillMicrosecondsPerToken is the endpoint's prefill cost per token.
	PrefillMicrosecondsPerToken float64 `json:"prefillMicrosecondsPerToken"`
	// TransferFixedMs is the part of a restore that does not grow with its
	// length, such as the re-admission after an asynchronous load.
	TransferFixedMs float64 `json:"transferFixedMs,omitempty"`
	// Shards is the number of GPU workers that load a part of each token, as
	// RestoreCost.SecondsPerToken defines it. Defaults to 1 if unset.
	Shards int `json:"shards,omitempty"`
}

func (c *CostModelConfig) validate() error {
	if c.PrefillMicrosecondsPerToken <= 0 || c.TransferFixedMs < 0 || c.Shards < 0 {
		return errors.New("costModel requires prefillMicrosecondsPerToken > 0 and no negative value")
	}
	return nil
}

// restore predicts the time to bring the external prefix into GPU memory. It
// reports false when a tier that holds a part of it has no usable measurement.
func (c *CostModelConfig) restore(endpoint scheduling.Endpoint, external externalPrefix) (time.Duration, bool) {
	raw, _ := attrprefix.PeekAttribute(endpoint, attrrestorecost.RestoreCostDataKey)
	cost, ok := raw.(*attrrestorecost.RestoreCost)
	if !ok || cost == nil {
		return 0, false
	}
	// The prefix index does not say which of the engine's secondary tiers holds
	// a block, so the slowest measured one prices them all.
	var cpu, secondary float64
	for tier, transfer := range cost.Tiers {
		if transfer.WeightedBytes < restoreCostMinBytes || time.Since(transfer.UpdatedAt) > restoreCostMaxAge {
			continue
		}
		perToken, _ := cost.SecondsPerToken(tier, max(c.Shards, 1))
		if tier == kvcache.CPUTier {
			cpu = perToken
		} else {
			secondary = max(secondary, perToken)
		}
	}
	if cpu == 0 || (external.secondaryTokens > 0 && secondary == 0) {
		return 0, false
	}
	seconds := c.TransferFixedMs/1000 +
		float64(external.cpuTokens)*cpu + float64(external.secondaryTokens)*secondary
	return time.Duration(seconds * float64(time.Second)), true
}

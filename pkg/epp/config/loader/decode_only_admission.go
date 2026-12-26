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

package loader

import (
	"errors"
	"fmt"
	"sort"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/usagelimits/softreflectiveceiling"
	approxprefixconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix/constants"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/disagg"
)

// buildDecodeOnlyAdmission validates flowControl.decodeOnlyAdmission against the prefix-based-pd-decider that
// answers conditional-decode probes, and resolves the prefix cache estimator of the cache-hit class.
//
// A probe admitted on decode capacity alone must be one the decider forwards to the decode worker, or the probe
// comes back as a 204 and its request queues again for prefill. The short class is therefore bounded below the
// larger of the decider's nonCachedTokens and promptTokens, which the decider compares with a strict less-than, and
// the cache-hit class reads the same prefix index as the decider. raw must not be nil; detector and
// usageLimitPolicy are the flow-control plugins the probes will be gated by (checkDecodeOnlyFlowControl).
func buildDecodeOnlyAdmission(raw *configapiv1.DecodeOnlyAdmissionConfig, handle fwkplugin.Handle,
	detector fwkfc.SaturationDetector, usageLimitPolicy fwkfc.UsageLimitPolicy) (*flowcontrol.DecodeOnlyAdmission, error) {
	if raw.ShortPromptTokens < 0 {
		return nil, fmt.Errorf("decodeOnlyAdmission.shortPromptTokens must not be negative, got %d", raw.ShortPromptTokens)
	}
	if raw.CacheHit != nil && raw.CacheHit.MaxPromptTokens <= 0 {
		return nil, fmt.Errorf("decodeOnlyAdmission.cacheHit.maxPromptTokens must be positive, got %d", raw.CacheHit.MaxPromptTokens)
	}
	if raw.ShortPromptTokens == 0 && raw.CacheHit == nil {
		return nil, errors.New("decodeOnlyAdmission enables no class: set shortPromptTokens, cacheHit, or both")
	}

	decider, err := conditionalDecodeDecider(handle)
	if err != nil {
		return nil, err
	}
	nonCached := decider.NonCachedTokens()
	if nonCached <= 0 {
		return nil, fmt.Errorf("decodeOnlyAdmission requires %s %q to set a positive nonCachedTokens: with 0 it forwards every probe, whatever its length",
			disagg.PrefixBasedPDDeciderPluginType, decider.TypedName().Name)
	}
	// The decider keeps a prompt local, whatever its cache state, when it is shorter than nonCachedTokens or than
	// a positive promptTokens. Both compare the same token count the classifier reads.
	forwardBelow := max(nonCached, decider.PromptTokens())
	if raw.ShortPromptTokens >= forwardBelow {
		return nil, fmt.Errorf("decodeOnlyAdmission.shortPromptTokens (%d) must be below %d, the larger of nonCachedTokens (%d) and promptTokens (%d) of %s %q: only shorter prompts are forwarded whatever the cache state",
			raw.ShortPromptTokens, forwardBelow, nonCached, decider.PromptTokens(), disagg.PrefixBasedPDDeciderPluginType, decider.TypedName().Name)
	}

	out := &flowcontrol.DecodeOnlyAdmission{
		ShortPromptTokens: raw.ShortPromptTokens,
		NonCachedTokens:   nonCached,
		PromptTokens:      decider.PromptTokens(),
	}
	if raw.CacheHit != nil {
		producer := decider.PrefixMatchInfoProducerName()
		if producer == "" {
			producer = approxprefixconstants.ApproxPrefixCachePluginType
		}
		p, ok := handle.GetAllPluginsWithNames()[producer]
		if !ok {
			return nil, fmt.Errorf("decodeOnlyAdmission.cacheHit reads the prefix producer %q of %s %q, which is not configured",
				producer, disagg.PrefixBasedPDDeciderPluginType, decider.TypedName().Name)
		}
		estimator, ok := p.(flowcontrol.PrefixCacheEstimator)
		if !ok {
			return nil, fmt.Errorf("decodeOnlyAdmission.cacheHit requires the prefix producer %q to estimate cached tokens before admission; %s does, %s does not",
				producer, approxprefixconstants.ApproxPrefixCachePluginType, p.TypedName().Type)
		}
		out.CacheHitMaxPromptTokens = raw.CacheHit.MaxPromptTokens
		out.PrefixCache = estimator
	}
	if err := checkDecodeOnlyFlowControl(detector, usageLimitPolicy); err != nil {
		return nil, err
	}
	return out, out.Validate()
}

// checkDecodeOnlyFlowControl rejects flow-control settings under which a request that needs only decode cannot be
// admitted on decode capacity.
//
// The saturation detector must evaluate the decode stage: a stage it does not cover reads as unsaturated, so the
// probes would dispatch with no decode limit at all.
//
// soft-reflective-ceiling-policy lowers the ceilings of lower bands to zero once the gating saturation reaches 1, and
// with prefill saturated that is every cycle: those bands would never dispatch their decode-only probes, though decode
// has room. The other usage limit policies apply their ceilings to the decode stage as to any stage, so headroom they
// keep for higher bands holds for probes too.
func checkDecodeOnlyFlowControl(detector fwkfc.SaturationDetector, usageLimitPolicy fwkfc.UsageLimitPolicy) error {
	if coverage, ok := detector.(fwkfc.StageCoverageReporter); ok && !coverage.CoversStage(fwkfc.SaturationStageDecode) {
		return fmt.Errorf("decodeOnlyAdmission requires the saturation detector %q to evaluate the decode stage: "+
			"give it a child that is not scoped, or is scoped to decode", detector.TypedName().Name)
	}
	if usageLimitPolicy != nil && usageLimitPolicy.TypedName().Type == softreflectiveceiling.PolicyType {
		return fmt.Errorf("decodeOnlyAdmission cannot be combined with usage limit policy %q: it closes lower bands "+
			"whenever any stage is saturated, so their decode-only probes would wait for prefill anyway",
			softreflectiveceiling.PolicyType)
	}
	return nil
}

// conditionalDecodeDecider returns the one prefix-based-pd-decider of the configuration.
func conditionalDecodeDecider(handle fwkplugin.Handle) (*disagg.PrefixBasedPDDecider, error) {
	var names []string
	var found *disagg.PrefixBasedPDDecider
	for name, p := range handle.GetAllPluginsWithNames() {
		if d, ok := p.(*disagg.PrefixBasedPDDecider); ok {
			names = append(names, name)
			found = d
		}
	}
	switch len(names) {
	case 0:
		return nil, fmt.Errorf("decodeOnlyAdmission requires a %s plugin to answer conditional-decode probes", disagg.PrefixBasedPDDeciderPluginType)
	case 1:
		return found, nil
	default:
		sort.Strings(names)
		return nil, fmt.Errorf("decodeOnlyAdmission requires exactly one %s plugin, found %d: %v", disagg.PrefixBasedPDDeciderPluginType, len(names), names)
	}
}

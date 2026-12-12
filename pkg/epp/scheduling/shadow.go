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

package scheduling

import (
	"context"
	"math/rand/v2"
	"strings"

	"github.com/go-logr/logr"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// shadowOutcome classifies the comparison between a shadow profile and its
// primary target profile for one request.
type shadowOutcome string

const (
	shadowOutcomeAgreeTop1         shadowOutcome = "agree_top1"
	shadowOutcomeDivergeTop1       shadowOutcome = "diverge_top1"
	shadowOutcomeShadowAllFiltered shadowOutcome = "shadow_all_filtered"
	shadowOutcomeTargetAllFiltered shadowOutcome = "target_all_filtered"
	shadowOutcomeBothAllFiltered   shadowOutcome = "both_all_filtered"
)

type shadowBinding struct {
	name          string
	targetProfile string
	sampleRate    float64
	headerTrigger string
	profile       *SchedulerProfile
}

func (b *shadowBinding) shouldRun(request *fwksched.InferenceRequest) bool {
	if b.headerTrigger != "" && b.name != "" && request != nil &&
		strings.TrimSpace(request.Headers[b.headerTrigger]) == b.name {
		return true
	}
	if b.sampleRate <= 0 {
		return false
	}
	if b.sampleRate >= 1 {
		return true
	}
	return rand.Float64() < b.sampleRate //#nosec G404 -- shadow sampling, not security-sensitive
}

func (s *Scheduler) runShadowProfiles(
	ctx context.Context,
	logger logr.Logger,
	request *fwksched.InferenceRequest,
	candidateEndpoints []fwksched.Endpoint,
	profileRunResults map[string]*fwksched.ProfileRunResult,
) {
	verbose := logger.V(logutil.VERBOSE)
	verboseEnabled := verbose.Enabled()

	var scopeBuf datalayer.ScopeBuffer
	var scopeBufInit bool

	for i := range s.shadowBindings {
		b := &s.shadowBindings[i]
		targetResult, targetRan := profileRunResults[b.targetProfile]
		if !targetRan || !b.shouldRun(request) {
			continue
		}
		if !scopeBufInit {
			scopeBuf = datalayer.NewReadOnlyScopeBuffer()
			scopeBufInit = true
		}

		shadowResult := b.profile.runShadow(ctx, logger, &scopeBuf, request, candidateEndpoints)
		if verboseEnabled {
			outcome, margin, hasMargin := compareShadowResult(targetResult, shadowResult)
			if hasMargin {
				verbose.Info("Completed running shadow scheduler profile",
					"shadowProfile", b.name, "targetProfile", b.targetProfile,
					"outcome", outcome, "scoreMargin", margin)
			} else {
				verbose.Info("Completed running shadow scheduler profile",
					"shadowProfile", b.name, "targetProfile", b.targetProfile,
					"outcome", outcome)
			}
		}
	}
}

func compareShadowResult(targetResult, shadowResult *fwksched.ProfileRunResult) (shadowOutcome, float64, bool) {
	targetTop1 := unwrapEndpoint(targetResult.FirstEndpoint())
	shadowTop1 := unwrapEndpoint(shadowResult.FirstEndpoint())

	switch {
	case targetTop1 == nil && shadowTop1 == nil:
		return shadowOutcomeBothAllFiltered, 0, false
	case targetTop1 == nil:
		return shadowOutcomeTargetAllFiltered, 0, false
	case shadowTop1 == nil:
		return shadowOutcomeShadowAllFiltered, 0, false
	case targetTop1 == shadowTop1:
		return shadowOutcomeAgreeTop1, 0, false
	}

	var shadowScore, targetScore float64
	var hasShadowScore, hasTargetScore bool
	for _, sc := range shadowResult.ScoredCandidates {
		ep := unwrapEndpoint(sc.Endpoint)
		if ep == shadowTop1 {
			shadowScore = sc.Score
			hasShadowScore = true
		}
		if ep == targetTop1 {
			targetScore = sc.Score
			hasTargetScore = true
		}
		if hasShadowScore && hasTargetScore {
			return shadowOutcomeDivergeTop1, shadowScore - targetScore, true
		}
	}
	return shadowOutcomeDivergeTop1, 0, false
}

func unwrapEndpoint(ep fwksched.Endpoint) fwksched.Endpoint {
	if se, ok := ep.(*fwksched.ScoredEndpoint); ok {
		if se == nil {
			return nil
		}
		return se.Endpoint
	}
	return ep
}

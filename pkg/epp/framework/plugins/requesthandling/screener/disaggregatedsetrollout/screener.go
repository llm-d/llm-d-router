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

package disaggregatedsetrollout

import (
	"context"
	"errors"
	"math/rand/v2"
	"sort"
	"strings"

	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

const localRevisionDecisionStateKey fwkplugin.StateKey = "revision-decision"

var errInvalidRevisionDecision = errors.New("revision coordination returned an invalid rollout revision")

type revisionDecision string

func (r revisionDecision) Clone() fwkplugin.StateData {
	return r
}

// Screen applies revision gating and strict revision selection before
// scheduling profiles observe the endpoint set.
func (c *Screener) Screen(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	requestedRevision := c.requestedRevision(request)
	if !c.config.RevisionGating.Active() {
		if requestedRevision == "" {
			return endpoints
		}
		result := c.filterRevisions(endpoints, nil, requestedRevision)
		if len(result) == 0 {
			recordStrictRevisionNoMatch(c.typedName.Name)
		} else {
			c.recordSelection(ctx, request, requestedRevision, sourceHeader)
		}
		return result
	}

	if request == nil {
		return nil
	}
	seenRevisions := uniqueRevisions(endpoints, c.revisionLabelKey)
	distribution := c.distributionSnapshot()
	missing := distribution.missingRoles
	// Readiness waits for the initial Pod list, so endpoints with no tracked
	// Pod mean no Pod in scope carries both label keys.
	if len(distribution.roleCounts) == 0 && len(endpoints) > 0 {
		missing = c.config.RevisionGating.RequiredRoles
	}
	c.logMissingRoles(ctx, distribution.generation, missing)
	shares := make(map[string]float64, len(seenRevisions))
	allowedRevisions := make(map[string]struct{}, len(seenRevisions))
	for revision := range seenRevisions {
		share, covered := distribution.shares[revision]
		// If one required role is missing, this revision cannot serve a
		// disaggregated request yet. Missing roles and revisions absent
		// from the warmed distribution are not covered and fail closed.
		if !covered {
			continue
		}
		allowedRevisions[revision] = struct{}{}
		// A covered revision at share 0 (a 0% class) is selectable with the
		// revision header but is never drawn.
		if share > 0 {
			shares[revision] = share
		}
	}
	chosenRevision := requestedRevision
	source := sourceHeader
	// A forwarded revision header is authoritative. In particular, a decode
	// request in P/D must use the revision stamped by prefill; it must not depend
	// on the two EPPs sharing a CrossReplicaSyncer, or on this EPP's Pod watch
	// having seen every required role of that revision turn Ready.
	gate := allowedRevisions
	if requestedRevision != "" {
		gate = nil
	}
	if chosenRevision == "" {
		var drawn, overflowed string
		routed, routePool, matched := routedShares(request, distribution, allowedRevisions)
		// A new sticky session is assigned among the revisions its request may
		// use anywhere in the pool, so a routed one is not assigned to a
		// revision its route never reaches.
		// While a matched route has no covered revision, routePool is empty and
		// the default serves the request without assigning the session.
		assignShares := distribution.shares
		if matched {
			assignShares = routePool
		}
		if routed != nil {
			// A routed request draws, and overflows, only within its route's
			// revisions, so no cap applies.
			// A sticky assignment outside the route serves this request by
			// rendezvous within it and stays for the session's other turns.
			drawn, overflowed, source = c.chooseRevision(ctx, request, endpoints, routed, nil, assignShares, distribution.reachable)
		} else {
			drawn, overflowed, source = c.chooseRevision(ctx, request, endpoints, shares, distribution.capped, assignShares, distribution.reachable)
		}
		if drawn == "" {
			// Every covered revision is at share 0: unheaded traffic has no
			// revision to go to, and only the revision header reaches them.
			return nil
		}
		chosenRevision = overflowed
		decided := false
		if decisionID := revisionDecisionID(request); distribution.needsCoordination && decisionID != "" && chosenRevision != "" {
			var err error
			chosenRevision, decided, err = c.getOrSetRevision(ctx, decisionID, chosenRevision)
			if err != nil {
				log.FromContext(ctx).Error(err, "failed to coordinate rollout revision")
				return nil
			}
		}
		if decided {
			source = sourceCoordinated
		}
		// Count an overflow once per decision: a later call under the same
		// decision ID gets the stored revision and is not a new overflow.
		if overflowed != drawn && !decided {
			recordRevisionOverflow(c.typedName.Name, drawn, overflowed)
		}
	}
	result := c.filterRevisions(endpoints, gate, chosenRevision)
	if len(result) > 0 {
		c.recordSelection(ctx, request, chosenRevision, source)
	} else if requestedRevision != "" {
		recordStrictRevisionNoMatch(c.typedName.Name)
	}
	return result
}

// logMissingRoles logs once per change of the missing role set. A required
// role absent from every revision usually means scope.labelSelector excludes
// its Pods or they lack roleLabelKey or revisionLabelKey, and no revision can
// be selected until that is fixed. A snapshot older than the last recorded one
// is dropped, so a delayed request cannot restore a resolved warning.
func (c *Screener) logMissingRoles(ctx context.Context, generation uint64, missing []string) {
	key := strings.Join(missing, ",")
	next := &loggedMissingRoles{generation: generation, key: key}
	for {
		current := c.loggedMissingRoles.Load()
		if current != nil && (current.key == key || current.generation > generation) {
			return
		}
		if c.loggedMissingRoles.CompareAndSwap(current, next) {
			break
		}
	}
	if key == "" {
		return
	}
	log.FromContext(ctx).Info("Required roles have no Ready Pod in scope; requests without a revision header fail closed. "+
		"Check that scope.labelSelector matches the Pods of every required role, that they carry roleLabelKey and revisionLabelKey, and that they are Ready",
		"plugin", c.typedName.Name, "missingRoles", missing, "requiredRoles", c.config.RevisionGating.RequiredRoles,
		"scope", c.config.Scope.LabelSelector, "roleLabelKey", c.roleLabelKey, "revisionLabelKey", c.revisionLabelKey)
}

// recordSelection is called only for a selection that kept endpoints, so the
// revision label takes only values of revisions present in the pool.
func (c *Screener) recordSelection(ctx context.Context, request *fwksched.InferenceRequest, revision string, source selectionSource) {
	recordRevisionSelection(c.typedName.Name, revision, source)
	// The share budget tracks only the revisions this Screener chose, not
	// those a strict header imposed.
	if c.selections != nil && source != sourceHeader {
		c.selections.record(revision)
	}
	if logger := log.FromContext(ctx).V(logging.DEBUG); logger.Enabled() {
		logger.Info("Selected rollout revision", "requestID", request.RequestID, "revision", revision, "source", source)
	}
}

// chooseRevision returns the drawn revision, the revision after overflow, and
// the source of the draw. A session identifier or conversation prefix keys the
// draw first; otherwise the prefix cache step may pick a revision before the
// weighted random draw. Overflow and the cache step never move a request into
// a capped revision.
// assignShares and reachable are for sticky assignment; see
// chooseStickyRevision.
func (c *Screener) chooseRevision(
	ctx context.Context,
	request *fwksched.InferenceRequest,
	endpoints []fwksched.Endpoint,
	shares map[string]float64,
	capped map[string]struct{},
	assignShares map[string]float64,
	reachable map[string]struct{},
) (string, string, selectionSource) {
	var key uint64
	source := sourceRandom
	if c.sticky != nil && len(shares) > 0 {
		if key, source = c.affinityKey(ctx, request); source != sourceRandom {
			return c.chooseStickyRevision(ctx, request, endpoints, shares, capped, assignShares, reachable, key, source)
		}
	}
	if len(shares) <= 1 {
		for revision := range shares {
			return revision, revision, sourceSingle
		}
		return "", "", sourceSingle
	}
	// With sticky assignment the key was resolved above, and resolving it can
	// hash a long prompt.
	if c.sticky == nil {
		key, source = c.affinityKey(ctx, request)
	}
	if source != sourceRandom {
		drawn := pickRendezvousRevision(shares, key)
		return drawn, c.overflowRevision(ctx, request, endpoints, shares, capped, drawn, func(withRoom map[string]float64) string {
			return pickRendezvousRevision(withRoom, key)
		}), source
	}
	draw := rand.Float64() //#nosec G404 -- traffic split across revisions, not security-sensitive
	if cached := c.cacheRevision(ctx, request, endpoints, shares, capped); cached != "" {
		return cached, c.overflowRevision(ctx, request, endpoints, shares, capped, cached, func(withRoom map[string]float64) string {
			return pickWeightedRevision(withRoom, draw)
		}), sourceCache
	}
	drawn := pickWeightedRevision(shares, draw)
	return drawn, c.overflowRevision(ctx, request, endpoints, shares, capped, drawn, func(withRoom map[string]float64) string {
		return pickWeightedRevision(withRoom, drawWithin(shares, drawn, draw))
	}), sourceRandom
}

func (c *Screener) requestedRevision(request *fwksched.InferenceRequest) string {
	if request == nil {
		return ""
	}
	return request.Headers[c.revisionHeaderName]
}

func revisionDecisionID(request *fwksched.InferenceRequest) string {
	if request == nil {
		return ""
	}
	if decisionID := request.Headers[reqcommon.RevisionDecisionIDHeaderKey]; decisionID != "" {
		return decisionID
	}
	// A single downstream request needs no identifier beyond its request ID.
	return request.Headers[reqcommon.RequestIDHeaderKey]
}

// getOrSetRevision returns the revision stored for id, storing candidate when
// none is, and whether a revision was already stored.
func (c *Screener) getOrSetRevision(ctx context.Context, id, candidate string) (string, bool, error) {
	syncer := c.crossReplicaSyncer()
	if syncer == nil || c.config.RevisionGating.LocalCoordination {
		// Parallel encode requests can share a decision ID and reach this EPP
		// without an earlier x-llm-d-disagg-revision response to forward. Local state
		// makes them reuse the first revision selected for that decision ID.
		actual, existed := c.localRevisionDecisions.ReadOrWrite(id, localRevisionDecisionStateKey, revisionDecision(candidate))
		revision, ok := actual.(revisionDecision)
		if !ok || revision == "" {
			return "", false, errInvalidRevisionDecision
		}
		return string(revision), existed, nil
	}

	actual, existed, err := syncer.GetOrSet(ctx, c.revisionDecisionStateKey, id, candidate)
	if err != nil {
		return "", false, err
	}
	revision, ok := actual.(string)
	if !ok || revision == "" {
		return "", false, errInvalidRevisionDecision
	}
	return revision, existed, nil
}

var _ fwkdl.CoordinationConsumer = (*Screener)(nil)

// RequiresCoordination reports whether revision decisions go through the
// syncer's GetOrSet once Pods from more than one revision are observed.
func (c *Screener) RequiresCoordination() bool {
	return c.config.RevisionGating.Active() && c.config.RevisionGating.coordinationEnabled() &&
		!c.config.RevisionGating.LocalCoordination
}

func (c *Screener) crossReplicaSyncer() fwkdl.CrossReplicaSyncer {
	if c.handle == nil {
		return nil
	}
	syncer, _ := c.handle.CrossReplicaSyncer().(fwkdl.CrossReplicaSyncer)
	return syncer
}

func (c *Screener) filterRevisions(
	endpoints []fwksched.Endpoint,
	allowedRevisions map[string]struct{},
	revisionDecision string,
) []fwksched.Endpoint {
	result := make([]fwksched.Endpoint, 0, len(endpoints))
	for _, endpoint := range endpoints {
		if endpoint == nil || endpoint.GetMetadata() == nil {
			continue
		}
		revision := endpoint.GetMetadata().Labels[c.revisionLabelKey]
		if allowedRevisions != nil {
			if _, covered := allowedRevisions[revision]; !covered {
				continue
			}
		}
		if revisionDecision != "" && revision != revisionDecision {
			continue
		}
		result = append(result, endpoint)
	}
	return result
}

func uniqueRevisions(endpoints []fwksched.Endpoint, revisionLabelKey string) map[string]struct{} {
	seen := make(map[string]struct{})
	for _, endpoint := range endpoints {
		if endpoint == nil || endpoint.GetMetadata() == nil {
			continue
		}
		if revision := endpoint.GetMetadata().Labels[revisionLabelKey]; revision != "" {
			seen[revision] = struct{}{}
		}
	}
	return seen
}

func revisionSumWeight(perRole map[string]int, required []string) (int, bool) {
	weight := 0
	for _, role := range required {
		count := perRole[role]
		if count == 0 {
			return 0, false
		}
		weight += count
	}
	return weight, true
}

func pickWeightedRevision(shares map[string]float64, draw float64) string {
	revisions := make([]string, 0, len(shares))
	total := 0.0
	for revision, share := range shares {
		revisions = append(revisions, revision)
		total += share
	}
	if total == 0 {
		return ""
	}
	sort.Strings(revisions)
	if len(revisions) == 1 {
		return revisions[0]
	}
	x := draw * total
	cumulative := 0.0
	for _, revision := range revisions {
		cumulative += shares[revision]
		if x < cumulative {
			return revision
		}
	}
	// Rounding left x at or past the last boundary: use the last revision
	// that has a share.
	for i := len(revisions) - 1; i >= 0; i-- {
		if shares[revisions[i]] > 0 {
			return revisions[i]
		}
	}
	return ""
}

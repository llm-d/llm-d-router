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

// Package disaggregatedsetrollout provides a request-control Screener for safe
// rollouts across roles of a disaggregated inference deployment. It filters a
// requested revision strictly, or selects one complete revision using Ready
// Pod counts when the request does not specify one.
package disaggregatedsetrollout

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"

	"github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/util/sessionaffinity"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

// DisaggregatedSet rollout protocol and operator label defaults.
const (
	DefaultRevisionHeader = request.DisaggregatedRevisionHeaderKey
	DefaultRevisionLabel  = "disaggregatedset.x-k8s.io/revision"
	DefaultRoleLabel      = "disaggregatedset.x-k8s.io/role"
	// DefaultSetNameLabel is trafficSplit's default labelKey, so each
	// DisaggregatedSet is a class.
	DefaultSetNameLabel = "disaggregatedset.x-k8s.io/name"
)

// Config is the parameters block of a disaggregatedset-rollout-screener plugin.
type Config struct {
	Scope          Scope           `json:"scope"`
	RevisionGating *RevisionGating `json:"revisionGating"`
}

// Scope constrains which Pod notifications contribute to revision gating.
type Scope struct {
	LabelSelector string `json:"labelSelector"`
}

// RevisionGating governs revision selection. Two things happen per request
// when Active:
//
//  1. Coverage check: drop candidates whose revision has zero Ready pods
//     for any role listed in RequiredRoles.
//  2. Load shaping: when no revision header is present, weighted-random-pick
//     one surviving revision and keep only its pods. Affinity can key that
//     draw so related requests pick the same revision.
//
// A request carrying RevisionHeaderName always selects that revision strictly.
// The selected endpoint's revision is stamped into the same response header.
type RevisionGating struct {
	RevisionHeaderName  string            `json:"revisionHeaderName,omitempty"`
	RevisionLabelKey    string            `json:"revisionLabelKey,omitempty"`
	RoleLabelKey        string            `json:"roleLabelKey,omitempty"`
	DisableCoordination bool              `json:"disableCoordination,omitempty"`
	LocalCoordination   bool              `json:"localCoordination,omitempty"`
	Mode                GatingMode        `json:"mode"`
	RequiredRoles       []string          `json:"requiredRoles,omitempty"`
	ShareRole           string            `json:"shareRole,omitempty"`
	Overflow            *RevisionOverflow `json:"overflow,omitempty"`
	Affinity            *RevisionAffinity `json:"affinity,omitempty"`
	TrafficSplit        *TrafficSplit     `json:"trafficSplit,omitempty"`
}

// TrafficSplit routes requests to a class, the value of LabelKey on a
// revision's Pods, and fixes the percent of traffic a class receives instead
// of deriving it from Ready Pod counts. See the README's Canary Testing.
type TrafficSplit struct {
	// LabelKey is the Pod label whose value names a class. Defaults to
	// disaggregatedset.x-k8s.io/name, so each DisaggregatedSet is a class.
	LabelKey string             `json:"labelKey,omitempty"`
	Percent  map[string]float64 `json:"percent,omitempty"`
	// TakeOver lets the listed classes serve all traffic when no other
	// revision is covered. Off by default: such requests get no endpoint.
	TakeOver bool `json:"takeOver,omitempty"`
	// Routes send matching requests to a class, ahead of Percent. The first
	// match applies.
	Routes []TrafficRoute `json:"routes,omitempty"`
}

// percentRoundoff bounds the float error in a sum of Percent values: Percent
// is a map, so the addition order, and with it the sum's last bits, varies.
const percentRoundoff = 1e-9

// TrafficRoute sends requests whose Header value is in Values to To.
type TrafficRoute struct {
	// To is the class, such as a DisaggregatedSet name. Empty targets every
	// Pod carrying LabelKey, which needs a custom LabelKey.
	To string `json:"to,omitempty"`
	// Header defaults to the fairness ID, x-llm-d-inference-fairness-id.
	Header string   `json:"header,omitempty"`
	Values []string `json:"values"`
	// valueSet holds Values for the per-request lookup; Validate fills it.
	valueSet map[string]struct{}
}

// RevisionOverflow sends a request to another revision when the guard admits
// no endpoint of Role in the drawn revision; see the README's Revision Overflow.
type RevisionOverflow struct {
	// Role is the role whose endpoints must have room. Defaults to prefill.
	Role string `json:"role,omitempty"`
	// GuardPluginName names the fail-closed scheduling filter that decides
	// room, typically the concurrency-detector of Role's profile.
	GuardPluginName string `json:"guardPluginName" pluginRef:""`
}

// DefaultOverflowRole is the role checked for room by default.
const DefaultOverflowRole = "prefill"

// RevisionAffinity controls how the weighted revision choice is keyed; see the
// README's Revision Affinity.
type RevisionAffinity struct {
	Mode AffinityMode `json:"mode,omitempty"`
	// Sources optionally resolve a session identifier, in priority order,
	// that keys the revision choice ahead of the conversation prefix.
	Sources []sessionaffinity.SessionIDSource `json:"sources,omitempty"`
	// PrefixCache optionally selects the revision whose endpoints hold the
	// longest cached prefix for requests that resolve no session identifier
	// and no text conversation prefix, such as pre-tokenized requests.
	PrefixCache *RevisionPrefixCache `json:"prefixCache,omitempty"`
	// Sticky optionally keeps each keyed session on the revision first
	// assigned to it while that revision stays covered; see the README's
	// Sticky Assignment.
	Sticky *RevisionStickyAffinity `json:"sticky,omitempty"`
}

// RevisionStickyAffinity configures sticky assignment of affinity keys.
type RevisionStickyAffinity struct {
	// IdleTTL is how long an assignment is kept after the last request of its
	// session on any replica.
	// Defaults to 30m.
	IdleTTL *metav1.Duration `json:"idleTTL,omitempty"`
	// MaxSessions bounds the assignments one replica holds.
	// A new session beyond it is served by rendezvous and not stored.
	// Defaults to 16384.
	MaxSessions int `json:"maxSessions,omitempty"`
	// Timeout bounds the syncer calls that arbitrate a session's first
	// assignment and any replacement of it, together.
	// Defaults to 50ms.
	Timeout *metav1.Duration `json:"timeout,omitempty"`
}

// Sticky assignment defaults and bounds.
const (
	DefaultStickyIdleTTL     = 30 * time.Minute
	DefaultStickyMaxSessions = 1 << 14
	DefaultStickyTimeout     = 50 * time.Millisecond
	// MinStickyIdleTTL is the shortest idleTTL accepted.
	// A use reaches peers only with the next refresh of the table, once a
	// second, and a p2p-syncer peer drops a value 3s after the last one it
	// received by default.
	// A peer's copy of a session's last use can therefore lag by a few
	// seconds, and a shorter idleTTL would expire a busy session there.
	// 10s covers five refreshes plus the p2p state TTL, with margin.
	MinStickyIdleTTL = 10 * time.Second
	// MaxStickyIdleTTL bounds how long an idle session keeps its revision.
	// A gap of more than a day between turns is not a live session.
	MaxStickyIdleTTL = 24 * time.Hour
	// MaxStickyMaxSessions keeps a full publish of the table, at most about
	// 115 bytes an entry, under half of p2p.MaxQueuedBytes, the p2p syncer's
	// queue per peer.
	MaxStickyMaxSessions = 1 << 15
	// MaxStickyTimeout bounds the wait a keyed request can spend on the syncer.
	MaxStickyTimeout = time.Second
)

// RevisionPrefixCache configures cache-aware revision selection from
// PrefixCacheMatchInfo; see the README's Prefix Cache Affinity.
type RevisionPrefixCache struct {
	// ProducerName names the PrefixCacheMatchInfo producer, as in
	// prefix-cache-scorer. Empty selects the default producer.
	ProducerName string `json:"producerName,omitempty"`
	// MinLeadBlocks is how many more matched blocks the best revision must
	// hold than every other covered revision. Defaults to 2.
	MinLeadBlocks int `json:"minLeadBlocks,omitempty"`
	// ShareSlack is how far a revision's recent fraction of selections may
	// run above its share before the cache step stops choosing it. Defaults
	// to 0.1.
	ShareSlack *float64 `json:"shareSlack,omitempty"`
}

// Prefix cache affinity defaults.
const (
	DefaultPrefixCacheMinLeadBlocks = 2
	DefaultPrefixCacheShareSlack    = 0.1
)

// AffinityMode selects how the revision choice is keyed.
type AffinityMode string

const (
	// AffinityModeNone draws every request independently at random.
	AffinityModeNone AffinityMode = "none"
	// AffinityModePrefix keys weighted rendezvous selection on the first
	// session identifier resolved from Sources, else the text conversation
	// prefix. Otherwise PrefixCache, when set, may pick the revision holding
	// the request's cached prefix, falling back to a random draw.
	AffinityModePrefix AffinityMode = "prefix"
)

// sticky returns the sticky assignment config, or nil when it is off.
func (g *RevisionGating) sticky() *RevisionStickyAffinity {
	if g.affinityMode() != AffinityModePrefix {
		return nil
	}
	return g.Affinity.Sticky
}

func (g *RevisionGating) affinityMode() AffinityMode {
	if g == nil || g.Affinity == nil || g.Affinity.Mode == "" {
		return AffinityModeNone
	}
	return g.Affinity.Mode
}

// UnmarshalJSON normalizes RevisionHeaderName to lowercase because request
// headers are lowercase in the scheduling request.
func (g *RevisionGating) UnmarshalJSON(data []byte) error {
	type raw RevisionGating
	var parsed raw
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&parsed); err != nil {
		return err
	}
	parsed.RevisionHeaderName = strings.ToLower(parsed.RevisionHeaderName)
	*g = RevisionGating(parsed)
	return nil
}

// GatingMode selects the gating algorithm. Open enum so future modes can
// land with their own sub-block without breaking the config surface.
type GatingMode string

const (
	// GatingModeSum does two things:
	//   1. Drop any revision missing Ready pods on any listed role
	//      (rollout drift safety).
	//   2. Weighted-random-pick ONE surviving revision, weighted by the
	//      sum of Ready pod counts across every listed role, and keep
	//      only that revision's candidates.
	// Traffic converges on (sum(crossRolePods(rev)) / sum over all
	// revisions), independent of the picker downstream. The "sum" name
	// refers to the per-revision sum used as weight.
	// For A={prefill:2,decode:9} and B={prefill:1,decode:1}, the weights
	// are 11 and 2, producing shares of 11/13 and 2/13.
	GatingModeSum GatingMode = "sum"
	// GatingModeMaxRole applies the same coverage check as GatingModeSum, sums
	// each required role across every covered revision, and selects the role
	// with the largest total. Every revision is then weighted by its Ready pod
	// count for that same role. RequiredRoles order resolves equal totals.
	// ShareRole names the weighting role instead; coverage is unchanged.
	GatingModeMaxRole GatingMode = "max-role"
	// GatingModeDisabled turns off revision coverage and weighted selection.
	// Revision header filtering and response stamping remain enabled.
	GatingModeDisabled GatingMode = "disabled"
)

// Active reports whether revision gating is enabled.
func (g *RevisionGating) Active() bool {
	if g == nil {
		return false
	}
	switch g.Mode {
	case GatingModeSum, GatingModeMaxRole:
		return len(g.RequiredRoles) > 0
	case GatingModeDisabled:
		return false
	}
	return false
}

func (g *RevisionGating) trafficSplit() *TrafficSplit {
	if g == nil || !g.Active() {
		return nil
	}
	return g.TrafficSplit
}

func (g *RevisionGating) coordinationEnabled() bool {
	return g != nil && !g.DisableCoordination
}

// Validate performs static config checks and fills in label-key defaults.
func (c *Config) Validate() error {
	if _, err := labels.Parse(c.Scope.LabelSelector); err != nil {
		return fmt.Errorf("scope.labelSelector is not a valid label selector: %w", err)
	}

	if c.RevisionGating == nil {
		return errors.New("revisionGating is required")
	}
	if c.RevisionGating.RevisionHeaderName == "" {
		c.RevisionGating.RevisionHeaderName = DefaultRevisionHeader
	}
	if c.RevisionGating.RevisionLabelKey == "" {
		c.RevisionGating.RevisionLabelKey = DefaultRevisionLabel
	}
	if c.RevisionGating.RoleLabelKey == "" {
		c.RevisionGating.RoleLabelKey = DefaultRoleLabel
	}
	if c.RevisionGating.LocalCoordination && c.RevisionGating.DisableCoordination {
		return errors.New("revisionGating.localCoordination and revisionGating.disableCoordination are mutually exclusive")
	}
	switch c.RevisionGating.Mode {
	case GatingModeDisabled:
		// Nothing else to validate: disabled skips wiring.
	case GatingModeSum, GatingModeMaxRole:
		if c.Scope.LabelSelector == "" {
			return fmt.Errorf("scope.labelSelector is required when revisionGating.mode=%s", c.RevisionGating.Mode)
		}
		if len(c.RevisionGating.RequiredRoles) == 0 {
			return fmt.Errorf("revisionGating.requiredRoles must contain at least one role when revisionGating.mode=%s", c.RevisionGating.Mode)
		}
		seenRoles := make(map[string]struct{}, len(c.RevisionGating.RequiredRoles))
		for i, role := range c.RevisionGating.RequiredRoles {
			if role == "" {
				return fmt.Errorf("revisionGating.requiredRoles[%d] must not be empty", i)
			}
			if _, exists := seenRoles[role]; exists {
				return fmt.Errorf("revisionGating.requiredRoles contains duplicate role %q", role)
			}
			seenRoles[role] = struct{}{}
		}
	default:
		return fmt.Errorf("revisionGating.mode %q must be one of sum|max-role|disabled", c.RevisionGating.Mode)
	}

	if shareRole := c.RevisionGating.ShareRole; shareRole != "" {
		if c.RevisionGating.Mode != GatingModeMaxRole {
			return fmt.Errorf("revisionGating.shareRole requires revisionGating.mode=%s", GatingModeMaxRole)
		}
		if !slices.Contains(c.RevisionGating.RequiredRoles, shareRole) {
			return fmt.Errorf("revisionGating.shareRole %q must be one of revisionGating.requiredRoles", shareRole)
		}
	}

	if overflow := c.RevisionGating.Overflow; overflow != nil {
		if !c.RevisionGating.Active() {
			return fmt.Errorf("revisionGating.overflow requires revisionGating.mode %s or %s", GatingModeSum, GatingModeMaxRole)
		}
		if overflow.GuardPluginName == "" {
			return errors.New("revisionGating.overflow.guardPluginName is required")
		}
		if overflow.Role == "" {
			overflow.Role = DefaultOverflowRole
		}
		if !slices.Contains(c.RevisionGating.RequiredRoles, overflow.Role) {
			return fmt.Errorf("revisionGating.overflow.role %q must be one of revisionGating.requiredRoles", overflow.Role)
		}
	}

	if split := c.RevisionGating.TrafficSplit; split != nil {
		if !c.RevisionGating.Active() {
			return fmt.Errorf("revisionGating.trafficSplit requires revisionGating.mode %s or %s", GatingModeSum, GatingModeMaxRole)
		}
		if split.LabelKey == "" {
			split.LabelKey = DefaultSetNameLabel
		}
		for i := range split.Routes {
			route := &split.Routes[i]
			if split.LabelKey == DefaultSetNameLabel && route.To == "" {
				return fmt.Errorf("revisionGating.trafficSplit.routes[%d].to is required with labelKey %s: every DisaggregatedSet Pod carries it, so name the DisaggregatedSet", i, DefaultSetNameLabel)
			}
			if len(route.Values) == 0 {
				return fmt.Errorf("revisionGating.trafficSplit.routes[%d].values must list at least one value", i)
			}
			if slices.Contains(route.Values, "") {
				return fmt.Errorf("revisionGating.trafficSplit.routes[%d].values must not have an empty value", i)
			}
			route.Header = strings.ToLower(route.Header)
			if route.Header == "" {
				route.Header = metadata.FlowFairnessIDKey
			}
			route.valueSet = make(map[string]struct{}, len(route.Values))
			for _, value := range route.Values {
				route.valueSet[value] = struct{}{}
			}
		}
		sum := 0.0
		for class, percent := range split.Percent {
			if class == "" {
				return errors.New("revisionGating.trafficSplit.percent must not have an empty class")
			}
			if percent < 0 || percent > 100 {
				return fmt.Errorf("revisionGating.trafficSplit.percent[%q]=%v must be within [0, 100]", class, percent)
			}
			sum += percent
		}
		if sum > 100+percentRoundoff {
			return fmt.Errorf("revisionGating.trafficSplit.percent sums to %v, more than 100", sum)
		}
	}

	if affinity := c.RevisionGating.Affinity; affinity != nil {
		switch affinity.Mode {
		case "", AffinityModeNone:
			if len(affinity.Sources) > 0 {
				return fmt.Errorf("revisionGating.affinity.sources requires revisionGating.affinity.mode=%s", AffinityModePrefix)
			}
			if affinity.PrefixCache != nil {
				return fmt.Errorf("revisionGating.affinity.prefixCache requires revisionGating.affinity.mode=%s", AffinityModePrefix)
			}
			if affinity.Sticky != nil {
				return fmt.Errorf("revisionGating.affinity.sticky requires revisionGating.affinity.mode=%s", AffinityModePrefix)
			}
		case AffinityModePrefix:
			if err := sessionaffinity.ValidateSources(affinity.Sources); err != nil {
				return fmt.Errorf("revisionGating.affinity.%w", err)
			}
			if err := c.RevisionGating.validatePrefixCache(); err != nil {
				return err
			}
			if err := c.RevisionGating.validateSticky(); err != nil {
				return err
			}
		default:
			return fmt.Errorf("revisionGating.affinity.mode %q must be one of none|prefix", affinity.Mode)
		}
	}

	return nil
}

// validatePrefixCache checks affinity.prefixCache and fills in its defaults.
func (g *RevisionGating) validatePrefixCache() error {
	prefixCache := g.Affinity.PrefixCache
	if prefixCache == nil {
		return nil
	}
	if !g.Active() {
		return fmt.Errorf("revisionGating.affinity.prefixCache requires revisionGating.mode %s or %s", GatingModeSum, GatingModeMaxRole)
	}
	switch {
	case prefixCache.MinLeadBlocks < 0:
		return fmt.Errorf("revisionGating.affinity.prefixCache.minLeadBlocks must be positive, got %d", prefixCache.MinLeadBlocks)
	case prefixCache.MinLeadBlocks == 0:
		prefixCache.MinLeadBlocks = DefaultPrefixCacheMinLeadBlocks
	}
	if prefixCache.ShareSlack == nil {
		slack := DefaultPrefixCacheShareSlack
		prefixCache.ShareSlack = &slack
	}
	if slack := *prefixCache.ShareSlack; slack < 0 || slack > 1 {
		return fmt.Errorf("revisionGating.affinity.prefixCache.shareSlack must be between 0 and 1, got %v", slack)
	}
	return nil
}

// percents returns the percent of each listed class: every class a route
// targets is listed at 0, so it serves only routed requests, unless Percent
// gives it a percent.
func (s *TrafficSplit) percents(classes map[string]string) map[string]float64 {
	if s == nil || (len(s.Percent) == 0 && len(s.Routes) == 0) {
		return nil
	}
	if len(s.Routes) == 0 {
		return s.Percent
	}
	out := make(map[string]float64, len(s.Percent)+len(s.Routes))
	for _, route := range s.Routes {
		if route.To != "" {
			out[route.To] = 0
			continue
		}
		for _, class := range classes {
			if class != "" {
				out[class] = 0
			}
		}
	}
	maps.Copy(out, s.Percent)
	return out
}

// targets reports whether route sends requests to class.
func (r TrafficRoute) targets(class string) bool {
	if r.To == "" {
		return class != ""
	}
	return class == r.To
}

// validateSticky checks affinity.sticky and fills in its defaults.
func (g *RevisionGating) validateSticky() error {
	sticky := g.Affinity.Sticky
	if sticky == nil {
		return nil
	}
	if !g.Active() {
		return fmt.Errorf("revisionGating.affinity.sticky requires revisionGating.mode %s or %s", GatingModeSum, GatingModeMaxRole)
	}
	if sticky.IdleTTL == nil {
		sticky.IdleTTL = &metav1.Duration{Duration: DefaultStickyIdleTTL}
	}
	if ttl := sticky.IdleTTL.Duration; ttl < MinStickyIdleTTL || ttl > MaxStickyIdleTTL {
		return fmt.Errorf("revisionGating.affinity.sticky.idleTTL must be in [%s, %s], got %s: "+
			"a use reaches peers only with the table's next refresh, once a second, so a shorter idleTTL can expire a busy session on a peer",
			MinStickyIdleTTL, MaxStickyIdleTTL, ttl)
	}
	if sticky.MaxSessions == 0 {
		sticky.MaxSessions = DefaultStickyMaxSessions
	}
	if sticky.MaxSessions < 0 || sticky.MaxSessions > MaxStickyMaxSessions {
		return fmt.Errorf("revisionGating.affinity.sticky.maxSessions must be in [1, %d], got %d", MaxStickyMaxSessions, sticky.MaxSessions)
	}
	if sticky.Timeout == nil {
		sticky.Timeout = &metav1.Duration{Duration: DefaultStickyTimeout}
	}
	if timeout := sticky.Timeout.Duration; timeout <= 0 || timeout > MaxStickyTimeout {
		return fmt.Errorf("revisionGating.affinity.sticky.timeout must be in (0, %s], got %s", MaxStickyTimeout, timeout)
	}
	return nil
}

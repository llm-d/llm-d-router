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
	"sync"

	"github.com/prometheus/client_golang/prometheus"
	compbasemetrics "k8s.io/component-base/metrics"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const metricsPrefix = "disaggregatedset"

var (
	strictRevisionNoMatchTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      metricsPrefix + "_strict_revision_no_match_total",
			Help: metricsutil.HelpMsgWithStability(
				"Strict revision selections that matched no endpoint and failed closed.",
				compbasemetrics.ALPHA,
			),
		},
		[]string{"plugin_type", "plugin_name"},
	)

	revisionOverflowTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      metricsPrefix + "_revision_overflow_total",
			Help: metricsutil.HelpMsgWithStability(
				"Requests sent away from their drawn revision because its endpoints of the overflow role had no room.",
				compbasemetrics.ALPHA,
			),
		},
		[]string{"plugin_type", "plugin_name", "from_revision", "to_revision"},
	)

	revisionGatingShare = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      metricsPrefix + "_revision_gating_share",
			Help: metricsutil.HelpMsgWithStability(
				"Current weighted revision gating share from 0 to 1; incomplete revisions have share 0.",
				compbasemetrics.ALPHA,
			),
		},
		[]string{"plugin_type", "plugin_name", "mode", "revision"},
	)

	revisionSelectionTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      metricsPrefix + "_revision_selection_total",
			Help: metricsutil.HelpMsgWithStability(
				"Requests screened onto a revision, by the source of the revision choice.",
				compbasemetrics.ALPHA,
			),
		},
		[]string{"plugin_type", "plugin_name", "revision", "source"},
	)
	revisionStickyTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      metricsPrefix + "_revision_sticky_total",
			Help: metricsutil.HelpMsgWithStability(
				"Sticky revision assignment events that are not selections: full shards, failed first assignments, failed publishes and sessions served before the table loaded.",
				compbasemetrics.ALPHA,
			),
		},
		[]string{"plugin_type", "plugin_name", "outcome"},
	)
	revisionStickySessions = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      metricsPrefix + "_revision_sticky_sessions",
			Help: metricsutil.HelpMsgWithStability(
				"Sessions used within idleTTL whose sticky revision assignment this replica holds, including those adopted from peers.",
				compbasemetrics.ALPHA,
			),
		},
		[]string{"plugin_type", "plugin_name"},
	)
	revisionCacheAffinityTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      metricsPrefix + "_revision_cache_affinity_total",
			Help: metricsutil.HelpMsgWithStability(
				"Prefix cache affinity lookups for requests with no affinity key, by outcome.",
				compbasemetrics.ALPHA,
			),
		},
		[]string{"plugin_type", "plugin_name", "outcome"},
	)
)

// selectionSource labels how the Screener chose a request's revision.
type selectionSource string

const (
	// sourceHeader is a strict revision header.
	sourceHeader selectionSource = "header"
	// sourceCoordinated is a revision already stored under the decision ID.
	sourceCoordinated selectionSource = "coordinated"
	// sourceSession is affinity keyed on a session identifier.
	sourceSession selectionSource = "session"
	// sourcePrefix is affinity keyed on the text conversation prefix.
	sourcePrefix selectionSource = "prefix"
	// sourceCache is prefix cache affinity: the revision holding the longest
	// cached prefix of a request with no affinity key.
	sourceCache selectionSource = "cache"
	// sourceRandom is a weighted random draw: affinity is off or the request
	// has nothing to key on.
	sourceRandom selectionSource = "random"
	// sourceSingle is the only covered revision, so no draw was made.
	sourceSingle selectionSource = "single"
	// sourceSticky is the revision already assigned to the session by sticky
	// affinity.
	sourceSticky selectionSource = "sticky"
)

// stickyOutcome labels sticky assignment events that are not selections.
type stickyOutcome string

const (
	// stickyFull is a new session not stored because its shard is full.
	stickyFull stickyOutcome = "full"
	// stickyCoordinationError is a first assignment whose GetOrSet failed.
	stickyCoordinationError stickyOutcome = "coordination_error"
	// stickyPublishError is a publish of the table that failed.
	stickyPublishError stickyOutcome = "publish_error"
	// stickyNotLoaded is a session served by rendezvous, and not stored,
	// because the table had not loaded the peers' assignments.
	stickyNotLoaded stickyOutcome = "not_loaded"
)

var registerMetricsOnce sync.Once

func registerMetrics() {
	registerMetricsOnce.Do(func() {
		ctrlmetrics.Registry.MustRegister(
			strictRevisionNoMatchTotal,
			revisionOverflowTotal,
			revisionGatingShare,
			revisionSelectionTotal,
			revisionCacheAffinityTotal,
			revisionStickyTotal,
			revisionStickySessions,
		)
	})
}

func recordCacheOutcome(pluginName string, outcome cacheOutcome) {
	revisionCacheAffinityTotal.WithLabelValues(PluginType, pluginName, string(outcome)).Inc()
}

func recordSticky(pluginName string, outcome stickyOutcome) {
	revisionStickyTotal.WithLabelValues(PluginType, pluginName, string(outcome)).Inc()
}

func recordStickySessions(pluginName string, sessions int) {
	revisionStickySessions.WithLabelValues(PluginType, pluginName).Set(float64(sessions))
}

func recordStrictRevisionNoMatch(pluginName string) {
	strictRevisionNoMatchTotal.WithLabelValues(PluginType, pluginName).Inc()
}

func recordRevisionSelection(pluginName, revision string, source selectionSource) {
	revisionSelectionTotal.WithLabelValues(PluginType, pluginName, revision, string(source)).Inc()
}

func recordRevisionOverflow(pluginName, from, to string) {
	revisionOverflowTotal.WithLabelValues(PluginType, pluginName, from, to).Inc()
}

func recordRevisionGatingShares(
	pluginName string,
	mode GatingMode,
	previous revisionDistribution,
	current revisionDistribution,
) {
	for revision := range previous.roleCounts {
		if _, exists := current.roleCounts[revision]; !exists {
			revisionGatingShare.DeleteLabelValues(PluginType, pluginName, string(mode), revision)
			revisionOverflowTotal.DeletePartialMatch(prometheus.Labels{"plugin_name": pluginName, "from_revision": revision})
			revisionOverflowTotal.DeletePartialMatch(prometheus.Labels{"plugin_name": pluginName, "to_revision": revision})
			revisionSelectionTotal.DeletePartialMatch(prometheus.Labels{"plugin_name": pluginName, "revision": revision})
		}
	}
	for revision := range current.roleCounts {
		revisionGatingShare.WithLabelValues(PluginType, pluginName, string(mode), revision).Set(current.shares[revision])
	}
}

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

// The Screener's handling of each sticky table outcome, its publisher and its
// readiness.

import (
	"context"
	"errors"
	"strings"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/local"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentidentity"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/screener/disaggregatedsetrollout/stickytable"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/util/sessionaffinity"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

func stickyCount(outcome stickyOutcome) float64 {
	return testutil.ToFloat64(revisionStickyTotal.WithLabelValues(PluginType, "test-screener", string(outcome)))
}

// evenShares are the shares of v1 and v2 with 2 prefill and 2 decode Pods
// each.
var evenShares = map[string]float64{"v1": 0.5, "v2": 0.5}

// newEvenStickyScreener returns a sticky Screener over v1 and v2 at even
// shares.
func newEvenStickyScreener(ctx context.Context, t *testing.T, syncer fwkdl.CrossReplicaSyncer) *Screener {
	t.Helper()
	screener := newStickyScreenerIn(ctx, t, stickyConfig(), syncer)
	setRevisionPods(t, screener, "v1", 2, 2, true)
	setRevisionPods(t, screener, "v2", 2, 2, true)
	return screener
}

func TestStickyAffinityServesAnUncoveredReceivedAssignmentByRendezvousBeforeTheTableLoads(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		syncer := &peerShardSyncer{LocalSyncer: local.NewLocalSyncer("l", "a")}
		screener := newEvenStickyScreener(t.Context(), t, syncer)
		s := sessionRendezvousOn(t, screener, evenShares, "v1")
		now := time.Now().UnixNano()
		syncer.set(mustKey(t, screener, sessionTurn(s, 0)), stickytable.Entry{Revision: "v3", AssignedAt: now, Replica: 2, UsedAt: now})
		before := stickyCount(stickyNotLoaded)
		require.Equal(t, "v1", screenedRevision(t, screener, sessionTurn(s, 1), candidatePool(1, 1)),
			"a received assignment to an uncovered revision was not replaced by rendezvous")
		require.InDelta(t, 1, stickyCount(stickyNotLoaded)-before, 0, "the session was not counted as served before the table loaded")
		require.Zero(t, screener.sticky.Len(), "a session was stored before the table loaded")
	})
}

func TestStickyAffinityServesAFullShardsNewSessionByRendezvous(t *testing.T) {
	screener := newEvenStickyScreener(t.Context(), t, local.NewLocalSyncer("l", "a"))
	// A table with no capacity rejects every new session.
	screener.sticky = stickytable.New(stickytable.Config{StateKey: "full", Replica: 1, IdleTTL: time.Minute, MaxSessions: 0, Timeout: time.Second})
	s := sessionRendezvousOn(t, screener, evenShares, "v2")
	before, notLoaded := stickyCount(stickyFull), stickyCount(stickyNotLoaded)
	require.Equal(t, "v2", screenedRevision(t, screener, sessionTurn(s, 0), candidatePool(1, 1)), "a full shard's new session was not served by rendezvous")
	require.InDelta(t, 1, stickyCount(stickyFull)-before, 0, "the full shard was not counted")
	require.InDelta(t, 0, stickyCount(stickyNotLoaded)-notLoaded, 0, "a loaded table counted a session as served before it loaded")
	require.Zero(t, screener.sticky.Len())
}

// failingCoordinator shares state with peers, holds no peer snapshot, and
// fails every GetOrSet of a sticky first assignment.
// Request coordination by decision ID goes through to the LocalSyncer.
type failingCoordinator struct {
	*local.LocalSyncer
}

var errStoreUnavailable = errors.New("store unavailable")

func (s failingCoordinator) GetOrSet(ctx context.Context, key fwkdl.StateKey, id string, candidate any) (any, bool, error) {
	if strings.HasSuffix(string(key), ":first") {
		return nil, false, errStoreUnavailable
	}
	return s.LocalSyncer.GetOrSet(ctx, key, id, candidate)
}

func (failingCoordinator) PeerSnapshot(fwkdl.CrossReplicaSpec, string) (any, uint64, bool) {
	return nil, 0, false
}

func TestStickyAffinityServesTheLocalPickWhenCoordinationFails(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		screener := newEvenStickyScreener(t.Context(), t, failingCoordinator{local.NewLocalSyncer("l", "a")})
		s := sessionRendezvousOn(t, screener, evenShares, "v2")
		// The table counts as loaded after the bound, so a new session
		// coordinates.
		require.Error(t, screener.CheckReady())
		time.Sleep(stickyLoadTimeout)
		var logs stickyLogs
		before, notLoaded := stickyCount(stickyCoordinationError), stickyCount(stickyNotLoaded)
		got := screener.Screen(logs.context(t.Context()), sessionTurn(s, 0), candidatePool(1, 1))
		require.NotEmpty(t, got)
		require.Equal(t, "v2", got[0].GetMetadata().Labels[testRevLabel], "a failed coordination did not fall back to the local pick")
		require.InDelta(t, 1, stickyCount(stickyCoordinationError)-before, 0, "the failed coordination was not counted")
		require.InDelta(t, 0, stickyCount(stickyNotLoaded)-notLoaded, 0, "a loaded table counted a session as served before it loaded")
		lines, _ := logs.matching("Sticky first assignment failed")
		require.Len(t, lines, 1, "the failed coordination was not logged once")
		require.Contains(t, lines[0], errStoreUnavailable.Error())
		entry, ok := assignment(screener.sticky, nil, mustKey(t, screener, sessionTurn(s, 0)), time.Now(), time.Hour)
		require.True(t, ok && entry.Revision == "v2", "the local pick was not stored")
	})
}

func TestStickyAFailedPublishIsCountedAndLogged(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var logs stickyLogs
		screener := newEvenStickyScreener(logs.context(t.Context()), t, unreachableSyncer{local.NewLocalSyncer("l", "a")})
		before := stickyCount(stickyPublishError)
		_ = screener.CheckReady()
		time.Sleep(stickyPublishInterval)
		synctest.Wait()
		require.InDelta(t, 1, stickyCount(stickyPublishError)-before, 0, "the failed publish was not counted once")
		lines, _ := logs.matching("Publishing the sticky revision table failed")
		require.Len(t, lines, 1, "the failed publish was not logged once")
		require.Contains(t, lines[0], "store unreachable")
	})
}

func TestStickyThePublisherStopsWithThePlugin(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		syncer := &publishCounter{LocalSyncer: local.NewLocalSyncer("l", "a")}
		screener := newEvenStickyScreener(ctx, t, syncer)
		_ = screener.CheckReady()
		time.Sleep(stickyPublishInterval)
		synctest.Wait()
		require.NotZero(t, syncer.shards.Load(), "the publisher did not publish")
		cancel()
		synctest.Wait()
		published := syncer.shards.Load()
		time.Sleep(10 * stickyPublishInterval)
		synctest.Wait()
		require.Equal(t, published, syncer.shards.Load(), "the publisher kept publishing after the plugin stopped")
	})
}

func TestStickyOffIsReadyWithASharingSyncer(t *testing.T) {
	screener := newStickyScreener(t, prefixAffinityConfig(), unreachableSyncer{local.NewLocalSyncer("l", "a")})
	require.NoError(t, screener.CheckReady(), "a Screener without sticky assignment waited for a table")
}

func TestStickyAffinityLeavesAnUnkeyedRequestAlone(t *testing.T) {
	screener := newEvenStickyScreener(t.Context(), t, local.NewLocalSyncer("l", "a"))
	request := chatRequest(nil)
	_, source := screener.affinityKey(t.Context(), request)
	require.Equal(t, sourceRandom, source, "the request has an affinity key, so the test shows nothing")
	require.NotEmpty(t, screener.Screen(context.Background(), request, candidatePool(1, 1)))
	require.Zero(t, screener.sticky.Len(), "an unkeyed request was stored")
}

func TestStickyAffinityResolvesAnUnkeyedRequestOnce(t *testing.T) {
	config := stickyConfig()
	config.RevisionGating.Affinity.Sources = []sessionaffinity.SessionIDSource{{Attribute: agentidentity.PluginType}}
	screener := newStickyScreener(t, config, nil)
	setRevisionPods(t, screener, "v1", 2, 2, true)
	setRevisionPods(t, screener, "v2", 2, 2, true)
	request := chatRequest(nil)
	// Resolving a source whose attribute is not a string logs it, so the log
	// lines count the resolutions.
	request.PutAttribute(agentidentity.AgentIdentityKey, 1)
	var logs stickyLogs
	require.NotEmpty(t, screener.Screen(logs.contextAt(t.Context(), logging.DEBUG), request, candidatePool(1, 1)))
	lines, _ := logs.matching("attribute is not a string")
	require.Len(t, lines, 1, "the affinity key was not resolved once")
}

func TestStickyTheOutcomeCounterIsRegistered(t *testing.T) {
	registerMetrics()
	recordSticky("test-screener", stickyFull)
	recordStickySessions("test-screener", 1)
	for _, metric := range []string{"_revision_sticky_total", "_revision_sticky_sessions"} {
		name := prometheus.BuildFQName("", eppmetrics.LLMDRouterEndpointPickerSubsystem, metricsPrefix+metric)
		count, err := testutil.GatherAndCount(ctrlmetrics.Registry, name)
		require.NoError(t, err)
		require.NotZero(t, count, "%s is not in the collector registry", name)
	}
}

// TestStickySessionsGaugeFollowsTheTable checks the gauge with a peer's
// sessions, and on a replica that shares its table with no one.
func TestStickySessionsGaugeFollowsTheTable(t *testing.T) {
	gauge := func() float64 {
		return testutil.ToFloat64(revisionStickySessions.WithLabelValues(PluginType, "test-screener"))
	}
	t.Run("shared", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			syncer := &peerShardSyncer{LocalSyncer: local.NewLocalSyncer("l", "a")}
			now := time.Now().UnixNano()
			syncer.set(7, stickytable.Entry{Revision: "v1", AssignedAt: now, Replica: 2, UsedAt: now})
			screener := newEvenStickyScreener(t.Context(), t, syncer)
			_ = screener.CheckReady()
			time.Sleep(stickySessionsInterval)
			synctest.Wait()
			require.InDelta(t, 1, gauge(), 0, "the session adopted from a peer was not counted")
		})
	})
	t.Run("not_shared", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			screener := newEvenStickyScreener(t.Context(), t, nil)
			for s := range 3 {
				screenedRevision(t, screener, sessionTurn(s, 0), candidatePool(1, 1))
			}
			time.Sleep(stickySessionsInterval)
			synctest.Wait()
			require.InDelta(t, 3, gauge(), 0, "the sessions of a replica with no syncer were not counted")
			// No publish drops the idle sessions here.
			time.Sleep(screener.config.RevisionGating.Affinity.Sticky.IdleTTL.Duration)
			synctest.Wait()
			require.InDelta(t, 0, gauge(), 0, "idle sessions were still counted")
		})
	})
}

func TestStickyWithoutAHandleStillAssigns(t *testing.T) {
	screener := newEvenStickyScreener(t.Context(), t, nil)
	screener.handle = nil
	screenedRevision(t, screener, sessionTurn(0, 0), candidatePool(1, 1))
	require.Equal(t, 1, screener.sticky.Len(), "the session was not stored")
}

func TestStickyIsOffWithoutPrefixAffinity(t *testing.T) {
	gating := &RevisionGating{Affinity: &RevisionAffinity{Mode: AffinityModeNone, Sticky: &RevisionStickyAffinity{}}}
	require.Nil(t, gating.sticky(), "sticky assignment is on without prefix affinity")
	gating.Affinity.Mode = AffinityModePrefix
	require.NotNil(t, gating.sticky())
}

// localPublishCounter counts publishes to a syncer that shares no state with
// peers.
type localPublishCounter struct {
	*local.LocalSyncer
	shards atomic.Int64
}

func (s *localPublishCounter) Set(ctx context.Context, spec fwkdl.CrossReplicaSpec, id string) error {
	s.shards.Add(1)
	return s.LocalSyncer.Set(ctx, spec, id)
}

func TestStickyASyncerThatSharesNothingIsNotPublishedTo(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		syncer := &localPublishCounter{LocalSyncer: local.NewLocalSyncer("l", "a")}
		screener := newEvenStickyScreener(t.Context(), t, syncer)
		require.NoError(t, screener.CheckReady())
		time.Sleep(4 * stickyPublishInterval)
		synctest.Wait()
		require.Zero(t, syncer.shards.Load(), "the table was published to a syncer that shares nothing")
	})
}

// blockingCoordinator shares state with peers and holds every GetOrSet of a
// sticky first assignment until the call's context ends.
type blockingCoordinator struct {
	*local.LocalSyncer
}

func (s blockingCoordinator) GetOrSet(ctx context.Context, key fwkdl.StateKey, id string, candidate any) (any, bool, error) {
	if strings.HasSuffix(string(key), ":first") {
		<-ctx.Done()
		return nil, false, ctx.Err()
	}
	return s.LocalSyncer.GetOrSet(ctx, key, id, candidate)
}

func (blockingCoordinator) PeerSnapshot(fwkdl.CrossReplicaSpec, string) (any, uint64, bool) {
	return nil, 0, false
}

func TestStickyTheTableTakesTheConfiguredLimits(t *testing.T) {
	config := stickyConfig()
	require.NoError(t, config.Validate())
	sticky := config.RevisionGating.Affinity.Sticky
	sticky.IdleTTL.Duration = time.Minute
	sticky.MaxSessions = stickytable.Shards
	sticky.Timeout.Duration = 200 * time.Millisecond

	t.Run("idle_ttl", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			table := newStickyTable("test-screener", config)
			_, _, err := table.Assign(t.Context(), nil, 7, everyRevision, pickRevision("v1"))
			require.NoError(t, err)
			time.Sleep(time.Minute)
			require.Equal(t, 1, table.Sessions(), "a session expired within idleTTL")
			time.Sleep(time.Second)
			require.Zero(t, table.Sessions(), "a session outlived idleTTL")
		})
	})
	t.Run("max_sessions", func(t *testing.T) {
		table := newStickyTable("test-screener", config)
		// With one entry a shard, a second key in a shard finds it full.
		_, _, err := table.Assign(t.Context(), nil, 0, everyRevision, pickRevision("v1"))
		require.NoError(t, err)
		_, _, err = table.Assign(t.Context(), nil, stickytable.Shards, everyRevision, pickRevision("v1"))
		require.ErrorIs(t, err, stickytable.ErrFull)
	})
	t.Run("timeout", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			table := newStickyTable("test-screener", config)
			start := time.Now()
			_, _, err := table.Assign(t.Context(), blockingCoordinator{local.NewLocalSyncer("l", "a")}, 7, everyRevision, pickRevision("v1"))
			require.ErrorIs(t, err, context.DeadlineExceeded)
			require.Equal(t, sticky.Timeout.Duration, time.Since(start), "the first assignment did not wait the configured timeout")
		})
	})
}

func TestStickyAffinityWithOneRevisionIsASingleSelection(t *testing.T) {
	resetMetrics(t)
	screener := newStickyScreener(t, stickyConfig(), local.NewLocalSyncer("l", "a"))
	setRevisionPods(t, screener, "v1", 2, 2, true)
	require.Equal(t, "v1", screenedRevision(t, screener, sessionTurn(0, 0), candidatePool(1, 1)))
	require.InDelta(t, 1, selectionCount("v1", sourceSingle), 0, "a selection among one revision was not counted as single")
}

func TestStickyEachScreenerAssignsUnderAReplicaIDOfItsOwn(t *testing.T) {
	config := stickyConfig()
	require.NoError(t, config.Validate())
	ids := map[uint64]bool{}
	for range 4 {
		table := newStickyTable("test-screener", config)
		_, _, err := table.Assign(t.Context(), nil, 7, everyRevision, pickRevision("v1"))
		require.NoError(t, err)
		entry, ok := assignment(table, nil, 7, time.Now(), time.Hour)
		require.True(t, ok)
		require.NotZero(t, entry.Replica, "an assignment carries no replica ID")
		ids[entry.Replica] = true
	}
	require.Len(t, ids, 4, "two Screeners assigned under one replica ID, so their tie-break is not by replica")
}

// selections counts the selections of every revision from source.
func selections(source selectionSource) float64 {
	return selectionCount("v1", source) + selectionCount("v2", source) + selectionCount("v3", source)
}

func TestStickyAFirstAssignmentKeepsTheSourceOfItsKey(t *testing.T) {
	resetMetrics(t)
	config := prefixAffinityConfig(testSources...)
	config.RevisionGating.Affinity.Sticky = &RevisionStickyAffinity{}
	screener := newStickyScreener(t, config, local.NewLocalSyncer("l", "a"))
	setRevisionPods(t, screener, "v1", 2, 2, true)
	setRevisionPods(t, screener, "v2", 2, 2, true)

	screenedRevision(t, screener, chatRequest(map[string]string{testSessionHeader: "session-a"}, chatMessage("user", "hi")), candidatePool(1, 1))
	require.InDelta(t, 1, selections(sourceSession), 0, "a first assignment keyed by a session ID was not counted as a session selection")
	screenedRevision(t, screener, sessionTurn(0, 0), candidatePool(1, 1))
	require.InDelta(t, 1, selections(sourcePrefix), 0, "a first assignment keyed by a prefix was not counted as a prefix selection")
	require.Zero(t, selections(sourceSticky), "a first assignment was counted as sticky")
}

func TestStickyAffinityNarrowedRequestAmongSeveralRevisionsIsNotSticky(t *testing.T) {
	resetMetrics(t)
	screener := newStickyScreener(t, stickyConfig(), local.NewLocalSyncer("l", "a"))
	for _, revision := range []string{"v1", "v2", "v3"} {
		setRevisionPods(t, screener, revision, 2, 2, true)
	}
	full := []fwksched.Endpoint{endpoint("v1-0", revLabels("v1")), endpoint("v2-0", revLabels("v2")), endpoint("v3-0", revLabels("v3"))}
	narrowed := full[1:]
	s := -1
	for candidate := range testSessions {
		if screenedRevision(t, screener, sessionTurn(candidate, 0), full) == "v1" {
			s = candidate
			break
		}
	}
	require.NotEqual(t, -1, s, "no session started on v1")

	// The data plane offers one request only v2 and v3 endpoints, although
	// v1 stays covered.
	sticky, prefix := selections(sourceSticky), selections(sourcePrefix)
	got := screenedRevision(t, screener, sessionTurn(s, 1), narrowed)
	require.Contains(t, []string{"v2", "v3"}, got)
	require.InDelta(t, 0, selections(sourceSticky)-sticky, 0, "a request served away from its assignment was counted as sticky")
	require.InDelta(t, 1, selections(sourcePrefix)-prefix, 0, "a request served away from its assignment was not counted by its key")
	require.Equal(t, "v1", screenedRevision(t, screener, sessionTurn(s, 2), full), "the narrowed request changed the assignment")
}

func TestStickyIsConfiguredThroughTheFactory(t *testing.T) {
	raw := []byte(`{
		"scope": {"labelSelector": "disaggregatedset.x-k8s.io/name=my-set"},
		"revisionGating": {
			"mode": "sum",
			"requiredRoles": ["prefill", "decode"],
			"affinity": {
				"mode": "prefix",
				"sticky": {"idleTTL": "5m", "maxSessions": 128, "timeout": "100ms"}
			}
		}
	}`)
	plugin, err := Factory("rollout-screener", fwkplugin.StrictDecoder(raw), fwkplugin.NewEppHandle(t.Context(), nil))
	require.NoError(t, err)
	screener := plugin.(*Screener)
	require.NotNil(t, screener.sticky, "the factory built no sticky table")
	require.Equal(t, RevisionStickyAffinity{
		IdleTTL:     &metav1.Duration{Duration: 5 * time.Minute},
		MaxSessions: 128,
		Timeout:     &metav1.Duration{Duration: 100 * time.Millisecond},
	}, *screener.config.RevisionGating.Affinity.Sticky)

	setRevisionPods(t, screener, "v1", 2, 2, true)
	screenedRevision(t, screener, sessionTurn(0, 0), candidatePool(1, 0))
	require.Equal(t, 1, screener.sticky.Len(), "a session served by the configured Screener was not stored")
}

// gatedFailingCoordinator shares state with peers and holds every GetOrSet
// of a sticky first assignment until the test closes release, then fails it.
type gatedFailingCoordinator struct {
	*local.LocalSyncer
	entered chan struct{}
	release chan struct{}
}

func (s gatedFailingCoordinator) GetOrSet(ctx context.Context, key fwkdl.StateKey, id string, candidate any) (any, bool, error) {
	if strings.HasSuffix(string(key), ":first") {
		s.entered <- struct{}{}
		<-s.release
		return nil, false, errStoreUnavailable
	}
	return s.LocalSyncer.GetOrSet(ctx, key, id, candidate)
}

func (gatedFailingCoordinator) PeerSnapshot(fwkdl.CrossReplicaSpec, string) (any, uint64, bool) {
	return nil, 0, false
}

func TestStickyAShardThatFillsWhileCoordinationFailsRecordsBoth(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		syncer := gatedFailingCoordinator{LocalSyncer: local.NewLocalSyncer("l", "a"), entered: make(chan struct{}), release: make(chan struct{})}
		screener := newEvenStickyScreener(t.Context(), t, syncer)
		// One entry a shard, so the shard of the session has one slot.
		screener.sticky = stickytable.New(stickytable.Config{StateKey: "full", Replica: 1, IdleTTL: time.Minute, MaxSessions: stickytable.Shards, Timeout: time.Second})
		require.Error(t, screener.CheckReady())
		time.Sleep(stickyLoadTimeout)
		key := mustKey(t, screener, sessionTurn(0, 0))
		var logs stickyLogs
		full, failed := stickyCount(stickyFull), stickyCount(stickyCoordinationError)
		served := make(chan []fwksched.Endpoint)
		go func() { served <- screener.Screen(logs.context(t.Context()), sessionTurn(0, 0), candidatePool(1, 1)) }()
		<-syncer.entered
		// Another key of the shard takes its slot while GetOrSet runs.
		_, _, err := screener.sticky.Assign(t.Context(), nil, key+stickytable.Shards, everyRevision, pickRevision("v1"))
		require.NoError(t, err)
		close(syncer.release)
		require.NotEmpty(t, <-served, "the session was not served")
		require.InDelta(t, 1, stickyCount(stickyFull)-full, 0, "the full shard was not counted")
		require.InDelta(t, 1, stickyCount(stickyCoordinationError)-failed, 0, "the failed coordination was not counted")
		lines, _ := logs.matching("Sticky first assignment failed")
		require.Len(t, lines, 1, "the failed coordination was not logged once")
		require.Contains(t, lines[0], errStoreUnavailable.Error())
	})
}

func TestStickyWithoutErrFullKeepsEveryOtherError(t *testing.T) {
	other := errors.New("store unavailable")
	for name, tc := range map[string]struct {
		err  error
		want error
	}{
		"no_error":            {nil, nil},
		"err_full":            {stickytable.ErrFull, nil},
		"err_full_joined":     {errors.Join(stickytable.ErrFull), nil},
		"another_error":       {other, other},
		"err_full_and_others": {errors.Join(stickytable.ErrFull, other), other},
	} {
		t.Run(name, func(t *testing.T) {
			got := withoutErrFull(tc.err)
			if tc.want == nil {
				require.NoError(t, got)
				return
			}
			require.ErrorIs(t, got, tc.want)
			require.NotErrorIs(t, got, stickytable.ErrFull)
		})
	}
}

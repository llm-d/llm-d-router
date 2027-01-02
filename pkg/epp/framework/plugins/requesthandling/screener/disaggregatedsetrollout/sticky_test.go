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
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/labels"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/local"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/screener/disaggregatedsetrollout/stickytable"
)

// testSessions is how many sessions a sticky test screens.
const testSessions = 400

// surgeShares are the shares of v1 with 3 prefill and 3 decode Pods and v2
// with 1 of each, in sum mode.
var surgeShares = map[string]float64{"v1": 0.75, "v2": 0.25}

func stickyConfig() Config {
	config := prefixAffinityConfig()
	config.RevisionGating.Affinity.Sticky = &RevisionStickyAffinity{}
	return config
}

// countingSyncer counts GetOrSet calls on a shared LocalSyncer, and
// separately those for sticky first assignments.
type countingSyncer struct {
	*local.LocalSyncer
	calls       atomic.Int64
	stickyCalls atomic.Int64
}

func (s *countingSyncer) GetOrSet(ctx context.Context, key fwkdl.StateKey, id string, candidate any) (any, bool, error) {
	s.calls.Add(1)
	if strings.HasSuffix(string(key), ":first") {
		s.stickyCalls.Add(1)
	}
	return s.LocalSyncer.GetOrSet(ctx, key, id, candidate)
}

func newSharedSyncer() *countingSyncer {
	return &countingSyncer{LocalSyncer: local.NewLocalSyncer("shared", "shared")}
}

func newStickyScreener(t *testing.T, config Config, syncer fwkdl.CrossReplicaSyncer) *Screener {
	t.Helper()
	return newStickyScreenerIn(t.Context(), t, config, syncer)
}

// newStickyScreenerIn returns a Screener whose handle context is ctx, which
// carries its logger and ends its publisher.
func newStickyScreenerIn(ctx context.Context, t *testing.T, config Config, syncer fwkdl.CrossReplicaSyncer) *Screener {
	t.Helper()
	if err := config.Validate(); err != nil {
		t.Fatal(err)
	}
	scope, err := labels.Parse(config.Scope.LabelSelector)
	if err != nil {
		t.Fatal(err)
	}
	handle := fwkplugin.NewEppHandle(ctx, nil)
	if syncer != nil {
		handle.SetCrossReplicaSyncer(syncer)
	}
	return newScreener("test-screener", config, scope, handle)
}

// setRevisionPods sets the readiness of prefill and decode Pods of revision.
func setRevisionPods(t *testing.T, screener *Screener, revision string, prefill, decode int, ready bool) {
	t.Helper()
	for role, count := range map[string]int{"prefill": prefill, "decode": decode} {
		for i := range count {
			pod := readyPod(fmt.Sprintf("%s-%s-%d", revision, role, i), revision, role)
			if !ready {
				pod = notReadyPod(pod.Name, revision, role)
			}
			seedPods(t, screener, pod)
		}
	}
}

var testRequestSeq atomic.Int64

// sessionTurn returns turn n of a session under a request ID of its own.
func sessionTurn(session, n int) *fwksched.InferenceRequest {
	turns := sessionTurns(session)
	request := turns[min(n, len(turns)-1)]
	request.Headers[reqcommon.RequestIDHeaderKey] = fmt.Sprintf("session-%d-turn-%d-%d", session, n, testRequestSeq.Add(1))
	return request
}

// rendezvousRevision is the revision weighted rendezvous picks for session.
func rendezvousRevision(t *testing.T, screener *Screener, shares map[string]float64, session int) string {
	t.Helper()
	return pickRendezvousRevision(shares, mustKey(t, screener, sessionTurn(session, 0)))
}

func TestStickyAffinityKeepsLiveSessionsThroughASurge(t *testing.T) {
	screener := newStickyScreener(t, stickyConfig(), nil)
	setRevisionPods(t, screener, "v1", 3, 3, true)
	pool := candidatePool(1, 1)
	for s := range testSessions {
		if got := screenedRevision(t, screener, sessionTurn(s, 0), pool); got != "v1" {
			t.Fatalf("session %d started on %s, want v1", s, got)
		}
	}

	setRevisionPods(t, screener, "v2", 1, 1, true)
	moved := 0
	stickyBefore := selectionCount("v1", sourceSticky)
	for s := range testSessions {
		if rendezvousRevision(t, screener, surgeShares, s) == "v2" {
			moved++
		}
		if got := screenedRevision(t, screener, sessionTurn(s, 1), pool); got != "v1" {
			t.Fatalf("live session %d moved to %s", s, got)
		}
	}
	if moved == 0 {
		t.Fatal("rendezvous moves no live session, so the test shows nothing")
	}
	if got := selectionCount("v1", sourceSticky) - stickyBefore; got != testSessions {
		t.Fatalf("counted %v sticky selections, want %d", got, testSessions)
	}

	const newSessions = 400
	onV2 := 0
	for s := testSessions; s < testSessions+newSessions; s++ {
		if screenedRevision(t, screener, sessionTurn(s, 0), pool) == "v2" {
			onV2++
		}
	}
	if share := float64(onV2) / newSessions; share < 0.18 || share > 0.32 {
		t.Fatalf("new sessions on v2: %.3f, want 0.25 +/- 0.07", share)
	}
}

func TestStickyAffinityCoverageLossMovesKeysOnce(t *testing.T) {
	screener := newStickyScreener(t, stickyConfig(), nil)
	setRevisionPods(t, screener, "v1", 2, 2, true)
	setRevisionPods(t, screener, "v2", 2, 2, true)
	pool := candidatePool(1, 1)
	startedOnV1 := 0
	for s := range testSessions {
		if screenedRevision(t, screener, sessionTurn(s, 0), pool) == "v1" {
			startedOnV1++
		}
	}
	if startedOnV1 == 0 {
		t.Fatal("no session started on v1")
	}

	setRevisionPods(t, screener, "v1", 0, 2, false)
	for s := range testSessions {
		if got := screenedRevision(t, screener, sessionTurn(s, 1), pool); got != "v2" {
			t.Fatalf("session %d served by %s while v1 has no Ready decode Pod", s, got)
		}
	}

	setRevisionPods(t, screener, "v1", 0, 2, true)
	for s := range testSessions {
		if got := screenedRevision(t, screener, sessionTurn(s, 2), pool); got != "v2" {
			t.Fatalf("session %d returned to %s after v1 regained coverage", s, got)
		}
	}
}

func TestStickyAffinityNarrowedRequestKeepsTheAssignment(t *testing.T) {
	screener := newStickyScreener(t, stickyConfig(), nil)
	setRevisionPods(t, screener, "v1", 2, 2, true)
	setRevisionPods(t, screener, "v2", 2, 2, true)
	pool := candidatePool(1, 1)
	var onV1 []int
	for s := range testSessions {
		if screenedRevision(t, screener, sessionTurn(s, 0), pool) == "v1" {
			onV1 = append(onV1, s)
		}
	}
	if len(onV1) == 0 {
		t.Fatal("no session started on v1")
	}

	// The data plane offers one request only v2 endpoints, although v1 stays
	// covered.
	for _, s := range onV1 {
		if got := screenedRevision(t, screener, sessionTurn(s, 1), candidatePool(0, 1)); got != "v2" {
			t.Fatalf("session %d served by %s from v2 endpoints only", s, got)
		}
	}
	for _, s := range onV1 {
		if got := screenedRevision(t, screener, sessionTurn(s, 2), pool); got != "v1" {
			t.Fatalf("session %d served by %s with the full pool, want its assigned v1", s, got)
		}
	}
}

func TestStickyAffinityOverflowKeepsTheStoredRevision(t *testing.T) {
	config := overflowConfig()
	config.RevisionGating.Affinity = &RevisionAffinity{Mode: AffinityModePrefix, Sticky: &RevisionStickyAffinity{}}
	screener := seededOverflowScreener(t, config)
	stored := make([]string, testSessions)
	for s := range testSessions {
		stored[s] = screenedRevision(t, screener, sessionTurn(s, 0), overflowPool(0, 0))
	}
	// Growing v2 makes rendezvous pick v2 for some sessions assigned v1, so
	// only the stored assignment brings them back to v1.
	setRevisionPods(t, screener, "v2", 6, 6, true)
	grown := map[string]float64{"v1": 0.25, "v2": 0.75}
	var onV1 []int
	for s := range testSessions {
		if stored[s] == "v1" && rendezvousRevision(t, screener, grown, s) == "v2" {
			onV1 = append(onV1, s)
		}
	}
	if len(onV1) == 0 {
		t.Fatal("no session assigned v1 would move under the grown shares, so the test shows nothing")
	}

	for _, s := range onV1 {
		if got := screenedRevision(t, screener, sessionTurn(s, 1), overflowPool(testOverflowLimit, 0)); got != "v2" {
			t.Fatalf("session %d served by %s while v1 is full, want overflow to v2", s, got)
		}
	}
	for _, s := range onV1 {
		if got := screenedRevision(t, screener, sessionTurn(s, 2), overflowPool(0, 0)); got != "v1" {
			t.Fatalf("session %d served by %s after v1 has room again, want its stored v1", s, got)
		}
	}
}

func TestStickyAffinityDoesNotCoordinateThroughTheLocalSyncer(t *testing.T) {
	syncer := newSharedSyncer()
	screener := newStickyScreener(t, stickyConfig(), syncer)
	setRevisionPods(t, screener, "v1", 1, 1, true)
	setRevisionPods(t, screener, "v2", 3, 3, true)
	for s := range testSessions {
		screenedRevision(t, screener, sessionTurn(s, 0), candidatePool(1, 1))
	}
	if n := screener.sticky.Len(); n != testSessions {
		t.Fatalf("stored %d sessions, want %d", n, testSessions)
	}
	if calls := syncer.stickyCalls.Load(); calls != 0 {
		t.Fatalf("the local syncer, which never expires a key, got %d sticky GetOrSet calls", calls)
	}
}

func TestStickyAffinitySkipsRequestsWithNoCoveredEndpoint(t *testing.T) {
	syncer := newSharedSyncer()
	screener := newStickyScreener(t, stickyConfig(), syncer)
	setRevisionPods(t, screener, "v1", 2, 2, true)
	pool := []fwksched.Endpoint{endpoint("v3-prefill", revLabels("v3"))}
	if got := screenCandidates(t, screener, sessionTurn(0, 0), pool); len(got) != 0 {
		t.Fatalf("a pool with no covered revision served %v", got)
	}
	if calls := syncer.calls.Load(); calls != 0 {
		t.Fatalf("an unservable request called GetOrSet %d times, want 0", calls)
	}
	if n := screener.sticky.Len(); n != 0 {
		t.Fatalf("an unservable request stored %d sessions", n)
	}
}

func TestStickyAffinityStrictHeaderBypassesAssignment(t *testing.T) {
	syncer := newSharedSyncer()
	screener := newStickyScreener(t, stickyConfig(), syncer)
	setRevisionPods(t, screener, "v1", 3, 3, true)
	setRevisionPods(t, screener, "v2", 1, 1, true)
	for _, revision := range []string{"v1", "v2"} {
		request := sessionTurn(0, 0)
		request.Headers[DefaultRevisionHeader] = revision
		if got := screenedRevision(t, screener, request, candidatePool(1, 1)); got != revision {
			t.Fatalf("strict header %s served by %s", revision, got)
		}
	}
	if calls := syncer.calls.Load(); calls != 0 {
		t.Fatalf("strict headers called GetOrSet %d times, want 0", calls)
	}
	if n := screener.sticky.Len(); n != 0 {
		t.Fatalf("strict headers stored %d sessions", n)
	}
}

func TestStickyAffinityDecisionIDOutranksTheAssignment(t *testing.T) {
	screener := newStickyScreener(t, stickyConfig(), newSharedSyncer())
	setRevisionPods(t, screener, "v1", 2, 2, true)
	setRevisionPods(t, screener, "v2", 2, 2, true)
	pool := candidatePool(1, 1)
	assigned := map[string]int{}
	for s := range testSessions {
		assigned[screenedRevision(t, screener, sessionTurn(s, 0), pool)] = s
	}
	onV1, onV2 := assigned["v1"], assigned["v2"]

	first := sessionTurn(onV2, 1)
	first.Headers[reqcommon.RevisionDecisionIDHeaderKey] = "decision"
	if got := screenedRevision(t, screener, first, pool); got != "v2" {
		t.Fatalf("first part served by %s, want v2", got)
	}
	later := sessionTurn(onV1, 1)
	later.Headers[reqcommon.RevisionDecisionIDHeaderKey] = "decision"
	if got := screenedRevision(t, screener, later, pool); got != "v2" {
		t.Fatalf("later part served by %s, want the decided v2", got)
	}
	if got := screenedRevision(t, screener, sessionTurn(onV1, 2), pool); got != "v1" {
		t.Fatalf("the next turn served by %s, want its assigned v1", got)
	}
}

func TestStickyStateKeyIsScopedByNameAndSelector(t *testing.T) {
	base := stickyConfig()
	other := stickyConfig()
	other.Scope.LabelSelector = "app=other"
	otherRevisionLabel := stickyConfig()
	otherRevisionLabel.RevisionGating.RevisionLabelKey = "example.com/other-revision"
	otherRoleLabel := stickyConfig()
	otherRoleLabel.RevisionGating.RoleLabelKey = "example.com/other-role"
	keys := map[fwkdl.StateKey]string{}
	for label, key := range map[string]fwkdl.StateKey{
		"base":                 stickyStateKey("a", base),
		"other name":           stickyStateKey("b", base),
		"other selector":       stickyStateKey("a", other),
		"other revision label": stickyStateKey("a", otherRevisionLabel),
		"other role label":     stickyStateKey("a", otherRoleLabel),
	} {
		if previous, dup := keys[key]; dup {
			t.Fatalf("%s and %s share the state key %s", label, previous, key)
		}
		keys[key] = label
	}
}

func TestStickyAffinityIsOffUnlessConfigured(t *testing.T) {
	if screener := newStickyScreener(t, prefixAffinityConfig(), nil); screener.sticky != nil {
		t.Fatal("sticky assignment is on without affinity.sticky")
	}
}

// unreachableSyncer shares state with peers but fails every publish, as a
// syncer whose store is unreachable.
type unreachableSyncer struct {
	*local.LocalSyncer
}

func (unreachableSyncer) SetBatch(_ context.Context, _ fwkdl.CrossReplicaSpec, ids []string, _ time.Duration) map[string]error {
	failures := map[string]error{}
	for _, id := range ids {
		failures[id] = errors.New("store unreachable")
	}
	return failures
}

func (unreachableSyncer) PeerSnapshot(fwkdl.CrossReplicaSpec, string) (any, uint64, bool) {
	return nil, 0, false
}

func TestStickyAffinityBeforeTheTableLoads(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		screener := newStickyScreener(t, stickyConfig(), unreachableSyncer{local.NewLocalSyncer("l", "a")})
		setRevisionPods(t, screener, "v1", 2, 2, true)
		setRevisionPods(t, screener, "v2", 2, 2, true)
		if screener.CheckReady() == nil {
			t.Fatal("ready before the table loaded the peers' assignments")
		}
		before := stickyCount(stickyNotLoaded)
		shares := map[string]float64{"v1": 0.5, "v2": 0.5}
		for s := range 20 {
			if got, want := screenedRevision(t, screener, sessionTurn(s, 0), candidatePool(1, 1)), rendezvousRevision(t, screener, shares, s); got != want {
				t.Fatalf("session %d served by %s before the table loaded, want rendezvous %s", s, got, want)
			}
		}
		if n := screener.sticky.Len(); n != 0 {
			t.Fatalf("stored %d sessions before the table loaded", n)
		}
		if got := stickyCount(stickyNotLoaded) - before; got != 20 {
			t.Fatalf("counted %v sessions served before the table loaded, want 20", got)
		}
		time.Sleep(stickyLoadTimeout)
		if err := screener.CheckReady(); err != nil {
			t.Fatalf("not ready after stickyLoadTimeout: %v", err)
		}
		// After the bound, sessions are stored, so a replica with no peers
		// keeps them.
		screenedRevision(t, screener, sessionTurn(0, 0), candidatePool(1, 1))
		if n := screener.sticky.Len(); n != 1 {
			t.Fatalf("stored %d sessions after stickyLoadTimeout, want 1", n)
		}
	})
}

// publishCounter is a syncer that shares state with peers and counts the
// shards published through it.
type publishCounter struct {
	*local.LocalSyncer
	shards atomic.Int64
}

func (s *publishCounter) Set(ctx context.Context, spec fwkdl.CrossReplicaSpec, id string) error {
	s.shards.Add(1)
	return s.LocalSyncer.Set(ctx, spec, id)
}

func (*publishCounter) PeerSnapshot(fwkdl.CrossReplicaSpec, string) (any, uint64, bool) {
	return nil, 0, false
}

func TestStickyPublisherStartsAfterTheConfigSetsTheSyncer(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		config := stickyConfig()
		if err := config.Validate(); err != nil {
			t.Fatal(err)
		}
		scope, err := labels.Parse(config.Scope.LabelSelector)
		if err != nil {
			t.Fatal(err)
		}
		handle := fwkplugin.NewEppHandle(t.Context(), nil)
		screener := newScreener("test-screener", config, scope, handle)
		// The config loader sets the syncer after it builds the plugins.
		syncer := &publishCounter{LocalSyncer: local.NewLocalSyncer("l", "a")}
		handle.SetCrossReplicaSyncer(syncer)
		_ = screener.CheckReady()
		time.Sleep(stickyPublishInterval)
		synctest.Wait()
		if syncer.shards.Load() == 0 {
			t.Fatal("the publisher did not publish through the syncer the config set")
		}
	})
}

// peerShardSyncer shares state with peers and serves a peer snapshot of one
// shard only, so the table never loads.
type peerShardSyncer struct {
	*local.LocalSyncer
	mu    sync.Mutex
	id    string
	shard stickytable.Shard
}

func (s *peerShardSyncer) set(key uint64, entry stickytable.Entry) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.id, s.shard = stickytable.ShardID(key), stickytable.Shard{key: entry}
}

func (s *peerShardSyncer) PeerSnapshot(_ fwkdl.CrossReplicaSpec, id string) (any, uint64, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.shard == nil || id != s.id {
		return nil, 0, false
	}
	return s.shard, 1, true
}

// sessionRendezvousOn returns a session that weighted rendezvous serves on
// revision under shares.
func sessionRendezvousOn(t *testing.T, screener *Screener, shares map[string]float64, revision string) int {
	t.Helper()
	for s := range testSessions {
		if rendezvousRevision(t, screener, shares, s) == revision {
			return s
		}
	}
	t.Fatalf("no session is served on %s by rendezvous", revision)
	return 0
}

func TestStickyAffinityKeepsAKnownSessionLiveWhileTheTableLoads(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		syncer := &peerShardSyncer{LocalSyncer: local.NewLocalSyncer("l", "a")}
		screener := newStickyScreener(t, stickyConfig(), syncer)
		setRevisionPods(t, screener, "v1", 2, 2, true)
		setRevisionPods(t, screener, "v2", 2, 2, true)
		// A peer holds the session on v2, where rendezvous would not put it,
		// and its last use is one second from expiring.
		s := sessionRendezvousOn(t, screener, map[string]float64{"v1": 0.5, "v2": 0.5}, "v1")
		now := time.Now()
		idle := screener.config.RevisionGating.Affinity.Sticky.IdleTTL.Duration
		syncer.set(mustKey(t, screener, sessionTurn(s, 0)), stickytable.Entry{
			Revision: "v2", AssignedAt: now.Add(-idle).UnixNano(), Replica: 2, UsedAt: now.Add(-idle + time.Second).UnixNano(),
		})
		require.Error(t, screener.CheckReady(), "the table loaded with one peer shard")
		require.Equal(t, "v2", screenedRevision(t, screener, sessionTurn(s, 1), candidatePool(1, 1)), "the received assignment was not kept")
		// The session is used again two seconds later, while the table still
		// loads.
		time.Sleep(2 * time.Second)
		require.Error(t, screener.CheckReady(), "the table loaded with one peer shard")
		require.Equal(t, "v2", screenedRevision(t, screener, sessionTurn(s, 2), candidatePool(1, 1)),
			"a session served while the table loaded expired although it was in use")
	})
}

// stickyLogs collects the lines a logger writes at default verbosity, the
// verbosity of a production logger.
type stickyLogs struct {
	mu    sync.Mutex
	lines []string
	at    []time.Time
}

func (l *stickyLogs) context(parent context.Context) context.Context {
	return l.contextAt(parent, logging.DEFAULT)
}

func (l *stickyLogs) contextAt(parent context.Context, verbosity int) context.Context {
	logger := funcr.New(func(_, args string) {
		l.mu.Lock()
		defer l.mu.Unlock()
		l.lines = append(l.lines, args)
		l.at = append(l.at, time.Now())
	}, funcr.Options{Verbosity: verbosity})
	return log.IntoContext(parent, logger)
}

// matching returns the lines that contain want, and when each was written.
func (l *stickyLogs) matching(want string) ([]string, []time.Time) {
	l.mu.Lock()
	defer l.mu.Unlock()
	var lines []string
	var at []time.Time
	for i, line := range l.lines {
		if strings.Contains(line, want) {
			lines, at = append(lines, line), append(at, l.at[i])
		}
	}
	return lines, at
}

const loadProgressLine = "The sticky revision table is still loading the peers' assignments"

func TestStickyALoadStillWaitingAfterASecondIsLogged(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var logs stickyLogs
		screener := newStickyScreenerIn(logs.context(t.Context()), t, stickyConfig(), unreachableSyncer{local.NewLocalSyncer("l", "a")})
		start := time.Now()
		require.Error(t, screener.CheckReady())
		time.Sleep(stickyLoadTimeout)
		synctest.Wait()
		lines, at := logs.matching(loadProgressLine)
		require.Len(t, lines, 1, "the load wait was not logged once")
		require.Equal(t, time.Second, at[0].Sub(start), "the load wait was logged after %s, want 1s", at[0].Sub(start))
	})
}

func TestStickyALoadThatTimesOutNamesThePeerDiscoverySetting(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var logs stickyLogs
		screener := newStickyScreenerIn(logs.context(t.Context()), t, stickyConfig(), unreachableSyncer{local.NewLocalSyncer("l", "a")})
		require.Error(t, screener.CheckReady())
		time.Sleep(stickyLoadTimeout - time.Nanosecond)
		synctest.Wait()
		lines, _ := logs.matching("includeNotReady")
		require.Empty(t, lines, "the load was reported as timed out early")
		time.Sleep(time.Nanosecond)
		synctest.Wait()
		lines, _ = logs.matching("includeNotReady")
		require.Len(t, lines, 1, "the timed out load was not logged once")
		require.NoError(t, screener.CheckReady())
	})
}

func TestStickyALoadWhosePluginStoppedIsNotLogged(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var logs stickyLogs
		ctx, cancel := context.WithCancel(logs.context(t.Context()))
		screener := newStickyScreenerIn(ctx, t, stickyConfig(), unreachableSyncer{local.NewLocalSyncer("l", "a")})
		_ = screener.CheckReady()
		cancel()
		time.Sleep(stickyLoadTimeout)
		synctest.Wait()
		lines, _ := logs.matching(loadProgressLine)
		require.Empty(t, lines, "a stopped plugin logged that its table still loads")
	})
}

func TestStickyAffinityUsesTheRequestsPodSnapshot(t *testing.T) {
	screener := newStickyScreener(t, stickyConfig(), nil)
	setRevisionPods(t, screener, "v1", 2, 2, true)
	setRevisionPods(t, screener, "v2", 2, 2, true)
	pool := candidatePool(1, 1)
	session := -1
	for s := range testSessions {
		if screenedRevision(t, screener, sessionTurn(s, 0), pool) == "v1" {
			session = s
			break
		}
	}
	if session < 0 {
		t.Fatal("no session started on v1")
	}
	// The request took its snapshot while v1 was covered, and v1 loses its
	// decode Pods before the sticky choice runs.
	snapshot := screener.distributionSnapshot()
	setRevisionPods(t, screener, "v1", 0, 2, false)
	request := sessionTurn(session, 1)
	key, source := screener.affinityKey(t.Context(), request)
	drawn, _, got := screener.chooseStickyRevision(t.Context(), request, pool, snapshot.shares, nil, snapshot.shares, snapshot.reachable, key, source)
	if drawn != "v1" || got != sourceSticky {
		t.Fatalf("the request got %s from %s, want v1 kept as its snapshot shows it covered", drawn, got)
	}
	if entry, _ := assignment(screener.sticky, nil, key, time.Now(), time.Hour); entry.Revision != "v1" || entry.Generation != 0 {
		t.Fatalf("the table holds %+v, want v1 not re-picked by a request that served v1", entry)
	}
}

func TestStickyAffinityRoutedRequestLeavesTheAssignment(t *testing.T) {
	screener := newStickyScreener(t, stickyConfig(), nil)
	setRevisionPods(t, screener, "v1", 2, 2, true)
	setRevisionPods(t, screener, "v2", 2, 2, true)
	pool := candidatePool(1, 1)
	snapshot := screener.distributionSnapshot()
	shares, reachable := snapshot.shares, snapshot.reachable
	first := sessionTurn(0, 0)
	key, _ := screener.affinityKey(t.Context(), first)
	assigned, _, _ := screener.chooseRevision(t.Context(), first, pool, shares, nil, shares, reachable)
	before, _ := assignment(screener.sticky, nil, key, time.Now(), time.Hour)
	if before.Revision != assigned {
		t.Fatalf("the first turn stored %+v, want %s", before, assigned)
	}
	other := "v1"
	if assigned == "v1" {
		other = "v2"
	}
	// A later turn routed to the other class is served there, and the session
	// keeps its assignment for its unrouted turns.
	drawn, _, _ := screener.chooseRevision(t.Context(), sessionTurn(0, 1), pool, map[string]float64{other: 1}, nil, map[string]float64{other: 1}, reachable)
	if drawn != other {
		t.Fatalf("the routed turn got %s, want %s", drawn, other)
	}
	// The routed turn is a use of the session, so only UsedAt may move.
	after, _ := assignment(screener.sticky, nil, key, time.Now(), time.Hour)
	if after.Revision != before.Revision || after.Generation != before.Generation || after.AssignedAt != before.AssignedAt {
		t.Fatalf("the routed turn changed the assignment from %+v to %+v", before, after)
	}
}

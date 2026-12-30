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

// The sticky table on two replicas, each with its own syncer: redis-syncer
// clients sharing one miniredis server, and p2p-syncers over loopback.

import (
	"bytes"
	"context"
	"encoding/gob"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	miniredisserver "github.com/alicebob/miniredis/v2/server"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/redis"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/screener/disaggregatedsetrollout/stickytable"
)

func everyRevision(string) bool { return true }

func exceptRevision(revision string) func(string) bool {
	return func(r string) bool { return r != revision }
}

func pickRevision(revision string) func() string { return func() string { return revision } }

// testClock is a clock tests advance by hand.
type testClock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *testClock) now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

func (c *testClock) advance(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.t = c.t.Add(d)
}

// aheadClock is the wall clock plus an offset tests advance by hand.
// The p2p-syncer's expiry runs on the wall clock, and tables that share an
// aheadClock order their assignments without a sleep.
type aheadClock struct {
	offset atomic.Int64
}

func (c *aheadClock) now() time.Time {
	return time.Now().Add(time.Duration(c.offset.Load()))
}

func (c *aheadClock) advance(d time.Duration) {
	c.offset.Add(int64(d))
}

// startMiniredis returns a miniredis server that accepts HPEXPIRE, which
// redis-syncer needs, by running it as HEXPIRE rounded up to seconds.
func startMiniredis(t *testing.T) *miniredis.Miniredis {
	t.Helper()
	server := miniredis.RunT(t)
	srv := server.Server()
	srv.SetPreHook(func(peer *miniredisserver.Peer, command string, args ...string) bool {
		if command != "HPEXPIRE" || len(args) < 2 {
			return false
		}
		millis, err := strconv.ParseInt(args[1], 10, 64)
		if err != nil {
			return false
		}
		rewritten := append([]string{"HEXPIRE", args[0], strconv.FormatInt((millis+999)/1000, 10)}, args[2:]...)
		srv.Dispatch(peer, rewritten)
		return true
	})
	return server
}

func newRedisSyncer(t *testing.T, server *miniredis.Miniredis) fwkdl.CrossReplicaSyncer {
	t.Helper()
	params := fmt.Sprintf(`{"address": %q, "stateTTL": "2s", "coordinationTTL": "3m"}`, server.Addr())
	plugin, err := redis.RedisSyncerFactory("redis", json.NewDecoder(strings.NewReader(params)), nil)
	require.NoError(t, err)
	return plugin.(fwkdl.CrossReplicaSyncer)
}

func newSyncedTable(replica uint64, now func() time.Time, refresh time.Duration) *stickytable.Table {
	return stickytable.New(stickytable.Config{
		StateKey:        "sticky",
		Replica:         replica,
		IdleTTL:         time.Hour,
		MaxSessions:     1 << 12,
		Timeout:         time.Second,
		RefreshInterval: refresh,
		Now:             now,
	})
}

// assignment returns key's assignment used within idleTTL, from the entry the
// table holds and, with a syncer, the peers' shard it last received.
func assignment(table *stickytable.Table, syncer fwkdl.CrossReplicaSyncer, key uint64, now time.Time, idleTTL time.Duration) (stickytable.Entry, bool) {
	id := stickytable.ShardID(key)
	held, _ := table.Spec().Read(id).(stickytable.Shard)
	shards := []stickytable.Shard{held}
	if reader, ok := syncer.(fwkdl.CrossReplicaPeerReader); ok {
		value, _, _ := reader.PeerSnapshot(table.Spec(), id)
		received, _ := value.(stickytable.Shard)
		shards = append(shards, received)
	}
	var found stickytable.Entry
	live := false
	for _, shard := range shards {
		entry, ok := shard[key]
		if !ok || now.UnixNano()-entry.UsedAt > idleTTL.Nanoseconds() {
			continue
		}
		if live {
			entry = stickytable.Merge(found, entry)
		}
		found, live = entry, true
	}
	return found, live
}

func publishAll(t *testing.T, pairs ...any) {
	t.Helper()
	for i := 0; i < len(pairs); i += 2 {
		require.NoError(t, pairs[i].(*stickytable.Table).Publish(context.Background(), pairs[i+1].(fwkdl.CrossReplicaSyncer)))
	}
}

func TestStickyRedisConcurrentFirstAssignmentsAgree(t *testing.T) {
	server := startMiniredis(t)
	syncerA, syncerB := newRedisSyncer(t, server), newRedisSyncer(t, server)
	a, b := newSyncedTable(1, nil, 0), newSyncedTable(2, nil, 0)
	ctx := context.Background()

	const keys = 200
	gotA, gotB := make([]string, keys), make([]string, keys)
	var wg sync.WaitGroup
	for key := range keys {
		wg.Go(func() { gotA[key], _, _ = a.Assign(ctx, syncerA, uint64(key), everyRevision, pickRevision("v1")) })
		wg.Go(func() { gotB[key], _, _ = b.Assign(ctx, syncerB, uint64(key), everyRevision, pickRevision("v2")) })
	}
	wg.Wait()
	for key := range keys {
		require.Equal(t, gotA[key], gotB[key], "replicas disagree on the first assignment of key %d", key)
	}
}

func TestStickyRedisAssignmentsBeforeASurgeHoldOnTheOtherReplica(t *testing.T) {
	server := startMiniredis(t)
	syncerA, syncerB := newRedisSyncer(t, server), newRedisSyncer(t, server)
	clock := &testClock{t: time.Unix(1000, 0)}
	a, b := newSyncedTable(1, clock.now, 0), newSyncedTable(2, clock.now, 0)
	ctx := context.Background()

	for key := range uint64(100) {
		rev, _, err := a.Assign(ctx, syncerA, key, everyRevision, pickRevision("v1"))
		require.NoError(t, err)
		require.Equal(t, "v1", rev)
	}
	// The coordination entries expire, so only the shared table can carry
	// the assignments.
	server.FastForward(3*time.Minute + time.Second)
	publishAll(t, a, syncerA, b, syncerB)

	for key := range uint64(100) {
		rev, reused, err := b.Assign(ctx, syncerB, key, everyRevision, pickRevision("v2"))
		require.NoError(t, err)
		require.True(t, reused, "key %d", key)
		require.Equal(t, "v1", rev, "key %d moved on the replica that had not seen it", key)
	}
}

func TestStickyRedisRepickReachesTheOtherReplicaByTheNextRefresh(t *testing.T) {
	server := startMiniredis(t)
	syncerA, syncerB := newRedisSyncer(t, server), newRedisSyncer(t, server)
	clock := &testClock{t: time.Unix(1000, 0)}
	a, b := newSyncedTable(1, clock.now, 0), newSyncedTable(2, clock.now, 0)
	ctx := context.Background()

	const key = 7
	_, _, err := a.Assign(ctx, syncerA, key, everyRevision, pickRevision("v1"))
	require.NoError(t, err)
	publishAll(t, a, syncerA, b, syncerB)

	clock.advance(250 * time.Millisecond)
	rev, _, err := a.Assign(ctx, syncerA, key, exceptRevision("v1"), pickRevision("v2"))
	require.NoError(t, err)
	require.Equal(t, "v2", rev)
	publishAll(t, a, syncerA)
	// redis-syncer reads peers when it writes, so b sees the re-pick on its
	// next refresh.
	clock.advance(stickytable.DefaultRefreshInterval)
	publishAll(t, b, syncerB)

	// v1 is covered again, and b's own copy still says v1 at generation 0.
	rev, reused, err := b.Assign(ctx, syncerB, key, everyRevision, pickRevision("v1"))
	require.NoError(t, err)
	require.True(t, reused)
	require.Equal(t, "v2", rev, "the re-pick did not reach the other replica")
}

func TestStickyRedisAssignmentsOutliveTheReplicaThatMadeThem(t *testing.T) {
	server := startMiniredis(t)
	syncerA, syncerB := newRedisSyncer(t, server), newRedisSyncer(t, server)
	clock := &testClock{t: time.Unix(1000, 0)}
	a, b := newSyncedTable(1, clock.now, 0), newSyncedTable(2, clock.now, 0)
	ctx := context.Background()

	const key = 7
	_, _, err := a.Assign(ctx, syncerA, key, everyRevision, pickRevision("v1"))
	require.NoError(t, err)
	publishAll(t, a, syncerA, b, syncerB)

	// Replica a exits: its published shards and the coordination entry
	// expire.
	server.FastForward(3*time.Minute + time.Second)
	clock.advance(stickytable.DefaultRefreshInterval)
	publishAll(t, b, syncerB)
	rev, reused, err := b.Assign(ctx, syncerB, key, everyRevision, pickRevision("v2"))
	require.NoError(t, err)
	require.True(t, reused)
	require.Equal(t, "v1", rev)
}

// testPeers is a fixed peer set.
type testPeers struct {
	mu    sync.Mutex
	peers []fwkdl.PeerMetadata
}

func (p *testPeers) Peers() []fwkdl.PeerMetadata {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([]fwkdl.PeerMetadata(nil), p.peers...)
}

// SelfID implements fwkdl.PeerSource.
// The zero value says that the discovery does not report it.
func (p *testPeers) SelfID() types.NamespacedName { return types.NamespacedName{} }

// Ready implements fwkdl.PeerSource.
// These peers are set by hand, so there is no discovery to wait for.
func (p *testPeers) Ready() <-chan struct{} { return nil }

func (p *testPeers) set(peers ...fwkdl.PeerMetadata) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.peers = peers
}

// p2pReplica is one EPP replica with a p2p-syncer and a sticky table.
type p2pReplica struct {
	name   string
	port   string
	syncer fwkdl.CrossReplicaSyncer
	peers  *testPeers
	table  *stickytable.Table
	clock  *aheadClock
	cancel context.CancelFunc
}

// p2pStateTTL is the p2p-syncer state TTL of these tests.
// The table refreshes every p2pRefresh, well within it.
const (
	p2pStateTTL = time.Second
	p2pRefresh  = 200 * time.Millisecond
)

func freePort(t *testing.T) string {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	_, port, _ := net.SplitHostPort(listener.Addr().String())
	require.NoError(t, listener.Close())
	return port
}

// portAttempts bounds how often a test draws a port again when another
// process took the one freePort returned before the syncer bound it.
const portAttempts = 5

func newP2PReplica(t *testing.T, clock *aheadClock, name string, replica uint64) *p2pReplica {
	t.Helper()
	for range portAttempts {
		r, start := newUnstartedP2PReplica(t, clock, name, replica)
		err := start()
		if !errors.Is(err, syscall.EADDRINUSE) {
			require.NoError(t, err)
			return r
		}
		r.cancel()
	}
	t.Fatalf("every port drawn for replica %s was taken", name)
	return nil
}

// newUnstartedP2PReplica returns a replica whose p2p-syncer does not run
// until start is called.
// Its table reads the time from clock.
func newUnstartedP2PReplica(t *testing.T, clock *aheadClock, name string, replica uint64) (*p2pReplica, func() error) {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	port := freePort(t)
	params := fmt.Sprintf(`{"port": %q, "stateTTL": %q, "refreshInterval": "20ms"}`, port, p2pStateTTL)
	handle := fwkplugin.NewEppHandle(ctx, nil)
	plugin, err := p2p.P2PSyncerFactory("p2p", json.NewDecoder(strings.NewReader(params)), handle)
	require.NoError(t, err)
	syncer := plugin.(fwkdl.CrossReplicaSyncer)
	peers := &testPeers{}
	syncer.(fwkdl.PeerConsumer).SetPeerSource(peers)
	r := &p2pReplica{
		name:   name,
		port:   port,
		syncer: syncer,
		peers:  peers,
		table:  newSyncedTable(replica, clock.now, p2pRefresh),
		clock:  clock,
		cancel: cancel,
	}
	return r, func() error { return syncer.(fwkdl.CrossReplicaStarter).Start(ctx) }
}

func meshP2P(replicas ...*p2pReplica) {
	for _, r := range replicas {
		var peers []fwkdl.PeerMetadata
		for _, other := range replicas {
			if other != r {
				peers = append(peers, fwkdl.PeerMetadata{
					ID:      types.NamespacedName{Namespace: "default", Name: other.name},
					Address: "127.0.0.1",
					Port:    other.port,
				})
			}
		}
		r.peers.set(peers...)
	}
}

func (r *p2pReplica) publish(t *testing.T) {
	t.Helper()
	require.NoError(t, r.table.Publish(context.Background(), r.syncer))
}

func (r *p2pReplica) lookup(key uint64) string {
	entry, ok := assignment(r.table, r.syncer, key, r.clock.now(), time.Hour)
	if !ok {
		return ""
	}
	return entry.Revision
}

func (r *p2pReplica) assign(t *testing.T, key uint64, covered func(string) bool, revision string) string {
	t.Helper()
	got, _, err := r.table.Assign(context.Background(), r.syncer, key, covered, pickRevision(revision))
	require.NoError(t, err)
	return got
}

// publishP2PUntil publishes from replicas every 50ms, as the Screener's
// publisher does every 250ms, until cond holds.
func publishP2PUntil(t *testing.T, cond func() bool, replicas ...*p2pReplica) {
	t.Helper()
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		for _, r := range replicas {
			assert.NoError(c, r.table.Publish(context.Background(), r.syncer))
		}
		assert.True(c, cond())
	}, 3*time.Second, 50*time.Millisecond)
}

func TestStickyP2PTableReachesAReplicaThatNeverSawTheSession(t *testing.T) {
	clock := &aheadClock{}
	a, b := newP2PReplica(t, clock, "a", 1), newP2PReplica(t, clock, "b", 2)
	meshP2P(a, b)
	require.Equal(t, "v1", a.assign(t, 7, everyRevision, "v1"))
	publishP2PUntil(t, func() bool { return b.lookup(7) == "v1" }, a, b)
	require.Equal(t, "v1", b.assign(t, 7, everyRevision, "v2"))
}

func TestStickyP2PConflictingFirstAssignmentsConvergeOnTheEarliest(t *testing.T) {
	clock := &aheadClock{}
	a, b := newP2PReplica(t, clock, "a", 1), newP2PReplica(t, clock, "b", 2)
	// Delivery is held: the replicas are not peers yet.
	require.Equal(t, "v1", a.assign(t, 7, everyRevision, "v1"))
	clock.advance(time.Millisecond)
	require.Equal(t, "v2", b.assign(t, 7, everyRevision, "v2"))

	meshP2P(a, b)
	publishP2PUntil(t, func() bool { return a.lookup(7) == "v1" && b.lookup(7) == "v1" }, a, b)
	require.Equal(t, "v1", b.assign(t, 7, everyRevision, "v2"))
	require.Equal(t, "v1", a.assign(t, 7, everyRevision, "v2"))
}

func TestStickyP2PDelayedOlderGenerationDoesNotWin(t *testing.T) {
	clock := &aheadClock{}
	a, b := newP2PReplica(t, clock, "a", 1), newP2PReplica(t, clock, "b", 2)
	require.Equal(t, "v1", a.assign(t, 7, everyRevision, "v1"))
	// v1 loses coverage on a, which re-picks the key.
	require.Equal(t, "v2", a.assign(t, 7, exceptRevision("v1"), "v2"))
	// Meanwhile b, cut off, assigns the key to v1 at generation 0 and uses it
	// later than a.
	clock.advance(time.Millisecond)
	require.Equal(t, "v1", b.assign(t, 7, everyRevision, "v1"))

	meshP2P(a, b)
	publishP2PUntil(t, func() bool { return a.lookup(7) == "v2" && b.lookup(7) == "v2" }, a, b)
	require.Equal(t, "v2", b.assign(t, 7, everyRevision, "v1"))
}

func TestStickyP2PAssignmentSurvivesTheReplicaThatMadeIt(t *testing.T) {
	clock := &aheadClock{}
	a, b := newP2PReplica(t, clock, "a", 1), newP2PReplica(t, clock, "b", 2)
	meshP2P(a, b)
	require.Equal(t, "v1", a.assign(t, 7, everyRevision, "v1"))
	publishP2PUntil(t, func() bool { return b.lookup(7) == "v1" }, a, b)
	// b adopts what it received on its next publish.
	b.publish(t)

	// Replica a exits; its values expire on b after stateTTL.
	a.cancel()
	b.peers.set()
	id := stickytable.ShardID(7)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		peer, _, _ := b.syncer.(fwkdl.CrossReplicaPeerReader).PeerSnapshot(b.table.Spec(), id)
		shard, _ := peer.(stickytable.Shard)
		_, held := shard[7]
		assert.False(c, held, "a's entry has not expired on b")
	}, 3*p2pStateTTL, 50*time.Millisecond)
	b.publish(t)
	require.Equal(t, "v1", b.assign(t, 7, everyRevision, "v2"))
}

func TestStickyP2PLookupSeesAPeerEntryBeforeAdoptingIt(t *testing.T) {
	clock := &aheadClock{}
	a, b := newP2PReplica(t, clock, "a", 1), newP2PReplica(t, clock, "b", 2)
	meshP2P(a, b)
	// b publishes its empty shards once, so it accepts a's shards.
	b.publish(t)
	require.Equal(t, "v1", a.assign(t, 7, everyRevision, "v1"))
	publishP2PUntil(t, func() bool { return b.lookup(7) == "v1" }, a)
	require.Zero(t, b.table.Len(), "b adopted without publishing")
	require.Equal(t, "v1", b.assign(t, 7, everyRevision, "v2"))
}

func TestStickyP2PUnchangedShardsDoNotExpireAtPeers(t *testing.T) {
	clock := &aheadClock{}
	a, b := newP2PReplica(t, clock, "a", 1), newP2PReplica(t, clock, "b", 2)
	meshP2P(a, b)
	b.publish(t)
	require.Equal(t, "v1", a.assign(t, 7, everyRevision, "v1"))
	publishP2PUntil(t, func() bool { return b.lookup(7) == "v1" }, a)

	// a keeps publishing with no change for three state TTLs.
	require.Never(t, func() bool {
		return a.table.Publish(context.Background(), a.syncer) != nil || b.lookup(7) != "v1"
	}, 3*p2pStateTTL, 50*time.Millisecond, "a publish failed or an unchanged shard expired at the peer")
}

func TestStickyP2PLateJoiningPeerGetsEveryShard(t *testing.T) {
	clock := &aheadClock{}
	a := newP2PReplica(t, clock, "a", 1)
	for key := range uint64(stickytable.Shards) {
		require.Equal(t, "v1", a.assign(t, key, everyRevision, "v1"))
	}
	// a sends its changes before b exists, so only refreshes can reach b.
	a.publish(t)
	a.publish(t)

	b := newP2PReplica(t, clock, "b", 2)
	meshP2P(a, b)
	b.publish(t)
	publishP2PUntil(t, func() bool {
		for key := range uint64(stickytable.Shards) {
			if b.lookup(key) != "v1" {
				return false
			}
		}
		return true
	}, a)
}

// TestStickyFullPublishFitsTheP2PQueue checks that one publish of a full
// table, with the largest entries, takes at most half the p2p-syncer's queue
// per peer.
// Every shard holds at most its share of MaxStickyMaxSessions, so it encodes
// one full shard of the largest entries and counts it once per shard.
func TestStickyFullPublishFitsTheP2PQueue(t *testing.T) {
	perShard := (MaxStickyMaxSessions + stickytable.Shards - 1) / stickytable.Shards
	largest := stickytable.Entry{
		Revision:   strings.Repeat("r", 63),
		Generation: math.MaxUint64,
		AssignedAt: math.MinInt64,
		Replica:    math.MaxUint64,
		UsedAt:     math.MinInt64,
	}
	shard := make(stickytable.Shard, perShard)
	for i := range uint64(perShard) {
		shard[math.MaxUint64-i] = largest
	}
	var buf bytes.Buffer
	require.NoError(t, gob.NewEncoder(&buf).Encode(shard))
	total := buf.Len() * stickytable.Shards
	t.Logf("a full publish of %d entries is at most %d bytes", perShard*stickytable.Shards, total)
	require.LessOrEqual(t, total, p2p.MaxQueuedBytes/2)
}

func TestStickyRedisReplicasAgreeOnFirstAssignment(t *testing.T) {
	server := startMiniredis(t)
	a := newStickyScreener(t, stickyConfig(), newRedisSyncer(t, server))
	b := newStickyScreener(t, stickyConfig(), newRedisSyncer(t, server))
	// Both publishers run before either waits for the other.
	_, _ = a.CheckReady(), b.CheckReady()
	waitStickyLoaded(t, a)
	waitStickyLoaded(t, b)
	require.True(t, a.sticky.Loaded() && b.sticky.Loaded(), "a replica loaded by the bound, not by its peer")
	// The replicas' Pod watches disagree: a sees v2 larger than b does.
	setRevisionPods(t, a, "v1", 1, 1, true)
	setRevisionPods(t, a, "v2", 3, 3, true)
	setRevisionPods(t, b, "v1", 3, 3, true)
	setRevisionPods(t, b, "v2", 1, 1, true)
	pool := candidatePool(1, 1)
	disagree := 0
	for s := range testSessions {
		first := screenedRevision(t, a, sessionTurn(s, 0), pool)
		require.Equal(t, first, screenedRevision(t, b, sessionTurn(s, 1), pool),
			"session %d started on %s on a and moved on b", s, first)
		if rendezvousRevision(t, b, surgeShares, s) != first {
			disagree++
		}
	}
	require.NotZero(t, disagree, "the replicas' rendezvous never disagrees, so the test shows nothing")
}

// waitStickyLoaded waits until screener reports ready, as the EPP's readiness
// probe does before it receives traffic.
func waitStickyLoaded(t *testing.T, screener *Screener) {
	t.Helper()
	if checker, ok := any(screener).(interface{ CheckReady() error }); ok {
		require.EventuallyWithT(t, func(c *assert.CollectT) { assert.NoError(c, checker.CheckReady()) }, 5*time.Second, 20*time.Millisecond)
	}
}

// heldSessions is how many sessions holdSessionsOn assigns.
const heldSessions = 100

// holdSessionsOn assigns heldSessions sessions to v1 in the table of another
// replica than b, and publishes it through syncerA until the test ends, as a
// Screener does.
func holdSessionsOn(t *testing.T, syncerA fwkdl.CrossReplicaSyncer, b *Screener) {
	t.Helper()
	a := stickytable.New(stickytable.Config{
		StateKey:    b.sticky.Spec().StateKey,
		Replica:     1,
		IdleTTL:     time.Hour,
		MaxSessions: 1 << 12,
		Timeout:     time.Second,
	})
	for s := range heldSessions {
		_, _, err := a.Assign(t.Context(), syncerA, mustKey(t, b, sessionTurn(s, 0)), everyRevision, pickRevision("v1"))
		require.NoError(t, err)
	}
	require.NoError(t, a.Publish(t.Context(), syncerA))
	ctx, cancel := context.WithCancel(t.Context())
	stopped := make(chan struct{})
	go func() {
		defer close(stopped)
		ticker := time.NewTicker(stickyPublishInterval)
		defer ticker.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
				// A failed publish is retried on the next tick, as the
				// Screener's publisher does.
				_ = a.Publish(ctx, syncerA)
			}
		}
	}()
	t.Cleanup(func() {
		cancel()
		<-stopped
	})
}

// assertFreshReplicaKeepsHeldSessions serves the next turn of each session
// held on another replica on b, a new replica that sees v2 at three times the
// share of v1.
// beforeB runs between the other replica's first publish and b's start.
func assertFreshReplicaKeepsHeldSessions(t *testing.T, syncerA fwkdl.CrossReplicaSyncer, b *Screener, beforeB func()) {
	t.Helper()
	holdSessionsOn(t, syncerA, b)
	beforeB()

	setRevisionPods(t, b, "v1", 1, 1, true)
	setRevisionPods(t, b, "v2", 3, 3, true)
	waitStickyLoaded(t, b)
	require.True(t, b.sticky.Loaded(), "b became ready by its load bound, not by loading a's shards")
	pool := candidatePool(1, 1)
	moved := 0
	for s := range heldSessions {
		if rendezvousRevision(t, b, map[string]float64{"v1": 0.25, "v2": 0.75}, s) == "v2" {
			moved++
		}
		require.Equal(t, "v1", screenedRevision(t, b, sessionTurn(s, 1), pool),
			"session %d held on another replica moved on a fresh replica's first request", s)
	}
	require.NotZero(t, moved, "rendezvous moves no session, so the test shows nothing")
}

func TestStickyRedisFreshReplicaGetsTheHeldRevision(t *testing.T) {
	server := startMiniredis(t)
	stickyKeys := func() int {
		n := 0
		for _, key := range server.Keys() {
			if strings.HasPrefix(key, "disaggregatedset-rollout-sticky:") && !strings.Contains(key, ":first") {
				n++
			}
		}
		return n
	}
	b := newStickyScreener(t, stickyConfig(), newRedisSyncer(t, server))
	assertFreshReplicaKeepsHeldSessions(t, newRedisSyncer(t, server), b, func() {
		require.EventuallyWithT(t, func(c *assert.CollectT) { assert.GreaterOrEqual(c, stickyKeys(), stickytable.Shards) }, 5*time.Second, 20*time.Millisecond)
		// The coordination entries expire, so only the shared table holds
		// the assignments, and a refreshes the shards the jump expired.
		server.FastForward(3*time.Minute + time.Second)
		require.EventuallyWithT(t, func(c *assert.CollectT) { assert.GreaterOrEqual(c, stickyKeys(), stickytable.Shards) }, 5*time.Second, 20*time.Millisecond)
	})
}

func TestStickyP2PFreshReplicaGetsTheHeldRevision(t *testing.T) {
	syncerA, syncerB := newScreenerP2PSyncer(t, "a"), newScreenerP2PSyncer(t, "b")
	meshP2PSyncers(syncerA, syncerB)
	// p2p-syncer has no GetOrSet, so request coordination is off, as the
	// config loader requires.
	config := stickyConfig()
	config.RevisionGating.DisableCoordination = true
	b := newStickyScreener(t, config, syncerB.syncer)
	assertFreshReplicaKeepsHeldSessions(t, syncerA.syncer, b, func() {})
}

// screenerP2PSyncer is a p2p-syncer with the default 2s state TTL, which the
// Screener's 1s refresh needs.
type screenerP2PSyncer struct {
	name   string
	port   string
	syncer fwkdl.CrossReplicaSyncer
	peers  *testPeers
}

func newScreenerP2PSyncer(t *testing.T, name string) *screenerP2PSyncer {
	t.Helper()
	for range portAttempts {
		ctx, cancel := context.WithCancel(t.Context())
		port := freePort(t)
		params := fmt.Sprintf(`{"port": %q}`, port)
		plugin, err := p2p.P2PSyncerFactory("p2p", json.NewDecoder(strings.NewReader(params)), fwkplugin.NewEppHandle(ctx, nil))
		require.NoError(t, err)
		syncer := plugin.(fwkdl.CrossReplicaSyncer)
		err = syncer.(fwkdl.CrossReplicaStarter).Start(ctx)
		if errors.Is(err, syscall.EADDRINUSE) {
			cancel()
			continue
		}
		require.NoError(t, err)
		t.Cleanup(cancel)
		peers := &testPeers{}
		syncer.(fwkdl.PeerConsumer).SetPeerSource(peers)
		return &screenerP2PSyncer{name: name, port: port, syncer: syncer, peers: peers}
	}
	t.Fatalf("every port drawn for replica %s was taken", name)
	return nil
}

func meshP2PSyncers(a, b *screenerP2PSyncer) {
	peer := func(s *screenerP2PSyncer) fwkdl.PeerMetadata {
		return fwkdl.PeerMetadata{ID: types.NamespacedName{Namespace: "default", Name: s.name}, Address: "127.0.0.1", Port: s.port}
	}
	a.peers.set(peer(b))
	b.peers.set(peer(a))
}

func TestStickyP2PNewAssignmentDoesNotWaitForTheNextTick(t *testing.T) {
	syncerA, syncerB := newScreenerP2PSyncer(t, "a"), newScreenerP2PSyncer(t, "b")
	meshP2PSyncers(syncerA, syncerB)
	config := stickyConfig()
	config.RevisionGating.DisableCoordination = true
	a := newStickyScreener(t, config, syncerA.syncer)
	b := newStickyScreener(t, config, syncerB.syncer)
	for _, screener := range []*Screener{a, b} {
		setRevisionPods(t, screener, "v1", 1, 1, true)
		// Each loads from the other, so both start before either is awaited.
		_ = screener.CheckReady()
	}
	waitStickyLoaded(t, a)
	waitStickyLoaded(t, b)
	pool := candidatePool(1, 0)
	const sessions = 20
	delays := make([]time.Duration, 0, sessions)
	for s := range sessions {
		require.Equal(t, "v1", screenedRevision(t, a, sessionTurn(s, 0), pool))
		assigned := time.Now()
		key := mustKey(t, b, sessionTurn(s, 1))
		require.Eventually(t, func() bool { _, ok := assignment(b.sticky, syncerB.syncer, key, time.Now(), time.Hour); return ok }, 5*time.Second, time.Millisecond)
		delays = append(delays, time.Since(assigned))
	}
	// The median leaves room for a slow runner, and is about half a tick when
	// assignments wait for one.
	slices.Sort(delays)
	require.Less(t, delays[len(delays)/2], stickyPublishInterval/4, "delays: %v", delays)
}

func TestStickyP2PTableIsNotLoadedBeforeAPeerIsReached(t *testing.T) {
	clock := &aheadClock{}
	a, start := newUnstartedP2PReplica(t, clock, "a", 1)
	// publishFor publishes a's table across three refreshes.
	publishFor := func() {
		for range 4 {
			a.publish(t)
			clock.advance(p2pRefresh)
		}
	}
	// Before Start the sends succeed and reach no one.
	publishFor()
	require.False(t, a.table.Loaded(), "the table loaded before the syncer started")

	// Started, with a peer discovered that does not listen yet.
	require.NoError(t, start())
	b, startB := newUnstartedP2PReplica(t, clock, "b", 2)
	meshP2P(a, b)
	publishFor()
	require.False(t, a.table.Loaded(), "the table loaded with no peer reached")

	// Once the peer runs and publishes its shards, the table loads.
	require.NoError(t, startB())
	publishP2PUntil(t, a.table.Loaded, a, b)
}

// With Ready-only peer discovery a joining p2p replica is not listed while it
// waits for the table, so it cannot load it before it is Ready.
// It is why the chart sets includeNotReady for p2p.
func TestStickyP2PAReplicaItsPeerDoesNotListCannotLoad(t *testing.T) {
	clock := &aheadClock{}
	a := newP2PReplica(t, clock, "a", 1)
	unlisted, listed := newP2PReplica(t, clock, "b", 2), newP2PReplica(t, clock, "c", 3)
	require.Equal(t, "v1", a.assign(t, 7, everyRevision, "v1"))
	// Both joining replicas list a, and a lists only one of them.
	meshP2P(a, unlisted)
	meshP2P(a, listed)

	// The listed one shows that a's shards have had the time to arrive.
	publishP2PUntil(t, listed.table.Loaded, a, unlisted, listed)
	require.Equal(t, "v1", listed.lookup(7))
	require.False(t, unlisted.table.Loaded(), "the table loaded from a peer that does not list the replica")
	require.Empty(t, unlisted.lookup(7))

	// Once a lists it, as after it turned Ready, it loads the table.
	meshP2P(a, unlisted)
	publishP2PUntil(t, unlisted.table.Loaded, a, unlisted)
	require.Equal(t, "v1", unlisted.lookup(7))
}

// assertPeerKeepsAFrequentSession uses a session on replica a every 20ms for
// three idle TTLs, and at least 5s, and checks that replica b sees it live
// from its second refresh on.
// Both tables publish every 250ms and refresh every second, as the Screener's
// do.
func assertPeerKeepsAFrequentSession(t *testing.T, idleTTL time.Duration) {
	t.Helper()
	server := startMiniredis(t)
	clock := &testClock{t: time.Unix(1000, 0)}
	newTable := func(replica uint64) *stickytable.Table {
		return stickytable.New(stickytable.Config{
			StateKey:    "sticky",
			Replica:     replica,
			IdleTTL:     idleTTL,
			MaxSessions: 1 << 12,
			Timeout:     time.Second,
			Now:         clock.now,
		})
	}
	a, b := newTable(1), newTable(2)
	syncerA, syncerB := newRedisSyncer(t, server), newRedisSyncer(t, server)
	ctx := context.Background()
	const key = 7
	_, _, err := a.Assign(ctx, syncerA, key, everyRevision, pickRevision("v1"))
	require.NoError(t, err)
	const step = 20 * time.Millisecond
	for elapsed := time.Duration(0); elapsed < max(3*idleTTL, 5*time.Second); elapsed += step {
		clock.advance(step)
		_, _, err := a.Assign(ctx, syncerA, key, everyRevision, pickRevision("v1"))
		require.NoError(t, err)
		if elapsed%(250*time.Millisecond) == 0 {
			publishAll(t, a, syncerA, b, syncerB)
			if elapsed >= 2*time.Second {
				entry, ok := assignment(b, syncerB, key, clock.now(), idleTTL)
				require.True(t, ok && entry.Revision == "v1",
					"a session used every %s on a looked expired on b after %s", step, elapsed)
			}
		}
	}
}

func TestStickyAFrequentSessionDoesNotExpireAtAPeerAtTheMinimumIdleTTL(t *testing.T) {
	assertPeerKeepsAFrequentSession(t, MinStickyIdleTTL)
}

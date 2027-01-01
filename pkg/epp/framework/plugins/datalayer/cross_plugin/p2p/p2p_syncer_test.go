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

package p2p

import (
	"bytes"
	"context"
	"encoding/gob"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net"
	"net/netip"
	"runtime"
	"runtime/pprof"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"testing/synctest"
	"time"
	"weak"

	"github.com/go-logr/logr"
	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/backoff"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/connectivity"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
	"google.golang.org/grpc/test/bufconn"
	"google.golang.org/protobuf/proto"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/internal/crossreplica"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/internal/v2pb"
)

const (
	testEndpointID = "vortex/backend-rank-0"
	testNamespace  = "router"
	eventually     = 3 * time.Second
	tick           = 5 * time.Millisecond
)

var testStateKey = fwkdl.StateKey("inflight:default")

// loads is one replica's live in-flight state, read through a spec like
// inflight-load-producer's.
type loads struct {
	mu     sync.Mutex
	values map[string]int64
}

func newLoads() *loads {
	return &loads{values: map[string]int64{}}
}

func (l *loads) set(endpointID string, requests int64) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.values[endpointID] = requests
}

func (l *loads) spec() fwkdl.CrossReplicaSpec {
	return fwkdl.CrossReplicaSpec{
		StateKey: testStateKey,
		Read: func(endpointID string) fwkdl.Cloneable {
			l.mu.Lock()
			defer l.mu.Unlock()
			return &attrconcurrency.InFlightLoad{Requests: l.values[endpointID]}
		},
		Aggregate: func(values []any) any {
			total := &attrconcurrency.InFlightLoad{}
			for _, v := range values {
				if ifl, ok := v.(*attrconcurrency.InFlightLoad); ok {
					total.Requests += ifl.Requests
					total.Tokens += ifl.Tokens
				}
			}
			return total
		},
	}
}

// staticPeers is a PeerSource whose set the test changes.
type staticPeers struct {
	mu    sync.Mutex
	peers []fwkdl.PeerMetadata
	// ready is closed when the test wants discovery to be ready.
	ready chan struct{}
}

func (p *staticPeers) Peers() []fwkdl.PeerMetadata {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([]fwkdl.PeerMetadata(nil), p.peers...)
}

func (p *staticPeers) SelfID() types.NamespacedName { return types.NamespacedName{} }

func (p *staticPeers) Ready() <-chan struct{} { return p.ready }

func (p *staticPeers) set(peers ...fwkdl.PeerMetadata) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.peers = peers
}

type replica struct {
	name   string
	syncer *P2PSyncer
	loads  *loads
	peers  *staticPeers
	cancel context.CancelFunc
}

func (r *replica) address() string {
	return r.syncer.listener.Addr().String()
}

func (r *replica) publish(t testing.TB) {
	t.Helper()
	require.Empty(t, r.syncer.SetBatch(context.Background(), r.loads.spec(), []string{testEndpointID}, time.Second))
}

func (r *replica) requests(endpointID string) int64 {
	value, ok, err := r.syncer.Get(context.Background(), r.loads.spec(), endpointID)
	if err != nil || !ok {
		return -1
	}
	return value.(*attrconcurrency.InFlightLoad).Requests
}

func (r *replica) link(peer string) *peerLink {
	r.syncer.linksMu.Lock()
	defer r.syncer.linksMu.Unlock()
	return r.syncer.links[types.NamespacedName{Namespace: testNamespace, Name: peer}]
}

// linkProtocol is the protocol version that r speaks to peer, which is v1 after a fallback.
func (r *replica) linkProtocol(peer string) string {
	return protocolLabels[r.link(peer).protocol()]
}

func peerOf(name, address string) fwkdl.PeerMetadata {
	host, port, _ := net.SplitHostPort(address)
	return fwkdl.PeerMetadata{ID: types.NamespacedName{Namespace: testNamespace, Name: name}, Address: host, Port: port}
}

func newReplica(t testing.TB, name string, stateTTL, refreshInterval time.Duration) *replica {
	t.Helper()
	return newReplicaAt(t, name, "127.0.0.1:0", stateTTL, refreshInterval)
}

func newReplicaAt(t testing.TB, name, listenAddress string, stateTTL, refreshInterval time.Duration) *replica {
	t.Helper()
	return newReplicaWithProtocol(t, name, protocolVersionV1, listenAddress, stateTTL, refreshInterval)
}

// protocolVersions are the outbound protocols of the tests that run over each of them.
var protocolVersions = []string{protocolVersionV1, protocolVersionV2}

func newReplicaWithProtocol(t testing.TB, name, protocolVersion, listenAddress string, stateTTL, refreshInterval time.Duration) *replica {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	syncer := newP2PSyncer(ctx, "p2p", name, listenAddress, "", stateTTL, refreshInterval)
	syncer.protocolVersion = protocolVersion
	require.NoError(t, syncer.Start(ctx))
	r := &replica{name: name, syncer: syncer, loads: newLoads(), peers: &staticPeers{ready: make(chan struct{})}, cancel: cancel}
	syncer.SetPeerSource(r.peers)
	t.Cleanup(cancel)
	return r
}

// allowLoopbackClient adds a peer at 127.0.0.1, the address a test's own
// client dials from, and waits until r's listener accepts it. The peer's port
// has no listener.
func allowLoopbackClient(t *testing.T, r *replica) {
	t.Helper()
	r.peers.set(peerOf("client", "127.0.0.1:1"))
	require.Eventually(t, func() bool { return r.syncer.isPeerAddress(netip.MustParseAddr("127.0.0.1")) }, eventually, tick)
}

// isPeerAddress reports whether s's listener accepts connections from addr.
func (s *P2PSyncer) isPeerAddress(addr netip.Addr) bool {
	peers := s.peerAddrs.Load()
	if peers == nil {
		return false
	}
	_, ok := (*peers)[addr]
	return ok
}

// mesh points every replica at every other one.
func mesh(replicas ...*replica) {
	for _, r := range replicas {
		var peers []fwkdl.PeerMetadata
		for _, other := range replicas {
			if other != r {
				peers = append(peers, peerOf(other.name, other.address()))
			}
		}
		r.peers.set(peers...)
	}
}

// publishUntil publishes from every replica until cond holds, as the
// publisher's tick does.
func publishUntil(t *testing.T, cond func() bool, replicas ...*replica) {
	t.Helper()
	require.Eventually(t, func() bool {
		for _, r := range replicas {
			r.publish(t)
		}
		return cond()
	}, eventually, tick)
}

func TestFactoryConfiguration(t *testing.T) {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	_, freePort, _ := net.SplitHostPort(listener.Addr().String())
	require.NoError(t, listener.Close())

	tests := []struct {
		name                 string
		params               string
		wantErr              string
		wantAcceptAnyAddress bool
		wantMaxEntries       int
	}{
		{name: "port required", params: `{}`, wantErr: "'port' parameter is required"},
		{name: "port out of range", params: `{"port": "70000"}`, wantErr: "port must be in the range"},
		{name: "unknown field", params: `{"port": "` + freePort + `", "address": "x"}`, wantErr: "invalid parameters"},
		{name: "invalid stateTTL", params: `{"port": "` + freePort + `", "stateTTL": "soon"}`, wantErr: "invalid stateTTL"},
		{name: "refresh not shorter than stateTTL", params: `{"port": "` + freePort + `", "stateTTL": "1s", "refreshInterval": "1s"}`, wantErr: "must be shorter than stateTTL"},
		{name: "valid", params: `{"port": "` + freePort + `", "stateTTL": "3s", "refreshInterval": "50ms"}`, wantMaxEntries: defaultMaxEntriesPerKey},
		{name: "accept_any_address", params: `{"port": "` + freePort + `", "stateTTL": "3s", "refreshInterval": "50ms", "acceptAnyAddress": true}`, wantAcceptAnyAddress: true, wantMaxEntries: defaultMaxEntriesPerKey},
		{name: "max_entries_per_key", params: `{"port": "` + freePort + `", "stateTTL": "3s", "refreshInterval": "50ms", "maxEntriesPerKey": 7}`, wantMaxEntries: 7},
		{name: "zero_max_entries_per_key", params: `{"port": "` + freePort + `", "stateTTL": "3s", "refreshInterval": "50ms", "maxEntriesPerKey": 0}`, wantMaxEntries: defaultMaxEntriesPerKey},
		{name: "negative_max_entries_per_key", params: `{"port": "` + freePort + `", "maxEntriesPerKey": -1}`, wantErr: "maxEntriesPerKey must not be negative"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			plugin, err := P2PSyncerFactory("p2p", json.NewDecoder(strings.NewReader(tt.params)), nil)
			if tt.wantErr != "" {
				require.ErrorContains(t, err, tt.wantErr)
				return
			}
			require.NoError(t, err)
			syncer := plugin.(*P2PSyncer)
			t.Cleanup(syncer.close)
			assert.Nil(t, syncer.listener, "the factory opens no port")
			assert.Equal(t, 3*time.Second, syncer.stateTTL)
			assert.Equal(t, 50*time.Millisecond, syncer.refreshInterval)
			assert.Equal(t, P2PSyncerType, syncer.TypedName().Type)
			assert.Equal(t, tt.wantAcceptAnyAddress, syncer.acceptAnyAddress)
			assert.Equal(t, tt.wantMaxEntries, syncer.maxEntriesPerKey)
		})
	}
}

func TestStartFailsWhenPortInUse(t *testing.T) {
	held, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	t.Cleanup(func() { _ = held.Close() })
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	syncer := newP2PSyncer(ctx, "p2p", "a", held.Addr().String(), "", time.Second, 100*time.Millisecond)
	require.ErrorIs(t, syncer.Start(ctx), syscall.EADDRINUSE)
}

func TestStartOnce(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	syncer := newP2PSyncer(ctx, "p2p", "a", "127.0.0.1:0", "", time.Second, 100*time.Millisecond)
	require.NoError(t, syncer.Start(ctx))
	require.ErrorContains(t, syncer.Start(ctx), "already started")
}

func TestStartAfterClose(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	syncer := newP2PSyncer(ctx, "p2p", "a", "127.0.0.1:0", "", time.Second, 100*time.Millisecond)
	cancel()
	require.ErrorIs(t, syncer.Start(context.Background()), context.Canceled)
	assert.Nil(t, syncer.listener, "a closed syncer opens no port")
}

func TestGetReturnsLiveLocalWithoutPeers(t *testing.T) {
	a := newReplica(t, "a", time.Second, 100*time.Millisecond)
	a.loads.set(testEndpointID, 3)
	a.publish(t)
	assert.Equal(t, int64(3), a.requests(testEndpointID))
	a.loads.set(testEndpointID, 4)
	assert.Equal(t, int64(4), a.requests(testEndpointID), "Get reads the live local value")
}

func TestGetCombinesLiveLocalWithPeerValue(t *testing.T) {
	a := newReplica(t, "a", time.Second, 100*time.Millisecond)
	b := newReplica(t, "b", time.Second, 100*time.Millisecond)
	mesh(a, b)
	a.loads.set(testEndpointID, 5)
	b.loads.set(testEndpointID, 2)

	publishUntil(t, func() bool { return b.requests(testEndpointID) == 7 && a.requests(testEndpointID) == 7 }, a, b)
	b.loads.set(testEndpointID, 1)
	assert.Equal(t, int64(6), b.requests(testEndpointID), "the local part of Get is live")
}

func TestValuesForEndpointsNotSentHereAreDroppedUntilSent(t *testing.T) {
	a := newReplica(t, "a", 5*time.Second, 100*time.Millisecond)
	b := newReplica(t, "b", 5*time.Second, 100*time.Millisecond)
	mesh(a, b)
	a.loads.set(testEndpointID, 5)
	a.loads.set("x/other", 1)
	both := []string{testEndpointID, "x/other"}

	require.Eventually(t, func() bool {
		a.syncer.SetBatch(context.Background(), a.loads.spec(), both, time.Second)
		b.syncer.SetBatch(context.Background(), b.loads.spec(), []string{"x/other"}, time.Second)
		return b.requests("x/other") == 1
	}, eventually, tick)
	b.syncer.recvMu.Lock()
	assert.Empty(t, b.syncer.received[testStateKey][testEndpointID], "b has not sent this endpoint")
	b.syncer.recvMu.Unlock()

	start := time.Now()
	require.Eventually(t, func() bool {
		a.syncer.SetBatch(context.Background(), a.loads.spec(), both, time.Second)
		b.syncer.SetBatch(context.Background(), b.loads.spec(), both, time.Second)
		return b.requests(testEndpointID) == 5
	}, eventually, tick)
	assert.Less(t, time.Since(start), time.Second, "the dropped value is resent within refreshInterval")
}

func TestKeyTakesItsTypeFromTheFirstEndpointWithAValue(t *testing.T) {
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	spec := a.loads.spec()
	read := spec.Read
	spec.Read = func(endpointID string) fwkdl.Cloneable {
		if endpointID == "x/empty" {
			return nil
		}
		return read(endpointID)
	}
	failures := a.syncer.SetBatch(context.Background(), spec, []string{"x/empty", testEndpointID}, time.Second)
	assert.Contains(t, failures, "x/empty")
	assert.NotContains(t, failures, testEndpointID)

	value, err := crossreplica.EncodeValue(&attrconcurrency.InFlightLoad{Requests: 4})
	require.NoError(t, err)
	a.syncer.apply(testStateKey, envelope{Replica: "peer-1", Pod: "peer", Values: map[string][]byte{testEndpointID: value}}, time.Now())
	assert.Equal(t, int64(4), a.requests(testEndpointID), "a peer value decodes into the registered type")
}

func TestSequencedDecoderReleasesFirstWindowAfterDelete(t *testing.T) {
	for _, protocol := range []string{protocolVersionV1, protocolVersionV2} {
		t.Run(protocol, func(t *testing.T) {
			s, h := newSequenceTestSyncer(t, time.Second, 100*time.Millisecond)
			s.protocolVersion = protocol
			var payload weak.Pointer[uint64]
			spec := h.spec()
			spec.Read = func(string) fwkdl.Cloneable {
				prompt := make([]uint64, 128)
				payload = weak.Make(&prompt[0])
				return makePrefixSet(0, prompt)
			}
			require.NoError(t, s.Set(t.Context(), spec, testEndpointID))
			_, _, ok := s.PeerSnapshot(spec, testEndpointID)
			require.True(t, ok)
			require.NoError(t, s.Delete(t.Context(), spec.StateKey, testEndpointID))
			runtime.GC()
			assert.Nil(t, payload.Value(), "the decoder retained the first prompt")
			runtime.KeepAlive(s)
		})
	}
}

func TestSequencedDecoderReleasesRejectedFirstWindow(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Second, 100*time.Millisecond)
	s.seqLimits.window = sequencedElementOverhead
	var payload weak.Pointer[uint64]
	spec := h.spec()
	spec.Read = func(string) fwkdl.Cloneable {
		prompt := make([]uint64, 128)
		payload = weak.Make(&prompt[0])
		return makePrefixSet(0, prompt)
	}
	require.ErrorIs(t, s.Set(t.Context(), spec, testEndpointID), errSequencedWindowTooLarge)
	_, _, ok := s.PeerSnapshot(spec, testEndpointID)
	require.False(t, ok)
	runtime.GC()
	assert.Nil(t, payload.Value(), "the decoder retained the first prompt")
	runtime.KeepAlive(s)
}

type failingSequence struct {
	*attrprefix.PrefixHashSet
	err error
}

func (f *failingSequence) NewSequence(uint64, [][]byte) (fwkdl.SequencedValue, error) {
	return nil, f.err
}

func TestSequencedDecoderRegistrationFailure(t *testing.T) {
	cases := []struct {
		name      string
		returnErr error
		wantErr   error
	}{
		{name: "error", returnErr: io.ErrUnexpectedEOF, wantErr: io.ErrUnexpectedEOF},
		{name: "nil_prototype", wantErr: errNilDecoderPrototype},
	}
	for _, protocol := range []string{protocolVersionV1, protocolVersionV2} {
		for _, tc := range cases {
			t.Run(protocol+"_"+tc.name, func(t *testing.T) {
				s, h := newSequenceTestSyncer(t, time.Second, 100*time.Millisecond)
				s.protocolVersion = protocol
				link := &peerLink{}
				if protocol == protocolVersionV2 {
					link = newSenderTestLink(v2CapSequenced, maxV2MessageBytes)
				} else {
					link.setProtocol(linkProtocolV1)
				}
				q := link.queue.Load()
				s.linkList.Store(&[]*peerLink{link})

				spec := h.spec()
				spec.Read = func(string) fwkdl.Cloneable {
					return &failingSequence{PrefixHashSet: makePrefixSet(0, []uint64{1}), err: tc.returnErr}
				}
				ids := []string{"x/a", "x/b"}
				failures := s.SetBatch(t.Context(), spec, ids, time.Second)
				for _, id := range ids {
					require.ErrorIs(t, failures[id], tc.wantErr)
					_, _, ok := s.PeerSnapshot(spec, id)
					assert.False(t, ok)
				}
				assert.Empty(t, q.ch, "failed registration must not publish")
				assert.Empty(t, q.ready)
				assert.Empty(t, q.index)

				spec = h.spec()
				require.Empty(t, s.SetBatch(t.Context(), spec, ids, time.Second))
				now := time.Now()
				if protocol == protocolVersionV2 {
					assert.NotEmpty(t, q.ready, "retry must publish")
					active, _ := s.applySequenceBatchV2(spec.StateKey, "peer-1", "peer", []*v2pb.SequencePage{{
						EndpointId: "x/a", Epoch: 1, Base: 0, Start: 0, Elements: [][]byte{encodePrompt(42)},
					}}, 0, now)
					require.True(t, active)
				} else {
					assert.NotEmpty(t, q.ch, "retry must publish")
					raw, err := crossreplica.EncodeValue(makePrefixSet(0, []uint64{42}))
					require.NoError(t, err)
					s.apply(spec.StateKey, envelope{Replica: "peer-1", Values: map[string][]byte{"x/a": raw}}, now)
				}
				peer, _, ok := s.PeerSnapshot(spec, "x/a")
				require.True(t, ok, "a later publish can register x/a")
				assert.Equal(t, [][]uint64{{42}}, peer.(*attrprefix.PrefixHashSet).Prompts)
				_, _, ok = s.PeerSnapshot(spec, "x/b")
				assert.True(t, ok, "a later publish can register x/b")
			})
		}
	}
}

type checkedSequence struct {
	*attrprefix.PrefixHashSet
	onNew func()
}

func (c *checkedSequence) NewSequence(base uint64, elems [][]byte) (fwkdl.SequencedValue, error) {
	c.onNew()
	empty, err := c.PrefixHashSet.NewSequence(base, elems)
	if err != nil {
		return nil, err
	}
	return &checkedSequence{PrefixHashSet: empty.(*attrprefix.PrefixHashSet), onNew: c.onNew}, nil
}

func TestSequencedDecoderReusedOutsideLocks(t *testing.T) {
	for _, protocol := range []string{protocolVersionV1, protocolVersionV2} {
		t.Run(protocol, func(t *testing.T) {
			s, h := newSequenceTestSyncer(t, time.Second, 100*time.Millisecond)
			s.protocolVersion = protocol
			calls := 0
			spec := h.spec()
			spec.Read = func(string) fwkdl.Cloneable {
				return &checkedSequence{
					PrefixHashSet: makePrefixSet(0, []uint64{1}),
					onNew: func() {
						calls++
						if s.sendMu.TryLock() {
							s.sendMu.Unlock()
						} else {
							t.Error("publisher holds sendMu during NewSequence")
						}
						if s.recvMu.TryLock() {
							s.recvMu.Unlock()
						} else {
							t.Error("publisher holds recvMu during NewSequence")
						}
					},
				}
			}
			require.NoError(t, s.Set(t.Context(), spec, testEndpointID))
			require.NoError(t, s.Delete(t.Context(), spec.StateKey, testEndpointID))
			require.NoError(t, s.Set(t.Context(), spec, testEndpointID))
			assert.Equal(t, 1, calls, "existing decoder must be reused across delete and republish")
		})
	}
}

type checkedValue struct {
	check func()
}

func (v *checkedValue) Clone() fwkdl.Cloneable { return &checkedValue{check: v.check} }

func (v *checkedValue) GobEncode() ([]byte, error) {
	v.check()
	return []byte{1}, nil
}

func TestSetBatchReleasesLocksBeforeReadAndEncode(t *testing.T) {
	// No listener or maintenance loop competes for the locks.
	s := newP2PSyncer(t.Context(), "p2p", "a", "", "", time.Second, 100*time.Millisecond)
	check := func() {
		if s.sendMu.TryLock() {
			s.sendMu.Unlock()
		} else {
			t.Error("publisher holds sendMu during a contributor callback")
		}
		if s.recvMu.TryLock() {
			s.recvMu.Unlock()
		} else {
			t.Error("publisher holds recvMu during a contributor callback")
		}
	}
	spec := newLoads().spec()
	reads, encodes := 0, 0
	spec.Read = func(string) fwkdl.Cloneable {
		reads++
		check()
		return &checkedValue{check: func() {
			encodes++
			check()
		}}
	}
	for range 2 {
		require.NoError(t, s.Set(t.Context(), spec, testEndpointID))
	}
	assert.Equal(t, 2, reads, "the first publish also supplies the prototype")
	assert.Equal(t, 2, encodes)
}

func TestApplyDoesNotWaitForSendLock(t *testing.T) {
	s := newP2PSyncer(t.Context(), "p2p", "a", "", "", time.Second, 100*time.Millisecond)
	spec := newLoads().spec()
	require.NoError(t, s.Set(t.Context(), spec, testEndpointID))
	raw, err := crossreplica.EncodeValue(&attrconcurrency.InFlightLoad{Requests: 7})
	require.NoError(t, err)
	env := envelope{Replica: "b", Values: map[string][]byte{testEndpointID: raw}}
	done := make(chan struct{})
	s.sendMu.Lock()
	go func() {
		s.apply(spec.StateKey, env, time.Now())
		close(done)
	}()
	select {
	case <-done:
		s.sendMu.Unlock()
	case <-time.After(eventually):
		s.sendMu.Unlock()
		<-done
		t.Fatal("apply waited for sendMu")
	}
	peer, _, ok := s.PeerSnapshot(spec, testEndpointID)
	require.True(t, ok)
	assert.Equal(t, int64(7), peer.(*attrconcurrency.InFlightLoad).Requests)

	require.NoError(t, s.Delete(t.Context(), spec.StateKey, testEndpointID))
	s.apply(spec.StateKey, env, time.Now())
	_, _, ok = s.PeerSnapshot(spec, testEndpointID)
	assert.False(t, ok, "a late update must not recreate a deleted endpoint")
}

func TestApplyChecksTheFullEndpointKey(t *testing.T) {
	s := newP2PSyncer(t.Context(), "p2p", "a", "", "", time.Second, 100*time.Millisecond)
	first, second := newLoads().spec(), newLoads().spec()
	first.StateKey, second.StateKey = "load:pool", "load"
	require.NoError(t, s.Set(t.Context(), first, "backend"))
	require.NoError(t, s.Set(t.Context(), second, "other"))
	raw, err := crossreplica.EncodeValue(&attrconcurrency.InFlightLoad{Requests: 5})
	require.NoError(t, err)
	s.apply(second.StateKey, envelope{Replica: "b", Values: map[string][]byte{"pool:backend": raw}}, time.Now())
	_, _, ok := s.PeerSnapshot(second, "pool:backend")
	assert.False(t, ok, "only (load:pool, backend) and (load, other) are registered")
}

func TestChangedValueReachesPeerBeforeRefresh(t *testing.T) {
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	b := newReplica(t, "b", 30*time.Second, 10*time.Second)
	mesh(a, b)
	b.publish(t)
	a.loads.set(testEndpointID, 1)
	publishUntil(t, func() bool { return b.requests(testEndpointID) == 1 }, a)

	a.loads.set(testEndpointID, 2)
	a.publish(t)
	require.Eventually(t, func() bool { return b.requests(testEndpointID) == 2 }, time.Second, time.Millisecond)
}

func TestUnchangedValueIsResentOnlyAfterRefreshInterval(t *testing.T) {
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	b := newReplica(t, "b", 30*time.Second, 10*time.Second)
	mesh(a, b)
	b.publish(t)
	a.loads.set(testEndpointID, 1)
	publishUntil(t, func() bool { return b.requests(testEndpointID) == 1 }, a)

	receivedAt := func() time.Time {
		b.syncer.recvMu.Lock()
		defer b.syncer.recvMu.Unlock()
		return b.syncer.received[testStateKey][testEndpointID].byReplica[a.syncer.replicaID].receivedAt
	}
	first := receivedAt()
	for range 5 {
		a.publish(t)
	}
	time.Sleep(100 * time.Millisecond)
	assert.Equal(t, first, receivedAt(), "an unchanged value is not resent within refreshInterval")

	a.syncer.sendMu.Lock()
	a.syncer.sent[testStateKey][testEndpointID].sentAt = time.Now().Add(-a.syncer.refreshInterval)
	a.syncer.sendMu.Unlock()
	a.publish(t)
	require.Eventually(t, func() bool { return receivedAt().After(first) }, time.Second, time.Millisecond)
}

func TestPeerValueExpiresAfterStateTTLWhenPeerStops(t *testing.T) {
	a := newReplica(t, "a", 300*time.Millisecond, 50*time.Millisecond)
	b := newReplica(t, "b", 300*time.Millisecond, 50*time.Millisecond)
	mesh(a, b)
	a.loads.set(testEndpointID, 4)
	publishUntil(t, func() bool { return b.requests(testEndpointID) == 4 }, a, b)

	a.cancel()
	stopped := time.Now()
	require.Eventually(t, func() bool { return b.requests(testEndpointID) == 0 }, eventually, tick)
	assert.GreaterOrEqual(t, time.Since(stopped), 250*time.Millisecond, "the value counts until stateTTL after the last message")
}

func TestExpiryUsesTheLongerTTLPerStateKey(t *testing.T) {
	s := newP2PSyncer(t.Context(), "p2p", "a", "", "", time.Second, 100*time.Millisecond)
	now := time.Now()
	raw, err := crossreplica.EncodeValue(&attrconcurrency.InFlightLoad{Requests: 3})
	require.NoError(t, err)
	env := envelope{Replica: "b", Values: map[string][]byte{testEndpointID: raw}}
	defaults, short, long := newLoads().spec(), newLoads().spec(), newLoads().spec()
	short.StateKey, short.StateTTL = "short", time.Second/2
	long.StateKey, long.StateTTL = "long", 3*time.Second
	for _, spec := range []fwkdl.CrossReplicaSpec{defaults, short, long} {
		require.NoError(t, s.Set(t.Context(), spec, testEndpointID))
		s.apply(spec.StateKey, env, now)
	}
	requests := func(spec fwkdl.CrossReplicaSpec) int64 {
		peer, _, ok := s.PeerSnapshot(spec, testEndpointID)
		require.True(t, ok)
		return peer.(*attrconcurrency.InFlightLoad).Requests
	}
	s.expire(now.Add(750 * time.Millisecond))
	assert.Equal(t, int64(3), requests(short), "a short TTL cannot reduce the syncer TTL")
	_, version, _ := s.PeerSnapshot(long, testEndpointID)
	s.expire(now.Add(2 * time.Second))
	assert.Zero(t, requests(defaults))
	assert.Zero(t, requests(short))
	assert.Equal(t, int64(3), requests(long))
	_, retained, _ := s.PeerSnapshot(long, testEndpointID)
	assert.Equal(t, version, retained)

	// Heartbeats report peer liveness without renewing individual values.
	s.apply(heartbeatKey, envelope{Replica: "b"}, now.Add(3*time.Second))
	s.expire(now.Add(long.StateTTL + time.Nanosecond))
	assert.Zero(t, requests(long))
	_, expired, _ := s.PeerSnapshot(long, testEndpointID)
	assert.Greater(t, expired, version)
}

func TestMaxEntriesPerKeyEvictsTheEndpointClosestToExpiry(t *testing.T) {
	apply := map[string]func(s *P2PSyncer, replica, endpointID string, raw []byte, now time.Time){
		protocolVersionV1: func(s *P2PSyncer, replica, endpointID string, raw []byte, now time.Time) {
			s.apply(testStateKey, envelope{Replica: replica, Values: map[string][]byte{endpointID: raw}}, now)
		},
		protocolVersionV2: func(s *P2PSyncer, replica, endpointID string, raw []byte, now time.Time) {
			s.applySnapshotV2(testStateKey, replica, replica, []*v2pb.EndpointValue{{EndpointId: endpointID, Payload: raw}}, nil, 0, now)
		},
	}
	raw, err := crossreplica.EncodeValue(&attrconcurrency.InFlightLoad{Requests: 5})
	require.NoError(t, err)
	for version, send := range apply {
		t.Run(version, func(t *testing.T) {
			s := newP2PSyncer(t.Context(), "p2p", "a", "", "", 30*time.Second, 10*time.Second)
			s.maxEntriesPerKey = 2
			r := &replica{syncer: s, loads: newLoads()}
			for _, id := range []string{"x/1", "x/2", "x/3"} {
				r.loads.set(id, 1)
				require.NoError(t, s.Set(t.Context(), r.loads.spec(), id))
			}
			now := time.Now()
			at := func(seconds int) time.Time { return now.Add(time.Duration(seconds) * time.Second) }

			send(s, "b", "x/1", raw, at(0))
			send(s, "b", "x/2", raw, at(1))
			send(s, "c", "x/1", raw, at(2))
			require.Equal(t, []int64{11, 6, 1}, []int64{r.requests("x/1"), r.requests("x/2"), r.requests("x/3")},
				"a second replica's value for an endpoint does not count toward the limit")
			_, before, _ := s.PeerSnapshot(r.loads.spec(), "x/2")

			// x/1 holds the oldest value, but its newest one outlives x/2.
			send(s, "b", "x/3", raw, at(3))
			assert.Len(t, s.received[testStateKey], 2)
			assert.Equal(t, []int64{11, 1, 6}, []int64{r.requests("x/1"), r.requests("x/2"), r.requests("x/3")})
			peer, after, ok := s.PeerSnapshot(r.loads.spec(), "x/2")
			require.True(t, ok)
			assert.Zero(t, peer.(*attrconcurrency.InFlightLoad).Requests)
			assert.Greater(t, after, before, "importers see the eviction as a new version")

			// The next resend brings x/2 back in place of x/1.
			send(s, "b", "x/2", raw, at(4))
			assert.Len(t, s.received[testStateKey], 2)
			assert.Equal(t, []int64{1, 6, 6}, []int64{r.requests("x/1"), r.requests("x/2"), r.requests("x/3")})
		})
	}
}

func TestMaxEntriesPerKeyHoldsForOneMessage(t *testing.T) {
	const limit, sent = 32, 100
	s := newP2PSyncer(t.Context(), "p2p", "a", "", "", 30*time.Second, 10*time.Second)
	s.maxEntriesPerKey = limit
	r := &replica{syncer: s, loads: newLoads()}
	raw, err := crossreplica.EncodeValue(&attrconcurrency.InFlightLoad{Requests: 5})
	require.NoError(t, err)
	values := map[string][]byte{}
	for i := range sent {
		id := "x/" + strconv.Itoa(i)
		values[id] = raw
		require.NoError(t, s.Set(t.Context(), r.loads.spec(), id))
	}
	s.apply(testStateKey, envelope{Replica: "b", Values: values}, time.Now())

	counted := 0
	for id := range values {
		if r.requests(id) == 5 {
			counted++
		}
	}
	assert.Len(t, s.received[testStateKey], counted, "only retained endpoints count peer state")
	// One pass after the message leaves limit - limit/16 endpoints.
	assert.Equal(t, 30, counted)
	// All values arrived together, so the highest endpoint IDs survive.
	for _, id := range slices.Sorted(maps.Keys(values))[sent-30:] {
		assert.Equal(t, int64(5), r.requests(id), id)
	}
}

func TestUnownedKeysReadAsLocalOnly(t *testing.T) {
	s := newP2PSyncer(t.Context(), "p2p", "a", "", "", 30*time.Second, 10*time.Second)
	raw, err := crossreplica.EncodeValue(&attrconcurrency.InFlightLoad{Requests: 5})
	require.NoError(t, err)
	loads := newLoads()
	loads.set(testEndpointID, 2)
	owned, unregistered := loads.spec(), loads.spec()
	unregistered.StateKey = "unregistered"
	require.NoError(t, s.Set(t.Context(), owned, "x/other"))

	for name, spec := range map[string]fwkdl.CrossReplicaSpec{
		"unregistered_state_key":           unregistered,
		"unsent_endpoint_under_registered": owned,
	} {
		t.Run(name, func(t *testing.T) {
			s.apply(spec.StateKey, envelope{Replica: "b", Values: map[string][]byte{testEndpointID: raw}}, time.Now())
			value, ok, err := s.Get(t.Context(), spec, testEndpointID)
			require.NoError(t, err)
			require.True(t, ok)
			assert.Equal(t, int64(2), value.(*attrconcurrency.InFlightLoad).Requests)
			peer, version, ok := s.PeerSnapshot(spec, testEndpointID)
			assert.Nil(t, peer)
			assert.Zero(t, version)
			assert.False(t, ok)
		})
	}
}

func TestRetainedValuesCountTowardPeerLimit(t *testing.T) {
	s := newP2PSyncer(t.Context(), "p2p", "a", "", "", time.Second, 100*time.Millisecond)
	spec := newLoads().spec()
	spec.StateTTL = 3 * time.Second
	require.NoError(t, s.Set(t.Context(), spec, testEndpointID))
	raw, err := crossreplica.EncodeValue(&attrconcurrency.InFlightLoad{Requests: 1})
	require.NoError(t, err)
	now := time.Now()
	for i := range maxPeers {
		s.apply(spec.StateKey, envelope{Replica: fmt.Sprintf("peer-%d", i), Values: map[string][]byte{testEndpointID: raw}}, now)
	}
	extra := envelope{Replica: "extra", Values: map[string][]byte{testEndpointID: raw}}
	later := now.Add(2 * time.Second)
	s.expire(later)
	s.apply(spec.StateKey, extra, later)
	peer, _, ok := s.PeerSnapshot(spec, testEndpointID)
	require.True(t, ok)
	assert.Equal(t, int64(maxPeers), peer.(*attrconcurrency.InFlightLoad).Requests)

	later = now.Add(spec.StateTTL + time.Nanosecond)
	s.expire(later)
	s.apply(spec.StateKey, extra, later)
	peer, _, ok = s.PeerSnapshot(spec, testEndpointID)
	require.True(t, ok)
	assert.Equal(t, int64(1), peer.(*attrconcurrency.InFlightLoad).Requests, "expiry frees the slots")
}

func TestDeleteRemovesValueFromPeers(t *testing.T) {
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	b := newReplica(t, "b", 30*time.Second, 10*time.Second)
	mesh(a, b)
	b.publish(t)
	a.loads.set(testEndpointID, 4)
	publishUntil(t, func() bool { return b.requests(testEndpointID) == 4 }, a)

	require.NoError(t, a.syncer.Delete(context.Background(), testStateKey, testEndpointID))
	require.Eventually(t, func() bool { return b.requests(testEndpointID) == 0 }, time.Second, time.Millisecond)
}

// singleOwnerSpec is spec for a single-owner key: Read returns nil for an
// endpoint without a load here.
func (l *loads) singleOwnerSpec() fwkdl.CrossReplicaSpec {
	spec := l.spec()
	spec.Ownership = fwkdl.OwnershipSingleOwner
	spec.Read = func(endpointID string) fwkdl.Cloneable {
		l.mu.Lock()
		defer l.mu.Unlock()
		requests, ok := l.values[endpointID]
		if !ok {
			return nil
		}
		return &attrconcurrency.InFlightLoad{Requests: requests}
	}
	return spec
}

func (l *loads) drop(endpointID string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	delete(l.values, endpointID)
}

func TestSingleOwnerKey(t *testing.T) {
	tests := []struct {
		name string
		v2   []bool // one replica each
	}{
		{name: "v1", v2: []bool{false, false, false}},
		{name: "v2", v2: []bool{true, true, true}},
		{name: "mixed", v2: []bool{true, false, true}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var replicas []*replica
			for i, v2 := range tt.v2 {
				name := fmt.Sprintf("epp-%d", i)
				if v2 {
					replicas = append(replicas, newV2Replica(t, name, "127.0.0.1:0"))
				} else {
					replicas = append(replicas, newReplica(t, name, 30*time.Second, 10*time.Second))
				}
			}
			publish := func(c require.TestingT) {
				for _, r := range replicas {
					require.Empty(c, r.syncer.SetBatch(t.Context(), r.loads.singleOwnerSpec(), []string{testEndpointID}, time.Second))
				}
			}
			read := func(c require.TestingT, r *replica) (any, bool) {
				value, ok, err := r.syncer.Get(t.Context(), r.loads.singleOwnerSpec(), testEndpointID)
				require.NoError(c, err)
				return value, ok
			}
			requireAllRead := func(want int64, msg string) {
				t.Helper()
				require.EventuallyWithT(t, func(c *assert.CollectT) {
					publish(c)
					for _, r := range replicas {
						value, ok := read(c, r)
						require.True(c, ok)
						require.Equal(c, want, value.(*attrconcurrency.InFlightLoad).Requests)
					}
				}, eventually, tick, msg)
			}

			// No replica holds a value yet, so only the publish itself can
			// prepare them for the values that arrive once they are connected.
			publish(t)
			_, ok := read(t, replicas[1])
			assert.False(t, ok, "no replica holds a value")
			mesh(replicas...)
			replicas[0].loads.set(testEndpointID, 4)
			requireAllRead(4, "replicas without a value read the owner's")

			// Values are summed and none expires during the test, so 7 means
			// that the first owner's value is gone.
			replicas[0].loads.drop(testEndpointID)
			replicas[1].loads.set(testEndpointID, 7)
			requireAllRead(7, "the new owner's value replaces the old one")
		})
	}
}

func TestSingleOwnerRegistersItsKeyOnce(t *testing.T) {
	s := newP2PSyncer(t.Context(), "p2p", "a", "", "", time.Second, 100*time.Millisecond)
	spec := newLoads().singleOwnerSpec()
	aggregate, calls := spec.Aggregate, 0
	spec.Aggregate = func(values []any) any {
		calls++
		return aggregate(values)
	}
	for range 3 {
		require.Empty(t, s.SetBatch(t.Context(), spec, []string{testEndpointID}, time.Second))
	}
	assert.Equal(t, 1, calls, "only the first SetBatch builds the empty value that registers the key")
}

func TestSingleOwnerRemovesItsValuesInOneMessage(t *testing.T) {
	s := newP2PSyncer(t.Context(), "p2p", "a", "", "", time.Second, 100*time.Millisecond)
	link := &peerLink{}
	q := link.setProtocol(linkProtocolV1)
	s.linkList.Store(&[]*peerLink{link})
	held := newLoads()
	endpointIDs := make([]string, 2*sendQueueLimit)
	for i := range endpointIDs {
		endpointIDs[i] = fmt.Sprintf("x/backend-%d", i)
		held.set(endpointIDs[i], 1)
	}
	require.Empty(t, s.SetBatch(t.Context(), held.singleOwnerSpec(), endpointIDs, time.Second))
	queued := len(q.ch)

	require.Empty(t, s.SetBatch(t.Context(), newLoads().singleOwnerSpec(), endpointIDs, time.Second))
	assert.Len(t, q.ch, queued+1)
	require.Empty(t, s.SetBatch(t.Context(), newLoads().singleOwnerSpec(), endpointIDs, time.Second))
	assert.Len(t, q.ch, queued+1, "values are removed once")
}

func TestV2SingleOwnerBatchesRemovals(t *testing.T) {
	for _, tc := range []struct {
		name  string
		count int
		other bool
	}{
		{"handoff", 2 * sendQueueLimit, false},
		{"unrelated_update_before_removal", 2, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, links, q := scheduledLinks(t, 1)
			held := newLoads()
			ids := make([]string, tc.count)
			for i := range ids {
				ids[i] = fmt.Sprintf("x/backend-%d", i)
				held.set(ids[i], 1)
			}
			require.Empty(t, s.SetBatch(t.Context(), held.singleOwnerSpec(), ids, time.Second))
			initial := takePage(t, q)
			if tc.other {
				held.set("other", 1)
				require.NoError(t, s.Set(t.Context(), held.singleOwnerSpec(), "other"))
			}
			for range 2 {
				require.Empty(t, s.SetBatch(t.Context(), newLoads().singleOwnerSpec(), ids, time.Second))
			}
			require.Equal(t, 1, q.deletes)
			held.set(ids[0], 2)
			require.NoError(t, s.Set(t.Context(), held.singleOwnerSpec(), ids[0]))
			require.NoError(t, sendTestPage(s, &sentFrames{}, links[0], q, initial))
			var req v2pb.SyncRequest
			if tc.other {
				other := takePage(t, q)
				require.NoError(t, proto.Unmarshal(encodePage(t, other), &req))
				require.Len(t, req.GetSnapshot().GetValues(), 1)
				require.Equal(t, "other", req.GetSnapshot().GetValues()[0].GetEndpointId())
				require.NoError(t, sendTestPage(s, &sentFrames{}, links[0], q, other))
			}
			batch := takePage(t, q)
			require.NoError(t, proto.Unmarshal(encodePage(t, batch), &req))
			require.Equal(t, ids, req.GetSnapshot().GetDeleted())
			require.NoError(t, sendTestPage(s, &sentFrames{}, links[0], q, batch))
			latest := takePage(t, q)
			require.NoError(t, proto.Unmarshal(encodePage(t, latest), &req))
			require.Len(t, req.GetSnapshot().GetValues(), 1)
			require.Equal(t, ids[0], req.GetSnapshot().GetValues()[0].GetEndpointId())
			require.Equal(t, encodedLoad(t, 2), req.GetSnapshot().GetValues()[0].GetPayload())
			require.NoError(t, sendTestPage(s, &sentFrames{}, links[0], q, latest))
			require.Empty(t, q.ready)
		})
	}
}

func TestSingleOwnerSplitsRemovalsAtTheMessageLimit(t *testing.T) {
	// With the longest pod names Kubernetes allows, 4,000 endpoint IDs are 1.3 MB.
	held := newLoads()
	endpointIDs := make([]string, 4000)
	for i := range endpointIDs {
		endpointIDs[i] = fmt.Sprintf("%s/%0253d-rank-0", strings.Repeat("n", 63), i)
		held.set(endpointIDs[i], 1)
	}
	v1Link := func() *peerLink {
		link := &peerLink{}
		link.setProtocol(linkProtocolV1)
		return link
	}
	tests := []struct {
		name    string
		version string
		links   []*peerLink
	}{
		{name: "v1", version: protocolVersionV1, links: []*peerLink{v1Link()}},
		{name: "v2", version: protocolVersionV2, links: []*peerLink{newSenderTestLink(v2CapSnapshot, maxV2MessageBytes)}},
		// The v2 peer negotiated a lower limit than the default.
		{name: "mixed", version: protocolVersionV2, links: []*peerLink{v1Link(), newSenderTestLink(v2CapSnapshot, 64<<10)}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := newP2PSyncer(t.Context(), "p2p", "a", "", "", time.Second, 100*time.Millisecond)
			s.protocolVersion = tt.version
			s.linkList.Store(&tt.links)
			require.Empty(t, s.SetBatch(t.Context(), held.singleOwnerSpec(), endpointIDs, time.Second))
			require.Empty(t, s.SetBatch(t.Context(), newLoads().singleOwnerSpec(), endpointIDs, time.Second))

			for _, link := range tt.links {
				q := link.queue.Load()
				var removed []string
				for len(q.ch) > 0 {
					frame := <-q.ch
					if frame.deletes {
						assert.LessOrEqual(t, len(frame.data), maxMessageBytes)
						removed = append(removed, decodeEnvelope(t, frame.data).Deleted...)
					}
				}
				for len(q.ready) > 0 {
					page := takePage(t, q)
					assert.LessOrEqual(t, int64(len(encodePage(t, page))), link.v2MaxFrame.Load())
					var req v2pb.SyncRequest
					require.NoError(t, proto.Unmarshal(encodePage(t, page), &req))
					if len(removed) > 0 {
						require.Empty(t, req.GetSnapshot().GetValues())
					}
					require.NoError(t, sendTestPage(s, &sentFrames{}, link, q, page))
					removed = append(removed, req.GetSnapshot().GetDeleted()...)
				}
				require.Empty(t, q.index)
				assert.True(t, slices.Equal(endpointIDs, removed), "every value is removed once")
			}
		})
	}
}

func TestPeerRemovedFromDiscoveryCountsWhileItSends(t *testing.T) {
	a := newReplica(t, "a", 300*time.Millisecond, 50*time.Millisecond)
	b := newReplica(t, "b", 300*time.Millisecond, 50*time.Millisecond)
	mesh(a, b)
	close(b.peers.ready)
	a.loads.set(testEndpointID, 4)
	publishUntil(t, func() bool { return b.requests(testEndpointID) == 4 }, a, b)

	replicas, ok := b.syncer.ActiveReplicas()
	assert.Equal(t, 2, replicas)
	assert.True(t, ok)

	// a drains: b's discovery drops it, a keeps publishing to b.
	b.peers.set()
	deadline := time.Now().Add(time.Second)
	for time.Now().Before(deadline) {
		a.publish(t)
		b.publish(t)
		require.Equal(t, int64(4), b.requests(testEndpointID))
		time.Sleep(10 * time.Millisecond)
	}
	replicas, _ = b.syncer.ActiveReplicas()
	assert.Equal(t, 1, replicas, "a draining replica takes no new requests")

	a.cancel()
	require.Eventually(t, func() bool { return b.requests(testEndpointID) == 0 }, eventually, tick)
}

func TestActiveReplicasCountsThePeerSet(t *testing.T) {
	a := newReplica(t, "a", time.Second, 20*time.Millisecond)
	requireReplicas := func(want int, msg string) {
		t.Helper()
		require.Eventually(t, func() bool {
			got, ok := a.syncer.ActiveReplicas()
			return ok && got == want
		}, eventually, tick, msg)
	}

	// Nothing listens on these addresses, so the links never connect.
	b, c := peerOf("b", "127.0.0.1:1"), peerOf("c", "127.0.0.1:2")
	a.peers.set(b)
	require.Eventually(t, func() bool { return a.link("b") != nil }, eventually, tick)
	_, ok := a.syncer.ActiveReplicas()
	assert.False(t, ok, "the set may be incomplete until discovery is ready")

	a.peers.set()
	close(a.peers.ready)
	requireReplicas(1, "a single replica counts itself")
	a.peers.set(b, c)
	requireReplicas(3, "an unreachable peer still takes requests")
	a.peers.set(c)
	requireReplicas(2, "b left the peer set")
}

func TestJoiningPeerReceivesStateBeforeRefresh(t *testing.T) {
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	b := newReplica(t, "b", 30*time.Second, 10*time.Second)
	mesh(a, b)
	a.loads.set(testEndpointID, 1)
	b.loads.set(testEndpointID, 2)
	publishUntil(t, func() bool { return a.requests(testEndpointID) == 3 && b.requests(testEndpointID) == 3 }, a, b)

	c := newReplica(t, "c", 30*time.Second, 10*time.Second)
	mesh(a, b, c)
	publishUntil(t, func() bool { return c.requests(testEndpointID) == 3 }, a, b, c)
}

func TestJoiningAndRestartingPeerDoesNotResendToExistingPeers(t *testing.T) {
	const sentinel = "x/sentinel"
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	b := newReplica(t, "b", 30*time.Second, 10*time.Second)
	mesh(a, b)
	endpoints := []string{testEndpointID, sentinel}
	publishBoth := func(c require.TestingT, r *replica) {
		require.Empty(c, r.syncer.SetBatch(t.Context(), r.loads.spec(), endpoints, time.Second))
	}

	a.loads.set(testEndpointID, 5)
	a.loads.set(sentinel, 1)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		publishBoth(c, a)
		publishBoth(c, b)
		assert.Equal(c, int64(5), b.requests(testEndpointID))
		assert.Equal(c, int64(1), b.requests(sentinel))
	}, eventually, tick)

	receivedAt := func() time.Time {
		b.syncer.recvMu.Lock()
		defer b.syncer.recvMu.Unlock()
		return b.syncer.received[testStateKey][testEndpointID].byReplica[a.syncer.replicaID].receivedAt
	}
	firstRecv := receivedAt()

	// Joining peer c receives a's state without triggering a resend of testEndpointID to b.
	c := newReplica(t, "c", 30*time.Second, 10*time.Second)
	mesh(a, b, c)
	require.EventuallyWithT(t, func(col *assert.CollectT) {
		publishBoth(col, a)
		publishBoth(col, c)
		assert.Equal(col, int64(5), c.requests(testEndpointID))
	}, eventually, tick)
	a.loads.set(sentinel, 2)
	publishBoth(t, a)
	require.EventuallyWithT(t, func(col *assert.CollectT) {
		assert.Equal(col, int64(2), b.requests(sentinel))
	}, eventually, tick)
	assert.True(t, receivedAt().Equal(firstRecv), "joining peer must not trigger a resend to an existing peer")

	// Restarting peer c on the same address also leaves b without a resend.
	addr := c.address()
	c.syncer.close()
	restarted := newReplicaAt(t, "c", addr, 30*time.Second, 10*time.Second)
	restarted.peers.set(peerOf("a", a.address()), peerOf("b", b.address()))
	require.EventuallyWithT(t, func(col *assert.CollectT) {
		publishBoth(col, a)
		publishBoth(col, restarted)
		assert.Equal(col, int64(5), restarted.requests(testEndpointID))
	}, eventually, tick)
	a.loads.set(sentinel, 3)
	publishBoth(t, a)
	require.EventuallyWithT(t, func(col *assert.CollectT) {
		assert.Equal(col, int64(3), b.requests(sentinel))
	}, eventually, tick)
	assert.True(t, receivedAt().Equal(firstRecv), "restarting peer must not trigger a resend to an existing peer")
}

func TestGetOrSetReturnsCoordinationUnsupported(t *testing.T) {
	a := newReplica(t, "a", time.Second, 100*time.Millisecond)
	_, _, err := a.syncer.GetOrSet(context.Background(), testStateKey, "request-1", "candidate")
	require.ErrorIs(t, err, fwkdl.ErrCoordinationUnsupported)
	require.ErrorIs(t, a.syncer.CheckCoordination(), fwkdl.ErrCoordinationUnsupported)
}

func TestSetBatchReportsCancelledEndpoints(t *testing.T) {
	a := newReplica(t, "a", time.Second, 100*time.Millisecond)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	failures := a.syncer.SetBatch(ctx, a.loads.spec(), []string{"x/a", "x/b"}, time.Second)
	assert.Len(t, failures, 2)
	for _, err := range failures {
		require.ErrorIs(t, err, context.Canceled)
	}
}

func TestSetBatchGetAndReceiveRunConcurrently(t *testing.T) {
	a := newReplica(t, "a", time.Second, 20*time.Millisecond)
	b := newReplica(t, "b", time.Second, 20*time.Millisecond)
	mesh(a, b)
	endpoints := []string{"x/a", "x/b", "x/c", "x/d"}

	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()
	var wg sync.WaitGroup
	for _, r := range []*replica{a, b} {
		wg.Go(func() {
			for i := int64(0); ctx.Err() == nil; i++ {
				for _, endpointID := range endpoints {
					r.loads.set(endpointID, i%7)
				}
				r.syncer.SetBatch(ctx, r.loads.spec(), endpoints, time.Second)
			}
		})
		wg.Go(func() {
			for ctx.Err() == nil {
				for _, endpointID := range endpoints {
					_, _, _ = r.syncer.Get(ctx, r.loads.spec(), endpointID)
					_, _, _ = r.syncer.PeerSnapshot(r.loads.spec(), endpointID)
				}
			}
		})
		wg.Go(func() {
			for ctx.Err() == nil {
				_ = r.syncer.Delete(ctx, testStateKey, endpoints[0])
				time.Sleep(time.Millisecond)
			}
		})
	}
	wg.Wait()
}

// TestReplicasConvergeOnTheSum runs several replicas in a full mesh, each with
// its own load on every endpoint, and checks that every replica's Get returns
// the sum across replicas after load changes.
func TestReplicasConvergeOnTheSum(t *testing.T) {
	const replicaCount = 4
	endpoints := []string{"x/a", "x/b", "x/c", "x/d", "x/e", "x/f"}
	replicas := make([]*replica, replicaCount)
	for i := range replicas {
		replicas[i] = newReplica(t, fmt.Sprintf("r%d", i), 2*time.Second, 100*time.Millisecond)
	}
	mesh(replicas...)

	for round := int64(1); round <= 3; round++ {
		want := map[string]int64{}
		for i, r := range replicas {
			for j, endpointID := range endpoints {
				load := round*int64(i+1) + int64(j)
				r.loads.set(endpointID, load)
				want[endpointID] += load
			}
		}
		require.Eventually(t, func() bool {
			for _, r := range replicas {
				require.Empty(t, r.syncer.SetBatch(context.Background(), r.loads.spec(), endpoints, time.Second))
			}
			for _, r := range replicas {
				for _, endpointID := range endpoints {
					if r.requests(endpointID) != want[endpointID] {
						return false
					}
				}
			}
			return true
		}, eventually, tick, "round %d", round)
	}
}

// proxy forwards TCP between a sender and one receiver and can stop
// forwarding to model a link that delivers nothing, as in a network
// partition: bytes stay unacknowledged at the application and the sender's
// buffers fill.
type proxy struct {
	listener net.Listener
	target   string

	mu     sync.Mutex
	cond   *sync.Cond
	paused bool
	conns  []*proxyConn
}

// proxyConn is one proxied connection. A stranded connection stays paused
// after the proxy resumes, as a TCP connection whose retransmissions back off
// past the end of a partition.
type proxyConn struct {
	in, out  net.Conn
	stranded bool
}

func newProxy(t *testing.T, target string) *proxy {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	p := &proxy{listener: listener, target: target}
	p.cond = sync.NewCond(&p.mu)
	go p.accept()
	t.Cleanup(p.close)
	return p
}

func (p *proxy) address() string {
	return p.listener.Addr().String()
}

func (p *proxy) accept() {
	for {
		in, err := p.listener.Accept()
		if err != nil {
			return
		}
		out, err := net.Dial("tcp", p.target)
		if err != nil {
			_ = in.Close()
			continue
		}
		c := &proxyConn{in: in, out: out}
		p.mu.Lock()
		p.conns = append(p.conns, c)
		p.mu.Unlock()
		go p.copy(out, in, c)
		go p.copy(in, out, c)
	}
}

func (p *proxy) copy(dst, src net.Conn, c *proxyConn) {
	buf := make([]byte, 4096)
	for {
		p.mu.Lock()
		for p.paused || c.stranded {
			p.cond.Wait()
		}
		p.mu.Unlock()
		n, err := src.Read(buf)
		if n > 0 {
			p.mu.Lock()
			for p.paused || c.stranded {
				p.cond.Wait()
			}
			p.mu.Unlock()
			if _, werr := dst.Write(buf[:n]); werr != nil {
				return
			}
		}
		if err != nil {
			_ = dst.Close()
			return
		}
	}
}

func (p *proxy) setPaused(paused bool) {
	p.mu.Lock()
	p.paused = paused
	p.cond.Broadcast()
	p.mu.Unlock()
}

// strand pauses the proxy and leaves its current connections paused after it
// resumes; only connections opened later carry data again.
func (p *proxy) strand() {
	p.mu.Lock()
	p.paused = true
	for _, c := range p.conns {
		c.stranded = true
	}
	p.cond.Broadcast()
	p.mu.Unlock()
}

func (p *proxy) close() {
	_ = p.listener.Close()
	p.mu.Lock()
	defer p.mu.Unlock()
	p.paused = false
	for _, c := range p.conns {
		c.stranded = false
		_ = c.in.Close()
		_ = c.out.Close()
	}
	p.cond.Broadcast()
}

func TestPeerLeavingDoesNotPauseOtherPeers(t *testing.T) {
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	b := newReplica(t, "b", 30*time.Second, 10*time.Second)
	c := newReplica(t, "c", 30*time.Second, 10*time.Second)
	mesh(a, b, c)
	a.loads.set(testEndpointID, 0)
	b.loads.set(testEndpointID, 1)
	c.loads.set(testEndpointID, 10)
	publishUntil(t, func() bool { return a.requests(testEndpointID) == 11 }, a, b, c)

	c.cancel()
	time.Sleep(20 * time.Millisecond)
	b.loads.set(testEndpointID, 2)
	start := time.Now()
	b.publish(t)
	require.Eventually(t, func() bool { return a.requests(testEndpointID) == 12 }, eventually, time.Millisecond)
	assert.Less(t, time.Since(start), 150*time.Millisecond, "a peer closing its link paused receiving from the others")
}

func TestStalledPeerDoesNotDelayOtherPeers(t *testing.T) {
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	b := newReplica(t, "b", 30*time.Second, 10*time.Second)
	stalled := newReplica(t, "stalled", 30*time.Second, 10*time.Second)
	toStalled := newProxy(t, stalled.address())
	a.peers.set(peerOf("b", b.address()), peerOf("stalled", toStalled.address()))
	b.peers.set(peerOf("a", a.address()))
	stalled.peers.set(peerOf("a", a.address()))
	b.publish(t)
	stalled.publish(t)

	// Large values fill the stalled link's socket buffers quickly.
	big := make([]string, 0, 2001)
	for i := range 2000 {
		big = append(big, fmt.Sprintf("x/endpoint-%04d", i))
	}
	publishUntil(t, func() bool { return b.requests(testEndpointID) == 0 && stalled.requests(testEndpointID) == 0 }, a)
	a.loads.set(testEndpointID, 1)
	publishUntil(t, func() bool { return b.requests(testEndpointID) == 1 && stalled.requests(testEndpointID) == 1 }, a)

	toStalled.setPaused(true)
	for round := int64(2); round < 40; round++ {
		for _, endpointID := range big {
			a.loads.set(endpointID, round)
		}
		a.loads.set(testEndpointID, round)
		start := time.Now()
		require.Empty(t, a.syncer.SetBatch(context.Background(), a.loads.spec(), append(big[:len(big):len(big)], testEndpointID), time.Second))
		require.Less(t, time.Since(start), 500*time.Millisecond, "SetBatch does not wait on a stalled peer")
		require.Eventually(t, func() bool { return b.requests(testEndpointID) == round }, time.Second, time.Millisecond,
			"round %d reaches the healthy peer", round)
	}
	assert.Less(t, stalled.requests(testEndpointID), int64(39), "the stalled peer received nothing new")
}

// TestPartitionedReplicaExpiresAndRecovers runs three replicas with a proxy
// on every directed link, cuts one replica off from the others, and checks
// that the others drop its values after stateTTL while they keep syncing with
// each other, and that all values return after the partition heals.
func TestPartitionedReplicaExpiresAndRecovers(t *testing.T) {
	t.Parallel()
	const stateTTL = 400 * time.Millisecond
	replicas := map[string]*replica{}
	for _, name := range []string{"a", "b", "c"} {
		replicas[name] = newReplica(t, name, stateTTL, 50*time.Millisecond)
	}
	links := map[[2]string]*proxy{}
	for from, sender := range replicas {
		var peers []fwkdl.PeerMetadata
		for to, receiver := range replicas {
			if from == to {
				continue
			}
			link := newProxy(t, receiver.address())
			links[[2]string{from, to}] = link
			peers = append(peers, peerOf(to, link.address()))
		}
		sender.peers.set(peers...)
	}
	a, b, c := replicas["a"], replicas["b"], replicas["c"]
	a.loads.set(testEndpointID, 1)
	b.loads.set(testEndpointID, 10)
	c.loads.set(testEndpointID, 100)
	all := []*replica{a, b, c}
	publishUntil(t, func() bool {
		return a.requests(testEndpointID) == 111 && b.requests(testEndpointID) == 111 && c.requests(testEndpointID) == 111
	}, all...)

	partition := func(cut bool) {
		for key, link := range links {
			if key[0] == "c" || key[1] == "c" {
				if cut {
					link.strand()
				} else {
					link.setPaused(false)
				}
			}
		}
	}
	partition(true)
	cut := time.Now()
	a.loads.set(testEndpointID, 2)
	publishUntil(t, func() bool {
		return a.requests(testEndpointID) == 12 && b.requests(testEndpointID) == 12 && c.requests(testEndpointID) == 100
	}, all...)
	assert.GreaterOrEqual(t, time.Since(cut), stateTTL-50*time.Millisecond, "values count until stateTTL after the last message")

	// The connections open at the cut stay stranded after it heals, so values
	// return only once keepalive has closed them and a new connection is up.
	time.Sleep(time.Until(cut.Add(keepaliveTime + keepaliveTimeout + time.Second)))
	partition(false)
	healed := time.Now()
	publishUntil(t, func() bool {
		return a.requests(testEndpointID) == 112 && b.requests(testEndpointID) == 112 && c.requests(testEndpointID) == 112
	}, all...)
	assert.Less(t, time.Since(healed), 2*redialMaxDelay+dialTimeout, "values return within a redial after the partition heals")
}

// blob is a value of a set size.
type blob struct {
	Data []byte
}

func (b *blob) Clone() fwkdl.Cloneable {
	return &blob{Data: append([]byte(nil), b.Data...)}
}

func TestBatchOverMessageLimitFailsItsEndpointsUntilItFits(t *testing.T) {
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	size := maxMessageBytes
	spec := fwkdl.CrossReplicaSpec{
		StateKey:  "blob",
		Read:      func(string) fwkdl.Cloneable { return &blob{Data: make([]byte, size)} },
		Aggregate: func(values []any) any { return values[0] },
	}
	for range 2 {
		failures := a.syncer.SetBatch(context.Background(), spec, []string{"x/a"}, time.Second)
		require.ErrorContains(t, failures["x/a"], "exceeds")
	}
	size = 1
	assert.Empty(t, a.syncer.SetBatch(context.Background(), spec, []string{"x/a"}, time.Second))
}

func TestBatchOverMessageLimitIsSplitAndFailsOnlyValuesThatDoNotFit(t *testing.T) {
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	b := newReplica(t, "b", 30*time.Second, 10*time.Second)
	mesh(a, b)
	sizes := map[string]int{"x/big": maxMessageBytes}
	endpointIDs := make([]string, 0, 8)
	for i := range 8 {
		endpointID := fmt.Sprintf("x/%d", i)
		sizes[endpointID] = maxMessageBytes / 4
		endpointIDs = append(endpointIDs, endpointID)
	}
	spec := fwkdl.CrossReplicaSpec{
		StateKey:  "blob",
		Read:      func(endpointID string) fwkdl.Cloneable { return &blob{Data: make([]byte, sizes[endpointID])} },
		Aggregate: func(values []any) any { return values[0] },
	}
	require.Eventually(t, func() bool {
		b.syncer.SetBatch(context.Background(), spec, endpointIDs, time.Second)
		failures := a.syncer.SetBatch(context.Background(), spec, append([]string{"x/big"}, endpointIDs...), time.Second)
		require.Len(t, failures, 1)
		require.ErrorContains(t, failures["x/big"], "exceeds")
		for _, endpointID := range endpointIDs {
			cached, ok := b.syncer.loadCacheEntry(b.syncer.cacheKey(spec.StateKey, endpointID))
			if !ok || cached.peers == 0 {
				return false
			}
		}
		return true
	}, eventually, tick)
}

// sentFrames is a stream that records the messages syncLink sends.
type sentFrames struct {
	grpc.ClientStream
	frames [][]byte
}

func (f *sentFrames) SendMsg(m any) error {
	f.frames = append(f.frames, m.([]byte))
	return nil
}

// releasingStream records whether the first message is still in memory when the
// third one is sent.
type releasingStream struct {
	grpc.ClientStream
	sent     int
	first    weak.Pointer[byte]
	retained bool
	failErr  error
}

func (r *releasingStream) SendMsg(m any) error {
	msg := m.([]byte)
	switch r.sent {
	case 0:
		r.first = weak.Make(&msg[0])
	case 2:
		runtime.GC()
		r.retained = r.first.Value() != nil
	}
	r.sent++
	return r.failErr
}

func decodeEnvelope(t *testing.T, msg []byte) envelope {
	t.Helper()
	var env envelope
	require.NoError(t, gob.NewDecoder(bytes.NewReader(msg)).Decode(&env))
	return env
}

func encodedLoad(t *testing.T, requests int64) []byte {
	t.Helper()
	value, err := crossreplica.EncodeValue(&attrconcurrency.InFlightLoad{Requests: requests})
	require.NoError(t, err)
	return value
}

func TestSyncLinkReplacesQueuedValuesOnItsLinkOnly(t *testing.T) {
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	a.loads.set(testEndpointID, 3)
	a.publish(t)
	healthy, reopened := &peerLink{}, &peerLink{}
	healthyQueue := healthy.setProtocol(linkProtocolV1)
	reopenedQueue := reopened.setProtocol(linkProtocolV1)
	a.syncer.linkList.Store(&[]*peerLink{healthy, reopened})
	for _, requests := range []int64{4, 5} {
		a.loads.set(testEndpointID, requests)
		a.publish(t)
	}
	require.Len(t, reopenedQueue.ch, 2)

	stream := &sentFrames{}
	require.NoError(t, a.syncer.syncLink(stream, reopened))
	require.Len(t, stream.frames, 1)
	assert.Equal(t, encodedLoad(t, 5), decodeEnvelope(t, stream.frames[0]).Values[testEndpointID])
	assert.Empty(t, reopenedQueue.ch, "values queued while the stream was down are dropped")
	assert.Zero(t, reopenedQueue.bytes.Load())
	assert.Len(t, healthyQueue.ch, 2, "the other link keeps its queue")

	a.loads.set(testEndpointID, 6)
	a.publish(t)
	require.Len(t, reopenedQueue.ch, 1, "a value set after the sync is queued behind it")
	assert.Equal(t, encodedLoad(t, 6), decodeEnvelope(t, (<-reopenedQueue.ch).data).Values[testEndpointID])
}

// Drive the stream loop for standalone links without a maintenance goroutine.
func syncTestLink(t *testing.T, s *P2PSyncer, stream grpc.ClientStream, link *peerLink) error {
	t.Helper()
	if err := s.syncLink(stream, link); err != nil || link.protocol() != linkProtocolV2 {
		return err
	}
	scheduler := s
	if !slices.Contains(*s.linkList.Load(), link) {
		scheduler, _ = newSequenceTestSyncer(t, time.Minute, time.Second)
		scheduler.linkList.Store(&[]*peerLink{link})
	}
	link.v2Cap.CompareAndSwap(v2CapUnknown, v2CapSnapshot)
	q := link.queue.Load()
	for {
		scheduler.schedule(scheduler.outbound.refill.Add(maintenanceInterval))
		if len(q.ready) == 0 {
			return nil
		}
		if err := sendTestPage(scheduler, stream, link, q, takePage(t, q)); err != nil {
			q.discardGrants(&scheduler.outbound)
			return err
		}
	}
}

func TestSyncLinkReleasesEachMessageOnceSent(t *testing.T) {
	links := map[string]*peerLink{"v1": {}, "v2": newSenderTestLink(v2CapSnapshot, maxV2MessageBytes)}
	links["v1"].setProtocol(linkProtocolV1)
	for name, link := range links {
		t.Run(name, func(t *testing.T) {
			a := newReplica(t, "a", 30*time.Second, 10*time.Second)
			values := make(map[string][]byte)
			for i := range 4 {
				// Two values exceed either protocol's limit, so each message holds one.
				values[fmt.Sprintf("x/%d", i)] = make([]byte, maxMessageBytes*3/5)
			}
			a.syncer.recordSent(testStateKey, values, map[string]error{}, time.Now())

			stream := &releasingStream{}
			require.NoError(t, syncTestLink(t, a.syncer, stream, link))
			require.Equal(t, 4, stream.sent)
			assert.False(t, stream.retained, "a sent message is held while later ones are encoded")
		})
	}
}

func TestSyncLinkStopsEncodingOnSendError(t *testing.T) {
	boom := errors.New("stream closed")
	links := map[string]*peerLink{"v1": {}, "v2": newSenderTestLink(v2CapSnapshot, maxV2MessageBytes)}
	links["v1"].setProtocol(linkProtocolV1)
	for name, link := range links {
		t.Run(name, func(t *testing.T) {
			a := newReplica(t, "a", 30*time.Second, 10*time.Second)
			values := make(map[string][]byte)
			for i := range 8 {
				values[fmt.Sprintf("x/%d", i)] = make([]byte, maxMessageBytes*3/5)
			}
			a.syncer.recordSent(testStateKey, values, map[string]error{}, time.Now())

			var before, after runtime.MemStats
			runtime.ReadMemStats(&before)
			stream := &releasingStream{failErr: boom}
			err := syncTestLink(t, a.syncer, stream, link)
			runtime.ReadMemStats(&after)
			require.ErrorIs(t, err, boom)
			require.Equal(t, 1, stream.sent)

			var fullBefore, fullAfter runtime.MemStats
			runtime.ReadMemStats(&fullBefore)
			require.NoError(t, syncTestLink(t, a.syncer, &releasingStream{}, link))
			runtime.ReadMemStats(&fullAfter)
			assert.Less(t, after.TotalAlloc-before.TotalAlloc, (fullAfter.TotalAlloc-fullBefore.TotalAlloc)/2)
		})
	}
}

func TestSyncLinkReturnsV2SingleFrameSendError(t *testing.T) {
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	a.publish(t)
	link := newSenderTestLink(v2CapSnapshot, maxV2MessageBytes)

	require.ErrorIs(t, syncTestLink(t, a.syncer, &brokenStream{}, link), io.EOF)
}

func TestEncodeValuesDoesNotEncodeValuesThatCannotFit(t *testing.T) {
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	failures := make(map[string]error)
	allocated := func(values map[string][]byte) uint64 {
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		require.NoError(t, a.syncer.encodeValues(testStateKey, values, failures, func([]byte) error { return nil }))
		runtime.ReadMemStats(&after)
		return after.TotalAlloc - before.TotalAlloc
	}
	values := make(map[string][]byte)
	var apart uint64
	for i := range 8 {
		endpointID := fmt.Sprintf("x/%d", i)
		values[endpointID] = make([]byte, maxMessageBytes*3/5)
		apart += allocated(map[string][]byte{endpointID: values[endpointID]})
	}
	together := allocated(values)
	require.Empty(t, failures)
	assert.Less(t, together, apart*3/2, "each value is encoded once")
}

func TestSyncLinkSkipsValuesAsOldAsTheirTTL(t *testing.T) {
	const stateTTL = 30 * time.Second
	a := newReplica(t, "a", stateTTL, 10*time.Second)
	const longKey = fwkdl.StateKey("long")
	require.NoError(t, a.syncer.registerSpec(fwkdl.CrossReplicaSpec{StateKey: longKey, StateTTL: 2 * stateTTL}, &attrconcurrency.InFlightLoad{}))
	now := time.Now()
	none := map[string]error{}
	a.syncer.recordSent(testStateKey, map[string][]byte{"x/expired": {1}}, none, now.Add(-stateTTL))
	// x/recorded is recorded but not queued yet, as between recordSent and
	// enqueue in SetBatch.
	a.syncer.recordSent(testStateKey, map[string][]byte{"x/recorded": {2}}, none, now)
	a.syncer.recordSent(longKey, map[string][]byte{"x/long-ttl": {3}}, none, now.Add(-stateTTL))
	link := &peerLink{}
	link.setProtocol(linkProtocolV1)

	stream := &sentFrames{}
	require.NoError(t, a.syncer.syncLink(stream, link))
	got := map[string]map[string][]byte{}
	for _, frame := range stream.frames {
		env := decodeEnvelope(t, frame)
		got[env.Key] = env.Values
	}
	assert.Equal(t, map[string]map[string][]byte{
		string(testStateKey): {"x/recorded": {2}},
		string(longKey):      {"x/long-ttl": {3}},
	}, got)
}

func TestSyncLinkSendsQueuedDeletesBeforeValues(t *testing.T) {
	const deleted, recreated = "x/deleted", "x/recreated"
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	a.loads.set(deleted, 1)
	a.loads.set(recreated, 2)
	require.Empty(t, a.syncer.SetBatch(t.Context(), a.loads.spec(), []string{deleted, recreated}, time.Second))
	link := &peerLink{}
	q := link.setProtocol(linkProtocolV1)
	a.syncer.linkList.Store(&[]*peerLink{link})
	require.NoError(t, a.syncer.Delete(t.Context(), testStateKey, deleted))
	require.NoError(t, a.syncer.Delete(t.Context(), testStateKey, recreated))
	a.loads.set(recreated, 3)
	require.Empty(t, a.syncer.SetBatch(t.Context(), a.loads.spec(), []string{recreated}, time.Second))
	require.Len(t, q.ch, 3)

	stream := &sentFrames{}
	require.NoError(t, a.syncer.syncLink(stream, link))
	require.Len(t, stream.frames, 3)
	assert.Equal(t, []string{deleted}, decodeEnvelope(t, stream.frames[0]).Deleted)
	assert.Equal(t, []string{recreated}, decodeEnvelope(t, stream.frames[1]).Deleted)
	assert.Equal(t, map[string][]byte{recreated: encodedLoad(t, 3)}, decodeEnvelope(t, stream.frames[2]).Values,
		"the value set after its Delete follows it, and the deleted one is not sent")
	assert.Empty(t, q.ch)
}

// brokenStream fails after left messages.
type brokenStream struct {
	sentFrames
	left int
}

func (b *brokenStream) SendMsg(m any) error {
	if b.left == 0 {
		return io.EOF
	}
	b.left--
	return b.sentFrames.SendMsg(m)
}

func TestSyncLinkKeepsDeletesABrokenStreamDidNotSend(t *testing.T) {
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	endpoints := []string{"x/first", "x/second", "x/third"}
	link := &peerLink{}
	q := link.setProtocol(linkProtocolV1)
	a.syncer.linkList.Store(&[]*peerLink{link})
	for _, endpointID := range endpoints {
		require.NoError(t, a.syncer.Delete(t.Context(), testStateKey, endpointID))
	}

	require.ErrorIs(t, a.syncer.syncLink(&brokenStream{left: 1}, link), io.EOF)
	stream := &sentFrames{}
	require.NoError(t, a.syncer.syncLink(stream, link))
	require.Len(t, stream.frames, 2)
	for i, endpointID := range endpoints[1:] {
		assert.Equal(t, []string{endpointID}, decodeEnvelope(t, stream.frames[i]).Deleted)
	}
	assert.Zero(t, q.bytes.Load())
}

func TestSyncLinkDoesNotReplayValuesQueuedBeforeADroppedDelete(t *testing.T) {
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	link := &peerLink{}
	q := link.setProtocol(linkProtocolV1)
	a.syncer.linkList.Store(&[]*peerLink{link})
	for requests := range int64(sendQueueLimit) {
		a.loads.set(testEndpointID, requests+1)
		a.publish(t)
	}
	require.Len(t, q.ch, sendQueueLimit)
	require.NoError(t, a.syncer.Delete(t.Context(), testStateKey, testEndpointID))
	require.Len(t, q.ch, sendQueueLimit, "the full queue drops the Delete")

	stream := &sentFrames{}
	require.NoError(t, a.syncer.syncLink(stream, link))
	assert.Empty(t, stream.frames, "no value queued before the Delete is replayed")
	assert.Empty(t, q.ch)
}

func TestLinkQueueHoldsAtMostMaxQueuedBytes(t *testing.T) {
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	link := &peerLink{}
	q := link.setProtocol(linkProtocolV1)
	a.syncer.linkList.Store(&[]*peerLink{link})
	for range maxQueuedBytes/maxMessageBytes + 2 {
		a.syncer.enqueue(make([]byte, maxMessageBytes))
	}
	assert.Len(t, q.ch, maxQueuedBytes/maxMessageBytes)
	assert.Equal(t, int64(maxQueuedBytes), q.bytes.Load())
}

func TestReconcileAfterCloseOpensNoLinks(t *testing.T) {
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	b := newReplica(t, "b", 30*time.Second, 10*time.Second)
	a.syncer.close()
	a.peers.set(peerOf("b", b.address()))
	a.syncer.reconcileLinks(time.Now())
	a.syncer.linksMu.Lock()
	defer a.syncer.linksMu.Unlock()
	assert.Empty(t, a.syncer.links)
}

func TestUndecodableMessageKeepsItsStreamOpen(t *testing.T) {
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	allowLoopbackClient(t, a)
	a.publish(t)

	conn, err := grpc.NewClient(a.address(), grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithDefaultCallOptions(grpc.ForceCodec(frameCodec{})))
	require.NoError(t, err)
	defer func() { _ = conn.Close() }()
	stream, err := conn.NewStream(context.Background(), &publishStream, publishMethod)
	require.NoError(t, err)
	require.NoError(t, stream.SendMsg([]byte("not a gob message")))

	value, err := crossreplica.EncodeValue(&attrconcurrency.InFlightLoad{Requests: 9})
	require.NoError(t, err)
	var msg bytes.Buffer
	require.NoError(t, gob.NewEncoder(&msg).Encode(envelope{
		Key: string(testStateKey), Replica: "peer-1", Pod: "peer", Values: map[string][]byte{testEndpointID: value},
	}))
	require.NoError(t, stream.SendMsg(msg.Bytes()))
	require.Eventually(t, func() bool { return a.requests(testEndpointID) == 9 }, eventually, tick)
}

// requireLoopbackAliases skips the test where only 127.0.0.1 is on loopback,
// as on macOS; Linux routes all of 127.0.0.0/8 to it.
func requireLoopbackAliases(t *testing.T) {
	t.Helper()
	for _, ip := range []string{"127.0.0.2", "127.0.0.3"} {
		l, err := net.Listen("tcp", net.JoinHostPort(ip, "0"))
		if err != nil {
			t.Skipf("needs %s on loopback: %v", ip, err)
		}
		_ = l.Close()
	}
}

// dialFrom returns a client of address whose connections leave from the
// loopback address from.
func dialFrom(t *testing.T, from, address string) *grpc.ClientConn {
	t.Helper()
	conn, err := grpc.NewClient(address, grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithDefaultCallOptions(grpc.ForceCodec(frameCodec{})),
		// The plugin's own redial backoff, not grpc-go's 1 s to 120 s default.
		grpc.WithConnectParams(grpc.ConnectParams{
			Backoff:           backoff.Config{BaseDelay: 50 * time.Millisecond, Multiplier: 1.6, Jitter: 0.2, MaxDelay: redialMaxDelay},
			MinConnectTimeout: dialTimeout,
		}),
		grpc.WithContextDialer(func(ctx context.Context, addr string) (net.Conn, error) {
			d := net.Dialer{LocalAddr: &net.TCPAddr{IP: net.ParseIP(from)}}
			return d.DialContext(ctx, "tcp", addr)
		}))
	require.NoError(t, err)
	t.Cleanup(func() { _ = conn.Close() })
	return conn
}

// peerMessage is a message from replica peer-1 carrying requests for
// testEndpointID.
func peerMessage(t *testing.T, requests int64) []byte {
	t.Helper()
	value, err := crossreplica.EncodeValue(&attrconcurrency.InFlightLoad{Requests: requests})
	require.NoError(t, err)
	var msg bytes.Buffer
	require.NoError(t, gob.NewEncoder(&msg).Encode(envelope{
		Key: string(testStateKey), Replica: "peer-1", Pod: "peer", Values: map[string][]byte{testEndpointID: value},
	}))
	return msg.Bytes()
}

func TestListenerAcceptsOnlyDiscoveredPeerAddresses(t *testing.T) {
	requireLoopbackAliases(t)
	tests := []struct {
		name             string
		acceptAnyAddress bool
		listen           string // default 127.0.0.1:0
		noPeerSource     bool
		peerIPs          []string
		from             string
		wantAccepted     bool
	}{
		{name: "peer_address_accepted", peerIPs: []string{"127.0.0.2"}, from: "127.0.0.2", wantAccepted: true},
		// A dual-stack listener reports an IPv4 peer as ::ffff:a.b.c.d.
		{name: "dual_stack_listener_accepts_ipv4_peer", listen: ":0", peerIPs: []string{"127.0.0.2"}, from: "127.0.0.2", wantAccepted: true},
		{name: "refused_before_first_reconcile", noPeerSource: true, peerIPs: []string{"127.0.0.2"}, from: "127.0.0.2"},
		{name: "address_outside_set_refused", peerIPs: []string{"127.0.0.2"}, from: "127.0.0.3"},
		{name: "empty_set_refuses_all", from: "127.0.0.2"},
		// A non-IP address skips only that peer's address, not later peers.
		{name: "non_ip_peer_skipped_peer_accepted", peerIPs: []string{"peer.invalid", "127.0.0.2"}, from: "127.0.0.2", wantAccepted: true},
		{name: "non_ip_peer_skipped_other_refused", peerIPs: []string{"peer.invalid", "127.0.0.2"}, from: "127.0.0.3"},
		{name: "check_off_accepts_any", acceptAnyAddress: true, from: "127.0.0.3", wantAccepted: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			t.Cleanup(cancel)
			listen := tt.listen
			if listen == "" {
				listen = "127.0.0.1:0"
			}
			syncer := newP2PSyncer(ctx, "p2p", "a", listen, "", 30*time.Second, 10*time.Second)
			syncer.acceptAnyAddress = tt.acceptAnyAddress
			require.NoError(t, syncer.Start(ctx))
			a := &replica{name: "a", syncer: syncer, loads: newLoads(), peers: &staticPeers{}, cancel: cancel}
			var peers []fwkdl.PeerMetadata
			for i, ip := range tt.peerIPs {
				peers = append(peers, peerOf(fmt.Sprintf("peer-%d", i), net.JoinHostPort(ip, "1")))
			}
			// Set the peers first, so the first published set is the full one.
			a.peers.set(peers...)
			a.publish(t)
			if !tt.noPeerSource {
				syncer.SetPeerSource(a.peers)
				if !tt.acceptAnyAddress {
					require.Eventually(t, func() bool { return syncer.peerAddrs.Load() != nil }, eventually, tick)
				}
				for i := range tt.peerIPs {
					require.Eventually(t, func() bool { return a.link(fmt.Sprintf("peer-%d", i)) != nil }, eventually, tick,
						"every peer gets a link, whatever its address")
				}
			}
			_, port, err := net.SplitHostPort(a.address())
			require.NoError(t, err)

			// Without WaitForReady a refused connection fails the stream at once.
			streamCtx, streamCancel := context.WithTimeout(t.Context(), eventually)
			t.Cleanup(streamCancel)
			stream, err := dialFrom(t, tt.from, net.JoinHostPort("127.0.0.1", port)).NewStream(
				streamCtx, &publishStream, publishMethod, grpc.WaitForReady(tt.wantAccepted),
			)
			if !tt.wantAccepted {
				require.Equal(t, codes.Unavailable, status.Code(err), "a refused connection opens no stream")
				assert.Zero(t, a.requests(testEndpointID))
				return
			}
			require.NoError(t, err)
			require.NoError(t, stream.SendMsg(peerMessage(t, 9)))
			require.Eventually(t, func() bool { return a.requests(testEndpointID) == 9 }, eventually, tick)
		})
	}
}

// TestRefusedPeerConnectsOnceDiscovered checks that a replica refused before
// discovery reports it gets through on gRPC's redial once it is in the set,
// and that new connections from it are refused again once it leaves.
func TestRefusedPeerConnectsOnceDiscovered(t *testing.T) {
	requireLoopbackAliases(t)
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	a.peers.set(peerOf("other", "127.0.0.2:1"))
	a.publish(t)
	require.Eventually(t, func() bool { return a.syncer.isPeerAddress(netip.MustParseAddr("127.0.0.2")) }, eventually, tick)

	conn := dialFrom(t, "127.0.0.3", a.address())
	conn.Connect()
	require.Eventually(t, func() bool { return conn.GetState() == connectivity.TransientFailure }, eventually, tick,
		"the first attempt is refused")
	a.peers.set(peerOf("late", "127.0.0.3:1"))

	ctx, cancel := context.WithTimeout(t.Context(), eventually)
	defer cancel()
	stream, err := conn.NewStream(ctx, &publishStream, publishMethod, grpc.WaitForReady(true))
	require.NoError(t, err)
	require.NoError(t, stream.SendMsg(peerMessage(t, 9)))
	require.Eventually(t, func() bool { return a.requests(testEndpointID) == 9 }, eventually, tick)

	a.peers.set(peerOf("other", "127.0.0.2:1"))
	require.Eventually(t, func() bool { return !a.syncer.isPeerAddress(netip.MustParseAddr("127.0.0.3")) }, eventually, tick)
	refusedCtx, refusedCancel := context.WithTimeout(t.Context(), eventually)
	defer refusedCancel()
	_, err = dialFrom(t, "127.0.0.3", a.address()).NewStream(refusedCtx, &publishStream, publishMethod)
	require.Equal(t, codes.Unavailable, status.Code(err), "a former peer opens no new connection")
}

func TestConnectionsFromOutsideThePeerSetHoldNoSlots(t *testing.T) {
	requireLoopbackAliases(t)
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	a.peers.set(peerOf("client", "127.0.0.2:1"))
	a.publish(t)
	require.Eventually(t, func() bool { return a.syncer.isPeerAddress(netip.MustParseAddr("127.0.0.2")) }, eventually, tick)
	for range maxPeers {
		d := net.Dialer{LocalAddr: &net.TCPAddr{IP: net.ParseIP("127.0.0.3")}}
		idle, err := d.DialContext(t.Context(), "tcp", a.address())
		require.NoError(t, err)
		t.Cleanup(func() { _ = idle.Close() })
	}

	// Under handshakeTimeout, so idle connections holding every slot fail it.
	ctx, cancel := context.WithTimeout(t.Context(), eventually)
	defer cancel()
	stream, err := dialFrom(t, "127.0.0.2", a.address()).NewStream(ctx, &publishStream, publishMethod, grpc.WaitForReady(true))
	require.NoError(t, err)
	require.NoError(t, stream.SendMsg(peerMessage(t, 9)))
	require.Eventually(t, func() bool { return a.requests(testEndpointID) == 9 }, eventually, tick)
}

func TestValuesFromReplicasBeyondMaxPeersAreDropped(t *testing.T) {
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	a.publish(t)
	value, err := crossreplica.EncodeValue(&attrconcurrency.InFlightLoad{Requests: 1})
	require.NoError(t, err)

	now := time.Now()
	for i := range maxPeers + 1 {
		a.syncer.apply(testStateKey, envelope{
			Replica: fmt.Sprintf("peer-%d", i), Pod: "peer", Values: map[string][]byte{testEndpointID: value},
		}, now)
	}
	assert.Equal(t, int64(maxPeers), a.requests(testEndpointID))
	a.syncer.recvMu.Lock()
	assert.Len(t, a.syncer.peers, maxPeers)
	a.syncer.recvMu.Unlock()

	later := now.Add(31 * time.Second)
	a.syncer.expire(later)
	a.syncer.apply(testStateKey, envelope{
		Replica: "peer-new", Pod: "peer", Values: map[string][]byte{testEndpointID: value},
	}, later)
	assert.Equal(t, int64(1), a.requests(testEndpointID), "a replica silent for stateTTL frees its slot")
}

func TestConnectionHoldsAtMostMaxStreams(t *testing.T) {
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	allowLoopbackClient(t, a)
	conn, err := grpc.NewClient(a.address(), grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithDefaultCallOptions(grpc.ForceCodec(frameCodec{})))
	require.NoError(t, err)
	defer func() { _ = conn.Close() }()
	for range maxStreamsPerConnection {
		stream, err := conn.NewStream(context.Background(), &publishStream, publishMethod)
		require.NoError(t, err)
		require.NoError(t, stream.SendMsg([]byte("open")))
	}
	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
	defer cancel()
	_, err = conn.NewStream(ctx, &publishStream, publishMethod)
	require.Error(t, err, "a stream beyond the limit waits until one closes")
}

func TestOversizedMessageOrNonGRPCBytesEndOnlyTheirConnection(t *testing.T) {
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	b := newReplica(t, "b", 30*time.Second, 10*time.Second)
	allowLoopbackClient(t, a)

	// A ZMTP greeting and a frame header that claims 2^62 bytes.
	raw, err := net.Dial("tcp", a.address())
	require.NoError(t, err)
	_, _ = raw.Write(append([]byte{0xff, 0, 0, 0, 0, 0, 0, 0, 1, 0x7f, 3, 0, 'N', 'U', 'L', 'L'}, 0x02, 0x40, 0, 0, 0, 0, 0, 0, 0))
	defer func() { _ = raw.Close() }()

	conn, err := grpc.NewClient(a.address(), grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithDefaultCallOptions(grpc.ForceCodec(frameCodec{})))
	require.NoError(t, err)
	defer func() { _ = conn.Close() }()
	stream, err := conn.NewStream(context.Background(), &publishStream, publishMethod)
	require.NoError(t, err)
	_ = stream.SendMsg(make([]byte, maxMessageBytes+1))
	require.Error(t, stream.RecvMsg(new([]byte)), "the oversized message ends its stream")

	mesh(a, b)
	b.loads.set(testEndpointID, 3)
	publishUntil(t, func() bool { return a.requests(testEndpointID) == 3 }, a, b)
}

func TestIdleConnectionDoesNotBlockPeers(t *testing.T) {
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	b := newReplica(t, "b", 30*time.Second, 10*time.Second)
	allowLoopbackClient(t, a)
	idle, err := net.Dial("tcp", a.address())
	require.NoError(t, err)
	defer func() { _ = idle.Close() }()

	mesh(a, b)
	b.loads.set(testEndpointID, 7)
	start := time.Now()
	publishUntil(t, func() bool { return a.requests(testEndpointID) == 7 }, a, b)
	assert.Less(t, time.Since(start), time.Second, "a connection that never completes its handshake delayed another peer")
}

func TestRestartedPeerOnSameAddressGetsStateBeforeRefresh(t *testing.T) {
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	b := newReplica(t, "b", 30*time.Second, 10*time.Second)
	mesh(a, b)
	a.loads.set(testEndpointID, 5)
	publishUntil(t, func() bool { return b.requests(testEndpointID) == 5 }, a, b)

	address := b.address()
	b.syncer.close()
	restarted := newReplicaAt(t, "b", address, 30*time.Second, 10*time.Second)
	restarted.peers.set(peerOf("a", a.address()))
	start := time.Now()
	publishUntil(t, func() bool { return restarted.requests(testEndpointID) == 5 }, a, restarted)
	assert.Less(t, time.Since(start), 2*redialMaxDelay+dialTimeout, "a's link redials the restarted peer and resends")
}

func TestPeerSetChurnLeaksNoGoroutines(t *testing.T) {
	for _, protocolVersion := range protocolVersions {
		t.Run(protocolVersion, func(t *testing.T) { testPeerSetChurn(t, protocolVersion) })
	}
}

func testPeerSetChurn(t *testing.T, protocolVersion string) {
	_, before := goroutineStacks()
	a := newReplicaWithProtocol(t, "a", protocolVersion, "127.0.0.1:0", 30*time.Second, 10*time.Second)
	b := newReplicaWithProtocol(t, "b", protocolVersion, "127.0.0.1:0", 30*time.Second, 10*time.Second)
	// Goroutines that are still ending would raise the baseline of the next subtest.
	t.Cleanup(func() {
		a.cancel()
		a.syncer.close()
		b.cancel()
		b.syncer.close()
		assert.Eventually(t, func() bool {
			_, total := goroutineStacks()
			return total <= before+2
		}, eventually, 10*time.Millisecond)
	})
	mesh(a, b)
	// A value delivered in each direction shows that both links are connected
	// and served, so the baseline includes the goroutines of the link that the
	// loop closes and reopens.
	a.loads.set(testEndpointID, 2)
	b.loads.set(testEndpointID, 1)
	publishUntil(t, func() bool { return a.requests(testEndpointID) == 3 && b.requests(testEndpointID) == 3 }, a, b)
	require.Equal(t, protocolVersion, a.linkProtocol("b"))
	baseline, baselineTotal := goroutineStacks()

	for range 20 {
		a.peers.set()
		require.Eventually(t, func() bool { return a.link("b") == nil }, eventually, tick)
		a.peers.set(peerOf("b", b.address()))
		require.Eventually(t, func() bool { l := a.link("b"); return l != nil && l.downSince.Load() == 0 }, eventually, tick)
	}
	drained := assert.Eventually(t, func() bool {
		_, total := goroutineStacks()
		return total <= baselineTotal+2
	}, eventually, 10*time.Millisecond)
	if !drained {
		stacks, total := goroutineStacks()
		var added strings.Builder
		for stack, count := range stacks {
			if count > baseline[stack] {
				fmt.Fprintf(&added, "%d above baseline:\n%s\n\n", count-baseline[stack], stack)
			}
		}
		t.Fatalf("goroutines after 20 link closes: %d, baseline %d\n%s", total, baselineTotal, added.String())
	}
}

// stuckConn accepts no data once stuck is closed, as the connection to an
// unreachable peer does when its send buffer is full.
type stuckConn struct {
	net.Conn
	stuck, closed chan struct{}
	closeOnce     sync.Once
}

func (c *stuckConn) Write(b []byte) (int, error) {
	select {
	case <-c.stuck:
		<-c.closed
		return 0, net.ErrClosed
	default:
		return c.Conn.Write(b)
	}
}

func (c *stuckConn) Close() error {
	c.closeOnce.Do(func() { close(c.closed) })
	return c.Conn.Close()
}

// The maintenance loop also expires state and dials new peers. It must not wait
// while gRPC tries to send a last message to a peer that it removes.
func TestRemovingUnreachablePeerDoesNotBlock(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		listener := bufconn.Listen(1 << 10)
		server := grpc.NewServer()
		go func() { _ = server.Serve(listener) }()
		stuck := make(chan struct{})
		conn, err := grpc.NewClient("passthrough:///b",
			grpc.WithTransportCredentials(insecure.NewCredentials()),
			grpc.WithContextDialer(func(ctx context.Context, _ string) (net.Conn, error) {
				c, err := listener.DialContext(ctx)
				return &stuckConn{Conn: c, stuck: stuck, closed: make(chan struct{})}, err
			}))
		require.NoError(t, err)
		conn.Connect()
		synctest.Wait()
		require.Equal(t, connectivity.Ready, conn.GetState())

		ctx, cancel := context.WithCancel(t.Context())
		s := newP2PSyncer(ctx, "p2p", "a", "", "", time.Second, 100*time.Millisecond)
		s.links[types.NamespacedName{Name: "b"}] = &peerLink{conn: conn, cancel: func() {}}
		s.SetPeerSource(&staticPeers{})
		close(stuck)
		start := time.Now()
		s.reconcileLinks(start)
		assert.Zero(t, time.Since(start))
		assert.Empty(t, s.links)

		cancel()
		server.Stop()
		time.Sleep(time.Minute) // gRPC gives up on the connection
		assert.Equal(t, connectivity.Shutdown, conn.GetState())
	})
}

// goroutineStacks returns the number of live goroutines by stack, and their
// total.
func goroutineStacks() (stacks map[string]int, total int) {
	var profile bytes.Buffer
	_ = pprof.Lookup("goroutine").WriteTo(&profile, 1)
	_, records, _ := strings.Cut(profile.String(), "\n")
	stacks = map[string]int{}
	for record := range strings.SplitSeq(records, "\n\n") {
		header, frames, _ := strings.Cut(record, "\n")
		var count int
		if _, err := fmt.Sscanf(header, "%d @", &count); err == nil {
			stacks[frames] += count
			total += count
		}
	}
	return stacks, total
}

func TestDownSinceRecordedWhenStreamEnds(t *testing.T) {
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	b := newReplica(t, "peer", 30*time.Second, 10*time.Second)
	mesh(a, b)
	require.Eventually(t, func() bool {
		l := a.link("peer")
		return l != nil && l.downSince.Load() == 0
	}, eventually, tick)

	time.Sleep(25 * time.Millisecond)
	beforeDrop := time.Now().UnixNano()
	b.syncer.close()

	var downSince int64
	require.Eventually(t, func() bool {
		l := a.link("peer")
		if l == nil {
			return false
		}
		downSince = l.downSince.Load()
		return downSince != 0
	}, eventually, tick)
	assert.GreaterOrEqual(t, downSince, beforeDrop,
		"downSince must be recorded when the stream ends, not when it opened")
}

func TestPeerSnapshotLifecycle(t *testing.T) {
	a := newReplica(t, "a", 30*time.Second, 10*time.Second)
	b := newReplica(t, "b", 30*time.Second, 10*time.Second)
	mesh(a, b)

	var aggregateCalls atomic.Int64
	baseSpec := b.loads.spec()
	spec := fwkdl.CrossReplicaSpec{
		StateKey: baseSpec.StateKey,
		Read:     baseSpec.Read,
		Aggregate: func(values []any) any {
			aggregateCalls.Add(1)
			return baseSpec.Aggregate(values)
		},
	}

	// Before first SetBatch, PeerSnapshot returns ok=false.
	_, _, ok := b.syncer.PeerSnapshot(spec, testEndpointID)
	require.False(t, ok)

	// First SetBatch establishes an empty snapshot with ok=true and version=0.
	require.Empty(t, b.syncer.SetBatch(context.Background(), spec, []string{testEndpointID}, time.Second))
	peer, v0, ok := b.syncer.PeerSnapshot(spec, testEndpointID)
	require.True(t, ok)
	require.Zero(t, v0)
	require.Equal(t, int64(0), peer.(*attrconcurrency.InFlightLoad).Requests)

	// Peer update increments version and populates the peer-only aggregate.
	a.loads.set(testEndpointID, 5)
	publishUntil(t, func() bool {
		p, v, ok := b.syncer.PeerSnapshot(spec, testEndpointID)
		return ok && v > v0 && p.(*attrconcurrency.InFlightLoad).Requests == 5
	}, a)

	peer, v1, ok := b.syncer.PeerSnapshot(spec, testEndpointID)
	require.True(t, ok)
	require.Greater(t, v1, v0)
	require.Equal(t, int64(5), peer.(*attrconcurrency.InFlightLoad).Requests)
	aggCallsAfterFirst := aggregateCalls.Load()

	// Periodic unchanged resend refreshes receivedAt without re-aggregating or bumping version.
	receivedAt := func() time.Time {
		b.syncer.recvMu.Lock()
		defer b.syncer.recvMu.Unlock()
		return b.syncer.received[testStateKey][testEndpointID].byReplica[a.syncer.replicaID].receivedAt
	}
	firstRecv := receivedAt()
	a.syncer.sendMu.Lock()
	a.syncer.sent[testStateKey][testEndpointID].sentAt = time.Now().Add(-a.syncer.refreshInterval)
	a.syncer.sendMu.Unlock()
	a.publish(t)
	require.Eventually(t, func() bool { return receivedAt().After(firstRecv) }, eventually, tick)

	peer, vAfterResend, ok := b.syncer.PeerSnapshot(spec, testEndpointID)
	require.True(t, ok)
	require.Equal(t, v1, vAfterResend, "unchanged resend must not bump version")
	require.Equal(t, int64(5), peer.(*attrconcurrency.InFlightLoad).Requests)
	require.Equal(t, aggCallsAfterFirst, aggregateCalls.Load(), "unchanged resend must not re-run Aggregate")

	// Changed payload bumps version and updates aggregate.
	a.loads.set(testEndpointID, 9)
	a.publish(t)
	require.Eventually(t, func() bool {
		p, v, ok := b.syncer.PeerSnapshot(spec, testEndpointID)
		return ok && v > v1 && p.(*attrconcurrency.InFlightLoad).Requests == 9
	}, eventually, tick)
	_, v2, _ := b.syncer.PeerSnapshot(spec, testEndpointID)
	require.Greater(t, v2, v1)
	aggCallsBeforeNoOpDelete := aggregateCalls.Load()

	// A Deleted envelope from a replica with no stored value for endpointID does
	// not re-aggregate or bump version.
	b.syncer.apply(testStateKey, envelope{
		Replica: "unknown-replica",
		Pod:     "unknown",
		Deleted: []string{testEndpointID},
	}, time.Now())
	peer, vAfterNoOpDelete, ok := b.syncer.PeerSnapshot(spec, testEndpointID)
	require.True(t, ok)
	require.Equal(t, v2, vAfterNoOpDelete, "no-op peer delete must not bump version")
	require.Equal(t, int64(9), peer.(*attrconcurrency.InFlightLoad).Requests)
	require.Equal(t, aggCallsBeforeNoOpDelete, aggregateCalls.Load(), "no-op peer delete must not re-run Aggregate")

	// Expiry transitions to an empty snapshot with ok=true and an incremented version.
	b.syncer.expire(time.Now().Add(b.syncer.stateTTL + time.Second))
	peer, v3, ok := b.syncer.PeerSnapshot(spec, testEndpointID)
	require.True(t, ok, "expired peer state must keep ok=true so importers see the empty transition")
	require.Greater(t, v3, v2)
	require.Equal(t, int64(0), peer.(*attrconcurrency.InFlightLoad).Requests)

	// Subsequent expiry with no peers keeps version unchanged.
	b.syncer.expire(time.Now().Add(2*b.syncer.stateTTL + time.Second))
	_, v4, ok := b.syncer.PeerSnapshot(spec, testEndpointID)
	require.True(t, ok)
	require.Equal(t, v3, v4)

	// Delete clears both cached snapshot and received peer state, resetting ok to false.
	a.loads.set(testEndpointID, 11)
	a.publish(t)
	require.Eventually(t, func() bool {
		p, v, ok := b.syncer.PeerSnapshot(spec, testEndpointID)
		return ok && v > v3 && p.(*attrconcurrency.InFlightLoad).Requests == 11
	}, eventually, tick)

	require.NoError(t, b.syncer.Delete(context.Background(), testStateKey, testEndpointID))
	_, _, ok = b.syncer.PeerSnapshot(spec, testEndpointID)
	require.False(t, ok, "PeerSnapshot must return ok=false after Delete")
	b.syncer.recvMu.Lock()
	assert.Empty(t, b.syncer.received[testStateKey][testEndpointID])
	b.syncer.recvMu.Unlock()
}

// BenchmarkSetToPeerGet measures the time from a changed value's SetBatch on
// one replica to Get returning it on another, over loopback TCP.
func BenchmarkSetToPeerGet(b *testing.B) {
	src := newReplica(b, "a", 30*time.Second, 10*time.Second)
	dst := newReplica(b, "b", 30*time.Second, 10*time.Second)
	mesh(src, dst)
	dst.publish(b)
	src.loads.set(testEndpointID, 1)
	for dst.requests(testEndpointID) != 1 {
		src.publish(b)
		time.Sleep(time.Millisecond)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		want := int64(i + 2)
		src.loads.set(testEndpointID, want)
		for dst.requests(testEndpointID) != want {
			src.publish(b)
		}
	}
}

// sendMessage applies one message from a peer, with adds in the given order for v2.
func sendMessage(s *P2PSyncer, version, from string, adds, deletes []string, raw []byte, now time.Time) {
	if version == protocolVersionV1 {
		values := make(map[string][]byte, len(adds))
		for _, id := range adds {
			values[id] = raw
		}
		s.apply(testStateKey, envelope{Replica: from, Values: values, Deleted: deletes}, now)
		return
	}
	values := make([]*v2pb.EndpointValue, 0, len(adds))
	for _, id := range adds {
		values = append(values, &v2pb.EndpointValue{EndpointId: id, Payload: raw})
	}
	s.applySnapshotV2(testStateKey, from, from, values, deletes, 0, now)
}

// limitedReplica publishes x/000 .. x/<local-1> with the given limit.
func limitedReplica(ctx context.Context, t testing.TB, limit, local int) (*replica, []string) {
	t.Helper()
	s := newP2PSyncer(ctx, "p2p", "a", "", "", 30*time.Second, 10*time.Second)
	s.maxEntriesPerKey = limit
	r := &replica{syncer: s, loads: newLoads()}
	ids := make([]string, local)
	for i := range ids {
		ids[i] = fmt.Sprintf("x/%03d", i)
		require.NoError(t, s.Set(t.Context(), r.loads.spec(), ids[i]))
	}
	return r, ids
}

// Peers that resend the same full message keep every retained endpoint complete,
// whatever the order inside the message.
func TestMaxEntriesPerKeyKeepsAllPeersAcrossResends(t *testing.T) {
	raw, err := crossreplica.EncodeValue(&attrconcurrency.InFlightLoad{Requests: 5})
	require.NoError(t, err)
	tests := []struct {
		name    string
		version string
		limit   int
		peers   []string
		reverse bool
	}{
		{"v1_limit_2", protocolVersionV1, 2, []string{"b", "c"}, false},
		{"v1_limit_32", protocolVersionV1, 32, []string{"b", "c"}, false},
		{"v1_limit_32_three_peers", protocolVersionV1, 32, []string{"b", "c", "d"}, false},
		{"v2_limit_2", protocolVersionV2, 2, []string{"b", "c"}, false},
		{"v2_limit_2_reversed", protocolVersionV2, 2, []string{"b", "c"}, true},
		{"v2_limit_32", protocolVersionV2, 32, []string{"b", "c"}, false},
		{"v2_limit_32_three_peers", protocolVersionV2, 32, []string{"b", "c", "d"}, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r, ids := limitedReplica(t.Context(), t, tt.limit, tt.limit+1)
			adds := slices.Clone(ids)
			if tt.reverse {
				slices.Reverse(adds)
			}
			kept := tt.limit - tt.limit/16
			now := time.Now()
			for i := range 10 * len(tt.peers) {
				sendMessage(r.syncer, tt.version, tt.peers[i%len(tt.peers)], adds, nil, raw, now.Add(time.Duration(i)*time.Second))
				require.Len(t, r.syncer.received[testStateKey], kept)
				want := int64(5 * min(i+1, len(tt.peers)))
				for _, id := range ids[len(ids)-kept:] {
					require.Equal(t, want, r.requests(id), "message %d, %s", i, id)
				}
			}
		})
	}
}

// The limit is applied to what a message leaves behind, not to each value in it.
func TestMaxEntriesPerKeyAppliesToTheWholeMessage(t *testing.T) {
	raw, err := crossreplica.EncodeValue(&attrconcurrency.InFlightLoad{Requests: 5})
	require.NoError(t, err)
	for _, version := range []string{protocolVersionV1, protocolVersionV2} {
		for _, limit := range []int{2, 32} {
			t.Run(fmt.Sprintf("%s_limit_%d_delete_and_add_at_the_limit", version, limit), func(t *testing.T) {
				r, ids := limitedReplica(t.Context(), t, limit, limit+1)
				now := time.Now()
				for i, id := range ids[:limit] {
					sendMessage(r.syncer, version, "b", []string{id}, nil, raw, now.Add(time.Duration(i)*time.Millisecond))
				}
				sendMessage(r.syncer, version, "b", ids[limit:], ids[:1], raw, now.Add(time.Second))
				assert.Len(t, r.syncer.received[testStateKey], limit)
				for _, id := range ids[1:] {
					assert.Equal(t, int64(5), r.requests(id), id)
				}
			})
		}
		t.Run(version+"_trims_after_a_value_that_does_not_decode", func(t *testing.T) {
			r, ids := limitedReplica(t.Context(), t, 2, 4)
			values := map[string][]byte{ids[0]: raw, ids[1]: raw, ids[2]: raw, ids[3]: []byte("bad")}
			if version == protocolVersionV1 {
				r.syncer.apply(testStateKey, envelope{Replica: "b", Values: values}, time.Now())
			} else {
				evs := make([]*v2pb.EndpointValue, 0, len(ids))
				for _, id := range ids {
					evs = append(evs, &v2pb.EndpointValue{EndpointId: id, Payload: values[id]})
				}
				r.syncer.applySnapshotV2(testStateKey, "b", "b", evs, nil, 0, time.Now())
			}
			assert.Equal(t, ids[1:3], slices.Sorted(maps.Keys(r.syncer.received[testStateKey])))
		})
		// The documented limitation: an eviction drops every peer's value, so
		// an endpoint that one peer sends again counts that peer only.
		t.Run(version+"_counts_some_peers_only_when_they_publish_different_endpoints", func(t *testing.T) {
			r, ids := limitedReplica(t.Context(), t, 2, 4)
			now := time.Now()
			sendMessage(r.syncer, version, "b", ids[:2], nil, raw, now)
			sendMessage(r.syncer, version, "c", []string{ids[0], ids[2], ids[3]}, nil, raw, now.Add(time.Second))
			sendMessage(r.syncer, version, "b", ids[:2], nil, raw, now.Add(2*time.Second))
			assert.Equal(t, int64(5), r.requests(ids[0]), "both peers publish it, one counts")
		})
	}
}

// Readers must not see a peer value that the same message then deletes or evicts.
func TestMaxEntriesPerKeyPublishesOnlyWhatAMessageKeeps(t *testing.T) {
	raw, err := crossreplica.EncodeValue(&attrconcurrency.InFlightLoad{Requests: 5})
	require.NoError(t, err)
	for _, version := range []string{protocolVersionV1, protocolVersionV2} {
		for _, tc := range []struct {
			name              string
			limit, sent, kept int
			deletes           int
		}{
			{name: "limit_1_evicts", limit: 1, sent: 2, kept: 1},
			{name: "limit_1_deletes", limit: 1, sent: 2, deletes: 1, kept: 1},
			{name: "limit_32_evicts", limit: 32, sent: 33, kept: 30},
			{name: "limit_32_deletes", limit: 32, sent: 33, deletes: 1, kept: 32},
		} {
			t.Run(version+"_"+tc.name, func(t *testing.T) {
				r, ids := limitedReplica(t.Context(), t, tc.limit, tc.sent)
				ks := r.syncer.specs[testStateKey]
				aggregate, published := ks.aggregate, 0
				ks.aggregate = func(values []any) any {
					published++
					return aggregate(values)
				}
				versions := func() []uint64 {
					out := make([]uint64, len(ids))
					for i, id := range ids {
						_, out[i], _ = r.syncer.PeerSnapshot(r.loads.spec(), id)
					}
					return out
				}
				now := time.Now()
				sendMessage(r.syncer, version, "b", ids, ids[:tc.deletes], raw, now)
				assert.Equal(t, tc.kept, published)
				assert.Len(t, r.syncer.received[testStateKey], tc.kept)

				before := versions()
				sendMessage(r.syncer, version, "b", ids, ids[:tc.deletes], raw, now.Add(time.Second))
				assert.Equal(t, before, versions(), "an identical message changed a version")
			})
		}
	}
}

// The map holds the whole message before it is trimmed. The eviction log
// reports how many endpoints the pass removed, which gives that peak.
func TestMaxEntriesPerKeyPeaksAtOneMessage(t *testing.T) {
	const limit, sent = 32, 100
	raw, err := crossreplica.EncodeValue(&attrconcurrency.InFlightLoad{Requests: 5})
	require.NoError(t, err)
	for _, version := range []string{protocolVersionV1, protocolVersionV2} {
		t.Run(version, func(t *testing.T) {
			var logged []string
			logger := funcr.New(func(_, args string) { logged = append(logged, args) }, funcr.Options{})
			r, ids := limitedReplica(logr.NewContext(t.Context(), logger), t, limit, sent)
			sendMessage(r.syncer, version, "b", ids, nil, raw, time.Now())
			assert.Regexp(t, fmt.Sprintf(`"evicted"=%d\b`, sent-limit+limit/16), strings.Join(logged, "\n"))
			assert.Len(t, r.syncer.received[testStateKey], limit-limit/16)
		})
	}
}

type retainingNode struct {
	ID    string
	Parts []any
}

func (n *retainingNode) Clone() fwkdl.Cloneable {
	return &retainingNode{ID: n.ID, Parts: slices.Clone(n.Parts)}
}

func TestAggregateOwnershipAndConcurrentRead(t *testing.T) {
	s, _ := newSequenceTestSyncer(t, time.Minute, time.Second)
	spec := fwkdl.CrossReplicaSpec{
		StateKey:  "tree",
		Read:      func(string) fwkdl.Cloneable { return &retainingNode{ID: "local"} },
		Aggregate: func(values []any) any { return &retainingNode{Parts: values} },
	}
	require.Empty(t, s.SetBatch(t.Context(), spec, []string{"ep", "other", "x", "y"}, time.Second))
	encodeLeaf := func(id string) []byte {
		raw, err := crossreplica.EncodeValue(&retainingNode{ID: id})
		require.NoError(t, err)
		return raw
	}
	apply := func(peer, endpointID string) {
		s.applySnapshotV2(spec.StateKey, peer, peer,
			[]*v2pb.EndpointValue{{EndpointId: endpointID, Payload: encodeLeaf(peer)}}, nil, 0, time.Now())
	}

	steps := []struct {
		peer string
		want []string
	}{
		{peer: "c", want: []string{"c"}},
		{peer: "a", want: []string{"a", "c"}},
		{peer: "b", want: []string{"a", "b", "c"}},
	}
	retained := make([]*retainingNode, len(steps))
	for i, step := range steps {
		apply(step.peer, "ep")
		got, _, ok := s.PeerSnapshot(spec, "ep")
		require.True(t, ok)
		node := got.(*retainingNode)
		retained[i] = node
		require.Len(t, node.Parts, len(step.want))
		require.Equal(t, len(node.Parts), cap(node.Parts))
		apply("other-"+step.peer, "other")
		for j, wantID := range step.want {
			leaf, ok := node.Parts[j].(*retainingNode)
			require.True(t, ok, "step %d part %d has type %T", i, j, node.Parts[j])
			require.Equal(t, wantID, leaf.ID)
		}
	}
	for i, step := range steps {
		for j, wantID := range step.want {
			leaf, ok := retained[i].Parts[j].(*retainingNode)
			require.True(t, ok, "retained step %d part %d has type %T", i, j, retained[i].Parts[j])
			require.Equal(t, wantID, leaf.ID)
		}
	}

	for _, peer := range []string{"c", "a", "b"} {
		apply(peer, "x")
		snapshot, _, ok := s.PeerSnapshot(spec, "x")
		require.True(t, ok)
		result := make(chan any, 1)
		go func() {
			result <- snapshot.(*retainingNode).Parts[0]
		}()
		apply(peer, "y")
		part, ok := (<-result).(*retainingNode)
		require.True(t, ok)
		require.NotEmpty(t, part.ID)
	}
}

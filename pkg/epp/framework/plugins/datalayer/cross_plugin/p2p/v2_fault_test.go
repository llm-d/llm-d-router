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
	"context"
	"fmt"
	"math/rand/v2"
	"net"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/backoff"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/keepalive"
	"google.golang.org/grpc/test/bufconn"
	"google.golang.org/protobuf/proto"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/internal/v2pb"
)

const (
	faultStateTTL  = 10 * time.Second
	faultRefresh   = 200 * time.Millisecond
	faultPublish   = 50 * time.Millisecond
	faultEndpoints = 3
	// faultHashes is the most that a window holds. It takes several pages, and the
	// windows of all endpoints exceed the bulk budget of one interval.
	faultHashes = 40_000
	faultBuffer = 1 << 20 // bytes that a connection accepts while it stalls
)

// FuzzV2ConvergesAfterFaults runs replicas that change their state while their
// network fails and their peers restart. Whatever the failures were, every
// replica holds the exact state of its live peers soon after they stop. The seed
// selects the changes and faults.
func FuzzV2ConvergesAfterFaults(f *testing.F) {
	for seed := range uint64(4) {
		f.Add(seed)
	}
	f.Fuzz(func(t *testing.T, seed uint64) {
		t.Parallel()
		synctest.Test(t, func(t *testing.T) { testV2ConvergesAfterFaults(t, seed) })
	})
}

func testV2ConvergesAfterFaults(t *testing.T, seed uint64) {
	const steps = 120
	names := []string{"a", "b", "c"}
	n := newFaultNet(seed)
	rng := n.newRand()
	replicas := make([]*faultReplica, len(names))
	for i := range names {
		replicas[i] = n.start(t, i, names)
	}
	defer func() {
		n.heal()
		for _, r := range replicas {
			n.stop(r, false)
		}
		time.Sleep(time.Second) // the connections deliver what they hold, then end
	}()

	stalls := map[[2]string]time.Time{} // when each one ends
	endStalls := func() {
		for pair, end := range stalls {
			if time.Now().After(end) {
				n.stall(pair, false)
				delete(stalls, pair)
			}
		}
	}
	for range steps {
		time.Sleep(time.Duration(5+rng.IntN(60)) * time.Millisecond)
		endStalls()
		from := rng.IntN(len(names))
		to := (from + 1 + rng.IntN(len(names)-1)) % len(names)
		pair := [2]string{names[from], names[to]}
		switch fault := rng.IntN(100); {
		case fault < 12:
			n.cut(pair)
		case fault < 17:
			limit := time.Second
			if rng.IntN(4) == 0 {
				limit = 2 * (keepaliveTime + keepaliveTimeout) // may end the connection
			}
			n.stall(pair, true)
			stalls[pair] = time.Now().Add(time.Duration(rng.Int64N(int64(limit))))
		case fault < 27:
			n.mu.Lock()
			n.lossy = !n.lossy
			n.mu.Unlock()
		case fault < 30:
			n.stop(replicas[from], fault < 29)
			replicas[from] = n.start(t, from, names)
		}
		synctest.Wait()
		for _, r := range replicas {
			assertSequencedBytes(t, r.syncer)
			assertWindowsValid(t, r.syncer)
		}
		if t.Failed() {
			return
		}
	}

	for _, r := range replicas {
		r.frozen.Store(true)
	}
	for len(stalls) > 0 {
		time.Sleep(time.Second)
		endStalls()
	}
	n.heal()
	// A link waits up to redialMaxDelay for its next stream, which then waits as
	// long for a connection.
	time.Sleep(2*redialMaxDelay + time.Second)
	synctest.Wait()
	assertCurrent(t, replicas)
	// The state of a crashed replica, and state whose delete was lost, leave at
	// the TTL.
	time.Sleep(faultStateTTL)
	synctest.Wait()
	assertCurrent(t, replicas)
	assertNothingElse(t, replicas)
	if t.Failed() {
		return
	}

	replicas[0].remove(t, 0)
	n.stop(replicas[2], true)
	replicas = replicas[:2]
	time.Sleep(time.Second)
	synctest.Wait()
	assertCurrent(t, replicas)
	assertNothingElse(t, replicas)
}

// faultNet is an in-memory network between replicas. It breaks and stalls
// connections, and loses, repeats and delays the messages on them.
type faultNet struct {
	seed, streams, starts uint64

	mu        sync.Mutex
	changed   *sync.Cond // stalled or a connection changed
	rng       *rand.Rand
	listeners map[string]*bufconn.Listener
	conns     map[*faultConn]struct{}
	stalled   map[[2]string]bool // connections from one replica to another
	lossy     bool
}

func newFaultNet(seed uint64) *faultNet {
	n := &faultNet{
		seed:      seed,
		listeners: map[string]*bufconn.Listener{},
		conns:     map[*faultConn]struct{}{},
		stalled:   map[[2]string]bool{},
	}
	n.changed = sync.NewCond(&n.mu)
	n.rng = n.newRand()
	return n
}

func (n *faultNet) newRand() *rand.Rand {
	n.streams++
	return rand.New(rand.NewPCG(n.seed, n.streams))
}

func (n *faultNet) dial(from, to string) (net.Conn, error) {
	n.mu.Lock()
	listener := n.listeners[to]
	n.mu.Unlock()
	if listener == nil {
		return nil, syscall.ECONNREFUSED
	}
	conn, err := listener.Dial()
	if err != nil {
		return nil, err
	}
	n.mu.Lock()
	c := &faultConn{Conn: conn, net: n, pair: [2]string{from, to}, delay: time.Duration(n.rng.IntN(30)) * time.Millisecond}
	n.conns[c] = struct{}{}
	n.mu.Unlock()
	go c.deliver()
	return c, nil
}

// cut resets the connections of a pair. Data that did not arrive is lost.
func (n *faultNet) cut(pair [2]string) {
	n.mu.Lock()
	defer n.mu.Unlock()
	for c := range n.conns {
		if c.pair == pair {
			c.closed, c.unsent = true, nil
			_ = c.Conn.Close()
		}
	}
	n.changed.Broadcast()
}

// stall holds the traffic of a pair in both directions while its connections
// stay open, as packet loss does until TCP retransmits.
func (n *faultNet) stall(pair [2]string, on bool) {
	n.mu.Lock()
	defer n.mu.Unlock()
	n.stalled[pair] = on
	n.changed.Broadcast()
}

func (n *faultNet) heal() {
	n.mu.Lock()
	defer n.mu.Unlock()
	n.lossy = false
	clear(n.stalled)
	n.changed.Broadcast()
}

// messageFault draws from [0, 100). A network without message loss returns 100.
func (n *faultNet) messageFault() int {
	n.mu.Lock()
	defer n.mu.Unlock()
	if !n.lossy {
		return 100
	}
	return n.rng.IntN(100)
}

// faultConn is the dialing side of a connection. As with TCP, a write succeeds
// once it is buffered, and buffered data still arrives after Close.
type faultConn struct {
	net.Conn
	net   *faultNet
	pair  [2]string
	delay time.Duration
	// The fields below are guarded by net.mu.
	unsent []byte
	closed bool
}

func (c *faultConn) deliver() {
	defer func() { _ = c.Conn.Close() }()
	for {
		c.net.mu.Lock()
		for len(c.unsent) == 0 && !c.closed {
			c.net.changed.Wait()
		}
		c.net.mu.Unlock()
		time.Sleep(c.delay)
		c.net.mu.Lock()
		for c.net.stalled[c.pair] {
			c.net.changed.Wait()
		}
		data := c.unsent
		c.unsent = nil
		if len(data) == 0 {
			delete(c.net.conns, c)
			c.net.mu.Unlock()
			return
		}
		c.net.changed.Broadcast()
		c.net.mu.Unlock()
		if _, err := c.Conn.Write(data); err != nil {
			_ = c.Close()
		}
	}
}

func (c *faultConn) Read(b []byte) (int, error) {
	read, err := c.Conn.Read(b)
	time.Sleep(c.delay)
	c.net.mu.Lock()
	defer c.net.mu.Unlock()
	for c.net.stalled[c.pair] && !c.closed {
		c.net.changed.Wait()
	}
	if c.closed {
		return 0, net.ErrClosed
	}
	return read, err
}

func (c *faultConn) Write(b []byte) (int, error) {
	c.net.mu.Lock()
	defer c.net.mu.Unlock()
	for len(c.unsent) >= faultBuffer && !c.closed {
		c.net.changed.Wait()
	}
	if c.closed {
		return 0, net.ErrClosed
	}
	c.unsent = append(c.unsent, b...)
	c.net.changed.Broadcast()
	return len(b), nil
}

func (c *faultConn) Close() error {
	c.net.mu.Lock()
	defer c.net.mu.Unlock()
	c.closed = true
	c.net.changed.Broadcast()
	return c.SetReadDeadline(time.Now()) // ends a blocked Read
}

// faultStream loses and repeats the encoded messages of one stream, delays its
// sequence pages, and loses repair requests. Hello, HelloAck and Leaving always
// pass. A delete is never delayed, because the sender promises that it arrives
// before the state that is published after it.
type faultStream struct {
	grpc.ClientStream
	net  *faultNet
	held []byte // a page that is sent after some of the messages that follow it
}

func (s *faultStream) SendMsg(m any) error {
	frame, encoded := m.([]byte)
	if !encoded {
		return s.ClientStream.SendMsg(m)
	}
	send := [][]byte{frame}
	switch fault := s.net.messageFault(); {
	case fault < 15:
		send = nil
	case fault < 25:
		send = [][]byte{frame, frame}
	case fault < 40 && s.held == nil:
		var req v2pb.SyncRequest
		if proto.Unmarshal(frame, &req) == nil && req.GetSequence() != nil {
			s.held = frame
			return nil
		}
	}
	if s.held != nil && s.net.messageFault() >= 75 {
		send = append(send, s.held)
		s.held = nil
	}
	for _, frame := range send {
		if err := s.ClientStream.SendMsg(frame); err != nil {
			return err
		}
	}
	return nil
}

func (s *faultStream) RecvMsg(m any) error {
	for {
		if err := s.ClientStream.RecvMsg(m); err != nil {
			return err
		}
		if resp, ok := m.(*v2pb.SyncResponse); !ok || resp.GetRepair() == nil || s.net.messageFault() >= 15 {
			return nil
		}
	}
}

// faultReplica publishes a prefix window and a load for each endpoint it has.
// Each hash in a window names the replica, the endpoint, the life of the window
// and the generation it was published at, so a misplaced prompt identifies itself.
type faultReplica struct {
	name    string
	id      uint64
	syncer  *P2PSyncer
	prefix  *prefixHarness
	loads   *loads
	lives   [faultEndpoints]uint64
	floors  [faultEndpoints]uint64 // the lowest generation of the next prompt
	frozen  atomic.Bool            // stops the changes, not the publications
	stopped chan struct{}          // closed once the publisher returned
	cancel  context.CancelFunc
}

func faultEndpoint(i int) string { return fmt.Sprintf("ns/ep%d", i) }

// start runs a replica on the network and links it to the other names.
func (n *faultNet) start(t *testing.T, index int, names []string) *faultReplica {
	t.Helper()
	n.starts++
	name := names[index]
	ctx, cancel := context.WithCancel(context.Background())
	s := newP2PSyncer(ctx, "p2p", name, "", "", faultStateTTL, faultRefresh)
	s.protocolVersion = protocolVersionV2

	// The links are those of dial, except that they cross the faulty network.
	var links []*peerLink
	for _, peer := range names {
		if peer == name {
			continue
		}
		conn, err := grpc.NewClient("passthrough:///"+peer,
			grpc.WithContextDialer(func(context.Context, string) (net.Conn, error) { return n.dial(name, peer) }),
			grpc.WithTransportCredentials(insecure.NewCredentials()),
			grpc.WithDefaultCallOptions(grpc.MaxCallSendMsgSize(maxV2MessageBytes), grpc.MaxCallRecvMsgSize(maxV2MessageBytes)),
			grpc.WithKeepaliveParams(keepalive.ClientParameters{Time: keepaliveTime, Timeout: keepaliveTimeout, PermitWithoutStream: true}),
			grpc.WithConnectParams(grpc.ConnectParams{
				Backoff:           backoff.Config{BaseDelay: 50 * time.Millisecond, Multiplier: 1.6, MaxDelay: redialMaxDelay},
				MinConnectTimeout: dialTimeout,
			}),
			grpc.WithStreamInterceptor(func(ctx context.Context, desc *grpc.StreamDesc, cc *grpc.ClientConn, method string, streamer grpc.Streamer, opts ...grpc.CallOption) (grpc.ClientStream, error) {
				stream, err := streamer(ctx, desc, cc, method, opts...)
				if err != nil {
					return nil, err
				}
				return &faultStream{ClientStream: stream, net: n}, nil
			}),
		)
		require.NoError(t, err)
		link := &peerLink{id: types.NamespacedName{Namespace: testNamespace, Name: peer}, address: peer, conn: conn, cancel: cancel, done: make(chan struct{})}
		link.setProtocol(linkProtocolV2)
		link.v2MaxFrame.Store(maxV2MessageBytes)
		link.downSince.Store(time.Now().UnixNano())
		s.links[link.id] = link
		links = append(links, link)
	}
	s.linkList.Store(&links)
	for _, link := range links {
		go s.send(ctx, link)
	}
	go s.maintain()
	listener := bufconn.Listen(64 << 10)
	go func() { _ = s.server.Serve(listener) }()
	n.mu.Lock()
	n.listeners[name] = listener
	n.mu.Unlock()

	r := &faultReplica{name: name, id: n.starts, syncer: s, prefix: newPrefixHarness(), loads: newLoads(), stopped: make(chan struct{}), cancel: cancel}
	for i := range faultEndpoints {
		r.newWindow(i, 0)
	}
	go r.publish(ctx, t, n.newRand())
	return r
}

// stop ends the replica. A graceful stop withdraws its state from the peers.
func (n *faultNet) stop(r *faultReplica, graceful bool) {
	if graceful {
		ctx, cancel := context.WithTimeout(context.Background(), time.Second)
		r.syncer.Close(ctx)
		cancel()
	}
	n.mu.Lock()
	delete(n.listeners, r.name)
	n.mu.Unlock()
	r.cancel()
	<-r.stopped
	// close runs when the context ends, and empties the links last. A second call
	// would wait for it on a mutex, where the clock of the bubble stands still.
	for len(*r.syncer.linkList.Load()) > 0 {
		time.Sleep(time.Millisecond)
	}
}

// newWindow empties the window of an endpoint. Its next prompt is at floor.
func (r *faultReplica) newWindow(i int, floor uint64) {
	r.lives[i]++
	r.floors[i] = floor
	setHarnessPrefix(r.prefix, faultEndpoint(i), &attrprefix.PrefixHashSet{})
	r.loads.set(faultEndpoint(i), 0)
}

func (r *faultReplica) remove(t *testing.T, i int) {
	id := faultEndpoint(i)
	assert.NoError(t, r.syncer.Delete(context.Background(), testPrefixStateKey, id))
	assert.NoError(t, r.syncer.Delete(context.Background(), testStateKey, id))
	setHarnessPrefix(r.prefix, id, nil)
}

// window returns nil for an endpoint that the replica does not have.
func (r *faultReplica) window(id string) *attrprefix.PrefixHashSet {
	r.prefix.mu.Lock()
	defer r.prefix.mu.Unlock()
	return r.prefix.local[id]
}

// prefixSpec returns the windows without a copy, as approximateprefix does.
func (r *faultReplica) prefixSpec() fwkdl.CrossReplicaSpec {
	spec := r.prefix.spec()
	spec.Read = func(id string) fwkdl.Cloneable { return r.window(id) }
	return spec
}

// publish changes and publishes the state of the replica until ctx ends.
func (r *faultReplica) publish(ctx context.Context, t *testing.T, rng *rand.Rand) {
	defer close(r.stopped)
	ticker := time.NewTicker(faultPublish)
	defer ticker.Stop()
	for ctx.Err() == nil {
		var ids []string
		for i := range faultEndpoints {
			if id := faultEndpoint(i); r.window(id) != nil {
				ids = append(ids, id)
			}
		}
		if len(ids) > 0 {
			assert.Empty(t, r.syncer.SetBatch(context.Background(), r.prefixSpec(), ids, time.Second))
			assert.Empty(t, r.syncer.SetBatch(context.Background(), r.loads.spec(), ids, time.Second))
		}
		select {
		case <-ctx.Done():
		case <-ticker.C:
		}
		for range rng.IntN(4) {
			if !r.frozen.Load() {
				r.change(t, rng)
			}
		}
	}
}

// change applies one random update to the state that the replica publishes.
func (r *faultReplica) change(t *testing.T, rng *rand.Rand) {
	i := rng.IntN(faultEndpoints)
	id := faultEndpoint(i)
	window := r.window(id)
	if window == nil {
		if rng.IntN(4) == 0 {
			r.newWindow(i, 0) // a Delete lets a producer reuse generations
		}
		return
	}
	base, tip := window.SequenceBase(), window.SequenceTip()
	advance := func(base uint64, elems ...[]byte) {
		next, err := window.Advance(base, elems)
		assert.NoError(t, err)
		setHarnessPrefix(r.prefix, id, next.(*attrprefix.PrefixHashSet))
	}
	switch op := rng.IntN(100); {
	case op < 40:
		size := 1 + rng.IntN(8)
		if rng.IntN(8) == 0 {
			size = 1 + rng.IntN(faultHashes)
		}
		prompt := make([]uint64, size)
		for j := range prompt {
			prompt[j] = r.hash(i, max(tip, r.floors[i]))
		}
		keep := tip
		for total := size; keep > base && tip-keep < 12; keep-- {
			if total += len(window.Prompts[keep-1-base]); total > faultHashes {
				break
			}
		}
		advance(max(keep, r.floors[i]), encodePrompt(prompt...))
	case op < 50 && base < tip:
		advance(base + 1 + rng.Uint64N(tip-base))
	case op < 60 && base < tip:
		advance(base, encodeRetract(base+rng.Uint64N(tip-base)))
	case op < 65:
		r.remove(t, i)
	case op < 68:
		r.newWindow(i, max(tip, r.floors[i]))
	case op < 90:
		r.loads.set(id, rng.Int64N(100))
	}
}

func (r *faultReplica) hash(endpoint int, gen uint64) uint64 {
	return r.id<<56 | uint64(endpoint)<<48 | r.lives[endpoint]<<32 | gen
}

// assertSequencedBytes checks that s charges its peers for exactly what it holds.
func assertSequencedBytes(t *testing.T, s *P2PSyncer) {
	t.Helper()
	s.recvMu.Lock()
	defer s.recvMu.Unlock()
	byPeer := map[string]int64{}
	var total int64
	for endpointID, ep := range s.received[testPrefixStateKey] {
		for replica, rv := range ep.byReplica {
			var want int64
			if rv.value != nil {
				size, ok := sequencedValueBytes(rv.value.(fwkdl.SequencedValue), s.seqLimits.window)
				assert.True(t, ok, "window of %s from %s is over the limit", endpointID, replica)
				want = size
			}
			assert.Equal(t, want, rv.seq.bytes, "bytes charged for %s from %s", endpointID, replica)
			byPeer[replica] += rv.seq.bytes
			total += rv.seq.bytes
		}
	}
	for replica, bytes := range byPeer {
		assert.Equal(t, bytes, s.seqPeerBytes[replica], "bytes charged to %s", replica)
	}
	assert.Equal(t, total, s.seqTotalBytes)
}

// assertWindowsValid checks that every prompt that s holds is one that the peer
// published for that endpoint at that generation, in a single life.
func assertWindowsValid(t *testing.T, s *P2PSyncer) {
	t.Helper()
	s.recvMu.Lock()
	defer s.recvMu.Unlock()
	for endpointID, ep := range s.received[testPrefixStateKey] {
		for replica, rv := range ep.byReplica {
			if rv.value == nil {
				continue
			}
			var life uint64
			window := rv.value.(*attrprefix.PrefixHashSet)
			for i, prompt := range window.Prompts {
				if len(prompt) == 0 {
					continue
				}
				if life == 0 {
					life = prompt[0] >> 32
				}
				assert.Equal(t, life<<32|(window.Base+uint64(i)), prompt[0], "prompt %d of %s from %s is from another life or generation", i, endpointID, replica)
				assert.Equal(t, prompt[0], prompt[len(prompt)-1])
			}
			if life != 0 {
				assert.Equal(t, endpointID, faultEndpoint(int(life>>16&0xff)), "a window of another endpoint")
			}
		}
	}
}

func samePrompts(a, b [][]uint64) bool { return slices.EqualFunc(a, b, slices.Equal[[]uint64]) }

// peersWith returns the replicas other than r that have the endpoint.
func (r *faultReplica) peersWith(replicas []*faultReplica, id string) []*faultReplica {
	return slices.DeleteFunc(slices.Clone(replicas), func(p *faultReplica) bool { return p == r || p.window(id) == nil })
}

// assertCurrent checks that every replica holds the current state of every other
// one, and that no link has work left.
func assertCurrent(t *testing.T, replicas []*faultReplica) {
	t.Helper()
	for _, r := range replicas {
		s := r.syncer
		assertSequencedBytes(t, s)
		assertWindowsValid(t, s)
		for i := range faultEndpoints {
			id := faultEndpoint(i)
			if r.window(id) == nil {
				continue
			}
			for _, p := range r.peersWith(replicas, id) {
				s.recvMu.Lock()
				window, load := s.received[testPrefixStateKey][id].byReplica[p.syncer.replicaID], s.received[testStateKey][id].byReplica[p.syncer.replicaID]
				if assert.NotNil(t, window) && assert.NotNil(t, window.value) {
					want, got := p.window(id), window.value.(*attrprefix.PrefixHashSet)
					assert.Equal(t, want.Base, got.Base)
					assert.True(t, samePrompts(want.Prompts, got.Prompts), "window of %s from %s on %s", id, p.name, r.name)
				}
				if assert.NotNil(t, load) {
					assert.Equal(t, p.loads.spec().Read(id), load.value.(fwkdl.Cloneable), "load of %s from %s on %s", id, p.name, r.name)
				}
				s.recvMu.Unlock()
			}
		}
		for _, link := range *s.linkList.Load() {
			if !slices.ContainsFunc(replicas, func(p *faultReplica) bool { return p.name == link.address }) {
				continue
			}
			assert.Zero(t, link.downSince.Load(), "%s is connected to %s", r.name, link.address)
			q := link.queue.Load()
			s.outbound.mu.Lock()
			assert.Empty(t, q.index, "%s has nothing queued for %s", r.name, link.address)
			s.outbound.mu.Unlock()
			assert.Zero(t, q.bytes.Load())
			assert.Equal(t, v2CapSequenced, link.v2Cap.Load(), "%s to %s", r.name, link.address)
			if tracker := link.repairs.Load(); assert.NotNil(t, tracker) {
				assert.False(t, tracker.pending.Load(), "%s has no repair left for %s", r.name, link.address)
			}
		}
	}
}

// assertNothingElse checks that every replica holds only the state of the
// others, and that its aggregates count each of them once.
func assertNothingElse(t *testing.T, replicas []*faultReplica) {
	t.Helper()
	for _, r := range replicas {
		s := r.syncer
		for i := range faultEndpoints {
			id := faultEndpoint(i)
			var peers []*faultReplica
			if r.window(id) != nil {
				peers = r.peersWith(replicas, id)
			}
			s.recvMu.Lock()
			for _, key := range []fwkdl.StateKey{testPrefixStateKey, testStateKey} {
				held := 0
				for _, rv := range s.received[key][id].byReplica {
					if rv.value != nil {
						held++
					}
				}
				assert.Equal(t, len(peers), held, "peers with %s for %s on %s", key, id, r.name)
			}
			s.recvMu.Unlock()
			if r.window(id) == nil {
				continue
			}

			slices.SortFunc(peers, func(a, b *faultReplica) int { return strings.Compare(a.syncer.replicaID, b.syncer.replicaID) })
			load := r.loads.spec().Read(id).(*attrconcurrency.InFlightLoad)
			var prompts [][]uint64
			for _, p := range peers {
				load.Requests += p.loads.spec().Read(id).(*attrconcurrency.InFlightLoad).Requests
				prompts = append(prompts, p.window(id).Prompts...)
			}
			total, _, err := s.Get(t.Context(), r.loads.spec(), id)
			assert.NoError(t, err)
			assert.Equal(t, load, total, "load of %s on %s", id, r.name)
			snapshot, _, ok := s.PeerSnapshot(r.prefixSpec(), id)
			assert.True(t, ok)
			assert.True(t, samePrompts(prompts, snapshot.(*attrprefix.PrefixHashSet).Prompts), "prompts of %s on %s", id, r.name)
		}
	}
}

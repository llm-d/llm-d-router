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
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"net"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/google/uuid"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	ctrl "sigs.k8s.io/controller-runtime"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
)

const (
	soakEndpoints = 8
	soakStateTTL  = 4 * time.Second
	soakWait      = 10 * time.Second
)

// TestV2SoakOverFaultyNetwork runs replicas with real producers under constant
// traffic, connected through TCP proxies. Some connections stall or slow down
// while their peers stay listed. The other pairs keep up, and every replica
// holds the exact state of the others once the network heals.
func TestV2SoakOverFaultyNetwork(t *testing.T) {
	if testing.Short() {
		t.Skip("runs traffic for several seconds")
	}
	_, goroutines := goroutineStacks()
	n := &soakNet{proxies: map[[2]string]*soakProxy{}}
	for _, name := range []string{"a", "b", "c", "d", "e"} {
		n.join(t, name, defaultMaxEntriesPerKey)
	}
	n.join(t, "f", soakEndpoints-3)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		for _, r := range n.nodes {
			for id, window := range r.published() {
				assert.NotZero(c, window.Base, "%s trims its window for %s", r.name, id)
			}
		}
	}, soakWait, tick)
	n.keepUp(t)
	heap := liveHeap() // with every window full

	// b hears nothing from a, but a hears from b. c and d do not hear each other.
	partition := [][2]string{{"a", "b"}, {"c", "d"}, {"d", "c"}}
	for _, pair := range partition {
		n.proxies[pair].hold()
	}
	n.proxies[[2]string{"b", "c"}].slow.Store(true)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		for _, pair := range partition {
			assert.GreaterOrEqual(c, n.queued(pair), soakEndpoints, "%s has unsent updates for %s", pair[0], pair[1])
		}
	}, soakWait, tick, "the senders block on the stalled connections")
	n.keepUp(t, partition...)

	t.Log("a replica leaves, and one peer does not hear it")
	n.proxies[[2]string{"e", "a"}].hold()
	e := n.leave(t, "e")
	a := n.node("a")
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		assert.True(c, a.link("e") == nil, "a removes e after discovery drops it")
		for _, r := range n.nodes {
			assert.False(c, r != a && r.holds(e), "%s holds state of e", r.name)
		}
	}, soakStateTTL/2, tick, "only a has to wait for the TTL")
	require.True(t, a.holds(e), "a keeps state of e after discovery removal until TTL")
	n.join(t, "g", defaultMaxEntriesPerKey)
	n.keepUp(t, partition...)

	t.Log("the state of silent peers expires")
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		assert.False(c, n.node("a").holds(e))
		for _, pair := range partition {
			assert.False(c, n.node(pair[1]).holds(n.node(pair[0])), "%s drops the state of %s", pair[1], pair[0])
		}
	}, soakStateTTL+soakWait, tick)
	n.keepUp(t, partition...)
	for _, pair := range partition {
		assert.LessOrEqual(t, n.queued(pair), 2*soakEndpoints, "%s queues one update for each endpoint and state", pair[0])
	}

	t.Log("the network heals")
	for _, p := range n.proxies {
		p.release()
	}
	n.keepUp(t)
	for _, r := range n.nodes {
		r.stopTraffic()
		<-r.idle
	}
	n.converge(t)
	after := liveHeap()
	t.Logf("live heap: %d KiB before the faults, %d KiB after", heap>>10, after>>10)
	assert.Less(t, after, heap*3/2)

	for _, r := range n.nodes {
		r.cancel()
	}
	for _, p := range n.proxies {
		p.close()
	}
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		_, total := goroutineStacks()
		assert.LessOrEqual(c, total, goroutines+2)
	}, 10*time.Second, 50*time.Millisecond, "every goroutine ends")
}

func liveHeap() uint64 {
	runtime.GC()
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	return m.HeapAlloc
}

// soakNet connects each replica to each other one through a proxy.
type soakNet struct {
	nodes   []*soakNode
	proxies map[[2]string]*soakProxy
}

func (n *soakNet) node(name string) *soakNode {
	for _, r := range n.nodes {
		if r.name == name {
			return r
		}
	}
	return nil
}

// queued returns the number of updates that wait for the link of a pair.
func (n *soakNet) queued(pair [2]string) int {
	from := n.node(pair[0])
	q := from.link(pair[1]).queue.Load()
	from.syncer.outbound.mu.Lock()
	defer from.syncer.outbound.mu.Unlock()
	return len(q.index)
}

func (n *soakNet) join(t *testing.T, name string, maxEntries int) {
	t.Helper()
	r := newSoakNode(t, name, maxEntries)
	for _, peer := range n.nodes {
		n.proxies[[2]string{name, peer.name}] = newSoakProxy(t, peer.syncer.listener.Addr().String())
		n.proxies[[2]string{peer.name, name}] = newSoakProxy(t, r.syncer.listener.Addr().String())
	}
	n.nodes = append(n.nodes, r)
	n.listPeers()
}

func (n *soakNet) leave(t *testing.T, name string) *soakNode {
	t.Helper()
	left := n.node(name)
	left.stopTraffic()
	<-left.idle
	ctx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	start := time.Now()
	left.syncer.Close(ctx)
	assert.Less(t, time.Since(start), 5*time.Second, "a stalled peer does not hold up the shutdown of %s", name)
	left.cancel()
	n.nodes = slices.DeleteFunc(n.nodes, func(r *soakNode) bool { return r == left })
	n.listPeers()
	return left
}

func (n *soakNet) listPeers() {
	for _, r := range n.nodes {
		var peers []fwkdl.PeerMetadata
		for _, peer := range n.nodes {
			if peer != r {
				peers = append(peers, peerOf(peer.name, n.proxies[[2]string{r.name, peer.name}].listener.Addr().String()))
			}
		}
		r.peers.set(peers...)
	}
}

// keepUp waits until every replica receives prompts published after the call
// and nonzero in-flight load from the others. The pairs in except must not
// deliver any prompts.
func (n *soakNet) keepUp(t *testing.T, except ...[2]string) {
	t.Helper()
	before, after := map[*soakNode]map[string]*attrprefix.PrefixHashSet{}, map[*soakNode]map[string]*attrprefix.PrefixHashSet{}
	for _, r := range n.nodes {
		before[r] = r.published()
	}
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		for _, r := range n.nodes {
			after[r] = r.published()
			for id, window := range before[r] {
				assert.Greater(c, after[r][id].SequenceTip(), window.SequenceTip(), "%s has a new prompt for %s", r.name, id)
			}
		}
	}, soakWait, tick)
	since := time.Now()
	seenLoad := map[[2]string]bool{}
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		for _, from := range n.nodes {
			for _, to := range n.nodes {
				pair := [2]string{from.name, to.name}
				if from == to || slices.Contains(except, pair) {
					continue
				}
				got := to.received(from)
				assert.Len(c, got, min(soakEndpoints, to.syncer.maxEntriesPerKey), "endpoints of %s on %s", from.name, to.name)
				for id, window := range got {
					assert.GreaterOrEqual(c, window.SequenceTip(), after[from][id].SequenceTip(), "window of %s from %s on %s", id, from.name, to.name)
				}
				if to.syncer.maxEntriesPerKey < soakEndpoints {
					// At the limit, one sender's update can evict another's last positive load.
					seenLoad[pair] = seenLoad[pair] || to.receivedLoad(from, since) > 0
					assert.True(c, seenLoad[pair], "no in-flight load from %s on %s during this phase", from.name, to.name)
				} else {
					assert.Positive(c, to.receivedLoad(from, time.Time{}), "in-flight load from %s on %s", from.name, to.name)
				}
			}
		}
	}, soakWait, tick)
	for _, pair := range except {
		from, to := n.node(pair[0]), n.node(pair[1])
		for id, window := range to.received(from) {
			assert.Less(t, window.SequenceTip(), after[from][id].SequenceTip(), "%s must not hear from %s", to.name, from.name)
		}
	}
}

// converge checks that every replica holds the exact state of the others.
func (n *soakNet) converge(t *testing.T) {
	t.Helper()
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		for _, r := range n.nodes {
			for _, peer := range n.nodes {
				if peer == r {
					continue
				}
				got := r.received(peer)
				assert.Len(c, got, min(soakEndpoints, r.syncer.maxEntriesPerKey), "endpoints of %s on %s", peer.name, r.name)
				published := peer.published()
				for id, window := range got {
					want := published[id]
					assert.Equal(c, want.Base, window.Base, "window of %s from %s on %s", id, peer.name, r.name)
					assert.Equal(c, normalizePrompts(want.Prompts), normalizePrompts(window.Prompts), "window of %s from %s on %s", id, peer.name, r.name)
				}
				q := r.link(peer.name).queue.Load()
				assert.Zero(c, q.bytes.Load(), "bytes in flight from %s to %s", r.name, peer.name)
			}
			for i := range soakEndpoints {
				total, _, err := r.syncer.Get(t.Context(), r.loadSpec(), soakEndpoint(i).String())
				assert.NoError(c, err)
				assert.Zero(c, total.(*attrconcurrency.InFlightLoad).Requests, "requests in flight on %s", r.name)
			}
		}
	}, soakWait, tick)
}

// soakProxy forwards the connections from one replica to another. While it is
// held it moves no data, but keeps connections open and accepts new ones.
type soakProxy struct {
	listener net.Listener
	target   string
	slow     atomic.Bool
	mu       sync.Mutex
	open     chan struct{} // closed while data moves
	conns    map[net.Conn]struct{}
}

func newSoakProxy(t *testing.T, target string) *soakProxy {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	p := &soakProxy{listener: listener, target: target, open: make(chan struct{}), conns: map[net.Conn]struct{}{}}
	close(p.open)
	go p.accept()
	t.Cleanup(p.close)
	return p
}

func (p *soakProxy) accept() {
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
		p.mu.Lock()
		p.conns[in], p.conns[out] = struct{}{}, struct{}{}
		p.mu.Unlock()
		go p.forward(out, in)
		go p.forward(in, out)
	}
}

func (p *soakProxy) forward(dst, src net.Conn) {
	defer func() {
		_, _ = dst.Close(), src.Close()
		p.mu.Lock()
		delete(p.conns, src)
		p.mu.Unlock()
	}()
	buf := make([]byte, 4<<10)
	for {
		read, err := src.Read(buf)
		p.mu.Lock()
		open := p.open
		p.mu.Unlock()
		<-open
		if p.slow.Load() {
			time.Sleep(5 * time.Millisecond)
		}
		if _, werr := dst.Write(buf[:read]); err != nil || werr != nil {
			return
		}
	}
}

func (p *soakProxy) hold() {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.open = make(chan struct{})
}

func (p *soakProxy) release() {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.slow.Store(false)
	select {
	case <-p.open:
	default:
		close(p.open)
	}
}

func (p *soakProxy) close() {
	_ = p.listener.Close()
	p.release()
	p.mu.Lock()
	defer p.mu.Unlock()
	for conn := range p.conns {
		_ = conn.Close()
	}
}

// soakNode is one replica with the producers that publish prefix windows and
// in-flight requests, and a client that sends it requests.
type soakNode struct {
	name        string
	syncer      *P2PSyncer
	peers       *staticPeers
	producers   []fwkplugin.Plugin
	endpoints   []fwkdl.Endpoint
	cancel      context.CancelFunc
	stopTraffic context.CancelFunc
	idle        chan struct{} // closed once every request finished
}

func soakEndpoint(i int) types.NamespacedName {
	return types.NamespacedName{Namespace: "ns", Name: fmt.Sprintf("backend-%d", i)}
}

func newSoakNode(t *testing.T, name string, maxEntries int) *soakNode {
	t.Helper()
	// The default logger of controller-runtime keeps every derived logger in
	// memory until the process sets one.
	ctx, cancel := context.WithCancel(ctrl.LoggerInto(t.Context(), logr.Discard()))
	t.Cleanup(cancel)
	syncer := newP2PSyncer(ctx, "p2p", name, "127.0.0.1:0", "", soakStateTTL, 100*time.Millisecond)
	syncer.protocolVersion = protocolVersionV2
	syncer.maxEntriesPerKey = maxEntries
	r := &soakNode{name: name, syncer: syncer, peers: &staticPeers{}, cancel: cancel, idle: make(chan struct{})}
	syncer.SetPeerSource(r.peers)

	handle := fwkplugin.NewEppHandle(ctx, func() (ids []types.NamespacedName) {
		for i := range soakEndpoints {
			ids = append(ids, soakEndpoint(i))
		}
		return ids
	}, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
	handle.SetCrossReplicaSyncer(syncer)
	rt := datalayer.NewRuntime(time.Second)
	for _, producer := range []struct {
		factory      fwkplugin.FactoryFunc
		name, params string
	}{
		{approximateprefix.ApproxPrefixCacheFactory, approximateprefix.ApproxPrefixCachePluginType, `{"autoTune":false,"blockSizeTokens":4,"lruCapacityPerServer":1024,"maxSyncedTokens":32768}`},
		{inflightload.InFlightLoadProducerFactory, "inflight-load-producer", `{}`},
	} {
		plugin, err := producer.factory(producer.name, fwkplugin.StrictDecoder(json.RawMessage(producer.params)), handle)
		require.NoError(t, err)
		require.NoError(t, plugin.(fwkdl.Registrant).RegisterDependencies(rt))
		r.producers = append(r.producers, plugin)
	}
	require.NoError(t, rt.Configure(&datalayer.Config{Syncer: syncer, SyncInterval: 20 * time.Millisecond, PublishTimeout: time.Second}, logr.Discard()))
	require.NoError(t, rt.Start(ctx, nil))
	for i := range soakEndpoints {
		r.endpoints = append(r.endpoints, rt.NewEndpoint(ctx, &fwkdl.EndpointMetadata{ID: soakEndpoint(i)}))
	}

	trafficCtx, stopTraffic := context.WithCancel(ctx)
	r.stopTraffic = stopTraffic
	go r.serve(trafficCtx, t)
	return r
}

// serve runs requests until ctx ends, then finishes the ones in flight. One in
// ten fails, which withdraws its prompt.
func (r *soakNode) serve(ctx context.Context, t *testing.T) {
	defer close(r.idle)
	rng := rand.New(rand.NewPCG(1, uint64(r.name[0])))
	ticker := time.NewTicker(10 * time.Millisecond)
	defer ticker.Stop()
	var running []func()
	for i := 0; ctx.Err() == nil; i++ {
		status := "200"
		if rng.IntN(10) == 0 {
			status = "500"
		}
		running = append(running, r.start(t, r.endpoints[i%soakEndpoints], rng.Uint32(), status))
		if len(running) > 4 {
			running[0]()
			running = running[1:]
		}
		select {
		case <-ctx.Done():
		case <-ticker.C:
		}
	}
	for _, finish := range running {
		finish()
	}
}

func (r *soakNode) start(t *testing.T, endpoint fwkdl.Endpoint, firstToken uint32, status string) (finish func()) {
	tokens := make([]uint32, 2048) // 512 blocks, 4 KiB of hashes
	for i := range tokens {
		tokens[i] = firstToken + uint32(i)
	}
	req := &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: tokens}}},
		},
	}
	ctx := ctrl.LoggerInto(context.Background(), logr.Discard())
	target := []fwksched.Endpoint{fwksched.NewEndpoint(endpoint.GetMetadata(), endpoint.GetMetrics(), endpoint.GetAttributes())}
	result := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: target}},
	}
	for _, producer := range r.producers {
		assert.NoError(t, producer.(fwkrh.DataProducer).Produce(ctx, req, target))
	}
	for _, producer := range r.producers {
		assert.NoError(t, producer.(fwkrh.PreRequest).PreRequest(ctx, req, result))
	}
	req.SchedulingResult = result
	return func() {
		resp := &fwkrh.Response{RequestID: req.RequestID, EndOfStream: true, Headers: map[string]string{":status": status}}
		for _, producer := range r.producers {
			producer.(fwkrh.ResponseBodyProcessor).ResponseBody(ctx, req, resp, endpoint.GetMetadata())
		}
	}
}

func (r *soakNode) prefixSpec() fwkdl.CrossReplicaSpec {
	return r.producers[0].(fwkdl.CrossReplicaContributor).CrossReplicaState()
}

func (r *soakNode) loadSpec() fwkdl.CrossReplicaSpec {
	return r.producers[1].(fwkdl.CrossReplicaContributor).CrossReplicaState()
}

func (r *soakNode) link(peer string) *peerLink {
	return (&replica{syncer: r.syncer}).link(peer)
}

// published returns the prefix windows that r publishes.
func (r *soakNode) published() map[string]*attrprefix.PrefixHashSet {
	windows := map[string]*attrprefix.PrefixHashSet{}
	for i := range soakEndpoints {
		id := soakEndpoint(i).String()
		windows[id] = r.prefixSpec().Read(id).(*attrprefix.PrefixHashSet)
	}
	return windows
}

// received returns the prefix windows that r holds from peer.
func (r *soakNode) received(peer *soakNode) map[string]*attrprefix.PrefixHashSet {
	r.syncer.recvMu.Lock()
	defer r.syncer.recvMu.Unlock()
	windows := map[string]*attrprefix.PrefixHashSet{}
	for id, ep := range r.syncer.received[r.prefixSpec().StateKey] {
		if rv := ep.byReplica[peer.syncer.replicaID]; rv != nil && rv.value != nil {
			windows[id] = rv.value.(*attrprefix.PrefixHashSet)
		}
	}
	return windows
}

// receivedLoad sums in-flight requests from peer across snapshots received after the cutoff.
func (r *soakNode) receivedLoad(peer *soakNode, since time.Time) int64 {
	r.syncer.recvMu.Lock()
	defer r.syncer.recvMu.Unlock()
	var total int64
	for _, ep := range r.syncer.received[r.loadSpec().StateKey] {
		if rv := ep.byReplica[peer.syncer.replicaID]; rv != nil && rv.value != nil && rv.receivedAt.After(since) {
			total += rv.value.(*attrconcurrency.InFlightLoad).Requests
		}
	}
	return total
}

// holds reports whether r holds any state from peer.
func (r *soakNode) holds(peer *soakNode) bool {
	r.syncer.recvMu.Lock()
	defer r.syncer.recvMu.Unlock()
	for _, byEndpoint := range r.syncer.received {
		for _, ep := range byEndpoint {
			if rv := ep.byReplica[peer.syncer.replicaID]; rv != nil && rv.value != nil {
				return true
			}
		}
	}
	return false
}

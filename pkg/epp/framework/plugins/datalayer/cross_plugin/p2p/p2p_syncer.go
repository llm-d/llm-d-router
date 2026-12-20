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
	"iter"
	"maps"
	"net"
	"net/netip"
	"os"
	"slices"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/cespare/xxhash/v2"
	"github.com/google/uuid"
	"golang.org/x/net/netutil"
	"golang.org/x/time/rate"
	"google.golang.org/grpc"
	"google.golang.org/grpc/backoff"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/keepalive"
	"google.golang.org/grpc/status"
	"k8s.io/apimachinery/pkg/types"
	ctrl "sigs.k8s.io/controller-runtime"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/internal/crossreplica"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/internal/v2pb"
)

const (
	P2PSyncerType          = "p2p-syncer"
	defaultRefreshInterval = 100 * time.Millisecond
	// maxPeers bounds the peer replicas whose values one replica holds at once
	// and the connections it accepts.
	maxPeers = 64
	// maxStreamsPerConnection bounds the streams open on one connection. A peer
	// keeps one stream open and opens the next when it ends. With maxPeers and
	// maxMessageBytes it bounds the messages a replica receives at once.
	maxStreamsPerConnection = 1
	// maintenanceInterval paces peer link reconciliation, heartbeats and
	// expiry of peer values.
	maintenanceInterval = 50 * time.Millisecond
	// heartbeatKey is the state key of the empty message a replica sends when
	// it has sent nothing for refreshInterval, so peers can tell it is
	// reachable.
	heartbeatKey = ""
	// sendQueueLimit and maxQueuedBytes bound the messages queued for one
	// peer. Messages beyond either are dropped; each value is resent within
	// refreshInterval.
	sendQueueLimit = 256
	maxQueuedBytes = 8 * maxMessageBytes
	// maxMessageBytes bounds one message in both directions. Values that do
	// not fit in one message are split across several.
	maxMessageBytes = 1 << 20
	// A connection whose peer acknowledges nothing for keepaliveTime plus
	// keepaliveTimeout is closed and redialed. 10s is the shortest client
	// keepalive time gRPC allows.
	keepaliveTime    = 10 * time.Second
	keepaliveTimeout = 5 * time.Second
	// handshakeTimeout bounds the setup of one incoming connection.
	handshakeTimeout = 5 * time.Second
	dialTimeout      = time.Second
	redialMaxDelay   = time.Second
	errorLogPeriod   = 30 * time.Second
	serviceName      = "llmd.epp.p2psyncer.v1.PeerSync"
	publishName      = "Publish"
	publishMethod    = "/" + serviceName + "/" + publishName
)

// errMessageTooLarge reports a message over maxMessageBytes.
var errMessageTooLarge = errors.New("message exceeds the size limit")

// publishStream is the one RPC between replicas: a stream of messages from
// the replica that dials to the replica that listens.
var publishStream = grpc.StreamDesc{StreamName: publishName, ClientStreams: true}

var _ fwkdl.CrossReplicaSyncer = (*P2PSyncer)(nil)
var _ fwkdl.CoordinationChecker = (*P2PSyncer)(nil)
var _ fwkdl.CrossReplicaBatchSyncer = (*P2PSyncer)(nil)
var _ fwkdl.CrossReplicaPeerReader = (*P2PSyncer)(nil)
var _ fwkdl.PeerConsumer = (*P2PSyncer)(nil)

type p2pConfig struct {
	Port            string `json:"port"`
	StateTTL        string `json:"stateTTL"`
	RefreshInterval string `json:"refreshInterval"`
	// AcceptAnyAddress accepts connections from addresses outside the
	// discovered peer set, for networks where the listener sees a proxy's
	// address instead of the peer's.
	AcceptAnyAddress bool   `json:"acceptAnyAddress"`
	ProtocolVersion  string `json:"protocolVersion"`
}

// P2PSyncer is a CrossReplicaSyncer that exchanges endpoint state directly
// between EPP replicas over gRPC. Each replica serves one listener and sends
// to every discovered peer on a stream of its own per peer. Received peer
// values update the peer aggregate used by Get on arrival.
type P2PSyncer struct {
	typedName       fwkplugin.TypedName
	replicaID       string
	podName         string
	listenAddress   string
	port            string
	stateTTL        time.Duration
	refreshInterval time.Duration
	// acceptAnyAddress turns off the peer address check on the listener.
	acceptAnyAddress bool
	protocolVersion  string

	ctx       context.Context
	stop      context.CancelFunc
	closeOnce sync.Once
	startMu   sync.Mutex
	listener  net.Listener
	server    *grpc.Server
	source    atomic.Pointer[fwkdl.PeerSource]
	// peerAddrs is the set of peer IPs from the last reconcileLinks, nil
	// before the first. The listener accepts only connections from these.
	peerAddrs atomic.Pointer[map[netip.Addr]struct{}]

	linksMu sync.Mutex
	links   map[types.NamespacedName]*peerLink
	// linkList is the current set of links, read without linksMu on publish.
	linkList atomic.Pointer[[]*peerLink]

	// sendMu guards sent and resends. recvMu is taken before sendMu when both
	// are held.
	sendMu sync.Mutex
	sent   map[fwkdl.StateKey]map[string]*sentValue
	// resends counts resendAll calls.
	resends uint64

	recvMu   sync.Mutex
	specs    map[fwkdl.StateKey]*keySpec
	received map[fwkdl.StateKey]map[string]map[string]*receivedValue
	// peers includes silent replicas with retained values, up to maxPeers.
	peers map[string]*peerState
	// version increments on every peer aggregate transition for CrossReplicaPeerReader.
	version uint64

	cache sync.Map

	// lastSend is the UnixNano time of the last message sent to peers.
	lastSend atomic.Int64
	// nextStreamSeq orders inbound peer streams so superseded streams are discarded.
	nextStreamSeq atomic.Uint64

	queueFullLog  rate.Sometimes
	decodeLog     rate.Sometimes
	dialLog       rate.Sometimes
	newPeerLog    rate.Sometimes
	lostPeerLog   rate.Sometimes
	peerLimitLog  rate.Sometimes
	refusedLog    rate.Sometimes
	addressLog    rate.Sometimes
	v1OversizeLog rate.Sometimes
}

type keySpec struct {
	prototype any
	aggregate func([]any) any
	ttl       time.Duration
}

type sentValue struct {
	data   []byte
	sentAt time.Time
}

type receivedValue struct {
	value      any
	rawHash    uint64
	rawLen     int
	receivedAt time.Time
}

type peerState struct {
	pod          string
	heardAt      time.Time
	activeStream uint64
}

type aggregateCacheEntry struct {
	value   any // nil when peers == 0
	peers   int
	version uint64
}

// envelope is one message from a replica: values it publishes for one state
// key, and endpoints it no longer publishes.
type envelope struct {
	Key     string
	Replica string
	Pod     string
	Values  map[string][]byte
	Deleted []string
}

type peerLink struct {
	id      types.NamespacedName
	address string
	conn    *grpc.ClientConn
	queue   chan []byte
	// queuedBytes is the size of the messages in queue.
	queuedBytes   atomic.Int64
	v2Queue       chan []byte
	v2QueuedBytes atomic.Int64
	protocol      atomic.Int32
	v2MaxFrame    atomic.Int64
	v2FallbackLog rate.Sometimes
	cancel        context.CancelFunc
	// downSince is when the link last lost its stream, in Unix nanoseconds,
	// or 0 while the stream is open.
	downSince atomic.Int64
	// reported is set once a link down for stateTTL has been logged.
	reported bool
}

// frameCodec carries messages that are already encoded.
type frameCodec struct{}

func (frameCodec) Marshal(v any) ([]byte, error) {
	data, ok := v.([]byte)
	if !ok {
		return nil, fmt.Errorf("p2p-syncer: cannot marshal %T", v)
	}
	return data, nil
}

func (frameCodec) Unmarshal(data []byte, v any) error {
	target, ok := v.(*[]byte)
	if !ok {
		return fmt.Errorf("p2p-syncer: cannot unmarshal into %T", v)
	}
	*target = append([]byte(nil), data...)
	return nil
}

func (frameCodec) Name() string { return P2PSyncerType }

func parseDuration(name, raw string, defaultValue time.Duration) (time.Duration, error) {
	if raw == "" {
		return defaultValue, nil
	}
	d, err := time.ParseDuration(raw)
	if err != nil {
		return 0, fmt.Errorf("p2p-syncer: invalid %s %q: %w", name, raw, err)
	}
	if d < crossreplica.MinimumDuration {
		return 0, fmt.Errorf("p2p-syncer: %s must be at least %s, got %s", name, crossreplica.MinimumDuration, d)
	}
	return d, nil
}

func P2PSyncerFactory(name string, params *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
	var cfg p2pConfig
	if params != nil {
		params.DisallowUnknownFields()
		if err := params.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("p2p-syncer: invalid parameters: %w", err)
		}
	}
	if cfg.Port == "" {
		return nil, errors.New("p2p-syncer: 'port' parameter is required")
	}
	if port, err := strconv.Atoi(cfg.Port); err != nil || port < 1 || port > 65535 {
		return nil, fmt.Errorf("p2p-syncer: port must be in the range 1 through 65535, got %q", cfg.Port)
	}
	stateTTL, err := parseDuration("stateTTL", cfg.StateTTL, crossreplica.DefaultStateTTL)
	if err != nil {
		return nil, err
	}
	refreshInterval, err := parseDuration("refreshInterval", cfg.RefreshInterval, defaultRefreshInterval)
	if err != nil {
		return nil, err
	}
	if refreshInterval >= stateTTL {
		return nil, fmt.Errorf("p2p-syncer: refreshInterval %s must be shorter than stateTTL %s", refreshInterval, stateTTL)
	}
	protocolVersion, err := parseProtocolVersion(cfg.ProtocolVersion)
	if err != nil {
		return nil, err
	}
	ctx := context.Background()
	if handle != nil && handle.Context() != nil {
		ctx = handle.Context()
	}
	podName, _ := os.Hostname()
	if podName == "" {
		podName = "unknown"
	}
	s := newP2PSyncer(ctx, name, podName, ":"+cfg.Port, cfg.Port, stateTTL, refreshInterval)
	s.acceptAnyAddress = cfg.AcceptAnyAddress
	s.protocolVersion = protocolVersion
	return s, nil
}

// newP2PSyncer returns a syncer that listens on listenAddress once Start is
// called. The server and the maintenance loop stop when ctx ends. podName must
// match the name peers discover this replica under. port is the default for
// peers whose metadata carries none.
func newP2PSyncer(ctx context.Context, name, podName, listenAddress, port string, stateTTL, refreshInterval time.Duration) *P2PSyncer {
	ctx, stop := context.WithCancel(ctx)
	s := &P2PSyncer{
		typedName:       fwkplugin.TypedName{Type: P2PSyncerType, Name: name},
		replicaID:       podName + "-" + uuid.NewString(),
		podName:         podName,
		listenAddress:   listenAddress,
		port:            port,
		stateTTL:        stateTTL,
		refreshInterval: refreshInterval,
		protocolVersion: protocolVersionV1,
		ctx:             ctx,
		stop:            stop,
		links:           map[types.NamespacedName]*peerLink{},
		sent:            map[fwkdl.StateKey]map[string]*sentValue{},
		specs:           map[fwkdl.StateKey]*keySpec{},
		received:        map[fwkdl.StateKey]map[string]map[string]*receivedValue{},
		peers:           map[string]*peerState{},
		queueFullLog:    rate.Sometimes{Interval: errorLogPeriod},
		decodeLog:       rate.Sometimes{Interval: errorLogPeriod},
		dialLog:         rate.Sometimes{Interval: errorLogPeriod},
		newPeerLog:      rate.Sometimes{First: maxPeers, Interval: errorLogPeriod},
		lostPeerLog:     rate.Sometimes{First: maxPeers, Interval: errorLogPeriod},
		peerLimitLog:    rate.Sometimes{Interval: errorLogPeriod},
		refusedLog:      rate.Sometimes{Interval: errorLogPeriod},
		addressLog:      rate.Sometimes{Interval: errorLogPeriod},
		v1OversizeLog:   rate.Sometimes{Interval: errorLogPeriod},
	}
	s.linkList.Store(&[]*peerLink{})
	s.server = grpc.NewServer(
		grpc.MaxRecvMsgSize(maxV2MessageBytes),
		grpc.MaxConcurrentStreams(maxStreamsPerConnection),
		grpc.ConnectionTimeout(handshakeTimeout),
		grpc.KeepaliveParams(keepalive.ServerParameters{Time: keepaliveTime, Timeout: keepaliveTimeout}),
		grpc.KeepaliveEnforcementPolicy(keepalive.EnforcementPolicy{MinTime: keepaliveTime / 2, PermitWithoutStream: true}),
	)
	s.server.RegisterService(&grpc.ServiceDesc{
		ServiceName: serviceName,
		HandlerType: (*any)(nil),
		Streams: []grpc.StreamDesc{{
			StreamName:    publishStream.StreamName,
			Handler:       func(_ any, stream grpc.ServerStream) error { return s.receive(stream) },
			ClientStreams: true,
		}},
	}, s)
	v2pb.RegisterPeerSyncServer(s.server, &v2Server{syncer: s})
	context.AfterFunc(ctx, s.close)
	return s
}

// Start listens on the configured port and starts the server and the
// maintenance loop. The data layer calls it when cross-replica sync starts, so
// validating a configuration opens no port.
func (s *P2PSyncer) Start(ctx context.Context) error {
	s.startMu.Lock()
	defer s.startMu.Unlock()
	if s.listener != nil {
		return errors.New("p2p-syncer: already started")
	}
	if err := s.ctx.Err(); err != nil {
		return fmt.Errorf("p2p-syncer: closed before start: %w", err)
	}
	listener, err := (&net.ListenConfig{}).Listen(ctx, "tcp", s.listenAddress)
	if err != nil {
		return fmt.Errorf("p2p-syncer: listen on %s: %w", s.listenAddress, err)
	}
	if !s.acceptAnyAddress {
		listener = peerListener{Listener: listener, syncer: s}
	}
	s.listener = netutil.LimitListener(listener, maxPeers)
	go func() { _ = s.server.Serve(s.listener) }()
	go s.maintain()
	return nil
}

// peerListener closes each accepted connection whose remote IP is not a
// discovered peer's. It sits inside the LimitListener and returns only peer
// connections, so a refused connection never holds a slot of its own.
type peerListener struct {
	net.Listener
	syncer *P2PSyncer
}

func (l peerListener) Accept() (net.Conn, error) {
	for {
		conn, err := l.Listener.Accept()
		if err != nil {
			return nil, err
		}
		peers := l.syncer.peerAddrs.Load()
		addr, _ := conn.RemoteAddr().(*net.TCPAddr)
		if addr != nil && peers != nil {
			if _, ok := (*peers)[addr.AddrPort().Addr().Unmap()]; ok {
				return conn, nil
			}
		}
		// Refusals before the first reconcile are expected and not logged.
		if peers != nil {
			l.syncer.refusedLog.Do(func() {
				ctrl.LoggerFrom(l.syncer.ctx).Info("p2p-syncer: closed an incoming connection from an address outside the peer set; "+
					"expected while a replica starts or is not Ready; if it persists for Ready EPP replicas, see the acceptAnyAddress parameter", "remote", conn.RemoteAddr().String())
			})
		}
		_ = conn.Close()
	}
}

func (s *P2PSyncer) TypedName() fwkplugin.TypedName {
	return s.typedName
}

// SetPeerSource supplies the discovered peer set. Peers are read on every
// maintenance tick, so peers that join or leave later are picked up.
func (s *P2PSyncer) SetPeerSource(source fwkdl.PeerSource) {
	s.source.Store(&source)
}

// Either component can contain a colon. Keep them separate for membership checks.
func (s *P2PSyncer) cacheKey(key fwkdl.StateKey, endpointID string) [2]string {
	return [2]string{string(key), endpointID}
}

func (s *P2PSyncer) Set(ctx context.Context, spec fwkdl.CrossReplicaSpec, endpointID string) error {
	return s.SetBatch(ctx, spec, []string{endpointID}, 0)[endpointID]
}

// SetBatch sends each endpoint whose value changed since it was last sent, or
// that was last sent refreshInterval or longer ago, in as few messages as fit
// maxMessageBytes. It never waits on a peer, so timeout is unused.
func (s *P2PSyncer) SetBatch(ctx context.Context, spec fwkdl.CrossReplicaSpec, endpointIDs []string, _ time.Duration) map[string]error {
	failures := make(map[string]error)
	if len(endpointIDs) == 0 {
		return failures
	}

	// Published bytes are immutable. Capture only the slice headers so a slow
	// contributor or a large comparison cannot block other publishers.
	now := time.Now()
	recent := make([][]byte, len(endpointIDs))
	s.sendMu.Lock()
	resends := s.resends
	sent := s.sent[spec.StateKey]
	for i, endpointID := range endpointIDs {
		if prev := sent[endpointID]; prev != nil && now.Sub(prev.sentAt) < s.refreshInterval {
			recent[i] = prev.data
		}
	}
	s.sendMu.Unlock()

	values := make(map[string][]byte)
	var prototype fwkdl.Cloneable
	for i, endpointID := range endpointIDs {
		if err := ctx.Err(); err != nil {
			failures[endpointID] = err
			continue
		}
		value := spec.Read(endpointID)
		data, err := crossreplica.EncodeValue(value)
		if err != nil {
			failures[endpointID] = fmt.Errorf("p2p-syncer: encode: %w", err)
			continue
		}
		if bytes.Equal(recent[i], data) {
			continue
		}
		if prototype == nil {
			prototype = value
		}
		values[endpointID] = data
	}

	if len(values) == 0 {
		return failures
	}
	// recordSent creates the key's sent map only after registration.
	if sent == nil {
		s.registerSpec(spec, prototype)
	}
	var queued int
	if s.protocolVersion == protocolVersionV2 {
		recordFailures := s.sendValuesV2(spec.StateKey, values, failures)
		queued = s.recordSent(spec.StateKey, values, recordFailures, now, resends)
	} else {
		s.sendValues(spec.StateKey, values, failures)
		queued = s.recordSent(spec.StateKey, values, failures, now, resends)
	}
	if v := ctrl.LoggerFrom(ctx).V(logutil.TRACE); v.Enabled() {
		v.Info("p2p-syncer: SetBatch", "key", string(spec.StateKey), "sent", queued, "endpoints", len(endpointIDs))
	}
	return failures
}

// recordSent records the values that were queued, read at now when resendAll
// had run resends times, and returns how many there were. Values read before a
// resendAll that ran since are recorded as due, so the next SetBatch sends
// them on the stream that opened.
func (s *P2PSyncer) recordSent(key fwkdl.StateKey, values map[string][]byte, failures map[string]error, now time.Time, resends uint64) int {
	s.sendMu.Lock()
	defer s.sendMu.Unlock()
	if s.resends != resends {
		now = time.Time{}
	}
	if s.sent[key] == nil {
		s.sent[key] = make(map[string]*sentValue)
	}
	queued := 0
	for endpointID, data := range values {
		if _, failed := failures[endpointID]; failed {
			continue
		}
		s.sent[key][endpointID] = &sentValue{data: data, sentAt: now}
		s.cache.LoadOrStore(s.cacheKey(key, endpointID), &aggregateCacheEntry{})
		queued++
	}
	return queued
}

// sendValues queues values for every peer, split across messages that each
// fit in maxMessageBytes, and records an error for each endpoint whose value
// does not fit on its own.
func (s *P2PSyncer) sendValues(key fwkdl.StateKey, values map[string][]byte, failures map[string]error) {
	msg, err := s.encodeMessage(key, envelope{Values: values})
	if errors.Is(err, errMessageTooLarge) && len(values) > 1 {
		first, second := make(map[string][]byte), make(map[string][]byte)
		for endpointID, data := range values {
			if len(first) < len(values)/2 {
				first[endpointID] = data
			} else {
				second[endpointID] = data
			}
		}
		s.sendValues(key, first, failures)
		s.sendValues(key, second, failures)
		return
	}
	if err != nil {
		for endpointID := range values {
			failures[endpointID] = err
		}
		return
	}
	s.enqueue(msg)
}

// broadcast queues one message for every peer link.
func (s *P2PSyncer) broadcast(key fwkdl.StateKey, env envelope) error {
	msg, err := s.encodeMessage(key, env)
	if err != nil {
		return err
	}
	s.enqueue(msg)
	return nil
}

func (s *P2PSyncer) encodeMessage(key fwkdl.StateKey, env envelope) ([]byte, error) {
	env.Key = string(key)
	env.Replica = s.replicaID
	env.Pod = s.podName
	var buf bytes.Buffer
	if err := gob.NewEncoder(&buf).Encode(env); err != nil {
		return nil, fmt.Errorf("p2p-syncer: encode message: %w", err)
	}
	if buf.Len() > maxMessageBytes {
		return nil, fmt.Errorf("p2p-syncer: %w: %d bytes, limit %d", errMessageTooLarge, buf.Len(), maxMessageBytes)
	}
	return buf.Bytes(), nil
}

// enqueue queues msg for every peer link. A peer that does not read its
// stream fills only its own queue.
func (s *P2PSyncer) enqueue(msg []byte) {
	s.lastSend.Store(time.Now().UnixNano())
	size := int64(len(msg))
	for _, link := range *s.linkList.Load() {
		if link.protocol.Load() != linkProtocolV1 {
			continue
		}
		if link.queuedBytes.Add(size) > maxQueuedBytes {
			link.queuedBytes.Add(-size)
			s.logQueueFull(link)
			continue
		}
		select {
		case link.queue <- msg:
		default:
			link.queuedBytes.Add(-size)
			s.logQueueFull(link)
		}
	}
}

func (s *P2PSyncer) logQueueFull(link *peerLink) {
	s.queueFullLog.Do(func() {
		ctrl.LoggerFrom(s.ctx).Error(errors.New("send queue full"), "p2p-syncer: dropped a message", "peer", link.id.String())
	})
}

func (s *P2PSyncer) Get(_ context.Context, spec fwkdl.CrossReplicaSpec, endpointID string) (any, bool, error) {
	local := spec.Read(endpointID)
	cached, ok := s.cache.Load(s.cacheKey(spec.StateKey, endpointID))
	if !ok || cached.(*aggregateCacheEntry).peers == 0 {
		return local, true, nil
	}
	return spec.Aggregate([]any{local, cached.(*aggregateCacheEntry).value}), true, nil
}

// PeerSnapshot implements fwkdl.CrossReplicaPeerReader. Incoming peer messages
// and TTL expiry update the cached aggregate asynchronously. ok is false before
// the first successful Set or SetBatch for endpointID and after Delete.
func (s *P2PSyncer) PeerSnapshot(spec fwkdl.CrossReplicaSpec, endpointID string) (any, uint64, bool) {
	cached, ok := s.cache.Load(s.cacheKey(spec.StateKey, endpointID))
	if !ok {
		return nil, 0, false
	}
	entry := cached.(*aggregateCacheEntry)
	if entry.peers == 0 {
		return spec.Aggregate(nil), entry.version, true
	}
	return entry.value, entry.version, true
}

// Delete stops publishing endpointID and tells peers to drop this replica's
// value for it. A peer that misses the message drops the value at expiry.
func (s *P2PSyncer) Delete(_ context.Context, key fwkdl.StateKey, endpointID string) error {
	s.recvMu.Lock()
	s.sendMu.Lock()
	if byEndpoint := s.received[key]; byEndpoint != nil {
		delete(byEndpoint, endpointID)
		if len(byEndpoint) == 0 {
			delete(s.received, key)
		}
	}
	delete(s.sent[key], endpointID)
	s.cache.Delete(s.cacheKey(key, endpointID))
	s.sendMu.Unlock()
	s.recvMu.Unlock()
	return s.broadcastDelete(key, endpointID)
}

// GetOrSet returns fwkdl.ErrCoordinationUnsupported. Peer-to-peer sync has no
// store that every replica writes through, so it cannot provide linearizable
// request-level state.
func (s *P2PSyncer) GetOrSet(context.Context, fwkdl.StateKey, string, any) (any, bool, error) {
	return nil, false, fwkdl.ErrCoordinationUnsupported
}

func (s *P2PSyncer) CheckCoordination() error {
	return fwkdl.ErrCoordinationUnsupported
}

func (s *P2PSyncer) registerSpec(spec fwkdl.CrossReplicaSpec, prototype fwkdl.Cloneable) {
	s.recvMu.Lock()
	defer s.recvMu.Unlock()
	if s.specs[spec.StateKey] == nil {
		s.specs[spec.StateKey] = &keySpec{
			prototype: prototype,
			aggregate: spec.Aggregate,
			ttl:       max(s.stateTTL, spec.StateTTL),
		}
	}
}

// receive applies the messages of one peer's stream until the stream ends. A
// message that does not decode is skipped and the stream stays open.
func (s *P2PSyncer) receive(stream grpc.ServerStream) error {
	streamSeq := s.nextStreamSeq.Add(1)
	for {
		var msg []byte
		if err := stream.RecvMsg(&msg); err != nil {
			return nil
		}
		if len(msg) > maxMessageBytes {
			return status.Errorf(codes.ResourceExhausted, "p2p-syncer: message size %d exceeds v1 limit %d", len(msg), maxMessageBytes)
		}
		var env envelope
		if err := gob.NewDecoder(bytes.NewReader(msg)).Decode(&env); err != nil {
			s.decodeLog.Do(func() { ctrl.LoggerFrom(s.ctx).Error(err, "p2p-syncer: decode message failed") })
			continue
		}
		var values iter.Seq2[string, []byte]
		if len(env.Values) > 0 {
			values = maps.All(env.Values)
		}
		if !s.applyFromStream(fwkdl.StateKey(env.Key), env.Replica, env.Pod, values, env.Deleted, streamSeq, time.Now()) {
			return status.Error(codes.Aborted, "p2p-syncer: stream superseded")
		}
	}
}

// apply stores a peer's values and refreshes the aggregates they feed. It
// keeps values only for endpoints this replica has sent under the same key,
// and from at most maxPeers replicas at once. A dropped value is resent
// within refreshInterval.
func (s *P2PSyncer) apply(key fwkdl.StateKey, env envelope, now time.Time) {
	var values iter.Seq2[string, []byte]
	if len(env.Values) > 0 {
		values = maps.All(env.Values)
	}
	s.applyFromStream(key, env.Replica, env.Pod, values, env.Deleted, 0, now)
}

// applyFromStream stores a peer's values and refreshes the aggregates they
// feed. It returns false when streamSeq has been superseded by a newer stream
// from the same replica.
func (s *P2PSyncer) applyFromStream(
	key fwkdl.StateKey,
	replica, pod string,
	values iter.Seq2[string, []byte],
	deleted []string,
	streamSeq uint64,
	now time.Time,
) bool {
	if replica == s.replicaID {
		return true
	}
	s.recvMu.Lock()
	defer s.recvMu.Unlock()
	peer, ok := s.peers[replica]
	if !ok {
		if len(s.peers) >= maxPeers {
			s.peerLimitLog.Do(func() {
				ctrl.LoggerFrom(s.ctx).Error(fmt.Errorf("more than %d peer replicas", maxPeers),
					"p2p-syncer: dropped a message", "pod", pod, "replica", replica)
			})
			return true
		}
		peer = &peerState{pod: pod}
		s.peers[replica] = peer
		s.newPeerLog.Do(func() {
			ctrl.LoggerFrom(s.ctx).Info("p2p-syncer: receiving from peer", "pod", pod, "replica", replica)
		})
	}
	if streamSeq > 0 {
		if streamSeq < peer.activeStream {
			return false
		}
		peer.activeStream = streamSeq
	}
	peer.heardAt = now
	ks := s.specs[key]
	if ks == nil || (values == nil && len(deleted) == 0) {
		return true
	}
	byEndpoint := s.received[key]
	if byEndpoint == nil {
		byEndpoint = make(map[string]map[string]*receivedValue)
		s.received[key] = byEndpoint
	}
	if values != nil {
		for endpointID, raw := range values {
			// recordSent creates even an empty snapshot. Delete removes it under
			// recvMu, so this check stays valid until we finish the update.
			if _, ok := s.cache.Load(s.cacheKey(key, endpointID)); !ok {
				continue
			}
			byReplica := byEndpoint[endpointID]
			rawHash := xxhash.Sum64(raw)
			if existing := byReplica[replica]; existing != nil && existing.rawHash == rawHash && existing.rawLen == len(raw) {
				existing.receivedAt = now
				continue
			}
			value, err := crossreplica.DecodeValue(raw, ks.prototype)
			if err != nil {
				s.decodeLog.Do(func() { ctrl.LoggerFrom(s.ctx).Error(err, "p2p-syncer: decode value failed", "key", string(key)) })
				continue
			}
			if byReplica == nil {
				byReplica = make(map[string]*receivedValue)
				byEndpoint[endpointID] = byReplica
			}
			byReplica[replica] = &receivedValue{value: value, rawHash: rawHash, rawLen: len(raw), receivedAt: now}
			s.refreshAggregateLocked(key, endpointID)
		}
	}
	for _, endpointID := range deleted {
		if byReplica, ok := byEndpoint[endpointID]; ok {
			if _, had := byReplica[replica]; !had {
				continue
			}
			delete(byReplica, replica)
			if len(byReplica) == 0 {
				delete(byEndpoint, endpointID)
			}
			s.refreshAggregateLocked(key, endpointID)
		}
	}
	return true
}

// refreshAggregateLocked recomputes the peer aggregate for one endpoint from
// the decoded peer values, in replica order. recvMu must be held.
func (s *P2PSyncer) refreshAggregateLocked(key fwkdl.StateKey, endpointID string) {
	ks := s.specs[key]
	if ks == nil {
		return
	}
	cacheKey := s.cacheKey(key, endpointID)
	byReplica := s.received[key][endpointID]
	var values []any
	if len(byReplica) > 0 {
		values = make([]any, 0, len(byReplica))
		for _, replica := range slices.Sorted(maps.Keys(byReplica)) {
			if v := byReplica[replica].value; v != nil {
				values = append(values, v)
			}
		}
	}
	if len(values) == 0 {
		if cached, ok := s.cache.Load(cacheKey); ok && cached.(*aggregateCacheEntry).peers == 0 {
			return
		}
		s.version++
		s.cache.Store(cacheKey, &aggregateCacheEntry{version: s.version})
		return
	}
	s.version++
	s.cache.Store(cacheKey, &aggregateCacheEntry{
		value:   ks.aggregate(values),
		peers:   len(values),
		version: s.version,
	})
}

func (s *P2PSyncer) maintain() {
	ticker := time.NewTicker(maintenanceInterval)
	defer ticker.Stop()
	for {
		select {
		case <-s.ctx.Done():
			return
		case <-ticker.C:
			now := time.Now()
			s.expire(now)
			s.reconcileLinks(now)
			if now.Sub(time.Unix(0, s.lastSend.Load())) >= s.refreshInterval {
				s.sendHeartbeat()
			}
		}
	}
}

// Each value expires independently of peer heartbeats. A silent peer must
// keep its slot while any of its values count toward the aggregate.
func (s *P2PSyncer) expire(now time.Time) {
	s.recvMu.Lock()
	defer s.recvMu.Unlock()
	retained := make(map[string]struct{})
	for key, byEndpoint := range s.received {
		ttl := s.specs[key].ttl
		for endpointID, byReplica := range byEndpoint {
			expired := false
			for replica, rv := range byReplica {
				age := now.Sub(rv.receivedAt)
				if age > ttl {
					delete(byReplica, replica)
					expired = true
				} else if age > s.stateTTL {
					retained[replica] = struct{}{}
				}
			}
			if len(byReplica) == 0 {
				delete(byEndpoint, endpointID)
			}
			if expired {
				s.refreshAggregateLocked(key, endpointID)
			}
		}
	}
	for replica, peer := range s.peers {
		if _, keep := retained[replica]; !keep && now.Sub(peer.heardAt) > s.stateTTL {
			delete(s.peers, replica)
			s.lostPeerLog.Do(func() {
				ctrl.LoggerFrom(s.ctx).Info("p2p-syncer: no message from peer for stateTTL", "pod", peer.pod, "replica", replica,
					"stateTTL", s.stateTTL)
			})
		}
	}
}

// reconcileLinks opens a link to each discovered peer and closes links to
// peers that left the peer set. Peer values are not dropped with the link: a
// replica that leaves the set while it drains keeps sending, and its values
// expire according to each state key's TTL.
func (s *P2PSyncer) reconcileLinks(now time.Time) {
	source := s.source.Load()
	if source == nil {
		return
	}
	desired := make(map[types.NamespacedName]string)
	// Only peerListener reads peerAddrs, and Start omits it when acceptAnyAddress is set.
	var peerAddrs map[netip.Addr]struct{}
	if !s.acceptAnyAddress {
		peerAddrs = make(map[netip.Addr]struct{})
	}
	for _, peer := range (*source).Peers() {
		port := peer.Port
		if port == "" {
			port = s.port
		}
		desired[peer.ID] = net.JoinHostPort(peer.Address, port)
		if s.acceptAnyAddress {
			continue
		}
		addr, err := netip.ParseAddr(peer.Address)
		if err != nil {
			s.addressLog.Do(func() {
				ctrl.LoggerFrom(s.ctx).Info("p2p-syncer: peer address is not an IP; connections from this peer are refused",
					"peer", peer.ID.String(), "address", peer.Address)
			})
			continue
		}
		peerAddrs[addr.Unmap()] = struct{}{}
	}
	if !s.acceptAnyAddress {
		s.peerAddrs.Store(&peerAddrs)
	}

	s.linksMu.Lock()
	defer s.linksMu.Unlock()
	// close cancels ctx before it empties the links under linksMu, so a link
	// dialed after this check would never be closed.
	if s.ctx.Err() != nil {
		return
	}
	changed := false
	for id, link := range s.links {
		if address, ok := desired[id]; ok && address == link.address {
			continue
		}
		link.close()
		delete(s.links, id)
		changed = true
		ctrl.LoggerFrom(s.ctx).Info("p2p-syncer: closed peer link", "peer", id.String(), "address", link.address)
	}
	for id, address := range desired {
		link, ok := s.links[id]
		if !ok {
			var err error
			if link, err = s.dial(id, address, now); err != nil {
				s.dialLog.Do(func() { ctrl.LoggerFrom(s.ctx).Error(err, "p2p-syncer: open peer link failed", "peer", id.String()) })
				continue
			}
			s.links[id] = link
			changed = true
			ctrl.LoggerFrom(s.ctx).Info("p2p-syncer: opened peer link", "peer", id.String(), "address", address)
		}
		down := link.downSince.Load()
		if down == 0 {
			link.reported = false
		} else if !link.reported && now.Sub(time.Unix(0, down)) > s.stateTTL {
			link.reported = true
			ctrl.LoggerFrom(s.ctx).Info("p2p-syncer: peer link not connected", "peer", id.String(), "address", address,
				"since", time.Unix(0, down), "state", link.conn.GetState().String())
		}
	}
	if changed {
		list := slices.Collect(maps.Values(s.links))
		s.linkList.Store(&list)
	}
}

// dial opens a client connection to one peer and starts the link's sender.
// gRPC redials a lost connection by itself, and keepalive closes one that no
// longer delivers, as after a network partition.
func (s *P2PSyncer) dial(id types.NamespacedName, address string, now time.Time) (*peerLink, error) {
	conn, err := grpc.NewClient(address,
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithDefaultCallOptions(
			grpc.MaxCallSendMsgSize(maxV2MessageBytes),
			grpc.MaxCallRecvMsgSize(maxV2MessageBytes),
		),
		grpc.WithKeepaliveParams(keepalive.ClientParameters{Time: keepaliveTime, Timeout: keepaliveTimeout, PermitWithoutStream: true}),
		grpc.WithConnectParams(grpc.ConnectParams{
			Backoff:           backoff.Config{BaseDelay: 50 * time.Millisecond, Multiplier: 1.6, Jitter: 0.2, MaxDelay: redialMaxDelay},
			MinConnectTimeout: dialTimeout,
		}),
	)
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithCancel(s.ctx)
	link := &peerLink{
		id:            id,
		address:       address,
		conn:          conn,
		queue:         make(chan []byte, sendQueueLimit),
		v2Queue:       make(chan []byte, sendQueueLimit),
		v2FallbackLog: rate.Sometimes{Interval: errorLogPeriod},
		cancel:        cancel,
	}
	if s.protocolVersion == protocolVersionV2 {
		link.protocol.Store(linkProtocolV2)
	}
	link.v2MaxFrame.Store(maxV2MessageBytes)
	link.downSince.Store(now.UnixNano())
	go s.send(ctx, link)
	return link, nil
}

// send keeps one stream open to the link's peer and writes the link's queue
// to it. Every value is resent on the next publish after the stream opens.
func (s *P2PSyncer) send(ctx context.Context, link *peerLink) {
	for ctx.Err() == nil {
		if err := s.runPeerStream(ctx, link); err != nil && ctx.Err() == nil {
			ctrl.LoggerFrom(s.ctx).Info("p2p-syncer: peer link lost", "peer", link.id.String(), "error", err.Error())
			select {
			case <-ctx.Done():
			case <-time.After(redialMaxDelay):
			}
		}
	}
}

// stream opens one stream, waiting until the connection is ready, and writes
// to it until it fails. The peer never replies, so RecvMsg returns only when
// the stream ends, which ends a stream that has nothing to send.
func (s *P2PSyncer) stream(ctx context.Context, link *peerLink) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	stream, err := link.conn.NewStream(ctx, &publishStream, publishMethod,
		grpc.WaitForReady(true),
		grpc.CallContentSubtype(P2PSyncerType),
		grpc.MaxCallSendMsgSize(maxMessageBytes),
		grpc.MaxCallRecvMsgSize(maxMessageBytes),
	)
	if err != nil {
		return err
	}
	ended := make(chan error, 1)
	go func() { ended <- stream.RecvMsg(new([]byte)) }()
	link.downSince.Store(0)
	s.resendAll()
	ctrl.LoggerFrom(s.ctx).Info("p2p-syncer: peer link connected", "peer", link.id.String())
	defer func() { link.downSince.Store(time.Now().UnixNano()) }()
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case err := <-ended:
			return fmt.Errorf("stream ended: %w", err)
		case msg := <-link.queue:
			link.queuedBytes.Add(-int64(len(msg)))
			if err := stream.SendMsg(msg); err != nil {
				return err
			}
		}
	}
}

func (s *P2PSyncer) resendAll() {
	s.sendMu.Lock()
	defer s.sendMu.Unlock()
	s.resends++
	for _, sent := range s.sent {
		for _, sv := range sent {
			sv.sentAt = time.Time{}
		}
	}
}

func (l *peerLink) close() {
	l.cancel()
	_ = l.conn.Close()
}

// close stops the syncer. It runs when the context passed to newP2PSyncer
// ends.
func (s *P2PSyncer) close() {
	s.closeOnce.Do(func() {
		// startMu orders close after a Start that already passed its context check.
		s.startMu.Lock()
		defer s.startMu.Unlock()
		s.stop()
		s.server.Stop()
		s.linksMu.Lock()
		defer s.linksMu.Unlock()
		for id, link := range s.links {
			link.close()
			delete(s.links, id)
		}
		s.linkList.Store(&[]*peerLink{})
	})
}

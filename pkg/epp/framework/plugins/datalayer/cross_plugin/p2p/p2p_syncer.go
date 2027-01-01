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
	"cmp"
	"context"
	"encoding/gob"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"net"
	"net/netip"
	"os"
	"slices"
	"strconv"
	"strings"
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
	// maxRetainedStreams bounds the stream records kept after a replica's last
	// stream closes. A stream that never identifies itself would otherwise keep
	// one record for every replica that connects after it.
	maxRetainedStreams = 4 * maxPeers
	// defaultMaxEntriesPerKey is well above the endpoint count of one pool. It
	// caps received peer values only; local entries stay until Delete.
	defaultMaxEntriesPerKey = 16384
	// maintenanceInterval paces peer link reconciliation, heartbeats and
	// expiry of peer values.
	maintenanceInterval = 50 * time.Millisecond
	// heartbeatKey is the state key of the empty message a replica sends when
	// it has sent nothing for refreshInterval, so peers can tell it is
	// reachable.
	heartbeatKey = ""
	// sendQueueLimit and maxQueuedBytes bound the messages queued for one
	// peer. Messages beyond either are dropped. Snapshot values are resent
	// within refreshInterval, while sequenced pages are repaired on request.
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

var errSendQueueFull = errors.New("send queue full")

// errNilDecoderPrototype reports NewSequence returning nil without an error.
var errNilDecoderPrototype = errors.New("nil decoder prototype")

// publishStream is the one RPC between replicas: a stream of messages from
// the replica that dials to the replica that listens.
var publishStream = grpc.StreamDesc{StreamName: publishName, ClientStreams: true}

var _ fwkdl.CrossReplicaSyncer = (*P2PSyncer)(nil)
var _ fwkdl.CrossReplicaCloser = (*P2PSyncer)(nil)
var _ fwkdl.CoordinationChecker = (*P2PSyncer)(nil)
var _ fwkdl.CrossReplicaBatchSyncer = (*P2PSyncer)(nil)
var _ fwkdl.CrossReplicaPeerReader = (*P2PSyncer)(nil)
var _ fwkdl.PeerConsumer = (*P2PSyncer)(nil)
var _ fwkdl.ReplicaCounter = (*P2PSyncer)(nil)

type p2pConfig struct {
	Port            string `json:"port"`
	StateTTL        string `json:"stateTTL"`
	RefreshInterval string `json:"refreshInterval"`
	// AcceptAnyAddress accepts connections from addresses outside the
	// discovered peer set, for networks where the listener sees a proxy's
	// address instead of the peer's.
	AcceptAnyAddress bool   `json:"acceptAnyAddress"`
	ProtocolVersion  string `json:"protocolVersion"`
	// MaxEntriesPerKey bounds the endpoints with retained peer values under one
	// state key. At the limit, snapshot keys evict the endpoints closest to expiry
	// and sequenced keys defer new ones. Zero selects defaultMaxEntriesPerKey.
	MaxEntriesPerKey int           `json:"maxEntriesPerKey"`
	TLS              *p2pTLSConfig `json:"tls,omitempty"`
}

// P2PSyncer is a CrossReplicaSyncer that exchanges endpoint state directly
// between EPP replicas over gRPC. Each replica serves one listener and sends
// to every discovered peer on a stream of its own per peer. Received peer
// values update the peer aggregate used by Get on arrival.
type P2PSyncer struct {
	outbound        outboundScheduler
	metricsEnabled  bool
	dropCounters    dropCounters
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
	maxEntriesPerKey int
	tls              *p2pTLS

	ctx       context.Context
	stop      context.CancelFunc
	leaving   chan struct{}
	leaveOnce sync.Once
	closeOnce sync.Once
	startMu   sync.Mutex
	listener  net.Listener
	server    *grpc.Server
	source    atomic.Pointer[fwkdl.PeerSource]
	// peerAddrs is the set of peer IPs from the last reconcileLinks, nil
	// before the first. The listener accepts only connections from these.
	peerAddrs atomic.Pointer[map[netip.Addr]struct{}]
	// activeReplicas is the count ActiveReplicas reports, 0 until peer discovery is ready.
	activeReplicas atomic.Int64

	linksMu sync.Mutex
	links   map[types.NamespacedName]*peerLink
	// linkList is the current set of links, read without linksMu on publish.
	linkList atomic.Pointer[[]*peerLink]

	// sendMu guards sent, seqSent, and seqEpoch. recvMu is taken before sendMu
	// when both are held.
	sendMu   sync.Mutex
	sent     map[fwkdl.StateKey]map[string]*sentValue
	seqSent  map[fwkdl.StateKey]map[string]*sentSequence
	seqEpoch uint64

	recvMu   sync.Mutex
	specs    map[fwkdl.StateKey]*keySpec
	received map[fwkdl.StateKey]map[string]receivedEndpoint
	// seqPeerBytes and seqTotalBytes track encoded sequenced receive bytes plus
	// per-slot overhead under recvMu.
	seqPeerBytes  map[string]int64
	seqTotalBytes int64
	seqLimits     sequencedLimits
	// peers includes silent replicas with retained values, up to maxPeers.
	peers map[string]*peerState
	// receiving is guarded by recvMu.
	receiving map[*receivingMessage]struct{}
	// peerStreams tracks the highest stream sequence per replica while any stream
	// for that replica is open or an older inbound stream has not yet identified
	// itself, so expiry cannot revive a superseded stream.
	peerStreams map[string]*replicaStreamState
	// Without a per-replica record, a stream older than an evicted watermark
	// must reconnect because it may belong to the superseded replica.
	evictedStreamSeq uint64
	// unidentifiedStreams holds sequences of open inbound streams that have not
	// yet registered a replica, appended in ascending order under recvMu.
	unidentifiedStreams []uint64
	// version increments on every peer aggregate transition for CrossReplicaPeerReader.
	version     uint64
	aggReplicas []string

	cache sync.Map

	// lastSend is the UnixNano time of the last message queued for every link
	// of each protocol, indexed by linkProtocolV1 (0) and linkProtocolV2 (1).
	lastSend [2]atomic.Int64
	// nextStreamSeq orders inbound peer streams; beginInboundStream increments it under recvMu.
	nextStreamSeq atomic.Uint64

	queueFullLog  rate.Sometimes
	decodeLog     rate.Sometimes
	dialLog       rate.Sometimes
	newPeerLog    rate.Sometimes
	lostPeerLog   rate.Sometimes
	peerLimitLog  rate.Sometimes
	refusedLog    rate.Sometimes
	addressLog    rate.Sometimes
	entryLimitLog rate.Sometimes
	v1OversizeLog rate.Sometimes
	seqLimitLog   rate.Sometimes
	identityLog   rate.Sometimes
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

// receivedEndpoint holds the values that peers sent for one endpoint.
type receivedEndpoint struct {
	byReplica map[string]*receivedValue
	// newestAt is the latest receivedAt in byReplica. Only snapshot keys keep it
	// current, because eviction is its only reader.
	newestAt time.Time
}

type receivedValue struct {
	value      any
	rawHash    uint64
	rawLen     int
	receivedAt time.Time
	seq        *sequencedState
}

// undecodedValue is a changed value whose received.value is not set yet.
type undecodedValue struct {
	endpointID string
	raw        []byte
	rawHash    uint64
	received   *receivedValue
}

// fullMessage is one message of full values: values over v1, snapshot over v2.
type fullMessage struct {
	key          fwkdl.StateKey
	replica, pod string
	values       map[string][]byte
	snapshot     []*v2pb.EndpointValue
	deleted      []string
	protocol     int32
	streamSeq    uint64
	register     bool
	now          time.Time
}

func (m *fullMessage) hasValue(key fwkdl.StateKey, endpointID string) bool {
	if m.key != key {
		return false
	}
	if _, ok := m.values[endpointID]; ok {
		return true
	}
	return slices.ContainsFunc(m.snapshot, func(ev *v2pb.EndpointValue) bool { return ev.GetEndpointId() == endpointID })
}

type peerState struct {
	pod     string
	heardAt time.Time
	// decoding is non-nil while a message from this peer decodes without
	// recvMu, and is closed when that message has been applied.
	decoding chan struct{}
}

// receivingMessage is a message that waits for its peer's decode or decodes.
type receivingMessage struct {
	// started is when the message began to wait or decode.
	started time.Time
	// in is the received message, or only its replica for a v2 Hello.
	in fullMessage
	// peer is the record marked as decoding, or nil while the message waits.
	// Leaving can drop it from s.peers.
	peer *peerState
	// deleted holds the endpoints of the message's values that Delete removed in
	// that time. Those values are dropped, even if the endpoints were set again.
	deleted map[string]struct{}
	// changed is set while the message decodes. The decode writes to it without
	// recvMu, so others may read only its endpoint IDs.
	changed []undecodedValue
}

type replicaStreamState struct {
	active uint64
	open   int
}

type aggregateCacheEntry struct {
	value   any // nil when peers == 0
	peers   int
	version uint64
}

type aggregateCacheSlot struct {
	entry atomic.Pointer[aggregateCacheEntry]
}

var emptyCacheEntry aggregateCacheEntry

func (s *P2PSyncer) ensureCacheEntry(ck [2]string) {
	if _, ok := s.cache.Load(ck); ok {
		return
	}
	s.ensureCacheSlot(ck)
}

func (s *P2PSyncer) ensureCacheSlot(ck [2]string) *aggregateCacheSlot {
	slot := &aggregateCacheSlot{}
	slot.entry.Store(&emptyCacheEntry)
	actual, _ := s.cache.LoadOrStore(ck, slot)
	return actual.(*aggregateCacheSlot)
}

func (s *P2PSyncer) loadCacheEntry(ck [2]string) (*aggregateCacheEntry, bool) {
	cached, ok := s.cache.Load(ck)
	if !ok {
		return nil, false
	}
	return cached.(*aggregateCacheSlot).entry.Load(), true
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

// queuedFrame is one encoded message queued for a link. deletes marks a
// message that removes values, which syncLink keeps when a stream opens.
type queuedFrame struct {
	data    []byte
	deletes bool
}

type linkQueue struct {
	ready           chan *dispatch
	prio, bulk      transferLane
	index           map[transferKey]queueSlot
	deletes         int
	deleteBytes     int64
	hbQueued        atomic.Bool
	repair          *transfer
	liveSinceRepair int
	inFlight        *transfer
	grantBytes      int64
	grantRefill     time.Time
	opening         bool
	sendingHB       bool // Guarded by outbound.mu.
	deleteDrops     uint64

	protocol int32
	ch       chan queuedFrame
	bytes    atomic.Int64
}

func newLinkQueue(protocol int32) *linkQueue {
	return &linkQueue{
		ready:    make(chan *dispatch, 1),
		protocol: protocol,
		ch:       make(chan queuedFrame, sendQueueLimit),
	}
}

type peerLink struct {
	repairs       atomic.Pointer[repairTracker]
	id            types.NamespacedName
	address       string
	conn          *grpc.ClientConn
	queue         atomic.Pointer[linkQueue]
	v2MaxFrame    atomic.Int64
	v2Cap         atomic.Int32
	v2FallbackLog rate.Sometimes
	cancel        context.CancelFunc
	done          chan struct{}
	// downSince is when the link last lost its stream, in Unix nanoseconds,
	// or 0 while the stream is open.
	downSince atomic.Int64
	// reported is set once a link down for stateTTL has been logged.
	reported bool
}

func (l *peerLink) setProtocol(protocol int32) *linkQueue {
	q := newLinkQueue(protocol)
	l.queue.Store(q)
	return q
}

func (l *peerLink) ensureProtocol(protocol int32) *linkQueue {
	if q := l.queue.Load(); q != nil && q.protocol == protocol {
		return q
	}
	return l.setProtocol(protocol)
}

func (l *peerLink) protocol() int32 {
	if q := l.queue.Load(); q != nil {
		return q.protocol
	}
	return linkProtocolV1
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

var currentHostname = os.Hostname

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
	if cfg.MaxEntriesPerKey < 0 {
		return nil, fmt.Errorf("p2p-syncer: maxEntriesPerKey must not be negative, got %d", cfg.MaxEntriesPerKey)
	}
	var tlsCfg *p2pTLS
	if cfg.TLS != nil {
		tlsCfg, err = newP2PTLS(cfg.TLS)
		if err != nil {
			return nil, err
		}
	}
	ctx := context.Background()
	if handle != nil && handle.Context() != nil {
		ctx = handle.Context()
	}
	if cfg.AcceptAnyAddress && tlsCfg != nil && !tlsCfg.mtls {
		ctrl.LoggerFrom(ctx).Info("p2p-syncer: acceptAnyAddress is enabled without mTLS; inbound peer identity is not bound to a client certificate")
	}
	podName := os.Getenv("POD_NAME")
	if podName == "" {
		podName, _ = currentHostname()
	}
	if podName == "" {
		podName = "unknown"
	}
	s := newP2PSyncerWithTLS(ctx, name, podName, ":"+cfg.Port, cfg.Port, stateTTL, refreshInterval, tlsCfg)
	s.acceptAnyAddress = cfg.AcceptAnyAddress
	s.protocolVersion = protocolVersion
	if cfg.MaxEntriesPerKey > 0 {
		s.maxEntriesPerKey = cfg.MaxEntriesPerKey
	}
	if handle != nil {
		if err := registerMetrics(handle.Metrics(), s); err != nil {
			s.close()
			return nil, err
		}
	}
	return s, nil
}

// newP2PSyncer returns a syncer that listens on listenAddress once Start is
// called. The server and the maintenance loop stop when ctx ends. podName must
// match the name peers discover this replica under. port is the default for
// peers whose metadata carries none.
func newP2PSyncer(ctx context.Context, name, podName, listenAddress, port string, stateTTL, refreshInterval time.Duration) *P2PSyncer {
	return newP2PSyncerWithTLS(ctx, name, podName, listenAddress, port, stateTTL, refreshInterval, nil)
}

func newP2PSyncerWithTLS(ctx context.Context, name, podName, listenAddress, port string, stateTTL, refreshInterval time.Duration, tlsCfg *p2pTLS) *P2PSyncer {
	ctx, stop := context.WithCancel(ctx)
	s := &P2PSyncer{
		typedName:        fwkplugin.TypedName{Type: P2PSyncerType, Name: name},
		replicaID:        podName + "-" + uuid.NewString(),
		podName:          podName,
		listenAddress:    listenAddress,
		port:             port,
		stateTTL:         stateTTL,
		refreshInterval:  refreshInterval,
		protocolVersion:  protocolVersionV1,
		maxEntriesPerKey: defaultMaxEntriesPerKey,
		tls:              tlsCfg,
		ctx:              ctx,
		stop:             stop,
		leaving:          make(chan struct{}),
		links:            map[types.NamespacedName]*peerLink{},
		sent:             map[fwkdl.StateKey]map[string]*sentValue{},
		seqSent:          map[fwkdl.StateKey]map[string]*sentSequence{},
		specs:            map[fwkdl.StateKey]*keySpec{},
		received:         map[fwkdl.StateKey]map[string]receivedEndpoint{},
		seqPeerBytes:     map[string]int64{},
		seqLimits:        defaultSequencedLimits(),
		peers:            map[string]*peerState{},
		receiving:        map[*receivingMessage]struct{}{},
		peerStreams:      map[string]*replicaStreamState{},
		queueFullLog:     rate.Sometimes{Interval: errorLogPeriod},
		decodeLog:        rate.Sometimes{Interval: errorLogPeriod},
		dialLog:          rate.Sometimes{Interval: errorLogPeriod},
		newPeerLog:       rate.Sometimes{First: maxPeers, Interval: errorLogPeriod},
		lostPeerLog:      rate.Sometimes{First: maxPeers, Interval: errorLogPeriod},
		peerLimitLog:     rate.Sometimes{Interval: errorLogPeriod},
		refusedLog:       rate.Sometimes{Interval: errorLogPeriod},
		addressLog:       rate.Sometimes{Interval: errorLogPeriod},
		entryLimitLog:    rate.Sometimes{Interval: errorLogPeriod},
		v1OversizeLog:    rate.Sometimes{Interval: errorLogPeriod},
		seqLimitLog:      rate.Sometimes{Interval: errorLogPeriod},
		identityLog:      rate.Sometimes{Interval: errorLogPeriod},
	}
	s.linkList.Store(&[]*peerLink{})
	serverOpts := []grpc.ServerOption{
		grpc.MaxRecvMsgSize(maxV2MessageBytes),
		grpc.MaxConcurrentStreams(maxStreamsPerConnection),
		grpc.ConnectionTimeout(handshakeTimeout),
		grpc.KeepaliveParams(keepalive.ServerParameters{Time: keepaliveTime, Timeout: keepaliveTimeout}),
		grpc.KeepaliveEnforcementPolicy(keepalive.EnforcementPolicy{MinTime: keepaliveTime / 2, PermitWithoutStream: true}),
	}
	if tlsCfg != nil {
		serverOpts = append(serverOpts, grpc.Creds(tlsCfg.serverCredentials()))
	}
	s.server = grpc.NewServer(serverOpts...)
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
	if s.tls != nil {
		if s.tls.mtls && !isDNS1123Label(s.podName) {
			return fmt.Errorf("p2p-syncer: invalid pod name %q for mTLS", s.podName)
		}
		if s.tls.localPod != s.podName {
			return fmt.Errorf("p2p-syncer: local TLS certificate pod %q does not match pod name %q", s.tls.localPod, s.podName)
		}
	}
	listener, err := (&net.ListenConfig{}).Listen(ctx, "tcp", s.listenAddress)
	if err != nil {
		return fmt.Errorf("p2p-syncer: listen on %s: %w", s.listenAddress, err)
	}
	if s.tls != nil {
		if err := s.tls.start(s.ctx); err != nil {
			_ = listener.Close()
			return err
		}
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

// TLSEnabled reports whether peer connections use TLS. TLS checks the
// namespace and pod name in the ID of each peer against its certificate.
func (s *P2PSyncer) TLSEnabled() bool {
	return s.tls != nil
}

// SetPeerSource supplies the discovered peer set. Peers are read on every
// maintenance tick, so peers that join or leave later are picked up.
func (s *P2PSyncer) SetPeerSource(source fwkdl.PeerSource) {
	s.source.Store(&source)
}

// ActiveReplicas implements fwkdl.ReplicaCounter. It counts this replica and
// each peer in the discovered set, whatever the state of its link: a peer that
// cannot be reached from here still takes requests, and one that drains leaves
// the set.
func (s *P2PSyncer) ActiveReplicas() (int, bool) {
	count := s.activeReplicas.Load()
	return int(count), count > 0
}

// Either component can contain a colon. Keep them separate for membership checks.
func (s *P2PSyncer) cacheKey(key fwkdl.StateKey, endpointID string) [2]string {
	return [2]string{string(key), endpointID}
}

func (s *P2PSyncer) Set(ctx context.Context, spec fwkdl.CrossReplicaSpec, endpointID string) error {
	return s.SetBatch(ctx, spec, []string{endpointID}, 0)[endpointID]
}

// SetBatch sends each endpoint whose value changed since it was last sent, or
// that was last sent refreshInterval or longer ago, within the protocol frame
// limit. Sequenced v2 values send only new elements or empty markers. It never
// waits on a peer, so timeout is unused.
func (s *P2PSyncer) SetBatch(ctx context.Context, spec fwkdl.CrossReplicaSpec, endpointIDs []string, _ time.Duration) map[string]error {
	failures := make(map[string]error)
	if len(endpointIDs) == 0 {
		return failures
	}

	singleOwner := spec.Ownership == fwkdl.OwnershipSingleOwner
	var firstVal fwkdl.Cloneable
	hasFirst := false
	if s.protocolVersion == protocolVersionV2 && !singleOwner && ctx.Err() == nil {
		firstVal = spec.Read(endpointIDs[0])
		if seqVal, ok := firstVal.(fwkdl.SequencedValue); ok {
			return s.setBatchSequencedV2(ctx, spec, endpointIDs, seqVal, failures)
		}
		hasFirst = true
	}

	// Published bytes are immutable. Capture only the slice headers so a slow
	// contributor or a large comparison cannot block other publishers.
	now := time.Now()
	recent := make([][]byte, len(endpointIDs))
	s.sendMu.Lock()
	sent := s.sent[spec.StateKey]
	for i, endpointID := range endpointIDs {
		if prev := sent[endpointID]; prev != nil && now.Sub(prev.sentAt) < s.refreshInterval {
			recent[i] = prev.data
		}
	}
	s.sendMu.Unlock()
	if singleOwner && sent == nil {
		// A replica that owns no endpoint never has a value to take the type from.
		if err := s.registerSpec(spec, spec.Aggregate(nil)); err != nil {
			for _, endpointID := range endpointIDs {
				failures[endpointID] = err
			}
			return failures
		}
	}

	values := make(map[string][]byte)
	var unheld []string
	var prototype fwkdl.Cloneable
	for i, endpointID := range endpointIDs {
		if err := ctx.Err(); err != nil {
			failures[endpointID] = err
			continue
		}
		var value fwkdl.Cloneable
		if i == 0 && hasFirst {
			value = firstVal
		} else {
			value = spec.Read(endpointID)
		}
		if value == nil && singleOwner {
			unheld = append(unheld, endpointID)
			continue
		}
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

	if len(unheld) > 0 {
		if err := s.receiveOnly(spec.StateKey, unheld); err != nil {
			for _, endpointID := range unheld {
				failures[endpointID] = err
			}
		}
	}
	if len(values) == 0 {
		return failures
	}
	// recordSent and receiveOnly create the key's sent map only after registration.
	if sent == nil && !singleOwner {
		if err := s.registerSpec(spec, prototype); err != nil {
			for id := range values {
				failures[id] = err
			}
			return failures
		}
	}
	// recordSent runs before the values are queued. syncLink drains a link's
	// queue before it reads sent, so a stream that opens meanwhile gets each
	// value from one or the other. A link that changes protocol meanwhile gets
	// it at the next refresh.
	var queued int
	if s.protocolVersion == protocolVersionV2 {
		jobs, v1Msgs, recordFailures := s.encodeValuesV2(spec.StateKey, values, failures)
		// A delete must see the snapshot in both sent and the v2 queues.
		s.sendMu.Lock()
		queued = s.recordSentLocked(spec.StateKey, values, recordFailures, now)
		s.queueTransfersV2(0, jobs)
		s.sendMu.Unlock()
		for _, msg := range v1Msgs {
			s.enqueue(msg)
		}
	} else {
		var msgs [][]byte
		_ = s.encodeValues(spec.StateKey, values, failures, func(msg []byte) error {
			msgs = append(msgs, msg)
			return nil
		})
		queued = s.recordSent(spec.StateKey, values, failures, now)
		for _, msg := range msgs {
			s.enqueue(msg)
		}
	}
	if v := ctrl.LoggerFrom(ctx).V(logutil.TRACE); v.Enabled() {
		v.Info("p2p-syncer: SetBatch", "key", string(spec.StateKey), "sent", queued, "endpoints", len(endpointIDs))
	}
	return failures
}

// recordSent records the values about to be queued, read at now, and returns
// how many there are.
func (s *P2PSyncer) recordSent(key fwkdl.StateKey, values map[string][]byte, failures map[string]error, now time.Time) int {
	s.sendMu.Lock()
	defer s.sendMu.Unlock()
	return s.recordSentLocked(key, values, failures, now)
}

func (s *P2PSyncer) recordSentLocked(key fwkdl.StateKey, values map[string][]byte, failures map[string]error, now time.Time) int {
	if s.sent[key] == nil {
		s.sent[key] = make(map[string]*sentValue)
	}
	queued := 0
	for endpointID, data := range values {
		if _, failed := failures[endpointID]; failed {
			continue
		}
		s.sent[key][endpointID] = &sentValue{data: data, sentAt: now}
		s.ensureCacheEntry(s.cacheKey(key, endpointID))
		queued++
	}
	return queued
}

// encodeValues passes values to emit, split across messages that each fit in
// maxMessageBytes, and records an error for each endpoint whose value does not
// fit on its own. It stops and returns the first error returned by emit.
func (s *P2PSyncer) encodeValues(key fwkdl.StateKey, values map[string][]byte, failures map[string]error, emit func([]byte) error) error {
	size := 0
	for _, data := range values {
		size += len(data)
	}
	var msg []byte
	err := errMessageTooLarge
	// Values that exceed the limit before encoding are split without an attempt.
	if size <= maxMessageBytes || len(values) == 1 {
		msg, err = s.encodeMessage(key, envelope{Values: values})
	}
	if errors.Is(err, errMessageTooLarge) && len(values) > 1 {
		first, second := make(map[string][]byte), make(map[string][]byte)
		for endpointID, data := range values {
			if len(first) < len(values)/2 {
				first[endpointID] = data
			} else {
				second[endpointID] = data
			}
		}
		if err := s.encodeValues(key, first, failures, emit); err != nil {
			return err
		}
		return s.encodeValues(key, second, failures, emit)
	}
	if err != nil {
		for endpointID := range values {
			failures[endpointID] = err
		}
		return nil
	}
	return emit(msg)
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

// broadcastDeleteV1 queues v1 messages that remove endpointIDs for every v1
// peer link.
func (s *P2PSyncer) broadcastDeleteV1(key fwkdl.StateKey, endpointIDs ...string) error {
	msg, err := s.encodeMessage(key, envelope{Deleted: endpointIDs})
	if half := len(endpointIDs) / 2; half > 0 && errors.Is(err, errMessageTooLarge) {
		return errors.Join(s.broadcastDeleteV1(key, endpointIDs[:half]...), s.broadcastDeleteV1(key, endpointIDs[half:]...))
	}
	if err != nil {
		return err
	}
	s.enqueueProtocol(linkProtocolV1, maxQueuedBytes, queuedFrame{data: msg, deletes: true})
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

// enqueue queues msg for every v1 peer link. A peer that does not read its
// stream fills only its own queue.
func (s *P2PSyncer) enqueue(msg []byte) {
	s.enqueueProtocol(linkProtocolV1, maxQueuedBytes, queuedFrame{data: msg})
}

func (s *P2PSyncer) enqueueProtocol(protocol int32, maxBytes int64, frame queuedFrame) {
	s.lastSend[protocol].Store(time.Now().UnixNano())
	for _, link := range *s.linkList.Load() {
		q := link.queue.Load()
		if q == nil || q.protocol != protocol {
			continue
		}
		s.enqueueFrameToLink(link, q, maxBytes, frame)
	}
}

func (s *P2PSyncer) enqueueFrameToLink(link *peerLink, q *linkQueue, maxBytes int64, frame queuedFrame) {
	heartbeat := q.protocol == linkProtocolV2 && bytes.Equal(frame.data, v2HeartbeatFrame)
	if heartbeat && q.hbQueued.Swap(true) {
		return
	}
	size := int64(len(frame.data))
	if q.bytes.Add(size) <= maxBytes {
		select {
		case q.ch <- frame:
			return
		default:
		}
	}
	q.bytes.Add(-size)
	if heartbeat {
		q.hbQueued.Store(false)
	}
	s.logQueueFull(link, q.protocol)
}

func (s *P2PSyncer) logDeleteDrops(err error, total uint64) {
	s.queueFullLog.Do(func() {
		ctrl.LoggerFrom(s.ctx).Error(err, "p2p-syncer: dropped a delete batch", "deleteDrops", total)
	})
}

// logQueueFull takes the protocol of the full queue, because the link may have
// switched to another queue since the caller loaded it.
func (s *P2PSyncer) logQueueFull(link *peerLink, protocol int32) {
	s.countDrops(protocol, dropQueueFull, 1)
	s.queueFullLog.Do(func() {
		ctrl.LoggerFrom(s.ctx).Error(errSendQueueFull, "p2p-syncer: dropped a message", "peer", link.id.String())
	})
}

func (s *P2PSyncer) Get(_ context.Context, spec fwkdl.CrossReplicaSpec, endpointID string) (any, bool, error) {
	local := spec.Read(endpointID)
	entry, ok := s.loadCacheEntry(s.cacheKey(spec.StateKey, endpointID))
	if !ok || entry.peers == 0 {
		return local, local != nil, nil
	}
	if local == nil {
		return entry.value, true, nil
	}
	return spec.Aggregate([]any{local, entry.value}), true, nil
}

// PeerSnapshot implements fwkdl.CrossReplicaPeerReader. Incoming peer messages
// and TTL expiry update the cached aggregate asynchronously. ok is false before
// the first successful Set or SetBatch for endpointID and after Delete.
func (s *P2PSyncer) PeerSnapshot(spec fwkdl.CrossReplicaSpec, endpointID string) (any, uint64, bool) {
	entry, ok := s.loadCacheEntry(s.cacheKey(spec.StateKey, endpointID))
	if !ok {
		return nil, 0, false
	}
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
		for replica, rv := range byEndpoint[endpointID].byReplica {
			s.releaseSequencedBytesLocked(replica, rv)
		}
		delete(byEndpoint, endpointID)
		if len(byEndpoint) == 0 {
			delete(s.received, key)
		}
	}
	delete(s.sent[key], endpointID)
	deleteMapEntry(s.seqSent, key, endpointID)
	s.cache.Delete(s.cacheKey(key, endpointID))
	// This covers only messages already read. One read after the endpoint is set
	// again can still bring the old value back.
	for msg := range s.receiving {
		if !msg.in.hasValue(key, endpointID) {
			continue
		}
		if msg.deleted == nil {
			msg.deleted = make(map[string]struct{})
		}
		msg.deleted[endpointID] = struct{}{}
	}
	s.recvMu.Unlock()
	// Queue the delete under sendMu so a later publish cannot commit and
	// enqueue a newer epoch before this delete reaches every peer queue.
	defer s.sendMu.Unlock()
	return s.broadcastDelete(key, endpointID)
}

// receiveOnly keeps the peers' values for endpoints this replica holds no
// value for, and removes the values it sent for them before.
func (s *P2PSyncer) receiveOnly(key fwkdl.StateKey, endpointIDs []string) error {
	s.sendMu.Lock()
	defer s.sendMu.Unlock()
	if s.sent[key] == nil {
		s.sent[key] = make(map[string]*sentValue)
	}
	var removed []string
	for _, endpointID := range endpointIDs {
		// Runs every cycle for every endpoint another replica owns, so do not
		// allocate an entry that already exists.
		s.ensureCacheEntry(s.cacheKey(key, endpointID))
		if s.sent[key][endpointID] != nil {
			delete(s.sent[key], endpointID)
			removed = append(removed, endpointID)
		}
	}
	if len(removed) == 0 {
		return nil
	}
	// Queued under sendMu, as in Delete. One message per endpoint can overflow
	// the queue of a link when many endpoints change owner at once.
	return s.broadcastDelete(key, removed...)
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

func (s *P2PSyncer) registerSpec(spec fwkdl.CrossReplicaSpec, prototype any) error {
	if seq, ok := prototype.(fwkdl.SequencedValue); ok {
		// The spec survives deletion or rejection of the last window.
		s.recvMu.Lock()
		registered := s.specs[spec.StateKey] != nil
		s.recvMu.Unlock()
		if registered {
			return nil
		}
		// Keep the decoder without pinning the first window. Call the
		// contributor outside the locks, even when publishing over v1.
		empty, err := seq.NewSequence(0, nil)
		if err == nil && empty == nil {
			err = errNilDecoderPrototype
		}
		if err != nil {
			return fmt.Errorf("p2p-syncer: create decoder for %q: %w", spec.StateKey, err)
		}
		prototype = empty
	}
	s.recvMu.Lock()
	defer s.recvMu.Unlock()
	if s.specs[spec.StateKey] == nil {
		s.specs[spec.StateKey] = &keySpec{
			prototype: prototype,
			aggregate: spec.Aggregate,
			ttl:       max(s.stateTTL, spec.StateTTL),
		}
	}
	return nil
}

// receive applies the messages of one peer's stream until the stream ends. A
// message that does not decode is skipped and the stream stays open.
func (s *P2PSyncer) receive(stream grpc.ServerStream) error {
	var (
		authID       peerIdentity
		boundReplica string
		verifyMTLS   = s.tls != nil && s.tls.mtls
	)
	if verifyMTLS {
		var err error
		authID, err = peerIdentityFromStream(stream.Context(), s.tls)
		if err != nil {
			s.identityLog.Do(func() { ctrl.LoggerFrom(s.ctx).Error(err, "p2p-syncer: rejected unauthenticated stream") })
			return status.Error(codes.Unauthenticated, err.Error())
		}
	}
	streamSeq := s.beginInboundStream()
	var trackedReplica string
	defer func() { s.endInboundStream(trackedReplica, streamSeq) }()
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
		if verifyMTLS {
			if err := s.tls.verifyEnvelope(authID, boundReplica, env); err != nil {
				s.identityLog.Do(func() {
					ctrl.LoggerFrom(s.ctx).Error(err, "p2p-syncer: rejected envelope with mismatched identity",
						"authPod", authID.Pod, "authNamespace", authID.Namespace, "replica", env.Replica, "pod", env.Pod)
				})
				return status.Error(codes.PermissionDenied, err.Error())
			}
			if boundReplica == "" {
				boundReplica = env.Replica
			}
		}
		active, registered := s.applyEnvelope(fwkdl.StateKey(env.Key), env, streamSeq, trackedReplica == "" && env.Replica != "", time.Now())
		if registered {
			trackedReplica = env.Replica
		}
		if !active {
			return status.Error(codes.Aborted, "p2p-syncer: stream superseded")
		}
	}
}

// apply stores a peer's values and refreshes the aggregates they feed. It
// keeps values only for endpoints this replica has sent, or found to have no
// value of its own, under the same key, and from at most maxPeers replicas at
// once. A dropped value is resent within refreshInterval.
func (s *P2PSyncer) apply(key fwkdl.StateKey, env envelope, now time.Time) {
	s.applyEnvelope(key, env, 0, false, now)
}

func (s *P2PSyncer) applyEnvelope(key fwkdl.StateKey, env envelope, streamSeq uint64, register bool, now time.Time) (active, registered bool) {
	if env.Replica == s.replicaID {
		return true, false
	}
	return s.applyMessage(&fullMessage{
		key: key, replica: env.Replica, pod: env.Pod, values: env.Values, deleted: env.Deleted,
		protocol: linkProtocolV1, streamSeq: streamSeq, register: register, now: now,
	})
}

// applyMessage applies one message of full values from a peer. It decodes changed values without recvMu, so other peers do
// not wait for the decode. Later messages of the same peer do.
func (s *P2PSyncer) applyMessage(in *fullMessage) (active, registered bool) {
	msg, ks, changed, active, registered := s.changedValues(in)
	if msg == nil {
		return active, registered
	}
	decoded := false
	defer func() {
		if !decoded { // the decoder panicked
			s.recvMu.Lock()
			defer s.recvMu.Unlock()
			s.finishDecodeLocked(msg)
			s.evictOverLimitLocked(in.protocol, in.key, s.received[in.key])
		}
	}()
	// Only a v2 snapshot can repeat an endpoint. Its last usable value applies.
	var seen map[string]struct{}
	if len(in.snapshot) > 0 && len(changed) > 1 {
		seen = make(map[string]struct{}, len(changed))
	}
	for i := range slices.Backward(changed) {
		c := &changed[i]
		if _, ok := seen[c.endpointID]; ok {
			continue
		}
		value, err := crossreplica.DecodeValue(c.raw, ks.prototype)
		if err != nil {
			s.decodeLog.Do(func() { ctrl.LoggerFrom(s.ctx).Error(err, "p2p-syncer: decode value failed", "key", string(in.key)) })
			continue
		}
		c.received = &receivedValue{value: value, rawHash: c.rawHash, rawLen: len(c.raw), receivedAt: in.now}
		if seen != nil {
			seen[c.endpointID] = struct{}{}
		}
	}
	decoded = true

	s.recvMu.Lock()
	elapsed := time.Since(msg.started)
	if elapsed > s.stateTTL {
		// expire skipped this peer during the decode.
		defer s.expire(in.now.Add(elapsed))
	}
	defer s.recvMu.Unlock()
	// The peer's next message needs recvMu to continue, so it sees this one
	// applied.
	s.finishDecodeLocked(msg)
	// The peer may have sent Leaving, or the values expired, during the decode.
	if s.peers[in.replica] != msg.peer || elapsed > ks.ttl {
		s.evictOverLimitLocked(in.protocol, in.key, s.received[in.key])
		return true, registered
	}
	byEndpoint := s.ensureReceivedLocked(in.key)
	_, sequenced := ks.prototype.(fwkdl.SequencedValue)
	// Most messages change only a few endpoints, so keep their IDs on the stack.
	var ids [16]string
	refresh := ids[:0]
	for i := range changed {
		c := &changed[i]
		if c.received == nil {
			continue
		}
		if _, ok := msg.deleted[c.endpointID]; ok {
			continue
		}
		// This message or other peers may have filled the key since the first check.
		if sequenced && s.deferNewEndpointLocked(in.protocol, in.key, byEndpoint, c.endpointID) {
			continue
		}
		ep := byEndpoint[c.endpointID]
		if ep.byReplica == nil {
			ep.byReplica = make(map[string]*receivedValue)
		}
		s.releaseSequencedBytesLocked(in.replica, ep.byReplica[in.replica])
		ep.byReplica[in.replica] = c.received
		if in.now.After(ep.newestAt) {
			ep.newestAt = in.now
		}
		byEndpoint[c.endpointID] = ep
		refresh = append(refresh, c.endpointID)
	}
	// Refresh last, so that readers never see a value that eviction removes.
	s.evictOverLimitLocked(in.protocol, in.key, byEndpoint)
	s.refreshAggregatesLocked(in.key, refresh)
	return true, registered
}

// changedValues records that the peer was heard, renews its unchanged values,
// applies the deletes and returns the values to decode. msg is nil when there is
// nothing to decode; an accepted message is then already applied. Otherwise the
// peer is marked as decoding until finishDecodeLocked.
func (s *P2PSyncer) changedValues(in *fullMessage) (msg *receivingMessage, ks *keySpec, changed []undecodedValue, active, registered bool) {
	waited := s.lockIdlePeer(in)
	defer func() {
		if msg == nil && waited != nil {
			delete(s.receiving, waited)
		}
		s.recvMu.Unlock()
	}()
	accepted, active, registered := s.acceptPeerStreamLocked(in.protocol, in.replica, in.pod, in.streamSeq, in.register, in.now)
	if accepted && active && len(in.values)+len(in.snapshot)+len(in.deleted) > 0 {
		if ks = s.specs[in.key]; ks != nil {
			changed = s.changedValuesLocked(waited, ks, in)
		}
	}
	if len(changed) == 0 {
		return nil, nil, nil, active, registered
	}
	msg = waited
	if msg == nil {
		msg = s.trackMessageLocked(in)
	}
	msg.peer = s.peers[in.replica]
	msg.peer.decoding = make(chan struct{})
	msg.changed = changed
	return msg, ks, changed, true, registered
}

func (s *P2PSyncer) changedValuesLocked(waited *receivingMessage, ks *keySpec, in *fullMessage) (changed []undecodedValue) {
	byEndpoint := s.received[in.key]
	add := func(endpointID string, raw []byte, rawHash uint64) {
		if waited != nil {
			if _, ok := waited.deleted[endpointID]; ok {
				return
			}
		}
		if changed == nil {
			changed = make([]undecodedValue, 0, min(len(in.values)+len(in.snapshot), 8))
		}
		changed = append(changed, undecodedValue{endpointID: endpointID, raw: raw, rawHash: rawHash})
	}
	// A message that waited past the TTL only applies its deletes.
	if waited == nil || time.Since(waited.started) <= ks.ttl {
		for endpointID, raw := range in.values {
			if rawHash, state := s.checkValueLocked(in.protocol, in.key, in.replica, ks, byEndpoint, endpointID, raw, in.now); state == valueChanged {
				add(endpointID, raw, rawHash)
			}
		}
		// An unchanged value supersedes the earlier values of its endpoint:
		// those before index superseded[id].
		var superseded map[string]int
		var changedSet map[string]struct{}
		indexed := 0
		hasChanged := func(id string) bool {
			// A scan is cheaper for few values. The set keeps a large message
			// that repeats endpoints linear.
			if len(changed) <= 8 {
				return slices.ContainsFunc(changed, func(c undecodedValue) bool { return c.endpointID == id })
			}
			if changedSet == nil {
				changedSet = make(map[string]struct{}, len(changed))
			}
			for ; indexed < len(changed); indexed++ {
				changedSet[changed[indexed].endpointID] = struct{}{}
			}
			_, ok := changedSet[id]
			return ok
		}
		for _, ev := range in.snapshot {
			id := ev.GetEndpointId()
			rawHash, state := s.checkValueLocked(in.protocol, in.key, in.replica, ks, byEndpoint, id, ev.GetPayload(), in.now)
			if state == valueChanged {
				add(id, ev.GetPayload(), rawHash)
			} else if state == valueUnchanged && len(changed) > 0 && hasChanged(id) {
				if superseded == nil {
					superseded = make(map[string]int)
				}
				superseded[id] = len(changed)
			}
		}
		if len(superseded) > 0 {
			n := 0
			for i, c := range changed {
				if i >= superseded[c.endpointID] {
					changed[n] = c
					n++
				}
			}
			clear(changed[n:])
			changed = changed[:n]
		}
	}
	if len(in.deleted) == 0 {
		return changed
	}
	// Delete before the decode, so a value that expires during it still leaves
	// its deleted epoch behind.
	var ids [16]string
	s.refreshAggregatesLocked(in.key, s.applyDeletesLocked(in.replica, byEndpoint, in.deleted, in.now, ids[:0]))
	if len(changed) > 0 {
		drop := make(map[string]struct{}, len(in.deleted))
		for _, endpointID := range in.deleted {
			drop[endpointID] = struct{}{}
		}
		changed = slices.DeleteFunc(changed, func(c undecodedValue) bool {
			_, ok := drop[c.endpointID]
			return ok
		})
	}
	return changed
}

type valueState int

const (
	valueSkipped valueState = iota
	valueUnchanged
	valueChanged
)

// checkValueLocked compares one value with the stored one and renews it if it
// is unchanged. A value is skipped if its endpoint is not set here or is over the
// limit of a sequenced key.
func (s *P2PSyncer) checkValueLocked(
	protocol int32,
	key fwkdl.StateKey,
	replica string,
	ks *keySpec,
	byEndpoint map[string]receivedEndpoint,
	endpointID string,
	raw []byte,
	now time.Time,
) (uint64, valueState) {
	// recordSent and receiveOnly create even an empty snapshot. Only Delete removes it.
	if _, ok := s.cache.Load(s.cacheKey(key, endpointID)); !ok {
		return 0, valueSkipped
	}
	ep := byEndpoint[endpointID]
	rawHash := xxhash.Sum64(raw)
	if existing := ep.byReplica[replica]; existing != nil && existing.seq == nil && existing.rawHash == rawHash && existing.rawLen == len(raw) {
		if now.After(existing.receivedAt) {
			existing.receivedAt = now
		}
		if now.After(ep.newestAt) {
			ep.newestAt = now
			byEndpoint[endpointID] = ep
		}
		return rawHash, valueUnchanged
	}
	if _, sequenced := ks.prototype.(fwkdl.SequencedValue); sequenced && s.deferNewEndpointLocked(protocol, key, byEndpoint, endpointID) {
		return 0, valueSkipped
	}
	return rawHash, valueChanged
}

// lockIdlePeer locks recvMu once no message from in's replica is decoding, so
// the messages of one replica apply in order. If it had to wait, it returns the
// record that Delete marked meanwhile; the caller removes it from s.receiving.
func (s *P2PSyncer) lockIdlePeer(in *fullMessage) (waited *receivingMessage) {
	s.recvMu.Lock()
	// Every decoding message is in s.receiving.
	if len(s.receiving) == 0 {
		return nil
	}
	for peer := s.peers[in.replica]; peer != nil && peer.decoding != nil; peer = s.peers[in.replica] {
		if waited == nil {
			waited = s.trackMessageLocked(in)
		}
		done := peer.decoding
		s.recvMu.Unlock()
		<-done
		s.recvMu.Lock()
	}
	return waited
}

func (s *P2PSyncer) trackMessageLocked(in *fullMessage) *receivingMessage {
	msg := &receivingMessage{started: time.Now(), in: *in}
	s.receiving[msg] = struct{}{}
	return msg
}

// finishDecodeLocked lets the next message from the peer proceed.
func (s *P2PSyncer) finishDecodeLocked(msg *receivingMessage) {
	close(msg.peer.decoding)
	msg.peer.decoding = nil
	delete(s.receiving, msg)
}

// acceptPeerStreamLocked checks stream ordering and maxPeers capacity under
// recvMu. It returns active=false when streamSeq is superseded, and
// accepted=false when the peer is dropped due to maxPeers.
func (s *P2PSyncer) acceptPeerStreamLocked(protocol int32, replica, pod string, streamSeq uint64, register bool, now time.Time) (accepted, active, registered bool) {
	if streamSeq > 0 {
		watermark := s.evictedStreamSeq
		if st := s.peerStreams[replica]; st != nil {
			watermark = st.active
		}
		if streamSeq < watermark {
			return false, false, false
		}
	}
	peer, ok := s.peers[replica]
	if !ok {
		if len(s.peers) >= maxPeers {
			s.countDrops(protocol, dropMaxPeers, 1)
			s.peerLimitLog.Do(func() {
				ctrl.LoggerFrom(s.ctx).Error(fmt.Errorf("more than %d peer replicas", maxPeers),
					"p2p-syncer: dropped a message", "pod", pod, "replica", replica)
			})
			return false, true, false
		}
		peer = &peerState{pod: pod}
		s.peers[replica] = peer
		s.newPeerLog.Do(func() {
			ctrl.LoggerFrom(s.ctx).Info("p2p-syncer: receiving from peer", "pod", pod, "replica", replica)
		})
	}
	if streamSeq > 0 {
		st := s.peerStreams[replica]
		if st == nil && register {
			st = &replicaStreamState{}
			s.peerStreams[replica] = st
		}
		if st != nil {
			st.active = streamSeq
			if register {
				st.open++
				registered = true
				s.removeUnidentifiedLocked(streamSeq)
			}
		}
	}
	peer.pod = pod
	if now.After(peer.heardAt) {
		peer.heardAt = now
	}
	return true, true, registered
}

func (s *P2PSyncer) beginInboundStream() uint64 {
	s.recvMu.Lock()
	defer s.recvMu.Unlock()
	seq := s.nextStreamSeq.Add(1)
	s.unidentifiedStreams = append(s.unidentifiedStreams, seq)
	return seq
}

func (s *P2PSyncer) endInboundStream(replica string, seq uint64) {
	if replica != "" {
		s.releaseStreamPeer(replica)
		return
	}
	s.recvMu.Lock()
	defer s.recvMu.Unlock()
	s.removeUnidentifiedLocked(seq)
}

func (s *P2PSyncer) hasOlderUnidentifiedLocked(seq uint64) bool {
	return len(s.unidentifiedStreams) > 0 && s.unidentifiedStreams[0] < seq
}

func (s *P2PSyncer) removeUnidentifiedLocked(seq uint64) {
	idx := slices.Index(s.unidentifiedStreams, seq)
	if idx < 0 {
		return
	}
	s.unidentifiedStreams = slices.Delete(s.unidentifiedStreams, idx, idx+1)
	if idx != 0 {
		return
	}
	for replica, st := range s.peerStreams {
		if st.open <= 0 && !s.hasOlderUnidentifiedLocked(st.active) {
			delete(s.peerStreams, replica)
		}
	}
}

func (s *P2PSyncer) releaseStreamPeer(replica string) {
	s.recvMu.Lock()
	defer s.recvMu.Unlock()
	st := s.peerStreams[replica]
	if st == nil {
		return
	}
	st.open--
	if st.open > 0 {
		return
	}
	if !s.hasOlderUnidentifiedLocked(st.active) {
		delete(s.peerStreams, replica)
		return
	}
	if len(s.peerStreams) <= maxRetainedStreams {
		return
	}
	// Evict the oldest closed stream so more recent handshakes can still
	// identify themselves without reconnecting.
	for id, candidate := range s.peerStreams {
		if candidate.open == 0 && candidate.active < st.active {
			replica, st = id, candidate
		}
	}
	s.evictedStreamSeq = max(s.evictedStreamSeq, st.active)
	delete(s.peerStreams, replica)
}

func (s *P2PSyncer) ensureReceivedLocked(key fwkdl.StateKey) map[string]receivedEndpoint {
	byEndpoint := s.received[key]
	if byEndpoint == nil {
		byEndpoint = make(map[string]receivedEndpoint)
		s.received[key] = byEndpoint
	}
	return byEndpoint
}

// deferNewEndpointLocked reports whether a sequenced key is full and holds
// nothing for endpointID. Eviction would not work for these keys: it would drop
// delete records that stop delayed pages from restoring removed state, and every
// refresh of an evicted window would request a repair from its base. The peer's
// next refresh is admitted once an endpoint expires or is deleted. recvMu must
// be held.
func (s *P2PSyncer) deferNewEndpointLocked(protocol int32, key fwkdl.StateKey, byEndpoint map[string]receivedEndpoint, endpointID string) bool {
	if len(byEndpoint) < s.maxEntriesPerKey {
		return false
	}
	if _, held := byEndpoint[endpointID]; held {
		return false
	}
	s.countDrops(protocol, dropEndpointLimit, 1)
	s.entryLimitLog.Do(func() {
		ctrl.LoggerFrom(s.ctx).Error(fmt.Errorf("already %d endpoints under one state key", s.maxEntriesPerKey),
			"p2p-syncer: deferred a new endpoint", "key", string(key), "endpoint", endpointID)
	})
	return true
}

// evictOverLimitLocked drops the endpoints closest to expiry once byEndpoint
// holds more than maxEntriesPerKey. All values under one key share a TTL, so
// the endpoint whose newest value arrived first expires first. Each pass also
// frees 1/16 of the limit, so that values arriving at the limit do not each
// scan the whole map. Sequenced keys never exceed the limit, so the evicted
// values hold no sequenced bytes to release. recvMu must be held.
func (s *P2PSyncer) evictOverLimitLocked(protocol int32, key fwkdl.StateKey, byEndpoint map[string]receivedEndpoint) {
	if len(byEndpoint) <= s.maxEntriesPerKey {
		return
	}
	type candidate struct {
		endpointID string
		newestAt   time.Time
	}
	free := s.maxEntriesPerKey / 16
	// A value that decodes makes its endpoint the newest, or fails and changes
	// nothing. Keep such an endpoint until then instead of evicting another one
	// for it. keep bounds how many, so that the key exceeds its limit by at most
	// one endpoint for each message that decodes.
	decoding := make(map[string]struct{})
	keep := free
	for msg := range s.receiving {
		if msg.peer == nil || msg.in.key != key {
			continue
		}
		keep++
		for i := range msg.changed {
			decoding[msg.changed[i].endpointID] = struct{}{}
		}
	}
	candidates := make([]candidate, 0, len(byEndpoint))
	for endpointID, ep := range byEndpoint {
		candidates = append(candidates, candidate{endpointID, ep.newestAt})
	}
	// The endpoint ID breaks ties between values from one message.
	slices.SortFunc(candidates, func(a, b candidate) int {
		return cmp.Or(a.newestAt.Compare(b.newestAt), strings.Compare(a.endpointID, b.endpointID))
	})
	evicted := slices.DeleteFunc(candidates[:len(candidates)-s.maxEntriesPerKey+free], func(c candidate) bool {
		if _, ok := decoding[c.endpointID]; !ok || keep == 0 {
			return false
		}
		keep--
		return true
	})
	if len(evicted) == 0 {
		return
	}
	for _, c := range evicted {
		delete(byEndpoint, c.endpointID)
		s.refreshAggregateLocked(key, c.endpointID)
	}
	s.countDrops(protocol, dropEndpointLimit, len(evicted))
	s.entryLimitLog.Do(func() {
		ctrl.LoggerFrom(s.ctx).Error(fmt.Errorf("more than %d endpoints under one state key", s.maxEntriesPerKey),
			"p2p-syncer: evicted peer values", "key", string(key), "evicted", len(evicted))
	})
}

// applyDeletesLocked drops the replica's values and appends to changed the
// endpoints whose aggregate the caller must refresh.
func (s *P2PSyncer) applyDeletesLocked(replica string, byEndpoint map[string]receivedEndpoint, deleted []string, now time.Time, changed []string) []string {
	for _, endpointID := range deleted {
		if s.applyDeleteLocked(replica, byEndpoint, endpointID, now) {
			changed = append(changed, endpointID)
		}
	}
	return changed
}

// applyDeleteLocked drops the replica's value for one endpoint and reports
// whether the caller must refresh its aggregate.
func (s *P2PSyncer) applyDeleteLocked(replica string, byEndpoint map[string]receivedEndpoint, endpointID string, now time.Time) bool {
	ep := byEndpoint[endpointID]
	rv, ok := ep.byReplica[replica]
	if !ok {
		return false
	}
	if rv.seq != nil {
		// Retain the deleted epoch until TTL expiry so delayed pages from
		// that epoch cannot restore removed state before a newer epoch.
		return !rv.seq.rejected && s.clearSequencedEpochLocked(replica, rv, now)
	}
	delete(ep.byReplica, replica)
	if len(ep.byReplica) == 0 {
		delete(byEndpoint, endpointID)
		return true
	}
	if !rv.receivedAt.Before(ep.newestAt) {
		ep.newestAt = time.Time{}
		for _, other := range ep.byReplica {
			if other.receivedAt.After(ep.newestAt) {
				ep.newestAt = other.receivedAt
			}
		}
		byEndpoint[endpointID] = ep
	}
	return true
}

func (s *P2PSyncer) refreshAggregatesLocked(key fwkdl.StateKey, endpointIDs []string) {
	slices.Sort(endpointIDs)
	for _, endpointID := range slices.Compact(endpointIDs) {
		s.refreshAggregateLocked(key, endpointID)
	}
}

// refreshAggregateLocked recomputes the peer aggregate for one endpoint from
// the decoded peer values, in replica order. recvMu must be held.
func (s *P2PSyncer) refreshAggregateLocked(key fwkdl.StateKey, endpointID string) {
	ks := s.specs[key]
	if ks == nil {
		return
	}
	cacheKey := s.cacheKey(key, endpointID)
	byReplica := s.received[key][endpointID].byReplica
	var entry *aggregateCacheEntry
	switch len(byReplica) {
	case 0:
	case 1:
		for _, rv := range byReplica {
			if rv.value != nil {
				box := struct {
					entry  aggregateCacheEntry
					inline [1]any
				}{inline: [1]any{rv.value}}
				box.entry.value = ks.aggregate(box.inline[:1:1])
				box.entry.peers = 1
				entry = &box.entry
			}
		}
	case 2:
		var r0, r1 string
		var v0, v1 any
		n := 0
		for replica, rv := range byReplica {
			if rv.value == nil {
				continue
			}
			if n == 0 {
				r0, v0 = replica, rv.value
			} else {
				r1, v1 = replica, rv.value
			}
			n++
		}
		switch n {
		case 1:
			box := struct {
				entry  aggregateCacheEntry
				inline [1]any
			}{inline: [1]any{v0}}
			box.entry.value = ks.aggregate(box.inline[:1:1])
			box.entry.peers = 1
			entry = &box.entry
		case 2:
			if r1 < r0 {
				v0, v1 = v1, v0
			}
			box := struct {
				entry  aggregateCacheEntry
				inline [2]any
			}{inline: [2]any{v0, v1}}
			box.entry.value = ks.aggregate(box.inline[:2:2])
			box.entry.peers = 2
			entry = &box.entry
		}
	default:
		replicas := s.aggReplicas[:0]
		for replica, rv := range byReplica {
			if rv.value != nil {
				replicas = append(replicas, replica)
			}
		}
		switch len(replicas) {
		case 1:
			box := struct {
				entry  aggregateCacheEntry
				inline [1]any
			}{inline: [1]any{byReplica[replicas[0]].value}}
			box.entry.value = ks.aggregate(box.inline[:1:1])
			box.entry.peers = 1
			entry = &box.entry
		case 2:
			v0, v1 := byReplica[replicas[0]].value, byReplica[replicas[1]].value
			if replicas[1] < replicas[0] {
				v0, v1 = v1, v0
			}
			box := struct {
				entry  aggregateCacheEntry
				inline [2]any
			}{inline: [2]any{v0, v1}}
			box.entry.value = ks.aggregate(box.inline[:2:2])
			box.entry.peers = 2
			entry = &box.entry
		default:
			if len(replicas) > 2 {
				slices.Sort(replicas)
				values := make([]any, len(replicas))
				for i, replica := range replicas {
					values[i] = byReplica[replica].value
				}
				entry = &aggregateCacheEntry{
					value: ks.aggregate(values[:len(values):len(values)]),
					peers: len(values),
				}
			}
		}
		clear(replicas)
		s.aggReplicas = replicas[:0]
	}
	var slot *aggregateCacheSlot
	if cached, ok := s.cache.Load(cacheKey); ok {
		slot = cached.(*aggregateCacheSlot)
	} else {
		slot = s.ensureCacheSlot(cacheKey)
	}
	if entry == nil {
		if slot.entry.Load().peers == 0 {
			return
		}
		s.version++
		slot.entry.Store(&aggregateCacheEntry{version: s.version})
		return
	}
	s.version++
	entry.version = s.version
	slot.entry.Store(entry)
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
			s.sendHeartbeatsDue(now)
			if s.protocolVersion == protocolVersionV2 {
				s.schedule(now)
			}
		}
	}
}

// Each value expires independently of peer heartbeats. A silent peer must
// keep its slot while any of its values count toward the aggregate.
func (s *P2PSyncer) expire(now time.Time) {
	s.recvMu.Lock()
	defer s.recvMu.Unlock()
	var retained map[string]struct{}
	for key, byEndpoint := range s.received {
		ttl := s.specs[key].ttl
		for endpointID, ep := range byEndpoint {
			expired := false
			for replica, rv := range ep.byReplica {
				age := now.Sub(rv.receivedAt)
				// A waiting delete still needs the epoch of this value, but steady decodes must not keep it forever.
				if peer := s.peers[replica]; rv.seq != nil && age <= ttl+s.stateTTL && peer != nil && peer.decoding != nil {
					continue
				}
				if age > ttl {
					s.releaseSequencedBytesLocked(replica, rv)
					if rv.value != nil {
						expired = true
					}
					delete(ep.byReplica, replica)
				} else if age > s.stateTTL && rv.value != nil {
					if retained == nil {
						retained = make(map[string]struct{})
					}
					retained[replica] = struct{}{}
				}
			}
			if len(ep.byReplica) == 0 {
				delete(byEndpoint, endpointID)
			}
			if expired {
				s.refreshAggregateLocked(key, endpointID)
			}
		}
	}
	for replica, peer := range s.peers {
		if _, keep := retained[replica]; !keep && peer.decoding == nil && now.Sub(peer.heardAt) > s.stateTTL {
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
	// Read before Peers, so that the first count covers the whole first peer set.
	discovered := false
	select {
	case <-(*source).Ready():
		discovered = true
	default:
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
	if discovered {
		s.activeReplicas.Store(int64(len(desired)) + 1)
	}

	s.linksMu.Lock()
	defer s.linksMu.Unlock()
	// close cancels ctx before it empties the links under linksMu, so a link
	// dialed after this check would never be closed.
	select {
	case <-s.ctx.Done():
		return
	case <-s.leaving:
		return
	default:
	}
	changed := false
	var opened []*peerLink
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
			opened = append(opened, link)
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
	// A sender starts only once linkList holds its link, so a value recorded
	// after the link's initial sync is also queued for it.
	for _, link := range opened {
		ctx, cancel := context.WithCancel(s.ctx)
		link.cancel = cancel
		go s.send(ctx, link)
	}
}

// dial opens a client connection to one peer; reconcileLinks starts the
// link's sender. gRPC redials a lost connection by itself, and keepalive
// closes one that no longer delivers, as after a network partition.
func (s *P2PSyncer) dial(id types.NamespacedName, address string, now time.Time) (*peerLink, error) {
	creds := insecure.NewCredentials()
	if s.tls != nil {
		creds = s.tls.clientCredentials(id)
	}
	conn, err := grpc.NewClient(address,
		grpc.WithTransportCredentials(creds),
		grpc.WithDefaultCallOptions(
			grpc.MaxCallSendMsgSize(maxV2MessageBytes),
			grpc.MaxCallRecvMsgSize(maxV2MessageBytes),
		),
		grpc.WithStreamInterceptor(s.countSends),
		grpc.WithKeepaliveParams(keepalive.ClientParameters{Time: keepaliveTime, Timeout: keepaliveTimeout, PermitWithoutStream: true}),
		grpc.WithConnectParams(grpc.ConnectParams{
			Backoff:           backoff.Config{BaseDelay: 50 * time.Millisecond, Multiplier: 1.6, Jitter: 0.2, MaxDelay: redialMaxDelay},
			MinConnectTimeout: dialTimeout,
		}),
	)
	if err != nil {
		return nil, err
	}
	link := &peerLink{
		id:            id,
		address:       address,
		conn:          conn,
		v2FallbackLog: rate.Sometimes{Interval: errorLogPeriod},
		done:          make(chan struct{}),
	}
	if s.protocolVersion == protocolVersionV2 {
		link.setProtocol(linkProtocolV2)
	} else {
		link.setProtocol(linkProtocolV1)
	}
	link.v2MaxFrame.Store(maxV2MessageBytes)
	link.downSince.Store(now.UnixNano())
	return link, nil
}

func (s *P2PSyncer) isLeaving() bool {
	select {
	case <-s.leaving:
		return true
	default:
		return false
	}
}

// send keeps one stream open to the link's peer. Each stream starts with
// syncLink and then writes the link's queue.
func (s *P2PSyncer) send(ctx context.Context, link *peerLink) {
	defer close(link.done)
	for ctx.Err() == nil && !s.isLeaving() {
		if err := s.runPeerStream(ctx, link); err != nil && ctx.Err() == nil {
			ctrl.LoggerFrom(s.ctx).Info("p2p-syncer: peer link lost", "peer", link.id.String(), "error", err.Error())
			select {
			case <-ctx.Done():
			case <-s.leaving:
				return
			case <-time.After(redialMaxDelay):
			}
		}
	}
}

// stream opens one stream, waiting until the connection is ready, and writes
// to it until it fails. The peer never replies, so RecvMsg returns only when
// the stream ends, which ends a stream that has nothing to send.
func (s *P2PSyncer) stream(ctx context.Context, link *peerLink, q *linkQueue) error {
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
	ctrl.LoggerFrom(s.ctx).Info("p2p-syncer: peer link connected", "peer", link.id.String())
	defer func() { link.downSince.Store(time.Now().UnixNano()) }()
	if err := s.syncLink(stream, link); err != nil {
		return err
	}
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case err := <-ended:
			return fmt.Errorf("stream ended: %w", err)
		case frame := <-q.ch:
			q.bytes.Add(-int64(len(frame.data)))
			if err := stream.SendMsg(frame.data); err != nil {
				return err
			}
		}
	}
}

func (s *P2PSyncer) syncLink(stream grpc.ClientStream, link *peerLink) error {
	q := link.queue.Load()
	if q.protocol == linkProtocolV2 && s.isLeaving() {
		return nil
	}
	if s.metricsEnabled {
		resends.WithLabelValues(protocolLabels[q.protocol]).Inc()
	}
	now := time.Now()
	var deletes [][]byte
	snapshot := make(map[fwkdl.StateKey]map[string][]byte)
	s.recvMu.Lock()
	s.sendMu.Lock()
	// Drain before reading sent: a value recorded after the read is queued
	// after the drain, so the stream sends it after the sync.
drain:
	for range cap(q.ch) {
		select {
		case frame := <-q.ch:
			q.bytes.Add(-int64(len(frame.data)))
			if q.protocol == linkProtocolV2 && bytes.Equal(frame.data, v2HeartbeatFrame) {
				q.hbQueued.Store(false)
			}
			if frame.deletes {
				deletes = append(deletes, frame.data)
			}
		default:
			break drain
		}
	}
	var replay []*transfer
	limit := cmp.Or(int(link.v2MaxFrame.Load()), maxV2MessageBytes)
	for key, sent := range s.sent {
		if s.seqSent[key] != nil && link.v2Cap.Load() == v2CapSequenced {
			continue
		}
		ttl := s.stateTTL
		if ks := s.specs[key]; ks != nil && ks.ttl > ttl {
			ttl = ks.ttl
		}
		var values map[string][]byte
		for endpointID, sv := range sent {
			// data is nil for a sequenced window that fits no snapshot frame.
			if sv.data == nil || now.Sub(sv.sentAt) >= ttl {
				continue
			}
			if q.protocol == linkProtocolV2 {
				if v2SnapshotFrameSize(v2SnapshotBaseSize(string(key))+v2EndpointValueEntrySize(endpointID, sv.data)) <= limit {
					replay = append(replay, &transfer{id: s.cacheKey(key, endpointID), payload: sv.data, priority: isPriorityStateKey(key)})
				}
				continue
			}
			if values == nil {
				values = make(map[string][]byte, len(sent))
			}
			values[endpointID] = sv.data
		}
		if values != nil {
			snapshot[key] = values
		}
	}
	// Queue the replay under sendMu so a newer publication replaces it.
	if q.protocol == linkProtocolV2 {
		s.outbound.mu.Lock()
		q.discardGrants(&s.outbound)
		// Replay and later renewals must follow all surviving removals.
		for _, job := range q.prio.entries[q.prio.head:] {
			if job != nil && !job.protected {
				q.protect(job)
			}
		}
		for _, j := range replay {
			q.offer(j, false)
		}
		q.opening = false
		s.outbound.mu.Unlock()
	}
	s.sendMu.Unlock()
	s.recvMu.Unlock()

	if q.protocol == linkProtocolV2 {
		return nil
	}
	for i, msg := range deletes {
		if err := stream.SendMsg(msg); err != nil {
			// Keep the unsent Deletes for the next stream's sync.
			for _, msg := range deletes[i:] {
				s.enqueueFrameToLink(link, q, maxQueuedBytes, queuedFrame{data: msg, deletes: true})
			}
			return err
		}
	}

	// Send each message before encoding the next, so links that reconnect
	// together do not each hold a full copy of the state. A value that does not
	// fit this peer's message limit is skipped, as it was when it was queued.
	failures := make(map[string]error)
	for key, values := range snapshot {
		if err := s.encodeValues(key, values, failures, func(msg []byte) error {
			return stream.SendMsg(msg)
		}); err != nil {
			return err
		}
	}
	return nil
}

// close ends the link without waiting for its connection, because it runs in the
// maintenance loop. gRPC can take 5s to close one whose peer is unreachable.
func (l *peerLink) close() {
	l.cancel()
	go func() { _ = l.conn.Close() }()
}

// Close asks connected v2 senders to withdraw this replica before shutdown.
// A blocked send cannot hold up other links or outlive the shutdown budget.
func (s *P2PSyncer) Close(ctx context.Context) {
	defer s.stop()
	s.leaveOnce.Do(func() { close(s.leaving) })
	for _, link := range *s.linkList.Load() {
		if link.downSince.Load() != 0 || link.protocol() != linkProtocolV2 {
			continue
		}
		select {
		case <-link.done:
		case <-ctx.Done():
			return
		}
	}
}

// close stops the syncer. It runs when the context passed to newP2PSyncer
// ends.
func (s *P2PSyncer) close() {
	s.closeOnce.Do(func() {
		// startMu orders close after a Start that already passed its context check.
		s.startMu.Lock()
		defer s.startMu.Unlock()
		if s.metricsEnabled {
			seqStateCollector.unregister(s)
		}
		s.stop()
		if s.tls != nil {
			s.tls.stop()
		}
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

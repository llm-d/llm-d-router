// Copyright 2025 The llm-d Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package kvevents //nolint:testpackage // verifies the shared subscriber and consumer list

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	miniredisserver "github.com/alicebob/miniredis/v2/server"
	"github.com/go-zeromq/zmq4"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	events "github.com/llm-d/llm-d-router/pkg/kvevents"
)

type recordingRegistrar struct{ registrations []fwkdl.PendingRegistration }

func (r *recordingRegistrar) Register(p fwkdl.PendingRegistration) error {
	r.registrations = append(r.registrations, p)
	return nil
}

func TestSourceRegistersForEndpointEvents(t *testing.T) {
	s := &Source{typedName: plugin.TypedName{Type: PluginType, Name: "events"}}
	r := &recordingRegistrar{}
	require.NoError(t, s.RegisterDependencies(r))
	require.Len(t, r.registrations, 1)
	registration := r.registrations[0]
	require.Equal(t, s.typedName, registration.Owner)
	require.Equal(t, sourcenotifications.EndpointNotificationSourceType, registration.SourceType)
	require.Same(t, s, registration.Extractor)
	require.NotNil(t, registration.DefaultSource)
}

func TestSourceEngineType(t *testing.T) {
	require.Equal(t, events.EngineTypeVLLM, (&Source{}).EngineType())
	require.Equal(t, events.EngineTypeVLLM, (&Source{config: &events.Config{}}).EngineType())
	require.Equal(t, events.EngineTypeSGLang, (&Source{config: &events.Config{EngineType: events.EngineTypeSGLang}}).EngineType())
}

func TestSourceStampSessionID(t *testing.T) {
	cases := map[string]struct {
		raw        string
		wantEngine string
		wantStamp  bool
	}{
		"vllm_default":         {raw: ``, wantEngine: events.EngineTypeVLLM, wantStamp: true},
		"vllm_explicit_true":   {raw: `{"engineType":"vllm","stampSessionID":true}`, wantEngine: events.EngineTypeVLLM, wantStamp: true},
		"vllm_explicit_false":  {raw: `{"engineType":"vllm","stampSessionID":false}`, wantEngine: events.EngineTypeVLLM, wantStamp: false},
		"sglang_default":       {raw: `{"engineType":"sglang"}`, wantEngine: events.EngineTypeSGLang, wantStamp: false},
		"sglang_explicit_true": {raw: `{"engineType":"sglang","stampSessionID":true}`, wantEngine: events.EngineTypeSGLang, wantStamp: true},
		"sglang_explicit_false": {
			raw: `{"engineType":"sglang","stampSessionID":false}`, wantEngine: events.EngineTypeSGLang, wantStamp: false,
		},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			handle := plugin.NewEppHandle(ctx, nil)
			var decoder *json.Decoder
			if tc.raw != "" {
				decoder = plugin.StrictDecoder(json.RawMessage(tc.raw))
			}
			inst, err := Factory("events", decoder, handle)
			require.NoError(t, err)
			src, ok := inst.(*Source)
			require.True(t, ok)
			require.Equal(t, tc.wantEngine, src.EngineType())
			require.Equal(t, tc.wantStamp, src.StampSessionID())
		})
	}
}

func TestSourceFactoryRejectsUnknownField(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	_, err := Factory("events", plugin.StrictDecoder(json.RawMessage(`{"unknownField":true}`)), plugin.NewEppHandle(ctx, nil))
	require.ErrorContains(t, err, "unknown field")
}

func TestSourceWithStampSessionIDOption(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	cfg := events.DefaultConfig()
	cfg.EngineType = events.EngineTypeSGLang
	defaultSrc, err := New(ctx, "default-sglang", cfg)
	require.NoError(t, err)
	require.False(t, defaultSrc.StampSessionID())

	enabledSrc, err := New(ctx, "enabled-sglang", cfg, WithStampSessionID(true))
	require.NoError(t, err)
	require.True(t, enabledSrc.StampSessionID())
}

type recordingConsumer struct {
	name       string
	mu         sync.Mutex
	operations []string
	sequences  []uint64
	err        error
	resetErr   error
	panics     bool
}

func (r *recordingConsumer) TypedName() plugin.TypedName {
	return plugin.TypedName{Type: r.name, Name: r.name}
}
func (r *recordingConsumer) ProcessEvents(_ context.Context, source events.EventSource, _ events.EventBatch) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.operations = append(r.operations, "batch:"+source.Endpoint)
	r.sequences = append(r.sequences, source.Sequence)
	if r.panics {
		panic("consumer failure")
	}
	return r.err
}
func (r *recordingConsumer) Reset(_ context.Context, source events.EventSource) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.operations = append(r.operations, "reset:"+source.Endpoint)
	return r.resetErr
}
func (r *recordingConsumer) resets() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	resets := 0
	for _, operation := range r.operations {
		if strings.HasPrefix(operation, "reset:") {
			resets++
		}
	}
	return resets
}
func (r *recordingConsumer) lastSequence() uint64 {
	r.mu.Lock()
	defer r.mu.Unlock()
	if len(r.sequences) == 0 {
		return 0
	}
	return r.sequences[len(r.sequences)-1]
}

func TestSourceIsolatesConsumerFailures(t *testing.T) {
	for _, panics := range []bool{false, true} {
		t.Run(strconv.FormatBool(panics), func(t *testing.T) {
			bad := &recordingConsumer{name: "bad", err: errors.New("failed"), panics: panics}
			good := &recordingConsumer{name: "good"}
			s := &Source{consumers: []consumer{{owner: bad.TypedName(), EventConsumer: bad}, {owner: good.TypedName(), EventConsumer: good}}, requestResync: func(string) {}}
			source := events.EventSource{Endpoint: "engine:8000", Sequence: 2}
			require.NoError(t, s.ProcessEvents(t.Context(), source, events.EventBatch{}))
			require.Equal(t, []string{"batch:engine:8000", "reset:engine:8000"}, bad.operations)
			require.Equal(t, []string{"batch:engine:8000"}, good.operations)
			require.NoError(t, s.Reset(t.Context(), source))
			require.Equal(t, []string{"batch:engine:8000", "reset:engine:8000"}, good.operations)
		})
	}
}

func TestSourceResyncReachesOnlyTheFailedConsumer(t *testing.T) {
	bad := &recordingConsumer{name: "bad", err: errors.New("failed")}
	good := &recordingConsumer{name: "good"}
	s := &Source{consumers: []consumer{{owner: bad.TypedName(), EventConsumer: bad}, {owner: good.TypedName(), EventConsumer: good}}, requestResync: func(string) {}}
	ctx := t.Context()
	at := func(seq uint64, resync bool) events.EventSource {
		return events.EventSource{Endpoint: "engine:8000", Sequence: seq, Resync: resync}
	}
	require.NoError(t, s.ProcessEvents(ctx, at(2, false), events.EventBatch{}))
	bad.err = nil
	bad.operations, good.operations, bad.sequences, good.sequences = nil, nil, nil, nil

	// The rebuild covers the stream up to sequence 4.
	require.NoError(t, s.Reset(ctx, at(4, true)))
	require.NoError(t, s.ProcessEvents(ctx, at(0, true), events.EventBatch{}))
	require.Equal(t, []string{"reset:engine:8000", "batch:engine:8000"}, bad.operations)
	require.Empty(t, good.operations, "a resync leaves the other consumers' state alone")

	for _, seq := range []uint64{3, 4, 5} {
		require.NoError(t, s.ProcessEvents(ctx, at(seq, false), events.EventBatch{}))
	}
	require.Equal(t, []uint64{0, 5}, bad.sequences, "the resynced consumer skips batches the rebuild covers")
	require.Equal(t, []uint64{3, 4, 5}, good.sequences)

	// A later resync without a failure resets no consumer.
	require.NoError(t, s.Reset(ctx, at(6, true)))
	require.Equal(t, []string{"reset:engine:8000", "batch:engine:8000", "batch:engine:8000"}, bad.operations)
	require.NoError(t, s.Reset(ctx, at(0, false)))
	require.Equal(t, "reset:engine:8000", good.operations[len(good.operations)-1])
}

func TestSourceResyncRecovery(t *testing.T) {
	ctx := t.Context()
	at := func(seq uint64, resync bool) events.EventSource {
		return events.EventSource{Endpoint: "engine:8000", Sequence: seq, Resync: resync}
	}
	// setup returns a source whose first consumer failed on sequence 2 and
	// waits for a resync.
	setup := func(t *testing.T) (*Source, *recordingConsumer, *recordingConsumer) {
		bad := &recordingConsumer{name: "bad", err: errors.New("failed")}
		other := &recordingConsumer{name: "other"}
		s := &Source{consumers: []consumer{{owner: bad.TypedName(), EventConsumer: bad}, {owner: other.TypedName(), EventConsumer: other}}, requestResync: func(string) {}}
		require.NoError(t, s.ProcessEvents(ctx, at(2, false), events.EventBatch{}))
		bad.err = nil
		bad.operations, other.operations, bad.sequences, other.sequences = nil, nil, nil, nil
		return s, bad, other
	}
	batch, reset := "batch:engine:8000", "reset:engine:8000"

	t.Run("a second resync leaves a recovered consumer alone", func(t *testing.T) {
		s, bad, other := setup(t)
		// The rebuild covers the stream up to sequence 6.
		require.NoError(t, s.Reset(ctx, at(6, true)))
		require.NoError(t, s.ProcessEvents(ctx, at(0, true), events.EventBatch{}))
		other.err = errors.New("failed")
		require.NoError(t, s.ProcessEvents(ctx, at(5, false), events.EventBatch{}))
		other.err = nil
		bad.operations, bad.sequences = nil, nil

		require.NoError(t, s.Reset(ctx, at(8, true)))
		require.NoError(t, s.ProcessEvents(ctx, at(0, true), events.EventBatch{}))
		require.Empty(t, bad.operations, "the recovered consumer is neither reset nor rebuilt again")
		for _, seq := range []uint64{6, 7, 8, 9} {
			require.NoError(t, s.ProcessEvents(ctx, at(seq, false), events.EventBatch{}))
		}
		require.Equal(t, []uint64{7, 8, 9}, bad.sequences, "each consumer skips up to its own rebuild")
		require.Equal(t, []uint64{5, 0, 9}, other.sequences)
	})

	t.Run("failed_reset_waits_for_next_resync", func(t *testing.T) {
		s, bad, other := setup(t)
		var requests []string
		s.requestResync = func(endpoint string) { requests = append(requests, endpoint) }
		bad.resetErr = errors.New("refused")
		require.ErrorIs(t, s.Reset(ctx, at(4, true)), bad.resetErr)
		// Without a request, the subscriber would load no further snapshot.
		require.Equal(t, []string{"engine:8000"}, requests)
		bad.resetErr = nil
		require.NoError(t, s.ProcessEvents(ctx, at(0, true), events.EventBatch{}))
		require.NoError(t, s.Reset(ctx, at(6, true)))
		require.NoError(t, s.ProcessEvents(ctx, at(0, true), events.EventBatch{}))
		require.Equal(t, []string{reset, batch, reset, batch}, bad.operations)
		require.Empty(t, other.operations)
		require.NoError(t, s.Reset(ctx, at(8, true)))
		require.Len(t, bad.operations, 4, "a consumer that was reset waits for no further resync")
		require.Len(t, requests, 1, "a reset that succeeded requests no resync")
	})

	t.Run("a consumer that fails during a resync waits for the next one", func(t *testing.T) {
		s, bad, _ := setup(t)
		require.NoError(t, s.Reset(ctx, at(4, true)))
		bad.err = errors.New("failed")
		require.NoError(t, s.ProcessEvents(ctx, at(1, true), events.EventBatch{}))
		bad.err = nil
		require.NoError(t, s.ProcessEvents(ctx, at(2, true), events.EventBatch{}))
		require.Equal(t, []string{reset, batch, reset}, bad.operations, "later rebuilt batches skip the failed consumer")
		require.NoError(t, s.ProcessEvents(ctx, at(3, false), events.EventBatch{}))
		require.Equal(t, []uint64{1, 3}, bad.sequences, "the failed consumer follows the shared stream until the next resync")

		require.NoError(t, s.Reset(ctx, at(5, true)))
		require.NoError(t, s.ProcessEvents(ctx, at(1, true), events.EventBatch{}))
		require.Equal(t, []string{reset, batch, reset, batch, reset, batch}, bad.operations)
	})
}

func TestSourceSharesOneSubscriber(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	pub := zmq4.NewPub(ctx)
	require.NoError(t, pub.Listen("tcp://127.0.0.1:0"))
	defer pub.Close()
	_, port, err := net.SplitHostPort(pub.Addr().String())
	require.NoError(t, err)
	socketPort, err := strconv.Atoi(port)
	require.NoError(t, err)
	cfg := events.DefaultConfig()
	cfg.PodDiscoveryConfig.PodLabelSelector = ""
	cfg.PodDiscoveryConfig.SocketPort = socketPort
	s, err := New(ctx, "events", cfg)
	require.NoError(t, err)
	a, b := &recordingConsumer{name: "cache"}, &recordingConsumer{name: "sessions"}
	require.NoError(t, s.AddConsumer(a.TypedName(), a))
	require.NoError(t, s.AddConsumer(b.TypedName(), b))
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Name: "engine"}, Address: "127.0.0.1", Port: "8000"}, nil)
	event := fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}
	for range 2 {
		require.NoError(t, s.Extract(ctx, event))
	}
	pods, _ := s.subscribers.GetActiveSubscribers()
	require.Len(t, pods, 1)
	late := &recordingConsumer{name: "late"}
	require.ErrorContains(t, s.AddConsumer(late.TypedName(), late), "after endpoint discovery started")
	payload, err := msgpack.Marshal([]any{1.0, []any{[]any{string(events.EventTypeAllBlocksCleared)}}, nil})
	require.NoError(t, err)
	var seq uint64
	require.Eventually(t, func() bool {
		seq++
		frame := make([]byte, 8)
		binary.BigEndian.PutUint64(frame, seq)
		require.NoError(t, pub.Send(zmq4.NewMsgFrom([]byte("kv@wire:8000@model"), frame, payload)))
		return a.lastSequence() > 0 && a.lastSequence() == b.lastSequence()
	}, 5*time.Second, 20*time.Millisecond)
	err = s.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: ep})
	require.NoError(t, err)
	pods, _ = s.subscribers.GetActiveSubscribers()
	require.Empty(t, pods)
	require.Eventually(t, func() bool {
		a.mu.Lock()
		defer a.mu.Unlock()
		b.mu.Lock()
		defer b.mu.Unlock()
		return a.operations[len(a.operations)-1] == "reset:127.0.0.1:8000" && b.operations[len(b.operations)-1] == "reset:127.0.0.1:8000"
	}, time.Second, time.Millisecond)
}

func TestNewRejectsNonPositiveSocketPort(t *testing.T) {
	for _, port := range []int{0, -1} {
		cfg := events.DefaultConfig()
		cfg.PodDiscoveryConfig.SocketPort = port
		_, err := New(t.Context(), "events", cfg)
		require.ErrorContains(t, err, "socketPort must be positive")
	}
}

// A config that still sets the deprecated replaySocketPort is accepted, and
// the subscriber never sends a request to that port.
func TestSourceIgnoresReplaySocketPort(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	replay := zmq4.NewRouter(ctx)
	require.NoError(t, replay.Listen("tcp://127.0.0.1:0"))
	defer replay.Close()
	replayRequests := make(chan zmq4.Msg, 1)
	go func() {
		if msg, err := replay.Recv(); err == nil {
			replayRequests <- msg
		}
	}()
	pub := zmq4.NewPub(ctx)
	require.NoError(t, pub.Listen("tcp://127.0.0.1:0"))
	defer pub.Close()

	cfg := events.DefaultConfig()
	cfg.PodDiscoveryConfig.PodLabelSelector = ""
	cfg.PodDiscoveryConfig.SocketPort = listenPort(t, pub.Addr())
	cfg.PodDiscoveryConfig.ReplaySocketPort = listenPort(t, replay.Addr()) //nolint:staticcheck // SA1019: exercising the deprecated field on purpose.
	s, err := New(ctx, "events", cfg)
	require.NoError(t, err)
	rec := &recordingConsumer{name: "cache"}
	require.NoError(t, s.AddConsumer(rec.TypedName(), rec))
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID: types.NamespacedName{Name: "engine"}, Address: "127.0.0.1", Port: "8000",
	}, nil)
	require.NoError(t, s.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))

	payload, err := msgpack.Marshal([]any{1.0, []any{[]any{string(events.EventTypeAllBlocksCleared)}}, nil})
	require.NoError(t, err)
	var seq uint64
	require.Eventually(t, func() bool {
		seq++
		frame := make([]byte, 8)
		binary.BigEndian.PutUint64(frame, seq)
		if err := pub.Send(zmq4.NewMsgFrom([]byte("kv@wire:8000@model"), frame, payload)); err != nil {
			return false
		}
		return rec.lastSequence() > 0
	}, 5*time.Second, 20*time.Millisecond)

	select {
	case msg := <-replayRequests:
		t.Fatalf("subscriber sent a request to the replay port: %v", msg)
	default:
	}
}

func listenPort(t *testing.T, addr net.Addr) int {
	t.Helper()
	_, portStr, err := net.SplitHostPort(addr.String())
	require.NoError(t, err)
	port, err := strconv.Atoi(portStr)
	require.NoError(t, err)
	return port
}

func TestExtractDoesNotWaitForConsumers(t *testing.T) {
	s := &Source{subscribers: events.NewSubscriberManager(nil)}
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{}, nil)
	event := fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}
	err := s.Extract(t.Context(), event)
	require.NoError(t, err)
	// A consumer processing a batch holds the read lock.
	s.mu.RLock()
	defer s.mu.RUnlock()
	done := make(chan struct{})
	go func() {
		defer close(done)
		_ = s.Extract(t.Context(), event)
	}()
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("endpoint notification waited for a consumer")
	}
}

func TestSourceDumpsSubscribersAndConsumers(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	cfg := events.DefaultConfig()
	cfg.PodDiscoveryConfig.PodLabelSelector = ""
	s, err := New(ctx, "events", cfg)
	require.NoError(t, err)
	cache := &recordingConsumer{name: "cache"}
	require.NoError(t, s.AddConsumer(cache.TypedName(), cache))
	for _, name := range []string{"engine-b", "engine-a"} {
		ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Name: name}, Address: "127.0.0.1", Port: "8000"}, nil)
		err := s.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep})
		require.NoError(t, err)
	}
	raw, err := s.DumpState()
	require.NoError(t, err)
	var state sourceState
	require.NoError(t, json.Unmarshal(raw, &state))
	require.Equal(t, sourceState{
		Subscribers: []string{"/engine-a", "/engine-b"}, TotalSubscribers: 2,
		MaxSubscribers: maxDumpSubscribers, Consumers: []string{"cache/cache"},
	}, state)
}

func TestSourceResyncsEndpointAfterConsumerFailure(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	listen := func(sock zmq4.Socket) int {
		require.NoError(t, sock.Listen("tcp://127.0.0.1:0"))
		_, port, err := net.SplitHostPort(sock.Addr().String())
		require.NoError(t, err)
		n, err := strconv.Atoi(port)
		require.NoError(t, err)
		return n
	}
	pub, rep := zmq4.NewPub(ctx), zmq4.NewRep(ctx)
	defer pub.Close()
	defer rep.Close()
	cfg := events.DefaultConfig()
	cfg.PodDiscoveryConfig.PodLabelSelector = ""
	cfg.PodDiscoveryConfig.SocketPort = listen(pub)
	cfg.PodDiscoveryConfig.SnapshotSocketPort = listen(rep)

	// The snapshot is empty and cut at the latest published sequence.
	var seq atomic.Uint64
	var snapshots atomic.Int32
	go func() {
		for {
			if _, err := rep.Recv(); err != nil {
				return
			}
			snapshots.Add(1)
			cut := make([]byte, 8)
			binary.BigEndian.PutUint64(cut, seq.Load())
			if err := rep.Send(zmq4.NewMsgFrom(cut, make([]byte, 16))); err != nil {
				return
			}
		}
	}()

	s, err := New(ctx, "events", cfg)
	require.NoError(t, err)
	bad, good := &recordingConsumer{name: "bad"}, &recordingConsumer{name: "good"}
	require.NoError(t, s.AddConsumer(bad.TypedName(), bad))
	require.NoError(t, s.AddConsumer(good.TypedName(), good))
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Name: "engine"}, Address: "127.0.0.1", Port: "8000"}, nil)
	err = s.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep})
	require.NoError(t, err)

	payload, err := msgpack.Marshal([]any{1.0, []any{[]any{string(events.EventTypeAllBlocksCleared)}}, nil})
	require.NoError(t, err)
	send := func() {
		frame := make([]byte, 8)
		binary.BigEndian.PutUint64(frame, seq.Add(1))
		require.NoError(t, pub.Send(zmq4.NewMsgFrom([]byte("kv@wire:8000@model"), frame, payload)))
	}
	require.Eventually(t, func() bool { send(); return good.lastSequence() > 0 }, 5*time.Second, 20*time.Millisecond)
	require.Equal(t, int32(1), snapshots.Load())

	bad.mu.Lock()
	bad.err = errors.New("failed")
	bad.mu.Unlock()
	require.Eventually(t, func() bool { send(); return snapshots.Load() == 2 }, 5*time.Second, 20*time.Millisecond)
	bad.mu.Lock()
	bad.err = nil
	bad.mu.Unlock()
	// Both consumers continue from the rebuilt endpoint state.
	resumeFrom := seq.Load()
	require.Eventually(t, func() bool {
		send()
		return bad.lastSequence() > resumeFrom && bad.lastSequence() == good.lastSequence()
	}, 5*time.Second, 20*time.Millisecond)
	require.Equal(t, int32(2), snapshots.Load())
}

// A reset that fails when the first snapshot loads asks for a second snapshot.
func TestSourceResyncsEndpointAfterFailedReset(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	pub, rep := zmq4.NewPub(ctx), zmq4.NewRep(ctx)
	defer pub.Close()
	defer rep.Close()
	require.NoError(t, pub.Listen("tcp://127.0.0.1:0"))
	require.NoError(t, rep.Listen("tcp://127.0.0.1:0"))
	cfg := events.DefaultConfig()
	cfg.PodDiscoveryConfig.PodLabelSelector = ""
	cfg.PodDiscoveryConfig.SocketPort = listenPort(t, pub.Addr())
	cfg.PodDiscoveryConfig.SnapshotSocketPort = listenPort(t, rep.Addr())
	var seq atomic.Uint64
	var snapshots atomic.Int32
	go func() {
		for {
			if _, err := rep.Recv(); err != nil {
				return
			}
			snapshots.Add(1)
			cut := make([]byte, 8)
			binary.BigEndian.PutUint64(cut, seq.Load())
			if err := rep.Send(zmq4.NewMsgFrom(cut, make([]byte, 16))); err != nil {
				return
			}
		}
	}()

	s, err := New(ctx, "events", cfg)
	require.NoError(t, err)
	index, other := &recordingConsumer{name: "index", resetErr: errors.New("refused")}, &recordingConsumer{name: "other"}
	require.NoError(t, s.AddConsumer(index.TypedName(), index))
	require.NoError(t, s.AddConsumer(other.TypedName(), other))
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Name: "engine"}, Address: "127.0.0.1", Port: "8000"}, nil)
	require.NoError(t, s.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
	payload, err := msgpack.Marshal([]any{1.0, []any{}, nil})
	require.NoError(t, err)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		frame := make([]byte, 8)
		binary.BigEndian.PutUint64(frame, seq.Add(1))
		require.NoError(c, pub.Send(zmq4.NewMsgFrom([]byte("kv@wire:8000@model"), frame, payload)))
		// A lost frame would reset every consumer and not only the one that waits.
		require.Equal(c, int32(2), snapshots.Load())
		require.Equal(c, other.resets()+1, index.resets())
	}, 5*time.Second, 20*time.Millisecond)
}

// After the shared index refuses a removal, the consumer keeps its entries until
// the snapshot loads, and the resync rebuilds the endpoint from it.
func TestSourceRebuildsIndexAfterFailedRemoval(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	redisServer := miniredis.RunT(t)
	var refuse atomic.Bool
	var refused atomic.Int32
	redisServer.Server().SetPreHook(func(peer *miniredisserver.Peer, command string, _ ...string) bool {
		if command != "HDEL" || !refuse.Load() {
			return false
		}
		refused.Add(1)
		peer.WriteError("MISCONF Errors writing to the AOF file")
		return true
	})
	index, err := kvblock.NewRedisIndex(&kvblock.RedisIndexConfig{Address: redisServer.Addr()})
	require.NoError(t, err)
	tokens, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{BlockSizeTokens: 16, HashSeed: "test"})
	require.NoError(t, err)

	payload := func(rawEvents ...any) []byte {
		out, err := msgpack.Marshal([]any{1.0, rawEvents, nil})
		require.NoError(t, err)
		return out
	}
	blockTokens := func(hash uint64) []uint32 {
		out := make([]uint32, 16)
		for i := range out {
			out[i] = uint32(hash)*100 + uint32(i) //#nosec G115 -- test data, hash is small
		}
		return out
	}
	stored := func(hash uint64) any {
		return []any{string(events.EventTypeBlockStored), []uint64{hash}, uint64(0), blockTokens(hash), 16}
	}
	resident := func(t require.TestingT, hash uint64) bool {
		keys, err := tokens.TokensToKVBlockKeys(kvblock.EmptyBlockHash, blockTokens(hash), "model", nil)
		require.NoError(t, err)
		hits, err := index.Lookup(ctx, keys, nil)
		require.NoError(t, err)
		return len(hits[keys[0]]) > 0
	}

	pub, rep := zmq4.NewPub(ctx), zmq4.NewRep(ctx)
	defer pub.Close()
	defer rep.Close()
	require.NoError(t, pub.Listen("tcp://127.0.0.1:0"))
	require.NoError(t, rep.Listen("tcp://127.0.0.1:0"))
	cfg := events.DefaultConfig()
	cfg.PodDiscoveryConfig.PodLabelSelector = ""
	cfg.PodDiscoveryConfig.SocketPort = listenPort(t, pub.Addr())
	cfg.PodDiscoveryConfig.SnapshotSocketPort = listenPort(t, rep.Addr())

	// Block 3 appears only from the second snapshot on, so only a rebuild indexes it.
	// Each snapshot is cut at the latest published sequence.
	firstSnapshot, laterSnapshot := payload(stored(2)), payload(stored(2), stored(3))
	var seq atomic.Uint64
	var snapshots atomic.Int32
	go func() {
		for {
			if _, err := rep.Recv(); err != nil {
				return
			}
			snapshot := laterSnapshot
			if snapshots.Add(1) == 1 {
				snapshot = firstSnapshot
			}
			cut := make([]byte, 8)
			binary.BigEndian.PutUint64(cut, seq.Load())
			if err := rep.Send(zmq4.NewMsgFrom(cut, make([]byte, 16), snapshot)); err != nil {
				return
			}
		}
	}()

	s, err := New(ctx, "events", cfg)
	require.NoError(t, err)
	owner := plugin.TypedName{Type: "index", Name: "index"}
	require.NoError(t, s.AddConsumer(owner, events.NewIndexConsumer(index, tokens)))
	other := &recordingConsumer{name: "other"}
	require.NoError(t, s.AddConsumer(other.TypedName(), other))
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Name: "engine"}, Address: "127.0.0.1", Port: "8000"}, nil)
	require.NoError(t, s.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
	send := func(t require.TestingT, payload []byte) {
		frame := make([]byte, 8)
		binary.BigEndian.PutUint64(frame, seq.Add(1))
		require.NoError(t, pub.Send(zmq4.NewMsgFrom([]byte("kv@wire:8000@model"), frame, payload)))
	}
	// A startup frame that is still on its way could start another rebuild, which
	// would drop block 1, so the last frame sent must have arrived.
	// The consumer never sees a frame that the snapshot covers, so another follows.
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if resident(c, 2) && other.lastSequence() == seq.Load() {
			return
		}
		send(c, payload())
		require.Fail(c, "the last frame sent has not arrived")
	}, 5*time.Second, 20*time.Millisecond)
	// Block 1 is stored once, since the pool holds back a removal until every
	// store of the block is matched.
	send(t, payload(stored(1)))
	require.EventuallyWithT(t, func(c *assert.CollectT) { require.True(c, resident(c, 1)) }, 5*time.Second, time.Millisecond)
	require.Equal(t, int32(1), snapshots.Load())

	otherResets := other.resets()
	refuse.Store(true)
	send(t, payload([]any{string(events.EventTypeBlockRemoved), []uint64{1}}))
	// The other consumer gets the batch after the index consumer's error is handled.
	require.Eventually(t, func() bool { return other.lastSequence() == seq.Load() }, 5*time.Second, time.Millisecond)
	require.Equal(t, int32(1), refused.Load())
	refuse.Store(false)
	// The index keeps its entries until the snapshot is there.
	require.Equal(t, int32(1), snapshots.Load())
	require.True(t, resident(t, 1))
	require.True(t, resident(t, 2))
	require.False(t, resident(t, 3))

	// The subscriber checks for a requested resync only when a frame arrives.
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		send(c, payload())
		require.True(c, resident(c, 3))
	}, 5*time.Second, 20*time.Millisecond)
	// The endpoint's messages are processed in order, so a later live store is
	// indexed after the whole rebuild.
	send(t, payload(stored(4)))
	require.EventuallyWithT(t, func(c *assert.CollectT) { require.True(c, resident(c, 4)) }, 5*time.Second, time.Millisecond)
	require.False(t, resident(t, 1))
	require.True(t, resident(t, 2))
	require.True(t, resident(t, 3))
	require.Equal(t, int32(2), snapshots.Load())
	// A lost frame would reset every consumer and not only the index.
	require.Equal(t, otherResets, other.resets())
}

// A reset before a snapshot is there would drop the pod's other entries for a
// few removals the index refused.
func TestSourceResetsAfterFailedRemovalOnlyForResync(t *testing.T) {
	ctx := t.Context()
	at := func(seq uint64, resync bool) events.EventSource {
		return events.EventSource{Endpoint: "engine:8000", Sequence: seq, Resync: resync}
	}
	batch, reset := "batch:engine:8000", "reset:engine:8000"
	refused := fmt.Errorf("%w: refused", events.ErrIndexWrite)
	setup := func() (*Source, *recordingConsumer, *recordingConsumer) {
		index, other := &recordingConsumer{name: "index", err: refused}, &recordingConsumer{name: "other"}
		return &Source{
			consumers:     []consumer{{owner: index.TypedName(), EventConsumer: index}, {owner: other.TypedName(), EventConsumer: other}},
			requestResync: func(string) {},
		}, index, other
	}

	t.Run("live_batch", func(t *testing.T) {
		s, index, other := setup()
		require.NoError(t, s.ProcessEvents(ctx, at(1, false), events.EventBatch{}))
		index.err = nil
		require.NoError(t, s.ProcessEvents(ctx, at(2, false), events.EventBatch{}))
		require.Equal(t, []string{batch, batch}, index.operations)

		require.NoError(t, s.Reset(ctx, at(2, true)))
		require.NoError(t, s.ProcessEvents(ctx, at(0, true), events.EventBatch{}))
		require.Equal(t, []string{batch, batch, reset, batch}, index.operations)
		require.Equal(t, []uint64{1, 2}, other.sequences)
	})

	t.Run("rebuild_batch", func(t *testing.T) {
		s, index, _ := setup()
		var requests []string
		s.requestResync = func(endpoint string) { requests = append(requests, endpoint) }
		require.NoError(t, s.ProcessEvents(ctx, at(1, false), events.EventBatch{}))
		require.NoError(t, s.Reset(ctx, at(1, true)))
		require.Len(t, requests, 1)
		require.NoError(t, s.ProcessEvents(ctx, at(0, true), events.EventBatch{}))
		// The running rebuild has used up the first request.
		require.Equal(t, []string{"engine:8000", "engine:8000"}, requests)
		index.err, index.operations = nil, nil
		// The rest of the rebuild still arrives, and the next resync repeats it.
		require.NoError(t, s.ProcessEvents(ctx, at(0, true), events.EventBatch{}))
		require.NoError(t, s.Reset(ctx, at(2, true)))
		require.Equal(t, []string{batch, reset}, index.operations)
	})
}

// A failed startup or gap reset leaves entries behind, so its consumer waits for
// the next resync, which no other consumer sees.
func TestSourceResyncsOnlyTheConsumerWhoseFullResetFailed(t *testing.T) {
	ctx := t.Context()
	index, other := &recordingConsumer{name: "index", resetErr: errors.New("refused")}, &recordingConsumer{name: "other"}
	s := &Source{
		consumers: []consumer{{owner: index.TypedName(), EventConsumer: index}, {owner: other.TypedName(), EventConsumer: other}},
	}
	var requests []string
	s.requestResync = func(endpoint string) { requests = append(requests, endpoint) }
	require.ErrorIs(t, s.Reset(ctx, events.EventSource{Endpoint: "engine:8000"}), index.resetErr)
	require.Equal(t, []string{"engine:8000"}, requests)
	index.resetErr = nil

	require.NoError(t, s.Reset(ctx, events.EventSource{Endpoint: "engine:8000", Sequence: 1, Resync: true}))
	require.NoError(t, s.ProcessEvents(ctx, events.EventSource{Endpoint: "engine:8000", Resync: true}, events.EventBatch{}))
	batch, reset := "batch:engine:8000", "reset:engine:8000"
	require.Equal(t, []string{reset, reset, batch}, index.operations)
	require.Equal(t, []string{reset}, other.operations)
}

// No snapshot can replace the entries of a live-only endpoint, so a refused
// removal must not drop them.
func TestSourceKeepsLiveOnlyEndpointAfterFailedRemoval(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	pub := zmq4.NewPub(ctx)
	defer pub.Close()
	require.NoError(t, pub.Listen("tcp://127.0.0.1:0"))
	cfg := events.DefaultConfig()
	cfg.PodDiscoveryConfig.PodLabelSelector = ""
	cfg.PodDiscoveryConfig.SocketPort = listenPort(t, pub.Addr())
	cfg.PodDiscoveryConfig.SnapshotSocketPort = 0
	s, err := New(ctx, "events", cfg)
	require.NoError(t, err)
	index, other := &recordingConsumer{name: "index"}, &recordingConsumer{name: "other"}
	require.NoError(t, s.AddConsumer(index.TypedName(), index))
	require.NoError(t, s.AddConsumer(other.TypedName(), other))
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Name: "engine"}, Address: "127.0.0.1", Port: "8000"}, nil)
	require.NoError(t, s.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
	payload, err := msgpack.Marshal([]any{1.0, []any{}, nil})
	require.NoError(t, err)
	var seq uint64
	send := func(t require.TestingT) {
		seq++
		frame := make([]byte, 8)
		binary.BigEndian.PutUint64(frame, seq)
		require.NoError(t, pub.Send(zmq4.NewMsgFrom([]byte("kv@wire:8000@model"), frame, payload)))
	}
	delivered := func(sequence uint64) func() bool {
		return func() bool { return index.lastSequence() >= sequence && other.lastSequence() >= sequence }
	}
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		send(c)
		require.True(c, delivered(1)())
	}, 5*time.Second, 20*time.Millisecond)
	require.Eventually(t, delivered(seq), 5*time.Second, time.Millisecond)
	resets := index.resets()

	setErr := func(err error) {
		index.mu.Lock()
		defer index.mu.Unlock()
		index.err = err
	}
	setErr(fmt.Errorf("%w: refused", events.ErrIndexWrite))
	send(t)
	require.Eventually(t, delivered(seq), 5*time.Second, time.Millisecond)
	setErr(nil)
	send(t)
	require.Eventually(t, delivered(seq), 5*time.Second, time.Millisecond)
	require.Equal(t, resets, index.resets())
}

func TestSourceForgetsRetiredEndpointAfterFailedReset(t *testing.T) {
	index := &recordingConsumer{name: "index", resetErr: errors.New("refused")}
	s := &Source{consumers: []consumer{{owner: index.TypedName(), EventConsumer: index}}, requestResync: func(string) {}}
	require.ErrorIs(t, s.Reset(t.Context(), events.EventSource{Endpoint: "engine:8000", Retired: true}), index.resetErr)
	require.Empty(t, s.resyncs)
}

func TestSourceRankEndpointUsesRankOffsetAndRankIdentifier(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	pub := zmq4.NewPub(ctx)
	require.NoError(t, pub.Listen("tcp://127.0.0.1:0"))
	defer pub.Close()
	_, portStr, err := net.SplitHostPort(pub.Addr().String())
	require.NoError(t, err)
	rankPort, err := strconv.Atoi(portStr)
	require.NoError(t, err)

	cfg := events.DefaultConfig()
	cfg.PodDiscoveryConfig.PodLabelSelector = ""
	// Rank endpoint carries RankIndex=3, so base SocketPort is rankPort-3.
	cfg.PodDiscoveryConfig.SocketPort = rankPort - 3
	s, err := New(ctx, "events", cfg)
	require.NoError(t, err)
	rec := &recordingConsumer{name: "cache"}
	require.NoError(t, s.AddConsumer(rec.TypedName(), rec))

	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:           types.NamespacedName{Name: "pod-rank-1"},
		Address:      "127.0.0.1",
		Port:         "8000",
		RankIndex:    3,
		RankByHeader: true,
	}, nil)
	require.NoError(t, s.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))

	payload, err := msgpack.Marshal([]any{1.0, []any{[]any{string(events.EventTypeAllBlocksCleared)}}, nil})
	require.NoError(t, err)
	var seq uint64
	require.Eventually(t, func() bool {
		seq++
		frame := make([]byte, 8)
		binary.BigEndian.PutUint64(frame, seq)
		require.NoError(t, pub.Send(zmq4.NewMsgFrom([]byte("kv@wire:8000@model"), frame, payload)))
		return rec.lastSequence() > 0
	}, 5*time.Second, 20*time.Millisecond)

	rec.mu.Lock()
	require.Contains(t, rec.operations, "batch:127.0.0.1:8000/rank-3")
	rec.mu.Unlock()
}

func TestSourceExtractCancelsGRPCRetryOnDelete(t *testing.T) {
	info, port := startRetryServer(t)
	cfg := events.DefaultConfig()
	cfg.PodDiscoveryConfig.PodLabelSelector = ""
	cfg.PodDiscoveryConfig.GrpcBasePort = port - 1
	s, err := New(t.Context(), "events", cfg)
	require.NoError(t, err)
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:        types.NamespacedName{Namespace: "ns", Name: "pod-a-rank-1"},
		Address:   "127.0.0.1",
		Port:      "30001",
		RankIndex: 1,
	}, nil)

	queryCtx, cancel := context.WithCancel(t.Context())
	cancel()
	require.NoError(t, s.Extract(queryCtx, fwkdl.EndpointEvent{
		Type: fwkdl.EventAddOrUpdate, Endpoint: ep,
	}))
	info.waitForRetry(t)
	_, endpoints := s.subscribers.GetActiveSubscribers()
	require.Empty(t, endpoints)

	require.NoError(t, s.Extract(t.Context(), fwkdl.EndpointEvent{
		Type: fwkdl.EventDelete, Endpoint: ep,
	}))
	select {
	case <-info.retryCanceled:
	case <-time.After(time.Second):
		t.Fatal("gRPC retry was not cancelled")
	}
	ids, _ := s.subscribers.GetActiveSubscribers()
	require.Empty(t, ids)
}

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

package kvevents

import (
	"context"
	"net"
	"testing"
	"time"

	"github.com/go-zeromq/zmq4"
	"github.com/stretchr/testify/require"
)

// testWait bounds the wait for a request that should end on its own.
const testWait = 10 * time.Second

// stalledEndpoint returns an endpoint that never answers the ZMTP handshake,
// and a channel that receives once per accepted connection.
func stalledEndpoint(t *testing.T) (string, <-chan struct{}) {
	t.Helper()
	ln, err := (&net.ListenConfig{}).Listen(t.Context(), "tcp", "127.0.0.1:0")
	require.NoError(t, err)
	t.Cleanup(func() { _ = ln.Close() })
	accepted := make(chan struct{}, defaultMaxConcurrentReplays)
	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			defer func() { _ = conn.Close() }()
			accepted <- struct{}{}
		}
	}()
	return "tcp://" + ln.Addr().String(), accepted
}

// chunkedStubAdapter selects the chunked snapshot request.
type chunkedStubAdapter struct {
	stubAdapter
	ChunkedSnapshotDecoder
}

func requireDeadlineExceeded(t *testing.T, result <-chan error) {
	t.Helper()
	select {
	case err := <-result:
		require.ErrorIs(t, err, context.DeadlineExceeded)
	case <-time.After(testWait):
		t.Fatal("the request outlived its timeout")
	}
}

func TestFetchSnapshot_StalledHandshakeTimesOut(t *testing.T) {
	for _, tc := range []struct {
		name    string
		adapter EngineAdapter
	}{
		{"single_reply", stubAdapter{}},
		{"chunked_reply", chunkedStubAdapter{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p, err := NewPool(DefaultConfig(), nil, nil, tc.adapter)
			require.NoError(t, err)
			p.snapshotTimeout = 100 * time.Millisecond
			endpoint, _ := stalledEndpoint(t)
			z := newZMQSubscriber(p, "pod", "", "", endpoint, "", true)

			result := make(chan error, 1)
			go func() {
				_, _, _, err := z.fetchSnapshot(t.Context())
				result <- err
			}()
			requireDeadlineExceeded(t, result)
		})
	}
}

func TestFetchSnapshot_UnansweredRequestTimesOut(t *testing.T) {
	rep := zmq4.NewRep(t.Context())
	require.NoError(t, rep.Listen("tcp://127.0.0.1:0"))
	t.Cleanup(func() { _ = rep.Close() })
	p, err := NewPool(DefaultConfig(), nil, nil, nil)
	require.NoError(t, err)
	p.snapshotTimeout = 500 * time.Millisecond
	z := newZMQSubscriber(p, "pod", "", "", "tcp://"+rep.Addr().String(), "", true)

	result := make(chan error, 1)
	go func() {
		_, _, _, err := z.fetchSnapshot(t.Context())
		result <- err
	}()
	requireDeadlineExceeded(t, result)
}

func TestFetchCursor_StalledHandshakeTimesOut(t *testing.T) {
	endpoint, _ := stalledEndpoint(t)
	z := newZMQSubscriber(nil, "pod", "", "", endpoint, "", true)
	ctx, cancel := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer cancel()

	result := make(chan error, 1)
	go func() {
		_, err := z.fetchCursor(ctx, chunkedStubAdapter{})
		result <- err
	}()
	requireDeadlineExceeded(t, result)
}

func TestFetchSnapshot_StalledHandshakesFreeTheirSlots(t *testing.T) {
	p, err := NewPool(DefaultConfig(), nil, nil, nil)
	require.NoError(t, err)
	p.snapshotTimeout = 500 * time.Millisecond

	stalled, accepted := stalledEndpoint(t)
	ended := make(chan struct{}, defaultMaxConcurrentReplays)
	for range defaultMaxConcurrentReplays {
		z := newZMQSubscriber(p, "stalled", "", "", stalled, "", true)
		go func() {
			_, _, _, _ = z.fetchSnapshot(t.Context())
			ended <- struct{}{}
		}()
	}
	// Without a timeout no request ends, so every slot is taken after this.
	for range defaultMaxConcurrentReplays {
		select {
		case <-accepted:
		case <-ended:
		}
	}

	rep := zmq4.NewRep(t.Context())
	require.NoError(t, rep.Listen("tcp://127.0.0.1:0"))
	t.Cleanup(func() { _ = rep.Close() })
	go func() {
		if _, err := rep.Recv(); err == nil {
			_ = rep.Send(zmq4.NewMsgFrom(make([]byte, 8), make([]byte, publisherIDSize)))
		}
	}()
	// The healthy pod shares the slots and keeps the default timeout.
	healthy, err := NewPool(DefaultConfig(), nil, nil, nil)
	require.NoError(t, err)
	healthy.replayLimiter = p.replayLimiter
	z := newZMQSubscriber(healthy, "healthy", "", "", "tcp://"+rep.Addr().String(), "", true)
	result := make(chan error, 1)
	go func() {
		_, _, _, err := z.fetchSnapshot(t.Context())
		result <- err
	}()
	select {
	case err := <-result:
		require.NoError(t, err)
	case <-time.After(testWait):
		t.Fatal("the healthy pod never got a slot")
	}
}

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
	"bytes"
	"context"
	"errors"
	"fmt"
	"math/rand/v2"
	"strings"
	"time"

	"github.com/go-zeromq/zmq4"
)

// SnapshotChunk is one message of a snapshot that an engine serves in parts.
type SnapshotChunk struct {
	// Status is the publisher's answer to the request.
	Status SnapshotStatus
	// Cut is the last live sequence the snapshot covers; -1 before the first.
	Cut int64
	// Index numbers the chunk from 0 among Total chunks.
	Index, Total int
	// PublisherID is the identity the publisher's live batches carry.
	PublisherID []byte
	// Topic is the topic of the publisher's live frames.
	Topic string
	// Batches are event batch payloads, decoded like live payloads.
	Batches [][]byte
}

// SnapshotStatus is a publisher's answer to a snapshot or cursor request.
// Values other than SnapshotOK and SnapshotBusy count as SnapshotFailed.
type SnapshotStatus int

const (
	// SnapshotOK is a reply that carries the snapshot or the cursor.
	SnapshotOK SnapshotStatus = 0
	// SnapshotFailed is a publisher whose state failed. It cannot serve a
	// snapshot until it restarts, with a new publisher identity.
	SnapshotFailed SnapshotStatus = 1
	// SnapshotBusy is a publisher with too many snapshot requests waiting.
	// SGLang answers cursor requests at once, never with this status.
	SnapshotBusy SnapshotStatus = 2
)

// ChunkedSnapshotDecoder is implemented by an EngineAdapter whose engine
// answers a snapshot request with several messages, each one part of the
// snapshot. The subscriber asks over a DEALER socket and loads the snapshot
// only once every part is in, so a load is all or nothing as with vLLM's
// single reply.
//
// The engine also answers a cursor request with its stream's last sequence,
// publisher identity and topic, and no snapshot. pollCursor reads it while
// the stream is idle.
type ChunkedSnapshotDecoder interface {
	// DecodeSnapshotChunk decodes one reply message, without the empty
	// delimiter frame.
	DecodeSnapshotChunk(frames [][]byte) (SnapshotChunk, error)
	// DecodeSnapshotCursor decodes a cursor reply, without the empty
	// delimiter frame.
	DecodeSnapshotCursor(frames [][]byte) (SnapshotChunk, error)
}

// snapshotRequest is the request frame vLLM and SGLang publishers both read.
const snapshotRequest = "snapshot"

const cursorRequest = "cursor"

var (
	// Both come with the identity of the publisher that answered, and
	// errSnapshotFailed with its cursor.
	errSnapshotFailed = errors.New("publisher cannot serve a snapshot until it restarts")
	errSnapshotBusy   = errors.New("snapshot publisher busy")
)

// A wait for a busy publisher is drawn within 20% of the backoff.
const (
	snapshotBusyBackoff    = 500 * time.Millisecond
	snapshotBusyBackoffMax = 4 * time.Second
)

// fetchChunkedSnapshot requests a snapshot served in numbered chunks, and asks
// a busy publisher again. ctx bounds the whole fetch.
func (z *zmqSubscriber) fetchChunkedSnapshot(
	ctx context.Context, decoder ChunkedSnapshotDecoder,
) (int64, []byte, [][]byte, error) {
	for backoff := snapshotBusyBackoff; ; backoff = min(2*backoff, snapshotBusyBackoffMax) {
		cut, publisherID, batches, err := z.requestChunkedSnapshot(ctx, decoder)
		if !errors.Is(err, errSnapshotBusy) {
			return cut, publisherID, batches, err
		}
		// Jitter spreads out the subscribers that a publisher turned away together.
		wait := backoff - backoff/5 + rand.N(2*backoff/5) //#nosec G404 -- jitter
		select {
		case <-time.After(wait):
		case <-ctx.Done():
			return 0, publisherID, nil, fmt.Errorf("%w: %w", err, ctx.Err())
		}
	}
}

// requestChunkedSnapshot sends one snapshot request over its own connection.
func (z *zmqSubscriber) requestChunkedSnapshot(
	ctx context.Context, decoder ChunkedSnapshotDecoder,
) (int64, []byte, [][]byte, error) {
	dealer := zmq4.NewDealer(ctx, zmq4.WithTimeout(z.pool.snapshotTimeout), zmq4.WithDialerMaxRetries(0))
	defer dealer.Close()
	if err := dialSnapshot(ctx, dealer, z.snapshotEndpoint); err != nil {
		return 0, nil, nil, err
	}
	if err := dealer.SendMulti(zmq4.NewMsgFrom([]byte{}, []byte(snapshotRequest))); err != nil {
		return 0, nil, nil, err
	}
	var first SnapshotChunk
	var batches [][]byte
	z.snapshotTopic = ""
	for index := 0; ; index++ {
		msg, err := dealer.Recv()
		if err != nil {
			return 0, first.PublisherID, nil, fmt.Errorf("receiving snapshot chunk %d: %w", index, err)
		}
		frames := msg.Frames
		if len(frames) > 0 && len(frames[0]) == 0 {
			frames = frames[1:]
		}
		chunk, err := decoder.DecodeSnapshotChunk(frames)
		if err != nil {
			return 0, nil, nil, err
		}
		if err := z.checkTopic(chunk.Topic); err != nil {
			return 0, chunk.PublisherID, nil, err
		}
		if chunk.Status == SnapshotBusy {
			return 0, chunk.PublisherID, nil, errSnapshotBusy
		}
		if chunk.Status != SnapshotOK {
			return chunk.Cut, chunk.PublisherID, nil, errSnapshotFailed
		}
		if index == 0 {
			if chunk.Total < 1 {
				return 0, nil, nil, fmt.Errorf("snapshot of %d chunks", chunk.Total)
			}
			first = chunk
		}
		if chunk.Index != index || chunk.Total != first.Total || chunk.Cut != first.Cut ||
			!bytes.Equal(chunk.PublisherID, first.PublisherID) {
			return 0, nil, nil, fmt.Errorf(
				"snapshot chunk %d of %d at cut %d does not follow chunk %d of %d at cut %d",
				chunk.Index, chunk.Total, chunk.Cut, index-1, first.Total, first.Cut)
		}
		batches = append(batches, chunk.Batches...)
		if index == first.Total-1 {
			z.snapshotTopic = first.Topic
			return first.Cut, first.PublisherID, batches, nil
		}
	}
}

// checkTopic rejects a publisher whose live frames the topic filter drops. No
// event would follow its snapshot, and its cursor would stay ahead of the
// stream.
func (z *zmqSubscriber) checkTopic(topic string) error {
	if !strings.HasPrefix(topic, z.topicFilter) {
		return fmt.Errorf("publisher topic %q does not start with topicFilter %q", topic, z.topicFilter)
	}
	return nil
}

const cursorTimeout = 2 * time.Second

func (z *zmqSubscriber) fetchCursor(ctx context.Context, decoder ChunkedSnapshotDecoder) (SnapshotChunk, error) {
	ctx, cancel := context.WithTimeout(ctx, cursorTimeout)
	defer cancel()
	dealer := zmq4.NewDealer(ctx, zmq4.WithTimeout(cursorTimeout), zmq4.WithDialerMaxRetries(0))
	defer dealer.Close()
	if err := dialSnapshot(ctx, dealer, z.snapshotEndpoint); err != nil {
		return SnapshotChunk{}, err
	}
	if err := dealer.SendMulti(zmq4.NewMsgFrom([]byte{}, []byte(cursorRequest))); err != nil {
		return SnapshotChunk{}, err
	}
	msg, err := dealer.Recv()
	if err != nil {
		return SnapshotChunk{}, err
	}
	frames := msg.Frames
	if len(frames) > 0 && len(frames[0]) == 0 {
		frames = frames[1:]
	}
	return decoder.DecodeSnapshotCursor(frames)
}

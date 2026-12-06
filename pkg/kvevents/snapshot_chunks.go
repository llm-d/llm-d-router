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

	zmq4 "github.com/go-zeromq/zmq4"
)

// SnapshotChunk is one message of a snapshot that an engine serves in parts.
type SnapshotChunk struct {
	// Available is false when the publisher cannot serve a snapshot.
	Available bool
	// Cut is the last live sequence the snapshot covers; -1 before the first.
	Cut int64
	// Index numbers the chunk from 0 among Total chunks.
	Index, Total int
	// PublisherID is the identity the publisher's live batches carry.
	PublisherID []byte
	// Topic is the topic of the publisher's live frames, empty when the
	// engine does not name it.
	Topic string
	// Batches are event batch payloads, decoded like live payloads.
	Batches [][]byte
}

// ChunkedSnapshotDecoder is implemented by an EngineAdapter whose engine
// answers a snapshot request with several messages, each one part of the
// snapshot, instead of vLLM's single reply. The subscriber asks over a
// DEALER socket, as it does for a replay, and loads the snapshot only once
// every part is in, so a load is all or nothing as with a single reply.
type ChunkedSnapshotDecoder interface {
	// DecodeSnapshotChunk decodes one reply message, without the empty
	// delimiter frame.
	DecodeSnapshotChunk(frames [][]byte) (SnapshotChunk, error)
}

// SnapshotCursorDecoder is implemented by an EngineAdapter whose engine
// names its topic in the snapshot header and answers a cursor request: the
// header alone, with the stream's last sequence and publisher identity. The
// subscriber then loads the snapshot on connect, before any live frame, and
// polls the cursor while the stream is idle, so a batch lost before a quiet
// spell, or a restart while idle, is found without engine heartbeats.
type SnapshotCursorDecoder interface {
	// DecodeSnapshotCursor decodes a cursor reply, without the empty
	// delimiter frame. Batches is empty.
	DecodeSnapshotCursor(frames [][]byte) (SnapshotChunk, error)
}

// snapshotRequest is the request frame vLLM and SGLang publishers both read.
const snapshotRequest = "snapshot"

// cursorRequest asks a SnapshotCursorDecoder engine where its stream is.
const cursorRequest = "cursor"

var errSnapshotUnavailable = errors.New("snapshot unavailable")

// fetchChunkedSnapshot requests a snapshot served in numbered chunks and
// returns it once the last chunk is in. Every chunk must agree on the cut,
// the chunk count and the publisher identity. ctx bounds the whole fetch.
func (z *zmqSubscriber) fetchChunkedSnapshot(
	ctx context.Context, decoder ChunkedSnapshotDecoder,
) (int64, []byte, [][]byte, error) {
	dealer := zmq4.NewDealer(ctx, zmq4.WithTimeout(z.pool.snapshotTimeout), zmq4.WithDialerMaxRetries(0))
	defer dealer.Close()
	if err := dealer.Dial(z.snapshotEndpoint); err != nil {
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
			return 0, nil, nil, fmt.Errorf("receiving snapshot chunk %d: %w", index, err)
		}
		frames := msg.Frames
		if len(frames) > 0 && len(frames[0]) == 0 {
			frames = frames[1:]
		}
		chunk, err := decoder.DecodeSnapshotChunk(frames)
		if err != nil {
			return 0, nil, nil, err
		}
		if !chunk.Available {
			return 0, nil, nil, errSnapshotUnavailable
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

// fetchCursor asks the publisher for its stream's last sequence, its
// identity and its topic, without a snapshot.
func (z *zmqSubscriber) fetchCursor(ctx context.Context, decoder SnapshotCursorDecoder) (SnapshotChunk, error) {
	ctx, cancel := context.WithTimeout(ctx, cursorTimeout)
	defer cancel()
	dealer := zmq4.NewDealer(ctx, zmq4.WithTimeout(cursorTimeout), zmq4.WithDialerMaxRetries(0))
	defer dealer.Close()
	if err := dealer.Dial(z.snapshotEndpoint); err != nil {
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

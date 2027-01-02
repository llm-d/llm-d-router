// Copyright 2026 The llm-d Authors.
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

package kvevents

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"sync"
)

// Wire-event recording and replay. The recorder taps the pool's receive
// path (the subscriber's decoded-batch handoff), appending every event
// message to a length-delimited file sink; the replayer feeds a recording
// back through the pool, so dedup and parent resolution run exactly as
// they did live. A recording holds wire events only: subscriber-inferred
// control messages (restart resets, retires) are transport state, not
// events, and are neither recorded nor reconstructed on replay.
//
// File format: a sequence of records, each a 4-byte big-endian length
// followed by that many bytes of
//
//	uvarint(len(topic)) topic
//	uint64 big-endian   sequence
//	uvarint(len(source)) source
//	payload             (the remainder)
//
// A truncated final record (a crash mid-write) is an error; the records
// before it replay normally.

// maxRecordSize bounds one record's declared length before allocation, so
// a corrupt length cannot request an unbounded read. Event batches are at
// most tens of kilobytes; the bound leaves orders of magnitude of slack.
const maxRecordSize = 1 << 26

// recorderBufSize holds several event batches, so a batch appended to a
// partly filled buffer rarely forces a write. recorderFlushThresh flushes
// once half the buffer holds data, keeping the unwritten tail bounded.
const (
	recorderBufSize     = 64 << 10
	recorderFlushThresh = recorderBufSize / 2
)

// eventRecorder appends wire events to a file sink. Once a write fails,
// recording stops and the error is surfaced by Close; a sink that cannot
// be written must not take the event path down with it. Close marks the
// recorder closed so a later record does not write to the closed file.
type eventRecorder struct {
	mu     sync.Mutex
	f      *os.File
	w      *bufio.Writer
	failed error
	closed bool
}

func newEventRecorder(path string) (*eventRecorder, error) {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600) //#nosec G304 -- operator-configured recording path
	if err != nil {
		return nil, err
	}
	return &eventRecorder{f: f, w: bufio.NewWriterSize(f, recorderBufSize)}, nil
}

// record appends one message. Control messages and resync rebuilds are not
// live wire events: resync batches repeat stream history that the recording
// already holds, and replaying them would deliver that history again as live.
func (r *eventRecorder) record(msg *RawMessage) {
	// A record has no tier, so an evictor's removals would replay as the engine's.
	if msg.reset || msg.resync || msg.deviceTier != "" {
		return
	}
	// Build the frame before taking the lock. The length prefix is filled
	// once the body length is known.
	var head [binary.MaxVarintLen64]byte
	topicHeader := binary.PutUvarint(head[:], uint64(len(msg.Topic)))
	sourceHeader := binary.PutUvarint(head[:], uint64(len(msg.SourceEndpoint)))
	bodyLen := topicHeader + len(msg.Topic) + 8 + sourceHeader + len(msg.SourceEndpoint) + len(msg.Payload)
	if bodyLen > maxRecordSize {
		r.mu.Lock()
		defer r.mu.Unlock()
		if !r.closed && r.failed == nil {
			r.failed = fmt.Errorf("event record of %d bytes exceeds the replayer's %d-byte limit", bodyLen, maxRecordSize)
		}
		return
	}

	frame := make([]byte, 4, 4+bodyLen)
	n := binary.PutUvarint(head[:], uint64(len(msg.Topic)))
	frame = append(frame, head[:n]...)
	frame = append(frame, msg.Topic...)
	var seq [8]byte
	binary.BigEndian.PutUint64(seq[:], msg.Sequence)
	frame = append(frame, seq[:]...)
	n = binary.PutUvarint(head[:], uint64(len(msg.SourceEndpoint)))
	frame = append(frame, head[:n]...)
	frame = append(frame, msg.SourceEndpoint...)
	frame = append(frame, msg.Payload...)
	binary.BigEndian.PutUint32(frame[:4], uint32(bodyLen)) //#nosec G115 -- bodyLen is bounded by maxRecordSize

	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed || r.failed != nil {
		return
	}
	if _, err := r.w.Write(frame); err != nil {
		r.failed = err
		return
	}
	if r.w.Buffered() >= recorderFlushThresh {
		if err := r.w.Flush(); err != nil {
			r.failed = err
		}
	}
}

// Close flushes the sink and reports the first write failure, if any. It is
// idempotent: later calls return the same result and leave the file alone.
func (r *eventRecorder) Close() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return r.failed
	}
	r.closed = true
	if r.failed != nil {
		_ = r.f.Close()
		return r.failed
	}
	if err := r.w.Flush(); err != nil {
		r.failed = err
		_ = r.f.Close()
		return r.failed
	}
	if err := r.f.Close(); err != nil {
		r.failed = err
		return r.failed
	}
	return nil
}

// forEachRecord decodes a recording and calls fn for each message in
// record order. A partial final record is an error.
func forEachRecord(r io.Reader, fn func(*RawMessage) error) error {
	br := bufio.NewReader(r)
	for {
		var lenPrefix [4]byte
		if _, err := io.ReadFull(br, lenPrefix[:]); err != nil {
			if err == io.EOF {
				return nil
			}
			return err
		}
		length := binary.BigEndian.Uint32(lenPrefix[:])
		if length > maxRecordSize {
			return fmt.Errorf("record length %d exceeds %d", length, maxRecordSize)
		}
		buf := make([]byte, length)
		if _, err := io.ReadFull(br, buf); err != nil {
			return fmt.Errorf("truncated record of %d bytes: %w", length, err)
		}

		msg := &RawMessage{}
		rest := buf
		topicLen, n := binary.Uvarint(rest)
		if n <= 0 || uint64(len(rest)-n) < topicLen { //#nosec G115 -- n <= len(rest) by Uvarint
			return fmt.Errorf("malformed record topic")
		}
		rest = rest[n:]
		msg.Topic = string(rest[:topicLen])
		rest = rest[topicLen:]
		if len(rest) < 8 {
			return fmt.Errorf("malformed record sequence")
		}
		msg.Sequence = binary.BigEndian.Uint64(rest[:8])
		rest = rest[8:]
		srcLen, n := binary.Uvarint(rest)
		if n <= 0 || uint64(len(rest)-n) < srcLen { //#nosec G115 -- n <= len(rest) by Uvarint
			return fmt.Errorf("malformed record source")
		}
		rest = rest[n:]
		msg.SourceEndpoint = string(rest[:srcLen])
		rest = rest[srcLen:]
		msg.Payload = rest

		if err := fn(msg); err != nil {
			return err
		}
	}
}

// ReplayFile feeds a recording's wire events back through the pool in
// record order. The pool's per-source sharding preserves each source's
// ordering; workers must be running (Start) for the events to process.
// Replayed messages are not re-recorded.
func (p *Pool) ReplayFile(path string) error {
	f, err := os.Open(path) //#nosec G304 -- caller-provided recording file
	if err != nil {
		return err
	}
	defer f.Close()
	return forEachRecord(f, func(msg *RawMessage) error {
		// Replayed batches carry the recording's original timestamps; the
		// processing-lag histogram counts live batches only.
		msg.replayed = true
		p.dispatch(msg)
		return nil
	})
}

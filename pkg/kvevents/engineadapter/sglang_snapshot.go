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

package engineadapter

import (
	"fmt"

	"github.com/vmihailenco/msgpack/v5"

	"github.com/llm-d/llm-d-router/pkg/kvevents"
)

// sglangSnapshotFormat is the KVSnapshotHeader format this adapter reads.
const sglangSnapshotFormat = 1

// sglangSnapshotRequiredFields is the number of fields every KVSnapshotHeader
// carries.
const sglangSnapshotRequiredFields = 7

var _ kvevents.ChunkedSnapshotDecoder = (*SGLangAdapter)(nil)

// DecodeSnapshotChunk decodes one message of an SGLang snapshot reply:
// a KVSnapshotHeader ([format, status, cursor, index, total, publisher_id,
// topic], a msgpack array) and a KVEventBatch of BlockStored events, parents
// before children. The status takes the values of kvevents.SnapshotStatus.
// Fields after the topic are ignored, so the publisher can append fields
// without a new format. The live stream resumes after the cursor.
func (s *SGLangAdapter) DecodeSnapshotChunk(frames [][]byte) (kvevents.SnapshotChunk, error) {
	if len(frames) != 2 {
		return kvevents.SnapshotChunk{}, fmt.Errorf("SGLang snapshot chunk with %d frames", len(frames))
	}
	chunk, err := decodeSGLangSnapshotHeader(frames[0])
	if err != nil {
		return kvevents.SnapshotChunk{}, err
	}
	chunk.Batches = [][]byte{frames[1]}
	return chunk, nil
}

// DecodeSnapshotCursor decodes the reply to a cursor request: a lone
// KVSnapshotHeader with total 0.
func (s *SGLangAdapter) DecodeSnapshotCursor(frames [][]byte) (kvevents.SnapshotChunk, error) {
	if len(frames) != 1 {
		return kvevents.SnapshotChunk{}, fmt.Errorf("SGLang cursor reply with %d frames", len(frames))
	}
	chunk, err := decodeSGLangSnapshotHeader(frames[0])
	if err != nil {
		return kvevents.SnapshotChunk{}, err
	}
	if chunk.Total != 0 {
		return kvevents.SnapshotChunk{}, fmt.Errorf("SGLang cursor reply announcing %d chunks", chunk.Total)
	}
	return chunk, nil
}

func decodeSGLangSnapshotHeader(frame []byte) (kvevents.SnapshotChunk, error) {
	var fields []msgpack.RawMessage
	if err := msgpack.Unmarshal(frame, &fields); err != nil {
		return kvevents.SnapshotChunk{}, fmt.Errorf("SGLang snapshot header: %w", err)
	}
	if len(fields) < sglangSnapshotRequiredFields {
		return kvevents.SnapshotChunk{}, fmt.Errorf("SGLang snapshot header with %d fields", len(fields))
	}
	var format int
	var chunk kvevents.SnapshotChunk
	for i, target := range []any{
		&format, &chunk.Status, &chunk.Cut, &chunk.Index, &chunk.Total, &chunk.PublisherID,
		&chunk.Topic,
	} {
		if err := msgpack.Unmarshal(fields[i], target); err != nil {
			return kvevents.SnapshotChunk{}, fmt.Errorf("SGLang snapshot header field %d: %w", i, err)
		}
	}
	if format != sglangSnapshotFormat {
		return kvevents.SnapshotChunk{}, fmt.Errorf("unsupported SGLang snapshot format %d", format)
	}
	return chunk, nil
}

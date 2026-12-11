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
const sglangSnapshotRequiredFields = 6

var _ kvevents.ChunkedSnapshotDecoder = (*SGLangAdapter)(nil)

// DecodeSnapshotChunk decodes one message of an SGLang snapshot reply:
// a KVSnapshotHeader ([format, status, cursor, index, total, publisher_id],
// a msgpack array) and a KVEventBatch of BlockStored events, parents before
// children. The status takes the values of kvevents.SnapshotStatus. Later
// header fields are ignored, so the publisher can append fields without a new
// format. The live stream resumes after the cursor.
func (s *SGLangAdapter) DecodeSnapshotChunk(frames [][]byte) (kvevents.SnapshotChunk, error) {
	if len(frames) != 2 {
		return kvevents.SnapshotChunk{}, fmt.Errorf("SGLang snapshot chunk with %d frames", len(frames))
	}
	var fields []msgpack.RawMessage
	if err := msgpack.Unmarshal(frames[0], &fields); err != nil {
		return kvevents.SnapshotChunk{}, fmt.Errorf("SGLang snapshot header: %w", err)
	}
	if len(fields) < sglangSnapshotRequiredFields {
		return kvevents.SnapshotChunk{}, fmt.Errorf("SGLang snapshot header with %d fields", len(fields))
	}
	var format int
	var chunk kvevents.SnapshotChunk
	for i, target := range []any{
		&format, &chunk.Status, &chunk.Cut, &chunk.Index, &chunk.Total, &chunk.PublisherID,
	} {
		if err := msgpack.Unmarshal(fields[i], target); err != nil {
			return kvevents.SnapshotChunk{}, fmt.Errorf("SGLang snapshot header field %d: %w", i, err)
		}
	}
	if format != sglangSnapshotFormat {
		return kvevents.SnapshotChunk{}, fmt.Errorf("unsupported SGLang snapshot format %d", format)
	}
	chunk.Batches = [][]byte{frames[1]}
	return chunk, nil
}

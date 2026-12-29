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
	"bytes"
	"encoding/hex"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"

	"github.com/llm-d/llm-d-router/pkg/kvevents"
)

// sglangPublisherHeader returns a KVSnapshotHeader as SGLang's publisher
// encodes it: the array header and the fields before publisher_id in hex,
// then id (bin8) and the topic "kv@m".
func sglangPublisherHeader(t *testing.T, fieldsHex string, id []byte) []byte {
	t.Helper()
	header, err := hex.DecodeString(fieldsHex)
	require.NoError(t, err)
	header = append(append(header, 0xc4, byte(len(id))), id...)
	return append(header, 0xa4, 'k', 'v', '@', 'm')
}

func TestSGLangDecodeSnapshotChunk_PublisherHeader(t *testing.T) {
	// SGLang's KVSnapshotHeader for format 1, status ok, cursor 1, chunk 0
	// of 1, as its publisher encodes it.
	id := bytes.Repeat([]byte{7}, 16)
	header := sglangPublisherHeader(t, "970100010001", id)
	batch := []byte{0x93}

	chunk, err := NewSGLangAdapter().DecodeSnapshotChunk([][]byte{header, batch})
	require.NoError(t, err)
	assert.Equal(t, kvevents.SnapshotOK, chunk.Status)
	assert.Equal(t, int64(1), chunk.Cut)
	assert.Equal(t, 0, chunk.Index)
	assert.Equal(t, 1, chunk.Total)
	assert.Equal(t, id, chunk.PublisherID)
	assert.Equal(t, "kv@m", chunk.Topic)
	assert.Equal(t, [][]byte{batch}, chunk.Batches)
}

func TestSGLangDecodeSnapshotChunk_NothingPublishedYet(t *testing.T) {
	header, err := msgpack.Marshal([]any{1, 0, -1, 0, 1, bytes.Repeat([]byte{1}, 16), ""})
	require.NoError(t, err)
	chunk, err := NewSGLangAdapter().DecodeSnapshotChunk([][]byte{header, {0x93}})
	require.NoError(t, err)
	assert.Equal(t, int64(-1), chunk.Cut)
}

func TestSGLangDecodeSnapshotChunk_FieldsAfterTopicAreIgnored(t *testing.T) {
	header, err := msgpack.Marshal([]any{1, 1, 4, 0, 1, []byte{}, "kv@m", 7})
	require.NoError(t, err)
	chunk, err := NewSGLangAdapter().DecodeSnapshotChunk([][]byte{header, {0x93}})
	require.NoError(t, err)
	assert.Equal(t, kvevents.SnapshotFailed, chunk.Status)
	assert.Equal(t, "kv@m", chunk.Topic)
}

func TestSGLangDecodeSnapshotChunk_Status(t *testing.T) {
	for name, tc := range map[string]struct {
		status int
		want   kvevents.SnapshotStatus
	}{
		"ok":      {0, kvevents.SnapshotOK},
		"failed":  {1, kvevents.SnapshotFailed},
		"busy":    {2, kvevents.SnapshotBusy},
		"unknown": {7, 7},
	} {
		t.Run(name, func(t *testing.T) {
			header, err := msgpack.Marshal([]any{1, tc.status, 4, 0, 1, []byte{}, "kv@m"})
			require.NoError(t, err)
			chunk, err := NewSGLangAdapter().DecodeSnapshotChunk([][]byte{header, {0x93}})
			require.NoError(t, err)
			assert.Equal(t, tc.want, chunk.Status)
		})
	}
}

func TestSGLangDecodeSnapshotChunk_Errors(t *testing.T) {
	adapter := NewSGLangAdapter()
	good, err := msgpack.Marshal([]any{1, 0, 4, 0, 1, []byte{}, "kv@m"})
	require.NoError(t, err)
	otherFormat, err := msgpack.Marshal([]any{2, 0, 4, 0, 1, []byte{}, "kv@m"})
	require.NoError(t, err)
	noTopic, err := msgpack.Marshal([]any{1, 0, 4, 0, 1, []byte{}})
	require.NoError(t, err)
	short, err := msgpack.Marshal([]any{1, 0, 4, 0, 1})
	require.NoError(t, err)
	statusNotAnInt, err := msgpack.Marshal([]any{1, true, 4, 0, 1, []byte{}, "kv@m"})
	require.NoError(t, err)
	topicNotString, err := msgpack.Marshal([]any{1, 0, 4, 0, 1, []byte{}, 5})
	require.NoError(t, err)

	for name, frames := range map[string][][]byte{
		"one_frame":          {good},
		"three_frames":       {good, {0x93}, {0x93}},
		"other_format":       {otherFormat, {0x93}},
		"short_header":       {short, {0x93}},
		"not_an_array":       {{0xc3}, {0x93}},
		"vllm_like_cut":      {{0, 0, 0, 0, 0, 0, 0, 5}, {0x93}},
		"no_topic":           {noTopic, {0x93}},
		"topic_not_a_string": {topicNotString, {0x93}},
		"status_not_an_int":  {statusNotAnInt, {0x93}},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := adapter.DecodeSnapshotChunk(frames)
			assert.Error(t, err)
		})
	}
}

func TestSGLangDecodeSnapshotCursor_PublisherReply(t *testing.T) {
	// The reply to a cursor request at cursor 5, as SGLang's publisher
	// encodes it: the header alone, with total 0.
	id := bytes.Repeat([]byte{7}, 16)
	reply := sglangPublisherHeader(t, "970100050000", id)

	cursor, err := NewSGLangAdapter().DecodeSnapshotCursor([][]byte{reply})
	require.NoError(t, err)
	assert.Equal(t, kvevents.SnapshotOK, cursor.Status)
	assert.Equal(t, int64(5), cursor.Cut)
	assert.Equal(t, 0, cursor.Total)
	assert.Equal(t, id, cursor.PublisherID)
	assert.Equal(t, "kv@m", cursor.Topic)
	assert.Empty(t, cursor.Batches)
}

func TestSGLangDecodeSnapshotCursor_Errors(t *testing.T) {
	adapter := NewSGLangAdapter()
	id := bytes.Repeat([]byte{7}, 16)
	reply := sglangPublisherHeader(t, "970100050000", id)
	oneChunk := sglangPublisherHeader(t, "970100050001", id)

	for name, frames := range map[string][][]byte{
		"announces_a_chunk": {oneChunk},
		"two_frames":        {reply, {0x93}},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := adapter.DecodeSnapshotCursor(frames)
			assert.Error(t, err)
		})
	}
}

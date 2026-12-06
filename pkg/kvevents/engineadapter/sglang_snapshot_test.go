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
)

func TestSGLangDecodeSnapshotChunk_PublisherHeader(t *testing.T) {
	// SGLang's KVSnapshotHeader for format 1, available, cursor 1, chunk 0
	// of 1, as its publisher encodes it, followed by a 16-byte id (bin8).
	prefix, err := hex.DecodeString("9601c3010001")
	require.NoError(t, err)
	id := bytes.Repeat([]byte{7}, 16)
	header := append(append(prefix, 0xc4, 16), id...)
	batch := []byte{0x93}

	chunk, err := NewSGLangAdapter().DecodeSnapshotChunk([][]byte{header, batch})
	require.NoError(t, err)
	assert.True(t, chunk.Available)
	assert.Equal(t, int64(1), chunk.Cut)
	assert.Equal(t, 0, chunk.Index)
	assert.Equal(t, 1, chunk.Total)
	assert.Equal(t, id, chunk.PublisherID)
	assert.Equal(t, [][]byte{batch}, chunk.Batches)
}

func TestSGLangDecodeSnapshotChunk_NothingPublishedYet(t *testing.T) {
	header, err := msgpack.Marshal([]any{1, true, -1, 0, 1, bytes.Repeat([]byte{1}, 16)})
	require.NoError(t, err)
	chunk, err := NewSGLangAdapter().DecodeSnapshotChunk([][]byte{header, {0x93}})
	require.NoError(t, err)
	assert.Equal(t, int64(-1), chunk.Cut)
}

func TestSGLangDecodeSnapshotChunk_LaterHeaderFieldsAreIgnored(t *testing.T) {
	header, err := msgpack.Marshal([]any{1, false, 4, 0, 1, []byte{}, "added later"})
	require.NoError(t, err)
	chunk, err := NewSGLangAdapter().DecodeSnapshotChunk([][]byte{header, {0x93}})
	require.NoError(t, err)
	assert.False(t, chunk.Available)
}

func TestSGLangDecodeSnapshotChunk_Errors(t *testing.T) {
	adapter := NewSGLangAdapter()
	good, err := msgpack.Marshal([]any{1, true, 4, 0, 1, []byte{}})
	require.NoError(t, err)
	otherFormat, err := msgpack.Marshal([]any{2, true, 4, 0, 1, []byte{}})
	require.NoError(t, err)
	short, err := msgpack.Marshal([]any{1, true, 4, 0, 1})
	require.NoError(t, err)

	for name, frames := range map[string][][]byte{
		"one frame":     {good},
		"three frames":  {good, {0x93}, {0x93}},
		"other format":  {otherFormat, {0x93}},
		"short header":  {short, {0x93}},
		"not an array":  {{0xc3}, {0x93}},
		"vLLM-like cut": {{0, 0, 0, 0, 0, 0, 0, 5}, {0x93}},
	} {
		_, err := adapter.DecodeSnapshotChunk(frames)
		assert.Error(t, err, name)
	}
}

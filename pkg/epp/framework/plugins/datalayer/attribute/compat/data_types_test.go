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

package compat

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

func TestCompatCanRead(t *testing.T) {
	tests := []struct {
		name   string
		reader *Compat
		writer *Compat
		want   bool
	}{
		{name: "equal_keys", reader: &Compat{Key: "k1"}, writer: &Compat{Key: "k1"}, want: true},
		{name: "different_keys", reader: &Compat{Key: "k1"}, writer: &Compat{Key: "k2"}},
		{name: "reader_accepts_the_writer_key", reader: &Compat{Key: "k1", Accepts: []string{"k3", "k2"}}, writer: &Compat{Key: "k2"}, want: true},
		{name: "writer_accepts_the_reader_key", reader: &Compat{Key: "k1"}, writer: &Compat{Key: "k2", Accepts: []string{"k1"}}},
		{name: "reader_without_a_key", reader: &Compat{Accepts: []string{"k1"}}, writer: &Compat{Key: "k1"}},
		{name: "writer_without_a_key", reader: &Compat{Key: "k1"}, writer: &Compat{}},
		{name: "no_keys", reader: &Compat{}, writer: &Compat{}},
		{name: "nil_reader", writer: &Compat{Key: "k1"}},
		{name: "nil_writer", reader: &Compat{Key: "k1"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tt.reader.CanRead(tt.writer))
		})
	}
}

func TestDataKey(t *testing.T) {
	assert.Equal(t, plugin.NewDataKey("ec-compat", CompatExtractorType), DataKey("ec-compat", ""))
	assert.Equal(t, plugin.NewDataKey("ec-compat", "labels"), DataKey("ec-compat", "labels"))
	assert.NotEqual(t, DataKey("ec-compat", ""), DataKey("kv-compat", ""))
}

func TestCompatClone(t *testing.T) {
	original := &Compat{Key: "k1", Accepts: []string{"k2"}}

	clone, ok := original.Clone().(*Compat)
	require.True(t, ok)
	assert.Equal(t, original, clone)
	clone.Accepts[0] = "changed"
	assert.Equal(t, []string{"k2"}, original.Accepts)

	assert.Nil(t, (*Compat)(nil).Clone())
}

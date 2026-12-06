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

package request

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestIsValidRequestID(t *testing.T) {
	tests := []struct {
		name string
		id   string
		want bool
	}{
		{name: "valid_uuid", id: "00000000-0000-0000-0000-000000000002", want: true},
		{name: "valid_alphanumeric", id: "req-1", want: true},
		{name: "longest_valid", id: strings.Repeat("a", 128), want: true},
		{name: "empty", id: "", want: false},
		{name: "too_long", id: strings.Repeat("a", 129), want: false},
		{name: "space", id: "req 1", want: false},
		{name: "underscore", id: "req_1", want: false},
		{name: "punctuation", id: "req!1", want: false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, IsValidRequestID(tt.id))
		})
	}
}

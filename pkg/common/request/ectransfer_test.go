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
	"testing"

	"github.com/stretchr/testify/require"
)

func TestECDescriptor(t *testing.T) {
	desc := map[string]any{"peer_host": "h"}
	params := map[string]any{
		"":       desc,
		"image":  desc,
		"string": "h",
		"empty":  map[string]any{},
	}
	cases := []struct {
		name string
		key  string
		want map[string]any
	}{
		{name: "descriptor", key: "image", want: desc},
		{name: "empty_key", key: ""},
		{name: "missing_key", key: "other"},
		{name: "non_object", key: "string"},
		{name: "empty_object", key: "empty"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := ECDescriptor(params, tc.key)
			require.Equal(t, tc.want, got)
			require.Equal(t, tc.want != nil, ok)
		})
	}
}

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

package anthropic

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

const largeMessages = `"messages":[{"role":"user","content":[{"type":"text","text":"é\n"},{"type":"image","source":{"type":"base64","data":"`

// segmentsOf encodes raw as the Coordinator does. raw needs a value large enough to be split.
func segmentsOf(t *testing.T, raw string) [][]byte {
	t.Helper()
	body, err := reqcommon.DecodeRequestBody([]byte(raw), map[string]struct{}{"model": {}, "stream": {}})
	require.NoError(t, err)
	segments, err := reqcommon.MarshalRequestBodySegments(body)
	require.NoError(t, err)
	require.Greater(t, len(segments), 1)
	return segments
}

func TestParseSegments_MatchesParseRequest(t *testing.T) {
	messages := largeMessages + strings.Repeat("QUJD", 2000) + `"}}]}]`
	for name, tc := range map[string]struct{ path, body string }{
		"minimal":       {"/v1/messages", `{` + messages + `}`},
		"all_fields":    {"/v1/messages", `{"model":"m",` + messages + `,"system":"` + strings.Repeat(`a\n`, 2000) + `","tools":[{"name":"f","input_schema":{"b":1,"a":2}}],"max_tokens":5,"stream":true,"cache_salt":"s"}`},
		"system_blocks": {"/messages", `{` + messages + `,"system":[{"type":"text","text":"s"}]}`},
	} {
		t.Run(name, func(t *testing.T) {
			headers := map[string]string{":path": tc.path}
			segments := segmentsOf(t, tc.body)
			want, err := NewAnthropicParser().ParseRequest(t.Context(), reqcommon.JoinSegments(segments), headers)
			require.NoError(t, err)

			got, ok := NewAnthropicParser().ParseSegments(segments, headers)
			require.True(t, ok)
			require.Equal(t, want.Body.Messages.Messages(), got.Body.Messages.Messages())
			require.Equal(t, want.Body.Messages.System(), got.Body.Messages.System())
			require.Equal(t, want.Body.Messages.Tools(), got.Body.Messages.Tools())
			require.Equal(t, want.Body.Messages.CacheSalt, got.Body.Messages.CacheSalt)
			want.Body.Messages, got.Body.Messages, want.Body.RawBody = nil, nil, nil
			require.Equal(t, want, got)
		})
	}
}

// ParseRequest reads the other formats and returns the errors.
func TestParseSegments_NeedsParseRequest(t *testing.T) {
	large := strings.Repeat("a", 5000)
	messages := largeMessages + large + `"}}]}]`
	for name, tc := range map[string]struct{ path, body string }{
		"count_tokens":       {"/v1/messages/count_tokens", `{` + messages + `}`},
		"render":             {"/v1/messages/render", `{` + messages + `}`},
		"another_api":        {"/v1/chat/completions", `{` + messages + `}`},
		"empty_messages":     {"/v1/messages", `{"messages":[],"system":"` + large + `"}`},
		"messages_not_array": {"/v1/messages", `{"messages":{"a":"` + large + `"}}`},
		"salt_not_string":    {"/v1/messages", `{"cache_salt":5,` + messages + `}`},
		"stream_not_bool":    {"/v1/messages", `{"stream":"yes",` + messages + `}`},
	} {
		t.Run(name, func(t *testing.T) {
			_, ok := NewAnthropicParser().ParseSegments(segmentsOf(t, tc.body), map[string]string{":path": tc.path})
			require.False(t, ok)
		})
	}
}

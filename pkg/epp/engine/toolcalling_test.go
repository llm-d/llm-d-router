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

package engine

import (
	"bytes"
	"strconv"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/observability/toolcalling"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

func TestCompareEPPToolCallingSnapshotToBody(t *testing.T) {
	inboundBody := []byte(`{"tools":[{"function":{"name":"private","parameters":{"type":"object"}}}],"tool_choice":"required","parallel_tool_calls":true}`)
	outbound := []byte(`{"parallel_tool_calls":true,"tool_choice":"auto","tools":[{"function":{"parameters":{"type":"object"},"name":"private"}}]}`)

	parserBody := bytes.Clone(inboundBody)
	inbound, err := toolcalling.CaptureRequestJSON(reqcommon.APITypeChatCompletions, parserBody)
	require.NoError(t, err)
	parserBody[0] = 'x' // The captured snapshot remains stable if the parser's copy is changed.
	statuses, err := compareEPPToolCallingSnapshotToBody(reqcommon.APITypeChatCompletions, inbound, inboundBody, outbound)
	require.NoError(t, err)
	require.Equal(t, toolcalling.FieldStatusPreserved, statusForField(t, statuses, toolcalling.FieldTools).Status)
	require.Equal(t, toolcalling.FieldStatusChanged, statusForField(t, statuses, toolcalling.FieldToolChoice).Status)
	require.True(t, statusForField(t, statuses, toolcalling.FieldToolChoice).Observed)

	statuses, err = compareEPPToolCallingSnapshotToBody(reqcommon.APITypeChatCompletions, inbound, inboundBody, []byte(`{"tools":[`))
	require.Error(t, err)
	require.Empty(t, statuses, "a failed capture does not establish field rejection")
}

func TestCompareEPPToolCallingUnchangedBodyAllocations(t *testing.T) {
	body := []byte(`{"tools":[{"type":"function","function":{"name":"private","parameters":{"type":"object"}}}],"tool_choice":"required"}`)
	snapshot, err := toolcalling.CaptureRequestJSON(reqcommon.APITypeChatCompletions, body)
	require.NoError(t, err)
	outbound := bytes.Clone(body)
	baseline := testing.AllocsPerRun(20, func() {
		_, compareErr := toolcalling.CompareRequests(snapshot, snapshot)
		require.NoError(t, compareErr)
	})
	unchanged := testing.AllocsPerRun(20, func() {
		_, compareErr := compareEPPToolCallingSnapshotToBody(reqcommon.APITypeChatCompletions, snapshot, body, outbound)
		require.NoError(t, compareErr)
	})
	require.LessOrEqual(t, unchanged, baseline, "unchanged bodies should reuse the captured fields")
}

func BenchmarkCompareEPPToolCallingSnapshotToBody(b *testing.B) {
	for _, size := range []int{1024, 64 * 1024, 1024 * 1024} {
		plain := []byte(`{"model":"m","messages":[{"role":"user","content":"` + strings.Repeat("x", size) + `"}]}`)
		toolBody := append(bytes.Clone(plain[:len(plain)-1]), []byte(`,"tools":[{"type":"function","function":{"name":"private","parameters":{"type":"object"}}}],"tool_choice":"auto"}`)...)
		rewrittenPlain := bytes.Replace(plain, []byte(`"model":"m"`), []byte(`"model":"other"`), 1)
		for _, tt := range []struct {
			name     string
			inbound  []byte
			outbound []byte
		}{
			{name: "unchanged_tool", inbound: toolBody, outbound: bytes.Clone(toolBody)},
			{name: "changed_tool", inbound: toolBody, outbound: bytes.Replace(toolBody, []byte(`"auto"`), []byte(`"none"`), 1)},
			{name: "unchanged_non_tool", inbound: plain, outbound: bytes.Clone(plain)},
			{name: "rewritten_non_tool", inbound: plain, outbound: rewrittenPlain},
			{name: "rewritten_prompt_field_words", inbound: plain, outbound: bytes.Replace(rewrittenPlain, []byte(`"content":"`), []byte(`"content":"tools tool_choice `), 1)},
			{name: "rewritten_escaped_prompt", inbound: plain, outbound: bytes.Replace(rewrittenPlain, []byte(`"content":"`), []byte(`"content":"\u0061`), 1)},
		} {
			b.Run(tt.name+"/"+strconv.Itoa(size), func(b *testing.B) {
				snapshot, err := toolcalling.CaptureRequestJSON(reqcommon.APITypeChatCompletions, tt.inbound)
				if err != nil {
					b.Fatal(err)
				}
				b.ReportAllocs()
				b.ResetTimer()
				for b.Loop() {
					if _, err := compareEPPToolCallingSnapshotToBody(reqcommon.APITypeChatCompletions, snapshot, tt.inbound, tt.outbound); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

func TestToolCallingAPIForPath(t *testing.T) {
	tests := []struct {
		path   string
		want   reqcommon.APIType
		wantOK bool
	}{
		{path: "/v1/chat/completions", want: reqcommon.APITypeChatCompletions, wantOK: true},
		{path: "/prefix/v1/messages", want: reqcommon.APITypeMessages, wantOK: true},
		{path: "/v1/responses", want: reqcommon.APITypeResponses, wantOK: true},
		{path: "/v1/projects/demo/locations/us/endpoints/model/chat/completions", want: reqcommon.APITypeChatCompletions, wantOK: true},
		{path: "/provider/messages/", want: reqcommon.APITypeMessages, wantOK: true},
		{path: "/provider/responses?stream=true", want: reqcommon.APITypeResponses, wantOK: true},
		{path: "/v1/chat/completions/?stream=true", want: reqcommon.APITypeChatCompletions, wantOK: true},
		{path: reqcommon.PathCompletions, wantOK: false},
		{path: reqcommon.PathVLLMGenerate, wantOK: false},
		{path: reqcommon.PathSGLangGenerate, wantOK: false},
		{path: "/provider" + reqcommon.PathCompletions + "/?stream=true", wantOK: false},
		{path: "/provider" + reqcommon.PathVLLMGenerate + "/?stream=true", wantOK: false},
		{path: "/provider" + reqcommon.PathSGLangGenerate + "/?stream=true", wantOK: false},
		{path: "/v1/chat/completions/render", wantOK: false},
		{path: "/v1/messages/render", wantOK: false},
		{path: "/v1/messages/count_tokens", wantOK: false},
		{path: "/v1/responses/response-id", wantOK: false},
		{path: "/v1/notchat/completions", wantOK: false},
		{path: "/v1/notmessages", wantOK: false},
		{path: "/v1/chat/completions-extra", wantOK: false},
		{path: "/v1/embeddings?route=/v1/chat/completions", wantOK: false},
		{path: "/unknown", wantOK: false},
		{path: "", wantOK: false},
		{path: "/v1/embeddings", wantOK: false},
	}
	for _, tt := range tests {
		t.Run(tt.path, func(t *testing.T) {
			got, ok := toolCallingAPIForPath(tt.path)
			require.Equal(t, tt.wantOK, ok)
			if ok {
				require.Equal(t, tt.want, got)
			}
		})
	}
}

func statusForField(t *testing.T, statuses []toolcalling.FieldStatus, field toolcalling.Field) toolcalling.FieldStatus {
	t.Helper()
	for _, status := range statuses {
		if status.Field == field {
			return status
		}
	}
	t.Fatalf("field %q missing from status list", field)
	return toolcalling.FieldStatus{}
}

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

package openai

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
)

// segmentsOf encodes raw as the Coordinator does. raw needs a value large enough to be split.
func segmentsOf(t *testing.T, raw string) [][]byte {
	t.Helper()
	body, err := reqcommon.DecodeRequestBody([]byte(raw), map[string]struct{}{"model": {}, "stream": {}, "prompt": {}})
	require.NoError(t, err)
	segments, err := reqcommon.MarshalRequestBodySegments(body)
	require.NoError(t, err)
	require.Greater(t, len(segments), 1)
	return segments
}

// readAll returns everything a plugin can read from result, including the fields decoded on first use.
func readAll(result *fwkrh.ParseResult) map[string]any {
	body := *result.Body
	all := map[string]any{"result": *result}
	if c := body.ChatCompletions; c != nil {
		all["chat"] = []any{c.Messages(), c.Tools, c.Documents, c.Modalities, c.ChatTemplate, c.ChatTemplateKWArgs, c.CacheSalt, c.ContinueFinalMessage}
	}
	if r := body.Responses; r != nil {
		all["responses"] = []any{r.Input(), r.Instructions(), r.Tools, r.CacheSalt, r.PreviousResponseID, r.Conversation}
	}
	r := all["result"].(fwkrh.ParseResult)
	body.ChatCompletions, body.Responses, body.RawBody = nil, nil, nil
	r.Body, r.ObserveBatchPrefill = &body, nil
	all["result"], all["batch"] = r, result.ObserveBatchPrefill != nil
	return all
}

func TestParseSegments_MatchesParseRequest(t *testing.T) {
	large := strings.Repeat("QUJD", 2000)
	chat := `{"model":"m","messages":[{"role":"system","content":"é\n"},{"role":"user","content":[{"type":"text","text":"` + strings.Repeat(`a\n`, 1000) +
		`"},{"type":"image_url","image_url":{"url":"data:image/png;base64,` + large + `"}}]},{"role":"assistant","tool_calls":[{"id":"1"}]}]`
	for name, tc := range map[string]struct{ path, body string }{
		"chat":                  {"/v1/chat/completions", chat + `}`},
		"chat_all_fields":       {"/v1/chat/completions", chat + `,"stream":true,"n":3,"max_tokens":9,"max_completion_tokens":7,"cache_salt":"s","extra_key":"k","modalities":["audio"],"tools":[{"b":1,"a":2}],"documents":[{"x":"` + large + `"}],"chat_template":"` + strings.Repeat(`\u0041`, 1000) + `","chat_template_kwargs":{"n":1.50},"continue_final_message":true,"temperature":0.70,"truncate_prompt_tokens":5}`},
		"responses":             {"/v1/responses", `{"model":"m","input":[{"role":"user","content":"` + large + `"}],"instructions":"be nice","tools":null,"conversation":{"id":"c"},"truncation":"auto","max_output_tokens":4}`},
		"responses_no_v1":       {"/openai/responses", `{"model":"m","input":"` + large + `","truncation":"disabled","previous_response_id":"p"}`},
		"completions_batch":     {"/v1/completions", `{"model":"m","prompt":["a","b"],"stream":true,"suffix":` + `"` + large + `","user":{"u":"` + large + `"}}`},
		"completions_embeds":    {"/v1/completions", `{"model":"m","prompt":[1,2],"prompt_embeds":["` + large + `"],"echo":true}`},
		"default_to_completion": {"/other", `{"model":"m","prompt":"p","cache_salt":"s","metadata":{"a":"` + large + `"}}`},
	} {
		t.Run(name, func(t *testing.T) {
			headers := map[string]string{":path": tc.path}
			segments := segmentsOf(t, tc.body)
			want, err := NewOpenAIParser().ParseRequest(t.Context(), reqcommon.JoinSegments(segments), headers)
			require.NoError(t, err)

			got, ok := NewOpenAIParser().ParseSegments(segments, headers)
			require.True(t, ok)
			require.Equal(t, readAll(want), readAll(got))
		})
	}
}

// Every one of these bodies must go through ParseRequest, which reads the other formats and returns the errors.
func TestParseSegments_NeedsParseRequest(t *testing.T) {
	messages := `"messages":[{"role":"user","content":"` + strings.Repeat("a", 5000) + `"}]`
	for name, tc := range map[string]struct{ path, body string }{
		"render":              {"/v1/chat/completions/render", `{` + messages + `}`},
		"embeddings":          {"/v1/embeddings", `{"input":["` + strings.Repeat("a", 5000) + `"]}`},
		"no_messages":         {"/v1/chat/completions", `{"Messages":["` + strings.Repeat("a", 5000) + `"]}`},
		"messages_not_array":  {"/v1/chat/completions", `{"messages":"` + strings.Repeat("a", 5000) + `"}`},
		"empty_messages":      {"/v1/chat/completions", `{"messages":[ ],"x":"` + strings.Repeat("a", 5000) + `"}`},
		"stream_not_bool":     {"/v1/chat/completions", `{"stream":"yes",` + messages + `}`},
		"salt_not_string":     {"/v1/chat/completions", `{"cache_salt":5,` + messages + `}`},
		"tools_not_array":     {"/v1/chat/completions", `{"tools":{},` + messages + `}`},
		"documents_not_array": {"/v1/chat/completions", `{"documents":"d",` + messages + `}`},
		"no_input":            {"/v1/responses", `{` + messages + `}`},
		"no_prompt":           {"/v1/completions", `{` + messages + `}`},
		"empty_prompt":        {"/v1/completions", `{"prompt":"",` + messages + `}`},
		"prompt_not_text":     {"/v1/completions", `{"prompt":123,` + messages + `}`},
		"empty_prompt_list":   {"/v1/completions", `{"prompt":[],` + messages + `}`},
		"null_prompt_element": {"/v1/completions", `{"prompt":[null],` + messages + `}`},
	} {
		t.Run(name, func(t *testing.T) {
			_, ok := NewOpenAIParser().ParseSegments(segmentsOf(t, tc.body), map[string]string{":path": tc.path})
			require.False(t, ok)
		})
	}
}

// The model server rejects such messages. A plugin that reads them first must not fail.
func TestParseSegments_MalformedMessages(t *testing.T) {
	segments := segmentsOf(t, `{"messages":[{"role":5,"content":"`+strings.Repeat("a", 5000)+`"},7]}`)
	got, ok := NewOpenAIParser().ParseSegments(segments, map[string]string{":path": "/v1/chat/completions"})
	require.True(t, ok)
	require.NotPanics(t, func() { got.Body.ChatCompletions.Messages() })
}

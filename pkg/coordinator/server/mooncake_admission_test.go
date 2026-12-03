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

package server

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
)

const mooncakeChatPrefix = `{"model":"m","messages":[{"role":"user","content":"hi"}]`

// countingPrefillRunner stands in for the prefill step of a Mooncake
// pipeline and counts executions, so a test can tell an admitted request from
// one the admission check rejected before any step ran.
type countingPrefillRunner struct {
	runs int
}

func (s *countingPrefillRunner) Name() string { return steps.PrefillStepName }

func (s *countingPrefillRunner) Execute(_ context.Context, _ *pipeline.RequestContext) error {
	s.runs++
	return nil
}

func (s *countingPrefillRunner) ValidateRequest(rc *pipeline.RequestContext) error {
	return steps.ValidateMooncakeRequest(rc)
}

// newMooncakeAdmissionServer configures a server whose only step is the
// counting prefill runner and serves it on a real listener, so a test reaches
// admission through the same HTTP route a client uses.
func newMooncakeAdmissionServer(t *testing.T, runner *countingPrefillRunner) *httptest.Server {
	t.Helper()
	srv, err := New(config.ServerConfig{}, pipeline.New([]pipeline.Step{runner}),
		gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
	require.NoError(t, err)
	ts := httptest.NewServer(srv.httpServer.Handler)
	t.Cleanup(ts.Close)
	return ts
}

func postChat(t *testing.T, ts *httptest.Server, body string) *http.Response {
	t.Helper()
	resp, err := ts.Client().Post(ts.URL+reqcommon.PathChatCompletions, "application/json", strings.NewReader(body))
	require.NoError(t, err)
	return resp
}

// TestHandleInferenceMooncakeAdmissionRejectsUnsupportedRequest covers requests
// the Mooncake handoff cannot carry. Each was admitted before: the completion
// count fell back to one when it failed to parse as an integer, and the media
// scan looked at the request-form part types only, so encoder-produced embeds
// passed. Both then consumed a prefill round trip before failing.
func TestHandleInferenceMooncakeAdmissionRejectsUnsupportedRequest(t *testing.T) {
	for _, tc := range []struct {
		name, body string
	}{
		{name: "quoted_completion_count", body: mooncakeChatPrefix + `,"n":"2"}`},
		{name: "fractional_completion_count", body: mooncakeChatPrefix + `,"n":2.5}`},
		{name: "zero_completion_count", body: mooncakeChatPrefix + `,"n":0}`},
		{name: "image_embeds_part", body: `{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"hi"},{"type":"image_embeds","image_embeds":"AAAA"}]}]}`},
		{name: "audio_embeds_part", body: `{"model":"m","messages":[{"role":"user","content":[{"type":"audio_embeds","audio_embeds":"AAAA"}]}]}`},
		{name: "video_embeds_part", body: `{"model":"m","messages":[{"role":"user","content":[{"type":"video_embeds","video_embeds":"AAAA"}]}]}`},
		{name: "media_next_to_unrepresentable_number",
			body: `{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"http://10.0.0.2:8000/i.png"}},{"type":"text","text":"hi"}],"weight":1e400}]}`},
		{name: "untyped_media_next_to_unrepresentable_number",
			body: `{"model":"m","messages":[{"role":"user","content":[{"image_url":{"url":"http://10.0.0.2:8000/i.png"}},{"type":"text","text":"hi"}],"weight":1e400}]}`},
		{name: "null_typed_media_next_to_unrepresentable_number",
			body: `{"model":"m","messages":[{"role":"user","content":[{"type":null,"image_url":{"url":"http://10.0.0.2:8000/i.png"}},{"type":"text","text":"hi"}],"weight":1e400}]}`},
		{name: "messages_not_an_array", body: `{"model":"m","messages":"hi"}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			runner := &countingPrefillRunner{}
			resp := postChat(t, newMooncakeAdmissionServer(t, runner), tc.body)
			defer resp.Body.Close()
			require.Equal(t, http.StatusBadRequest, resp.StatusCode)
			require.Zero(t, runner.runs)
		})
	}
}

// TestHandleInferenceMooncakeAdmissionAdmitsSupportedRequest keeps the
// rejection from over-reaching.
func TestHandleInferenceMooncakeAdmissionAdmitsSupportedRequest(t *testing.T) {
	for _, tc := range []struct {
		name, body string
		prefills   int
	}{
		{name: "absent_completion_count", body: mooncakeChatPrefix + "}", prefills: 1},
		{name: "one_completion", body: mooncakeChatPrefix + `,"n":1}`, prefills: 1},
		{name: "text_parts_only",
			body: `{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]}`, prefills: 1},
		// A number outside float64's range is still valid JSON: the scan must
		// keep it rather than fail, or the rejection above would over-reach.
		{name: "unrepresentable_number_only",
			body: `{"model":"m","messages":[{"role":"user","content":"hi","weight":1e400}]}`, prefills: 1},
		{name: "untyped_text_part_next_to_unrepresentable_number",
			body: `{"model":"m","messages":[{"role":"user","content":[{"text":"hi"}],"weight":1e400}]}`, prefills: 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			runner := &countingPrefillRunner{}
			resp := postChat(t, newMooncakeAdmissionServer(t, runner), tc.body)
			defer resp.Body.Close()
			require.Equal(t, http.StatusOK, resp.StatusCode)
			require.Equal(t, tc.prefills, runner.runs)
		})
	}
}

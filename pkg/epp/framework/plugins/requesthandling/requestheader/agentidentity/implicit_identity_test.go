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

package agentidentity

import (
	"context"
	"encoding/json"
	"reflect"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/prometheus/client_golang/prometheus"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
)

// implicitParams uses 4-token blocks and a 4-token slack; the tests were
// written around one block of forgiveness.
const implicitParams = `{"implicitIdentity": true, "implicitIdentityConfig": {"blockSizeTokens": 4, "continuationSlackTokens": 4}}`

func newImplicitPlugin(t *testing.T) *Plugin {
	t.Helper()
	return newPluginWith(t, implicitParams, nil)
}

func newPluginWith(t *testing.T, params string, handle fwkplugin.Handle) *Plugin {
	t.Helper()
	pi, err := PluginFactory("test", json.NewDecoder(strings.NewReader(params)), handle)
	if err != nil {
		t.Fatalf("PluginFactory(%s): %v", params, err)
	}
	return pi.(*Plugin)
}

// tokens returns n distinct tokens counting up from start.
func tokens(start, n int) []uint32 {
	out := make([]uint32, n)
	for i := range out {
		out[i] = uint32(start + i)
	}
	return out
}

// identity runs one request through the plugin and returns its session,
// thread, and parent attributes.
func identity(t *testing.T, p *Plugin, headers map[string]string, ids []uint32) (session, thread, parent string) {
	t.Helper()
	r := &scheduling.InferenceRequest{TargetModel: "m", Headers: headers, Body: &fwkrequest.InferenceRequestBody{}}
	if ids != nil {
		r.Body.TokenizedRequest = fwkrequest.NewTokenizedRequest([][]uint32{ids})
	}
	if err := p.RequestHeader(t.Context(), r); err != nil {
		t.Fatalf("RequestHeader: %v", err)
	}
	session, _ = scheduling.ReadRequestAttribute[string](r, AgentIdentityKey)
	thread, _ = scheduling.ReadRequestAttribute[string](r, ThreadIDKey)
	parent, _ = scheduling.ReadRequestAttribute[string](r, ParentThreadIDKey)
	return session, thread, parent
}

// complete reports the request's end of stream to the plugin, as the director
// does when a response finishes or its stream is torn down.
func complete(t *testing.T, p *Plugin, thread string) {
	t.Helper()
	r := &scheduling.InferenceRequest{TargetModel: "m", Headers: map[string]string{}, Body: &fwkrequest.InferenceRequestBody{}}
	r.PutAttribute(ThreadIDKey, thread)
	p.ResponseBody(t.Context(), r, &fwkrh.Response{EndOfStream: true}, nil)
}

// TestImplicitIdentityKeepsHeaderIdentity: a request whose headers name a
// built-in session or a thread gets the same attributes with implicit
// identity as without it, with or without tokens, also when the built-in
// session header is listed in additionalSessionHeaders.
func TestImplicitIdentityKeepsHeaderIdentity(t *testing.T) {
	tests := []struct {
		name    string
		headers map[string]string
		prompt  []uint32
	}{
		{name: "session_and_thread", headers: map[string]string{CodexSessionHeader: "S", CodexThreadHeader: "T"}, prompt: tokens(0, 16)},
		{name: "session_only", headers: map[string]string{ClaudeCodeSessionHeader: "S"}, prompt: tokens(0, 16)},
		{name: "session_only_no_tokens", headers: map[string]string{ClaudeCodeSessionHeader: "S"}},
		{name: "thread_only", headers: map[string]string{StandardThreadHeader: "T"}, prompt: tokens(0, 16)},
		{name: "thread_and_parent", headers: map[string]string{StandardThreadHeader: "T", StandardParentThreadHeader: "P"}, prompt: tokens(0, 16)},
		{name: "claude_code_sub_agent", headers: map[string]string{ClaudeCodeSessionHeader: "S", ClaudeCodeAgentHeader: "A"}, prompt: tokens(0, 16)},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			wantSession, wantThread, wantParent := identity(t, newDefaultPlugin(t), tt.headers, tt.prompt)
			implicit := newPluginWith(t, `{"additionalSessionHeaders": ["x-claude-code-session-id"], "implicitIdentity": true, "implicitIdentityConfig": {"blockSizeTokens": 4}}`, nil)
			session, thread, parent := identity(t, implicit, tt.headers, tt.prompt)
			if session != wantSession || thread != wantThread || parent != wantParent {
				t.Errorf("got session=%q thread=%q parent=%q, want session=%q thread=%q parent=%q",
					session, thread, parent, wantSession, wantThread, wantParent)
			}
		})
	}
}

func TestImplicitIdentityContentThread(t *testing.T) {
	p := newImplicitPlugin(t)
	system := tokens(0, 8)

	session, thread, _ := identity(t, p, nil, append(system, tokens(100, 8)...))
	if thread == "" || session != thread {
		t.Fatalf("headerless request got session=%q thread=%q, want both equal to a content-derived id", session, thread)
	}
	complete(t, p, thread)
	if _, next, _ := identity(t, p, nil, append(system, tokens(100, 16)...)); next != thread {
		t.Errorf("next turn got thread %q, want %q", next, thread)
	}
	if _, other, _ := identity(t, p, nil, append(system, tokens(500, 8)...)); other == thread {
		t.Error("another conversation got the same thread")
	}
}

// TestImplicitIdentityAdditionalSessionHeader: a session from an operator-added
// header keeps the agent-identity, and the content names the thread; without
// tokens the session stays the thread.
func TestImplicitIdentityAdditionalSessionHeader(t *testing.T) {
	p := newPluginWith(t, `{"additionalSessionHeaders": ["X-Session-Id"], "implicitIdentity": true, "implicitIdentityConfig": {"blockSizeTokens": 4}}`, nil)
	headers := map[string]string{"x-session-id": "S"}

	session, thread, _ := identity(t, p, headers, tokens(0, 16))
	if session != "S" || thread == "" || thread == "S" {
		t.Fatalf("got session=%q thread=%q, want session S and a content-derived thread", session, thread)
	}
	complete(t, p, thread)
	if _, next, _ := identity(t, p, headers, tokens(0, 24)); next != thread {
		t.Errorf("next turn got thread %q, want %q", next, thread)
	}
	if session, thread, _ := identity(t, p, headers, nil); session != "S" || thread != "S" {
		t.Errorf("request without tokens got session=%q thread=%q, want S for both", session, thread)
	}
}

// TestImplicitIdentityInFlight: a request whose thread is still in flight
// starts a thread of its own; after the first turns complete, the next turn
// joins the thread whose request completed first.
func TestImplicitIdentityInFlight(t *testing.T) {
	p := newImplicitPlugin(t)
	prompt := tokens(0, 16)

	_, first, _ := identity(t, p, nil, prompt)
	_, second, _ := identity(t, p, nil, prompt)
	if second == first {
		t.Fatalf("request while the thread is in flight got thread %q, want a new one", second)
	}
	complete(t, p, first)
	complete(t, p, second)
	// Both threads are idle with identical tips; the one whose request
	// completed first takes the next turn.
	if _, next, _ := identity(t, p, nil, tokens(0, 24)); next != first {
		t.Errorf("next turn after end of stream got thread %q, want the earliest-completed %q", next, first)
	}
}

// TestImplicitIdentityAbandoned: a request rejected before dispatch frees
// its thread, so the conversation's retry joins it. The report is scoped to
// the request's own id.
func TestImplicitIdentityAbandoned(t *testing.T) {
	p := newImplicitPlugin(t)
	ctx := t.Context()

	r := &scheduling.InferenceRequest{RequestID: "r1", TargetModel: "m", Headers: map[string]string{}, Body: &fwkrequest.InferenceRequestBody{}}
	r.Body.TokenizedRequest = fwkrequest.NewTokenizedRequest([][]uint32{tokens(0, 16)})
	if err := p.RequestHeader(ctx, r); err != nil {
		t.Fatalf("RequestHeader: %v", err)
	}
	thread, _ := scheduling.ReadRequestAttribute[string](r, ThreadIDKey)
	p.RequestAbandoned(ctx, r)
	if _, retry, _ := identity(t, p, nil, tokens(0, 16)); retry != thread {
		t.Errorf("retry after abandonment got thread %q, want %q", retry, thread)
	}
}

// TestImplicitIdentityRequestScopedDone: the response hooks report the
// request's own id, so a stale report for an earlier request of the thread
// cannot free it while its next request is still being served.
func TestImplicitIdentityRequestScopedDone(t *testing.T) {
	p := newImplicitPlugin(t)
	ctx := t.Context()

	// Turn 1, request r1.
	r1 := &scheduling.InferenceRequest{RequestID: "r1", TargetModel: "m", Headers: map[string]string{}, Body: &fwkrequest.InferenceRequestBody{}}
	r1.Body.TokenizedRequest = fwkrequest.NewTokenizedRequest([][]uint32{tokens(0, 16)})
	if err := p.RequestHeader(ctx, r1); err != nil {
		t.Fatalf("RequestHeader: %v", err)
	}
	thread, _ := scheduling.ReadRequestAttribute[string](r1, ThreadIDKey)
	// r1 completes.
	p.ResponseBody(ctx, r1, &fwkrh.Response{EndOfStream: true}, nil)

	// Turn 2, request r2 on the same thread, in flight.
	r2 := &scheduling.InferenceRequest{RequestID: "r2", TargetModel: "m", Headers: map[string]string{}, Body: &fwkrequest.InferenceRequestBody{}}
	r2.Body.TokenizedRequest = fwkrequest.NewTokenizedRequest([][]uint32{tokens(0, 24)})
	if err := p.RequestHeader(ctx, r2); err != nil {
		t.Fatalf("RequestHeader: %v", err)
	}

	// A stale end of stream for r1 arrives while r2 is in flight; it must
	// not free the thread, so an identical concurrent request still forks.
	stale := &scheduling.InferenceRequest{RequestID: "r1", TargetModel: "m", Headers: map[string]string{}, Body: &fwkrequest.InferenceRequestBody{}}
	stale.PutAttribute(ThreadIDKey, thread)
	p.ResponseBody(ctx, stale, &fwkrh.Response{EndOfStream: true}, nil)
	concurrent := &scheduling.InferenceRequest{RequestID: "rc", TargetModel: "m", Headers: map[string]string{}, Body: &fwkrequest.InferenceRequestBody{}}
	concurrent.Body.TokenizedRequest = fwkrequest.NewTokenizedRequest([][]uint32{tokens(0, 24)})
	if err := p.RequestHeader(ctx, concurrent); err != nil {
		t.Fatalf("RequestHeader: %v", err)
	}
	if got, _ := scheduling.ReadRequestAttribute[string](concurrent, ThreadIDKey); got == thread {
		t.Error("a stale report for an earlier request freed the thread")
	}
	// r2's own completion frees the thread.
	r2.PutAttribute(ThreadIDKey, thread)
	p.ResponseBody(ctx, r2, &fwkrh.Response{EndOfStream: true}, nil)

	// The thread is free: the conversation's next request extends it.
	r3 := &scheduling.InferenceRequest{RequestID: "r3", TargetModel: "m", Headers: map[string]string{}, Body: &fwkrequest.InferenceRequestBody{}}
	r3.Body.TokenizedRequest = fwkrequest.NewTokenizedRequest([][]uint32{tokens(0, 32)})
	if err := p.RequestHeader(ctx, r3); err != nil {
		t.Fatalf("RequestHeader: %v", err)
	}
	got, _ := scheduling.ReadRequestAttribute[string](r3, ThreadIDKey)
	if got != thread {
		t.Errorf("next request after the stale report got thread %q, want %q", got, thread)
	}
}

// TestImplicitIdentityUnrecordedRequest: a headerless request the index does
// not record still gets a thread of its own, and no session.
func TestImplicitIdentityUnrecordedRequest(t *testing.T) {
	tests := []struct {
		name   string
		prompt []uint32
	}{
		{name: "no_tokens"},
		{name: "shorter_than_a_block", prompt: tokens(0, 3)},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := newImplicitPlugin(t)
			session, first, _ := identity(t, p, nil, tt.prompt)
			_, second, _ := identity(t, p, nil, tt.prompt)
			if session != "" || first == "" || first == second {
				t.Errorf("got session=%q and threads %q, %q; want no session and two distinct threads", session, first, second)
			}
		})
	}
}

func TestImplicitIdentityConfig(t *testing.T) {
	tests := []struct {
		name         string
		params       string
		wantImplicit bool
	}{
		{name: "defaults", params: `{"implicitIdentity": true}`, wantImplicit: true},
		{name: "zero_slack", params: `{"implicitIdentity": true, "implicitIdentityConfig": {"continuationSlackTokens": 0}}`, wantImplicit: true},
		{name: "config_not_read_when_disabled", params: `{"implicitIdentityConfig": {"blockSizeTokens": -1}}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			pi, err := PluginFactory("test", json.NewDecoder(strings.NewReader(tt.params)), nil)
			if err != nil {
				t.Fatalf("PluginFactory(%s): %v", tt.params, err)
			}
			if got := pi.(*Plugin).implicit != nil; got != tt.wantImplicit {
				t.Errorf("PluginFactory(%s) implicit identity enabled = %v, want %v", tt.params, got, tt.wantImplicit)
			}
		})
	}
}

func TestImplicitIdentityConfigRejected(t *testing.T) {
	tests := []struct {
		name   string
		params string
	}{
		{name: "publish_identity_false", params: `{"publishIdentity": false, "metrics": true, "implicitIdentity": true}`},
		{name: "negative_block_size", params: `{"implicitIdentity": true, "implicitIdentityConfig": {"blockSizeTokens": -1}}`},
		{name: "negative_slack", params: `{"implicitIdentity": true, "implicitIdentityConfig": {"continuationSlackTokens": -1}}`},
		{name: "negative_max_threads", params: `{"implicitIdentity": true, "implicitIdentityConfig": {"maxThreads": -1}}`},
		{name: "negative_eviction_ttl", params: `{"implicitIdentity": true, "implicitIdentityConfig": {"evictionTtlSeconds": -1}}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			handle := fwkplugin.NewEppHandle(t.Context(), nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
			if _, err := PluginFactory("test", json.NewDecoder(strings.NewReader(tt.params)), handle); err == nil {
				t.Errorf("PluginFactory(%s) succeeded, want an error", tt.params)
			}
		})
	}
}

func TestImplicitIdentityConsumesTokens(t *testing.T) {
	tests := []struct {
		name   string
		params string
		want   map[fwkplugin.DataKey]any
	}{
		{name: "disabled", params: `{}`},
		{
			name:   "default_token_producer",
			params: `{"implicitIdentity": true}`,
			want:   map[fwkplugin.DataKey]any{tokenizer.TokenizedPromptDataKey: fwkrequest.TokenizedRequest{}},
		},
		{
			name:   "named_token_producer",
			params: `{"implicitIdentity": true, "implicitIdentityConfig": {"tokenizedPromptProducerName": "my-tokenizer"}}`,
			want:   map[fwkplugin.DataKey]any{tokenizer.TokenizedPromptDataKey.WithNonEmptyProducerName("my-tokenizer"): fwkrequest.TokenizedRequest{}},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			consumes := newPluginWith(t, tt.params, nil).Consumes()
			if len(consumes.Required) != 0 || !reflect.DeepEqual(consumes.Optional, tt.want) {
				t.Errorf("Consumes() = %v, want optional %v", consumes, tt.want)
			}
		})
	}
}

// TestImplicitIdentityEviction: idle threads are removed in the background,
// and the removal loop stops with the plugin's context.
func TestImplicitIdentityEviction(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		params := `{"implicitIdentity": true, "implicitIdentityConfig": {"blockSizeTokens": 4, "evictionTtlSeconds": 10, "evictionSweepSeconds": 1}}`
		p := newPluginWith(t, params, fwkplugin.NewEppHandle(ctx, nil))

		_, first, _ := identity(t, p, nil, tokens(0, 16))
		time.Sleep(20 * time.Second)
		synctest.Wait()
		if _, next, _ := identity(t, p, nil, tokens(0, 24)); next == first {
			t.Error("thread idle past the TTL was not removed")
		}
		cancel()
		synctest.Wait()
	})
}

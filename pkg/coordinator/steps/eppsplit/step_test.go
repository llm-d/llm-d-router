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

package eppsplit

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/cespare/xxhash/v2"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/metrics/metricstest"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

func newStep(t *testing.T, params map[string]any) *Step {
	t.Helper()
	step, err := New(nil, params)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return step.(*Step)
}

func chatRequest(headers map[string]string, messages ...map[string]any) *pipeline.RequestContext {
	h := http.Header{}
	for k, v := range headers {
		h.Set(k, v)
	}
	items := make([]any, len(messages))
	for i, m := range messages {
		items[i] = m
	}
	raw, _ := json.Marshal(map[string]any{"model": "m", "messages": items})
	// Decode as the server does: messages stay json.RawMessage.
	body, err := reqcommon.DecodeRequestBody(raw, map[string]struct{}{reqcommon.FieldModel: {}, reqcommon.FieldStream: {}})
	if err != nil {
		panic(err)
	}
	return &pipeline.RequestContext{
		OriginalPath:    reqcommon.PathChatCompletions,
		OriginalHeaders: h,
		Model:           "m",
		Body:            body,
	}
}

func msg(role, content string) map[string]any {
	return map[string]any{"role": role, "content": content}
}

func versionOf(t *testing.T, step *Step, reqCtx *pipeline.RequestContext) string {
	t.Helper()
	if err := step.Execute(t.Context(), reqCtx); err != nil {
		t.Fatalf("Execute: %v", err)
	}
	return reqCtx.EPPVersion
}

// The version picked once reaches the gateway on every hop, replacing a value
// the client sent, so prefill and decode reach the same EPP.
func TestEveryGatewayHopCarriesThePickedVersion(t *testing.T) {
	var mu sync.Mutex
	got := map[string]string{}
	gw := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		phase := r.Header.Get(reqcommon.EPPProfileHeaderKey)
		mu.Lock()
		got[phase] = r.Header.Get(reqcommon.EPPVersionHeaderKey)
		mu.Unlock()
		if phase == gateway.PhasePrefill {
			_ = json.NewEncoder(w).Encode(map[string]any{"kv_transfer_params": map[string]any{"block_id": "b"}})
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{"message": map[string]any{"role": "assistant", "content": "ok"}}},
		})
	}))
	defer gw.Close()
	client := gateway.New(config.GatewayConfig{Address: gw.URL})

	split := newStep(t, map[string]any{"percent": map[string]any{"canary": 100}})
	prefill, err := steps.NewPrefillStep(client, map[string]any{steps.ParamKVConnector: kv.NIXL})
	if err != nil {
		t.Fatal(err)
	}
	decode, err := steps.NewDecodeStep(client, map[string]any{steps.ParamKVConnector: kv.NIXL})
	if err != nil {
		t.Fatal(err)
	}
	reqCtx := chatRequest(map[string]string{reqcommon.EPPVersionHeaderKey: "stable"}, msg("user", "hi"))
	reqCtx.ResponseWriter = httptest.NewRecorder()
	if err := pipeline.New([]pipeline.Step{split, prefill, decode}).Execute(t.Context(), reqCtx); err != nil {
		t.Fatalf("Execute: %v", err)
	}
	want := map[string]string{gateway.PhasePrefill: "canary", gateway.PhaseDecode: "canary"}
	if fmt.Sprint(got) != fmt.Sprint(want) {
		t.Fatalf("version per hop = %v, want %v", got, want)
	}
}

// Raising the percent only moves sessions onto canary: a session already
// there stays, and the share follows the percent.
func TestSessionsStayOnVersionWhileRamping(t *testing.T) {
	const sessions = 4000
	pick := func(percent float64) map[int]bool {
		step := newStep(t, map[string]any{"percent": map[string]any{"canary": percent}})
		out := map[int]bool{}
		for i := range sessions {
			headers := map[string]string{reqcommon.SessionIDHeaderKey: fmt.Sprintf("s-%d", i)}
			first := versionOf(t, step, chatRequest(headers, msg("user", "a")))
			// A later turn with another body keeps the session's version.
			if again := versionOf(t, step, chatRequest(headers, msg("user", "b"), msg("assistant", "c"), msg("user", "d"))); again != first {
				t.Fatalf("session %d moved from %q to %q", i, first, again)
			}
			out[i] = first == "canary"
		}
		return out
	}
	at10, at30 := pick(10), pick(30)
	n10, n30 := 0, 0
	for i := range sessions {
		if at10[i] {
			n10++
			if !at30[i] {
				t.Fatalf("session %d left canary when the percent rose", i)
			}
		}
		if at30[i] {
			n30++
		}
	}
	for _, c := range []struct{ got, percent int }{{n10, 10}, {n30, 30}} {
		if share := 100 * c.got / sessions; share < c.percent-3 || share > c.percent+3 {
			t.Errorf("canary share %d%%, want about %d%%", share, c.percent)
		}
	}
}

func TestNewRejectsInvalidSplit(t *testing.T) {
	for name, tc := range map[string]struct {
		params map[string]any
		want   string
	}{
		"percents_over_100":  {map[string]any{"percent": map[string]any{"a": 60, "b": 50}}, "more than 100"},
		"route_without_to":   {map[string]any{"routes": []any{map[string]any{"values": []any{"x"}}}}, "routes[0].to"},
		"unknown_field":      {map[string]any{"percents": map[string]any{"a": 1}}, "unknown field"},
		"version_header":     {map[string]any{"header": "x-team"}, "unknown field"},
		"percent_case_twice": {map[string]any{"percent": map[string]any{"Canary": 5, "canary": 5}}, "twice"},
		"kv_connector":       {map[string]any{"kv_connector": "x"}, "unknown field"},
		"ec_connector":       {map[string]any{"ec_connector": "x"}, "unknown field"},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := New(nil, tc.params)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("New error = %v, want one containing %q", err, tc.want)
			}
		})
	}
}

func rawRequest(t *testing.T, headers map[string]string, path, body string) *pipeline.RequestContext {
	t.Helper()
	h := http.Header{}
	for k, v := range headers {
		h.Set(k, v)
	}
	parsed, err := reqcommon.DecodeRequestBody([]byte(body), map[string]struct{}{reqcommon.FieldModel: {}, reqcommon.FieldStream: {}})
	if err != nil {
		t.Fatal(err)
	}
	return &pipeline.RequestContext{OriginalPath: path, OriginalHeaders: h, Model: "m", Body: parsed}
}

// Every API keys a conversation on its turns up to the first user message,
// so a later turn gets the first turn's key and another conversation does not.
func TestConversationKeyPerAPI(t *testing.T) {
	for name, tc := range map[string]struct{ first, later, other string }{
		"chat_completions": {
			`{"model":"m","messages":[{"role":"system","content":"s"},{"role":"user","content":"task 1"}]}`,
			`{"model":"m","messages":[{"role":"system","content":"s"},{"role":"user","content":"task 1"},{"role":"assistant","content":"ok"},{"role":"user","content":"more"}]}`,
			`{"model":"m","messages":[{"role":"system","content":"s"},{"role":"user","content":"task 2"}]}`,
		},
		"anthropic_messages": {
			`{"model":"m","system":"s","messages":[{"role":"user","content":[{"type":"text","text":"task 1"}]}]}`,
			`{"model":"m","system":"s","messages":[{"role":"user","content":[{"type":"text","text":"task 1"}]},{"role":"assistant","content":"ok"},{"role":"user","content":"more"}]}`,
			`{"model":"m","system":"s","messages":[{"role":"user","content":[{"type":"text","text":"task 2"}]}]}`,
		},
		"responses_string_then_items": {
			`{"model":"m","instructions":"s","input":"task 1"}`,
			`{"model":"m","instructions":"s","input":[{"role":"user","content":"task 1"},{"type":"message","role":"assistant","content":"ok"},{"role":"user","content":"more"}]}`,
			`{"model":"m","instructions":"s","input":"task 2"}`,
		},
		// The string input is decoded and the later item's content stays raw;
		// both must reach one form whatever characters or escapes they hold.
		"responses_html_characters": {
			`{"model":"m","input":"is a<b && b>c?"}`,
			`{"model":"m","input":[{"role":"user","content":"is a<b && b>c?"},{"role":"assistant","content":"ok"},{"role":"user","content":"more"}]}`,
			`{"model":"m","input":"is a<b || b>c?"}`,
		},
		"responses_escaped_non_ascii": {
			`{"model":"m","input":"5 € a/b"}`,
			`{"model":"m","input":[{"role":"user","content":"5 \u20ac a\/b"},{"role":"assistant","content":"ok"},{"role":"user","content":"more"}]}`,
			`{"model":"m","input":"5 $ a/b"}`,
		},
		"billing_block": {
			`{"model":"m","system":[{"type":"text","text":"x-anthropic-billing-header: cch=11111;"},{"type":"text","text":"s"}],"messages":[{"role":"user","content":"task 1"}]}`,
			`{"model":"m","system":[{"type":"text","text":"x-anthropic-billing-header: cch=22222;"},{"type":"text","text":"s"}],"messages":[{"role":"user","content":"task 1"},{"role":"assistant","content":"ok"},{"role":"user","content":"more"}]}`,
			`{"model":"m","system":[{"type":"text","text":"x-anthropic-billing-header: cch=11111;"},{"type":"text","text":"s2"}],"messages":[{"role":"user","content":"task 1"}]}`,
		},
		"billing_line_in_system_message": {
			`{"model":"m","messages":[{"role":"system","content":"x-anthropic-billing-header: cch=11111;\ns"},{"role":"user","content":"task 1"}]}`,
			`{"model":"m","messages":[{"role":"system","content":"x-anthropic-billing-header: cch=22222;\ns"},{"role":"user","content":"task 1"},{"role":"assistant","content":"ok"},{"role":"user","content":"more"}]}`,
			`{"model":"m","messages":[{"role":"system","content":"x-anthropic-billing-header: cch=11111;\ns2"},{"role":"user","content":"task 1"}]}`,
		},
		"billing_line_in_instructions": {
			`{"model":"m","instructions":"x-anthropic-billing-header: cch=11111;\ns","input":"task 1"}`,
			`{"model":"m","instructions":"x-anthropic-billing-header: cch=22222;\ns","input":[{"role":"user","content":"task 1"},{"role":"assistant","content":"ok"},{"role":"user","content":"more"}]}`,
			`{"model":"m","instructions":"x-anthropic-billing-header: cch=11111;\ns2","input":"task 1"}`,
		},
		// Only system text carries the billing line: in a user message it is
		// text like any other.
		"billing_line_from_user": {
			`{"model":"m","messages":[{"role":"user","content":"x-anthropic-billing-header: 1"}]}`,
			`{"model":"m","messages":[{"role":"user","content":"x-anthropic-billing-header: 1"},{"role":"assistant","content":"ok"},{"role":"user","content":"more"}]}`,
			`{"model":"m","messages":[{"role":"user","content":"x-anthropic-billing-header: 2"}]}`,
		},
		"cache_control_leaves_text": {
			`{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"task 1","cache_control":{"type":"ephemeral"}}]}]}`,
			`{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"task 1"}]},{"role":"assistant","content":"ok"},{"role":"user","content":[{"type":"text","text":"more","cache_control":{"type":"ephemeral"}}]}]}`,
			`{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"task 2","cache_control":{"type":"ephemeral"}}]}]}`,
		},
		"cache_control_leaves_image": {
			`{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"look"},{"type":"image","source":{"type":"url","url":"http://a"},"cache_control":{"type":"ephemeral"}}]}]}`,
			`{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"look"},{"type":"image","source":{"type":"url","url":"http://a"}}]},{"role":"assistant","content":"ok"},{"role":"user","content":"more"}]}`,
			`{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"look"},{"type":"image","source":{"type":"url","url":"http://b"},"cache_control":{"type":"ephemeral"}}]}]}`,
		},
		"string_then_text_part": {
			`{"model":"m","messages":[{"role":"user","content":"task 1"}]}`,
			`{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"task 1"}]},{"role":"assistant","content":"ok"},{"role":"user","content":"more"}]}`,
			`{"model":"m","messages":[{"role":"user","content":"task 2"}]}`,
		},
		"responses_string_then_text_part": {
			`{"model":"m","input":"task 1"}`,
			`{"model":"m","input":[{"role":"user","content":[{"type":"input_text","text":"task 1"}]},{"role":"assistant","content":[{"type":"output_text","text":"ok"}]},{"role":"user","content":"more"}]}`,
			`{"model":"m","input":"task 2"}`,
		},
	} {
		t.Run(name, func(t *testing.T) {
			key := func(body string) uint64 {
				k, ok := conversationKey(rawRequest(t, nil, "", body).Body)
				if !ok {
					t.Fatalf("no conversation key for %s", body)
				}
				return k
			}
			if key(tc.first) != key(tc.later) {
				t.Fatal("a later turn got another key than the first turn")
			}
			if key(tc.first) == key(tc.other) {
				t.Fatal("two conversations got the same key")
			}
		})
	}
}

// epp_split_total names what decided each pick.
func TestPickSourceIsCounted(t *testing.T) {
	reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
	step := newStep(t, map[string]any{
		"percent": map[string]any{"canary": 50},
		"routes":  []any{map[string]any{"values": []any{"team-dev"}, "to": "canary"}},
	})
	// canary at 0% leaves one version with a share: no key is needed.
	single := newStep(t, map[string]any{"percent": map[string]any{"canary": 0}})
	versionOf(t, step, chatRequest(map[string]string{metadata.FlowFairnessIDKey: "team-dev"}, msg("user", "q")))
	versionOf(t, step, chatRequest(map[string]string{reqcommon.SessionIDHeaderKey: "s"}, msg("user", "q")))
	versionOf(t, step, chatRequest(nil, msg("user", "q")))
	versionOf(t, step, rawRequest(t, nil, "", `{"model":"m","prompt":"no turns"}`))
	versionOf(t, single, chatRequest(nil, msg("user", "q")))
	got := map[string]float64{}
	families, err := reg.Gather()
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range families {
		if f.GetName() != "llm_d_coordinator_epp_split_total" {
			continue
		}
		for _, m := range f.GetMetric() {
			for _, l := range m.GetLabel() {
				if l.GetName() == "source" {
					got[l.GetValue()] += m.GetCounter().GetValue()
				}
			}
		}
	}
	want := map[string]float64{sourceRoute: 1, sourceSession: 1, sourcePrefix: 1, sourceRandom: 1, sourceSingle: 1}
	if fmt.Sprint(got) != fmt.Sprint(want) {
		t.Fatalf("picks by source = %v, want %v", got, want)
	}
}

// Routes win over percent, on the fairness ID by default (also under its
// deprecated name) or on a configured header, case-insensitively.
func TestRouteMatching(t *testing.T) {
	fairness := newStep(t, map[string]any{
		"percent": map[string]any{"canary": 0},
		"routes":  []any{map[string]any{"values": []any{"team-dev"}, "to": "canary"}},
	})
	custom := newStep(t, map[string]any{"routes": []any{map[string]any{"header": "X-Team", "values": []any{"a"}, "to": "canary"}}})
	overlap := newStep(t, map[string]any{"routes": []any{
		map[string]any{"values": []any{"team-dev"}, "to": "first"},
		map[string]any{"values": []any{"team-dev", "team-x"}, "to": "second"},
	}})
	for name, tc := range map[string]struct {
		step    *Step
		headers map[string]string
		want    string
	}{
		"fairness_id":            {fairness, map[string]string{metadata.FlowFairnessIDKey: "team-dev"}, "canary"},
		"deprecated_fairness_id": {fairness, map[string]string{metadata.OldFlowFairnessIDKey: "team-dev"}, "canary"},
		"other_tenant":           {fairness, map[string]string{metadata.FlowFairnessIDKey: "team-x"}, DefaultVersion},
		"custom_header":          {custom, map[string]string{"x-team": "a"}, "canary"},
		"first_match_wins":       {overlap, map[string]string{metadata.FlowFairnessIDKey: "team-dev"}, "first"},
	} {
		t.Run(name, func(t *testing.T) {
			if v := versionOf(t, tc.step, chatRequest(tc.headers, msg("user", "q"))); v != tc.want {
				t.Fatalf("version = %q, want %q", v, tc.want)
			}
		})
	}
}

// Version names are lowercased as the config loader lowercases percent
// keys, so a route, default and percent naming one version in other case
// send one header value.
func TestVersionNamesAreLowercased(t *testing.T) {
	step := newStep(t, map[string]any{
		"default": "Stable-V1",
		"percent": map[string]any{"Canary-V2": 10, "stable-v1": 80},
		"routes":  []any{map[string]any{"values": []any{"team-a"}, "to": "Canary-V2"}},
	})
	if want := map[string]float64{"canary-v2": 10, "stable-v1": 90}; fmt.Sprint(step.state.split.shares) != fmt.Sprint(want) {
		t.Fatalf("shares = %v, want %v", step.state.split.shares, want)
	}
	reqCtx := chatRequest(map[string]string{metadata.FlowFairnessIDKey: "team-a", reqcommon.EPPVersionHeaderKey: "stable"}, msg("user", "q"))
	if err := step.Execute(t.Context(), reqCtx); err != nil {
		t.Fatal(err)
	}
	if got := reqCtx.ForwardedHeaders()[reqcommon.EPPVersionHeaderKey]; got != "canary-v2" {
		t.Fatalf("%s = %q, want canary-v2", reqcommon.EPPVersionHeaderKey, got)
	}
}

// The share percent does not list goes to default, on top of default's own
// percent.
func TestDefaultGetsTheRest(t *testing.T) {
	step := newStep(t, map[string]any{"percent": map[string]any{"stable": 20, "canary": 30}})
	if want := map[string]float64{"canary": 30, "stable": 70}; fmt.Sprint(step.state.split.shares) != fmt.Sprint(want) {
		t.Fatalf("shares = %v, want %v", step.state.split.shares, want)
	}
}

// The first session header present keys the pick.
func TestSessionHeadersInOrder(t *testing.T) {
	step := newStep(t, map[string]any{"session_headers": []any{"x-a", "x-b"}})
	for name, tc := range map[string]struct {
		headers map[string]string
		want    string
	}{
		"both":   {map[string]string{"x-a": "one", "x-b": "two"}, "one"},
		"second": {map[string]string{"x-b": "two"}, "two"},
	} {
		t.Run(name, func(t *testing.T) {
			key, source := step.state.key(chatRequest(tc.headers, msg("user", "q")))
			if source != sourceSession || key != xxhash.Sum64String(tc.want) {
				t.Fatalf("key by %q, want the session header %q", source, tc.want)
			}
		})
	}
}

// With no percent and no routes there is no split: every request goes to
// default, with no key needed.
func TestNoSplitSendsAllToDefault(t *testing.T) {
	step := newStep(t, map[string]any{})
	if version, source := step.state.pick(chatRequest(nil, msg("user", "q"))); version != DefaultVersion || source != sourceSingle {
		t.Fatalf("pick = %q by %q, want %q by %q", version, source, DefaultVersion, sourceSingle)
	}
}

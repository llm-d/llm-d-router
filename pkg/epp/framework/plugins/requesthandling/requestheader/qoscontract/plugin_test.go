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

package qoscontract

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"strconv"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

type fakeClock struct{ t time.Time }

func (c *fakeClock) now() time.Time { return c.t }

func testParams() Parameters {
	p := defaultParameters()
	p.Mode = ModeEnforceLimits
	p.Classes = []ClassConfig{
		{Name: "critical", Priority: 100},
		{Name: "standard", Priority: 10},
		{Name: "batch", Priority: -10},
	}
	p.DefaultTeam = TeamConfig{Class: "standard"}
	p.Teams = []TeamConfig{
		{ID: "team-a", Class: "critical", MaxConcurrency: 2, MaxPromptTokens: 1000, MaxOutputTokens: 100},
		{ID: "team-b", Class: "batch", MaxConcurrency: 1, MaxPromptTokens: 1000, MaxOutputTokens: 100},
		{ID: "team-d", Class: "batch", DailyTokens: 500},
		{ID: "team-r", Class: "batch", MaxReqsPerSec: 1},
		{ID: "team-i", Class: "batch", MaxInputTokensPerSec: 100},
		{ID: "team-u", Class: "batch", MaxUncachedTokensPerSec: 100},
	}
	return p
}

func newTestPlugin(t *testing.T, mutate func(*Parameters)) (*Plugin, *fakeClock) {
	t.Helper()
	params := testParams()
	if mutate != nil {
		mutate(&params)
	}
	clock := &fakeClock{t: time.Date(2026, 10, 22, 12, 0, 0, 0, time.UTC)}
	p, err := newPlugin("qos", params, clock.now)
	require.NoError(t, err)
	return p, clock
}

// usage returns a team's committed in-flight requests and daily weighted tokens.
func usage(p *Plugin, team string) (inflight int, daily float64) {
	st := p.teams[team]
	st.mu.Lock()
	defer st.mu.Unlock()
	return st.inflight, st.dailyUsed
}

var nextRequestID atomic.Int64

// newRequest builds a request of roughly promptTokens prompt tokens and an output cap of maxOut.
func newRequest(team string, promptTokens int, maxOut int64) *fwksched.InferenceRequest {
	headers := map[string]string{}
	if team != "" {
		headers[metadata.FlowFairnessIDKey] = team
	}
	return &fwksched.InferenceRequest{
		RequestID:        "req-" + strconv.FormatInt(nextRequestID.Add(1), 10),
		Headers:          headers,
		RequestSizeBytes: promptTokens * fwkrequest.BytesPerToken,
		Body:             &fwkrequest.InferenceRequestBody{MaxOutputTokens: &maxOut},
	}
}

// servedPriority returns the priority the director applies after the plugin runs: the produced
// PriorityKey, or the request's own priority when the plugin produced none.
func servedPriority(req *fwksched.InferenceRequest) int {
	if p, ok := fwksched.ReadRequestAttribute[int](req, fwkrh.PriorityKey); ok {
		return p
	}
	return req.Objectives.Priority
}

// servedFairnessID returns the fairness ID the director applies after the plugin runs: the
// request's own fairness ID, or the produced TenantKey when the request has none.
func servedFairnessID(req *fwksched.InferenceRequest) string {
	if req.FairnessID != "" {
		return req.FairnessID
	}
	tenant, _ := fwksched.ReadRequestAttribute[string](req, fwkrh.TenantKey)
	return tenant
}

// servedClass returns the service class name the plugin published for the request.
func servedClass(req *fwksched.InferenceRequest) string {
	class, _ := fwksched.ReadRequestAttribute[string](req, fwkrh.QoSClassKey)
	return class
}

func complete(p *Plugin, req *fwksched.InferenceRequest, prompt, completion int) {
	resp := &fwkrh.Response{EndOfStream: true}
	resp.Usage.PromptTokens = prompt
	resp.Usage.CompletionTokens = completion
	p.ResponseBody(context.Background(), req, resp, nil)
}

func requireCode(t *testing.T, err error, code string) errcommon.Error {
	t.Helper()
	var e errcommon.Error
	require.True(t, errors.As(err, &e), "want errcommon.Error, got %v", err)
	require.Equal(t, code, e.Code)
	return e
}

func TestFactory(t *testing.T) {
	raw := `{"classes":[{"name":"critical","priority":100},{"name":"batch","priority":-1}],
		"defaultTeam":{"class":"batch"},
		"rateWindow":"2s",
		"teams":[{"id":"a","class":"critical","maxConcurrency":3,"dailyTokens":1000,"maxReqsPerSec":5,"rateWindow":"10s",
				"maxInputTokensPerSec":100,"maxUncachedTokensPerSec":50},
			{"id":"b","class":"batch","maxReqsPerSec":5,"maxInputTokensPerSec":100}]}`
	got, err := PluginFactory("qos", fwkplugin.StrictDecoder(json.RawMessage(raw)), nil)
	require.NoError(t, err)
	p := got.(*Plugin)
	assert.Equal(t, "qos", p.TypedName().Name)
	assert.Equal(t, 3, p.teams["a"].cfg.MaxConcurrency)
	assert.InDelta(t, 1000, p.teams["a"].cfg.DailyTokens, 1e-9)
	assert.Equal(t, 10*time.Second, p.teams["a"].rate.window, "a team rateWindow overrides the plugin's")
	assert.Len(t, p.teams["a"].rate.times, 50)
	assert.Equal(t, 2*time.Second, p.teams["b"].rate.window, "a team without rateWindow uses the plugin's")
	assert.Len(t, p.teams["b"].rate.times, 10)
	assert.Nil(t, p.defaultTeam.rate, "no rate commit, no window")
	assert.InDelta(t, 1000, p.teams["a"].inputRate.capacity, 1e-9, "the burst is the rate over the team's rateWindow")
	assert.InDelta(t, 500, p.teams["a"].uncachedRate.capacity, 1e-9)
	assert.InDelta(t, 200, p.teams["b"].inputRate.capacity, 1e-9, "the burst is the rate over the plugin's rateWindow")
	assert.Nil(t, p.teams["b"].uncachedRate, "no token-rate commit, no bucket")
	assert.Nil(t, p.defaultTeam.inputRate)
	assert.True(t, p.reportOnly, "decisions are recorded, not applied, unless mode is enforce-limits")
}

func TestFactory_InvalidConfig(t *testing.T) {
	cases := map[string]string{
		"no classes":                `{"defaultTeam":{"class":"x"}}`,
		"unknown default":           `{"classes":[{"name":"a","priority":1}],"defaultTeam":{"class":"b"}}`,
		"non-decreasing":            `{"classes":[{"name":"a","priority":1},{"name":"b","priority":1}],"defaultTeam":{"class":"a"}}`,
		"duplicate class":           `{"classes":[{"name":"a","priority":2},{"name":"a","priority":1}],"defaultTeam":{"class":"a"}}`,
		"bad mode":                  `{"mode":"dry","classes":[{"name":"a","priority":1}],"defaultTeam":{"class":"a"}}`,
		"zero output weight":        `{"outputTokenWeight":0,"classes":[{"name":"a","priority":1}],"defaultTeam":{"class":"a"}}`,
		"negative limit":            `{"classes":[{"name":"a","priority":1}],"defaultTeam":{"class":"a"},"teams":[{"id":"t","class":"a","maxConcurrency":-1}]}`,
		"duplicate team":            `{"classes":[{"name":"a","priority":1}],"defaultTeam":{"class":"a"},"teams":[{"id":"t","class":"a"},{"id":"t","class":"a"}]}`,
		"team without id":           `{"classes":[{"name":"a","priority":1}],"defaultTeam":{"class":"a"},"teams":[{"class":"a"}]}`,
		"unknown field strict":      `{"classes":[{"name":"a","priority":1}],"defaultTeam":{"class":"a"},"bogus":1}`,
		"removed rate commit":       `{"classes":[{"name":"a","priority":1}],"defaultTeam":{"class":"a"},"teams":[{"id":"t","class":"a","commitTokensPerMinute":1000}]}`,
		"team named default":        `{"classes":[{"name":"a","priority":1}],"defaultTeam":{"class":"a"},"teams":[{"id":"default","class":"a"}]}`,
		"team named as defaultTeam": `{"classes":[{"name":"a","priority":1}],"defaultTeam":{"id":"anon","class":"a"},"teams":[{"id":"anon","class":"a"}]}`,
		"negative rate":             `{"classes":[{"name":"a","priority":1}],"defaultTeam":{"class":"a"},"teams":[{"id":"t","class":"a","maxReqsPerSec":-1}]}`,
		"rate allows no request":    `{"classes":[{"name":"a","priority":1}],"defaultTeam":{"class":"a"},"teams":[{"id":"t","class":"a","maxReqsPerSec":0.5}]}`,
		"rate above window cap":     `{"rateWindow":"1h","classes":[{"name":"a","priority":1}],"defaultTeam":{"class":"a"},"teams":[{"id":"t","class":"a","maxReqsPerSec":1000}]}`,
		"zero plugin rate window":   `{"rateWindow":"0s","classes":[{"name":"a","priority":1}],"defaultTeam":{"class":"a"}}`,
		"zero team rate window":     `{"classes":[{"name":"a","priority":1}],"defaultTeam":{"class":"a"},"teams":[{"id":"t","class":"a","maxReqsPerSec":1,"rateWindow":"0s"}]}`,
		"rate window without rate":  `{"classes":[{"name":"a","priority":1}],"defaultTeam":{"class":"a"},"teams":[{"id":"t","class":"a","rateWindow":"60s"}]}`,
		"bad rate window":           `{"rateWindow":"soon","classes":[{"name":"a","priority":1}],"defaultTeam":{"class":"a"}}`,
		"default team rate":         `{"classes":[{"name":"a","priority":1}],"defaultTeam":{"class":"a","maxReqsPerSec":0.5}}`,
		"negative input rate":       `{"classes":[{"name":"a","priority":1}],"defaultTeam":{"class":"a"},"teams":[{"id":"t","class":"a","maxInputTokensPerSec":-1}]}`,
		"negative uncached rate":    `{"classes":[{"name":"a","priority":1}],"defaultTeam":{"class":"a"},"teams":[{"id":"t","class":"a","maxUncachedTokensPerSec":-1}]}`,
		"input rate allows none":    `{"classes":[{"name":"a","priority":1}],"defaultTeam":{"class":"a"},"teams":[{"id":"t","class":"a","maxInputTokensPerSec":0.5}]}`,
		"uncached rate allows none": `{"rateWindow":"100ms","classes":[{"name":"a","priority":1}],"defaultTeam":{"class":"a","maxUncachedTokensPerSec":5}}`,
	}
	for name, raw := range cases {
		t.Run(name, func(t *testing.T) {
			_, err := PluginFactory("qos", fwkplugin.StrictDecoder(json.RawMessage(raw)), nil)
			require.Error(t, err)
		})
	}
}

func TestRequestHeader_ServesAtCommittedClass(t *testing.T) {
	p, _ := newTestPlugin(t, nil)
	req := newRequest("team-a", 100, 50)

	require.NoError(t, p.RequestHeader(t.Context(), req))

	assert.Equal(t, 100, servedPriority(req))
	assert.Equal(t, "team-a", servedFairnessID(req))
	inflight, daily := usage(p, "team-a")
	assert.Equal(t, 1, inflight)
	assert.InDelta(t, 200, daily, 1e-9, "reserve = 100 + 2*50")

	resp := &fwkrh.Response{Headers: map[string]string{}}
	p.ResponseHeader(t.Context(), req, resp, nil)
	assert.Equal(t, "critical", resp.Headers[ClassHeader])
	assert.Equal(t, "1", resp.Headers[ConcurrencyRemainingHeader])
}

func TestRequestHeader_UnknownTeamUsesDefault(t *testing.T) {
	p, _ := newTestPlugin(t, nil)
	req := newRequest("stranger", 10, 10)
	require.NoError(t, p.RequestHeader(t.Context(), req))
	assert.Equal(t, 10, servedPriority(req))
	assert.Equal(t, "stranger", servedFairnessID(req), "the team header still identifies the flow")

	anon := newRequest("", 10, 10)
	require.NoError(t, p.RequestHeader(t.Context(), anon))
	assert.Equal(t, 10, servedPriority(anon))
	assert.Empty(t, servedFairnessID(anon), "the director assigns the default flow")
}

func TestRequestHeader_ExplicitFairnessIDIsKept(t *testing.T) {
	p, _ := newTestPlugin(t, nil)
	req := newRequest("team-a", 10, 10)
	req.FairnessID = "session-42"
	require.NoError(t, p.RequestHeader(t.Context(), req))
	assert.Equal(t, "session-42", servedFairnessID(req))
	_, produced := req.GetAttribute(fwkrh.TenantKey)
	assert.False(t, produced, "a request with a fairness ID gets no tenant")
}

func TestProducesPriorityTenantAndClass(t *testing.T) {
	p, _ := newTestPlugin(t, nil)
	assert.Equal(t, map[fwkplugin.DataKey]any{
		fwkrh.PriorityKey: 0,
		fwkrh.TenantKey:   "",
		fwkrh.QoSClassKey: "",
	}, p.Produces())
}

// TestRequestHeader_PublishesClassName verifies that the class name is published in both modes, so
// a scheduling plugin reads the same class name whichever mode the plugin runs in.
func TestRequestHeader_PublishesClassName(t *testing.T) {
	for _, mode := range []string{ModeEnforceLimits, ModeReportOnly} {
		t.Run(mode, func(t *testing.T) {
			p, _ := newTestPlugin(t, func(params *Parameters) { params.Mode = mode })

			within := newRequest("team-a", 10, 10)
			require.NoError(t, p.RequestHeader(t.Context(), within))
			assert.Equal(t, "critical", servedClass(within), "the committed class")

			over := newRequest("team-a", 5000, 10)
			require.NoError(t, p.RequestHeader(t.Context(), over))
			assert.Equal(t, "standard", servedClass(over), "the class below the committed one")

			unknown := newRequest("stranger", 10, 10)
			require.NoError(t, p.RequestHeader(t.Context(), unknown))
			assert.Equal(t, "standard", servedClass(unknown), "the default team's class")
		})
	}
}

// TestRequestHeader_PublishesClassForARejectedRequest verifies that a request the plugin rejects
// carries the class its team is committed to, so that a scheduling plugin reads a class in
// report-only mode, where the request still reaches scheduling.
func TestRequestHeader_PublishesClassForARejectedRequest(t *testing.T) {
	for _, mode := range []string{ModeEnforceLimits, ModeReportOnly} {
		t.Run(mode, func(t *testing.T) {
			p, _ := newTestPlugin(t, func(params *Parameters) { params.Mode = mode })

			// team-b is committed to the lowest class, so a request over its size limit is
			// rejected instead of moved down a class.
			rejected := newRequest("team-b", 5000, 10)
			err := p.RequestHeader(t.Context(), rejected)
			if mode == ModeEnforceLimits {
				require.Error(t, err)
			} else {
				require.NoError(t, err, "a would-be rejection is recorded, not applied")
			}
			assert.Equal(t, "batch", servedClass(rejected), "the class the team is committed to")
		})
	}
}

func TestDeclaredPriorities(t *testing.T) {
	tests := []struct {
		name string
		mode string
		want []int
	}{
		{name: "enforce-limits declares the class priorities", mode: ModeEnforceLimits, want: []int{100, 10, -10}},
		{name: "report-only declares none", mode: ModeReportOnly, want: nil},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			p, _ := newTestPlugin(t, func(params *Parameters) { params.Mode = tc.mode })
			assert.Equal(t, tc.want, p.DeclaredPriorities())
		})
	}
}

func TestRequestHeader_OverSizeLimitDowngradesOneClass(t *testing.T) {
	p, _ := newTestPlugin(t, nil)

	for name, req := range map[string]*fwksched.InferenceRequest{
		"prompt": newRequest("team-a", 2000, 10),
		"output": newRequest("team-a", 10, 500),
	} {
		require.NoError(t, p.RequestHeader(t.Context(), req), name)
		assert.Equal(t, 10, servedPriority(req), "%s above the size limit moves to the next class", name)

		resp := &fwkrh.Response{Headers: map[string]string{}}
		p.ResponseHeader(t.Context(), req, resp, nil)
		assert.Equal(t, "standard", resp.Headers[ClassHeader], name)
		complete(p, req, 10, 10)
	}

	inflight, daily := usage(p, "team-a")
	assert.Equal(t, 0, inflight, "an oversized request holds no slot")
	assert.InDelta(t, 0, daily, 1e-9, "an oversized request is not charged to the budget")
}

func TestRequestHeader_LowestClassOverSizeLimitRejects(t *testing.T) {
	p, _ := newTestPlugin(t, nil)

	e := requireCode(t, p.RequestHeader(t.Context(), newRequest("team-b", 2000, 10)), errcommon.BadRequest)
	assert.Equal(t, string(errcommon.RequestDroppedReasonSizeLimit), e.Headers[errcommon.RequestDroppedReasonHeaderKey])
	assert.Equal(t, "batch", e.Headers[ClassHeader])

	_ = requireCode(t, p.RequestHeader(t.Context(), newRequest("team-b", 10, 500)), errcommon.BadRequest)

	inflight, _ := usage(p, "team-b")
	assert.Equal(t, 0, inflight, "a rejected request holds no slot")
}

func TestRequestHeader_MissingOutputCapReservesTeamMax(t *testing.T) {
	p, _ := newTestPlugin(t, nil)
	req := newRequest("team-a", 100, 0)
	req.Body.MaxOutputTokens = nil
	require.NoError(t, p.RequestHeader(t.Context(), req))
	_, daily := usage(p, "team-a")
	assert.InDelta(t, 300, daily, 1e-9, "reserve = 100 + 2*100 (team maxOutputTokens)")
}

// TestRequestHeader_NegativeOutputCap verifies that a negative output cap, which a parser produces
// from an out-of-range max_tokens (1e300 converts to MinInt64 on amd64), is over the size limit
// and never makes a negative reservation that frees daily budget.
func TestRequestHeader_NegativeOutputCap(t *testing.T) {
	t.Run("over the size limit", func(t *testing.T) {
		p, _ := newTestPlugin(t, nil)
		req := newRequest("team-a", 100, math.MinInt64)
		require.NoError(t, p.RequestHeader(t.Context(), req))
		inflight, daily := usage(p, "team-a")
		assert.Equal(t, 0, inflight, "a downgraded request holds no slot")
		assert.InDelta(t, 0, daily, 1e-9, "a downgraded request is not charged")
		resp := &fwkrh.Response{Headers: map[string]string{}}
		p.ResponseHeader(t.Context(), req, resp, nil)
		assert.Equal(t, "standard", resp.Headers[ClassHeader], "moved one class down from critical")
	})
	t.Run("no output limit reserves the default", func(t *testing.T) {
		p, _ := newTestPlugin(t, func(params *Parameters) { params.DefaultOutputReservation = 50 })
		req := newRequest("team-d", 100, math.MinInt64)
		require.NoError(t, p.RequestHeader(t.Context(), req))
		_, daily := usage(p, "team-d")
		assert.InDelta(t, 200, daily, 1e-9, "reserve = 100 + 2*50 (defaultOutputReservation), as for a missing cap")
	})
}

func TestRequestHeader_OverConcurrencyCommitDowngradesOneClass(t *testing.T) {
	p, _ := newTestPlugin(t, nil)
	r1, r2 := newRequest("team-a", 10, 10), newRequest("team-a", 10, 10)
	require.NoError(t, p.RequestHeader(t.Context(), r1))
	require.NoError(t, p.RequestHeader(t.Context(), r2))

	over := newRequest("team-a", 10, 10)
	require.NoError(t, p.RequestHeader(t.Context(), over))
	assert.Equal(t, 10, servedPriority(over), "over commit moves to the next class")

	resp := &fwkrh.Response{Headers: map[string]string{}}
	p.ResponseHeader(t.Context(), over, resp, nil)
	assert.Equal(t, "standard", resp.Headers[ClassHeader])
	assert.Equal(t, "0", resp.Headers[ConcurrencyRemainingHeader])

	// The downgraded request holds no slot and no charge.
	complete(p, over, 10, 10)
	inflight, daily := usage(p, "team-a")
	assert.Equal(t, 2, inflight)
	assert.InDelta(t, 60, daily, 1e-9)

	complete(p, r1, 10, 10)
	next := newRequest("team-a", 10, 10)
	require.NoError(t, p.RequestHeader(t.Context(), next))
	assert.Equal(t, 100, servedPriority(next), "a completion frees a committed slot")
}

func TestRequestHeader_OverDailyCommitDowngradesOneClass(t *testing.T) {
	p, clock := newTestPlugin(t, func(params *Parameters) {
		params.Teams[0].MaxConcurrency = 0
		params.Teams[0].DailyTokens = 500
	})
	first := newRequest("team-a", 100, 100) // 300
	require.NoError(t, p.RequestHeader(t.Context(), first))
	require.Equal(t, 100, servedPriority(first))

	over := newRequest("team-a", 100, 100)
	require.NoError(t, p.RequestHeader(t.Context(), over))
	assert.Equal(t, 10, servedPriority(over), "300 + 300 exceeds the 500 daily commit")
	complete(p, over, 100, 100)
	_, daily := usage(p, "team-a")
	assert.InDelta(t, 300, daily, 1e-9, "the downgraded request is not charged to the budget")

	clock.t = clock.t.Add(12 * time.Hour)
	next := newRequest("team-a", 100, 100)
	require.NoError(t, p.RequestHeader(t.Context(), next))
	assert.Equal(t, 100, servedPriority(next), "the budget resets at the UTC day boundary")
}

// TestSettlementAcrossMidnight verifies that a reservation made before 00:00 UTC and settled
// after it does not move the new day's budget. Each request reserves 100 + 2*100 = 300.
func TestSettlementAcrossMidnight(t *testing.T) {
	cases := []struct {
		name       string
		prompt     int
		completion int
	}{
		{name: "refund", prompt: 100, completion: 20},   // settles at 140
		{name: "overrun", prompt: 900, completion: 400}, // settles at 1700
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p, clock := newTestPlugin(t, nil)
			clock.t = time.Date(2026, 10, 22, 23, 59, 0, 0, time.UTC)
			a := newRequest("team-d", 100, 100)
			require.NoError(t, p.RequestHeader(t.Context(), a))

			clock.t = clock.t.Add(2 * time.Minute) // 00:01, the next UTC day
			b := newRequest("team-d", 100, 100)
			require.NoError(t, p.RequestHeader(t.Context(), b))
			_, daily := usage(p, "team-d")
			require.InDelta(t, 300, daily, 1e-9, "the new day holds only b's reservation")

			complete(p, a, tc.prompt, tc.completion)
			inflight, daily := usage(p, "team-d")
			assert.Equal(t, 1, inflight, "a's slot is released")
			assert.InDelta(t, 300, daily, 1e-9, "a's settlement does not move the new day's budget")
		})
	}

	t.Run("settled after midnight before the next request", func(t *testing.T) {
		p, clock := newTestPlugin(t, nil)
		clock.t = time.Date(2026, 10, 22, 23, 59, 0, 0, time.UTC)
		a := newRequest("team-d", 100, 100)
		require.NoError(t, p.RequestHeader(t.Context(), a))
		clock.t = clock.t.Add(2 * time.Minute)
		complete(p, a, 100, 20)

		b := newRequest("team-d", 100, 100)
		require.NoError(t, p.RequestHeader(t.Context(), b))
		_, daily := usage(p, "team-d")
		assert.InDelta(t, 300, daily, 1e-9, "the new day starts from zero")
	})
}

// TestClockReadUnderTeamLock verifies that RequestHeader and the settlement at end of stream read
// the clock while they hold the team lock. A time read before the lock could be older than
// admissions added by requests that took the lock first, putting the rate window out of order.
func TestClockReadUnderTeamLock(t *testing.T) {
	var p *Plugin // nil while newPlugin reads the clock to fill the token buckets
	reads := 0
	now := func() time.Time {
		if p != nil {
			reads++
			mu := &p.teams["team-r"].mu
			if mu.TryLock() {
				mu.Unlock()
				t.Error("the clock was read without the team lock")
			}
		}
		return time.Date(2026, 10, 22, 12, 0, 0, 0, time.UTC)
	}
	params := testParams()
	params.Teams[3].MaxInputTokensPerSec = 1000 // team-r: a token bucket, settled at end of stream
	var err error
	p, err = newPlugin("qos", params, now)
	require.NoError(t, err)

	served := newRequest("team-r", 10, 10)
	require.NoError(t, p.RequestHeader(t.Context(), served))
	_ = requireCode(t, p.RequestHeader(t.Context(), newRequest("team-r", 10, 10)), errcommon.ResourceExhausted)
	complete(p, served, 10, 5)
	assert.Equal(t, 3, reads, "two RequestHeader calls and one settlement")
}

// TestDayNeverMovesBack verifies that a request read after the wall clock stepped back across
// midnight is charged to the current day instead of moving the day back and zeroing the new
// day's charges. Each request reserves 100 + 2*100 = 300.
func TestDayNeverMovesBack(t *testing.T) {
	p, clock := newTestPlugin(t, func(params *Parameters) { params.Teams[2].DailyTokens = 1000 })
	clock.t = time.Date(2026, 10, 23, 0, 1, 0, 0, time.UTC)
	b := newRequest("team-d", 100, 100)
	require.NoError(t, p.RequestHeader(t.Context(), b))

	clock.t = time.Date(2026, 10, 22, 23, 59, 0, 0, time.UTC) // a read the clock before b
	a := newRequest("team-d", 100, 100)
	require.NoError(t, p.RequestHeader(t.Context(), a))
	_, daily := usage(p, "team-d")
	require.InDelta(t, 600, daily, 1e-9, "a is charged to the current day, next to b")

	complete(p, b, 100, 20)
	complete(p, a, 100, 20)
	inflight, daily := usage(p, "team-d")
	assert.Equal(t, 0, inflight)
	assert.InDelta(t, 280, daily, 1e-9, "both settle against the current day: 140 + 140")
}

func TestRequestHeader_OverRateCommitDowngradesOneClass(t *testing.T) {
	p, clock := newTestPlugin(t, func(params *Parameters) {
		params.Teams[0].MaxConcurrency = 0
		params.Teams[0].MaxReqsPerSec = 2 // 2 requests per 1s window
	})
	start := clock.t
	require.NoError(t, p.RequestHeader(t.Context(), newRequest("team-a", 10, 10)))
	clock.t = start.Add(600 * time.Millisecond)
	require.NoError(t, p.RequestHeader(t.Context(), newRequest("team-a", 10, 10)))

	over := newRequest("team-a", 10, 10)
	require.NoError(t, p.RequestHeader(t.Context(), over))
	assert.Equal(t, 10, servedPriority(over), "a third request within 1s moves to the next class")

	clock.t = start.Add(1100 * time.Millisecond)
	next := newRequest("team-a", 10, 10)
	require.NoError(t, p.RequestHeader(t.Context(), next))
	assert.Equal(t, 100, servedPriority(next), "the request at 0s left the window, the one at 0.6s did not")

	again := newRequest("team-a", 10, 10)
	require.NoError(t, p.RequestHeader(t.Context(), again))
	assert.Equal(t, 10, servedPriority(again), "the requests at 0.6s and 1.1s fill the window")
}

func TestRequestHeader_LowestClassOverRateRejects(t *testing.T) {
	p, clock := newTestPlugin(t, func(params *Parameters) {
		params.Teams[3].MaxReqsPerSec = 0.2
		params.Teams[3].RateWindow = &metav1.Duration{Duration: 10 * time.Second} // 2 requests per 10s
	})
	start := clock.t
	require.NoError(t, p.RequestHeader(t.Context(), newRequest("team-r", 10, 10)))
	clock.t = start.Add(3 * time.Second)
	require.NoError(t, p.RequestHeader(t.Context(), newRequest("team-r", 10, 10)))

	clock.t = start.Add(4 * time.Second)
	e := requireCode(t, p.RequestHeader(t.Context(), newRequest("team-r", 10, 10)), errcommon.ResourceExhausted)
	assert.Equal(t, string(errcommon.RequestDroppedReasonOverQuota), e.Headers[errcommon.RequestDroppedReasonHeaderKey])
	assert.Equal(t, "batch", e.Headers[ClassHeader])
	assert.Equal(t, "6", e.Headers[errcommon.RetryAfterHeaderKey], "the request at 0s leaves the 10s window at 10s")

	clock.t = start.Add(10 * time.Second)
	require.NoError(t, p.RequestHeader(t.Context(), newRequest("team-r", 10, 10)), "the request at 0s left the window")
}

func TestRequestHeader_TeamRateWindowOverridesDefault(t *testing.T) {
	p, clock := newTestPlugin(t, func(params *Parameters) {
		params.Teams[3].RateWindow = &metav1.Duration{Duration: 10 * time.Second} // 1 rps: 10 per 10s
	})
	for i := range 10 {
		require.NoError(t, p.RequestHeader(t.Context(), newRequest("team-r", 10, 10)), "request %d", i)
	}
	_ = requireCode(t, p.RequestHeader(t.Context(), newRequest("team-r", 10, 10)), errcommon.ResourceExhausted)
	clock.t = clock.t.Add(5 * time.Second)
	_ = requireCode(t, p.RequestHeader(t.Context(), newRequest("team-r", 10, 10)), errcommon.ResourceExhausted)
}

// TestRequestHeader_OutsideContractTakesNoRate verifies that a downgraded or rejected request does
// not take a place in the rate window, and that settlement does not give one back.
func TestRequestHeader_OutsideContractTakesNoRate(t *testing.T) {
	p, _ := newTestPlugin(t, func(params *Parameters) {
		params.Teams[0].MaxConcurrency = 0
		params.Teams[0].MaxReqsPerSec = 1
	})
	for range 3 {
		oversized := newRequest("team-a", 5000, 10)
		require.NoError(t, p.RequestHeader(t.Context(), oversized))
		require.Equal(t, 10, servedPriority(oversized))
	}
	within := newRequest("team-a", 10, 10)
	require.NoError(t, p.RequestHeader(t.Context(), within))
	assert.Equal(t, 100, servedPriority(within), "downgraded requests left the window empty")

	complete(p, within, 10, 10)
	over := newRequest("team-a", 10, 10)
	require.NoError(t, p.RequestHeader(t.Context(), over))
	assert.Equal(t, 10, servedPriority(over), "a completed request keeps its place in the window")
}

// inputLevel and uncachedLevel return the level of a team's token-rate bucket, as of its last refill.
func inputLevel(p *Plugin, team string) float64 {
	st := p.teams[team]
	st.mu.Lock()
	defer st.mu.Unlock()
	return st.inputRate.level
}

func uncachedLevel(p *Plugin, team string) float64 {
	st := p.teams[team]
	st.mu.Lock()
	defer st.mu.Unlock()
	return st.uncachedRate.level
}

// cacheHit returns a team's running cache-hit ratio.
func cacheHit(p *Plugin, team string) float64 {
	st := p.teams[team]
	st.mu.Lock()
	defer st.mu.Unlock()
	return st.cacheHit
}

// completeCached completes req with usage that reports cached of its prompt tokens as cached.
func completeCached(p *Plugin, req *fwksched.InferenceRequest, prompt, completion, cached int) {
	resp := &fwkrh.Response{EndOfStream: true}
	resp.Usage.PromptTokens = prompt
	resp.Usage.CompletionTokens = completion
	resp.Usage.PromptTokenDetails = &fwkrequest.PromptTokenDetails{CachedTokens: cached}
	p.ResponseBody(context.Background(), req, resp, nil)
}

func TestRequestHeader_OverInputRateDowngradesOneClass(t *testing.T) {
	p, clock := newTestPlugin(t, func(params *Parameters) {
		params.Teams[0].MaxConcurrency = 0
		params.Teams[0].MaxInputTokensPerSec = 1000 // a burst of 1000 over the 1s window
	})
	for i := range 2 {
		req := newRequest("team-a", 400, 10)
		require.NoError(t, p.RequestHeader(t.Context(), req))
		require.Equal(t, 100, servedPriority(req), "request %d", i)
	}
	over := newRequest("team-a", 400, 10)
	require.NoError(t, p.RequestHeader(t.Context(), over))
	assert.Equal(t, 10, servedPriority(over), "200 tokens are left and the request needs 400")
	assert.InDelta(t, 200, inputLevel(p, "team-a"), 1e-9, "a downgraded request takes no tokens")

	clock.t = clock.t.Add(200 * time.Millisecond)
	next := newRequest("team-a", 400, 10)
	require.NoError(t, p.RequestHeader(t.Context(), next))
	assert.Equal(t, 100, servedPriority(next), "0.2s refills 200 tokens")
}

func TestRequestHeader_LowestClassOverInputRateRejects(t *testing.T) {
	p, clock := newTestPlugin(t, func(params *Parameters) {
		params.Teams[4].RateWindow = &metav1.Duration{Duration: 10 * time.Second} // 100/s, a burst of 1000
	})
	require.NoError(t, p.RequestHeader(t.Context(), newRequest("team-i", 500, 10)))
	require.NoError(t, p.RequestHeader(t.Context(), newRequest("team-i", 400, 10)), "the team rateWindow sets a burst of 1000")

	e := requireCode(t, p.RequestHeader(t.Context(), newRequest("team-i", 400, 10)), errcommon.ResourceExhausted)
	assert.Equal(t, string(errcommon.RequestDroppedReasonOverQuota), e.Headers[errcommon.RequestDroppedReasonHeaderKey])
	assert.Equal(t, "batch", e.Headers[ClassHeader])
	assert.Equal(t, "3", e.Headers[errcommon.RetryAfterHeaderKey], "100 tokens are left, the other 300 refill in 3s")

	clock.t = clock.t.Add(3 * time.Second)
	require.NoError(t, p.RequestHeader(t.Context(), newRequest("team-i", 400, 10)), "the rejection took no tokens")
}

func TestInputRateSettlesToReportedPromptTokens(t *testing.T) {
	p, _ := newTestPlugin(t, nil)
	refunded := newRequest("team-i", 80, 10)
	require.NoError(t, p.RequestHeader(t.Context(), refunded))
	assert.InDelta(t, 20, inputLevel(p, "team-i"), 1e-9)
	complete(p, refunded, 30, 10)
	assert.InDelta(t, 70, inputLevel(p, "team-i"), 1e-9, "the 50 tokens the estimate overstated come back")

	overrun := newRequest("team-i", 50, 10)
	require.NoError(t, p.RequestHeader(t.Context(), overrun))
	complete(p, overrun, 200, 10)
	assert.InDelta(t, -130, inputLevel(p, "team-i"), 1e-9, "the 150 tokens the estimate understated are a debt")

	e := requireCode(t, p.RequestHeader(t.Context(), newRequest("team-i", 10, 10)), errcommon.ResourceExhausted)
	assert.Equal(t, "2", e.Headers[errcommon.RetryAfterHeaderKey], "the debt and the request refill in 1.4s")
}

func TestTokenRatesRefundAbandonedRequestsInFull(t *testing.T) {
	p, _ := newTestPlugin(t, nil)
	input, uncached := newRequest("team-i", 80, 10), newRequest("team-u", 80, 10)
	require.NoError(t, p.RequestHeader(t.Context(), input))
	require.NoError(t, p.RequestHeader(t.Context(), uncached))
	require.InDelta(t, 20, inputLevel(p, "team-i"), 1e-9)
	require.InDelta(t, 20, uncachedLevel(p, "team-u"), 1e-9)

	p.RequestAbandoned(t.Context(), input)
	p.RequestAbandoned(t.Context(), uncached)
	assert.InDelta(t, 100, inputLevel(p, "team-i"), 1e-9)
	assert.InDelta(t, 100, uncachedLevel(p, "team-u"), 1e-9)
}

func TestRequestHeader_OutsideContractTakesNoTokens(t *testing.T) {
	p, _ := newTestPlugin(t, func(params *Parameters) {
		params.Teams[0].MaxConcurrency = 0
		params.Teams[0].MaxInputTokensPerSec = 1000
	})
	oversized := newRequest("team-a", 5000, 10)
	require.NoError(t, p.RequestHeader(t.Context(), oversized))
	require.Equal(t, 10, servedPriority(oversized))
	complete(p, oversized, 5000, 10)
	assert.InDelta(t, 1000, inputLevel(p, "team-a"), 1e-9, "a downgraded request is neither charged nor settled")
}

func TestUncachedRateLearnsTheCacheHitRatio(t *testing.T) {
	p, _ := newTestPlugin(t, func(params *Parameters) {
		params.Teams[5].RateWindow = &metav1.Duration{Duration: 10 * time.Second} // 100/s, a burst of 1000
	})
	first := newRequest("team-u", 500, 10)
	require.NoError(t, p.RequestHeader(t.Context(), first))
	assert.InDelta(t, 500, uncachedLevel(p, "team-u"), 1e-9, "no ratio is observed yet: the whole prompt is reserved")

	completeCached(p, first, 500, 10, 450)
	assert.InDelta(t, 950, uncachedLevel(p, "team-u"), 1e-9, "settled to the 50 uncached tokens")
	assert.InDelta(t, 0.09, cacheHit(p, "team-u"), 1e-9, "a response with 90% cached moves the ratio a tenth of the way")

	next := newRequest("team-u", 500, 10)
	require.NoError(t, p.RequestHeader(t.Context(), next))
	assert.InDelta(t, 950-455, uncachedLevel(p, "team-u"), 1e-9, "500 * (1 - 0.09) is reserved")
}

func TestUncachedRateWithoutCachedTokensChargesThePrompt(t *testing.T) {
	p, _ := newTestPlugin(t, nil)
	req := newRequest("team-u", 50, 10)
	require.NoError(t, p.RequestHeader(t.Context(), req))
	complete(p, req, 80, 10)
	assert.InDelta(t, 20, uncachedLevel(p, "team-u"), 1e-9, "the whole reported prompt of 80 is uncached")
	assert.Zero(t, cacheHit(p, "team-u"), "a response without cached tokens leaves the ratio unchanged")
}

func TestBothTokenRatesChargeAndSettleTheirOwnTokens(t *testing.T) {
	p, _ := newTestPlugin(t, func(params *Parameters) {
		params.Teams[0].MaxConcurrency = 0
		params.Teams[0].MaxInputTokensPerSec = 1000
		params.Teams[0].MaxUncachedTokensPerSec = 500
	})
	req := newRequest("team-a", 400, 10)
	require.NoError(t, p.RequestHeader(t.Context(), req))
	require.Equal(t, 100, servedPriority(req))
	assert.InDelta(t, 600, inputLevel(p, "team-a"), 1e-9, "the 400-token prompt estimate is reserved")
	assert.InDelta(t, 100, uncachedLevel(p, "team-a"), 1e-9, "no ratio is observed yet: the whole prompt is reserved")

	completeCached(p, req, 600, 10, 450)
	assert.InDelta(t, 400, inputLevel(p, "team-a"), 1e-9, "settled to the 600 reported prompt tokens")
	assert.InDelta(t, 350, uncachedLevel(p, "team-a"), 1e-9, "settled to the 150 uncached tokens")
}

func TestCacheHitRatioLearnsFromTrafficOutsideTheContract(t *testing.T) {
	p, _ := newTestPlugin(t, func(params *Parameters) {
		params.Teams[0].MaxConcurrency = 0
		params.Teams[0].MaxUncachedTokensPerSec = 1000
	})
	oversized := newRequest("team-a", 5000, 10)
	require.NoError(t, p.RequestHeader(t.Context(), oversized))
	require.Equal(t, 10, servedPriority(oversized))
	completeCached(p, oversized, 5000, 10, 5000)
	assert.InDelta(t, 0.1, cacheHit(p, "team-a"), 1e-9, "the cache behaviour of downgraded traffic is the team's too")
	assert.InDelta(t, 1000, uncachedLevel(p, "team-a"), 1e-9, "a downgraded request is neither charged nor settled")
}

func TestRequestHeader_LowestClassOverConcurrencyRejects(t *testing.T) {
	p, _ := newTestPlugin(t, nil)
	first := newRequest("team-b", 10, 10)
	require.NoError(t, p.RequestHeader(t.Context(), first))

	e := requireCode(t, p.RequestHeader(t.Context(), newRequest("team-b", 10, 10)), errcommon.ResourceExhausted)
	assert.Equal(t, string(errcommon.RequestDroppedReasonOverQuota), e.Headers[errcommon.RequestDroppedReasonHeaderKey])
	assert.Equal(t, "batch", e.Headers[ClassHeader])
	assert.Equal(t, "1", e.Headers[errcommon.RetryAfterHeaderKey])
	assert.Equal(t, "0", e.Headers[ConcurrencyRemainingHeader])

	complete(p, first, 10, 10)
	require.NoError(t, p.RequestHeader(t.Context(), newRequest("team-b", 10, 10)), "a completion frees a slot")
}

func TestRequestHeader_LowestClassOverDailyRejects(t *testing.T) {
	p, clock := newTestPlugin(t, nil)
	// default reservation is 1000 output tokens; use explicit caps to stay small.
	require.NoError(t, p.RequestHeader(t.Context(), newRequest("team-d", 100, 100))) // 300
	e := requireCode(t, p.RequestHeader(t.Context(), newRequest("team-d", 100, 100)), errcommon.ResourceExhausted)
	assert.Equal(t, string(errcommon.RequestDroppedReasonOverQuota), e.Headers[errcommon.RequestDroppedReasonHeaderKey])
	assert.Equal(t, "43200", e.Headers[errcommon.RetryAfterHeaderKey], "noon UTC waits 12h for the next day")

	clock.t = clock.t.Add(12 * time.Hour)
	require.NoError(t, p.RequestHeader(t.Context(), newRequest("team-d", 100, 100)), "the budget resets at the UTC day boundary")
}

func TestResponseBody_RefundsUnusedReservation(t *testing.T) {
	p, _ := newTestPlugin(t, nil)
	req := newRequest("team-d", 100, 100)
	require.NoError(t, p.RequestHeader(t.Context(), req))
	_, daily := usage(p, "team-d")
	require.InDelta(t, 300, daily, 1e-9)

	complete(p, req, 100, 20) // actual = 100 + 2*20 = 140; refund 160
	inflight, daily := usage(p, "team-d")
	assert.InDelta(t, 140, daily, 1e-9)
	assert.Equal(t, 0, inflight)

	complete(p, req, 100, 20)
	_, daily = usage(p, "team-d")
	assert.InDelta(t, 140, daily, 1e-9, "settlement happens once")
}

func TestResponseBody_MissingUsageKeepsReservation(t *testing.T) {
	p, _ := newTestPlugin(t, nil)
	req := newRequest("team-d", 100, 100)
	require.NoError(t, p.RequestHeader(t.Context(), req))
	complete(p, req, 0, 0)
	_, daily := usage(p, "team-d")
	assert.InDelta(t, 300, daily, 1e-9)
}

func TestResponseBody_UsageAboveReservationIsCharged(t *testing.T) {
	p, _ := newTestPlugin(t, nil)
	req := newRequest("team-d", 100, 100)
	require.NoError(t, p.RequestHeader(t.Context(), req))
	complete(p, req, 900, 400) // actual 1700 against a reserve of 300
	_, daily := usage(p, "team-d")
	assert.InDelta(t, 1700, daily, 1e-9)
	_ = requireCode(t, p.RequestHeader(t.Context(), newRequest("team-d", 1, 1)), errcommon.ResourceExhausted)
}

// TestSettlementByTerminationCause verifies the charge for each way a dispatched request can
// end. Each request reserves 100 + 2*100 = 300 weighted tokens.
func TestSettlementByTerminationCause(t *testing.T) {
	cases := []struct {
		name     string
		status   string // response status; empty sends no response headers
		cause    fwkrh.TerminationCause
		prompt   int
		output   int
		events   int
		want     float64
		wantNote string
	}{
		{name: "natural with usage", status: "200", cause: fwkrh.TerminationCauseNatural, prompt: 100, output: 20, want: 140, wantNote: "the reported usage"},
		{name: "natural without usage", status: "200", cause: fwkrh.TerminationCauseNatural, events: 50, want: 200, wantNote: "the prompt plus the streamed events"},
		{name: "natural without usage or events", status: "200", cause: fwkrh.TerminationCauseNatural, want: 300, wantNote: "the reservation"},
		{name: "natural with prompt-only usage", status: "200", cause: fwkrh.TerminationCauseNatural, prompt: 80, events: 20, want: 120, wantNote: "the reported prompt plus the streamed events"},
		{name: "upstream error status", status: "503", cause: fwkrh.TerminationCauseNatural, want: 0, wantNote: "nothing for an error that reports no usage"},
		{name: "upstream error status with usage", status: "400", cause: fwkrh.TerminationCauseNatural, prompt: 100, want: 100, wantNote: "the reported usage"},
		{name: "client disconnect mid-stream", status: "200", cause: fwkrh.TerminationCauseClientDisconnect, events: 10, want: 120, wantNote: "the prompt plus the streamed events"},
		{name: "client disconnect before output", status: "200", cause: fwkrh.TerminationCauseClientDisconnect, want: 0, wantNote: "nothing when nothing was streamed"},
		{name: "client disconnect with usage", status: "200", cause: fwkrh.TerminationCauseClientDisconnect, prompt: 100, output: 90, events: 10, want: 280, wantNote: "the reported usage"},
		// Anthropic reports input tokens in message_start; output arrives only in the final message_delta.
		{name: "client disconnect after prompt-only usage", status: "200", cause: fwkrh.TerminationCauseClientDisconnect, prompt: 80, events: 20, want: 120, wantNote: "the reported prompt plus the streamed events"},
		{name: "error after prompt-only usage", status: "200", cause: fwkrh.TerminationCauseError, prompt: 80, events: 20, want: 120, wantNote: "the reported prompt plus the streamed events"},
		{name: "upstream error status with usage cut", status: "500", cause: fwkrh.TerminationCauseError, prompt: 80, events: 20, want: 120, wantNote: "the reported prompt plus the streamed events"},
		{name: "evicted before output", cause: fwkrh.TerminationCauseEvicted, want: 0, wantNote: "nothing when nothing was streamed"},
		{name: "evicted mid-stream", status: "200", cause: fwkrh.TerminationCauseEvicted, events: 5, want: 110, wantNote: "the prompt plus the streamed events"},
		{name: "error before output", cause: fwkrh.TerminationCauseError, want: 0, wantNote: "nothing when nothing was streamed"},
		{name: "error mid-stream", status: "200", cause: fwkrh.TerminationCauseError, events: 5, want: 110, wantNote: "the prompt plus the streamed events"},
		{name: "response not observed", cause: fwkrh.TerminationCauseNotObserved, want: 300, wantNote: "the reservation"},
		{name: "answered_without_dispatch", cause: fwkrh.TerminationCauseAnswered, want: 0, wantNote: "nothing for a request no model server received"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p, _ := newTestPlugin(t, nil)
			req := newRequest("team-d", 100, 100)
			require.NoError(t, p.RequestHeader(t.Context(), req))
			if tc.status != "" {
				p.ResponseHeader(t.Context(), req, &fwkrh.Response{Headers: map[string]string{":status": tc.status}}, nil)
			}
			resp := &fwkrh.Response{EndOfStream: true, TerminationCause: tc.cause, StreamedEvents: tc.events}
			resp.Usage.PromptTokens = tc.prompt
			resp.Usage.CompletionTokens = tc.output
			p.ResponseBody(t.Context(), req, resp, nil)

			inflight, daily := usage(p, "team-d")
			assert.Equal(t, 0, inflight, "the slot is released")
			assert.InDelta(t, tc.want, daily, 1e-9, "charged %s", tc.wantNote)
		})
	}
}

func TestSettlementByStreamInterval(t *testing.T) {
	cases := []struct {
		name     string
		stream   bool
		generate bool
		payload  fwkrequest.RequestPayload
		status   string
		cause    fwkrh.TerminationCause
		prompt   int
		output   int
		events   int
		want     float64
		wantNote string
	}{
		{name: "interval_absent_charges_events", stream: true, payload: fwkrequest.PayloadMap{}, status: "200", cause: fwkrh.TerminationCauseNatural, events: 50, want: 200, wantNote: "the prompt plus the streamed events"},
		{name: "interval_zero_charges_events", stream: true, payload: fwkrequest.PayloadMap{streamIntervalField: float64(0)}, status: "200", cause: fwkrh.TerminationCauseNatural, events: 50, want: 200, wantNote: "the prompt plus the streamed events"},
		{name: "interval_one_charges_events", stream: true, payload: fwkrequest.PayloadMap{streamIntervalField: float64(1)}, status: "200", cause: fwkrh.TerminationCauseNatural, events: 50, want: 200, wantNote: "the prompt plus the streamed events"},
		{name: "interval_four_charges_reservation", stream: true, payload: fwkrequest.PayloadMap{streamIntervalField: float64(4)}, status: "200", cause: fwkrh.TerminationCauseNatural, events: 3, want: 300, wantNote: "the reservation"},
		{name: "interval_json_number_charges_reservation", stream: true, payload: fwkrequest.PayloadMap{streamIntervalField: json.Number("4")}, status: "200", cause: fwkrh.TerminationCauseNatural, events: 3, want: 300, wantNote: "the reservation"},
		{name: "interval_huge_charges_reservation", stream: true, payload: fwkrequest.PayloadMap{streamIntervalField: float64(1000000)}, status: "200", cause: fwkrh.TerminationCauseNatural, events: 3, want: 300, wantNote: "the reservation"},
		{name: "interval_with_usage_charges_usage", stream: true, payload: fwkrequest.PayloadMap{streamIntervalField: float64(4)}, status: "200", cause: fwkrh.TerminationCauseNatural, prompt: 100, output: 96, events: 3, want: 292, wantNote: "the reported usage"},
		{name: "interval_prompt_only_usage_charges_reservation", stream: true, payload: fwkrequest.PayloadMap{streamIntervalField: float64(4)}, status: "200", cause: fwkrh.TerminationCauseNatural, prompt: 100, events: 3, want: 300, wantNote: "the reservation"},
		{name: "interval_error_status_charges_nothing", stream: true, payload: fwkrequest.PayloadMap{streamIntervalField: float64(4)}, status: "503", cause: fwkrh.TerminationCauseNatural, events: 3, want: 0, wantNote: "nothing for an error that reports no usage"},
		{name: "interval_disconnect_with_events_charges_reservation", stream: true, payload: fwkrequest.PayloadMap{streamIntervalField: float64(4)}, status: "200", cause: fwkrh.TerminationCauseClientDisconnect, events: 3, want: 300, wantNote: "the reservation"},
		{name: "interval_disconnect_without_events_charges_nothing", stream: true, payload: fwkrequest.PayloadMap{streamIntervalField: float64(4)}, status: "200", cause: fwkrh.TerminationCauseClientDisconnect, want: 0, wantNote: "nothing when nothing was streamed"},
		{name: "interval_natural_without_events_charges_reservation", stream: true, payload: fwkrequest.PayloadMap{streamIntervalField: float64(4)}, status: "200", cause: fwkrh.TerminationCauseNatural, want: 300, wantNote: "the reservation"},
		{name: "interval_unreadable_charges_reservation", stream: true, payload: fwkrequest.PayloadMap{streamIntervalField: "4"}, status: "200", cause: fwkrh.TerminationCauseNatural, events: 3, want: 300, wantNote: "the reservation"},
		{name: "interval_negative_charges_reservation", stream: true, payload: fwkrequest.PayloadMap{streamIntervalField: float64(-1)}, status: "200", cause: fwkrh.TerminationCauseNatural, events: 3, want: 300, wantNote: "the reservation"},
		{name: "interval_fractional_charges_reservation", stream: true, payload: fwkrequest.PayloadMap{streamIntervalField: 1.5}, status: "200", cause: fwkrh.TerminationCauseNatural, events: 3, want: 300, wantNote: "the reservation"},
		{name: "interval_massive_charges_reservation", stream: true, payload: fwkrequest.PayloadMap{streamIntervalField: 1e300}, status: "200", cause: fwkrh.TerminationCauseNatural, events: 3, want: 300, wantNote: "the reservation"},
		{name: "non_stream_request_charges_events", payload: fwkrequest.PayloadMap{streamIntervalField: float64(4)}, status: "200", cause: fwkrh.TerminationCauseNatural, events: 50, want: 200, wantNote: "the prompt plus the streamed events"},
		{name: "non_map_payload_charges_events", stream: true, payload: fwkrequest.RawPayload([]byte(`{}`)), status: "200", cause: fwkrh.TerminationCauseNatural, events: 50, want: 200, wantNote: "the prompt plus the streamed events"},
		{name: "generate_sampling_params_map_json_number_charges_reservation", stream: true, generate: true, payload: fwkrequest.PayloadMap{reqcommon.FieldSamplingParams: map[string]any{streamIntervalField: json.Number("4")}}, status: "200", cause: fwkrh.TerminationCauseNatural, events: 3, want: 300, wantNote: "the reservation"},
		{name: "generate_sampling_params_raw_message_charges_reservation", stream: true, generate: true, payload: fwkrequest.PayloadMap{reqcommon.FieldSamplingParams: json.RawMessage(`{"stream_interval":4}`)}, status: "200", cause: fwkrh.TerminationCauseNatural, events: 3, want: 300, wantNote: "the reservation"},
		{name: "generate_sampling_params_raw_message_interval_one_charges_events", stream: true, generate: true, payload: fwkrequest.PayloadMap{reqcommon.FieldSamplingParams: json.RawMessage(`{"stream_interval":1}`)}, status: "200", cause: fwkrh.TerminationCauseNatural, events: 50, want: 200, wantNote: "the prompt plus the streamed events"},
		{name: "generate_sampling_params_raw_message_malformed_charges_reservation", stream: true, generate: true, payload: fwkrequest.PayloadMap{reqcommon.FieldSamplingParams: json.RawMessage("{")}, status: "200", cause: fwkrh.TerminationCauseNatural, events: 3, want: 300, wantNote: "the reservation"},
		{name: "generate_sampling_params_interval_one_charges_events", stream: true, generate: true, payload: fwkrequest.PayloadMap{reqcommon.FieldSamplingParams: map[string]any{streamIntervalField: json.Number("1")}}, status: "200", cause: fwkrh.TerminationCauseNatural, events: 50, want: 200, wantNote: "the prompt plus the streamed events"},
		{name: "generate_sampling_params_absent_charges_events", stream: true, generate: true, payload: fwkrequest.PayloadMap{}, status: "200", cause: fwkrh.TerminationCauseNatural, events: 50, want: 200, wantNote: "the prompt plus the streamed events"},
		{name: "generate_sampling_params_without_interval_charges_events", stream: true, generate: true, payload: fwkrequest.PayloadMap{reqcommon.FieldSamplingParams: map[string]any{"temperature": 0.5}}, status: "200", cause: fwkrh.TerminationCauseNatural, events: 50, want: 200, wantNote: "the prompt plus the streamed events"},
		{name: "generate_sampling_params_string_charges_reservation", stream: true, generate: true, payload: fwkrequest.PayloadMap{reqcommon.FieldSamplingParams: "batch"}, status: "200", cause: fwkrh.TerminationCauseNatural, events: 3, want: 300, wantNote: "the reservation"},
		{name: "generate_sampling_params_slice_charges_reservation", stream: true, generate: true, payload: fwkrequest.PayloadMap{reqcommon.FieldSamplingParams: []any{4}}, status: "200", cause: fwkrh.TerminationCauseNatural, events: 3, want: 300, wantNote: "the reservation"},
		{name: "generate_sampling_params_null_charges_events", stream: true, generate: true, payload: fwkrequest.PayloadMap{reqcommon.FieldSamplingParams: nil}, status: "200", cause: fwkrh.TerminationCauseNatural, events: 50, want: 200, wantNote: "the prompt plus the streamed events"},
		{name: "non_generate_ignores_nested_sampling_params", stream: true, payload: fwkrequest.PayloadMap{reqcommon.FieldSamplingParams: map[string]any{streamIntervalField: json.Number("4")}}, status: "200", cause: fwkrh.TerminationCauseNatural, events: 50, want: 200, wantNote: "the prompt plus the streamed events"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p, _ := newTestPlugin(t, nil)
			req := newRequest("team-d", 100, 100)
			req.Body.Stream = tc.stream
			if tc.generate {
				req.Body.Generate = &fwkrequest.GenerateRequest{}
			}
			req.Body.Payload = tc.payload
			require.NoError(t, p.RequestHeader(t.Context(), req))
			if tc.status != "" {
				p.ResponseHeader(t.Context(), req, &fwkrh.Response{Headers: map[string]string{":status": tc.status}}, nil)
			}
			resp := &fwkrh.Response{EndOfStream: true, TerminationCause: tc.cause, StreamedEvents: tc.events}
			resp.Usage.PromptTokens = tc.prompt
			resp.Usage.CompletionTokens = tc.output
			p.ResponseBody(t.Context(), req, resp, nil)

			inflight, daily := usage(p, "team-d")
			assert.Equal(t, 0, inflight, "the slot is released")
			assert.InDelta(t, tc.want, daily, 1e-9, "charged %s", tc.wantNote)
		})
	}
}

func TestSettlementBatchedStreamChargesReservation(t *testing.T) {
	p, _ := newTestPlugin(t, nil)
	req := newRequest("team-d", 56, 96)
	req.Body.Stream = true
	req.Body.Payload = fwkrequest.PayloadMap{streamIntervalField: float64(1000000)}
	require.NoError(t, p.RequestHeader(t.Context(), req))

	resp := &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural, StreamedEvents: 3}
	p.ResponseBody(t.Context(), req, resp, nil)

	_, daily := usage(p, "team-d")
	assert.InDelta(t, 248, daily, 1e-9, "the reservation")
	assert.NotEqual(t, 62.0, daily, "not the event count")
}

func TestIsErrorStatus(t *testing.T) {
	for status, want := range map[string]bool{"200": false, "204": false, "400": true, "429": true, "503": true, "": false, "abc": false} {
		assert.Equal(t, want, isErrorStatus(map[string]string{":status": status}), status)
	}
	assert.True(t, isErrorStatus(map[string]string{"status": "500"}), "the status header is read when :status is absent")
}

func TestRequestAbandonedRefundsInFull(t *testing.T) {
	p, _ := newTestPlugin(t, nil)
	req := newRequest("team-d", 100, 100)
	require.NoError(t, p.RequestHeader(t.Context(), req))
	inflight, _ := usage(p, "team-d")
	require.Equal(t, 1, inflight)

	p.RequestAbandoned(t.Context(), req)
	inflight, daily := usage(p, "team-d")
	assert.Equal(t, 0, inflight)
	assert.InDelta(t, 0, daily, 1e-9, "a request that was never dispatched is refunded in full")

	complete(p, req, 100, 90)
	_, daily = usage(p, "team-d")
	assert.InDelta(t, 0, daily, 1e-9, "a later end of stream does not settle again")
}

func TestRequestAbandonedAfterCompletionIsNoOp(t *testing.T) {
	p, _ := newTestPlugin(t, nil)
	req := newRequest("team-d", 100, 100)
	require.NoError(t, p.RequestHeader(t.Context(), req))
	complete(p, req, 100, 100)
	p.RequestAbandoned(t.Context(), req)
	inflight, daily := usage(p, "team-d")
	assert.Equal(t, 0, inflight)
	assert.InDelta(t, 300, daily, 1e-9)
}

// TestDisconnectIsSettledAtEndOfStream verifies that the end of the request's stream context does
// not settle the request: a client that reads a generation and disconnects before the usage
// chunk is still charged when the forced end of stream arrives.
func TestDisconnectIsSettledAtEndOfStream(t *testing.T) {
	p, _ := newTestPlugin(t, nil)
	ctx, cancel := context.WithCancel(t.Context())
	req := newRequest("team-d", 100, 100)
	require.NoError(t, p.RequestHeader(ctx, req))
	cancel()
	inflight, _ := usage(p, "team-d")
	assert.Equal(t, 1, inflight, "the slot is held until end of stream")

	complete(p, req, 100, 90)
	inflight, daily := usage(p, "team-d")
	assert.Equal(t, 0, inflight)
	assert.InDelta(t, 280, daily, 1e-9, "100 + 2*90 weighted tokens served")
}

// TestConcurrentSettlement runs requests that settle by end of stream and by abandonment in
// parallel. Run under -race.
func TestConcurrentSettlement(t *testing.T) {
	p, _ := newTestPlugin(t, func(params *Parameters) {
		params.Teams = append(params.Teams, TeamConfig{ID: "team-x", Class: "batch", MaxConcurrency: 1000})
	})
	var wg sync.WaitGroup
	for i := range 50 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 20 {
				req := newRequest("team-x", 1, 1)
				if err := p.RequestHeader(t.Context(), req); err != nil {
					continue
				}
				if i%2 == 0 {
					p.RequestAbandoned(t.Context(), req)
				} else {
					complete(p, req, 1, 1)
				}
			}
		}()
	}
	wg.Wait()
	inflight, _ := usage(p, "team-x")
	assert.Equal(t, 0, inflight)
}

// objectivePriority is the priority the InferenceObjective sets in the report-only tests. It is
// sheddable (negative), so a test catches report-only mode making it non-sheddable.
const objectivePriority = -5

// newObjectiveRequest is newRequest with an output cap of 10 and the InferenceObjective priority set.
func newObjectiveRequest(team string, promptTokens int) *fwksched.InferenceRequest {
	req := newRequest(team, promptTokens, 10)
	req.Objectives.Priority = objectivePriority
	return req
}

// requireUnchanged asserts that the plugin produced no priority and no tenant for req.
func requireUnchanged(t *testing.T, req *fwksched.InferenceRequest, msgAndArgs ...any) {
	t.Helper()
	_, priority := req.GetAttribute(fwkrh.PriorityKey)
	_, tenant := req.GetAttribute(fwkrh.TenantKey)
	assert.False(t, priority, msgAndArgs...)
	assert.False(t, tenant, msgAndArgs...)
	assert.Equal(t, objectivePriority, servedPriority(req), msgAndArgs...)
}

// TestReportOnlyLeavesRequestUnchanged verifies that report-only mode records downgrades and
// rejections without applying them, and leaves the request's priority and fairness ID alone.
func TestReportOnlyLeavesRequestUnchanged(t *testing.T) {
	p, _ := newTestPlugin(t, func(params *Parameters) { params.Mode = ModeReportOnly })

	oversized := newObjectiveRequest("team-a", 5000)
	require.NoError(t, p.RequestHeader(t.Context(), oversized), "a would-be downgrade is recorded, not applied")
	requireUnchanged(t, oversized, "team-a keeps its objective priority")
	assert.Empty(t, servedFairnessID(oversized), "the team is not made the fairness ID")

	reqs := make([]*fwksched.InferenceRequest, 0, 5)
	for range 5 {
		req := newObjectiveRequest("team-b", 10)
		require.NoError(t, p.RequestHeader(t.Context(), req), "a would-be rejection is recorded, not applied")
		requireUnchanged(t, req, "team-b keeps its objective priority")
		resp := &fwkrh.Response{Headers: map[string]string{}}
		p.ResponseHeader(t.Context(), req, resp, nil)
		assert.Empty(t, resp.Headers, "report-only mode adds no response headers")
		reqs = append(reqs, req)
	}
	inflight, _ := usage(p, "team-b")
	assert.Equal(t, 1, inflight, "a would-be rejection holds no slot, as in enforce-limits mode")
	for _, req := range reqs {
		complete(p, req, 10, 10)
	}
	inflight, _ = usage(p, "team-b")
	assert.Equal(t, 0, inflight)
}

// TestOnlyEnforceLimitsSetsTheClassPriority verifies that enforce-limits mode serves each request
// at its team's class or the class below, and that report-only mode keeps the objective
// priority in every case, so a sheddable objective stays sheddable.
func TestOnlyEnforceLimitsSetsTheClassPriority(t *testing.T) {
	cases := []struct {
		name                string
		req                 func() *fwksched.InferenceRequest
		setup               int // team-a requests served within the contract first, to fill its concurrency commit of 2
		enforceLimitsPrio   int
		enforceLimitsErrors bool
	}{
		{name: "critical within contract", req: func() *fwksched.InferenceRequest { return newObjectiveRequest("team-a", 10) }, enforceLimitsPrio: 100},
		{name: "unlisted team within contract", req: func() *fwksched.InferenceRequest { return newObjectiveRequest("stranger", 10) }, enforceLimitsPrio: 10},
		{name: "batch within contract", req: func() *fwksched.InferenceRequest { return newObjectiveRequest("team-b", 10) }, enforceLimitsPrio: -10},
		{name: "critical over size", req: func() *fwksched.InferenceRequest { return newObjectiveRequest("team-a", 5000) }, enforceLimitsPrio: 10},
		{name: "critical over concurrency", req: func() *fwksched.InferenceRequest { return newObjectiveRequest("team-a", 10) }, setup: 2, enforceLimitsPrio: 10},
		{name: "batch over size", req: func() *fwksched.InferenceRequest { return newObjectiveRequest("team-b", 5000) }, enforceLimitsErrors: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			for _, mode := range []string{ModeEnforceLimits, ModeReportOnly} {
				p, _ := newTestPlugin(t, func(params *Parameters) { params.Mode = mode })
				for range tc.setup {
					require.NoError(t, p.RequestHeader(t.Context(), newObjectiveRequest("team-a", 10)))
				}
				req := tc.req()
				err := p.RequestHeader(t.Context(), req)
				if mode == ModeEnforceLimits && tc.enforceLimitsErrors {
					require.Error(t, err)
					continue
				}
				require.NoError(t, err)
				if mode == ModeReportOnly {
					requireUnchanged(t, req, mode)
					continue
				}
				assert.Equal(t, tc.enforceLimitsPrio, servedPriority(req), mode)
			}
		})
	}
}

// TestReportOnlyDecisionsMatchEnforceLimits verifies that report-only mode records the same
// decisions that enforce-limits mode applies, for the same requests.
func TestReportOnlyDecisionsMatchEnforceLimits(t *testing.T) {
	for _, mode := range []string{ModeEnforceLimits, ModeReportOnly} {
		t.Run(mode, func(t *testing.T) {
			p, clock := newTestPlugin(t, func(params *Parameters) { params.Mode = mode })
			decide := func(req *fwksched.InferenceRequest, class, servedClass, decision, reason string) {
				t.Helper()
				team := req.Headers[metadata.FlowFairnessIDKey]
				before := decisions(mode, team, class, servedClass, decision, reason)
				_ = p.RequestHeader(t.Context(), req)
				assert.InDelta(t, 1, decisions(mode, team, class, servedClass, decision, reason)-before, 1e-9)
			}
			for range 2 {
				decide(newRequest("team-a", 10, 10), "critical", "critical", decisionWithinContract, "")
			}
			decide(newRequest("team-a", 10, 10), "critical", "standard", decisionDowngraded, reasonConcurrency)
			decide(newRequest("team-a", 5000, 10), "critical", "standard", decisionDowngraded, reasonSize)

			// team-b is in the lowest class with a concurrency commit of 1. A would-be rejection must
			// hold no slot, so once the in-contract request completes the next one is within the contract again.
			first := newRequest("team-b", 10, 10)
			decide(first, "batch", "batch", decisionWithinContract, "")
			decide(newRequest("team-b", 10, 10), "batch", "", decisionRejectedConcurrency, reasonConcurrency)
			complete(p, first, 10, 10)
			decide(newRequest("team-b", 10, 10), "batch", "batch", decisionWithinContract, "")

			decide(newRequest("team-d", 100, 100), "batch", "batch", decisionWithinContract, "")
			decide(newRequest("team-d", 100, 100), "batch", "", decisionRejectedDaily, reasonDaily)

			// team-r has a rate commit of 1 per second. A would-be rejection must take no place in
			// the window, so a second later the next request is within the contract again.
			decide(newRequest("team-r", 10, 10), "batch", "batch", decisionWithinContract, "")
			decide(newRequest("team-r", 10, 10), "batch", "", decisionRejectedRate, reasonRate)
			clock.t = clock.t.Add(time.Second)
			decide(newRequest("team-r", 10, 10), "batch", "batch", decisionWithinContract, "")

			// team-i has an input-token rate of 100 per second. A would-be rejection must take no
			// tokens: 0.4s later the bucket holds 20 + 40, enough for the next 50.
			decide(newRequest("team-i", 80, 10), "batch", "batch", decisionWithinContract, "")
			decide(newRequest("team-i", 50, 10), "batch", "", decisionRejectedInputRate, reasonInputRate)
			clock.t = clock.t.Add(400 * time.Millisecond)
			decide(newRequest("team-i", 50, 10), "batch", "batch", decisionWithinContract, "")
		})
	}
}

// decisions returns the decision counter for one label combination.
func decisions(mode, team, class, servedClass, decision, reason string) float64 {
	return promtestutil.ToFloat64(contractDecisions.WithLabelValues(
		team, class, servedClass, decision, reason, mode))
}

// TestDecisionReason verifies that a downgraded or rejected request records the limit it
// exceeded, and that a request within the contract records none.
func TestDecisionReason(t *testing.T) {
	cases := []struct {
		name        string
		mutate      func(*Parameters)
		team        string
		setup       []*fwksched.InferenceRequest // served within the contract first, to fill a commit
		req         *fwksched.InferenceRequest
		servedClass string
		decision    string
		reason      string
	}{
		{
			name: "within contract", team: "team-a", req: newRequest("team-a", 10, 10),
			servedClass: "critical", decision: decisionWithinContract, reason: "",
		},
		{
			name: "downgraded over prompt size", team: "team-a", req: newRequest("team-a", 2000, 10),
			servedClass: "standard", decision: decisionDowngraded, reason: reasonSize,
		},
		{
			name: "downgraded over output size", team: "team-a", req: newRequest("team-a", 10, 500),
			servedClass: "standard", decision: decisionDowngraded, reason: reasonSize,
		},
		{
			name: "downgraded over concurrency", team: "team-a",
			setup:       []*fwksched.InferenceRequest{newRequest("team-a", 10, 10), newRequest("team-a", 10, 10)},
			req:         newRequest("team-a", 10, 10),
			servedClass: "standard", decision: decisionDowngraded, reason: reasonConcurrency,
		},
		{
			name:   "downgraded over daily budget",
			mutate: func(p *Parameters) { p.Teams[0].MaxConcurrency = 0; p.Teams[0].DailyTokens = 500 },
			team:   "team-a", setup: []*fwksched.InferenceRequest{newRequest("team-a", 100, 100)},
			req:         newRequest("team-a", 100, 100),
			servedClass: "standard", decision: decisionDowngraded, reason: reasonDaily,
		},
		{
			name:   "size is reported before daily budget and concurrency",
			mutate: func(p *Parameters) { p.Teams[0].MaxConcurrency = 1; p.Teams[0].DailyTokens = 500 },
			team:   "team-a", setup: []*fwksched.InferenceRequest{newRequest("team-a", 100, 100)},
			req:         newRequest("team-a", 2000, 10),
			servedClass: "standard", decision: decisionDowngraded, reason: reasonSize,
		},
		{
			name:   "daily budget is reported before concurrency",
			mutate: func(p *Parameters) { p.Teams[0].MaxConcurrency = 1; p.Teams[0].DailyTokens = 500 },
			team:   "team-a", setup: []*fwksched.InferenceRequest{newRequest("team-a", 100, 100)},
			req:         newRequest("team-a", 100, 100),
			servedClass: "standard", decision: decisionDowngraded, reason: reasonDaily,
		},
		{
			name: "rejected over size", team: "team-b", req: newRequest("team-b", 2000, 10),
			servedClass: "", decision: decisionRejectedSize, reason: reasonSize,
		},
		{
			name: "rejected over concurrency", team: "team-b",
			setup:       []*fwksched.InferenceRequest{newRequest("team-b", 10, 10)},
			req:         newRequest("team-b", 10, 10),
			servedClass: "", decision: decisionRejectedConcurrency, reason: reasonConcurrency,
		},
		{
			name:   "downgraded over request rate",
			mutate: func(p *Parameters) { p.Teams[0].MaxConcurrency = 0; p.Teams[0].MaxReqsPerSec = 1 },
			team:   "team-a", setup: []*fwksched.InferenceRequest{newRequest("team-a", 10, 10)},
			req:         newRequest("team-a", 10, 10),
			servedClass: "standard", decision: decisionDowngraded, reason: reasonRate,
		},
		{
			name:   "concurrency is reported before request rate",
			mutate: func(p *Parameters) { p.Teams[0].MaxConcurrency = 1; p.Teams[0].MaxReqsPerSec = 1 },
			team:   "team-a", setup: []*fwksched.InferenceRequest{newRequest("team-a", 10, 10)},
			req:         newRequest("team-a", 10, 10),
			servedClass: "standard", decision: decisionDowngraded, reason: reasonConcurrency,
		},
		{
			name: "rejected over request rate", team: "team-r",
			setup:       []*fwksched.InferenceRequest{newRequest("team-r", 10, 10)},
			req:         newRequest("team-r", 10, 10),
			servedClass: "", decision: decisionRejectedRate, reason: reasonRate,
		},
		{
			name:   "downgraded over input-token rate",
			mutate: func(p *Parameters) { p.Teams[0].MaxConcurrency = 0; p.Teams[0].MaxInputTokensPerSec = 100 },
			team:   "team-a", setup: []*fwksched.InferenceRequest{newRequest("team-a", 80, 10)},
			req:         newRequest("team-a", 50, 10),
			servedClass: "standard", decision: decisionDowngraded, reason: reasonInputRate,
		},
		{
			name:   "downgraded over uncached-token rate",
			mutate: func(p *Parameters) { p.Teams[0].MaxConcurrency = 0; p.Teams[0].MaxUncachedTokensPerSec = 100 },
			team:   "team-a", setup: []*fwksched.InferenceRequest{newRequest("team-a", 80, 10)},
			req:         newRequest("team-a", 50, 10),
			servedClass: "standard", decision: decisionDowngraded, reason: reasonUncachedRate,
		},
		{
			name: "request rate is reported before input-token rate",
			mutate: func(p *Parameters) {
				p.Teams[0].MaxConcurrency, p.Teams[0].MaxReqsPerSec, p.Teams[0].MaxInputTokensPerSec = 0, 1, 100
			},
			team: "team-a", setup: []*fwksched.InferenceRequest{newRequest("team-a", 80, 10)},
			req:         newRequest("team-a", 50, 10),
			servedClass: "standard", decision: decisionDowngraded, reason: reasonRate,
		},
		{
			name: "input-token rate is reported before uncached-token rate",
			mutate: func(p *Parameters) {
				p.Teams[0].MaxConcurrency, p.Teams[0].MaxInputTokensPerSec, p.Teams[0].MaxUncachedTokensPerSec = 0, 100, 100
			},
			team: "team-a", setup: []*fwksched.InferenceRequest{newRequest("team-a", 80, 10)},
			req:         newRequest("team-a", 50, 10),
			servedClass: "standard", decision: decisionDowngraded, reason: reasonInputRate,
		},
		{
			name: "rejected over input-token rate", team: "team-i",
			setup:       []*fwksched.InferenceRequest{newRequest("team-i", 80, 10)},
			req:         newRequest("team-i", 50, 10),
			servedClass: "", decision: decisionRejectedInputRate, reason: reasonInputRate,
		},
		{
			name: "rejected over uncached-token rate", team: "team-u",
			setup:       []*fwksched.InferenceRequest{newRequest("team-u", 80, 10)},
			req:         newRequest("team-u", 50, 10),
			servedClass: "", decision: decisionRejectedUncachedRate, reason: reasonUncachedRate,
		},
		{
			name: "rejected over daily budget", team: "team-d",
			setup:       []*fwksched.InferenceRequest{newRequest("team-d", 100, 100)},
			req:         newRequest("team-d", 100, 100),
			servedClass: "", decision: decisionRejectedDaily, reason: reasonDaily,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p, _ := newTestPlugin(t, tc.mutate)
			for _, req := range tc.setup {
				require.NoError(t, p.RequestHeader(t.Context(), req))
			}
			class := p.classes[p.teams[tc.team].classIndex].Name
			before := decisions(ModeEnforceLimits, tc.team, class, tc.servedClass, tc.decision, tc.reason)
			_ = p.RequestHeader(t.Context(), tc.req)
			assert.InDelta(t, 1, decisions(ModeEnforceLimits, tc.team, class, tc.servedClass, tc.decision, tc.reason)-before, 1e-9)
		})
	}
}

func TestUntilNextDay(t *testing.T) {
	ist := time.FixedZone("IST", 2*60*60)
	cases := []struct {
		name string
		now  time.Time
		want time.Duration
	}{
		{name: "midday", now: time.Date(2026, 11, 12, 12, 0, 0, 0, time.UTC), want: 12 * time.Hour},
		{name: "at midnight", now: time.Date(2026, 11, 12, 0, 0, 0, 0, time.UTC), want: 24 * time.Hour},
		{name: "end of month", now: time.Date(2026, 11, 30, 23, 59, 30, 0, time.UTC), want: 30 * time.Second},
		{name: "non-UTC location", now: time.Date(2026, 11, 13, 1, 0, 0, 0, ist), want: time.Hour},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, untilNextDay(tc.now))
		})
	}
}

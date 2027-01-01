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

package specaccept

import (
	"encoding/json"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	attrspecaccept "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/specaccept"
)

func TestDecodeAndValidateConfig(t *testing.T) {
	t.Parallel()
	t.Run("defaults_and_custom_fields", func(t *testing.T) {
		t.Parallel()
		def, err := decodeAndValidateConfig(nil)
		require.NoError(t, err)
		assert.True(t, def.acceptedSpec.name == DefaultAcceptedTokensMetric && def.draftSpec.name == DefaultDraftTokensMetric && def.minDraftTokensPerUpdate == DefaultMinDraftTokensPerUpdate && def.minSinceBootDrafts == DefaultMinSinceBootDrafts && def.ewmaAlpha == DefaultEWMAAlpha && def.staleAfter == DefaultStaleAfter && def.rankLabelName == DefaultRankLabelName && !def.filterByRank)
		assert.Equal(t, fwkplugin.NewDataKey("SpecAcceptRateWindow", "spec-accept-rate-extractor"), attrspecaccept.SpecAcceptRateWindowDataKey)
		custom, err := decodeAndValidateConfig(json.NewDecoder(strings.NewReader(`{"acceptedTokensMetric":"custom_acc_total{kind=\"a\",drop!=\"x\"}","draftTokensMetric":"custom_draft_total","minDraftTokensPerUpdate":150,"staleAfter":"5s","minSinceBootDrafts":500,"ewmaAlpha":0.25,"rankLabelName":"dp","filterByRank":true}`)))
		require.NoError(t, err)
		assert.True(t, custom.acceptedSpec.name == "custom_acc_total" && custom.draftSpec.name == "custom_draft_total" && custom.minDraftTokensPerUpdate == 150 && custom.minSinceBootDrafts == 500 && custom.ewmaAlpha == 0.25 && custom.staleAfter == 5*time.Second && custom.rankLabelName == "dp" && custom.filterByRank)
		assert.Equal(t, map[string]string{"kind": "a"}, custom.acceptedSpec.labels)
		assert.Equal(t, map[string]string{"drop": "x"}, custom.acceptedSpec.notLabels)
	})
	for _, tc := range []struct{ name, raw string }{
		{"unknown_field", `{"bogus":1}`}, {"trailing_json", `{} {}`}, {"malformed_trailing", `{} bad`}, {"bare_int_stale", `{"staleAfter":10}`},
		{"bad_dur_stale", `{"staleAfter":"nope"}`}, {"zero_stale", `{"staleAfter":"0s"}`}, {"neg_stale", `{"staleAfter":"-5s"}`}, {"zero_min_draft", `{"minDraftTokensPerUpdate":0}`},
		{"neg_min_boot", `{"minSinceBootDrafts":-1}`}, {"alpha_zero", `{"ewmaAlpha":0}`}, {"alpha_gt_one", `{"ewmaAlpha":1.1}`}, {"whitespace_spec", `{"acceptedTokensMetric":"   "}`},
		{"bad_metric_name", `{"acceptedTokensMetric":"123bad"}`}, {"trailing_brace", `{"acceptedTokensMetric":"m_total{} extra"}`}, {"missing_op", `{"acceptedTokensMetric":"m_total{foo}"}`},
		{"bad_label_name", `{"acceptedTokensMetric":"m_total{1a=\"x\"}"}`}, {"regex_op", `{"acceptedTokensMetric":"m_total{foo=~\"bar\"}"}`}, {"neg_regex_op", `{"acceptedTokensMetric":"m_total{foo!~\"bar\"}"}`},
		{"double_eq", `{"acceptedTokensMetric":"m_total{foo==bar}"}`}, {"missing_val", `{"acceptedTokensMetric":"m_total{k=}"}`}, {"missing_comma", `{"acceptedTokensMetric":"m_total{k=\"a\" m=\"b\"}"}`},
		{"bad_backtick", `{"acceptedTokensMetric":"m_total{k=\u0060abc}"}`}, {"unterminated_quote", `{"acceptedTokensMetric":"m_total{k=\"abc}"}`}, {"bad_escape", `{"acceptedTokensMetric":"m_total{k=\"\\q\"}"}`},
		{"identical_metrics", `{"acceptedTokensMetric":"m_total","draftTokensMetric":"m_total"}`}, {"contradictory_nonempty", `{"acceptedTokensMetric":"m_total{k=\"a\",k!=\"a\"}"}`},
		{"contradictory_empty", `{"acceptedTokensMetric":"m_total{k=\"\",k!=\"\"}"}`}, {"multi_required", `{"acceptedTokensMetric":"m_total{k=\"a\",k=\"b\"}"}`},
		{"multi_excluded", `{"acceptedTokensMetric":"m_total{k!=\"a\",k!=\"b\"}"}`}, {"overlap_bare_filtered", `{"acceptedTokensMetric":"m_total","draftTokensMetric":"m_total{k=\"a\"}"}`},
		{"overlap_ineq_subset", `{"acceptedTokensMetric":"m_total{k=\"a\",k!=\"b\"}","draftTokensMetric":"m_total{k=\"a\"}"}`}, {"overlap_two_ne", `{"acceptedTokensMetric":"m_total{k!=\"a\"}","draftTokensMetric":"m_total{k!=\"b\"}"}`},
		{"invalid_rank_label", `{"rankLabelName":"bad-label"}`},
	} {
		t.Run("invalid_"+tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := decodeAndValidateConfig(json.NewDecoder(strings.NewReader(tc.raw)))
			require.Error(t, err)
		})
	}
	for _, tc := range []struct{ name, raw string }{
		{"disjoint_eq", `{"acceptedTokensMetric":"m_total{kind=\"acc\"}","draftTokensMetric":"m_total{kind=\"draft\"}"}`},
		{"disjoint_eq_ne", `{"acceptedTokensMetric":"m_total{kind=\"acc\"}","draftTokensMetric":"m_total{kind!=\"acc\"}"}`},
		{"disjoint_ne_eq", `{"acceptedTokensMetric":"m_total{kind!=\"acc\"}","draftTokensMetric":"m_total{kind=\"acc\"}"}`},
		{"disjoint_empty_nonempty", `{"acceptedTokensMetric":"m_total{a=\"\"}","draftTokensMetric":"m_total{a!=\"\"}"}`},
		{"quotes_and_boundary_alpha", `{"acceptedTokensMetric":"m_total{a=acc,b='x',c=\"q\\\"r\",d=\u0060raw\u0060}","draftTokensMetric":"m_total{a=draft}","ewmaAlpha":1.0,"rankLabelName":""}`},
	} {
		t.Run("valid_"+tc.name, func(t *testing.T) {
			t.Parallel()
			cfg, err := decodeAndValidateConfig(json.NewDecoder(strings.NewReader(tc.raw)))
			require.NoError(t, err)
			if tc.name == "quotes_and_boundary_alpha" {
				assert.Equal(t, map[string]string{"a": "acc", "b": "x", "c": `q"r`, "d": "raw"}, cfg.acceptedSpec.labels)
			}
		})
	}
}

func TestStateMachineTimelines(t *testing.T) {
	t.Parallel()
	type st struct {
		dt                         time.Duration
		acc, drf                   float64
		readOnly, wantOK, zeroPend bool
		want                       float64
	}
	const s, ms = time.Second, time.Millisecond
	cfg, err := decodeAndValidateConfig(nil)
	require.NoError(t, err)
	for _, tc := range []struct {
		name  string
		steps []st
	}{
		{"ewma_convergence", []st{{0, 0, 0, false, false, false, 0}, {s, 160, 200, false, true, false, 0.8}, {s, 240, 400, false, true, false, 0.6}, {s, 280, 600, false, true, false, 0.4}}},
		{"tiny_warmup_pooling", []st{{0, 0, 0, false, false, false, 0}, {200 * ms, 30, 50, false, false, false, 0}, {200 * ms, 60, 100, false, false, false, 0}, {200 * ms, 90, 150, false, false, false, 0}, {200 * ms, 119, 199, false, false, false, 0}, {200 * ms, 120, 200, false, true, false, 0.6}}},
		{"genuine_zero_acceptance", []st{{0, 0, 0, false, false, false, 0}, {s, 0, 200, false, true, false, 0}, {s, 200, 400, false, true, false, 0.5}}},
		{"clamping_above_one", []st{{0, 0, 0, false, false, false, 0}, {s, 250, 200, false, true, false, 1}}},
		{"stale_window_expiry_and_reopen", []st{{0, 500, 2000, false, true, false, 0.25}, {s, 540, 2200, false, true, false, 0.2}, {11 * s, 0, 0, true, false, false, 0}, {0, 540, 2200, false, false, false, 0}, {s, 720, 2400, false, true, false, 0.9}}},
		{"cold_published_expiry_no_relock", []st{{0, 300, 1200, false, true, false, 0.25}, {11 * s, 0, 0, true, false, false, 0}, {0, 340, 1250, false, false, false, 0}, {s, 460, 1400, false, true, false, 0.8}}},
		{"cold_unpublished_expiry_unset", []st{{0, 99, 990, false, false, false, 0}, {11 * s, 109, 1000, false, false, false, 0}, {s, 299, 1190, false, true, false, 1}}},
		{"cold_active_crossing_publishes", []st{{0, 99, 990, false, false, false, 0}, {s, 109, 1000, false, true, false, 0.109}}},
		{"reset_both_counters", []st{{0, 0, 0, false, false, false, 0}, {s, 40, 200, false, true, false, 0.2}, {s, 60, 300, false, true, false, 0.2}, {s, 2, 10, false, false, false, 0}, {s, 182, 210, false, true, false, 0.9}}},
		{"reset_accepted_only", []st{{0, 0, 0, false, false, false, 0}, {s, 40, 200, false, true, false, 0.2}, {s, 60, 300, false, true, false, 0.2}, {s, 5, 350, false, false, false, 0}, {s, 185, 550, false, true, false, 0.9}}},
		{"reset_draft_only", []st{{0, 0, 0, false, false, false, 0}, {s, 40, 200, false, true, false, 0.2}, {s, 60, 300, false, true, false, 0.2}, {s, 80, 250, false, false, false, 0}, {s, 260, 450, false, true, false, 0.9}}},
		{"reset_above_min_boot_publishes", []st{{0, 1500, 2000, false, true, false, 0.75}, {s, 800, 1000, false, true, false, 0.8}}},
		{"skew_fresh_no_progress_advance", []st{{0, 0, 0, false, false, false, 0}, {s, 40, 100, false, false, false, 0}, {6 * s, 60, 100, false, false, false, 0}, {5 * s, 100, 200, false, false, false, 0}}},
		{"skew_fresh_included_before_expiry", []st{{0, 0, 0, false, false, false, 0}, {s, 40, 100, false, false, false, 0}, {s, 60, 100, false, false, false, 0}, {s, 120, 200, false, true, false, 0.6}}},
		{"skew_stale_discarded_not_pooled", []st{{0, 0, 0, false, false, false, 0}, {11 * s, 50, 0, false, false, true, 0}, {s, 50, 200, false, true, false, 0}}},
		{"partial_pool_cleared_on_expiry", []st{{0, 0, 0, false, false, false, 0}, {s, 100, 150, false, false, false, 0}, {11 * s, 150, 210, false, false, false, 0}}},
		{"fresh_expiry_clears_recent_partial", []st{{0, 0, 0, false, false, false, 0}, {0, 40, 200, false, true, false, 0.2}, {9 * s, 190, 350, false, true, false, 0.2}, {s + time.Nanosecond, 244, 410, false, false, false, 0}, {s, 370, 550, false, true, false, 0.9}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var es endpointState
			now := time.Unix(1000, 0)
			for _, cur := range tc.steps {
				now = now.Add(cur.dt)
				if !cur.readOnly {
					_ = es.observe(now, cur.acc, cur.drf, cfg)
				}
				raw := es.read(func() time.Time { return now }, cfg.staleAfter)
				require.Equal(t, cur.wantOK, raw != nil)
				if cur.wantOK {
					assert.InDelta(t, cur.want, float64(raw.(attrmetrics.ScalarMetricValue)), 1e-9)
				}
				if cur.zeroPend {
					assert.True(t, es.pendingAccepted == 0 && es.pendingDraft == 0)
				}
			}
		})
	}
}

func TestStateTransitionsAndClockGuards(t *testing.T) {
	t.Parallel()
	cfg, err := decodeAndValidateConfig(nil)
	require.NoError(t, err)
	t.Run("transitions_and_out_of_order", func(t *testing.T) {
		t.Parallel()
		var es endpointState
		now := time.Unix(1000, 0)
		assert.Equal(t, transitionBaseline, es.observe(now, 0, 0, cfg))
		assert.Equal(t, transitionNoop, es.observe(now.Add(time.Second), 0, 0, cfg))
		assert.Equal(t, transitionPooled, es.observe(now.Add(2*time.Second), 40, 100, cfg))
		assert.Equal(t, transitionWindowUpdated, es.observe(now.Add(3*time.Second), 160, 200, cfg))
		assert.Equal(t, transitionReset, es.observe(now.Add(4*time.Second), 2, 10, cfg))
		assert.Equal(t, transitionOutOfOrder, es.observe(now.Add(3*time.Second), 200, 400, cfg))
		assert.Nil(t, es.read(func() time.Time { return now.Add(4 * time.Second) }, cfg.staleAfter))
	})
	t.Run("read_backwards_clock_and_clamp01", func(t *testing.T) {
		t.Parallel()
		var es endpointState
		now := time.Unix(1000, 0)
		_ = es.observe(now, 0, 0, cfg)
		_ = es.observe(now.Add(time.Second), 160, 200, cfg)
		raw := es.read(func() time.Time { return now.Add(time.Second) }, cfg.staleAfter)
		require.NotNil(t, raw)
		assert.InDelta(t, 0.8, float64(raw.(attrmetrics.ScalarMetricValue)), 1e-9)
		assert.Nil(t, es.read(func() time.Time { return now }, cfg.staleAfter))
		assert.Equal(t, 0.0, clamp01(math.NaN()))
		assert.Equal(t, 0.0, clamp01(-0.5))
	})
}

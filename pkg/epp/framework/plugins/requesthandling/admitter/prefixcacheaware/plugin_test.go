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

package prefixcacheaware

import (
	"context"
	"net/http"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	extractormetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/composite"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/utilization"
	approxprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

// filteringDetector is a fakeDetector that also implements scheduling.Filter.
// keep selects the pods the hit-ratio and uncached-token checks see.
type filteringDetector struct {
	fakeDetector
	keep func([]fwksched.Endpoint) []fwksched.Endpoint
}

func (f *filteringDetector) Filter(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	return f.keep(endpoints)
}

// fakeDetector returns a fixed saturation, or a per-stage one when byStage is
// set, and records the pool size and stage of every call.
type fakeDetector struct {
	saturation float64
	byStage    map[string]float64
	poolSizes  []int
	stages     []string
}

func (f *fakeDetector) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "fake-detector", Name: "fake"}
}

func (f *fakeDetector) Saturation(ctx context.Context, endpoints []fwkdl.Endpoint) float64 {
	stage := flowcontrol.SaturationStageFromContext(ctx)
	f.poolSizes = append(f.poolSizes, len(endpoints))
	f.stages = append(f.stages, stage)
	if v, ok := f.byStage[stage]; ok {
		return v
	}
	return f.saturation
}

// withRole labels an endpoint with an llm-d.ai/role value.
func withRole(ep fwksched.Endpoint, role string) fwksched.Endpoint {
	ep.GetMetadata().Labels = map[string]string{bylabel.RoleLabel: role}
	return ep
}

// makeEndpoint creates an endpoint with hit blocks out of 100 and the given
// uncached token projection. hit < 0 leaves the prefix attribute absent;
// uncached < 0 leaves the uncached token attribute absent.
func makeEndpoint(name string, hit int, uncached int64) fwksched.Endpoint {
	meta := &fwkdl.EndpointMetadata{ID: types.NamespacedName{Name: name, Namespace: "default"}}
	ep := fwksched.NewEndpoint(meta, &fwkdl.Metrics{}, fwkdl.NewAttributes())
	if hit >= 0 {
		ep.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(hit, 100, 16))
	}
	ep.Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{})
	if uncached >= 0 {
		ep.Put(attrconcurrency.UncachedRequestTokensDataKey, &attrconcurrency.UncachedRequestTokens{Tokens: uncached})
	}
	return ep
}

// mustNew builds a plugin from a config the test expects to be valid.
func mustNew(t *testing.T, config Config, det *fakeDetector) *Plugin {
	t.Helper()
	p, err := New("test", config, det)
	require.NoError(t, err)
	return p
}

// decisionCount reads the decisions counter for one outcome of the "test" plugin.
func decisionCount(outcome string) float64 {
	return testutil.ToFloat64(decisions.WithLabelValues("test", outcome))
}

func validConfig() Config {
	return Config{
		SaturationDetectorRef: "det",
		ShedThreshold:         0.85,
		MinHitRatio:           0.6,
		ShedStatusCode:        http.StatusTooManyRequests,
	}
}

// sheddableRequest is a priority < 0 request, the only kind this admitter can shed.
func sheddableRequest() *fwksched.InferenceRequest {
	return &fwksched.InferenceRequest{
		RequestID:  "r1",
		Objectives: fwksched.RequestObjectives{Priority: -1},
	}
}

// makeSubBlockEndpoint carries a present prefix attribute for a prompt shorter
// than one KV block.
func makeSubBlockEndpoint(name string) fwksched.Endpoint {
	ep := makeEndpoint(name, -1, 0)
	ep.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(0, 0, 16))
	return ep
}

// denial unwraps the typed error an Admit call returned, or nil when admitted.
func denial(t *testing.T, err error) *errcommon.Error {
	t.Helper()
	if err == nil {
		return nil
	}
	var e errcommon.Error
	require.ErrorAs(t, err, &e, "denial must be a typed errcommon.Error")
	return &e
}

func TestAdmitDecisions(t *testing.T) {
	// Pool: hot has a 90% hit, warm 60%, cold 10%.
	hot := makeEndpoint("hot", 90, 1000)
	warm := makeEndpoint("warm", 60, 4000)
	cold := makeEndpoint("cold", 10, 9000)
	all := []fwksched.Endpoint{hot, warm, cold}

	// The precise producer stores the rounded-down tier score alongside the prefix length.
	cpu := makeEndpoint("cpu", -1, -1)
	cpu.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(5, 7, 16).WithCachedBlockCount(7))
	hinted := makeEndpoint("hinted", -1, -1)
	hinted.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(3, 7, 16).
		WithCachedBlockCount(7).WithConfirmedCachedBlockCount(0))
	boosted := makeEndpoint("boosted", -1, -1)
	boosted.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(10, 7, 16).WithCachedBlockCount(2))

	tests := []struct {
		name        string
		config      func(Config) Config
		saturation  float64
		endpoints   []fwksched.Endpoint
		wantCode    string // empty: admitted
		wantOutcome string
	}{
		{
			name:        "below threshold admits a cold request",
			saturation:  0.84,
			endpoints:   []fwksched.Endpoint{cold},
			wantOutcome: outcomeAdmittedBelowThreshold,
		},
		{
			name:        "at threshold a hot request is admitted",
			saturation:  0.85,
			endpoints:   all,
			wantOutcome: outcomeAdmittedHot,
		},
		{
			name:        "one warm endpoint among cold ones is enough",
			saturation:  0.9,
			endpoints:   []fwksched.Endpoint{cold, warm},
			wantOutcome: outcomeAdmittedHot,
		},
		{
			name:        "cpu_pinned_full_hit",
			config:      func(c Config) Config { c.MinHitRatio = 0.8; return c },
			saturation:  0.9,
			endpoints:   []fwksched.Endpoint{cpu},
			wantOutcome: outcomeAdmittedHot,
		},
		{
			name:        "speculative_prefix_counts_in_full",
			saturation:  0.9,
			endpoints:   []fwksched.Endpoint{hinted},
			wantOutcome: outcomeAdmittedHot,
		},
		{
			name:        "high_weight_short_prefix",
			saturation:  0.9,
			endpoints:   []fwksched.Endpoint{boosted},
			wantCode:    errcommon.ResourceExhausted,
			wantOutcome: outcomeShedCold,
		},
		{
			name:        "no hit anywhere is a cold shed",
			saturation:  0.9,
			endpoints:   []fwksched.Endpoint{cold, makeEndpoint("colder", 0, 9000)},
			wantCode:    errcommon.ResourceExhausted,
			wantOutcome: outcomeShedCold,
		},
		{
			name:        "missing prefix attribute counts as cold",
			saturation:  0.9,
			endpoints:   []fwksched.Endpoint{makeEndpoint("unknown", -1, 9000)},
			wantCode:    errcommon.ResourceExhausted,
			wantOutcome: outcomeShedCold,
		},
		{
			name:        "sub-block prompt is admitted",
			saturation:  0.9,
			endpoints:   []fwksched.Endpoint{makeSubBlockEndpoint("short")},
			wantOutcome: outcomeAdmittedSubBlock,
		},
		{
			name:        "a real block count overrides a sub-block attribute",
			saturation:  0.9,
			endpoints:   []fwksched.Endpoint{makeSubBlockEndpoint("short"), cold},
			wantCode:    errcommon.ResourceExhausted,
			wantOutcome: outcomeShedCold,
		},
		{
			name:        "503 mode selects ServiceUnavailable",
			config:      func(c Config) Config { c.ShedStatusCode = http.StatusServiceUnavailable; return c },
			saturation:  0.9,
			endpoints:   []fwksched.Endpoint{cold},
			wantCode:    errcommon.ServiceUnavailable,
			wantOutcome: outcomeShedCold,
		},
		{
			name:        "higher minHitRatio turns warm into cold",
			config:      func(c Config) Config { c.MinHitRatio = 0.8; return c },
			saturation:  0.9,
			endpoints:   []fwksched.Endpoint{warm, cold},
			wantCode:    errcommon.ResourceExhausted,
			wantOutcome: outcomeShedCold,
		},
		{
			name:        "small cold request is exempt",
			config:      func(c Config) Config { c.MinUncachedTokens = 500; return c },
			saturation:  0.9,
			endpoints:   []fwksched.Endpoint{makeEndpoint("c1", 0, 400), makeEndpoint("c2", 0, 9000)},
			wantOutcome: outcomeAdmittedSmallRequest,
		},
		{
			name:        "exemption uses the cheapest endpoint",
			config:      func(c Config) Config { c.MinUncachedTokens = 500; return c },
			saturation:  0.9,
			endpoints:   []fwksched.Endpoint{makeEndpoint("c1", 0, 600), makeEndpoint("c2", 0, 9000)},
			wantCode:    errcommon.ResourceExhausted,
			wantOutcome: outcomeShedCold,
		},
		{
			name:        "exemption needs the uncached token attribute",
			config:      func(c Config) Config { c.MinUncachedTokens = 500; return c },
			saturation:  0.9,
			endpoints:   []fwksched.Endpoint{makeEndpoint("c1", 0, -1), makeEndpoint("c2", 0, -1)},
			wantCode:    errcommon.ResourceExhausted,
			wantOutcome: outcomeShedCold,
		},
		{
			name:        "exemption ignores endpoints without the attribute",
			config:      func(c Config) Config { c.MinUncachedTokens = 500; return c },
			saturation:  0.9,
			endpoints:   []fwksched.Endpoint{makeEndpoint("c1", 0, -1), makeEndpoint("c2", 0, 400)},
			wantOutcome: outcomeAdmittedSmallRequest,
		},
		{
			name:        "single hot endpoint is admitted at full saturation",
			saturation:  1.0,
			endpoints:   []fwksched.Endpoint{hot},
			wantOutcome: outcomeAdmittedHot,
		},
		{
			name:        "empty input is admitted",
			saturation:  1.0,
			endpoints:   []fwksched.Endpoint{},
			wantOutcome: outcomeNotApplicable,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			resetMetrics()
			config := validConfig()
			if tc.config != nil {
				config = tc.config(config)
			}
			require.NoError(t, config.validate())
			det := &fakeDetector{saturation: tc.saturation}
			p := mustNew(t, config, det)
			d := denial(t, p.Admit(context.Background(), sheddableRequest(), tc.endpoints))

			if tc.wantCode == "" {
				assert.Nil(t, d, "request should be admitted")
			} else {
				require.NotNil(t, d, "request should be denied")
				assert.Equal(t, tc.wantCode, d.Code)
				// The client sees ordinary saturation backpressure, nothing about the cache state.
				assert.Equal(t, string(errcommon.RequestDroppedReasonSaturated), d.Headers[errcommon.RequestDroppedReasonHeaderKey])
				assert.Equal(t, shedMessage, d.Msg)
			}
			if len(tc.endpoints) > 0 {
				assert.Equal(t, []int{len(tc.endpoints)}, det.poolSizes, "an unlabelled pool is one decode stage, read whole")
				assert.Equal(t, []string{flowcontrol.SaturationStageDecode}, det.stages)
				assert.Equal(t, tc.saturation, testutil.ToFloat64(observedSaturation.WithLabelValues("test")))
			} else {
				assert.Empty(t, det.stages, "an empty pool does not call the detector")
				assert.Equal(t, 0.0, testutil.ToFloat64(observedSaturation.WithLabelValues("test")))
			}
			assert.Equal(t, 1.0, decisionCount(tc.wantOutcome), "exactly one decision, with outcome %q", tc.wantOutcome)
			assert.Equal(t, 1, testutil.CollectAndCount(decisions), "no other outcome was recorded")
		})
	}
}

// TestAdmitThresholdIsStateless checks that each decision depends only on the
// saturation read for that request: no hysteresis, no memory of earlier calls.
func TestAdmitThresholdIsStateless(t *testing.T) {
	resetMetrics()
	det := &fakeDetector{}
	p := mustNew(t, validConfig(), det) // T = 0.85
	cold := []fwksched.Endpoint{makeEndpoint("cold", 0, 9000)}

	admitted := func(saturation float64) bool {
		det.saturation = saturation
		return p.Admit(context.Background(), sheddableRequest(), cold) == nil
	}

	assert.True(t, admitted(0.849), "below T: admit")
	assert.False(t, admitted(0.85), "at T: shed")
	assert.True(t, admitted(0.849), "below T again: admit immediately")
	assert.False(t, admitted(0.95), "well above T: shed")
	assert.True(t, admitted(0.10), "idle: admit")
}

// TestAdmitSkipsNonSheddableRequests checks the priority gate shared with the
// other admitters: a nil request and priority >= 0 are admitted, and only
// priority < 0 reaches the shed rule. The saturation gauge updates on every
// real Admit call, including priority >= 0, and stays put for a nil request.
func TestAdmitSkipsNonSheddableRequests(t *testing.T) {
	resetMetrics()
	det := &fakeDetector{saturation: 0.95}
	p := mustNew(t, validConfig(), det)
	cold := []fwksched.Endpoint{makeEndpoint("cold", 0, 9000)}
	gauge := func() float64 {
		return testutil.ToFloat64(observedSaturation.WithLabelValues("test"))
	}

	assert.NoError(t, p.Admit(context.Background(), nil, cold))
	assert.Equal(t, 0.0, gauge(), "a nil request does not update the gauge")
	assert.Equal(t, 0, testutil.CollectAndCount(decisions))

	assert.NoError(t, p.Admit(context.Background(), &fwksched.InferenceRequest{
		Objectives: fwksched.RequestObjectives{Priority: 0},
	}, cold))
	assert.Equal(t, 0.95, gauge(), "priority 0 still records S")
	assert.Equal(t, 0, testutil.CollectAndCount(decisions), "priority >= 0 records no decision")

	det.saturation = 0.4
	assert.NoError(t, p.Admit(context.Background(), &fwksched.InferenceRequest{
		Objectives: fwksched.RequestObjectives{Priority: 5},
	}, cold))
	assert.Equal(t, 0.4, gauge(), "a later protected request moves the gauge")
	assert.Equal(t, 0, testutil.CollectAndCount(decisions))

	det.saturation = 1.0
	assert.Error(t, p.Admit(context.Background(), sheddableRequest(), cold))
	assert.Equal(t, 1.0, gauge())
	assert.Equal(t, 1.0, decisionCount(outcomeShedCold), "only the sheddable request is a shed decision")
	assert.Equal(t, 1, testutil.CollectAndCount(decisions))
}

// TestAdmitSheddablePriorityBelow checks that the configured cutoff, not zero,
// separates sheddable requests from protected ones.
func TestAdmitSheddablePriorityBelow(t *testing.T) {
	resetMetrics()
	config := validConfig()
	config.SheddablePriorityBelow = 61
	p := mustNew(t, config, &fakeDetector{saturation: 0.95})
	cold := []fwksched.Endpoint{makeEndpoint("cold", 0, 9000)}
	request := func(priority int) *fwksched.InferenceRequest {
		return &fwksched.InferenceRequest{Objectives: fwksched.RequestObjectives{Priority: priority}}
	}

	assert.Error(t, p.Admit(context.Background(), request(60), cold), "priority below the cutoff is shed when cold")
	assert.Equal(t, 1.0, decisionCount(outcomeShedCold))

	assert.NoError(t, p.Admit(context.Background(), request(61), cold), "priority at the cutoff is protected")
	assert.Equal(t, 1, testutil.CollectAndCount(decisions), "a protected request records no decision")
}

// TestAdmitUsesDetectorFilter checks the hit-ratio and uncached-token decisions
// against the pods the referenced detector's Filter keeps. Saturation stays on
// the full post-screener list. A fail-open Filter result, whether a subset or
// the full list, counts only the pods it keeps.
func TestAdmitUsesDetectorFilter(t *testing.T) {
	home := makeEndpoint("home", 80, 10)
	cold := makeEndpoint("cold", 0, 5000)

	t.Run("home pod removed and a cold pod kept sheds", func(t *testing.T) {
		resetMetrics()
		det := &filteringDetector{
			fakeDetector: fakeDetector{saturation: 1},
			keep: func(endpoints []fwksched.Endpoint) []fwksched.Endpoint {
				return []fwksched.Endpoint{endpoints[1]}
			},
		}
		p, err := New("test", validConfig(), det)
		require.NoError(t, err)

		require.Error(t, p.Admit(context.Background(), sheddableRequest(), []fwksched.Endpoint{home, cold}))
		assert.Equal(t, []int{2}, det.poolSizes, "saturation still sees both pods")
		assert.Equal(t, 1.0, decisionCount(outcomeShedCold))
	})

	t.Run("empty filter result sheds", func(t *testing.T) {
		resetMetrics()
		det := &filteringDetector{
			fakeDetector: fakeDetector{saturation: 1},
			keep: func([]fwksched.Endpoint) []fwksched.Endpoint {
				return nil
			},
		}
		p, err := New("test", validConfig(), det)
		require.NoError(t, err)

		require.Error(t, p.Admit(context.Background(), sheddableRequest(), []fwksched.Endpoint{home, cold}))
		assert.Equal(t, 1.0, decisionCount(outcomeShedCold))
	})

	t.Run("fail-open filter result still admits on the home pod", func(t *testing.T) {
		resetMetrics()
		det := &filteringDetector{
			fakeDetector: fakeDetector{saturation: 1},
			keep: func(endpoints []fwksched.Endpoint) []fwksched.Endpoint {
				return endpoints
			},
		}
		p, err := New("test", validConfig(), det)
		require.NoError(t, err)

		require.NoError(t, p.Admit(context.Background(), sheddableRequest(), []fwksched.Endpoint{home, cold}))
		assert.Equal(t, 1.0, decisionCount(outcomeAdmittedHot))
	})

	t.Run("small-request exemption ignores a pod the filter removed", func(t *testing.T) {
		resetMetrics()
		cfg := validConfig()
		cfg.MinUncachedTokens = 100
		det := &filteringDetector{
			fakeDetector: fakeDetector{saturation: 1},
			keep: func(endpoints []fwksched.Endpoint) []fwksched.Endpoint {
				return []fwksched.Endpoint{endpoints[1]}
			},
		}
		p, err := New("test", cfg, det)
		require.NoError(t, err)

		require.Error(t, p.Admit(context.Background(), sheddableRequest(), []fwksched.Endpoint{home, cold}))
		assert.Equal(t, 1.0, decisionCount(outcomeShedCold))
		assert.Equal(t, 0.0, decisionCount(outcomeAdmittedSmallRequest))
	})
}

// TestPoolSaturationByStage checks that S is evaluated per pipeline stage and
// the maximum taken, as flow control does, so one saturated stage is not
// averaged away by an idle one.
func TestPoolSaturationByStage(t *testing.T) {
	prefill := withRole(makeEndpoint("p1", 0, 9000), bylabel.RolePrefill)
	decode := withRole(makeEndpoint("d1", 0, 9000), bylabel.RoleDecode)
	both := withRole(makeEndpoint("pd1", 0, 9000), bylabel.RolePrefillDecode)
	encode := withRole(makeEndpoint("e1", 0, 9000), bylabel.RoleEncode)

	t.Run("saturated prefill tier sheds despite idle decode tier", func(t *testing.T) {
		resetMetrics()
		det := &fakeDetector{byStage: map[string]float64{
			flowcontrol.SaturationStagePrefill: 0.9,
			flowcontrol.SaturationStageDecode:  0.1,
		}}
		p := mustNew(t, validConfig(), det)

		require.Error(t, p.Admit(context.Background(), sheddableRequest(), []fwksched.Endpoint{prefill, decode}))
		assert.Equal(t, []string{flowcontrol.SaturationStagePrefill, flowcontrol.SaturationStageDecode}, det.stages)
		assert.Equal(t, []int{1, 1}, det.poolSizes)
		assert.Equal(t, 0.9, testutil.ToFloat64(observedSaturation.WithLabelValues("test")), "the gauge reports the maximum")
	})

	t.Run("interleaved endpoints count in both stages", func(t *testing.T) {
		det := &fakeDetector{}
		p := mustNew(t, validConfig(), det)
		require.NoError(t, p.Admit(context.Background(), sheddableRequest(), []fwksched.Endpoint{prefill, decode, both}))
		assert.Equal(t, []int{2, 2}, det.poolSizes)
	})

	t.Run("a stage with no endpoints is skipped", func(t *testing.T) {
		det := &fakeDetector{}
		p := mustNew(t, validConfig(), det)
		require.NoError(t, p.Admit(context.Background(), sheddableRequest(), []fwksched.Endpoint{prefill, encode}))
		assert.Equal(t, []string{flowcontrol.SaturationStagePrefill}, det.stages, "encode-only endpoints are not a stage")
		assert.Equal(t, []int{1}, det.poolSizes)
	})

	t.Run("empty_role_label_is_not_a_stage", func(t *testing.T) {
		det := &fakeDetector{}
		p := mustNew(t, validConfig(), det)
		emptyRole := withRole(makeEndpoint("r1", 0, 9000), "")
		require.NoError(t, p.Admit(context.Background(), sheddableRequest(), []fwksched.Endpoint{prefill, emptyRole}))
		assert.Equal(t, []string{flowcontrol.SaturationStagePrefill}, det.stages, "every role filter rejects an empty role")
		assert.Equal(t, []int{1}, det.poolSizes)
	})

	t.Run("no stage at all falls back to the whole pool", func(t *testing.T) {
		det := &fakeDetector{saturation: 1.0}
		p := mustNew(t, validConfig(), det)
		require.Error(t, p.Admit(context.Background(), sheddableRequest(), []fwksched.Endpoint{encode}), "S = 1.0 over the whole pool and no prefix hit: shed")
		assert.Equal(t, []string{""}, det.stages, "unpartitioned evaluation carries no stage")
		assert.Equal(t, []int{1}, det.poolSizes)
	})
}

func TestNewRejectsInvalidConfig(t *testing.T) {
	bad := validConfig()
	bad.ShedStatusCode = http.StatusInternalServerError
	_, err := New("test", bad, &fakeDetector{})
	require.ErrorContains(t, err, "shedStatusCode")

	_, err = New("test", validConfig(), nil)
	require.ErrorContains(t, err, "detector")
}

// consumingDetector declares the data keys a real detector would.
type consumingDetector struct {
	fakeDetector
	deps fwkplugin.DataDependencies
}

func (d *consumingDetector) Consumes() fwkplugin.DataDependencies { return d.deps }

// compositeDetector exposes children the way max-saturation-detector does, and
// declares no keys of its own.
type compositeDetector struct {
	fakeDetector
	children []flowcontrol.SaturationDetector
}

func (d *compositeDetector) ChildDetectors() []flowcontrol.SaturationDetector { return d.children }

func TestDataDependencies(t *testing.T) {
	config := validConfig()
	config.PrefixMatchInfoProducerName = "precise"
	config.InFlightLoadProducerName = "loads"
	prefixKey := attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName("precise")
	uncachedKey := attrconcurrency.UncachedRequestTokensDataKey.WithNonEmptyProducerName("loads")
	detectorLoadKey := attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName("detector-loads")

	p, err := New("test", config, &fakeDetector{})
	require.NoError(t, err)
	deps := p.Consumes()
	assert.Contains(t, deps.Required, prefixKey)
	assert.NotContains(t, deps.Required, uncachedKey, "exemption off: the admitter does not declare the token count")
	assert.NotContains(t, deps.Optional, uncachedKey)
	assert.Empty(t, deps.Optional, "a detector with no Consumes adds no keys")

	config.MinUncachedTokens = 100
	p, err = New("test", config, &fakeDetector{})
	require.NoError(t, err)
	deps = p.Consumes()
	assert.Contains(t, deps.Required, uncachedKey, "exemption on: the token count is required")
	assert.NotContains(t, deps.Optional, uncachedKey)

	config.MinUncachedTokens = 0
	det := &consumingDetector{deps: fwkplugin.DataDependencies{
		Required: map[fwkplugin.DataKey]any{detectorLoadKey: attrconcurrency.InFlightLoad{}},
		Optional: map[fwkplugin.DataKey]any{uncachedKey: attrconcurrency.UncachedRequestTokens{}},
	}}
	p, err = New("test", config, det)
	require.NoError(t, err)
	deps = p.Consumes()
	assert.Contains(t, deps.Required, detectorLoadKey, "the detector's required key is required here")
	assert.Contains(t, deps.Optional, uncachedKey, "the detector's optional key stays optional")

	config.MinUncachedTokens = 100
	p, err = New("test", config, det)
	require.NoError(t, err)
	deps = p.Consumes()
	assert.Contains(t, deps.Required, uncachedKey, "the exemption promotes the detector's optional key")
	assert.NotContains(t, deps.Optional, uncachedKey)

	child := &consumingDetector{deps: fwkplugin.DataDependencies{
		Optional: map[fwkplugin.DataKey]any{detectorLoadKey: attrconcurrency.InFlightLoad{}},
	}}
	p, err = New("test", validConfig(), &compositeDetector{children: []flowcontrol.SaturationDetector{child}})
	require.NoError(t, err)
	deps = p.Consumes()
	assert.Contains(t, deps.Optional, detectorLoadKey, "a composite's children are walked")
}

// errorCount is a logr sink that counts Error calls.
type errorCount struct{ n int }

func (c *errorCount) Init(logr.RuntimeInfo)          {}
func (c *errorCount) Enabled(int) bool               { return true }
func (c *errorCount) Info(int, string, ...any)       {}
func (c *errorCount) Error(error, string, ...any)    { c.n++ }
func (c *errorCount) WithValues(...any) logr.LogSink { return c }
func (c *errorCount) WithName(string) logr.LogSink   { return c }

// TestAdmitReadsDetectorKeysThroughScope checks that a utilization detector,
// called from Admit on the scoped endpoints the Director passes in, can still
// subtract DeferredQueueSize. Waiting 5 of which 5 are deferred, against the
// default queue threshold of 5, is S = 0.125 from the KV term. A rejected read
// leaves the queue at 5 and S = 1.0, which sheds the cold request.
func TestAdmitReadsDetectorKeysThroughScope(t *testing.T) {
	resetMetrics()
	det := utilization.NewDetector("util", utilization.Config{
		QueueDepthThreshold:       5,
		KVCacheUtilThreshold:      0.8,
		MetricsStalenessThreshold: time.Hour,
		StalenessPolicy:           utilization.StalenessSaturated,
	}, logr.Discard())
	config := validConfig()
	config.SaturationDetectorRef = "util"
	p, err := New("scope", config, det)
	require.NoError(t, err)
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{p})

	meta := &fwkdl.EndpointMetadata{ID: types.NamespacedName{Name: "pod", Namespace: "default"}}
	metrics := &fwkdl.Metrics{WaitingQueueSize: 5, KVCacheUsagePercent: 0.1, UpdateTime: time.Now()}
	ep := fwksched.NewEndpoint(meta, metrics, fwkdl.NewAttributes())
	for key, value := range det.Consumes().Optional {
		if _, ok := value.(attrmetrics.ScalarMetricValue); ok {
			ep.Put(key, attrmetrics.ScalarMetricValue(5))
		}
	}

	sink := &errorCount{}
	_, scoped, _ := datalayer.ScopeInvocation(logr.New(sink), fwkrh.AdmissionExtensionPoint, p, sheddableRequest(), []fwksched.Endpoint{ep})
	require.NoError(t, p.Admit(context.Background(), sheddableRequest(), scoped))
	assert.Equal(t, 0, sink.n, "the detector's keys are declared, so the scope rejects nothing")
	assert.Equal(t, 1.0, testutil.ToFloat64(decisions.WithLabelValues("scope", outcomeAdmittedBelowThreshold)))
	assert.InDelta(t, 0.125, testutil.ToFloat64(observedSaturation.WithLabelValues("scope")), 1e-9)
}

// TestConsumesOrdersWithProducers checks that declaring the detector's keys on
// the admitter still passes the data-graph layer check. The admitter is a
// request-control plugin, so it may consume producer keys. A composite
// contributes its children's keys without declaring them itself.
func TestConsumesOrdersWithProducers(t *testing.T) {
	handle := fwkplugin.NewEppHandle(t.Context(), func() []types.NamespacedName { return nil },
		fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
	add := func(name string, plugin fwkplugin.Plugin, err error) {
		t.Helper()
		require.NoError(t, err)
		handle.AddPlugin(name, plugin)
	}
	plugin, err := tokenizer.PluginFactory(tokenizer.PluginType, nil, handle)
	add(tokenizer.PluginType, plugin, err)
	plugin, err = approxprefix.ApproxPrefixCacheFactory(approxprefix.ApproxPrefixCachePluginType, nil, handle)
	add(approxprefix.ApproxPrefixCachePluginType, plugin, err)
	plugin, err = inflightload.InFlightLoadProducerFactory(inflightload.InFlightLoadProducerType, nil, handle)
	add(inflightload.InFlightLoadProducerType, plugin, err)
	plugin, err = extractormetrics.CoreMetricsExtractorFactory(extractormetrics.MetricsExtractorType, nil, handle)
	add(extractormetrics.MetricsExtractorType, plugin, err)
	plugin, err = utilization.UtilizationDetectorFactory(utilization.UtilizationDetectorType, nil, handle)
	add(utilization.UtilizationDetectorType, plugin, err)
	plugin, err = concurrency.ConcurrencyDetectorFactory(concurrency.ConcurrencyDetectorType,
		fwkplugin.StrictDecoder([]byte(`{"concurrencyMode":"hybrid","maxConcurrency":4,"maxTokenConcurrency":1000}`)), handle)
	add(concurrency.ConcurrencyDetectorType, plugin, err)
	plugin, err = composite.MaxSaturationDetectorFactory(composite.MaxSaturationDetectorType,
		fwkplugin.StrictDecoder([]byte(`{"detectors":["utilization-detector","concurrency-detector"]}`)), handle)
	add(composite.MaxSaturationDetectorType, plugin, err)
	plugin, err = Factory("shed", fwkplugin.StrictDecoder([]byte(`{
		"saturationDetectorRef":"max-saturation-detector",
		"shedThreshold":0.85,
		"minHitRatio":0.6
	}`)), handle)
	add("shed", plugin, err)

	_, err = datalayer.ValidateAndOrderDataDependencies(handle.GetAllPlugins())
	require.NoError(t, err)
}

func TestFactory(t *testing.T) {
	newHandle := func(t *testing.T, withDetector bool) fwkplugin.Handle {
		handle := fwkplugin.NewEppHandle(t.Context(), func() []types.NamespacedName { return nil })
		if withDetector {
			det, err := concurrency.ConcurrencyDetectorFactory("concurrency-detector",
				fwkplugin.StrictDecoder([]byte(`{"concurrencyMode":"hybrid","maxConcurrency":2,"maxTokenConcurrency":100}`)), handle)
			require.NoError(t, err)
			handle.AddPlugin("concurrency-detector", det)
		}
		handle.AddPlugin("not-a-detector", &notADetector{})
		return handle
	}

	t.Run("resolves the concurrency detector", func(t *testing.T) {
		plugin, err := Factory("shed", fwkplugin.StrictDecoder([]byte(`{"saturationDetectorRef":"concurrency-detector","shedThreshold":0.5,"minHitRatio":0.6}`)), newHandle(t, true))
		require.NoError(t, err)
		p := plugin.(*Plugin)
		assert.Equal(t, PluginType, p.TypedName().Type)
		assert.Equal(t, "shed", p.TypedName().Name)
		assert.Equal(t, errcommon.ResourceExhausted, p.errorCode)

		// End to end with the real detector: one endpoint at its request limit, one idle.
		// Pool saturation = avg(max(2/2, 0), 0) = 0.5 >= T, so shedding is active.
		busy := makeEndpoint("busy", 90, 10)
		busy.Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{Requests: 2})
		idle := makeEndpoint("idle", 0, 10)
		pool := []fwksched.Endpoint{busy, idle}

		dBusy := denial(t, p.Admit(context.Background(), sheddableRequest(), pool))
		require.NotNil(t, dBusy, "Filter drops busy at its request limit, and the remaining pod is cold")
		assert.Equal(t, errcommon.ResourceExhausted, dBusy.Code)

		coldIdle := makeEndpoint("idle", 0, 10)
		coldBusy := makeEndpoint("busy", 0, 10)
		coldBusy.Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{Requests: 2})
		d := denial(t, p.Admit(context.Background(), sheddableRequest(), []fwksched.Endpoint{coldBusy, coldIdle}))
		require.NotNil(t, d, "no endpoint has the prefix")
		assert.Equal(t, errcommon.ResourceExhausted, d.Code)
		assert.Equal(t, string(errcommon.RequestDroppedReasonSaturated), d.Headers[errcommon.RequestDroppedReasonHeaderKey])

		// Disaggregated pool: the prefill endpoint is at its request limit, the
		// decode endpoint is idle. Averaged together the detector would say 0.5;
		// per stage, prefill is 1.0, so a cold request is shed.
		resetMetrics()
		fullPrefill := withRole(makeEndpoint("prefill", 0, 10), bylabel.RolePrefill)
		fullPrefill.Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{Requests: 2})
		idleDecode := withRole(makeEndpoint("decode", 0, 10), bylabel.RoleDecode)
		strict, err := Factory("strict", fwkplugin.StrictDecoder([]byte(`{"saturationDetectorRef":"concurrency-detector","shedThreshold":0.9,"minHitRatio":0.6}`)), newHandle(t, true))
		require.NoError(t, err)
		require.Error(t, strict.(fwkrh.Admitter).Admit(context.Background(), sheddableRequest(), []fwksched.Endpoint{fullPrefill, idleDecode}))
		assert.Equal(t, 1.0, testutil.ToFloat64(observedSaturation.WithLabelValues("strict")))
	})

	t.Run("fail_open_excludes_overloaded_hot_endpoint", func(t *testing.T) {
		resetMetrics()
		handle := fwkplugin.NewEppHandle(t.Context(), func() []types.NamespacedName { return nil })
		det, err := concurrency.ConcurrencyDetectorFactory("concurrency-tokens",
			fwkplugin.StrictDecoder([]byte(`{"concurrencyMode":"tokens","maxTokenConcurrency":1000}`)), handle)
		require.NoError(t, err)
		handle.AddPlugin("concurrency-tokens", det)

		plugin, err := Factory("shed-tokens",
			fwkplugin.StrictDecoder([]byte(`{"saturationDetectorRef":"concurrency-tokens","shedThreshold":0.85,"minHitRatio":0.6}`)),
			handle)
		require.NoError(t, err)

		// Endpoint a holds the cache hit (90%) but is at its token limit (1000); endpoint b is
		// cold and below limit (900), though 900+1600 exceeds the limit. Pool saturation is 0.95.
		// Fail-open returns only b, so the sheddable request loses its only cache hit and is denied.
		hotFull := makeEndpoint("a", 90, 160)
		hotFull.Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{Tokens: 1000})
		coldUnder := makeEndpoint("b", 0, 1600)
		coldUnder.Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{Tokens: 900})

		d := denial(t, plugin.(fwkrh.Admitter).Admit(t.Context(), sheddableRequest(), []fwksched.Endpoint{hotFull, coldUnder}))
		require.NotNil(t, d)
		assert.Equal(t, errcommon.ResourceExhausted, d.Code)
		assert.Equal(t, string(errcommon.RequestDroppedReasonSaturated), d.Headers[errcommon.RequestDroppedReasonHeaderKey])

		// Once b also reaches its limit (1000), Saturation reaches 1.0 and Filter falls back to
		// returning both endpoints, so a request that reaches the admitter is admitted because
		// hot a is considered again.
		coldUnder.Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{Tokens: 1000})
		require.NoError(t, plugin.(fwkrh.Admitter).Admit(t.Context(), sheddableRequest(), []fwksched.Endpoint{hotFull, coldUnder}))
		assert.Equal(t, 1.0, testutil.ToFloat64(observedSaturation.WithLabelValues("shed-tokens")))
	})

	t.Run("missing ref", func(t *testing.T) {
		_, err := Factory("shed", fwkplugin.StrictDecoder([]byte(`{"saturationDetectorRef":"nope","shedThreshold":0.5,"minHitRatio":0.6}`)), newHandle(t, true))
		require.ErrorContains(t, err, "not found")
	})

	t.Run("ref is not a detector", func(t *testing.T) {
		_, err := Factory("shed", fwkplugin.StrictDecoder([]byte(`{"saturationDetectorRef":"not-a-detector","shedThreshold":0.5,"minHitRatio":0.6}`)), newHandle(t, true))
		require.ErrorContains(t, err, "must implement")
	})

	t.Run("nil parameters", func(t *testing.T) {
		_, err := Factory("shed", nil, newHandle(t, true))
		require.ErrorContains(t, err, "saturationDetectorRef is required")
	})

	t.Run("unknown field", func(t *testing.T) {
		_, err := Factory("shed", fwkplugin.StrictDecoder([]byte(`{"saturationDetectorRef":"concurrency-detector","shedThreshold":0.5,"minHitRatio":0.6,"bogus":1}`)), newHandle(t, true))
		require.Error(t, err)
	})

	t.Run("nil handle", func(t *testing.T) {
		_, err := Factory("shed", fwkplugin.StrictDecoder([]byte(`{"saturationDetectorRef":"concurrency-detector","shedThreshold":0.5,"minHitRatio":0.6}`)), nil)
		require.Error(t, err)
	})
}

type notADetector struct{}

func (notADetector) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "x", Name: "not-a-detector"}
}

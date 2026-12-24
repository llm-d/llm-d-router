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

package loader

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/usagelimits"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/usagelimits/softreflectiveceiling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/disagg"
)

func TestBuildDecodeOnlyAdmission(t *testing.T) {
	t.Parallel()

	type setup struct {
		deciders  []disagg.PrefixBasedPDDeciderConfig
		approx    string // name of an approximate prefix producer to add, if any
		notApprox string // name of a plugin that does not estimate cached tokens, if any
		// prefillOnlyDetector gates on a detector that evaluates only the prefill stage.
		prefillOnlyDetector bool
		// usageLimit is the type of the usage limit policy, the default one when empty.
		usageLimit string
	}
	decider := func(nonCached int, producer string) disagg.PrefixBasedPDDeciderConfig {
		return disagg.PrefixBasedPDDeciderConfig{NonCachedTokens: nonCached, PrefixMatchInfoProducerName: producer}
	}
	testCases := []struct {
		name          string
		setup         setup
		raw           *configapiv1.DecodeOnlyAdmissionConfig
		wantErr       string
		wantShort     int
		wantNonCached int
		wantCacheHit  int
	}{
		{
			name:          "short_only",
			setup:         setup{deciders: []disagg.PrefixBasedPDDeciderConfig{decider(512, "")}},
			raw:           &configapiv1.DecodeOnlyAdmissionConfig{ShortPromptTokens: 256},
			wantShort:     256,
			wantNonCached: 512,
		},
		{
			name:          "short_and_cache_hit_default_producer",
			setup:         setup{deciders: []disagg.PrefixBasedPDDeciderConfig{decider(512, "")}, approx: approximateprefix.ApproxPrefixCachePluginType},
			raw:           &configapiv1.DecodeOnlyAdmissionConfig{ShortPromptTokens: 256, CacheHit: &configapiv1.DecodeOnlyCacheHitConfig{MaxPromptTokens: 4096}},
			wantShort:     256,
			wantNonCached: 512,
			wantCacheHit:  4096,
		},
		{
			name:          "cache_hit_only_named_producer",
			setup:         setup{deciders: []disagg.PrefixBasedPDDeciderConfig{decider(512, "approx")}, approx: "approx"},
			raw:           &configapiv1.DecodeOnlyAdmissionConfig{CacheHit: &configapiv1.DecodeOnlyCacheHitConfig{MaxPromptTokens: 2048}},
			wantNonCached: 512,
			wantCacheHit:  2048,
		},
		{
			name:    "detector_without_decode_stage",
			setup:   setup{deciders: []disagg.PrefixBasedPDDeciderConfig{decider(512, "")}, prefillOnlyDetector: true},
			raw:     &configapiv1.DecodeOnlyAdmissionConfig{ShortPromptTokens: 256},
			wantErr: "to evaluate the decode stage",
		},
		{
			name:    "soft_reflective_ceiling",
			setup:   setup{deciders: []disagg.PrefixBasedPDDeciderConfig{decider(512, "")}, usageLimit: softreflectiveceiling.PolicyType},
			raw:     &configapiv1.DecodeOnlyAdmissionConfig{ShortPromptTokens: 256},
			wantErr: "cannot be combined with usage limit policy",
		},
		{
			name:    "no_class",
			setup:   setup{deciders: []disagg.PrefixBasedPDDeciderConfig{decider(512, "")}},
			raw:     &configapiv1.DecodeOnlyAdmissionConfig{},
			wantErr: "enables no class",
		},
		{
			name:    "negative_short",
			setup:   setup{deciders: []disagg.PrefixBasedPDDeciderConfig{decider(512, "")}},
			raw:     &configapiv1.DecodeOnlyAdmissionConfig{ShortPromptTokens: -1},
			wantErr: "must not be negative",
		},
		{
			name:    "cache_hit_without_cap",
			setup:   setup{deciders: []disagg.PrefixBasedPDDeciderConfig{decider(512, "")}, approx: approximateprefix.ApproxPrefixCachePluginType},
			raw:     &configapiv1.DecodeOnlyAdmissionConfig{CacheHit: &configapiv1.DecodeOnlyCacheHitConfig{}},
			wantErr: "maxPromptTokens must be positive",
		},
		{
			name:    "no_decider",
			raw:     &configapiv1.DecodeOnlyAdmissionConfig{ShortPromptTokens: 256},
			wantErr: "requires a prefix-based-pd-decider",
		},
		{
			name:    "two_deciders",
			setup:   setup{deciders: []disagg.PrefixBasedPDDeciderConfig{decider(512, ""), decider(256, "")}},
			raw:     &configapiv1.DecodeOnlyAdmissionConfig{ShortPromptTokens: 128},
			wantErr: "exactly one prefix-based-pd-decider",
		},
		{
			name:    "decider_disabled",
			setup:   setup{deciders: []disagg.PrefixBasedPDDeciderConfig{decider(0, "")}},
			raw:     &configapiv1.DecodeOnlyAdmissionConfig{ShortPromptTokens: 128},
			wantErr: "positive nonCachedTokens",
		},
		{
			name:    "short_equal_to_threshold",
			setup:   setup{deciders: []disagg.PrefixBasedPDDeciderConfig{decider(512, "")}},
			raw:     &configapiv1.DecodeOnlyAdmissionConfig{ShortPromptTokens: 512},
			wantErr: "must be below 512, the larger of nonCachedTokens (512) and promptTokens (0)",
		},
		{
			name: "short_below_prompt_tokens",
			setup: setup{deciders: []disagg.PrefixBasedPDDeciderConfig{
				{NonCachedTokens: 256, PromptTokens: 1024},
			}},
			raw:           &configapiv1.DecodeOnlyAdmissionConfig{ShortPromptTokens: 768},
			wantShort:     768,
			wantNonCached: 256,
		},
		{
			name: "short_equal_to_prompt_tokens",
			setup: setup{deciders: []disagg.PrefixBasedPDDeciderConfig{
				{NonCachedTokens: 256, PromptTokens: 1024},
			}},
			raw:     &configapiv1.DecodeOnlyAdmissionConfig{ShortPromptTokens: 1024},
			wantErr: "must be below 1024",
		},
		{
			name:    "cache_hit_producer_missing",
			setup:   setup{deciders: []disagg.PrefixBasedPDDeciderConfig{decider(512, "")}},
			raw:     &configapiv1.DecodeOnlyAdmissionConfig{CacheHit: &configapiv1.DecodeOnlyCacheHitConfig{MaxPromptTokens: 4096}},
			wantErr: "is not configured",
		},
		{
			name:    "cache_hit_producer_cannot_estimate",
			setup:   setup{deciders: []disagg.PrefixBasedPDDeciderConfig{decider(512, "precise")}, notApprox: "precise"},
			raw:     &configapiv1.DecodeOnlyAdmissionConfig{CacheHit: &configapiv1.DecodeOnlyCacheHitConfig{MaxPromptTokens: 4096}},
			wantErr: "to estimate cached tokens before admission",
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			handle := newFlowControlTestHandle(t)
			for i, cfg := range tc.setup.deciders {
				d, err := disagg.NewPrefixBasedPDDecider(cfg)
				require.NoError(t, err)
				name := disagg.PrefixBasedPDDeciderPluginType
				if i > 0 {
					name += "-2"
				}
				handle.AddPlugin(name, d.WithName(name))
			}
			if tc.setup.approx != "" {
				p, err := approximateprefix.ApproxPrefixCacheFactory(tc.setup.approx, nil, handle)
				require.NoError(t, err)
				handle.AddPlugin(tc.setup.approx, p)
			}
			if tc.setup.notApprox != "" {
				handle.AddPlugin(tc.setup.notApprox, &fwkfcmocks.MockFairnessPolicy{
					TypedNameV: fwkplugin.TypedName{Type: "not-a-prefix-producer", Name: tc.setup.notApprox},
				})
			}

			detector := fwkfc.SaturationDetector(&coverageDetector{decode: true})
			if tc.setup.prefillOnlyDetector {
				detector = &coverageDetector{decode: false}
			}
			usageLimit := usagelimits.DefaultPolicy()
			if tc.setup.usageLimit == softreflectiveceiling.PolicyType {
				p, err := softreflectiveceiling.Factory("soft", nil, handle)
				require.NoError(t, err)
				usageLimit = p.(fwkfc.UsageLimitPolicy)
			}

			got, err := buildDecodeOnlyAdmission(tc.raw, handle, detector, usageLimit)
			if tc.wantErr != "" {
				require.ErrorContains(t, err, tc.wantErr)
				return
			}
			require.NoError(t, err)
			require.NotNil(t, got)
			assert.Equal(t, tc.wantShort, got.ShortPromptTokens)
			assert.Equal(t, tc.wantNonCached, got.NonCachedTokens)
			assert.Equal(t, tc.wantCacheHit, got.CacheHitMaxPromptTokens)
			assert.Equal(t, tc.wantCacheHit > 0, got.PrefixCache != nil)
		})
	}
}

// coverageDetector is a saturation detector that does or does not evaluate the decode stage.
type coverageDetector struct {
	fwkfcmocks.MockSaturationDetector
	decode bool
}

func (d *coverageDetector) CoversStage(stage string) bool {
	return stage != fwkfc.SaturationStageDecode || d.decode
}

// noEstimate is a prefix cache estimator that finds nothing cached.
type noEstimate struct{}

func (noEstimate) EstimateCachedTokens(context.Context, *fwksched.InferenceRequest, *reqcommon.PromptTokens, []fwksched.Endpoint) int {
	return 0
}

func TestDecodeOnlyAdmissionValidate(t *testing.T) {
	t.Parallel()
	var estimator flowcontrol.PrefixCacheEstimator = noEstimate{}
	for _, tc := range []struct {
		name    string
		cfg     flowcontrol.DecodeOnlyAdmission
		wantErr string
	}{
		{name: "short", cfg: flowcontrol.DecodeOnlyAdmission{ShortPromptTokens: 255, NonCachedTokens: 256}},
		{name: "short_below_prompt_tokens", cfg: flowcontrol.DecodeOnlyAdmission{ShortPromptTokens: 511, NonCachedTokens: 256, PromptTokens: 512}},
		{name: "cache_hit", cfg: flowcontrol.DecodeOnlyAdmission{NonCachedTokens: 256, CacheHitMaxPromptTokens: 4096, PrefixCache: estimator}},
		{name: "negative", cfg: flowcontrol.DecodeOnlyAdmission{ShortPromptTokens: -1, NonCachedTokens: 256}, wantErr: "negative"},
		{name: "no_class", cfg: flowcontrol.DecodeOnlyAdmission{NonCachedTokens: 256}, wantErr: "no class"},
		{name: "no_threshold", cfg: flowcontrol.DecodeOnlyAdmission{ShortPromptTokens: 1}, wantErr: "nonCachedTokens must be positive"},
		{name: "short_not_forwarded", cfg: flowcontrol.DecodeOnlyAdmission{ShortPromptTokens: 256, NonCachedTokens: 256}, wantErr: "must be below"},
		{name: "cache_hit_without_estimator", cfg: flowcontrol.DecodeOnlyAdmission{NonCachedTokens: 256, CacheHitMaxPromptTokens: 4096}, wantErr: "estimator"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			err := tc.cfg.Validate()
			if tc.wantErr == "" {
				assert.NoError(t, err)
				return
			}
			assert.ErrorContains(t, err, tc.wantErr)
		})
	}
}

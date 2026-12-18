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

package disagg

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

func TestHandlerFactory_FallbackProfile(t *testing.T) {
	const config = `{"profiles":{"fallback":"backup"},"deciders":{"prefill":"always-disagg-pd-decider"}}`
	p, err := HandlerFactory("custom", plugin.StrictDecoder([]byte(config)), handleWithDeciders(t.Context()))
	require.NoError(t, err)
	assert.Equal(t, "custom", p.TypedName().Name)
	validator := p.(scheduling.SchedulingProfileValidator)
	require.ErrorContains(t, validator.ValidateSchedulingProfiles(nil), "backup")
	require.NoError(t, validator.ValidateSchedulingProfiles(map[string]scheduling.SchedulerProfile{"backup": nil}))
}

func TestPreRequest_ReevaluatesPrefillForNewEndpoint(t *testing.T) {
	decider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{NonCachedTokens: 5})
	require.NoError(t, err)
	preRequest := func(t *testing.T, cachedTokens int) error {
		t.Helper()
		req := withHeaders(makeRequestWithTokens(10), map[string]string{"prefer": "if-available"})
		require.True(t, decider.disaggregate(t.Context(), req, makeTestEndpoint(0)))
		fallback := makeTestEndpoint(cachedTokens)
		fallback.GetMetadata().ID.Name = "fallback-pod"
		return decider.PreRequest(t.Context(), req, resultWithEndpoint(fallback))
	}
	t.Run("cache_hit", func(t *testing.T) {
		require.NoError(t, preRequest(t, 8))
	})
	t.Run("cache_miss", func(t *testing.T) {
		var rejection errcommon.Error
		require.ErrorAs(t, preRequest(t, 0), &rejection)
		assert.Equal(t, errcommon.PreconditionFailed, rejection.Code)
	})
}

func TestRequiredPrefillWithoutTargetPicksFallback(t *testing.T) {
	handler := NewDisaggProfileHandler("decode", "prefill", "", &AlwaysDisaggPDDecider{}, nil).WithFallbackProfile("backup")
	req := chatRequest(false, false, false)
	profiles := map[string]scheduling.SchedulerProfile{"prefill": &mockProfile{}, "backup": &mockProfile{}}
	results := map[string]*scheduling.ProfileRunResult{"decode": {TargetEndpoints: []scheduling.Endpoint{makeTestEndpoint(0)}}}
	require.Contains(t, handler.Pick(t.Context(), req, profiles, results), "prefill")
	results["prefill"] = &scheduling.ProfileRunResult{}
	require.Contains(t, handler.Pick(t.Context(), req, profiles, results), "backup")
	results["backup"] = &scheduling.ProfileRunResult{TargetEndpoints: []scheduling.Endpoint{makeTestEndpoint(0)}}
	got, err := handler.ProcessResults(t.Context(), req, results)
	require.NoError(t, err)
	assert.Equal(t, "backup", got.PrimaryProfileName)
}

func TestValidateSchedulingProfiles_RejectsInvalidFallback(t *testing.T) {
	for _, tc := range []struct {
		name     string
		fallback string
		order    StageOrder
	}{
		{"decode_name", "decode", StageOrderDecodeFirst},
		{"prefill_name", "remote-prefill", StageOrderDecodeFirst},
		{"reserved_prefill_name", "prefill", StageOrderDecodeFirst},
		{"encode_name", "encode", StageOrderDecodeFirst},
		{"blank_name", " ", StageOrderDecodeFirst},
		{"prefill_first", "backup", StageOrderPrefillFirst},
	} {
		t.Run(tc.name, func(t *testing.T) {
			handler := NewDisaggProfileHandler("decode", "remote-prefill", "encode", nil, nil).
				WithFallbackProfile(tc.fallback).WithStageOrder(tc.order)
			require.Error(t, handler.ValidateSchedulingProfiles(map[string]scheduling.SchedulerProfile{tc.fallback: &mockProfile{}}))
		})
	}
}

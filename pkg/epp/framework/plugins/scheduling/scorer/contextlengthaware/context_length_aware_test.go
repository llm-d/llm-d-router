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

package contextlengthaware

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/go-logr/logr"
	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/test/utils"
)

const (
	testReusableTokensProducerName = "p2p-source"
	testPrefillWorkRangeLabel      = "llm-d.ai/prefill-work-range"
)

// Helper functions

func createEndpoint(nsn k8stypes.NamespacedName, ipaddr string, labels map[string]string) scheduling.Endpoint {
	return scheduling.NewEndpoint(
		&fwkdl.EndpointMetadata{
			ID:      nsn,
			Address: ipaddr,
			Labels:  labels,
		},
		nil,
		nil,
	)
}

func createRequest() *scheduling.InferenceRequest {
	return &scheduling.InferenceRequest{
		RequestID: "test-request",
	}
}

func createHundredTokenRequest() *scheduling.InferenceRequest {
	return &scheduling.InferenceRequest{
		RequestID: "test-request",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, 100)}},
			},
		},
	}
}

func createPromptsRequest(promptLengths ...int) *scheduling.InferenceRequest {
	arrays := make([][]uint32, len(promptLengths))
	for i, n := range promptLengths {
		arrays[i] = make([]uint32, n)
	}
	return &scheduling.InferenceRequest{
		RequestID: "test-request",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: fwkrequest.NewTokenizedRequest(arrays),
		},
	}
}

func TestFactory(t *testing.T) {
	tests := []struct {
		name       string
		pluginName string
		jsonParams string
		expectErr  bool
	}{
		{
			name:       "valid configuration with defaults",
			pluginName: "ctx-aware",
			jsonParams: `{}`,
			expectErr:  false,
		},
		{
			name:       "empty label should error",
			pluginName: "empty-label",
			jsonParams: `{"label": ""}`,
			expectErr:  true,
		},
		{
			name:       "reusable tokens producer with default label should error",
			pluginName: "ctx-aware",
			jsonParams: `{"reusableTokensProducerName": "p2p-source"}`,
			expectErr:  true,
		},
		{
			name:       "reusable tokens producer with explicit default label should error",
			pluginName: "ctx-aware",
			jsonParams: `{"label": "llm-d.ai/context-length-range", "reusableTokensProducerName": "p2p-source"}`,
			expectErr:  true,
		},
		{
			name:       "reusable tokens producer with work label",
			pluginName: "ctx-aware",
			jsonParams: `{"label": "llm-d.ai/prefill-work-range", "reusableTokensProducerName": "p2p-source"}`,
			expectErr:  false,
		},
		{
			name:       "include max output tokens",
			pluginName: "ctx-aware",
			jsonParams: `{"enableFiltering": true, "includeMaxOutputTokens": true}`,
			expectErr:  false,
		},
		{
			name:       "include max output tokens with reusable tokens producer should error",
			pluginName: "ctx-aware",
			jsonParams: `{"label": "llm-d.ai/prefill-work-range", "reusableTokensProducerName": "p2p-source", "includeMaxOutputTokens": true}`,
			expectErr:  true,
		},
		{
			name:       "malformed JSON should error",
			pluginName: "malformed",
			jsonParams: `{"label": "test"`,
			expectErr:  true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var rawParams json.RawMessage
			if tt.jsonParams != "" {
				rawParams = json.RawMessage(tt.jsonParams)
			}
			plugin, err := Factory(tt.pluginName, fwkplugin.StrictDecoder(rawParams), nil)

			if tt.expectErr {
				assert.Error(t, err)
				assert.Nil(t, plugin)
			} else {
				assert.NoError(t, err)
				assert.NotNil(t, plugin)
			}
		})
	}
}

func TestConsumesReusableTokensOnlyWhenConfigured(t *testing.T) {
	defaultPlugin := NewContextLengthAware("default", &contextLengthAwareParameters{
		Label: DefaultContextLengthLabel,
	})
	defaultDependencies := defaultPlugin.Consumes()
	require.Len(t, defaultDependencies.Required, 1)
	assert.Contains(t, defaultDependencies.Required, tokenproducer.TokenizedPromptDataKey)

	producerName := "session-p2p-source"
	configuredPlugin := NewContextLengthAware("configured", &contextLengthAwareParameters{
		Label:                      testPrefillWorkRangeLabel,
		ReusableTokensProducerName: producerName,
	})
	configuredDependencies := configuredPlugin.Consumes()
	require.Len(t, configuredDependencies.Required, 2)
	expectedKey := attrprefix.ReusablePrefixTokensDataKey.WithNonEmptyProducerName(producerName)
	assert.Equal(t, attrprefix.ReusablePrefixTokens(0), configuredDependencies.Required[expectedKey])
}

func TestFactoryConfiguresReusableTokensProducer(t *testing.T) {
	producerName := "session-p2p-source"
	created, err := Factory("cache-aware", fwkplugin.StrictDecoder([]byte(
		`{"label": "llm-d.ai/prefill-work-range", "reusableTokensProducerName": "session-p2p-source"}`)), nil)
	require.NoError(t, err)
	configured := created.(*ContextLengthAware)

	assert.Equal(t, producerName, configured.reusableTokensProducerName)
	expectedKey := attrprefix.ReusablePrefixTokensDataKey.WithNonEmptyProducerName(producerName)
	assert.Equal(t, expectedKey, configured.reusableTokensDataKey)
	assert.Contains(t, configured.Consumes().Required, expectedKey)
}

func TestRoutingLengthSnapshotIgnoresLateReusableTokens(t *testing.T) {
	producerName := testReusableTokensProducerName
	plugin := NewContextLengthAware("cache-aware", &contextLengthAwareParameters{
		Label:                      testPrefillWorkRangeLabel,
		ReusableTokensProducerName: producerName,
	})
	request := createHundredTokenRequest()

	assert.Equal(t, 100, plugin.getContextLength(request))
	request.PutAttribute(
		attrprefix.ReusablePrefixTokensDataKey.WithNonEmptyProducerName(producerName),
		attrprefix.ReusablePrefixTokens(60),
	)
	assert.Equal(t, 100, plugin.getContextLength(request))

	otherPlugin := NewContextLengthAware("other-cache-aware", &contextLengthAwareParameters{
		Label:                      testPrefillWorkRangeLabel,
		ReusableTokensProducerName: producerName,
	})
	assert.Equal(t, 40, otherPlugin.getContextLength(request))
}

// Filter and Score each receive a request confined to the plugin's
// declarations, so the snapshot must survive that scope for both to agree.
func TestRoutingLengthSnapshotSurvivesRequestScope(t *testing.T) {
	producerName := testReusableTokensProducerName
	plugin := NewContextLengthAware("scoped-cache-aware", &contextLengthAwareParameters{
		Label:                      testPrefillWorkRangeLabel,
		ReusableTokensProducerName: producerName,
	})
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{plugin})
	request := createHundredTokenRequest()

	filterRequest, filterViolations := datalayer.ScopeRequest(logr.Discard(), "Filter", plugin, request)
	assert.Equal(t, 100, plugin.getContextLength(filterRequest))
	require.NoError(t, filterViolations.Write())

	request.PutAttribute(
		attrprefix.ReusablePrefixTokensDataKey.WithNonEmptyProducerName(producerName),
		attrprefix.ReusablePrefixTokens(60),
	)
	scoreRequest, scoreViolations := datalayer.ScopeRequest(logr.Discard(), "Score", plugin, request)
	assert.Equal(t, 100, plugin.getContextLength(scoreRequest))
	require.NoError(t, scoreViolations.Write())
}

func TestReusableTokensFilter(t *testing.T) {
	ctx := utils.NewTestContext(t)
	endpoints := []scheduling.Endpoint{
		createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "short"},
			"10.0.0.1", map[string]string{testPrefillWorkRangeLabel: "1-50"}),
		createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "long"},
			"10.0.0.2", map[string]string{testPrefillWorkRangeLabel: "51-100"}),
	}

	t.Run("disabled configuration ignores reusable tokens", func(t *testing.T) {
		plugin := NewContextLengthAware("default", &contextLengthAwareParameters{
			Label:           testPrefillWorkRangeLabel,
			EnableFiltering: true,
		})
		request := createHundredTokenRequest()
		request.PutAttribute(
			attrprefix.ReusablePrefixTokensDataKey.WithNonEmptyProducerName(testReusableTokensProducerName),
			attrprefix.ReusablePrefixTokens(60),
		)

		filtered := plugin.Filter(ctx, request, endpoints)
		require.Len(t, filtered, 1)
		assert.Equal(t, "long", filtered[0].GetMetadata().ID.Name)
	})

	t.Run("configured producer subtracts reusable tokens", func(t *testing.T) {
		producerName := testReusableTokensProducerName
		plugin := NewContextLengthAware("cache-aware", &contextLengthAwareParameters{
			Label:                      testPrefillWorkRangeLabel,
			EnableFiltering:            true,
			ReusableTokensProducerName: producerName,
		})
		request := createHundredTokenRequest()
		request.PutAttribute(
			attrprefix.ReusablePrefixTokensDataKey.WithNonEmptyProducerName(producerName),
			attrprefix.ReusablePrefixTokens(60),
		)

		filtered := plugin.Filter(ctx, request, endpoints)
		require.Len(t, filtered, 1)
		assert.Equal(t, "short", filtered[0].GetMetadata().ID.Name)
	})

	t.Run("missing runtime attribute keeps total length", func(t *testing.T) {
		plugin := NewContextLengthAware("cache-aware", &contextLengthAwareParameters{
			Label:                      testPrefillWorkRangeLabel,
			EnableFiltering:            true,
			ReusableTokensProducerName: testReusableTokensProducerName,
		})

		filtered := plugin.Filter(ctx, createHundredTokenRequest(), endpoints)
		require.Len(t, filtered, 1)
		assert.Equal(t, "long", filtered[0].GetMetadata().ID.Name)
	})

	t.Run("wrong runtime attribute type keeps total length", func(t *testing.T) {
		producerName := testReusableTokensProducerName
		plugin := NewContextLengthAware("cache-aware", &contextLengthAwareParameters{
			Label:                      testPrefillWorkRangeLabel,
			EnableFiltering:            true,
			ReusableTokensProducerName: producerName,
		})
		request := createHundredTokenRequest()
		request.PutAttribute(
			attrprefix.ReusablePrefixTokensDataKey.WithNonEmptyProducerName(producerName),
			"invalid",
		)

		filtered := plugin.Filter(ctx, request, endpoints)
		require.Len(t, filtered, 1)
		assert.Equal(t, "long", filtered[0].GetMetadata().ID.Name)
	})

	t.Run("positive total with a fully reusable prefix routes on one token", func(t *testing.T) {
		producerName := testReusableTokensProducerName
		plugin := NewContextLengthAware("cache-aware", &contextLengthAwareParameters{
			Label:                      testPrefillWorkRangeLabel,
			EnableFiltering:            true,
			ReusableTokensProducerName: producerName,
		})
		request := createHundredTokenRequest()
		request.PutAttribute(
			attrprefix.ReusablePrefixTokensDataKey.WithNonEmptyProducerName(producerName),
			attrprefix.ReusablePrefixTokens(120),
		)

		filtered := plugin.Filter(ctx, request, endpoints)
		require.Len(t, filtered, 1)
		assert.Equal(t, "short", filtered[0].GetMetadata().ID.Name)
	})

	t.Run("multi-prompt subtracts reusable tokens from the total", func(t *testing.T) {
		producerName := testReusableTokensProducerName
		plugin := NewContextLengthAware("cache-aware", &contextLengthAwareParameters{
			Label:                      testPrefillWorkRangeLabel,
			ReusableTokensProducerName: producerName,
		})
		request := createPromptsRequest(50, 50)
		request.PutAttribute(
			attrprefix.ReusablePrefixTokensDataKey.WithNonEmptyProducerName(producerName),
			attrprefix.ReusablePrefixTokens(10),
		)

		assert.Equal(t, 90, plugin.getContextLength(request))
	})

	t.Run("unknown token count remains zero", func(t *testing.T) {
		producerName := testReusableTokensProducerName
		plugin := NewContextLengthAware("cache-aware", &contextLengthAwareParameters{
			Label:                      testPrefillWorkRangeLabel,
			EnableFiltering:            true,
			ReusableTokensProducerName: producerName,
		})
		request := &scheduling.InferenceRequest{
			RequestID: "unknown-token-count",
			Body: &fwkrequest.InferenceRequestBody{
				TokenizedRequest: &fwkrequest.TokenizedRequest{},
			},
		}
		request.PutAttribute(
			attrprefix.ReusablePrefixTokensDataKey.WithNonEmptyProducerName(producerName),
			attrprefix.ReusablePrefixTokens(120),
		)
		unknownEndpoints := []scheduling.Endpoint{
			createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "unknown"},
				"10.0.0.3", map[string]string{testPrefillWorkRangeLabel: "0-0"}),
			createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "positive"},
				"10.0.0.4", map[string]string{testPrefillWorkRangeLabel: "1-50"}),
		}

		filtered := plugin.Filter(ctx, request, unknownEndpoints)
		require.Len(t, filtered, 1)
		assert.Equal(t, "unknown", filtered[0].GetMetadata().ID.Name)
	})
}

func TestReusableTokensScore(t *testing.T) {
	ctx := utils.NewTestContext(t)
	endpoints := []scheduling.Endpoint{
		createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "short"},
			"10.0.0.1", map[string]string{testPrefillWorkRangeLabel: "1-50"}),
		createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "long"},
			"10.0.0.2", map[string]string{testPrefillWorkRangeLabel: "51-100"}),
	}
	producerName := testReusableTokensProducerName
	plugin := NewContextLengthAware("cache-aware", &contextLengthAwareParameters{
		Label:                      testPrefillWorkRangeLabel,
		ReusableTokensProducerName: producerName,
	})
	request := createHundredTokenRequest()
	request.PutAttribute(
		attrprefix.ReusablePrefixTokensDataKey.WithNonEmptyProducerName(producerName),
		attrprefix.ReusablePrefixTokens(60),
	)

	scores := plugin.Score(ctx, request, endpoints)
	assert.Greater(t, scores[endpoints[0]], scores[endpoints[1]])
}

func withMaxOutputTokens(request *scheduling.InferenceRequest, n int64) *scheduling.InferenceRequest {
	request.Body.MaxOutputTokens = &n
	return request
}

func TestIncludeMaxOutputTokensFilter(t *testing.T) {
	ctx := utils.NewTestContext(t)
	endpoints := []scheduling.Endpoint{
		createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "short"},
			"10.0.0.1", map[string]string{DefaultContextLengthLabel: "0-150"}),
		createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "long"},
			"10.0.0.2", map[string]string{DefaultContextLengthLabel: "151-1000"}),
	}
	newPlugin := func(include bool) *ContextLengthAware {
		return NewContextLengthAware("ctx-aware", &contextLengthAwareParameters{
			Label:                  DefaultContextLengthLabel,
			EnableFiltering:        true,
			IncludeMaxOutputTokens: include,
		})
	}
	filteredNames := func(filtered []scheduling.Endpoint) []string {
		names := make([]string, len(filtered))
		for i, endpoint := range filtered {
			names[i] = endpoint.GetMetadata().ID.Name
		}
		return names
	}

	tests := []struct {
		name     string
		include  bool
		request  *scheduling.InferenceRequest
		expected []string
	}{
		{
			name:     "disabled configuration ignores the output cap",
			request:  withMaxOutputTokens(createHundredTokenRequest(), 100),
			expected: []string{"short"},
		},
		{
			name:     "output cap is added to the prompt length",
			include:  true,
			request:  withMaxOutputTokens(createHundredTokenRequest(), 100),
			expected: []string{"long"},
		},
		{
			name:     "prompt plus output cap equal to the range max fits",
			include:  true,
			request:  withMaxOutputTokens(createHundredTokenRequest(), 50),
			expected: []string{"short"},
		},
		{
			name:     "multi-prompt request reserves the cap on the longest prompt",
			include:  true,
			request:  withMaxOutputTokens(createPromptsRequest(100, 40), 20),
			expected: []string{"short"},
		},
		{
			name:     "explicit zero output cap reserves nothing",
			include:  true,
			request:  withMaxOutputTokens(createHundredTokenRequest(), 0),
			expected: []string{"short"},
		},
		{
			name:     "missing output cap reserves nothing",
			include:  true,
			request:  createHundredTokenRequest(),
			expected: []string{"short"},
		},
		{
			name:     "request no range can hold is filtered from every endpoint",
			include:  true,
			request:  withMaxOutputTokens(createHundredTokenRequest(), 901),
			expected: []string{},
		},
		{
			name:    "unknown prompt length counts the output cap alone",
			include: true,
			request: withMaxOutputTokens(&scheduling.InferenceRequest{
				RequestID: "unknown-token-count",
				Body:      &fwkrequest.InferenceRequestBody{},
			}, 200),
			expected: []string{"long"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			filtered := newPlugin(tt.include).Filter(ctx, tt.request, endpoints)
			assert.ElementsMatch(t, tt.expected, filteredNames(filtered))
		})
	}
}

func TestIncludeMaxOutputTokensScore(t *testing.T) {
	ctx := utils.NewTestContext(t)
	endpoints := []scheduling.Endpoint{
		createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "short"},
			"10.0.0.1", map[string]string{DefaultContextLengthLabel: "0-150"}),
		createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "long"},
			"10.0.0.2", map[string]string{DefaultContextLengthLabel: "151-1000"}),
	}
	plugin := NewContextLengthAware("ctx-aware", &contextLengthAwareParameters{
		Label:                  DefaultContextLengthLabel,
		IncludeMaxOutputTokens: true,
	})

	scores := plugin.Score(ctx, withMaxOutputTokens(createHundredTokenRequest(), 100), endpoints)
	assert.Greater(t, scores[endpoints[1]], scores[endpoints[0]])
}

func TestContextLengthAwareFilter(t *testing.T) {
	ctx := utils.NewTestContext(t)

	endpoints := []scheduling.Endpoint{
		createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "short-range"},
			"10.0.0.1",
			map[string]string{DefaultContextLengthLabel: "0-100"}),
		createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "medium-range"},
			"10.0.0.2",
			map[string]string{DefaultContextLengthLabel: "100-500"}),
		createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "wide-range"},
			"10.0.0.3",
			map[string]string{DefaultContextLengthLabel: "0-2000"}),
		createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "no-label"},
			"10.0.0.4",
			map[string]string{}),
	}

	params := &contextLengthAwareParameters{
		Label:           DefaultContextLengthLabel,
		EnableFiltering: true,
	}
	plugin := NewContextLengthAware("test-filter", params)
	request := createRequest()

	// With empty request body, context length is 0, matches 0-100 and 0-2000 ranges
	filteredEndpoints := plugin.Filter(ctx, request, endpoints)

	gotNames := make([]string, len(filteredEndpoints))
	for i, endpoint := range filteredEndpoints {
		gotNames[i] = endpoint.GetMetadata().ID.Name
	}

	expectedEndpoints := []string{"short-range", "wide-range", "no-label"}
	assert.ElementsMatch(t, expectedEndpoints, gotNames)
}

func TestContextLengthAwareScore(t *testing.T) {
	ctx := utils.NewTestContext(t)

	endpoints := []scheduling.Endpoint{
		createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "tight-range"},
			"10.0.0.1",
			map[string]string{DefaultContextLengthLabel: "0-20"}),
		createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "wide-range"},
			"10.0.0.2",
			map[string]string{DefaultContextLengthLabel: "0-10000"}),
		createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "no-match"},
			"10.0.0.3",
			map[string]string{DefaultContextLengthLabel: "500-1000"}),
		createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "no-label"},
			"10.0.0.4",
			map[string]string{}),
	}

	params := &contextLengthAwareParameters{
		Label:           DefaultContextLengthLabel,
		EnableFiltering: false,
	}
	plugin := NewContextLengthAware("test-scorer", params)
	request := createRequest()

	scores := plugin.Score(ctx, request, endpoints)

	// With context length 0:
	// - tight-range (0-20): in-range, should score high (> 0.3)
	// - wide-range (0-10000): in-range but wide, should score lower than tight but still > 0.3
	// - no-match (500-1000): out-of-range fallback (0 < score < 0.3)
	// - no-label: neutral (0.5)
	assert.Greater(t, scores[endpoints[0]], scores[endpoints[1]], "tight range should score higher than wide range")
	assert.Greater(t, scores[endpoints[0]], 0.3, "in-range score must be strictly above 0.3")
	assert.Greater(t, scores[endpoints[1]], 0.3, "in-range score must be strictly above 0.3")
	assert.Greater(t, scores[endpoints[2]], 0.0, "out-of-range should get a fallback score > 0")
	assert.Less(t, scores[endpoints[2]], 0.3, "out-of-range fallback must be strictly below 0.3")
	assert.Greater(t, scores[endpoints[1]], scores[endpoints[2]], "in-range match should outscore out-of-range fallback")
	assert.Equal(t, 0.5, scores[endpoints[3]], "no label should score 0.5")
}

func TestContextLengthAwareTraceLogsAtTraceVerbosity(t *testing.T) {
	var logged []string
	logger := funcr.New(func(_, args string) {
		logged = append(logged, args)
	}, funcr.Options{Verbosity: logging.TRACE})
	ctx := log.IntoContext(context.Background(), logger)

	endpoints := []scheduling.Endpoint{
		createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "in-range"},
			"10.0.0.1",
			map[string]string{DefaultContextLengthLabel: "0-1000"}),
	}
	plugin := NewContextLengthAware("trace-logs", &contextLengthAwareParameters{
		Label:           DefaultContextLengthLabel,
		EnableFiltering: true,
	})

	plugin.Filter(ctx, createHundredTokenRequest(), endpoints)
	plugin.Score(ctx, createHundredTokenRequest(), endpoints)

	output := strings.Join(logged, "\n")
	for _, msg := range []string{
		"Filtering endpoints by context length",
		"Filtered endpoints",
		"Scoring endpoints by context length",
		"Scored endpoints",
	} {
		assert.Contains(t, output, msg)
	}
}

func TestParseContextRange(t *testing.T) {
	tests := []struct {
		name      string
		rangeStr  string
		expected  contextRange
		expectErr bool
	}{
		{
			name:     "valid range",
			rangeStr: "0-100",
			expected: contextRange{min: 0, max: 100},
		},
		{
			name:      "empty string",
			rangeStr:  "",
			expectErr: true,
		},
		{
			name:      "invalid format with three parts",
			rangeStr:  "0-100-200",
			expectErr: true,
		},
		{
			name:      "min greater than max",
			rangeStr:  "100-50",
			expectErr: true,
		},
		{
			name:      "non-numeric value",
			rangeStr:  "abc-100",
			expectErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r, err := parseContextRange(tt.rangeStr)
			if tt.expectErr {
				assert.Error(t, err)
			} else {
				require.NoError(t, err)
				assert.Equal(t, tt.expected, r)
			}
		})
	}
}

func TestCalculateRangeScoreFallback(t *testing.T) {
	t.Run("exceeds range — prefer largest max", func(t *testing.T) {
		smallMax := calculateRangeScore(9000, contextRange{min: 0, max: 2048})
		largeMax := calculateRangeScore(9000, contextRange{min: 0, max: 8192})

		assert.Greater(t, smallMax, 0.0)
		assert.Less(t, smallMax, 0.3)
		assert.Greater(t, largeMax, 0.0)
		assert.Less(t, largeMax, 0.3)
		assert.Greater(t, largeMax, smallMax, "pod with larger max should score higher")
	})

	t.Run("below range — prefer smallest min", func(t *testing.T) {
		farMin := calculateRangeScore(50, contextRange{min: 500, max: 2048})
		closeMin := calculateRangeScore(50, contextRange{min: 100, max: 1024})

		assert.Greater(t, farMin, 0.0)
		assert.Less(t, farMin, 0.3)
		assert.Greater(t, closeMin, 0.0)
		assert.Less(t, closeMin, 0.3)
		assert.Greater(t, closeMin, farMin, "pod with smaller min should score higher")
	})

	t.Run("in-range always beats out-of-range for wide ranges", func(t *testing.T) {
		// Regression: wide ranges (e.g. 0-32000) at the top of the range used to score below 0.3.
		wideInRange := calculateRangeScore(14999, contextRange{min: 0, max: 15000})
		outOfRange := calculateRangeScore(14999, contextRange{min: 15001, max: 20000})

		assert.Greater(t, wideInRange, 0.3, "in-range score must be strictly above 0.3")
		assert.Less(t, outOfRange, 0.3, "out-of-range score must be strictly below 0.3")
		assert.Greater(t, wideInRange, outOfRange, "in-range must beat out-of-range")
	})
}

// TokenizedRequest tests — plugin reads tokens from InferenceRequestBody.TokenizedRequest
// as populated by the tokenizer DataProducer plugin.

func TestContextLengthAwareWithTokenizedRequestOnRequest(t *testing.T) {
	ctx := utils.NewTestContext(t)

	tokenCount := 42

	endpoints := []scheduling.Endpoint{
		createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "tight-match"},
			"10.0.0.1",
			map[string]string{DefaultContextLengthLabel: fmt.Sprintf("0-%d", tokenCount+10)}),
		createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "no-match"},
			"10.0.0.2",
			map[string]string{DefaultContextLengthLabel: fmt.Sprintf("%d-%d", tokenCount+100, tokenCount+200)}),
	}

	params := &contextLengthAwareParameters{
		Label:           DefaultContextLengthLabel,
		EnableFiltering: true,
	}
	plugin := NewContextLengthAware("test-tokenized", params)

	tokenIDs := make([]uint32, tokenCount)
	for i := range tokenIDs {
		tokenIDs[i] = uint32(i + 1)
	}

	request := &scheduling.InferenceRequest{
		RequestID:   "test-request",
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: tokenIDs}}},
		},
	}

	filteredEndpoints := plugin.Filter(ctx, request, endpoints)
	assert.Equal(t, 1, len(filteredEndpoints))
	assert.Equal(t, "tight-match", filteredEndpoints[0].GetMetadata().ID.Name)
}

func TestContextLengthAwareMultiPromptUsesLongestPrompt(t *testing.T) {
	ctx := utils.NewTestContext(t)
	endpoints := []scheduling.Endpoint{
		createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "short"},
			"10.0.0.1", map[string]string{DefaultContextLengthLabel: "0-1024"}),
		createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "long"},
			"10.0.0.2", map[string]string{DefaultContextLengthLabel: "1025-8192"}),
	}
	plugin := NewContextLengthAware("multi-prompt", &contextLengthAwareParameters{
		Label:           DefaultContextLengthLabel,
		EnableFiltering: true,
	})

	tests := []struct {
		name          string
		promptLengths []int
		want          string
	}{
		{name: "prompts that each fit the short range", promptLengths: []int{300, 300, 300, 300}, want: "short"},
		{name: "one prompt beyond the short range", promptLengths: []int{10, 1100, 10}, want: "long"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			request := createPromptsRequest(tt.promptLengths...)

			filtered := plugin.Filter(ctx, request, endpoints)
			require.Len(t, filtered, 1)
			assert.Equal(t, tt.want, filtered[0].GetMetadata().ID.Name)

			scores := plugin.Score(ctx, request, endpoints)
			assert.Equal(t, tt.want, highestScored(scores).GetMetadata().ID.Name)
		})
	}
}

func highestScored(scores map[scheduling.Endpoint]float64) scheduling.Endpoint {
	var best scheduling.Endpoint
	for endpoint, score := range scores {
		if best == nil || score > scores[best] {
			best = endpoint
		}
	}
	return best
}

func TestCustomLabelMultiPromptUsesTotal(t *testing.T) {
	ctx := utils.NewTestContext(t)
	endpoints := []scheduling.Endpoint{
		createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "small"},
			"10.0.0.1", map[string]string{testPrefillWorkRangeLabel: "0-2048"}),
		createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "large"},
			"10.0.0.2", map[string]string{testPrefillWorkRangeLabel: "2049-8192"}),
	}
	plugin := NewContextLengthAware("custom-label", &contextLengthAwareParameters{
		Label:           testPrefillWorkRangeLabel,
		EnableFiltering: true,
	})
	request := createPromptsRequest(1500, 1500, 1500, 1500)

	filtered := plugin.Filter(ctx, request, endpoints)
	require.Len(t, filtered, 1)
	assert.Equal(t, "large", filtered[0].GetMetadata().ID.Name)

	scores := plugin.Score(ctx, request, endpoints)
	assert.Greater(t, scores[endpoints[1]], scores[endpoints[0]])
}

func TestContextLengthAwareNilTokenizedRequestIsZero(t *testing.T) {
	ctx := utils.NewTestContext(t)

	// Without TokenizedRequest the context length is 0 (unknown); no protocol structs are read.
	endpoints := []scheduling.Endpoint{
		createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "matching-range"},
			"10.0.0.1",
			map[string]string{DefaultContextLengthLabel: "0-50"}),
		createEndpoint(k8stypes.NamespacedName{Namespace: "default", Name: "non-matching-range"},
			"10.0.0.2",
			map[string]string{DefaultContextLengthLabel: "100-200"}),
	}

	params := &contextLengthAwareParameters{
		Label:           DefaultContextLengthLabel,
		EnableFiltering: true,
	}
	plugin := NewContextLengthAware("test-no-tokens", params)

	request := &scheduling.InferenceRequest{
		RequestID:   "test-request",
		TargetModel: "test-model",
		Body:        &fwkrequest.InferenceRequestBody{},
	}

	filteredEndpoints := plugin.Filter(ctx, request, endpoints)
	assert.Equal(t, 1, len(filteredEndpoints))
	assert.Equal(t, "matching-range", filteredEndpoints[0].GetMetadata().ID.Name)
}

func TestContextLengthAwareMissingPromptPolicy(t *testing.T) {
	const neutralFiltering = `{"enableFiltering":true,"neutralOnMissingPrompt":true}`
	const noTokens, nilBody, nilRequest, mediaOnly = -1, -2, -3, -4
	short := createEndpoint(k8stypes.NamespacedName{Name: "short"}, "10.0.0.1",
		map[string]string{DefaultContextLengthLabel: "0-134"})
	long := createEndpoint(k8stypes.NamespacedName{Name: "long"}, "10.0.0.2",
		map[string]string{DefaultContextLengthLabel: "135-158"})
	unlabelled := createEndpoint(k8stypes.NamespacedName{Name: "unlabelled"}, "10.0.0.3", nil)
	malformed := createEndpoint(k8stypes.NamespacedName{Name: "malformed"}, "10.0.0.4",
		map[string]string{DefaultContextLengthLabel: "158-135"})

	for _, tt := range []struct {
		name        string
		params      string
		promptCount int // noTokens, nilBody, nilRequest, mediaOnly or a known count
		extra       scheduling.Endpoint
		wantKept    []string
		wantScores  []float64 // short, long, then extra (if present)
	}{
		{"default_missing", `{"enableFiltering":true}`, noTokens, nil,
			[]string{"short"}, []float64{0.993521, 0.264317}},
		{"neutral_missing", neutralFiltering, noTokens, nil,
			[]string{"short", "long"}, []float64{0.5, 0.5}},
		{"neutral_missing_scoring_only", `{"neutralOnMissingPrompt":true}`, noTokens, nil,
			[]string{"short", "long"}, []float64{0.5, 0.5}},
		{"neutral_nil_body", neutralFiltering, nilBody, nil,
			[]string{"short", "long"}, []float64{0.5, 0.5}},
		{"neutral_nil_request", neutralFiltering, nilRequest, nil,
			[]string{"short", "long"}, []float64{0.5, 0.5}},
		{"default_media_only", `{"enableFiltering":true}`, mediaOnly, nil,
			[]string{"short"}, []float64{0.993521, 0.264317}},
		{"neutral_media_only", neutralFiltering, mediaOnly, nil,
			[]string{"short", "long"}, []float64{0.5, 0.5}},
		{"present_zero", neutralFiltering, 0, nil,
			[]string{"short"}, []float64{0.993521, 0.264317}},
		{"present_lower_bound", neutralFiltering, 135, nil,
			[]string{"long"}, []float64{0.299700, 0.998876}},
		{"present_upper_bound", neutralFiltering, 158, nil,
			[]string{"long"}, []float64{0.292969, 0.788876}},
		{"unlabelled", neutralFiltering, noTokens, unlabelled,
			[]string{"short", "long", "unlabelled"}, []float64{0.5, 0.5, 0.5}},
		{"malformed", neutralFiltering, noTokens, malformed,
			[]string{"short", "long"}, []float64{0.5, 0.5, 0}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			created, err := Factory("missing-prompt", fwkplugin.StrictDecoder([]byte(tt.params)), nil)
			require.NoError(t, err)
			router := created.(*ContextLengthAware)
			ctx := logr.NewContext(t.Context(), logr.Discard())
			request := &scheduling.InferenceRequest{Body: &fwkrequest.InferenceRequestBody{}}
			switch tt.promptCount {
			case noTokens:
			case nilBody:
				request.Body = nil
			case nilRequest:
				request = nil
			case mediaOnly:
				request.Body.TokenizedRequest = &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{
					{MultiModalFeatures: []fwkrequest.MultiModalFeature{{}}},
				}}
			default:
				request = createPromptsRequest(tt.promptCount)
			}
			endpoints := []scheduling.Endpoint{short, long}
			if tt.extra != nil {
				endpoints = append(endpoints, tt.extra)
			}

			filtered := router.Filter(ctx, request, endpoints)
			kept := make([]string, 0, len(filtered))
			for _, endpoint := range filtered {
				kept = append(kept, endpoint.GetMetadata().ID.Name)
			}
			assert.ElementsMatch(t, tt.wantKept, kept)
			scores := router.Score(ctx, request, endpoints)
			assert.Len(t, scores, len(endpoints))
			for i, endpoint := range endpoints {
				got, ok := scores[endpoint]
				if assert.True(t, ok, "missing score for %s", endpoint.GetMetadata().ID.Name) {
					want := tt.wantScores[i]
					if want == 0.5 || want == 0 {
						assert.Equal(t, want, got, "score for %s", endpoint.GetMetadata().ID.Name)
					} else {
						assert.InDelta(t, want, got, 1e-6, "score for %s", endpoint.GetMetadata().ID.Name)
					}
				}
			}
		})
	}

	for _, tt := range []struct {
		name, params, conflict string
	}{
		{"custom_label", `{"neutralOnMissingPrompt":true,"label":"custom-range"}`, "label"},
		{"reusable_tokens", `{"neutralOnMissingPrompt":true,"reusableTokensProducerName":"p2p-source"}`, "reusableTokensProducerName"},
		{"reusable_tokens_with_work_range", `{"neutralOnMissingPrompt":true,"label":"llm-d.ai/prefill-work-range","reusableTokensProducerName":"p2p-source"}`, "reusableTokensProducerName"},
		{"output_reservation", `{"neutralOnMissingPrompt":true,"includeMaxOutputTokens":true}`, "includeMaxOutputTokens"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			created, err := Factory("missing-prompt", fwkplugin.StrictDecoder([]byte(tt.params)), nil)
			require.ErrorContains(t, err, "neutralOnMissingPrompt")
			assert.ErrorContains(t, err, tt.conflict)
			assert.Nil(t, created)
		})
	}
}

func TestContextLengthAwareNeutralOnMissingPromptDecoding(t *testing.T) {
	for _, tt := range []struct {
		name, params string
		want         bool
	}{
		{"omitted", `{}`, false},
		{"false", `{"neutralOnMissingPrompt":false}`, false},
		{"true", `{"neutralOnMissingPrompt":true}`, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			created, err := Factory("decoding", fwkplugin.StrictDecoder([]byte(tt.params)), nil)
			require.NoError(t, err)
			assert.Equal(t, tt.want, created.(*ContextLengthAware).neutralOnMissingPrompt)
		})
	}

	for _, tt := range []struct {
		name, params, wantErr string
	}{
		{"misspelled_name", `{"neutralOnMissingPrompts":true}`, "unknown field"},
		{"string_value", `{"neutralOnMissingPrompt":"true"}`, "cannot unmarshal string"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			created, err := Factory("decoding", fwkplugin.StrictDecoder([]byte(tt.params)), nil)
			require.ErrorContains(t, err, tt.wantErr)
			assert.Nil(t, created)
		})
	}
}

func TestAcceleratorRangeUsesConfiguredLabel(t *testing.T) {
	const label = "llm-d.ai/accelerator-capability-range"
	created, err := Factory("accelerator-router", fwkplugin.StrictDecoder([]byte(
		`{"label":"llm-d.ai/accelerator-capability-range","enableFiltering":true}`)), nil)
	require.NoError(t, err)
	configured := created.(*ContextLengthAware)
	endpoints := []scheduling.Endpoint{
		createEndpoint(k8stypes.NamespacedName{Name: "small"}, "10.0.0.1", map[string]string{label: "0-100", DefaultContextLengthLabel: "101-200"}),
		createEndpoint(k8stypes.NamespacedName{Name: "large"}, "10.0.0.2", map[string]string{label: "101-200", DefaultContextLengthLabel: "0-100"}),
		createEndpoint(k8stypes.NamespacedName{Name: "unlabeled"}, "10.0.0.3", nil),
	}
	request := createHundredTokenRequest()
	ctx := logr.NewContext(t.Context(), logr.Discard())
	assert.Equal(t, []scheduling.Endpoint{endpoints[0], endpoints[2]}, configured.Filter(ctx, request, endpoints))
	scores := configured.Score(ctx, request, endpoints)
	assert.Greater(t, scores[endpoints[0]], scores[endpoints[1]])
	assert.Equal(t, 0.5, scores[endpoints[2]])
}

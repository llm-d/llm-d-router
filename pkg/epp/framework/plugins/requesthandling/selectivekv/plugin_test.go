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

package selectivekv

import (
	"context"
	"encoding/json"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	k8stypes "k8s.io/apimachinery/pkg/types"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	attrrestorecost "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/restorecost"
	extractormetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	preciseproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/preciseprefixcache"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/systemone"
)

type recordingRegistrar struct {
	registrations []fwkdl.PendingRegistration
}

func (r *recordingRegistrar) Register(registration fwkdl.PendingRegistration) error {
	r.registrations = append(r.registrations, registration)
	return nil
}

func TestSelectiveKVPluginFactory(t *testing.T) {
	decoder := plugin.StrictDecoder(json.RawMessage(`{
		"loadPolicy":"disable",
		"offloadPolicy":"disable"
	}`))

	created, err := PluginFactory("test", decoder, nil)
	require.NoError(t, err)

	p := created.(*Plugin)
	assert.Equal(t, PluginType, p.TypedName().Type)
	assert.Equal(t, "test", p.TypedName().Name)
	assert.Equal(t, PolicyDisable, p.loadPolicy)
	assert.Equal(t, PolicyDisable, p.offloadPolicy)
}

func TestSelectiveKVPluginFactoryConfiguresThresholdPolicy(t *testing.T) {
	decoder := plugin.StrictDecoder(json.RawMessage(`{
		"loadPolicy":"threshold",
		"minExternalReusableTokens":1024,
		"maxWaitingRequests":8
	}`))

	created, err := PluginFactory("test", decoder, nil)
	require.NoError(t, err)

	p := created.(*Plugin)
	assert.Equal(t, PolicyThreshold, p.loadPolicy)
	assert.Equal(t, 1024, p.minExternalReusableTokens)
	assert.Equal(t, 8, p.maxWaitingRequests)
	assert.Equal(t, "PrefixCacheMatchInfoDataKey/"+preciseproducer.PluginType,
		p.prefixMatchInfoDataKey.String())
}

func TestSelectiveKVRegistersEndpointCleanupForQueueGate(t *testing.T) {
	p, err := New("test", Config{
		LoadPolicy:                PolicyThreshold,
		OffloadPolicy:             PolicyPreserve,
		MinExternalReusableTokens: 1024,
		MaxWaitingRequests:        8,
	})
	require.NoError(t, err)
	registrar := &recordingRegistrar{}

	require.NoError(t, p.RegisterDependencies(registrar))
	require.Len(t, registrar.registrations, 1)
	registration := registrar.registrations[0]
	assert.Equal(t, p.TypedName(), registration.Owner)
	assert.Equal(t, sourcenotifications.EndpointNotificationSourceType,
		registration.SourceType)
	assert.Same(t, p, registration.Extractor)
	assert.NotNil(t, registration.DefaultSource)
}

func TestSelectiveKVSkipsEndpointCleanupWithoutQueueGate(t *testing.T) {
	p, err := New("test", Config{
		LoadPolicy:    PolicyDisable,
		OffloadPolicy: PolicyPreserve,
	})
	require.NoError(t, err)
	registrar := &recordingRegistrar{}

	require.NoError(t, p.RegisterDependencies(registrar))
	assert.Empty(t, registrar.registrations)
}

func TestSelectiveKVRemovesWaitingQueueStateForDeletedEndpoint(t *testing.T) {
	p, err := New("test", Config{
		LoadPolicy:                PolicyThreshold,
		OffloadPolicy:             PolicyPreserve,
		MinExternalReusableTokens: 1024,
		MaxWaitingRequests:        8,
	})
	require.NoError(t, err)
	result := thresholdResultWithQueue(p,
		map[string]int{"gpu": 4, "cpu": 20}, 8, time.Now())
	endpoint := selectedEndpoint(result)

	assert.True(t, p.waitingQueueVeto(endpoint))
	require.Len(t, p.waitingQueueByEndpoint, 1)
	dataEndpoint := fwkdl.NewEndpoint(endpoint.GetMetadata(), endpoint.GetMetrics())
	require.NoError(t, p.Extract(context.Background(), fwkdl.EndpointEvent{
		Type:     fwkdl.EventDelete,
		Endpoint: dataEndpoint,
	}))
	assert.Empty(t, p.waitingQueueByEndpoint)
}

func TestSelectiveKVPluginFactoryRejectsInvalidConfig(t *testing.T) {
	tests := []struct {
		name       string
		parameters string
		wantError  string
	}{
		{
			name:      "missing parameters",
			wantError: "parameters are required",
		},
		{
			name:       "inactive policy",
			parameters: `{}`,
			wantError:  "at least one of loadPolicy or offloadPolicy must be active",
		},
		{
			name: "invalid load policy",
			parameters: `{
				"loadPolicy":"sometimes"
			}`,
			wantError: "loadPolicy must be",
		},
		{
			name: "invalid offload policy",
			parameters: `{
				"offloadPolicy":"sometimes"
			}`,
			wantError: "offloadPolicy must be",
		},
		{
			name: "threshold is load-only",
			parameters: `{
				"offloadPolicy":"threshold"
			}`,
			wantError: "offloadPolicy must be \"preserve\" or \"disable\"",
		},
		{
			name: "threshold requires external token threshold",
			parameters: `{
				"loadPolicy":"threshold"
			}`,
			wantError: "minExternalReusableTokens must be greater than zero",
		},
		{
			name: "waiting threshold cannot be negative",
			parameters: `{
				"loadPolicy":"threshold",
				"minExternalReusableTokens":1,
				"maxWaitingRequests":-1
			}`,
			wantError: "maxWaitingRequests must not be negative",
		},
		{
			name: "waiting threshold requires threshold policy",
			parameters: `{
				"loadPolicy":"disable",
				"maxWaitingRequests":8
			}`,
			wantError: "maxWaitingRequests requires threshold loadPolicy",
		},
		{
			name: "waiting queue staleness threshold must be positive",
			parameters: `{
				"loadPolicy":"threshold",
				"minExternalReusableTokens":1,
				"maxWaitingRequests":8,
				"waitingQueueStalenessThreshold":"0s"
			}`,
			wantError: "waitingQueueStalenessThreshold must be positive",
		},
		{
			name:       "cost_without_cost_model",
			parameters: `{"loadPolicy":"cost","minExternalReusableTokens":1}`,
			wantError:  "cost loadPolicy and costModel require each other",
		},
		{
			name:       "cost_model_without_cost_policy",
			parameters: `{"loadPolicy":"threshold","minExternalReusableTokens":1,"costModel":{"prefillMicrosecondsPerToken":1}}`,
			wantError:  "cost loadPolicy and costModel require each other",
		},
		{
			name:       "cost_without_token_threshold",
			parameters: `{"loadPolicy":"cost","costModel":{"prefillMicrosecondsPerToken":1}}`,
			wantError:  "minExternalReusableTokens must be greater than zero for cost policy",
		},
		{
			name:       "cost_model_without_prefill_cost",
			parameters: `{"loadPolicy":"cost","minExternalReusableTokens":1,"costModel":{"shards":2}}`,
			wantError:  "costModel requires prefillMicrosecondsPerToken > 0",
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			var decoder *json.Decoder
			if test.parameters != "" {
				decoder = plugin.StrictDecoder(json.RawMessage(test.parameters))
			}
			_, err := PluginFactory("test", decoder, nil)
			require.ErrorContains(t, err, test.wantError)
		})
	}
}

func TestSelectiveKVThresholdPolicyVetoesWaitingQueuePressure(t *testing.T) {
	p, err := New("test", Config{
		LoadPolicy:                PolicyThreshold,
		OffloadPolicy:             PolicyPreserve,
		MinExternalReusableTokens: 1024,
		MaxWaitingRequests:        8,
	})
	require.NoError(t, err)

	// Scrape times must be fresh relative to the wall clock.
	start := time.Now()
	tests := []struct {
		name         string
		waiting      int
		updateTime   time.Time
		wantDisabled bool
	}{
		{
			name:         "closes at threshold",
			waiting:      8,
			updateTime:   start,
			wantDisabled: true,
		},
		{
			name:         "stays closed above reopen threshold",
			waiting:      0,
			updateTime:   start.Add(time.Second),
			wantDisabled: true,
		},
		{
			name:         "reopens after pressure decays",
			waiting:      0,
			updateTime:   start.Add(3 * time.Second),
			wantDisabled: false,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			result := thresholdResultWithQueue(p,
				map[string]int{"gpu": 4, "cpu": 20},
				test.waiting, test.updateTime)
			payload := fwkrequest.PayloadMap{"model": "test"}
			body := &fwkrequest.InferenceRequestBody{Payload: payload}
			request := &scheduling.InferenceRequest{Body: body}

			require.NoError(t, p.PreRequest(context.Background(), request, result))
			params, hasParams := payload["kv_transfer_params"].(map[string]any)
			if test.wantDisabled {
				require.True(t, hasParams)
				assert.Equal(t, json.Number("0"), params["max_load_tokens"])
			} else {
				assert.False(t, hasParams)
			}
		})
	}
}

func TestSelectiveKVThresholdPolicyIgnoresMissingWaitingQueueSample(t *testing.T) {
	p, err := New("test", Config{
		LoadPolicy:                PolicyThreshold,
		OffloadPolicy:             PolicyPreserve,
		MinExternalReusableTokens: 1024,
		MaxWaitingRequests:        8,
	})
	require.NoError(t, err)

	result := thresholdResultWithQueue(p,
		map[string]int{"gpu": 4, "cpu": 20}, 8, time.Time{})
	payload := fwkrequest.PayloadMap{"model": "test"}
	body := &fwkrequest.InferenceRequestBody{Payload: payload}

	require.NoError(t, p.PreRequest(context.Background(),
		&scheduling.InferenceRequest{Body: body}, result))
	assert.False(t, body.Mutated)
	assert.NotContains(t, payload, "kv_transfer_params")
}

func TestSelectiveKVThresholdPolicyIgnoresStaleWaitingQueueSample(t *testing.T) {
	p, err := New("test", Config{
		LoadPolicy:                     PolicyThreshold,
		OffloadPolicy:                  PolicyPreserve,
		MinExternalReusableTokens:      1024,
		MaxWaitingRequests:             8,
		WaitingQueueStalenessThreshold: &metav1.Duration{Duration: time.Second},
	})
	require.NoError(t, err)

	run := func(scrapeTime time.Time) fwkrequest.PayloadMap {
		result := thresholdResultWithQueue(p,
			map[string]int{"gpu": 4, "cpu": 20}, 8, scrapeTime)
		payload := fwkrequest.PayloadMap{"model": "test"}
		require.NoError(t, p.PreRequest(context.Background(),
			&scheduling.InferenceRequest{Body: &fwkrequest.InferenceRequestBody{Payload: payload}}, result))
		return payload
	}

	// A fresh sample at the threshold closes loading.
	params, ok := run(time.Now())["kv_transfer_params"].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, json.Number("0"), params["max_load_tokens"])

	// The same value, last observed beyond the staleness threshold, no longer
	// vetoes loading even though the gate was closed.
	assert.NotContains(t, run(time.Now().Add(-2*time.Second)), "kv_transfer_params")
}

func TestSelectiveKVThresholdPolicyIgnoresStaleQueueSampleWithFreshUpdateTime(t *testing.T) {
	// Issue #2890: the queue metric disappears while other metrics keep
	// advancing UpdateTime. The retained value must age out on its own scrape
	// time, not on UpdateTime.
	p, err := New("test", Config{
		LoadPolicy:                     PolicyThreshold,
		OffloadPolicy:                  PolicyPreserve,
		MinExternalReusableTokens:      1024,
		MaxWaitingRequests:             8,
		WaitingQueueStalenessThreshold: &metav1.Duration{Duration: time.Second},
	})
	require.NoError(t, err)

	now := time.Now()
	result := thresholdResultWithMetrics(p, map[string]int{"gpu": 4, "cpu": 20},
		queueMetricsUpdatedAt(8, now.Add(-2*time.Second), now))
	payload := fwkrequest.PayloadMap{"model": "test"}
	require.NoError(t, p.PreRequest(context.Background(),
		&scheduling.InferenceRequest{Body: &fwkrequest.InferenceRequestBody{Payload: payload}}, result))
	assert.NotContains(t, payload, "kv_transfer_params")
}

func TestSelectiveKVThresholdPolicy(t *testing.T) {
	p := newThresholdPlugin(t)

	tests := []struct {
		name          string
		byTier        map[string]int
		wantDisabled  bool
		wantBodyDirty bool
	}{
		{
			name:   "shared_cpu_threshold",
			byTier: map[string]int{"gpu": 4, "node_cpu": 20},
		},
		{
			name:         "shared_cpu_below_threshold",
			byTier:       map[string]int{"gpu": 5, "node_cpu": 20},
			wantDisabled: true, wantBodyDirty: true,
		},
		{
			name:          "small external prefix recomputes",
			byTier:        map[string]int{"gpu": 10, "cpu": 20},
			wantDisabled:  true,
			wantBodyDirty: true,
		},
		{
			name:          "threshold-sized external prefix loads",
			byTier:        map[string]int{"gpu": 4, "cpu": 20},
			wantDisabled:  false,
			wantBodyDirty: false,
		},
		{
			name: "largest external tier determines reusable tokens",
			byTier: map[string]int{
				"gpu": 4, "cpu": 12, "storage": 24,
			},
			wantDisabled:  false,
			wantBodyDirty: false,
		},
		{
			name:          "missing tier evidence fails open",
			wantDisabled:  false,
			wantBodyDirty: false,
		},
		{
			name:          "empty tier evidence recomputes",
			byTier:        map[string]int{},
			wantDisabled:  true,
			wantBodyDirty: true,
		},
		{
			name: "speculative matches are excluded",
			byTier: map[string]int{
				attrprefix.SpeculativeTierKey: 20,
			},
			wantDisabled:  true,
			wantBodyDirty: true,
		},
		{
			name: "external prefix shorter than GPU prefix clamps to zero",
			byTier: map[string]int{
				"gpu": 20, "cpu": 10,
			},
			wantDisabled:  true,
			wantBodyDirty: true,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			result := thresholdResult(p, test.byTier)
			payload := fwkrequest.PayloadMap{"model": "test"}
			body := &fwkrequest.InferenceRequestBody{Payload: payload}
			request := &scheduling.InferenceRequest{Body: body}

			require.NoError(t, p.PreRequest(context.Background(), request, result))
			params, hasParams := payload["kv_transfer_params"].(map[string]any)
			if test.wantDisabled {
				require.True(t, hasParams)
				assert.Equal(t, json.Number("0"), params["max_load_tokens"])
			} else {
				assert.False(t, hasParams)
			}
			assert.Equal(t, test.wantBodyDirty, body.Mutated)
		})
	}
}

func TestSelectiveKVCostPolicy(t *testing.T) {
	// A tier that moved tokens of 128 KiB at perToken, last measured age ago.
	tier := func(perToken, age time.Duration, tokens float64) attrrestorecost.TierTransfer {
		return attrrestorecost.TierTransfer{
			UpdatedAt:       time.Now().Add(-age),
			WeightedBytes:   tokens * (128 << 10),
			WeightedSeconds: tokens * perToken.Seconds(),
		}
	}
	const us = time.Microsecond
	fastCPU := tier(12*us, 0, 1e4)
	tests := []struct {
		name      string
		costModel CostModelConfig
		blocks    map[string]int // of 64 tokens; the token threshold is 16 blocks
		tiers     map[string]attrrestorecost.TierTransfer
		waiting   int
		want      loadAction
	}{
		{
			name:   "short_cpu_prefix_loads_below_the_token_threshold",
			blocks: map[string]int{"cpu": 2},
			tiers:  map[string]attrrestorecost.TierTransfer{"cpu": fastCPU},
			want:   loadEnable,
		},
		{
			// Prefill takes 12.8 ms, the restore 8 ms fixed and 7.7 ms by length.
			name:      "fixed_cost_and_transfer_together_outweigh_a_short_prefix",
			costModel: CostModelConfig{TransferFixedMs: 8},
			blocks:    map[string]int{"cpu": 2},
			tiers:     map[string]attrrestorecost.TierTransfer{"cpu": tier(60*us, 0, 1e4)},
			want:      loadDisable,
		},
		{
			name:   "slowest_secondary_tier_prices_the_blocks_outside_cpu_memory",
			blocks: map[string]int{"cpu": 4, "storage": 400},
			tiers:  map[string]attrrestorecost.TierTransfer{"cpu": fastCPU, "1:fs": tier(20*us, 0, 1e4), "2:obj": tier(95*us, 0, 1e4)},
			want:   loadDisable,
		},
		{
			name:      "workers_share_the_load_of_blocks_outside_gpu_memory",
			costModel: CostModelConfig{Shards: 4},
			blocks:    map[string]int{"gpu": 40, "cpu": 4, "storage": 60},
			tiers:     map[string]attrrestorecost.TierTransfer{"cpu": tier(100*us, 0, 1e4), "1:fs": tier(50*us, 0, 1e4)},
			want:      loadEnable,
		},
		{
			name:    "waiting_queue_still_stops_loading",
			blocks:  map[string]int{"cpu": 40},
			tiers:   map[string]attrrestorecost.TierTransfer{"cpu": fastCPU},
			waiting: 8,
			want:    loadDisable,
		},
		{
			name:   "old_measurement_leaves_the_token_threshold",
			blocks: map[string]int{"cpu": 40},
			tiers:  map[string]attrrestorecost.TierTransfer{"cpu": tier(300*us, 2*restoreCostMaxAge, 1e4)},
			want:   loadEnable,
		},
		{
			name:   "little_data_leaves_the_token_threshold",
			blocks: map[string]int{"cpu": 2},
			tiers:  map[string]attrrestorecost.TierTransfer{"cpu": tier(12*us, 0, 10)},
			want:   loadDisable,
		},
		{
			name:   "unmeasured_secondary_tier_leaves_the_token_threshold",
			blocks: map[string]int{"storage": 4},
			tiers:  map[string]attrrestorecost.TierTransfer{"cpu": fastCPU},
			want:   loadDisable,
		},
		{
			name:   "no_restore_cost_leaves_the_token_threshold",
			blocks: map[string]int{"cpu": 40},
			want:   loadEnable,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tt.costModel.PrefillMicrosecondsPerToken = 100
			p, err := New("test", Config{
				LoadPolicy:                PolicyCost,
				OffloadPolicy:             PolicyPreserve,
				MinExternalReusableTokens: 1024,
				MaxWaitingRequests:        8,
				CostModel:                 &tt.costModel,
			})
			require.NoError(t, err)
			require.Contains(t, p.Consumes().Required, attrrestorecost.RestoreCostDataKey)
			result := thresholdResultWithQueue(p, tt.blocks, tt.waiting, time.Now())
			if tt.tiers != nil {
				selectedEndpoint(result).Put(attrrestorecost.RestoreCostDataKey,
					&attrrestorecost.RestoreCost{BytesPerToken: 128 << 10, Tiers: tt.tiers})
			}

			assert.Equal(t, tt.want, p.decideLoad(t.Context(), result))
		})
	}
}

func TestSelectiveKVThresholdPolicyRemovesClientOptOutWhenLoadingWins(t *testing.T) {
	p := newThresholdPlugin(t)
	payload := fwkrequest.PayloadMap{
		"kv_transfer_params": map[string]any{
			"max_load_tokens":  json.Number("0"),
			"remote_engine_id": "engine-a",
		},
	}
	body := &fwkrequest.InferenceRequestBody{Payload: payload}
	request := &scheduling.InferenceRequest{Body: body}
	result := thresholdResult(p, map[string]int{"cpu": 20})

	require.NoError(t, p.PreRequest(context.Background(), request, result))
	assert.Equal(t, map[string]any{"remote_engine_id": "engine-a"},
		payload["kv_transfer_params"])
	assert.True(t, body.Mutated)
}

func TestSelectiveKVPreRequestMutatesOpenAIParserOutput(t *testing.T) {
	parseRequest := func(t *testing.T) *scheduling.InferenceRequest {
		t.Helper()
		parsed, err := openai.NewOpenAIParser().ParseRequest(context.Background(), []byte(`{
			"model":"test",
			"messages":[{"role":"user","content":"hello"}],
			"kv_transfer_params":{
				"max_load_tokens":0,
				"remote_engine_id":"engine-a",
				"kv_load_tiers":["CPU"]
			}
		}`), map[string]string{":path": "/v1/chat/completions"})
		require.NoError(t, err)
		payload, ok := parsed.Body.Payload.AsMap()
		require.True(t, ok)
		_, ok = payload["kv_transfer_params"].(json.RawMessage)
		require.True(t, ok)
		return &scheduling.InferenceRequest{Body: parsed.Body}
	}
	parseRequestWithoutPolicy := func(t *testing.T) *scheduling.InferenceRequest {
		t.Helper()
		parsed, err := openai.NewOpenAIParser().ParseRequest(context.Background(), []byte(`{
			"model":"test",
			"messages":[{"role":"user","content":"hello"}],
			"kv_transfer_params":{"remote_engine_id":"engine-a"}
		}`), map[string]string{":path": "/v1/chat/completions"})
		require.NoError(t, err)
		return &scheduling.InferenceRequest{Body: parsed.Body}
	}

	t.Run("disable preserves existing parameters", func(t *testing.T) {
		p, err := New("test", Config{
			LoadPolicy:    PolicyDisable,
			OffloadPolicy: PolicyPreserve,
		})
		require.NoError(t, err)
		request := parseRequest(t)

		require.NoError(t, p.PreRequest(context.Background(), request, nil))
		assert.False(t, request.Body.Mutated)
		assert.Equal(t, request.Body.RawBody, []byte(request.Body.WirePayload().(fwkrequest.RawPayload)))
		encoded, err := request.Body.Payload.(fwkrequest.PayloadMap).Marshal()
		require.NoError(t, err)
		assert.JSONEq(t, `{
			"model":"test",
			"messages":[{"role":"user","content":"hello"}],
			"kv_transfer_params":{
				"max_load_tokens":0,
				"remote_engine_id":"engine-a",
				"kv_load_tiers":["CPU"]
			}
		}`, string(encoded))
	})

	t.Run("enable preserves body without client policy", func(t *testing.T) {
		p := newThresholdPlugin(t)
		request := parseRequestWithoutPolicy(t)
		result := thresholdResult(p, map[string]int{"gpu": 4, "cpu": 20})

		require.NoError(t, p.PreRequest(context.Background(), request, result))
		assert.False(t, request.Body.Mutated)
		assert.Equal(t, request.Body.RawBody, []byte(request.Body.WirePayload().(fwkrequest.RawPayload)))
		payload, ok := request.Body.Payload.AsMap()
		require.True(t, ok)
		_, ok = payload["kv_transfer_params"].(json.RawMessage)
		assert.True(t, ok)
	})

	t.Run("enable removes client opt out", func(t *testing.T) {
		p := newThresholdPlugin(t)
		request := parseRequest(t)
		result := thresholdResult(p, map[string]int{"gpu": 4, "cpu": 20})

		require.NoError(t, p.PreRequest(context.Background(), request, result))
		encoded, err := request.Body.Payload.(fwkrequest.PayloadMap).Marshal()
		require.NoError(t, err)
		assert.JSONEq(t, `{
			"model":"test",
			"messages":[{"role":"user","content":"hello"}],
			"kv_transfer_params":{
				"remote_engine_id":"engine-a",
				"kv_load_tiers":["CPU"]
			}
		}`, string(encoded))
	})
}

func TestSelectiveKVPreRequestSkipsDecisionAPIs(t *testing.T) {
	for _, tt := range []struct {
		path   string
		body   string
		parser requesthandling.Parser
	}{
		{"/v1/decisions", `{"model":"m","input":"s","questions":[{"type":"predicate","instructions":"q"}]}`, openai.NewOpenAIParser()},
		{"/v1/systemone", `{"model":"m","state":"s","questions":{"q":{"type":"noul"}}}`, systemone.NewSystemOneParser()},
	} {
		t.Run(tt.path, func(t *testing.T) {
			p, err := New("test", Config{LoadPolicy: PolicyDisable, OffloadPolicy: PolicyDisable})
			require.NoError(t, err)
			headers := map[string]string{":path": tt.path}
			parsed, err := tt.parser.ParseRequest(context.Background(), []byte(tt.body), headers)
			require.NoError(t, err)
			request := &scheduling.InferenceRequest{Body: parsed.Body, Headers: headers}

			require.NoError(t, p.PreRequest(context.Background(), request, nil))
			assert.False(t, request.Body.Mutated)
			payload, ok := request.Body.Payload.AsMap()
			require.True(t, ok)
			assert.NotContains(t, payload, "kv_transfer_params")
		})
	}
}

func TestSelectiveKVThresholdPolicyConsumesConfiguredData(t *testing.T) {
	p, err := New("test", Config{
		LoadPolicy:                  PolicyThreshold,
		OffloadPolicy:               PolicyPreserve,
		MinExternalReusableTokens:   1,
		MaxWaitingRequests:          8,
		PrefixMatchInfoProducerName: "precise",
	})
	require.NoError(t, err)

	dependencies := p.Consumes()
	assert.Contains(t, dependencies.Required, p.prefixMatchInfoDataKey)
	assert.Equal(t, fwkdl.ScalarSample{},
		dependencies.Required[attrmetrics.ScalarSampleDataKey(fwkdl.ScalarFieldWaitingQueueSize)])
	assert.Empty(t, dependencies.Optional)
}

func TestSelectiveKVWaitingQueueSampleDependencyMatchesCoreExtractor(t *testing.T) {
	p, err := New("test", Config{
		LoadPolicy:                PolicyThreshold,
		OffloadPolicy:             PolicyPreserve,
		MinExternalReusableTokens: 1,
		MaxWaitingRequests:        8,
	})
	require.NoError(t, err)
	mappings := extractormetrics.NewMappingRegistry()
	mapping, err := extractormetrics.NewMapping("vllm:num_requests_waiting", "", "", "", "")
	require.NoError(t, err)
	require.NoError(t, mappings.Register(extractormetrics.DefaultEngineType, mapping))
	extractor, err := extractormetrics.NewCoreMetricsExtractor(mappings, "")
	require.NoError(t, err)

	prefix := &stubProducer{
		typedName: plugin.TypedName{Type: preciseproducer.PluginType, Name: preciseproducer.PluginType},
		produces:  map[plugin.DataKey]any{p.prefixMatchInfoDataKey: attrprefix.PrefixCacheMatchInfo{}},
	}

	registry, err := fwkdl.BuildRegistry([]plugin.Plugin{extractor, prefix})
	require.NoError(t, err)
	require.NoError(t, registry.ValidateConsumer(p))
}

type stubProducer struct {
	typedName plugin.TypedName
	produces  map[plugin.DataKey]any
}

func (s *stubProducer) TypedName() plugin.TypedName      { return s.typedName }
func (s *stubProducer) Produces() map[plugin.DataKey]any { return s.produces }

func TestSelectiveKVPreRequestAppliesIndependentPolicies(t *testing.T) {
	tests := []struct {
		name          string
		loadPolicy    Policy
		offloadPolicy Policy
		initial       fwkrequest.PayloadMap
		want          fwkrequest.PayloadMap
	}{
		{
			name:          "disable load",
			loadPolicy:    PolicyDisable,
			offloadPolicy: PolicyPreserve,
			initial: fwkrequest.PayloadMap{
				"kv_transfer_params": map[string]any{
					"max_offload_tokens": 64,
					"remote_engine_id":   "engine-a",
				},
			},
			want: fwkrequest.PayloadMap{
				"kv_transfer_params": map[string]any{
					"max_load_tokens":    json.Number("0"),
					"max_offload_tokens": 64,
					"remote_engine_id":   "engine-a",
				},
			},
		},
		{
			name:          "disable offload",
			loadPolicy:    PolicyPreserve,
			offloadPolicy: PolicyDisable,
			initial: fwkrequest.PayloadMap{
				"kv_transfer_params": map[string]any{
					"kv_load_tiers": []any{map[string]any{"medium": "CPU"}},
				},
			},
			want: fwkrequest.PayloadMap{
				"kv_transfer_params": map[string]any{
					"kv_load_tiers":      []any{map[string]any{"medium": "CPU"}},
					"max_offload_tokens": json.Number("0"),
				},
			},
		},
		{
			name:          "disable both",
			loadPolicy:    PolicyDisable,
			offloadPolicy: PolicyDisable,
			initial: fwkrequest.PayloadMap{
				"model": "test",
			},
			want: fwkrequest.PayloadMap{
				"model": "test",
				"kv_transfer_params": map[string]any{
					"max_load_tokens":    json.Number("0"),
					"max_offload_tokens": json.Number("0"),
				},
			},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			p, err := New("test", Config{
				LoadPolicy:    test.loadPolicy,
				OffloadPolicy: test.offloadPolicy,
			})
			require.NoError(t, err)

			body := &fwkrequest.InferenceRequestBody{Payload: test.initial}
			request := &scheduling.InferenceRequest{RequestID: "request-1", Body: body}
			require.NoError(t, p.PreRequest(context.Background(), request, nil))

			assert.Equal(t, test.want, test.initial)
			assert.True(t, body.Mutated)
		})
	}
}

func TestSelectiveKVPreRequestOverwritesClientPolicyAndIsIdempotent(t *testing.T) {
	p, err := New("test", Config{
		LoadPolicy:    PolicyDisable,
		OffloadPolicy: PolicyDisable,
	})
	require.NoError(t, err)

	payload := fwkrequest.PayloadMap{
		"model": "test",
		"kv_transfer_params": map[string]any{
			"kv_load_tiers":      []any{map[string]any{"medium": "STORAGE"}},
			"max_load_tokens":    1024,
			"max_offload_tokens": 1024,
			"remote_engine_id":   "engine-a",
		},
	}
	body := &fwkrequest.InferenceRequestBody{Payload: payload}
	request := &scheduling.InferenceRequest{RequestID: "request-1", Body: body}

	require.NoError(t, p.PreRequest(context.Background(), request, nil))
	first, err := payload.Marshal()
	require.NoError(t, err)
	assert.True(t, body.Mutated)
	body.Mutated = false
	require.NoError(t, p.PreRequest(context.Background(), request, nil))
	assert.False(t, body.Mutated)

	encoded, err := payload.Marshal()
	require.NoError(t, err)
	assert.JSONEq(t, string(first), string(encoded))
	assert.JSONEq(t, `{
		"model":"test",
		"kv_transfer_params":{
			"kv_load_tiers":[{"medium":"STORAGE"}],
			"max_load_tokens":0,
			"max_offload_tokens":0,
			"remote_engine_id":"engine-a"
		}
	}`, string(encoded))
}

func TestSelectiveKVPreRequestReplacesMalformedTransferParams(t *testing.T) {
	p, err := New("test", Config{
		LoadPolicy:    PolicyDisable,
		OffloadPolicy: PolicyPreserve,
	})
	require.NoError(t, err)

	payload := fwkrequest.PayloadMap{"kv_transfer_params": "invalid"}
	body := &fwkrequest.InferenceRequestBody{Payload: payload}
	request := &scheduling.InferenceRequest{Body: body}

	require.NoError(t, p.PreRequest(context.Background(), request, nil))
	assert.Equal(t, map[string]any{"max_load_tokens": json.Number("0")},
		payload["kv_transfer_params"])
}

func TestSelectiveKVPreRequestSkipsUnsupportedRequestShapes(t *testing.T) {
	p, err := New("test", Config{
		LoadPolicy:    PolicyDisable,
		OffloadPolicy: PolicyPreserve,
	})
	require.NoError(t, err)

	tests := []struct {
		name    string
		request *scheduling.InferenceRequest
	}{
		{name: "nil request"},
		{
			name:    "nil body",
			request: &scheduling.InferenceRequest{},
		},
		{
			name: "raw payload",
			request: &scheduling.InferenceRequest{Body: &fwkrequest.InferenceRequestBody{
				Payload: fwkrequest.RawPayload(`{"model":"test"}`),
			}},
		},
		{
			name: "native generate",
			request: &scheduling.InferenceRequest{Body: &fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{},
				Payload:  fwkrequest.PayloadMap{},
			}},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			require.NoError(t, p.PreRequest(context.Background(), test.request, nil))
			if test.request != nil && test.request.Body != nil {
				assert.False(t, test.request.Body.Mutated)
			}
		})
	}
}

func TestSelectiveKVThresholdPolicyFailsOpenForInvalidBlockSize(t *testing.T) {
	cfg := DefaultConfig
	cfg.LoadPolicy = PolicyThreshold
	cfg.MinExternalReusableTokens = 1024
	p, err := New("test", cfg)
	require.NoError(t, err)

	endpoint := scheduling.NewEndpoint(nil, nil, nil)
	endpoint.Put(p.prefixMatchInfoDataKey,
		attrprefix.NewPrefixCacheMatchInfo(0, 0, 0).
			WithCachedBlocksByTier(map[string]int{"cpu": 20}))
	result := &scheduling.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*scheduling.ProfileRunResult{
			"default": {TargetEndpoints: []scheduling.Endpoint{endpoint}},
		},
	}
	payload := fwkrequest.PayloadMap{"model": "test"}
	body := &fwkrequest.InferenceRequestBody{Payload: payload}

	require.NoError(t, p.PreRequest(context.Background(),
		&scheduling.InferenceRequest{Body: body}, result))
	assert.False(t, body.Mutated)
	assert.NotContains(t, payload, "kv_transfer_params")
}

func thresholdResult(p *Plugin, byTier map[string]int) *scheduling.SchedulingResult {
	endpoint := scheduling.NewEndpoint(nil, nil, nil)
	if byTier != nil {
		endpoint.Put(p.prefixMatchInfoDataKey,
			attrprefix.NewPrefixCacheMatchInfo(0, 0, 64).
				WithCachedBlocksByTier(byTier))
	}
	return &scheduling.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*scheduling.ProfileRunResult{
			"default": {TargetEndpoints: []scheduling.Endpoint{endpoint}},
		},
	}
}

func thresholdResultWithQueue(p *Plugin, byTier map[string]int, waiting int,
	updateTime time.Time) *scheduling.SchedulingResult {
	return thresholdResultWithMetrics(p, byTier, queueMetrics(waiting, updateTime))
}

func thresholdResultWithMetrics(p *Plugin, byTier map[string]int,
	metrics *fwkdl.Metrics) *scheduling.SchedulingResult {
	endpoint := scheduling.NewEndpoint(
		&fwkdl.EndpointMetadata{
			ID: k8stypes.NamespacedName{
				Namespace: "default",
				Name:      "model-server",
			},
		},
		metrics,
		nil,
	)
	if byTier != nil {
		endpoint.Put(p.prefixMatchInfoDataKey,
			attrprefix.NewPrefixCacheMatchInfo(0, 0, 64).
				WithCachedBlocksByTier(byTier))
	}
	return &scheduling.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*scheduling.ProfileRunResult{
			"default": {TargetEndpoints: []scheduling.Endpoint{endpoint}},
		},
	}
}

// queueMetrics returns metrics whose waiting-queue sample was scraped at
// scrapeTime. A zero scrapeTime leaves the queue metric unobserved.
func queueMetrics(waiting int, scrapeTime time.Time) *fwkdl.Metrics {
	return queueMetricsUpdatedAt(waiting, scrapeTime, scrapeTime)
}

// queueMetricsUpdatedAt is queueMetrics with a later scrape that extracted
// other metrics at updateTime.
func queueMetricsUpdatedAt(waiting int, scrapeTime, updateTime time.Time) *fwkdl.Metrics {
	metrics := &fwkdl.Metrics{WaitingQueueSize: waiting, UpdateTime: updateTime}
	if !scrapeTime.IsZero() {
		samples := fwkdl.NewScalarSampleUpdate(nil, "test", scrapeTime, 0)
		samples.Observe(fwkdl.ScalarFieldWaitingQueueSize, float64(waiting))
		metrics.ScalarSamples = samples.Result()
	}
	return metrics
}

func newThresholdPlugin(t *testing.T) *Plugin {
	t.Helper()
	p, err := PluginFactory("test", plugin.StrictDecoder(json.RawMessage(`{"loadPolicy":"threshold","minExternalReusableTokens":1024}`)), nil)
	require.NoError(t, err)
	return p.(*Plugin)
}

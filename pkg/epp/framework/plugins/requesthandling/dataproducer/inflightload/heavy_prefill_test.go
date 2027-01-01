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

package inflightload

import (
	"bytes"
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	srckvevents "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/kvevents"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

func TestInFlightLoadProducer_HeavyPrefillClassification(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name         string
		threshold    int64
		inputTokens  int
		cachedTokens int
		want         int64
	}{
		{name: "below_threshold", threshold: 100, inputTokens: 99, cachedTokens: -1, want: 0},
		{name: "at_threshold", threshold: 100, inputTokens: 100, cachedTokens: -1, want: 1},
		{name: "above_threshold", threshold: 100, inputTokens: 150, cachedTokens: -1, want: 1},
		{name: "threshold_disabled", threshold: 0, inputTokens: 150, cachedTokens: -1, want: 0},
		{name: "cached_prefix_below_threshold", threshold: 100, inputTokens: 200, cachedTokens: 150, want: 0},
		{name: "cached_prefix_at_threshold", threshold: 100, inputTokens: 200, cachedTokens: 100, want: 1},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			producer := newEngineLoadTestProducer(ctx, t, Config{HeavyPrefillTokenThreshold: tt.threshold})
			ep := newStubSchedulingEndpoint("heavy-endpoint")
			if tt.cachedTokens >= 0 {
				ep.Put(attrprefix.PrefixCacheMatchInfoDataKey,
					attrprefix.NewPrefixCacheMatchInfo(1, 2, 64).WithCachedTokens(tt.cachedTokens))
			}
			req := makeTokenRequest("heavy-"+tt.name, tt.inputTokens)
			res := &fwksched.SchedulingResult{
				PrimaryProfileName: "default",
				ProfileResults: map[string]*fwksched.ProfileRunResult{
					"default": {TargetEndpoints: []fwksched.Endpoint{ep}},
				},
			}

			require.NoError(t, producer.PreRequest(ctx, req, res))

			require.Equal(t, tt.want, producer.heavyPrefillTracker.get(fullEndpointName("heavy-endpoint")))
		})
	}
}

func TestInFlightLoadProducer_HeavyPrefillReleasesAtPrefillCompletion(t *testing.T) {
	t.Parallel()

	ctx := t.Context()
	producer := newEngineLoadTestProducer(ctx, t, Config{
		AddEstimatedOutputTokens:   true,
		HeavyPrefillTokenThreshold: 50,
	})
	ep := newStubSchedulingEndpoint("monolithic-endpoint")
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{ep}},
		},
	}
	req := makeTokenRequest("heavy-stream", 100)
	id := fullEndpointName("monolithic-endpoint")

	require.NoError(t, producer.PreRequest(ctx, req, res))
	require.Equal(t, int64(1), producer.heavyPrefillTracker.get(id))
	require.Equal(t, int64(1), producer.requestTracker.get(id))

	req.SchedulingResult = res
	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
	require.Equal(t, int64(0), producer.heavyPrefillTracker.get(id),
		"heavy prefill count is released when prefill completes")
	require.Equal(t, int64(1), producer.requestTracker.get(id),
		"request stays in flight through decode")

	producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
	require.Equal(t, int64(0), producer.requestTracker.get(id))
	require.Equal(t, int64(0), producer.heavyPrefillTracker.get(id))
}

func TestInFlightLoadProducer_HeavyPrefillChargedToPrefillEndpoint(t *testing.T) {
	t.Parallel()

	ctx := t.Context()
	producer := newEngineLoadTestProducer(ctx, t, Config{HeavyPrefillTokenThreshold: 50})
	prefillEP := newStubSchedulingEndpointWithRole("prefill-pod", bylabel.RolePrefill)
	decodeEP := newStubSchedulingEndpointWithRole("decode-pod", bylabel.RoleDecode)
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		PrefillProfileName: "prefill",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"prefill": {TargetEndpoints: []fwksched.Endpoint{prefillEP}},
			"decode":  {TargetEndpoints: []fwksched.Endpoint{decodeEP}},
		},
	}
	req := makeTokenRequest("heavy-pd", 100)
	prefillID := fullEndpointName("prefill-pod")
	decodeID := fullEndpointName("decode-pod")

	require.NoError(t, producer.PreRequest(ctx, req, res))
	require.Equal(t, int64(1), producer.heavyPrefillTracker.get(prefillID))
	require.Equal(t, int64(0), producer.heavyPrefillTracker.get(decodeID))

	req.SchedulingResult = res
	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
	require.Equal(t, int64(0), producer.heavyPrefillTracker.get(prefillID))
	require.Equal(t, int64(0), producer.heavyPrefillTracker.get(decodeID))

	producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
	require.Equal(t, int64(0), producer.heavyPrefillTracker.get(prefillID))
}

func TestInFlightLoadProducer_HeavyPrefillChargedToDecodeEndpointWhenPrefillDeclined(t *testing.T) {
	t.Parallel()

	ctx := t.Context()
	producer := newEngineLoadTestProducer(ctx, t, Config{HeavyPrefillTokenThreshold: 50})
	decodeEP := newStubSchedulingEndpointWithRole("decode-pod", bylabel.RoleDecode)
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		PrefillProfileName: "prefill",
		PrefillDeclined:    true,
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"decode": {TargetEndpoints: []fwksched.Endpoint{decodeEP}},
		},
	}
	req := makeTokenRequest("heavy-declined-pd", 100)
	decodeID := fullEndpointName("decode-pod")

	require.NoError(t, producer.PreRequest(ctx, req, res))
	require.Equal(t, int64(1), producer.heavyPrefillTracker.get(decodeID),
		"the decode endpoint executes the prompt when prefill is declined")

	req.SchedulingResult = res
	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
	require.Equal(t, int64(0), producer.heavyPrefillTracker.get(decodeID))
}

func TestInFlightLoadProducer_HeavyPrefillReleasedOnKVEventCompletion(t *testing.T) {
	t.Parallel()

	raw, err := json.Marshal(Config{
		KVEventsSourceRef:          "events",
		HeavyPrefillTokenThreshold: 100,
	})
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	kveventsCfg := kvevents.DefaultConfig()
	kveventsCfg.PodDiscoveryConfig.PodLabelSelector = ""
	source, err := srckvevents.New(ctx, "events", kveventsCfg)
	require.NoError(t, err)
	handle := testutils.NewTestHandle(ctx)
	handle.AddPlugin("events", source)
	producerIface, err := InFlightLoadProducerFactory("kv-heavy", json.NewDecoder(bytes.NewReader(raw)), handle)
	require.NoError(t, err)
	producer := producerIface.(*InFlightLoadProducer)

	prefill := newEventEndpoint("prefill-0", bylabel.RolePrefill, prefillAddress)
	decode := newEventEndpoint("decode-0", bylabel.RoleDecode, decodeAddress)
	prefillID := fullEndpointName("prefill-0")
	prompt := seq(0, 200)
	req := newStampedRequest("req-heavy-kv", prompt)
	res := pdResult(prefill, decode)

	require.NoError(t, producer.PreRequest(ctx, req, res))
	require.Equal(t, int64(1), producer.heavyPrefillTracker.get(prefillID))

	// The prefill engine still holds the blocks for decode's pull.
	require.NoError(t, producer.ProcessEvents(ctx, kvevents.EventSource{Endpoint: prefillSource}, storeBatch("req-heavy-kv", prompt[:192])))
	require.Equal(t, int64(1), producer.heavyPrefillTracker.get(prefillID))

	// Decode stores the last prompt block: prefill completed, release the heavy
	// prefill before the first byte reaches the EPP.
	require.NoError(t, producer.ProcessEvents(ctx, kvevents.EventSource{Endpoint: decodeSource}, storeBatch("req-heavy-kv", prompt[:192])))
	require.Equal(t, int64(0), producer.heavyPrefillTracker.get(prefillID))
}

func TestInFlightLoadProducer_HeavyPrefillReleasedWhenRequestContextCanceled(t *testing.T) {
	producer := newTestProducerWithFastJanitor(t)
	producer.heavyPrefillThreshold = 50
	reqCtx, reqCancel := context.WithCancel(context.Background())
	t.Cleanup(reqCancel)

	req := makeTokenRequest("heavy-abort", 100)
	res := makeSchedulingResult("heavy-abort-endpoint")
	id := fullEndpointName("heavy-abort-endpoint")

	require.NoError(t, producer.PreRequest(reqCtx, req, res))
	require.Equal(t, int64(1), producer.heavyPrefillTracker.get(id))

	reqCancel()
	require.Eventually(t, func() bool {
		return producer.heavyPrefillTracker.get(id) == 0
	}, 2*time.Second, 10*time.Millisecond, "canceling the request context releases the heavy prefill count")
	require.Equal(t, int64(0), producer.requestTracker.get(id))

	req.SchedulingResult = res
	producer.ResponseBody(context.Background(), req, &fwkrh.Response{EndOfStream: true}, nil)
	require.Equal(t, int64(0), producer.heavyPrefillTracker.get(id), "late cleanup does not decrement twice")
}

func TestInFlightLoadProducer_HeavyPrefillClearedOnEndpointDelete(t *testing.T) {
	t.Parallel()

	ctx := t.Context()
	producer := newEngineLoadTestProducer(ctx, t, Config{HeavyPrefillTokenThreshold: 50})
	ep := newStubSchedulingEndpoint("deleted-endpoint")
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{ep}},
		},
	}
	req := makeTokenRequest("heavy-delete", 100)
	id := fullEndpointName("deleted-endpoint")

	require.NoError(t, producer.PreRequest(ctx, req, res))
	require.Equal(t, int64(1), producer.heavyPrefillTracker.get(id))

	producer.DeleteEndpoint(id)
	require.Equal(t, int64(0), producer.heavyPrefillTracker.get(id))
}

func TestInFlightLoadProducerFactory_HeavyPrefillTokenThreshold(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		raw     string
		wantErr bool
	}{
		{name: "disabled_by_default", raw: `{}`},
		{name: "positive_threshold", raw: `{"heavyPrefillTokenThreshold": 100}`},
		{name: "negative_threshold", raw: `{"heavyPrefillTokenThreshold": -1}`, wantErr: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			decoder := json.NewDecoder(strings.NewReader(tt.raw))
			_, err := InFlightLoadProducerFactory("inflight-load-producer", decoder, testutils.NewTestHandle(t.Context()))
			if tt.wantErr {
				require.Error(t, err)
				return
			}
			require.NoError(t, err)
		})
	}
}

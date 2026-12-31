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

package prefix

import (
	"context"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	k8stypes "k8s.io/apimachinery/pkg/types"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	eppdatalayer "github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

const mmProducerName = "precise-prefix-cache-producer"

var mmMatchInfoKey = attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(mmProducerName)

// mmEndpoint builds an endpoint carrying info, or carrying no match info at
// all when info is nil.
func mmEndpoint(name string, info *attrprefix.PrefixCacheMatchInfo) fwksched.Endpoint {
	ep := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: name}}, fwkdl.NewMetrics(), nil)
	if info != nil {
		ep.Put(mmMatchInfoKey, info)
	}
	return ep
}

func requestWithMMFeatures(features ...fwkrequest.MultiModalFeature) *fwksched.InferenceRequest {
	return &fwksched.InferenceRequest{
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts: []fwkrequest.PromptTokens{{MultiModalFeatures: features}},
			},
		},
	}
}

func TestAnyMMHit(t *testing.T) {
	tests := []struct {
		name        string
		endpoints   []fwksched.Endpoint
		wantHit     bool
		wantTracked bool
	}{
		{name: "no endpoints", endpoints: nil},
		{
			name: "no match info attached",
			endpoints: []fwksched.Endpoint{
				mmEndpoint("a", nil),
				mmEndpoint("b", nil),
			},
		},
		{
			name: "no producer tracked mm",
			endpoints: []fwksched.Endpoint{
				mmEndpoint("a", attrprefix.NewPrefixCacheMatchInfo(5, 10, 16)),
				mmEndpoint("b", attrprefix.NewPrefixCacheMatchInfo(8, 10, 16)),
			},
		},
		{
			name: "tracked but zero mm matches",
			endpoints: []fwksched.Endpoint{
				mmEndpoint("a", attrprefix.NewPrefixCacheMatchInfo(5, 10, 16)),
				mmEndpoint("b", attrprefix.NewPrefixCacheMatchInfo(8, 10, 16).WithMM(attrprefix.MMMatchInfo{MatchBlocks: 0})),
			},
			wantTracked: true,
		},
		{
			name: "one endpoint reports mm match",
			endpoints: []fwksched.Endpoint{
				mmEndpoint("a", attrprefix.NewPrefixCacheMatchInfo(5, 10, 16)),
				mmEndpoint("b", attrprefix.NewPrefixCacheMatchInfo(8, 10, 16).WithMM(attrprefix.MMMatchInfo{MatchBlocks: 2})),
			},
			wantHit: true, wantTracked: true,
		},
		{
			name: "zero totalBlocks still tracks mm hit",
			endpoints: []fwksched.Endpoint{
				mmEndpoint("a", attrprefix.NewPrefixCacheMatchInfo(0, 0, 16).WithMM(attrprefix.MMMatchInfo{MatchBlocks: 1})),
			},
			wantHit: true, wantTracked: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p, err := New(context.Background(), PrefixCacheScorerPluginType, mmProducerName)
			require.NoError(t, err)

			attrs := scoreWithRecordedSpan(t, p, requestWithMMFeatures(), tt.endpoints)
			got, tracked := attrs["mm.hit"]
			assert.Equal(t, tt.wantTracked, tracked, "tracked")
			if tt.wantTracked {
				assert.Equal(t, tt.wantHit, got, "hit")
			}
		})
	}
}

// scoreWithRecordedSpan runs Score inside a recording span and returns that
// span's attributes, mirroring how the scheduler wraps each scorer. It swaps
// the global tracer provider for the duration of the test.
func scoreWithRecordedSpan(t *testing.T, p *Plugin, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[string]any {
	t.Helper()

	recorder := tracetest.NewSpanRecorder()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
	origTP := otel.GetTracerProvider()
	otel.SetTracerProvider(tp)
	t.Cleanup(func() { otel.SetTracerProvider(origTP) })

	ctx, span := tp.Tracer("test").Start(context.Background(), "scorer."+PrefixCacheScorerPluginType)
	p.Score(ctx, request, endpoints)
	span.End()

	ended := recorder.Ended()
	require.Len(t, ended, 1)

	attrs := map[string]any{}
	for _, kv := range ended[0].Attributes() {
		attrs[string(kv.Key)] = kv.Value.AsInterface()
	}
	return attrs
}

func TestPrefixPluginScoreEmitsMultimodalAttributes(t *testing.T) {
	tests := []struct {
		name          string
		request       *fwksched.InferenceRequest
		endpoints     []fwksched.Endpoint
		wantModality  string
		wantHashCount int64
		wantHitAttr   bool
		wantHit       bool
	}{
		{
			name:          "text-only request omits mm.hit",
			request:       requestWithMMFeatures(),
			endpoints:     []fwksched.Endpoint{mmEndpoint("pod1", attrprefix.NewPrefixCacheMatchInfo(5, 10, 16))},
			wantModality:  "none",
			wantHashCount: 0,
		},
		{
			name: "multimodal miss reports false",
			request: requestWithMMFeatures(
				fwkrequest.MultiModalFeature{Modality: reqcommon.ModalityImage, Hash: "h1"},
			),
			endpoints: []fwksched.Endpoint{
				mmEndpoint("pod1", attrprefix.NewPrefixCacheMatchInfo(5, 10, 16).WithMM(attrprefix.MMMatchInfo{MatchBlocks: 0})),
			},
			wantModality:  "image",
			wantHashCount: 1,
			wantHitAttr:   true,
		},
		{
			name: "multimodal hit reports true",
			request: requestWithMMFeatures(
				fwkrequest.MultiModalFeature{Modality: reqcommon.ModalityImage, Hash: "h1"},
				fwkrequest.MultiModalFeature{Modality: reqcommon.ModalityAudio, Hash: "h2"},
			),
			endpoints: []fwksched.Endpoint{
				mmEndpoint("pod1", attrprefix.NewPrefixCacheMatchInfo(5, 10, 16).WithMM(attrprefix.MMMatchInfo{MatchBlocks: 3})),
			},
			wantModality:  "audio,image",
			wantHashCount: 2,
			wantHitAttr:   true, wantHit: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p, err := New(context.Background(), PrefixCacheScorerPluginType, mmProducerName)
			require.NoError(t, err)

			attrs := scoreWithRecordedSpan(t, p, tt.request, tt.endpoints)

			assert.Equal(t, tt.wantModality, attrs["mm.modality"])
			assert.Equal(t, tt.wantHashCount, attrs["mm.hash_count"])

			got, ok := attrs["mm.hit"]
			require.Equal(t, tt.wantHitAttr, ok, "mm.hit presence")
			if tt.wantHitAttr {
				assert.Equal(t, tt.wantHit, got)
			}
		})
	}
}

type countingPeekEndpoint struct {
	fwksched.Endpoint
	gets  int
	peeks int
}

func (e *countingPeekEndpoint) Get(key plugin.DataKey) (fwkdl.Cloneable, bool) {
	e.gets++
	return e.Endpoint.Get(key)
}

func (e *countingPeekEndpoint) Peek(key plugin.DataKey) (fwkdl.Cloneable, bool) {
	e.peeks++
	return attrprefix.PeekAttribute(e.Endpoint, key)
}

func TestPrefixPluginScoreReadsEachEndpointOnceWithTracing(t *testing.T) {
	p, err := New(context.Background(), PrefixCacheScorerPluginType, mmProducerName)
	require.NoError(t, err)

	ep1 := &countingPeekEndpoint{Endpoint: mmEndpoint("pod1", attrprefix.NewPrefixCacheMatchInfo(5, 10, 16).WithMM(attrprefix.MMMatchInfo{MatchBlocks: 0}))}
	ep2 := &countingPeekEndpoint{Endpoint: mmEndpoint("pod2", attrprefix.NewPrefixCacheMatchInfo(8, 10, 16).WithMM(attrprefix.MMMatchInfo{MatchBlocks: 2}))}

	attrs := scoreWithRecordedSpan(t, p, requestWithMMFeatures(
		fwkrequest.MultiModalFeature{Modality: reqcommon.ModalityImage, Hash: "h1"},
	), []fwksched.Endpoint{ep1, ep2})

	assert.Equal(t, true, attrs["mm.hit"])
	assert.Equal(t, 1, ep1.peeks)
	assert.Equal(t, 1, ep2.peeks)
	assert.Zero(t, ep1.gets, "Score must use Peek instead of cloning Get when available")
	assert.Zero(t, ep2.gets, "Score must use Peek instead of cloning Get when available")

	// Verify the production path where SchedulerProfile wraps endpoints in ScopedEndpoint.
	eppdatalayer.RegisterScopeSpecs([]plugin.Plugin{p})
	scoped, _ := eppdatalayer.Scope(logr.Discard(), "scorer", p, []fwksched.Endpoint{ep1, ep2})
	attrs = scoreWithRecordedSpan(t, p, requestWithMMFeatures(
		fwkrequest.MultiModalFeature{Modality: reqcommon.ModalityImage, Hash: "h1"},
	), scoped)
	assert.Equal(t, true, attrs["mm.hit"])
	assert.Equal(t, 2, ep1.peeks)
	assert.Equal(t, 2, ep2.peeks)
	assert.Zero(t, ep1.gets, "Score through ScopedEndpoint must use Peek without cloning via Get")
	assert.Zero(t, ep2.gets, "Score through ScopedEndpoint must use Peek without cloning via Get")
}

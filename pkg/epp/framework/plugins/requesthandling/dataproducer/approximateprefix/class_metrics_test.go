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

package approximateprefix

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
)

func TestCacheClassMetricsOnHandle(t *testing.T) {
	resetCacheClassMetrics()
	t.Cleanup(resetCacheClassMetrics)

	const name = "cache-class-metrics"
	p, err := newDataProducer(context.Background(), name, classifyConfig(), testHandle())
	require.NoError(t, err)
	require.NoError(t, p.recordTokenBackend(map[string]string{"backend": tokenproducer.BackendEstimate}))

	gatherer, ok := p.handle.Metrics().(prometheus.Gatherer)
	require.True(t, ok)
	require.NoError(t, hasFamily(gatherer, "llm_d_epp_cache_class_requests_total"))

	cold := chatRequest("m", strings.Repeat("abcd", 5000), "s")
	require.NoError(t, p.header.RequestHeader(context.Background(), cold))
	assert.Equal(t, float64(1), classCount(name, cacheClassUnready))
	assert.Equal(t, float64(0), classCount(name, cacheClassMiss))
	assert.Equal(t, float64(0), classCount(name, cacheClassHit))

	endpoint := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod-metrics"}},
		fwkdl.NewMetrics(), fwkdl.NewAttributes(),
	)
	endpoints := []fwksched.Endpoint{endpoint}
	result := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: endpoints},
		},
	}

	admitted := withEstimate(t, cold)
	require.NoError(t, p.Produce(context.Background(), admitted, endpoints))
	miss := chatRequest("m", strings.Repeat("bbbb", 5000), "s")
	require.NoError(t, p.header.RequestHeader(context.Background(), miss))
	assert.Equal(t, float64(1), classCount(name, cacheClassMiss))
	assert.Equal(t, float64(1), classCount(name, cacheClassUnready))
	ratio, err := getHistogram(cacheClassMatchRatio, name, ApproxPrefixCachePluginType)
	require.NoError(t, err)
	assert.Equal(t, uint64(1), ratio.GetSampleCount())

	p.RequestAbandoned(context.Background(), miss)
	assert.Equal(t, float64(1), testutil.ToFloat64(cacheClassTurnedAwayRequests.WithLabelValues(name, ApproxPrefixCachePluginType, cacheClassMiss)))
	assert.Equal(t, float64(0), testutil.ToFloat64(cacheClassTurnedAwayRequests.WithLabelValues(name, ApproxPrefixCachePluginType, cacheClassUnready)))
	assert.Equal(t, float64(0), testutil.ToFloat64(cacheClassTurnedAwayTokens.WithLabelValues(name, ApproxPrefixCachePluginType, cacheClassMiss)))

	require.NoError(t, p.PreRequest(context.Background(), admitted, result))
	p.wg.Wait()
	p.ResponseBody(context.Background(), admitted, &fwkrh.Response{EndOfStream: true}, nil)
	predicted, err := getHistogram(cacheClassPredictedFraction, name, ApproxPrefixCachePluginType, cacheClassMiss)
	require.NoError(t, err)
	assert.Equal(t, uint64(0), predicted.GetSampleCount(), "a response without cache usage records no fraction")

	repeat := withEstimate(t, cold)
	require.NoError(t, p.Produce(context.Background(), repeat, endpoints))
	require.NoError(t, p.PreRequest(context.Background(), repeat, result))
	p.wg.Wait()
	promptTokens := repeat.Body.TokenizedRequest.TokenCount()
	p.ResponseBody(context.Background(), repeat, &fwkrh.Response{
		EndOfStream: true,
		Usage:       fwkrequest.Usage{PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: promptTokens}},
	}, nil)
	predicted, err = getHistogram(cacheClassPredictedFraction, name, ApproxPrefixCachePluginType, cacheClassHit)
	require.NoError(t, err)
	assert.Equal(t, uint64(1), predicted.GetSampleCount())
	assert.InDelta(t, 1, predicted.GetSampleSum(), 0.001)
	engine, err := getHistogram(cacheClassEngineFraction, name, ApproxPrefixCachePluginType, cacheClassHit)
	require.NoError(t, err)
	assert.Equal(t, uint64(1), engine.GetSampleCount())
	assert.InDelta(t, 1, engine.GetSampleSum(), 0.001)
}

func classCount(name, class string) float64 {
	return testutil.ToFloat64(cacheClassRequests.WithLabelValues(name, ApproxPrefixCachePluginType, class))
}

func hasFamily(g prometheus.Gatherer, name string) error {
	families, err := g.Gather()
	if err != nil {
		return err
	}
	for _, family := range families {
		if family.GetName() == name {
			return nil
		}
	}
	return fmt.Errorf("registry missing %s", name)
}

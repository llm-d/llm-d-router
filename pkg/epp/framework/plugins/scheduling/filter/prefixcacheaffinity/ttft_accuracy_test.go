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

package prefixcacheaffinity

import (
	"context"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// recordingParams runs the load gate at 1000 tokens/s, so an endpoint's estimate
// in ms equals its in-flight tokens.
const recordingParams = `{"affinityThreshold": 0.8, "maxTTFTPenaltyMs": 100, "peakPrefillThroughput": 1000, "recordTTFTAccuracy": true}`

// basePlugin returns the Plugin a Factory result wraps.
func basePlugin(t *testing.T, p fwkplugin.Plugin) *Plugin {
	t.Helper()
	switch v := p.(type) {
	case *Plugin:
		return v
	case *pairedPlugin:
		return v.Plugin
	case *recordingPlugin:
		return v.Plugin
	case *pairedRecordingPlugin:
		return v.Plugin
	}
	require.Failf(t, "unexpected plugin type", "%T", p)
	return nil
}

func newRequest(id string) *fwksched.InferenceRequest {
	return &fwksched.InferenceRequest{RequestID: id, Headers: map[string]string{}}
}

func storedEstimates(t *testing.T, p fwkplugin.Plugin, request *fwksched.InferenceRequest) (ttftEstimates, bool) {
	t.Helper()
	return fwksched.ReadRequestAttribute[ttftEstimates](request, basePlugin(t, p).ttftEstimatesDataKey)
}

func endpointID(name string) types.NamespacedName {
	return types.NamespacedName{Name: name, Namespace: "default"}
}

// Only a filter with recordTTFTAccuracy has a ResponseBody hook and produces the
// TTFT estimates; with p2pSourceProducerName also set it keeps the pairing hook
// and data.
func TestFactoryAddsResponseBodyOnlyWhenRecording(t *testing.T) {
	estimatesKey := fwkplugin.NewDataKey("ttft-estimates", PluginType).WithNonEmptyProducerName("affinity")
	outcomeKey := fwkplugin.NewDataKey("affinity-outcome", PluginType).WithNonEmptyProducerName("affinity")

	tests := []struct {
		name          string
		params        string
		responseBody  bool
		preRequest    bool
		wantProduces  []fwkplugin.DataKey
		absentProduce []fwkplugin.DataKey
	}{
		{name: "off", params: `{}`},
		{name: "paired only", params: `{"p2pSourceProducerName": "p2p"}`, preRequest: true,
			wantProduces: []fwkplugin.DataKey{outcomeKey}, absentProduce: []fwkplugin.DataKey{estimatesKey}},
		{name: "recording only", params: `{"recordTTFTAccuracy": true}`, responseBody: true,
			wantProduces: []fwkplugin.DataKey{estimatesKey}, absentProduce: []fwkplugin.DataKey{outcomeKey}},
		{name: "paired and recording", params: `{"p2pSourceProducerName": "p2p", "recordTTFTAccuracy": true}`,
			responseBody: true, preRequest: true, wantProduces: []fwkplugin.DataKey{outcomeKey, estimatesKey}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := factoryPlugin(t, "affinity", tt.params)
			_, hasResponseBody := p.(fwkrh.ResponseBodyProcessor)
			assert.Equal(t, tt.responseBody, hasResponseBody, "ResponseBody hook")
			_, hasPreRequest := p.(fwkrh.PreRequest)
			assert.Equal(t, tt.preRequest, hasPreRequest, "PreRequest hook")

			producer, isProducer := p.(fwkplugin.ProducerPlugin)
			assert.Equal(t, len(tt.wantProduces) > 0, isProducer, "ProducerPlugin")
			if !isProducer {
				return
			}
			produces := producer.Produces()
			for _, key := range tt.wantProduces {
				assert.Contains(t, produces, key)
			}
			for _, key := range tt.absentProduce {
				assert.NotContains(t, produces, key)
			}
		})
	}
}

// With recordTTFTAccuracy, a request whose load gate ran carries the estimate of
// every candidate the gate computed, with the time it was made.
func TestFilterStoresTTFTEstimatesWhenGateRuns(t *testing.T) {
	p := factoryPlugin(t, "affinity", recordingParams)
	request := newRequest("req")
	before := time.Now()
	p.(fwksched.Filter).Filter(context.Background(), request,
		[]fwksched.Endpoint{makeEndpoint("a", 90, -1, 500, -1), makeEndpoint("b", 10, -1, 50, -1)})

	estimates, ok := storedEstimates(t, p, request)
	require.True(t, ok, "estimates stored on the request")
	require.Len(t, estimates, 2)
	assert.Equal(t, 500*time.Millisecond, estimates[endpointID("a")].ttft)
	assert.Equal(t, 50*time.Millisecond, estimates[endpointID("b")].ttft)
	for _, e := range estimates {
		assert.False(t, e.at.Before(before), "estimate time is the Filter call")
	}
}

// Nothing is stored without recordTTFTAccuracy, or when the gate computes no
// TTFT.
func TestFilterStoresNoTTFTEstimates(t *testing.T) {
	sticky, nonSticky := makeEndpoint("a", 90, -1, 500, -1), makeEndpoint("b", 10, -1, 50, -1)
	tests := []struct {
		name      string
		params    string
		endpoints []fwksched.Endpoint
	}{
		{name: "option off", params: `{"affinityThreshold": 0.8, "maxTTFTPenaltyMs": 100, "peakPrefillThroughput": 1000}`,
			endpoints: []fwksched.Endpoint{sticky, nonSticky}},
		{name: "no sticky endpoint", params: recordingParams,
			endpoints: []fwksched.Endpoint{makeEndpoint("c", 10, -1, 500, -1), nonSticky}},
		{name: "single endpoint", params: recordingParams, endpoints: []fwksched.Endpoint{sticky}},
		{name: "gate disabled", params: `{"affinityThreshold": 0.8, "maxTTFTPenaltyMs": 0, "recordTTFTAccuracy": true}`,
			endpoints: []fwksched.Endpoint{sticky, nonSticky}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := factoryPlugin(t, "affinity", tt.params)
			request := newRequest("req")
			p.(fwksched.Filter).Filter(context.Background(), request, tt.endpoints)
			_, ok := storedEstimates(t, p, request)
			assert.False(t, ok)
		})
	}
}

// A second Filter run for the same request, as in a second scheduling profile,
// adds its endpoints to the stored estimates. For an endpoint in both runs the
// later estimate is kept.
func TestFilterMergesTTFTEstimatesAcrossProfiles(t *testing.T) {
	p := factoryPlugin(t, "affinity", recordingParams)
	request := newRequest("req")
	filter := p.(fwksched.Filter)
	filter.Filter(context.Background(), request,
		[]fwksched.Endpoint{makeEndpoint("a", 90, -1, 500, -1), makeEndpoint("b", 10, -1, 50, -1)})
	filter.Filter(context.Background(), request,
		[]fwksched.Endpoint{makeEndpoint("c", 90, -1, 300, -1), makeEndpoint("a", 10, -1, 70, -1)})

	estimates, ok := storedEstimates(t, p, request)
	require.True(t, ok)
	require.Len(t, estimates, 3)
	assert.Equal(t, 70*time.Millisecond, estimates[endpointID("a")].ttft, "later run's estimate kept")
	assert.Equal(t, 50*time.Millisecond, estimates[endpointID("b")].ttft)
	assert.Equal(t, 300*time.Millisecond, estimates[endpointID("c")].ttft)
}

const testTargetModel = "model-a"

func ttftHistogram(t *testing.T, h *prometheus.HistogramVec, model string) *dto.Histogram {
	t.Helper()
	m := &dto.Metric{}
	require.NoError(t, h.WithLabelValues("affinity", PluginType, model).(prometheus.Histogram).Write(m))
	return m.GetHistogram()
}

// filterThenRespond runs Filter on a sticky endpoint "a" (500 ms) and a
// non-sticky "b" (50 ms), then ResponseBody with response from served.
func filterThenRespond(t *testing.T, p fwkplugin.Plugin, model string, served string, response *fwkrh.Response) {
	t.Helper()
	request := newRequest("req-" + model)
	request.TargetModel = model
	p.(fwksched.Filter).Filter(context.Background(), request,
		[]fwksched.Endpoint{makeEndpoint("a", 90, -1, 500, -1), makeEndpoint("b", 10, -1, 50, -1)})
	p.(fwkrh.ResponseBodyProcessor).ResponseBody(context.Background(), request, response,
		&fwkdl.EndpointMetadata{ID: endpointID(served)})
}

// ResponseBody records the served endpoint's estimate and the measured TTFT once,
// at a first chunk that carries a response, and nothing otherwise.
func TestResponseBodyRecordsTTFTAccuracy(t *testing.T) {
	tests := []struct {
		name     string
		served   string
		response *fwkrh.Response
		recorded bool
	}{
		{name: "first chunk of a stream", served: "a", response: &fwkrh.Response{StartOfStream: true}, recorded: true},
		{name: "single-chunk response", served: "b", recorded: true,
			response: &fwkrh.Response{StartOfStream: true, EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}},
		{name: "later chunk", served: "a", response: &fwkrh.Response{}},
		{name: "end of stream", served: "a",
			response: &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}},
		{name: "not observed", served: "a",
			response: &fwkrh.Response{StartOfStream: true, EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNotObserved}},
		{name: "error before first chunk", served: "a",
			response: &fwkrh.Response{StartOfStream: true, EndOfStream: true, TerminationCause: fwkrh.TerminationCauseError}},
		{name: "client disconnect before first chunk", served: "a",
			response: &fwkrh.Response{StartOfStream: true, EndOfStream: true, TerminationCause: fwkrh.TerminationCauseClientDisconnect}},
		{name: "served endpoint without estimate", served: "c", response: &fwkrh.Response{StartOfStream: true}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			resetMetrics()
			t.Cleanup(resetMetrics)
			p := factoryPlugin(t, "affinity", recordingParams)
			filterThenRespond(t, p, testTargetModel, tt.served, tt.response)

			estimated := ttftHistogram(t, estimatedTTFT, testTargetModel)
			actual := ttftHistogram(t, actualTTFT, testTargetModel)
			if !tt.recorded {
				assert.Zero(t, estimated.GetSampleCount())
				assert.Zero(t, actual.GetSampleCount())
				return
			}
			want := map[string]float64{"a": 0.5, "b": 0.05}[tt.served]
			assert.Equal(t, uint64(1), estimated.GetSampleCount())
			assert.InDelta(t, want, estimated.GetSampleSum(), 1e-9)
			assert.Equal(t, uint64(1), actual.GetSampleCount())
		})
	}
}

// A request the load gate did not compute TTFTs for records nothing.
func TestResponseBodySkipsRequestWithoutEstimates(t *testing.T) {
	resetMetrics()
	t.Cleanup(resetMetrics)
	p := factoryPlugin(t, "affinity", recordingParams)
	request := newRequest("req")
	request.TargetModel = testTargetModel
	p.(fwksched.Filter).Filter(context.Background(), request,
		[]fwksched.Endpoint{makeEndpoint("a", 10, -1, 500, -1), makeEndpoint("b", 10, -1, 50, -1)})
	p.(fwkrh.ResponseBodyProcessor).ResponseBody(context.Background(), request,
		&fwkrh.Response{StartOfStream: true}, &fwkdl.EndpointMetadata{ID: endpointID("a")})
	assert.Zero(t, ttftHistogram(t, estimatedTTFT, testTargetModel).GetSampleCount())
}

// The target model comes from the client, so the histograms bound it: past the
// cap, new names fold into one overflow series.
func TestResponseBodyBoundsTTFTModelLabel(t *testing.T) {
	const testCap = 3
	old := boundModelName
	boundModelName = metricsutil.NewBoundedLabel(testCap).Bound
	resetMetrics()
	t.Cleanup(func() {
		boundModelName = old
		resetMetrics()
	})

	p := factoryPlugin(t, "affinity", recordingParams)
	for i := range 10 {
		filterThenRespond(t, p, string(rune('a'+i)), "a", &fwkrh.Response{StartOfStream: true})
	}
	assert.Equal(t, testCap+1, testutil.CollectAndCount(estimatedTTFT), "cap series plus one overflow series")
}

// Under the request scopes the scheduler and the director apply, Filter's write
// of the estimates and ResponseBody's read of them are both allowed. Scope specs
// are cached by plugin name, so each case uses its own name.
func TestTTFTAccuracyUnderRequestScopes(t *testing.T) {
	logger := log.FromContext(context.Background())
	tests := []struct{ name, params string }{
		{name: "affinity-recording", params: recordingParams},
		{name: "affinity-paired-recording",
			params: `{"affinityThreshold": 0.8, "maxTTFTPenaltyMs": 100, "peakPrefillThroughput": 1000, "recordTTFTAccuracy": true, "p2pSourceProducerName": "p2p"}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			resetMetrics()
			t.Cleanup(resetMetrics)
			p := factoryPlugin(t, tt.name, tt.params)
			request := newRequest("req")
			request.TargetModel = testTargetModel
			endpoints := []fwksched.Endpoint{makeEndpoint("a", 90, -1, 500, -1), makeEndpoint("b", 10, -1, 50, -1)}

			scopedRequest, scopedEndpoints, violations := datalayer.ScopeInvocation(logger, "Filter", p, request, endpoints)
			p.(fwksched.Filter).Filter(context.Background(), scopedRequest, scopedEndpoints)
			require.NoError(t, violations.Write())

			responseRequest, _ := datalayer.ScopeRequest(logger, fwkrh.ResponseStreamingExtensionPoint, p, request)
			p.(fwkrh.ResponseBodyProcessor).ResponseBody(context.Background(), responseRequest,
				&fwkrh.Response{StartOfStream: true}, &fwkdl.EndpointMetadata{ID: endpointID("a")})

			m := &dto.Metric{}
			require.NoError(t, estimatedTTFT.WithLabelValues(tt.name, PluginType, testTargetModel).(prometheus.Histogram).Write(m))
			assert.Equal(t, uint64(1), m.GetHistogram().GetSampleCount())
		})
	}
}

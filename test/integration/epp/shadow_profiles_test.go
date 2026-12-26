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

package epp

import (
	"context"
	"encoding/json"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	crmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	fwkepp "github.com/llm-d/llm-d-router/test/framework/epp"
	eppharness "github.com/llm-d/llm-d-router/test/framework/epp/harness"
)

const (
	shadowTestProducerType = "shadow-test-producer"
	shadowTestObserverType = "shadow-test-observer"
	shadowTestProbeType    = "shadow-test-probe"
)

var (
	shadowPrimaryReqAttrKey = fwkplugin.NewDataKey("shadow-test-primary-req", shadowTestProducerType)
	shadowPrimaryEpAttrKey  = fwkplugin.NewDataKey("shadow-test-primary-ep", shadowTestProducerType)
)

type shadowStringAttr string

func (s shadowStringAttr) Clone() fwkdl.Cloneable { return s }

// shadowTestProducer seeds request and endpoint attributes before scheduling so
// shadow plugins can verify declared reads and read-only write suppression.
type shadowTestProducer struct {
	typedName fwkplugin.TypedName
}

var _ fwkrh.DataProducer = (*shadowTestProducer)(nil)

func (p *shadowTestProducer) TypedName() fwkplugin.TypedName { return p.typedName }

func (p *shadowTestProducer) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{
		shadowPrimaryReqAttrKey: shadowStringAttr(""),
		shadowPrimaryEpAttrKey:  shadowStringAttr(""),
	}
}

func (p *shadowTestProducer) Produce(_ context.Context, request *fwksched.InferenceRequest, pods []fwksched.Endpoint) error {
	request.PutAttribute(shadowPrimaryReqAttrKey, shadowStringAttr("primary"))
	for _, ep := range pods {
		ep.Put(shadowPrimaryEpAttrKey, shadowStringAttr("primary"))
	}
	return nil
}

// shadowTestProbe acts as both Filter and Scorer inside a shadow profile:
// it always prefers pod-1 (192.168.1.2) over pod-0 (192.168.1.1), reads
// primary-produced attributes, and attempts to write both declared and
// primary-owned attributes to verify read-only scope isolation.
type shadowTestProbe struct {
	typedName    fwkplugin.TypedName
	shadowReqKey fwkplugin.DataKey
	shadowEpKey  fwkplugin.DataKey

	filterCalls atomic.Int64
	scoreCalls  atomic.Int64

	mu                sync.Mutex
	sawPrimaryReqAttr bool
	sawPrimaryEpAttr  bool
	reqWritePersisted bool
	epWritePersisted  bool
}

func newShadowTestProbe(name string) *shadowTestProbe {
	return &shadowTestProbe{
		typedName:    fwkplugin.TypedName{Type: shadowTestProbeType, Name: name},
		shadowReqKey: fwkplugin.NewDataKey("shadow-test-shadow-req", shadowTestProbeType).WithNonEmptyProducerName(name),
		shadowEpKey:  fwkplugin.NewDataKey("shadow-test-shadow-ep", shadowTestProbeType).WithNonEmptyProducerName(name),
	}
}

func (p *shadowTestProbe) TypedName() fwkplugin.TypedName { return p.typedName }

func (p *shadowTestProbe) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{
		Optional: map[fwkplugin.DataKey]any{
			shadowPrimaryReqAttrKey: shadowStringAttr(""),
			shadowPrimaryEpAttrKey:  shadowStringAttr(""),
		},
	}
}

func (p *shadowTestProbe) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{
		p.shadowReqKey: shadowStringAttr(""),
		p.shadowEpKey:  shadowStringAttr(""),
	}
}

func (p *shadowTestProbe) Filter(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	p.filterCalls.Add(1)
	_, span := tracing.Tracer("shadow-probe-test").Start(ctx, "shadow-probe-internal")
	span.End()

	reqVal, reqOK := request.GetAttribute(shadowPrimaryReqAttrKey)
	request.PutAttribute(p.shadowReqKey, shadowStringAttr("shadow-written"))
	_, reqShadowLeaked := request.GetAttribute(p.shadowReqKey)
	request.PutAttribute(shadowPrimaryReqAttrKey, shadowStringAttr("shadow-overwritten"))

	sawEp := len(endpoints) > 0
	var epShadowLeaked bool
	var kept []fwksched.Endpoint
	for _, ep := range endpoints {
		epVal, epOK := ep.Get(shadowPrimaryEpAttrKey)
		if !epOK || epVal != shadowStringAttr("primary") {
			sawEp = false
		}
		ep.Put(p.shadowEpKey, shadowStringAttr("shadow-written"))
		if _, leaked := ep.Get(p.shadowEpKey); leaked {
			epShadowLeaked = true
		}
		ep.Put(shadowPrimaryEpAttrKey, shadowStringAttr("shadow-overwritten"))

		// Eliminate pod-0 so shadow routing diverges from primary and exercises filter elimination.
		if ep.GetMetadata().Address != "192.168.1.1" {
			kept = append(kept, ep)
		}
	}

	p.mu.Lock()
	p.sawPrimaryReqAttr = reqOK && reqVal == shadowStringAttr("primary")
	p.sawPrimaryEpAttr = sawEp
	p.reqWritePersisted = p.reqWritePersisted || reqShadowLeaked
	p.epWritePersisted = p.epWritePersisted || epShadowLeaked
	p.mu.Unlock()

	return kept
}

func (p *shadowTestProbe) Score(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	p.scoreCalls.Add(1)
	scores := make(map[fwksched.Endpoint]float64, len(endpoints))
	for _, ep := range endpoints {
		if ep.GetMetadata().Address == "192.168.1.2" {
			scores[ep] = 1.0
		} else {
			scores[ep] = 0.0
		}
	}
	return scores
}

func (p *shadowTestProbe) Category() fwksched.ScorerCategory {
	return fwksched.Affinity
}

// shadowTestObserver runs in PreRequest (after primary and shadow scheduling) to
// verify production request and endpoint attributes were never mutated by shadow runs.
type shadowTestObserver struct {
	typedName fwkplugin.TypedName
	mu        sync.Mutex
	calls     int
	reqAttr   any
	epAttr    fwkdl.Cloneable
	leakedEp  bool
	probeKeys []fwkplugin.DataKey
}

var _ fwkrh.PreRequest = (*shadowTestObserver)(nil)

func (o *shadowTestObserver) TypedName() fwkplugin.TypedName { return o.typedName }

func (o *shadowTestObserver) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{
		Optional: map[fwkplugin.DataKey]any{
			shadowPrimaryReqAttrKey: shadowStringAttr(""),
			shadowPrimaryEpAttrKey:  shadowStringAttr(""),
		},
	}
}

func (o *shadowTestObserver) PreRequest(_ context.Context, request *fwksched.InferenceRequest, schedulingResult *fwksched.SchedulingResult) error {
	reqVal, _ := request.GetAttribute(shadowPrimaryReqAttrKey)

	var epVal fwkdl.Cloneable
	var leaked bool
	if primary := schedulingResult.ProfileResults[schedulingResult.PrimaryProfileName]; primary != nil && len(primary.TargetEndpoints) > 0 {
		target := primary.TargetEndpoints[0]
		epVal, _ = target.Get(shadowPrimaryEpAttrKey)
		for _, k := range o.probeKeys {
			if _, ok := target.Get(k); ok {
				leaked = true
			}
		}
	}

	o.mu.Lock()
	o.calls++
	o.reqAttr = reqVal
	o.epAttr = epVal
	o.leakedEp = o.leakedEp || leaked
	o.mu.Unlock()
	return nil
}

func gatheredHistogramCount(t *testing.T, name string, labels map[string]string) uint64 {
	t.Helper()
	families, err := crmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, family := range families {
		if family.GetName() != name {
			continue
		}
	series:
		for _, m := range family.GetMetric() {
			got := make(map[string]string, len(m.GetLabel()))
			for _, l := range m.GetLabel() {
				got[l.GetName()] = l.GetValue()
			}
			for k, v := range labels {
				if got[k] != v {
					continue series
				}
			}
			if h := m.GetHistogram(); h != nil {
				return h.GetSampleCount()
			}
		}
	}
	return 0
}

func TestShadowProfiles_EndToEnd(t *testing.T) {
	// Shadow evaluation runs only at VERBOSE verbosity.
	eppharness.SetLogVerbosity(t, logutil.VERBOSE)

	const trustedCallerSecret = "0123456789abcdef0123456789abcdef-shadow-test-key"
	secretFile := filepath.Join(t.TempDir(), "trusted-caller-secret")
	require.NoError(t, os.WriteFile(secretFile, []byte(trustedCallerSecret+"\n"), 0o600))
	signer, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte(trustedCallerSecret)}, 60*time.Second)
	require.NoError(t, err)

	fwkplugin.Register(shadowTestProducerType, fwkplugin.StabilityAlpha, func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &shadowTestProducer{typedName: fwkplugin.TypedName{Type: shadowTestProducerType, Name: name}}, nil
	})
	fwkplugin.Register(shadowTestObserverType, fwkplugin.StabilityAlpha, func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &shadowTestObserver{typedName: fwkplugin.TypedName{Type: shadowTestObserverType, Name: name}}, nil
	})
	fwkplugin.Register(shadowTestProbeType, fwkplugin.StabilityAlpha, func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return newShadowTestProbe(name), nil
	})
	t.Cleanup(func() {
		for _, pluginType := range []string{shadowTestProducerType, shadowTestObserverType, shadowTestProbeType} {
			delete(fwkplugin.Registry, pluginType)
			delete(fwkplugin.RegistryMetadata, pluginType)
		}
	})

	configText := `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
  - shadowProfiles
plugins:
  - type: passthrough-parser
  - type: mock-metrics-source
  - type: core-metrics-extractor
  - type: utilization-detector
    parameters:
      metricsStalenessThreshold: 1h
  - type: queue-scorer
  - type: max-score-picker
  - type: shadow-test-producer
  - type: shadow-test-observer
  - name: sampled-probe
    type: shadow-test-probe
  - name: header-probe
    type: shadow-test-probe
  - name: disabled-probe
    type: shadow-test-probe
requestHandler:
  parsers:
    - pluginRef: passthrough-parser
  trustedCallerAuth:
    secretFile: ` + secretFile + `
dataLayer:
  injectDefaults: false
  sources:
    - pluginRef: mock-metrics-source
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: queue-scorer
      - pluginRef: max-score-picker
shadowProfiles:
  - name: shadow-sampled
    targetProfile: default
    sampleRate: 1.0
    plugins:
      - pluginRef: sampled-probe
  - name: shadow-header
    targetProfile: default
    sampleRate: 0.0
    headerTrigger: X-EPP-Shadow-Profile
    plugins:
      - pluginRef: header-probe
  - name: shadow-disabled
    targetProfile: default
    sampleRate: 0.0
    plugins:
      - pluginRef: disabled-probe
flowControl:
  saturationDetector:
    pluginRef: utilization-detector
`

	h := eppharness.NewTestHarness(
		t.Context(),
		t,
		eppharness.WithStandardMode(),
		eppharness.WithConfigText(configText),
		eppharness.WithTracing(),
		eppharness.WithEmitEndpointScores(),
	).WithBaseResources()

	// pod-0 (192.168.1.1) has queue=0; pod-1 (192.168.1.2) has queue=4.
	// Primary queue-scorer deterministically prefers pod-0, while shadow probes prefer pod-1.
	pods := []eppharness.PodState{
		eppharness.P(0, 0, 0.1, modelMyModelTarget),
		eppharness.P(1, 4, 0.5, modelMyModelTarget),
	}
	h.WithPods(pods).WaitForSync(len(pods), modelMyModel).WaitForMetricsDelivery()

	sampledProbe, ok := h.Runner.PluginHandle.Plugin("sampled-probe").(*shadowTestProbe)
	require.True(t, ok)
	headerProbe, ok := h.Runner.PluginHandle.Plugin("header-probe").(*shadowTestProbe)
	require.True(t, ok)
	disabledProbe, ok := h.Runner.PluginHandle.Plugin("disabled-probe").(*shadowTestProbe)
	require.True(t, ok)
	observer, ok := h.Runner.PluginHandle.Plugin(shadowTestObserverType).(*shadowTestObserver)
	require.True(t, ok)
	observer.probeKeys = []fwkplugin.DataKey{
		sampledProbe.shadowEpKey,
		headerProbe.shadowEpKey,
		disabledProbe.shadowEpKey,
	}

	const primaryEndpoint = "192.168.1.1:8000"
	const shadowEndpoint = "192.168.1.2:8000"
	const testBody = "shadow-profile-test-body"

	sendRequest := func(t *testing.T, reqID string, extraHeaders map[string]string) {
		t.Helper()
		headers := map[string]string{
			metadata.ObjectiveKey:        modelMyModel,
			metadata.ModelNameRewriteKey: modelMyModelTarget,
			reqcommon.RequestIDHeaderKey: reqID,
		}
		for k, v := range extraHeaders {
			headers[k] = v
		}
		reqs := fwkepp.ReqRaw(headers, testBody)
		reqs = append(reqs, ReqResponseOnly(map[string]string{":status": "200"}, "ok")...)

		client, err := extProcPb.NewExternalProcessorClient(h.GRPCConn()).Process(t.Context())
		require.NoError(t, err)
		defer func() { _ = client.CloseSend() }()

		responses, err := fwkepp.StreamedRequest(t, client, reqs, 4)
		require.NoError(t, err)
		require.Len(t, responses, 4)

		envoyLb := responses[0].DynamicMetadata.GetFields()[metadata.DestinationEndpointNamespace].GetStructValue()
		require.NotNil(t, envoyLb)
		assert.Equal(t, primaryEndpoint, envoyLb.Fields[metadata.DestinationEndpointKey].GetStringValue(),
			"primary routing must remain invariant regardless of shadow selection")

		scores := envoyLb.Fields[metadata.DestinationEndpointScoresKey].GetStructValue()
		require.NotNil(t, scores)
		assert.Greater(t,
			scores.Fields[primaryEndpoint].GetNumberValue(),
			scores.Fields[shadowEndpoint].GetNumberValue(),
			"primary endpoint scores metadata must not be polluted by shadow scoring")
	}

	trustedHeaderProof := signer.SignRoutingHeaders("", url.Values{
		"x-epp-shadow-profile": {"  shadow-header  "},
	}.Encode(), []byte(testBody))
	trustedOtherProof := signer.SignRoutingHeaders("", url.Values{
		"x-epp-shadow-profile": {"other-shadow"},
	}.Encode(), []byte(testBody))

	cases := []struct {
		name              string
		headers           map[string]string
		wantSampledDelta  int64
		wantHeaderDelta   int64
		wantDisabledDelta int64
	}{
		{
			name:             "sample_rate_only",
			wantSampledDelta: 1,
		},
		{
			name:             "untrusted_header_trigger_stripped",
			headers:          map[string]string{"X-EPP-Shadow-Profile": "shadow-header"},
			wantSampledDelta: 1,
			wantHeaderDelta:  0,
		},
		{
			name: "trusted_header_trigger_mixed_case_and_whitespace",
			headers: map[string]string{
				"X-EPP-Shadow-Profile":                "  shadow-header  ",
				reqcommon.TrustedRoutingAuthHeaderKey: trustedHeaderProof,
			},
			wantSampledDelta: 1,
			wantHeaderDelta:  1,
		},
		{
			name: "trusted_header_trigger_non_matching_value",
			headers: map[string]string{
				"X-EPP-Shadow-Profile":                "other-shadow",
				reqcommon.TrustedRoutingAuthHeaderKey: trustedOtherProof,
			},
			wantSampledDelta: 1,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			beforeSampledFilter := sampledProbe.filterCalls.Load()
			beforeSampledScore := sampledProbe.scoreCalls.Load()
			beforeHeaderFilter := headerProbe.filterCalls.Load()
			beforeHeaderScore := headerProbe.scoreCalls.Load()
			beforeDisabledFilter := disabledProbe.filterCalls.Load()

			sendRequest(t, tc.name, tc.headers)

			assert.Equal(t, tc.wantSampledDelta, sampledProbe.filterCalls.Load()-beforeSampledFilter)
			assert.Equal(t, tc.wantSampledDelta, sampledProbe.scoreCalls.Load()-beforeSampledScore)
			assert.Equal(t, tc.wantHeaderDelta, headerProbe.filterCalls.Load()-beforeHeaderFilter)
			assert.Equal(t, tc.wantHeaderDelta, headerProbe.scoreCalls.Load()-beforeHeaderScore)
			assert.Equal(t, tc.wantDisabledDelta, disabledProbe.filterCalls.Load()-beforeDisabledFilter)
		})
	}

	// Verify read-only attribute isolation across the full pipeline.
	sampledProbe.mu.Lock()
	assert.True(t, sampledProbe.sawPrimaryReqAttr, "shadow plugin must read declared primary request attribute")
	assert.True(t, sampledProbe.sawPrimaryEpAttr, "shadow plugin must read declared primary endpoint attribute")
	assert.False(t, sampledProbe.reqWritePersisted, "shadow plugin writes to request attributes must be dropped")
	assert.False(t, sampledProbe.epWritePersisted, "shadow plugin writes to endpoint attributes must be dropped")
	sampledProbe.mu.Unlock()

	headerProbe.mu.Lock()
	assert.True(t, headerProbe.sawPrimaryReqAttr)
	assert.True(t, headerProbe.sawPrimaryEpAttr)
	assert.False(t, headerProbe.reqWritePersisted)
	assert.False(t, headerProbe.epWritePersisted)
	headerProbe.mu.Unlock()

	observer.mu.Lock()
	assert.Equal(t, len(cases), observer.calls)
	assert.Equal(t, shadowStringAttr("primary"), observer.reqAttr, "primary request attribute must survive shadow execution intact")
	assert.Equal(t, shadowStringAttr("primary"), observer.epAttr, "primary endpoint attribute must survive shadow execution intact")
	assert.False(t, observer.leakedEp, "shadow-written endpoint attributes must not leak to PreRequest")
	observer.mu.Unlock()

	// Verify shadow execution does not pollute primary scheduler metrics or traces.
	for _, pluginName := range []string{"sampled-probe", "header-probe", "disabled-probe"} {
		assert.Zero(t, gatheredValue(t, "llm_d_epp_scheduler_filter_eliminated_total", map[string]string{
			"plugin_name": pluginName,
		}), "shadow filter %s must not record primary filter-eliminated metrics", pluginName)
		assert.Zero(t, gatheredHistogramCount(t, "llm_d_epp_plugin_duration_seconds", map[string]string{
			"plugin_name": pluginName,
		}), "shadow plugin %s must not record primary plugin-duration metrics", pluginName)
		assert.Zero(t, gatheredValue(t, "llm_d_epp_plugin_data_scope_violations_total", map[string]string{
			"plugin_name": pluginName,
		}), "shadow plugin %s read-only writes must not record scope-violation metrics", pluginName)
	}
	assert.Equal(t, uint64(len(cases)), gatheredHistogramCount(t, "llm_d_epp_plugin_duration_seconds", map[string]string{
		"plugin_name": "queue-scorer",
	}), "primary scorer should record plugin-duration metrics once per request")

	spans := h.GetSpans()
	require.NotEmpty(t, spans)
	for _, span := range spans {
		assert.NotContains(t, span.Name, "shadow")
		for _, attr := range span.Attributes {
			val := attr.Value.AsString()
			assert.False(t,
				strings.Contains(val, "sampled-probe") || strings.Contains(val, "header-probe") || strings.Contains(val, "disabled-probe"),
				"shadow plugin name %q leaked into trace span %q", val, span.Name)
		}
	}
}

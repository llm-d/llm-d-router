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

package engine

import (
	"context"
	"encoding/json"
	"maps"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// bodylessTestParameters configures the plugins that do not build without
// parameters, including those without a request hook, because the hooks are
// known only from the built plugin. It also turns on settings that make a
// plugin read the request body, and turns off the latency predictor call of
// predicted-latency-producer. Parameters reference another plugin by its type.
var bodylessTestParameters = map[string]string{
	"attributes-producer":               `{"attributeKeys": ["model"]}`,
	"context-length-aware":              `{"enableFiltering": true, "includeMaxOutputTokens": true}`,
	"cross-band-fairness-policy":        `{"activationThreshold": 0.5}`,
	"disagg-profile-handler":            `{"deciders": {"prefill": "prefix-based-pd-decider", "encode": "always-disagg-multimodal-decider"}}`,
	"disaggregatedset-rollout-screener": `{"revisionGating": {"mode": "disabled"}}`,
	"dns-peer-discovery":                `{"hostname": "epp-peers.default.svc", "port": "9000"}`,
	"endpoint-attribute-filter":         `{"attributeKey": "WaitingQueueSize", "algorithm": {"type": "threshold", "threshold": {"operator": "LessThan", "value": 10}}}`,
	"endpoint-attribute-scorer":         `{"attributeKey": "WaitingQueueSize", "algorithm": {"type": "linear_lower_is_better"}}`,
	"endpoint-attribute-weight-scorer":  `{"attributeKey": "model", "producer": "attributes-producer", "weights": {"llama": 1}}`,
	"endpoint-header-stamper":           `{"stamps": [{"attributeKey": "model", "headerName": "x-llm-d-model"}]}`,
	"endpointslice-discovery":           `{"namespace": "default", "selector": "app=llama"}`,
	"file-discovery":                    `{"path": "endpoints.yaml"}`,
	"header-label-affinity-scorer":      `{"headerName": "x-preferred-zone", "labelKey": "topology.kubernetes.io/zone"}`,
	"inflight-load-producer":            `{"addEstimatedOutputTokens": true, "kvGrowthMaxOutputTokens": 1024, "kvEventsSourceRef": "kv-events-source"}`,
	"k8s-notification-source":           `{"version": "v1", "kind": "Pod"}`,
	"k8s-peer-discovery":                `{"namespace": "default", "selector": "app=epp", "port": "9000"}`,
	"kv-compat-filter":                  `{"decider": "kv-compat-pd-decider"}`,
	"kv-compat-pd-decider":              `{"decider": "always-disagg-pd-decider"}`,
	"label-producer":                    `{"labels": [{"label": "topology.kubernetes.io/zone", "attributeKey": "zone"}]}`,
	"load-snapshot-source":              `{"socketPort": 5557}`,
	"lora-residency-scorer":             `{"baseModels": ["llama"]}`,
	"max-saturation-detector":           `{"detectors": ["utilization-detector"]}`,
	"multicluster-file-discovery":       `{"path": "endpoints.yaml"}`,
	"nixl-health-pd-decider":            `{"decider": "always-disagg-pd-decider"}`,
	"p2p-syncer":                        `{"port": "9000"}`,
	"predicted-latency-producer":        `{"predictInProduce": false}`,
	"precise-prefix-cache-producer":     `{"kvEventsSourceRef": "kv-events-source"}`,
	"prefix-based-pd-decider":           `{"nonCachedTokens": 512}`,
	"prefix-cache-aware-admitter":       `{"saturationDetectorRef": "concurrency-detector", "shedThreshold": 0.8, "minHitRatio": 0.5}`,
	"priority-holdback-policy":          `{"minCeiling": 0.5}`,
	"qos-contract":                      `{"classes": [{"name": "standard", "priority": 0}], "defaultTeam": {"class": "standard", "maxOutputTokens": 1024, "dailyTokens": 100000}}`,
	"request-attribute-reporter":        `{"attributes": [{"key": {"namespace": "envoy.lb", "name": "tokens"}, "expression": "usage.total_tokens"}]}`,
	"request-header-copy-handler":       `{"headers": ["x-preferred-zone"]}`,
	"retry-avoidance-filter":            `{"sources": [{"header": "x-retry-id"}]}`,
	"selective-kv-policy":               `{"loadPolicy": "disable"}`,
	"session-id-producer":               `{"headerName": "x-session-id"}`,
	"shared-cpu-events-source":          `{"podDiscoveryConfig": {"podLabelSelector": "cache=blue", "socketPort": 15557}, "modelName": "llama", "chunkSizeTokens": 256}`,
	"utilization-filter":                `{"conditions": [{"metric": "waiting-queue", "maxValue": 10}]}`,
}

// inTreeHandle builds a plugin, named after its type, when it is looked up.
type inTreeHandle struct {
	fwkplugin.Handle
	t *testing.T
}

func (h inTreeHandle) Plugin(name string) fwkplugin.Plugin {
	if plugin := h.Handle.Plugin(name); plugin != nil {
		return plugin
	}
	factory, ok := fwkplugin.Registry[name]
	if !ok {
		return nil
	}
	plugin, err := factory(name, fwkplugin.StrictDecoder(json.RawMessage(bodylessTestParameters[name])), h)
	require.NoError(h.t, err, "bodylessTestParameters needs parameters that build %q", name)
	h.AddPlugin(name, plugin)
	return plugin
}

// TestInTreePluginsHandleBodylessRequest runs every in-tree plugin on the
// request of a WebSocket upgrade, whose body has only Model set: once for an
// upgrade that is dispatched, and once for one that the director abandons.
func TestInTreePluginsHandleBodylessRequest(t *testing.T) {
	// k8s-peer-discovery rejects a namespace parameter that differs from NAMESPACE.
	t.Setenv("NAMESPACE", "default")
	// predicted-latency-producer sends requests to its servers when it is built,
	// whatever predictInProduce is.
	predictor := httptest.NewServer(http.NotFoundHandler())
	t.Cleanup(predictor.Close)
	t.Setenv("TRAINING_SERVER_URL", predictor.URL)
	t.Setenv("PREDICTION_SERVER_URL", predictor.URL)
	pluginTypes := slices.Sorted(maps.Keys(snapshotInTreeRegistryMetadata(t)))
	require.Subset(t, pluginTypes, slices.Collect(maps.Keys(bodylessTestParameters)))

	for _, pluginType := range pluginTypes {
		t.Run(strings.ReplaceAll(pluginType, "-", "_"), func(t *testing.T) {
			for name, abandoned := range map[string]bool{"dispatched": false, "abandoned": true} {
				t.Run(name, func(t *testing.T) {
					handle := inTreeHandle{
						Handle: fwkplugin.NewEppHandle(t.Context(), nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry())),
						t:      t,
					}
					plugin := handle.Plugin(pluginType)

					var err error
					require.NotPanics(t, func() { err = runRequestHooks(t.Context(), plugin, abandoned) })
					require.NoError(t, err)
				})
			}
		})
	}
}

// runRequestHooks passes an upgrade request to the hooks that plugin
// implements, in the order a routed upgrade reaches them, and returns the first
// error. With abandoned it calls RequestAbandoned before ResponseBody, as the
// director does for an upgrade that fails before prepareRequest completes.
func runRequestHooks(ctx context.Context, plugin fwkplugin.Plugin, abandoned bool) error {
	request := &fwksched.InferenceRequest{
		RequestID:   "request-1",
		TargetModel: "llama",
		Body:        &fwkrequest.InferenceRequestBody{Model: "llama"},
		// A P/D route: on others disagg-profile-handler skips its prefill decider.
		Headers:           map[string]string{":method": "GET", ":path": "/v1/responses?model=llama", "upgrade": "websocket", "connection": "Upgrade"},
		ReceivedTimestamp: time.Now(),
	}
	// With one endpoint, some filters return before they read the request.
	endpoints := []fwksched.Endpoint{newBodylessTestEndpoint("llama-0"), newBodylessTestEndpoint("llama-1")}
	results := map[string]*fwksched.ProfileRunResult{"decode": {TargetEndpoints: endpoints[:1]}}

	if p, ok := plugin.(fwkrh.RequestHeaderProcessor); ok {
		if err := p.RequestHeader(ctx, request); err != nil {
			return err
		}
	}
	if p, ok := plugin.(fwkrh.DataProducer); ok {
		if err := p.Produce(ctx, request, endpoints); err != nil {
			return err
		}
	}
	if p, ok := plugin.(fwkrh.Screener); ok {
		p.Screen(ctx, request, endpoints)
	}
	if p, ok := plugin.(fwkrh.Admitter); ok {
		if err := p.Admit(ctx, request, endpoints); err != nil {
			return err
		}
	}
	if p, ok := plugin.(fwksched.ProfileHandler); ok {
		// Pick returns the profiles to run and does not call them.
		p.Pick(ctx, request, map[string]fwksched.SchedulerProfile{"decode": nil, "prefill": nil, "encode": nil}, results)
		if _, err := p.ProcessResults(ctx, request, results); err != nil {
			return err
		}
	}
	if p, ok := plugin.(fwksched.Filter); ok {
		p.Filter(ctx, request, endpoints)
	}
	if p, ok := plugin.(fwksched.Scorer); ok {
		p.Score(ctx, request, endpoints)
	}
	if p, ok := plugin.(fwkrh.PreRequest); ok {
		if err := p.PreRequest(ctx, request, &fwksched.SchedulingResult{PrimaryProfileName: "decode", ProfileResults: results}); err != nil {
			return err
		}
	}
	if p, ok := plugin.(fwkrh.RequestAbandoned); ok && abandoned {
		p.RequestAbandoned(ctx, request)
	}
	if p, ok := plugin.(fwkrh.ResponseBodyProcessor); ok {
		p.ResponseBody(ctx, request, &fwkrh.Response{
			RequestID:        request.RequestID,
			EndOfStream:      true,
			TerminationCause: fwkrh.TerminationCauseNotObserved,
		}, endpoints[0].GetMetadata())
	}
	return nil
}

func newBodylessTestEndpoint(name string) fwksched.Endpoint {
	return fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:      types.NamespacedName{Namespace: "default", Name: name},
		Address: "10.0.0.1",
		Port:    "8000",
	}, fwkdl.NewMetrics(), nil)
}

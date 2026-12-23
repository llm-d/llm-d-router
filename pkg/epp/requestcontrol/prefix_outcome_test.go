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

package requestcontrol

import (
	"encoding/json"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/p2psource"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/prefixcacheaffinity"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/queuedepth"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
)

func TestPrefixOutcome(t *testing.T) {
	for _, tt := range []struct {
		name, reason, recovery, part string
		useP2P, filterPeer           bool
	}{
		{"filtered_pull", "filtered:role", "pulled", "pulled", true, true},
		{"affinity_pull", "not_picked:no_match", "pulled", "pulled", true, false},
		{"affinity_without_p2p", "not_picked:no_match", "none", "lost", false, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ctx := t.Context()
			name := "outcome-" + tt.name
			handle := fwkplugin.NewEppHandle(ctx, nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
			p, err := approximateprefix.ApproxPrefixCacheFactory(name, nil, handle)
			require.NoError(t, err)
			peer := p2psource.New("outcome-peer", p2psource.Config{PrefixMatchInfoProducerName: name})
			hooks := []fwkrh.PreRequest{p.(fwkrh.PreRequest)}
			if tt.useP2P {
				// A decision for a different index must not mask the pull.
				other := p2psource.New("other-peer", p2psource.Config{PrefixMatchInfoProducerName: "other-prefix"})
				hooks = append(hooks, peer, other)
			}
			dir := Director{requestControlPlugins: *NewConfig().WithPreRequestPlugins(hooks...)}
			req := &fwksched.InferenceRequest{RequestID: "pull", Body: &fwkrequest.InferenceRequestBody{
				Payload: fwkrequest.PayloadMap{}, TokenizedRequest: fwkrequest.NewTokenizedRequest([][]uint32{make([]uint32, 256)}),
			}}
			a, b := fwkdl.ID{Name: "a"}, fwkdl.ID{Name: "b"}
			chosen := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
				ID: a, Address: "10.0.0.1", Port: "8000", Labels: map[string]string{"role": "prefill"},
			}, &fwkdl.Metrics{UpdateTime: time.Unix(1, 0)}, nil)
			source := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
				ID: b, Address: "10.0.0.2", Port: "8000",
			}, &fwkdl.Metrics{UpdateTime: time.Unix(1, 0), WaitingQueueSize: 1}, nil)
			key := attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(name)
			chosen.Put(key, attrprefix.NewPrefixCacheMatchInfo(1, 4, 64))
			source.Put(key, attrprefix.NewPrefixCacheMatchInfo(3, 4, 64))
			state := p.(interface{ PluginState() *fwkplugin.PluginState }).PluginState()
			state.Write(req.RequestID, fwkplugin.StateKey(name), &approximateprefix.SchedulingContextState{
				BlockSize: 64, BestAvailableCachedTokens: 192,
				PredictedCachedTokens: map[approximateprefix.ServerID]int{approximateprefix.ServerID(a): 64, approximateprefix.ServerID(b): 192},
			})
			candidates := []fwksched.Endpoint{chosen, source}
			if tt.useP2P {
				require.NoError(t, peer.Produce(ctx, req, candidates))
			}
			affinity, err := prefixcacheaffinity.Factory("warm", fwkplugin.StrictDecoder(json.RawMessage(`{"prefixMatchInfoProducerName":"`+name+`","maxTTFTPenaltyMs":0}`)), nil)
			require.NoError(t, err)
			filters := []fwksched.Filter{affinity.(fwksched.Filter)}
			if tt.filterPeer {
				role, err := bylabel.NewSelector("role", &metav1.LabelSelector{MatchLabels: map[string]string{"role": "prefill"}})
				require.NoError(t, err)
				filters = append(filters, role)
			}
			profile := scheduling.NewSchedulerProfile().WithName("prefill-a").WithFilters(filters...).
				WithScorers(scheduling.NewWeightedScorer(queuedepth.NewQueueScorer(), 1)).WithPicker(maxscore.NewMaxScorePicker(1))
			prefill, err := profile.Run(ctx, req, candidates)
			require.NoError(t, err)
			result := &fwksched.SchedulingResult{
				PrimaryProfileName: "decode", PrefillProfileName: "prefill-a",
				ProfileResults: map[string]*fwksched.ProfileRunResult{"decode": {TargetEndpoints: []fwksched.Endpoint{source}}, "prefill-a": prefill},
			}
			require.NoError(t, dir.runPreRequestPlugins(ctx, &RequestContext{SchedulingRequest: req}, result))
			families, err := ctrlmetrics.Registry.Gather()
			require.NoError(t, err)
			got := map[string]float64{}
			for _, family := range families {
				switch family.GetName() {
				case "llm_d_epp_prefix_cache_outcome_requests_total", "llm_d_epp_prefix_cache_outcome_tokens_total":
				default:
					continue
				}
				for _, metric := range family.GetMetric() {
					labels := map[string]string{}
					for _, label := range metric.GetLabel() {
						labels[label.GetName()] = label.GetValue()
					}
					if labels["plugin_name"] != name {
						continue
					}
					part := labels["part"]
					delete(labels, "part")
					require.Equal(t, map[string]string{
						"plugin_name": name, "endpoint_role": "prefill", "outcome": "missed_best",
						"reason": tt.reason, "recovery": tt.recovery,
					}, labels)
					got[part] += metric.GetCounter().GetValue()
				}
			}
			require.Equal(t, map[string]float64{"": 1, "hit": 64, tt.part: 128, "uncached": 64}, got)
		})
	}
}

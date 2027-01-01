//go:build invariants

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

package proxy

import (
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/disagg"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

// TestRequiredPrefillDispatch follows an admitted request through the scheduler,
// the in-flight counters and the sidecar. Only the outbound handlers are stubs.
func TestRequiredPrefillDispatch(t *testing.T) {
	const decode = "decode"
	const prefill = fwksched.DefaultPrefillProfile
	for _, tt := range []struct {
		name, connector, body string
	}{
		{"nixlv2_single", constants.KVConnectorNIXLV2, `{"model":"m","prompt":"a"}`},
		{"nixlv2_batch", constants.KVConnectorNIXLV2, `{"model":"m","prompt":["a","b"]}`},
		{"mooncake_single", constants.KVConnectorMooncake, `{"model":"m","prompt":"a"}`},
		{"mooncake_batch", constants.KVConnectorMooncake, `{"model":"m","prompt":["a","b"]}`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			spans := recordSpans(t)
			ctx := t.Context()
			handler := disagg.NewDisaggProfileHandler(decode, prefill, "", &disagg.AlwaysDisaggPDDecider{}, nil)
			profiles := map[string]fwksched.SchedulerProfile{
				decode: scheduling.NewSchedulerProfile().WithFilters(bylabel.NewDecodeRole()).
					WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints)),
				prefill: scheduling.NewSchedulerProfile().WithFilters(bylabel.NewPrefillRole()).
					WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints)),
			}
			scheduler := scheduling.NewSchedulerWithConfig(scheduling.NewSchedulerConfig(handler, profiles))
			endpoint := func(role, address string) fwksched.Endpoint {
				return fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
					ID:      k8stypes.NamespacedName{Namespace: "default", Name: role},
					Address: address, Port: "8000", Labels: map[string]string{bylabel.RoleLabel: role},
				}, &fwkdl.Metrics{}, fwkdl.NewAttributes())
			}
			p := endpoint(bylabel.RolePrefill, "10.0.0.5")
			d := endpoint(bylabel.RoleDecode, "10.0.0.6")
			var payload fwkrequest.PayloadMap
			require.NoError(t, json.Unmarshal([]byte(tt.body), &payload))
			var body fwkrequest.CompletionsRequest
			require.NoError(t, json.Unmarshal([]byte(tt.body), &body))
			req := &fwksched.InferenceRequest{
				RequestID: t.Name(), TargetModel: "m", Headers: map[string]string{":path": reqcommon.PathCompletions},
				Body: &fwkrequest.InferenceRequestBody{Completions: &body, Payload: payload},
			}
			result, err := scheduler.Schedule(ctx, req, []fwksched.Endpoint{p, d})
			require.NoError(t, err)
			require.NoError(t, handler.PreRequest(ctx, req, result))
			target := req.Headers[routing.PrefillEndpointHeader]
			require.Equal(t, net.JoinHostPort(p.GetMetadata().Address, p.GetMetadata().Port), target)
			handle := plugin.NewEppHandle(ctx, nil, plugin.WithMetricsRecorder(prometheus.NewRegistry()))
			producer, err := inflightload.InFlightLoadProducerFactory(t.Name(), json.NewDecoder(strings.NewReader("{}")), handle)
			require.NoError(t, err)
			load := producer.(*inflightload.InFlightLoadProducer)
			require.NoError(t, load.PreRequest(ctx, req, result))

			server := NewProxy(Config{Port: "8000", KVConnector: tt.connector})
			server.allowlistValidator = &AllowlistValidator{}
			var destinations []string
			server.handlePDConnector = func(_ http.ResponseWriter, _ *http.Request, host string, _ p2pRouting, _ reqcommon.APIType) {
				destinations = append(destinations, host)
			}
			decodeOnly := 0
			server.decoderProxy = http.HandlerFunc(func(http.ResponseWriter, *http.Request) { decodeOnly++ })
			wire := httptest.NewRequest(http.MethodPost, reqcommon.PathCompletions, strings.NewReader(tt.body))
			wire.Header.Set(routing.PrefillEndpointHeader, target)
			server.disaggregatedPrefillHandler(reqcommon.APITypeCompletions)(httptest.NewRecorder(), wire)

			tree := newSpanTree(t, spans.Ended())
			epp := tree.span(t, "prepare_disaggregation")
			proxy := tree.span(t, "forward_request")
			require.Contains(t, epp.Attributes(), semconv.LLMDEPPPDDisaggregationUsed(true))
			require.Contains(t, proxy.Attributes(), semconv.LLMDPDProxyDisaggregationUsed(len(destinations) > 0))
			charged, _ := load.LocalInFlightLoad(p.GetMetadata().ID.String())
			req.SchedulingResult = result
			load.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
			load.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
			afterP, _ := load.LocalInFlightLoad(p.GetMetadata().ID.String())
			afterD, _ := load.LocalInFlightLoad(d.GetMetadata().ID.String())
			t.Logf("prefill selected=%s charged=%d dispatched=%v decode_only=%d final=[%d %d]", target, charged, destinations, decodeOnly, afterP, afterD)
			require.Zero(t, afterP)
			require.Zero(t, afterD)
			require.Equal(t, int64(1), charged)
			require.Zero(t, decodeOnly, "mandatory prefill bypassed")
			require.Equal(t, []string{target}, destinations)
		})
	}
}

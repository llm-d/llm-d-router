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

package requestcontrol_test

import (
	"context"
	"encoding/json"
	"testing"

	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/handlers"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

type batchLoadSample struct {
	requests, tokens int64
	progress         fwkrh.BatchPrefillProgress
}

// Capture the load on the plugin queue. The final synchronous call drains
// the queue before Process returns.
type batchLoadRecorder struct {
	*inflightload.InFlightLoadProducer
	samples []batchLoadSample
}

func (p *batchLoadRecorder) ResponseBody(ctx context.Context, req *fwksched.InferenceRequest, resp *fwkrh.Response, target *fwkdl.EndpointMetadata) {
	p.InFlightLoadProducer.ResponseBody(ctx, req, resp, target)
	requests, tokens := p.LocalInFlightLoad(target.ID.String())
	p.samples = append(p.samples, batchLoadSample{requests, tokens, resp.BatchPrefill})
}

func TestBatchPrefillThroughStreamingServer(t *testing.T) {
	for _, tc := range []struct {
		name   string
		chunks []string
		want   []batchLoadSample
	}{
		{
			name: "split_and_repeated_choices",
			chunks: []string{
				"data: {\"choices\":[{\"index\":1,\"text\":\"a\"}]}\n\n",
				"data: {\"choices\":[{\"index\":0,\"text\":\"b\"}]}\n\ndata: {\"cho",
				"ices\":[{\"index\":3,\"text\":\"c\"}]}\n\n",
				"data: {\"choices\":[{\"index\":2,\"text\":\"d\"}]}\n\n",
			},
			want: []batchLoadSample{{1, 5, fwkrh.BatchPrefillPending}, {1, 5, fwkrh.BatchPrefillPending}, {1, 0, fwkrh.BatchPrefillDone}, {1, 0, fwkrh.BatchPrefillReported}, {0, 0, fwkrh.BatchPrefillReported}},
		},
		{
			name:   "missing_second_prompt",
			chunks: []string{"data: {\"choices\":[{\"index\":1,\"text\":\"a\"}]}\n\n"},
			want:   []batchLoadSample{{1, 5, fwkrh.BatchPrefillPending}, {0, 0, fwkrh.BatchPrefillDone}},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			handle := fwkplugin.NewEppHandle(t.Context(), nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
			tp, err := tokenizer.PluginFactory(tokenizer.PluginType, fwkplugin.StrictDecoder(json.RawMessage(`{}`)), handle)
			require.NoError(t, err)
			raw, err := inflightload.InFlightLoadProducerFactory("batch-load", nil, handle)
			require.NoError(t, err)
			recorder := &batchLoadRecorder{InFlightLoadProducer: raw.(*inflightload.InFlightLoadProducer)}
			admit := requestcontrol.NewMockAdmissionPlugin("batch-admit", nil)
			plugins := []fwkplugin.Plugin{tp, raw, admit}
			datalayer.RegisterScopeSpecs(plugins)
			order, err := datalayer.ValidateAndOrderDataDependencies(plugins)
			require.NoError(t, err)
			cfg := requestcontrol.NewConfig().
				WithAdmissionPlugins(admit).
				WithDataProducerPlugins(tp.(fwkrh.DataProducer), recorder.InFlightLoadProducer).
				WithPreRequestPlugins(recorder.InFlightLoadProducer).
				WithResponseStreamingPlugins(recorder)
			cfg.OrderPlugins(order)
			endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
				Address: "192.168.1.100", Port: "8000", ID: types.NamespacedName{Name: "pod1", Namespace: "default"},
			}, nil, fwkdl.NewAttributes())
			scheduler := requestcontrol.NewMockScheduler(&fwksched.SchedulingResult{
				PrimaryProfileName: "default",
				ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{endpoint}}},
			})
			director, ctx := requestcontrol.NewSinglePodDirectorWith(t, scheduler, cfg)
			parsers := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard())
			server := handlers.NewStreamingServerWithEngine(engine.NewWithDependencies(engine.Dependencies{
				Director:       director,
				ParserRegistry: parsers,
			}), 0, 0)
			reqs := latencyRequest(reqcommon.PathCompletions, `{"model":"model","prompt":[[1,2],[3,4,5]],"stream":true,"n":2}`)
			reqs = append(reqs, &extProcPb.ProcessingRequest{Request: &extProcPb.ProcessingRequest_ResponseHeaders{
				ResponseHeaders: &extProcPb.HttpHeaders{Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
					{Key: ":status", RawValue: []byte("200")},
					{Key: reqcommon.HeaderContentType, RawValue: []byte(reqcommon.MediaTypeEventStream)},
				}}},
			}})
			for _, chunk := range tc.chunks {
				reqs = append(reqs, &extProcPb.ProcessingRequest{Request: &extProcPb.ProcessingRequest_ResponseBody{ResponseBody: &extProcPb.HttpBody{Body: []byte(chunk)}}})
			}
			reqs = append(reqs, &extProcPb.ProcessingRequest{Request: &extProcPb.ProcessingRequest_ResponseBody{ResponseBody: &extProcPb.HttpBody{Body: []byte("data: [DONE]\n\n"), EndOfStream: true}}})
			require.NoError(t, server.Process(&schedulingMetricsStream{ctx: ctx, requests: reqs}))
			require.Equal(t, tc.want, recorder.samples)
		})
	}
}

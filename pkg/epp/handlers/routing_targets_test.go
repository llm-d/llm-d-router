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

package handlers

import (
	"context"
	"fmt"
	"net"
	"strings"
	"testing"

	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

// routingTargetsDirector replays the result of scheduling without formatting
// the endpoint addresses on each request.
type routingTargetsDirector struct {
	mockDirector
	request *fwksched.InferenceRequest
	primary *fwkdl.EndpointMetadata
	joined  string
}

func (d *routingTargetsDirector) HandleRequest(_ context.Context, req *requestcontrol.RequestContext, _ *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	req.SchedulingRequest = d.request
	req.TargetPod = d.primary
	req.TargetEndpoint = d.joined
	return req, nil
}

func newRoutingTargetsServer(endpoints []fwksched.Endpoint) *StreamingServer {
	addresses := make([]string, len(endpoints))
	for i, ep := range endpoints {
		md := ep.GetMetadata()
		addresses[i] = net.JoinHostPort(md.GetIPAddress(), md.GetPort())
	}
	result := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"decode": {TargetEndpoints: endpoints},
		},
	}
	return newTestStreamingServer(engine.Dependencies{
		Director: &routingTargetsDirector{
			request: &fwksched.InferenceRequest{SchedulingResult: result},
			primary: endpoints[0].GetMetadata(),
			joined:  strings.Join(addresses, ","),
		},
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
	})
}

type countingEndpoint struct {
	fwksched.Endpoint
	reads int
}

func (e *countingEndpoint) GetMetadata() *fwkdl.EndpointMetadata {
	e.reads++
	return e.Endpoint.GetMetadata()
}

func TestProcessUsesPreformattedDestination(t *testing.T) {
	t.Parallel()

	primary := &countingEndpoint{Endpoint: fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.2", Port: "8000"}, nil, nil)}
	fallback := &countingEndpoint{Endpoint: fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "2001:db8::3", Port: "8000"}, nil, nil)}
	server := newRoutingTargetsServer([]fwksched.Endpoint{primary, fallback})
	primary.reads, fallback.reads = 0, 0

	body := chatCompletionsBody(256)
	stream := &replayProcessServer{
		ctx:  t.Context(),
		reqs: requestMessages(reqcommon.PathChatCompletions, body, len(body)),
	}
	require.NoError(t, server.Process(stream))
	require.NotEmpty(t, stream.sentResponses)
	resp := stream.sentResponses[0]
	headers := setHeaderValues(resp.GetRequestHeaders().GetResponse().GetHeaderMutation())
	lb := resp.GetDynamicMetadata().GetFields()[metadata.DestinationEndpointNamespace].GetStructValue()
	const joined = "10.0.0.2:8000,[2001:db8::3]:8000"
	assert.Equal(t, joined, headers[metadata.DestinationEndpointKey])
	assert.Equal(t, joined, lb.GetFields()[metadata.DestinationEndpointKey].GetStringValue())
	assert.Zero(t, primary.reads+fallback.reads, "ext_proc should not revisit the scheduled endpoints")
}

// Avoid cloning the response protos in the timed loop.
type routingBenchmarkStream struct {
	scriptedProcessServer
	routed bool
}

func (s *routingBenchmarkStream) Send(resp *extProcPb.ProcessingResponse) error {
	if resp.GetRequestHeaders() != nil {
		s.routed = true
	}
	return nil
}

func BenchmarkProcessRoutingTargets(b *testing.B) {
	for _, n := range []int{1, 4, 16} {
		b.Run(fmt.Sprintf("targets=%d", n), func(b *testing.B) {
			endpoints := make([]fwksched.Endpoint, n)
			for i := range endpoints {
				md := &fwkdl.EndpointMetadata{Address: fmt.Sprintf("10.0.0.%d", i+1), Port: "8000"}
				endpoints[i] = fwksched.NewEndpoint(md, nil, nil)
			}
			server := newRoutingTargetsServer(endpoints)
			body := chatCompletionsBody(4 << 10)
			reqs := requestMessages(reqcommon.PathChatCompletions, body, len(body))
			reqs = append(reqs, responseHeadersMsg(reqcommon.ContentTypeJSON, false),
				responseBodyMsg([]byte(`{"model":"m","choices":[]}`), true))
			stream := &routingBenchmarkStream{}
			stream.ctx = log.IntoContext(b.Context(), logr.Discard())

			b.ReportAllocs()
			for b.Loop() {
				// Process clears each buffered request body and Recv consumes reqs.
				reqs[1].GetRequestBody().Body = body
				stream.reqs = reqs
				stream.routed = false
				if err := server.Process(stream); err != nil {
					b.Fatal(err)
				}
				if !stream.routed {
					b.Fatal("request was not routed")
				}
			}
		})
	}
}

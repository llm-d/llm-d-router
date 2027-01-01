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

package builder

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/attribute"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/headerstamp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/responsereceived/headercopy"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/headerprofile"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

const testMooncakeAttribute = "mooncakeHandoff"

func mooncakePipelineConfig() config.PipelineConfig {
	return config.PipelineConfig{
		KVConnector:    kv.Mooncake,
		WorkerProtocol: config.WorkerProtocolHTTP,
		WorkerFormat:   config.WorkerFormatPassthrough,
		Steps: []config.StepConfig{
			{Type: steps.PrefillStepName},
			{Type: steps.DecodeStepName},
		},
	}
}

// mooncakePrefillHeaders runs the configured endpoint attribute, selected
// endpoint stamp and response copy plugins. The gateway and the engines
// themselves are fixture servers.
func mooncakePrefillHeaders(ctx context.Context, t *testing.T, endpoint, servedEndpoint, engineID string, port int, includeMetadata bool) http.Header {
	t.Helper()
	producer, err := attribute.Factory("", json.NewDecoder(strings.NewReader(
		fmt.Sprintf(`{"attributeKeys":[%q]}`, testMooncakeAttribute))), nil)
	require.NoError(t, err)
	stamper, err := headerstamp.Factory("", json.NewDecoder(strings.NewReader(
		fmt.Sprintf(`{"stamps":[{"attributeKey":%q,"headerName":%q}]}`, testMooncakeAttribute, routing.MooncakePrefillHandoffHeader))), nil)
	require.NoError(t, err)
	copier, err := headercopy.Factory("", json.NewDecoder(strings.NewReader(
		fmt.Sprintf(`{"headers":[%q]}`, routing.MooncakePrefillHandoffHeader))), nil)
	require.NoError(t, err)

	host, servingPort, err := net.SplitHostPort(endpoint)
	require.NoError(t, err)
	meta := &fwkdl.EndpointMetadata{Address: host, Port: servingPort, Attributes: map[string]string{}}
	if includeMetadata {
		meta.Attributes[testMooncakeAttribute] = fmt.Sprintf(
			`{"endpoint":%q,"engine_id":%q,"bootstrap_port":%d}`, endpoint, engineID, port)
	}
	server := fwkdl.NewEndpoint(meta, nil)
	require.NoError(t, producer.(fwkdl.EndpointExtractor).Extract(ctx, fwkdl.EndpointEvent{
		Type: fwkdl.EventAddOrUpdate, Endpoint: server,
	}))
	ep := fwksched.NewEndpointFromSnapshot(server.GetMetadata(), server.GetMetrics(), server.GetAttributes())
	result := &fwksched.SchedulingResult{
		PrimaryProfileName: gateway.PhasePrefill,
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			gateway.PhasePrefill: {TargetEndpoints: []fwksched.Endpoint{ep}},
		},
	}
	r := &fwksched.InferenceRequest{Headers: map[string]string{}, SchedulingResult: result}
	require.NoError(t, stamper.(fwkrh.PreRequest).PreRequest(ctx, r, result))
	resp := &fwkrh.Response{
		Headers: map[string]string{},
		ReqMetadata: map[string]any{
			metadata.DestinationEndpointNamespace: map[string]any{metadata.DestinationEndpointServedKey: servedEndpoint},
		},
	}
	headerprofile.NewHeaderProfileHandler("", "").WithPrefillProfile(gateway.PhasePrefill).ResponseHeader(ctx, r, resp, meta)
	copier.(fwkrh.ResponseHeaderProcessor).ResponseHeader(ctx, r, resp, meta)
	headers := http.Header{}
	for key, value := range resp.Headers {
		headers.Set(key, value)
	}
	return headers
}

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
	"context"
	"errors"
	"testing"

	envoyTypePb "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/stretchr/testify/require"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts/mocks"
	fctypes "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/single"
	"github.com/llm-d/llm-d-router/pkg/epp/handlers"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
)

// saturatedFilter is a saturation detector filter that finds every endpoint over its limit.
type saturatedFilter struct{}

func (saturatedFilter) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "saturated-filter", Name: "saturated-filter"}
}

func (saturatedFilter) Filter(context.Context, *fwksched.InferenceRequest, []fwksched.Endpoint) []fwksched.Endpoint {
	return nil
}

func (saturatedFilter) Saturation(context.Context, []fwkdl.Endpoint) float64 {
	return 1
}

// TestHandleRequestSaturatedAfterFlowControlRelease covers a request that flow
// control dispatches and a saturation detector filter then rejects.
// The client gets a 429 with the saturated drop reason.
func TestHandleRequestSaturatedAfterFlowControlRelease(t *testing.T) {
	dir, ctx := newSinglePodDirector(t, nil)
	flowController := &mockFlowController{outcome: fctypes.QueueOutcomeDispatched}
	dir.admissionController = NewFlowControlAdmissionController(flowController, "pool",
		&mocks.MockEndpointCandidates{Candidates: []fwkdl.Endpoint{makeMockEndpoint("pod1", "192.168.1.100")}}, nil)
	profile := scheduling.NewSchedulerProfile().
		WithFilters(saturatedFilter{}).
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))
	dir.scheduler = scheduling.NewSchedulerWithConfig(scheduling.NewSchedulerConfig(single.NewSingleProfileHandler(),
		map[string]fwksched.SchedulerProfile{"default": profile}))

	body := []byte(`{"model":"m","prompt":"p"}`)
	reqCtx := &handlers.RequestContext{
		Request: &handlers.Request{
			ID: "released-then-saturated",
			Headers: map[string]string{
				reqcommon.RequestIDHeaderKey: "released-then-saturated",
				":path":                      "/v1/completions",
			},
			RawBody: body,
		},
		Parser: openai.NewOpenAIParser(),
	}
	parsed, err := reqCtx.Parser.ParseRequest(ctx, body, reqCtx.Request.Headers)
	require.NoError(t, err)

	_, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)
	require.True(t, flowController.called, "flow control admits the request first")
	require.True(t, reqCtx.FlowControlAdmitted)
	require.Equal(t, "released-then-saturated", flowController.releasedRequestID, "the rejection releases the dispatch reservation")
	var typedErr errcommon.Error
	require.True(t, errors.As(err, &typedErr), "error is not an errcommon.Error: %v", err)
	require.Equal(t, errcommon.ResourceExhausted, typedErr.Code)
	require.Equal(t, string(errcommon.RequestDroppedReasonSaturated), typedErr.Headers[errcommon.RequestDroppedReasonHeaderKey])

	resp, err := errcommon.BuildErrResponse(err, reqcommon.APITypeCompletions, "")
	require.NoError(t, err)
	require.Equal(t, envoyTypePb.StatusCode_TooManyRequests, resp.GetImmediateResponse().GetStatus().GetCode())
}

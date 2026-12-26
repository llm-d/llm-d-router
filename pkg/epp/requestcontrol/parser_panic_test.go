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
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts/mocks"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

type panickingParser struct {
	panicIn string
}

func (*panickingParser) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "parser", Name: "boom"}
}
func (*panickingParser) Claims() fwkrh.Claims { return fwkrh.Claims{} }
func (*panickingParser) ParseRequest(context.Context, []byte, map[string]string) (*fwkrh.ParseResult, error) {
	return &fwkrh.ParseResult{}, nil
}
func (*panickingParser) ParseResponse(context.Context, []byte, map[string]string, bool) (*fwkrh.ParsedResponse, error) {
	return &fwkrh.ParsedResponse{}, nil
}
func (p *panickingParser) DropTransferFields(payload fwkrequest.MarshalablePayload) (fwkrequest.MarshalablePayload, []string, error) {
	if p.panicIn == "drop_transfer_fields" {
		panic("secret-drop")
	}
	return payload, nil, nil
}
func (p *panickingParser) RewriteModelName(payload fwkrequest.MarshalablePayload, _ string) (fwkrequest.MarshalablePayload, error) {
	if p.panicIn == "rewrite_model_name" {
		panic("secret-model")
	}
	return payload, nil
}
func (p *panickingParser) RequestStreamUsage(_ string, payload fwkrequest.MarshalablePayload) (fwkrequest.MarshalablePayload, bool) {
	if p.panicIn == "request_stream_usage" {
		panic("secret-usage")
	}
	return payload, false
}
func (p *panickingParser) RewritePriority(_ fwkrh.PriorityRewriteContext, payload fwkrequest.MarshalablePayload, _ int) (fwkrequest.MarshalablePayload, bool, error) {
	if p.panicIn == "rewrite_priority" {
		panic("secret-priority")
	}
	return payload, false, nil
}
func (p *panickingParser) RewriteDataParallelRank(payload fwkrequest.MarshalablePayload, _ int) (fwkrequest.MarshalablePayload, bool, error) {
	if p.panicIn == "rewrite_dp_rank" {
		panic("secret-rank")
	}
	return payload, false, nil
}

type panickingTrustedHeaderScreener struct{}

func (*panickingTrustedHeaderScreener) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "screener", Name: "boom"}
}
func (*panickingTrustedHeaderScreener) Screen(_ context.Context, _ *fwksched.InferenceRequest, eps []fwksched.Endpoint) []fwksched.Endpoint {
	return eps
}
func (*panickingTrustedHeaderScreener) TrustedRoutingHeaderName() string { panic("secret-header") }

type panickingSaturationDetector struct {
	flowcontrol.SaturationDetector
}

func (*panickingSaturationDetector) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "sat", Name: "boom"}
}
func (*panickingSaturationDetector) Saturation(context.Context, []fwkdl.Endpoint) float64 {
	panic("secret-sat")
}

func TestLegacyAdmissionController_SaturationPanicFailsInternal(t *testing.T) {
	metrics.Register()
	metrics.Reset()
	t.Cleanup(metrics.Reset)

	ctx := logutil.NewTestLoggerIntoContext(t.Context())
	ac := NewLegacyAdmissionController(
		&panickingSaturationDetector{},
		&mocks.MockEndpointCandidates{Candidates: []fwkdl.Endpoint{fwkdl.NewEndpoint(nil, nil)}},
	)
	reqCtx := &RequestContext{
		Request:           &Request{ID: "req-1"},
		SchedulingRequest: &fwksched.InferenceRequest{RequestID: "req-1"},
	}

	err := ac.Admit(ctx, reqCtx, -1)
	var e errcommon.Error
	require.ErrorAs(t, err, &e)
	assert.Equal(t, errcommon.Internal, e.Code)
	assert.Equal(t, "SaturationDetector plugin boom/sat panicked", e.Msg)
	assert.Equal(t, map[string]float64{"extension_point=SaturationDetector,plugin_name=boom,plugin_type=sat": 1}, producerPanics(t))
}

func TestDirector_OptionalParserAndTrustedHeaderPanicsFailInternal(t *testing.T) {
	metrics.Register()
	cases := []struct {
		name           string
		extensionPoint string
		pluginType     string
		wantMsg        string
	}{
		{
			name:           "trusted_routing_header_name",
			extensionPoint: fwkrh.ScreenerExtensionPoint,
			pluginType:     "screener",
			wantMsg:        "Screener plugin boom/screener panicked",
		},
		{
			name:           "drop_transfer_fields",
			extensionPoint: fwkrh.RequestParsingExtensionPoint,
			pluginType:     "parser",
			wantMsg:        "RequestParsing plugin boom/parser panicked",
		},
		{
			name:           "rewrite_model_name",
			extensionPoint: fwkrh.RequestParsingExtensionPoint,
			pluginType:     "parser",
			wantMsg:        "RequestParsing plugin boom/parser panicked",
		},
		{
			name:           "request_stream_usage",
			extensionPoint: fwkrh.RequestParsingExtensionPoint,
			pluginType:     "parser",
			wantMsg:        "RequestParsing plugin boom/parser panicked",
		},
		{
			name:           "rewrite_priority",
			extensionPoint: fwkrh.RequestParsingExtensionPoint,
			pluginType:     "parser",
			wantMsg:        "RequestParsing plugin boom/parser panicked",
		},
		{
			name:           "rewrite_dp_rank",
			extensionPoint: fwkrh.RequestParsingExtensionPoint,
			pluginType:     "parser",
			wantMsg:        "RequestParsing plugin boom/parser panicked",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			metrics.Reset()
			t.Cleanup(metrics.Reset)
			ctx := logutil.NewTestLoggerIntoContext(t.Context())
			parser := &panickingParser{panicIn: tc.name}
			cfg := NewConfig().
				WithScreeners(&panickingTrustedHeaderScreener{}).
				WithRequestStreamUsage(true).
				WithPropagatePriority(true)
			d := NewDirectorWithConfig(&mockDatastore{}, nil, nil, nil, cfg, "")
			reqCtx := &RequestContext{
				Parser:          parser,
				Request:         &Request{Headers: map[string]string{":path": "/v1/chat/completions"}},
				TargetModelName: "target",
				TargetPod:       &fwkdl.EndpointMetadata{RankByHeader: true, RankIndex: 1},
			}
			body := &fwkrequest.InferenceRequestBody{Model: "orig", Payload: fwkrequest.PayloadMap{}}

			var err error
			switch tc.name {
			case "trusted_routing_header_name":
				err = d.sanitizeRoutingHeaders(ctx, reqCtx)
			case "drop_transfer_fields":
				err = d.dropWireTransferFields(ctx, reqCtx, body)
			case "rewrite_model_name":
				err = d.modelRewriteIfNeeded(ctx, reqCtx, body)
			case "request_stream_usage":
				err = d.streamUsageRequestIfNeeded(ctx, reqCtx, body)
			case "rewrite_priority":
				err = d.priorityRewriteIfNeeded(ctx, reqCtx, body)
			case "rewrite_dp_rank":
				err = d.dataParallelRankRewriteIfNeeded(ctx, reqCtx, body)
			}

			var e errcommon.Error
			require.ErrorAs(t, err, &e)
			assert.Equal(t, errcommon.Internal, e.Code)
			assert.Equal(t, tc.wantMsg, e.Msg)
			wantKey := "extension_point=" + tc.extensionPoint + ",plugin_name=boom,plugin_type=" + tc.pluginType
			assert.Equal(t, map[string]float64{wantKey: 1}, producerPanics(t))
		})
	}
}

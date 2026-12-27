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
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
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

type wirePayload struct {
	fwkrequest.PayloadMap
}

type countingScheduler struct {
	*mockScheduler
	calls int
}

func (s *countingScheduler) Schedule(
	ctx context.Context,
	req *fwksched.InferenceRequest,
	endpoints []fwksched.Endpoint,
) (*fwksched.SchedulingResult, error) {
	s.calls++
	return s.mockScheduler.Schedule(ctx, req, endpoints)
}

type panickingTrustedHeaderScreener struct {
	name        string
	header      string
	panicOnName bool
}

func (s *panickingTrustedHeaderScreener) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "screener", Name: s.name}
}
func (*panickingTrustedHeaderScreener) Screen(_ context.Context, _ *fwksched.InferenceRequest, eps []fwksched.Endpoint) []fwksched.Endpoint {
	return eps
}
func (s *panickingTrustedHeaderScreener) TrustedRoutingHeaderName() string {
	if s.panicOnName {
		panic("secret-header")
	}
	return s.header
}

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
		wantScheduled  bool
	}{
		{
			name:           "drop_transfer_fields",
			extensionPoint: fwkrh.RequestParsingExtensionPoint,
			pluginType:     "parser",
			wantMsg:        "RequestParsing plugin boom/parser panicked",
		},
		{
			name:           "trusted_routing_header_name",
			extensionPoint: fwkrh.ScreenerExtensionPoint,
			pluginType:     "screener",
			wantMsg:        "Screener plugin boom/screener panicked",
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
			wantScheduled:  true,
		},
		{
			name:           "rewrite_dp_rank",
			extensionPoint: fwkrh.RequestParsingExtensionPoint,
			pluginType:     "parser",
			wantMsg:        "RequestParsing plugin boom/parser panicked",
			wantScheduled:  true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			metrics.Reset()
			t.Cleanup(metrics.Reset)
			res := singlePodSchedulingResult()
			meta := res.ProfileResults["default"].TargetEndpoints[0].GetMetadata()
			meta.RankByHeader = true
			meta.RankIndex = 1
			sched := &countingScheduler{mockScheduler: &mockScheduler{scheduleResults: res}}
			screener := &panickingTrustedHeaderScreener{
				name:        "boom",
				panicOnName: tc.name == "trusted_routing_header_name",
			}
			otherScreener := &panickingTrustedHeaderScreener{name: "other", header: "x-protected"}
			datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{screener, otherScreener})
			cfg := NewConfig().
				WithScreeners(screener, otherScreener).
				WithRequestStreamUsage(true).
				WithPropagatePriority(true)
			d, ctx := newSinglePodDirectorWith(t, sched, cfg)
			reqCtx := &RequestContext{
				Parser: &panickingParser{panicIn: tc.name},
				Request: &Request{
					ID: "req-1",
					Headers: map[string]string{
						":path":       "/v1/chat/completions",
						"x-protected": "caller-value",
					},
				},
				TargetModelName: "target",
			}
			body := &fwkrequest.InferenceRequestBody{
				Model:   "orig",
				Payload: wirePayload{PayloadMap: fwkrequest.PayloadMap{}},
			}

			_, err := d.HandleRequest(ctx, reqCtx, body)

			var e errcommon.Error
			require.ErrorAs(t, err, &e)
			assert.Equal(t, errcommon.Internal, e.Code)
			assert.Equal(t, tc.wantMsg, e.Msg)
			wantCalls := 0
			if tc.wantScheduled {
				wantCalls = 1
			}
			assert.Equal(t, wantCalls, sched.calls)
			wantKey := "extension_point=" + tc.extensionPoint + ",plugin_name=boom,plugin_type=" + tc.pluginType
			assert.Equal(t, map[string]float64{wantKey: 1}, producerPanics(t))
		})
	}
}

type panickingTimeoutProducer struct {
	produceCalls int
}

func (*panickingTimeoutProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "timeout", Name: "boom"}
}
func (*panickingTimeoutProducer) Produces() map[fwkplugin.DataKey]any { return nil }
func (*panickingTimeoutProducer) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{}
}
func (p *panickingTimeoutProducer) Produce(context.Context, *fwksched.InferenceRequest, []fwksched.Endpoint) error {
	p.produceCalls++
	return nil
}
func (*panickingTimeoutProducer) ProduceTimeout() time.Duration { panic("secret-timeout") }

func TestDirector_DataProducerTimeoutPanicFailsInternal(t *testing.T) {
	metrics.Register()
	metrics.Reset()
	t.Cleanup(metrics.Reset)

	prod := &panickingTimeoutProducer{}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{prod})
	sched := &countingScheduler{mockScheduler: &mockScheduler{scheduleResults: singlePodSchedulingResult()}}
	cfg := NewConfig().WithDataProducerPlugins(prod)
	d, ctx := newSinglePodDirectorWith(t, sched, cfg)
	reqCtx := &RequestContext{
		Parser:          &panickingParser{},
		Request:         &Request{ID: "req-1", Headers: map[string]string{":path": "/v1/chat/completions"}},
		TargetModelName: "target",
	}
	body := &fwkrequest.InferenceRequestBody{Model: "orig", Payload: wirePayload{PayloadMap: fwkrequest.PayloadMap{}}}

	_, err := d.HandleRequest(ctx, reqCtx, body)
	var e errcommon.Error
	require.ErrorAs(t, err, &e)
	assert.Equal(t, errcommon.Internal, e.Code)
	assert.Equal(t, "DataProducer plugin boom/timeout panicked", e.Msg)
	assert.Zero(t, prod.produceCalls)
	assert.Zero(t, sched.calls)
	assert.Equal(t, map[string]float64{"extension_point=DataProducer,plugin_name=boom,plugin_type=timeout": 1}, producerPanics(t))
}

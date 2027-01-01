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

package endpointlifecycle_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	uberzap "go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"
	crzap "sigs.k8s.io/controller-runtime/pkg/log/zap"

	apixv1 "github.com/llm-d/llm-d-router/apix/v1"
	"github.com/llm-d/llm-d-router/apix/v1alpha2"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrlifecycle "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/lifecycle"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/endpointlifecycle"
	lifecycleconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/endpointlifecycle/constants"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
)

type stubDatastore struct {
	pool *datalayer.EndpointPool
	eps  []fwkdl.Endpoint
}

func (s *stubDatastore) PoolGet() (*datalayer.EndpointPool, error)      { return s.pool, nil }
func (s *stubDatastore) ObjectiveGet(string) *apixv1.InferenceObjective { return nil }
func (s *stubDatastore) ModelRewriteGet(string) (*v1alpha2.InferenceModelRewriteRule, string) {
	return nil, ""
}
func (s *stubDatastore) PodList(pred func(fwkdl.Endpoint) bool) []fwkdl.Endpoint {
	var out []fwkdl.Endpoint
	for _, ep := range s.eps {
		if pred == nil || pred(ep) {
			out = append(out, ep)
		}
	}
	return out
}

type stubCandidates struct{ eps []fwkdl.Endpoint }

func (s stubCandidates) Locate(context.Context, map[string]any) []fwkdl.Endpoint { return s.eps }

type stubAdmission struct{ err error }

func (s stubAdmission) Admit(context.Context, *requestcontrol.RequestContext, int) error {
	return s.err
}

type stubScheduler struct{ res *fwksched.SchedulingResult }

func (s stubScheduler) Schedule(context.Context, *fwksched.InferenceRequest, []fwksched.Endpoint) (*fwksched.SchedulingResult, error) {
	return s.res, nil
}

type failingPreRequest struct{ err error }

func (failingPreRequest) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "fail-prerequest", Name: "fail-prerequest"}
}
func (f failingPreRequest) PreRequest(context.Context, *fwksched.InferenceRequest, *fwksched.SchedulingResult) error {
	return f.err
}

type failingAdmitter struct{ err error }

func (failingAdmitter) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "fail-admitter", Name: "fail-admitter"}
}
func (f failingAdmitter) Admit(context.Context, *fwksched.InferenceRequest, []fwksched.Endpoint) error {
	return f.err
}

type lifecycleConsumer struct{}

func (lifecycleConsumer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "lifecycle-consumer", Name: "lifecycle-consumer"}
}
func (lifecycleConsumer) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{
		Required: map[fwkplugin.DataKey]any{attrlifecycle.EndpointLifecycleDataKey: attrlifecycle.EndpointLifecycle{}},
	}
}

// legacyNonEOSWrapper delegates ResponseBody without implementing
// ResponseBodyEndOfStreamOnly so Director allocates the async chunk queue.
type legacyNonEOSWrapper struct{ inner *endpointlifecycle.Producer }

func (w legacyNonEOSWrapper) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "legacy-lifecycle-wrapper", Name: "legacy-lifecycle-wrapper"}
}
func (w legacyNonEOSWrapper) ResponseBody(ctx context.Context, req *fwksched.InferenceRequest, resp *fwkrh.Response, md *fwkdl.EndpointMetadata) {
	w.inner.ResponseBody(ctx, req, resp, md)
}

func newIntegrationEndpoint(name string) *fwkdl.ModelServer {
	return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:      types.NamespacedName{Namespace: "default", Name: name},
		Address: "10.0.0.1",
		Port:    "8000",
	}, fwkdl.NewMetrics())
}

func asSchedEndpoint(ep fwkdl.Endpoint) fwksched.Endpoint {
	return fwksched.NewEndpointFromSnapshot(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())
}

func newIntegrationProducer(t testing.TB, name, params string) *endpointlifecycle.Producer {
	t.Helper()
	ctx, cancel := context.WithCancel(log.IntoContext(t.Context(), logr.Discard()))
	t.Cleanup(cancel)
	handle := fwkplugin.NewEppHandle(ctx, nil)
	raw, err := endpointlifecycle.Factory(name, fwkplugin.StrictDecoder(json.RawMessage(params)), handle)
	require.NoError(t, err)
	return raw.(*endpointlifecycle.Producer)
}

func newProdLogCtx() context.Context {
	return log.IntoContext(context.Background(), crzap.New(crzap.Level(uberzap.NewAtomicLevelAt(zapcore.InfoLevel))))
}

func newStreamingReqCtx(id string) *requestcontrol.RequestContext {
	return &requestcontrol.RequestContext{
		Request:  &requestcontrol.Request{ID: id, Headers: map[string]string{reqcommon.PseudoHeaderStatus: "200"}},
		Response: &requestcontrol.Response{Headers: map[string]string{reqcommon.PseudoHeaderStatus: "200"}},
	}
}

func TestDirector_EndpointLifecycle_RequestAbandonedOnPreDispatchRejection(t *testing.T) {
	cases := []struct {
		name           string
		failPreRequest error
		failAdmit      error
		wantAdmissions int64
	}{
		{name: "prerequest_error_triggers_request_abandoned", failPreRequest: errors.New("boom"), wantAdmissions: 1},
		{name: "admitter_denial_never_leaves_inflight", failAdmit: errors.New("denied"), wantAdmissions: 0},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := newProdLogCtx()
			p := newIntegrationProducer(t, "dir-"+tc.name, `{}`)
			ep := newIntegrationEndpoint("pod-1")
			require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
			res := &fwksched.SchedulingResult{
				PrimaryProfileName: "decode",
				ProfileResults:     map[string]*fwksched.ProfileRunResult{"decode": {TargetEndpoints: []fwksched.Endpoint{asSchedEndpoint(ep)}}},
			}
			cfg := requestcontrol.NewConfig()
			plugins := []fwkplugin.Plugin{p}
			if tc.failPreRequest != nil {
				plugins = append(plugins, failingPreRequest{err: tc.failPreRequest})
			}
			if tc.failAdmit != nil {
				plugins = append(plugins, failingAdmitter{err: tc.failAdmit})
			}
			datalayer.RegisterScopeSpecs(plugins)
			cfg.AddPlugins(plugins...)

			ds := &stubDatastore{pool: &datalayer.EndpointPool{Name: "test-pool", Namespace: "default", TargetPorts: []int{8000}}, eps: []fwkdl.Endpoint{ep}}
			dir := requestcontrol.NewDirectorWithConfig(ds, stubScheduler{res: res}, stubAdmission{}, stubCandidates{eps: []fwkdl.Endpoint{ep}}, cfg, "test-pool")

			body, err := json.Marshal(map[string]any{"model": "m", "prompt": "p"})
			require.NoError(t, err)
			parser := openai.NewOpenAIParser()
			reqCtx := &requestcontrol.RequestContext{
				Request:  &requestcontrol.Request{ID: "req-" + tc.name, Headers: map[string]string{reqcommon.RequestIDHeaderKey: "req-" + tc.name, ":path": "/v1/completions"}, RawBody: body},
				Response: &requestcontrol.Response{},
				Parser:   parser,
			}
			parsed, err := parser.ParseRequest(ctx, body, reqCtx.Request.Headers)
			require.NoError(t, err)

			_, handleErr := dir.HandleRequest(ctx, reqCtx, parsed.Body)
			require.Error(t, handleErr)

			snap, ok := fwkdl.ReadAttribute[*attrlifecycle.EndpointLifecycle](ep.GetAttributes(), attrlifecycle.EndpointLifecycleDataKey.WithNonEmptyProducerName("dir-"+tc.name))
			require.True(t, ok)
			require.Equal(t, int64(0), snap.InFlight)
			require.Equal(t, tc.wantAdmissions, snap.Admissions)
			require.Equal(t, int64(0), snap.Completions)
			require.Equal(t, attrlifecycle.StateJoining, snap.State)
		})
	}
}

type errMarshaler struct{ err error }

func (m errMarshaler) MarshalJSON() ([]byte, error) { return nil, m.err }

type failingPostPreRequestParser struct {
	*openai.OpenAIParser
	priorityErr error
	rankErr     error
	repackage   bool
}

func (p *failingPostPreRequestParser) ParseRequest(ctx context.Context, body []byte, headers map[string]string) (*fwkrh.ParseResult, error) {
	res, err := p.OpenAIParser.ParseRequest(ctx, body, headers)
	if err != nil || !p.repackage {
		return res, err
	}
	res.Body.MutatePayloadMap(func(m fwkrequest.PayloadMap) {
		m["bad"] = errMarshaler{err: errors.New("marshal failed")}
	})
	return res, nil
}

func (p *failingPostPreRequestParser) RewritePriority(ctx fwkrh.PriorityRewriteContext, payload fwkrequest.MarshalablePayload, priority int) (fwkrequest.MarshalablePayload, bool, error) {
	if p.priorityErr != nil {
		return nil, false, p.priorityErr
	}
	return p.OpenAIParser.RewritePriority(ctx, payload, priority)
}

func (p *failingPostPreRequestParser) RewriteDataParallelRank(payload fwkrequest.MarshalablePayload, rank int) (fwkrequest.MarshalablePayload, bool, error) {
	if p.rankErr != nil {
		return nil, false, p.rankErr
	}
	return payload, false, nil
}

func TestDirector_EndpointLifecycle_PreDispatchFailureReleasesInFlight(t *testing.T) {
	cases := []struct {
		name              string
		propagatePriority bool
		rankByHeader      bool
		parser            *failingPostPreRequestParser
		body              string
		wantAdmissions    int64
	}{
		{
			name:              "priority_rewrite_error",
			propagatePriority: true,
			parser:            &failingPostPreRequestParser{OpenAIParser: openai.NewOpenAIParser(), priorityErr: errors.New("priority rewrite failed")},
			body:              `{"model":"m","prompt":"p"}`,
			wantAdmissions:    1,
		},
		{
			name:           "rank_rewrite_error",
			rankByHeader:   true,
			parser:         &failingPostPreRequestParser{OpenAIParser: openai.NewOpenAIParser(), rankErr: errors.New("rank rewrite failed")},
			body:           `{"model":"m","prompt":"p"}`,
			wantAdmissions: 1,
		},
		{
			name:           "repackage_error",
			parser:         &failingPostPreRequestParser{OpenAIParser: openai.NewOpenAIParser(), repackage: true},
			body:           `{"model":"m","prompt":"p"}`,
			wantAdmissions: 1,
		},
		{
			name:           "pre_request_header_missing_model",
			parser:         &failingPostPreRequestParser{OpenAIParser: openai.NewOpenAIParser()},
			body:           `{"prompt":"p"}`,
			wantAdmissions: 0,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := newProdLogCtx()
			p := newIntegrationProducer(t, "dir-predisp-"+tc.name, `{}`)
			ep := newIntegrationEndpoint("pod-1")
			if tc.rankByHeader {
				ep.GetMetadata().RankByHeader = true
				ep.GetMetadata().RankIndex = 1
			}
			require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
			res := &fwksched.SchedulingResult{
				PrimaryProfileName: "decode",
				ProfileResults:     map[string]*fwksched.ProfileRunResult{"decode": {TargetEndpoints: []fwksched.Endpoint{asSchedEndpoint(ep)}}},
			}
			datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{p})
			cfg := requestcontrol.NewConfig().WithPropagatePriority(tc.propagatePriority)
			cfg.AddPlugins(p)

			ds := &stubDatastore{pool: &datalayer.EndpointPool{Name: "test-pool", Namespace: "default", TargetPorts: []int{8000}}, eps: []fwkdl.Endpoint{ep}}
			dir := requestcontrol.NewDirectorWithConfig(ds, stubScheduler{res: res}, stubAdmission{}, stubCandidates{eps: []fwkdl.Endpoint{ep}}, cfg, "test-pool")
			s := engine.NewSession(ctx, engine.SessionDeps{
				Director:       dir,
				ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{tc.parser}, logr.Discard()),
			})
			reqID := "req-predisp-" + tc.name
			_, err := s.OnRequestHeaders(ctx, engine.RequestHeadersInput{
				Method:  "POST",
				Path:    "/v1/completions",
				Headers: map[string]string{":method": "POST", ":path": "/v1/completions", reqcommon.RequestIDHeaderKey: reqID},
				HasBody: true,
			})
			require.NoError(t, err)

			_, bodyErr := s.OnRequestBody(s.CallContext(), []byte(tc.body), nil)
			require.Error(t, bodyErr)

			dk := attrlifecycle.EndpointLifecycleDataKey.WithNonEmptyProducerName("dir-predisp-" + tc.name)
			// Verify InFlight drops to 0 immediately after OnRequestBody fails, before Close or janitor reaping.
			snap, ok := fwkdl.ReadAttribute[*attrlifecycle.EndpointLifecycle](ep.GetAttributes(), dk)
			require.True(t, ok)
			require.Equal(t, int64(0), snap.InFlight)
			require.Equal(t, tc.wantAdmissions, snap.Admissions)
			require.Equal(t, int64(0), snap.Completions)
			require.Equal(t, attrlifecycle.StateJoining, snap.State)

			// Calling Close twice must not underflow InFlight or increment Completions.
			s.Close(ctx)
			s.Close(ctx)
			afterClose, ok := fwkdl.ReadAttribute[*attrlifecycle.EndpointLifecycle](ep.GetAttributes(), dk)
			require.True(t, ok)
			require.Equal(t, int64(0), afterClose.InFlight)
			require.Equal(t, tc.wantAdmissions, afterClose.Admissions)
			require.Equal(t, int64(0), afterClose.Completions)
			require.Equal(t, attrlifecycle.StateJoining, afterClose.State)
		})
	}
}

func TestDirector_EndpointLifecycle_AutoCreatedAsDefaultProducer(t *testing.T) {
	engine.RegisterInTreePlugins()
	ctx, cancel := context.WithCancel(log.IntoContext(t.Context(), logr.Discard()))
	t.Cleanup(cancel)
	handle := fwkplugin.NewEppHandle(ctx, nil)
	handle.AddPlugin("lifecycle-consumer", lifecycleConsumer{})

	require.NoError(t, datalayer.CreateMissingDataProducers(ctx, fwkplugin.DefaultProducerRegistry, fwkplugin.Registry, handle))
	created := handle.Plugin(lifecycleconstants.EndpointLifecycleProducerType)
	require.NotNil(t, created)
	_, ok := created.(*endpointlifecycle.Producer)
	require.True(t, ok)
}

func TestDirector_EndpointLifecycle_HandleResponseBodyEOSOnly(t *testing.T) {
	ctx := newProdLogCtx()
	p := newIntegrationProducer(t, "dir-eos", `{"minCompletionsToActivate":1}`)
	ep := newIntegrationEndpoint("pod-eos")
	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		ProfileResults:     map[string]*fwksched.ProfileRunResult{"decode": {TargetEndpoints: []fwksched.Endpoint{asSchedEndpoint(ep)}}},
	}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{p})
	cfg := requestcontrol.NewConfig()
	cfg.AddPlugins(p)
	dir := requestcontrol.NewDirectorWithConfig(nil, stubScheduler{res: res}, nil, nil, cfg, "test-pool")

	req := &fwksched.InferenceRequest{RequestID: "eos-req"}
	require.NoError(t, p.PreRequest(ctx, req, res))
	reqCtx := newStreamingReqCtx("eos-req")
	reqCtx.SchedulingRequest = req
	reqCtx.TargetPod = ep.GetMetadata()

	for range 20 {
		dir.HandleResponseBody(ctx, reqCtx, false)
	}
	allocs := testing.AllocsPerRun(100, func() {
		dir.HandleResponseBody(ctx, reqCtx, false)
	})
	require.Zero(t, allocs)

	dk := attrlifecycle.EndpointLifecycleDataKey.WithNonEmptyProducerName("dir-eos")
	beforeEOS, ok := fwkdl.ReadAttribute[*attrlifecycle.EndpointLifecycle](ep.GetAttributes(), dk)
	require.True(t, ok)
	require.Equal(t, int64(1), beforeEOS.InFlight)
	require.Equal(t, attrlifecycle.StateJoining, beforeEOS.State)

	dir.HandleResponseBody(ctx, reqCtx, true)
	afterEOS, ok := fwkdl.ReadAttribute[*attrlifecycle.EndpointLifecycle](ep.GetAttributes(), dk)
	require.True(t, ok)
	require.Equal(t, int64(0), afterEOS.InFlight)
	require.Equal(t, int64(1), afterEOS.Completions)
	require.Equal(t, attrlifecycle.StateActive, afterEOS.State)
}

func TestDirector_EndpointLifecycle_SkipResponseProcessingAndZeroOverlay(t *testing.T) {
	ctx := newProdLogCtx()
	p := newIntegrationProducer(t, "dir-skip-overlay", `{}`)
	ep := newIntegrationEndpoint("pod-skip")
	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
	target := asSchedEndpoint(ep)
	overlayState := reflect.ValueOf(target).Elem().FieldByName("AttributeMap").Elem().Elem().FieldByName("state").FieldByName("v")
	require.True(t, overlayState.IsNil())

	require.NoError(t, p.Produce(ctx, &fwksched.InferenceRequest{}, []fwksched.Endpoint{target}))
	dk := attrlifecycle.EndpointLifecycleDataKey.WithNonEmptyProducerName("dir-skip-overlay")
	read := func() *attrlifecycle.EndpointLifecycle {
		raw, ok := target.Get(dk)
		require.True(t, ok)
		return raw.(*attrlifecycle.EndpointLifecycle)
	}
	require.Zero(t, read().InFlight)

	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		ProfileResults:     map[string]*fwksched.ProfileRunResult{"decode": {TargetEndpoints: []fwksched.Endpoint{target}}},
	}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{p})
	cfg := requestcontrol.NewConfig()
	cfg.AddPlugins(p)
	ds := &stubDatastore{pool: &datalayer.EndpointPool{Name: "pool", Namespace: "default", TargetPorts: []int{8000}}, eps: []fwkdl.Endpoint{ep}}
	dir := requestcontrol.NewDirectorWithConfig(ds, stubScheduler{res: res}, stubAdmission{}, stubCandidates{eps: ds.eps}, cfg, "pool")
	s := engine.NewSession(ctx, engine.SessionDeps{
		Director:       dir,
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
	})
	path := "/v1/completions/render"
	_, err := s.OnRequestHeaders(ctx, engine.RequestHeadersInput{Method: "POST", Path: path, Headers: map[string]string{":method": "POST", ":path": path}, HasBody: true})
	require.NoError(t, err)
	decision, err := s.OnRequestBody(s.CallContext(), []byte(`{"model":"m","prompt":"hi"}`), nil)
	require.NoError(t, err)
	require.True(t, decision.SkipResponseProcessing)
	require.Equal(t, int64(1), read().InFlight)

	s.Close(ctx)
	s.Close(ctx)
	require.Equal(t, fwkrh.TerminationCauseNotObserved, s.TerminationCause)
	require.Zero(t, read().InFlight)
	require.Zero(t, read().Completions)
	require.True(t, overlayState.IsNil())
}

func TestDirector_EndpointLifecycle_CustomDisaggHookOrderIndependent(t *testing.T) {
	cases := []struct {
		name              string
		pluginName        string
		expectAfterDisagg bool
	}{
		{name: "after_disagg", pluginName: "zz-lifecycle", expectAfterDisagg: true},
		{name: "before_disagg", pluginName: "aa-lifecycle", expectAfterDisagg: false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(newProdLogCtx())
			t.Cleanup(cancel)
			cfgYAML := `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: encode-filter
- type: decode-filter
- type: max-score-picker
  parameters:
    maxNumOfEndpoints: 2
- type: always-disagg-multimodal-decider
- type: disagg-profile-handler
  parameters:
    profiles:
      encode: vision
    deciders:
      encode: always-disagg-multimodal-decider
- type: endpoint-lifecycle-producer
  name: ` + tc.pluginName + `
schedulingProfiles:
- name: vision
  plugins:
  - pluginRef: encode-filter
  - pluginRef: max-score-picker
- name: decode
  plugins:
  - pluginRef: decode-filter
  - pluginRef: max-score-picker
`
			loaded, err := engine.LoadRawConfig(ctx, &engine.Config{ConfigText: cfgYAML, AllowExperimentalPlugins: true})
			require.NoError(t, err)
			rt := datalayer.NewRuntime(time.Second)
			ds := datastore.NewDatastore(ctx, rt)
			cfg, h, rc, err := engine.InstantiateConfig(ctx, loaded.RawConfig, ds, rt, time.Second, nil, nil)
			require.NoError(t, err)
			dag, err := datalayer.ValidateAndOrderDataDependencies(h.GetAllPlugins())
			require.NoError(t, err)

			lcIdx := slices.IndexFunc(dag, func(s string) bool { return strings.HasPrefix(s, tc.pluginName+"/") })
			disaggIdx := slices.IndexFunc(dag, func(s string) bool { return strings.HasPrefix(s, "disagg-profile-handler/") })
			require.NotEqual(t, -1, lcIdx)
			require.NotEqual(t, -1, disaggIdx)
			if tc.expectAfterDisagg {
				require.Greater(t, lcIdx, disaggIdx, "order=%v", dag)
			} else {
				require.Less(t, lcIdx, disaggIdx, "order=%v", dag)
			}

			p := h.Plugin(tc.pluginName).(*endpointlifecycle.Producer)
			roles := []string{"decode", "encode", "encode"}
			eps := make([]fwkdl.Endpoint, 0, len(roles))
			for j, role := range roles {
				ep := newIntegrationEndpoint(fmt.Sprintf("p%d", j))
				ep.GetMetadata().Address = fmt.Sprintf("10.0.0.%d", j+1)
				ep.GetMetadata().Labels = map[string]string{"llm-d.ai/role": role}
				eps = append(eps, ep)
				require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
			}

			store := &stubDatastore{pool: &datalayer.EndpointPool{Name: "pool", Namespace: "default", TargetPorts: []int{8000}}, eps: eps}
			dir := requestcontrol.NewDirectorWithConfig(store, scheduling.NewSchedulerWithConfig(cfg.SchedulerConfig), stubAdmission{}, stubCandidates{eps: eps}, rc, "pool")
			body := []byte(`{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,YQ=="}},{"type":"image_url","image_url":{"url":"data:image/png;base64,Yg=="}}]}]}`)
			id := "order-" + tc.name
			parser := openai.NewOpenAIParser()
			req := &requestcontrol.RequestContext{
				Request:  &requestcontrol.Request{ID: id, Headers: map[string]string{reqcommon.RequestIDHeaderKey: id, ":path": "/v1/chat/completions"}, RawBody: body},
				Response: &requestcontrol.Response{Headers: map[string]string{reqcommon.PseudoHeaderStatus: "200"}},
				Parser:   parser,
			}
			parsed, err := parser.ParseRequest(ctx, body, req.Request.Headers)
			require.NoError(t, err)
			_, err = dir.HandleRequest(ctx, req, parsed.Body)
			require.NoError(t, err)
			header := req.Request.Headers[routing.EncoderEndpointsHeader]
			require.Len(t, strings.Split(header, ","), 2, header)

			dir.HandleResponseBody(ctx, req, true)
			dk := attrlifecycle.EndpointLifecycleDataKey.WithNonEmptyProducerName(tc.pluginName)
			for _, ep := range eps {
				got, ok := fwkdl.ReadAttribute[*attrlifecycle.EndpointLifecycle](ep.GetAttributes(), dk)
				require.True(t, ok)
				require.Equal(t, int64(1), got.Admissions, ep.GetMetadata().Address)
				require.Equal(t, int64(1), got.Completions, ep.GetMetadata().Address)
				require.Zero(t, got.InFlight, ep.GetMetadata().Address)
			}
			for _, ep := range eps {
				require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: ep}))
			}
		})
	}
}

func TestDirector_EndpointLifecycle_InitialDiscoverySnapshot(t *testing.T) {
	ctx, cancel := context.WithCancel(newProdLogCtx())
	dir := t.TempDir()
	endpointsPath := filepath.Join(dir, "endpoints.yaml")
	initialYAML := `endpoints:
- name: initial-pod
  namespace: default
  address: 10.0.0.1
  port: "8000"
`
	require.NoError(t, os.WriteFile(endpointsPath, []byte(initialYAML), 0o600))

	cfgYAML := `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: file-discovery
  name: endpoints-file
  parameters:
    path: ` + endpointsPath + `
    watchFile: true
- type: endpoint-lifecycle-producer
  name: lc-init
dataLayer:
  discovery:
    endpoints:
      pluginRef: endpoints-file
schedulingProfiles:
- name: default
`
	loaded, err := engine.LoadRawConfig(ctx, &engine.Config{ConfigText: cfgYAML, AllowExperimentalPlugins: true})
	require.NoError(t, err)
	rt := datalayer.NewRuntime(time.Second)
	ds := datastore.NewDatastore(ctx, rt)
	eppCfg, h, _, err := engine.InstantiateConfig(ctx, loaded.RawConfig, ds, rt, time.Second, nil, nil)
	require.NoError(t, err)
	require.NoError(t, rt.Configure(eppCfg.DataConfig, logr.Discard()))

	disc, ok := h.Plugin("endpoints-file").(fwkdl.EndpointDiscovery)
	require.True(t, ok)
	errCh := make(chan error, 1)
	go func() {
		errCh <- disc.Start(ctx, fwkdl.NewDiscoveryNotifier(ds))
	}()
	t.Cleanup(func() {
		cancel()
		require.NoError(t, <-errCh)
	})

	select {
	case <-disc.Ready():
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for file-discovery initial sync")
	}

	dk := attrlifecycle.EndpointLifecycleDataKey.WithNonEmptyProducerName("lc-init")
	readState := func(name string) (*attrlifecycle.EndpointLifecycle, bool) {
		for _, ep := range ds.PodList(datastore.AllPodsPredicate) {
			if ep.GetMetadata().ID.Name == name {
				return fwkdl.ReadAttribute[*attrlifecycle.EndpointLifecycle](ep.GetAttributes(), dk)
			}
		}
		return nil, false
	}

	initState, ok := readState("initial-pod")
	require.True(t, ok)
	require.Equal(t, attrlifecycle.StateActive, initState.State)
	require.Zero(t, initState.Admissions)
	require.Zero(t, initState.Completions)

	updatedYAML := initialYAML + `- name: post-boot-pod
  namespace: default
  address: 10.0.0.2
  port: "8000"
`
	tmpPath := filepath.Join(dir, "endpoints.yaml.tmp")
	require.NoError(t, os.WriteFile(tmpPath, []byte(updatedYAML), 0o600))
	require.NoError(t, os.Rename(tmpPath, endpointsPath))

	require.EventuallyWithT(t, func(c *assert.CollectT) {
		postState, found := readState("post-boot-pod")
		if !assert.True(c, found) {
			return
		}
		assert.Equal(c, attrlifecycle.StateJoining, postState.State)
	}, 5*time.Second, 25*time.Millisecond)

	initStateAfter, ok := readState("initial-pod")
	require.True(t, ok)
	require.Equal(t, attrlifecycle.StateActive, initStateAfter.State)
}

// BenchmarkDirector_HandleResponseBody_EOSOnlyVsAsyncQueue isolates Director
// response-framing overhead across 100 intermediate chunks and 1 EOS; it omits
// PreRequest so both modes follow the same PluginState-miss EOS return path.
func BenchmarkDirector_HandleResponseBody_EOSOnlyVsAsyncQueue(b *testing.B) {
	const chunks = 100
	ctx := newProdLogCtx()
	ep := newIntegrationEndpoint("pod-bench")
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		ProfileResults:     map[string]*fwksched.ProfileRunResult{"decode": {TargetEndpoints: []fwksched.Endpoint{asSchedEndpoint(ep)}}},
	}

	modes := []struct {
		name string
		wrap bool
	}{
		{name: "eos_only_producer", wrap: false},
		{name: "legacy_non_eos_wrapper", wrap: true},
	}

	for _, m := range modes {
		b.Run(m.name, func(b *testing.B) {
			p := newIntegrationProducer(b, "bench-"+m.name, `{"minCompletionsToActivate":8}`)
			_ = p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep})
			var streamPlugin fwkrh.ResponseBodyProcessor = p
			if m.wrap {
				streamPlugin = legacyNonEOSWrapper{inner: p}
			}
			datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{streamPlugin})
			cfg := requestcontrol.NewConfig().WithResponseStreamingPlugins(streamPlugin)
			dir := requestcontrol.NewDirectorWithConfig(nil, stubScheduler{res: res}, nil, nil, cfg, "test-pool")
			req := &fwksched.InferenceRequest{RequestID: "bench-eos"}
			reqCtx := newStreamingReqCtx("bench-eos")
			reqCtx.SchedulingRequest = req
			reqCtx.TargetPod = ep.GetMetadata()
			reqCtx.RequestReceivedTimestamp = time.Now()

			b.ReportAllocs()
			for b.Loop() {
				for range chunks {
					dir.HandleResponseBody(ctx, reqCtx, false)
				}
				dir.HandleResponseBody(ctx, reqCtx, true)
				reqCtx.ResponseBodyStarted = false
			}
		})
	}
}

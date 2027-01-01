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

package models

import (
	"context"
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"net/http"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrmodels "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/models"
	extmodels "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/models"
	srcmodels "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/models"
)

type responderEndpointFactory struct{}

func (responderEndpointFactory) NewEndpoint(_ context.Context, metadata *fwkdl.EndpointMetadata) fwkdl.Endpoint {
	return fwkdl.NewEndpoint(metadata, fwkdl.NewMetrics())
}

func (responderEndpointFactory) UpdateEndpoint(_ context.Context, _ fwkdl.Endpoint) {}

func (responderEndpointFactory) ReleaseEndpoint(_ fwkdl.Endpoint) {}

type nilMetadataEndpoint struct {
	fwkdl.Endpoint
}

func (e *nilMetadataEndpoint) GetMetadata() *fwkdl.EndpointMetadata {
	return nil
}

// endpointWithModels builds a scraped endpoint carrying the given models as its collected attribute.
func endpointWithModels(models ...attrmodels.ModelData) fwkdl.Endpoint {
	ep := fwkdl.NewEndpoint(nil, nil)
	ep.GetAttributes().Put(attrmodels.ModelsAttributeKey, attrmodels.ModelDataCollection(models))
	return ep
}

// endpointWithIDAndModels is endpointWithModels with an explicit endpoint identity, used to assert
// the identity-ordered dedup winner when the same model ID is reported by multiple endpoints.
func endpointWithIDAndModels(id string, models ...attrmodels.ModelData) fwkdl.Endpoint {
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Name: id}}, nil)
	ep.GetAttributes().Put(attrmodels.ModelsAttributeKey, attrmodels.ModelDataCollection(models))
	return ep
}

func endpointWithNilMetadata(models ...attrmodels.ModelData) fwkdl.Endpoint {
	ep := fwkdl.NewEndpoint(nil, nil)
	ep.GetAttributes().Put(attrmodels.ModelsAttributeKey, attrmodels.ModelDataCollection(models))
	return &nilMetadataEndpoint{Endpoint: ep}
}

func TestModelsResponderConcurrentWithPodChurn(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	ds := datastore.NewDatastore(ctx, responderEndpointFactory{})
	stableID := types.NamespacedName{Namespace: "default", Name: "stable"}
	ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{ID: stableID, Address: "10.0.0.1", Port: "8000"})
	stableEndpoints := ds.PodList(datastore.AllPodsPredicate)
	require.Len(t, stableEndpoints, 1)
	stableEndpoints[0].GetAttributes().Put(
		attrmodels.ModelsAttributeKey,
		attrmodels.ModelDataCollection{{ID: "stable-model"}},
	)

	const writers = 4
	const readers = 4
	const iterations = 200

	responder := New()
	errs := make(chan error, readers*iterations)
	var successes atomic.Int64
	var wg sync.WaitGroup
	wg.Add(writers + readers)

	for worker := 0; worker < writers+readers; worker++ {
		go func(worker int) {
			defer wg.Done()
			if worker < writers {
				for iteration := 0; iteration < iterations; iteration++ {
					id := types.NamespacedName{
						Namespace: "default",
						Name:      fmt.Sprintf("pod-%d-%d", worker, iteration),
					}
					ds.EndpointUpsert(ctx, &fwkdl.EndpointMetadata{
						ID:      id,
						Address: fmt.Sprintf("10.0.%d.%d", worker+1, iteration%250+1),
						Port:    "8000",
					})
					for _, endpoint := range ds.PodList(func(endpoint fwkdl.Endpoint) bool {
						return endpoint.GetMetadata().ID == id
					}) {
						endpoint.GetAttributes().Put(
							attrmodels.ModelsAttributeKey,
							attrmodels.ModelDataCollection{{ID: "model-" + id.Name}},
						)
					}
					ds.EndpointDelete(id)
				}
				return
			}

			request := &fwkrh.RequestLine{Method: http.MethodGet, Path: "/v1/models"}
			for iteration := 0; iteration < iterations; iteration++ {
				response, err := responder.Respond(ctx, request, ds.PodList(datastore.AllPodsPredicate))
				if err != nil {
					errs <- fmt.Errorf("worker %d iteration %d: respond: %w", worker, iteration, err)
					continue
				}
				if response == nil {
					errs <- fmt.Errorf("worker %d iteration %d: responder declined", worker, iteration)
					continue
				}
				var decoded extmodels.ModelResponse
				if err := json.Unmarshal(response.Body, &decoded); err != nil {
					errs <- fmt.Errorf("worker %d iteration %d: decode response: %w", worker, iteration, err)
					continue
				}
				if decoded.Object != "list" || len(decoded.Data) == 0 {
					errs <- fmt.Errorf("worker %d iteration %d: invalid model list response", worker, iteration)
					continue
				}
				successes.Add(1)
			}
		}(worker)
	}

	wg.Wait()
	close(errs)
	for err := range errs {
		assert.NoError(t, err)
	}
	assert.Equal(t, int64(readers*iterations), successes.Load())
}

func modelIDs(data []attrmodels.ModelData) []string {
	ids := make([]string, 0, len(data))
	for _, m := range data {
		ids = append(ids, m.ID)
	}
	return ids
}

func unmarshalModelResponse(t *testing.T, body json.RawMessage) extmodels.ModelResponse {
	t.Helper()
	var resp extmodels.ModelResponse
	require.NoError(t, json.Unmarshal(body, &resp))
	return resp
}

func scheduledEndpoint(name string, models ...attrmodels.ModelData) fwksched.Endpoint {
	attributes := fwkdl.NewAttributes()
	if models != nil {
		attributes.Put(attrmodels.ModelsAttributeKey, attrmodels.ModelDataCollection(models))
	}
	return fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Name: name}}, nil, attributes)
}

func TestAggregate_DuplicateModelFromMultipleEndpoints(t *testing.T) {
	t.Parallel()

	endpoints := []fwkdl.Endpoint{
		endpointWithModels(
			attrmodels.ModelData{ID: "base"},
			attrmodels.ModelData{ID: "legal", Parent: "base"},
		),
		endpointWithModels(
			attrmodels.ModelData{ID: "base"},
			attrmodels.ModelData{ID: "finance", Parent: "base"},
		),
		fwkdl.NewEndpoint(nil, nil), // registered but not yet scraped
	}

	body, gotCollected, err := aggregate(endpoints)
	require.NoError(t, err)

	// Two of the three endpoints have been scraped; the unscraped one does not count.
	assert.Equal(t, 2, gotCollected)
	resp := unmarshalModelResponse(t, body)
	assert.Equal(t, "list", resp.Object)
	// Union across endpoints, deduplicated by ID, sorted for stable output.
	assert.Equal(t, []string{"base", "finance", "legal"}, modelIDs(resp.Data))
	for _, m := range resp.Data {
		if m.ID == "legal" || m.ID == "finance" {
			assert.Empty(t, m.Parent, "adapter %q parent must remain internal", m.ID)
		}
	}
}

func TestAggregateOmitsInternalAndUnsetFields(t *testing.T) {
	t.Parallel()

	body, _, err := aggregate([]fwkdl.Endpoint{
		endpointWithModels(attrmodels.ModelData{ID: "legal", Parent: "llama-3-8b"}),
	})
	require.NoError(t, err)

	var response struct {
		Data []map[string]json.RawMessage `json:"data"`
	}
	require.NoError(t, json.Unmarshal(body, &response))
	require.Len(t, response.Data, 1)
	assert.NotContains(t, response.Data[0], "parent")
	assert.NotContains(t, response.Data[0], "shutdown_date")
}

func TestAggregate_DuplicateModelOnSameEndpoint(t *testing.T) {
	t.Parallel()

	// A single endpoint reports the same model ID twice; only the first occurrence is kept.
	endpoints := []fwkdl.Endpoint{
		endpointWithModels(
			attrmodels.ModelData{ID: "base", OwnedBy: "second"},
			attrmodels.ModelData{ID: "base", OwnedBy: "first"},
			attrmodels.ModelData{ID: "unique"},
		),
	}

	body, gotCollected, err := aggregate(endpoints)
	require.NoError(t, err)

	assert.Equal(t, 1, gotCollected)
	resp := unmarshalModelResponse(t, body)
	assert.Equal(t, []string{"base", "unique"}, modelIDs(resp.Data))
	assert.Equal(t, "second", resp.Data[0].OwnedBy)
}

func TestAggregate_PreservesOpenAIFields(t *testing.T) {
	t.Parallel()

	endpoints := []fwkdl.Endpoint{
		endpointWithModels(attrmodels.ModelData{
			ID:           "base",
			Object:       "model",
			Created:      1699999999,
			OwnedBy:      "vllm",
			ShutdownDate: "2026-10-23",
		}),
	}

	body, _, err := aggregate(endpoints)
	require.NoError(t, err)

	resp := unmarshalModelResponse(t, body)
	require.Len(t, resp.Data, 1)
	assert.Equal(t, attrmodels.ModelData{
		ID:           "base",
		Object:       "model",
		Created:      1699999999,
		OwnedBy:      "vllm",
		ShutdownDate: "2026-10-23",
	}, resp.Data[0])
}

func TestAggregate_DeterministicDedupWinner(t *testing.T) {
	t.Parallel()

	// The same model ID is reported by two endpoints with differing metadata. The lower-ID
	// endpoint's entry wins because aggregate sorts by endpoint identity before deduping;
	// ep-b is listed first here to prove ordering, not slice position, determines the winner.
	endpoints := []fwkdl.Endpoint{
		endpointWithIDAndModels("ep-b", attrmodels.ModelData{ID: "shared", OwnedBy: "from-b", Created: 200}),
		endpointWithIDAndModels("ep-a", attrmodels.ModelData{ID: "shared", OwnedBy: "from-a", Created: 100}),
	}

	body, _, err := aggregate(endpoints)
	require.NoError(t, err)

	resp := unmarshalModelResponse(t, body)
	require.Len(t, resp.Data, 1)
	assert.Equal(t, attrmodels.ModelData{ID: "shared", OwnedBy: "from-a", Created: 100}, resp.Data[0])
}

func TestAggregate_DoesNotReorderCallerSlice(t *testing.T) {
	t.Parallel()

	// The caller owns the slice it passes; aggregate sorts a copy.
	first := endpointWithIDAndModels("ep-b", attrmodels.ModelData{ID: "b"})
	endpoints := []fwkdl.Endpoint{first, endpointWithIDAndModels("ep-a", attrmodels.ModelData{ID: "a"})}

	_, _, err := aggregate(endpoints)
	require.NoError(t, err)

	assert.Same(t, first, endpoints[0])
}

func TestAggregate_NoEndpoints(t *testing.T) {
	t.Parallel()

	body, gotCollected, err := aggregate(nil)
	require.NoError(t, err)

	assert.Equal(t, 0, gotCollected)
	assert.Nil(t, body)
}

func TestAggregate_SkipsNilEndpointsAndHandlesNilMetadata(t *testing.T) {
	t.Parallel()

	var nilEndpoint fwkdl.Endpoint
	body, gotCollected, err := aggregate([]fwkdl.Endpoint{
		nilEndpoint,
		endpointWithNilMetadata(attrmodels.ModelData{ID: "model"}),
	})

	require.NoError(t, err)
	assert.Equal(t, 1, gotCollected)
	assert.Equal(t, []string{"model"}, modelIDs(unmarshalModelResponse(t, body).Data))
}

func TestAggregate_NotScrapedYet(t *testing.T) {
	t.Parallel()

	// Endpoints are registered but none have been scraped yet (no attribute key present).
	endpoints := []fwkdl.Endpoint{
		fwkdl.NewEndpoint(nil, nil),
		fwkdl.NewEndpoint(nil, nil),
	}

	_, gotCollected, err := aggregate(endpoints)
	require.NoError(t, err)

	assert.Equal(t, 0, gotCollected)
}

func TestRespond_AnswersModelList(t *testing.T) {
	t.Parallel()

	endpoints := []fwkdl.Endpoint{endpointWithModels(attrmodels.ModelData{ID: "base"})}

	resp, err := New().Respond(context.Background(),
		&fwkrh.RequestLine{Method: http.MethodGet, Path: "/v1/models"}, endpoints)

	require.NoError(t, err)
	require.NotNil(t, resp)
	assert.Equal(t, http.StatusOK, resp.StatusCode)
	assert.Equal(t, "application/json", resp.Headers["content-type"])
	assert.Equal(t, []string{"base"}, modelIDs(unmarshalModelResponse(t, resp.Body).Data))
}

func TestRespond_EmptyModelList(t *testing.T) {
	t.Parallel()

	empty := endpointWithModels(attrmodels.ModelDataCollection{}...)
	req := &fwkrh.RequestLine{Method: http.MethodGet, Path: reqcommon.PathModels}
	resp, err := New().Respond(t.Context(), req, []fwkdl.Endpoint{empty})

	require.NoError(t, err)
	require.NotNil(t, resp)
	assert.Equal(t, http.StatusOK, resp.StatusCode)
	assert.JSONEq(t, `{"object":"list","data":[]}`, string(resp.Body))
}

func TestRespond_SkipsModelEntriesWithoutID(t *testing.T) {
	t.Parallel()

	endpoints := []fwkdl.Endpoint{endpointWithModels(
		attrmodels.ModelData{},
		attrmodels.ModelData{ID: "base"},
	)}

	resp, err := New().Respond(context.Background(),
		&fwkrh.RequestLine{Method: http.MethodGet, Path: "/v1/models"}, endpoints)

	require.NoError(t, err)
	require.NotNil(t, resp)
	assert.Equal(t, []string{"base"}, modelIDs(unmarshalModelResponse(t, resp.Body).Data))
}

func TestRespond_TrailingSlash(t *testing.T) {
	t.Parallel()

	endpoints := []fwkdl.Endpoint{endpointWithModels(attrmodels.ModelData{ID: "base"})}

	resp, err := New().Respond(context.Background(),
		&fwkrh.RequestLine{Method: http.MethodGet, Path: "/v1/models/"}, endpoints)

	require.NoError(t, err)
	assert.NotNil(t, resp)
}

func TestRespond_Declines(t *testing.T) {
	t.Parallel()

	endpoints := []fwkdl.Endpoint{endpointWithModels(attrmodels.ModelData{ID: "base"})}

	tests := []struct {
		name    string
		request *fwkrh.RequestLine
	}{
		{"wrong method", &fwkrh.RequestLine{Method: http.MethodPost, Path: "/v1/models"}},
		{"wrong path", &fwkrh.RequestLine{Method: http.MethodGet, Path: "/v1/chat/completions"}},
		{"path prefix only", &fwkrh.RequestLine{Method: http.MethodGet, Path: "/v1/models/base"}},
		{"nil request", nil},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			resp, err := New().Respond(context.Background(), tt.request, endpoints)
			require.NoError(t, err)
			assert.Nil(t, resp, "responder must decline so the request is routed normally")
		})
	}
}

func TestRespond_UnavailableBeforeFirstScrape(t *testing.T) {
	t.Parallel()

	// Both a missing attribute and a dynamic attribute returning a nil list
	// must leave the endpoint unreported.
	pending := fwkdl.NewEndpoint(nil, nil)
	fwkdl.NewSlot[*fwkdl.DynamicAttribute](attrmodels.ModelsAttributeKey).Put(pending.GetAttributes(), &fwkdl.DynamicAttribute{
		Get: func() fwkdl.Cloneable { return attrmodels.ModelDataCollection(nil) },
	})
	endpoints := []fwkdl.Endpoint{fwkdl.NewEndpoint(nil, nil), pending}

	resp, err := New().Respond(context.Background(),
		&fwkrh.RequestLine{Method: http.MethodGet, Path: "/v1/models"}, endpoints)

	assert.Nil(t, resp)
	require.Error(t, err)
	assert.Equal(t, errcommon.ServiceUnavailable, errcommon.CanonicalCode(err))
}

func TestScreenUsesPerEndpointModelData(t *testing.T) {
	t.Parallel()

	servingBase := scheduledEndpoint("pod-a", attrmodels.ModelData{ID: "base"})
	servingAdapter := scheduledEndpoint("pod-b", attrmodels.ModelData{ID: "base"}, attrmodels.ModelData{ID: "adapter", Parent: "base"})
	otherModel := scheduledEndpoint("pod-c", attrmodels.ModelData{ID: "base2"})
	unlisted := scheduledEndpoint("pod-d")

	tests := []struct {
		name      string
		target    string
		endpoints []fwksched.Endpoint
		want      []fwksched.Endpoint
		outcome   string
	}{
		{name: "base model on both endpoints", target: "base", endpoints: []fwksched.Endpoint{servingBase, servingAdapter}, want: []fwksched.Endpoint{servingBase, servingAdapter}, outcome: outcomeBase},
		{name: "adapter on one endpoint", target: "adapter", endpoints: []fwksched.Endpoint{servingBase, servingAdapter}, want: []fwksched.Endpoint{servingAdapter}, outcome: outcomeAdapter},
		{name: "adapter with unscraped endpoint", target: "adapter", endpoints: []fwksched.Endpoint{servingBase, servingAdapter, unlisted}, want: []fwksched.Endpoint{servingAdapter}, outcome: outcomeAdapter},
		{name: "base model on one endpoint", target: "base", endpoints: []fwksched.Endpoint{servingBase, otherModel}, want: []fwksched.Endpoint{servingBase}, outcome: outcomeBase},
		{name: "base model with unscraped endpoint", target: "base", endpoints: []fwksched.Endpoint{servingBase, unlisted}, want: []fwksched.Endpoint{servingBase, unlisted}, outcome: outcomeBase},
		{name: "no model data", target: "anything", endpoints: []fwksched.Endpoint{unlisted}, want: []fwksched.Endpoint{unlisted}, outcome: outcomeUnreported},
		{name: "different base model on one endpoint", target: "base2", endpoints: []fwksched.Endpoint{servingBase, servingAdapter, otherModel, unlisted}, want: []fwksched.Endpoint{otherModel, unlisted}, outcome: outcomeBase},
		{name: "no match with unscraped endpoint", target: "base", endpoints: []fwksched.Endpoint{otherModel, unlisted}, want: []fwksched.Endpoint{unlisted}, outcome: outcomeUnreported},
		{name: "unknown target with collected data", target: "missing", endpoints: []fwksched.Endpoint{servingBase, servingAdapter, otherModel}, want: []fwksched.Endpoint{servingBase, servingAdapter, otherModel}, outcome: outcomeNotFound},
		{name: "empty target keeps all endpoints", target: "", endpoints: []fwksched.Endpoint{servingBase, servingAdapter, otherModel, unlisted}, want: []fwksched.Endpoint{servingBase, servingAdapter, otherModel, unlisted}, outcome: outcomeNotApplicable},
		{name: "empty endpoint pool", target: "anything", endpoints: nil, want: nil, outcome: outcomeNotFound},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			request := &fwksched.InferenceRequest{TargetModel: test.target}
			// Each case records under its own plugin name, cleared first so the
			// test can run more than once in a process.
			screener := New().WithName("screen-" + test.name)
			screenDecisions.DeletePartialMatch(prometheus.Labels{"plugin_name": screener.TypedName().Name})
			got := screener.Screen(t.Context(), request, test.endpoints)
			require.Len(t, got, len(test.want))
			for i := range test.want {
				assert.Same(t, test.want[i], got[i])
			}
			model := test.target
			if model == "" {
				model = "unknown"
			}
			for _, outcome := range []string{outcomeAdapter, outcomeBase, outcomeUnreported, outcomeNotFound, outcomeNotApplicable} {
				want := 0.0
				if outcome == test.outcome {
					want = 1
				}
				assert.Equal(t, want, testutil.ToFloat64(screenDecisions.WithLabelValues(screener.TypedName().Name, model, outcome)), outcome)
			}
		})
	}
}

type countingPeekEndpoint struct {
	fwksched.Endpoint
	peeks, gets int
}

func (e *countingPeekEndpoint) Get(key fwkplugin.DataKey) (fwkdl.Cloneable, bool) {
	e.gets++
	return e.Endpoint.Get(key)
}

func (e *countingPeekEndpoint) Peek(key fwkplugin.DataKey) (fwkdl.Cloneable, bool) {
	e.peeks++
	type peeker interface {
		Peek(fwkplugin.DataKey) (fwkdl.Cloneable, bool)
	}
	if p, ok := e.Endpoint.(peeker); ok {
		return p.Peek(key)
	}
	return e.Endpoint.Get(key)
}

type endpointWithAttributes struct {
	fwkdl.Endpoint
	attrs fwkdl.AttributeMap
}

func (e endpointWithAttributes) GetAttributes() fwkdl.AttributeMap { return e.attrs }

func TestRespondModelAttributeAccess(t *testing.T) {
	t.Parallel()

	type getOnlyAttrs struct{ fwkdl.AttributeMap }
	listed := &countingPeekEndpoint{Endpoint: scheduledEndpoint("pod-a", attrmodels.ModelData{ID: "base"})}
	missing := &countingPeekEndpoint{Endpoint: scheduledEndpoint("pod-b")}
	fallback := &countingPeekEndpoint{Endpoint: scheduledEndpoint("pod-c", attrmodels.ModelData{ID: "adapter", Parent: "base"})}
	endpoints := []fwkdl.Endpoint{
		endpointWithAttributes{fwkdl.NewEndpoint(listed.GetMetadata(), nil), listed},
		endpointWithAttributes{fwkdl.NewEndpoint(missing.GetMetadata(), nil), missing},
		endpointWithAttributes{fwkdl.NewEndpoint(fallback.GetMetadata(), nil), getOnlyAttrs{fallback}},
	}

	req := &fwkrh.RequestLine{Method: http.MethodGet, Path: reqcommon.PathModels}
	resp, err := New().Respond(t.Context(), req, endpoints)
	require.NoError(t, err)
	require.NotNil(t, resp)
	assert.Equal(t, []string{"adapter", "base"}, modelIDs(unmarshalModelResponse(t, resp.Body).Data))
	for _, ep := range []*countingPeekEndpoint{listed, missing} {
		assert.Equal(t, 1, ep.peeks, "Peek calls for %s", ep.GetMetadata().ID.Name)
		assert.Zero(t, ep.gets, "Get calls for %s", ep.GetMetadata().ID.Name)
	}
	assert.Equal(t, 1, fallback.gets)
	assert.Zero(t, fallback.peeks)
}

func TestScreenModelAttributeAccess(t *testing.T) {
	screener := New().WithName("screen-attribute-access")
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{screener})

	for _, test := range []struct {
		name                string
		scoped, getOnly     bool
		wantPeeks, wantGets int
	}{
		{name: "direct", wantPeeks: 1},
		{name: "scoped", scoped: true, wantPeeks: 1},
		{name: "get_only", getOnly: true, wantGets: 1},
	} {
		adapter := &countingPeekEndpoint{Endpoint: scheduledEndpoint("pod-a", attrmodels.ModelData{ID: "adapter", Parent: "base"})}
		unlisted := &countingPeekEndpoint{Endpoint: scheduledEndpoint("pod-b")}
		endpoints := []fwksched.Endpoint{adapter, unlisted}
		switch {
		case test.scoped:
			endpoints, _ = datalayer.Scope(logr.Discard(), fwkrh.ScreenerExtensionPoint, screener, endpoints)
		case test.getOnly:
			type getOnlyEndpoint struct{ fwksched.Endpoint }
			endpoints = []fwksched.Endpoint{&getOnlyEndpoint{adapter}, &getOnlyEndpoint{unlisted}}
		}

		t.Run(test.name, func(t *testing.T) {
			request := &fwksched.InferenceRequest{TargetModel: "adapter"}
			got := screener.Screen(t.Context(), request, endpoints)
			for _, ep := range []*countingPeekEndpoint{adapter, unlisted} {
				assert.Equal(t, test.wantPeeks, ep.peeks, "Peek calls for %s", ep.GetMetadata().ID.Name)
				assert.Equal(t, test.wantGets, ep.gets, "Get calls for %s", ep.GetMetadata().ID.Name)
			}
			require.Len(t, got, 1)
			assert.Same(t, endpoints[0], got[0])
		})
	}
}

func TestConsumesModelAttributeOptionally(t *testing.T) {
	t.Parallel()

	// Optional, not required: RegisterDependencies supplies the producer, and required keys
	// are resolved before plugins register their dependencies.
	deps := New().Consumes()

	require.Contains(t, deps.Optional, attrmodels.ModelsAttributeKey)
	assert.Empty(t, deps.Required)
}

func TestRegisterDependenciesCreatesModelsSource(t *testing.T) {
	t.Parallel()

	var recorder fakeRegistrar
	require.NoError(t, New().RegisterDependencies(&recorder))

	require.Len(t, recorder.registered, 1)
	got := recorder.registered[0]
	assert.Equal(t, srcmodels.ModelsDataSourceType, got.SourceType)
	assert.NotNil(t, got.Extractor, "the extractor must be supplied, not left to config")
	assert.NotNil(t, got.DefaultSource, "the source must be auto-created when absent")
}

type fakeRegistrar struct {
	registered []fwkdl.PendingRegistration
}

func (f *fakeRegistrar) Register(reg fwkdl.PendingRegistration) error {
	f.registered = append(f.registered, reg)
	return nil
}

func BenchmarkRespond(b *testing.B) {
	for _, tc := range []struct {
		endpoints, shared, unique int
	}{
		{8, 1, 0},
		{512, 1, 0},
		{512, 64, 0},
		{512, 56, 8},
		{512, 0, 64},
	} {
		name := fmt.Sprintf("endpoints_%d_shared_%d_unique_%d", tc.endpoints, tc.shared, tc.unique)
		b.Run(name, func(b *testing.B) {
			endpoints := make([]fwkdl.Endpoint, tc.endpoints)
			order := rand.New(rand.NewPCG(1, 2)).Perm(tc.endpoints)
			for i, pod := range order {
				models := make([]attrmodels.ModelData, tc.shared+tc.unique)
				for j := range models {
					id := j
					if j >= tc.shared {
						id += pod * tc.unique
					}
					models[j] = attrmodels.ModelData{
						ID:      fmt.Sprintf("model-%05d", id),
						Object:  "model",
						Created: 1699999999,
						OwnedBy: "vllm",
					}
				}
				endpoints[i] = endpointWithIDAndModels(fmt.Sprintf("pod-%04d", pod), models...)
			}

			responder := New()
			req := &fwkrh.RequestLine{Method: http.MethodGet, Path: reqcommon.PathModels}
			b.ReportAllocs()
			for b.Loop() {
				resp, err := responder.Respond(b.Context(), req, endpoints)
				if err != nil {
					b.Fatal(err)
				}
				if resp == nil || resp.StatusCode != http.StatusOK {
					b.Fatal("expected a successful model list response")
				}
			}
		})
	}
}

func BenchmarkScreen(b *testing.B) {
	for _, count := range []int{1, 64} {
		b.Run(fmt.Sprintf("models_%d", count), func(b *testing.B) {
			models := make([]attrmodels.ModelData, count)
			for i := range models {
				models[i].ID = fmt.Sprintf("model-%d", i)
			}
			endpoints := make([]fwksched.Endpoint, 512)
			for i := range endpoints {
				endpoints[i] = scheduledEndpoint(fmt.Sprintf("pod-%d", i), models...)
			}
			screener := New()
			request := &fwksched.InferenceRequest{TargetModel: models[count-1].ID}
			b.ReportAllocs()
			for b.Loop() {
				screener.Screen(b.Context(), request, endpoints)
			}
		})
	}
}

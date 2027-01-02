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

/*
Copyright 2026 llm-d Authors.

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
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentlineage"
)

// TestConfig_OrderPlugins_AgentLineageAfterTenantProducer verifies that agent-lineage, which
// scopes lineage by the fairness ID, runs after a processor that sets the tenant, even when the
// producer's name sorts after it.
func TestConfig_OrderPlugins_AgentLineageAfterTenantProducer(t *testing.T) {
	lineage, err := agentlineage.PluginFactory("agent-lineage", nil, nil)
	require.NoError(t, err)
	producer := &overrideRequestHeaderPlugin{name: "zzz-tenant"}

	cfg := NewConfig()
	cfg.AddPlugins(lineage, producer)
	sorted, err := datalayer.ValidateAndOrderDataDependencies([]fwkplugin.Plugin{lineage, producer})
	require.NoError(t, err)
	cfg.OrderPlugins(sorted)

	assert.Equal(t, []string{"zzz-tenant/mock-override", "agent-lineage/agent-lineage"}, names(cfg.requestHeaderPlugins))
}

// orderTestData is the payload type exchanged between the producer and consumer
// mocks below. buildDAG compares produced and consumed types, so both sides must
// declare the same one.
type orderTestData struct{}

func (d *orderTestData) Clone() fwkdl.Cloneable { return &orderTestData{} }

var errResponderNotImplemented = errors.New("responder not implemented")

// hookPlugin implements every requestcontrol extension point plus Produces and
// Consumes, so a single instance lands on all Config hook lists and is ranked
// by the data-dependency DAG. Leaving produces or consumes nil makes the instance
// a pure consumer or a pure producer respectively.
type hookPlugin struct {
	name     string
	produces map[fwkplugin.DataKey]any
	consumes map[fwkplugin.DataKey]any
}

func (p *hookPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Name: p.name, Type: "mock"}
}
func (p *hookPlugin) Produces() map[fwkplugin.DataKey]any { return p.produces }
func (p *hookPlugin) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{Required: p.consumes}
}
func (p *hookPlugin) Produce(_ context.Context, _ *fwksched.InferenceRequest, _ []fwksched.Endpoint) error {
	return nil
}
func (p *hookPlugin) PreRequest(_ context.Context, _ *fwksched.InferenceRequest, _ *fwksched.SchedulingResult) error {
	return nil
}
func (p *hookPlugin) RequestHeader(_ context.Context, _ *fwksched.InferenceRequest) error { return nil }
func (p *hookPlugin) Screen(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	return endpoints
}
func (p *hookPlugin) ResponseHeader(_ context.Context, _ *fwksched.InferenceRequest, _ *fwkrh.Response, _ *fwkdl.EndpointMetadata) {
}
func (p *hookPlugin) ResponseBody(_ context.Context, _ *fwksched.InferenceRequest, _ *fwkrh.Response, _ *fwkdl.EndpointMetadata) {
}
func (p *hookPlugin) Admit(_ context.Context, _ *fwksched.InferenceRequest, _ []fwksched.Endpoint) error {
	return nil
}
func (p *hookPlugin) Respond(_ context.Context, _ *fwkrh.RequestLine, _ []fwkdl.Endpoint) (*fwkrh.LocalResponse, error) {
	return nil, errResponderNotImplemented
}

// unrankedPlugin implements a hook but is neither a producer nor a consumer, so
// the data-dependency DAG never ranks it. Ordering must not drop it.
type unrankedPlugin struct {
	name string
}

func (p *unrankedPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Name: p.name, Type: "mock"}
}
func (p *unrankedPlugin) PreRequest(_ context.Context, _ *fwksched.InferenceRequest, _ *fwksched.SchedulingResult) error {
	return nil
}
func (p *unrankedPlugin) Respond(_ context.Context, _ *fwkrh.RequestLine, _ []fwkdl.Endpoint) (*fwkrh.LocalResponse, error) {
	return nil, errResponderNotImplemented
}

// Compile-time proof that the mocks still satisfy every extension point. Without
// these, an interface change upstream would silently drop a mock from a hook list
// and leave the matrix below asserting on empty slices.
var (
	_ fwkrh.RequestHeaderProcessor  = &hookPlugin{}
	_ fwkrh.Screener                = &hookPlugin{}
	_ fwkrh.Admitter                = &hookPlugin{}
	_ fwkrh.DataProducer            = &hookPlugin{}
	_ fwkrh.PreRequest              = &hookPlugin{}
	_ fwkrh.ResponseHeaderProcessor = &hookPlugin{}
	_ fwkrh.ResponseBodyProcessor   = &hookPlugin{}
	_ fwkrh.Responder               = &hookPlugin{}
	_ fwkrh.PreRequest              = &unrankedPlugin{}
	_ fwkrh.Responder               = &unrankedPlugin{}
)

func names[T interface{ TypedName() fwkplugin.TypedName }](plugins []T) []string {
	result := make([]string, 0, len(plugins))
	for _, p := range plugins {
		result = append(result, p.TypedName().String())
	}
	return result
}

// TestConfig_OrderPlugins_AllHookLists drives the ordering path the runner uses
// (parseConfigurationPhaseTwo: AddPlugins over the handle's plugins, then apply the
// data-dependency order) and asserts every extension point honours the DAG, not
// just Produce.
func TestConfig_OrderPlugins_AllHookLists(t *testing.T) {
	key := fwkplugin.NewDataKey("orderTestData", "mock")
	producer := &hookPlugin{name: "P", produces: map[fwkplugin.DataKey]any{key: &orderTestData{}}}
	consumer := &hookPlugin{name: "C", consumes: map[fwkplugin.DataKey]any{key: &orderTestData{}}}
	unranked := &unrankedPlugin{name: "U"}

	cfg := NewConfig()
	// Deliberately consumer-first: this is the order GetAllPlugins may hand over,
	// since it ranges a map.
	cfg.AddPlugins(consumer, unranked, producer)

	sorted, err := datalayer.ValidateAndOrderDataDependencies([]fwkplugin.Plugin{consumer, unranked, producer})
	require.NoError(t, err)
	require.Equal(t, []string{"P/mock", "C/mock"}, sorted,
		"DAG must rank the producer before the consumer and must not rank the unranked plugin")

	cfg.OrderPlugins(sorted)

	testCases := []struct {
		name string
		got  []string
		want []string
	}{
		{
			// The regression from #1856: a consumer's PreRequest ran before the
			// producer's, depending on map order.
			name: "preRequest orders producer before consumer and keeps unranked plugins",
			got:  names(cfg.preRequestPlugins),
			want: []string{"P/mock", "C/mock", "U/mock"},
		},
		{
			name: "requestHeader orders producer before consumer",
			got:  names(cfg.requestHeaderPlugins),
			want: []string{"P/mock", "C/mock"},
		},
		{
			// Added by #2259 after this change was first written; the extension
			// point is covered by the same rule as the others.
			name: "screeners order producer before consumer",
			got:  names(cfg.screeners),
			want: []string{"P/mock", "C/mock"},
		},
		{
			name: "responseReceived orders producer before consumer",
			got:  names(cfg.responseReceivedPlugins),
			want: []string{"P/mock", "C/mock"},
		},
		{
			name: "responseStreaming orders producer before consumer",
			got:  names(cfg.responseStreamingPlugins),
			want: []string{"P/mock", "C/mock"},
		},
		{
			name: "admission orders producer before consumer",
			got:  names(cfg.admissionPlugins),
			want: []string{"P/mock", "C/mock"},
		},
		{
			// Already correct before this change; guards against regressing it.
			name: "dataProducer orders producer before consumer",
			got:  names(cfg.dataProducerPlugins),
			want: []string{"P/mock", "C/mock"},
		},
		{
			name: "responders order producer before consumer and keeps unranked plugins",
			got:  names(cfg.responders),
			want: []string{"P/mock", "C/mock", "U/mock"},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, tc.got)
		})
	}
}

// TestConfig_OrderPlugins_EdgeCases covers the boundaries the DAG path can hand to
// OrderPlugins: nothing configured, nothing ranked, and names for plugins that are
// not on a given list.
func TestConfig_OrderPlugins_EdgeCases(t *testing.T) {
	key := fwkplugin.NewDataKey("orderTestData", "mock")

	testCases := []struct {
		name        string
		plugins     []fwkplugin.Plugin
		sortedNames []string
		wantPreReq  []string
	}{
		{
			name:        "empty config with empty order",
			plugins:     nil,
			sortedNames: nil,
			wantPreReq:  []string{},
		},
		{
			name:        "no plugin is ranked: unranked plugins are kept, sorted by name",
			plugins:     []fwkplugin.Plugin{&unrankedPlugin{name: "U2"}, &unrankedPlugin{name: "U1"}},
			sortedNames: nil,
			wantPreReq:  []string{"U1/mock", "U2/mock"},
		},
		{
			name:        "order contains names absent from the config",
			plugins:     []fwkplugin.Plugin{&unrankedPlugin{name: "U1"}},
			sortedNames: []string{"ghost/mock", "U1/mock"},
			wantPreReq:  []string{"U1/mock"},
		},
		{
			name: "ranked and unranked mixed: ranked first, unranked appended by name",
			plugins: []fwkplugin.Plugin{
				&unrankedPlugin{name: "U2"},
				&hookPlugin{name: "C", consumes: map[fwkplugin.DataKey]any{key: &orderTestData{}}},
				&unrankedPlugin{name: "U1"},
				&hookPlugin{name: "P", produces: map[fwkplugin.DataKey]any{key: &orderTestData{}}},
			},
			sortedNames: []string{"P/mock", "C/mock"},
			wantPreReq:  []string{"P/mock", "C/mock", "U1/mock", "U2/mock"},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := NewConfig()
			cfg.AddPlugins(tc.plugins...)
			cfg.OrderPlugins(tc.sortedNames)
			assert.Equal(t, tc.wantPreReq, names(cfg.preRequestPlugins))
		})
	}
}

// TestConfig_OrderPlugins_InputOrderIndependent is the core #1856/#2040 invariant:
// AddPlugins receives plugins in Go's randomized map-iteration order (from
// GetAllPlugins), so the ordered hook lists must be a pure function of the DAG and
// the plugin names, not of the order plugins were handed over. Each fixed permutation
// below stands in for one possible map-iteration order and must produce the same
// result.
func TestConfig_OrderPlugins_InputOrderIndependent(t *testing.T) {
	key := fwkplugin.NewDataKey("orderTestData", "mock")
	// Base set indexed for permutation: 0=P (producer), 1=C (consumer), 2=U1, 3=U2.
	newSet := func() []fwkplugin.Plugin {
		return []fwkplugin.Plugin{
			&hookPlugin{name: "P", produces: map[fwkplugin.DataKey]any{key: &orderTestData{}}},
			&hookPlugin{name: "C", consumes: map[fwkplugin.DataKey]any{key: &orderTestData{}}},
			&unrankedPlugin{name: "U1"},
			&unrankedPlugin{name: "U2"},
		}
	}
	// Producer before consumer (DAG); unranked appended by name. Identical for every
	// input order.
	wantPreReq := []string{"P/mock", "C/mock", "U1/mock", "U2/mock"}
	wantRanked := []string{"P/mock", "C/mock"} // lists the unranked plugins do not join

	permutations := [][]int{
		{0, 1, 2, 3},
		{3, 2, 1, 0},
		{1, 3, 0, 2},
		{2, 0, 3, 1},
	}
	for _, perm := range permutations {
		t.Run(fmt.Sprintf("input order %v", perm), func(t *testing.T) {
			base := newSet()
			shuffled := make([]fwkplugin.Plugin, len(perm))
			for i, idx := range perm {
				shuffled[i] = base[idx]
			}

			cfg := NewConfig()
			cfg.AddPlugins(shuffled...)
			sorted, err := datalayer.ValidateAndOrderDataDependencies(shuffled)
			require.NoError(t, err)
			cfg.OrderPlugins(sorted)

			assert.Equal(t, wantPreReq, names(cfg.preRequestPlugins), "preRequest")
			assert.Equal(t, wantRanked, names(cfg.requestHeaderPlugins), "requestHeader")
			assert.Equal(t, wantRanked, names(cfg.screeners), "screeners")
			assert.Equal(t, wantRanked, names(cfg.admissionPlugins), "admission")
			assert.Equal(t, wantRanked, names(cfg.responseReceivedPlugins), "responseReceived")
			assert.Equal(t, wantRanked, names(cfg.responseStreamingPlugins), "responseStreaming")
			assert.Equal(t, wantRanked, names(cfg.dataProducerPlugins), "dataProducer")
			assert.Equal(t, wantPreReq, names(cfg.responders), "responders")
		})
	}
}

func TestConfig_OrderPlugins_WithResponders(t *testing.T) {
	t.Parallel()

	first := &unrankedPlugin{name: "B"}
	second := &unrankedPlugin{name: "A"}
	cfg := NewConfig().WithResponders(first, second)

	cfg.OrderPlugins(nil)

	assert.Equal(t, []string{"A/mock", "B/mock"}, names(cfg.Responders()))
}

// TestConfig_OrderPluginsByExtensionPoint gives one plugin set a different
// order at each extension point, which is what ordering per extension point
// buys over one order for the whole Config.
func TestConfig_OrderPluginsByExtensionPoint(t *testing.T) {
	t.Parallel()

	a, b := &hookPlugin{name: "A"}, &hookPlugin{name: "B"}
	c, d := &hookPlugin{name: "C"}, &hookPlugin{name: "D"}

	cfg := NewConfig()
	cfg.AddPlugins(a, b, c, d)
	// Two producers per phase, so one DataProducer order has to rank both lists.
	cfg.ApplyDataProducerPhases(map[string]fwkrh.DataProducerPhase{
		"A": fwkrh.DataProducerPhaseRequestHandling,
		"C": fwkrh.DataProducerPhaseRequestHandling,
	})

	cfg.OrderPluginsByExtensionPoint(map[string][]string{
		fwkrh.DataProducerExtensionPoint: {"D/mock", "C/mock", "B/mock", "A/mock"},
		fwkrh.PreRequestExtensionPoint:   {"A/mock", "B/mock", "C/mock", "D/mock"},
		// Withheld for the response hooks, so an order given for them is ignored.
		fwkrh.ResponseReceivedExtensionPoint:  {"D/mock", "C/mock", "B/mock", "A/mock"},
		fwkrh.ResponseStreamingExtensionPoint: {"D/mock", "C/mock", "B/mock", "A/mock"},
	})

	byName := []string{"A/mock", "B/mock", "C/mock", "D/mock"}

	t.Run("data_producer_and_prerequest_take_opposite_orders", func(t *testing.T) {
		assert.Equal(t, byName, names(cfg.preRequestPlugins))
		assert.Equal(t, []string{"C/mock", "A/mock"}, names(cfg.requestHandlingDataProducers))
		assert.Equal(t, []string{"D/mock", "B/mock"}, names(cfg.dataProducerPlugins))
	})

	t.Run("both_data_producer_phases_take_the_one_data_producer_order", func(t *testing.T) {
		// Concatenating the two phases reproduces the declared order, so neither
		// list fell back to name order.
		both := names(cfg.requestHandlingDataProducers)
		both = append(both, names(cfg.dataProducerPlugins)...)
		assert.Equal(t, []string{"C/mock", "A/mock", "D/mock", "B/mock"}, both)
	})

	t.Run("response_lists_stay_name_sorted", func(t *testing.T) {
		assert.Equal(t, byName, names(cfg.responders))
		assert.Equal(t, byName, names(cfg.responseReceivedPlugins))
		assert.Equal(t, byName, names(cfg.responseStreamingPlugins))
	})
}

// TestConfig_Validate_RequestOverrideProducers covers the startup check that at
// most one RequestHeaderProcessor declares PriorityKey or TenantKey in Produces().
// Two producers would mean the last one in execution order silently wins.
func TestConfig_Validate_RequestOverrideProducers(t *testing.T) {
	priority := func(name string) *hookPlugin {
		return &hookPlugin{name: name, produces: map[fwkplugin.DataKey]any{fwkrh.PriorityKey: 0}}
	}
	tenant := func(name string) *hookPlugin {
		return &hookPlugin{name: name, produces: map[fwkplugin.DataKey]any{fwkrh.TenantKey: ""}}
	}
	both := func(name string) *hookPlugin {
		return &hookPlugin{name: name, produces: map[fwkplugin.DataKey]any{
			fwkrh.PriorityKey: 0,
			fwkrh.TenantKey:   "",
		}}
	}
	// declares an unrelated key: must not count as a request-override producer.
	unrelated := func(name string) *hookPlugin {
		return &hookPlugin{name: name, produces: map[fwkplugin.DataKey]any{
			fwkplugin.NewDataKey("unrelated", "mock"): struct{}{},
		}}
	}
	// A RequestHeaderProcessor that produces nothing.
	nonProducer := &hookPlugin{name: "no-op"}

	rejected := []struct {
		name     string
		plugins  []fwkplugin.Plugin
		wantErrs []string
	}{
		{
			name:    "two_priority_key_producers",
			plugins: []fwkplugin.Plugin{priority("aaa"), priority("bbb")},
			wantErrs: []string{
				"requesthandling.PriorityKey is declared in Produces() by more than one RequestHeaderProcessor (aaa/mock, bbb/mock)",
			},
		},
		{
			name:    "two_tenant_key_producers",
			plugins: []fwkplugin.Plugin{tenant("aaa"), tenant("bbb")},
			wantErrs: []string{
				"requesthandling.TenantKey is declared in Produces() by more than one RequestHeaderProcessor (aaa/mock, bbb/mock)",
			},
		},
		{
			name:    "duplicate_of_both_keys_reports_both",
			plugins: []fwkplugin.Plugin{both("aaa"), both("bbb")},
			wantErrs: []string{
				"requesthandling.PriorityKey",
				"requesthandling.TenantKey",
			},
		},
	}
	for _, tc := range rejected {
		t.Run(tc.name, func(t *testing.T) {
			cfg := NewConfig()
			cfg.AddPlugins(tc.plugins...)

			err := cfg.Validate()

			require.Error(t, err)
			for _, want := range tc.wantErrs {
				assert.Contains(t, err.Error(), want)
			}
		})
	}

	accepted := []struct {
		name    string
		plugins []fwkplugin.Plugin
	}{
		{
			name:    "one_producer_of_each_key",
			plugins: []fwkplugin.Plugin{priority("aaa"), tenant("bbb")},
		},
		{
			name:    "one_plugin_producing_both_keys",
			plugins: []fwkplugin.Plugin{both("aaa"), nonProducer},
		},
		{
			name:    "producer_of_an_unrelated_key_is_ignored",
			plugins: []fwkplugin.Plugin{priority("aaa"), unrelated("bbb")},
		},
		{
			name:    "no_producers",
			plugins: []fwkplugin.Plugin{nonProducer},
		},
	}
	for _, tc := range accepted {
		t.Run(tc.name, func(t *testing.T) {
			cfg := NewConfig()
			cfg.AddPlugins(tc.plugins...)

			require.NoError(t, cfg.Validate())
		})
	}
}

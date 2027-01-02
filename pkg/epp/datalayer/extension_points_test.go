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

package datalayer

import (
	"context"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// mockProducerPreRequest implements both DataProducer and PreRequest, the
// shape eight configured plugins have and the one a plugin-level dependency
// model cannot describe.
type mockProducerPreRequest struct {
	mockDataProducerP
}

func (m *mockProducerPreRequest) PreRequest(context.Context, *fwksched.InferenceRequest, *fwksched.SchedulingResult) error {
	return nil
}

// mockScreenerPreRequest implements both Screener and PreRequest, so one
// declaration can name which of the two reads a key.
type mockScreenerPreRequest struct {
	mockScreener
}

func (m *mockScreenerPreRequest) PreRequest(context.Context, *fwksched.InferenceRequest, *fwksched.SchedulingResult) error {
	return nil
}

// mockExtractor implements no request-path extension point, as a datalayer
// extractor does.
type mockExtractor struct {
	name     string
	produces map[fwkplugin.DataKey]any
}

func (m *mockExtractor) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Name: m.name, Type: "extractor"}
}

func (m *mockExtractor) Produces() map[fwkplugin.DataKey]any { return m.produces }

// mockResponseHeader implements the ResponseReceived extension point alone.
type mockResponseHeader struct {
	name     string
	produces map[fwkplugin.DataKey]any
	consumes map[fwkplugin.DataKey]any
}

func (m *mockResponseHeader) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Name: m.name, Type: "mock"}
}

func (m *mockResponseHeader) Produces() map[fwkplugin.DataKey]any { return m.produces }

func (m *mockResponseHeader) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{Optional: m.consumes}
}

func (m *mockResponseHeader) ResponseHeader(context.Context, *fwksched.InferenceRequest,
	*fwkrh.Response, *fwkdl.EndpointMetadata) {
}

// mockResponseBodyEndOfStream implements the capability interface that decides
// between the streaming and the end-of-stream extension point.
type mockResponseBodyEndOfStream struct {
	name     string
	perChunk bool
	produces map[fwkplugin.DataKey]any
	consumes map[fwkplugin.DataKey]any
}

func (m *mockResponseBodyEndOfStream) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Name: m.name, Type: "mock"}
}

func (m *mockResponseBodyEndOfStream) Produces() map[fwkplugin.DataKey]any { return m.produces }

func (m *mockResponseBodyEndOfStream) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{Optional: m.consumes}
}

func (m *mockResponseBodyEndOfStream) ResponseBody(context.Context, *fwksched.InferenceRequest,
	*fwkrh.Response, *fwkdl.EndpointMetadata) {
}

func (m *mockResponseBodyEndOfStream) ResponseBodyEndOfStreamOnly() bool { return !m.perChunk }

// mockResponseHeaderAndBody implements both response extension points, the
// shape that distinguishes a per-hook scope from the union of a plugin's keys.
type mockResponseHeaderAndBody struct {
	name     string
	produces map[fwkplugin.DataKey]any
}

func (m *mockResponseHeaderAndBody) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Name: m.name, Type: "mock"}
}

func (m *mockResponseHeaderAndBody) Produces() map[fwkplugin.DataKey]any { return m.produces }

func (m *mockResponseHeaderAndBody) ResponseHeader(context.Context, *fwksched.InferenceRequest,
	*fwkrh.Response, *fwkdl.EndpointMetadata) {
}

func (m *mockResponseHeaderAndBody) ResponseBody(context.Context, *fwksched.InferenceRequest,
	*fwkrh.Response, *fwkdl.EndpointMetadata) {
}

func (m *mockResponseHeaderAndBody) ResponseBodyEndOfStreamOnly() bool { return true }

func TestImplementedExtensionPointsResolution(t *testing.T) {
	key := fwkplugin.NewDataKey("resolution", "mock")

	tests := []struct {
		name   string
		plugin fwkplugin.Plugin
		want   []string
	}{
		{
			name:   "single_hook_resolves_to_its_sole_extension_point",
			plugin: &mockScreener{name: "screener", consumes: map[fwkplugin.DataKey]any{key: nil}},
			want:   []string{fwkrh.ScreenerExtensionPoint},
		},
		{
			name:   "extractor_resolves_to_the_pre_request_stage_every_hook_can_read",
			plugin: &mockExtractor{name: "extractor", produces: map[fwkplugin.DataKey]any{key: nil}},
			want:   []string{extractorExtensionPoint},
		},
		{
			name: "multi_hook_plugin_resolves_to_every_hook_it_implements",
			plugin: &mockProducerPreRequest{mockDataProducerP{
				name: "producer-prerequest", produces: map[fwkplugin.DataKey]any{key: nil},
			}},
			want: []string{fwkrh.DataProducerExtensionPoint, fwkrh.PreRequestExtensionPoint},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, implementedExtensionPoints(tt.plugin))

			resolved, err := resolveKeyExtensionPoints(tt.plugin)
			require.NoError(t, err)
			for _, points := range resolved.produces {
				assert.Equal(t, tt.want, points, "an undeclared key resolves to the implemented hooks")
			}
			for _, points := range resolved.consumes {
				assert.Equal(t, tt.want, points, "an undeclared key resolves to the implemented hooks")
			}
		})
	}
}

// An extension point that does not exist, or that the plugin does not reach,
// would resolve to a stage the plugin never runs at and silently relax the
// ordering the declaration states.
func TestResolveKeyExtensionPointsRejectsBadDeclarations(t *testing.T) {
	key := fwkplugin.NewDataKey("declared", "mock")

	t.Run("unknown_extension_point", func(t *testing.T) {
		p := &mockDataProducerP{name: "producer", produces: map[fwkplugin.DataKey]any{
			key: fwkplugin.ProducedData{Type: nil, ExtensionPoints: []string{"NotAHook"}},
		}}
		_, err := resolveKeyExtensionPoints(p)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "unknown extension point")
		assert.Contains(t, err.Error(), "NotAHook")
		assert.Contains(t, err.Error(), key.String(), "the error names the key")
		assert.Contains(t, err.Error(), "producer", "the error names the plugin")
	})

	t.Run("extension_point_the_plugin_does_not_implement", func(t *testing.T) {
		p := &mockDataProducerP{name: "producer", produces: map[fwkplugin.DataKey]any{
			key: fwkplugin.ProducedData{Type: nil, ExtensionPoints: []string{fwkrh.PreRequestExtensionPoint}},
		}}
		_, err := resolveKeyExtensionPoints(p)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "does not implement")
		assert.Contains(t, err.Error(), fwkrh.PreRequestExtensionPoint)
	})

	t.Run("consumed_declaration_is_checked_too", func(t *testing.T) {
		p := &mockScreener{name: "screener", optional: map[fwkplugin.DataKey]any{
			key: fwkplugin.ConsumedData{Type: nil, ExtensionPoints: []string{fwkrh.PreRequestExtensionPoint}},
		}}
		_, err := resolveKeyExtensionPoints(p)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "consumed data key")
	})

	t.Run("declared_hook_the_plugin_implements_is_accepted", func(t *testing.T) {
		p := &mockProducerPreRequest{mockDataProducerP{
			name: "producer-prerequest", produces: map[fwkplugin.DataKey]any{
				key: fwkplugin.ProducedData{Type: nil, ExtensionPoints: []string{fwkrh.PreRequestExtensionPoint}},
			},
		}}
		resolved, err := resolveKeyExtensionPoints(p)
		require.NoError(t, err)
		assert.Equal(t, []string{fwkrh.PreRequestExtensionPoint}, resolved.produces[key])
	})
}

// The lifecycle order decides which dependencies are reachable. PreRequest and
// the response hooks run after scheduling, so a key written there cannot be
// read by a screener or a filter.
func TestStageOrderFollowsTheLifecycle(t *testing.T) {
	ordered := []string{
		extractorExtensionPoint,
		fwkrh.RequestHeaderExtensionPoint,
		fwkfc.FlowControlExtensionPoint,
		fwkrh.RequestHandlingDataProducerExtensionPoint,
		fwkrh.ScreenerExtensionPoint,
		fwkrh.AdmissionExtensionPoint,
		fwksched.FilterExtensionPoint,
		fwkrh.PreRequestExtensionPoint,
		fwkrh.ResponseReceivedExtensionPoint,
		fwkrh.ResponseStreamingExtensionPoint,
		fwkrh.ResponseCompleteExtensionPoint,
	}
	for i := 1; i < len(ordered); i++ {
		previous := stageOf(ordered[i-1], "plugin", nil)
		current := stageOf(ordered[i], "plugin", nil)
		assert.Less(t, previous, current, "%s must run before %s", ordered[i-1], ordered[i])
	}

	// A DataProducer's stage follows the phase it resolved to, on both sides of
	// the screeners.
	assert.Equal(t, schedulingProducerStage, stageOf(fwkrh.DataProducerExtensionPoint, "producer", nil))
	assert.Equal(t, requestHandlingProducerStage, stageOf(fwkrh.DataProducerExtensionPoint, "producer",
		map[string]fwkrh.DataProducerPhase{"producer": fwkrh.DataProducerPhaseRequestHandling}))
	assert.Greater(t, stageOf(fwkrh.ScreenerExtensionPoint, "plugin", nil),
		stageOf(fwkrh.RequestHandlingDataProducerExtensionPoint, "plugin", nil))
	assert.Less(t, stageOf(fwkrh.ScreenerExtensionPoint, "plugin", nil),
		stageOf(fwkrh.DataProducerExtensionPoint, "producer", nil))
}

// Regression for #5375: inflight-load-producer declares the p2p decision key
// only to read it in PreRequest, and p2p-source-producer writes it only there.
// Promoting p2p-source-producer would run its Produce over endpoints no
// screener has filtered.
func TestResolveDataProducerPhasesIgnoresPreRequestOnlyDependencies(t *testing.T) {
	decision := fwkplugin.NewDataKey("p2p-decision", "mock")
	prefix := fwkplugin.NewDataKey("prefix", "mock")

	p2p := &mockProducerPreRequest{mockDataProducerP{
		name: "p2p-source-producer",
		produces: map[fwkplugin.DataKey]any{
			decision: fwkplugin.ProducedData{Type: nil, ExtensionPoints: []string{fwkrh.PreRequestExtensionPoint}},
		},
	}}
	inflight := &mockProducerPreRequest{mockDataProducerP{
		name:     "inflight-load-producer",
		optional: map[fwkplugin.DataKey]any{decision: nil},
	}}
	screener := &mockScreener{name: "rollout-screener", consumes: map[fwkplugin.DataKey]any{prefix: nil}}

	// Seeding inflight-load-producer in the RequestHandling phase puts it on the
	// promotion queue, which is the only way its read of the decision key is
	// looked at: an unseeded producer never asks what it consumes.
	explicit := map[string]fwkrh.DataProducerPhase{
		"inflight-load-producer": fwkrh.DataProducerPhaseRequestHandling,
	}
	phases := ResolveDataProducerPhases([]fwkplugin.Plugin{p2p, inflight, screener}, explicit)

	assert.Equal(t, fwkrh.DataProducerPhaseScheduling, phases["p2p-source-producer"],
		"a key written only in PreRequest must not pull its producer before the screeners")
	assert.Equal(t, fwkrh.DataProducerPhaseRequestHandling, phases["inflight-load-producer"])

	t.Run("a_key_a_screener_reads_still_promotes_its_producer", func(t *testing.T) {
		assert.Equal(t, fwkrh.DataProducerPhaseScheduling, phases["p2p-source-producer"])
		prefixProducer := &mockDataProducerP{name: "prefix-producer",
			produces: map[fwkplugin.DataKey]any{prefix: nil}}
		promoted := ResolveDataProducerPhases([]fwkplugin.Plugin{prefixProducer, screener}, nil)
		assert.Equal(t, fwkrh.DataProducerPhaseRequestHandling, promoted["prefix-producer"])
	})

	t.Run("an_explicit_phase_is_never_overridden", func(t *testing.T) {
		prefixProducer := &mockDataProducerP{name: "prefix-producer",
			produces: map[fwkplugin.DataKey]any{prefix: nil}}
		explicit := map[string]fwkrh.DataProducerPhase{"prefix-producer": fwkrh.DataProducerPhaseScheduling}
		assert.Equal(t, fwkrh.DataProducerPhaseScheduling,
			ResolveDataProducerPhases([]fwkplugin.Plugin{prefixProducer, screener}, explicit)["prefix-producer"])
	})

	// The producer below writes its key at Produce, so only the hook the reader
	// declares decides. Both readers name PreRequest, which runs after
	// scheduling, so neither can pull the producer before the screeners.
	gate := fwkplugin.NewDataKey("gate", "mock")
	gateProducer := func() *mockDataProducerP {
		return &mockDataProducerP{name: "gate-producer", produces: map[fwkplugin.DataKey]any{gate: nil}}
	}
	readAtPreRequest := map[fwkplugin.DataKey]any{
		gate: fwkplugin.ConsumedData{Type: nil, ExtensionPoints: []string{fwkrh.PreRequestExtensionPoint}},
	}

	t.Run("a_requesthandling_producer_reading_only_at_prerequest_promotes_nothing", func(t *testing.T) {
		reader := &mockProducerPreRequest{mockDataProducerP{name: "late-reader", optional: readAtPreRequest}}
		seeded := map[string]fwkrh.DataProducerPhase{"late-reader": fwkrh.DataProducerPhaseRequestHandling}
		assert.Equal(t, fwkrh.DataProducerPhaseScheduling,
			ResolveDataProducerPhases([]fwkplugin.Plugin{gateProducer(), reader}, seeded)["gate-producer"])
	})

	t.Run("a_multi_hook_screener_reading_only_at_prerequest_promotes_nothing", func(t *testing.T) {
		reader := &mockScreenerPreRequest{mockScreener{name: "gate-screener", optional: readAtPreRequest}}
		assert.Equal(t, fwkrh.DataProducerPhaseScheduling,
			ResolveDataProducerPhases([]fwkplugin.Plugin{gateProducer(), reader}, nil)["gate-producer"])
	})
}

// A key one plugin writes in Produce and reads in PreRequest, against another
// that does the reverse, is two independent dependencies rather than a cycle.
func TestValidateAndOrderByExtensionPointSeparatesHooks(t *testing.T) {
	fromProduce := fwkplugin.NewDataKey("from-produce", "mock")
	fromPreRequest := fwkplugin.NewDataKey("from-prerequest", "mock")

	first := &mockProducerPreRequest{mockDataProducerP{
		name: "first",
		produces: map[fwkplugin.DataKey]any{
			fromProduce: fwkplugin.ProducedData{Type: nil, ExtensionPoints: []string{fwkrh.DataProducerExtensionPoint}},
		},
		optional: map[fwkplugin.DataKey]any{
			fromPreRequest: fwkplugin.ConsumedData{Type: nil, ExtensionPoints: []string{fwkrh.PreRequestExtensionPoint}},
		},
	}}
	second := &mockProducerPreRequest{mockDataProducerP{
		name: "second",
		produces: map[fwkplugin.DataKey]any{
			fromPreRequest: fwkplugin.ProducedData{Type: nil, ExtensionPoints: []string{fwkrh.PreRequestExtensionPoint}},
		},
		optional: map[fwkplugin.DataKey]any{
			fromProduce: fwkplugin.ConsumedData{Type: nil, ExtensionPoints: []string{fwkrh.DataProducerExtensionPoint}},
		},
	}}

	orders, err := ValidateAndOrderByExtensionPoint([]fwkplugin.Plugin{first, second})
	require.NoError(t, err, "dependencies in opposite directions at different hooks are not a cycle")

	assert.Equal(t, []string{"first/mock", "second/mock"}, orders[fwkrh.DataProducerExtensionPoint],
		"Produce runs the writer of the key Produce reads first")
	assert.Equal(t, []string{"second/mock", "first/mock"}, orders[fwkrh.PreRequestExtensionPoint],
		"PreRequest runs its own writer first")
}

// The ordering direction of a response dependency is undecided, so the
// response extension points are left stably sorted rather than ordered from
// their edges. The stage check still runs over them.
func TestValidateAndOrderByExtensionPointLeavesResponseHooksStable(t *testing.T) {
	received := fwkplugin.NewDataKey("received", "mock")
	complete := fwkplugin.NewDataKey("complete", "mock")

	header := &mockResponseHeader{name: "header", produces: map[fwkplugin.DataKey]any{received: nil}}
	headerReader := &mockResponseHeader{name: "header-reader", consumes: map[fwkplugin.DataKey]any{received: nil}}
	body := &mockResponseBodyEndOfStream{name: "body", produces: map[fwkplugin.DataKey]any{complete: nil}}
	bodyReader := &mockResponseBodyEndOfStream{name: "body-reader", consumes: map[fwkplugin.DataKey]any{complete: nil}}

	orders, err := ValidateAndOrderByExtensionPoint(
		[]fwkplugin.Plugin{headerReader, header, bodyReader, body})
	require.NoError(t, err)

	for _, extensionPoint := range []string{
		fwkrh.ResponseReceivedExtensionPoint,
		fwkrh.ResponseStreamingExtensionPoint,
		fwkrh.ResponseCompleteExtensionPoint,
	} {
		assert.NotContains(t, orders, extensionPoint,
			"%s is left stably sorted until its ordering direction is decided", extensionPoint)
	}

	t.Run("a_response_dependency_that_runs_backwards_is_still_rejected", func(t *testing.T) {
		late := fwkplugin.NewDataKey("late", "mock")
		writer := &mockResponseBodyEndOfStream{name: "writer", produces: map[fwkplugin.DataKey]any{
			late: fwkplugin.ProducedData{Type: nil, ExtensionPoints: []string{fwkrh.ResponseCompleteExtensionPoint}},
		}}
		reader := &mockResponseHeader{name: "reader", consumes: map[fwkplugin.DataKey]any{late: nil}}

		_, err := ValidateAndOrderByExtensionPoint([]fwkplugin.Plugin{writer, reader})
		require.Error(t, err, "ResponseComplete writes after ResponseReceived reads")
		assert.Contains(t, err.Error(), late.String())
	})
}

// An end-of-stream processor declares ResponseComplete while the director
// scopes it under ResponseStreaming, the name every ResponseBodyProcessor runs
// under. Both have to reach the same keys, or the declaration is ignored at
// runtime in favour of the plugin's whole set.
func TestScopeSpecConfinesResponseHooks(t *testing.T) {
	headerKey := fwkplugin.NewDataKey("header-key", "mock")
	bodyKey := fwkplugin.NewDataKey("body-key", "mock")

	spec := buildScopeSpec(&mockResponseHeaderAndBody{name: "responder", produces: map[fwkplugin.DataKey]any{
		headerKey: fwkplugin.ProducedData{Type: nil, ExtensionPoints: []string{fwkrh.ResponseReceivedExtensionPoint}},
		bodyKey:   fwkplugin.ProducedData{Type: nil, ExtensionPoints: []string{fwkrh.ResponseCompleteExtensionPoint}},
	}})

	streaming := spec.scopeFor(fwkrh.ResponseStreamingExtensionPoint)
	assert.Same(t, spec.scopeFor(fwkrh.ResponseCompleteExtensionPoint), streaming,
		"the runtime name and the declared hook reach one set")
	assert.Contains(t, streaming.allowedPut, bodyKey)
	assert.NotContains(t, streaming.allowedPut, headerKey,
		"a key declared at ResponseReceived is not writable from the response body")

	received := spec.scopeFor(fwkrh.ResponseReceivedExtensionPoint)
	assert.Contains(t, received.allowedPut, headerKey)
	assert.NotContains(t, received.allowedPut, bodyKey,
		"a key declared at ResponseComplete is not writable from the response header")
}

// A ResponseBodyProcessor that implements the capability interface and answers
// false runs on every chunk, so it belongs to the streaming extension point.
func TestImplementedExtensionPointsReadsEndOfStreamCapability(t *testing.T) {
	eos := &mockResponseBodyEndOfStream{name: "end-of-stream"}
	assert.Equal(t, []string{fwkrh.ResponseCompleteExtensionPoint}, implementedExtensionPoints(eos))

	perChunk := &mockResponseBodyEndOfStream{name: "per-chunk", perChunk: true}
	assert.Equal(t, []string{fwkrh.ResponseStreamingExtensionPoint}, implementedExtensionPoints(perChunk))
}

// A producer that writes a key after its consumer reads it cannot be ordered
// into place, whatever the topological sort does.
func TestValidateAndOrderByExtensionPointChecksStages(t *testing.T) {
	late := fwkplugin.NewDataKey("late", "mock")

	writer := &mockProducerPreRequest{mockDataProducerP{
		name: "writer",
		produces: map[fwkplugin.DataKey]any{
			late: fwkplugin.ProducedData{Type: nil, ExtensionPoints: []string{fwkrh.PreRequestExtensionPoint}},
		},
	}}
	screener := &mockScreener{name: "screener", consumes: map[fwkplugin.DataKey]any{late: nil}}

	_, err := ValidateAndOrderByExtensionPoint([]fwkplugin.Plugin{writer, screener})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "invalid plugin layer execution order")
	assert.Contains(t, err.Error(), late.String())
	assert.Contains(t, err.Error(), fwkrh.PreRequestExtensionPoint, "the error names where the key is written")

	hint := "run the producer in the " + string(fwkrh.DataProducerPhaseRequestHandling) + " phase"

	t.Run("a_key_written_at_prerequest_gets_no_phase_hint", func(t *testing.T) {
		assert.NotContains(t, err.Error(), hint,
			"moving the phase cannot help: the write happens at PreRequest, not at Produce")
	})

	t.Run("a_scheduling_phase_producer_still_gets_the_phase_hint", func(t *testing.T) {
		produced := &mockDataProducerP{name: "producer", produces: map[fwkplugin.DataKey]any{late: nil}}
		reader := &mockScreener{name: "screener", consumes: map[fwkplugin.DataKey]any{late: nil}}
		_, err := ValidateAndOrderByExtensionPoint([]fwkplugin.Plugin{produced, reader})
		require.Error(t, err)
		assert.Contains(t, err.Error(), hint)
	})
}

// A key declared Required and Optional at once is read where Required says:
// the read has to happen for the plugin to run at all, so the Optional
// declaration cannot move it later.
func TestResolveKeyExtensionPointsPrefersRequiredOverOptional(t *testing.T) {
	key := fwkplugin.NewDataKey("declared-twice", "mock")
	readAt := func(extensionPoint string) map[fwkplugin.DataKey]any {
		return map[fwkplugin.DataKey]any{
			key: fwkplugin.ConsumedData{Type: nil, ExtensionPoints: []string{extensionPoint}},
		}
	}

	p := &mockProducerPreRequest{mockDataProducerP{
		name:     "producer-prerequest",
		consumes: readAt(fwkrh.DataProducerExtensionPoint),
		optional: readAt(fwkrh.PreRequestExtensionPoint),
	}}
	resolved, err := resolveKeyExtensionPoints(p)
	require.NoError(t, err)
	assert.Equal(t, []string{fwkrh.DataProducerExtensionPoint}, resolved.consumes[key])

	t.Run("the_optional_declaration_is_still_validated", func(t *testing.T) {
		bad := &mockProducerPreRequest{mockDataProducerP{
			name:     "producer-prerequest",
			consumes: readAt(fwkrh.DataProducerExtensionPoint),
			optional: readAt(fwksched.FilterExtensionPoint),
		}}
		_, err := resolveKeyExtensionPoints(bad)
		require.Error(t, err)
		assert.Contains(t, err.Error(), fwksched.FilterExtensionPoint)
	})
}

// Two invalid declarations on one plugin always report the same one: keys are
// validated in name order, not in map order.
func TestResolveKeyExtensionPointsReportsADeterministicKey(t *testing.T) {
	first := fwkplugin.NewDataKey("aaa-bad", "mock")
	second := fwkplugin.NewDataKey("zzz-bad", "mock")
	p := &mockDataProducerP{
		name: "producer",
		produces: map[fwkplugin.DataKey]any{
			first:  fwkplugin.ProducedData{Type: nil, ExtensionPoints: []string{"NoSuchExtensionPoint"}},
			second: fwkplugin.ProducedData{Type: nil, ExtensionPoints: []string{"NorThisOne"}},
		},
	}

	for range 20 {
		_, err := resolveKeyExtensionPoints(p)
		require.Error(t, err)
		assert.Contains(t, err.Error(), first.String())
		assert.NotContains(t, err.Error(), second.String())
	}
}

// Runtime confinement follows the declaration: a key declared at one hook is
// not reachable from another, while a plugin's own output stays readable from
// all of them.
func TestScopeSpecConfinesKeysToTheirHook(t *testing.T) {
	produceKey := fwkplugin.NewDataKey("produce-key", "mock")
	preRequestKey := fwkplugin.NewDataKey("prerequest-key", "mock")
	consumedAtPreRequest := fwkplugin.NewDataKey("read-at-prerequest", "mock")

	p := &mockProducerPreRequest{mockDataProducerP{
		name: "producer-prerequest",
		produces: map[fwkplugin.DataKey]any{
			produceKey:    fwkplugin.ProducedData{Type: nil, ExtensionPoints: []string{fwkrh.DataProducerExtensionPoint}},
			preRequestKey: fwkplugin.ProducedData{Type: nil, ExtensionPoints: []string{fwkrh.PreRequestExtensionPoint}},
		},
		optional: map[fwkplugin.DataKey]any{
			consumedAtPreRequest: fwkplugin.ConsumedData{Type: nil, ExtensionPoints: []string{fwkrh.PreRequestExtensionPoint}},
		},
	}}
	spec := buildScopeSpec(p)

	produce := spec.scopeFor(fwkrh.DataProducerExtensionPoint)
	preRequest := spec.scopeFor(fwkrh.PreRequestExtensionPoint)

	assert.Contains(t, produce.allowedPut, produceKey)
	assert.NotContains(t, produce.allowedPut, preRequestKey, "a key declared at PreRequest is not writable from Produce")
	assert.Contains(t, preRequest.allowedPut, preRequestKey)
	assert.NotContains(t, preRequest.allowedPut, produceKey, "a key declared at Produce is not writable from PreRequest")

	assert.Contains(t, preRequest.allowedGet, consumedAtPreRequest)
	assert.NotContains(t, produce.allowedGet, consumedAtPreRequest, "a key read at PreRequest is not readable from Produce")

	// Self-produced keys cross the plugin's own hooks: one hook stashes a value
	// for another to read back.
	assert.Contains(t, preRequest.allowedGet, produceKey)
	assert.Contains(t, produce.allowedGet, preRequestKey)

	t.Run("both_dataproducer_phases_reach_the_same_sets", func(t *testing.T) {
		assert.Same(t, produce, spec.scopeFor(fwkrh.RequestHandlingDataProducerExtensionPoint))
	})

	t.Run("an_annotated_multi_hook_plugin_keeps_its_per_hook_sets", func(t *testing.T) {
		assert.NotNil(t, spec.byExtensionPoint)
	})

	t.Run("a_single_hook_plugin_keeps_no_per_hook_sets", func(t *testing.T) {
		single := buildScopeSpec(&mockDataProducerP{
			name:     "produce-only",
			produces: map[fwkplugin.DataKey]any{produceKey: nil},
			optional: map[fwkplugin.DataKey]any{consumedAtPreRequest: nil},
		})
		assert.Nil(t, single.byExtensionPoint, "its sole hook reaches the union")
		hook := single.scopeFor(fwkrh.DataProducerExtensionPoint)
		assert.Contains(t, hook.allowedPut, produceKey)
		assert.Contains(t, hook.allowedGet, consumedAtPreRequest)
	})

	t.Run("a_hook_the_plugin_does_not_implement_keeps_the_whole_declaration", func(t *testing.T) {
		foreign := spec.scopeFor(fwksched.FilterExtensionPoint)
		assert.Contains(t, foreign.allowedPut, produceKey)
		assert.Contains(t, foreign.allowedPut, preRequestKey)
		assert.Contains(t, foreign.allowedGet, consumedAtPreRequest)
	})

	t.Run("an_undeclared_plugin_reaches_every_hook_of_its_own_keys", func(t *testing.T) {
		plain := buildScopeSpec(&mockProducerPreRequest{mockDataProducerP{
			name:     "plain",
			produces: map[fwkplugin.DataKey]any{produceKey: nil},
			optional: map[fwkplugin.DataKey]any{consumedAtPreRequest: nil},
		}})
		assert.Nil(t, plain.byExtensionPoint, "every hook reaches the union, so there is nothing to key")
		for _, extensionPoint := range []string{fwkrh.DataProducerExtensionPoint, fwkrh.PreRequestExtensionPoint} {
			hook := plain.scopeFor(extensionPoint)
			assert.Contains(t, hook.allowedPut, produceKey, extensionPoint)
			assert.Contains(t, hook.allowedGet, consumedAtPreRequest, extensionPoint)
		}
	})
}

// newInvocationScope selects the sets of the extension point it is given, so a
// write from the wrong hook is rejected at runtime rather than only at startup.
func TestNewInvocationScopeSelectsTheHook(t *testing.T) {
	produceKey := fwkplugin.NewDataKey("produce-key", "mock")
	preRequestKey := fwkplugin.NewDataKey("prerequest-key", "mock")

	p := &mockProducerPreRequest{mockDataProducerP{
		name: "producer-prerequest",
		produces: map[fwkplugin.DataKey]any{
			produceKey:    fwkplugin.ProducedData{Type: nil, ExtensionPoints: []string{fwkrh.DataProducerExtensionPoint}},
			preRequestKey: fwkplugin.ProducedData{Type: nil, ExtensionPoints: []string{fwkrh.PreRequestExtensionPoint}},
		},
	}}
	RegisterScopeSpecs([]fwkplugin.Plugin{p})

	scope := newInvocationScope(logr.Discard(), fwkrh.DataProducerExtensionPoint, p)
	assert.Contains(t, scope.allowedPut, produceKey)
	assert.NotContains(t, scope.allowedPut, preRequestKey)

	scope = newInvocationScope(logr.Discard(), fwkrh.PreRequestExtensionPoint, p)
	assert.Contains(t, scope.allowedPut, preRequestKey)
	assert.NotContains(t, scope.allowedPut, produceKey)
}

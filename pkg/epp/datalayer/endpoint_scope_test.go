/*
Copyright 2025 The llm-d Authors.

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
	"sync"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

type cloneableStr string

func (s cloneableStr) Clone() fwkdl.Cloneable { return s }

var (
	producedKey   = fwkplugin.NewDataKey("produced", "testPlugin")
	consumedKey   = fwkplugin.NewDataKey("consumed", "otherPlugin")
	undeclaredKey = fwkplugin.NewDataKey("undeclared", "otherPlugin")
)

// testPlugin implements Plugin plus whichever of Produces/Consumes the test
// populates, mirroring how real plugins opt into each role. The scope registry
// is keyed by typed name, so tests that must not see another test's spec set a
// distinct name.
type testPlugin struct {
	name     string
	produces map[fwkplugin.DataKey]any
	consumes *fwkplugin.DataDependencies
}

func (p *testPlugin) TypedName() fwkplugin.TypedName {
	name := p.name
	if name == "" {
		name = "mock"
	}
	return fwkplugin.TypedName{Type: "testPlugin", Name: name}
}

type producerPlugin struct{ testPlugin }

func (p *producerPlugin) Produces() map[fwkplugin.DataKey]any { return p.produces }

type producerConsumerPlugin struct{ producerPlugin }

func (p *producerConsumerPlugin) Consumes() fwkplugin.DataDependencies { return *p.consumes }

func newEndpoint(t *testing.T) fwksched.Endpoint {
	t.Helper()
	attrs := fwkdl.NewAttributes()
	attrs.Put(consumedKey, cloneableStr("consumed-value"))
	attrs.Put(undeclaredKey, cloneableStr("secret"))
	return fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "ns", Name: "ep"}},
		&fwkdl.Metrics{},
		attrs,
	)
}

func testLogger() logr.Logger { return log.FromContext(context.Background()) }

func scopeProducerConsumer(t *testing.T, endpoint fwksched.Endpoint) (fwksched.Endpoint, *Violations) {
	t.Helper()
	plug := &producerConsumerPlugin{}
	plug.produces = map[fwkplugin.DataKey]any{producedKey: nil}
	plug.consumes = &fwkplugin.DataDependencies{Optional: map[fwkplugin.DataKey]any{consumedKey: nil}}
	RegisterScopeSpecs([]fwkplugin.Plugin{plug})
	scoped, violation := Scope(testLogger(), "test-extension-point", plug, []fwksched.Endpoint{endpoint})
	require.Len(t, scoped, 1)
	return scoped[0], violation
}

func TestScope_PutHonoursProduces(t *testing.T) {
	endpoint := newEndpoint(t)
	scoped, violation := scopeProducerConsumer(t, endpoint)

	scoped.Put(producedKey, cloneableStr("written"))
	got, ok := endpoint.Get(producedKey)
	assert.True(t, ok, "a declared write must reach the endpoint")
	assert.Equal(t, cloneableStr("written"), got)
	assert.NoError(t, violation.Write())
}

func TestScope_PutOutsideProducesIsRejectedAndReported(t *testing.T) {
	endpoint := newEndpoint(t)
	scoped, violation := scopeProducerConsumer(t, endpoint)

	scoped.Put(undeclaredKey, cloneableStr("overwritten"))

	value, ok := endpoint.Get(undeclaredKey)
	assert.True(t, ok)
	assert.Equal(t, cloneableStr("secret"), value, "an undeclared write must not overwrite another plugin's attribute")
	require.Error(t, violation.Write(), "an undeclared write must be reportable by the caller")
	assert.Contains(t, violation.Write().Error(), "Produces()")
}

// Every wrapper from one Scope call shares its Violations, so a plugin that
// misreaches on each of N candidates is reported once rather than N times.
func TestScope_ViolationsAreSharedAndReportTheFirstWrite(t *testing.T) {
	endpoints := []fwksched.Endpoint{newEndpoint(t), newEndpoint(t), newEndpoint(t)}

	plug := &producerPlugin{}
	plug.produces = map[fwkplugin.DataKey]any{producedKey: nil}
	RegisterScopeSpecs([]fwkplugin.Plugin{plug})
	scoped, violations := Scope(testLogger(), "test-extension-point", plug, endpoints)

	first := fwkplugin.NewDataKey("first-undeclared", "otherPlugin")
	second := fwkplugin.NewDataKey("second-undeclared", "otherPlugin")
	for _, endpoint := range scoped {
		endpoint.Put(first, cloneableStr("a"))
		endpoint.Put(second, cloneableStr("b"))
	}

	require.Error(t, violations.Write())
	assert.Contains(t, violations.Write().Error(), first.String(),
		"the reported violation must be the first one, not the last")
}

// Reads have no error channel, so a denied read must leave Write() nil while
// still resolving as absent.
func TestScope_DeniedReadDoesNotBecomeAWriteViolation(t *testing.T) {
	endpoint := newEndpoint(t)
	scoped, violations := scopeProducerConsumer(t, endpoint)

	_, ok := scoped.Get(undeclaredKey)
	assert.False(t, ok)
	assert.NoError(t, violations.Write(), "a denied read must not be reported as a rejected write")
}

func TestScope_GetHonoursConsumesAndProduces(t *testing.T) {
	endpoint := newEndpoint(t)
	scoped, _ := scopeProducerConsumer(t, endpoint)

	got, ok := scoped.Get(consumedKey)
	assert.True(t, ok, "a declared read must resolve")
	assert.Equal(t, cloneableStr("consumed-value"), got)

	scoped.Put(producedKey, cloneableStr("self"))
	got, ok = scoped.Get(producedKey)
	assert.True(t, ok, "a producer must be able to read back its own output")
	assert.Equal(t, cloneableStr("self"), got)

	got, ok = scoped.Get(undeclaredKey)
	assert.False(t, ok, "an undeclared read must resolve as absent")
	assert.Nil(t, got)
}

// A plugin that declares nothing exchanges no data, so it reaches nothing --
// the case that previously fell through to unrestricted reads.
func TestScope_PluginDeclaringNothingReachesNothing(t *testing.T) {
	endpoint := newEndpoint(t)
	plug := &testPlugin{}
	RegisterScopeSpecs([]fwkplugin.Plugin{plug})
	scoped, violation := Scope(testLogger(), "test-extension-point", plug, []fwksched.Endpoint{endpoint})
	require.Len(t, scoped, 1)

	_, ok := scoped[0].Get(consumedKey)
	assert.False(t, ok)

	scoped[0].Put(producedKey, cloneableStr("nope"))
	_, ok = endpoint.Get(producedKey)
	assert.False(t, ok)
	assert.Error(t, violation.Write())
}

// A producer that declares no Consumes still reads nothing beyond its own
// output, rather than being exempted from the scope.
func TestScope_ProducerWithoutConsumesReadsOnlyItsOwnOutput(t *testing.T) {
	endpoint := newEndpoint(t)
	plug := &producerPlugin{}
	plug.produces = map[fwkplugin.DataKey]any{producedKey: nil}
	RegisterScopeSpecs([]fwkplugin.Plugin{plug})

	scoped, _ := Scope(testLogger(), "test-extension-point", plug, []fwksched.Endpoint{endpoint})

	_, ok := scoped[0].Get(consumedKey)
	assert.False(t, ok, "a producer that consumes nothing must not read another plugin's attribute")

	scoped[0].Put(producedKey, cloneableStr("own"))
	got, ok := scoped[0].Get(producedKey)
	assert.True(t, ok)
	assert.Equal(t, cloneableStr("own"), got)
}

func TestScope_KeysAndCloneCannotEscapeTheScope(t *testing.T) {
	endpoint := newEndpoint(t)
	scoped, _ := scopeProducerConsumer(t, endpoint)

	assert.Equal(t, []fwkplugin.DataKey{consumedKey}, scoped.Keys(),
		"enumeration must not reveal an attribute the plugin may not read")

	clone := scoped.Clone()
	_, ok := clone.Get(undeclaredKey)
	assert.False(t, ok, "cloning must not hand out an attribute the plugin may not read")
	value, ok := clone.Get(consumedKey)
	assert.True(t, ok)
	assert.Equal(t, cloneableStr("consumed-value"), value)
}

func TestScope_PassesThroughIdentityAndMetadata(t *testing.T) {
	endpoint := newEndpoint(t)
	scoped, _ := scopeProducerConsumer(t, endpoint)

	assert.Equal(t, endpoint.GetMetadata(), scoped.GetMetadata())
	assert.Equal(t, endpoint.GetMetrics(), scoped.GetMetrics())
	assert.Equal(t, endpoint.String(), scoped.String())
	assert.Equal(t, endpoint, scoped.(*ScopedEndpoint).Unwrap())
}

// The scheduler sums scorer results in a map keyed by endpoint, so a scope that
// survived the round trip would split one endpoint's score across entries.
func TestUnscope_RestoresEndpointIdentity(t *testing.T) {
	first, second := newEndpoint(t), newEndpoint(t)
	endpoints := []fwksched.Endpoint{first, second}

	plug := &producerPlugin{}
	plug.produces = map[fwkplugin.DataKey]any{producedKey: nil}
	scopedA, _ := Scope(testLogger(), "test-extension-point", plug, endpoints)
	scopedB, _ := Scope(testLogger(), "test-extension-point", plug, endpoints)

	assert.Equal(t, endpoints, Unscope(scopedA))

	totals := map[fwksched.Endpoint]float64{}
	for endpoint, score := range map[fwksched.Endpoint]float64{scopedA[0]: 1, scopedA[1]: 2} {
		totals[UnscopeEndpoint(endpoint)] += score
	}
	for endpoint, score := range map[fwksched.Endpoint]float64{scopedB[0]: 10, scopedB[1]: 20} {
		totals[UnscopeEndpoint(endpoint)] += score
	}

	require.Len(t, totals, 2, "scores from two scorers must land on the same two endpoints")
	assert.Equal(t, 11.0, totals[first])
	assert.Equal(t, 22.0, totals[second])
}

func TestUnscope_LeavesUnwrappedEndpointsAlone(t *testing.T) {
	endpoints := []fwksched.Endpoint{newEndpoint(t)}
	assert.Equal(t, endpoints, Unscope(endpoints))
}

// A picker returns candidates as ScoredEndpoints, including copies of the ones
// it was given, so a scoped endpoint can reach a result inside one.
func TestUnscope_RestoresEndpointInsideScoredEndpoint(t *testing.T) {
	endpoint := newEndpoint(t)
	plug := &producerPlugin{}
	plug.produces = map[fwkplugin.DataKey]any{producedKey: nil}
	scoped, _ := Scope(testLogger(), "test-extension-point", plug, []fwksched.Endpoint{endpoint})

	unscoped := Unscope([]fwksched.Endpoint{&fwksched.ScoredEndpoint{Endpoint: scoped[0], Score: 0.5}})

	require.Len(t, unscoped, 1)
	scored, ok := unscoped[0].(*fwksched.ScoredEndpoint)
	require.True(t, ok, "the result keeps its ScoredEndpoint form")
	assert.Same(t, endpoint, scored.Endpoint)
	assert.Equal(t, 0.5, scored.Score)
}

func TestUnscope_ScoredTargetAllocations(t *testing.T) {
	endpoints := make([]fwksched.Endpoint, 32)
	for i := range endpoints {
		endpoints[i] = newEndpoint(t)
	}
	scoped, _ := Scope(testLogger(), "test-extension-point", &producerPlugin{}, endpoints)
	for i := range scoped {
		scoped[i] = &fwksched.ScoredEndpoint{Endpoint: scoped[i], Score: float64(i)}
	}
	var targets []fwksched.Endpoint
	allocs := testing.AllocsPerRun(10, func() {
		targets = Unscope(scoped)
	})
	require.Len(t, targets, len(endpoints))
	assert.LessOrEqual(t, allocs, 2.0, "one target slice and one score array")
	for i, target := range targets {
		scored, ok := target.(*fwksched.ScoredEndpoint)
		require.True(t, ok)
		assert.Same(t, endpoints[i], scored.Endpoint)
		assert.Equal(t, float64(i), scored.Score)
	}
}

// A plugin that startup registration missed is still confined to its own
// declarations rather than to nothing: the spec is derived from the plugin on
// first use. Missing the registration is a wiring bug, not grounds for cutting
// the plugin off from data it declared.
func TestScope_UnregisteredPluginFallsBackToItsOwnDeclarations(t *testing.T) {
	plug := &producerConsumerPlugin{}
	plug.name = "never-registered"
	plug.produces = map[fwkplugin.DataKey]any{producedKey: nil}
	plug.consumes = &fwkplugin.DataDependencies{Optional: map[fwkplugin.DataKey]any{consumedKey: nil}}

	endpoint := newEndpoint(t)
	scoped, violations := Scope(testLogger(), "test-extension-point", plug, []fwksched.Endpoint{endpoint})
	require.Len(t, scoped, 1)

	value, ok := scoped[0].Get(consumedKey)
	assert.True(t, ok, "a declared read resolves from the derived spec")
	assert.Equal(t, cloneableStr("consumed-value"), value)
	scoped[0].Put(producedKey, cloneableStr("written"))
	written, ok := endpoint.Get(producedKey)
	assert.True(t, ok, "a declared write reaches the endpoint")
	assert.Equal(t, cloneableStr("written"), written)
	assert.NoError(t, violations.Write())

	// An undeclared key is still rejected, leaving the endpoint's value intact.
	scoped[0].Put(undeclaredKey, cloneableStr("nope"))
	kept, _ := endpoint.Get(undeclaredKey)
	assert.Equal(t, cloneableStr("secret"), kept)
	assert.Error(t, violations.Write())
}

// The registry is keyed by typed name; registering a name again replaces its
// spec rather than accumulating.
func TestRegisterScopeSpecs_ReregistrationReplacesTheSpec(t *testing.T) {
	declaring := &producerConsumerPlugin{}
	declaring.name = "replaced"
	declaring.produces = map[fwkplugin.DataKey]any{producedKey: nil}
	declaring.consumes = &fwkplugin.DataDependencies{Optional: map[fwkplugin.DataKey]any{consumedKey: nil}}
	RegisterScopeSpecs([]fwkplugin.Plugin{declaring})

	silent := &testPlugin{name: "replaced"}
	RegisterScopeSpecs([]fwkplugin.Plugin{silent})

	endpoint := newEndpoint(t)
	scoped, _ := Scope(testLogger(), "test-extension-point", declaring, []fwksched.Endpoint{endpoint})
	require.Len(t, scoped, 1)
	_, ok := scoped[0].Get(consumedKey)
	assert.False(t, ok, "the registry must serve the last spec registered for a typed name")
}

type trackingCloneable struct {
	clones int
}

func (c *trackingCloneable) Clone() fwkdl.Cloneable {
	c.clones++
	return &trackingCloneable{}
}

type nonPeekingEndpoint struct {
	fwksched.Endpoint
	gets int
}

func (e *nonPeekingEndpoint) Get(key fwkplugin.DataKey) (fwkdl.Cloneable, bool) {
	e.gets++
	return e.Endpoint.Get(key)
}

func TestScopedEndpoint_Peek(t *testing.T) {
	type peeker interface {
		Peek(fwkplugin.DataKey) (fwkdl.Cloneable, bool)
	}

	plug := &producerConsumerPlugin{}
	plug.name = "peek-scope-test"
	plug.consumes = &fwkplugin.DataDependencies{Optional: map[fwkplugin.DataKey]any{consumedKey: nil}}
	RegisterScopeSpecs([]fwkplugin.Plugin{plug})

	ep := newEndpoint(t)
	tracked := &trackingCloneable{}
	ep.Put(consumedKey, tracked)

	scoped, _ := Scope(testLogger(), "test-extension-point", plug, []fwksched.Endpoint{ep})
	require.Len(t, scoped, 1)
	pk, ok := scoped[0].(peeker)
	require.True(t, ok, "ScopedEndpoint must implement Peek")

	first, found := pk.Peek(consumedKey)
	require.True(t, found)
	second, found := pk.Peek(consumedKey)
	require.True(t, found)
	assert.Same(t, first, second, "Peek must return the stored view without cloning")

	// Undeclared keys are still denied through Peek.
	_, found = pk.Peek(undeclaredKey)
	assert.False(t, found)

	// When the wrapped endpoint does not support Peek, ScopedEndpoint falls back to Get.
	fallbackInner := &nonPeekingEndpoint{Endpoint: ep}
	fallbackScoped, _ := Scope(testLogger(), "test-extension-point", plug, []fwksched.Endpoint{fallbackInner})
	fallbackPK, ok := fallbackScoped[0].(peeker)
	require.True(t, ok)
	val, found := fallbackPK.Peek(consumedKey)
	require.True(t, found)
	assert.NotNil(t, val)
	assert.Equal(t, 1, fallbackInner.gets)
}

func TestScopeBuffer_ReusesSlicesAndTracksOwnership(t *testing.T) {
	ep1, ep2, ep3 := newEndpoint(t), newEndpoint(t), newEndpoint(t)
	endpoints := []fwksched.Endpoint{ep1, ep2, ep3}
	plug := &producerConsumerPlugin{}
	plug.name = "buffer-reuse"
	plug.produces = map[fwkplugin.DataKey]any{producedKey: nil}
	plug.consumes = &fwkplugin.DataDependencies{Optional: map[fwkplugin.DataKey]any{consumedKey: nil}}
	RegisterScopeSpecs([]fwkplugin.Plugin{plug})

	var buf ScopeBuffer
	req := &fwksched.InferenceRequest{RequestID: "req"}

	_, scoped1, _ := buf.ScopeInvocation(testLogger(), "Filter", plug, req, endpoints)
	require.Len(t, scoped1, 3)
	firstWrapper := scoped1[0].(*ScopedEndpoint)
	assert.Equal(t, 0, firstWrapper.Index())
	assert.Equal(t, 2, scoped1[2].(*ScopedEndpoint).Index())
	assert.True(t, buf.Owns(firstWrapper))

	// Passing scoped1 directly into Unscope must preserve all endpoints even
	// though Unscope writes into the buffer's separate unscoped slice.
	unscoped1 := buf.Unscope(scoped1)
	assert.Equal(t, endpoints, unscoped1)

	// A stale wrapper from an independent Scope call must not be owned by buf.
	otherScoped, _ := Scope(testLogger(), "Scorer", plug, endpoints)
	assert.False(t, buf.Owns(otherScoped[0].(*ScopedEndpoint)))

	// Re-scoping a smaller slice reuses backing storage and invalidates prior scope ownership.
	_, scoped2, _ := buf.ScopeInvocation(testLogger(), "Scorer", plug, req, unscoped1[:2])
	require.Len(t, scoped2, 2)
	assert.Equal(t, ep1, scoped2[0].(*ScopedEndpoint).Unwrap())
	assert.Equal(t, ep2, scoped2[1].(*ScopedEndpoint).Unwrap())
	assert.True(t, buf.Owns(scoped2[0].(*ScopedEndpoint)))
	assert.False(t, buf.Owns(nil))

	// Growing past prior capacity reallocates cleanly and preserves all indices.
	ep4, ep5 := newEndpoint(t), newEndpoint(t)
	larger := []fwksched.Endpoint{ep1, ep2, ep3, ep4, ep5}
	_, scopedLarger, _ := buf.ScopeInvocation(testLogger(), "Scorer", plug, req, larger)
	require.Len(t, scopedLarger, 5)
	assert.Equal(t, 4, scopedLarger[4].(*ScopedEndpoint).Index())
	assert.Equal(t, larger, buf.Unscope(scopedLarger))

	// Steady-state Scope + Unscope on a warmed buffer allocates only invocationScope (1 alloc).
	logger := logr.Discard()
	allocs := testing.AllocsPerRun(100, func() {
		sc, _ := buf.Scope(logger, "Scorer", plug, larger)
		_ = buf.Unscope(sc)
	})
	assert.LessOrEqual(t, allocs, float64(1), "reusing ScopeBuffer must not reallocate endpoint slices")
}

func TestRegisterScopeSpecs_ConcurrentReadsAndWrites(t *testing.T) {
	plug := &producerConsumerPlugin{}
	plug.name = "concurrent-registry"
	plug.produces = map[fwkplugin.DataKey]any{producedKey: nil}
	plug.consumes = &fwkplugin.DataDependencies{Optional: map[fwkplugin.DataKey]any{consumedKey: nil}}
	RegisterScopeSpecs([]fwkplugin.Plugin{plug})

	ep := newEndpoint(t)
	var wg sync.WaitGroup
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 100 {
				scoped, _ := Scope(logr.Discard(), "Scorer", plug, []fwksched.Endpoint{ep})
				_, ok := scoped[0].Get(consumedKey)
				assert.True(t, ok)
			}
		}()
	}
	for range 20 {
		RegisterScopeSpecs([]fwkplugin.Plugin{plug})
	}
	wg.Wait()
}

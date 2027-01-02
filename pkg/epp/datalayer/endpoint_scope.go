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

// Runtime confinement of a plugin's endpoint attribute access to the DataKeys
// it declares. Typing AttributeMap by DataKey stops a plugin naming a key it
// never declared in source; the scope here stops it reaching a key declared by
// some other plugin, which is what makes Produces() and Consumes() a contract
// rather than documentation. ValidateAndOrderDataDependencies enforces the same
// contract statically, over the declarations alone.
//
// The scope covers endpoint attributes reached through the extension points
// that receive endpoints: Screeners, DataProducers, Admitters, filters,
// scorers, and pickers. Through request_scope.go it also covers the
// per-request store at those points, at RequestHeader, PreRequest,
// ResponseReceived, and ResponseStreaming, and in the profile handler.
//
// Datalayer extractors stay outside it: they write through
// Endpoint.GetAttributes() directly rather than through a scoped endpoint.
// Fairness policies do too: they reach the request through queue items rather
// than a parameter.

package datalayer

import (
	"fmt"
	"maps"
	"sync"
	"sync/atomic"

	"github.com/go-logr/logr"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// Violations records what a plugin did outside its declarations during one
// extension-point invocation. The scoped request and every endpoint wrapper
// produced by a single call share one instance, so a plugin that reaches for the
// same undeclared key on each of a hundred candidates is reported once rather
// than a hundred times.
//
// The lock is taken only on the rejection path. A conforming plugin never
// touches it, so confinement costs an allowed access nothing beyond the map
// lookup.
type Violations struct {
	mu           sync.Mutex
	write        error
	readReported bool
}

// Write returns the first write rejected during the invocation, or nil when the
// plugin stayed inside its declarations. Extension points that can fail a
// request turn this into an error; those without an error channel ignore it.
func (v *Violations) Write() error {
	v.mu.Lock()
	defer v.mu.Unlock()
	return v.write
}

// recordWrite stores the first rejected write and reports whether this was it.
func (v *Violations) recordWrite(err error) bool {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.write != nil {
		return false
	}
	v.write = err
	return true
}

// recordRead reports whether this is the first rejected read of the invocation.
func (v *Violations) recordRead() bool {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.readReported {
		return false
	}
	v.readReported = true
	return true
}

// ScopedEndpoint wraps a scheduling.Endpoint and confines attribute access to a
// plugin's declared keys. Writes outside Produces() are dropped and recorded;
// reads outside Consumes() (plus the plugin's own Produces(), since a producer
// may read back what it wrote) resolve as absent.
//
// Reads resolve as absent rather than failing because the read paths -- Filter,
// Score -- have no error channel, and every consumer already handles a missing
// optional attribute. Writes have one: a producer's violation is surfaced
// through Violations.Write and turned into an error by the caller that ran it.
//
// Either way the rejection increments a counter, so an extension point that
// cannot fail the request still makes a misdeclared plugin visible in
// production rather than leaving it to log verbosity.
type ScopedEndpoint struct {
	inner fwksched.Endpoint
	scope *invocationScope
	index int
}

// invocationScope is the confinement state shared by the scoped request and
// every ScopedEndpoint of one plugin invocation. Embedding Violations inline
// avoids separate allocations for endpoint scope, request scope, and violations.
type invocationScope struct {
	allowedPut     map[fwkplugin.DataKey]struct{}
	allowedGet     map[fwkplugin.DataKey]struct{}
	typedName      fwkplugin.TypedName
	extensionPoint string
	logger         logr.Logger
	violations     Violations
}

var (
	_ fwksched.Endpoint       = &ScopedEndpoint{}
	_ fwksched.AttributeScope = &invocationScope{}
)

func (e *ScopedEndpoint) GetMetadata() *fwkdl.EndpointMetadata { return e.inner.GetMetadata() }
func (e *ScopedEndpoint) GetMetrics() *fwkdl.Metrics           { return e.inner.GetMetrics() }
func (e *ScopedEndpoint) String() string                       { return e.inner.String() }

// Index returns the endpoint's position in the slice passed to Scope or
// ScopeInvocation, allowing callers such as the scheduler to accumulate scores
// by index without map lookups.
func (e *ScopedEndpoint) Index() int { return e.index }

// Unwrap returns the underlying endpoint. Callers hand plugin results back to
// the framework unwrapped so endpoint identity -- which the scheduler relies on
// to key score maps -- survives the round trip.
func (e *ScopedEndpoint) Unwrap() fwksched.Endpoint { return e.inner }

func (e *ScopedEndpoint) Put(key fwkplugin.DataKey, value fwkdl.Cloneable) {
	if _, ok := e.scope.allowedPut[key]; !ok {
		e.scope.reject(metrics.DataScopeAccessWrite, fmt.Errorf(
			"plugin %q wrote undeclared DataKey %q; add it to Produces()", e.scope.typedName.String(), key))
		return
	}
	e.inner.Put(key, value)
}

func (e *ScopedEndpoint) Get(key fwkplugin.DataKey) (fwkdl.Cloneable, bool) {
	if _, ok := e.scope.allowedGet[key]; !ok {
		e.scope.reject(metrics.DataScopeAccessRead, fmt.Errorf(
			"plugin %q read undeclared DataKey %q; add it to Consumes()", e.scope.typedName.String(), key))
		return nil, false
	}
	return e.inner.Get(key)
}

// Peek returns an uncloned attribute view when key is allowed and the wrapped
// endpoint supports Peek. Callers must not mutate the result. Falls back to
// Get otherwise.
func (e *ScopedEndpoint) Peek(key fwkplugin.DataKey) (fwkdl.Cloneable, bool) {
	if _, ok := e.scope.allowedGet[key]; !ok {
		e.scope.reject(metrics.DataScopeAccessRead, fmt.Errorf(
			"plugin %q read undeclared DataKey %q; add it to Consumes()", e.scope.typedName.String(), key))
		return nil, false
	}
	type peeker interface {
		Peek(fwkplugin.DataKey) (fwkdl.Cloneable, bool)
	}
	if p, ok := e.inner.(peeker); ok {
		return p.Peek(key)
	}
	return e.inner.Get(key)
}

// reject counts the violation and logs it. The first offence of each kind in an
// invocation is logged at Error, the rest at DEBUG: a plugin that misreaches on
// every candidate endpoint would otherwise emit one error line per endpoint per
// request.
func (s *invocationScope) reject(access string, err error) {
	metrics.RecordPluginDataScopeViolation(s.extensionPoint, s.typedName.Type, s.typedName.Name, access)

	first := false
	if access == metrics.DataScopeAccessWrite {
		first = s.violations.recordWrite(err)
	} else {
		first = s.violations.recordRead()
	}
	if first {
		s.logger.Error(err, "Rejected access outside the plugin's declared keys",
			"extensionPoint", s.extensionPoint, "access", access)
		return
	}
	s.logger.V(logging.DEBUG).Info("Rejected access outside the plugin's declared keys",
		"extensionPoint", s.extensionPoint, "access", access, "error", err.Error())
}

// Keys returns only the declared keys that are present, so enumeration cannot
// be used to discover an attribute the plugin may not read.
func (e *ScopedEndpoint) Keys() []fwkplugin.DataKey {
	var keys []fwkplugin.DataKey
	for _, key := range e.inner.Keys() {
		if _, ok := e.scope.allowedGet[key]; ok {
			keys = append(keys, key)
		}
	}
	return keys
}

// Clone returns a copy holding only the declared keys, so cloning cannot be
// used to read around the scope.
func (e *ScopedEndpoint) Clone() fwkdl.AttributeMap {
	clone := fwkdl.NewAttributes()
	for _, key := range e.Keys() {
		if value, ok := e.inner.Get(key); ok {
			clone.Put(key, value)
		}
	}
	return clone
}

// scopeSpec holds the allowed-key sets derived from a plugin's declarations,
// one pair per extension point the plugin implements. The maps are shared
// read-only by every ScopedEndpoint wrapper across all invocations.
//
// A plugin that writes one key from Produce and another from PreRequest
// reaches each only from the hook that declares it. The union covers an
// extension point the plugin does not implement, which is how a caller naming
// a point outside the plugin's hooks -- a test harness, or a hook this package
// does not model -- keeps the plugin's whole declaration.
//
// byExtensionPoint is nil when every hook reaches the union, which is every
// plugin with one hook and every plugin whose keys name no hook.
type scopeSpec struct {
	byExtensionPoint map[string]*hookScope
	union            hookScope
}

// hookScope is the key sets of one extension point.
type hookScope struct {
	allowedPut map[fwkplugin.DataKey]struct{}
	allowedGet map[fwkplugin.DataKey]struct{}
}

// scopeFor returns the key sets that apply at extensionPoint.
func (s *scopeSpec) scopeFor(extensionPoint string) *hookScope {
	if s.byExtensionPoint == nil {
		return &s.union
	}
	if hook, ok := s.byExtensionPoint[extensionPoint]; ok {
		return hook
	}
	return &s.union
}

// scopeSpecs maps a plugin's TypedName to the spec derived from its
// declarations. RegisterScopeSpecs publishes a copy-on-write snapshot at
// startup so hot-path lookups read lock-free without allocating a name string.
var (
	scopeSpecsWriteMu sync.Mutex
	scopeSpecs        atomic.Pointer[map[fwkplugin.TypedName]*scopeSpec]

	// unregisteredReported dedups the error log for plugins missing from
	// scopeSpecs, which Scope would otherwise emit on every invocation.
	unregisteredReported sync.Map // fwkplugin.TypedName -> struct{}
)

// RegisterScopeSpecs derives the allowed-key sets from each plugin's
// Produces() and Consumes() declarations and stores them for Scope to look up.
// Declarations are fixed at plugin construction, so the sets are derived once
// here rather than on every Scope invocation. Call it after all plugins are
// instantiated; registering a typed name again replaces its spec.
func RegisterScopeSpecs(plugins []fwkplugin.Plugin) {
	if len(plugins) == 0 {
		return
	}
	scopeSpecsWriteMu.Lock()
	defer scopeSpecsWriteMu.Unlock()

	var next map[fwkplugin.TypedName]*scopeSpec
	if cur := scopeSpecs.Load(); cur != nil {
		next = make(map[fwkplugin.TypedName]*scopeSpec, len(*cur)+len(plugins))
		maps.Copy(next, *cur)
	} else {
		next = make(map[fwkplugin.TypedName]*scopeSpec, len(plugins))
	}
	for _, p := range plugins {
		next[p.TypedName()] = buildScopeSpec(p)
	}
	scopeSpecs.Store(&next)
}

func buildScopeSpec(p fwkplugin.Plugin) *scopeSpec {
	// A declaration naming an extension point the plugin does not implement is
	// rejected at startup by ValidateAndOrderDataDependencies. Here the
	// resolution falls back to the plugin's implemented hooks, so a plugin is
	// confined to its declarations either way rather than cut off from them.
	resolved, err := resolveKeyExtensionPoints(p)
	if err != nil {
		resolved = keyExtensionPoints{
			produces:    map[fwkplugin.DataKey][]string{},
			consumes:    map[fwkplugin.DataKey][]string{},
			implemented: implementedExtensionPoints(p),
		}
		if producer, ok := p.(fwkplugin.ProducerPlugin); ok {
			for key := range producer.Produces() {
				resolved.produces[key] = resolved.implemented
			}
		}
		if consumer, ok := p.(fwkplugin.ConsumerPlugin); ok {
			deps := consumer.Consumes()
			for _, keys := range []map[fwkplugin.DataKey]any{deps.Required, deps.Optional} {
				for key := range keys {
					resolved.consumes[key] = resolved.implemented
				}
			}
		}
	}

	spec := &scopeSpec{union: newHookScope()}
	for key := range resolved.produces {
		spec.union.allowedPut[key] = struct{}{}
		// A producer may read back its own output.
		spec.union.allowedGet[key] = struct{}{}
	}
	for key := range resolved.consumes {
		spec.union.allowedGet[key] = struct{}{}
	}
	// One hook reaches every key the plugin declares, since a declaration may
	// only name a hook the plugin implements.
	if len(resolved.implemented) <= 1 {
		return spec
	}

	spec.byExtensionPoint = make(map[string]*hookScope, len(resolved.implemented))
	for _, extensionPoint := range resolved.implemented {
		hook := newHookScope()
		for _, name := range runtimeExtensionPointNames(extensionPoint) {
			spec.byExtensionPoint[name] = &hook
		}
	}
	for key, points := range resolved.produces {
		for _, extensionPoint := range points {
			if hook, ok := spec.byExtensionPoint[extensionPoint]; ok {
				hook.allowedPut[key] = struct{}{}
			}
		}
		// The read-back crosses the plugin's own hooks: one hook stashes a
		// value for another to pair with its own result.
		for _, hook := range spec.byExtensionPoint {
			hook.allowedGet[key] = struct{}{}
		}
	}
	for key, points := range resolved.consumes {
		for _, extensionPoint := range points {
			if hook, ok := spec.byExtensionPoint[extensionPoint]; ok {
				hook.allowedGet[key] = struct{}{}
			}
		}
	}
	// Each hook's sets are filled from the same keys as the union and only ever
	// a subset of it, so equal sizes mean equal sets: no key named a hook, and
	// the per-hook lookup would answer the union at every invocation.
	for _, hook := range spec.byExtensionPoint {
		if len(hook.allowedPut) != len(spec.union.allowedPut) ||
			len(hook.allowedGet) != len(spec.union.allowedGet) {
			return spec
		}
	}
	spec.byExtensionPoint = nil
	return spec
}

func newHookScope() hookScope {
	return hookScope{
		allowedPut: map[fwkplugin.DataKey]struct{}{},
		allowedGet: map[fwkplugin.DataKey]struct{}{},
	}
}

// runtimeExtensionPointNames returns the names an extension point is scoped
// under at runtime, which a plugin's own hooks do not always spell the same
// way. A DataProducer declares one hook and the director runs it under two
// names, one per phase. A ResponseComplete processor is a ResponseBodyProcessor
// the director runs, and scopes, under ResponseStreaming. Each reaches the same
// key sets as the hook it declares; without this an end-of-stream processor
// would fall back to the union of its declarations at every invocation.
func runtimeExtensionPointNames(extensionPoint string) []string {
	switch extensionPoint {
	case fwkrh.DataProducerExtensionPoint:
		return []string{fwkrh.DataProducerExtensionPoint, fwkrh.RequestHandlingDataProducerExtensionPoint}
	case fwkrh.ResponseCompleteExtensionPoint:
		return []string{fwkrh.ResponseCompleteExtensionPoint, fwkrh.ResponseStreamingExtensionPoint}
	default:
		return []string{extensionPoint}
	}
}

// scopeSpecFor returns the registered spec for a plugin, deriving and caching
// one from its own declarations when startup registration missed it. The
// declarations are fixed at construction, so a derived spec is the one
// RegisterScopeSpecs would have stored; the miss is a wiring bug worth an error
// log, reported once per typed name, but not a reason to cut a plugin off from
// the data it declared.
func scopeSpecFor(logger logr.Logger, p fwkplugin.Plugin, typedName fwkplugin.TypedName) *scopeSpec {
	if cur := scopeSpecs.Load(); cur != nil {
		if spec, ok := (*cur)[typedName]; ok {
			return spec
		}
	}

	spec := buildScopeSpec(p)
	scopeSpecsWriteMu.Lock()
	cur := scopeSpecs.Load()
	var next map[fwkplugin.TypedName]*scopeSpec
	if cur != nil {
		if existing, ok := (*cur)[typedName]; ok {
			scopeSpecsWriteMu.Unlock()
			return existing
		}
		next = make(map[fwkplugin.TypedName]*scopeSpec, len(*cur)+1)
		maps.Copy(next, *cur)
	} else {
		next = make(map[fwkplugin.TypedName]*scopeSpec, 1)
	}
	next[typedName] = spec
	scopeSpecs.Store(&next)
	scopeSpecsWriteMu.Unlock()

	if _, reported := unregisteredReported.LoadOrStore(typedName, struct{}{}); !reported {
		logger.Error(fmt.Errorf("plugin %q has no registered scope spec; pass it to RegisterScopeSpecs", typedName.String()),
			"Deriving a plugin's scope from its declarations")
	}
	return spec
}

func newInvocationScope(logger logr.Logger, extensionPoint string, p fwkplugin.Plugin) *invocationScope {
	typedName := p.TypedName()
	hook := scopeSpecFor(logger, p, typedName).scopeFor(extensionPoint)
	return &invocationScope{
		allowedPut:     hook.allowedPut,
		allowedGet:     hook.allowedGet,
		typedName:      typedName,
		extensionPoint: extensionPoint,
		logger:         logger,
	}
}

// ScopeBuffer reuses ScopedEndpoint wrappers and endpoint slices across
// sequential plugin invocations within one request. Do not use a buffer
// concurrently.
//
// The next Scope or ScopeInvocation call on the buffer overwrites the returned
// slice and every ScopedEndpoint wrapper in place. Framework callers and
// plugins must not retain a scoped endpoint or the returned slice past the
// current invocation. The next Unscope call reuses the slice that Unscope
// returns, so callers must not retain it past that call.
type ScopeBuffer struct {
	wrappers  []ScopedEndpoint
	scoped    []fwksched.Endpoint
	unscoped  []fwksched.Endpoint
	lastScope *invocationScope
}

func (b *ScopeBuffer) scopeEndpoints(scope *invocationScope, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	b.lastScope = scope
	n := len(endpoints)
	if cap(b.wrappers) < n {
		b.wrappers = make([]ScopedEndpoint, n)
		b.scoped = make([]fwksched.Endpoint, n)
	} else {
		b.wrappers = b.wrappers[:n]
		b.scoped = b.scoped[:n]
	}
	for i, endpoint := range endpoints {
		b.wrappers[i] = ScopedEndpoint{inner: endpoint, scope: scope, index: i}
		b.scoped[i] = &b.wrappers[i]
	}
	return b.scoped
}

// Scope confines endpoints to the plugin's declarations and reuses the
// buffer's backing slices.
func (b *ScopeBuffer) Scope(logger logr.Logger, extensionPoint string, p fwkplugin.Plugin, endpoints []fwksched.Endpoint) ([]fwksched.Endpoint, *Violations) {
	scope := newInvocationScope(logger, extensionPoint, p)
	return b.scopeEndpoints(scope, endpoints), &scope.violations
}

// ScopeInvocation confines request and endpoint attributes under one
// Violations and reuses the buffer's backing slices.
func (b *ScopeBuffer) ScopeInvocation(logger logr.Logger, extensionPoint string, p fwkplugin.Plugin,
	request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint,
) (*fwksched.InferenceRequest, []fwksched.Endpoint, *Violations) {
	scope := newInvocationScope(logger, extensionPoint, p)
	var scopedReq *fwksched.InferenceRequest
	if request != nil {
		scopedReq = request.WithAttributeScope(scope)
	}
	return scopedReq, b.scopeEndpoints(scope, endpoints), &scope.violations
}

// Unscope restores the underlying endpoints into the buffer's reusable
// unscoped slice. The next Unscope call on the buffer overwrites the returned
// slice, so callers must not retain it past that call. The unscoped slice uses
// a separate backing array from scoped, so the input slice may alias the last
// scoped slice.
func (b *ScopeBuffer) Unscope(endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	n := len(endpoints)
	if cap(b.unscoped) < n {
		b.unscoped = make([]fwksched.Endpoint, n)
	} else {
		b.unscoped = b.unscoped[:n]
	}
	for i, endpoint := range endpoints {
		b.unscoped[i] = UnscopeEndpoint(endpoint)
	}
	return b.unscoped
}

// Owns reports whether se belongs to the most recent Scope or ScopeInvocation
// call on this buffer.
func (b *ScopeBuffer) Owns(se *ScopedEndpoint) bool {
	return se != nil && b.lastScope != nil && se.scope == b.lastScope
}

// Scope confines endpoints to what plugin declares. extensionPoint labels the
// violation counter, so a misdeclared plugin is attributable to the point that
// ran it. The returned Violations accumulates what the plugin did outside its
// declarations, for callers whose extension point can report it.
//
// A plugin that declares nothing reaches nothing: an absent declaration is a
// statement that the plugin exchanges no data, not a request to be exempt.
//
// The allowed-key sets come from the registry populated by RegisterScopeSpecs
// at startup, treating Produces() and Consumes() as immutable after
// construction. A plugin missing from the registry has its spec derived from
// its own declarations on first use.
func Scope(logger logr.Logger, extensionPoint string, plugin fwkplugin.Plugin, endpoints []fwksched.Endpoint) ([]fwksched.Endpoint, *Violations) {
	scope := newInvocationScope(logger, extensionPoint, plugin)
	return wrapEndpoints(scope, endpoints), &scope.violations
}

func wrapEndpoints(scope *invocationScope, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	// One backing array rather than an allocation per endpoint: this runs for
	// every filter and scorer on every request, over the whole candidate set.
	wrappers := make([]ScopedEndpoint, len(endpoints))
	scoped := make([]fwksched.Endpoint, len(endpoints))
	for i, endpoint := range endpoints {
		wrappers[i] = ScopedEndpoint{inner: endpoint, scope: scope, index: i}
		scoped[i] = &wrappers[i]
	}
	return scoped
}

// Unscope restores the underlying endpoints of a plugin's result.
func Unscope(endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	unscoped := make([]fwksched.Endpoint, len(endpoints))
	for i, endpoint := range endpoints {
		unscoped[i] = UnscopeEndpoint(endpoint)
	}
	return unscoped
}

// UnscopeEndpoint returns the underlying endpoint of one key of a scorer's
// result. The scheduler sums scores across scorers in a map keyed by endpoint,
// so a wrapper left in a key would split one endpoint's score into several
// entries. Unwrapping each key as it is summed avoids building a rekeyed copy of
// every scorer's result.
func UnscopeEndpoint(endpoint fwksched.Endpoint) fwksched.Endpoint {
	switch e := endpoint.(type) {
	case *ScopedEndpoint:
		return e.inner
	case *fwksched.ScoredEndpoint:
		// A picker can return a copy of a candidate it was given.
		if scoped, ok := e.Endpoint.(*ScopedEndpoint); ok {
			return &fwksched.ScoredEndpoint{Endpoint: scoped.inner, Score: e.Score}
		}
	}
	return endpoint
}

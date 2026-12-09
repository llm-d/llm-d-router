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

// Package agentidentity provides a RequestHeaderProcessor plugin that resolves
// agent identity from provider-specific headers and stores it as a request
// attribute for use by other subsystems (flow control, scheduling, KV cache, etc.).
package agentidentity

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/google/uuid"
	"github.com/prometheus/client_golang/prometheus"

	"github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentidentity/implicitidentity"
)

// AgentIdentityKey is the request-attribute key under which this plugin
// publishes the resolved agent identity. Downstream consumers such as the
// Director read it via scheduling.ReadRequestAttribute to derive the
// FairnessID.
// The key carries no producer name: configuration names this attribute bare
// ("attribute: agent-identity"), and any plugin able to resolve an agent
// identity is an acceptable source.
var AgentIdentityKey = plugin.NewDataKey("agent-identity", "")

// ThreadIDKey is the request-attribute key under which this plugin publishes
// the thread that sent the request: the main conversation or one sub-agent.
// It equals the agent-identity value when no thread header is present, so a
// client that sends none yields one thread per session. With
// implicitIdentity, a request with no thread header gets a thread derived
// from its content when it also has no session header, or only one from
// additionalSessionHeaders.
var ThreadIDKey = plugin.NewDataKey("thread-id", "")

// ParentThreadIDKey is the request-attribute key under which this plugin
// publishes the thread that spawned the sending thread. It is not published
// on a root thread; an absent or empty read means root.
var ParentThreadIDKey = plugin.NewDataKey("parent-thread-id", "")

const (
	PluginType              = "agent-identity"
	ClaudeCodeSessionHeader = "x-claude-code-session-id"
	OpenCodeSessionHeader   = "x-session-affinity"
	// CodexSessionHeader is the current (Codex >= 0.131.0) hyphenated form.
	CodexSessionHeader = "session-id"
	// CodexSessionHeaderLegacy is the underscored form used by Codex 0.130.x;
	// kept as a fallback for the brief window before users upgrade.
	CodexSessionHeaderLegacy = "session_id"
	// ParentSessionHeader is the shared wire-convention header carrying the
	// parent session ID one hop up.
	ParentSessionHeader = "x-parent-session-id"
	// OpenCodeOwnSessionHeader carries the request's own opencode session ID,
	// one conversation per value. It is not interchangeable with
	// OpenCodeSessionHeader (x-session-affinity), which opencode uses for
	// cache affinity and which carries the parent one hop up on opencode 2.x.
	OpenCodeOwnSessionHeader = "x-opencode-session-id"
	// StandardThreadHeader and StandardParentThreadHeader are the canonical
	// llm-d headers: any client can send the thread and parent directly,
	// without harness-specific detection. They are checked before the
	// harness headers.
	StandardThreadHeader       = "x-llm-d-thread-id"
	StandardParentThreadHeader = "x-llm-d-parent-thread-id"
	// Claude Code: a sub-agent sends its agent id; a nested one also sends
	// the parent's. The main thread sends neither.
	ClaudeCodeAgentHeader       = "x-claude-code-agent-id"
	ClaudeCodeParentAgentHeader = "x-claude-code-parent-agent-id"
	// Codex: every thread sends thread-id, and a sub-agent adds the parent
	// thread's id. thread_id is the 0.130.x legacy form.
	CodexThreadHeader       = "thread-id"
	CodexThreadHeaderLegacy = "thread_id"
	CodexParentThreadHeader = "x-codex-parent-thread-id"
)

// defaultPriorityHeaders is the built-in ordered list, always checked. User-
// supplied headers from Parameters.AdditionalSessionHeaders are inserted
// before this list so operators can prepend higher-priority entries without
// losing the defaults.
var defaultPriorityHeaders = []string{
	ClaudeCodeSessionHeader,
	OpenCodeSessionHeader,
	CodexSessionHeader,
	CodexSessionHeaderLegacy,
}

// defaultThreadHeaders is the built-in ordered list of thread-ID headers:
// the standard pair first, then the harness forms. User-supplied headers
// from Parameters.AdditionalThreadHeaders are inserted before it.
var defaultThreadHeaders = []string{
	StandardThreadHeader,
	ClaudeCodeAgentHeader,
	CodexThreadHeader,
	CodexThreadHeaderLegacy,
	OpenCodeOwnSessionHeader,
}

// defaultParentThreadHeaders is the built-in ordered list of parent-ID
// headers: the standard pair first, then the harness forms. User-supplied
// headers from Parameters.AdditionalParentThreadHeaders are inserted before
// it.
var defaultParentThreadHeaders = []string{
	StandardParentThreadHeader,
	ClaudeCodeParentAgentHeader,
	CodexParentThreadHeader,
	ParentSessionHeader,
}

// Parameters is the user-facing plugin configuration block. See the package
// README for a configmap example showing how additionalSessionHeaders extends
// the built-in default list.
type Parameters struct {
	// AdditionalSessionHeaders is prepended to the built-in default list.
	// Order is preserved; the request-time loop short-circuits on first match.
	AdditionalSessionHeaders []string `json:"additionalSessionHeaders,omitempty"`
	// AdditionalThreadHeaders is prepended to the built-in thread list,
	// the same way AdditionalSessionHeaders works for the session list.
	AdditionalThreadHeaders []string `json:"additionalThreadHeaders,omitempty"`
	// AdditionalParentThreadHeaders is prepended to the built-in parent
	// list, the same way AdditionalSessionHeaders works for the session list.
	AdditionalParentThreadHeaders []string `json:"additionalParentThreadHeaders,omitempty"`
	// PublishIdentity stores the resolved identities (agent-identity,
	// thread-id, parent-thread-id) as request attributes. Defaults to true.
	// When false the plugin still resolves the session (for Metrics) but
	// stores no attribute, so no consumer can act on it.
	PublishIdentity *bool `json:"publishIdentity,omitempty"`
	// Metrics exports llm_d_epp_agent_identity_requests_total,
	// llm_d_epp_agent_identity_active_sessions and
	// llm_d_epp_agent_identity_active_sessions_untracked_total. Defaults to
	// false. Only one
	// agent-identity instance per EPP may enable it.
	Metrics bool `json:"metrics,omitempty"`
	// ImplicitIdentity derives the thread-id from the request content for a
	// request with no thread header and no session header, or only one from
	// AdditionalSessionHeaders; a request with no session header also gets
	// that id as its agent-identity. Defaults to false. Requests are tokenized
	// by a token producer with produceAtRequestHeader enabled.
	ImplicitIdentity bool `json:"implicitIdentity,omitempty"`
	// ImplicitIdentityConfig overrides the implicit identity defaults. It is
	// read only when ImplicitIdentity is true.
	ImplicitIdentityConfig implicitidentity.Config `json:"implicitIdentityConfig"`
}

// PluginFactory is the factory function for the agent identity plugin.
func PluginFactory(name string, rawParameters *json.Decoder, handle plugin.Handle) (plugin.Plugin, error) {
	var params Parameters
	if rawParameters != nil {
		if err := rawParameters.Decode(&params); err != nil {
			return nil, fmt.Errorf("agent-identity: failed to decode parameters: %w", err)
		}
	}
	silent := params.PublishIdentity != nil && !*params.PublishIdentity
	if silent && !params.Metrics {
		return nil, errors.New("agent-identity: publishIdentity: false without metrics: true does nothing; remove the plugin or enable metrics")
	}
	var implicitCfg implicitidentity.Config
	if params.ImplicitIdentity {
		if silent {
			return nil, errors.New("agent-identity: implicitIdentity does nothing with publishIdentity: false")
		}
		implicitCfg = params.ImplicitIdentityConfig
		implicitCfg.ApplyDefaults()
		if err := implicitCfg.Validate(); err != nil {
			return nil, fmt.Errorf("agent-identity: implicitIdentityConfig.%w", err)
		}
	}

	p := &Plugin{
		typedName:           plugin.TypedName{Type: PluginType, Name: name},
		priorityHeaders:     mergeHeaders(params.AdditionalSessionHeaders, defaultPriorityHeaders),
		threadHeaders:       mergeHeaders(params.AdditionalThreadHeaders, defaultThreadHeaders),
		parentThreadHeaders: mergeHeaders(params.AdditionalParentThreadHeaders, defaultParentThreadHeaders),
		silent:              silent,
	}
	if params.Metrics {
		var reg prometheus.Registerer
		if handle != nil {
			reg = handle.Metrics()
		}
		c, err := registerMetrics(reg)
		if err != nil {
			return nil, fmt.Errorf("agent-identity: %w", err)
		}
		p.requests = c.requests
		p.activeGauge = c.active
		p.untracked = c.untracked
		p.harnessLabels = newHarnessLabels(maxHarnessLabelValues)
		p.active = newActiveSessions(maxActiveSessions)
		if handle != nil {
			go p.runActiveSessions(handle.Context())
		}
	}
	if params.ImplicitIdentity {
		p.implicit = implicitidentity.NewIndex(implicitCfg)
		p.tokensKey = tokenizer.TokenizedPromptDataKey.WithNonEmptyProducerName(implicitCfg.TokenizedPromptProducerName)
		p.contentThreadSessionHeaders = make(map[string]bool, len(params.AdditionalSessionHeaders))
		for _, h := range mergeHeaders(params.AdditionalSessionHeaders, nil) {
			if !slices.Contains(defaultPriorityHeaders, h) {
				p.contentThreadSessionHeaders[h] = true
			}
		}
		if handle != nil {
			go p.runEviction(handle.Context(), implicitCfg.SweepInterval())
		}
	}
	return p, nil
}

// mergeHeaders returns extras followed by defaults, lowercased. Request headers
// are stored with lowercased keys (see handlers.HandleRequestHeaders), so the
// priority list must match. Duplicates and empty strings are left in — the
// request-time loop short-circuits on first match.
func mergeHeaders(extras, defaults []string) []string {
	merged := make([]string, 0, len(extras)+len(defaults))
	for _, h := range extras {
		merged = append(merged, strings.ToLower(h))
	}
	for _, h := range defaults {
		merged = append(merged, strings.ToLower(h))
	}
	return merged
}

// compile-time interface assertions
var (
	_ fwkrh.RequestHeaderProcessor = &Plugin{}
	_ fwkrh.ResponseBodyProcessor  = &Plugin{}
	_ fwkrh.RequestAbandoned       = &Plugin{}
	_ plugin.ProducerPlugin        = &Plugin{}
	_ plugin.ConsumerPlugin        = &Plugin{}
)

// Plugin resolves agent identity from provider-specific headers and stores it
// as a request attribute for use by other subsystems.
type Plugin struct {
	typedName           plugin.TypedName
	priorityHeaders     []string
	threadHeaders       []string
	parentThreadHeaders []string
	// silent is publishIdentity: false. The zero value publishes, as before.
	silent bool

	// The fields below are nil unless metrics is enabled.
	requests        *prometheus.CounterVec
	activeGauge     *prometheus.GaugeVec
	untracked       prometheus.Counter
	harnessLabels   *metrics.BoundedLabel
	active          *activeSessions
	activeHarnesses map[string]int // owned by the refresh goroutine

	// The fields below are set when implicitIdentity is configured.
	implicit  *implicitidentity.Index
	tokensKey plugin.DataKey
	// contentThreadSessionHeaders holds the additionalSessionHeaders that are
	// not built in, whose sessions get a content-derived thread. The built-in
	// session headers keep thread = session, even when listed again, because
	// their harnesses define how a session relates to its conversations.
	contentThreadSessionHeaders map[string]bool
}

func (p *Plugin) TypedName() plugin.TypedName {
	return p.typedName
}

// Produces declares the agent identity request attributes written by this
// request-header processor. With publishIdentity: false it declares nothing:
// a plugin that requires one of the attributes fails configuration loading
// instead of silently reading nothing, and a plugin that reads one as an
// optional source (session affinity with an attribute source, rendezvous)
// falls back to its next source, as it would without agent-identity.
func (p *Plugin) Produces() map[plugin.DataKey]any {
	if p.silent {
		return nil
	}
	return map[plugin.DataKey]any{
		AgentIdentityKey:  "",
		ThreadIDKey:       "",
		ParentThreadIDKey: "",
	}
}

// Consumes declares the tokenized prompt as an optional input when the
// implicit identity is enabled, so the token producer's header-phase render
// (produceAtRequestHeader) runs before RequestHeader.
func (p *Plugin) Consumes() plugin.DataDependencies {
	if p.implicit == nil {
		return plugin.DataDependencies{}
	}
	return plugin.DataDependencies{
		Optional: map[plugin.DataKey]any{p.tokensKey: fwkrequest.TokenizedRequest{}},
	}
}

func (p *Plugin) RequestHeader(ctx context.Context, request *scheduling.InferenceRequest) error {
	sessionHeader, session := p.resolveSession(request.Headers)
	if p.requests != nil {
		p.observe(request.Headers, sessionHeader, session)
	}
	if p.silent {
		return nil
	}
	if session != "" {
		request.PutAttribute(AgentIdentityKey, session)
	}

	thread, threadHeader := "", ""
	for _, header := range p.threadHeaders {
		if id := strings.TrimSpace(request.Headers[header]); id != "" {
			thread, threadHeader = id, header
			break
		}
	}
	if thread == "" {
		// No thread header: the session is the only thread.
		thread = session
	}
	if p.implicit != nil && threadHeader == "" && (session == "" || p.contentThreadSessionHeaders[sessionHeader]) {
		// No header names the thread, and no harness convention ties it to
		// the session, so the content does. A headerless request also takes
		// it as its session. A request the index does not record keeps its
		// session as its thread or, without one, gets a thread of its own.
		if id := p.implicit.ResolveRequest(ctx, request); id != "" {
			thread = id
			if session == "" {
				request.PutAttribute(AgentIdentityKey, id)
			}
		} else if thread == "" {
			thread = uuid.NewString()
		}
	}
	if thread == "" {
		return nil
	}
	request.PutAttribute(ThreadIDKey, thread)

	parent := ""
	for _, header := range p.parentThreadHeaders {
		if id := strings.TrimSpace(request.Headers[header]); id != "" {
			parent = id
			break
		}
	}
	if parent == "" && threadHeader == ClaudeCodeAgentHeader {
		// A Claude Code sub-agent with no parent header is a depth-1 child
		// of the main thread, whose thread id is the session id.
		parent = session
	}
	if parent != "" && parent != thread {
		request.PutAttribute(ParentThreadIDKey, parent)
	}
	return nil
}

// ResponseBody makes the request's implicit thread available again at end of
// stream, whatever ended the stream: a completed response, a client
// disconnect, an eviction or an error all count, because the conversation's
// client has seen the request resolve either way. Until then a request that
// would join the thread starts a new one, so two conversations that begin
// with the same content do not share a thread.
func (p *Plugin) ResponseBody(_ context.Context, request *scheduling.InferenceRequest, response *fwkrh.Response, _ *datalayer.EndpointMetadata) {
	if p.implicit == nil || request == nil || response == nil || !response.EndOfStream {
		return
	}
	p.implicit.RequestDone(p.contentThread(request), request.RequestID)
}

// RequestAbandoned makes the request's implicit thread available again when
// the request left the director before dispatch, such as a flow-control
// rejection, so its conversation's next request does not start a new thread.
func (p *Plugin) RequestAbandoned(_ context.Context, request *scheduling.InferenceRequest) {
	if p.implicit == nil || request == nil {
		return
	}
	p.implicit.RequestDone(p.contentThread(request), request.RequestID)
}

// contentThread returns the thread id this plugin published for the request,
// content-derived or from a header; the implicit index holds only the
// content-derived ones, so any other id is a no-op for it.
func (p *Plugin) contentThread(request *scheduling.InferenceRequest) string {
	id, ok := scheduling.ReadRequestAttribute[string](request, ThreadIDKey)
	if !ok {
		return ""
	}
	return id
}

// resolveSession returns the first priority header with a non-empty trimmed
// value and that value, or two empty strings when none matches.
func (p *Plugin) resolveSession(headers map[string]string) (header, id string) {
	for _, h := range p.priorityHeaders {
		if v := strings.TrimSpace(headers[h]); v != "" {
			return h, v
		}
	}
	return "", ""
}

// observe records the request in the metrics.
func (p *Plugin) observe(headers map[string]string, sessionHeader, session string) {
	harness := p.harness(headers)
	if sessionHeader == "" {
		p.requests.WithLabelValues(harness, sessionHeaderNone).Inc()
		return
	}
	p.requests.WithLabelValues(harness, sessionHeader).Inc()
	if !p.active.observe(session, harness, time.Now()) {
		p.untracked.Inc()
	}
}

// runEviction removes idle implicit-identity threads every interval, off the
// request path.
func (p *Plugin) runEviction(ctx context.Context, interval time.Duration) {
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			p.implicit.EvictIdle(time.Now())
		}
	}
}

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

// Package thunderagent tracks the KV cache footprint of agentic sessions on
// each pod, based on ThunderAgent (arXiv 2602.13692).
//
// A session (an agent trajectory identified by the session id the
// agent-identity plugin publishes) is bound to one pod, and its KV token
// footprint is tracked from usage reports plus in-flight estimates. The
// engine's own KV utilization cannot serve this purpose: a session waiting on a
// tool call still owns its context in the prefix cache, but those blocks sit on
// the free list and are reported as unused, so on an agentic workload the
// reported utilization stays low while the cache is in fact full. The ledger
// counts idle sessions too.
//
// This file wires the plugin; the ledger lives in manager.go and the request
// hooks in accounting.go.
package thunderagent

import (
	"context"
	"encoding/json"
	"fmt"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentidentity"
)

// ThunderAgentPluginType is the plugin type registered with the framework.
const ThunderAgentPluginType = "thunder-agent"

// inflightEstimateKey is the request attribute under which PreRequest stashes
// the token estimate it charged to the session, so ResponseBody removes
// exactly what was added.
var inflightEstimateKey = fwkplugin.NewDataKey("inflight-estimate", ThunderAgentPluginType)

var (
	_ fwkrh.PreRequest            = &ThunderAgent{}
	_ fwkrh.ResponseBodyProcessor = &ThunderAgent{}
	_ fwkplugin.ConsumerPlugin    = &ThunderAgent{}
	_ fwkplugin.StateDumper       = &ThunderAgent{}
	_ fwkdl.Registrant            = &ThunderAgent{}
	_ fwkdl.EndpointExtractor     = &ThunderAgent{}
	_ fwksched.Scorer             = &ThunderAgent{}
	_ fwkfc.SaturationDetector    = &ThunderAgent{}
	_ fwkfc.FairnessPolicy        = &ThunderAgent{}
)

// ThunderAgent is a single named instance shared by every hookup, so all of
// them read and write the same session ledger.
type ThunderAgent struct {
	typedName fwkplugin.TypedName

	fallbackCapacityTokens float64
	usableCapacityRatio    float64
	forceAdmitTimeout      time.Duration

	mgr     *sessionManager
	metrics *thunderMetrics
}

// Factory builds a ThunderAgent from raw plugin parameters, registers its
// metrics and starts the idle session sweep for the plugin's lifetime.
func Factory(name string, rawParameters *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
	cfg := defaultConfig()
	if rawParameters != nil {
		if err := rawParameters.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("failed to parse the parameters of the '%s' plugin: %w", ThunderAgentPluginType, err)
		}
	}
	if err := cfg.validate(); err != nil {
		return nil, fmt.Errorf("invalid parameters of the '%s' plugin: %w", ThunderAgentPluginType, err)
	}

	a := newThunderAgent(name, cfg)
	if handle != nil {
		if reg := handle.Metrics(); reg != nil {
			if err := a.metrics.register(reg); err != nil {
				return nil, fmt.Errorf("failed to register metrics of the '%s' plugin: %w", ThunderAgentPluginType, err)
			}
		}
		go a.runSweep(handle.Context(), sweepInterval)
	}
	return a, nil
}

// runSweep runs the idle session sweep every interval until ctx is cancelled.
func (a *ThunderAgent) runSweep(ctx context.Context, interval time.Duration) {
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			a.mgr.sweep(time.Now())
		}
	}
}

func newThunderAgent(name string, cfg Config) *ThunderAgent {
	mgr := newSessionManager(cfg)
	return &ThunderAgent{
		typedName:              fwkplugin.TypedName{Type: ThunderAgentPluginType, Name: name},
		fallbackCapacityTokens: float64(cfg.FallbackCapacityTokens),
		usableCapacityRatio:    cfg.UsableCapacityRatio,
		forceAdmitTimeout:      cfg.ForceAdmitTimeout.Duration,
		mgr:                    mgr,
		metrics:                newThunderMetrics(mgr),
	}
}

func (a *ThunderAgent) TypedName() fwkplugin.TypedName {
	return a.typedName
}

// Consumes declares agent identity as a required input and thread-id as an
// optional input so subagent turns within a session are tracked separately when
// agent-identity publishes a thread identifier.
func (a *ThunderAgent) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{
		Required: map[fwkplugin.DataKey]any{agentidentity.AgentIdentityKey: ""},
		Optional: map[fwkplugin.DataKey]any{agentidentity.ThreadIDKey: ""},
	}
}

// Produces declares the request attribute PreRequest writes for the plugin's own
// later hooks; the data layer drops undeclared writes and fails the request.
func (a *ThunderAgent) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{inflightEstimateKey: int64(0)}
}

// sessionID returns the session identifier published by the agent-identity
// plugin, or "" for requests carrying none. The fairness ID is not used: an
// explicit fairness header often carries a tenant rather than a session.
// Anonymous traffic is not tracked.
func sessionID(request *fwksched.InferenceRequest) string {
	if request == nil {
		return ""
	}
	id, _ := fwksched.ReadRequestAttribute[string](request, agentidentity.AgentIdentityKey)
	return id
}

// maxThreadIDBytes bounds client-supplied thread identifiers before they are
// stored as per-session map keys.
const maxThreadIDBytes = 256

// threadID returns the conversation thread identifier published by
// agent-identity, falling back to session when absent or oversized.
func threadID(request *fwksched.InferenceRequest, session string) string {
	if request == nil {
		return session
	}
	id, ok := fwksched.ReadRequestAttribute[string](request, agentidentity.ThreadIDKey)
	if !ok || id == "" || len(id) > maxThreadIDBytes {
		return session
	}
	return id
}

// RegisterDependencies subscribes the plugin to endpoint lifecycle events.
func (a *ThunderAgent) RegisterDependencies(r fwkdl.Registrar) error {
	return r.Register(fwkdl.PendingRegistration{
		Owner:      a.typedName,
		SourceType: sourcenotifications.EndpointNotificationSourceType,
		Extractor:  a,
		DefaultSource: sourcenotifications.NewEndpointDataSource(
			sourcenotifications.EndpointNotificationSourceType,
			sourcenotifications.EndpointNotificationSourceType,
		),
	})
}

// Extract drops an endpoint from the ledger when it leaves the pool.
func (a *ThunderAgent) Extract(_ context.Context, event fwkdl.EndpointEvent) error {
	if event.Type != fwkdl.EventDelete || event.Endpoint == nil {
		return nil
	}
	if md := event.Endpoint.GetMetadata(); md != nil {
		a.mgr.removeEndpoint(md.ID.String())
	}
	return nil
}

// stateDump is the snapshot returned by DumpState. Session ids come from
// client headers, so they are omitted; sessions are only counted.
type stateDump struct {
	RunningSessions int                     `json:"runningSessions"`
	IdleSessions    int                     `json:"idleSessions"`
	PausedSessions  int                     `json:"pausedSessions"`
	Endpoints       map[string]endpointDump `json:"endpoints"`
}

type endpointDump struct {
	WorkingSetTokens float64 `json:"workingSetTokens"`
	CapacityTokens   float64 `json:"capacityTokens"`
}

// DumpState reports session counts and each endpoint's working set and
// capacity, the same values as the metrics.
func (a *ThunderAgent) DumpState() (json.RawMessage, error) {
	snap := a.mgr.snapshot(time.Now())
	dump := stateDump{
		RunningSessions: snap.running,
		IdleSessions:    snap.idle,
		PausedSessions:  snap.paused,
		Endpoints:       make(map[string]endpointDump, len(snap.endpoints)),
	}
	for id, e := range snap.endpoints {
		dump.Endpoints[id] = endpointDump{WorkingSetTokens: e.workingSet, CapacityTokens: e.capacity}
	}
	return json.Marshal(dump)
}

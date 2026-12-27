/*
Copyright 2025 The Kubernetes Authors.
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

package engine

import (
	"errors"
	"fmt"
	"slices"

	"github.com/go-logr/logr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
)

var (
	errPoolNotSynced               = errors.New("inference pool has not synced")
	errDirectorNotConfigured       = errors.New("director is not configured")
	errParserRegistryNotConfigured = errors.New("parser registry is not configured")
	errProtocolUnsupported         = errors.New("parser does not support pool protocol")
	errDiscoveryNotConfigured      = errors.New("discovery plugin is not configured")
)

// AppProtocolSupporter declares the application protocols a parser claims.
type AppProtocolSupporter interface {
	Claims() fwkrh.Claims
}

// PluginReadinessCheckers returns the subset of plugins implementing
// fwkplugin.ReadinessChecker.
func PluginReadinessCheckers(plugins []fwkplugin.Plugin) []fwkplugin.ReadinessChecker {
	checkers := make([]fwkplugin.ReadinessChecker, 0)
	for _, p := range plugins {
		if checker, ok := p.(fwkplugin.ReadinessChecker); ok {
			checkers = append(checkers, checker)
		}
	}
	return checkers
}

// CheckPluginReadiness returns the first readiness error from checkers.
func CheckPluginReadiness(checkers []fwkplugin.ReadinessChecker) error {
	return checkPluginReadiness(log.Log, checkers)
}

func checkPluginReadiness(logger logr.Logger, checkers []fwkplugin.ReadinessChecker) error {
	for _, checker := range checkers {
		if checker == nil {
			continue
		}
		if err := callCheckReady(logger, checker); err != nil {
			return fmt.Errorf("plugin %s is not ready: %w", checker.TypedName(), err)
		}
	}
	return nil
}

// CheckProtocolSupport reports whether every supporter that declares protocols
// supports the synced pool's AppProtocol. Callers must check PoolHasSynced first.
func CheckProtocolSupport(logger logr.Logger, ds Datastore, supporters []AppProtocolSupporter) bool {
	if ds == nil {
		return false
	}
	pool, err := ds.PoolGet()
	if err != nil {
		return true
	}
	// An unset AppProtocol means the operator did not declare a protocol on the
	// pool. Treat that as "no protocol constraint" rather than silently
	// defaulting to HTTP, which would lock out file-discovery deployments and
	// any K8s pool that uses a non-HTTP parser without setting AppProtocol.
	if pool.AppProtocol == "" {
		return true
	}
	for _, supporter := range supporters {
		if supporter == nil {
			continue
		}
		claims, ok := callSupporterClaims(logger, supporter)
		if !ok {
			return false
		}
		supported := claims.Protocols
		if len(supported) == 0 {
			continue
		}
		if !slices.Contains(supported, pool.AppProtocol) {
			logger.Error(nil, "parser does not support pool protocol",
				"supported", supported, "poolProtocol", pool.AppProtocol)
			return false
		}
	}
	return true
}

// DiscoveryReadiness reports a discovery plugin ready once its Ready channel
// is closed, so readiness checks follow the EndpointDiscovery.Ready contract.
type DiscoveryReadiness struct {
	fwkdl.EndpointDiscovery
}

// TypedName returns the underlying discovery plugin's TypedName, or a
// placeholder when no plugin is configured.
func (d DiscoveryReadiness) TypedName() fwkplugin.TypedName {
	if d.EndpointDiscovery == nil {
		return fwkplugin.TypedName{Type: "discovery", Name: "unconfigured"}
	}
	return d.EndpointDiscovery.TypedName()
}

// CheckReady returns nil once the underlying discovery plugin's Ready channel closes.
func (d DiscoveryReadiness) CheckReady() error {
	if d.EndpointDiscovery == nil {
		return errDiscoveryNotConfigured
	}
	select {
	case <-d.Ready():
		return nil
	default:
		return fmt.Errorf("discovery plugin %s is not ready", d.TypedName())
	}
}

// EndpointsAPIReady returns the readiness gate for the endpoints API. With a
// configured discovery plugin the pool is set before discovery runs, so the
// gate follows the plugin's Ready channel; otherwise it follows the pool sync.
func EndpointsAPIReady(ds datastore.Datastore, disc fwkdl.EndpointDiscovery, configuredDiscovery bool) func() bool {
	if !configuredDiscovery {
		return ds.PoolHasSynced
	}
	return func() bool { return callCheckReady(log.Log, DiscoveryReadiness{EndpointDiscovery: disc}) == nil }
}

// CheckLiveness checks the engine's pool sync, required request-handling
// dependencies, and parser protocol compatibility without evaluating plugin,
// data layer, or discovery readiness checkers.
func (e *Engine) CheckLiveness() error {
	if e.datastore == nil || !e.datastore.PoolHasSynced() {
		return errPoolNotSynced
	}
	if e.sessionDeps.Director == nil {
		return errDirectorNotConfigured
	}
	if e.sessionDeps.ParserRegistry == nil {
		return errParserRegistryNotConfigured
	}
	if !CheckProtocolSupport(e.logger, e.datastore, e.protocolSupporters) {
		return errProtocolUnsupported
	}
	return nil
}

// Ready checks CheckLiveness and registered readiness checkers (plugins, data
// layer runtime, and discovery). Process-level state such as leadership and
// drain stays in the binary.
func (e *Engine) Ready() error {
	if err := e.CheckLiveness(); err != nil {
		return err
	}
	return checkPluginReadiness(e.logger, e.readinessCheckers)
}

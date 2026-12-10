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

package kvblock

import "strings"

// Scope says which endpoints can read the block of an index entry.
type Scope string

const (
	// ScopePod: only the pod that the entry names. This is the scope of an
	// entry from a KV event of an engine.
	ScopePod Scope = "pod"
	// ScopeNode: every pod on the node of the cache server that the entry names.
	ScopeNode Scope = "node"
	// ScopePool: every pod of the pool.
	ScopePool Scope = "pool"
)

const (
	nodeScopePrefix  = "node:"
	poolScopePrefix  = "pool:"
	scopeBackendMark = "#"
)

// ScopedIdentifier returns the PodEntry.PodIdentifier of an entry with a node
// or pool scope. owner is the cache server of a node scope (not used for a
// pool scope). backend is the storage backend, or "".
//
// The scope is encoded in the identifier, so the index backends store it
// without a change. A pod identifier is an address and never starts with
// "node:" or "pool:".
func ScopedIdentifier(scope Scope, owner, backend string) string {
	switch scope {
	case ScopeNode:
		if backend != "" {
			return nodeScopePrefix + owner + scopeBackendMark + backend
		}
		return nodeScopePrefix + owner
	case ScopePool:
		return poolScopePrefix + backend
	default:
		return owner
	}
}

// ParseScopedIdentifier is the inverse of ScopedIdentifier. An identifier
// without a scope prefix is a pod identifier.
func ParseScopedIdentifier(id string) (scope Scope, owner, backend string) {
	switch {
	case strings.HasPrefix(id, nodeScopePrefix):
		rest := id[len(nodeScopePrefix):]
		if i := strings.LastIndex(rest, scopeBackendMark); i >= 0 {
			return ScopeNode, rest[:i], rest[i+1:]
		}
		return ScopeNode, rest, ""
	case strings.HasPrefix(id, poolScopePrefix):
		return ScopePool, "", id[len(poolScopePrefix):]
	default:
		return ScopePod, id, ""
	}
}

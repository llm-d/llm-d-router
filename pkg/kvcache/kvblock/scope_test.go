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

import "testing"

func TestScopedIdentifierRoundTrip(t *testing.T) {
	cases := []struct {
		scope          Scope
		owner, backend string
		id             string
	}{
		{ScopeNode, "ns:eng:nodeA", "", "node:ns:eng:nodeA"},
		{ScopeNode, "ns:eng:nodeA", "fs_native", "node:ns:eng:nodeA#fs_native"},
		{ScopePool, "", "fs_native", "pool:fs_native"},
		{ScopePod, "10.0.0.5:8000", "", "10.0.0.5:8000"},
	}
	for _, c := range cases {
		if got := ScopedIdentifier(c.scope, c.owner, c.backend); got != c.id {
			t.Errorf("ScopedIdentifier(%s, %q, %q) = %q, want %q", c.scope, c.owner, c.backend, got, c.id)
		}
		scope, owner, backend := ParseScopedIdentifier(c.id)
		if scope != c.scope || owner != c.owner || backend != c.backend {
			t.Errorf("ParseScopedIdentifier(%q) = (%s, %q, %q), want (%s, %q, %q)", c.id, scope, owner, backend, c.scope, c.owner, c.backend)
		}
	}
}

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

package k8speer

import (
	"encoding/json"
	"strings"
	"testing"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

const (
	withoutNamespace = `{"selector":"app=epp","port":"9005"}`
	withNamespace    = `{"selector":"app=epp","port":"9005","namespace":"epp-ns"}`
)

func TestFactoryNamespace(t *testing.T) {
	// An unset variable reads as an empty one, so the empty rows cover both.
	tests := []struct {
		name   string
		params string
		env    string
	}{
		{name: "defaults_to_namespace_env", params: withoutNamespace, env: "epp-ns"},
		{name: "explicit_namespace_matches_env", params: withNamespace, env: "epp-ns"},
		{name: "explicit_namespace_with_empty_env", params: withNamespace},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("NAMESPACE", tc.env)
			p, err := Factory("peers", fwkplugin.StrictDecoder(json.RawMessage(tc.params)), nil)
			if err != nil {
				t.Fatalf("Factory() = %v", err)
			}
			if got := p.(*Plugin).Namespace(); got != "epp-ns" {
				t.Fatalf("Namespace() = %q, want epp-ns", got)
			}
		})
	}
}

func TestFactoryNamespaceErrors(t *testing.T) {
	tests := []struct {
		name    string
		params  string
		env     string
		wantErr string
	}{
		{name: "no_namespace_and_empty_env", params: withoutNamespace, wantErr: "'namespace' parameter is required when the NAMESPACE environment variable is unset or empty"},
		{name: "explicit_namespace_differs_from_env", params: withNamespace, env: "other", wantErr: `configured 'namespace' "epp-ns" does not match NAMESPACE "other"`},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("NAMESPACE", tc.env)
			_, err := Factory("peers", fwkplugin.StrictDecoder(json.RawMessage(tc.params)), nil)
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("Factory() error = %v, want one with %q", err, tc.wantErr)
			}
		})
	}
}

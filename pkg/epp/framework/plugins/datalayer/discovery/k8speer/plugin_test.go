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
	"os"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestFactoryNamespace(t *testing.T) {
	tests := []struct {
		name    string
		params  string
		env     *string
		want    string
		wantErr string
	}{
		{
			name:   "defaults to NAMESPACE",
			params: `{"selector":"app=epp","port":"9005"}`,
			env:    ptr("epp-ns"),
			want:   "epp-ns",
		},
		{
			name:   "explicit namespace matching NAMESPACE",
			params: `{"selector":"app=epp","port":"9005","namespace":"epp-ns"}`,
			env:    ptr("epp-ns"),
			want:   "epp-ns",
		},
		{
			name:   "explicit namespace without NAMESPACE",
			params: `{"selector":"app=epp","port":"9005","namespace":"epp-ns"}`,
			want:   "epp-ns",
		},
		{
			name:    "explicit namespace not matching NAMESPACE",
			params:  `{"selector":"app=epp","port":"9005","namespace":"other"}`,
			env:     ptr("epp-ns"),
			wantErr: `configured 'namespace' "other" does not match NAMESPACE "epp-ns"`,
		},
		{
			name:    "no namespace and no NAMESPACE",
			params:  `{"selector":"app=epp","port":"9005"}`,
			wantErr: "'namespace' parameter is required when the NAMESPACE environment variable is unset",
		},
		{
			name:    "no namespace and empty NAMESPACE",
			params:  `{"selector":"app=epp","port":"9005"}`,
			env:     ptr(""),
			wantErr: "'namespace' parameter is required when the NAMESPACE environment variable is unset",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("POD_IP", "10.0.0.1")
			if tc.env != nil {
				t.Setenv("NAMESPACE", *tc.env)
			} else {
				unsetEnv(t, "NAMESPACE")
			}
			p, err := Factory("peers", json.NewDecoder(strings.NewReader(tc.params)), nil)
			if tc.wantErr != "" {
				require.ErrorContains(t, err, tc.wantErr)
				return
			}
			require.NoError(t, err)
			require.Equal(t, tc.want, p.(*Plugin).Namespace())
		})
	}
}

func ptr(s string) *string { return &s }

// unsetEnv removes key for the duration of the test and restores it afterwards.
func unsetEnv(t *testing.T, key string) {
	t.Helper()
	t.Setenv(key, "") // registers the restore
	require.NoError(t, os.Unsetenv(key))
}

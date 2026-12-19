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

package runner

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
)

// File mode binds notification sources to a manager of their own, and the runtime then reports
// not ready until they sync. The manager is never started, so the fake API server only serves the
// discovery documents binding needs to map the Pod kind.
func TestBindFileModeNotifications(t *testing.T) {
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch req.URL.Path {
		case "/api":
			_, _ = w.Write([]byte(`{"kind":"APIVersions","versions":["v1"]}`))
		case "/apis":
			_, _ = w.Write([]byte(`{"kind":"APIGroupList","groups":[]}`))
		case "/api/v1":
			_, _ = w.Write([]byte(`{"kind":"APIResourceList","groupVersion":"v1","resources":[{"name":"pods","namespaced":true,"kind":"Pod","verbs":["list","watch"]}]}`))
		default:
			http.NotFound(w, req)
		}
	}))
	t.Cleanup(api.Close)
	kubeconfig := filepath.Join(t.TempDir(), "kubeconfig")
	require.NoError(t, os.WriteFile(kubeconfig, []byte(`apiVersion: v1
kind: Config
clusters: [{name: c, cluster: {server: "`+api.URL+`"}}]
users: [{name: u, user: {token: t}}]
contexts: [{name: c, context: {cluster: c, user: u}}]
current-context: c
`), 0o600))
	t.Setenv("KUBECONFIG", kubeconfig)

	r := NewRunner()
	r.dlRuntime = datalayer.NewRuntime(time.Second)
	mgr, err := r.bindFileModeNotifications("pool-ns")
	require.NoError(t, err)
	assert.Nil(t, mgr, "no manager without notification sources")

	require.NoError(t, r.dlRuntime.Configure(&datalayer.Config{Sources: podSource()}, setupLog))
	mgr, err = r.bindFileModeNotifications("pool-ns")
	require.NoError(t, err)
	require.NotNil(t, mgr)
	assert.ErrorContains(t, r.dlRuntime.CheckReady(), "has not processed its initial events")
}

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

package engine

import (
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strconv"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
)

// The pool's port serves no HTTP, as on a gRPC pool; the models data source
// reaches /v1/models through its port parameter.
func TestModelsResponderReadsModelsFromConfiguredPort(t *testing.T) {
	ctx := t.Context()

	workerHTTP := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			http.NotFound(w, r)
			return
		}
		_, _ = io.WriteString(w, `{"object":"list","data":[{"id":"llama-3-8b"}]}`)
	}))
	defer workerHTTP.Close()
	host, httpPort, err := net.SplitHostPort(workerHTTP.Listener.Addr().String())
	require.NoError(t, err)

	grpcPort, err := net.Listen("tcp", net.JoinHostPort(host, "0"))
	require.NoError(t, err)
	defer grpcPort.Close()

	loaded, err := LoadRawConfig(ctx, &Config{ConfigText: `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: models-responder
- type: models-data-source
  parameters:
    port: ` + httpPort + `
dataLayer:
  sources:
  - pluginRef: models-data-source
`})
	require.NoError(t, err)

	dlRuntime := datalayer.NewRuntime(50 * time.Millisecond)
	cfg, handle, _, err := InstantiateConfig(ctx, loaded.RawConfig, datastore.NewDatastore(ctx, dlRuntime), dlRuntime, 50*time.Millisecond, nil, nil)
	require.NoError(t, err)
	require.NoError(t, dlRuntime.Configure(cfg.DataConfig, logr.Discard()))

	endpoint := dlRuntime.NewEndpoint(ctx, &fwkdl.EndpointMetadata{
		ID:      types.NamespacedName{Namespace: "default", Name: "worker"},
		Address: host,
		Port:    strconv.Itoa(grpcPort.Addr().(*net.TCPAddr).Port),
	})
	require.NotNil(t, endpoint)
	defer dlRuntime.ReleaseEndpoint(endpoint)

	responder := handle.Plugin("models-responder").(fwkrh.Responder)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		resp, err := responder.Respond(ctx, &fwkrh.RequestLine{Method: http.MethodGet, Path: "/v1/models"}, []fwkdl.Endpoint{endpoint})
		if assert.NoError(c, err) && assert.NotNil(c, resp) {
			assert.Equal(c, http.StatusOK, resp.StatusCode)
			assert.JSONEq(c, `{"object":"list","data":[{"id":"llama-3-8b"}]}`, string(resp.Body))
		}
	}, 5*time.Second, 50*time.Millisecond)
}

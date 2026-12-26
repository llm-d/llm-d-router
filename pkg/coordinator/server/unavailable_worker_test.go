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

package server_test

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/codes"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/server"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
)

// imageStep stands in for the render step, which finds the images of a request.
type imageStep struct{}

func (imageStep) Name() string { return "image" }

func (imageStep) Execute(_ context.Context, reqCtx *pipeline.RequestContext) error {
	reqCtx.MultimodalEntries = []pipeline.MultimodalEntry{
		{Modality: reqcommon.ModalityImage, Hash: "h1", Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 1}},
	}
	return nil
}

func requireUnavailable(t *testing.T, addr, path, body, step string) {
	t.Helper()
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://"+addr+path, strings.NewReader(body))
	require.NoError(t, err)
	req.Header.Set(reqcommon.RequestIDHeaderKey, "req-1")
	resp, err := http.DefaultClient.Do(req)
	require.NoError(t, err)
	defer resp.Body.Close()
	got, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	require.Equal(t, http.StatusServiceUnavailable, resp.StatusCode, string(got))
	require.Contains(t, string(got), step+" service unavailable (request_id: req-1)")
}

func TestUnavailableHTTPWorkerMapsTo503(t *testing.T) {
	for _, tc := range []struct {
		newStep func(*gateway.Client, map[string]any) (pipeline.Step, error)
		before  []pipeline.Step
		name    string
	}{
		{name: steps.EncodeStepName + "[0]", newStep: steps.NewEncodeStep, before: []pipeline.Step{imageStep{}}},
		{name: steps.DecodeStepName, newStep: steps.NewDecodeStep},
	} {
		t.Run(tc.name, func(t *testing.T) {
			worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.WriteHeader(http.StatusServiceUnavailable)
			}))
			t.Cleanup(worker.Close)
			gw := gateway.New(config.GatewayConfig{Address: worker.URL})
			step, err := tc.newStep(gw, nil)
			require.NoError(t, err)
			addr := startCoordinatorH2C(t, config.ServerConfig{}, pipeline.New(append(tc.before, step)), gw)

			requireUnavailable(t, addr, reqcommon.PathChatCompletions,
				`{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"http://images/a.png"}}]}]}`,
				tc.name)
		})
	}
}

func TestUnavailableGRPCWorkerMapsTo503(t *testing.T) {
	params := map[string]any{steps.ParamKVConnector: kv.NIXL}
	for name, newStep := range map[string]func(*gateway.Client, map[string]any) (pipeline.Step, error){
		steps.PrefillStepName: steps.NewPrefillStep,
		steps.DecodeStepName:  steps.NewDecodeStep,
	} {
		t.Run(name, func(t *testing.T) {
			worker := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "application/grpc")
				grpctest.WriteStatusTrailer(w, codes.Unavailable, "draining")
			}))
			gw := gateway.New(config.GatewayConfig{Address: worker.URL})
			step, err := newStep(gw, params)
			require.NoError(t, err)
			addr := startCoordinatorH2C(t, config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gw,
				server.WithWorkerProtocol(config.WorkerProtocolGRPC))

			requireUnavailable(t, addr, reqcommon.PathVLLMGenerate,
				`{"model":"m","token_ids":[1,2],"sampling_params":{"max_tokens":1}}`, name)
		})
	}
}

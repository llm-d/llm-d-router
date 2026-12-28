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

package server

import (
	"context"
	"fmt"
	"net/http"
	"time"

	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
)

const (
	// frontendReadinessTimeout stays below the 2s timeout of the chart's
	// readiness probe, so /readyz answers before the kubelet gives up.
	frontendReadinessTimeout = time.Second

	// The liveness paths of both engines return 200 while the process runs.
	vllmFrontendReadinessPath   = "/health_generate"
	sglangFrontendReadinessPath = "/readyz"
)

type frontendReadiness struct {
	client *http.Client
	url    string
}

// newFrontendReadiness uses its own transport because the gateway transport
// starts a trace span for every request, and the kubelet polls /readyz for the
// life of the pod.
func newFrontendReadiness(loopback config.FrontendLoopbackConfig, timeout time.Duration) *frontendReadiness {
	return &frontendReadiness{
		client: &http.Client{
			Transport: &http.Transport{DisableKeepAlives: true},
			Timeout:   timeout,
		},
		url: "http://" + loopback.FrontendAddr + frontendReadinessPath(loopback.Engine),
	}
}

func frontendReadinessPath(engine string) string {
	if engine == config.LoopbackEngineSGLang {
		return sglangFrontendReadinessPath
	}
	return vllmFrontendReadinessPath
}

func (f *frontendReadiness) Ready() error {
	req, err := http.NewRequestWithContext(context.Background(), http.MethodGet, f.url, nil)
	if err != nil {
		return fmt.Errorf("frontend readiness: %w", err)
	}
	resp, err := f.client.Do(req)
	if err != nil {
		return fmt.Errorf("frontend readiness: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("frontend readiness: GET %s returned %d", f.url, resp.StatusCode)
	}
	return nil
}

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

package kv

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"os"
	"strconv"

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// envSGLangBootstrapPort optionally sets the bootstrap port advertised to
// prefill pods when pipeline.sglang.bootstrap_port is unset. A value that is not
// a valid integer is rejected in favor of the default and logged, so the
// fallback is observable.
const (
	envSGLangBootstrapPort     = "SGLANG_BOOTSTRAP_PORT"
	defaultSGLangBootstrapPort = 8998
)

// SGLangConfig is the pipeline.sglang block, read only with kv_connector
// kv-sglang.
type SGLangConfig struct {
	// BootstrapPort is the bootstrap port advertised to prefill pods. Unset
	// falls back to SGLANG_BOOTSTRAP_PORT, then 8998.
	BootstrapPort *int `json:"bootstrap_port,omitempty"`
}

// ParseSGLangConfig decodes the raw pipeline.sglang block. Unknown keys,
// non-integer ports and ports outside 1-65535 are configuration errors.
func ParseSGLangConfig(raw map[string]any) (SGLangConfig, error) {
	var cfg SGLangConfig
	b, err := json.Marshal(raw)
	if err != nil {
		return cfg, fmt.Errorf("pipeline.sglang: %w", err)
	}
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&cfg); err != nil {
		return cfg, fmt.Errorf("pipeline.sglang: %w", err)
	}
	if p := cfg.BootstrapPort; p != nil && (*p < 1 || *p > 65535) {
		return cfg, fmt.Errorf("pipeline.sglang.bootstrap_port must be 1-65535, got %d", *p)
	}
	return cfg, nil
}

// parseSGLangBootstrapPort resolves the bootstrap port from the raw env value.
// An empty value selects the default. rejected is true when a non-empty value
// fails to parse or falls outside the valid TCP port range, in which case the
// default is returned.
func parseSGLangBootstrapPort(raw string) (port int, rejected bool) {
	if raw == "" {
		return defaultSGLangBootstrapPort, false
	}
	p, err := strconv.Atoi(raw)
	if err != nil || p < 1 || p > 65535 {
		return defaultSGLangBootstrapPort, true
	}
	return p, false
}

// NewSGLang builds the kv-sglang connector from cfg.
func NewSGLang(cfg SGLangConfig) Connector {
	if cfg.BootstrapPort != nil {
		return sglangKV{bootstrapPort: *cfg.BootstrapPort}
	}
	raw := os.Getenv(envSGLangBootstrapPort)
	port, rejected := parseSGLangBootstrapPort(raw)
	if rejected {
		log.Log.WithName(loggerName).Error(
			fmt.Errorf("invalid %s %q", envSGLangBootstrapPort, raw),
			"using default SGLang bootstrap port", "default", defaultSGLangBootstrapPort)
	}
	return sglangKV{bootstrapPort: port}
}

// sglangKV implements the SGLang KV transfer protocol. Both prefill and decode
// receive bootstrap coordination fields (port and room ID). PrefillStep
// retains these fields in reqCtx.KVTransferParams;
// PrepareDecodeKVParams forwards those verbatim so the decode pod can open the
// bootstrap channel to the prefill pod.
type sglangKV struct {
	bootstrapPort int
}

func (sglangKV) Name() string { return SGLang }

func (c sglangKV) PreparePrefillKVParams(ctx context.Context, _ *pipeline.RequestContext) map[string]any {
	params := map[string]any{
		reqcommon.FieldBootstrapPort: c.bootstrapPort,
		// Keep the room exact through gateways that decode JSON numbers as float64.
		reqcommon.FieldBootstrapRoom: rand.Int64N(1 << 53), //#nosec G404 -- bootstrap room identifier
	}
	log.FromContext(ctx).WithName(loggerName).V(logutil.TRACE).Info("preparing prefill kv params", "params", params)
	return params
}

func (sglangKV) PrepareDecodeKVParams(ctx context.Context, reqCtx *pipeline.RequestContext) map[string]any {
	out := make(map[string]any, len(reqCtx.KVTransferParams))
	for k, v := range reqCtx.KVTransferParams {
		out[k] = v
	}
	log.FromContext(ctx).WithName(loggerName).V(logutil.TRACE).Info("preparing decode kv params", "params", out)
	return out
}

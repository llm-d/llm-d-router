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

package coordinate2e

import (
	"fmt"
	"strings"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
)

// coordinatorConfigNIXL is the coordinator pipeline config for the e-p-d-pools topology.
// ${NAMESPACE}, ${RENDER_NAMESPACE}, ${VLLM_RENDER_PORT}, and ${GATEWAY_SERVICE} are
// substituted by createCoordinator before the ConfigMap is built.
const coordinatorConfigNIXL = `log_level: 5
server:
  listen_addr: ":8080"
  read_timeout: 30s
  # Recreated per spec behind a group-lived gateway; drain fast so a deleted
  # coordinator stops serving immediately instead of lingering on a stale
  # endpoint the gateway may still route to. 0s is avoided: it makes the
  # server Shutdown context expire instantly and the process exit non-zero.
  shutdown_timeout: 1s

gateway:
  address: "http://${GATEWAY_SERVICE}.${NAMESPACE}.svc:8081"
  max_idle_conns_per_host: 100
  idle_conn_timeout: 90s
  timeout: 60s

pipeline:
  kv_connector: kv-nixl
  ec_connector: ec-nixl
  worker_format: passthrough
  steps:
    - type: replace-media-urls
      params:
        download_timeout: 30s
        max_concurrent_downloads: 10
    - type: render
      params:
        address: "http://vllm-render.${RENDER_NAMESPACE}.svc:${VLLM_RENDER_PORT}"
        timeout: 60s
    - type: encode
      params:
        max_parallel: 8
    - type: prefill
    - type: decode
`

// coordinatorConfigNIXLGenerate is coordinatorConfigNIXL with the tokens-in
// worker format. With worker_format: tokens a chat/completions request collapses to
// the native generate wire format on the encode and prefill steps, which build a
// fresh sampling_params carrying only max_tokens: 1. This exercises a different
// min_tokens-stripping path than the passthrough clone-and-cap path.
var coordinatorConfigNIXLGenerate = mustReplace(
	coordinatorConfigNIXL, "worker_format: passthrough", "worker_format: tokens")

// coordinatorConfigNIXLGenerateMMPayload is coordinatorConfigNIXLGenerate with
// the render step asking the renderer for no tensors (mm_payload: none).
var coordinatorConfigNIXLGenerateMMPayload = mustReplace(
	coordinatorConfigNIXLGenerate, "timeout: 60s\n    - type: encode",
	"timeout: 60s\n        mm_payload: none\n    - type: encode")

// coordinatorConfigTokenizeOnce is the non-disaggregated tokenize-once
// pipeline: render tokenizes the request and decode sends the rendered token
// IDs to one pod with no KV transfer.
var coordinatorConfigTokenizeOnce = withPipeline(`  kv_connector: kv-none
  steps:
    - type: render
      params:
        address: "http://vllm-render.${RENDER_NAMESPACE}.svc:${VLLM_RENDER_PORT}"
        timeout: 60s
    - type: decode
      params:
        forward_prompt_token_ids: true
`)

// coordinatorConfigPassthrough has no steps, so the coordinator registers no
// inference route and forwards every request to a decode pod.
var coordinatorConfigPassthrough = withPipeline("  steps: []\n")

// coordinatorConfigGRPCPassthrough adds vllm.Inference/Generate to the
// passthrough allowlist for standalone coordinator topologies. With no steps,
// cmd/router adds that method itself.
var coordinatorConfigGRPCPassthrough = mustReplace(
	coordinatorConfigPassthrough,
	"  shutdown_timeout: 1s\n",
	"  shutdown_timeout: 1s\n  grpc_allowed_methods:\n    - "+vllmpb.Inference_Generate_FullMethodName+"\n",
)

// coordinatorConfigGRPCRerun runs prefill and decode over vllm.Inference gRPC
// and allows one step re-run per request.
var coordinatorConfigGRPCRerun = withPipeline(`  kv_connector: kv-nixl
  worker_protocol: grpc
  max_step_reruns: 1
  steps:
    - type: prefill
    - type: decode
`)

// coordinatorConfigGRPCEncode runs encode and decode over vllm.Inference gRPC.
var coordinatorConfigGRPCEncode = withPipeline(`  kv_connector: kv-none
  worker_protocol: grpc
  steps:
    - type: encode
    - type: decode
`)

// withPipeline returns coordinatorConfigNIXL with its pipeline section
// replaced by body.
func withPipeline(body string) string {
	head, _, found := strings.Cut(coordinatorConfigNIXL, "pipeline:\n")
	if !found {
		panic("coordinator config: base no longer contains a pipeline section")
	}
	return head + "pipeline:\n" + body
}

// routerEPPBlock is the cmd/router epp block. The engine reads routerEPPConfig
// from the router-config ConfigMap that createRouter builds.
const routerEPPBlock = `epp:
  config_file: /etc/router/epp-config.yaml
  pool_name: ` + poolNameBase + `
  pool_namespace: "${NAMESPACE}"
  # log_level 5 also runs the engine at TRACE, which logs every endpoint's
  # metrics on each refresh. 250ms keeps the router log readable and still
  # refreshes several times within the 2s metrics staleness threshold.
  refresh_metrics_interval: 250ms
`

// routerConfigFor converts a coordinator config into a cmd/router config. It
// removes the gateway block, which cmd/router rejects because it dials the
// worker pods itself, and adds routerEPPBlock. The router serves plain HTTP
// with an unauthenticated metrics endpoint, as the gateway and the EPP of the
// other topologies do.
func routerConfigFor(coordinatorConfig string) string {
	head, rest, found := strings.Cut(coordinatorConfig, "\ngateway:\n")
	if !found {
		panic("coordinator config: no gateway section")
	}
	_, pipeline, found := strings.Cut(rest, "\npipeline:\n")
	if !found {
		panic("coordinator config: no pipeline section after the gateway section")
	}
	head = mustReplace(head, "server:\n", "server:\n  secure_serving: false\n  metrics_endpoint_auth: false\n  enable_endpoints_api: true\n")
	return head + "\n" + routerEPPBlock + "\npipeline:\n" + pipeline
}

var routerConfigSelector = mustReplace(routerConfigFor(coordinatorConfigPassthrough),
	"  pool_name: "+poolNameBase, `  endpoint_selector: backend=blue
  endpoint_target_ports: [8000]`)

// Converting every spec config at initialization makes a base-config edit
// that breaks routerConfigFor fail every E2E_GATEWAY lane, not only the router.
var _ = []string{
	routerConfigFor(coordinatorConfigNIXL),
	routerConfigFor(coordinatorConfigNIXLGenerate),
	routerConfigFor(coordinatorConfigNIXLGenerateMMPayload),
	routerConfigFor(coordinatorConfigTokenizeOnce),
	routerConfigFor(coordinatorConfigPassthrough),
	routerConfigFor(coordinatorConfigGRPCRerun),
}

// mustReplace is strings.Replace that fails at initialization when old is
// absent from s, so a base-config edit cannot silently turn a derived config
// into the base and leave a spec exercising the wrong pipeline.
func mustReplace(s, old, new string) string {
	if !strings.Contains(s, old) {
		panic(fmt.Sprintf("coordinator config: base no longer contains %q", old))
	}
	return strings.Replace(s, old, new, 1)
}

// eppConfig is the scheduling config for the single EPP that serves all three
// phases. Each request runs exactly one scheduling profile, named by its
// x-llm-d-epp-profile header value (see header-profile-handler); the role filters
// narrow the combined encode+prefill+decode pod pool down to the profile's own
// role, since the InferencePool now selects across all three roles at once.
//
// The decode profile uses label-selector-filter instead of decode-filter: the
// decode-filter shorthand hardcodes allowsNoLabel=true (bylabel.NewDecodeRole),
// which is safe only when decode has its own role-scoped InferencePool, so a
// pod without the role label was never a candidate in the first place. Here
// the InferencePool selects across all three roles, so an unlabeled or
// mislabeled encode/prefill pod would otherwise be accepted as a decode
// candidate; label-selector-filter's matchExpressions has no such exception.
const eppConfig = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: openai-parser
- type: vllmhttp-parser
- type: encode-filter
- type: prefill-filter
- type: label-selector-filter
  name: decode-filter
  parameters:
    matchExpressions:
    - key: llm-d.ai/role
      operator: In
      values: ["decode", "prefill-decode", "encode-prefill-decode"]
- name: queue-scorer
  type: endpoint-attribute-scorer
  parameters:
    attributeKey: WaitingQueueSize
    algorithm:
      type: linear_lower_is_better
      normalization:
        adaptiveRange: {}
- type: max-score-picker
- type: header-profile-handler
requestHandler:
  bodyFieldsSanitizationPolicy: trustCaller
  parsers:
  - pluginRef: openai-parser
  - pluginRef: vllmhttp-parser
schedulingProfiles:
- name: encode
  plugins:
  - pluginRef: encode-filter
  - pluginRef: max-score-picker
- name: prefill
  plugins:
  - pluginRef: prefill-filter
  - pluginRef: queue-scorer
    weight: 1
  - pluginRef: max-score-picker
- name: decode
  plugins:
  - pluginRef: decode-filter
  - pluginRef: queue-scorer
    weight: 1
  - pluginRef: max-score-picker
`

// routerEPPConfig is eppConfig with the default strip sanitization policy. Under
// strip, the transfer params and the rendered token IDs reach the workers only
// when the engine accepts the trust token that cmd/router stamps on every
// pipeline call.
var routerEPPConfig = mustReplace(eppConfig, "  bodyFieldsSanitizationPolicy: trustCaller\n", "")

// withGRPCParsers replaces the HTTP inference parsers in an EPP config with
// vllminference-parser and passthrough-parser. The fallback parser forwards
// default gRPC health checks and does not widen the gRPC allowlist.
func withGRPCParsers(cfg string) string {
	cfg = mustReplace(cfg,
		"- type: openai-parser\n- type: vllmhttp-parser\n",
		"- type: vllminference-parser\n- type: passthrough-parser\n",
	)
	return mustReplace(cfg,
		"  - pluginRef: openai-parser\n  - pluginRef: vllmhttp-parser\n",
		"  - pluginRef: vllminference-parser\n  - pluginRef: passthrough-parser\n",
	)
}

// Convert every EPP config at initialization so a base-config edit that breaks
// withGRPCParsers fails every E2E_GATEWAY and E2E_EPP_TOPOLOGY lane.
var _ = []string{
	withGRPCParsers(eppConfig),
	withGRPCParsers(routerEPPConfig),
	withGRPCParsers(eppConfigLeastBusy),
	withGRPCParsers(eppConfigPrefill),
}

// The 3-EPP topology (E2E_EPP_TOPOLOGY=3epp) runs one role-scoped EPP per phase,
// each backing its own role-scoped InferencePool. Because a role-scoped EPP only
// ever sees its own role's pods, it needs no role filter and no profile-selection
// plugin: single-profile-handler picks the one "default" profile, and the Envoy
// route (envoy-3-epp.yaml) is what dispatches each x-llm-d-epp-profile value to the right
// EPP. The openai-parser/vllmhttp-parser request handler matches the single-EPP
// config so the generate path (vllm-http wire format) is parsed the same way.

// eppConfigLeastBusy backs both the encode and decode EPPs: both pick the
// least-busy endpoint (active-request-scorer). Encode has no prefix-cache
// affinity to exploit, and decode is bound by concurrent in-flight requests,
// not prefill throughput, so neither needs the prefill config's cache-affinity
// filter or token-load scorer.
const eppConfigLeastBusy = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: openai-parser
- type: vllmhttp-parser
- type: inflight-load-producer
- type: active-request-scorer
- type: max-score-picker
- type: single-profile-handler
requestHandler:
  bodyFieldsSanitizationPolicy: trustCaller
  parsers:
  - pluginRef: openai-parser
  - pluginRef: vllmhttp-parser
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: active-request-scorer
  - pluginRef: max-score-picker
`

// eppConfigPrefill keeps prefix groups on cache-warm pods
// (prefix-cache-affinity-filter), then picks by queued prefill token load
// (token-load-scorer).
const eppConfigPrefill = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: openai-parser
- type: vllmhttp-parser
- type: approx-prefix-cache-producer
- type: inflight-load-producer
- type: prefix-cache-affinity-filter
- type: token-load-scorer
- type: max-score-picker
- type: single-profile-handler
requestHandler:
  bodyFieldsSanitizationPolicy: trustCaller
  parsers:
  - pluginRef: openai-parser
  - pluginRef: vllmhttp-parser
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: prefix-cache-affinity-filter
  - pluginRef: token-load-scorer
  - pluginRef: max-score-picker
`

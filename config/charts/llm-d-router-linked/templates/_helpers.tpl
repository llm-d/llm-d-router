{{/*
The mode of the router: passthrough, tokenize-once or disaggregated. llm-d-router.coordinator.eppRoles
of the library chart reads the disaggregated value.
*/}}
{{- define "llm-d-router-linked.mode" -}}
{{- $mode := toString .Values.router.linked.mode -}}
{{- if not (has $mode (list "passthrough" "tokenize-once" "disaggregated")) -}}
  {{- fail (printf ".Values.router.linked.mode must be one of [passthrough, tokenize-once, disaggregated], got %q" $mode) -}}
{{- end -}}
{{- $mode -}}
{{- end -}}

{{/*
The inference listener port.
*/}}
{{- define "llm-d-router-linked.port" -}}
{{- $port := trim (toString .Values.router.linked.port) -}}
{{- /* int converts a string that is not a number to 0. */ -}}
{{- if or (not (regexMatch "^[0-9]+$" $port)) (lt (atoi $port) 1) (gt (atoi $port) 65535) -}}
  {{- fail (printf ".Values.router.linked.port must be an integer from 1 to 65535, got %q" $port) -}}
{{- end -}}
{{- atoi $port -}}
{{- end -}}

{{/*
"true" unless router.linked.secureServing is false.
*/}}
{{- define "llm-d-router-linked.secureServing" -}}
{{- ne (toString .Values.router.linked.secureServing) "false" -}}
{{- end -}}

{{/*
The p2p port of the router pods, empty unless router.epp.crossReplica shares state peer to peer.
*/}}
{{- define "llm-d-router-linked.p2pPort" -}}
{{- if eq (include "llm-d-router.crossReplica.activeType" .) "p2p" -}}
  {{- include "llm-d-router.crossReplica.p2pPort" . -}}
{{- end -}}
{{- end -}}

{{/*
The pipeline steps: router.linked.config.pipeline.steps, or the steps of the mode.
*/}}
{{- define "llm-d-router-linked.steps" -}}
{{- $linked := .Values.router.linked -}}
{{- $mode := include "llm-d-router-linked.mode" . -}}
{{- $pipeline := index ($linked.config | default dict) "pipeline" | default dict -}}
{{- $steps := list -}}
{{- if hasKey $pipeline "steps" -}}
  {{- $steps = $pipeline.steps | default list -}}
{{- else if ne $mode "passthrough" -}}
  {{- with $linked.renderAddress -}}
    {{- $steps = append $steps (dict "type" "render" "params" (dict "address" .)) -}}
  {{- end -}}
  {{- if eq $mode "disaggregated" -}}
    {{- $steps = concat $steps (list (dict "type" "prefill") (dict "type" "decode")) -}}
  {{- else -}}
    {{- /* Without the token IDs, the worker tokenizes the prompt a second time. */ -}}
    {{- $steps = append $steps (dict "type" "decode" "params" (dict "forward_prompt_token_ids" true)) -}}
  {{- end -}}
{{- end -}}
{{- toYaml $steps -}}
{{- end -}}

{{/*
The cmd/router config: router.linked.config with the pipeline of the mode and the chart-owned keys.
*/}}
{{- define "llm-d-router-linked.config" -}}
{{- $linked := .Values.router.linked -}}
{{- $mode := include "llm-d-router-linked.mode" . -}}
{{- $cfg := deepCopy ($linked.config | default dict) -}}
{{- $_ := set $cfg "tracing" (eq (toString .Values.router.tracing.enabled) "true") -}}
{{- $server := index $cfg "server" | default dict -}}
{{- $_ = set $server "listen_addr" (printf ":%s" (include "llm-d-router-linked.port" .)) -}}
{{- $_ = set $server "metrics_port" (include "llm-d-router.epp.metricsPort" . | int) -}}
{{- $_ = set $server "secure_serving" (eq (include "llm-d-router-linked.secureServing" .) "true") -}}
{{- /* The same test as the RBAC of the metrics authentication in the library chart. */ -}}
{{- $_ = set $server "metrics_endpoint_auth" (not (not .Values.router.monitoring.prometheus.auth.enabled)) -}}
{{- $_ = set $cfg "server" $server -}}
{{- $pipeline := index $cfg "pipeline" | default dict -}}
{{- $_ = set $pipeline "steps" (include "llm-d-router-linked.steps" . | fromYamlArray) -}}
{{- if and (ne $mode "passthrough") (not (hasKey $pipeline "kv_connector")) -}}
  {{- $_ = set $pipeline "kv_connector" (ternary "kv-nixl" "kv-none" (eq $mode "disaggregated")) -}}
{{- end -}}
{{- $_ = set $cfg "pipeline" $pipeline -}}
{{- $engine := index $cfg "epp" | default dict -}}
{{- $flags := include "llm-d-router.epp.flags" . | fromYaml -}}
{{- $_ = set $engine "config_file" (printf "/config/%s" .Values.router.epp.pluginsConfigFile) -}}
{{- $_ = set $engine "watch_config_file" (eq (toString .Values.router.epp.watchConfigFile) "true") -}}
{{- /* router.epp.crossReplica turns the experimental plugins on. */ -}}
{{- $_ = set $engine "allow_experimental_plugins" (eq (toString (index $flags "allow-experimental-plugins")) "true") -}}
{{- with index $flags "feature-gates" -}}
  {{- $_ = set $engine "feature_gates" (splitList "," (toString .)) -}}
{{- end -}}
{{- $_ = set $engine "endpoint_selector" (include "llm-d-router.labelSelector" .Values.router.modelServers.matchLabels) -}}
{{- $targetPorts := list -}}
{{- range .Values.router.modelServers.targetPorts -}}
  {{- $targetPorts = append $targetPorts (int .number) -}}
{{- end -}}
{{- $_ = set $engine "endpoint_target_ports" $targetPorts -}}
{{- $_ = set $cfg "epp" $engine -}}
{{- toYaml $cfg -}}
{{- end -}}

{{/*
The values that the chart rejects: the routerlib values that have no effect on cmd/router, and the
config keys that the chart or cmd/router owns.
*/}}
{{- define "llm-d-router-linked.validations" -}}
{{- $router := .Values.router -}}
{{- $linked := $router.linked -}}
{{- $mode := include "llm-d-router-linked.mode" . -}}
{{- if or (empty $router.modelServers) (not $router.modelServers.matchLabels) -}}
  {{- fail ".Values.router.modelServers.matchLabels is required: cmd/router selects the model server pods by these labels" -}}
{{- end -}}
{{- include "llm-d-router.validations.deprecations" . -}}
{{- include "llm-d-router.validations.epp.inferenceObjectives" . -}}
{{- $epp := $router.epp | default dict -}}
{{- $unsupported := dict
  "router.inferencePool.create" (ne $router.inferencePool.create false)
  "router.callerAuth.secretName" (include "llm-d-router.callerAuth.secretName" .)
  "router.proxy.enabled" (dig "enabled" false ($router.proxy | default dict))
  "router.coordinator.enabled" (eq (include "llm-d-router.coordinator.enabled" .) "true")
  "router.coordinator.eppTopology" (ne (toString (($router.coordinator | default dict).eppTopology | default "single")) "single")
  "router.latencyPredictor.enabled" (dig "enabled" false ($router.latencyPredictor | default dict))
  "router.tokenizer.enabled" (dig "enabled" false ($router.tokenizer | default dict))
  "router.epp.haMode" $epp.haMode
  "router.epp.autoscaling.enabled" (dig "enabled" false ($epp.autoscaling | default dict))
  "router.epp.env" $epp.env
  "router.epp.replicas" (ne (toString $epp.replicas) "1")
-}}
{{- range $path, $set := $unsupported -}}
  {{- if $set -}}
    {{- fail (printf ".Values.%s is not supported in the llm-d-router-linked chart: configure the router with router.linked" $path) -}}
  {{- end -}}
{{- end -}}
{{- range $name, $role := (($router.coordinator | default dict).roles | default dict) -}}
  {{- if and (kindIs "map" $role) $role.epp -}}
    {{- fail (printf ".Values.router.coordinator.roles.%s.epp is not supported in the llm-d-router-linked chart: one engine schedules every role, set router.epp" $name) -}}
  {{- end -}}
{{- end -}}
{{- range $flag, $_ := ($epp.flags | default dict) -}}
  {{- if not (has $flag (list "allow-experimental-plugins" "feature-gates")) -}}
    {{- fail (printf ".Values.router.epp.flags.%s is not supported in the llm-d-router-linked chart: cmd/router reads only allow-experimental-plugins and feature-gates from router.epp.flags" $flag) -}}
  {{- end -}}
{{- end -}}
{{- $cfg := $linked.config | default dict -}}
{{- $owned := dict
  "gateway" "cmd/router sends each call to the pod that the engine selects"
  "tracing" "use router.tracing.enabled"
  "server.loopback" "cmd/router does not support a pod-local frontend"
  "server.listen_addr" "use router.linked.port"
  "server.secure_serving" "use router.linked.secureServing"
  "server.metrics_port" "use router.metricsPort"
  "server.metrics_endpoint_auth" "use router.monitoring.prometheus.auth.enabled"
  "epp.config_file" "use router.epp.pluginsConfigFile"
  "epp.config_text" "use router.epp.pluginsConfig"
  "epp.watch_config_file" "use router.epp.watchConfigFile"
  "epp.allow_experimental_plugins" "use router.epp.flags.allow-experimental-plugins"
  "epp.feature_gates" "use router.epp.flags.feature-gates"
  "epp.pool_name" "the chart does not support an InferencePool"
  "epp.endpoint_selector" "use router.modelServers.matchLabels"
  "epp.endpoint_target_ports" "use router.modelServers.targetPorts"
-}}
{{- range $path, $reason := $owned -}}
  {{- $parts := splitList "." $path -}}
  {{- $parent := $cfg -}}
  {{- if gt (len $parts) 1 -}}
    {{- $parent = index $cfg (first $parts) | default dict -}}
  {{- end -}}
  {{- if hasKey $parent (last $parts) -}}
    {{- fail (printf ".Values.router.linked.config.%s must not be set: %s" $path $reason) -}}
  {{- end -}}
{{- end -}}
{{- $port := include "llm-d-router-linked.port" . | int -}}
{{- $metricsPort := include "llm-d-router.epp.metricsPort" . | int -}}
{{- $p2pPort := include "llm-d-router-linked.p2pPort" . | int -}}
{{- if or (eq $port $metricsPort) (eq $port $p2pPort) -}}
  {{- fail (printf ".Values.router.linked.port %d collides with router.metricsPort or router.epp.crossReplica.p2p.port" $port) -}}
{{- end -}}
{{- $steps := include "llm-d-router-linked.steps" . | fromYamlArray -}}
{{- $stepsSet := hasKey (index $cfg "pipeline" | default dict) "steps" -}}
{{- if eq $mode "passthrough" -}}
  {{- if or $steps $linked.renderAddress -}}
    {{- fail ".Values.router.linked.mode=passthrough runs no pipeline step: remove router.linked.config.pipeline.steps and router.linked.renderAddress, or set another mode" -}}
  {{- end -}}
{{- else if and $stepsSet $linked.renderAddress -}}
  {{- fail ".Values.router.linked.renderAddress has no effect with router.linked.config.pipeline.steps: set params.address on the render step" -}}
{{- else if and (eq $mode "tokenize-once") (not $stepsSet) (not $linked.renderAddress) -}}
  {{- fail ".Values.router.linked.renderAddress is required when .Values.router.linked.mode=tokenize-once: the render step calls it" -}}
{{- end -}}
{{- range $step := $steps -}}
  {{- if and (eq (toString $step.type) "render") (not ($step.params | default dict).address) -}}
    {{- fail ".Values.router.linked.config.pipeline.steps has a render step without params.address: the router checks the address only when it takes a request" -}}
  {{- end -}}
{{- end -}}
{{- if eq $mode "disaggregated" -}}
  {{- include "llm-d-router.validations.roleValues" . -}}
  {{- include "llm-d-router.validations.requiredRoles" (dict "root" . "epps" (list (dict "context" .)) "required" false "steps" $steps "stepsPath" ".Values.router.linked.config.pipeline.steps") -}}
{{- else -}}
  {{- range $step := $steps -}}
    {{- $stepType := toString (index $step "type") -}}
    {{- if has $stepType (list "encode" "prefill") -}}
      {{- fail (printf ".Values.router.linked.config.pipeline.steps has the step type %s, which requires .Values.router.linked.mode=disaggregated: the EPP config of the other modes has no profile for the role" $stepType) -}}
    {{- end -}}
  {{- end -}}
{{- end -}}
{{- end -}}

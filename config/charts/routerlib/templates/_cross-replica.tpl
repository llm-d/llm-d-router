{{- define "llm-d-router.crossReplica.passwordEnv" -}}EPP_REDIS_PASSWORD{{- end -}}

{{- define "llm-d-router.crossReplica.type" -}}
{{- $crossReplica := .Values.router.epp.crossReplica | default dict -}}
{{- $raw := $crossReplica.type | default "redis" -}}
{{- $type := toString $raw | trim | lower -}}
{{- if eq $type "" -}}
  {{- $type = "redis" -}}
{{- end -}}
{{- if not (has $type (list "redis" "p2p")) -}}
  {{- fail (printf "router.epp.crossReplica.type must be \"redis\" or \"p2p\", got %q" (toString $crossReplica.type)) -}}
{{- end -}}
{{- $type -}}
{{- end -}}

{{/*
The cross-replica type, empty when router.epp.crossReplica.enabled is false.
*/}}
{{- define "llm-d-router.crossReplica.activeType" -}}
{{- if (.Values.router.epp.crossReplica | default dict).enabled -}}
  {{- include "llm-d-router.crossReplica.type" . -}}
{{- end -}}
{{- end -}}

{{- define "llm-d-router.crossReplica.p2pPort" -}}
{{- $crossReplica := .Values.router.epp.crossReplica | default dict -}}
{{- $p2p := $crossReplica.p2p | default dict -}}
{{- $rawPort := 9005 -}}
{{- if and (hasKey $p2p "port") (not (kindIs "invalid" $p2p.port)) -}}
  {{- $rawPort = $p2p.port -}}
{{- end -}}
{{- $portStr := trim (toString $rawPort) -}}
{{- if not (regexMatch "^[0-9]+$" $portStr) -}}
  {{- fail (printf "router.epp.crossReplica.p2p.port must be an integer between 1 and 65535, got %q" $portStr) -}}
{{- end -}}
{{- $port := atoi $portStr -}}
{{- if or (lt $port 1) (gt $port 65535) -}}
  {{- fail (printf "router.epp.crossReplica.p2p.port must be between 1 and 65535, got %d" $port) -}}
{{- end -}}
{{- $extProcPort := include "llm-d-router.epp.extProcPort" . | int -}}
{{- $grpcHealthPort := .Values.router.epp.grpcHealthPort | default 9003 | int -}}
{{- $metricsPort := include "llm-d-router.epp.metricsPort" . | int -}}
{{- if or (eq $port $extProcPort) (eq $port $grpcHealthPort) (eq $port $metricsPort) -}}
  {{- fail (printf "router.epp.crossReplica.p2p.port (%d) conflicts with an EPP built-in port (grpc=%d, grpc-health=%d, metrics=%d)" $port $extProcPort $grpcHealthPort $metricsPort) -}}
{{- end -}}
{{- $namedEPPPorts := dict "grpc" $extProcPort "grpc-health" $grpcHealthPort "metrics" $metricsPort -}}
{{- $hasAutomaticP2PPort := true -}}
{{- range .Values.router.epp.extraContainerPorts | default list -}}
  {{- if or (eq (toString .name) "p2p") (eq (int (.containerPort | default 0)) $port) -}}
    {{- $hasAutomaticP2PPort = false -}}
  {{- end -}}
  {{- if and (hasKey . "name") (hasKey . "containerPort") -}}
    {{- $_ := set $namedEPPPorts (toString .name) (int .containerPort) -}}
  {{- end -}}
{{- end -}}
{{- if $hasAutomaticP2PPort -}}
  {{- $_ := set $namedEPPPorts "p2p" $port -}}
{{- end -}}
{{- if eq (include "llm-d-router.epp.extraServicePortsOnEPP" .) "true" -}}
  {{- range $index, $servicePort := .Values.router.extraServicePorts | default list -}}
    {{- $targetPort := $servicePort.targetPort | default $servicePort.port -}}
    {{- $targetPortString := trim (toString $targetPort) -}}
    {{- if regexMatch "^[0-9]+$" $targetPortString -}}
      {{- if eq $port (atoi $targetPortString) -}}
        {{- fail (printf "router.epp.crossReplica.p2p.port (%d) conflicts with an EPP-selected Service target port (%d)" $port (atoi $targetPortString)) -}}
      {{- end -}}
    {{- else if and (hasKey $namedEPPPorts $targetPortString) (eq $port (int (index $namedEPPPorts $targetPortString))) -}}
      {{- fail (printf "router.epp.crossReplica.p2p.port (%d) conflicts with an EPP-selected Service target port named %q" $port $targetPortString) -}}
    {{- end -}}
  {{- end -}}
{{- end -}}
{{- if and (eq (include "llm-d-router.isStandaloneChart" .) "true") (eq (include "llm-d-router.proxyMode" .) "sidecar") -}}
  {{- $proxy := include "llm-d-router.proxy" . | fromYaml -}}
  {{- if eq (toString (dig "enabled" false $proxy)) "true" -}}
    {{- range $proxy.ports | default list -}}
      {{- $proxyPort := int (.containerPort | default 0) -}}
      {{- if eq $port $proxyPort -}}
        {{- fail (printf "router.epp.crossReplica.p2p.port (%d) conflicts with a sidecar proxy port (%s, %d)" $port (toString .name) $proxyPort) -}}
      {{- end -}}
    {{- end -}}
  {{- end -}}
{{- end -}}
{{- $port -}}
{{- end -}}

{{/* Plugin dependencies are resolved by EPP, including custom plugin types. */}}
{{- define "llm-d-router.crossReplica.notes" -}}
{{- if (.Values.router.epp.crossReplica | default dict).enabled }}
{{- $type := include "llm-d-router.crossReplica.type" . -}}
{{- if eq $type "p2p" }}
NOTE: Peer-to-peer cross-replica sync listens on unauthenticated plaintext gRPC port {{ include "llm-d-router.crossReplica.p2pPort" . }}.
Isolate this port to EPP pods with a Kubernetes NetworkPolicy.
The unmodified default and optimized-baseline profiles share capped recent
approximate prefix-cache windows across replicas, but do not consume shared
in-flight load. In active-active mode, select payload-agnostic.yaml or add a
consumer such as active-request-scorer to the scheduling profile.
{{- else }}
WARNING: Redis configuration alone does not enable shared in-flight load.
The unmodified default and optimized-baseline profiles do not consume in-flight load.
Select payload-agnostic.yaml or configure a consumer such as active-request-scorer
in the scheduling profile. Keep syncCrossReplicaState enabled (default) on both
inflight-load-producer and approx-prefix-cache-producer to share in-flight load
and capped recent approximate prefix-cache windows across replicas (set
syncCrossReplicaState: false to keep either local).
{{- end -}}
{{- end -}}
{{- end -}}

{{/*
Whether EPP runs with the flowControl feature gate. Matches the EPP: the last
entry wins, and --feature-gates entries apply after the config's featureGates.
*/}}
{{- define "llm-d-router.crossReplica.flowControlEnabled" -}}
{{- $gates := .config.featureGates | default list -}}
{{- $eppFlags := include "llm-d-router.epp.flags" .root | fromYaml -}}
{{- with index $eppFlags "feature-gates" -}}
  {{- $gates = concat $gates (splitList "," (toString .)) -}}
{{- end -}}
{{- $enabled := false -}}
{{- range $gates -}}
  {{- $parts := splitList "=" . -}}
  {{- if eq (first $parts) "flowControl" -}}
    {{- $enabled = or (eq (len $parts) 1) (has (index $parts 1 | trim | lower) (list "1" "t" "true")) -}}
  {{- end -}}
{{- end -}}
{{- $enabled -}}
{{- end -}}

{{/* Augment the selected config without changing its scheduling profile. */}}
{{- define "llm-d-router.crossReplica.config" -}}
{{- $root := .root -}}
{{- $config := .config -}}
{{- $crossReplica := $root.Values.router.epp.crossReplica | default dict -}}
{{- if or (ne $config.apiVersion "llm-d.ai/v1") (ne $config.kind "EndpointPickerConfig") -}}
  {{- fail "router.epp.crossReplica.enabled requires an llm-d.ai/v1 EndpointPickerConfig" -}}
{{- end -}}
{{- $type := include "llm-d-router.crossReplica.type" $root -}}
{{- $syncInterval := $crossReplica.syncInterval | default "" | toString | trim -}}
{{- if not $syncInterval -}}
  {{- $syncInterval = ternary "20ms" "200ms" (eq $type "p2p") -}}
{{- end -}}
{{- $publishTimeout := $crossReplica.publishTimeout | default "1s" -}}
{{- $plugins := $config.plugins | default list -}}
{{- $dataLayer := $config.dataLayer | default dict -}}
{{- if hasKey $dataLayer "crossReplica" -}}
  {{- fail "selected EPP config already configures crossReplica; configure it manually or use router.epp.crossReplica" -}}
{{- end -}}
{{- $flowControl := $config.flowControl | default dict -}}
{{- if hasKey $flowControl "crossReplica" -}}
  {{- fail "selected EPP config already configures flowControl.crossReplica; configure it manually or use router.epp.crossReplica" -}}
{{- end -}}
{{- if eq $type "p2p" -}}
  {{- $port := include "llm-d-router.crossReplica.p2pPort" $root -}}
  {{- $p2p := $crossReplica.p2p | default dict -}}
  {{- range $plugins -}}
    {{- if or (eq .type "p2p-syncer") (eq .name "p2p-syncer") -}}
      {{- fail "selected EPP config already configures p2p-syncer; configure it manually or use router.epp.crossReplica" -}}
    {{- end -}}
    {{- if or (eq .type "k8s-peer-discovery") (eq .name "k8s-peer-discovery") -}}
      {{- fail "selected EPP config already configures k8s-peer-discovery; configure it manually or use router.epp.crossReplica" -}}
    {{- end -}}
  {{- end -}}
  {{- $discovery := $dataLayer.discovery | default dict -}}
  {{- if hasKey $discovery "peers" -}}
    {{- fail "selected EPP config already configures dataLayer.discovery.peers; configure it manually or use router.epp.crossReplica" -}}
  {{- end -}}
  {{- $selector := include "llm-d-router.labelSelector" (include "llm-d-router.selectorLabels" $root | fromYaml) -}}
  {{- $eppFlags := include "llm-d-router.epp.flags" $root | fromYaml -}}
  {{- $peerParams := dict "selector" $selector "port" (toString $port) "namespace" $root.Release.Namespace -}}
  {{- if index $eppFlags "ha-enable-leader-election" -}}
    {{- $_ := set $peerParams "includeNotReady" true -}}
  {{- end -}}
  {{- $p2pParams := dict "port" (toString $port) "stateTTL" ($p2p.stateTTL | default "2s") "refreshInterval" ($p2p.refreshInterval | default "100ms") -}}
  {{- with $p2p.maxEntriesPerKey -}}
    {{- $_ := set $p2pParams "maxEntriesPerKey" (int64 .) -}}
  {{- end -}}
  {{- $plugins = append $plugins (dict "type" "k8s-peer-discovery" "parameters" $peerParams) -}}
  {{- $plugins = append $plugins (dict "type" "p2p-syncer" "parameters" $p2pParams) -}}
  {{- $_ := set $config "plugins" $plugins -}}
  {{- $_ := set $discovery "peers" (dict "pluginRef" "k8s-peer-discovery") -}}
  {{- $_ := set $dataLayer "discovery" $discovery -}}
  {{- $_ := set $dataLayer "crossReplica" (dict "syncerPluginRef" "p2p-syncer" "syncInterval" $syncInterval "publishTimeout" $publishTimeout) -}}
  {{- $_ := set $config "dataLayer" $dataLayer -}}
{{- else -}}
  {{- $redis := $crossReplica.redis | default dict -}}
  {{- if not $redis.address -}}
    {{- fail "router.epp.crossReplica.redis.address is required" -}}
  {{- end -}}
  {{- if hasKey $redis "password" -}}
    {{- fail "router.epp.crossReplica.redis does not accept a plaintext password; use passwordSecretRef" -}}
  {{- end -}}
  {{- $parameters := dict "address" $redis.address "db" $redis.db "stateTTL" $redis.stateTTL "coordinationTTL" $redis.coordinationTTL -}}
  {{- with $redis.passwordSecretRef -}}
    {{- if or (not .name) (not .key) -}}
      {{- fail "router.epp.crossReplica.redis.passwordSecretRef requires name and key" -}}
    {{- end -}}
    {{- $envName := include "llm-d-router.crossReplica.passwordEnv" $root -}}
    {{- $_ := set $parameters "passwordEnv" $envName -}}
  {{- end -}}
  {{- range $plugins -}}
    {{- if or (eq .type "redis-syncer") (eq .name "redis-syncer") -}}
      {{- fail "selected EPP config already configures redis-syncer; configure it manually or use router.epp.crossReplica" -}}
    {{- end -}}
  {{- end -}}
  {{- $_ := set $config "plugins" (append $plugins (dict "type" "redis-syncer" "parameters" $parameters)) -}}
  {{- $_ := set $dataLayer "crossReplica" (dict "syncerPluginRef" "redis-syncer" "syncInterval" $syncInterval "publishTimeout" $publishTimeout) -}}
  {{- $_ := set $config "dataLayer" $dataLayer -}}
{{- end -}}
{{- if eq (include "llm-d-router.crossReplica.flowControlEnabled" .) "true" -}}
  {{- $_ := set $flowControl "crossReplica" $dataLayer.crossReplica -}}
  {{- $_ := set $config "flowControl" $flowControl -}}
{{- end -}}
{{- toYaml $config -}}
{{- end -}}

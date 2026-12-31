{{/*
Common labels
*/}}
{{- define "llm-d-router.labels" -}}
{{- /* In the perRole topology of the coordinator, the release has no EPP that could name its objects. */ -}}
{{- $perRole := eq (include "llm-d-router.coordinator.eppTopology" .) "perRole" -}}
app.kubernetes.io/name: {{ ternary (include "llm-d-router.baseName" . | trunc 40 | trimAll "-") (include "llm-d-router.name" .) $perRole }}
{{- if .Chart.AppVersion }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end }}
{{- end }}

{{/*
Base of the standalone resource names. router.fullnameOverride lets one release
hold several aliased instances of the standalone chart.
*/}}
{{- define "llm-d-router.baseName" -}}
{{- (.Values.router.fullnameOverride | default "" | trim) | default .Release.Name | default "default-pool" | lower | trim -}}
{{- end -}}

{{/*
Whether the current chart is llm-d-router-standalone. Helm replaces .Chart.Name
with the dependency alias, so the chart declares its kind in its values.
*/}}
{{- define "llm-d-router.isStandaloneChart" -}}
{{- if eq (.Values.router.chartKind | default "") "standalone" -}}
true
{{- else -}}
false
{{- end -}}
{{- end -}}

{{/*
Whether the current chart is llm-d-router-linked, declared as for llm-d-router.isStandaloneChart.
*/}}
{{- define "llm-d-router.isLinkedChart" -}}
{{- eq (.Values.router.chartKind | default "") "linked" -}}
{{- end -}}

{{/*
Suffix of the router resource names: the linked chart deploys cmd/router, the other charts an EPP.
*/}}
{{- define "llm-d-router.nameSuffix" -}}
{{- ternary "router" "epp" (eq (include "llm-d-router.isLinkedChart" .) "true") -}}
{{- end -}}

{{/*
Router deployment name
*/}}
{{- define "llm-d-router.name" -}}
{{- $base := include "llm-d-router.baseName" . | trunc 40 -}}
{{ $base }}-{{ include "llm-d-router.nameSuffix" . }}
{{- end -}}

{{/*
Return the default container securityContext with user overrides merged. A key
set to null removes that default key, and a null value renders no
securityContext.
*/}}
{{- define "llm-d-router.containerSecurityContext" -}}
{{- if kindIs "invalid" .overrides -}}
{{- else -}}
{{- $securityContext := dict
    "allowPrivilegeEscalation" false
    "readOnlyRootFilesystem" true
    "runAsNonRoot" true
    "capabilities" (dict "drop" (list "ALL"))
-}}
{{- $securityContext = mergeOverwrite $securityContext (deepCopy (.overrides | default dict)) -}}
{{- include "llm-d-router.dropNulls" $securityContext -}}
{{- toYaml $securityContext -}}
{{- end -}}
{{- end -}}

{{/*
Cluster RBAC unique name
*/}}
{{- define "llm-d-router.cluster-rbac-name" -}}
{{- $release := include "llm-d-router.baseName" . }}
{{- $ns := .Release.Namespace | default "default" | lower | trim }}
{{- if and (le (len $release) 40) (le (len $ns) 40) }}
{{- printf "%s-%s-%s" $release $ns (include "llm-d-router.nameSuffix" .) | quote }}
{{- else }}
{{- /* Truncating alone would let two namespaces share one cluster-scoped name. */ -}}
{{- $hash := printf "%s/%s" $release $ns | sha256sum | trunc 8 }}
{{- printf "%s-%s-%s-%s" ($release | trunc 40) ($ns | trunc 40) $hash (include "llm-d-router.nameSuffix" .) | quote }}
{{- end }}
{{- end -}}

{{/*
Return the sidecar proxy ports used for metrics or Kubernetes probes. Service
target ports are allowed separately.
*/}}
{{- define "llm-d-router.proxy.sidecarPolicyPorts" -}}
{{- $ports := list -}}
{{- $proxy := include "llm-d-router.proxy" . | fromYaml -}}
{{- $proxyPorts := $proxy.ports | default list -}}
{{- $servicePorts := .Values.router.extraServicePorts | default list -}}
{{- $requiredPorts := dict -}}
{{- $metricsPort := include "llm-d-router.proxy.metricsPort" . | int -}}
{{- $_ := set $requiredPorts (toString $metricsPort) true -}}
{{- range $probeKey := list "livenessProbe" "readinessProbe" "startupProbe" -}}
  {{- $probe := index $proxy $probeKey | default dict -}}
  {{- $probePort := "" -}}
  {{- range $handlerKey := list "httpGet" "tcpSocket" "grpc" -}}
    {{- $handler := index $probe $handlerKey | default dict -}}
    {{- if hasKey $handler "port" -}}
      {{- $probePort = index $handler "port" -}}
    {{- end -}}
  {{- end -}}
  {{- $probePortString := trim (toString $probePort) -}}
  {{- if regexMatch "^[0-9]+$" $probePortString -}}
    {{- $_ := set $requiredPorts $probePortString true -}}
  {{- else if ne $probePortString "" -}}
    {{- range $proxyPort := $proxyPorts -}}
      {{- if eq (toString $proxyPort.name) $probePortString -}}
        {{- $_ := set $requiredPorts (toString $proxyPort.containerPort) true -}}
      {{- end -}}
    {{- end -}}
  {{- end -}}
{{- end -}}
{{- range $proxyPort := $proxyPorts -}}
  {{- $port := $proxyPort.containerPort -}}
  {{- if hasKey $requiredPorts (toString $port) -}}
  {{- $servicePort := false -}}
  {{- range $servicePorts -}}
      {{- $targetPort := .targetPort | default .port -}}
      {{- $protocol := .protocol | default "TCP" -}}
      {{- if and (eq (toString $protocol) "TCP") (or (eq (toString $targetPort) (toString $port)) (eq (toString $targetPort) (toString $proxyPort.name))) -}}
      {{- $servicePort = true -}}
    {{- end -}}
  {{- end -}}
  {{- if not $servicePort -}}
    {{- $ports = append $ports $port -}}
  {{- end -}}
  {{- end -}}
{{- end -}}
{{- toYaml $ports -}}
{{- end -}}

{{/*
Selector labels
*/}}
{{- define "llm-d-router.selectorLabels" -}}
{{- if eq (include "llm-d-router.isLinkedChart" .) "true" -}}
llm-d-router-linked: {{ include "llm-d-router.name" . }}
{{- else if eq .Values.router.inferencePool.create false -}}
{{- /* LOGIC FOR STANDALONE EPP MODE */ -}}
llm-d-router-standalone: {{ include "llm-d-router.name" . }}
{{- else -}}
{{- /* LOGIC FOR PARENT (LLM-D-ROUTER-GATEWAY) MODE */ -}}
llm-d-router-gateway: {{ include "llm-d-router.name" . }}
{{- end -}}
{{- end -}}

{{/*
Mode labels
*/}}
{{- define "llm-d-router.modeLabels" -}}
{{- if eq .Values.router.inferencePool.create false -}}
llm-d.ai/igw-mode: llm-d-router-standalone
{{- else -}}
llm-d.ai/igw-mode: llm-d-router-gateway
{{- end -}}
{{- end -}}

{{/*
Return the monitoring provider name.

If router.monitoring.provider.name is unset/empty, default to
prometheusoperator.
*/}}
{{- define "llm-d-router.monitoring.provider.name" -}}
{{- $monitoring := .Values.router.monitoring | default dict -}}
{{- $mp := index $monitoring "provider" | default dict -}}
{{- $mpName := index $mp "name" | default "" -}}
{{- if and (kindIs "string" $mpName) (ne (trim $mpName) "") -}}
{{- $mpName -}}
{{- else -}}
prometheusoperator
{{- end -}}
{{- end -}}

{{/*
Return the monitoring provider config object.

When router.monitoring.provider.name is unset/empty, use the
prometheusoperator defaults.
*/}}
{{- define "llm-d-router.monitoring.provider" -}}
{{- $monitoring := .Values.router.monitoring | default dict -}}
{{- $mp := index $monitoring "provider" | default dict -}}
{{- $mpName := include "llm-d-router.monitoring.provider.name" . -}}
{{- $resolved := dict "name" $mpName -}}
{{- if eq (lower $mpName) "gmp" -}}
  {{- $gmp := index $mp "gmp" | default dict -}}
  {{- $_ := set $resolved "gmp" (deepCopy $gmp) -}}
{{- else -}}
  {{- $_ := set $resolved "prometheusoperator" (index $mp "prometheusoperator" | default dict) -}}
{{- end -}}
{{- toYaml $resolved -}}
{{- end -}}

{{/*
Return the standalone proxy type.
*/}}
{{- define "llm-d-router.proxyType" -}}
{{- $proxy := .Values.router.proxy | default dict -}}
{{- default "envoy" ($proxy.proxyType | default "envoy") | lower -}}
{{- end -}}

{{/*
Return the standalone proxy deployment mode: "sidecar" (proxy runs in the EPP
pod) or "service" (proxy runs as its own horizontally scalable Deployment).
*/}}
{{- define "llm-d-router.proxyMode" -}}
{{- $proxy := .Values.router.proxy | default dict -}}
{{- default "sidecar" ($proxy.mode | default "sidecar") | lower -}}
{{- end -}}

{{/*
Name of the standalone proxy Deployment and Service used in service mode.
*/}}
{{- define "llm-d-router.proxyName" -}}
{{- $base := include "llm-d-router.baseName" . | trunc 40 -}}
{{ $base }}-proxy
{{- end -}}

{{/*
Selector labels for the service-mode proxy Deployment and Service. Distinct
from the EPP selector so the proxy and EPP pods are never co-selected.
*/}}
{{- define "llm-d-router.proxySelectorLabels" -}}
llm-d-router-proxy: {{ include "llm-d-router.proxyName" . }}
{{- end -}}

{{/*
Effective name of the proxy ConfigMap. A user-supplied
router.proxy.configMap.name wins; otherwise the name is release-scoped so two
releases can share a namespace. Both the ConfigMap and the volume that mounts
it must use this helper.
*/}}
{{- define "llm-d-router.proxyConfigMapName" -}}
{{- $proxy := include "llm-d-router.proxy" . | fromYaml | default dict -}}
{{- $configMap := index $proxy "configMap" | default dict -}}
{{- $name := index $configMap "name" | default "" -}}
{{- if empty $name -}}
{{- $base := include "llm-d-router.baseName" . | trunc 40 -}}
{{- $name = printf "%s-%s" $base (include "llm-d-router.proxyType" .) -}}
{{- end -}}
{{- $name -}}
{{- end -}}

{{/*
Effective name of the metrics reader token Secret. A user-supplied
router.monitoring.prometheus.auth.secretName wins; otherwise the name is
scoped to llm-d-router.baseName so two releases, or two aliased instances in
one release, can share a namespace. Both the Secret and the
ServiceMonitor that reads it must use this helper.
*/}}
{{- define "llm-d-router.metricsReaderSecretName" -}}
{{- .Values.router.monitoring.prometheus.auth.secretName | default (printf "%s-metrics-reader-secret" (include "llm-d-router.baseName" .)) -}}
{{- end -}}

{{/*
Headless Service for Envoy endpoint discovery in the standalone chart: active-active EPP pods, or the EPP
of one coordinator role. Reads router.proxy directly, because llm-d-router.proxy merges the whole preset.
*/}}
{{- define "llm-d-router.proxy.discoveryServiceName" -}}
{{- if and (.Values.router.coordinator | default dict).eppRole (eq (include "llm-d-router.isStandaloneChart" .) "true") -}}
{{- printf "%s-discovery" (include "llm-d-router.name" .) -}}
{{- else if eq (include "llm-d-router.isStandaloneChart" .) "true" -}}
{{- $proxy := .Values.router.proxy | default dict -}}
{{- $gkePB := include "llm-d-router.gkePreferredBackends" . | fromYaml | default dict -}}
{{- if and $proxy.enabled (eq (include "llm-d-router.proxyType" .) "envoy") (eq (include "llm-d-router.proxyMode" .) "service") (ne (include "llm-d-router.priorityRouting.enabled" .) "true") (not $gkePB.enabled) -}}
  {{- if eq (include "llm-d-router.epp.allActive" .) "true" -}}
    {{- printf "%s-discovery" (include "llm-d-router.name" .) -}}
  {{- end -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{- define "llm-d-router.epp.extProcPort" -}}
{{- $flags := .Values.router.epp.flags | default dict -}}
{{- if hasKey $flags "grpc-port" -}}
{{- index $flags "grpc-port" -}}
{{- else -}}
{{- .Values.router.epp.extProcPort | default 9002 -}}
{{- end -}}
{{- end -}}

{{- define "llm-d-router.epp.metricsPort" -}}
{{- $flags := .Values.router.epp.flags | default dict -}}
{{- $portStr := "" -}}
{{- $source := "" -}}
{{- if hasKey $flags "metrics-port" -}}
  {{- $flagVal := index $flags "metrics-port" -}}
  {{- if not (kindIs "invalid" $flagVal) -}}
    {{- $trimmed := trim (toString $flagVal) -}}
    {{- if ne $trimmed "" -}}
      {{- $portStr = $trimmed -}}
      {{- $source = ".Values.router.epp.flags.metrics-port" -}}
    {{- end -}}
  {{- end -}}
{{- end -}}
{{- if and (eq $portStr "") (hasKey .Values.router "metricsPort") -}}
  {{- $val := index .Values.router "metricsPort" -}}
  {{- if not (kindIs "invalid" $val) -}}
    {{- $trimmed := trim (toString $val) -}}
    {{- if ne $trimmed "" -}}
      {{- $portStr = $trimmed -}}
      {{- $source = ".Values.router.metricsPort" -}}
    {{- end -}}
  {{- end -}}
{{- end -}}
{{- if eq $portStr "" -}}
9090
{{- else -}}
  {{- if not (regexMatch "^[0-9]+$" $portStr) -}}
    {{- fail (printf "%s must be numeric, got %q" $source $portStr) -}}
  {{- end -}}
  {{- $port := atoi $portStr -}}
  {{- if or (lt $port 1) (gt $port 65535) -}}
    {{- fail (printf "%s must be between 1 and 65535, got %d" $source $port) -}}
  {{- end -}}
  {{- $port -}}
{{- end -}}
{{- end -}}

{{/*
ext_proc upstream host the proxy uses to reach EPP. Loopback in sidecar mode;
the discovery or EPP Service FQDN in service mode.
*/}}
{{- define "llm-d-router.proxy.extProcHost" -}}
{{- if eq (include "llm-d-router.proxyMode" .) "service" -}}
{{- $domain := .Values.router.clusterDomain | default "cluster.local" -}}
{{- $serviceName := include "llm-d-router.proxy.discoveryServiceName" . | default (include "llm-d-router.name" .) -}}
{{- printf "%s.%s.svc.%s" $serviceName .Release.Namespace $domain -}}
{{- else -}}
127.0.0.1
{{- end -}}
{{- end -}}

{{/*
ext_proc cluster discovery type. STATIC for the loopback sidecar; STRICT_DNS so
the proxy resolves the EPP Service FQDN in service mode.
*/}}
{{- define "llm-d-router.proxy.extProcClusterType" -}}
{{- if eq (include "llm-d-router.proxyMode" .) "service" -}}
STRICT_DNS
{{- else -}}
STATIC
{{- end -}}
{{- end -}}

{{/*
Whether the proxy fails open (passes traffic through) when EPP is unreachable.
Defaults to true in service mode for active/passive resiliency, false in
sidecar mode; overridable via router.proxy.failOpen.
*/}}
{{- define "llm-d-router.proxy.failOpen" -}}
{{- $proxy := .Values.router.proxy | default dict -}}
{{- $failOpen := index $proxy "failOpen" -}}
{{- if kindIs "bool" $failOpen -}}
{{- $failOpen -}}
{{- else if eq (include "llm-d-router.proxyMode" .) "service" -}}
true
{{- else -}}
false
{{- end -}}
{{- end -}}

{{/*
Whether the standalone Envoy proxy renders a fallback route to the model
servers. With fail-open on, ext_proc is skipped when EPP is unreachable, so
nothing sets the destination header that original_destination_cluster routes
on; the fallback route sends those requests to the pool through a headless
Service instead.
*/}}
{{- define "llm-d-router.proxy.failOpenFallback.enabled" -}}
{{- $proxy := include "llm-d-router.proxy" . | fromYaml | default dict -}}
{{- if and (eq (include "llm-d-router.isStandaloneChart" .) "true") $proxy.enabled (eq (include "llm-d-router.proxyType" .) "envoy") (eq (include "llm-d-router.proxy.failOpen" .) "true") -}}
true
{{- else -}}
false
{{- end -}}
{{- end -}}

{{/*
Name of the headless Service that selects the model-server pods for the
fail-open fallback route.
*/}}
{{- define "llm-d-router.proxy.fallbackServiceName" -}}
{{- printf "%s-model-servers" (include "llm-d-router.name" .) -}}
{{- end -}}

{{/*
Model-server port the fail-open fallback route sends requests to: the first
entry of router.modelServers.targetPorts.
*/}}
{{- define "llm-d-router.proxy.fallbackPort" -}}
{{- $ports := .Values.router.modelServers.targetPorts | default (list (dict "number" 8000)) -}}
{{- (first $ports).number -}}
{{- end -}}

{{/*
Whether router.extraServicePorts select the EPP pod template. In the standalone
chart they reach the proxy, which uses its own Service in service mode and no
Service for a per-role EPP.
*/}}
{{- define "llm-d-router.epp.extraServicePortsOnEPP" -}}
{{- $eppRole := (.Values.router.coordinator | default dict).eppRole -}}
{{- if not (and (eq (include "llm-d-router.isStandaloneChart" .) "true") (or $eppRole (eq (include "llm-d-router.proxyMode" .) "service"))) -}}
true
{{- else -}}
false
{{- end -}}
{{- end -}}

{{/*
OTLP gRPC collector host and port for the Envoy tracer, from
router.proxy.tracing.collectorEndpoint or router.tracing.otelExporterEndpoint.
The port defaults to 4317.
*/}}
{{- define "llm-d-router.proxy.tracing.collector" -}}
{{- $tracing := .Values.router.proxy.tracing | default dict -}}
{{- $endpoint := $tracing.collectorEndpoint | default (dig "tracing" "otelExporterEndpoint" "" .Values.router) -}}
{{- $hostPort := regexReplaceAll "^[a-zA-Z][a-zA-Z0-9+.-]*://" $endpoint "" | trimSuffix "/" -}}
{{- $port := regexFind ":[0-9]+$" $hostPort -}}
{{- $host := trimSuffix $port $hostPort | trimPrefix "[" | trimSuffix "]" -}}
{{- if not $host -}}
{{- fail "router.proxy.tracing.enabled requires router.proxy.tracing.collectorEndpoint or router.tracing.otelExporterEndpoint" -}}
{{- end -}}
host: {{ $host | quote }}
port: {{ trimPrefix ":" $port | default "4317" }}
{{- end -}}

{{/*
Return "true" if EPP is configured with secure (TLS) serving, "false" if
router.epp.flags.secure-serving is explicitly set to false. Defaults to true
so that the Envoy ext_proc cluster uses TLS by default.
*/}}
{{- define "llm-d-router.proxy.eppSecureServing" -}}
{{- $flags := .Values.router.epp.flags | default dict -}}
{{- $secureServing := index $flags "secure-serving" -}}
{{- if and (not (kindIs "invalid" $secureServing)) (eq (toString $secureServing) "false") -}}
false
{{- else -}}
true
{{- end -}}
{{- end -}}

{{/*
Envoy health-check tls_options block for the ext_proc cluster.
Emitted only when EPP runs with TLS (secure-serving != false).
Callers must indent to match the surrounding YAML context.
*/}}
{{- define "llm-d-router.proxy.envoyExtProcTLSOptions" -}}
{{- if eq (include "llm-d-router.proxy.eppSecureServing" .) "true" -}}
tls_options:
  alpn_protocols: ["h2"]
{{- end -}}
{{- end -}}

{{/*
Envoy transport_socket block for the ext_proc cluster.
Emitted only when EPP runs with TLS (secure-serving != false).
Callers must indent to match the surrounding YAML context.
*/}}
{{- define "llm-d-router.proxy.envoyExtProcTransportSocket" -}}
{{- if eq (include "llm-d-router.proxy.eppSecureServing" .) "true" -}}
transport_socket:
  name: "envoy.transport_sockets.tls"
  typed_config:
    "@type": type.googleapis.com/envoy.extensions.transport_sockets.tls.v3.UpstreamTlsContext
    common_tls_context:
      validation_context:
{{- end -}}
{{- end -}}

{{/*
Normalize a scalar, comma-separated string, or list of ports into a
comma-separated numeric string.
*/}}
{{- define "llm-d-router.normalizedPortList" -}}
{{- $path := .path -}}
{{- $value := .value -}}
{{- if empty $value -}}
  {{- fail (printf "%s is required" $path) -}}
{{- end -}}
{{- $rawPorts := list -}}
{{- if kindIs "slice" $value -}}
  {{- $rawPorts = $value -}}
{{- else -}}
  {{- $rawPorts = splitList "," (toString $value) -}}
{{- end -}}
{{- $ports := list -}}
{{- range $raw := $rawPorts -}}
  {{- $rawString := trim (toString $raw) -}}
  {{- if not (regexMatch "^[0-9]+$" $rawString) -}}
    {{- fail (printf "%s must contain only numeric ports, got %q" $path $rawString) -}}
  {{- end -}}
  {{- $port := int $rawString -}}
  {{- if or (lt $port 1) (gt $port 65535) -}}
    {{- fail (printf "%s must contain ports between 1 and 65535, got %d" $path $port) -}}
  {{- end -}}
  {{- $ports = append $ports (toString $port) -}}
{{- end -}}
{{- if eq (len $ports) 0 -}}
  {{- fail (printf "%s must contain at least one port" $path) -}}
{{- end -}}
{{- join "," $ports -}}
{{- end -}}

{{/*
Return the standalone proxy listener port exposed by the EPP Service.
The port is selected by the Service port named "http" so selection is
deterministic even when additional Service ports are configured.
*/}}
{{- define "llm-d-router.standaloneProxyListenerPort" -}}
{{- $servicePorts := .Values.router.extraServicePorts | default list -}}
{{- $found := false -}}
{{- $listenerPort := "" -}}
{{- $targetPort := "" -}}
{{- $hasTargetPort := false -}}
{{- range $index, $servicePort := $servicePorts -}}
  {{- if eq (toString (index $servicePort "name")) "http" -}}
    {{- if $found -}}
      {{- fail ".Values.router.extraServicePorts must contain exactly one port named \"http\" when proxyType=agentgateway" -}}
    {{- end -}}
    {{- $found = true -}}
    {{- if not (hasKey $servicePort "port") -}}
      {{- fail (printf ".Values.router.extraServicePorts[%d].port is required for the port named \"http\"" $index) -}}
    {{- end -}}
    {{- $listenerPort = index $servicePort "port" -}}
    {{- if hasKey $servicePort "targetPort" -}}
      {{- $hasTargetPort = true -}}
      {{- $targetPort = index $servicePort "targetPort" -}}
    {{- end -}}
  {{- end -}}
{{- end -}}
{{- if not $found -}}
  {{- fail ".Values.router.extraServicePorts must contain exactly one port named \"http\" when proxyType=agentgateway" -}}
{{- end -}}
{{- if kindIs "slice" $listenerPort -}}
  {{- fail ".Values.router.extraServicePorts[name=http].port must be a single numeric port" -}}
{{- end -}}
{{- $listenerPortString := trim (toString $listenerPort) -}}
{{- if not (regexMatch "^[0-9]+$" $listenerPortString) -}}
  {{- fail (printf ".Values.router.extraServicePorts[name=http].port must be numeric, got %q" $listenerPortString) -}}
{{- end -}}
{{- $listenerPortNumber := int $listenerPortString -}}
{{- if or (lt $listenerPortNumber 1) (gt $listenerPortNumber 65535) -}}
  {{- fail (printf ".Values.router.extraServicePorts[name=http].port must be between 1 and 65535, got %d" $listenerPortNumber) -}}
{{- end -}}
{{- if $hasTargetPort -}}
  {{- $targetPortString := trim (toString $targetPort) -}}
  {{- if and (ne $targetPortString $listenerPortString) (ne $targetPortString "http") -}}
    {{- fail (printf ".Values.router.extraServicePorts[name=http].targetPort must be omitted, %q, or \"http\" when proxyType=agentgateway, got %q" $listenerPortString $targetPortString) -}}
  {{- end -}}
{{- end -}}
{{- $listenerPortString -}}
{{- end -}}

{{/*
The lifecycle of a container that takes requests: a map renders verbatim and an empty map renders
none. Without a map, the container gets a preStop sleep of 15 seconds on Kubernetes >= 1.30.
Parameters: root, lifecycle (the value) and reason (the comment on the default).
*/}}
{{- define "llm-d-router.containerLifecycle" -}}
{{- if kindIs "map" .lifecycle -}}
{{- if .lifecycle -}}
lifecycle:
  {{- toYaml .lifecycle | nindent 2 }}
{{- end -}}
{{- else if semverCompare ">=1.30-0" .root.Capabilities.KubeVersion.Version -}}
# {{ .reason }}
lifecycle:
  preStop:
    sleep:
      seconds: 15
{{- end -}}
{{- end -}}

{{/*
A map of labels as a label selector string, k1=v1,k2=v2, sorted by key.
*/}}
{{- define "llm-d-router.labelSelector" -}}
{{- $parts := list -}}
{{- range $key, $value := . -}}
  {{- /* A number of a values file is a float64, and %v prints a large one with an exponent. */ -}}
  {{- if kindIs "float64" $value -}}
    {{- $value = toJson $value -}}
  {{- end -}}
  {{- $parts = append $parts (printf "%s=%v" $key $value) -}}
{{- end -}}
{{- join "," $parts -}}
{{- end -}}

{{/*
Return the standalone EPP model-server target ports.
*/}}
{{- define "llm-d-router.standaloneEndpointTargetPorts" -}}
{{- $ports := list -}}
{{- range .Values.router.modelServers.targetPorts -}}
{{- $ports = append $ports (toString .number) -}}
{{- end -}}
{{- join "," $ports -}}
{{- end -}}

{{/*
Return the agentgateway standalone logical backend service name.
Derives the name from .Values.router.modelServers.matchLabels.app,
falling back to llm-d-router.baseName if not set.
*/}}
{{- define "llm-d-router.agentgateway.logicalBackendName" -}}
{{- $appLabel := "" -}}
{{- if and .Values.router.modelServers .Values.router.modelServers.matchLabels -}}
  {{- $appLabel = index .Values.router.modelServers.matchLabels "app" | default "" -}}
{{- end -}}
{{- if not (empty $appLabel) -}}
  {{- $appLabel -}}
{{- else -}}
  {{- include "llm-d-router.baseName" . -}}
{{- end -}}
{{- end -}}

{{/*
Return the resolved proxy configuration for the current chart: the proxy presets merged
with the explicit overrides in the standalone chart, and a disabled proxy elsewhere.
Only the standalone chart renders a proxy, so resolving it as disabled keeps every
reader from acting on settings its chart ignores.
*/}}
{{- define "llm-d-router.proxy" -}}
{{- if ne (include "llm-d-router.isStandaloneChart" .) "true" -}}
{{- toYaml (dict "enabled" false) -}}
{{- else -}}
{{- $proxy := deepCopy (.Values.router.proxy | default dict) -}}
{{- $proxyType := include "llm-d-router.proxyType" . -}}
{{- $presets := index $proxy "presets" | default dict -}}
{{- $preset := deepCopy ((index $presets $proxyType) | default dict) -}}
{{- $userArgs := index $proxy "args" | default list -}}
{{- $presetArgs := index $preset "args" | default list -}}
{{- if and (eq $proxyType "envoy") (hasKey $proxy "livenessProbe") -}}
  {{- if kindIs "invalid" $proxy.livenessProbe -}}
    {{- $_ := unset $proxy "livenessProbe" -}}
  {{- else -}}
    {{- /* Merging probe handlers can leave both httpGet and a user-supplied handler. */ -}}
    {{- $_ := unset $preset "livenessProbe" -}}
  {{- end -}}
{{- end -}}
{{- $resolved := mergeOverwrite $preset $proxy -}}
{{- if empty $userArgs -}}
  {{- $_ := set $resolved "args" $presetArgs -}}
{{- end -}}
{{- if eq $proxyType "agentgateway" -}}
  {{- $listenerPort := include "llm-d-router.standaloneProxyListenerPort" . | int -}}
  {{- $ports := index $resolved "ports" | default list -}}
  {{- $resolvedPorts := list (dict "containerPort" $listenerPort "name" "http") -}}
  {{- range $index, $port := $ports -}}
    {{- if gt $index 0 -}}
      {{- $resolvedPorts = append $resolvedPorts $port -}}
    {{- end -}}
  {{- end -}}
  {{- $_ := set $resolved "ports" $resolvedPorts -}}
{{- end -}}
{{- if eq (include "llm-d-router.coordinator.enabled" .) "true" -}}
  {{- $gatewayPort := include "llm-d-router.coordinator.gatewayPort" . | int -}}
  {{- $ports := index $resolved "ports" | default list -}}
  {{- $present := false -}}
  {{- range $ports -}}
    {{- if eq (int .containerPort) $gatewayPort -}}
      {{- $present = true -}}
    {{- end -}}
  {{- end -}}
  {{- if not $present -}}
    {{- $_ := set $resolved "ports" (append $ports (dict "containerPort" $gatewayPort "name" (printf "http-%d" $gatewayPort))) -}}
  {{- end -}}
{{- end -}}
{{- $resolved = omit $resolved "agentgateway" "metricsPort" "presets" "proxyType" -}}
{{- toYaml $resolved -}}
{{- end -}}
{{- end -}}

{{/*
Return the sidecar proxy metrics port override or the selected preset default.
*/}}
{{- define "llm-d-router.proxy.metricsPort" -}}
{{- $proxy := .Values.router.proxy | default dict -}}
{{- $proxyType := include "llm-d-router.proxyType" . -}}
{{- $presets := index $proxy "presets" | default dict -}}
{{- $preset := index $presets $proxyType | default dict -}}
{{- $port := index $proxy "metricsPort" -}}
{{- if or (not (hasKey $proxy "metricsPort")) (kindIs "invalid" $port) -}}
  {{- $port = index $preset "metricsPort" -}}
{{- end -}}
{{- $portString := trim (toString $port) -}}
{{- if not (regexMatch "^[0-9]+$" $portString) -}}
  {{- fail (printf "router.proxy.metricsPort must be an integer between 1 and 65535, got %q" $portString) -}}
{{- end -}}
{{- $portNumber := atoi $portString -}}
{{- if or (lt $portNumber 1) (gt $portNumber 65535) -}}
  {{- fail (printf "router.proxy.metricsPort must be between 1 and 65535, got %d" $portNumber) -}}
{{- end -}}
{{- $portNumber -}}
{{- end -}}

{{/*
Return the rendered proxy ConfigMap data.
*/}}
{{- define "llm-d-router.proxyConfigMapData" -}}
{{- $proxy := include "llm-d-router.proxy" . | fromYaml | default dict -}}
{{- $configMap := index $proxy "configMap" | default dict -}}
{{- $data := deepCopy ((index $configMap "data") | default dict) -}}
{{- if eq (include "llm-d-router.isStandaloneChart" .) "true" -}}
  {{- $proxyType := include "llm-d-router.proxyType" . -}}
  {{- if eq $proxyType "agentgateway" -}}
    {{- $generated := dict "config.yaml" (include "llm-d-router.proxy.agentgatewayConfig" .) -}}
    {{- $data = mergeOverwrite $data $generated -}}
  {{- else if eq $proxyType "envoy" -}}
    {{- /* Render only the chart-owned envoy.yaml so the ext_proc target and
           fail-open directives resolve; user-supplied keys stay literal. */ -}}
    {{- if hasKey $data "envoy.yaml" -}}
      {{- $_ := set $data "envoy.yaml" (tpl (toString (index $data "envoy.yaml")) $) -}}
    {{- end -}}
  {{- end -}}
{{- end -}}
{{- toYaml $data -}}
{{- end -}}



{{/*
Render the default standalone agentgateway proxy config template.
*/}}
{{- define "llm-d-router.proxy.agentgatewayConfig" -}}
{{- $serviceName := include "llm-d-router.agentgateway.logicalBackendName" . -}}
{{- $serviceNamespace := .Release.Namespace -}}
{{- $servicePorts := splitList "," (include "llm-d-router.standaloneEndpointTargetPorts" .) -}}
{{- $backendPort := index $servicePorts 0 -}}
{{- $listenerPort := include "llm-d-router.standaloneProxyListenerPort" . | int -}}
{{- $clientHTTPPaths := include "llm-d-router.clientHTTPMatches" . | fromYamlArray -}}
config:
  statsAddr: "0.0.0.0:15020"
  readinessAddr: "0.0.0.0:15021"
binds:
- port: {{ $listenerPort }}
  listeners:
  - name: default
    protocol: HTTP
    {{- if $clientHTTPPaths }}
    routes:
    - name: standalone-epp
      matches:
      {{- range $clientHTTPPaths }}
      - path:
          {{ ternary "exact" "pathPrefix" (eq .type "Exact") }}: {{ .value | quote }}
      {{- end }}
      backends:
      - service:
          name: {{ printf "%s/%s" $serviceNamespace $serviceName | quote }}
          port: {{ $backendPort }}
        policies:
          inferenceRouting:
            endpointPicker:
              host: {{ printf "%s:%v" (include "llm-d-router.proxy.extProcHost" .) (include "llm-d-router.epp.extProcPort" .) | quote }}
            destinationMode: passthrough
    {{- else }}
    routes: []
    {{- end }}
services:
- name: {{ $serviceName | quote }}
  namespace: {{ $serviceNamespace | quote }}
  hostname: {{ $serviceName | quote }}
  vips: []
  ports:
    {{- range $servicePort := $servicePorts }}
    {{ $servicePort }}: {{ $servicePort }}
    {{- end }}
{{- end -}}

{{/*
Container image reference for an image values block with registry, repository, tag and an
optional digest. Called with (dict "image" <block> "path" "<values path>"); the path names the
block in render errors.

A non-empty digest pins the image and replaces the tag: registry/repository@digest. The tag is
dropped rather than kept as registry/repository:tag@digest because CRI-O (containers/image)
rejects references that carry both. The digest must follow the OCI grammar
(algorithm:encoded), and a sha256 digest must be 64 lowercase hex characters, so a typo fails the
render instead of the image pull.
*/}}
{{- define "llm-d-router.image" -}}
{{- $image := .image -}}
{{- $digest := toString ($image.digest | default "") -}}
{{- if $digest -}}
{{- if not (regexMatch "^[a-z0-9]+([+._-][a-z0-9]+)*:[a-zA-Z0-9=_-]+$" $digest) -}}
{{- fail (printf ".Values.%s.digest must be an OCI digest such as sha256:<64 hex characters>, got %q" .path $digest) -}}
{{- end -}}
{{- if and (hasPrefix "sha256:" $digest) (not (regexMatch "^sha256:[a-f0-9]{64}$" $digest)) -}}
{{- fail (printf ".Values.%s.digest must be sha256: followed by 64 lowercase hex characters, got %q" .path $digest) -}}
{{- end -}}
{{- printf "%s/%s@%s" $image.registry $image.repository $digest -}}
{{- else -}}
{{- printf "%s/%s:%s" $image.registry $image.repository (toString $image.tag) -}}
{{- end -}}
{{- end -}}

{{/*
EPP resource validations
*/}}
{{- define "llm-d-router.validations.epp.resources" -}}
{{- if not .Values.router.epp.resources }}
{{- fail ".Values.router.epp.resources is required. EPP is a critical component that must have resource requests set." }}
{{- end }}
{{- if not .Values.router.epp.resources.requests }}
{{- fail ".Values.router.epp.resources.requests is required. EPP is a critical component that must have resource requests set." }}
{{- end }}
{{- $_ := required ".Values.router.epp.resources.requests.cpu is required. EPP is a critical component that must have CPU requests set." .Values.router.epp.resources.requests.cpu }}
{{- $_ := required ".Values.router.epp.resources.requests.memory is required. EPP is a critical component that must have memory requests set." .Values.router.epp.resources.requests.memory }}
{{- end -}}

{{/* The preferredBackends block of the values, before router.epp.haMode decides the mode. */}}
{{- define "llm-d-router.gkePreferredBackends.values" -}}
{{- $gke := index (.Values.provider | default dict) "gke" | default dict -}}
{{- index $gke "preferredBackends" | default dict | toYaml -}}
{{- end -}}

{{/*
Helper to retrieve GKE preferredBackends configuration safely across chart contexts.
*/}}
{{- define "llm-d-router.gkePreferredBackends" -}}
{{- $_ := include "llm-d-router.gkePreferredBackends.legacyEnabled" . -}}
{{- $pb := deepCopy (include "llm-d-router.gkePreferredBackends.values" . | fromYaml) -}}
{{- $_ := set $pb "enabled" (eq (include "llm-d-router.epp.haMode" .) "gke-preferred-backends") -}}
{{- $pb | toYaml -}}
{{- end -}}

{{/* The preferredBackends.enabled of the values, before router.epp.haMode decides the mode. */}}
{{- define "llm-d-router.gkePreferredBackends.legacyEnabled" -}}
{{- $enabled := index (include "llm-d-router.gkePreferredBackends.values" . | fromYaml) "enabled" -}}
{{- if and (not (kindIs "invalid" $enabled)) (not (kindIs "bool" $enabled)) -}}
{{- fail (printf "provider.gke.preferredBackends.enabled must be a boolean, got %q" (toString $enabled)) -}}
{{- end -}}
{{- if and (kindIs "bool" $enabled) $enabled }}true{{ end -}}
{{- end -}}

{{- define "llm-d-router.gkePreferredBackends.preferredReplicas" -}}
{{- include "llm-d-router.epp.replicaCount" (dict
  "values" (include "llm-d-router.gkePreferredBackends.values" . | fromYaml)
  "key" "preferredReplicas"
  "name" "provider.gke.preferredBackends.preferredReplicas"
  "fallback" 1) -}}
{{- end -}}

{{- define "llm-d-router.gkePreferredBackends.defaultReplicas" -}}
{{- include "llm-d-router.epp.replicaCount" (dict
  "values" (include "llm-d-router.gkePreferredBackends.values" . | fromYaml)
  "key" "defaultReplicas"
  "name" "provider.gke.preferredBackends.defaultReplicas"
  "fallback" 1) -}}
{{- end -}}

{{- define "llm-d-router.gkePreferredBackends.totalReplicas" -}}
{{- add (include "llm-d-router.gkePreferredBackends.preferredReplicas" . | int) (include "llm-d-router.gkePreferredBackends.defaultReplicas" . | int) -}}
{{- end -}}

{{/* The priorityRouting block of the values, wherever the chart context puts the proxy block. */}}
{{- define "llm-d-router.priorityRouting.values" -}}
{{- $proxy := index (.Values.router | default dict) "proxy" | default dict -}}
{{- if empty $proxy }}{{ $proxy = .Values.proxy | default dict }}{{ end -}}
{{- index $proxy "priorityRouting" | default dict | toYaml -}}
{{- end -}}

{{/*
Helper to check if priorityRouting is enabled across chart contexts.
*/}}
{{- define "llm-d-router.priorityRouting.enabled" -}}
{{- $_ := include "llm-d-router.priorityRouting.legacyEnabled" . -}}
{{- if eq (include "llm-d-router.epp.haMode" .) "priority-routing" }}true{{ end -}}
{{- end -}}

{{/* The priorityRouting.enabled of the values, before router.epp.haMode decides the mode. */}}
{{- define "llm-d-router.priorityRouting.legacyEnabled" -}}
{{- $enabled := index (include "llm-d-router.priorityRouting.values" . | fromYaml) "enabled" -}}
{{- if and (not (kindIs "invalid" $enabled)) (not (kindIs "bool" $enabled)) -}}
{{- fail (printf "router.proxy.priorityRouting.enabled must be a boolean, got %q" (toString $enabled)) -}}
{{- end -}}
{{- if and (kindIs "bool" $enabled) $enabled }}true{{ end -}}
{{- end -}}

{{- define "llm-d-router.priorityRouting.primaryReplicas" -}}
{{- include "llm-d-router.epp.replicaCount" (dict
  "values" (include "llm-d-router.priorityRouting.values" . | fromYaml)
  "key" "primaryReplicas"
  "name" "router.proxy.priorityRouting.primaryReplicas"
  "fallback" 1) -}}
{{- end -}}

{{- define "llm-d-router.priorityRouting.standbyReplicas" -}}
{{- include "llm-d-router.epp.replicaCount" (dict
  "values" (include "llm-d-router.priorityRouting.values" . | fromYaml)
  "key" "standbyReplicas"
  "name" "router.proxy.priorityRouting.standbyReplicas"
  "fallback" 1) -}}
{{- end -}}

{{- define "llm-d-router.priorityRouting.totalReplicas" -}}
{{- add (include "llm-d-router.priorityRouting.primaryReplicas" . | int) (include "llm-d-router.priorityRouting.standbyReplicas" . | int) -}}
{{- end -}}

{{- define "llm-d-router.epp.statefulSetReplicas" -}}
{{- $gkePB := include "llm-d-router.gkePreferredBackends" . | fromYaml | default dict -}}
{{- if $gkePB.enabled -}}
{{- include "llm-d-router.gkePreferredBackends.totalReplicas" . -}}
{{- else if eq (include "llm-d-router.priorityRouting.enabled" .) "true" -}}
{{- include "llm-d-router.priorityRouting.totalReplicas" . -}}
{{- end -}}
{{- end -}}

{{- define "llm-d-router.epp.healthCheckingRequired" -}}
{{- $proxy := include "llm-d-router.proxy" . | fromYaml | default dict -}}
{{- if or (eq (include "llm-d-router.priorityRouting.enabled" .) "true") (include "llm-d-router.proxy.discoveryServiceName" .) (and (eq (include "llm-d-router.isStandaloneChart" .) "true") $proxy.enabled (eq (include "llm-d-router.proxyType" .) "envoy")) -}}
true
{{- end -}}
{{- end -}}

{{/*
Whether Envoy health-checks EPP's gRPC health port, which reports NOT_SERVING while EPP drains, instead
of the ext_proc port. Each standby Service selects one pod and exposes both ports. The shared Service
for single-EPP or leader-elected deployments only exposes the ext_proc port for health checks.
*/}}
{{- define "llm-d-router.proxy.eppHealthPortCheck" -}}
{{- if and (include "llm-d-router.epp.healthCheckingRequired" .) (or (eq (include "llm-d-router.priorityRouting.enabled" .) "true") (ne (include "llm-d-router.proxyMode" .) "service") (include "llm-d-router.proxy.discoveryServiceName" .) (eq (include "llm-d-router.coordinator.eppTopology" .) "perRole")) -}}
true
{{- end -}}
{{- end -}}

{{- define "llm-d-router.validations.epp.autoscaling" -}}
{{- $autoscaling := .Values.router.epp.autoscaling | default dict -}}
{{- if $autoscaling.enabled }}
  {{- $minReplicas := 1 }}
  {{- if hasKey $autoscaling "minReplicas" }}
    {{- $minReplicas = int $autoscaling.minReplicas }}
    {{- if lt $minReplicas 1 }}
      {{- fail ".Values.router.epp.autoscaling.minReplicas must be at least 1" }}
    {{- end }}
  {{- end }}
  {{- $maxReplicas := 5 }}
  {{- if hasKey $autoscaling "maxReplicas" }}
    {{- $maxReplicas = int $autoscaling.maxReplicas }}
    {{- if lt $maxReplicas 1 }}
      {{- fail ".Values.router.epp.autoscaling.maxReplicas must be at least 1" }}
    {{- end }}
  {{- end }}
  {{- if lt $maxReplicas $minReplicas }}
    {{- fail ".Values.router.epp.autoscaling.maxReplicas must be greater than or equal to minReplicas" }}
  {{- end }}
  {{- if hasKey $autoscaling "targetCPUUtilizationPercentage" }}
    {{- $cpu := int $autoscaling.targetCPUUtilizationPercentage }}
    {{- if or (lt $cpu 1) (gt $cpu 100) }}
      {{- fail ".Values.router.epp.autoscaling.targetCPUUtilizationPercentage must be between 1 and 100" }}
    {{- end }}
  {{- end }}
  {{- if hasKey $autoscaling "targetMemoryUtilizationPercentage" }}
    {{- $mem := int $autoscaling.targetMemoryUtilizationPercentage }}
    {{- if or (lt $mem 1) (gt $mem 100) }}
      {{- fail ".Values.router.epp.autoscaling.targetMemoryUtilizationPercentage must be between 1 and 100" }}
    {{- end }}
  {{- end }}
{{- end }}
{{- end -}}

{{- define "llm-d-router.validations.epp" -}}
{{- include "llm-d-router.validations.deprecations" . }}
{{- include "llm-d-router.validations.epp.haMode" . }}
{{- include "llm-d-router.validations.epp.resources" . }}
{{- include "llm-d-router.validations.epp.inferenceObjectives" . }}
{{- include "llm-d-router.validations.epp.tokenizer" . }}
{{- include "llm-d-router.validations.epp.latencyPredictor" . }}
{{- include "llm-d-router.validations.epp.autoscaling" . }}
{{- include "llm-d-router.validations.epp.podLabels" . }}
{{- include "llm-d-router.validations.epp.requestHandler" . }}
{{- include "llm-d-router.validations.coordinator" . }}
{{- $isPriorityRouting := eq (include "llm-d-router.priorityRouting.enabled" .) "true" -}}
{{- $eppFlags := .Values.router.epp.flags | default dict -}}
{{- if and (include "llm-d-router.epp.healthCheckingRequired" .) (hasKey $eppFlags "health-checking") -}}
{{- $healthChecking := index $eppFlags "health-checking" -}}
{{- $setBy := "" -}}
{{- with (.Values.router.coordinator | default dict).eppRole -}}
{{- $setBy = printf " for the %s EPP (router.epp with router.coordinator.roles.%s.epp merged over it)" . . -}}
{{- end -}}
{{- if not (kindIs "bool" $healthChecking) -}}
{{- fail (printf ".Values.router.epp.flags.health-checking must be a boolean, got %q%s" (toString $healthChecking) $setBy) -}}
{{- end -}}
{{- if not $healthChecking -}}
{{- if $isPriorityRouting -}}
{{- fail "router.epp.haMode=priority-routing requires EPP's gRPC health service: router.epp.flags.health-checking cannot be false" -}}
{{- else if include "llm-d-router.proxy.discoveryServiceName" . -}}
{{- fail (printf "active-active Envoy discovery requires EPP's gRPC health service (router.epp.flags.health-checking cannot be false)%s" $setBy) -}}
{{- else -}}
{{- fail (printf "Envoy active health checks require EPP's gRPC health service (router.epp.flags.health-checking cannot be false)%s" $setBy) -}}
{{- end -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{/*
requestHandler validations: reject a policy, a gRPC method name or a caller-auth
Secret that the EPP rejects at startup. The values edit the built-in configs, so a selected config
that the chart does not write would ignore them.
*/}}
{{- define "llm-d-router.validations.epp.requestHandler" -}}
{{- $policy := .Values.router.epp.bodyFieldsSanitizationPolicy -}}
{{- $paths := .Values.router.clientHTTPAdditionalPaths -}}
{{- if not (or (kindIs "invalid" $paths) (kindIs "slice" $paths)) -}}
  {{- fail "router.clientHTTPAdditionalPaths must be a list of exact URL paths" -}}
{{- end -}}
{{- range $index, $path := $paths -}}
  {{- if not (kindIs "string" $path) -}}
    {{- fail (printf "router.clientHTTPAdditionalPaths[%d] must be a string" $index) -}}
  {{- end -}}
  {{- if or (gt (len $path) 1024) (not (regexMatch `^(/|(/[A-Za-z0-9._~!$&'()+,;=:@-]+)+/?)$` $path)) (regexMatch `/\.{1,2}(/|$)` $path) -}}
    {{- fail (printf "router.clientHTTPAdditionalPaths[%d] must be a literal URL path without encoding or dot segments" $index) -}}
  {{- end -}}
{{- end -}}
{{- $methods := .Values.router.epp.grpcAllowedMethods -}}
{{- $policySet := and (not (kindIs "invalid" $policy)) (or (not (kindIs "string" $policy)) (ne $policy "")) -}}
{{- if and $policySet (not (and (kindIs "string" $policy) (has $policy (list "strip" "reject" "trustCaller")))) -}}
{{- fail (printf ".Values.router.epp.bodyFieldsSanitizationPolicy must be one of [strip, reject, trustCaller], got %q" (toString $policy)) -}}
{{- end -}}
{{- if and (not (kindIs "invalid" $methods)) (not (kindIs "slice" $methods)) -}}
{{- fail (printf ".Values.router.epp.grpcAllowedMethods must be a list, got %s" (kindOf $methods)) -}}
{{- end -}}
{{- range $methods -}}
{{- if not (regexMatch "^/[^/?[:space:]]+/[^/?[:space:]]+$" (toString .)) -}}
{{- fail (printf ".Values.router.epp.grpcAllowedMethods entries must have the form /package.Service/Method, got %q" (toString .)) -}}
{{- end -}}
{{- end -}}
{{- $callerAuth := .Values.router.callerAuth -}}
{{- if and (not (kindIs "invalid" $callerAuth)) (not (kindIs "map" $callerAuth)) -}}
{{- fail (printf "router.callerAuth must be a map, got %s" (kindOf $callerAuth)) -}}
{{- end -}}
{{- $secretName := dig "secretName" "" ($callerAuth | default dict) -}}
{{- if and (not (kindIs "invalid" $secretName)) (not (kindIs "string" $secretName)) -}}
{{- fail (printf "router.callerAuth.secretName must be a string, got %s" (kindOf $secretName)) -}}
{{- end -}}
{{- if and (ne (toString $secretName) "") (eq (trim (toString $secretName)) "") -}}
{{- fail "router.callerAuth.secretName must not be blank" -}}
{{- end -}}
{{- if and (include "llm-d-router.callerAuth.secretName" .) (eq (toString $policy) "trustCaller") -}}
{{- fail "router.callerAuth.secretName cannot be combined with router.epp.bodyFieldsSanitizationPolicy=trustCaller: the EPP rejects a config that verifies a caller signature and also trusts each caller" -}}
{{- end -}}
{{- if or $policySet $methods $paths -}}
{{- $file := .Values.router.epp.pluginsConfigFile | default "default-plugins.yaml" -}}
{{- $custom := .Values.router.epp.pluginsCustomConfig | default dict -}}
{{- if or (not (has $file (list "default-plugins.yaml" "payload-agnostic.yaml"))) .Values.router.epp.pluginsConfig (hasKey $custom $file) -}}
{{- fail (printf "router.clientHTTPAdditionalPaths, router.epp.grpcAllowedMethods and router.epp.bodyFieldsSanitizationPolicy apply to the built-in EPP configs only; set requestHandler.httpAllowedPaths, requestHandler.grpcAllowedMethods and requestHandler.bodyFieldsSanitizationPolicy in %q" $file) -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{/*
Tokenizer validations: require modelName and valid flavor for the render sidecar.
*/}}
{{- define "llm-d-router.validations.epp.tokenizer" -}}
{{- $tokenizer := .Values.router.tokenizer | default dict }}
{{- if (dig "enabled" false $tokenizer) }}
{{- if not (dig "modelName" "" $tokenizer) }}
{{- fail ".Values.router.tokenizer.modelName is required when the tokenizer is enabled." }}
{{- end }}
{{- $flavor := dig "flavor" "python" $tokenizer | lower }}
{{- if not (or (eq $flavor "python") (eq $flavor "rust")) }}
{{- fail (printf ".Values.router.tokenizer.flavor must be one of [python, rust], got %q" (dig "flavor" "" $tokenizer)) }}
{{- end }}
{{- end }}
{{- end -}}

{{/*
podLabels validations: a key that duplicates a chart-owned pod label breaks the selector match or the mode label.
*/}}
{{- define "llm-d-router.validations.epp.podLabels" -}}
{{- $eppLabels := merge (include "llm-d-router.selectorLabels" . | fromYaml) (include "llm-d-router.modeLabels" . | fromYaml) -}}
{{- range $k, $_ := .Values.router.epp.podLabels -}}
{{- if hasKey $eppLabels $k -}}
{{- fail (printf ".Values.router.epp.podLabels must not set chart-owned label %q" $k) -}}
{{- end -}}
{{- end -}}
{{- if eq (include "llm-d-router.isStandaloneChart" .) "true" -}}
{{- $proxyLabels := merge (include "llm-d-router.labels" . | fromYaml) (include "llm-d-router.proxySelectorLabels" . | fromYaml) -}}
{{- range $k, $_ := dig "podLabels" dict (.Values.router.proxy | default dict) -}}
{{- if hasKey $proxyLabels $k -}}
{{- fail (printf ".Values.router.proxy.podLabels must not set chart-owned label %q" $k) -}}
{{- end -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{/*
Latency predictor validations
*/}}
{{- define "llm-d-router.validations.epp.latencyPredictor" -}}
{{- $mode := include "llm-d-router.latencyPredictor.mode" . -}}
{{- if not (or (eq $mode "sidecar") (eq $mode "service")) -}}
{{- fail (printf ".Values.router.latencyPredictor.mode must be one of [sidecar, service], got %q" $mode) -}}
{{- end -}}
{{- end -}}

{{/*
EPP inferenceObjectives validations
*/}}
{{- define "llm-d-router.validations.epp.inferenceObjectives" -}}
{{- if and (eq .Values.router.inferencePool.create false) .Values.router.inferenceObjectives }}
{{- fail ".Values.router.inferenceObjectives can only be configured when .Values.router.inferencePool.create is true." }}
{{- end }}
{{- end -}}

{{/*
Deprecation validations
*/}}
{{- define "llm-d-router.validations.deprecations" -}}
{{- if .Values.inferenceExtension }}
{{- fail "Top-level 'inferenceExtension' is deprecated. Please migrate your values to 'router.epp' and other 'router.*' fields." }}
{{- end }}
{{- if .Values.inferencePool }}
{{- fail "Top-level 'inferencePool' is deprecated. Please migrate your values to 'router.modelServers' and 'router.inferencePool'." }}
{{- end }}
{{- if .Values.experimentalHttpRoute }}
  {{- if hasPrefix "llm-d-router-gateway" .Chart.Name }}
    {{- fail "Top-level 'experimentalHttpRoute' is deprecated. Please migrate your values to 'httpRoute'." }}
  {{- else }}
    {{- fail "Top-level 'experimentalHttpRoute' is deprecated and not supported in this chart." }}
  {{- end }}
{{- end }}
{{- if .Values.inferenceObjectives }}
{{- fail "Top-level 'inferenceObjectives' is deprecated. Please migrate your values to 'router.inferenceObjectives'." }}
{{- end }}
{{- end -}}

{{/*
Annotations for the EPP pod template.

The checksum rolls EPP for startup config changes. With file watching enabled,
the structured config's existing profiles can reload their plugin lists.
In service mode, separate Deployments own the latency predictor ConfigMaps.
*/}}
{{- define "llm-d-epp.podAnnotations" -}}
{{- $config := include "llm-d-epp.router-config" (dict "root" . "checksum" .Values.router.epp.watchConfigFile) -}}
{{- if ne (include "llm-d-router.latencyPredictor.mode" .) "service" -}}
  {{- $config = print $config (include "llm-d-epp.latency-predictor-config" .) -}}
{{- end -}}
checksum/config: {{ $config | sha256sum }}
{{- with .Values.router.epp.podAnnotations }}
{{- toYaml . | nindent 0 }}
{{- end }}
{{- end -}}

{{/*
Caller auth (router.callerAuth): the Secret that the Coordinator signs with and the EPP verifies
with, mounted at the same path in both.
*/}}
{{- define "llm-d-router.callerAuth.secretName" -}}
{{- dig "secretName" "" (.Values.router.callerAuth | default dict) | default "" | toString | trim -}}
{{- end -}}

{{- define "llm-d-router.callerAuth.secretFile" -}}
/etc/llm-d/caller-auth/secret
{{- end -}}

{{- define "llm-d-router.callerAuth.volumeMount" -}}
{{- if include "llm-d-router.callerAuth.secretName" . -}}
- name: caller-auth
  mountPath: {{ include "llm-d-router.callerAuth.secretFile" . | dir }}
  readOnly: true
{{- end -}}
{{- end -}}

{{- define "llm-d-router.callerAuth.volume" -}}
{{- with include "llm-d-router.callerAuth.secretName" . -}}
- name: caller-auth
  secret:
    secretName: {{ . | quote }}
    items:
      - key: {{ include "llm-d-router.callerAuth.secretFile" $ | base }}
        path: {{ include "llm-d-router.callerAuth.secretFile" $ | base }}
{{- end -}}
{{- end -}}

{{/*
How the EPP of this context treats the body fields that a Coordinator writes: "auth" when its
selected config verifies a caller signature, "trust" when the config sets trustCaller, empty when
the EPP drops the fields.
*/}}
{{- define "llm-d-router.epp.callerFieldsMode" -}}
{{- $epp := .Values.router.epp | default dict -}}
{{- $file := $epp.pluginsConfigFile | default "default-plugins.yaml" -}}
{{- $custom := $epp.pluginsCustomConfig | default dict -}}
{{- $handler := dict -}}
{{- if $epp.pluginsConfig -}}
  {{- $handler = index $epp.pluginsConfig "requestHandler" | default dict -}}
{{- else if hasKey $custom $file -}}
  {{- $handler = index (index $custom $file | toString | fromYaml) "requestHandler" | default dict -}}
{{- else -}}
  {{- $handler = include "llm-d-epp.request-handler-settings" . | fromYaml -}}
{{- end -}}
{{- if index $handler "trustedCallerAuth" -}}
auth
{{- else if eq (toString (index $handler "bodyFieldsSanitizationPolicy")) "trustCaller" -}}
trust
{{- end -}}
{{- end -}}

{{/*
Coordinator (router.coordinator): names, labels and derived settings.
*/}}
{{- define "llm-d-router.coordinator.enabled" -}}
{{- include "llm-d-router.coordinator.boolValue" (dict "key" "enabled" "value" (.Values.router.coordinator | default dict).enabled "default" false) -}}
{{- end -}}

{{/*
"true" or "false" for the boolean router.coordinator.<key>, or the default when it is unset or null.
Parameters: key (named in the error), value, default.
*/}}
{{- define "llm-d-router.coordinator.boolValue" -}}
{{- if kindIs "invalid" .value -}}
  {{- .default -}}
{{- else if kindIs "bool" .value -}}
  {{- .value -}}
{{- else -}}
  {{- fail (printf ".Values.router.coordinator.%s must be a boolean, got %T" .key .value) -}}
{{- end -}}
{{- end -}}

{{- define "llm-d-router.coordinatorName" -}}
{{- $base := include "llm-d-router.baseName" . | trunc 40 -}}
{{ $base }}-coordinator
{{- end -}}

{{- define "llm-d-router.coordinatorSelectorLabels" -}}
llm-d-router-coordinator: {{ include "llm-d-router.coordinatorName" . }}
{{- end -}}

{{/*
The port router.coordinator.<key>, or the default when it is unset or null. A key can be a path, such
as renderService.port.
Parameters: root, key, default.
*/}}
{{- define "llm-d-router.coordinator.portValue" -}}
{{- $raw := .root.Values.router.coordinator -}}
{{- range $part := splitList "." .key -}}
  {{- $raw = index ($raw | default dict) $part -}}
{{- end -}}
{{- if kindIs "invalid" $raw -}}
  {{- .default -}}
{{- else -}}
  {{- $port := trim (toString $raw) -}}
  {{- /* int converts a string that is not a number to 0, which is a valid metricsPort. */ -}}
  {{- if not (regexMatch "^[0-9]+$" $port) -}}
    {{- fail (printf ".Values.router.coordinator.%s must be an integer, got %q" .key $port) -}}
  {{- end -}}
  {{- atoi $port -}}
{{- end -}}
{{- end -}}

{{- define "llm-d-router.coordinator.gatewayPort" -}}
{{- include "llm-d-router.coordinator.portValue" (dict "root" . "key" "gatewayPort" "default" 8082) -}}
{{- end -}}

{{- define "llm-d-router.coordinator.port" -}}
{{- include "llm-d-router.coordinator.portValue" (dict "root" . "key" "port" "default" 8081) -}}
{{- end -}}

{{- define "llm-d-router.coordinator.metricsPort" -}}
{{- include "llm-d-router.coordinator.portValue" (dict "root" . "key" "metricsPort" "default" 9090) -}}
{{- end -}}

{{/*
The engine frontend sidecar (router.coordinator.frontend).
*/}}
{{- define "llm-d-router.coordinator.frontend.enabled" -}}
{{- $frontend := (.Values.router.coordinator | default dict).frontend | default dict -}}
{{- include "llm-d-router.coordinator.boolValue" (dict "key" "frontend.enabled" "value" $frontend.enabled "default" false) -}}
{{- end -}}

{{- define "llm-d-router.coordinator.frontend.engine" -}}
{{- $frontend := (.Values.router.coordinator | default dict).frontend | default dict -}}
{{- $frontend.engine | default "vllm" | lower -}}
{{- end -}}

{{- define "llm-d-router.coordinator.frontend.port" -}}
{{- include "llm-d-router.coordinator.portValue" (dict "root" . "key" "frontend.port" "default" 8000) -}}
{{- end -}}

{{- define "llm-d-router.coordinator.frontend.callbackPort" -}}
{{- include "llm-d-router.coordinator.portValue" (dict "root" . "key" "frontend.callbackPort" "default" 8001) -}}
{{- end -}}

{{- define "llm-d-router.coordinator.frontend.maxInflight" -}}
{{- $frontend := (.Values.router.coordinator | default dict).frontend | default dict -}}
{{- $maxInflight := $frontend.maxInflight | default 0 | toString -}}
{{- if not (regexMatch "^[0-9]+$" $maxInflight) -}}
  {{- fail (printf ".Values.router.coordinator.frontend.maxInflight must be a non-negative integer, got %q" $maxInflight) -}}
{{- end -}}
{{- $maxInflight -}}
{{- end -}}

{{/*
The render Service (router.coordinator.renderService) over the model server pods that serve /render.
*/}}
{{- define "llm-d-router.coordinator.renderService.enabled" -}}
{{- $renderService := (.Values.router.coordinator | default dict).renderService | default dict -}}
{{- include "llm-d-router.coordinator.boolValue" (dict "key" "renderService.enabled" "value" $renderService.enabled "default" false) -}}
{{- end -}}

{{- define "llm-d-router.coordinator.renderService.name" -}}
{{- include "llm-d-router.baseName" . | trunc 40 }}-render
{{- end -}}

{{/*
The pod labels that the render Service selects. A label of the pool has precedence.
*/}}
{{- define "llm-d-router.coordinator.renderService.selector" -}}
{{- merge (dict) (.Values.router.modelServers.matchLabels | default dict) (.Values.router.coordinator.renderService.matchLabels | default dict) | toYaml -}}
{{- end -}}

{{- define "llm-d-router.coordinator.renderService.port" -}}
{{- include "llm-d-router.coordinator.portValue" (dict "root" . "key" "renderService.port" "default" 8000) -}}
{{- end -}}

{{- define "llm-d-router.coordinator.renderService.targetPort" -}}
{{- include "llm-d-router.coordinator.portValue" (dict "root" . "key" "renderService.targetPort" "default" (include "llm-d-router.proxy.fallbackPort" .)) -}}
{{- end -}}

{{/*
"true" unless router.coordinator.secureServing is false.
*/}}
{{- define "llm-d-router.coordinator.secureServing" -}}
{{- ne (toString (.Values.router.coordinator | default dict).secureServing) "false" -}}
{{- end -}}

{{/*
The coordinator replica count. dig keeps an explicit 0.
*/}}
{{- define "llm-d-router.coordinator.replicas" -}}
{{- dig "replicas" 2 (.Values.router.coordinator | default dict) | int -}}
{{- end -}}

{{/*
The enabled coordinator roles in pipeline order, as a YAML list of names. An unset or null
enabled value is false for encode and true for prefill and decode.
*/}}
{{- define "llm-d-router.coordinator.roleNames" -}}
{{- $roles := (.Values.router.coordinator | default dict).roles | default dict -}}
{{- $out := list -}}
{{- range $name := list "encode" "prefill" "decode" -}}
  {{- $role := index $roles $name -}}
  {{- if kindIs "map" $role -}}
    {{- $enabled := include "llm-d-router.coordinator.boolValue" (dict "key" (printf "roles.%s.enabled" $name) "value" $role.enabled "default" (ne $name "encode")) -}}
    {{- if eq $enabled "true" -}}
      {{- $out = append $out $name -}}
    {{- end -}}
  {{- end -}}
{{- end -}}
{{- toYaml $out -}}
{{- end -}}

{{/*
Which EPP takes a call of the coordinator: single (the EPP of the release) or perRole (one EPP for each
role). Empty without a coordinator.
*/}}
{{- define "llm-d-router.coordinator.eppTopology" -}}
{{- if eq (include "llm-d-router.coordinator.enabled" .) "true" -}}
{{- .Values.router.coordinator.eppTopology | default "single" -}}
{{- end -}}
{{- end -}}

{{/*
The values path that turns the role profiles of the EPP on, for failure messages. A per-role EPP
(coordinator.eppRole) reports the path of its release. Empty when the profiles are off.
*/}}
{{- define "llm-d-router.coordinator.rolesOwner" -}}
{{- if or (.Values.router.coordinator | default dict).eppRole (eq (include "llm-d-router.coordinator.enabled" .) "true") -}}
.Values.router.coordinator.enabled
{{- else if and (eq (include "llm-d-router.isLinkedChart" .) "true") (eq (toString (.Values.router.linked | default dict).mode) "disaggregated") -}}
.Values.router.linked.mode=disaggregated
{{- end -}}
{{- end -}}

{{/*
The roles that the EPP of this context schedules, as a list of {name, plugins, profile}: every enabled
role, or in the context of a per-role EPP (coordinator.eppRole) its one role. Empty unless the EPP is
behind a coordinator or the llm-d-router-linked chart is in the disaggregated mode.
*/}}
{{- define "llm-d-router.coordinator.eppRoles" -}}
{{- $coord := .Values.router.coordinator | default dict -}}
{{- $roles := list -}}
{{- if include "llm-d-router.coordinator.rolesOwner" . -}}
{{- range $name := include "llm-d-router.coordinator.roleNames" . | fromYamlArray -}}
  {{- $role := index $coord.roles $name -}}
  {{- $roles = append $roles (dict "name" $name "plugins" ($role.plugins | default dict) "profile" ($role.profile | default list)) -}}
{{- end -}}
{{- end -}}
{{- toYaml $roles -}}
{{- end -}}

{{/*
The per-role EPPs of the perRole topology, as a list of {role, name, cluster, host, epp}: name is the
release name that the EPP renders under and the name of its InferencePool, and epp its router.epp values.
cluster and host are for the proxy of the standalone chart: the Envoy cluster of the EPP and its discovery
Service. The decode EPP is the last and takes the proxy's calls without a profile header, so its cluster is
ext_proc. Empty in the single topology.
*/}}
{{- define "llm-d-router.coordinator.roleEPPs" -}}
{{- $out := list -}}
{{- if eq (include "llm-d-router.coordinator.eppTopology" .) "perRole" -}}
{{- range $role := include "llm-d-router.coordinator.roleNames" . | fromYamlArray -}}
  {{- /* The base is cut so that the name has at most 40 characters, the limit of llm-d-router.name. */ -}}
  {{- $name := printf "%s-%s" (include "llm-d-router.baseName" $ | trunc (int (sub 39 (len $role))) | trimSuffix "-") $role -}}
  {{- $router := include "llm-d-router.coordinator.roleRouter" (dict "root" $ "role" $role) | fromYaml -}}
  {{- $cluster := ternary "ext_proc" (printf "ext_proc_%s" $role) (eq $role "decode") -}}
  {{- $roleEPP := dict "role" $role "name" $name "cluster" $cluster "epp" $router.epp -}}
  {{- with include "llm-d-router.proxy.discoveryServiceName" (dict "Release" (dict "Name" $name) "Values" (dict "router" $router)) -}}
    {{- $_ := set $roleEPP "host" (printf "%s.%s.svc.%s" . $.Release.Namespace ($.Values.router.clusterDomain | default "cluster.local")) -}}
  {{- end -}}
  {{- $out = append $out $roleEPP -}}
{{- end -}}
{{- end -}}
{{- toYaml $out -}}
{{- end -}}

{{/*
Removes the keys with a null value from a map and from the maps in it. Renders nothing.
*/}}
{{- define "llm-d-router.dropNulls" -}}
{{- $map := . -}}
{{- range $key, $value := $map -}}
  {{- if kindIs "invalid" $value -}}
    {{- $_ := unset $map $key -}}
  {{- else if kindIs "map" $value -}}
    {{- include "llm-d-router.dropNulls" $value -}}
  {{- end -}}
{{- end -}}
{{- end -}}

{{/*
The router values of a per-role EPP (root: the release context, role: the role name): the router values
of the release with the matchLabels of the role added to modelServers.matchLabels and the epp map of the
role merged over router.epp, with the proxy and the coordinator disabled, the coordinator keeping eppRole
and the one role, and fullnameOverride cleared.
*/}}
{{- define "llm-d-router.coordinator.roleRouter" -}}
{{- $role := index .root.Values.router.coordinator.roles .role -}}
{{- $router := deepCopy .root.Values.router -}}
{{- $_ := set $router "fullnameOverride" "" -}}
{{- /* merge drops a false value, so set each key. */ -}}
{{- $proxy := $router.proxy | default dict -}}
{{- $_ = set $proxy "enabled" false -}}
{{- $_ = set $proxy "mode" "sidecar" -}}
{{- $_ = unset $proxy "autoscaling" -}}
{{- $_ = set $router "proxy" $proxy -}}
{{- $_ = set $router "coordinator" (dict "enabled" false "eppRole" .role "roles" (dict .role $role)) -}}
{{- $_ = set $router "epp" (mergeOverwrite $router.epp (deepCopy ($role.epp | default dict))) -}}
{{- $epp := $router.epp -}}
{{- $hasSecurityContext := hasKey $epp "securityContext" -}}
{{- $securityContext := index $epp "securityContext" -}}
{{- if not (kindIs "invalid" $securityContext) -}}
  {{- $securityContext = deepCopy $securityContext -}}
{{- end -}}
{{- $hasNetworkPolicy := hasKey $epp "networkPolicy" -}}
{{- $networkPolicy := index $epp "networkPolicy" -}}
{{- if not (kindIs "invalid" $networkPolicy) -}}
  {{- $networkPolicy = deepCopy $networkPolicy -}}
{{- end -}}
{{- $modelServers := $router.modelServers | default dict -}}
{{- $_ = set $modelServers "matchLabels" (mergeOverwrite ($modelServers.matchLabels | default dict) (deepCopy ($role.matchLabels | default dict))) -}}
{{- $_ = set $router "modelServers" $modelServers -}}
{{- /* Helm drops a null value only when the chart has a default for the key. */ -}}
{{- include "llm-d-router.dropNulls" $epp -}}
{{- if $hasSecurityContext -}}
  {{- $_ = set $epp "securityContext" $securityContext -}}
{{- end -}}
{{- if $hasNetworkPolicy -}}
  {{- $_ = set $epp "networkPolicy" $networkPolicy -}}
{{- end -}}
{{- include "llm-d-router.dropNulls" $modelServers.matchLabels -}}
{{- toYaml $router -}}
{{- end -}}

{{/*
Sets context in out to the context of a per-role EPP (root: the release context, epp: an entry of
roleEPPs): a release named <release>-<role> with the router values of the role. Renders nothing.
*/}}
{{- define "llm-d-router.coordinator.roleContext" -}}
{{- $router := include "llm-d-router.coordinator.roleRouter" (dict "root" .root "role" .epp.role) | fromYaml -}}
{{- $_ := set .out "context" (dict "Values" (merge (dict "router" $router) (omit .root.Values "router")) "Release" (merge (dict "Name" .epp.name) .root.Release) "Chart" .root.Chart "Capabilities" .root.Capabilities "Template" .root.Template "Files" .root.Files) -}}
{{- end -}}

{{/*
Renders a template (template) one time for each EPP of the release (root): for each per-role EPP, in
the context of the role, or else for the release itself.
*/}}
{{- define "llm-d-router.forEachEPP" -}}
{{- $root := .root -}}
{{- $template := .template -}}
{{- $roleEPPs := include "llm-d-router.coordinator.roleEPPs" $root | fromYamlArray -}}
{{- range $epp := $roleEPPs }}
{{- $role := dict }}
{{- include "llm-d-router.coordinator.roleContext" (dict "root" $root "epp" $epp "out" $role) }}
---
{{ include $template $role.context }}
{{- end }}
{{- if not $roleEPPs }}
{{ include $template $root }}
{{- end }}
{{- end -}}

{{/*
The values of the profile header that the coordinator can send: every role, enabled or not, and the
profile of each omni-stage step. A route for each one keeps a call out of the client route, which
would send it back to the coordinator.
*/}}
{{- define "llm-d-router.coordinator.callProfiles" -}}
{{- $profiles := list "encode" "prefill" "decode" -}}
{{- range $step := (dig "config" "pipeline" "steps" list (.Values.router.coordinator | default dict)) -}}
  {{- with ($step.params | default dict).profile -}}
    {{- $profiles = append $profiles . -}}
  {{- end -}}
{{- end -}}
{{- $profiles | uniq | toYaml -}}
{{- end -}}

{{/*
The path of the omni-stage calls (omniRunPath in pkg/coordinator/steps/omni_stage.go), which is not in the
default client paths. Empty without an omni-stage step.
*/}}
{{- define "llm-d-router.coordinator.omniStagePath" -}}
{{- if eq (include "llm-d-router.coordinator.enabled" .) "true" -}}
{{- range $step := (dig "config" "pipeline" "steps" list .Values.router.coordinator) -}}
  {{- if eq (toString $step.type) "omni-stage" -}}
/v1/run
    {{- break -}}
  {{- end -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{/*
The coordinator config: router.coordinator.config with the chart-owned server keys set
(server.loopback only with router.coordinator.frontend.enabled),
gateway.address defaulting in the standalone chart to this release's proxy gateway listener, gateway.auth_secret_file
defaulting to the router.callerAuth Secret when one is set, and params.address of a render step
defaulting to the render Service when it is enabled.
*/}}
{{- define "llm-d-router.coordinator.config" -}}
{{- $coord := .Values.router.coordinator | default dict -}}
{{- $cfg := deepCopy ($coord.config | default dict) -}}
{{- $server := index $cfg "server" | default dict -}}
{{- $_ := set $server "listen_addr" (printf ":%s" (include "llm-d-router.coordinator.port" .)) -}}
{{- $_ = set $server "metrics_port" (include "llm-d-router.coordinator.metricsPort" . | int) -}}
{{- $_ = set $server "secure_serving" (eq (include "llm-d-router.coordinator.secureServing" .) "true") -}}
{{- if eq (include "llm-d-router.coordinator.frontend.enabled" .) "true" -}}
  {{- $_ = set $server "loopback" (dict
        "engine" (include "llm-d-router.coordinator.frontend.engine" .)
        "frontend_addr" (printf "127.0.0.1:%s" (include "llm-d-router.coordinator.frontend.port" .))
        "callback_addr" (printf "127.0.0.1:%s" (include "llm-d-router.coordinator.frontend.callbackPort" .))
        "max_inflight" (include "llm-d-router.coordinator.frontend.maxInflight" . | int)) -}}
{{- end -}}
{{- $_ = set $cfg "server" $server -}}
{{- $serviceDomain := printf "%s.svc.%s" .Release.Namespace (.Values.router.clusterDomain | default "cluster.local") -}}
{{- $gateway := index $cfg "gateway" | default dict -}}
{{- if not (index $gateway "address") -}}
  {{- $_ = set $gateway "address" (printf "http://%s.%s:%s" (include "llm-d-router.proxyName" .) $serviceDomain (include "llm-d-router.coordinator.gatewayPort" .)) -}}
{{- end -}}
{{- if and (include "llm-d-router.callerAuth.secretName" .) (not (or (index $gateway "auth_secret_env") (index $gateway "auth_secret_file"))) -}}
  {{- $_ = set $gateway "auth_secret_file" (include "llm-d-router.callerAuth.secretFile" .) -}}
{{- end -}}
{{- $_ = set $cfg "gateway" $gateway -}}
{{- if eq (include "llm-d-router.coordinator.renderService.enabled" .) "true" -}}
  {{- $renderAddress := printf "http://%s.%s:%s" (include "llm-d-router.coordinator.renderService.name" .) $serviceDomain (include "llm-d-router.coordinator.renderService.port" .) -}}
  {{- range $step := (index $cfg "pipeline" | default dict).steps -}}
    {{- $params := $step.params | default dict -}}
    {{- if and (eq (toString $step.type) "render") (not $params.address) -}}
      {{- $_ = set $params "address" $renderAddress -}}
      {{- $_ = set $step "params" $params -}}
    {{- end -}}
  {{- end -}}
{{- end -}}
{{- toYaml $cfg -}}
{{- end -}}

{{/*
Checks of the values of router.coordinator.roles: the role names and the kind of each role value.
*/}}
{{- define "llm-d-router.validations.roleValues" -}}
{{- range $name, $role := ((.Values.router.coordinator | default dict).roles | default dict) -}}
  {{- if not (has $name (list "encode" "prefill" "decode")) -}}
    {{- fail (printf ".Values.router.coordinator.roles.%s is not a role: the roles are encode, prefill and decode" $name) -}}
  {{- end -}}
  {{- if not (kindIs "map" $role) -}}
    {{- fail (printf ".Values.router.coordinator.roles.%s must be a map" $name) -}}
  {{- end -}}
  {{- range $key := list "matchLabels" "epp" -}}
    {{- $value := index $role $key -}}
    {{- if not (or (kindIs "invalid" $value) (kindIs "map" $value)) -}}
      {{- fail (printf ".Values.router.coordinator.roles.%s.%s must be a map" $name $key) -}}
    {{- end -}}
  {{- end -}}
{{- end -}}
{{- end -}}

{{/*
Checks of the roles that the EPPs behind the pipeline need: decode, the role of each encode or prefill
step and the role that the render Service selects must be enabled. They apply when an EPP uses the
built-in default-plugins.yaml, or when required (each role has its own EPP) is true. An EPP on the
built-in payload-agnostic.yaml fails.
Parameters: root, epps (a list of maps with the key context, one for each EPP that takes the pipeline
calls), required, steps (the pipeline steps) and stepsPath (the values path of the steps).
*/}}
{{- define "llm-d-router.validations.requiredRoles" -}}
{{- $root := .root -}}
{{- $roleNames := include "llm-d-router.coordinator.roleNames" $root | fromYamlArray -}}
{{- $rolesRequired := .required -}}
{{- range .epps -}}
  {{- $epp := .context.Values.router.epp -}}
  {{- $eppFile := $epp.pluginsConfigFile | default "default-plugins.yaml" -}}
  {{- if and (has $eppFile (list "default-plugins.yaml" "payload-agnostic.yaml")) (not $epp.pluginsConfig) (not (hasKey ($epp.pluginsCustomConfig | default dict) $eppFile)) -}}
    {{- if ne $eppFile "default-plugins.yaml" -}}
      {{- fail (printf "%s requires the built-in default-plugins.yaml or a custom EPP config: the built-in %s has no profile for each role" (include "llm-d-router.coordinator.rolesOwner" $root) $eppFile) -}}
    {{- end -}}
    {{- $rolesRequired = true -}}
  {{- end -}}
{{- end -}}
{{- /* The profiles of the built-in EPP config and the per-role EPPs exist only for the enabled roles. */ -}}
{{- if $rolesRequired -}}
  {{- if not (has "decode" $roleNames) -}}
    {{- fail ".Values.router.coordinator.roles.decode must be enabled: the decode role takes the calls that name no other enabled role" -}}
  {{- end -}}
  {{- range $step := $.steps -}}
    {{- $stepType := toString (index $step "type") -}}
    {{- if and (has $stepType (list "encode" "prefill")) (not (has $stepType $roleNames)) -}}
      {{- fail (printf "%s has the step type %s, but .Values.router.coordinator.roles.%s is not enabled: no EPP schedules the %s calls" $.stepsPath $stepType $stepType $stepType) -}}
    {{- end -}}
  {{- end -}}
  {{- if eq (include "llm-d-router.coordinator.renderService.enabled" $root) "true" -}}
    {{- $role := index (include "llm-d-router.coordinator.renderService.selector" $root | fromYaml) "llm-d.ai/role" -}}
    {{- if and (has $role (list "encode" "prefill")) (not (has $role $roleNames)) -}}
      {{- fail (printf ".Values.router.coordinator.renderService.matchLabels selects llm-d.ai/role: %s, but .Values.router.coordinator.roles.%s is not enabled: set the label to the role of the pods that serve /render, or to null to select every pod of router.modelServers.matchLabels" $role $role) -}}
    {{- end -}}
  {{- end -}}
{{- end -}}
{{- end -}}

{{/*
Seconds in a server timeout of the Coordinator. Parameters: key, value and the Coordinator's default,
which a null value takes.
*/}}
{{- define "llm-d-router.coordinator.durationSeconds" -}}
{{- $key := index . 0 -}}
{{- $duration := ternary (index . 2) (index . 1) (kindIs "invalid" (index . 1)) | toString -}}
{{- if not (regexMatch "^[0-9]+(s|m|h)$" $duration) -}}
  {{- fail (printf ".Values.router.coordinator.config.server.%s must be a whole number of seconds, minutes or hours such as 30s, got %q" $key $duration) -}}
{{- end -}}
{{- $unitSeconds := dict "s" 1.0 "m" 60.0 "h" 3600.0 -}}
{{- $number := regexFind "^[0-9]+" $duration -}}
{{- mulf (float64 $number) (get $unitSeconds (trimPrefix $number $duration)) -}}
{{- end -}}

{{/*
Coordinator frontend validations.
*/}}
{{- define "llm-d-router.validations.coordinator.frontend" -}}
{{- $coord := .Values.router.coordinator -}}
{{- $frontend := $coord.frontend | default dict -}}
{{- if eq (include "llm-d-router.coordinator.frontend.enabled" .) "true" -}}
  {{- if not (semverCompare ">=1.29-0" .Capabilities.KubeVersion.Version) -}}
    {{- fail (printf ".Values.router.coordinator.frontend.enabled requires Kubernetes 1.29+ for native sidecars, got %s" .Capabilities.KubeVersion.Version) -}}
  {{- end -}}
  {{- $image := $frontend.image | default dict -}}
  {{- if not (and $image.registry $image.repository (or $image.tag $image.digest)) -}}
    {{- fail ".Values.router.coordinator.frontend.image.registry, repository and tag (or digest) are required" -}}
  {{- end -}}
  {{- $engine := include "llm-d-router.coordinator.frontend.engine" . -}}
  {{- if not (has $engine (list "vllm" "sglang")) -}}
    {{- fail (printf ".Values.router.coordinator.frontend.engine must be one of [vllm, sglang], got %q" $frontend.engine) -}}
  {{- end -}}
  {{- $pipeline := index ($coord.config | default dict) "pipeline" | default dict -}}
  {{- $workerProtocol := toString (index $pipeline "worker_protocol" | default "http") -}}
  {{- $expectedProtocol := ternary "grpc" "http" (eq $engine "vllm") -}}
  {{- if ne $workerProtocol $expectedProtocol -}}
    {{- fail (printf ".Values.router.coordinator.frontend.engine %q requires router.coordinator.config.pipeline.worker_protocol=%q, got %q" $engine $expectedProtocol $workerProtocol) -}}
  {{- end -}}
  {{- $port := include "llm-d-router.coordinator.frontend.port" . | int -}}
  {{- $callbackPort := include "llm-d-router.coordinator.frontend.callbackPort" . | int -}}
  {{- $coordinatorPorts := dict "port" (include "llm-d-router.coordinator.port" . | int) "metricsPort" (include "llm-d-router.coordinator.metricsPort" . | int) -}}
  {{- range $key, $value := dict "port" $port "callbackPort" $callbackPort -}}
    {{- if or (lt $value 1) (gt $value 65535) -}}
      {{- fail (printf ".Values.router.coordinator.frontend.%s must be from 1 to 65535, got %d" $key $value) -}}
    {{- end -}}
    {{- range $coordinatorKey, $coordinatorPort := $coordinatorPorts -}}
      {{- if eq $value $coordinatorPort -}}
        {{- fail (printf ".Values.router.coordinator.frontend.%s and .Values.router.coordinator.%s must differ, got %d for the two" $key $coordinatorKey $value) -}}
      {{- end -}}
    {{- end -}}
  {{- end -}}
  {{- if eq $port $callbackPort -}}
    {{- fail (printf ".Values.router.coordinator.frontend.port and callbackPort must differ, got %d for the two" $port) -}}
  {{- end -}}
  {{- $server := index ($coord.config | default dict) "server" | default dict -}}
  {{- if hasKey $server "loopback" -}}
    {{- fail ".Values.router.coordinator.config.server.loopback is set by the chart; use router.coordinator.frontend.engine, port, callbackPort and maxInflight" -}}
  {{- end -}}
  {{- $drain := include "llm-d-router.coordinator.durationSeconds" (list "drain_timeout" $server.drain_timeout "0s") | float64 -}}
  {{- $shutdown := include "llm-d-router.coordinator.durationSeconds" (list "shutdown_timeout" $server.shutdown_timeout "25s") | float64 -}}
  {{- $rendered := include "llm-d-router.containerLifecycle" (dict "root" . "lifecycle" $coord.lifecycle "reason" "") | fromYaml -}}
  {{- $preStop := index ($rendered.lifecycle | default dict) "preStop" | default dict -}}
  {{- $sleep := index ($preStop.sleep | default dict) "seconds" | default 0 | float64 -}}
  {{- $total := addf $sleep $drain $shutdown -}}
  {{- $grace := dig "terminationGracePeriodSeconds" 70 $coord -}}
  {{- if le (float64 $grace) $total -}}
    {{- fail (printf ".Values.router.coordinator.terminationGracePeriodSeconds (%v) must exceed the preStop sleep plus server.drain_timeout plus server.shutdown_timeout (%vs), so the Coordinator drains before the kubelet kills it" $grace $total) -}}
  {{- end -}}
{{- end -}}
{{- end -}}

{{/*
Coordinator validations.
*/}}
{{- define "llm-d-router.validations.coordinator" -}}
{{- $coord := .Values.router.coordinator | default dict -}}
{{- if eq (include "llm-d-router.coordinator.enabled" .) "true" -}}
  {{- $standalone := eq (include "llm-d-router.isStandaloneChart" .) "true" -}}
  {{- $cfg := $coord.config | default dict -}}
  {{- $proxy := .Values.router.proxy | default dict -}}
  {{- if and $standalone (not (and $proxy.enabled (eq (include "llm-d-router.proxyType" .) "envoy") (eq (include "llm-d-router.proxyMode" .) "service"))) -}}
    {{- fail ".Values.router.coordinator.enabled requires the Envoy proxy in service mode (router.proxy.enabled=true, proxyType=envoy, mode=service): the coordinator sends its calls through the proxy's gateway listener" -}}
  {{- end -}}
  {{- if and $standalone (eq (include "llm-d-router.proxy.failOpenFallback.enabled" .) "true") -}}
    {{- fail ".Values.router.proxy.failOpen must be false when .Values.router.coordinator.enabled: a call that skips EPP reaches a model server without its scheduling profile" -}}
  {{- end -}}
  {{- if not $standalone -}}
    {{- if not (index (index $cfg "gateway" | default dict) "address") -}}
      {{- fail ".Values.router.coordinator.config.gateway.address is required in the llm-d-router-gateway chart: the address of the Gateway that takes the coordinator's calls" -}}
    {{- end -}}
    {{- if and (ne .Values.router.inferencePool.create false) (ne (toString .Values.router.inferencePool.failureMode) "FailClose") -}}
      {{- fail ".Values.router.inferencePool.failureMode must be FailClose when .Values.router.coordinator.enabled: a call that skips EPP reaches a model server without its scheduling profile" -}}
    {{- end -}}
    {{- if eq (include "llm-d-router.coordinator.secureServing" .) "true" -}}
      {{- fail ".Values.router.coordinator.secureServing must be false in the llm-d-router-gateway chart: a Gateway cannot verify the self-signed certificate of the coordinator" -}}
    {{- end -}}
  {{- end -}}
  {{- $port := include "llm-d-router.coordinator.port" . | int -}}
  {{- $metricsPort := include "llm-d-router.coordinator.metricsPort" . | int -}}
  {{- $ports := dict "port" $port -}}
  {{- $gatewayPort := 0 -}}
  {{- if $standalone -}}
    {{- $gatewayPort = include "llm-d-router.coordinator.gatewayPort" . | int -}}
    {{- $_ := set $ports "gatewayPort" $gatewayPort -}}
  {{- end -}}
  {{- if eq (include "llm-d-router.coordinator.renderService.enabled" .) "true" -}}
    {{- if and (eq (toString .Values.router.modelServers.protocol | lower) "grpc") (kindIs "invalid" $coord.renderService.targetPort) -}}
      {{- fail ".Values.router.coordinator.renderService.targetPort is required when .Values.router.modelServers.protocol is grpc: the render step calls an HTTP port" -}}
    {{- end -}}
    {{- $_ := set $ports "renderService.port" (include "llm-d-router.coordinator.renderService.port" . | int) -}}
    {{- $_ = set $ports "renderService.targetPort" (include "llm-d-router.coordinator.renderService.targetPort" . | int) -}}
  {{- end -}}
  {{- range $key, $value := $ports -}}
    {{- if or (lt $value 1) (gt $value 65535) -}}
      {{- fail (printf ".Values.router.coordinator.%s must be from 1 to 65535, got %d" $key $value) -}}
    {{- end -}}
  {{- end -}}
  {{- if or (lt $metricsPort 0) (gt $metricsPort 65535) -}}
    {{- fail (printf ".Values.router.coordinator.metricsPort must be from 0 (no metrics) to 65535, got %d" $metricsPort) -}}
  {{- end -}}
  {{- if eq $port $metricsPort -}}
    {{- fail (printf ".Values.router.coordinator.port and metricsPort must differ, got %d for the two" $port) -}}
  {{- end -}}
  {{- if and $standalone (or (eq $gatewayPort 8081) (eq $gatewayPort 19001) (eq $gatewayPort 19000)) -}}
    {{- fail (printf ".Values.router.coordinator.gatewayPort %d collides with a proxy port (8081, 19000, 19001)" $gatewayPort) -}}
  {{- end -}}
  {{- range $servicePort := (.Values.router.extraServicePorts | default (list)) -}}
    {{- if and $standalone (or (eq (toString (index $servicePort "name")) "gateway") (eq (int (index $servicePort "port")) $gatewayPort)) -}}
      {{- fail (printf ".Values.router.extraServicePorts must not have a port named \"gateway\" or with the number %d when .Values.router.coordinator.enabled: the chart adds it" $gatewayPort) -}}
    {{- end -}}
  {{- end -}}
  {{- include "llm-d-router.validations.roleValues" . -}}
  {{- $resolvedCfg := include "llm-d-router.coordinator.config" . | fromYaml -}}
  {{- range $step := (index $resolvedCfg "pipeline" | default dict).steps -}}
    {{- if and (eq (toString $step.type) "render") (not ($step.params | default dict).address) -}}
      {{- fail ".Values.router.coordinator.config.pipeline has a render step without params.address: set the address, or set .Values.router.coordinator.renderService.enabled=true" -}}
    {{- end -}}
  {{- end -}}
  {{- $roleNames := include "llm-d-router.coordinator.roleNames" . | fromYamlArray -}}
  {{- $topology := include "llm-d-router.coordinator.eppTopology" . -}}
  {{- if not (has $topology (list "single" "perRole")) -}}
    {{- fail (printf ".Values.router.coordinator.eppTopology must be one of [single, perRole], got %q" $topology) -}}
  {{- end -}}
  {{- $perRole := eq $topology "perRole" -}}
  {{- if and $perRole (eq (toString (.Values.provider | default dict).name) "istio") (dig "istio" "destinationRule" "host" "" (.Values.provider | default dict)) -}}
    {{- fail ".Values.router.coordinator.eppTopology=perRole does not support provider.istio.destinationRule.host: the chart renders one DestinationRule for each EPP" -}}
  {{- end -}}
  {{- if and $perRole (include "llm-d-router.coordinator.omniStagePath" .) -}}
    {{- fail ".Values.router.coordinator.eppTopology=perRole does not support an omni-stage step in config.pipeline.steps: the config of a per-role EPP does not allow the path of the omni-stage calls" -}}
  {{- end -}}
  {{- if and $perRole (eq (include "llm-d-router.priorityRouting.enabled" .) "true") -}}
    {{- fail ".Values.router.coordinator.eppTopology=perRole does not support router.epp.haMode=priority-routing: the chart renders priority routing only for the EPP of the release" -}}
  {{- end -}}
  {{- if and $perRole (include "llm-d-router.gkePreferredBackends" . | fromYaml | default dict).enabled -}}
    {{- fail ".Values.router.coordinator.eppTopology=perRole does not support router.epp.haMode=gke-preferred-backends" -}}
  {{- end -}}
  {{- if and $perRole (dig "monitoring" "prometheus" "auth" "secretName" "" .Values.router) -}}
    {{- fail ".Values.router.coordinator.eppTopology=perRole does not support router.monitoring.prometheus.auth.secretName: the chart renders one metrics Secret for each EPP" -}}
  {{- end -}}
  {{- /* Each EPP that takes the coordinator's calls. */ -}}
  {{- $epps := list (dict "name" "EPP" "context" .) -}}
  {{- if $perRole -}}
    {{- $epps = list -}}
    {{- range $role := $roleNames -}}
      {{- $router := include "llm-d-router.coordinator.roleRouter" (dict "root" $ "role" $role) | fromYaml -}}
      {{- $epps = append $epps (dict "name" (printf "%s EPP" $role) "context" (dict "Values" (dict "router" $router))) -}}
    {{- end -}}
  {{- end -}}
  {{- range $name, $role := ($coord.roles | default dict) -}}
    {{- if and $role.epp (not $perRole) -}}
      {{- fail (printf ".Values.router.coordinator.roles.%s.epp applies only with eppTopology=perRole: the single topology has one EPP, set router.epp" $name) -}}
    {{- end -}}
    {{- if and $role.epp (not (has $name $roleNames)) -}}
      {{- fail (printf ".Values.router.coordinator.roles.%s.epp is set, but the role is not enabled" $name) -}}
    {{- end -}}
  {{- end -}}
  {{- include "llm-d-router.validations.requiredRoles" (dict "root" . "epps" $epps "required" $perRole "steps" (index (index $cfg "pipeline" | default dict) "steps" | default list) "stepsPath" ".Values.router.coordinator.config.pipeline.steps") -}}
  {{- range $route := ($proxy.extraRoutes | default list) -}}
    {{- if and $standalone (eq (toString (dig "route" "cluster" "" $route)) "original_destination_cluster") -}}
      {{- fail ".Values.router.proxy.extraRoutes must not route to original_destination_cluster when .Values.router.coordinator.enabled: the client listener has no EPP to pick the destination" -}}
    {{- end -}}
  {{- end -}}
  {{- $gatewayConfig := index $cfg "gateway" | default dict -}}
  {{- $signs := or (include "llm-d-router.callerAuth.secretName" .) (index $gatewayConfig "auth_secret_env") (index $gatewayConfig "auth_secret_file") -}}
  {{- range $epps -}}
    {{- $mode := include "llm-d-router.epp.callerFieldsMode" .context -}}
    {{- if and (not $standalone) (ne $mode "auth") -}}
      {{- fail ".Values.router.coordinator.enabled requires caller authentication in the llm-d-router-gateway chart: clients and the coordinator share the listener of the Gateway, so the EPP must verify which calls come from the coordinator. Set router.callerAuth.secretName (with a custom EPP config, also set requestHandler.trustedCallerAuth in it)" -}}
    {{- end -}}
    {{- if not $mode -}}
      {{- fail (printf ".Values.router.coordinator.enabled: the %s drops the body fields that the coordinator writes, such as kv_transfer_params. Set router.callerAuth.secretName (with a custom EPP config, also set requestHandler.trustedCallerAuth in it), or set bodyFieldsSanitizationPolicy to trustCaller when only the coordinator can send a call to the EPP" .name) -}}
    {{- end -}}
    {{- if and (eq $mode "auth") (not $signs) -}}
      {{- fail (printf ".Values.router.coordinator.enabled: the %s verifies a caller signature, but the coordinator does not sign. Set router.callerAuth.secretName, or gateway.auth_secret_env or gateway.auth_secret_file in router.coordinator.config" .name) -}}
    {{- end -}}
  {{- end -}}
  {{- $omniStagePath := include "llm-d-router.coordinator.omniStagePath" . -}}
  {{- if and $omniStagePath (not (has $omniStagePath (include "llm-d-router.clientHTTPPaths" . | fromYamlArray))) -}}
    {{- fail (printf ".Values.router.coordinator.config.pipeline.steps has an omni-stage step, but the custom EPP config does not allow its path: add %s to requestHandler.httpAllowedPaths" $omniStagePath) -}}
  {{- end -}}
  {{- $ownedLabels := merge (include "llm-d-router.labels" . | fromYaml) (include "llm-d-router.coordinatorSelectorLabels" . | fromYaml) -}}
  {{- range $k, $_ := ($coord.podLabels | default dict) -}}
    {{- if hasKey $ownedLabels $k -}}
      {{- fail (printf ".Values.router.coordinator.podLabels must not set chart-owned label %q" $k) -}}
    {{- end -}}
  {{- end -}}
  {{- $server := index $cfg "server" | default dict -}}
  {{- range $k := list "listen_addr" "metrics_port" "secure_serving" -}}
    {{- if hasKey $server $k -}}
      {{- fail (printf ".Values.router.coordinator.config.server.%s is set by the chart; use router.coordinator.port, metricsPort and secureServing" $k) -}}
    {{- end -}}
  {{- end -}}
  {{- if not (kindIs "invalid" $coord.minReadySeconds) -}}
    {{- if not (regexMatch "^(0|[1-9][0-9]?|[1-5][0-9]{2})$" (toString $coord.minReadySeconds)) -}}
      {{- fail ".Values.router.coordinator.minReadySeconds must be a whole number from 0 to 599" -}}
    {{- end -}}
  {{- end -}}
  {{- include "llm-d-router.validations.coordinator.frontend" . -}}
{{- end -}}
{{- end -}}

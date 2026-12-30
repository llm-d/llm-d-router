{{/*
common validations
*/}}
{{- define "llm-d-router.validations.gateway.common" -}}
{{- if or (empty $.Values.router.modelServers) (not $.Values.router.modelServers.matchLabels) }}
{{- fail ".Values.router.modelServers.matchLabels is required" }}
{{- end }}
{{- end -}}

{{/*
Reject the router.proxy settings this chart cannot act on. The proxy is rendered
only by llm-d-router-standalone, so a value here names a workload this chart
never creates and would be dropped without a word. Walking the keys rather than
listing them rejects a key added to the proxy later too.

Accepted, so that a release that stored one keeps rendering: null, an empty
string, an empty map, an empty list, enabled: false and
priorityRouting.enabled: false.
*/}}
{{- define "llm-d-router.validations.gateway.proxy" -}}
{{- $router := .Values.router | default dict -}}
{{- if hasKey $router "proxy" -}}
  {{- include "llm-d-router.validations.gateway.proxyValue" (dict "path" "router.proxy" "value" (index $router "proxy")) -}}
{{- end -}}
{{- end -}}

{{/*
Walk one router.proxy value. Arguments: path, value.
Sprig empty is not the test: it reads false and 0 as unset, which would drop
router.proxy.failOpen=false and router.proxy.replicas=0 in silence.

helm upgrade --reuse-values sets the chart defaults to the stored values of the
release, so a null is deleted from the new values and then merged back from the
old ones. Clearing a stored key takes --reset-then-reuse-values.
*/}}
{{- define "llm-d-router.validations.gateway.proxyValue" -}}
{{- $path := .path -}}
{{- $value := .value -}}
{{- $hint := printf "remove %s, or upgrade with --reset-then-reuse-values --set router.proxy=null if the release stored it" $path -}}
{{- if kindIs "invalid" $value -}}
{{- else if kindIs "map" $value -}}
  {{- range $key, $child := $value -}}
    {{- include "llm-d-router.validations.gateway.proxyValue" (dict "path" (printf "%s.%s" $path $key) "value" $child) -}}
  {{- end -}}
{{- else if kindIs "slice" $value -}}
  {{- if gt (len $value) 0 -}}
    {{- fail (printf "%s is not supported in the llm-d-router-gateway chart, which renders no proxy: %s" $path $hint) -}}
  {{- end -}}
{{- else if and (kindIs "string" $value) (eq $value "") -}}
{{- else if and (kindIs "bool" $value) (not $value) (or (eq $path "router.proxy.enabled") (eq $path "router.proxy.priorityRouting.enabled")) -}}
{{- else -}}
  {{- fail (printf "%s=%s is not supported in the llm-d-router-gateway chart, which renders no proxy: %s" $path (toJson $value) $hint) -}}
{{- end -}}
{{- end -}}

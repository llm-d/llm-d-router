{{/*
common validations
*/}}
{{- define "llm-d-router.validations.gateway.common" -}}
{{- if or (empty $.Values.router.modelServers) (not $.Values.router.modelServers.matchLabels) }}
{{- fail ".Values.router.modelServers.matchLabels is required" }}
{{- end }}
{{- end -}}

{{/*
Seconds in a Go duration string such as "25s", "1m30s" or "500ms". A number is
read as nanoseconds, as the Coordinator's config decoder does.
*/}}
{{- define "llm-d-coordinator.durationSeconds" -}}
{{- $key := index . 0 -}}
{{- $v := index . 1 -}}
{{- if kindIs "string" $v -}}
  {{- $units := dict "h" 3600.0 "m" 60.0 "s" 1.0 "ms" 0.001 "us" 0.000001 "µs" 0.000001 "ns" 0.000000001 -}}
  {{- $parts := regexFindAll "[0-9]+(\\.[0-9]+)?(ns|us|µs|ms|s|m|h)" $v -1 -}}
  {{- if and (not $parts) (ne $v "0") -}}
    {{- fail (printf ".Values.router.coordinator.config.server.%s must be a Go duration such as 30s, got %q" $key $v) -}}
  {{- end -}}
  {{- $total := 0.0 -}}
  {{- range $part := $parts -}}
    {{- $num := regexFind "^[0-9]+(\\.[0-9]+)?" $part -}}
    {{- $total = addf $total (mulf (float64 $num) (get $units (trimPrefix $num $part))) -}}
  {{- end -}}
  {{- $total -}}
{{- else -}}
  {{- divf (float64 $v) 1000000000.0 -}}
{{- end -}}
{{- end -}}

{{- define "llm-d-coordinator.validations" -}}
{{- $c := .Values.router.coordinator -}}
{{- if $c.enabled -}}
{{- $frontend := $c.frontend -}}
{{- $image := $frontend.image | default dict -}}
{{- if not (and $image.registry $image.repository $image.tag) -}}
  {{- fail ".Values.router.coordinator.frontend.image.registry, repository and tag are required" -}}
{{- end -}}
{{- if not (has ($frontend.engine | default "vllm" | lower) (list "vllm" "sglang")) -}}
  {{- fail (printf ".Values.router.coordinator.frontend.engine must be one of [vllm, sglang], got %q" $frontend.engine) -}}
{{- end -}}
{{- $transport := $frontend.transport | default "loopback" | lower -}}
{{- if not (has $transport (list "loopback" "uds")) -}}
  {{- fail (printf ".Values.router.coordinator.frontend.transport must be one of [loopback, uds], got %q" $frontend.transport) -}}
{{- end -}}
{{- if and (eq $transport "uds") (not (isAbs (dig "uds" "socketDir" "" $frontend))) -}}
  {{- fail (printf ".Values.router.coordinator.frontend.uds.socketDir must be an absolute path, got %q" (dig "uds" "socketDir" "" $frontend)) -}}
{{- end -}}
{{- $healthPort := int (dig $transport "healthPort" 0 $frontend) -}}
{{- if or (lt $healthPort 1) (gt $healthPort 65535) -}}
  {{- fail (printf ".Values.router.coordinator.frontend.%s.healthPort must be between 1 and 65535, got %v" $transport (dig $transport "healthPort" nil $frontend)) -}}
{{- end -}}
{{- $server := dig "server" dict ($c.config | default dict) -}}
{{- range $key, $value := dict "listen_addr" "port" "metrics_port" "metricsPort" -}}
  {{- if hasKey $server $key -}}
    {{- fail (printf ".Values.router.coordinator.config.server.%s is set from .Values.router.coordinator.%s; remove it from config" $key $value) -}}
  {{- end -}}
{{- end -}}
{{- $drain := include "llm-d-coordinator.durationSeconds" (list "drain_timeout" (dig "drain_timeout" "0" $server)) | float64 -}}
{{- $shutdown := include "llm-d-coordinator.durationSeconds" (list "shutdown_timeout" (dig "shutdown_timeout" "25s" $server)) | float64 -}}
{{- if le (float64 $c.terminationGracePeriodSeconds) (addf $drain $shutdown) -}}
  {{- fail (printf ".Values.router.coordinator.terminationGracePeriodSeconds (%v) must exceed server.drain_timeout plus server.shutdown_timeout (%vs), so the Coordinator drains before the kubelet kills it" $c.terminationGracePeriodSeconds (addf $drain $shutdown)) -}}
{{- end -}}
{{- end -}}
{{- end -}}

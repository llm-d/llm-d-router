{{/*
common validations
*/}}
{{- define "llm-d-router.validations.gateway.common" -}}
{{- if or (empty $.Values.router.modelServers) (not $.Values.router.modelServers.matchLabels) }}
{{- fail ".Values.router.modelServers.matchLabels is required" }}
{{- end }}
{{- if (.Values.router.coordinator | default dict).enabled }}
{{- fail ".Values.router.coordinator.enabled is supported only in the llm-d-router-standalone chart" }}
{{- end }}
{{- end -}}

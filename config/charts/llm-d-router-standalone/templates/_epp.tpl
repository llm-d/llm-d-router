{{/*
Every object of one EPP but its non-sa Role and RoleBinding (rbac.yaml): rendered one time for the release,
or one time for each role of a coordinator in the perRole topology.
*/}}
{{- define "llm-d-router-standalone.epp" -}}
{{ include "llm-d-router.validations.epp" . }}
{{ include "llm-d-router.validations.standalone" . }}
{{ include "llm-d-epp.config" . }}
{{ include "llm-d-epp.deployment" . }}
{{ include "llm-d-epp.hpa" . }}
{{ include "llm-d-epp.latency-predictor-deployment" . }}
{{ include "llm-d-epp.latency-predictor-service" . }}
{{ include "llm-d-epp.pod-disruption-budget" . }}
{{ include "llm-d-router.gke" . }}
{{ include "llm-d-epp.leader-election-rbac" . }}
{{ include "llm-d-epp.sa-token-secret" . }}
{{ include "llm-d-epp.service" . }}
{{ include "llm-d-epp.service-monitor" . }}
{{ include "llm-d-router.rbac" . }}
{{ include "llm-d-router.inferencepool-resource" . }}
---
{{ include "llm-d-epp.networkpolicy" . }}
{{- end -}}

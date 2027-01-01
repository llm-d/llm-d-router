{{/*
The active EPP config selects gRPC parsers and operator-supplied paths.
Keep the HTTP defaults in sync with pkg/common/request/http_paths.go.
*/}}
{{- define "llm-d-router.clientHTTPPaths" -}}
{{- $files := include "llm-d-epp.plugins-config-data" (dict "root" .) | fromYaml -}}
{{- $filename := .Values.router.epp.pluginsConfigFile | default "default-plugins.yaml" -}}
{{- $config := index $files $filename | default "{}" | fromYaml -}}
{{- $handler := $config.requestHandler | default dict -}}
{{- $paths := list
    "/health" "/healthz" "/readyz"
    "/v1/models" "/openai/v1/models"
    "/v1/chat/completions" "/v1/chat/completions/" "/v1/chat/completions/render"
    "/v1/completions" "/v1/completions/" "/v1/completions/render"
    "/v1/responses" "/v1/responses/" "/v1/responses/compact" "/v1/responses/input_tokens"
    "/v1/conversations" "/v1/decisions" "/v1/systemone"
    "/v1/messages" "/v1/messages/" "/v1/messages/count_tokens" "/v1/messages/render" "/v1/messages/batches"
    "/v1/embeddings" "/v1/files"
    "/rerank" "/v1/rerank" "/v2/rerank" "/score" "/v1/score" "/pooling" "/classify" "/v1/classify"
    "/v1/audio/generate" "/v1/audio/speech" "/v1/audio/transcriptions" "/v1/audio/translations"
    "/v1/images/edits" "/v1/images/generations"
    "/v1/videos" "/v1/videos/sync" "/v1/realtime"
    "/inference/v1/generate" "/inference/v1/generate/" "/generate" "/generate/"
    "/grpc.health.v1.Health/Check"
    "/sglang.api.v1.SglangService/HealthCheck"
    "/vllm.grpc.engine.VllmEngine/HealthCheck"
-}}
{{- $types := dict -}}
{{- range $config.plugins -}}
  {{- $_ := set $types (.name | default .type) .type -}}
{{- end -}}
{{- range $handler.parsers -}}
  {{- $type := index $types .pluginRef | default .pluginRef -}}
  {{- if eq $type "passthrough-parser" -}}
    {{- break -}}
  {{- else if eq $type "vllminference-parser" -}}
    {{- $paths = concat $paths (list "/vllm.Inference/Generate" "/vllm.Inference/GenerateStream") -}}
  {{- else if eq $type "vllmgrpc-parser" -}}
    {{- $paths = concat $paths (list "/vllm.grpc.engine.VllmEngine/Generate" "/vllm.grpc.engine.VllmEngine/Embed") -}}
  {{- else if eq $type "sglanggrpc-parser" -}}
    {{- $paths = append $paths "/sglang.api.v1.SglangService/Generate" -}}
  {{- else if eq $type "vertexai-parser" -}}
    {{- range $version := list "v1" "v1beta1" -}}
      {{- range $method := list "ChatCompletions" "StreamRawPredict" "RawPredict" -}}
        {{- $paths = append $paths (printf "/google.cloud.aiplatform.%s.PredictionService/%s" $version $method) -}}
      {{- end -}}
    {{- end -}}
  {{- end -}}
{{- end -}}
{{- range $handler.grpcAllowedMethods -}}
  {{- $paths = append $paths . -}}
{{- end -}}
{{- range $handler.httpAllowedPaths -}}
  {{- $paths = append $paths . -}}
{{- end -}}
{{- toYaml (uniq $paths) -}}
{{- end -}}

{{/*
Gateway API and Agentgateway use segment prefixes for parameterized routes.
EPP validates the exact resource and operation before forwarding.
*/}}
{{- define "llm-d-router.clientHTTPMatches" -}}
{{- $prefixes := list "/v1/videos" "/v1/models" "/v1/requests" "/v1/files" "/v1/responses" "/v1/conversations" "/v1/chat/completions" "/v1/messages/batches" -}}
{{- $matches := list -}}
{{- range $prefixes -}}
  {{- $matches = append $matches (dict "type" "PathPrefix" "value" .) -}}
{{- end -}}
{{- range $path := include "llm-d-router.clientHTTPPaths" . | fromYamlArray -}}
  {{- $covered := false -}}
  {{- range $prefixes -}}
    {{- if or (eq $path .) (hasPrefix (printf "%s/" .) $path) -}}
      {{- $covered = true -}}
      {{- break -}}
    {{- end -}}
  {{- end -}}
  {{- if not $covered -}}
    {{- $matches = append $matches (dict "type" "Exact" "value" $path) -}}
  {{- end -}}
{{- end -}}
{{- toYaml $matches -}}
{{- end -}}

{{/*
Envoy can route directly to the pool when EPP is unavailable. Match the full
resource shape on both routes and escape every literal, including extensions.
*/}}
{{- define "llm-d-router.clientHTTPRegex" -}}
{{- $paths := list -}}
{{- range (include "llm-d-router.clientHTTPPaths" . | fromYamlArray) -}}
  {{- $paths = append $paths (regexQuoteMeta .) -}}
{{- end -}}
{{- $id := "[A-Za-z0-9_~-][A-Za-z0-9._~-]*" -}}
{{- $resources := list
    (printf "/v1/models/%s(/%s)*" $id $id)
    (printf "/v1/requests/%s" $id)
    (printf "/v1/(files|videos)/%s(/content)?" $id)
    (printf "/v1/responses/%s(/(input_items|cancel))?" $id)
    (printf "/v1/conversations/%s(/items(/%s)?)?" $id $id)
    (printf "/v1/chat/completions/%s(/messages)?" $id)
    (printf "/v1/messages/batches/%s(/(results|cancel))?" $id)
-}}
{{- printf "^(%s)$" (join "|" (concat $paths $resources)) -}}
{{- end -}}

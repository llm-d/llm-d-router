{{/*
Append router.epp.sharedPlugins to the selected config's plugins. Entries are
keyed by plugin name so values files merge them; a null entry is skipped.
*/}}
{{- define "llm-d-router.sharedPlugins.config" -}}
{{- $root := .root -}}
{{- $config := .config -}}
{{- $shared := $root.Values.router.epp.sharedPlugins -}}
{{- if not (kindIs "map" $shared) -}}
  {{- fail "router.epp.sharedPlugins must be a map of plugin name to {type, parameters}" -}}
{{- end -}}
{{- if or (ne (toString $config.apiVersion) "llm-d.ai/v1") (ne (toString $config.kind) "EndpointPickerConfig") -}}
  {{- fail "router.epp.sharedPlugins requires the selected pluginsConfigFile to be an llm-d.ai/v1 EndpointPickerConfig" -}}
{{- end -}}
{{- $plugins := $config.plugins | default list -}}
{{- $names := dict -}}
{{- range $plugins -}}
  {{- $_ := set $names (toString (.name | default .type)) true -}}
{{- end -}}
{{- range $name, $spec := $shared -}}
  {{- if not (kindIs "invalid" $spec) -}}
    {{- if not (kindIs "map" $spec) -}}
      {{- fail (printf "router.epp.sharedPlugins.%s must be a map with type and optional parameters" $name) -}}
    {{- end -}}
    {{- range $key, $_ := $spec -}}
      {{- if not (has $key (list "type" "parameters")) -}}
        {{- fail (printf "router.epp.sharedPlugins.%s.%s is not supported; set type and parameters, the map key is the plugin name" $name $key) -}}
      {{- end -}}
    {{- end -}}
    {{- if not $spec.type -}}
      {{- fail (printf "router.epp.sharedPlugins.%s.type is required" $name) -}}
    {{- end -}}
    {{- if hasKey $names $name -}}
      {{- fail (printf "router.epp.sharedPlugins.%s conflicts with a plugin of the same name in the selected pluginsConfigFile" $name) -}}
    {{- end -}}
    {{- $plugin := dict "name" $name "type" $spec.type -}}
    {{- if hasKey $spec "parameters" -}}
      {{- $_ := set $plugin "parameters" $spec.parameters -}}
    {{- end -}}
    {{- $plugins = append $plugins $plugin -}}
  {{- end -}}
{{- end -}}
{{- $_ := set $config "plugins" $plugins -}}
{{- toYaml $config -}}
{{- end -}}

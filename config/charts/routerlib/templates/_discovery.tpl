{{/*
Endpoint discovery plugin types the EPP runs under its controller manager,
with the API resources each one watches. The EPP reads no InferencePool with
one of these and rejects the flags that select pods, so the chart renders
neither and grants the EPP ServiceAccount access to those resources in the
namespace the plugin's "namespace" parameter names.
*/}}
{{- define "llm-d-router.epp.endpointDiscovery.kubernetesPluginTypes" -}}
endpointslice-discovery:
  apiGroups: ["discovery.k8s.io"]
  resources: ["endpointslices"]
{{- end -}}

{{/*
The Kubernetes-backed endpoint discovery plugin the EPP configuration selects,
as its type, the namespace it watches and the API resources it reads. Empty
when the configuration selects none.

dataLayer.discovery.endpoints.pluginRef in the EPP configuration file the
Deployment mounts is the only source, so the chart and the EPP read the same
selection. The chart reads that file from the values and not from the rendered
ConfigMap, because rendering it raises a template error on a malformed value
before the message that validates the value reaches the user. pluginsConfig
renders under pluginsConfigFile, so it is the selected file whenever it is set,
pluginsCustomConfig supplies the other files, and the built-in configurations
configure no discovery.

The referenced plugin is looked up where the ConfigMap takes it from: the
file's own plugins and router.epp.sharedPlugins, which
llm-d-router.sharedPlugins.config appends to them.

The linked chart selects none: it deploys cmd/router, which reads none of these
resources, so there is nothing for the chart to configure or grant access to.
*/}}
{{- define "llm-d-router.epp.endpointDiscovery.kubernetesPlugin" -}}
{{- if ne (include "llm-d-router.isLinkedChart" .) "true" -}}
{{- $filename := .Values.router.epp.pluginsConfigFile | default "default-plugins.yaml" -}}
{{- $pluginsConfig := .Values.router.epp.pluginsConfig | default dict -}}
{{- $custom := .Values.router.epp.pluginsCustomConfig | default dict -}}
{{- $config := dict -}}
{{- if and (kindIs "map" $pluginsConfig) $pluginsConfig -}}
  {{- $config = $pluginsConfig -}}
{{- else if and (kindIs "map" $custom) (hasKey $custom $filename) -}}
  {{- $config = index $custom $filename | toString | fromYaml -}}
{{- end -}}
{{- if not (kindIs "map" $config) -}}
  {{- $config = dict -}}
{{- end -}}
{{- $dataLayer := index $config "dataLayer" | default dict -}}
{{- $discovery := index $dataLayer "discovery" | default dict -}}
{{- $endpoints := index $discovery "endpoints" | default dict -}}
{{- $ref := index $endpoints "pluginRef" | default "" -}}
{{- $types := include "llm-d-router.epp.endpointDiscovery.kubernetesPluginTypes" . | fromYaml -}}
{{- $plugins := index $config "plugins" | default list -}}
{{- $shared := .Values.router.epp.sharedPlugins | default dict -}}
{{- if not (kindIs "map" $shared) -}}
  {{- $shared = dict -}}
{{- end -}}
{{- range $name, $spec := $shared -}}
  {{- if kindIs "map" $spec -}}
    {{- $plugins = append $plugins (dict "name" $name "type" (index $spec "type" | default "") "parameters" (index $spec "parameters" | default dict)) -}}
  {{- end -}}
{{- end -}}
{{- $selected := dict -}}
{{- range $plugin := $plugins -}}
  {{- /* The EPP rejects a plugin entry that is not a map; skip it instead of failing the render. */ -}}
  {{- if kindIs "map" $plugin -}}
    {{- $type := index $plugin "type" | default "" -}}
    {{- $name := index $plugin "name" | default $type -}}
    {{- /* The EPP resolves the reference to the first plugin of that name, so stop at the same one. */ -}}
    {{- if and $ref (not $selected.type) (eq $name $ref) (hasKey $types $type) -}}
      {{- $namespace := index (index $plugin "parameters" | default dict) "namespace" | default "" -}}
      {{- if not $namespace -}}
        {{- fail (printf "plugin %q of type %q requires a 'namespace' parameter: the chart grants the EPP ServiceAccount access to the objects it watches in that namespace" $name $type) -}}
      {{- end -}}
      {{- $selected = merge (dict "type" $type "namespace" $namespace) (deepCopy (index $types $type)) -}}
    {{- end -}}
  {{- end -}}
{{- end -}}
{{- if $selected.type -}}
{{- toYaml $selected -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{/*
Name of the Role and RoleBinding that let the EPP ServiceAccount read the objects
the plugin watches. They live in the watched namespace, which releases in several
namespaces can share, so the name carries the release namespace the way the
cluster-scoped RBAC name does.
*/}}
{{- define "llm-d-router.epp.endpointDiscovery.rbacName" -}}
{{- printf "%s-discovery" (include "llm-d-router.rbac-unique-name" .) -}}
{{- end -}}

{{/*
Endpoint discovery validations
*/}}
{{- define "llm-d-router.validations.epp.endpointDiscovery" -}}
{{- $discovery := include "llm-d-router.epp.endpointDiscovery.kubernetesPlugin" . | fromYaml -}}
{{- if and $discovery.type (ne .Values.router.inferencePool.create false) -}}
{{- fail (printf ".Values.router.inferencePool.create must be false when the %q plugin supplies the endpoints: the EPP reads no InferencePool and rejects --pool-name" $discovery.type) -}}
{{- end -}}
{{- end -}}

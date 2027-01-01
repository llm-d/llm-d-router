{{/*
The EPP high-availability contract. router.epp.haMode names the workload kind and whether leader
election runs; nothing else selects them. An empty value resolves to none for releases installed
before the modes were named.
*/}}
{{- define "llm-d-router.epp.haModes" -}}
{{- list "none" "leader-elected" "all-active" "priority-routing" "gke-preferred-backends" | toYaml -}}
{{- end -}}

{{- define "llm-d-router.epp.haMode" -}}
{{- $epp := (.Values.router | default dict).epp | default dict -}}
{{- $raw := index $epp "haMode" -}}
{{- $modes := include "llm-d-router.epp.haModes" . | fromYamlArray -}}
{{- /* default reads false and 0 as absent, which would resolve them to none unchecked. */ -}}
{{- if and (not (kindIs "invalid" $raw)) (not (kindIs "string" $raw)) -}}
  {{- fail (printf "router.epp.haMode must be one of %s; got %q" (join ", " $modes) (toString $raw)) -}}
{{- end -}}
{{- $mode := $raw | default "none" -}}
{{- if not (has $mode $modes) -}}
  {{- fail (printf "router.epp.haMode must be one of %s; got %q" (join ", " $modes) $mode) -}}
{{- end -}}
{{- $mode -}}
{{- end -}}

{{/* The flag values strconv.ParseBool reads as true. */}}
{{- define "llm-d-router.epp.trueFlagValues" -}}
{{- list "1" "t" "T" "true" "TRUE" "True" | toYaml -}}
{{- end -}}

{{/* Resolve the EPP arguments shared by the workload and lease RBAC. */}}
{{- define "llm-d-router.epp.flags" -}}
{{- $epp := .Values.router.epp -}}
{{- $flags := deepCopy ($epp.flags | default dict) -}}
{{- if and (hasKey $epp "watchConfigFile") (not (kindIs "bool" $epp.watchConfigFile)) -}}
  {{- fail "router.epp.watchConfigFile must be a boolean" -}}
{{- end -}}
{{- $booleanFlags := list "ha-enable-leader-election" "allow-experimental-plugins" -}}
{{- if $epp.watchConfigFile -}}
  {{- $booleanFlags = append $booleanFlags "watch-config-file" -}}
{{- end -}}
{{- range $key := $booleanFlags -}}
  {{- if hasKey $flags $key -}}
    {{- $value := toString (index $flags $key) -}}
    {{- $trueValues := include "llm-d-router.epp.trueFlagValues" $ | fromYamlArray -}}
    {{- $falseValues := list "0" "f" "F" "false" "FALSE" "False" -}}
    {{- if not (or (has $value $trueValues) (has $value $falseValues)) -}}
      {{- fail (printf "router.epp.flags.%s must be a boolean, got %q" $key $value) -}}
    {{- end -}}
    {{- $_ := set $flags $key (has $value $trueValues) -}}
  {{- end -}}
{{- end -}}
{{- if $epp.watchConfigFile -}}
  {{- if or (hasKey $flags "config-file") (hasKey $flags "config-text") -}}
    {{- fail "router.epp.watchConfigFile requires the chart-mounted config; remove the config-file and config-text flag overrides" -}}
  {{- end -}}
  {{- if and (hasKey $flags "watch-config-file") (not (index $flags "watch-config-file")) -}}
    {{- fail "router.epp.flags.watch-config-file conflicts with router.epp.watchConfigFile" -}}
  {{- end -}}
  {{- $_ := set $flags "watch-config-file" true -}}
{{- end -}}
{{- if and $epp.sharedPlugins (or (hasKey $flags "config-file") (hasKey $flags "config-text")) -}}
  {{- fail "router.epp.sharedPlugins requires the chart-mounted config; remove the config-file and config-text flag overrides" -}}
{{- end -}}
{{- $mode := include "llm-d-router.epp.haMode" . -}}
{{- $crossReplica := $epp.crossReplica | default dict -}}
{{- if $crossReplica.enabled -}}
  {{- if and (hasKey $flags "allow-experimental-plugins") (not (index $flags "allow-experimental-plugins")) -}}
    {{- fail "router.epp.crossReplica.enabled requires allow-experimental-plugins=true" -}}
  {{- end -}}
  {{- $_ := set $flags "allow-experimental-plugins" true -}}
  {{- if or (hasKey $flags "config-file") (hasKey $flags "config-text") -}}
    {{- fail "router.epp.crossReplica.enabled cannot override config-file or config-text; use pluginsConfig or pluginsCustomConfig" -}}
  {{- end -}}
{{- end -}}
{{- if eq $mode "leader-elected" -}}
  {{- $_ := set $flags "ha-enable-leader-election" true -}}
{{- else if eq $mode "all-active" -}}
  {{- $_ := set $flags "ha-enable-leader-election" false -}}
{{- end -}}
{{- toYaml $flags -}}
{{- end -}}

{{/* Every replica serves traffic concurrently, so the Deployment can roll without a gap. */}}
{{- define "llm-d-router.epp.allActive" -}}
{{- if eq (include "llm-d-router.epp.haMode" .) "all-active" -}}
true
{{- end -}}
{{- end -}}

{{/*
The ha-enable-leader-election of the values, as true or false, and empty when the operator did not
set it. router.epp.haMode owns the flag, so an operator-supplied value is only ever a conflict.
*/}}
{{- define "llm-d-router.epp.explicitLeaderElection" -}}
{{- $epp := (.Values.router | default dict).epp | default dict -}}
{{- $flags := $epp.flags | default dict -}}
{{- if hasKey $flags "ha-enable-leader-election" -}}
{{- $value := toString (index $flags "ha-enable-leader-election") -}}
{{- if has $value (include "llm-d-router.epp.trueFlagValues" $ | fromYamlArray) }}true{{ else }}false{{ end -}}
{{- end -}}
{{- end -}}

{{/*
The priority-routing StatefulSet sized above its single-pod default. Each field defaults to 1, so a
larger value is the operator's.
*/}}
{{- define "llm-d-router.priorityRouting.multiReplicaSizing" -}}
{{- if or (gt (include "llm-d-router.priorityRouting.primaryReplicas" . | int) 1) (gt (include "llm-d-router.priorityRouting.standbyReplicas" . | int) 1) }}true{{ end -}}
{{- end -}}

{{/* The GKE preferred-backends StatefulSet sized above its single-pod default. */}}
{{- define "llm-d-router.gkePreferredBackends.multiReplicaSizing" -}}
{{- if or (gt (include "llm-d-router.gkePreferredBackends.preferredReplicas" . | int) 1) (gt (include "llm-d-router.gkePreferredBackends.defaultReplicas" . | int) 1) }}true{{ end -}}
{{- end -}}

{{/*
A replica count of the values: the fallback when the key is unset or null, and otherwise the value,
which the mode that renders the workload it sizes requires to be a whole number of at least 1.
default reads 0 as absent, so reaching an operator's 0 takes a test for the key.
Arguments: values, key, name, fallback.
*/}}
{{- define "llm-d-router.epp.replicaCount" -}}
{{- $raw := index .values .key -}}
{{- if kindIs "invalid" $raw -}}
{{- .fallback -}}
{{- else -}}
{{- if not (regexMatch "^[0-9]+$" (toString $raw)) -}}
{{- fail (printf "%s must be a whole number of at least 1, got %q" .name (toString $raw)) -}}
{{- end -}}
{{- $count := $raw | int -}}
{{- if lt $count 1 -}}
{{- fail (printf "%s must be a whole number of at least 1, got %d" .name $count) -}}
{{- end -}}
{{- $count -}}
{{- end -}}
{{- end -}}

{{/*
Every setting that the earlier releases let select an HA posture on their own. Each rejection names
the router.epp.haMode that reproduces what the setting used to do. The settings that name one mode
are checked before the mode chain, so a release carrying one is never pointed at a different mode by
a replica count or a crossReplica that it also sets.
*/}}
{{- define "llm-d-router.validations.epp.haMode" -}}
{{- $_ := include "llm-d-router.epp.flags" . -}}
{{- $mode := include "llm-d-router.epp.haMode" . -}}
{{- $epp := .Values.router.epp -}}
{{- $standalone := eq (include "llm-d-router.isStandaloneChart" .) "true" -}}
{{- /* default reads 0 as absent, so 0 would pass the StatefulSet check that accepts only 1. */ -}}
{{- $rawReplicas := index $epp "replicas" -}}
{{- $replicas := 1 -}}
{{- if not (kindIs "invalid" $rawReplicas) -}}
  {{- $replicas = $rawReplicas | int -}}
{{- end -}}
{{- $crossReplica := $epp.crossReplica | default dict -}}
{{- $autoscaling := $epp.autoscaling | default dict -}}
{{- $explicit := include "llm-d-router.epp.explicitLeaderElection" . -}}
{{- $flagHint := "Remove router.epp.flags.ha-enable-leader-election: router.epp.haMode sets it." -}}
{{- /* Only the standalone chart renders the Envoy proxy that selects the primary. */ -}}
{{- $gatewayAlternatives := "router.epp.haMode=priority-routing is supported only in the llm-d-router-standalone chart. Earlier releases ran every EPP replica of this chart as serving, so router.epp.haMode=all-active with router.epp.replicas set to the total is the closest match. For a hot standby, use router.epp.haMode=gke-preferred-backends with provider.name=gke, or router.epp.haMode=leader-elected." -}}
{{- /* The standalone chart renders no GCPBackendPolicy, so it has no mode to point these at. */ -}}
{{- $standaloneHotStandby := "router.epp.haMode=priority-routing with router.proxy.mode=service is this chart's hot-standby mode, sized by router.proxy.priorityRouting.primaryReplicas and standbyReplicas." -}}
{{- /*
The superseded keys are rejected whatever the mode, so an upgrade that sets the mode drops them
from the stored release values rather than carrying one forward into the next upgrade.
*/ -}}
{{- if eq (include "llm-d-router.priorityRouting.legacyEnabled" .) "true" -}}
  {{- if not $standalone -}}
    {{- fail (printf "router.proxy.priorityRouting.enabled=true is not supported in the llm-d-router-gateway chart, which renders no per-standby Services: remove the router.proxy.priorityRouting block. %s" $gatewayAlternatives) -}}
  {{- end -}}
  {{- fail "router.epp.haMode=priority-routing replaces router.proxy.priorityRouting.enabled. Set router.epp.haMode=priority-routing with router.proxy.mode=service and remove router.proxy.priorityRouting.enabled (or set it to false with helm upgrade --reuse-values)." -}}
{{- end -}}
{{- if eq (include "llm-d-router.gkePreferredBackends.legacyEnabled" .) "true" -}}
  {{- if $standalone -}}
    {{- fail (printf "provider.gke.preferredBackends.enabled=true is not supported in the llm-d-router-standalone chart, which renders no GCPBackendPolicy: remove the provider.gke.preferredBackends block. router.epp.haMode=gke-preferred-backends is supported only in the llm-d-router-gateway chart. %s" $standaloneHotStandby) -}}
  {{- end -}}
  {{- fail "router.epp.haMode=gke-preferred-backends replaces provider.gke.preferredBackends.enabled. Set router.epp.haMode=gke-preferred-backends with provider.name=gke and remove provider.gke.preferredBackends.enabled (or set it to false with helm upgrade --reuse-values)." -}}
{{- end -}}
{{- if ne $mode "priority-routing" -}}
  {{- /*
  The gateway chart supports no count here, so skip multiReplicaSizing: it would ask for a count of
  at least 1, which the chart then rejects.
  */ -}}
  {{- if not $standalone -}}
    {{- $pr := include "llm-d-router.priorityRouting.values" . | fromYaml -}}
    {{- if or (gt (int (index $pr "primaryReplicas" | default 0)) 1) (gt (int (index $pr "standbyReplicas" | default 0)) 1) -}}
      {{- fail (printf "router.proxy.priorityRouting.primaryReplicas or standbyReplicas above 1 is not supported in the llm-d-router-gateway chart, which renders no per-standby Services: remove the keys. %s" $gatewayAlternatives) -}}
    {{- end -}}
  {{- else if eq (include "llm-d-router.priorityRouting.multiReplicaSizing" .) "true" -}}
    {{- fail "router.proxy.priorityRouting.primaryReplicas or standbyReplicas above 1 sizes the EPP StatefulSet of router.epp.haMode=priority-routing, which no other mode renders. Set router.epp.haMode=priority-routing with router.proxy.mode=service, or leave both at 1." -}}
  {{- end -}}
{{- end -}}
{{- if ne $mode "gke-preferred-backends" -}}
  {{- if eq (include "llm-d-router.gkePreferredBackends.multiReplicaSizing" .) "true" -}}
    {{- if $standalone -}}
      {{- fail (printf "provider.gke.preferredBackends.preferredReplicas or defaultReplicas above 1 is not supported in the llm-d-router-standalone chart, which renders no GCPBackendPolicy: remove the keys or leave both at 1. router.epp.haMode=gke-preferred-backends is supported only in the llm-d-router-gateway chart. %s" $standaloneHotStandby) -}}
    {{- end -}}
    {{- fail "provider.gke.preferredBackends.preferredReplicas or defaultReplicas above 1 sizes the EPP StatefulSet of router.epp.haMode=gke-preferred-backends, which no other mode renders. Set router.epp.haMode=gke-preferred-backends with provider.name=gke, or leave both at 1." -}}
  {{- end -}}
{{- end -}}
{{- if eq $mode "none" -}}
  {{- /*
  Ordered the way earlier releases resolved several of these set at once: autoscaling ruled out leader
  election whatever the flag said, and an explicit true then won over crossReplica and the replica
  count. An explicit false matches what none renders, so only true contradicts it.
  */ -}}
  {{- if $autoscaling.enabled -}}
    {{- fail "router.epp.autoscaling.enabled=true requires an explicit router.epp.haMode. router.epp.haMode=all-active is what earlier releases did for this configuration." -}}
  {{- end -}}
  {{- if eq $explicit "true" -}}
    {{- fail "router.epp.flags.ha-enable-leader-election=true requires router.epp.haMode=leader-elected. Set the mode and remove the flag." -}}
  {{- end -}}
  {{- if $crossReplica.enabled -}}
    {{- fail "router.epp.crossReplica.enabled=true requires an explicit router.epp.haMode. Set router.epp.haMode=all-active to keep what earlier releases did for this configuration, or another mode to change it." -}}
  {{- end -}}
  {{- if gt $replicas 1 -}}
    {{- if eq $explicit "false" -}}
      {{- fail (printf "router.epp.replicas=%d with router.epp.flags.ha-enable-leader-election=false requires router.epp.haMode=all-active, which is what earlier releases did for this configuration. The mode sets the flag, so the flag can be removed; it stays accepted while it agrees with the mode." $replicas) -}}
    {{- end -}}
    {{- $options := "router.epp.haMode=leader-elected keeps one replica Ready and the rest on standby, which is what earlier releases did for this configuration. router.epp.haMode=all-active makes every replica serve." -}}
    {{- if $standalone -}}
      {{- $options = printf "%s router.epp.haMode=priority-routing with router.proxy.mode=service runs a StatefulSet behind <name>-proxy:8081, sized by router.proxy.priorityRouting.primaryReplicas and standbyReplicas; remove router.epp.replicas." $options -}}
    {{- end -}}
    {{- fail (printf "router.epp.replicas=%d requires an explicit router.epp.haMode. %s" $replicas $options) -}}
  {{- end -}}
{{- else if eq $mode "leader-elected" -}}
  {{- if $autoscaling.enabled -}}
    {{- fail "router.epp.haMode=leader-elected serves traffic from one replica and cannot be combined with router.epp.autoscaling.enabled=true. Use router.epp.haMode=all-active." -}}
  {{- end -}}
  {{- if eq $explicit "false" -}}
    {{- fail (printf "router.epp.flags.ha-enable-leader-election=false contradicts router.epp.haMode=leader-elected. %s" $flagHint) -}}
  {{- end -}}
{{- else if eq $mode "all-active" -}}
  {{- if eq $explicit "true" -}}
    {{- fail (printf "router.epp.flags.ha-enable-leader-election=true contradicts router.epp.haMode=all-active. %s" $flagHint) -}}
  {{- end -}}
{{- else -}}
  {{- $fields := ternary "router.proxy.priorityRouting.primaryReplicas and router.proxy.priorityRouting.standbyReplicas" "provider.gke.preferredBackends.preferredReplicas and provider.gke.preferredBackends.defaultReplicas" (eq $mode "priority-routing") -}}
  {{- with (.Values.router.coordinator | default dict).eppRole -}}
    {{- fail (printf "router.epp.haMode=%s is not supported for the %s EPP of router.coordinator.eppTopology=perRole: the proxy reaches each per-role EPP through its discovery Service" $mode . ) -}}
  {{- end -}}
  {{- if and (eq $mode "priority-routing") (not $standalone) -}}
    {{- fail "router.epp.haMode=priority-routing is supported only in the llm-d-router-standalone chart, which renders the Envoy proxy that selects the primary." -}}
  {{- end -}}
  {{- if and (eq $mode "priority-routing") (ne (include "llm-d-router.proxyMode" .) "service") -}}
    {{- fail "router.epp.haMode=priority-routing requires router.proxy.mode=service: the primary and standby Services are reached through the proxy Deployment." -}}
  {{- end -}}
  {{- if and (eq $mode "priority-routing") (ne (include "llm-d-router.proxyType" .) "envoy") -}}
    {{- fail "router.epp.haMode=priority-routing requires router.proxy.proxyType=envoy: the per-standby Services, and the priority levels that reach them, are rendered only in the Envoy proxy config." -}}
  {{- end -}}
  {{- if and (eq $mode "gke-preferred-backends") $standalone -}}
    {{- fail "router.epp.haMode=gke-preferred-backends is supported only in the llm-d-router-gateway chart, which renders the GCPBackendPolicy that carries backendPreference. router.epp.haMode=priority-routing with router.proxy.mode=service is this chart's hot-standby mode." -}}
  {{- end -}}
  {{- if and (eq $mode "gke-preferred-backends") (ne (lower (toString (index (.Values.provider | default dict) "name" | default ""))) "gke") -}}
    {{- fail "router.epp.haMode=gke-preferred-backends requires provider.name=gke: the GCPBackendPolicy and HealthCheckPolicy that carry backendPreference render only for that provider." -}}
  {{- end -}}
  {{- if $autoscaling.enabled -}}
    {{- fail (printf "router.epp.haMode=%s sizes a StatefulSet and cannot be combined with router.epp.autoscaling.enabled=true. Use router.epp.haMode=all-active, with %s left at 1." $mode $fields) -}}
  {{- end -}}
  {{- if eq $explicit "true" -}}
    {{- fail (printf "router.epp.flags.ha-enable-leader-election=true contradicts router.epp.haMode=%s. %s" $mode $flagHint) -}}
  {{- end -}}
  {{- /* int reads 1.5 and true as 1, the one count these modes accept, so the raw value decides. */ -}}
  {{- $replicasValid := or (kindIs "invalid" $rawReplicas) (regexMatch "^[0-9]+$" (toString $rawReplicas)) -}}
  {{- if or (not $replicasValid) (ne $replicas 1) -}}
    {{- /* The raw value, because a non-numeric one reads as 0 and would be reported as one. */ -}}
    {{- fail (printf "router.epp.replicas=%v does not size the EPP StatefulSet of router.epp.haMode=%s. Set %s, and remove router.epp.replicas or set it to 1 for helm upgrade --reuse-values." $rawReplicas $mode $fields) -}}
  {{- end -}}
{{- end -}}
{{- end -}}

{{- define "llm-d-router.epp.leaderElected" -}}
{{- if eq (include "llm-d-router.epp.haMode" .) "leader-elected" -}}
true
{{- end -}}
{{- end -}}

{{- define "llm-d-router.epp.deploymentStrategyType" -}}
{{- $epp := (.Values.router | default dict).epp | default dict -}}
{{- $strategy := $epp.deploymentStrategy | default dict -}}
{{- if $strategy -}}
{{- $strategy.type | default "RollingUpdate" | toString -}}
{{- else if eq (include "llm-d-router.epp.leaderElected" .) "true" -}}
Recreate
{{- else -}}
RollingUpdate
{{- end -}}
{{- end -}}

{{- define "llm-d-router.epp.notesMultiReplica" -}}
{{- $raw := .Values.router.epp.replicas | default 1 -}}
{{- $multi := false -}}
{{- if or (kindIs "int" $raw) (kindIs "int64" $raw) (kindIs "float64" $raw) (kindIs "string" $raw) -}}
  {{- $decoded := fromYaml (printf "replicas: %s" (toString $raw)) | default dict -}}
  {{- if kindIs "map" $decoded -}}
    {{- $count := index $decoded "replicas" -}}
    {{- if and (kindIs "float64" $count) (gt $count 1.0) (eq $count (floor $count)) -}}
      {{- $multi = true -}}
    {{- end -}}
  {{- end -}}
{{- end -}}
{{- if $multi }}true{{ end -}}
{{- end -}}

{{- define "llm-d-router.epp.rolloutNotes" -}}
{{- $epp := (.Values.router | default dict).epp | default dict -}}
{{- $stsReplicas := include "llm-d-router.epp.statefulSetReplicas" . -}}
{{- $strategy := $epp.deploymentStrategy | default dict -}}
{{- $role := (.Values.router.coordinator | default dict).eppRole | default "" -}}
{{- $eppPath := ternary (printf "router.coordinator.roles.%s.epp" $role) "router.epp" (not (empty $role)) -}}
{{- $flagPaths := ternary (printf "%s.flags.ha-enable-leader-election=true or router.epp.flags.ha-enable-leader-election=true" $eppPath) "router.epp.flags.ha-enable-leader-election=true" (not (empty $role)) -}}
{{- $standalone := eq (include "llm-d-router.isStandaloneChart" .) "true" -}}
{{- if and $stsReplicas $strategy -}}
NOTE: {{ $eppPath }}.deploymentStrategy is ignored because {{ ternary (printf "the %s EPP" $role) "EPP" (not (empty $role)) }} is rendered as a StatefulSet ({{ $eppPath }}.haMode {{ include "llm-d-router.epp.haMode" . }}), which uses Kubernetes' default highest-ordinal-first RollingUpdate.
{{- else if not $stsReplicas -}}
{{- $leaderElected := eq (include "llm-d-router.epp.leaderElected" .) "true" -}}
{{- $effectiveType := include "llm-d-router.epp.deploymentStrategyType" . -}}
{{- $autoscaling := $epp.autoscaling | default dict -}}
{{- $multiReplica := true -}}
{{- if not $autoscaling.enabled -}}
  {{- $multiReplica = eq (include "llm-d-router.epp.notesMultiReplica" .) "true" -}}
{{- end -}}
{{- if and (eq $effectiveType "Recreate") $multiReplica -}}
WARNING: {{ ternary (printf "The %s EPP Deployment" $role) "The EPP Deployment" (not (empty $role)) }} uses update strategy Recreate with multiple replicas (or autoscaling enabled).
A pod-template rollout terminates all EPP pods before creating replacements, causing an outage during termination and startup; a scale-only change does not roll the pods; FailOpen bypasses EPP scheduling only where a proxy fallback is configured, otherwise no EPP can route requests.
Switching HA mode or workload kind does not by itself guarantee uninterrupted service.
Helm shows NOTES only after a successful install or upgrade; helm template omits them and a timed-out upgrade may not display this warning.
{{- if $leaderElected }}
Leader-elected standbys stay NotReady, so the Deployment reports Available=False at steady state even while one leader is Ready, and helm --wait times out.
{{- if $role }}
For zero-downtime upgrades, use {{ $eppPath }}.haMode: all-active; clear any explicit or inherited Recreate override (remove {{ $eppPath }}.deploymentStrategy or the router.epp.deploymentStrategy it inherits), and remove any conflicting {{ $flagPaths }} setting. To avoid waiting for full pod termination before starting replacements in leader-elected mode, override {{ $eppPath }}.deploymentStrategy to RollingUpdate with maxUnavailable: 100% and maxSurge: 0; this permits zero Ready replicas during the rollout, needs schedulable replacement capacity, and still carries a transition risk (maxSurge above 0 also needs surge capacity and cannot lead while the old leader holds the lease). With maxUnavailable: 100%, Helm 3 --wait can succeed before a replacement is Ready. Confirm a Ready endpoint backed by a pod of the new revision and a successful request through it, not just lease ownership or an old Ready endpoint.
{{- else if $standalone }}
For zero-downtime upgrades, use {{ $eppPath }}.haMode: all-active or {{ $eppPath }}.haMode: priority-routing (with router.proxy.mode: service and router.proxy.proxyType: envoy; remove {{ $eppPath }}.replicas and size via router.proxy.priorityRouting.primaryReplicas and standbyReplicas), clear any explicit {{ $eppPath }}.deploymentStrategy.type: Recreate override, and remove any conflicting {{ $flagPaths }} setting. To avoid waiting for full pod termination before starting replacements in leader-elected mode, override {{ $eppPath }}.deploymentStrategy to RollingUpdate with maxUnavailable: 100% and maxSurge: 0; this permits zero Ready replicas during the rollout, needs schedulable replacement capacity, and still carries a transition risk (maxSurge above 0 also needs surge capacity and cannot lead while the old leader holds the lease). With maxUnavailable: 100%, Helm 3 --wait can succeed before a replacement is Ready. Confirm a Ready endpoint backed by a pod of the new revision and a successful request through it, not just lease ownership or an old Ready endpoint.
{{- else }}
For zero-downtime upgrades, use {{ $eppPath }}.haMode: all-active or {{ $eppPath }}.haMode: gke-preferred-backends (with provider.name: gke; remove {{ $eppPath }}.replicas and size via provider.gke.preferredBackends.preferredReplicas and defaultReplicas), clear any explicit {{ $eppPath }}.deploymentStrategy.type: Recreate override, and remove any conflicting {{ $flagPaths }} setting. To avoid waiting for full pod termination before starting replacements in leader-elected mode, override {{ $eppPath }}.deploymentStrategy to RollingUpdate with maxUnavailable: 100% and maxSurge: 0; this permits zero Ready replicas during the rollout, needs schedulable replacement capacity, and still carries a transition risk (maxSurge above 0 also needs surge capacity and cannot lead while the old leader holds the lease). With maxUnavailable: 100%, Helm 3 --wait can succeed before a replacement is Ready. Confirm a Ready endpoint backed by a pod of the new revision and a successful request through it, not just lease ownership or an old Ready endpoint.
{{- end }}
{{- else }}
For zero-downtime upgrades, remove the explicit or inherited Recreate override or set {{ $eppPath }}.deploymentStrategy to RollingUpdate with maxUnavailable: 0 and maxSurge: 1; maxSurge needs schedulable capacity, and switching to all-active also requires removing any conflicting {{ $flagPaths }} setting. Confirm a Ready endpoint backed by a pod of the new revision and a successful request through it, not just lease ownership or an old Ready endpoint.
{{- end -}}
{{- end -}}
{{- end -}}
{{- end -}}

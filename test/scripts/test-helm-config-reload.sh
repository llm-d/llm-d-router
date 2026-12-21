#!/usr/bin/env bash

# Copyright 2026 The llm-d Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -euo pipefail

: "${K8S_CONTEXT:?Set K8S_CONTEXT to the disposable kind cluster}"
: "${EPP_IMAGE:?Set EPP_IMAGE to a tagged image with a registry, e.g. localhost/epp:reload}"
[[ "$K8S_CONTEXT" == kind-* ]]
[[ "$EPP_IMAGE" == */*:* && "$EPP_IMAGE" != *@* ]]
if ! command -v yq >/dev/null; then
    echo "yq v4 is required for the Helm config reload test" >&2
    exit 1
fi

chart="$(dirname "${BASH_SOURCE[0]}")/../../config/charts/llm-d-router-standalone"
namespace="epp-helm-reload-${RANDOM}"
release=router
selector="llm-d-router-standalone=$release-epp"
timeout=180
work="$(mktemp -d)"
forward_pid=
namespace_created=false
kubectl=(kubectl --context "$K8S_CONTEXT" --namespace "$namespace")

stop_forward() {
    if [[ -n "$forward_pid" ]]; then
        kill "$forward_pid" 2>/dev/null || true
        wait "$forward_pid" 2>/dev/null || true
        forward_pid=
    fi
}

cleanup() {
    local status=$?
    stop_forward
    if $namespace_created; then
        if [[ $status -ne 0 ]]; then
            "${kubectl[@]}" get pods -o wide || true
            "${kubectl[@]}" logs -l "$selector" -c epp --tail=40 --prefix || true
            cat "$work/forward.log" 2>/dev/null || true
        fi
        kubectl --context "$K8S_CONTEXT" delete namespace "$namespace" --wait=false || true
    fi
    rm -rf "$work"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

helm dependency build --skip-refresh "$chart"
"${kubectl[@]}" create namespace "$namespace"
namespace_created=true
for backend in blue green; do
    "${kubectl[@]}" run "$backend" --image=registry.k8s.io/e2e-test-images/agnhost:2.53 \
        --labels="app=reload-backend,backend=$backend" --port=8000 \
        -- netexec --http-port=8000
done
"${kubectl[@]}" wait pod/blue pod/green --for=condition=Ready --timeout="${timeout}s"

write_values() {
    local filter=$1 mutable_filter_backend=$2 repository=${EPP_IMAGE#*/}
    cat >"$work/values.yaml" <<VALUES
router:
  inferencePool:
    create: false
  modelServers:
    matchLabels:
      app: reload-backend
  epp:
    replicas: 2
    haMode: all-active
    image:
      registry: ${EPP_IMAGE%%/*}
      repository: "${repository%:*}"
      tag: "${repository##*:}"
      pullPolicy: IfNotPresent
    lifecycle: {}
    resources:
      requests: {cpu: 100m, memory: 256Mi}
      limits: {memory: 1Gi}
    watchConfigFile: true
    pluginsConfig:
      apiVersion: llm-d.ai/v1
      kind: EndpointPickerConfig
      requestHandler:
        httpAllowedPaths:
          - /hostname
      plugins:
        - type: passthrough-parser
        - type: single-profile-handler
        - type: max-score-picker
        - type: label-selector-filter
          name: blue-filter
          parameters:
            matchLabels: {backend: blue}
        - type: label-selector-filter
          name: mutable-filter
          parameters:
            matchLabels: {backend: $mutable_filter_backend}
      schedulingProfiles:
        - name: default
          plugins:
            - pluginRef: $filter
            - pluginRef: max-score-picker
  proxy:
    failOpen: false
    lifecycle: {}
    resources:
      requests: {cpu: 100m, memory: 128Mi}
      limits: {memory: 512Mi}
  monitoring:
    prometheus:
      enabled: false
      auth:
        enabled: false
VALUES
}

upgrade() {
    helm upgrade --install "$release" "$chart" --kube-context "$K8S_CONTEXT" \
        --namespace "$namespace" --wait --timeout "${timeout}s" -f "$work/values.yaml"
    "${kubectl[@]}" rollout status "deployment/$release-epp" --timeout="${timeout}s"
}

pods() {
    "${kubectl[@]}" get pods -l "$selector" -o go-template='
{{- range .items -}}
    {{- if not .metadata.deletionTimestamp -}}
        {{- $pod := .metadata -}}
        {{- range .status.containerStatuses -}}
            {{- if eq .name "epp" -}}
                {{- printf "%s %s %v\n" $pod.name $pod.uid .restartCount -}}
            {{- end -}}
        {{- end -}}
    {{- end -}}
{{- end -}}' | sort
}

assert_routes() {
    local replicas=$1 expected=$2 pod uid port response deadline
    if [[ -z "$replicas" || "$(wc -l <<< "$replicas")" -ne 2 ]]; then
        echo "Expected two EPP pods, got '$replicas'" >&2
        return 1
    fi
    while read -r pod uid _; do
        "${kubectl[@]}" port-forward "pod/$pod" :8081 >"$work/forward.log" 2>&1 &
        forward_pid=$!
        deadline=$((SECONDS + timeout))
        response=
        while (( SECONDS < deadline )) && kill -0 "$forward_pid" 2>/dev/null; do
            port="$(sed -n 's/^Forwarding from 127\.0\.0\.1:\([0-9]*\) -> 8081$/\1/p' "$work/forward.log")"
            if [[ -n "$port" ]]; then
                response="$(curl -fsS --max-time 5 --data '{}' "http://127.0.0.1:$port/hostname" 2>"$work/request.log")" || true
                [[ "$response" != "$expected" ]] || break
            fi
            sleep 1
        done
        stop_forward
        if [[ "$response" != "$expected" ]]; then
            echo "Pod $pod ($uid) returned '$response', wanted '$expected'" >&2
            cat "$work/request.log" 2>/dev/null || true
            return 1
        fi
        echo "Pod $pod ($uid) routed to $expected"
    done <<< "$replicas"
}

epp_deployment() {
    EPP_DEPLOYMENT="$release-epp" yq -e 'select(.kind == "Deployment" and .metadata.name == strenv(EPP_DEPLOYMENT))'
}

stage_rollout() {
    local manifest=$1 previous=$2 deadline pod candidates ready logs waiting_pod
    # Apply the next pod template while the ConfigMap still supplies the old file.
    "${kubectl[@]}" apply -f "$manifest"
    deadline=$((SECONDS + timeout))
    while (( SECONDS < deadline )); do
        candidates="$(comm -13 <(cut -d ' ' -f 1 <<< "$previous") <(pods | cut -d ' ' -f 1))"
        waiting_pod=
        while read -r pod; do
            [[ -n "$pod" ]] || continue
            ready="$("${kubectl[@]}" get pod "$pod" -o jsonpath='{.status.conditions[?(@.type=="Ready")].status}')"
            if [[ "$ready" == True ]]; then
                echo "Replacement pod $pod became ready before the intended config was published" >&2
                return 1
            fi
            logs="$("${kubectl[@]}" logs "pod/$pod" -c epp --tail=20 2>/dev/null)" || continue
            if grep -q 'Waiting for startup config revision' <<< "$logs"; then
                waiting_pod=$pod
            fi
        done <<< "$candidates"
        if [[ -n "$waiting_pod" ]]; then
            echo "Replacement pod $waiting_pod is waiting for its expected config"
            return 0
        fi
        sleep 1
    done
    echo "No replacement pod reported waiting for its expected config" >&2
    return 1
}

assert_replaced() {
    local previous=$1 current=$2
    if [[ -n "$(comm -12 <(cut -d ' ' -f 2 <<< "$previous" | sort) <(cut -d ' ' -f 2 <<< "$current" | sort))" ]]; then
        echo "Startup config change retained an original EPP pod" >&2
        return 1
    fi
}

echo "Installing two EPP replicas with the blue profile"
write_values blue-filter green
upgrade
initial="$(pods)"
assert_routes "$initial" blue

echo "Switching the existing profile to the green filter"
write_values mutable-filter green
upgrade
assert_routes "$initial" green
[[ "$(pods)" == "$initial" ]] || { echo "Profile upgrade replaced a pod or restarted EPP" >&2; exit 1; }

helm get manifest "$release" --kube-context "$K8S_CONTEXT" --namespace "$namespace" |
    epp_deployment >"$work/rollback.yaml"

echo "Changing the active filter's startup parameters to select blue"
write_values mutable-filter blue
helm template "$release" "$chart" --namespace "$namespace" --is-upgrade -f "$work/values.yaml" |
    epp_deployment >"$work/upgrade.yaml"
stage_rollout "$work/upgrade.yaml" "$initial"
upgrade
replacement="$(pods)"
assert_replaced "$initial" "$replacement"
assert_routes "$replacement" blue

echo "Rolling back to the green startup settings"
stage_rollout "$work/rollback.yaml" "$replacement"
helm rollback "$release" 2 --kube-context "$K8S_CONTEXT" --namespace "$namespace" --wait --timeout "${timeout}s"
"${kubectl[@]}" rollout status "deployment/$release-epp" --timeout="${timeout}s"
restored="$(pods)"
assert_replaced "$replacement" "$restored"
assert_routes "$restored" green

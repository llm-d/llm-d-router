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

# Installs llm-d-router-standalone on a disposable kind cluster, suspends the
# Envoy sidecar with SIGSTOP while sending requests, and asserts the liveness
# probe restarts the container and traffic recovers. Reports how many requests
# the probe window dropped.
#
# A suspended process keeps its container running, so the kubelet sees a healthy
# container and only the liveness probe can observe the stall.
#
# The signal is sent from the kind node. Envoy is PID 1 of its container, and
# the kernel delivers a signal to a namespace's PID 1 only when that process
# installed a handler for it, which SIGSTOP cannot have. A sender inside the
# pod, including an ephemeral container sharing the namespace, is therefore
# ignored. The Envoy image is also distroless and carries no shell.

set -euo pipefail

: "${K8S_CONTEXT:?Set K8S_CONTEXT to the disposable kind cluster}"
: "${EPP_IMAGE:?Set EPP_IMAGE to a tagged image with a registry, e.g. localhost/epp:sigstop}"
[[ "$K8S_CONTEXT" == kind-* ]]
[[ "$EPP_IMAGE" == */*:* && "$EPP_IMAGE" != *@* ]]
container_runtime="${CONTAINER_RUNTIME:-docker}"
if ! command -v "$container_runtime" >/dev/null; then
    echo "$container_runtime is required to reach the kind node" >&2
    exit 1
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
chart="$root/config/charts/llm-d-router-standalone"
namespace="epp-envoy-sigstop-${RANDOM}"
release=router
selector="llm-d-router-standalone=$release-epp"
service="$release-epp"
probe_path=/hostname
# The liveness probe allows failureThreshold 3 at periodSeconds 10, so the
# kubelet needs about 30 seconds to observe the stall, plus the probe's own
# terminationGracePeriodSeconds before the container is replaced.
timeout=180
interval=0.2
work="$(mktemp -d)"
client_port=
forward_pid=
traffic_pid=
namespace_created=false
kubectl=(kubectl --context "$K8S_CONTEXT" --namespace "$namespace")

stop_traffic() {
    if [[ -n "$traffic_pid" ]]; then
        kill "$traffic_pid" 2>/dev/null || true
        wait "$traffic_pid" 2>/dev/null || true
        traffic_pid=
    fi
}

stop_forward() {
    if [[ -n "$forward_pid" ]]; then
        kill "$forward_pid" 2>/dev/null || true
        wait "$forward_pid" 2>/dev/null || true
        forward_pid=
    fi
}

cleanup() {
    local status=$?
    stop_traffic
    stop_forward
    if $namespace_created; then
        if [[ $status -ne 0 ]]; then
            "${kubectl[@]}" get pods -o wide || true
            "${kubectl[@]}" describe pod -l "$selector" || true
            "${kubectl[@]}" logs -l "$selector" -c envoy-proxy --tail=40 --prefix || true
            cat "$work/traffic-failures.log" 2>/dev/null || true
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

"${kubectl[@]}" run blue --image=registry.k8s.io/e2e-test-images/agnhost:2.53 \
    --labels="app=sigstop-backend,backend=blue" --port=8000 -- netexec --http-port=8000
# The client issues requests from inside the cluster, so a request reaches the
# release through its Service rather than a port-forward that a restart breaks.
"${kubectl[@]}" run client --image=registry.k8s.io/e2e-test-images/agnhost:2.53 \
    --port=8000 -- netexec --http-port=8000
"${kubectl[@]}" wait pod/blue pod/client --for=condition=Ready --timeout="${timeout}s"

# One replica keeps the suspended sidecar in the request path. A second replica
# would answer every request and hide both the stall and the recovery.
install_release() {
    local repository=${EPP_IMAGE#*/}
    helm upgrade --install "$release" "$chart" --kube-context "$K8S_CONTEXT" \
        --namespace "$namespace" --wait --timeout "${timeout}s" -f - <<VALUES
router:
  inferencePool:
    create: false
  modelServers:
    matchLabels:
      app: sigstop-backend
  epp:
    replicas: 1
    image:
      registry: ${EPP_IMAGE%%/*}
      repository: "${repository%:*}"
      tag: "${repository##*:}"
      pullPolicy: IfNotPresent
    resources:
      requests: {cpu: 100m, memory: 256Mi}
      limits: {memory: 1Gi}
    pluginsConfig:
      apiVersion: llm-d.ai/v1
      kind: EndpointPickerConfig
      requestHandler:
        httpAllowedPaths:
          - $probe_path
      plugins:
        - type: passthrough-parser
        - type: single-profile-handler
        - type: max-score-picker
      schedulingProfiles:
        - name: default
          plugins:
            - pluginRef: max-score-picker
  proxy:
    failOpen: false
    resources:
      requests: {cpu: 100m, memory: 128Mi}
      limits: {memory: 512Mi}
  monitoring:
    prometheus:
      enabled: false
      auth:
        enabled: false
VALUES
    "${kubectl[@]}" rollout status "deployment/$release-epp" --timeout="${timeout}s"
}

epp_pod() {
    "${kubectl[@]}" get pods -l "$selector" -o go-template='
{{- range .items -}}
    {{- if not .metadata.deletionTimestamp -}}
        {{- printf "%s\n" .metadata.name -}}
    {{- end -}}
{{- end -}}' | head -1
}

envoy_restarts() {
    "${kubectl[@]}" get "pod/$1" \
        -o jsonpath='{.status.containerStatuses[?(@.name=="envoy-proxy")].restartCount}'
}

# The probe's own terminationGracePeriodSeconds bounds how long the kubelet
# waits for the suspended container to exit before killing it, so a stalled
# Envoy is replaced on the probe's schedule rather than the pod's.
assert_probe_grace_period() {
    local pod=$1 got
    got="$("${kubectl[@]}" get "pod/$pod" -o jsonpath='{.spec.containers[?(@.name=="envoy-proxy")].livenessProbe.terminationGracePeriodSeconds}')"
    if [[ "$got" != 10 ]]; then
        echo "Envoy liveness probe terminationGracePeriodSeconds is '$got', wanted 10" >&2
        return 1
    fi
    echo "Envoy liveness probe carries terminationGracePeriodSeconds 10"
}

start_forward() {
    local deadline
    "${kubectl[@]}" port-forward pod/client :8000 >"$work/forward.log" 2>&1 &
    forward_pid=$!
    deadline=$((SECONDS + timeout))
    while (( SECONDS < deadline )) && kill -0 "$forward_pid" 2>/dev/null; do
        client_port="$(sed -n 's/^Forwarding from 127\.0\.0\.1:\([0-9]*\) -> 8000$/\1/p' "$work/forward.log")"
        [[ -z "$client_port" ]] || return 0
        sleep 1
    done
    echo "Port-forward to the client pod never reported a local port" >&2
    return 1
}

dial() {
    curl -fsS --max-time 10 --get "http://127.0.0.1:$client_port/dial" \
        --data-urlencode "host=$service" \
        --data-urlencode "port=8081" \
        --data-urlencode "request=$probe_path" \
        --data-urlencode "protocol=http" \
        --data-urlencode "tries=1" 2>"$work/request.log"
}

assert_serving() {
    local response deadline
    deadline=$((SECONDS + timeout))
    while (( SECONDS < deadline )); do
        response="$(dial)" || response=
        if [[ "$response" == *'"blue"'* && "$response" != *errors* ]]; then
            echo "Served by blue"
            return 0
        fi
        sleep 1
    done
    echo "Release returned '$response', wanted a response from blue" >&2
    cat "$work/request.log" 2>/dev/null || true
    return 1
}

# netexec reports a failed dial in an "errors" field and still exits 0, and it
# answers 200 with the inner status in its body, so a served request has to name
# the only backend in the pool.
traffic() {
    local response
    while :; do
        response="$(dial)" || response=
        if [[ "$response" == *'"blue"'* && "$response" != *errors* ]]; then
            echo ok >>"$work/traffic.log"
        else
            echo fail >>"$work/traffic.log"
            printf 'response=%q curl_err=%q\n' "$response" \
                "$(cat "$work/request.log" 2>/dev/null || true)" \
                >>"$work/traffic-failures.log"
        fi
        sleep "$interval"
    done
}

count_traffic() {
    grep -c "^$1$" "$work/traffic.log" 2>/dev/null || true
}

# crictl reports the container's process as the node sees it, which is the PID
# the node's own kill addresses.
envoy_host_pid() {
    local pod=$1 node=$2 id
    id="$("${kubectl[@]}" get "pod/$pod" \
        -o jsonpath='{.status.containerStatuses[?(@.name=="envoy-proxy")].containerID}')"
    [[ -n "$id" ]] || { echo "No envoy-proxy container id on pod $pod" >&2; return 1; }
    "$container_runtime" exec "$node" crictl inspect \
        --output go-template --template '{{.info.pid}}' "${id#*://}"
}

suspend_envoy() {
    local pod=$1 node pid state
    node="$("${kubectl[@]}" get "pod/$pod" -o jsonpath='{.spec.nodeName}')"
    pid="$(envoy_host_pid "$pod" "$node")"
    [[ "$pid" =~ ^[0-9]+$ ]] || { echo "Envoy host pid is '$pid'" >&2; return 1; }
    "$container_runtime" exec "$node" kill -STOP "$pid"
    state="$("$container_runtime" exec "$node" awk '{print $3}' "/proc/$pid/stat")"
    if [[ "$state" != T ]]; then
        echo "Envoy pid $pid is in state '$state', wanted T" >&2
        return 1
    fi
    echo "Suspended the Envoy process, pid $pid on $node"
}

await_restart() {
    local pod=$1 before=$2 deadline got
    deadline=$((SECONDS + timeout))
    while (( SECONDS < deadline )); do
        got="$(envoy_restarts "$pod")" || got=
        if [[ -n "$got" && "$got" -gt "$before" ]]; then
            echo "Envoy restarted after $((SECONDS - start)) seconds, restart count $before to $got"
            return 0
        fi
        sleep 1
    done
    echo "Envoy restart count stayed at '$before' while suspended" >&2
    "${kubectl[@]}" describe "pod/$pod" >&2 || true
    return 1
}

echo "== Installing the release"
install_release
pod="$(epp_pod)"
[[ -n "$pod" ]] || { echo "No EPP pod" >&2; exit 1; }
assert_probe_grace_period "$pod"
start_forward
assert_serving

echo "== Suspending the Envoy sidecar under traffic"
: >"$work/traffic.log"
traffic &
traffic_pid=$!
before="$(envoy_restarts "$pod")"
start=$SECONDS
suspend_envoy "$pod"
await_restart "$pod" "$before"
stop_traffic
echo "Probe window: $(count_traffic ok) served, $(count_traffic fail) dropped"

echo "== Asserting traffic recovers"
assert_serving
echo "== A suspended Envoy sidecar was restarted by its liveness probe and traffic recovered"

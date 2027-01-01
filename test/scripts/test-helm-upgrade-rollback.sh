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

# Installs the previous llm-d-router release on a disposable kind cluster,
# upgrades it to the chart in the checkout while sending requests, and rolls it
# back. Asserts that the release serves at each of the three points and reports
# how many requests the upgrade dropped.
#
# MODE selects which EPP image the upgraded release runs:
#   upgrade  the image in EPP_IMAGE, so chart and EPP move together.
#   skew     the previous release's image, covering an operator who upgrades
#            the chart ahead of the workload image.
#   active-active  the image in EPP_IMAGE. The release starts with one EPP
#            replica on the previous chart's defaults and moves to two active
#            replicas with p2p sync, then repeats the chart upgrade with
#            --reuse-values.

set -euo pipefail

: "${K8S_CONTEXT:?Set K8S_CONTEXT to the disposable kind cluster}"
[[ "$K8S_CONTEXT" == kind-* ]]

mode="${MODE:-upgrade}"
case "$mode" in
upgrade | active-active)
    : "${EPP_IMAGE:?Set EPP_IMAGE to a tagged image with a registry, e.g. localhost/epp:upgrade}"
    [[ "$EPP_IMAGE" == */*:* && "$EPP_IMAGE" != *@* ]]
    ;;
skew)
    # The upgraded release runs the previous image, so the checkout's own image
    # is never installed and is not required.
    ;;
*)
    echo "MODE must be upgrade, skew or active-active, got $mode" >&2
    exit 1
    ;;
esac

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
current_chart="$root/config/charts/llm-d-router-standalone"

# The chart is not published to a registry: the release assets carry manifests
# and SBOMs only. The previous release's chart therefore comes from its git tag.
# Release tags are cut on release branches and are not ancestors of main, so
# git describe cannot reach them.
# awk drains stdin and exits 0 with no match, so a shallow clone reaches the
# message below instead of exiting at this assignment, and a long tag list does
# not close the pipe early and fail git with SIGPIPE.
release_tag="${PREVIOUS_RELEASE:-$(git -C "$root" tag --list 'v*' --sort=-v:refname |
    awk '/^v[0-9]+\.[0-9]+\.[0-9]+$/ && !found { print; found = 1 }')}"
[[ -n "$release_tag" ]] || { echo "No release tag found; set PREVIOUS_RELEASE" >&2; exit 1; }
previous_image="${PREVIOUS_EPP_IMAGE:-ghcr.io/llm-d/llm-d-router-endpoint-picker:$release_tag}"

# The probe-path allowlist is a field only the checkout's EPP accepts, so it
# travels with the checkout's image and is withheld when skew keeps the
# previous one.
if [[ "$mode" == skew ]]; then
    target_image="$previous_image"
    target_allows_probe_path=false
    # Both installs then carry the same image and the same EPP config, so the
    # pod template can hash identically and leave the running pods in place
    # with nothing exercised. An inert annotation makes the rollout happen.
    target_marker=skew
else
    target_image="$EPP_IMAGE"
    target_allows_probe_path=true
    target_marker=
fi

previous_posture=all-active
target_posture=all-active
previous_replicas=2
previous_revision=1
if [[ "$mode" == active-active ]]; then
    previous_posture=single
    target_posture=all-active-p2p
    previous_replicas=1
    # Revision 1 has the previous chart's Recreate strategy. Revision 2 replaces
    # it, so the rollback targets revision 2.
    previous_revision=2
fi

namespace="epp-helm-upgrade-${RANDOM}"
release=router
selector="llm-d-router-standalone=$release-epp"
service="$release-epp"
# agnhost netexec answers /hostname with its own pod name, which is how the test
# tells which backend served a request. The checkout keeps client routes to an
# allowlist and the previous release routed every path, so only the checkout has
# to be told about this one.
probe_path=/hostname
timeout=300
interval=0.2
work="$(mktemp -d)"
previous_chart="$work/previous/config/charts/llm-d-router-standalone"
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
            "${kubectl[@]}" logs -l "$selector" -c epp --tail=40 --prefix || true
            helm history "$release" --kube-context "$K8S_CONTEXT" --namespace "$namespace" || true
            cat "$work/forward.log" 2>/dev/null || true
        fi
        kubectl --context "$K8S_CONTEXT" delete namespace "$namespace" --wait=false || true
    fi
    rm -rf "$work"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "Upgrading from the $release_tag chart to the checkout's, in $mode mode"
echo "  EPP image before: $previous_image"
echo "  EPP image after:  $target_image"
mkdir -p "$work/previous"
git -C "$root" archive "$release_tag" config/charts | tar -x -C "$work/previous"
[[ -d "$previous_chart" ]] || { echo "No standalone chart at $release_tag" >&2; exit 1; }

helm dependency build --skip-refresh "$previous_chart"
helm dependency build --skip-refresh "$current_chart"

"${kubectl[@]}" create namespace "$namespace"
namespace_created=true

# blue is the model server behind the pool, and answers /hostname with its own
# name so a reply proves the backend served the request rather than the proxy
# synthesizing one. The client is not in the pool: it dials the EPP Service from
# inside the cluster so requests survive the EPP pod replacement an upgrade
# performs, which a port-forward bound to one EPP pod would not.
"${kubectl[@]}" run blue --image=registry.k8s.io/e2e-test-images/agnhost:2.53 \
    --labels="app=upgrade-backend,backend=blue" --port=8000 \
    -- netexec --http-port=8000
"${kubectl[@]}" run client --image=registry.k8s.io/e2e-test-images/agnhost:2.53 \
    --labels="app=upgrade-client" --port=8000 -- netexec --http-port=8000
"${kubectl[@]}" wait pod/blue pod/client \
    --for=condition=Ready --timeout="${timeout}s"

# install_release renders one shared values block against the given chart and
# image. Neither chart version carries a values.schema.json, so a key absent
# from a version is ignored by that version.
#
# The third argument adds requestHandler.httpAllowedPaths, which only the
# checkout understands. The previous release strict-decodes
# EndpointPickerConfig and exits on an unknown field, so the EPP config has to
# travel with the release it belongs to rather than be shared across both.
# A non-empty fourth argument annotates the EPP pods, which the EPP itself
# never reads and which only serves to make the pod template differ.
# The fifth argument selects the EPP replica count and HA mode.
install_release() {
    local chart=$1 image=$2 allow_probe_path=${3:-false} marker=${4:-} posture=${5:-all-active}
    local repository=${2#*/} request_handler= pod_annotations= extra_routes= ha
    # haMode all-active leaves the EPP Deployment on the chart's RollingUpdate
    # strategy with maxUnavailable 0 and maxSurge 1, so a replacement pod is Ready
    # before any running pod leaves the Service. That is what the dropped count
    # measures: overriding deploymentStrategy to Recreate takes every replica down
    # at once and the same run drops roughly half its requests.
    case "$posture" in
    single)
        ha="
    replicas: 1"
        ;;
    single-rolling)
        ha="
    replicas: 1
    deploymentStrategy:
      type: RollingUpdate
      rollingUpdate: {maxUnavailable: 0, maxSurge: 1}"
        ;;
    all-active)
        ha="
    replicas: 2
    haMode: all-active"
        ;;
    all-active-p2p)
        ha="
    replicas: 2
    haMode: all-active
    crossReplica: {enabled: true, type: p2p}"
        ;;
    esac
    if [[ "$allow_probe_path" == true ]]; then
        request_handler="
      requestHandler:
        httpAllowedPaths:
          - $probe_path"
    elif [[ "$chart" == "$current_chart" ]]; then
        # Without the allowlist the checkout chart leaves $probe_path out of the
        # client route regex, so Envoy answers every probe from its fallback
        # route with 404 and no request reaches the EPP. An explicit route keeps
        # ext_proc enabled, so the EPP still serves the probe.
        extra_routes="
    extraRoutes:
      - match:
          path: $probe_path
        route:
          cluster: original_destination_cluster"
    fi
    if [[ -n "$marker" ]]; then
        pod_annotations="
    podAnnotations:
      llm-d.ai/upgrade-test: $marker"
    fi
    helm upgrade --install "$release" "$chart" --kube-context "$K8S_CONTEXT" \
        --namespace "$namespace" --wait --timeout "${timeout}s" -f - <<VALUES
router:
  inferencePool:
    create: false
  modelServers:
    matchLabels:
      app: upgrade-backend
  epp:${ha}${pod_annotations}
    image:
      registry: ${image%%/*}
      repository: "${repository%:*}"
      tag: "${repository##*:}"
      pullPolicy: IfNotPresent
    resources:
      requests: {cpu: 100m, memory: 256Mi}
      limits: {memory: 1Gi}
    pluginsConfig:
      apiVersion: llm-d.ai/v1
      kind: EndpointPickerConfig${request_handler}
      plugins:
        - type: passthrough-parser
        - type: single-profile-handler
        - type: max-score-picker
      schedulingProfiles:
        - name: default
          plugins:
            - pluginRef: max-score-picker
  proxy:
    failOpen: false${extra_routes}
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

# upgrade_reusing_values upgrades to the checkout's chart and image and keeps
# every other value the release has stored, the previous chart's defaults
# included. The stored EPP config has no allowlist for $probe_path, which the
# checkout's EPP requires, so the overlay adds it.
upgrade_reusing_values() {
    local repository=${target_image#*/}
    helm upgrade "$release" "$current_chart" --reuse-values --kube-context "$K8S_CONTEXT" \
        --namespace "$namespace" --wait --timeout "${timeout}s" -f - <<VALUES
router:
  epp:
    image:
      registry: ${target_image%%/*}
      repository: "${repository%:*}"
      tag: "${repository##*:}"
    pluginsConfig:
      requestHandler:
        httpAllowedPaths:
          - $probe_path
VALUES
    "${kubectl[@]}" rollout status "deployment/$release-epp" --timeout="${timeout}s"
}

epp_config() {
    "${kubectl[@]}" get "configmap/$release-epp" \
        -o go-template='{{ with index .data "default-plugins.yaml" }}{{ . }}{{ end }}'
}

assert_config_rollback() {
    local image restored output
    image="$("${kubectl[@]}" get "deployment/$release-epp" \
        -o jsonpath='{.spec.template.spec.containers[?(@.name=="epp")].image}')"
    restored="$(epp_config)"
    if [[ "$image" != "$previous_image" || -z "$restored" || "$restored" != "$previous_config" ]]; then
        echo "Rollback did not restore the EPP image and config from revision $previous_revision" >&2
        return 1
    fi

    # Only the normal upgrade enables the new field. Skew mode keeps the
    # previous EPP image and omits it, but must still pass the rollback checks.
    if [[ "${target_allows_probe_path:-true}" != true ]]; then
        return 0
    fi

    # Run the restored binary against the upgrade's config without changing
    # the serving pods or their ConfigMap. Only pass the synthetic test config.
    if output="$("${kubectl[@]}" exec "deployment/$release-epp" -c epp -- \
        /app/epp --validate-config --tracing=false --pool-name="$release" \
        --config-text="$upgraded_config" 2>&1)"; then
        echo "$release_tag accepted the upgrade's requestHandler.httpAllowedPaths" >&2
        return 1
    fi
    # The logger can escape the quotes around the field name.
    if [[ "${output//\\/}" != *'unknown field "requestHandler.httpAllowedPaths"'* ]]; then
        echo "Expected an unknown field error for requestHandler.httpAllowedPaths, got: $output" >&2
        return 1
    fi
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

# start_forward port-forwards to the client pod and sets client_port. The client
# is never upgraded, so one forward serves the whole run.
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

# dial asks the client pod to request probe_path from the EPP Service and
# echoes what came back, so the request is made from inside the cluster.
dial() {
    curl -fsS --max-time 10 --get "http://127.0.0.1:$client_port/dial" \
        --data-urlencode "host=$service" \
        --data-urlencode "port=8081" \
        --data-urlencode "request=$probe_path" \
        --data-urlencode "protocol=http" \
        --data-urlencode "tries=1" 2>"$work/request.log"
}

assert_serving() {
    local expected=$1 response deadline
    deadline=$((SECONDS + timeout))
    while (( SECONDS < deadline )); do
        response="$(dial)" || response=
        if [[ "$response" == *"\"$expected\""* ]]; then
            echo "Served by $expected"
            return 0
        fi
        sleep 1
    done
    echo "Release returned '$response', wanted a response from $expected" >&2
    cat "$work/request.log" 2>/dev/null || true
    return 1
}

# traffic records one line per request so the caller can count what the upgrade
# dropped. netexec reports a failed dial in an "errors" field and still exits 0.
# A served request has to name blue, the only backend in the pool. netexec
# reports the inner status in its JSON body and still answers 200, so a proxy
# 404 or 503 reaches this check as a non-empty, error-free response; requiring
# the backend's own name is what rejects it. Failures keep the body and curl's
# stderr, so a drop in CI carries its cause.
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

# report_traffic prints what the phase served and fails if any request was
# dropped. A surge replacement keeps a Ready replica in the Service for the
# whole rollout, so every request has somewhere to land. Dropping one means the
# update strategy, the drain, or endpoint propagation stopped covering the
# replacement.
report_traffic() {
    local phase=$1 served dropped
    served="$(count_traffic ok)"
    dropped="$(count_traffic fail)"
    echo "$phase traffic: $served served, $dropped dropped"
    if [[ "$served" -eq 0 ]]; then
        echo "$phase sent no requests; the traffic generator did not run" >&2
        return 1
    fi
    if [[ "$dropped" -ne 0 ]]; then
        echo "$phase dropped $dropped of $((served + dropped)) requests" >&2
        cat "$work/traffic-failures.log" >&2 2>/dev/null || true
        return 1
    fi
}

# assert_replaced fails unless the snapshots hold the expected number of EPP
# pods, two by default, that never restarted and share no pod UID. Comparing the
# snapshots as text passes when a rollout replaced one replica of the two, and
# when a pod restarted in place without being replaced at all.
assert_replaced() {
    local phase=$1 before=$2 after=$3 want_before=${4:-2} want_after=${5:-2}
    local want=$want_before snapshot count restarted shared
    for snapshot in "$before" "$after"; do
        count="$(awk 'NF { n++ } END { print n + 0 }' <<<"$snapshot")"
        if [[ "$count" -ne "$want" ]]; then
            echo "$phase: expected $want EPP pods, found $count" >&2
            echo "$snapshot" >&2
            return 1
        fi
        restarted="$(awk 'NF && $3 != 0 { print $1 " restarted " $3 " times" }' <<<"$snapshot")"
        if [[ -n "$restarted" ]]; then
            echo "$phase: the EPP container restarted in place: $restarted" >&2
            return 1
        fi
        want=$want_after
    done
    shared="$(awk 'NR == FNR { if (NF) uid[$2]; next } NF && $2 in uid { print $1 }' \
        <(printf '%s\n' "$before") <(printf '%s\n' "$after"))"
    if [[ -n "$shared" ]]; then
        echo "$phase: EPP pod survived the rollout: $shared" >&2
        return 1
    fi
}

start_forward

echo "== Installing the previous release $release_tag"
install_release "$previous_chart" "$previous_image" false "" "$previous_posture"
previous_pods="$(pods)"
previous_config="$(epp_config)"
assert_serving blue

if [[ "$mode" == active-active ]]; then
    echo "== Replacing the previous release's Recreate strategy"
    install_release "$previous_chart" "$previous_image" false "" single-rolling
    if [[ "$(pods)" != "$previous_pods" ]]; then
        echo "The strategy change replaced or restarted the EPP pod" >&2
        exit 1
    fi
fi

echo "== Upgrading to the checkout under traffic"
: >"$work/traffic.log"
: >"$work/traffic-failures.log"
traffic &
traffic_pid=$!
install_release "$current_chart" "$target_image" "$target_allows_probe_path" "$target_marker" "$target_posture"
stop_traffic
upgraded_pods="$(pods)"
upgraded_config="$(epp_config)"
report_traffic Upgrade
assert_serving blue
assert_replaced Upgrade "$previous_pods" "$upgraded_pods" "$previous_replicas" 2
if [[ "$mode" == active-active && "$upgraded_config" != *p2p-syncer* ]]; then
    echo "The upgraded EPP config does not enable p2p-syncer" >&2
    exit 1
fi

echo "== Rolling back to the previous release under traffic"
: >"$work/traffic.log"
: >"$work/traffic-failures.log"
traffic &
traffic_pid=$!
helm rollback "$release" "$previous_revision" --kube-context "$K8S_CONTEXT" --namespace "$namespace" \
    --wait --timeout "${timeout}s"
"${kubectl[@]}" rollout status "deployment/$release-epp" --timeout="${timeout}s"
stop_traffic
rolled_back_pods="$(pods)"
report_traffic Rollback
assert_serving blue
assert_replaced Rollback "$upgraded_pods" "$rolled_back_pods" 2 "$previous_replicas"
assert_config_rollback

if [[ "$mode" == active-active ]]; then
    echo "== Upgrading to the checkout with --reuse-values under traffic"
    : >"$work/traffic.log"
    : >"$work/traffic-failures.log"
    traffic &
    traffic_pid=$!
    upgrade_reusing_values
    stop_traffic
    report_traffic "Reused values"
    assert_serving blue
    assert_replaced "Reused values" "$rolled_back_pods" "$(pods)" 1 1
fi

echo "== $release_tag upgraded to the checkout in $mode mode and rolled back, serving at each point"

#!/usr/bin/env bash

# Copyright 2026 The Kubernetes Authors.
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

SCRIPT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
HELM="${HELM:-${SCRIPT_ROOT}/bin/helm}"
YQ="${YQ:-${SCRIPT_ROOT}/bin/yq}"
TEMP_DIR=$(mktemp -d)
trap 'rm -rf "${TEMP_DIR}"' EXIT

assert_yaml() {
  if ! "${YQ}" -e "$2" "$1" > /dev/null; then
    echo "Assertion failed: $2 in $1" >&2
    exit 1
  fi
}

render() {
  "${HELM}" template sync-test "${chart_path}" "${args[@]}" "$@" > "${output}" || return $?
  "${YQ}" 'select(.kind == "Deployment" and .metadata.name == "sync-test-epp")' "${output}" > "${deployment}"
}

render_notes() {
  "${HELM}" template sync-test "${notes_chart}" --show-only templates/test-notes.yaml \
    "${args[@]}" "$@" | "${YQ}" -r '.data.notes' > "${TEMP_DIR}/notes.txt"
}

render_decoded_replicas() {
  "${HELM}" template sync-test "${notes_chart}" --show-only templates/test-scalar.yaml \
    "${args[@]}" "$@" | "${YQ}" -r '.data.decoded' > "${TEMP_DIR}/decoded.txt"
}

assert_rejected() {
  local message=$1
  shift
  if render "$@" 2> "${TEMP_DIR}/error.log"; then
    echo "Accepted invalid configuration: $*" >&2
    exit 1
  fi
  grep -Fq -- "${message}" "${TEMP_DIR}/error.log"
}

for chart in llm-d-router-gateway llm-d-router-standalone; do
  echo "Verifying cross-replica configuration for ${chart}..."
  chart_path="${SCRIPT_ROOT}/config/charts/${chart}"
  args=(--set router.modelServers.matchLabels.app=llm-instance-gateway)
  output="${TEMP_DIR}/render.yaml"
  deployment="${TEMP_DIR}/deployment.yaml"
  config="${TEMP_DIR}/config.yaml"
  "${HELM}" dependency build "${chart_path}"

  leader=(--set router.epp.haMode=leader-elected --set router.epp.replicas=3)
  render "${leader[@]}"
  cp "${output}" "${TEMP_DIR}/baseline.yaml"
  render "${leader[@]}" --set router.epp.crossReplica.enabled=false
  diff -u "${TEMP_DIR}/baseline.yaml" "${output}"
  render "${leader[@]}" --set router.epp.crossReplica.type=p2p --set router.epp.crossReplica.p2p.protocolVersion=v3
  diff -u "${TEMP_DIR}/baseline.yaml" "${output}"

  active=(--set router.epp.haMode=all-active --set router.epp.replicas=3)
  render "${active[@]}"
  cp "${output}" "${TEMP_DIR}/all-active.yaml"
  # router.epp.haMode owns the flag, so an explicit value only renders where it agrees.
  for value in 0 f F false FALSE False; do
    render "${active[@]}" --set-string "router.epp.flags.ha-enable-leader-election=${value}"
    diff -u "${TEMP_DIR}/all-active.yaml" "${output}"
    render --set router.epp.replicas=1 --set-string "router.epp.flags.ha-enable-leader-election=${value}"
    assert_yaml "${deployment}" '.spec.strategy.type == "RollingUpdate" and .spec.strategy.rollingUpdate.maxUnavailable == 0 and .spec.strategy.rollingUpdate.maxSurge == 1'
  done
  for value in 1 t T true TRUE True; do
    render "${leader[@]}" --set-string "router.epp.flags.ha-enable-leader-election=${value}"
    diff -u "${TEMP_DIR}/baseline.yaml" "${output}"
  done
  render --set router.epp.replicas=1
  assert_yaml "${deployment}" '.spec.strategy.type == "RollingUpdate" and .spec.strategy.rollingUpdate.maxUnavailable == 0 and .spec.strategy.rollingUpdate.maxSurge == 1'
  assert_rejected 'cannot be combined with router.epp.autoscaling.enabled=true' \
    --set router.epp.haMode=leader-elected --set router.epp.autoscaling.enabled=true
  assert_rejected 'ha-enable-leader-election must be a boolean' --set-string router.epp.flags.ha-enable-leader-election=invalid
  # The kind of the flag is read before the mode chain, so a replica count never reports a flag
  # value that int read out of one the operator never set.
  assert_rejected 'ha-enable-leader-election must be a boolean' \
    --set-string router.epp.flags.ha-enable-leader-election=invalid --set router.epp.replicas=2
  # haMode=none renders no flag of its own, so an explicit false agrees with it.
  render --set router.epp.replicas=1 --set router.epp.flags.ha-enable-leader-election=false
  assert_yaml "${deployment}" '.spec.template.spec.containers[] | select(.name == "epp") | .args | contains(["--ha-enable-leader-election=false"])'
  assert_yaml "${output}" '[select((.kind == "Role" or .kind == "RoleBinding") and (.metadata.name | test("leader-election")))] | length == 0'
  assert_rejected 'ha-enable-leader-election=true requires router.epp.haMode=leader-elected' \
    --set router.epp.haMode=none --set router.epp.flags.ha-enable-leader-election=true
  render "${active[@]}" --set router.epp.deploymentStrategy.type=Recreate
  assert_yaml "${deployment}" '.spec.strategy.type == "Recreate"'

  sync=(--set router.epp.crossReplica.enabled=true
        --set router.epp.crossReplica.redis.address=redis.example:6379
        --set router.epp.haMode=all-active
        --set router.epp.replicas=3)
  render "${sync[@]}"
  assert_yaml "${deployment}" '.spec.replicas == 3 and .spec.strategy.type == "RollingUpdate" and .spec.strategy.rollingUpdate.maxUnavailable == 0 and .spec.strategy.rollingUpdate.maxSurge == 1'
  assert_yaml "${deployment}" '.spec.template.spec.containers[] | select(.name == "epp") | .args | contains(["--ha-enable-leader-election=false", "--allow-experimental-plugins=true"])'
  assert_yaml "${output}" 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-epp") | .data."default-plugins.yaml" | from_yaml | (.dataLayer.crossReplica | sort_keys(..) | to_json) == ({"publishTimeout": "1s", "syncInterval": "200ms", "syncerPluginRef": "redis-syncer"} | sort_keys(..) | to_json)'
  assert_yaml "${output}" 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-epp") | .data."default-plugins.yaml" | from_yaml | .plugins[] | select(.type == "redis-syncer") | (.parameters | sort_keys(..) | to_json) == ({"address": "redis.example:6379", "coordinationTTL": "180s", "db": 0, "stateTTL": "2s"} | sort_keys(..) | to_json)'
  "${YQ}" -N 'select(.metadata.name == "sync-test-epp-leader-election" or .metadata.name == "sync-test-epp-leader-election-binding" or .kind == "StatefulSet" or .kind == "Secret")' "${output}" > "${TEMP_DIR}/unexpected.yaml"
  test ! -s "${TEMP_DIR}/unexpected.yaml"
  cp "${output}" "${TEMP_DIR}/redis.yaml"
  render "${sync[@]}" --set router.epp.crossReplica.p2p.protocolVersion=v3
  diff -u "${TEMP_DIR}/redis.yaml" "${output}"

  # Helm template omits NOTES.txt; render it through a temporary ConfigMap.
  notes_chart="${TEMP_DIR}/${chart}-notes"
  cp -R "${chart_path}" "${notes_chart}"
  {
    printf '{{- define "test.notes" -}}\n'
    cat "${chart_path}/templates/NOTES.txt"
    cat <<'EOF'
{{- end -}}
apiVersion: v1
kind: ConfigMap
metadata:
  name: test-notes
data:
  notes: {{ include "test.notes" . | quote }}
EOF
  } > "${notes_chart}/templates/test-notes.yaml"
  cat > "${notes_chart}/templates/test-scalar.yaml" <<'EOF'
{{- $decoded := fromYaml (printf "replicas: %s" (toString (.Values.router.epp.replicas | default 1))) -}}
{{- $values := dict -}}
{{- if kindIs "map" $decoded -}}{{- $values = $decoded -}}{{- end -}}
apiVersion: v1
kind: ConfigMap
metadata:
  name: test-scalar
data:
  decoded: {{ (index $values "replicas") | toJson }}
EOF

  # Helm cannot resolve the dependencies of custom EPP plugins.
  for values_file in "" "${SCRIPT_ROOT}/test/perf/config/router-configs/optimized-baseline.yaml"; do
    values=(--set router.epp.pluginsConfigFile=default-plugins.yaml)
    if [[ -n ${values_file} ]]; then
      values=(-f "${values_file}")
      # The profile configures a standalone release, and only that chart takes router.proxy.
      if [[ ${chart} == llm-d-router-gateway ]]; then values+=(--set router.proxy=null); fi
    fi
    render_notes "${values[@]}" "${sync[@]}"
    grep -Fq 'WARNING: Redis configuration alone does not enable shared in-flight load.' "${TEMP_DIR}/notes.txt"
    grep -Fq 'default and optimized-baseline profiles do not consume in-flight load' "${TEMP_DIR}/notes.txt"
    grep -Fq 'inflight-load-producer and approx-prefix-cache-producer to share in-flight load' "${TEMP_DIR}/notes.txt"
  done
  render_notes
  if grep -Fq 'WARNING: Redis configuration alone' "${TEMP_DIR}/notes.txt"; then
    echo 'Cross-replica warning emitted with synchronization disabled' >&2
    exit 1
  fi

  assert_no_rollout_notes() {
    if grep -Eq '^WARNING:|^NOTE: .*\.deploymentStrategy is ignored' "${TEMP_DIR}/notes.txt"; then
      echo "Unexpected rollout note in NOTES.txt for $*: $(cat "${TEMP_DIR}/notes.txt")" >&2
      exit 1
    fi
  }
  assert_rollout_warning() {
    local noun=$1
    grep -Fq "WARNING: ${noun} uses update strategy Recreate with multiple replicas (or autoscaling enabled)." "${TEMP_DIR}/notes.txt" || {
      echo "Missing Recreate warning for ${noun}" >&2
      exit 1
    }
    grep -Fq 'A pod-template rollout terminates all EPP pods before creating replacements, causing an outage during termination and startup; a scale-only change does not roll the pods; FailOpen bypasses EPP scheduling only where a proxy fallback is configured, otherwise no EPP can route requests.' "${TEMP_DIR}/notes.txt" || {
      echo "Missing outage warning for ${noun}" >&2
      exit 1
    }
    grep -Fq 'Switching HA mode or workload kind does not by itself guarantee uninterrupted service.' "${TEMP_DIR}/notes.txt" || {
      echo "Missing workload-switch warning for ${noun}" >&2
      exit 1
    }
    grep -Fq 'Helm shows NOTES only after a successful install or upgrade; helm template omits them and a timed-out upgrade may not display this warning.' "${TEMP_DIR}/notes.txt" || {
      echo "Missing NOTES visibility guidance for ${noun}" >&2
      exit 1
    }
    grep -Fq 'Confirm a Ready endpoint backed by a pod of the new revision and a successful request through it, not just lease ownership or an old Ready endpoint.' "${TEMP_DIR}/notes.txt" || {
      echo "Missing replacement readiness guidance for ${noun}" >&2
      exit 1
    }
    if grep -Eq '^NOTE: .*\.deploymentStrategy is ignored' "${TEMP_DIR}/notes.txt"; then
      echo "Unexpected rollout NOTE in NOTES.txt for ${noun}" >&2
      exit 1
    fi
  }
  assert_leader_wait_guidance() {
    local epp_path=$1
    local flag_paths='router.epp.flags.ha-enable-leader-election=true'
    if [[ ${epp_path} != router.epp ]]; then
      flag_paths="${epp_path}.flags.ha-enable-leader-election=true or router.epp.flags.ha-enable-leader-election=true"
    fi
    grep -Fq 'Leader-elected standbys stay NotReady, so the Deployment reports Available=False at steady state even while one leader is Ready, and helm --wait times out.' "${TEMP_DIR}/notes.txt" || {
      echo "Missing leader-elected helm wait note for ${epp_path}" >&2
      exit 1
    }
    grep -Fq "override ${epp_path}.deploymentStrategy to RollingUpdate with maxUnavailable: 100% and maxSurge: 0" "${TEMP_DIR}/notes.txt" || {
      echo "Missing leader-elected deploymentStrategy guidance for ${epp_path}" >&2
      exit 1
    }
    grep -Fq 'permits zero Ready replicas during the rollout, needs schedulable replacement capacity, and still carries a transition risk' "${TEMP_DIR}/notes.txt" || {
      echo "Missing zero-ready and transition risk guidance for ${epp_path}" >&2
      exit 1
    }
    grep -Fq 'maxSurge above 0 also needs surge capacity and cannot lead while the old leader holds the lease' "${TEMP_DIR}/notes.txt" || {
      echo "Missing surge capacity guidance for ${epp_path}" >&2
      exit 1
    }
    grep -Fq 'clear any explicit' "${TEMP_DIR}/notes.txt" || {
      echo "Missing Recreate override clearing guidance for ${epp_path}" >&2
      exit 1
    }
    grep -Fq "remove any conflicting ${flag_paths} setting" "${TEMP_DIR}/notes.txt" || {
      echo "Missing conflicting election flag guidance for ${epp_path}" >&2
      exit 1
    }
    grep -Fq 'With maxUnavailable: 100%, Helm 3 --wait can succeed before a replacement is Ready. Confirm a Ready endpoint backed by a pod of the new revision and a successful request through it, not just lease ownership or an old Ready endpoint.' "${TEMP_DIR}/notes.txt" || {
      echo "Missing Helm wait versus Ready leader guidance for ${epp_path}" >&2
      exit 1
    }
  }
  assert_rollout_warning_count() {
    local expected=$1
    local actual
    actual=$(grep -Ec '^WARNING: .* uses update strategy Recreate with multiple replicas \(or autoscaling enabled\)\.$' "${TEMP_DIR}/notes.txt" || true)
    if [[ ${actual} != "${expected}" ]]; then
      echo "Expected ${expected} rollout warnings in NOTES.txt, got ${actual}: $(cat "${TEMP_DIR}/notes.txt")" >&2
      exit 1
    fi
  }

  render --set router.epp.replicas=1
  assert_yaml "${deployment}" '.spec.replicas == 1 and .spec.strategy.type == "RollingUpdate" and .spec.strategy.rollingUpdate.maxUnavailable == 0 and .spec.strategy.rollingUpdate.maxSurge == 1'
  render_notes --set router.epp.replicas=1
  assert_no_rollout_notes "default replicas=1"

  render --set router.epp.replicas=1 --set router.epp.haMode=leader-elected
  assert_yaml "${deployment}" '.spec.replicas == 1 and .spec.strategy.type == "Recreate"'
  render_notes --set router.epp.replicas=1 --set router.epp.haMode=leader-elected
  assert_no_rollout_notes "replicas=1 haMode=leader-elected"

  render --set router.epp.replicas=1 --set router.epp.deploymentStrategy.type=Recreate
  assert_yaml "${deployment}" '.spec.replicas == 1 and .spec.strategy.type == "Recreate"'
  render_notes --set router.epp.replicas=1 --set router.epp.deploymentStrategy.type=Recreate
  assert_no_rollout_notes "replicas=1 explicit Recreate"

  render --set router.epp.haMode=leader-elected --set router.epp.replicas=3
  assert_yaml "${deployment}" '.spec.replicas == 3 and .spec.strategy.type == "Recreate"'
  render_notes --set router.epp.haMode=leader-elected --set router.epp.replicas=3
  assert_rollout_warning "The EPP Deployment"
  assert_leader_wait_guidance router.epp
  if [[ ${chart} == llm-d-router-gateway ]]; then
    grep -Fq 'router.epp.haMode: all-active or router.epp.haMode: gke-preferred-backends (with provider.name: gke; remove router.epp.replicas and size via provider.gke.preferredBackends.preferredReplicas and defaultReplicas)' "${TEMP_DIR}/notes.txt" || {
      echo "Missing supported gateway remediation in gateway NOTES.txt" >&2
      exit 1
    }
    if grep -Fq 'priority-routing' "${TEMP_DIR}/notes.txt"; then
      echo "Unexpected priority-routing remediation in gateway NOTES.txt" >&2
      exit 1
    fi
  else
    grep -Fq 'router.epp.haMode: all-active or router.epp.haMode: priority-routing (with router.proxy.mode: service and router.proxy.proxyType: envoy; remove router.epp.replicas and size via router.proxy.priorityRouting.primaryReplicas and standbyReplicas)' "${TEMP_DIR}/notes.txt" || {
      echo "Missing supported standalone remediation in standalone NOTES.txt" >&2
      exit 1
    }
    if grep -Fq 'gke-preferred-backends' "${TEMP_DIR}/notes.txt"; then
      echo "Unexpected gke-preferred-backends remediation in standalone NOTES.txt" >&2
      exit 1
    fi
  fi

  render --set router.epp.replicas=2 --set router.epp.haMode=leader-elected --set router.epp.deploymentStrategy.type=Recreate
  assert_yaml "${deployment}" '.spec.replicas == 2 and .spec.strategy.type == "Recreate"'
  render_notes --set router.epp.replicas=2 --set router.epp.haMode=leader-elected --set router.epp.deploymentStrategy.type=Recreate
  assert_rollout_warning "The EPP Deployment"
  assert_leader_wait_guidance router.epp

  render --set router.epp.haMode=leader-elected --set router.epp.replicas=2 --set router.epp.deploymentStrategy.rollingUpdate.maxUnavailable=1
  assert_yaml "${deployment}" '.spec.replicas == 2 and (.spec.strategy.type // "RollingUpdate") == "RollingUpdate"'
  render_notes --set router.epp.haMode=leader-elected --set router.epp.replicas=2 --set router.epp.deploymentStrategy.rollingUpdate.maxUnavailable=1
  assert_no_rollout_notes "deploymentStrategy without type"

  for raw_case in 08:8 2e0:2 0.2e1:2 010:8 +2:2 0x10:16; do
    replicas_raw=${raw_case%%:*}
    replicas_effective=${raw_case##*:}
    render --set router.epp.haMode=leader-elected --set-string "router.epp.replicas=${replicas_raw}"
    grep -Fq "  replicas: ${replicas_raw}" "${output}" || {
      echo "Expected raw replicas line for ${replicas_raw}" >&2
      exit 1
    }
    assert_yaml "${deployment}" '.spec.strategy.type == "Recreate"'
    render_decoded_replicas --set router.epp.haMode=leader-elected --set-string "router.epp.replicas=${replicas_raw}"
    grep -Fxq "${replicas_effective}" "${TEMP_DIR}/decoded.txt" || {
      echo "Expected decoded replicas ${replicas_effective} for ${replicas_raw}, got $(cat "${TEMP_DIR}/decoded.txt")" >&2
      exit 1
    }
    render_notes --set router.epp.haMode=leader-elected --set-string "router.epp.replicas=${replicas_raw}"
    assert_rollout_warning "The EPP Deployment"
    assert_rollout_warning_count 1
    assert_leader_wait_guidance router.epp

    render --set router.epp.haMode=all-active --set router.epp.deploymentStrategy.type=Recreate --set-string "router.epp.replicas=${replicas_raw}"
    grep -Fq "  replicas: ${replicas_raw}" "${output}" || {
      echo "Expected raw replicas line for explicit Recreate ${replicas_raw}" >&2
      exit 1
    }
    assert_yaml "${deployment}" '.spec.strategy.type == "Recreate"'
    render_decoded_replicas --set router.epp.haMode=all-active --set router.epp.deploymentStrategy.type=Recreate --set-string "router.epp.replicas=${replicas_raw}"
    grep -Fxq "${replicas_effective}" "${TEMP_DIR}/decoded.txt" || {
      echo "Expected decoded replicas ${replicas_effective} for explicit Recreate ${replicas_raw}, got $(cat "${TEMP_DIR}/decoded.txt")" >&2
      exit 1
    }
    render_notes --set router.epp.haMode=all-active --set router.epp.deploymentStrategy.type=Recreate --set-string "router.epp.replicas=${replicas_raw}"
    assert_rollout_warning "The EPP Deployment"
    assert_rollout_warning_count 1
  done

  render --set router.epp.haMode=leader-elected --set router.epp.replicas=0
  assert_yaml "${deployment}" '.spec.replicas == 1 and .spec.strategy.type == "Recreate"'
  render_decoded_replicas --set router.epp.haMode=leader-elected --set router.epp.replicas=0
  grep -Fxq '1' "${TEMP_DIR}/decoded.txt"
  render_notes --set router.epp.haMode=leader-elected --set router.epp.replicas=0
  assert_no_rollout_notes "numeric zero replicas"
  assert_rollout_warning_count 0
  render --set router.epp.haMode=all-active --set router.epp.deploymentStrategy.type=Recreate --set router.epp.replicas=0
  assert_yaml "${deployment}" '.spec.replicas == 1 and .spec.strategy.type == "Recreate"'
  render_notes --set router.epp.haMode=all-active --set router.epp.deploymentStrategy.type=Recreate --set router.epp.replicas=0
  assert_no_rollout_notes "numeric zero explicit Recreate"

  render --set router.epp.haMode=leader-elected --set-string router.epp.replicas=0
  assert_yaml "${deployment}" '.spec.replicas == 0 and .spec.strategy.type == "Recreate"'
  render_decoded_replicas --set router.epp.haMode=leader-elected --set-string router.epp.replicas=0
  grep -Fxq '0' "${TEMP_DIR}/decoded.txt"
  render_notes --set router.epp.haMode=leader-elected --set-string router.epp.replicas=0
  assert_no_rollout_notes "string zero replicas"
  assert_rollout_warning_count 0
  render --set router.epp.haMode=all-active --set router.epp.deploymentStrategy.type=Recreate --set-string router.epp.replicas=0
  assert_yaml "${deployment}" '.spec.replicas == 0 and .spec.strategy.type == "Recreate"'
  render_notes --set router.epp.haMode=all-active --set router.epp.deploymentStrategy.type=Recreate --set-string router.epp.replicas=0
  assert_no_rollout_notes "string zero explicit Recreate"

  render --set router.epp.haMode=leader-elected --set router.epp.replicas=1
  assert_yaml "${deployment}" '.spec.replicas == 1 and .spec.strategy.type == "Recreate"'
  render_decoded_replicas --set router.epp.haMode=leader-elected --set router.epp.replicas=1
  grep -Fxq '1' "${TEMP_DIR}/decoded.txt"
  render_notes --set router.epp.haMode=leader-elected --set router.epp.replicas=1
  assert_no_rollout_notes "leader-elected singleton"
  render --set router.epp.haMode=all-active --set router.epp.deploymentStrategy.type=Recreate --set router.epp.replicas=1
  assert_yaml "${deployment}" '.spec.replicas == 1 and .spec.strategy.type == "Recreate"'
  render_notes --set router.epp.haMode=all-active --set router.epp.deploymentStrategy.type=Recreate --set router.epp.replicas=1
  assert_no_rollout_notes "explicit Recreate singleton"

  render --set router.epp.haMode=leader-elected --set-string router.epp.replicas=1e999
  grep -Fq '  replicas: 1e999' "${output}"
  render_decoded_replicas --set router.epp.haMode=leader-elected --set-string router.epp.replicas=1e999
  grep -Fxq '1e999' "${TEMP_DIR}/decoded.txt"
  render_notes --set router.epp.haMode=leader-elected --set-string router.epp.replicas=1e999
  assert_no_rollout_notes "overflow leader-elected"
  assert_rollout_warning_count 0
  render --set router.epp.haMode=all-active --set router.epp.deploymentStrategy.type=Recreate --set-string router.epp.replicas=1e999
  render_notes --set router.epp.haMode=all-active --set router.epp.deploymentStrategy.type=Recreate --set-string router.epp.replicas=1e999
  assert_no_rollout_notes "overflow explicit Recreate"

  render --set router.epp.replicas=3 --set router.epp.haMode=all-active
  assert_yaml "${deployment}" '.spec.replicas == 3 and .spec.strategy.type == "RollingUpdate" and .spec.strategy.rollingUpdate.maxUnavailable == 0 and .spec.strategy.rollingUpdate.maxSurge == 1'
  render_notes --set router.epp.replicas=3 --set router.epp.haMode=all-active
  assert_no_rollout_notes "all-active replicas=3"

  render --set router.epp.replicas=3 --set router.epp.haMode=all-active --set router.epp.deploymentStrategy.type=Recreate
  assert_yaml "${deployment}" '.spec.replicas == 3 and .spec.strategy.type == "Recreate"'
  render_notes --set router.epp.replicas=3 --set router.epp.haMode=all-active --set router.epp.deploymentStrategy.type=Recreate
  assert_rollout_warning "The EPP Deployment"
  grep -Fq 'For zero-downtime upgrades, remove the explicit or inherited Recreate override or set router.epp.deploymentStrategy to RollingUpdate with maxUnavailable: 0 and maxSurge: 1; maxSurge needs schedulable capacity, and switching to all-active also requires removing any conflicting router.epp.flags.ha-enable-leader-election=true setting.' "${TEMP_DIR}/notes.txt" || {
    echo "Missing explicit Recreate remediation in NOTES.txt" >&2
    exit 1
  }
  if grep -Fq 'Leader-elected standbys' "${TEMP_DIR}/notes.txt"; then
    echo "Unexpected leader-elected guidance in all-active explicit Recreate NOTES.txt" >&2
    exit 1
  fi

  render_notes "${sync[@]}" --set router.epp.deploymentStrategy.type=Recreate
  grep -Eq '^WARNING: Redis configuration alone does not enable shared in-flight load\.$' "${TEMP_DIR}/notes.txt" || {
    echo "Missing Redis warning line in combined NOTES.txt" >&2
    exit 1
  }
  grep -Fq 'WARNING: The EPP Deployment uses update strategy Recreate with multiple replicas (or autoscaling enabled).' "${TEMP_DIR}/notes.txt" || {
    echo "Missing Recreate warning line in combined NOTES.txt" >&2
    exit 1
  }
  grep -Fq 'A pod-template rollout terminates all EPP pods before creating replacements, causing an outage during termination and startup; a scale-only change does not roll the pods; FailOpen bypasses EPP scheduling only where a proxy fallback is configured, otherwise no EPP can route requests.' "${TEMP_DIR}/notes.txt" || {
    echo "Missing outage warning line in combined NOTES.txt" >&2
    exit 1
  }
  if grep -Fq 'Leader-elected standbys' "${TEMP_DIR}/notes.txt" || grep -Fq 'use router.epp.haMode: all-active' "${TEMP_DIR}/notes.txt"; then
    echo "Unexpected leader-elected guidance in combined active-active NOTES.txt" >&2
    exit 1
  fi

  render --set router.epp.haMode=all-active --set router.epp.autoscaling.enabled=true --set router.epp.deploymentStrategy.type=Recreate
  assert_yaml "${deployment}" '.spec.strategy.type == "Recreate"'
  render_notes --set router.epp.haMode=all-active --set router.epp.autoscaling.enabled=true --set router.epp.deploymentStrategy.type=Recreate
  assert_rollout_warning "The EPP Deployment"
  assert_rollout_warning_count 1

  for ignored_replicas in -1 unused 1.5 08 2e0 1e999; do
    render --set router.epp.haMode=all-active --set router.epp.autoscaling.enabled=true --set-string "router.epp.replicas=${ignored_replicas}"
    assert_yaml "${deployment}" 'has("spec") and (.spec | has("replicas") | not)'
    assert_yaml "${output}" 'select(.kind == "HorizontalPodAutoscaler") | .spec.minReplicas == 1 and .spec.maxReplicas == 5'
    render_notes --set router.epp.haMode=all-active --set router.epp.autoscaling.enabled=true --set-string "router.epp.replicas=${ignored_replicas}"
    assert_no_rollout_notes "HPA ignored replicas=${ignored_replicas}"
    assert_rollout_warning_count 0
    render_notes --set router.epp.haMode=all-active --set router.epp.autoscaling.enabled=true --set router.epp.deploymentStrategy.type=Recreate --set-string "router.epp.replicas=${ignored_replicas}"
    assert_rollout_warning "The EPP Deployment"
    assert_rollout_warning_count 1
  done

  if [[ ${chart} == llm-d-router-gateway ]]; then
    sts_args=(--set provider.name=gke --set router.epp.haMode=gke-preferred-backends)
    sts_mode_name=gke-preferred-backends
  else
    sts_args=(--set router.inferencePool.create=false --set router.proxy.mode=service --set router.epp.haMode=priority-routing)
    sts_mode_name=priority-routing
  fi
  render "${sts_args[@]}"
  assert_yaml "${output}" 'select(.kind == "StatefulSet" and .metadata.name == "sync-test-epp") | .spec.replicas == 2 and (has("spec") and (.spec | has("strategy") | not) and (.spec | has("updateStrategy") | not))'
  render_notes "${sts_args[@]}"
  assert_no_rollout_notes "statefulset default"
  render "${sts_args[@]}" --set router.epp.deploymentStrategy.type=Recreate
  assert_yaml "${output}" 'select(.kind == "StatefulSet" and .metadata.name == "sync-test-epp") | .spec.replicas == 2 and (has("spec") and (.spec | has("strategy") | not) and (.spec | has("updateStrategy") | not))'
  render_notes "${sts_args[@]}" --set router.epp.deploymentStrategy.type=Recreate
  if grep -Eq '^WARNING:' "${TEMP_DIR}/notes.txt"; then
    echo "Unexpected warning in NOTES.txt for statefulset explicit Recreate" >&2
    exit 1
  fi
  grep -Fq "NOTE: router.epp.deploymentStrategy is ignored because EPP is rendered as a StatefulSet (router.epp.haMode ${sts_mode_name}), which uses Kubernetes' default highest-ordinal-first RollingUpdate." "${TEMP_DIR}/notes.txt" || {
    echo "Missing ignored deploymentStrategy NOTE in NOTES.txt for statefulset" >&2
    exit 1
  }

  recipe_extra=()
  if [[ ${chart} == llm-d-router-standalone ]]; then
    recipe_extra=(--set router.inferencePool.create=false)
  fi
  for recipe in mode1-hot-standby-leader-elected.yaml mode2-hot-standby-leader-elected-p2p.yaml; do
    recipe_path="${SCRIPT_ROOT}/config/charts/examples/ha/${recipe}"
    render -f "${recipe_path}" ${recipe_extra[@]+"${recipe_extra[@]}"}
    assert_yaml "${deployment}" '.spec.replicas == 2 and .spec.strategy.type == "RollingUpdate" and .spec.strategy.rollingUpdate.maxUnavailable == "100%" and .spec.strategy.rollingUpdate.maxSurge == 0'
    render_notes -f "${recipe_path}" ${recipe_extra[@]+"${recipe_extra[@]}"}
    assert_no_rollout_notes "${recipe}"
  done

  if [[ ${chart} == llm-d-router-standalone ]]; then
    per_role_args=(
      --set router.inferencePool.create=false
      --set router.proxy.mode=service
      --set router.proxy.failOpen=false
      --set router.coordinator.enabled=true
      --set router.epp.flags.allow-experimental-plugins=true
      --set router.callerAuth.secretName=caller-auth
      --set router.coordinator.eppTopology=perRole
    )
    render "${per_role_args[@]}" \
      --set router.epp.haMode=all-active \
      --set router.coordinator.roles.decode.epp.haMode=leader-elected \
      --set router.coordinator.roles.decode.epp.replicas=3
    assert_yaml "${output}" 'select(.kind == "Deployment" and .metadata.name == "sync-test-decode-epp") | .spec.replicas == 3 and .spec.strategy.type == "Recreate"'
    assert_yaml "${output}" 'select(.kind == "Deployment" and .metadata.name == "sync-test-prefill-epp") | .spec.replicas == 1 and .spec.strategy.type == "RollingUpdate"'
    render_notes "${per_role_args[@]}" \
      --set router.epp.haMode=all-active \
      --set router.coordinator.roles.decode.epp.haMode=leader-elected \
      --set router.coordinator.roles.decode.epp.replicas=3
    assert_rollout_warning "The decode EPP Deployment"
    grep -Fq 'For zero-downtime upgrades, use router.coordinator.roles.decode.epp.haMode: all-active;' "${TEMP_DIR}/notes.txt" || {
      echo "Missing decode role haMode remediation in NOTES.txt" >&2
      exit 1
    }
    assert_leader_wait_guidance router.coordinator.roles.decode.epp
    if grep -Fq 'WARNING: The prefill EPP Deployment' "${TEMP_DIR}/notes.txt" || grep -Fq 'WARNING: The EPP Deployment' "${TEMP_DIR}/notes.txt"; then
      echo "Unexpected prefill or generic Recreate warning in decode perRole NOTES.txt" >&2
      exit 1
    fi
    if grep -Fq 'priority-routing' "${TEMP_DIR}/notes.txt" || grep -Fq 'gke-preferred-backends' "${TEMP_DIR}/notes.txt"; then
      echo "Unexpected StatefulSet mode remediation in perRole NOTES.txt" >&2
      exit 1
    fi

    render "${per_role_args[@]}" \
      --set router.epp.haMode=all-active \
      --set router.coordinator.roles.prefill.epp.haMode=leader-elected \
      --set router.coordinator.roles.prefill.epp.replicas=2
    assert_yaml "${output}" 'select(.kind == "Deployment" and .metadata.name == "sync-test-prefill-epp") | .spec.replicas == 2 and .spec.strategy.type == "Recreate"'
    assert_yaml "${output}" 'select(.kind == "Deployment" and .metadata.name == "sync-test-decode-epp") | .spec.replicas == 1 and .spec.strategy.type == "RollingUpdate"'
    render_notes "${per_role_args[@]}" \
      --set router.epp.haMode=all-active \
      --set router.coordinator.roles.prefill.epp.haMode=leader-elected \
      --set router.coordinator.roles.prefill.epp.replicas=2
    assert_rollout_warning "The prefill EPP Deployment"
    grep -Fq 'For zero-downtime upgrades, use router.coordinator.roles.prefill.epp.haMode: all-active;' "${TEMP_DIR}/notes.txt" || {
      echo "Missing prefill role haMode remediation in NOTES.txt" >&2
      exit 1
    }
    assert_leader_wait_guidance router.coordinator.roles.prefill.epp
    if grep -Fq 'WARNING: The decode EPP Deployment' "${TEMP_DIR}/notes.txt" || grep -Fq 'WARNING: The EPP Deployment' "${TEMP_DIR}/notes.txt"; then
      echo "Unexpected decode or generic Recreate warning in prefill perRole NOTES.txt" >&2
      exit 1
    fi

    render_notes "${per_role_args[@]}" \
      --set router.epp.haMode=all-active \
      --set router.coordinator.roles.prefill.epp.haMode=leader-elected \
      --set router.coordinator.roles.prefill.epp.replicas=2 \
      --set router.coordinator.roles.prefill.epp.flags.ha-enable-leader-election=true
    assert_rollout_warning "The prefill EPP Deployment"
    assert_rollout_warning_count 1
    assert_leader_wait_guidance router.coordinator.roles.prefill.epp

    render_notes "${per_role_args[@]}" \
      --set router.epp.haMode=all-active \
      --set router.coordinator.roles.prefill.epp.haMode=leader-elected \
      --set router.coordinator.roles.prefill.epp.replicas=2 \
      --set router.coordinator.roles.decode.epp.haMode=leader-elected \
      --set router.coordinator.roles.decode.epp.replicas=3
    assert_rollout_warning "The prefill EPP Deployment"
    assert_rollout_warning "The decode EPP Deployment"
    assert_rollout_warning_count 2

    render_notes "${per_role_args[@]}" \
      --set router.epp.haMode=all-active \
      --set router.coordinator.roles.decode.epp.replicas=3 \
      --set router.coordinator.roles.decode.epp.deploymentStrategy.type=Recreate
    assert_rollout_warning "The decode EPP Deployment"
    assert_rollout_warning_count 1
    grep -Fq 'For zero-downtime upgrades, remove the explicit or inherited Recreate override or set router.coordinator.roles.decode.epp.deploymentStrategy to RollingUpdate with maxUnavailable: 0 and maxSurge: 1' "${TEMP_DIR}/notes.txt" || {
      echo "Missing decode role deploymentStrategy remediation for all-active Recreate in NOTES.txt" >&2
      exit 1
    }
    if grep -Fq 'Leader-elected standbys' "${TEMP_DIR}/notes.txt" || grep -Fq 'WARNING: The prefill EPP Deployment' "${TEMP_DIR}/notes.txt"; then
      echo "Unexpected leader-elected or prefill guidance in decode all-active Recreate NOTES.txt" >&2
      exit 1
    fi

    render "${per_role_args[@]}" \
      --set router.epp.haMode=all-active \
      --set router.epp.replicas=2 \
      --set router.epp.deploymentStrategy.type=Recreate
    assert_yaml "${output}" 'select(.kind == "Deployment" and .metadata.name == "sync-test-prefill-epp") | .spec.replicas == 2 and .spec.strategy.type == "Recreate"'
    assert_yaml "${output}" 'select(.kind == "Deployment" and .metadata.name == "sync-test-decode-epp") | .spec.replicas == 2 and .spec.strategy.type == "Recreate"'
    render_notes "${per_role_args[@]}" \
      --set router.epp.haMode=all-active \
      --set router.epp.replicas=2 \
      --set router.epp.deploymentStrategy.type=Recreate
    assert_rollout_warning "The prefill EPP Deployment"
    assert_rollout_warning "The decode EPP Deployment"
    assert_rollout_warning_count 2
    grep -Fq 'set router.coordinator.roles.prefill.epp.deploymentStrategy to RollingUpdate with maxUnavailable: 0 and maxSurge: 1' "${TEMP_DIR}/notes.txt" || {
      echo "Missing inherited prefill deploymentStrategy remediation in NOTES.txt" >&2
      exit 1
    }
    grep -Fq 'set router.coordinator.roles.decode.epp.deploymentStrategy to RollingUpdate with maxUnavailable: 0 and maxSurge: 1' "${TEMP_DIR}/notes.txt" || {
      echo "Missing inherited decode deploymentStrategy remediation in NOTES.txt" >&2
      exit 1
    }

    render "${per_role_args[@]}" \
      --set router.epp.haMode=leader-elected \
      --set router.epp.replicas=3 \
      --set router.coordinator.roles.prefill.epp.haMode=all-active \
      --set router.coordinator.roles.decode.epp.haMode=all-active
    assert_yaml "${output}" 'select(.kind == "Deployment" and .metadata.name == "sync-test-prefill-epp") | .spec.replicas == 3 and .spec.strategy.type == "RollingUpdate"'
    assert_yaml "${output}" 'select(.kind == "Deployment" and .metadata.name == "sync-test-decode-epp") | .spec.replicas == 3 and .spec.strategy.type == "RollingUpdate"'
    render_notes "${per_role_args[@]}" \
      --set router.epp.haMode=leader-elected \
      --set router.epp.replicas=3 \
      --set router.coordinator.roles.prefill.epp.haMode=all-active \
      --set router.coordinator.roles.decode.epp.haMode=all-active
    assert_no_rollout_notes "perRole all-active override"
    assert_rollout_warning_count 0
  fi

  if [[ ${chart} == llm-d-router-gateway ]]; then
    gateway_per_role_args=(
      --set router.coordinator.enabled=true
      --set router.callerAuth.secretName=caller-auth
      --set router.epp.flags.allow-experimental-plugins=true
      --set router.coordinator.eppTopology=perRole
      --set router.coordinator.config.gateway.address=http://my-gateway
      --set router.inferencePool.failureMode=FailClose
    )
    if grep -Fq 'llm-d-router.forEachEPP' "${chart_path}/templates/epp.yaml"; then
      render "${gateway_per_role_args[@]}" \
        --set router.epp.haMode=all-active \
        --set router.coordinator.roles.prefill.epp.haMode=leader-elected \
        --set router.coordinator.roles.prefill.epp.replicas=2
      assert_yaml "${output}" 'select(.kind == "Deployment" and .metadata.name == "sync-test-prefill-epp") | .spec.replicas == 2 and .spec.strategy.type == "Recreate"'
      assert_yaml "${output}" 'select(.kind == "Deployment" and .metadata.name == "sync-test-decode-epp") | .spec.replicas == 1 and .spec.strategy.type == "RollingUpdate"'
      render_notes "${gateway_per_role_args[@]}" \
        --set router.epp.haMode=all-active \
        --set router.coordinator.roles.prefill.epp.haMode=leader-elected \
        --set router.coordinator.roles.prefill.epp.replicas=2
      assert_rollout_warning "The prefill EPP Deployment"
      assert_rollout_warning_count 1
      assert_leader_wait_guidance router.coordinator.roles.prefill.epp
      grep -Fq 'For zero-downtime upgrades, use router.coordinator.roles.prefill.epp.haMode: all-active;' "${TEMP_DIR}/notes.txt" || {
        echo "Missing gateway prefill role haMode remediation in NOTES.txt" >&2
        exit 1
      }
      if grep -Fq 'WARNING: The decode EPP Deployment' "${TEMP_DIR}/notes.txt" || grep -Fq 'WARNING: The EPP Deployment' "${TEMP_DIR}/notes.txt"; then
        echo "Unexpected decode or generic Recreate warning in gateway prefill perRole NOTES.txt" >&2
        exit 1
      fi
      if grep -Fq 'priority-routing' "${TEMP_DIR}/notes.txt" || grep -Fq 'gke-preferred-backends' "${TEMP_DIR}/notes.txt"; then
        echo "Unsupported gateway perRole remediation in NOTES.txt" >&2
        exit 1
      fi

      render "${gateway_per_role_args[@]}" \
        --set router.epp.haMode=leader-elected \
        --set router.epp.replicas=2 \
        --set router.coordinator.roles.prefill.epp.haMode=all-active \
        --set router.coordinator.roles.decode.epp.haMode=all-active
      assert_yaml "${output}" 'select(.kind == "Deployment" and .metadata.name == "sync-test-prefill-epp") | .spec.replicas == 2 and .spec.strategy.type == "RollingUpdate"'
      assert_yaml "${output}" 'select(.kind == "Deployment" and .metadata.name == "sync-test-decode-epp") | .spec.replicas == 2 and .spec.strategy.type == "RollingUpdate"'
      render_notes "${gateway_per_role_args[@]}" \
        --set router.epp.haMode=leader-elected \
        --set router.epp.replicas=2 \
        --set router.coordinator.roles.prefill.epp.haMode=all-active \
        --set router.coordinator.roles.decode.epp.haMode=all-active
      assert_no_rollout_notes "gateway perRole root leader-elected overridden by roles"
      assert_rollout_warning_count 0
      if grep -Fq 'Leader-elected standbys' "${TEMP_DIR}/notes.txt" || grep -Fq 'gke-preferred-backends' "${TEMP_DIR}/notes.txt"; then
        echo "Unexpected generic or GKE remediation in gateway perRole override NOTES.txt" >&2
        exit 1
      fi

      render "${gateway_per_role_args[@]}" \
        --set router.epp.haMode=all-active \
        --set router.epp.replicas=2 \
        --set router.epp.deploymentStrategy.type=Recreate
      assert_yaml "${output}" 'select(.kind == "Deployment" and .metadata.name == "sync-test-prefill-epp") | .spec.replicas == 2 and .spec.strategy.type == "Recreate"'
      assert_yaml "${output}" 'select(.kind == "Deployment" and .metadata.name == "sync-test-decode-epp") | .spec.replicas == 2 and .spec.strategy.type == "Recreate"'
      render_notes "${gateway_per_role_args[@]}" \
        --set router.epp.haMode=all-active \
        --set router.epp.replicas=2 \
        --set router.epp.deploymentStrategy.type=Recreate
      assert_rollout_warning "The prefill EPP Deployment"
      assert_rollout_warning "The decode EPP Deployment"
      assert_rollout_warning_count 2
      if grep -Fq 'WARNING: The EPP Deployment' "${TEMP_DIR}/notes.txt"; then
        echo "Unexpected generic Recreate warning in gateway inherited Recreate NOTES.txt" >&2
        exit 1
      fi
      grep -Fq 'For zero-downtime upgrades, remove the explicit or inherited Recreate override or set router.coordinator.roles.prefill.epp.deploymentStrategy to RollingUpdate with maxUnavailable: 0 and maxSurge: 1' "${TEMP_DIR}/notes.txt" || {
        echo "Missing gateway inherited prefill deploymentStrategy remediation in NOTES.txt" >&2
        exit 1
      }
      if grep -Fq 'Leader-elected standbys' "${TEMP_DIR}/notes.txt"; then
        echo "Unexpected leader-elected guidance in gateway inherited Recreate NOTES.txt" >&2
        exit 1
      fi

      render "${gateway_per_role_args[@]}" \
        --set router.epp.haMode=all-active \
        --set router.coordinator.roles.prefill.epp.autoscaling.enabled=true \
        --set-string router.coordinator.roles.prefill.epp.replicas=unused
      assert_yaml "${output}" 'select(.kind == "Deployment" and .metadata.name == "sync-test-prefill-epp") | has("spec") and (.spec | has("replicas") | not) and .spec.strategy.type == "RollingUpdate"'
      assert_yaml "${output}" 'select(.kind == "HorizontalPodAutoscaler" and .metadata.name == "sync-test-prefill-epp") | .spec.scaleTargetRef.name == "sync-test-prefill-epp"'
      render_notes "${gateway_per_role_args[@]}" \
        --set router.epp.haMode=all-active \
        --set router.coordinator.roles.prefill.epp.autoscaling.enabled=true \
        --set-string router.coordinator.roles.prefill.epp.replicas=unused
      assert_no_rollout_notes "gateway perRole role HPA rolling"
      assert_rollout_warning_count 0
      render_notes "${gateway_per_role_args[@]}" \
        --set router.epp.haMode=all-active \
        --set router.coordinator.roles.prefill.epp.autoscaling.enabled=true \
        --set-string router.coordinator.roles.prefill.epp.replicas=unused \
        --set router.coordinator.roles.prefill.epp.deploymentStrategy.type=Recreate
      assert_rollout_warning "The prefill EPP Deployment"
      assert_rollout_warning_count 1
      grep -Fq 'For zero-downtime upgrades, remove the explicit or inherited Recreate override or set router.coordinator.roles.prefill.epp.deploymentStrategy to RollingUpdate with maxUnavailable: 0 and maxSurge: 1' "${TEMP_DIR}/notes.txt" || {
        echo "Missing gateway role HPA prefill deploymentStrategy remediation in NOTES.txt" >&2
        exit 1
      }
      if grep -Fq 'WARNING: The decode EPP Deployment' "${TEMP_DIR}/notes.txt"; then
        echo "Unexpected decode warning in gateway role HPA NOTES.txt" >&2
        exit 1
      fi
    fi
  fi
  render "${sync[@]}" --set router.epp.autoscaling.enabled=true --set router.epp.autoscaling.minReplicas=2 --set router.epp.autoscaling.maxReplicas=7
  assert_yaml "${deployment}" 'has("spec") and (.spec | has("replicas") | not)'
  assert_yaml "${output}" 'select(.kind == "HorizontalPodAutoscaler") | .spec.minReplicas == 2 and .spec.maxReplicas == 7 and .spec.scaleTargetRef.name == "sync-test-epp"'
  render "${sync[@]}" --set router.epp.deploymentStrategy.type=Recreate
  assert_yaml "${deployment}" '(.spec.strategy | sort_keys(..) | to_json) == ({"type": "Recreate"} | sort_keys(..) | to_json)'

  # Only the selected configuration gains a syncer; its routing profile is preserved.
  for source in builtin structured raw; do
    for filename in default-plugins.yaml payload-agnostic.yaml custom.yaml; do
      if [[ ${source} == builtin && ${filename} == custom.yaml ]]; then continue; fi
      values=(--set "router.epp.pluginsConfigFile=${filename}")
      if [[ ${source} != builtin ]]; then
        "${YQ}" '.router.epp.pluginsConfig.plugins += [{"type": "metrics-data-source"}, {"type": "core-metrics-extractor"}] | .router.epp.pluginsConfig.dataLayer = {"injectDefaults": false, "sources": [{"pluginRef": "metrics-data-source", "extractors": [{"pluginRef": "core-metrics-extractor"}]}]} | del(.router.epp.pluginsCustomConfig)' \
          "${SCRIPT_ROOT}/hack/testdata/plugins-config-base.yaml" > "${TEMP_DIR}/values.yaml"
        if [[ ${source} == raw ]]; then
          CONFIG_FILE="${filename}" "${YQ}" -i '.router.epp.pluginsCustomConfig[strenv(CONFIG_FILE)] = (.router.epp.pluginsConfig | to_yaml) | del(.router.epp.pluginsConfig)' "${TEMP_DIR}/values.yaml"
        fi
        values=(-f "${TEMP_DIR}/values.yaml" "${values[@]}")
      fi
      render "${values[@]}"
      CONFIG_FILE="${filename}" "${YQ}" -o=json 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-epp") | .data | del(.[strenv(CONFIG_FILE)]) | sort_keys(..)' "${output}" > "${TEMP_DIR}/other-before.json"
      CONFIG_FILE="${filename}" "${YQ}" 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-epp") | .data[strenv(CONFIG_FILE)] | from_yaml' "${output}" > "${TEMP_DIR}/before.yaml"
      render "${values[@]}" "${sync[@]}" \
        --set router.epp.crossReplica.redis.db=4 \
        --set router.epp.crossReplica.redis.stateTTL=5s \
        --set router.epp.crossReplica.redis.coordinationTTL=60s \
        --set router.epp.crossReplica.syncInterval=100ms \
        --set router.epp.crossReplica.publishTimeout=500ms \
        --set router.epp.crossReplica.redis.passwordSecretRef.name=redis-auth \
        --set router.epp.crossReplica.redis.passwordSecretRef.key=password
      CONFIG_FILE="${filename}" "${YQ}" 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-epp") | .data[strenv(CONFIG_FILE)] | from_yaml' "${output}" > "${config}"
      CONFIG_FILE="${filename}" "${YQ}" -o=json 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-epp") | .data | del(.[strenv(CONFIG_FILE)]) | sort_keys(..)' "${output}" > "${TEMP_DIR}/other-after.json"
      diff -u "${TEMP_DIR}/other-before.json" "${TEMP_DIR}/other-after.json"
      assert_yaml "${config}" '(.dataLayer.crossReplica | sort_keys(..) | to_json) == ({"publishTimeout": "500ms", "syncInterval": "100ms", "syncerPluginRef": "redis-syncer"} | sort_keys(..) | to_json)'
      assert_yaml "${config}" '[.plugins[] | select(.type == "redis-syncer")] | length == 1'
      assert_yaml "${config}" '.plugins[] | select(.type == "redis-syncer") | (.parameters | sort_keys(..) | to_json) == ({"address": "redis.example:6379", "coordinationTTL": "60s", "db": 4, "passwordEnv": "EPP_REDIS_PASSWORD", "stateTTL": "5s"} | sort_keys(..) | to_json)'
      assert_yaml "${deployment}" '.spec.template.spec.containers[] | select(.name == "epp") | .env[] | select(.name == "EPP_REDIS_PASSWORD") | (.valueFrom.secretKeyRef | sort_keys(..) | to_json) == ({"key": "password", "name": "redis-auth"} | sort_keys(..) | to_json)'
      # Compare all original fields, allowing the generated dataLayer container.
      "${YQ}" -o=json 'del(.dataLayer.crossReplica) | .plugins |= map(select(.type != "redis-syncer")) | sort_keys(..)' "${config}" > "${TEMP_DIR}/after.yaml"
      "${YQ}" -o=json '.dataLayer = (.dataLayer // {}) | sort_keys(..)' "${TEMP_DIR}/before.yaml" > "${TEMP_DIR}/expected.yaml"
      diff -u "${TEMP_DIR}/expected.yaml" "${TEMP_DIR}/after.yaml"
    done
  done

  render --set router.epp.haMode=all-active --set router.epp.replicas=3
  assert_yaml "${deployment}" '.spec.template.spec.containers[] | select(.name == "epp") | .args | contains(["--ha-enable-leader-election=false"])'
  render --set router.epp.haMode=leader-elected
  assert_yaml "${output}" 'select(.metadata.name == "sync-test-epp-leader-election") | .kind == "Role"'

  assert_rejected 'router.epp.haMode must be' --set router.epp.haMode=invalid
  assert_rejected 'contradicts router.epp.haMode=all-active' "${sync[@]}" --set router.epp.haMode=all-active --set router.epp.flags.ha-enable-leader-election=true
  assert_rejected 'contradicts router.epp.haMode=leader-elected' "${sync[@]}" --set router.epp.haMode=leader-elected --set router.epp.flags.ha-enable-leader-election=false
  assert_rejected 'cannot be combined with router.epp.autoscaling.enabled=true' --set router.epp.haMode=leader-elected --set router.epp.autoscaling.enabled=true
  assert_rejected 'requires allow-experimental-plugins' "${sync[@]}" --set router.epp.flags.allow-experimental-plugins=false
  assert_rejected 'redis.address is required' --set router.epp.haMode=all-active --set router.epp.crossReplica.enabled=true
  assert_rejected 'passwordSecretRef requires name and key' "${sync[@]}" --set router.epp.crossReplica.redis.passwordSecretRef.name=redis-auth
  assert_rejected 'plaintext password' "${sync[@]}" --set router.epp.crossReplica.redis.password=never-inline
  assert_rejected 'reserved' "${sync[@]}" --set router.epp.crossReplica.redis.passwordSecretRef.name=redis-auth --set router.epp.crossReplica.redis.passwordSecretRef.key=password --set-json 'router.epp.env=[{"name":"EPP_REDIS_PASSWORD","value":"collision"}]'
  for flag in config-file config-text; do
    assert_rejected 'cannot override' "${sync[@]}" --set "router.epp.flags.${flag}=external"
  done
  assert_rejected 'already configures crossReplica' "${sync[@]}" -f "${SCRIPT_ROOT}/hack/testdata/plugins-config-base.yaml" --set router.epp.pluginsConfig.dataLayer.crossReplica.syncerPluginRef=manual
  assert_rejected 'already configures redis-syncer' "${sync[@]}" -f "${SCRIPT_ROOT}/hack/testdata/plugins-config-base.yaml" --set-json 'router.epp.pluginsConfig.plugins=[{"type":"redis-syncer"}]'
  assert_rejected 'requires an llm-d.ai/v1 EndpointPickerConfig' "${sync[@]}" -f "${SCRIPT_ROOT}/hack/testdata/plugins-config-base.yaml" --set router.epp.pluginsConfig.apiVersion=other/v1
  assert_rejected 'selected pluginsConfigFile' "${sync[@]}" --set router.epp.pluginsConfigFile=missing.yaml
  # Cross-replica state sync needs a mode that runs more than one serving EPP.
  assert_rejected 'router.epp.crossReplica.enabled=true requires an explicit router.epp.haMode. Set router.epp.haMode=all-active to keep what earlier releases did for this configuration, or another mode to change it.' \
    --set router.epp.crossReplica.enabled=true
  if [[ ${chart} == llm-d-router-gateway ]]; then
    assert_rejected 'Use router.epp.haMode=all-active, with provider.gke.preferredBackends.preferredReplicas and provider.gke.preferredBackends.defaultReplicas left at 1.' \
      --set router.epp.haMode=gke-preferred-backends --set provider.name=gke --set router.epp.autoscaling.enabled=true
  else
    assert_rejected 'Use router.epp.haMode=all-active, with router.proxy.priorityRouting.primaryReplicas and router.proxy.priorityRouting.standbyReplicas left at 1.' \
      --set router.epp.haMode=priority-routing --set router.proxy.mode=service --set router.epp.autoscaling.enabled=true
  fi

  # No setting selects a mode on its own any more; each rejection names the mode to set.
  assert_rejected 'router.epp.replicas=2 requires an explicit router.epp.haMode' --set router.epp.replicas=2
  assert_rejected 'router.epp.autoscaling.enabled=true requires an explicit router.epp.haMode' \
    --set router.epp.autoscaling.enabled=true
  # With several of them set at once the rejection still names the mode that main rendered, so the
  # checks run in main's order: autoscaling, then an explicit flag, then crossReplica, then replicas.
  assert_rejected 'with router.epp.flags.ha-enable-leader-election=false requires router.epp.haMode=all-active' \
    --set router.epp.replicas=2 --set router.epp.flags.ha-enable-leader-election=false
  assert_rejected 'ha-enable-leader-election=true requires router.epp.haMode=leader-elected' \
    --set router.epp.crossReplica.enabled=true --set router.epp.flags.ha-enable-leader-election=true
  assert_rejected 'router.epp.crossReplica.enabled=true requires an explicit router.epp.haMode. Set router.epp.haMode=all-active to keep what earlier releases did for this configuration, or another mode to change it.' \
    --set router.epp.crossReplica.enabled=true --set router.epp.replicas=2
  assert_rejected 'router.epp.autoscaling.enabled=true requires an explicit router.epp.haMode' \
    --set router.epp.autoscaling.enabled=true --set router.epp.replicas=2
  assert_rejected 'router.epp.autoscaling.enabled=true requires an explicit router.epp.haMode' \
    --set router.epp.autoscaling.enabled=true --set router.epp.flags.ha-enable-leader-election=true
  assert_rejected 'ha-enable-leader-election=true requires router.epp.haMode=leader-elected' \
    --set router.epp.replicas=2 --set router.epp.crossReplica.enabled=true \
    --set router.epp.flags.ha-enable-leader-election=true
  assert_rejected 'router.epp.autoscaling.enabled=true requires an explicit router.epp.haMode' \
    --set router.epp.autoscaling.enabled=true --set router.epp.crossReplica.enabled=true
  assert_rejected 'router.epp.autoscaling.enabled=true requires an explicit router.epp.haMode' \
    --set router.epp.autoscaling.enabled=true --set router.epp.crossReplica.enabled=true \
    --set router.epp.flags.ha-enable-leader-election=true
  # A setting that names one mode is read before the replica count and crossReplica, which name
  # another, so a release mid-migration is never pointed at the wrong mode.
  gke_legacy=(--set provider.name=gke --set provider.gke.preferredBackends.enabled=true)
  gke_sizing=(--set provider.name=gke --set provider.gke.preferredBackends.preferredReplicas=3
              --set provider.gke.preferredBackends.defaultReplicas=2)
  if [[ ${chart} == llm-d-router-gateway ]]; then
    gke_legacy_message='replaces provider.gke.preferredBackends.enabled. Set router.epp.haMode=gke-preferred-backends with provider.name=gke and remove provider.gke.preferredBackends.enabled'
    gke_sizing_message='preferredBackends.preferredReplicas or defaultReplicas above 1 sizes the EPP StatefulSet of router.epp.haMode=gke-preferred-backends, which no other mode renders. Set router.epp.haMode=gke-preferred-backends with provider.name=gke'
  else
    # The standalone chart renders no GCPBackendPolicy, so it has no mode to point these at.
    gke_legacy_message='provider.gke.preferredBackends.enabled=true is not supported in the llm-d-router-standalone chart'
    gke_sizing_message='preferredBackends.preferredReplicas or defaultReplicas above 1 is not supported in the llm-d-router-standalone chart'
  fi
  assert_rejected "${gke_legacy_message}" "${gke_legacy[@]}"
  assert_rejected "${gke_legacy_message}" "${gke_legacy[@]}" --set router.epp.replicas=2
  assert_rejected "${gke_legacy_message}" \
    "${gke_legacy[@]}" --set router.epp.crossReplica.enabled=true --set router.epp.crossReplica.type=p2p
  assert_rejected "${gke_sizing_message}" "${gke_sizing[@]}"
  # The superseded key is rejected with the mode it names set, so the upgrade that sets the mode
  # leaves no stale key in the stored release values.
  assert_rejected "${gke_legacy_message}" "${gke_legacy[@]}" --set router.epp.haMode=gke-preferred-backends
  # The kind of the key is checked before any mode decides what it means.
  for pb_enabled in yes 1 0; do
    assert_rejected 'provider.gke.preferredBackends.enabled must be a boolean' \
      --set provider.name=gke --set-string "provider.gke.preferredBackends.enabled=${pb_enabled}"
    assert_rejected 'provider.gke.preferredBackends.enabled must be a boolean' \
      --set provider.name=gke --set-string "provider.gke.preferredBackends.enabled=${pb_enabled}" \
      --set router.epp.haMode=gke-preferred-backends
    assert_rejected 'provider.gke.preferredBackends.enabled must be a boolean' \
      --set provider.name=gke --set-string "provider.gke.preferredBackends.enabled=${pb_enabled}" \
      --set router.epp.replicas=2
  done
  render --set provider.name=gke --set provider.gke.preferredBackends.enabled=false
  pr_legacy=(--set router.proxy.priorityRouting.enabled=true)
  pr_sizing=(--set router.proxy.priorityRouting.primaryReplicas=3
             --set router.proxy.priorityRouting.standbyReplicas=2)
  pr_disabled=(--set router.proxy.priorityRouting.enabled=false)
  pr_mode=(--set router.epp.haMode=priority-routing)
  if [[ ${chart} == llm-d-router-standalone ]]; then
    # Only this chart renders the proxy that router.proxy.mode selects.
    pr_legacy+=(--set router.proxy.mode=service)
    pr_sizing+=(--set router.proxy.mode=service)
    pr_disabled+=(--set router.proxy.mode=service)
    pr_mode+=(--set router.proxy.mode=service)
    pr_legacy_message='replaces router.proxy.priorityRouting.enabled. Set router.epp.haMode=priority-routing with router.proxy.mode=service and remove router.proxy.priorityRouting.enabled'
    pr_sizing_message='priorityRouting.primaryReplicas or standbyReplicas above 1 sizes the EPP StatefulSet of router.epp.haMode=priority-routing, which no other mode renders. Set router.epp.haMode=priority-routing with router.proxy.mode=service'
  else
    # Only the standalone chart renders the Envoy proxy that selects the primary.
    pr_legacy_message='router.proxy.priorityRouting.enabled=true is not supported in the llm-d-router-gateway chart'
    pr_sizing_message='priorityRouting.primaryReplicas or standbyReplicas above 1 is not supported in the llm-d-router-gateway chart'
  fi
  assert_rejected "${pr_legacy_message}" "${pr_legacy[@]}"
  assert_rejected "${pr_legacy_message}" "${pr_legacy[@]}" --set router.epp.replicas=2
  assert_rejected "${pr_legacy_message}" \
    "${pr_legacy[@]}" --set router.epp.crossReplica.enabled=true --set router.epp.crossReplica.type=p2p
  assert_rejected "${pr_sizing_message}" "${pr_sizing[@]}"
  assert_rejected "${pr_legacy_message}" "${pr_legacy[@]}" --set router.epp.haMode=priority-routing
  for pr_enabled in yes 1 0; do
    assert_rejected 'router.proxy.priorityRouting.enabled must be a boolean' \
      --set-string "router.proxy.priorityRouting.enabled=${pr_enabled}"
    assert_rejected 'router.proxy.priorityRouting.enabled must be a boolean' \
      --set-string "router.proxy.priorityRouting.enabled=${pr_enabled}" "${pr_mode[@]}"
    assert_rejected 'router.proxy.priorityRouting.enabled must be a boolean' \
      --set-string "router.proxy.priorityRouting.enabled=${pr_enabled}" --set router.epp.replicas=2
  done
  render "${pr_disabled[@]}"
  # A mode renders only where it can deliver the topology it names.
  if [[ ${chart} == llm-d-router-gateway ]]; then
    assert_rejected 'router.epp.haMode=gke-preferred-backends requires provider.name=gke' \
      --set router.epp.haMode=gke-preferred-backends
    render --set provider.name=GKE --set router.epp.haMode=gke-preferred-backends
  else
    assert_rejected 'router.epp.haMode=gke-preferred-backends is supported only in the llm-d-router-gateway chart' \
      --set router.epp.haMode=gke-preferred-backends
    assert_rejected 'router.epp.haMode=gke-preferred-backends is supported only in the llm-d-router-gateway chart' \
      --set provider.name=gke --set router.epp.haMode=gke-preferred-backends
    assert_rejected 'router.epp.haMode=priority-routing requires router.proxy.proxyType=envoy' \
      --set router.epp.haMode=priority-routing --set router.proxy.mode=service \
      --set router.proxy.proxyType=agentgateway --set router.inferencePool.create=false
    assert_rejected 'router.epp.haMode=priority-routing requires router.proxy.mode=service' \
      --set router.epp.haMode=priority-routing
  fi
  # Each StatefulSet mode sizes itself, and its own fields are the only size it takes.
  if [[ ${chart} == llm-d-router-gateway ]]; then
    sts_mode=(--set provider.name=gke --set router.epp.haMode=gke-preferred-backends)
    sts_primary=provider.gke.preferredBackends.preferredReplicas
    sts_standby=provider.gke.preferredBackends.defaultReplicas
    assert_rejected 'router.epp.haMode=priority-routing is supported only in the llm-d-router-standalone chart' \
      --set router.epp.haMode=priority-routing
  else
    sts_mode=(--set router.inferencePool.create=false --set router.proxy.mode=service
              --set router.epp.haMode=priority-routing)
    sts_primary=router.proxy.priorityRouting.primaryReplicas
    sts_standby=router.proxy.priorityRouting.standbyReplicas
  fi
  render "${sts_mode[@]}"
  render "${sts_mode[@]}" --set router.epp.replicas=1
  "${YQ}" -n 'setpath(["router","epp","replicas"]; null)' > "${TEMP_DIR}/epp-null.yaml"
  render "${sts_mode[@]}" -f "${TEMP_DIR}/epp-null.yaml"
  # default reads 0 as absent, and int reads 1.5 and true as 1, so the raw value reaches the check.
  for sts_replicas in 0 2 -1 true; do
    assert_rejected "router.epp.replicas=${sts_replicas} does not size the EPP StatefulSet" \
      "${sts_mode[@]}" --set "router.epp.replicas=${sts_replicas}"
  done
  for sts_replicas in 1.5 abc; do
    assert_rejected "router.epp.replicas=${sts_replicas} does not size the EPP StatefulSet" \
      "${sts_mode[@]}" --set-string "router.epp.replicas=${sts_replicas}"
  done
  "${YQ}" -n 'setpath(["router","epp","replicas"]; 1.5)' > "${TEMP_DIR}/epp-float.yaml"
  assert_rejected 'router.epp.replicas=1.5 does not size the EPP StatefulSet' \
    "${sts_mode[@]}" -f "${TEMP_DIR}/epp-float.yaml"
  assert_rejected 'ha-enable-leader-election=true contradicts router.epp.haMode' \
    "${sts_mode[@]}" --set router.epp.flags.ha-enable-leader-election=true
  for sts_count in 0 -1 abc 1.5; do
    for sts_field in "${sts_primary}" "${sts_standby}"; do
      assert_rejected "${sts_field} must be a whole number of at least 1" \
        "${sts_mode[@]}" --set-string "${sts_field}=${sts_count}"
    done
  done
  # A values file carries a real YAML float, which reads as the integer below it: 1.5 would size
  # the StatefulSet as 1 without the check on the kind of the value.
  for sts_field in "${sts_primary}" "${sts_standby}"; do
    "${YQ}" -n "setpath(\"${sts_field}\" | split(\".\"); 1.5)" > "${TEMP_DIR}/float.yaml"
    assert_rejected "${sts_field} must be a whole number of at least 1" \
      "${sts_mode[@]}" -f "${TEMP_DIR}/float.yaml"
  done
  render "${sts_mode[@]}" --set "${sts_primary}=2" --set "${sts_standby}=3"
  # A mode that renders no StatefulSet still reads the sizing fields, to decide whether the release
  # carries a size that no other mode delivers, so a count that is not one reaches the check there.
  for sizing_field in router.proxy.priorityRouting.primaryReplicas router.proxy.priorityRouting.standbyReplicas \
    provider.gke.preferredBackends.preferredReplicas provider.gke.preferredBackends.defaultReplicas; do
    for sizing_count in 0 1.5; do
      if [[ ${chart} == llm-d-router-gateway && ${sizing_field} == router.proxy.* ]]; then
        # This chart renders no proxy, so it takes no count for these and names the key instead.
        assert_rejected "${sizing_field}=\"${sizing_count}\" is not supported in the llm-d-router-gateway chart" \
          --set-string "${sizing_field}=${sizing_count}"
      else
        assert_rejected "${sizing_field} must be a whole number of at least 1" \
          --set-string "${sizing_field}=${sizing_count}"
      fi
    done
  done
  # default reads false and 0 as absent, so the kind of haMode is checked before its value.
  for ha_mode in true false 3 0 invalid; do
    assert_rejected 'router.epp.haMode must be one of' --set "router.epp.haMode=${ha_mode}"
  done
  render --set-string router.epp.haMode=""
  if [[ ${chart} == llm-d-router-standalone ]]; then
    # A per-role EPP is reached through its own discovery Service, so neither StatefulSet mode
    # applies to one. router.epp.haMode is per-role overridable, so the role context checks it too.
    per_role=(--set router.inferencePool.create=false --set router.proxy.mode=service
              --set router.proxy.failOpen=false --set router.coordinator.enabled=true
              --set router.callerAuth.secretName=caller-auth
              --set router.coordinator.eppTopology=perRole)
    assert_rejected 'router.epp.haMode=gke-preferred-backends is not supported for the decode EPP of router.coordinator.eppTopology=perRole' \
      "${per_role[@]}" --set router.coordinator.roles.decode.epp.haMode=gke-preferred-backends
    assert_rejected 'router.epp.haMode=priority-routing is not supported for the decode EPP of router.coordinator.eppTopology=perRole' \
      "${per_role[@]}" --set router.coordinator.roles.decode.epp.haMode=priority-routing
    assert_rejected 'eppTopology=perRole does not support router.epp.haMode=gke-preferred-backends' \
      "${per_role[@]}" --set provider.name=gke --set router.epp.haMode=gke-preferred-backends
    assert_rejected 'router.epp.replicas=2 requires an explicit router.epp.haMode' \
      "${per_role[@]}" --set router.coordinator.roles.decode.epp.replicas=2
    render "${per_role[@]}" --set router.coordinator.roles.decode.epp.haMode=all-active \
      --set router.coordinator.roles.decode.epp.replicas=2
  fi

  # Verify P2P active-active configuration.
  p2p=(--set router.epp.crossReplica.enabled=true
       --set router.epp.crossReplica.type=p2p
       --set router.epp.haMode=all-active
       --set router.epp.replicas=3)
  render "${p2p[@]}" --set router.epp.crossReplica.redis.passwordSecretRef.name=stale-secret --set router.epp.crossReplica.redis.passwordSecretRef.key=password
  assert_yaml "${deployment}" '.spec.replicas == 3 and .spec.strategy.type == "RollingUpdate" and .spec.strategy.rollingUpdate.maxUnavailable == 0 and .spec.strategy.rollingUpdate.maxSurge == 1'
  assert_yaml "${deployment}" '.spec.template.spec.containers[] | select(.name == "epp") | .args | contains(["--ha-enable-leader-election=false", "--allow-experimental-plugins=true"])'
  assert_yaml "${deployment}" '.spec.template.spec.containers[] | select(.name == "epp") | .ports[] | select(.name == "p2p") | (.containerPort == 9005 and .protocol == "TCP")'
  assert_yaml "${deployment}" '.spec.template.spec.containers[] | select(.name == "epp") | .env[] | select(.name == "POD_IP") | .valueFrom.fieldRef.fieldPath == "status.podIP"'
  assert_yaml "${deployment}" '.spec.template.spec.containers[] | select(.name == "epp") | [.env[] | select(.name == "EPP_REDIS_PASSWORD")] | length == 0'
  "${YQ}" 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-epp") | .data."default-plugins.yaml" | from_yaml' "${output}" > "${config}"
  assert_yaml "${config}" '(.dataLayer.crossReplica | sort_keys(..) | to_json) == ({"publishTimeout": "1s", "syncInterval": "20ms", "syncerPluginRef": "p2p-syncer"} | sort_keys(..) | to_json)'
  assert_yaml "${config}" '(.dataLayer.discovery.peers | sort_keys(..) | to_json) == ({"pluginRef": "k8s-peer-discovery"} | sort_keys(..) | to_json)'
  assert_yaml "${config}" '.plugins[] | select(.type == "p2p-syncer") | (.parameters.port | tag) == "!!str"'
  assert_yaml "${config}" '.plugins[] | select(.type == "p2p-syncer") | (.parameters | sort_keys(..) | to_json) == ({"port": "9005", "refreshInterval": "100ms", "stateTTL": "2s"} | sort_keys(..) | to_json)'
  assert_yaml "${config}" '.plugins[] | select(.type == "k8s-peer-discovery") | (.parameters.port | tag) == "!!str"'
  assert_yaml "${config}" '.plugins[] | select(.type == "k8s-peer-discovery") | (.parameters | has("includeNotReady")) | not'
  assert_yaml "${config}" '.plugins[] | select(.type == "k8s-peer-discovery") | (.parameters | sort_keys(..) | to_json) == ({"namespace": "default", "port": "9005", "selector": "llm-d-router-gateway=sync-test-epp"} | sort_keys(..) | to_json)'
  "${YQ}" -N 'select(.metadata.name == "sync-test-epp-leader-election" or .metadata.name == "sync-test-epp-leader-election-binding" or .kind == "StatefulSet")' "${output}" > "${TEMP_DIR}/unexpected-p2p.yaml"
  test ! -s "${TEMP_DIR}/unexpected-p2p.yaml"

  # Protocol changes require a restart even when the EPP watches its config.
  version_key=router.epp.crossReplica.p2p.protocolVersion
  version_args=("${p2p[@]}" --set router.epp.watchConfigFile=true)
  version_expr='select(.kind == "ConfigMap" and .metadata.name == "sync-test-epp") | .data."default-plugins.yaml" | from_yaml | .plugins[] | select(.type == "p2p-syncer") | .parameters.protocolVersion'
  render "${version_args[@]}" --set "${version_key}=v1"
  assert_yaml "${output}" "${version_expr} == \"v1\""
  checksum_v1=$("${YQ}" -e '.spec.template.metadata.annotations."checksum/config"' "${deployment}")
  "${YQ}" -n ".${version_key} = \"v2\"" > "${TEMP_DIR}/v2.yaml"
  render "${version_args[@]}" -f "${TEMP_DIR}/v2.yaml"
  assert_yaml "${output}" "${version_expr} == \"v2\""
  checksum_v2=$("${YQ}" -e '.spec.template.metadata.annotations."checksum/config"' "${deployment}")
  test "${checksum_v1}" != "${checksum_v2}"

  # Clearing an inherited version restores the plugin default.
  render "${version_args[@]}"
  cp "${output}" "${TEMP_DIR}/unversioned.yaml"
  for value in "" null; do
    render "${version_args[@]}" -f "${TEMP_DIR}/v2.yaml" --set "${version_key}=${value}"
    diff -u "${TEMP_DIR}/unversioned.yaml" "${output}"
  done

  # Verify P2P NOTES.txt.
  render_notes "${p2p[@]}"
  grep -Fq 'NetworkPolicy' "${TEMP_DIR}/notes.txt"
  grep -Fq 'port 9005' "${TEMP_DIR}/notes.txt"
  grep -Fq 'active-request-scorer' "${TEMP_DIR}/notes.txt"
  if grep -Fq 'WARNING: Redis configuration alone' "${TEMP_DIR}/notes.txt"; then
    echo 'Redis warning emitted when crossReplica.type=p2p' >&2
    exit 1
  fi

  # Verify P2P custom port/timing/namespace and deduplication for extraContainerPorts and POD_IP.
  render "${p2p[@]}" --namespace routing \
    --set router.epp.crossReplica.syncInterval=50ms \
    --set router.epp.crossReplica.p2p.port=9105 \
    --set router.epp.crossReplica.p2p.stateTTL=5s \
    --set router.epp.crossReplica.p2p.refreshInterval=250ms \
    --set router.epp.crossReplica.p2p.maxEntriesPerKey=2000000 \
    --set-json 'router.epp.extraContainerPorts=[{"name":"custom-p2p","containerPort":9105,"protocol":"TCP"}]' \
    --set-json 'router.epp.env=[{"name":"POD_IP","value":"10.0.0.1"}]'
  assert_yaml "${deployment}" '.spec.template.spec.containers[] | select(.name == "epp") | [.ports[] | select(.containerPort == 9105)] | length == 1'
  assert_yaml "${deployment}" '.spec.template.spec.containers[] | select(.name == "epp") | [.env[] | select(.name == "POD_IP")] | length == 1'
  "${YQ}" 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-epp") | .data."default-plugins.yaml" | from_yaml' "${output}" > "${config}"
  assert_yaml "${config}" '(.dataLayer.crossReplica | sort_keys(..) | to_json) == ({"publishTimeout": "1s", "syncInterval": "50ms", "syncerPluginRef": "p2p-syncer"} | sort_keys(..) | to_json)'
  assert_yaml "${config}" '.plugins[] | select(.type == "p2p-syncer") | (.parameters | sort_keys(..) | to_json) == ({"maxEntriesPerKey": 2000000, "port": "9105", "refreshInterval": "250ms", "stateTTL": "5s"} | sort_keys(..) | to_json)'
  assert_yaml "${config}" '.plugins[] | select(.type == "k8s-peer-discovery") | (.parameters | sort_keys(..) | to_json) == ({"namespace": "routing", "port": "9105", "selector": "llm-d-router-gateway=sync-test-epp"} | sort_keys(..) | to_json)'

  # Verify leading-zero string ports parse strictly in base 10.
  for spec in 01234:1234 09005:9005; do
    raw_port="${spec%%:*}"
    expected_port="${spec##*:}"
    render "${p2p[@]}" --set-string "router.epp.crossReplica.p2p.port=${raw_port}"
    PORT="${expected_port}" assert_yaml "${deployment}" '.spec.template.spec.containers[] | select(.name == "epp") | .ports[] | select(.name == "p2p") | .containerPort == env(PORT)'
    "${YQ}" 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-epp") | .data."default-plugins.yaml" | from_yaml' "${output}" > "${config}"
    PORT="${expected_port}" assert_yaml "${config}" '.plugins[] | select(.type == "p2p-syncer") | .parameters.port == strenv(PORT)'
    PORT="${expected_port}" assert_yaml "${config}" '.plugins[] | select(.type == "k8s-peer-discovery") | .parameters.port == strenv(PORT)'
  done

  # Verify Mode 2 (hot standby + state sync): leader-elected with P2P and Redis.
  render "${p2p[@]}" --set router.epp.replicas=2 --set router.epp.haMode=leader-elected
  assert_yaml "${deployment}" '.spec.replicas == 2 and .spec.strategy.type == "Recreate"'
  assert_yaml "${deployment}" '.spec.template.spec.containers[] | select(.name == "epp") | .args | contains(["--ha-enable-leader-election=true", "--allow-experimental-plugins=true"])'
  assert_yaml "${output}" 'select(.metadata.name == "sync-test-epp-leader-election") | .kind == "Role"'
  assert_yaml "${output}" 'select(.metadata.name == "sync-test-epp-leader-election-binding") | .kind == "RoleBinding"'
  "${YQ}" 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-epp") | .data."default-plugins.yaml" | from_yaml' "${output}" > "${config}"
  assert_yaml "${config}" '.plugins[] | select(.type == "k8s-peer-discovery") | .parameters.includeNotReady == true'

  render "${sync[@]}" --set router.epp.replicas=2 --set router.epp.haMode=leader-elected
  assert_yaml "${deployment}" '.spec.replicas == 2 and .spec.strategy.type == "Recreate"'
  assert_yaml "${deployment}" '.spec.template.spec.containers[] | select(.name == "epp") | .args | contains(["--ha-enable-leader-election=true", "--allow-experimental-plugins=true"])'
  assert_yaml "${output}" 'select(.metadata.name == "sync-test-epp-leader-election") | .kind == "Role"'
  assert_yaml "${output}" 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-epp") | .data."default-plugins.yaml" | from_yaml | .plugins[] | select(.type == "redis-syncer") | .parameters.address == "redis.example:6379"'

  # Verify Mode 2 (hot standby + state sync): StatefulSet topologies (priorityRouting / GKE preferredBackends).
  if [[ ${chart} == llm-d-router-gateway ]]; then
    render "${p2p[@]}" --set provider.name=gke --set router.epp.haMode=gke-preferred-backends --set router.epp.replicas=1
    assert_yaml "${output}" 'select(.kind == "StatefulSet" and .metadata.name == "sync-test-epp") | .spec.replicas == 2'
    assert_yaml "${output}" 'select(.kind == "StatefulSet" and .metadata.name == "sync-test-epp") | .spec.template.spec.containers[] | select(.name == "epp") | .ports[] | select(.name == "p2p") | .containerPort == 9005'
    assert_yaml "${output}" 'select(.kind == "StatefulSet" and .metadata.name == "sync-test-epp") | .spec.template.spec.containers[] | select(.name == "epp") | .env[] | select(.name == "POD_IP") | .valueFrom.fieldRef.fieldPath == "status.podIP"'
    assert_yaml "${output}" 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-epp") | .data."default-plugins.yaml" | from_yaml | .plugins[] | select(.type == "k8s-peer-discovery") | (.parameters.selector == "llm-d-router-gateway=sync-test-epp" and ((.parameters | has("includeNotReady")) | not))'
    "${YQ}" -N 'select(.metadata.name == "sync-test-epp-leader-election" or .metadata.name == "sync-test-epp-discovery" or .kind == "Deployment")' "${output}" > "${TEMP_DIR}/unexpected-gke.yaml"
    test ! -s "${TEMP_DIR}/unexpected-gke.yaml"

    render "${sync[@]}" --set provider.name=gke --set router.epp.haMode=gke-preferred-backends --set router.epp.replicas=1
    assert_yaml "${output}" 'select(.kind == "StatefulSet" and .metadata.name == "sync-test-epp") | .spec.replicas == 2'
    assert_yaml "${output}" 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-epp") | .data."default-plugins.yaml" | from_yaml | .plugins[] | select(.type == "redis-syncer") | .parameters.address == "redis.example:6379"'
  else
    render "${p2p[@]}" --set router.inferencePool.create=false --set router.proxy.mode=service --set router.epp.haMode=priority-routing --set router.epp.replicas=1
    assert_yaml "${output}" 'select(.kind == "StatefulSet" and .metadata.name == "sync-test-epp") | .spec.replicas == 2'
    assert_yaml "${output}" 'select(.kind == "StatefulSet" and .metadata.name == "sync-test-epp") | .spec.template.spec.containers[] | select(.name == "epp") | .args | contains(["--allow-experimental-plugins=true"])'
    assert_yaml "${output}" 'select(.kind == "StatefulSet" and .metadata.name == "sync-test-epp") | .spec.template.spec.containers[] | select(.name == "epp") | .ports[] | select(.name == "p2p") | .containerPort == 9005'
    assert_yaml "${output}" 'select(.kind == "StatefulSet" and .metadata.name == "sync-test-epp") | .spec.template.spec.containers[] | select(.name == "epp") | .env[] | select(.name == "POD_IP") | .valueFrom.fieldRef.fieldPath == "status.podIP"'
    assert_yaml "${output}" 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-epp") | .data."default-plugins.yaml" | from_yaml | .plugins[] | select(.type == "k8s-peer-discovery") | (.parameters.selector == "llm-d-router-standalone=sync-test-epp" and ((.parameters | has("includeNotReady")) | not))'
    "${YQ}" -N 'select(.metadata.name == "sync-test-epp-leader-election" or .metadata.name == "sync-test-epp-discovery")' "${output}" > "${TEMP_DIR}/unexpected-pr.yaml"
    test ! -s "${TEMP_DIR}/unexpected-pr.yaml"

    render "${sync[@]}" --set router.inferencePool.create=false --set router.proxy.mode=service --set router.epp.haMode=priority-routing --set router.epp.replicas=1
    assert_yaml "${output}" 'select(.kind == "StatefulSet" and .metadata.name == "sync-test-epp") | .spec.replicas == 2'
    assert_yaml "${output}" 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-epp") | .data."default-plugins.yaml" | from_yaml | .plugins[] | select(.type == "redis-syncer") | .parameters.address == "redis.example:6379"'
    "${YQ}" -N 'select(.metadata.name == "sync-test-epp-leader-election" or .metadata.name == "sync-test-epp-discovery")' "${output}" > "${TEMP_DIR}/unexpected-pr-redis.yaml"
    test ! -s "${TEMP_DIR}/unexpected-pr-redis.yaml"
  fi

  # Verify watchConfigFile and sharedPlugins compatibility with P2P crossReplica.
  render "${p2p[@]}" -f "${SCRIPT_ROOT}/hack/testdata/plugins-config-base.yaml" --set router.epp.watchConfigFile=true
  assert_yaml "${deployment}" '.spec.template.spec.containers[] | select(.name == "epp") | .args | contains(["--watch-config-file=true", "--allow-experimental-plugins=true"])'
  checksum_before=$("${YQ}" '.spec.template.metadata.annotations."checksum/config"' "${deployment}")
  render "${p2p[@]}" -f "${SCRIPT_ROOT}/hack/testdata/plugins-config-base.yaml" --set router.epp.watchConfigFile=true \
    --set 'router.epp.pluginsConfig.schedulingProfiles[0].plugins[0].weight=5'
  checksum_after_weight=$("${YQ}" '.spec.template.metadata.annotations."checksum/config"' "${deployment}")
  test "${checksum_before}" = "${checksum_after_weight}"
  render "${p2p[@]}" -f "${SCRIPT_ROOT}/hack/testdata/plugins-config-base.yaml" --set router.epp.watchConfigFile=true \
    --set router.epp.crossReplica.syncInterval=50ms
  checksum_after_sync=$("${YQ}" '.spec.template.metadata.annotations."checksum/config"' "${deployment}")
  test "${checksum_before}" != "${checksum_after_sync}"
  render "${p2p[@]}" --set router.epp.sharedPlugins.custom-scorer.type=queue-scorer
  "${YQ}" 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-epp") | .data."default-plugins.yaml" | from_yaml' "${output}" > "${config}"
  assert_yaml "${config}" '[.plugins[] | select(.name == "custom-scorer" and .type == "queue-scorer")] | length == 1'
  assert_yaml "${config}" '[.plugins[] | select(.type == "p2p-syncer")] | length == 1'
  assert_rejected 'already configures p2p-syncer' "${p2p[@]}" --set router.epp.sharedPlugins.p2p-syncer.type=p2p-syncer
  assert_rejected 'already configures k8s-peer-discovery' "${p2p[@]}" --set router.epp.sharedPlugins.k8s-peer-discovery.type=k8s-peer-discovery

  # Verify P2P negative validations.
  for version in v3 V2 " v2 " false 0; do
    assert_rejected "${version_key} must be" "${p2p[@]}" --set "${version_key}=${version}"
  done
  assert_rejected 'router.epp.crossReplica.type must be' --set router.epp.haMode=all-active --set router.epp.crossReplica.enabled=true --set router.epp.crossReplica.type=invalid
  for bad_port in 0 65536 abc -1; do
    assert_rejected 'router.epp.crossReplica.p2p.port must be' "${p2p[@]}" --set "router.epp.crossReplica.p2p.port=${bad_port}"
  done
  for conflict_port in 9002 9003 9090; do
    assert_rejected 'conflicts with an EPP built-in port' "${p2p[@]}" --set "router.epp.crossReplica.p2p.port=${conflict_port}"
  done
  assert_rejected 'conflicts with an EPP built-in port' "${p2p[@]}" --set router.metricsPort=9105 --set router.epp.crossReplica.p2p.port=9105
  assert_rejected 'conflicts with an EPP built-in port' "${p2p[@]}" --set-string router.epp.crossReplica.p2p.port=09002
  assert_rejected 'already configures p2p-syncer' "${p2p[@]}" -f "${SCRIPT_ROOT}/hack/testdata/plugins-config-base.yaml" --set-json 'router.epp.pluginsConfig.plugins=[{"type":"p2p-syncer"}]'
  assert_rejected 'already configures k8s-peer-discovery' "${p2p[@]}" -f "${SCRIPT_ROOT}/hack/testdata/plugins-config-base.yaml" --set-json 'router.epp.pluginsConfig.plugins=[{"type":"k8s-peer-discovery"}]'
  assert_rejected 'already configures dataLayer.discovery.peers' "${p2p[@]}" -f "${SCRIPT_ROOT}/hack/testdata/plugins-config-base.yaml" --set router.epp.pluginsConfig.dataLayer.discovery.peers.pluginRef=manual
  assert_rejected 'already configures crossReplica' "${p2p[@]}" -f "${SCRIPT_ROOT}/hack/testdata/plugins-config-base.yaml" --set router.epp.pluginsConfig.dataLayer.crossReplica.syncerPluginRef=manual

  # Verify flowControl.crossReplica follows the effective flowControl feature gate for both syncers.
  structured=(-f "${SCRIPT_ROOT}/hack/testdata/plugins-config-base.yaml")
  for type in redis p2p; do
    if [[ ${type} == redis ]]; then sync_args=("${sync[@]}"); else sync_args=("${p2p[@]}"); fi

    # Each case is <config featureGates JSON>|<--feature-gates flag>|<expected>. Later entries and the flag win.
    for spec in \
      '["flowControl"]||true' \
      '["flowControl=true"]||true' \
      '["flowControl= TRUE"]||true' \
      '["flowControl=1"]||true' \
      '["flowControl=false","flowControl"]||true' \
      '["flowControl=false"]|flowControl|true' \
      '[]|haPopulateNonLeaderDatastore=false,flowControl=true|true' \
      '[]||false' \
      '["haPopulateNonLeaderDatastore"]||false' \
      '["flowControl=0"]||false' \
      '["flowControl","flowControl=false"]||false' \
      '["flowControl"]|flowControl=false|false'; do
      IFS='|' read -r gates flag expected <<< "${spec}"
      values=("${structured[@]}" --set-json "router.epp.pluginsConfig.featureGates=${gates}")
      if [[ -n ${flag} ]]; then values+=(--set-json "router.epp.flags.feature-gates=\"${flag}\""); fi
      render "${values[@]}" "${sync_args[@]}"
      "${YQ}" 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-epp") | .data."structured-plugins.yaml" | from_yaml' "${output}" > "${config}"
      if ! EXPECTED="${expected}" "${YQ}" -e '((.flowControl // {}) | has("crossReplica")) == env(EXPECTED)' "${config}" > /dev/null; then
        echo "flowControl.crossReplica rendered incorrectly for ${type} case ${spec}" >&2
        exit 1
      fi
    done

    # Existing flowControl settings are preserved and both settings share the syncer and timing.
    render "${structured[@]}" "${sync_args[@]}" \
      --set-json 'router.epp.pluginsConfig.featureGates=["flowControl"]' \
      --set router.epp.pluginsConfig.flowControl.maxRequests=100 \
      --set router.epp.crossReplica.syncInterval=100ms \
      --set router.epp.crossReplica.publishTimeout=500ms
    "${YQ}" 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-epp") | .data."structured-plugins.yaml" | from_yaml' "${output}" > "${config}"
    SYNCER="${type}-syncer" assert_yaml "${config}" '(.flowControl | sort_keys(..) | to_json) == ({"crossReplica": {"publishTimeout": "500ms", "syncInterval": "100ms", "syncerPluginRef": strenv(SYNCER)}, "maxRequests": 100} | sort_keys(..) | to_json)'
    assert_yaml "${config}" '(.flowControl.crossReplica | sort_keys(..) | to_json) == (.dataLayer.crossReplica | sort_keys(..) | to_json)'
    SYNCER="${type}-syncer" assert_yaml "${config}" '[.plugins[] | select(.type == strenv(SYNCER))] | length == 1'

    # The flag also applies to the built-in config, with the default timing of the selected syncer.
    render "${sync_args[@]}" --set-string router.epp.flags.feature-gates=flowControl=true
    "${YQ}" 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-epp") | .data."default-plugins.yaml" | from_yaml' "${output}" > "${config}"
    interval=200ms
    if [[ ${type} == p2p ]]; then interval=20ms; fi
    SYNCER="${type}-syncer" INTERVAL="${interval}" assert_yaml "${config}" '(.flowControl.crossReplica | sort_keys(..) | to_json) == ({"publishTimeout": "1s", "syncInterval": strenv(INTERVAL), "syncerPluginRef": strenv(SYNCER)} | sort_keys(..) | to_json)'

    assert_rejected 'already configures flowControl.crossReplica' "${structured[@]}" "${sync_args[@]}" \
      --set-json 'router.epp.pluginsConfig.featureGates=["flowControl"]' --set router.epp.pluginsConfig.flowControl.crossReplica.syncerPluginRef=manual
  done

  # Without router.epp.crossReplica.enabled, the chart leaves flowControl untouched.
  render "${structured[@]}" --set-json 'router.epp.pluginsConfig.featureGates=["flowControl"]' \
    --set router.epp.pluginsConfig.flowControl.crossReplica.syncerPluginRef=manual
  "${YQ}" 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-epp") | .data."structured-plugins.yaml" | from_yaml' "${output}" > "${config}"
  assert_yaml "${config}" '(.flowControl | to_json(0)) == ({"crossReplica": {"syncerPluginRef": "manual"}} | to_json(0))'
  echo "Cross-replica configuration checks passed for ${chart}."
done

echo "Verifying active-active Envoy endpoint discovery..."
chart_path="${SCRIPT_ROOT}/config/charts/llm-d-router-standalone"
args=(--set router.modelServers.matchLabels.app=llm-instance-gateway
      --set router.inferencePool.create=false --set router.proxy.mode=service)

render --set router.epp.haMode=all-active --set router.epp.replicas=3
"${YQ}" -o=json 'select(.kind == "Service" and .metadata.name == "sync-test-epp") | .spec' "${output}" > "${TEMP_DIR}/service-before.json"

for mode in redis redis-single p2p p2p-single all-active all-active-single autoscaling; do
  case "${mode}" in
    redis) mode_args=("${sync[@]}") ;;
    redis-single) mode_args=("${sync[@]}" --set router.epp.replicas=1) ;;
    p2p) mode_args=("${p2p[@]}") ;;
    p2p-single) mode_args=("${p2p[@]}" --set router.epp.replicas=1) ;;
    all-active) mode_args=(--set router.epp.replicas=3 --set router.epp.haMode=all-active) ;;
    all-active-single) mode_args=(--set router.epp.replicas=1 --set router.epp.haMode=all-active) ;;
    autoscaling) mode_args=(--set router.epp.haMode=all-active --set router.epp.autoscaling.enabled=true) ;;
  esac
  render "${mode_args[@]}"
  assert_yaml "${deployment}" '.spec.strategy.type == "RollingUpdate" and .spec.strategy.rollingUpdate.maxUnavailable == 0'
  assert_yaml "${deployment}" '.spec.template.spec.containers[] | select(.name == "epp") | .args | contains(["--health-checking=true"])'
  assert_yaml "${output}" 'select(.kind == "Service" and .metadata.name == "sync-test-epp-discovery") | (.spec.clusterIP == "None" and .spec.publishNotReadyAddresses != true and .spec.selector."llm-d-router-standalone" == "sync-test-epp" and .spec.ports[0].port == 9002)'
  assert_yaml "${output}" 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-envoy") | .data."envoy.yaml" | from_yaml | .static_resources.clusters[] | select(.name == "ext_proc") | (.type == "STRICT_DNS" and .connect_timeout == "1s" and .load_assignment.endpoints[0].lb_endpoints[0].endpoint.address.socket_address.address == "sync-test-epp-discovery.default.svc.cluster.local")'
  assert_yaml "${output}" 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-envoy") | .data."envoy.yaml" | from_yaml | .static_resources.clusters[] | select(.name == "ext_proc") | (.dns_refresh_rate == "1s" and .ignore_health_on_host_removal == true)'
  "${YQ}" -o=json 'select(.kind == "Service" and .metadata.name == "sync-test-epp") | .spec' "${output}" > "${TEMP_DIR}/service-after.json"
  diff -u "${TEMP_DIR}/service-before.json" "${TEMP_DIR}/service-after.json"
done

render --set router.epp.replicas=3 --set router.epp.haMode=all-active --set router.proxy.dnsRefreshRate=3s
assert_yaml "${output}" 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-envoy") | .data."envoy.yaml" | from_yaml | .static_resources.clusters[] | select(.name == "ext_proc") | (.dns_refresh_rate == "3s" and .ignore_health_on_host_removal == true)'

render "${sync[@]}" --set router.epp.flags.health-checking=true
assert_yaml "${deployment}" '.spec.template.spec.containers[] | select(.name == "epp") | .args | contains(["--health-checking=true"])'
assert_rejected 'active-active Envoy discovery requires' "${sync[@]}" --set router.epp.flags.health-checking=false
assert_rejected 'health-checking must be a boolean' "${sync[@]}" --set-string router.epp.flags.health-checking=false

render "${sync[@]}" --namespace routing --set router.clusterDomain=example.internal
assert_yaml "${output}" 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-envoy") | .data."envoy.yaml" | from_yaml | .static_resources.clusters[] | select(.name == "ext_proc") | .load_assignment.endpoints[0].lb_endpoints[0].endpoint.address.socket_address.address == "sync-test-epp-discovery.routing.svc.example.internal"'

assert_rejected 'router.epp.haMode=gke-preferred-backends is supported only in the llm-d-router-gateway chart' \
  --set provider.name=gke --set router.epp.haMode=gke-preferred-backends \
  --set router.epp.flags.ha-enable-leader-election=false

for mode in default leader single sidecar disabled priority agentgateway p2p-leader p2p-priority; do
  case "${mode}" in
    default) mode_args=(--set router.epp.haMode=none) ;;
    leader) mode_args=(--set router.epp.haMode=leader-elected --set router.epp.replicas=3) ;;
    single) mode_args=(--set router.epp.replicas=1) ;;
    sidecar) mode_args=("${sync[@]}" --set router.proxy.mode=sidecar) ;;
    disabled) mode_args=("${sync[@]}" --set router.proxy.mode=sidecar --set router.proxy.enabled=false) ;;
    priority) mode_args=(--set router.epp.haMode=priority-routing) ;;
    agentgateway) mode_args=("${sync[@]}" --set router.proxy.proxyType=agentgateway) ;;
    p2p-leader) mode_args=("${p2p[@]}" --set router.epp.replicas=2 --set router.epp.haMode=leader-elected) ;;
    p2p-priority) mode_args=("${p2p[@]}" --set router.epp.haMode=priority-routing --set router.epp.replicas=1) ;;
  esac
  render "${mode_args[@]}"
  "${YQ}" eval-all -e '[select(.kind == "Service" and .metadata.name == "sync-test-epp-discovery")] | length == 0' "${output}" > /dev/null
  case "${mode}" in
    default|leader|single|p2p-leader)
      assert_yaml "${output}" 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-envoy") | .data."envoy.yaml" | from_yaml | .static_resources.clusters[] | select(.name == "ext_proc") | (.connect_timeout == "86400s" and (has("dns_refresh_rate") | not) and (has("ignore_health_on_host_removal") | not) and .load_assignment.endpoints[0].lb_endpoints[0].endpoint.address.socket_address.address == "sync-test-epp.default.svc.cluster.local")'
      if [[ ${mode} == default || ${mode} == single ]]; then
        assert_yaml "${deployment}" '.spec.strategy.type == "RollingUpdate" and .spec.strategy.rollingUpdate.maxUnavailable == 0 and .spec.strategy.rollingUpdate.maxSurge == 1'
      fi
      ;;
    priority|p2p-priority)
      assert_yaml "${output}" 'select(.kind == "Service" and .metadata.name == "sync-test-epp-headless") | (.spec.clusterIP == "None" and .spec.publishNotReadyAddresses == true)'
      ;;
    sidecar)
      assert_yaml "${output}" 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-envoy") | .data."envoy.yaml" | from_yaml | .static_resources.clusters[] | select(.name == "ext_proc") | ((has("dns_refresh_rate") | not) and (has("ignore_health_on_host_removal") | not) and .load_assignment.endpoints[0].lb_endpoints[0].endpoint.address.socket_address.address == "127.0.0.1")'
      ;;
    agentgateway)
      assert_yaml "${output}" 'select(.kind == "ConfigMap" and .metadata.name == "sync-test-agentgateway") | .data."config.yaml" | contains("sync-test-epp.default.svc.cluster.local:9002")'
      ;;
  esac
done
echo "Active-active Envoy endpoint discovery checks passed."

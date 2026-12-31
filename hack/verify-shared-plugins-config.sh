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
  "${HELM}" template shared-test "${chart_path}" "${args[@]}" "$@" > "${output}"
}

# Writes the selected config file of the last render to $1.
selected_config() {
  CONFIG_FILE="${filename}" "${YQ}" 'select(.kind == "ConfigMap" and .metadata.name == "shared-test-epp") | .data[strenv(CONFIG_FILE)] | from_yaml' "${output}" > "$1"
}

other_files() {
  CONFIG_FILE="${filename}" "${YQ}" -o=json 'select(.kind == "ConfigMap" and .metadata.name == "shared-test-epp") | .data | del(.[strenv(CONFIG_FILE)]) | sort_keys(..)' "${output}" > "$1"
}

assert_rejected() {
  local message=$1
  shift
  if render "$@" 2> "${TEMP_DIR}/error.log"; then
    echo "Accepted invalid configuration: $*" >&2
    exit 1
  fi
  grep -Fq -- "${message}" "${TEMP_DIR}/error.log" || { echo "Expected '${message}' in:" >&2; cat "${TEMP_DIR}/error.log" >&2; exit 1; }
}

cat > "${TEMP_DIR}/shared.yaml" <<'EOF'
router:
  epp:
    sharedPlugins:
      shared-tokens:
        type: token-producer
        parameters:
          modelName: my-org/my-model
      shared-guard:
        type: concurrency-detector
        parameters:
          maxConcurrency: 12
EOF

cat > "${TEMP_DIR}/overlay.yaml" <<'EOF'
router:
  epp:
    sharedPlugins:
      shared-tokens:
        parameters:
          vllm:
            prefillOnly: true
      shared-guard: null
EOF

for chart in llm-d-router-gateway llm-d-router-standalone; do
  echo "Verifying shared plugins for ${chart}..."
  chart_path="${SCRIPT_ROOT}/config/charts/${chart}"
  args=(--set router.modelServers.matchLabels.app=llm-instance-gateway)
  output="${TEMP_DIR}/render.yaml"
  "${HELM}" dependency build "${chart_path}"

  render
  cp "${output}" "${TEMP_DIR}/baseline.yaml"
  render --set-json 'router.epp.sharedPlugins={}'
  diff -u "${TEMP_DIR}/baseline.yaml" "${output}"

  # Only the selected file gains the shared plugins; the rest of it is unchanged.
  for source in builtin structured raw; do
    filename=default-plugins.yaml
    values=(--set router.epp.pluginsConfigFile=default-plugins.yaml)
    if [[ ${source} != builtin ]]; then
      filename=custom.yaml
      "${YQ}" 'del(.router.epp.pluginsCustomConfig)' "${SCRIPT_ROOT}/hack/testdata/plugins-config-base.yaml" > "${TEMP_DIR}/values.yaml"
      if [[ ${source} == raw ]]; then
        "${YQ}" -i '.router.epp.pluginsCustomConfig["custom.yaml"] = (.router.epp.pluginsConfig | to_yaml) | del(.router.epp.pluginsConfig)' "${TEMP_DIR}/values.yaml"
      fi
      values=(-f "${TEMP_DIR}/values.yaml" --set router.epp.pluginsConfigFile=custom.yaml)
    fi
    render "${values[@]}"
    selected_config "${TEMP_DIR}/before.yaml"
    other_files "${TEMP_DIR}/other-before.json"
    render "${values[@]}" -f "${TEMP_DIR}/shared.yaml"
    selected_config "${TEMP_DIR}/config.yaml"
    other_files "${TEMP_DIR}/other-after.json"
    diff -u "${TEMP_DIR}/other-before.json" "${TEMP_DIR}/other-after.json"
    assert_yaml "${TEMP_DIR}/config.yaml" '(.plugins[] | select(.name == "shared-tokens") | sort_keys(..) | to_json) == ({"name": "shared-tokens", "type": "token-producer", "parameters": {"modelName": "my-org/my-model"}} | sort_keys(..) | to_json)'
    assert_yaml "${TEMP_DIR}/config.yaml" '(.plugins[] | select(.name == "shared-guard") | sort_keys(..) | to_json) == ({"name": "shared-guard", "type": "concurrency-detector", "parameters": {"maxConcurrency": 12}} | sort_keys(..) | to_json)'
    "${YQ}" -o=json '.plugins |= map(select(.name != "shared-tokens" and .name != "shared-guard")) | sort_keys(..)' "${TEMP_DIR}/config.yaml" > "${TEMP_DIR}/after.json"
    "${YQ}" -o=json 'sort_keys(..)' "${TEMP_DIR}/before.yaml" > "${TEMP_DIR}/expected.json"
    diff -u "${TEMP_DIR}/expected.json" "${TEMP_DIR}/after.json"
  done

  # A later values file adds parameters to a shared plugin and drops another.
  filename=default-plugins.yaml
  render -f "${TEMP_DIR}/shared.yaml" -f "${TEMP_DIR}/overlay.yaml"
  selected_config "${TEMP_DIR}/config.yaml"
  assert_yaml "${TEMP_DIR}/config.yaml" '(.plugins[] | select(.name == "shared-tokens") | .parameters | sort_keys(..) | to_json) == ({"modelName": "my-org/my-model", "vllm": {"prefillOnly": true}} | sort_keys(..) | to_json)'
  assert_yaml "${TEMP_DIR}/config.yaml" '[.plugins[] | select(.name == "shared-guard")] | length == 0'

  # crossReplica applies after the shared plugins.
  sync=(--set router.epp.crossReplica.enabled=true --set router.epp.crossReplica.redis.address=redis.example:6379 --set router.epp.haMode=all-active --set router.epp.replicas=3)
  render -f "${TEMP_DIR}/shared.yaml" "${sync[@]}"
  selected_config "${TEMP_DIR}/config.yaml"
  assert_yaml "${TEMP_DIR}/config.yaml" '[.plugins[] | select(.name == "shared-tokens" or .type == "redis-syncer")] | length == 2'

  assert_rejected 'must be a map of plugin name' --set router.epp.sharedPlugins=invalid
  assert_rejected 'sharedPlugins.shared-tokens must be a map' --set router.epp.sharedPlugins.shared-tokens=invalid
  assert_rejected 'sharedPlugins.shared-tokens.type is required' --set router.epp.sharedPlugins.shared-tokens.parameters.modelName=m
  assert_rejected 'sharedPlugins.shared-tokens.name is not supported' --set router.epp.sharedPlugins.shared-tokens.type=token-producer --set router.epp.sharedPlugins.shared-tokens.name=other
  # The bundled default config declares a plugin named queue-scorer.
  assert_rejected 'sharedPlugins.queue-scorer conflicts with a plugin of the same name' --set router.epp.sharedPlugins.queue-scorer.type=prefix-cache-scorer
  assert_rejected 'already configures redis-syncer' "${sync[@]}" --set router.epp.sharedPlugins.redis-syncer.type=redis-syncer
  assert_rejected 'requires the selected pluginsConfigFile to be an llm-d.ai/v1 EndpointPickerConfig' -f "${SCRIPT_ROOT}/hack/testdata/plugins-config-base.yaml" --set router.epp.pluginsConfigFile=custom.yaml --set router.epp.pluginsConfig.kind=Other -f "${TEMP_DIR}/shared.yaml"
  assert_rejected 'requires the selected pluginsConfigFile to be an llm-d.ai/v1 EndpointPickerConfig' -f "${SCRIPT_ROOT}/hack/testdata/plugins-config-base.yaml" --set router.epp.pluginsConfigFile=custom.yaml --set router.epp.pluginsConfig.apiVersion=other/v1 -f "${TEMP_DIR}/shared.yaml"
  for flag in config-file config-text; do
    assert_rejected 'router.epp.sharedPlugins requires the chart-mounted config' -f "${TEMP_DIR}/shared.yaml" --set-string "router.epp.flags.${flag}=other"
  done
  assert_rejected 'sharedPlugins requires the selected pluginsConfigFile in the chart ConfigMap' -f "${TEMP_DIR}/shared.yaml" --set router.epp.pluginsConfigFile=missing.yaml
  echo "Shared plugins checks passed for ${chart}."
done

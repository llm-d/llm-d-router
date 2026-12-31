#!/usr/bin/env bash

# Copyright 2025 The Kubernetes Authors.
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

# The test tables are associative arrays, which bash 3.2 (/bin/bash on macOS) does not support.
if ((BASH_VERSINFO[0] < 4)); then
  echo "hack/verify-helm.sh requires bash 4 or newer, found ${BASH_VERSION}" >&2
  exit 1
fi

SCRIPT_ROOT=$(dirname "${BASH_SOURCE}")/..
GATEWAY_API_VERSION="${GATEWAY_API_VERSION:-$(awk '$1 == "sigs.k8s.io/gateway-api" {print $2; exit}' "${SCRIPT_ROOT}/go.mod")}"
GKE_GATEWAY_API_VERSION="${GKE_GATEWAY_API_VERSION:-v1.4.0}"
GIE_VERSION="${GIE_VERSION:-$(awk '$1 == "sigs.k8s.io/gateway-api-inference-extension" {print $2; exit}' "${SCRIPT_ROOT}/go.mod")}"
: "${GATEWAY_API_VERSION:?not set and not found in go.mod}" "${GIE_VERSION:?not set and not found in go.mod}"
HELM="${HELM:-${SCRIPT_ROOT}/bin/helm}"
KUBECTL_VALIDATE="${KUBECTL_VALIDATE:-${SCRIPT_ROOT}/bin/kubectl-validate}"
YQ="${YQ:-${SCRIPT_ROOT}/bin/yq}"
TEMP_DIR=$(mktemp -d)

make kubectl-validate

cleanup() {
  rm -rf "${TEMP_DIR}" || true
}
trap cleanup EXIT

fetch_crds() {
  local url="$1"
  curl -fsSL --retry 3 "${url}" -o "${TEMP_DIR}/$(basename "${url}")" || exit 1
}

# Use local 'config/crd/bases', run "make generate" to regenerate llm-d CRDs
cp "${SCRIPT_ROOT}/config/crd/bases/"*.yaml "${TEMP_DIR}/"
# GIE (Gateway API Inference Extension) CRDs - owned by upstream GIE
fetch_crds "https://raw.githubusercontent.com/kubernetes-sigs/gateway-api-inference-extension/refs/tags/${GIE_VERSION}/config/crd/bases/inference.networking.k8s.io_inferencepools.yaml"
fetch_crds "https://raw.githubusercontent.com/kubernetes-sigs/gateway-api-inference-extension/refs/tags/${GIE_VERSION}/config/crd/bases/inference.networking.x-k8s.io_inferencepoolimports.yaml"
# GW API CRD
fetch_crds "https://raw.githubusercontent.com/kubernetes-sigs/gateway-api/refs/tags/${GATEWAY_API_VERSION}/config/crd/standard/gateway.networking.k8s.io_httproutes.yaml"
# GKE CRD
fetch_crds "https://raw.githubusercontent.com/GoogleCloudPlatform/gke-gateway-api/refs/tags/${GKE_GATEWAY_API_VERSION}/config/crd/networking.gke.io_gcpbackendpolicies.yaml"
fetch_crds "https://raw.githubusercontent.com/GoogleCloudPlatform/gke-gateway-api/refs/tags/${GKE_GATEWAY_API_VERSION}/config/crd/networking.gke.io_healthcheckpolicies.yaml"

# Read the first argument, default to "ci" if not provided
MODE=${1:-ci}

if [ "$MODE" == "local" ]; then
  # Local Mode: Permissive. Updates lock file automatically.
  DEP_CMD="update"
  echo "🔸 MODE: Local (Dev) - Using 'helm dependency update'"
else
  # CI/CD Mode (Default): Strict. Fails if lock file is out of sync.
  DEP_CMD="build"
  echo "🔹 MODE: CI/CD (Strict) - Using 'helm dependency build'"
fi

# Checks the caller-auth Secret of the EPP in a rendered epp.yaml: with a Secret name, the EPP mounts it and
# the built-in config verifies with it; with an empty name, the render has no trace of it. The volume projects only
# the key that the config reads.
verify_caller_auth() {
  local epp_yaml="$1" secret_name="$2" key="$3"
  local epp='select(.kind == "Deployment" and .metadata.name == "release-name-epp") | .spec.template.spec'
  local volume mount secret_file
  volume="$("${YQ}" -N "${epp} | .volumes[] | select(.name == \"caller-auth\") | .secret | .secretName + \" \" + (.items | map(.key + \":\" + .path) | join(\",\"))" "${epp_yaml}")"
  mount="$("${YQ}" -N "${epp} | .containers[] | select(.name == \"epp\") | .volumeMounts[] | select(.name == \"caller-auth\") | .mountPath + \" \" + (.readOnly | tostring)" "${epp_yaml}")"
  secret_file="$("${YQ}" -N 'select(.kind == "ConfigMap" and .metadata.name == "release-name-epp") | .data["default-plugins.yaml"]' "${epp_yaml}" | "${YQ}" '.requestHandler.trustedCallerAuth.secretFile // ""')"
  local want_volume="" want_mount="" want_file=""
  if [ -n "${secret_name}" ]; then
    want_volume="${secret_name} secret:secret"
    want_mount="/etc/llm-d/caller-auth true"
    want_file="/etc/llm-d/caller-auth/secret"
  fi
  if [ "${volume}" != "${want_volume}" ] || [ "${mount}" != "${want_mount}" ] || [ "${secret_file}" != "${want_file}" ]; then
    echo "Validation failed: caller-auth volume '${volume}', mount '${mount}' or secretFile '${secret_file}' is wrong for test: ${key}"
    exit 1
  fi
}

verify_security_context() {
  local file="$1" deployment="$2" container="$3"
  local actual
  actual=$("${YQ}" -N "select(.kind == \"Deployment\" and .metadata.name == \"${deployment}\") | .spec.template.spec.containers[] | select(.name == \"${container}\") | .securityContext | (.allowPrivilegeEscalation | tostring) + \" \" + (.readOnlyRootFilesystem | tostring) + \" \" + (.runAsNonRoot | tostring) + \" \" + (.capabilities.drop | join(\",\"))" "${file}")
  if [ "${actual}" != "false true true ALL" ]; then
    echo "Validation failed: ${container} security context is '${actual}', want 'false true true ALL'"
    exit 1
  fi
}

verify_security_context_merge() {
  local file="$1" deployment="$2" container="$3" run_as_user="$4"
  local actual
  actual=$("${YQ}" -N "select(.kind == \"Deployment\" and .metadata.name == \"${deployment}\") | .spec.template.spec.containers[] | select(.name == \"${container}\") | .securityContext | (.allowPrivilegeEscalation | tostring) + \" \" + (.readOnlyRootFilesystem | tostring) + \" \" + (.runAsNonRoot | tostring) + \" \" + (.capabilities.drop | join(\",\")) + \" \" + (.runAsUser | tostring)" "${file}")
  if [ "${actual}" != "false true true ALL ${run_as_user}" ]; then
    echo "Validation failed: ${container} merged security context is '${actual}', want 'false true true ALL ${run_as_user}'"
    exit 1
  fi
}

verify_security_context_null_key() {
  local file="$1" deployment="$2" container="$3" key="$4" expected="$5"
  local actual
  actual=$("${YQ}" -N "select(.kind == \"Deployment\" and .metadata.name == \"${deployment}\") | .spec.template.spec.containers[] | select(.name == \"${container}\") | .securityContext | (.runAsNonRoot | tostring) + \" \" + (.capabilities.drop | join(\",\")) + \" keys:\" + (keys | sort | join(\",\"))" "${file}")
  if [ "${actual}" != "${expected}" ]; then
    echo "Validation failed: ${container} security context after nulling ${key} is '${actual}', want '${expected}'"
    exit 1
  fi
}

verify_security_context_absent() {
  local file="$1" deployment="$2" container="$3"
  local actual
  actual=$("${YQ}" -N "select(.kind == \"Deployment\" and .metadata.name == \"${deployment}\") | .spec.template.spec.containers[] | select(.name == \"${container}\") | has(\"securityContext\") | tostring" "${file}")
  if [ "${actual}" != "false" ]; then
    echo "Validation failed: ${container} rendered a securityContext that must be absent"
    exit 1
  fi
}

verify_security_context_capability_drop_absent() {
  local file="$1" deployment="$2" container="$3"
  local actual
  actual=$("${YQ}" -N "select(.kind == \"Deployment\" and .metadata.name == \"${deployment}\") | .spec.template.spec.containers[] | select(.name == \"${container}\") | .securityContext.capabilities | has(\"drop\") | tostring" "${file}")
  if [ "${actual}" != "false" ]; then
    echo "Validation failed: ${container} securityContext.capabilities.drop must be absent after setting it to null"
    exit 1
  fi
}

verify_network_policy() {
  local file="$1" name="$2" ports="$3" p2p_port="${4:-}" p2p_selector="${5:-}"
  local actual p2p_sources
  actual=$("${YQ}" -N "select(.kind == \"NetworkPolicy\" and .metadata.name == \"${name}\") | (.spec.policyTypes | join(\",\")) + \" \" + (.spec.ingress[0].ports | map(.port | tostring) | join(\",\"))" "${file}")
  if [ "${actual}" != "Ingress ${ports}" ]; then
    echo "Validation failed: NetworkPolicy ${name} is '${actual}', want 'Ingress ${ports}'"
    exit 1
  fi
  if [ -n "${p2p_port}" ]; then
    if [ -z "${p2p_selector}" ]; then
      echo "Validation failed: p2p selector is required for NetworkPolicy ${name}"
      exit 1
    fi
    p2p_sources=$("${YQ}" -N "select(.kind == \"NetworkPolicy\" and .metadata.name == \"${name}\") | .spec.ingress | map(select((.ports // []) | map(.port | tostring) | any_c(. == \"${p2p_port}\"))) | map(.from[0].podSelector.matchLabels | to_entries | map(.key + \"=\" + .value) | sort | join(\",\")) | join(\",\")" "${file}")
    if [ "${p2p_sources}" != "${p2p_selector}" ]; then
      echo "Validation failed: NetworkPolicy ${name} allows p2p port ${p2p_port} from '${p2p_sources}', want '${p2p_selector}'"
      exit 1
    fi
  fi
}

verify_network_policy_ports() {
  local file="$1" name="$2" expected="$3"
  local actual
  actual=$("${YQ}" -N "select(.kind == \"NetworkPolicy\" and .metadata.name == \"${name}\") | .spec.ingress[0].ports | map(.protocol + \":\" + (.port | tostring)) | join(\",\")" "${file}")
  if [ "${actual}" != "${expected}" ]; then
    echo "Validation failed: NetworkPolicy ${name} ports are '${actual}', want '${expected}'"
    exit 1
  fi
}

verify_network_policy_absent() {
  local file="$1"
  if [ "$(grep -c "^kind: NetworkPolicy$" "${file}")" != "0" ]; then
    echo "Validation failed: ${file} rendered a NetworkPolicy that must be absent"
    exit 1
  fi
}

declare -A test_cases_llm_d_router_gateway

# llm_d_router_gateway Helm Chart test cases
test_cases_llm_d_router_gateway["basic"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.epp.networkPolicy.enabled=true"
test_cases_llm_d_router_gateway["active-active-redis"]="--set router.epp.haMode=all-active --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.epp.pluginsConfigFile=payload-agnostic.yaml --set router.epp.crossReplica.enabled=true --set router.epp.crossReplica.redis.address=redis.example:6379 --set router.epp.crossReplica.redis.passwordSecretRef.name=redis-auth --set router.epp.crossReplica.redis.passwordSecretRef.key=password --set router.epp.replicas=3"
test_cases_llm_d_router_gateway["active-active-redis-hpa"]="--set router.epp.haMode=all-active --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.epp.pluginsConfigFile=payload-agnostic.yaml --set router.epp.crossReplica.enabled=true --set router.epp.crossReplica.redis.address=redis.example:6379 --set router.epp.crossReplica.redis.passwordSecretRef.name=redis-auth --set router.epp.crossReplica.redis.passwordSecretRef.key=password --set router.epp.autoscaling.enabled=true --set router.epp.autoscaling.minReplicas=2"
test_cases_llm_d_router_gateway["active-active-p2p"]="--set router.epp.haMode=all-active --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.epp.pluginsConfigFile=payload-agnostic.yaml --set router.epp.crossReplica.enabled=true --set router.epp.crossReplica.type=p2p --set router.epp.replicas=3"
test_cases_llm_d_router_gateway["active-active-p2p-policy-off"]="--set router.epp.haMode=all-active --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.epp.networkPolicy.enabled=false --set router.epp.pluginsConfigFile=payload-agnostic.yaml --set router.epp.crossReplica.enabled=true --set router.epp.crossReplica.type=p2p --set router.epp.replicas=3"
test_cases_llm_d_router_gateway["active-active-p2p-policy-null"]="--set router.epp.haMode=all-active --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.epp.networkPolicy.enabled=null --set router.epp.pluginsConfigFile=payload-agnostic.yaml --set router.epp.crossReplica.enabled=true --set router.epp.crossReplica.type=p2p --set router.epp.replicas=3"
test_cases_llm_d_router_gateway["basic-kubernetes-1.30"]="--kube-version 1.30.0 --set router.modelServers.matchLabels.app=llm-instance-gateway"
# The values that each coordinator render of the gateway chart needs.
coordinator_gateway_flags="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.coordinator.enabled=true --set router.epp.flags.allow-experimental-plugins=true --set router.callerAuth.secretName=caller-auth --set router.coordinator.config.gateway.address=http://my-gateway --set router.inferencePool.failureMode=FailClose --set httpRoute.create=true"
test_cases_llm_d_router_gateway["coordinator"]="${coordinator_gateway_flags} --set httpRoute.headerMatches.x-my-route=blue"
test_cases_llm_d_router_gateway["coordinator-gke"]="${coordinator_gateway_flags} --set provider.name=gke"
test_cases_llm_d_router_gateway["coordinator-per-role"]="${coordinator_gateway_flags} --set router.epp.networkPolicy.enabled=true --set router.coordinator.eppTopology=perRole --set router.inferenceObjectives[0].name=batch --set router.inferenceObjectives[0].priority=1"
test_cases_llm_d_router_gateway["coordinator-per-role-security-context-null"]="${coordinator_gateway_flags} --set router.coordinator.eppTopology=perRole --set router.epp.securityContext.allowPrivilegeEscalation=null"
test_cases_llm_d_router_gateway["coordinator-per-role-security-context-null-map"]="${coordinator_gateway_flags} --set router.coordinator.eppTopology=perRole --set router.epp.securityContext=null"
test_cases_llm_d_router_gateway["coordinator-per-role-network-policy-null-map"]="${coordinator_gateway_flags} --set router.coordinator.eppTopology=perRole --set router.epp.networkPolicy=null"
test_cases_llm_d_router_gateway["coordinator-per-role-p2p-policy-null"]="${coordinator_gateway_flags} --set router.epp.haMode=all-active --set router.epp.crossReplica.enabled=true --set router.epp.crossReplica.type=p2p --set router.epp.networkPolicy.enabled=null --set router.coordinator.eppTopology=perRole --set router.inferenceObjectives[0].name=batch --set router.inferenceObjectives[0].priority=1"
test_cases_llm_d_router_gateway["coordinator-per-role-gke"]="${coordinator_gateway_flags} --set router.coordinator.eppTopology=perRole --set provider.name=gke --set router.coordinator.roles.encode.enabled=true"
coordinator_frontend_flags="--kube-version 1.29.0 --set router.coordinator.frontend.enabled=true --set router.coordinator.frontend.image.registry=ghcr.io/llm-d --set router.coordinator.frontend.image.repository=frontend --set router.coordinator.frontend.image.tag=dev"
test_cases_llm_d_router_gateway["coordinator-loopback"]="${coordinator_gateway_flags} ${coordinator_frontend_flags} --set router.coordinator.config.pipeline.worker_protocol=grpc"
test_cases_llm_d_router_gateway["gke-provider"]="--set provider.name=gke --set router.modelServers.matchLabels.app=llm-instance-gateway"
test_cases_llm_d_router_gateway["vllm-grpc-gke"]="--set provider.name=gke --set router.modelServers.type=vllm --set router.modelServers.protocol=grpc --set router.modelServers.matchLabels.app=llm-instance-gateway"
test_cases_llm_d_router_gateway["vllm-grpc-override-gke"]="--set provider.name=gke --set router.modelServers.type=vllm --set router.modelServers.protocol=GRPC --set router.modelServers.grpcServiceName=vllm.grpc.engine.VllmEngine --set router.epp.parsers[0]=vllmgrpc-parser --set router.modelServers.matchLabels.app=llm-instance-gateway"
test_cases_llm_d_router_gateway["vllm-grpc-empty-service-gke"]="--set provider.name=gke --set router.modelServers.type=vllm --set router.modelServers.protocol=grpc --set router.modelServers.grpcServiceName= --set router.modelServers.matchLabels.app=llm-instance-gateway"
test_cases_llm_d_router_gateway["sglang-grpc-gke"]="--set provider.name=gke --set router.modelServers.type=sglang --set router.modelServers.protocol=grpc --set router.modelServers.matchLabels.app=llm-instance-gateway"
test_cases_llm_d_router_gateway["sglang-http"]="--set router.modelServers.type=sglang --set router.modelServers.matchLabels.app=llm-instance-gateway"
test_cases_llm_d_router_gateway["pdb"]="--set router.epp.haMode=leader-elected --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.epp.replicas=2 --set router.epp.podDisruptionBudget.enabled=true --set router.epp.podDisruptionBudget.minAvailable=1"
test_cases_llm_d_router_gateway["multiple-replicas"]="--set router.replicas=3 --set router.modelServers.matchLabels.app=llm-instance-gateway"
test_cases_llm_d_router_gateway["latency-predictor"]="--set router.latencyPredictor.enabled=true --set router.modelServers.matchLabels.app=llm-instance-gateway"
test_cases_llm_d_router_gateway["latency-predictor-service"]="--set router.latencyPredictor.enabled=true --set router.latencyPredictor.mode=service --set router.latencyPredictor.predictionServers.count=3 --set router.modelServers.matchLabels.app=llm-instance-gateway"
test_cases_llm_d_router_gateway["tokenizer-python"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.tokenizer.enabled=true --set router.tokenizer.modelName=test-model"
test_cases_llm_d_router_gateway["tokenizer-rust"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.tokenizer.enabled=true --set router.tokenizer.flavor=rust --set router.tokenizer.modelName=test-model"
test_cases_llm_d_router_gateway["image-digest"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.epp.image.digest=sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef --set router.tokenizer.enabled=true --set router.tokenizer.modelName=test-model --set router.tokenizer.image.digest=sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef --set router.latencyPredictor.enabled=true --set router.latencyPredictor.trainingServer.image.digest=sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef --set router.latencyPredictor.predictionServers.image.digest=sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
test_cases_llm_d_router_gateway["caller-auth"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.callerAuth.secretName=caller-auth"

# Run the install command in case this script runs from a different bash
# source (such as in the verify-all script)
make helm-install

echo "Processing dependencies for llm-d-router-gateway chart..."
${HELM} dependency ${DEP_CMD} ${SCRIPT_ROOT}/config/charts/llm-d-router-gateway
if [ $? -ne 0 ]; then
  echo "Helm dependency ${DEP_CMD} failed."
  exit 1
fi

# Checks the restart policy, ports and probes of the frontend sidecar, and server.loopback in the coordinator config.
verify_coordinator_frontend() {
  local epp_yaml="$1" key="$2" frontend_summary loopback_config expected_summary expected_loopback
  frontend_summary="$("${YQ}" 'select(.kind == "Deployment" and .metadata.name == "release-name-coordinator") | .spec.template.spec' "${epp_yaml}" \
    | "${YQ}" -o=json -I=0 '.initContainers[0] | [.restartPolicy, .ports, .startupProbe.exec.command[0], .livenessProbe.exec.command[0]]')"
  loopback_config="$("${YQ}" 'select(.kind == "ConfigMap" and .metadata.name == "release-name-coordinator") | .data["coordinator.yaml"]' "${epp_yaml}" | "${YQ}" -o=json -I=0 '.server.loopback')"
  case "${key}" in
    coordinator)
      expected_summary='[null,null,null,null]'
      expected_loopback='null' ;;
    coordinator-loopback)
      expected_summary='["Always",null,null,null]'
      expected_loopback='{"callback_addr":"127.0.0.1:8001","engine":"vllm","frontend_addr":"127.0.0.1:8000","max_inflight":0}' ;;
    coordinator-loopback-sglang)
      expected_summary='["Always",null,"/probe","/probe"]'
      expected_loopback='{"callback_addr":"127.0.0.1:8101","engine":"sglang","frontend_addr":"127.0.0.1:8100","max_inflight":16}' ;;
  esac
  if [ "${frontend_summary}" != "${expected_summary}" ] || [ "${loopback_config}" != "${expected_loopback}" ]; then
    echo "Validation failed: expected frontend sidecar ${expected_summary} with server.loopback ${expected_loopback}, got ${frontend_summary} with ${loopback_config} for test: ${key}"
    exit 1
  fi
}

# Running tests cases
echo "Running helm template command for llm-d-router-gateway chart..."
# Fails the gateway perRole case ${key} when the rendered value of $1 is not $3.
expect_per_role() {
  if [ "$2" != "$3" ]; then
    echo "Validation failed: the perRole topology rendered $1 as '$2' for test: ${key}"
    exit 1
  fi
}

# Loop through the keys of the associative array
for key in "${!test_cases_llm_d_router_gateway[@]}"; do
  echo "Running test: ${key}"
  output_dir="${SCRIPT_ROOT}/bin/llm-d-router-gateway-${key}"
  command="${HELM} template ${SCRIPT_ROOT}/config/charts/llm-d-router-gateway ${test_cases_llm_d_router_gateway[$key]} --output-dir=${output_dir}"
  echo "Executing: ${command}"
  ${command}
  if [ $? -ne 0 ]; then
    echo "Helm template command failed for test: ${key}"
    exit 1
  fi

  ${KUBECTL_VALIDATE} ${output_dir} --local-crds "${TEMP_DIR}"
  if [ $? -ne 0 ]; then
    echo "Kubectl validation failed for test: ${key}"
    exit 1
  fi

  if [ "${key}" == "caller-auth" ]; then
    verify_caller_auth "${output_dir}/llm-d-router-gateway/templates/epp.yaml" caller-auth "${key}"
  fi

  if [ "${key}" == "basic" ]; then
    verify_caller_auth "${output_dir}/llm-d-router-gateway/templates/epp.yaml" "" "${key}"
    verify_security_context "${output_dir}/llm-d-router-gateway/templates/epp.yaml" release-name-epp epp
    verify_network_policy "${output_dir}/llm-d-router-gateway/templates/epp.yaml" release-name-epp 9002,9003,9090
  fi
  if [ "${key}" == "active-active-p2p" ]; then
    verify_network_policy "${output_dir}/llm-d-router-gateway/templates/epp.yaml" release-name-epp 9002,9003,9090 9005 llm-d-router-gateway=release-name-epp
  fi
  if [ "${key}" == "active-active-p2p-policy-off" ]; then
    verify_network_policy_absent "${output_dir}/llm-d-router-gateway/templates/epp.yaml"
  fi
  if [ "${key}" == "active-active-p2p-policy-null" ]; then
    verify_network_policy "${output_dir}/llm-d-router-gateway/templates/epp.yaml" release-name-epp 9002,9003,9090 9005 llm-d-router-gateway=release-name-epp
  fi
  if [ "${key}" == "coordinator-per-role-security-context-null" ]; then
    verify_security_context_null_key "${output_dir}/llm-d-router-gateway/templates/epp.yaml" release-name-prefill-epp epp allowPrivilegeEscalation "true ALL keys:capabilities,readOnlyRootFilesystem,runAsNonRoot"
    verify_security_context_null_key "${output_dir}/llm-d-router-gateway/templates/epp.yaml" release-name-decode-epp epp allowPrivilegeEscalation "true ALL keys:capabilities,readOnlyRootFilesystem,runAsNonRoot"
  fi
  if [ "${key}" == "coordinator-per-role-security-context-null-map" ]; then
    verify_security_context_absent "${output_dir}/llm-d-router-gateway/templates/epp.yaml" release-name-prefill-epp epp
    verify_security_context_absent "${output_dir}/llm-d-router-gateway/templates/epp.yaml" release-name-decode-epp epp
  fi
  if [ "${key}" == "coordinator-per-role-network-policy-null-map" ]; then
    verify_network_policy_absent "${output_dir}/llm-d-router-gateway/templates/epp.yaml"
  fi
  if [ "${key}" == "coordinator-per-role-p2p-policy-null" ]; then
    verify_network_policy "${output_dir}/llm-d-router-gateway/templates/epp.yaml" release-name-prefill-epp 9002,9003,9090 9005 llm-d-router-gateway=release-name-prefill-epp
    verify_network_policy "${output_dir}/llm-d-router-gateway/templates/epp.yaml" release-name-decode-epp 9002,9003,9090 9005 llm-d-router-gateway=release-name-decode-epp
  fi

  if [ "${key}" == "vllm-grpc-gke" ]; then
    epp_yaml="${output_dir}/llm-d-router-gateway/templates/epp.yaml"
    gke_yaml="${output_dir}/llm-d-router-gateway/templates/gke.yaml"
    if ! grep -q "pluginRef: vllminference-parser" "${epp_yaml}" || ! grep -q "pluginRef: vllmgrpc-parser" "${epp_yaml}" || ! grep -q "pluginRef: passthrough-parser" "${epp_yaml}"; then
      echo "Validation failed: vllminference-parser, vllmgrpc-parser, and passthrough-parser not found in rendered output for test: ${key}"
      exit 1
    fi
    if ! grep -q 'appProtocol: "kubernetes.io/h2c"' "${epp_yaml}"; then
      echo "Validation failed: h2c appProtocol not found in InferencePool for test: ${key}"
      exit 1
    fi
    if ! grep -q "type: GRPC" "${gke_yaml}" || grep -q "grpcServiceName:" "${gke_yaml}"; then
      echo "Validation failed: default vLLM gRPC HealthCheckPolicy did not omit grpcServiceName for test: ${key}"
      exit 1
    fi
  fi

  if [ "${key}" == "coordinator" ]; then
    epp_yaml="${output_dir}/llm-d-router-gateway/templates/epp.yaml"
    # The Service has a cluster IP, because it is a route backend, and the coordinator serves plaintext HTTP/2 to the Gateway, which gRPC calls need.
    if [ "$("${YQ}" -N 'select(.kind == "Service" and .metadata.name == "release-name-coordinator") | (.spec | has("clusterIP") | tostring) + " " + .spec.ports[0].name + " " + .spec.ports[0].appProtocol' "${epp_yaml}")" != "false http kubernetes.io/h2c" ] \
      || ! grep -q "address: http://my-gateway$" "${epp_yaml}" || ! grep -q "secure_serving: false" "${epp_yaml}" \
      || ! grep -q "auth_secret_file: /etc/llm-d/caller-auth/secret" "${epp_yaml}"; then
      echo "Validation failed: the coordinator Service or config does not fit a Gateway for test: ${key}"
      exit 1
    fi
  fi

  if [ "${key}" == "coordinator" ] || [ "${key}" == "coordinator-loopback" ]; then
    verify_coordinator_frontend "${output_dir}/llm-d-router-gateway/templates/epp.yaml" "${key}"
  fi

  if [ "${key}" == "coordinator" ] || [ "${key}" == "coordinator-gke" ]; then
    route_yaml="${output_dir}/llm-d-router-gateway/templates/httproute.yaml"
    # The client route goes to the coordinator, and each call of the coordinator goes to the pool. Each match keeps the header matches of the user, if any.
    user_header=""
    if [ "${key}" == "coordinator" ]; then
      user_header="x-my-route=blue"
    fi
    route_backends=$("${YQ}" -N 'select(.kind == "HTTPRoute") | .metadata.name + " " + .spec.rules[0].backendRefs[0].kind + "/" + .spec.rules[0].backendRefs[0].name + ":" + (.spec.rules[0].backendRefs[0].port // "" | tostring) + " " + ([.spec.rules[0].matches[] | (.headers // []) | map(.name + "=" + .value) | join("&")] | unique | join(","))' "${route_yaml}" | LC_ALL=C sort)
    if [ "${route_backends}" != "release-name Service/release-name-coordinator:8081 ${user_header}
release-name-decode InferencePool/release-name: x-llm-d-epp-profile=decode${user_header:+&${user_header}}
release-name-encode InferencePool/release-name: x-llm-d-epp-profile=encode${user_header:+&${user_header}}
release-name-prefill InferencePool/release-name: x-llm-d-epp-profile=prefill${user_header:+&${user_header}}" ] \
      || [ "$("${YQ}" -N 'select(.kind == "HTTPRoute") | .spec.rules[0].matches | map(.path.type + .path.value) | join(",")' "${route_yaml}" | sort -u | wc -l)" -ne 1 ]; then
      echo "Validation failed: the HTTPRoutes of the coordinator are wrong for test: ${key}:"
      echo "${route_backends}"
      exit 1
    fi
  fi

  if [ "${key}" == "coordinator-per-role" ]; then
    epp_yaml="${output_dir}/llm-d-router-gateway/templates/epp.yaml"
    # One EPP and one pool for each enabled role, none for the release, and no Service for a proxy.
    expect_per_role "the NetworkPolicies" "$("${YQ}" -N 'select(.kind == "NetworkPolicy") | .metadata.name' "${epp_yaml}" | sort | tr '\n' ' ')" "release-name-decode-epp release-name-prefill-epp "
    expect_per_role "the Deployments" "$("${YQ}" -N 'select(.kind == "Deployment") | .metadata.name' "${epp_yaml}" | sort | tr '\n' ' ')" "release-name-coordinator release-name-decode-epp release-name-prefill-epp "
    expect_per_role "the Services" "$("${YQ}" -N 'select(.kind == "Service") | .metadata.name' "${epp_yaml}" | sort | tr '\n' ' ')" "release-name-coordinator release-name-decode-epp release-name-prefill-epp "
    expect_per_role "the InferencePools" "$("${YQ}" -N 'select(.kind == "InferencePool") | .metadata.name + " " + (.spec.selector.matchLabels | to_entries | map(.key + "=" + .value) | sort | join("&")) + " " + .spec.endpointPickerRef.name + " " + .spec.endpointPickerRef.failureMode' "${epp_yaml}" | sort | tr '\n' ',')" "release-name-decode app=llm-instance-gateway&llm-d.ai/role=decode release-name-decode-epp FailClose,release-name-prefill app=llm-instance-gateway&llm-d.ai/role=prefill release-name-prefill-epp FailClose,"
    expect_per_role "the InferenceObjective" "$("${YQ}" -N 'select(.kind == "InferenceObjective") | .apiVersion + " " + ((.spec.poolRefs // []) | map(.name) | join(","))' "${epp_yaml}")" "llm-d.ai/v1 release-name-prefill,release-name-decode"
    expect_per_role "the Roles" "$("${YQ}" -N 'select(.kind == "Role") | .metadata.name' "${output_dir}/llm-d-router-gateway/templates/rbac.yaml" | sort | tr '\n' ' ')" "release-name-decode-epp-non-sa release-name-decode-epp-sa release-name-prefill-epp-non-sa release-name-prefill-epp-sa "
    for role in prefill decode; do
      # Each EPP watches the pool of its role and has the scheduling profile of its role only.
      expect_per_role "the --pool-name of the ${role} EPP" "$("${YQ}" -N "select(.kind == \"Deployment\" and .metadata.name == \"release-name-${role}-epp\") | .spec.template.spec.containers[0].args | join(\" \")" "${epp_yaml}" | grep -o -- '--pool-name[ =][^ ]*' | sed 's/.*[ =]//')" "release-name-${role}"
      expect_per_role "the scheduling profiles of the ${role} EPP" "$("${YQ}" "select(.kind == \"ConfigMap\" and .metadata.name == \"release-name-${role}-epp\") | .data[\"default-plugins.yaml\"]" "${epp_yaml}" | "${YQ}" '.schedulingProfiles | map(.name) | join(",")')" "${role}"
    done
    # Each call goes to the pool of its role. The decode pool also takes the calls of a role that is not enabled.
    route_backends=$("${YQ}" -N 'select(.kind == "HTTPRoute") | .metadata.name + " " + .spec.rules[0].backendRefs[0].kind + "/" + .spec.rules[0].backendRefs[0].name + " [" + ([.spec.rules[0].matches[] | (.headers // []) | map(.name + "=" + .value) | join("&")] | unique | join(",")) + "]"' "${output_dir}/llm-d-router-gateway/templates/httproute.yaml" | LC_ALL=C sort)
    if [ "${route_backends}" != "release-name Service/release-name-coordinator []
release-name-decode InferencePool/release-name-decode [x-llm-d-epp-profile=decode]
release-name-encode InferencePool/release-name-decode [x-llm-d-epp-profile=encode]
release-name-prefill InferencePool/release-name-prefill [x-llm-d-epp-profile=prefill]" ]; then
      echo "Validation failed: the HTTPRoutes do not send each call to the pool of its role for test: ${key}:"
      echo "${route_backends}"
      exit 1
    fi
  fi

  if [ "${key}" == "coordinator-per-role-gke" ]; then
    # Each pool has its GKE policies.
    expect_per_role "the GKE policies of the pools" "$("${YQ}" -N 'select(.spec.targetRef.kind == "InferencePool") | .kind + "/" + .metadata.name + ">" + .spec.targetRef.name' "${output_dir}/llm-d-router-gateway/templates/gke.yaml" | sort | tr '\n' ' ')" "GCPBackendPolicy/release-name-decode>release-name-decode GCPBackendPolicy/release-name-encode>release-name-encode GCPBackendPolicy/release-name-prefill>release-name-prefill HealthCheckPolicy/release-name-decode>release-name-decode HealthCheckPolicy/release-name-encode>release-name-encode HealthCheckPolicy/release-name-prefill>release-name-prefill "
  fi

  if [[ "${key}" == coordinator-per-role* ]]; then
    duplicates=$("${YQ}" -N 'select(.kind) | .kind + "/" + .metadata.name' "${output_dir}"/llm-d-router-gateway/templates/*.yaml | sort | uniq -d)
    if [ -n "${duplicates}" ]; then
      echo "Validation failed: the perRole topology rendered an object twice for test: ${key}: ${duplicates}"
      exit 1
    fi
  fi

  if [ "${key}" == "coordinator-gke" ] && grep -q "timeouts:" "${output_dir}/llm-d-router-gateway/templates/httproute.yaml"; then
    echo "Validation failed: a GKE HTTPRoute has timeouts for test: ${key}"
    exit 1
  fi

  if [ "${key}" == "vllm-grpc-override-gke" ]; then
    epp_yaml="${output_dir}/llm-d-router-gateway/templates/epp.yaml"
    gke_yaml="${output_dir}/llm-d-router-gateway/templates/gke.yaml"
    if ! grep -q "pluginRef: vllmgrpc-parser" "${epp_yaml}" || grep -q "pluginRef: vllminference-parser" "${epp_yaml}"; then
      echo "Validation failed: explicit router.epp.parsers override not respected for test: ${key}"
      exit 1
    fi
    if ! grep -q 'appProtocol: "kubernetes.io/h2c"' "${epp_yaml}"; then
      echo "Validation failed: uppercase protocol=GRPC did not set h2c appProtocol for test: ${key}"
      exit 1
    fi
    if ! grep -q 'grpcServiceName: "vllm.grpc.engine.VllmEngine"' "${gke_yaml}"; then
      echo "Validation failed: explicit router.modelServers.grpcServiceName override not respected for test: ${key}"
      exit 1
    fi
  fi

  if [ "${key}" == "vllm-grpc-empty-service-gke" ]; then
    gke_yaml="${output_dir}/llm-d-router-gateway/templates/gke.yaml"
    if ! grep -q "type: GRPC" "${gke_yaml}" || grep -q "grpcServiceName:" "${gke_yaml}"; then
      echo "Validation failed: empty router.modelServers.grpcServiceName did not omit grpcServiceName on GRPC HealthCheckPolicy for test: ${key}"
      exit 1
    fi
  fi

  if [ "${key}" == "sglang-grpc-gke" ]; then
    epp_yaml="${output_dir}/llm-d-router-gateway/templates/epp.yaml"
    gke_yaml="${output_dir}/llm-d-router-gateway/templates/gke.yaml"
    if ! grep -q "pluginRef: sglanggrpc-parser" "${epp_yaml}" || ! grep -q "pluginRef: passthrough-parser" "${epp_yaml}"; then
      echo "Validation failed: sglanggrpc-parser and passthrough-parser not found in rendered output for test: ${key}"
      exit 1
    fi
    if ! grep -q 'appProtocol: "kubernetes.io/h2c"' "${epp_yaml}"; then
      echo "Validation failed: h2c appProtocol not found in InferencePool for test: ${key}"
      exit 1
    fi
    if ! grep -q "type: GRPC" "${gke_yaml}" || grep -q "grpcServiceName:" "${gke_yaml}"; then
      echo "Validation failed: default SGLang gRPC HealthCheckPolicy did not omit grpcServiceName for test: ${key}"
      exit 1
    fi
  fi

  if [ "${key}" == "sglang-http" ]; then
    epp_yaml="${output_dir}/llm-d-router-gateway/templates/epp.yaml"
    for parser in openai-parser anthropic-parser sglanghttp-parser systemone-parser passthrough-parser; do
      if ! grep -q "pluginRef: ${parser}" "${epp_yaml}"; then
        echo "Validation failed: ${parser} not found in rendered output for test: ${key}"
        exit 1
      fi
    done
  fi

  if [ "${key}" == "pdb" ]; then
    epp_yaml="${output_dir}/llm-d-router-gateway/templates/epp.yaml"
    if ! grep -q "kind: PodDisruptionBudget" "${epp_yaml}"; then
      echo "Validation failed: PodDisruptionBudget not found in rendered output for test: ${key}"
      exit 1
    fi
    if ! grep -q "minAvailable: 1" "${epp_yaml}"; then
      echo "Validation failed: PodDisruptionBudget minAvailable not rendered for test: ${key}"
      exit 1
    fi
  fi

  if [ "${key}" == "latency-predictor-service" ]; then
    epp_yaml="${output_dir}/llm-d-router-gateway/templates/epp.yaml"
    for resource in Deployment/release-name-latency-training Service/release-name-latency-training \
                    Deployment/release-name-latency-prediction Service/release-name-latency-prediction; do
      # Match kind and metadata.name inside the same YAML document.
      if ! awk -v kind="${resource%%/*}" -v name="${resource#*/}" '
        /^---/ { if (k && n) found = 1; k = 0; n = 0; next }
        $0 == "kind: " kind { k = 1 }
        $0 == "  name: " name { n = 1 }
        END { if (k && n) found = 1; exit !found }' "${epp_yaml}"; then
        echo "Validation failed: ${resource} not found in rendered output for test: ${key}"
        exit 1
      fi
    done
    if ! grep -q 'value: "http://release-name-latency-prediction.default.svc.cluster.local:8001"' "${epp_yaml}"; then
      echo "Validation failed: EPP PREDICTION_SERVER_URL does not point at the prediction Service for test: ${key}"
      exit 1
    fi
    if grep -q "localhost:8001" "${epp_yaml}"; then
      echo "Validation failed: sidecar prediction URL rendered in service mode for test: ${key}"
      exit 1
    fi
  fi

  if [ "${key}" == "tokenizer-rust" ]; then
    if ! grep -q "vllm-rs" "${output_dir}/llm-d-router-gateway/templates/epp.yaml"; then
      echo "Validation failed: vllm-rs not found in rendered output for test: ${key}"
      exit 1
    fi
  fi
  if [ "${key}" == "tokenizer-python" ]; then
    if ! grep -q "vllm" "${output_dir}/llm-d-router-gateway/templates/epp.yaml" || ! grep -q "launch" "${output_dir}/llm-d-router-gateway/templates/epp.yaml"; then
      echo "Validation failed: vllm launch not found in rendered output for test: ${key}"
      exit 1
    fi
  fi

  if [ "${key}" == "image-digest" ]; then
    epp_yaml="${output_dir}/llm-d-router-gateway/templates/epp.yaml"
    for image in ghcr.io/llm-d/llm-d-router-endpoint-picker docker.io/vllm/vllm-openai-cpu \
                 ghcr.io/llm-d/llm-d-latency-predictor-training-server ghcr.io/llm-d/llm-d-latency-predictor-prediction-server; do
      if ! grep -q "image: ${image}@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef$" "${epp_yaml}"; then
        echo "Validation failed: ${image} not pinned by digest for test: ${key}"
        exit 1
      fi
    done
    if grep -E -q "image: [^ ]+:[^ /@]+@sha256:" "${epp_yaml}"; then
      echo "Validation failed: an image renders with both a tag and a digest for test: ${key}"
      exit 1
    fi
  fi

  echo "Test case ${key} passed validation."
done

# Fails unless rendering the chart fails with <message> in the error.
# Usage: expect_reject <chart> <message> <helm args...>
expect_reject() {
  local chart="$1" message="$2"
  shift 2
  if "${HELM}" template "${SCRIPT_ROOT}/config/charts/${chart}" "$@" > /dev/null 2> "${TEMP_DIR}/reject.log"; then
    echo "Helm template (${chart}) unexpectedly succeeded: $*"
    exit 1
  fi
  if ! grep -Fq -- "${message}" "${TEMP_DIR}/reject.log"; then
    echo "Helm template (${chart}) failed for '$*' without '${message}':"
    cat "${TEMP_DIR}/reject.log"
    exit 1
  fi
}

echo "Verifying an invalid image digest fails the render..."
for bad_digest in "sha256:abc" "sha256:0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef" "not-a-digest"; do
  expect_reject llm-d-router-gateway "router.epp.image.digest must be" \
    --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.epp.image.digest="${bad_digest}"
done

echo "Verifying latency predictor service mode keeps EPP config checksum and scheduling..."
lp_service_args="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.latencyPredictor.enabled=true --set router.latencyPredictor.mode=service"
epp_checksum() {
  ${HELM} template lp ${SCRIPT_ROOT}/config/charts/llm-d-router-gateway ${lp_service_args} "$@" \
    | awk '/^kind: Deployment/{d=1} /^---/{d=0} d && /^  name: lp-epp$/{e=1} e && /checksum\/config:/{print $2; exit}'
}
lp_base_checksum=$(epp_checksum)
if [ -z "${lp_base_checksum}" ] || [ "${lp_base_checksum}" != "$(epp_checksum --set router.latencyPredictor.predictionServers.config.UVICORN_WORKERS=4)" ]; then
  echo "Latency predictor service mode: a prediction-server-only config change altered the EPP config checksum"
  exit 1
fi
lp_tolerations_render="${TEMP_DIR}/latency-predictor-service-tolerations.yaml"
${HELM} template lp ${SCRIPT_ROOT}/config/charts/llm-d-router-gateway ${lp_service_args} \
  --set 'router.epp.tolerations[0].key=dedicated' --set 'router.epp.tolerations[0].operator=Exists' > "${lp_tolerations_render}"
if [ "$(grep -c -- '- key: dedicated' "${lp_tolerations_render}")" -ne 3 ]; then
  echo "Latency predictor service mode: predictor Deployments did not inherit router.epp.tolerations"
  exit 1
fi

echo "Verifying GKE Gateway monitoring defaults to Prometheus Operator..."
gke_monitoring_render_output="${TEMP_DIR}/llm-d-router-gateway-gke-monitoring-render.yaml"
gke_monitoring_render_command="${HELM} template gke-monitoring ${SCRIPT_ROOT}/config/charts/llm-d-router-gateway --set provider.name=gke --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.monitoring.prometheus.enabled=true --set router.monitoring.prometheus.auth.enabled=false > ${gke_monitoring_render_output}"
echo "Executing: ${gke_monitoring_render_command}"
eval "${gke_monitoring_render_command}"
if ! grep -q -- '^kind: ServiceMonitor$' "${gke_monitoring_render_output}"; then
  echo "GKE Gateway monitoring did not render a ServiceMonitor when the monitoring provider was unset"
  exit 1
fi
if grep -q -- '^kind: PodMonitoring$' "${gke_monitoring_render_output}"; then
  echo "GKE Gateway monitoring unexpectedly rendered PodMonitoring when the monitoring provider was unset"
  exit 1
fi
if grep -Eq -- '^kind: ClusterRole(Binding)?$' "${gke_monitoring_render_output}"; then
  echo "GKE Gateway monitoring unexpectedly rendered cluster RBAC when Prometheus authentication was disabled"
  exit 1
fi

echo "Verifying the EPP ServiceMonitor scrapes every metrics Service of a release under one job..."
servicemonitor_job_render_output="${TEMP_DIR}/llm-d-router-gateway-servicemonitor-job-render.yaml"
servicemonitor_job_render_command="${HELM} template sm-job ${SCRIPT_ROOT}/config/charts/llm-d-router-gateway --set provider.name=gke --set router.epp.haMode=gke-preferred-backends --set provider.gke.preferredBackends.preferredReplicas=2 --set provider.gke.preferredBackends.defaultReplicas=2 --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.monitoring.prometheus.enabled=true --set router.monitoring.prometheus.auth.enabled=false > ${servicemonitor_job_render_output}"
echo "Executing: ${servicemonitor_job_render_command}"
eval "${servicemonitor_job_render_command}"
metrics_services='select(.kind == "Service" and (.spec.ports | any_c(.name == "http-metrics")))'
job_label=$("${YQ}" -N 'select(.kind == "ServiceMonitor") | .spec.jobLabel' "${servicemonitor_job_render_output}")
metrics_service_count=$("${YQ}" -N "${metrics_services} | .metadata.name" "${servicemonitor_job_render_output}" | wc -l | tr -d ' ')
if [ "${metrics_service_count}" -ne 4 ]; then
  echo "GKE preferred backends with 2 preferred and 2 default replicas rendered ${metrics_service_count} EPP metrics Services, expected 4"
  exit 1
fi
expected_job="sm-job-epp"
job_values=$(JOB_LABEL="${job_label}" "${YQ}" -N "${metrics_services} | .metadata.labels[strenv(JOB_LABEL)]" "${servicemonitor_job_render_output}" | sort -u | tr '\n' ' ')
if [ "${job_values}" != "${expected_job} " ]; then
  echo "ServiceMonitor jobLabel '${job_label}' must give all EPP metrics Services of the release the job ${expected_job}, got: ${job_values}"
  exit 1
fi

echo "Verifying Prometheus authentication renders cluster RBAC..."
prometheus_auth_render_output="${TEMP_DIR}/llm-d-router-gateway-prometheus-auth-render.yaml"
prometheus_auth_render_command="${HELM} template prometheus-auth ${SCRIPT_ROOT}/config/charts/llm-d-router-gateway --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.monitoring.prometheus.enabled=true --set router.monitoring.prometheus.auth.enabled=true > ${prometheus_auth_render_output}"
echo "Executing: ${prometheus_auth_render_command}"
eval "${prometheus_auth_render_command}"
if ! grep -q -- '^kind: ClusterRole$' "${prometheus_auth_render_output}"; then
  echo "Prometheus authentication did not render a ClusterRole"
  exit 1
fi
if ! grep -q -- '^kind: ClusterRoleBinding$' "${prometheus_auth_render_output}"; then
  echo "Prometheus authentication did not render a ClusterRoleBinding"
  exit 1
fi

echo "Verifying explicit GMP monitoring renders PodMonitoring..."
gmp_monitoring_render_output="${TEMP_DIR}/llm-d-router-gateway-gmp-monitoring-render.yaml"
gmp_monitoring_render_command="${HELM} template gmp-monitoring ${SCRIPT_ROOT}/config/charts/llm-d-router-gateway --set provider.name=gke --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.monitoring.provider.name=gmp --set router.monitoring.prometheus.enabled=true --set router.monitoring.prometheus.auth.enabled=true > ${gmp_monitoring_render_output}"
echo "Executing: ${gmp_monitoring_render_command}"
eval "${gmp_monitoring_render_command}"
if ! grep -q -- '^kind: PodMonitoring$' "${gmp_monitoring_render_output}"; then
  echo "Explicit GMP monitoring did not render PodMonitoring"
  exit 1
fi
if grep -q -- '^kind: ServiceMonitor$' "${gmp_monitoring_render_output}"; then
  echo "Explicit GMP monitoring unexpectedly rendered ServiceMonitor"
  exit 1
fi

declare -A test_cases_llm_d_router_standalone

# llm_d_router_standalone Helm Chart test cases
test_cases_llm_d_router_standalone["basic"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.epp.networkPolicy.enabled=true"
test_cases_llm_d_router_standalone["security-context-merge"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.epp.securityContext.runAsUser=10000 --set router.proxy.securityContext.runAsUser=10001"
test_cases_llm_d_router_standalone["security-context-null"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.epp.securityContext.allowPrivilegeEscalation=null --set router.proxy.securityContext.readOnlyRootFilesystem=null"
test_cases_llm_d_router_standalone["security-context-null-nested-key"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.epp.securityContext.capabilities.drop=null --set router.proxy.securityContext.capabilities.drop=null"
test_cases_llm_d_router_standalone["security-context-null-map"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.epp.securityContext=null --set router.proxy.securityContext=null"
test_cases_llm_d_router_standalone["caller-auth"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.callerAuth.secretName=caller-auth"
test_cases_llm_d_router_standalone["pdb"]="--set router.epp.haMode=leader-elected --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.epp.replicas=2 --set router.epp.podDisruptionBudget.enabled=true --set router.epp.podDisruptionBudget.minAvailable=1"
test_cases_llm_d_router_standalone["pdb-proxy-service"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.proxy.mode=service --set router.proxy.podDisruptionBudget.enabled=true --set router.proxy.podDisruptionBudget.maxUnavailable=1"
test_cases_llm_d_router_standalone["active-active-redis"]="--set router.epp.haMode=all-active --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.epp.pluginsConfigFile=payload-agnostic.yaml --set router.epp.crossReplica.enabled=true --set router.epp.crossReplica.redis.address=redis.example:6379 --set router.epp.crossReplica.redis.passwordSecretRef.name=redis-auth --set router.epp.crossReplica.redis.passwordSecretRef.key=password --set router.epp.replicas=3"
test_cases_llm_d_router_standalone["active-active-redis-hpa"]="--set router.epp.haMode=all-active --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.epp.pluginsConfigFile=payload-agnostic.yaml --set router.epp.crossReplica.enabled=true --set router.epp.crossReplica.redis.address=redis.example:6379 --set router.epp.crossReplica.redis.passwordSecretRef.name=redis-auth --set router.epp.crossReplica.redis.passwordSecretRef.key=password --set router.epp.autoscaling.enabled=true --set router.epp.autoscaling.minReplicas=2"
test_cases_llm_d_router_standalone["active-active-p2p"]="--set router.epp.haMode=all-active --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.epp.pluginsConfigFile=payload-agnostic.yaml --set router.epp.crossReplica.enabled=true --set router.epp.crossReplica.type=p2p --set router.epp.replicas=3"
test_cases_llm_d_router_standalone["active-active-p2p-policy-off"]="--set router.epp.haMode=all-active --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.epp.networkPolicy.enabled=false --set router.epp.pluginsConfigFile=payload-agnostic.yaml --set router.epp.crossReplica.enabled=true --set router.epp.crossReplica.type=p2p --set router.epp.replicas=3"
test_cases_llm_d_router_standalone["active-active-p2p-policy-null"]="--set router.epp.haMode=all-active --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.epp.networkPolicy.enabled=null --set router.epp.pluginsConfigFile=payload-agnostic.yaml --set router.epp.crossReplica.enabled=true --set router.epp.crossReplica.type=p2p --set router.epp.replicas=3"
test_cases_llm_d_router_standalone["network-policy-service"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.epp.networkPolicy.enabled=true --set router.proxy.mode=service"
test_cases_llm_d_router_standalone["network-policy-proxy-ports"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.epp.networkPolicy.enabled=true --set router.extraServicePorts=null --set router.proxy.metricsPort=19002 --set router.proxy.ports[0].containerPort=8081 --set router.proxy.ports[0].name=http-8081 --set router.proxy.ports[1].containerPort=19001 --set router.proxy.ports[1].name=readiness --set router.proxy.ports[2].containerPort=19002 --set router.proxy.ports[2].name=prometheus --set router.proxy.ports[3].containerPort=19000 --set router.proxy.ports[3].name=envoy-admin"
test_cases_llm_d_router_standalone["network-policy-udp-service-port"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.epp.networkPolicy.enabled=true --set router.extraServicePorts[0].name=http --set router.extraServicePorts[0].port=8081 --set router.extraServicePorts[0].targetPort=8081 --set router.extraServicePorts[1].name=metrics-udp --set router.extraServicePorts[1].port=19002 --set router.extraServicePorts[1].protocol=UDP --set router.extraServicePorts[1].targetPort=19001"
test_cases_llm_d_router_standalone["network-policy-proxy-metrics-port-undeclared"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.epp.networkPolicy.enabled=true --set router.extraServicePorts=null --set router.proxy.metricsPort=19002 --set router.proxy.ports[0].containerPort=8081 --set router.proxy.ports[0].name=http-8081 --set router.proxy.ports[1].containerPort=19001 --set router.proxy.ports[1].name=readiness --set router.proxy.ports[2].containerPort=19000 --set router.proxy.ports[2].name=envoy-admin"
test_cases_llm_d_router_standalone["gke-provider"]="--set provider.name=gke --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false"
test_cases_llm_d_router_standalone["latency-predictor"]="--set router.latencyPredictor.enabled=true --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false"
test_cases_llm_d_router_standalone["latency-predictor-service"]="--set router.latencyPredictor.enabled=true --set router.latencyPredictor.mode=service --set router.latencyPredictor.predictionServers.count=3 --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false"
test_cases_llm_d_router_standalone["llm-d-router-gateway"]="--set router.inferencePool.create=true --set router.modelServers.matchLabels.app=llm-instance-gateway"
test_cases_llm_d_router_standalone["agentgateway"]="--set router.proxy.proxyType=agentgateway --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set 'router.modelServers.targetPorts[0].number=8000'"
test_cases_llm_d_router_standalone["agentgateway-network-policy"]="--set router.proxy.proxyType=agentgateway --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.epp.networkPolicy.enabled=true --set 'router.modelServers.targetPorts[0].number=8000'"
test_cases_llm_d_router_standalone["proxy-service"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.proxy.mode=service --set router.proxy.replicas=3"
test_cases_llm_d_router_standalone["proxy-service-scheduling"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.proxy.mode=service --set router.epp.nodeSelector.pool=router --set router.proxy.nodeSelector.pool=router --set-json router.proxy.tolerations=[{\"key\":\"dedicated\",\"operator\":\"Exists\",\"effect\":\"NoSchedule\"}] --set-json router.proxy.affinity={\"podAntiAffinity\":{\"preferredDuringSchedulingIgnoredDuringExecution\":[{\"weight\":100,\"podAffinityTerm\":{\"topologyKey\":\"kubernetes.io/hostname\",\"labelSelector\":{\"matchLabels\":{\"llm-d-router-proxy\":\"release-name-proxy\"}}}}]}}"
test_cases_llm_d_router_standalone["proxy-service-pod-settings"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.proxy.mode=service --set router.proxy.podAnnotations.team=router --set router.proxy.podSecurityContext.runAsUser=65532"
test_cases_llm_d_router_standalone["proxy-service-rollout"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.proxy.mode=service --set router.epp.minReadySeconds=30 --set router.proxy.minReadySeconds=10 --set router.proxy.deploymentStrategy.type=RollingUpdate --set router.proxy.deploymentStrategy.rollingUpdate.maxUnavailable=0 --set router.proxy.deploymentStrategy.rollingUpdate.maxSurge=1"
test_cases_llm_d_router_standalone["pod-placement"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.proxy.mode=service --set router.epp.priorityClassName=router-critical --set router.proxy.priorityClassName=router-critical --set router.epp.podLabels.team=router --set router.proxy.podLabels.team=router --set-json router.epp.topologySpreadConstraints=[{\"maxSkew\":1,\"topologyKey\":\"topology.kubernetes.io/zone\",\"whenUnsatisfiable\":\"ScheduleAnyway\",\"labelSelector\":{\"matchLabels\":{\"llm-d-router-standalone\":\"release-name-epp\"}}}] --set-json router.proxy.topologySpreadConstraints=[{\"maxSkew\":1,\"topologyKey\":\"topology.kubernetes.io/zone\",\"whenUnsatisfiable\":\"ScheduleAnyway\",\"labelSelector\":{\"matchLabels\":{\"llm-d-router-proxy\":\"release-name-proxy\"}}}]"
test_cases_llm_d_router_standalone["pod-placement-statefulset"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.proxy.mode=service --set router.epp.haMode=priority-routing --set router.epp.podLabels.team=router"
test_cases_llm_d_router_standalone["proxy-service-kubernetes-1.30"]="--kube-version 1.30.0 --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.proxy.mode=service"
test_cases_llm_d_router_standalone["proxy-service-graceful-drain"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.proxy.mode=service --set router.proxy.gracefulDrain.enabled=true --set router.proxy.image=docker.io/envoyproxy/envoy:v1.40.2 --set router.proxy.terminationGracePeriodSeconds=15"
test_cases_llm_d_router_standalone["lifecycle-override"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.epp.lifecycle.preStop.exec.command[0]=/epp-drain --set router.proxy.lifecycle.preStop.exec.command[0]=/proxy-drain"
test_cases_llm_d_router_standalone["lifecycle-override-service"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.proxy.mode=service --set router.proxy.lifecycle.preStop.exec.command[0]=/proxy-drain"
test_cases_llm_d_router_standalone["proxy-autoscaling"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.proxy.mode=service --set router.proxy.autoscaling.enabled=true --set router.proxy.autoscaling.minReplicas=2 --set router.proxy.autoscaling.maxReplicas=6 --set router.proxy.autoscaling.targetCPUUtilizationPercentage=70"
test_cases_llm_d_router_standalone["agentgateway-service"]="--set router.proxy.proxyType=agentgateway --set router.proxy.mode=service --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set 'router.modelServers.targetPorts[0].number=8000'"
test_cases_llm_d_router_standalone["triton"]="--set router.modelServers.type=triton --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false"
test_cases_llm_d_router_standalone["vllm-grpc"]="--set router.modelServers.type=vllm --set router.modelServers.protocol=grpc --set router.modelServers.targetPorts[0].number=50051 --set router.epp.metricsDataSource.port=8000 --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false"
test_cases_llm_d_router_standalone["sglang-grpc"]="--set router.modelServers.type=sglang --set router.modelServers.protocol=grpc --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false"
test_cases_llm_d_router_standalone["sglang-http"]="--set router.modelServers.type=sglang --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false"
test_cases_llm_d_router_standalone["tokenizer-python"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.tokenizer.enabled=true --set router.tokenizer.modelName=test-model"
# The values that each coordinator render needs: a fail-closed service-mode Envoy proxy and the Alpha header-profile-handler.
coordinator_base_flags="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.proxy.mode=service --set router.proxy.failOpen=false --set router.coordinator.enabled=true --set router.epp.flags.allow-experimental-plugins=true"
test_cases_llm_d_router_standalone["coordinator"]="${coordinator_base_flags} --set router.epp.haMode=all-active --set router.epp.replicas=2 --set router.callerAuth.secretName=caller-auth --set router.coordinator.podDisruptionBudget.enabled=true --set router.coordinator.podDisruptionBudget.maxUnavailable=1"
test_cases_llm_d_router_standalone["coordinator-sglang"]="${coordinator_base_flags} --set router.callerAuth.secretName=caller-auth --set router.modelServers.type=sglang --set router.modelServers.protocol=grpc --set router.coordinator.config.pipeline.kv_connector=kv-sglang"
test_cases_llm_d_router_standalone["coordinator-trust-caller"]="${coordinator_base_flags} --set router.epp.bodyFieldsSanitizationPolicy=trustCaller --set router.coordinator.secureServing=false --set router.coordinator.metricsPort=0 --set router.coordinator.config.gateway.address=http://my-gateway:9000 --set router.proxy.extraRoutes[0].match.prefix=/extra --set router.proxy.extraRoutes[0].direct_response.status=200 --set router.proxy.extraRoutes[0].typed_per_filter_config.envoy\.filters\.http\.ext_proc.disabled=true"
test_cases_llm_d_router_standalone["coordinator-per-role"]="${coordinator_base_flags} --set router.epp.networkPolicy.enabled=true --set router.callerAuth.secretName=caller-auth --set router.coordinator.eppTopology=perRole --set router.coordinator.roles.encode.enabled=true"
test_cases_llm_d_router_standalone["coordinator-per-role-pool"]="${coordinator_base_flags} --set router.callerAuth.secretName=caller-auth --set router.coordinator.eppTopology=perRole --set router.inferencePool.create=true --set router.inferenceObjectives[0].name=batch --set router.inferenceObjectives[0].priority=1"
test_cases_llm_d_router_standalone["coordinator-render-service"]="${coordinator_base_flags} --set router.callerAuth.secretName=caller-auth --set router.coordinator.renderService.enabled=true --set router.coordinator.config.pipeline.steps[0].type=render --set router.coordinator.config.pipeline.steps[1].type=prefill --set router.coordinator.config.pipeline.steps[2].type=decode"
test_cases_llm_d_router_standalone["coordinator-loopback"]="${coordinator_base_flags} --set router.callerAuth.secretName=caller-auth ${coordinator_frontend_flags} --set router.coordinator.config.pipeline.worker_protocol=grpc"
test_cases_llm_d_router_standalone["coordinator-loopback-sglang"]="${coordinator_base_flags} --set router.callerAuth.secretName=caller-auth ${coordinator_frontend_flags} --set router.coordinator.frontend.engine=sglang --set router.coordinator.config.pipeline.kv_connector=kv-sglang --set router.coordinator.frontend.port=8100 --set router.coordinator.frontend.callbackPort=8101 --set router.coordinator.frontend.maxInflight=16 --set router.coordinator.frontend.startupProbe.exec.command[0]=/probe --set router.coordinator.frontend.livenessProbe.exec.command[0]=/probe"
test_cases_llm_d_router_standalone["tokenizer-rust"]="--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.tokenizer.enabled=true --set router.tokenizer.flavor=rust --set router.tokenizer.modelName=test-model"


echo "Processing dependencies for llm-d-router-standalone chart..."
${HELM} dependency ${DEP_CMD} ${SCRIPT_ROOT}/config/charts/llm-d-router-standalone
if [ $? -ne 0 ]; then
  echo "Helm dependency ${DEP_CMD} failed."
  exit 1
fi

# Running tests cases
echo "Running helm template command for llm-d-router-standalone chart..."
# Loop through the keys of the associative array
for key in "${!test_cases_llm_d_router_standalone[@]}"; do
  echo "Running test: ${key}"
  output_dir="${SCRIPT_ROOT}/bin/llm-d-router-standalone-${key}"
  command="${HELM} template ${SCRIPT_ROOT}/config/charts/llm-d-router-standalone ${test_cases_llm_d_router_standalone[$key]} --output-dir=${output_dir}"
  echo "Executing: ${command}"
  ${command}
  if [ $? -ne 0 ]; then
    echo "Helm template command failed for test: ${key}"
    exit 1
  fi
  ${KUBECTL_VALIDATE} ${output_dir} --local-crds "${TEMP_DIR}"
  if [ $? -ne 0 ]; then
    echo "Kubectl validation failed for test: ${key}"
    exit 1
  fi
  if [ "${key}" == "caller-auth" ]; then
    verify_caller_auth "${output_dir}/llm-d-router-standalone/templates/epp.yaml" caller-auth "${key}"
  fi
  if [ "${key}" == "basic" ]; then
    verify_caller_auth "${output_dir}/llm-d-router-standalone/templates/epp.yaml" "" "${key}"
    verify_security_context "${output_dir}/llm-d-router-standalone/templates/epp.yaml" release-name-epp epp
    verify_security_context "${output_dir}/llm-d-router-standalone/templates/epp.yaml" release-name-epp envoy-proxy
    verify_network_policy "${output_dir}/llm-d-router-standalone/templates/epp.yaml" release-name-epp 9002,9003,9090,8081,19001
  fi
  if [ "${key}" == "active-active-p2p" ]; then
    verify_network_policy "${output_dir}/llm-d-router-standalone/templates/epp.yaml" release-name-epp 9002,9003,9090,8081,19001 9005 llm-d-router-standalone=release-name-epp
  fi
  if [ "${key}" == "active-active-p2p-policy-off" ]; then
    verify_network_policy_absent "${output_dir}/llm-d-router-standalone/templates/epp.yaml"
  fi
  if [ "${key}" == "active-active-p2p-policy-null" ]; then
    verify_network_policy "${output_dir}/llm-d-router-standalone/templates/epp.yaml" release-name-epp 9002,9003,9090,8081,19001 9005 llm-d-router-standalone=release-name-epp
  fi
  if [ "${key}" == "network-policy-service" ]; then
    verify_network_policy "${output_dir}/llm-d-router-standalone/templates/epp.yaml" release-name-epp 9002,9003,9090
  fi
  if [ "${key}" == "network-policy-proxy-ports" ]; then
    verify_network_policy "${output_dir}/llm-d-router-standalone/templates/epp.yaml" release-name-epp 9002,9003,9090,19001,19002
  fi
  if [ "${key}" == "network-policy-udp-service-port" ]; then
    verify_network_policy_ports "${output_dir}/llm-d-router-standalone/templates/epp.yaml" release-name-epp "TCP:9002,TCP:9003,TCP:9090,TCP:8081,UDP:19001,TCP:19001"
  fi
  if [ "${key}" == "network-policy-proxy-metrics-port-undeclared" ]; then
    verify_network_policy "${output_dir}/llm-d-router-standalone/templates/epp.yaml" release-name-epp 9002,9003,9090,19001
  fi
  if [ "${key}" == "security-context-merge" ]; then
    verify_security_context_merge "${output_dir}/llm-d-router-standalone/templates/epp.yaml" release-name-epp epp 10000
    verify_security_context_merge "${output_dir}/llm-d-router-standalone/templates/epp.yaml" release-name-epp envoy-proxy 10001
  fi
  if [ "${key}" == "security-context-null" ]; then
    verify_security_context_null_key "${output_dir}/llm-d-router-standalone/templates/epp.yaml" release-name-epp epp allowPrivilegeEscalation "true ALL keys:capabilities,readOnlyRootFilesystem,runAsNonRoot"
    verify_security_context_null_key "${output_dir}/llm-d-router-standalone/templates/epp.yaml" release-name-epp envoy-proxy readOnlyRootFilesystem "true ALL keys:allowPrivilegeEscalation,capabilities,runAsNonRoot"
  fi
  if [ "${key}" == "security-context-null-nested-key" ]; then
    verify_security_context_capability_drop_absent "${output_dir}/llm-d-router-standalone/templates/epp.yaml" release-name-epp epp
    verify_security_context_capability_drop_absent "${output_dir}/llm-d-router-standalone/templates/epp.yaml" release-name-epp envoy-proxy
  fi
  if [ "${key}" == "security-context-null-map" ]; then
    verify_security_context_absent "${output_dir}/llm-d-router-standalone/templates/epp.yaml" release-name-epp epp
    verify_security_context_absent "${output_dir}/llm-d-router-standalone/templates/epp.yaml" release-name-epp envoy-proxy
  fi
  if [ "${key}" == "agentgateway-network-policy" ]; then
    verify_network_policy "${output_dir}/llm-d-router-standalone/templates/epp.yaml" release-name-epp 9002,9003,9090,8081,15020,15021
  fi

  # The built-in profiles run the health filter first. The model servers behind payload-agnostic.yaml may not serve the
  # metrics that its poll health reads.
  if [ "${key}" == "basic" ] || [ "${key}" == "latency-predictor" ]; then
    epp_yaml="${output_dir}/llm-d-router-standalone/templates/epp.yaml"
    epp_config="$("${YQ}" 'select(.kind == "ConfigMap" and .metadata.name == "release-name-epp") | .data["default-plugins.yaml"]' "${epp_yaml}")"
    payload_agnostic_config="$("${YQ}" 'select(.kind == "ConfigMap" and .metadata.name == "release-name-epp") | .data["payload-agnostic.yaml"]' "${epp_yaml}")"
    if [ "$("${YQ}" '[.plugins[] | select(.type == "endpoint-health-filter")] | length' <<<"${epp_config}")" != "1" ] \
      || [ "$("${YQ}" '.schedulingProfiles | map(.name + ":" + .plugins[0].pluginRef) | join(",")' <<<"${epp_config}")" != "default:endpoint-health-filter" ] \
      || [ "$("${YQ}" '[.plugins[] | select(.type == "endpoint-health-filter")] | length' <<<"${payload_agnostic_config}")" != "0" ]; then
      echo "Validation failed: expected endpoint-health-filter first in the default profile and not in payload-agnostic.yaml for test: ${key}"
      exit 1
    fi
  fi

  if [ "${key}" == "coordinator" ]; then
    epp_yaml="${output_dir}/llm-d-router-standalone/templates/epp.yaml"
    for resource in Deployment/release-name-coordinator Service/release-name-coordinator \
                    ConfigMap/release-name-coordinator PodDisruptionBudget/release-name-coordinator; do
      if ! awk -v kind="${resource%%/*}" -v name="${resource#*/}" '
        /^---/ { if (k && n) found = 1; k = 0; n = 0; next }
        $0 == "kind: " kind { k = 1 }
        $0 == "  name: " name { n = 1 }
        END { if (k && n) found = 1; exit !found }' "${epp_yaml}"; then
        echo "Validation failed: ${resource} not found in rendered output for test: ${key}"
        exit 1
      fi
    done
    envoy_config="$("${YQ}" 'select(.kind == "ConfigMap" and .data["envoy.yaml"]) | .data["envoy.yaml"]' "${epp_yaml}")"
    # The client listener sends to the coordinator over HTTP/2 with TLS, and the gateway listener takes the coordinator's calls.
    # Only the gateway listener has EPP, which reads x-envoy-upstream-service-time, so the client listener suppresses the x-envoy-* headers.
    if ! grep -Eq "address: http://release-name-proxy\.[a-z0-9-]+\.svc\.cluster\.local:8082" "${epp_yaml}" \
      || [ "$("${YQ}" '.static_resources.listeners | map(.name) | .[-2:] | join(",")' <<<"${envoy_config}")" != "vllm,gateway" ] \
      || [ "$("${YQ}" '.static_resources.listeners[] | select(.name == "vllm") | .filter_chains[0].filters[0].typed_config.route_config.virtual_hosts[0].routes[-1].route.cluster' <<<"${envoy_config}")" != "coordinator" ] \
      || [ "$("${YQ}" '.static_resources.listeners[] | select(.name == "gateway") | .address.socket_address.port_value' <<<"${envoy_config}")" != "8082" ] \
      || [ "$("${YQ}" '.static_resources.listeners | map(.filter_chains[0].filters[0].typed_config.http_filters[-1].typed_config.suppress_envoy_headers // false | tostring) | .[-2:] | join(",")' <<<"${envoy_config}")" != "true,false" ] \
      || [ "$("${YQ}" '.static_resources.clusters[] | select(.name == "coordinator") | (.typed_extension_protocol_options[].explicit_http_config | has("http2_protocol_options") | tostring) + " " + (.transport_socket.typed_config.common_tls_context.alpn_protocols | join(","))' <<<"${envoy_config}")" != "true h2" ] \
      || [ "$("${YQ}" -N 'select(.kind == "Service" and .metadata.name == "release-name-coordinator") | .spec.clusterIP + " " + (.spec.ports | map(.name) | join(","))' "${epp_yaml}")" != "None https,metrics" ] \
      || [ "$("${YQ}" -N 'select(.kind == "Service" and .metadata.name == "release-name-proxy") | .spec.ports[] | select(.name == "gateway") | .port' "${epp_yaml}")" != "8082" ]; then
      echo "Validation failed: coordinator proxy listeners, coordinator cluster or gateway address not rendered for test: ${key}"
      exit 1
    fi
    # One EPP with a scheduling profile for each enabled role, selected by the profile header.
    epp_config="$("${YQ}" 'select(.kind == "ConfigMap" and .metadata.name == "release-name-epp") | .data["default-plugins.yaml"]' "${epp_yaml}")"
    if [ "$("${YQ}" '[.schedulingProfiles[].name] | join(",")' <<<"${epp_config}")" != "prefill,decode" ] \
      || [ "$("${YQ}" '.schedulingProfiles[] | select(.name == "decode") | [.plugins[].pluginRef] | join(",")' <<<"${epp_config}")" != "decode-filter,endpoint-health-filter,queue-scorer" ] \
      || [ "$("${YQ}" '[.plugins[] | select(.type == "header-profile-handler")] | length' <<<"${epp_config}")" != "1" ] \
      || [ "$("${YQ}" -o=json -I=0 '.plugins[] | select(.type == "header-profile-handler") | .parameters' <<<"${epp_config}")" != '{"prefillProfile":"prefill"}' ] \
      || [ "$("${YQ}" -N 'select(.kind == "Deployment") | .metadata.name' "${epp_yaml}" | sort | tr '\n' ' ')" != "release-name-coordinator release-name-epp release-name-proxy " ]; then
      echo "Validation failed: the coordinator release did not render one EPP with a profile for each role for test: ${key}"
      exit 1
    fi
    # The coordinator signs with the caller-auth Secret, and the EPP verifies with it and keeps the default strip policy.
    if ! grep -q "auth_secret_file: /etc/llm-d/caller-auth/secret" "${epp_yaml}" \
      || [ "$("${YQ}" '.requestHandler.trustedCallerAuth.secretFile' <<<"${epp_config}")" != "/etc/llm-d/caller-auth/secret" ] \
      || [ "$("${YQ}" '.requestHandler.bodyFieldsSanitizationPolicy' <<<"${epp_config}")" != "null" ] \
      || [ "$(grep -c 'secretName: "caller-auth"' "${epp_yaml}")" -ne 2 ] \
      || [ "$(grep -c "mountPath: /etc/llm-d/caller-auth" "${epp_yaml}")" -ne 2 ]; then
      echo "Validation failed: router.callerAuth Secret not wired into the coordinator and the EPP for test: ${key}"
      exit 1
    fi
  fi

  if [ "${key}" == "coordinator-per-role" ]; then
    epp_yaml="${output_dir}/llm-d-router-standalone/templates/epp.yaml"
    # One EPP for each role, no EPP for the release, no sidecar proxy, and no object rendered twice.
    if [ "$("${YQ}" -N 'select(.kind == "NetworkPolicy") | .metadata.name' "${epp_yaml}" | sort | tr '\n' ' ')" != "release-name-decode-epp release-name-encode-epp release-name-prefill-epp " ]; then
      echo "Validation failed: the perRole topology did not render one NetworkPolicy for each EPP for test: ${key}"
      exit 1
    fi
    if [ "$("${YQ}" -N 'select(.kind == "Deployment") | .metadata.name' "${epp_yaml}" | sort | tr '\n' ' ')" != "release-name-coordinator release-name-decode-epp release-name-encode-epp release-name-prefill-epp release-name-proxy " ] \
      || [ "$("${YQ}" -N 'select(.kind == "Deployment" and .metadata.name == "*-epp") | .spec.template.spec.containers[].name' "${epp_yaml}" | sort -u)" != "epp" ] \
      || [ -n "$("${YQ}" -N 'select(.kind) | .kind + "/" + .metadata.name' "${epp_yaml}" | sort | uniq -d)" ]; then
      echo "Validation failed: the perRole topology did not render one EPP for each role, or rendered an object twice, for test: ${key}"
      exit 1
    fi
    envoy_config=$("${YQ}" 'select(.kind == "ConfigMap" and .metadata.name == "release-name-envoy") | .data["envoy.yaml"]' "${epp_yaml}")
    # Envoy uses the first route that matches, so the routes of the roles come before the default route.
    route_order=$("${YQ}" '.static_resources.listeners[] | select(.name == "gateway") | .filter_chains[0].filters[0].typed_config.route_config.virtual_hosts[0].routes | map(.match.headers[0].string_match.exact // "default") | join(",")' <<<"${envoy_config}")
    if [ "${route_order}" != "encode,prefill,default,default" ]; then
      echo "Validation failed: the gateway routes are in the order ${route_order} for test: ${key}"
      exit 1
    fi
    for role in encode prefill decode; do
      # Each EPP selects the pods of its role and has the scheduling profile of its role only.
      if ! "${YQ}" -N "select(.kind == \"Deployment\" and .metadata.name == \"release-name-${role}-epp\") | .spec.template.spec.containers[0].args | join(\" \")" "${epp_yaml}" | grep -Eq -- "--endpoint-selector[ =]app=llm-instance-gateway,llm-d.ai/role=${role}( |$)" \
        || [ "$("${YQ}" "select(.kind == \"ConfigMap\" and .metadata.name == \"release-name-${role}-epp\") | .data[\"default-plugins.yaml\"]" "${epp_yaml}" | "${YQ}" '.schedulingProfiles | map(.name) | join(",")')" != "${role}" ]; then
        echo "Validation failed: the ${role} EPP does not select the pods, or has not only the profile, of its role for test: ${key}"
        exit 1
      fi
      # The proxy sends a call to the cluster of its role. The decode EPP also takes the calls without the header.
      cluster="ext_proc_${role}"
      if [ "${role}" == "decode" ]; then
        cluster=ext_proc
      elif [ "$("${YQ}" ".static_resources.listeners[] | select(.name == \"gateway\") | .filter_chains[0].filters[0].typed_config.route_config.virtual_hosts[0].routes[] | select(.match.headers[0].string_match.exact == \"${role}\") | .match.headers[0].name + \" \" + .typed_per_filter_config[\"envoy.filters.http.ext_proc\"].overrides.grpc_service.envoy_grpc.cluster_name" <<<"${envoy_config}")" != "x-llm-d-epp-profile ${cluster}" ]; then
        echo "Validation failed: the gateway listener does not send the ${role} calls to ${cluster} for test: ${key}"
        exit 1
      fi
      if [ "$("${YQ}" ".static_resources.clusters[] | select(.name == \"${cluster}\") | .load_assignment.cluster_name + \" \" + .load_assignment.endpoints[0].lb_endpoints[0].endpoint.address.socket_address.address + \" \" + (.load_assignment.endpoints[0].lb_endpoints[0].endpoint.health_check_config.port_value | tostring)" <<<"${envoy_config}")" != "${cluster} release-name-${role}-epp-discovery.default.svc.cluster.local 9003" ]; then
        echo "Validation failed: the proxy cluster ${cluster} does not use the ${role} EPP for test: ${key}"
        exit 1
      fi
    done
  fi

  if [ "${key}" == "coordinator-per-role-pool" ]; then
    epp_yaml="${output_dir}/llm-d-router-standalone/templates/epp.yaml"
    # Each role has a pool and a Role, and one objective of the release names the pool of each role.
    if [ "$("${YQ}" -N 'select(.kind == "InferencePool") | .metadata.name + " " + (.spec.selector.matchLabels | to_entries | map(.key + "=" + .value) | sort | join("&")) + " " + .spec.endpointPickerRef.name' "${epp_yaml}" | sort | tr '\n' ',')" != "release-name-decode app=llm-instance-gateway&llm-d.ai/role=decode release-name-decode-epp,release-name-prefill app=llm-instance-gateway&llm-d.ai/role=prefill release-name-prefill-epp," ] \
      || [ "$("${YQ}" -N 'select(.kind == "InferenceObjective") | .apiVersion + " " + .metadata.labels["app.kubernetes.io/name"] + " " + ((.spec.poolRefs // []) | map(.name) | join(","))' "${epp_yaml}")" != "llm-d.ai/v1 release-name release-name-prefill,release-name-decode" ] \
      || [ "$("${YQ}" -N 'select(.kind == "Role") | .metadata.name' "${output_dir}/llm-d-router-standalone/templates/rbac.yaml" | sort | tr '\n' ' ')" != "release-name-decode-epp-non-sa release-name-prefill-epp-non-sa " ]; then
      echo "Validation failed: the perRole topology did not render one pool, one Role and one objective reference for each role for test: ${key}"
      exit 1
    fi
  fi

  if [ "${key}" == "coordinator-sglang" ]; then
    # The SGLang gRPC prefill step reads the prefill pod and its rank from the prefill response.
    epp_config="$("${YQ}" 'select(.kind == "ConfigMap" and .metadata.name == "release-name-epp") | .data["default-plugins.yaml"]' "${output_dir}/llm-d-router-standalone/templates/epp.yaml")"
    if [ "$("${YQ}" -o=json -I=0 '.plugins[] | select(.type == "header-profile-handler") | .parameters' <<<"${epp_config}")" != '{"prefillProfile":"prefill","reportPrefillRank":true}' ]; then
      echo "Validation failed: header-profile-handler does not report the prefill pod and rank for test: ${key}"
      exit 1
    fi
  fi

  if [ "${key}" == "coordinator" ] || [ "${key}" == "coordinator-loopback" ] || [ "${key}" == "coordinator-loopback-sglang" ]; then
    verify_coordinator_frontend "${output_dir}/llm-d-router-standalone/templates/epp.yaml" "${key}"
  fi

  if [ "${key}" == "coordinator-trust-caller" ]; then
    epp_yaml="${output_dir}/llm-d-router-standalone/templates/epp.yaml"
    if grep -q "/etc/llm-d/caller-auth" "${epp_yaml}" || grep -q "auth_secret_file" "${epp_yaml}" \
      || ! grep -q 'bodyFieldsSanitizationPolicy: "trustCaller"' "${epp_yaml}"; then
      echo "Validation failed: trustCaller without router.callerAuth rendered a caller-auth Secret or no policy for test: ${key}"
      exit 1
    fi
    envoy_config="$("${YQ}" 'select(.kind == "ConfigMap" and .data["envoy.yaml"]) | .data["envoy.yaml"]' "${epp_yaml}")"
    coordinator_service='select(.kind == "Service" and .metadata.name == "release-name-coordinator")'
    # A plaintext coordinator: its config, its probes, its port name and the proxy's coordinator cluster.
    if ! grep -q "secure_serving: false" "${epp_yaml}" || grep -q "scheme: HTTPS" "${epp_yaml}" \
      || [ "$("${YQ}" '.static_resources.clusters[] | select(.name == "coordinator") | has("transport_socket")' <<<"${envoy_config}")" != "false" ] \
      || [ "$("${YQ}" -N "${coordinator_service} | .spec.ports | map(.name) | join(\",\")" "${epp_yaml}")" != "http" ]; then
      echo "Validation failed: router.coordinator.secureServing=false did not render a plaintext coordinator for test: ${key}"
      exit 1
    fi
    # metricsPort 0 serves no metrics: the config keeps the 0, and the container and the Service have only the inference port.
    if ! grep -q "metrics_port: 0" "${epp_yaml}" \
      || [ "$("${YQ}" -N 'select(.kind == "Deployment" and .metadata.name == "release-name-coordinator") | .spec.template.spec.containers[0].ports | map(.name) | join(",")' "${epp_yaml}")" != "http" ]; then
      echo "Validation failed: router.coordinator.metricsPort=0 rendered a metrics port for test: ${key}"
      exit 1
    fi
    # An explicit gateway address replaces the default, and an extra route is on the client listener without its ext_proc settings.
    if ! grep -q "address: http://my-gateway:9000" "${epp_yaml}" \
      || [ "$("${YQ}" '.static_resources.listeners[] | select(.name == "vllm") | .filter_chains[0].filters[0].typed_config.route_config.virtual_hosts[0].routes[0] | .match.prefix + " " + (has("typed_per_filter_config") | tostring)' <<<"${envoy_config}")" != "/extra false" ] \
      || [ "$("${YQ}" '[.static_resources.listeners[] | select(.name == "gateway") | .filter_chains[0].filters[0].typed_config.route_config.virtual_hosts[0].routes[] | select(.match.prefix == "/extra")] | length' <<<"${envoy_config}")" != "0" ]; then
      echo "Validation failed: the explicit gateway address or the extra route of the client listener is wrong for test: ${key}"
      exit 1
    fi
  fi

  if [ "${key}" == "coordinator-render-service" ]; then
    epp_yaml="${output_dir}/llm-d-router-standalone/templates/epp.yaml"
    # A Service with a cluster IP over the prefill pods, and the render step uses its address.
    if [ "$("${YQ}" -N 'select(.kind == "Service" and .metadata.name == "release-name-render") | (.spec.clusterIP // "normal") + " " + .spec.selector.app + " " + .spec.selector["llm-d.ai/role"] + " " + (.spec.ports[0].port | tostring) + " " + (.spec.ports[0].targetPort | tostring)' "${epp_yaml}")" != "normal llm-instance-gateway prefill 8000 8000" ] \
      || ! grep -Eq "address: http://release-name-render\.[a-z0-9-]+\.svc\.cluster\.local:8000" "${epp_yaml}"; then
      echo "Validation failed: the render Service or the address of the render step is wrong for test: ${key}"
      exit 1
    fi
  fi

  if [ "${key}" == "tokenizer-rust" ]; then
    if ! grep -q "vllm-rs" "${output_dir}/llm-d-router-standalone/templates/epp.yaml"; then
      echo "Validation failed: vllm-rs not found in rendered output for test: ${key}"
      exit 1
    fi
  fi
  if [ "${key}" == "tokenizer-python" ]; then
    if ! grep -q "vllm" "${output_dir}/llm-d-router-standalone/templates/epp.yaml" || ! grep -q "launch" "${output_dir}/llm-d-router-standalone/templates/epp.yaml"; then
      echo "Validation failed: vllm launch not found in rendered output for test: ${key}"
      exit 1
    fi
  fi
  if [ "${key}" == "vllm-grpc" ]; then
    epp_yaml="${output_dir}/llm-d-router-standalone/templates/epp.yaml"
    if ! grep -q "pluginRef: vllminference-parser" "${epp_yaml}" || ! grep -q "pluginRef: vllmgrpc-parser" "${epp_yaml}" || ! grep -q "pluginRef: passthrough-parser" "${epp_yaml}"; then
      echo "Validation failed: vllminference-parser, vllmgrpc-parser, and passthrough-parser not found in rendered output for test: ${key}"
      exit 1
    fi
    if [ "$(grep -c 'http2_protocol_options: {}' "${epp_yaml}")" -lt 2 ]; then
      echo "Validation failed: standalone Envoy model-server clusters missing http2_protocol_options for test: ${key}"
      exit 1
    fi
    if ! awk '
      /^---/ { svc=0; ms=0 }
      /^kind: Service$/ { svc=1 }
      svc && /^  name: .*-model-servers$/ { ms=1 }
      ms && /appProtocol: kubernetes\.io\/h2c/ { found=1 }
      END { exit !found }
    ' "${epp_yaml}"; then
      echo "Validation failed: standalone fallback Service missing h2c appProtocol for test: ${key}"
      exit 1
    fi
    if ! grep -Eq "^[[:space:]]+port: 8000$" "${epp_yaml}"; then
      echo "Validation failed: metricsDataSource.port not rendered in standalone EPP config for test: ${key}"
      exit 1
    fi
  fi
  if [ "${key}" == "sglang-grpc" ]; then
    epp_yaml="${output_dir}/llm-d-router-standalone/templates/epp.yaml"
    if ! grep -q "pluginRef: sglanggrpc-parser" "${epp_yaml}" || ! grep -q "pluginRef: passthrough-parser" "${epp_yaml}"; then
      echo "Validation failed: sglanggrpc-parser and passthrough-parser not found in rendered output for test: ${key}"
      exit 1
    fi
  fi
  if [ "${key}" == "sglang-http" ]; then
    epp_yaml="${output_dir}/llm-d-router-standalone/templates/epp.yaml"
    for parser in openai-parser anthropic-parser sglanghttp-parser systemone-parser passthrough-parser; do
      if ! grep -q "pluginRef: ${parser}" "${epp_yaml}"; then
        echo "Validation failed: ${parser} not found in rendered output for test: ${key}"
        exit 1
      fi
    done
  fi
  if [ "${key}" == "pdb" ]; then
    epp_yaml="${output_dir}/llm-d-router-standalone/templates/epp.yaml"
    if ! grep -q "kind: PodDisruptionBudget" "${epp_yaml}"; then
      echo "Validation failed: PodDisruptionBudget not found in rendered output for test: ${key}"
      exit 1
    fi
    if ! grep -q "minAvailable: 1" "${epp_yaml}"; then
      echo "Validation failed: PodDisruptionBudget minAvailable not rendered for test: ${key}"
      exit 1
    fi
  fi
  if [ "${key}" == "pdb-proxy-service" ]; then
    epp_yaml="${output_dir}/llm-d-router-standalone/templates/epp.yaml"
    if ! grep -q "kind: PodDisruptionBudget" "${epp_yaml}"; then
      echo "Validation failed: proxy PodDisruptionBudget not found in service-mode render for test: ${key}"
      exit 1
    fi
    if ! grep -q "maxUnavailable: 1" "${epp_yaml}"; then
      echo "Validation failed: proxy PodDisruptionBudget maxUnavailable not rendered for test: ${key}"
      exit 1
    fi
  fi
  if [ "${key}" == "lifecycle-override" ]; then
    epp_yaml="${output_dir}/llm-d-router-standalone/templates/epp.yaml"
    for hook in /epp-drain /proxy-drain; do
      if ! grep -q -- "${hook}" "${epp_yaml}"; then
        echo "Validation failed: lifecycle hook ${hook} not found in rendered output for test: ${key}"
        exit 1
      fi
    done
    if grep -q "seconds: 5" "${epp_yaml}"; then
      echo "Validation failed: default preStop sleep rendered alongside a lifecycle override for test: ${key}"
      exit 1
    fi
  fi
  if [[ "$key" == "proxy-service-graceful-drain" || "$key" == "proxy-service-kubernetes-1.30" ]]; then
    proxy_spec='select(.kind == "Deployment" and .metadata.name == "release-name-proxy") | .spec.template.spec'
    lifecycle="$("${YQ}" -N "${proxy_spec} | .containers[0].lifecycle.preStop" "${output_dir}/llm-d-router-standalone/templates/epp.yaml")"
    if [[ "$key" == "proxy-service-graceful-drain" ]]; then
      proxy_grace_period="$("${YQ}" -N "${proxy_spec} | .terminationGracePeriodSeconds" "${output_dir}/llm-d-router-standalone/templates/epp.yaml")"
      if [[ "$proxy_grace_period" != 15 ]] || ! grep -qF "/drain_listeners?graceful" <<< "$lifecycle" || ! grep -qF "/bin/bash" <<< "$lifecycle"; then
        echo "Validation failed: Envoy proxy drain exec hook or 15-second grace period not rendered for test: ${key}"
        exit 1
      fi
    elif ! grep -qF "seconds: 5" <<< "$lifecycle" || grep -qF "/drain_listeners" <<< "$lifecycle"; then
      echo "Validation failed: default proxy lifecycle changed for test: ${key}"
      exit 1
    fi
  fi

  if [ "${key}" == "lifecycle-override-service" ]; then
    epp_yaml="${output_dir}/llm-d-router-standalone/templates/epp.yaml"
    if ! grep -q -- "/proxy-drain" "${epp_yaml}"; then
      echo "Validation failed: proxy lifecycle override not found in service-mode render for test: ${key}"
      exit 1
    fi
  fi
  if [ "${key}" == "proxy-service-scheduling" ]; then
    epp_yaml="${output_dir}/llm-d-router-standalone/templates/epp.yaml"
    if [ "$(grep -c "pool: router" "${epp_yaml}")" -ne 2 ] || ! grep -q "key: dedicated" "${epp_yaml}" || ! grep -q "podAntiAffinity:" "${epp_yaml}"; then
      echo "Validation failed: EPP and proxy nodeSelector, or proxy tolerations or affinity, not rendered for test: ${key}"
      exit 1
    fi
  fi
  if [ "${key}" == "proxy-service-pod-settings" ]; then
    epp_yaml="${output_dir}/llm-d-router-standalone/templates/epp.yaml"
    if ! grep -q "team: router" "${epp_yaml}" || ! grep -q "runAsUser: 65532" "${epp_yaml}"; then
      echo "Validation failed: proxy podAnnotations or podSecurityContext not rendered for test: ${key}"
      exit 1
    fi
  fi
  if [ "${key}" == "proxy-service-rollout" ]; then
    epp_yaml="${output_dir}/llm-d-router-standalone/templates/epp.yaml"
    # Select each Deployment and assert its own rollout settings: the combined
    # YAML would pass with the EPP and proxy values swapped between them.
    epp_min_ready="$("${YQ}" 'select(.kind == "Deployment" and .metadata.name == "release-name-epp") | .spec.minReadySeconds' "${epp_yaml}")"
    proxy_min_ready="$("${YQ}" 'select(.kind == "Deployment" and .metadata.name == "release-name-proxy") | .spec.minReadySeconds' "${epp_yaml}")"
    proxy_max_surge="$("${YQ}" 'select(.kind == "Deployment" and .metadata.name == "release-name-proxy") | .spec.strategy.rollingUpdate.maxSurge' "${epp_yaml}")"
    proxy_max_unavailable="$("${YQ}" 'select(.kind == "Deployment" and .metadata.name == "release-name-proxy") | .spec.strategy.rollingUpdate.maxUnavailable' "${epp_yaml}")"
    if [ "${epp_min_ready}" != "30" ] || [ "${proxy_min_ready}" != "10" ] || [ "${proxy_max_surge}" != "1" ] || [ "${proxy_max_unavailable}" != "0" ]; then
      echo "Validation failed: rollout settings not rendered on their own Deployments for test: ${key} (epp minReadySeconds=${epp_min_ready}, proxy minReadySeconds=${proxy_min_ready}, proxy rollingUpdate ${proxy_max_surge}/${proxy_max_unavailable})"
      exit 1
    fi
    # The strategy override must reach the proxy Deployment only; the EPP
    # Deployment keeps its own default (Recreate with a single replica).
    epp_strategy_type="$("${YQ}" 'select(.kind == "Deployment" and .metadata.name == "release-name-epp") | .spec.strategy.type' "${epp_yaml}")"
    if [ "${epp_strategy_type}" != "Recreate" ]; then
      echo "Validation failed: proxy deploymentStrategy leaked into the EPP Deployment for test: ${key} (strategy=${epp_strategy_type})"
      exit 1
    fi
  fi
  if [ "${key}" == "pod-placement" ]; then
    epp_yaml="${output_dir}/llm-d-router-standalone/templates/epp.yaml"
    if [ "$(grep -c 'priorityClassName: "router-critical"' "${epp_yaml}")" -ne 2 ] || [ "$(grep -c "team: router" "${epp_yaml}")" -ne 2 ] || [ "$(grep -c "topologySpreadConstraints:" "${epp_yaml}")" -ne 2 ]; then
      echo "Validation failed: EPP and proxy priorityClassName, podLabels or topologySpreadConstraints not rendered for test: ${key}"
      exit 1
    fi
  fi
  if [ "${key}" == "pod-placement-statefulset" ]; then
    epp_yaml="${output_dir}/llm-d-router-standalone/templates/epp.yaml"
    if ! grep -q "kind: StatefulSet" "${epp_yaml}" || ! grep -q "team: router" "${epp_yaml}"; then
      echo "Validation failed: router.epp.podLabels not rendered on the EPP StatefulSet for test: ${key}"
      exit 1
    fi
  fi
  if [ "${key}" == "proxy-autoscaling" ]; then
    if ! grep -q "name: release-name-proxy" "${output_dir}/llm-d-router-standalone/templates/epp.yaml" || ! grep -q "kind: HorizontalPodAutoscaler" "${output_dir}/llm-d-router-standalone/templates/epp.yaml"; then
      echo "Validation failed: proxy HorizontalPodAutoscaler not found in rendered output for test: ${key}"
      exit 1
    fi
  fi
  echo "Test case ${key} passed validation."
done

echo "Verifying EPP workload annotations..."
verify_epp_annotations() {
  local chart="$1" kind="$2" output
  shift 2
  output=$("${HELM}" template release-name "${SCRIPT_ROOT}/config/charts/${chart}" \
    --set router.modelServers.matchLabels.app=llm-instance-gateway \
    --set-string 'router.epp.annotations.example\.com/enabled=true' "$@") || exit 1
  if ! EPP_WORKLOAD_KIND="${kind}" "${YQ}" -e 'select(.kind == strenv(EPP_WORKLOAD_KIND) and .metadata.name == "release-name-epp") |
    (.metadata.annotations["example.com/enabled"] == "true") and
    ((.metadata.annotations["example.com/enabled"] | tag) == "!!str") and
    (.spec.template.metadata.annotations | has("example.com/enabled") | not)' <<<"${output}" >/dev/null; then
    echo "${chart}: expected the configured annotation on the EPP ${kind} metadata"
    exit 1
  fi
}

verify_epp_annotations llm-d-router-gateway Deployment \
  --set router.epp.replicas=2 --set router.epp.haMode=leader-elected
verify_epp_annotations llm-d-router-standalone Deployment \
  --set router.epp.replicas=2 --set router.epp.haMode=leader-elected
verify_epp_annotations llm-d-router-gateway StatefulSet \
  --set provider.name=gke --set router.epp.haMode=gke-preferred-backends
verify_epp_annotations llm-d-router-standalone StatefulSet \
  --set router.inferencePool.create=false --set router.proxy.mode=service \
  --set router.epp.haMode=priority-routing
echo "Verifying default and null EPP NetworkPolicy values..."
for null_policy_chart in llm-d-router-gateway llm-d-router-standalone; do
  null_policy_args=(--set router.modelServers.matchLabels.app=x)
  if [ "${null_policy_chart}" == "llm-d-router-standalone" ]; then
    null_policy_args+=(--set router.inferencePool.create=false)
  fi
  default_policy_output=$("${HELM}" template epp-default "${SCRIPT_ROOT}/config/charts/${null_policy_chart}" \
    "${null_policy_args[@]}") || exit 1
  if [ "$(grep -c "^kind: NetworkPolicy$" <<<"${default_policy_output}")" != "0" ]; then
    echo "Validation failed: ${null_policy_chart} rendered an EPP NetworkPolicy by default"
    exit 1
  fi
  null_policy_output=$("${HELM}" template epp-null "${SCRIPT_ROOT}/config/charts/${null_policy_chart}" \
    "${null_policy_args[@]}" --set router.epp.networkPolicy=null) || exit 1
  if [ "$(grep -c "^kind: NetworkPolicy$" <<<"${null_policy_output}")" != "0" ]; then
    echo "Validation failed: ${null_policy_chart} rendered an EPP NetworkPolicy for a null value"
    exit 1
  fi
done

echo "Verifying P2P port conflicts..."
expect_reject llm-d-router-standalone \
  'router.epp.crossReplica.p2p.port (8081) conflicts with an EPP-selected Service target port (8081)' \
  --set router.modelServers.matchLabels.app=x \
  --set router.inferencePool.create=false \
  --set router.epp.haMode=all-active \
  --set router.epp.crossReplica.enabled=true \
  --set router.epp.crossReplica.type=p2p \
  --set router.epp.crossReplica.p2p.port=8081

expect_reject llm-d-router-standalone \
  'router.epp.crossReplica.p2p.port (9005) conflicts with an EPP-selected Service target port named "p2p"' \
  --set router.modelServers.matchLabels.app=x \
  --set router.inferencePool.create=false \
  --set router.epp.haMode=all-active \
  --set router.epp.crossReplica.enabled=true \
  --set router.epp.crossReplica.type=p2p \
  --set 'router.extraServicePorts[0].name=p2p-public' \
  --set router.extraServicePorts[0].port=9005 \
  --set router.extraServicePorts[0].protocol=TCP \
  --set router.extraServicePorts[0].targetPort=p2p

expect_reject llm-d-router-standalone \
  'router.epp.crossReplica.p2p.port (19001) conflicts with a sidecar proxy port (metrics-19001, 19001)' \
  --set router.modelServers.matchLabels.app=x \
  --set router.inferencePool.create=false \
  --set router.epp.haMode=all-active \
  --set router.epp.crossReplica.enabled=true \
  --set router.epp.crossReplica.type=p2p \
  --set router.epp.crossReplica.p2p.port=19001

expect_reject llm-d-router-standalone \
  'router.epp.crossReplica.p2p.port (15020) conflicts with a sidecar proxy port (metrics-15020, 15020)' \
  --set router.proxy.proxyType=agentgateway \
  --set router.modelServers.matchLabels.app=x \
  --set router.inferencePool.create=false \
  --set 'router.modelServers.targetPorts[0].number=8000' \
  --set router.epp.haMode=all-active \
  --set router.epp.crossReplica.enabled=true \
  --set router.epp.crossReplica.type=p2p \
  --set router.epp.crossReplica.p2p.port=15020

expect_reject llm-d-router-standalone \
  'router.epp.crossReplica.p2p.port (15021) conflicts with a sidecar proxy port (readiness-15021, 15021)' \
  --set router.proxy.proxyType=agentgateway \
  --set router.modelServers.matchLabels.app=x \
  --set router.inferencePool.create=false \
  --set 'router.modelServers.targetPorts[0].number=8000' \
  --set router.epp.haMode=all-active \
  --set router.epp.crossReplica.enabled=true \
  --set router.epp.crossReplica.type=p2p \
  --set router.epp.crossReplica.p2p.port=15021

echo "Verifying PodDisruptionBudget validations..."
verify_pdb_validation_failure() {
  local description="$1"
  shift
  local output
  if output=$("${HELM}" template pdb-validation "${SCRIPT_ROOT}/config/charts/llm-d-router-standalone" \
      --namespace pdb-test --set router.modelServers.matchLabels.app=llm-instance-gateway \
      --set router.inferencePool.create=false "$@" 2>&1); then
    echo "PDB validation failed to reject: ${description}"
    exit 1
  fi
  if ! grep -q "podDisruptionBudget" <<<"${output}"; then
    echo "PDB validation rejected ${description} without naming the values path: ${output}"
    exit 1
  fi
}
verify_pdb_render() {
  local chart="$1"
  shift
  local output
  if ! output=$("${HELM}" template pdb-validation "${SCRIPT_ROOT}/config/charts/${chart}" \
      --namespace pdb-test --set router.modelServers.matchLabels.app=llm-instance-gateway \
      --set router.inferencePool.create=false --set router.epp.podDisruptionBudget.enabled=true \
      --set router.epp.podDisruptionBudget.minAvailable=1 "$@" 2>&1); then
    echo "${chart}: PDB rendering failed for $*: ${output}"
    exit 1
  fi
  if ! grep -q "^kind: PodDisruptionBudget$" <<<"${output}" || \
     ! grep -q "^  minAvailable: 1$" <<<"${output}"; then
    echo "${chart}: PDB missing or incorrect minAvailable for $*: ${output}"
    exit 1
  fi
}
verify_pdb_validation_failure "minAvailable and maxUnavailable together" \
  --set router.epp.haMode=leader-elected --set router.epp.replicas=2 --set router.epp.podDisruptionBudget.enabled=true \
  --set router.epp.podDisruptionBudget.minAvailable=1 --set router.epp.podDisruptionBudget.maxUnavailable=1
verify_pdb_validation_failure "enabled without a disruption field" \
  --set router.epp.haMode=leader-elected --set router.epp.replicas=2 --set router.epp.podDisruptionBudget.enabled=true
verify_pdb_validation_failure "minAvailable with a single replica" \
  --set router.epp.podDisruptionBudget.enabled=true --set router.epp.podDisruptionBudget.minAvailable=1
verify_pdb_render llm-d-router-gateway \
  --set provider.name=gke --set router.epp.haMode=gke-preferred-backends
verify_pdb_render llm-d-router-standalone \
  --set router.proxy.mode=service --set router.epp.haMode=priority-routing
echo "PodDisruptionBudget validation checks passed."

echo "Verifying caller-auth validations..."
verify_caller_auth_validation_failure() {
  local description="$1"
  shift
  local chart output
  for chart in llm-d-router-gateway llm-d-router-standalone; do
    if output=$("${HELM}" template caller-auth "${SCRIPT_ROOT}/config/charts/${chart}" \
        --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false \
        "$@" 2>&1); then
      echo "${chart}: caller-auth validation failed to reject ${description}"
      exit 1
    fi
    if ! grep -q "router.callerAuth" <<<"${output}"; then
      echo "${chart}: caller-auth validation rejected ${description} without naming the values path: ${output}"
      exit 1
    fi
  done
}
# The EPP config loader rejects trustedCallerAuth together with trustCaller, so the chart must not render the two.
verify_caller_auth_validation_failure "a Secret together with trustCaller" \
  --set router.callerAuth.secretName=caller-auth --set router.epp.bodyFieldsSanitizationPolicy=trustCaller
verify_caller_auth_validation_failure "a blank Secret name" --set-string "router.callerAuth.secretName=   "
verify_caller_auth_validation_failure "a Secret name that is not a string" --set router.callerAuth.secretName=123
verify_caller_auth_validation_failure "a callerAuth value that is not a map" --set router.callerAuth=caller-auth
echo "Caller-auth validation checks passed."

echo "Verifying coordinator validations..."
coordinator_args=(${coordinator_base_flags} --set router.callerAuth.secretName=caller-auth)
render_coordinator() {
  "${HELM}" template coordinator-validation "${SCRIPT_ROOT}/config/charts/llm-d-router-standalone" \
    "${coordinator_args[@]}" "$@" || { echo "Coordinator render failed: $*" >&2; exit 1; }
}
expect_reject llm-d-router-standalone 'router.coordinator.enabled requires the Envoy proxy in service mode' "${coordinator_args[@]}" \
  --set router.proxy.mode=sidecar
expect_reject llm-d-router-standalone 'router.proxy.failOpen must be false when .Values.router.coordinator.enabled' "${coordinator_args[@]}" \
  --set router.proxy.failOpen=true
expect_reject llm-d-router-standalone 'router.coordinator.gatewayPort 8081 collides with a proxy port' "${coordinator_args[@]}" \
  --set router.coordinator.gatewayPort=8081
expect_reject llm-d-router-standalone 'the EPP drops the body fields that the coordinator writes' "${coordinator_args[@]}" \
  --set router.callerAuth.secretName=
expect_reject llm-d-router-standalone 'the EPP drops the body fields that the coordinator writes' "${coordinator_args[@]}" \
  --set router.epp.pluginsConfigFile=custom.yaml \
  --set-string 'router.epp.pluginsCustomConfig.custom\.yaml=apiVersion: llm-d.ai/v1'
expect_reject llm-d-router-standalone 'the EPP verifies a caller signature, but the coordinator does not sign' "${coordinator_args[@]}" \
  --set router.callerAuth.secretName= --set router.epp.pluginsConfigFile=custom.yaml \
  --set-string 'router.epp.pluginsCustomConfig.custom\.yaml=requestHandler: {trustedCallerAuth: {secretFile: /etc/key}}'
expect_reject llm-d-router-standalone 'set router.epp.flags.allow-experimental-plugins=true' "${coordinator_args[@]}" \
  --set router.epp.flags.allow-experimental-plugins=false
# The check reads the resolved flag: any true spelling, or the value that cross-replica sets.
render_coordinator --set-string router.epp.flags.allow-experimental-plugins=1 > /dev/null
render_coordinator --set-string router.epp.flags.allow-experimental-plugins=True > /dev/null
render_coordinator --set router.epp.flags=null --set router.epp.haMode=all-active \
  --set router.epp.crossReplica.enabled=true --set router.epp.crossReplica.type=p2p > /dev/null
expect_reject llm-d-router-standalone 'router.coordinator.roles.render is not a role' "${coordinator_args[@]}" \
  --set router.coordinator.roles.render.enabled=true
expect_reject llm-d-router-standalone 'router.coordinator.roles.decode must be enabled' "${coordinator_args[@]}" \
  --set router.coordinator.roles.decode.enabled=false
# A custom EPP config replaces the built-in one, so the roles have no effect.
render_coordinator --set router.epp.pluginsConfigFile=custom.yaml --set router.coordinator.roles.decode.enabled=false \
  --set router.coordinator.roles.prefill.plugins.my-scorer.parameters.threshold=1 --set router.latencyPredictor.enabled=true \
  --set-string 'router.epp.pluginsCustomConfig.custom\.yaml=requestHandler: {trustedCallerAuth: {secretFile: /etc/key}}' > /dev/null
for role in encode prefill decode; do
  expect_reject llm-d-router-standalone "router.coordinator.roles.${role}.enabled must be a boolean" \
    "${coordinator_args[@]}" --set-string "router.coordinator.roles.${role}.enabled=false"
done
# A null encode.enabled keeps the default, so the EPP config has no encode profile.
output=$(render_coordinator --set router.coordinator.roles.encode.enabled=null) || exit 1
if ! grep -q -- "- name: decode$" <<<"${output}" || grep -q -- "- name: encode$" <<<"${output}"; then
  echo "router.coordinator.roles.encode.enabled=null did not keep the encode role disabled"
  exit 1
fi
expect_reject llm-d-router-standalone 'router.coordinator.roles.decode.plugins.my-scorer must be a map with' "${coordinator_args[@]}" \
  --set router.coordinator.roles.decode.plugins.my-scorer.parameters.threshold=1
expect_reject llm-d-router-standalone 'router.coordinator.roles.decode.plugins.my-scorer must be a map with' "${coordinator_args[@]}" \
  --set router.coordinator.roles.decode.plugins.my-scorer.type=1
expect_reject llm-d-router-standalone 'router.coordinator.roles.decode.plugins.queue-scorer.params is not supported' "${coordinator_args[@]}" \
  --set router.coordinator.roles.decode.plugins.queue-scorer.params.threshold=1
expect_reject llm-d-router-standalone 'router.coordinator.roles.decode.plugins.queue-scorer differs from the plugin of the same name in another role' "${coordinator_args[@]}" \
  --set router.coordinator.roles.decode.plugins.queue-scorer.parameters.threshold=1
expect_reject llm-d-router-standalone 'router.latencyPredictor.enabled is not supported with the built-in EPP config' "${coordinator_args[@]}" \
  --set router.latencyPredictor.enabled=true
for port_key in port gatewayPort metricsPort; do
  for bad_port in abc 90.5; do
    expect_reject llm-d-router-standalone "router.coordinator.${port_key} must be an integer" \
      "${coordinator_args[@]}" --set "router.coordinator.${port_key}=${bad_port}"
  done
done
# A null port keeps the default.
output=$(render_coordinator --set router.coordinator.gatewayPort=null) || exit 1
if ! grep -q "address: http://.*:8082" <<<"${output}"; then
  echo "router.coordinator.gatewayPort=null did not render the default port 8082"
  exit 1
fi
expect_reject llm-d-router-standalone 'router.coordinator.gatewayPort must be from 1 to 65535' "${coordinator_args[@]}" \
  --set router.coordinator.gatewayPort=70000
expect_reject llm-d-router-standalone 'router.coordinator.port and metricsPort must differ' "${coordinator_args[@]}" \
  --set router.coordinator.port=9090
expect_reject llm-d-router-standalone 'router.extraServicePorts must not have a port named "gateway" or with the number 8082' "${coordinator_args[@]}" \
  --set 'router.extraServicePorts[0].name=http' --set 'router.extraServicePorts[0].port=8081' \
  --set 'router.extraServicePorts[0].targetPort=8081' \
  --set 'router.extraServicePorts[1].name=other' --set 'router.extraServicePorts[1].port=8082'
expect_reject llm-d-router-standalone 'router.coordinator.minReadySeconds must be a whole number from 0 to 599' "${coordinator_args[@]}" \
  --set-string router.coordinator.minReadySeconds=abc
expect_reject llm-d-router-standalone 'minAvailable 1 requires at least 2 replicas' "${coordinator_args[@]}" \
  --set router.coordinator.replicas=1 --set router.coordinator.podDisruptionBudget.enabled=true \
  --set router.coordinator.podDisruptionBudget.minAvailable=1
expect_reject llm-d-router-standalone 'router.coordinator.config.server.listen_addr is set by the chart' "${coordinator_args[@]}" \
  --set 'router.coordinator.config.server.listen_addr=:9999'
expect_reject llm-d-router-standalone 'minAvailable and maxUnavailable are mutually exclusive' "${coordinator_args[@]}" \
  --set router.coordinator.podDisruptionBudget.enabled=true \
  --set router.coordinator.podDisruptionBudget.minAvailable=1 --set router.coordinator.podDisruptionBudget.maxUnavailable=1
expect_reject llm-d-router-standalone 'set minAvailable or maxUnavailable when the budget is enabled' "${coordinator_args[@]}" \
  --set router.coordinator.podDisruptionBudget.enabled=true
expect_reject llm-d-router-standalone 'router.coordinator.podLabels must not set chart-owned label' "${coordinator_args[@]}" \
  --set router.coordinator.podLabels.llm-d-router-coordinator=other
expect_reject llm-d-router-standalone '.Values.router.coordinator.config.pipeline.steps has the step type encode, but .Values.router.coordinator.roles.encode is not enabled' "${coordinator_args[@]}" \
  --set 'router.coordinator.config.pipeline.steps[0].type=encode' \
  --set 'router.coordinator.config.pipeline.steps[1].type=prefill' \
  --set 'router.coordinator.config.pipeline.steps[2].type=decode'
expect_reject llm-d-router-standalone 'router.coordinator.roles.prefill is not enabled' "${coordinator_args[@]}" \
  --set router.coordinator.roles.prefill.enabled=false
expect_reject llm-d-router-standalone '.Values.router.coordinator.enabled requires the built-in default-plugins.yaml or a custom EPP config: the built-in payload-agnostic.yaml has no profile for each role' "${coordinator_args[@]}" \
  --set router.epp.pluginsConfigFile=payload-agnostic.yaml
expect_reject llm-d-router-standalone '.Values.router.coordinator.enabled uses the header-profile-handler plugin' "${coordinator_args[@]}" \
  --set router.epp.flags.allow-experimental-plugins=false
expect_reject llm-d-router-standalone 'router.proxy.extraRoutes must not route to original_destination_cluster' "${coordinator_args[@]}" \
  --set 'router.proxy.extraRoutes[0].match.prefix=/extra' \
  --set 'router.proxy.extraRoutes[0].route.cluster=original_destination_cluster'
# The graceful drain waits for the requests of the two listeners, and keeps waiting while a count is missing.
output=$(render_coordinator --set router.coordinator.gatewayPort=9500 --set router.proxy.gracefulDrain.enabled=true \
  --set router.proxy.image=docker.io/envoyproxy/envoy:v1.40.2) || exit 1
drain_count=$(grep -F 'active=$(' <<<"${output}")
for counts in "0 0 0" "1 0 1" "0 2 2" "1 2 3" "0 - "; do
  IFS=' ' read -r client_count gateway_count expected <<<"${counts}"
  stats="http.http-8081.downstream_rq_active: ${client_count}
http.http-9500.downstream_rq_active: ${gateway_count}
http.admin.downstream_rq_active: 1"
  active=unset
  eval "${drain_count}"
  if [ "${active}" != "${expected}" ]; then
    echo "graceful drain with client and gateway requests '${client_count} ${gateway_count}': expected '${expected}', got '${active}'"
    exit 1
  fi
done
render_step_flags=(--set 'router.coordinator.config.pipeline.steps[0].type=render')
expect_reject llm-d-router-standalone 'has a render step without params.address' "${coordinator_args[@]}" "${render_step_flags[@]}"
expect_reject llm-d-router-standalone 'router.coordinator.renderService.enabled must be a boolean' "${coordinator_args[@]}" \
  --set-string router.coordinator.renderService.enabled=false
render_step_flags+=(--set router.coordinator.renderService.enabled=true)
expect_reject llm-d-router-standalone 'router.coordinator.renderService.port must be an integer' "${coordinator_args[@]}" "${render_step_flags[@]}" \
  --set router.coordinator.renderService.port=abc
expect_reject llm-d-router-standalone 'router.coordinator.renderService.targetPort must be from 1 to 65535' "${coordinator_args[@]}" "${render_step_flags[@]}" \
  --set router.coordinator.renderService.targetPort=70000
expect_reject llm-d-router-standalone 'router.coordinator.renderService.targetPort is required when .Values.router.modelServers.protocol is grpc' \
  "${coordinator_args[@]}" "${render_step_flags[@]}" --set router.modelServers.protocol=grpc
# The pods of a role that is not enabled: the Service would have no endpoints.
aggregated_flags=(--set router.coordinator.roles.prefill.enabled=false --set router.coordinator.config.pipeline.kv_connector=kv-none
  --set 'router.coordinator.config.pipeline.steps[1].type=decode')
expect_reject llm-d-router-standalone 'router.coordinator.renderService.matchLabels selects llm-d.ai/role: prefill, but .Values.router.coordinator.roles.prefill is not enabled' \
  "${coordinator_args[@]}" "${render_step_flags[@]}" "${aggregated_flags[@]}"
render_selector='select(.kind == "Service" and .metadata.name == "coordinator-validation-render") | .spec.selector | to_entries | map(.key + "=" + .value) | join(",")'
for role_label in decode null; do
  output=$(render_coordinator "${render_step_flags[@]}" "${aggregated_flags[@]}" \
    --set "router.coordinator.renderService.matchLabels.llm-d\.ai/role=${role_label}") || exit 1
  expected_selector="app=llm-instance-gateway"
  if [ "${role_label}" != "null" ]; then
    expected_selector+=",llm-d.ai/role=${role_label}"
  fi
  if [ "$("${YQ}" -N "${render_selector}" <<<"${output}")" != "${expected_selector}" ]; then
    echo "the render Service with the role label ${role_label} does not select '${expected_selector}'"
    exit 1
  fi
done
# Without pool labels, the error names the missing value.
expect_reject llm-d-router-standalone 'router.modelServers.matchLabels is required' --set router.inferencePool.create=false \
  --set router.proxy.mode=service --set router.proxy.failOpen=false --set router.coordinator.enabled=true \
  --set router.epp.flags.allow-experimental-plugins=true --set router.callerAuth.secretName=caller-auth "${render_step_flags[@]}"
# The Service selects only pods of the pool: renderService.matchLabels does not replace a pool label.
output=$(render_coordinator "${render_step_flags[@]}" --set router.coordinator.renderService.matchLabels.app=other) || exit 1
if [ "$("${YQ}" -N "${render_selector}" <<<"${output}")" != "app=llm-instance-gateway,llm-d.ai/role=prefill" ]; then
  echo "router.coordinator.renderService.matchLabels replaced a label of router.modelServers.matchLabels"
  exit 1
fi
# Another pod label, other ports, an explicit address that the chart keeps, and no address on the other steps.
output=$(render_coordinator "${render_step_flags[@]}" \
  --set 'router.coordinator.config.pipeline.steps[1].type=prefill' --set 'router.coordinator.config.pipeline.steps[2].type=decode' \
  --set router.coordinator.renderService.port=8100 --set router.coordinator.renderService.targetPort=8200 \
  --set 'router.coordinator.renderService.matchLabels.llm-d\.ai/role=prefill-decode' \
  --set 'router.coordinator.config.pipeline.steps[0].params.address=http://my-render:9000') || exit 1
if [ "$("${YQ}" -N 'select(.kind == "Service" and .metadata.name == "coordinator-validation-render") | .spec.selector["llm-d.ai/role"] + " " + (.spec.ports[0].port | tostring) + " " + (.spec.ports[0].targetPort | tostring)' <<<"${output}")" != "prefill-decode 8100 8200" ] \
  || ! grep -q "address: http://my-render:9000" <<<"${output}" || grep -q "address: http://coordinator-validation-render" <<<"${output}"; then
  echo "the render Service ignored its values, or the chart replaced the address of the render step"
  exit 1
fi
# The gateway chart needs the address of the Gateway, and a pool that does not skip the EPP.
expect_reject llm-d-router-gateway 'router.coordinator.config.gateway.address is required in the llm-d-router-gateway chart' \
  ${coordinator_gateway_flags} --set router.coordinator.config.gateway.address=
expect_reject llm-d-router-gateway 'router.inferencePool.failureMode must be FailClose when .Values.router.coordinator.enabled' \
  ${coordinator_gateway_flags} --set router.inferencePool.failureMode=FailOpen
# The chart does not see the failure mode of a pool that it does not create.
"${HELM}" template coordinator-validation "${SCRIPT_ROOT}/config/charts/llm-d-router-gateway" ${coordinator_gateway_flags} \
  --set router.inferencePool.create=false --set router.inferencePool.failureMode=FailOpen > /dev/null || exit 1
# Clients and the coordinator share the listener of the Gateway, so the EPP must verify the coordinator.
for policy in null trustCaller; do
  expect_reject llm-d-router-gateway 'requires caller authentication in the llm-d-router-gateway chart' \
    ${coordinator_gateway_flags} --set router.callerAuth.secretName= --set "router.epp.bodyFieldsSanitizationPolicy=${policy}"
done
expect_reject llm-d-router-gateway 'router.coordinator.secureServing must be false in the llm-d-router-gateway chart' \
  ${coordinator_gateway_flags} --set router.coordinator.secureServing=true
expect_reject llm-d-router-gateway 'router.coordinator.roles.prefill is not enabled' \
  ${coordinator_gateway_flags} --set router.coordinator.roles.prefill.enabled=false
# The ports of the standalone proxy are free in this chart, which renders no proxy.
"${HELM}" template coordinator-validation "${SCRIPT_ROOT}/config/charts/llm-d-router-gateway" ${coordinator_gateway_flags} \
  --set router.coordinator.gatewayPort=0 > /dev/null || exit 1
expect_reject llm-d-router-gateway 'router.proxy.extraRoutes is not supported in the llm-d-router-gateway chart, which renders no proxy' \
  ${coordinator_gateway_flags} --set router.coordinator.gatewayPort=0 \
  --set 'router.proxy.extraRoutes[0].route.cluster=original_destination_cluster'
"${HELM}" template coordinator-validation "${SCRIPT_ROOT}/config/charts/llm-d-router-gateway" ${coordinator_gateway_flags} \
  --set router.coordinator.gatewayPort=8081 --set 'router.extraServicePorts[0].name=gateway' \
  --set 'router.extraServicePorts[0].port=8081' > /dev/null || exit 1
# A call with a profile that has no route would go back to the coordinator, so each omni-stage profile has a route.
output=$("${HELM}" template coordinator-validation "${SCRIPT_ROOT}/config/charts/llm-d-router-gateway" ${coordinator_gateway_flags} \
  --set 'router.coordinator.config.pipeline.steps[0].type=omni-stage' --set 'router.coordinator.config.pipeline.steps[0].params.profile=thinker' \
  --set 'router.coordinator.config.pipeline.steps[1].type=omni-stage' --set 'router.coordinator.config.pipeline.steps[1].params.profile=decode') || exit 1
if [ "$("${YQ}" -N 'select(.kind == "HTTPRoute") | .metadata.name' <<<"${output}" | sort | tr '\n' ' ')" != "coordinator-validation coordinator-validation-decode coordinator-validation-encode coordinator-validation-prefill coordinator-validation-thinker " ]; then
  echo "The gateway chart did not render one HTTPRoute for each profile of the coordinator's calls"
  exit 1
fi
# An omni-stage call uses the path /v1/run, which the routes and the EPP must accept.
if [ "$("${YQ}" -N 'select(.kind == "HTTPRoute" and .metadata.name == "*-thinker") | .spec.rules[0].matches[] | select(.path.value == "/v1/run") | .path.type + " " + .headers[0].value' <<<"${output}")" != "Exact thinker" ] \
  || [ "$("${YQ}" -N 'select(.kind == "ConfigMap" and .metadata.name == "*-epp") | .data["default-plugins.yaml"]' <<<"${output}" | "${YQ}" '.requestHandler.httpAllowedPaths | join(",")')" != "/v1/run" ]; then
  echo "The gateway chart did not add the path of the omni-stage calls to the routes and the EPP config"
  exit 1
fi
omni_stage_flags=(--set 'router.coordinator.config.pipeline.steps[0].type=omni-stage' --set 'router.coordinator.config.pipeline.steps[0].params.profile=decode')
output=$(render_coordinator "${omni_stage_flags[@]}") || exit 1
if ! grep -Fq '|/v1/run|' <<<"${output}"; then
  echo "The standalone chart did not add the path of the omni-stage calls to the proxy routes"
  exit 1
fi
custom_epp_flags=(--set router.epp.pluginsConfig.apiVersion=llm-d.ai/v1 --set router.epp.pluginsConfig.kind=EndpointPickerConfig
  --set router.epp.pluginsConfig.requestHandler.trustedCallerAuth.secretFile=/etc/llm-d/caller-auth/secret)
expect_reject llm-d-router-gateway 'add /v1/run to requestHandler.httpAllowedPaths' \
  ${coordinator_gateway_flags} "${omni_stage_flags[@]}" "${custom_epp_flags[@]}"
"${HELM}" template coordinator-validation "${SCRIPT_ROOT}/config/charts/llm-d-router-gateway" ${coordinator_gateway_flags} \
  "${omni_stage_flags[@]}" "${custom_epp_flags[@]}" --set 'router.epp.pluginsConfig.requestHandler.httpAllowedPaths[0]=/v1/run' > /dev/null || exit 1
expect_reject llm-d-router-gateway 'is not a valid HTTPRoute name' \
  ${coordinator_gateway_flags} "${omni_stage_flags[@]}" --set 'router.coordinator.config.pipeline.steps[0].params.profile=Thinker_1'
frontend_args=("${coordinator_args[@]}" ${coordinator_frontend_flags} --set router.coordinator.config.pipeline.worker_protocol=grpc)
expect_reject llm-d-router-standalone 'router.coordinator.frontend.enabled must be a boolean' "${coordinator_args[@]}" \
  --set-string router.coordinator.frontend.enabled=false
expect_reject llm-d-router-standalone 'router.coordinator.frontend.image.registry, repository and tag (or digest) are required' "${coordinator_args[@]}" \
  --kube-version 1.29.0 --set router.coordinator.frontend.enabled=true
expect_reject llm-d-router-standalone 'router.coordinator.frontend.enabled requires Kubernetes 1.29+ for native sidecars, got v1.28.0' \
  "${frontend_args[@]}" --kube-version 1.28.0
expect_reject llm-d-router-standalone 'router.coordinator.frontend.engine must be one of' "${frontend_args[@]}" \
  --set router.coordinator.frontend.engine=trt
expect_reject llm-d-router-standalone 'router.coordinator.frontend.engine "vllm" requires router.coordinator.config.pipeline.worker_protocol="grpc", got "http"' \
  "${coordinator_args[@]}" ${coordinator_frontend_flags}
expect_reject llm-d-router-standalone 'router.coordinator.frontend.engine "sglang" requires router.coordinator.config.pipeline.worker_protocol="http", got "grpc"' \
  "${frontend_args[@]}" --set router.coordinator.frontend.engine=sglang
# The Coordinator accepts an empty server section.
render_coordinator ${coordinator_frontend_flags} --set router.coordinator.config.pipeline.worker_protocol=grpc \
  --set router.coordinator.config.server=null > /dev/null
for port_key in port callbackPort; do
  expect_reject llm-d-router-standalone "router.coordinator.frontend.${port_key} must be an integer" "${frontend_args[@]}" \
    --set "router.coordinator.frontend.${port_key}=http"
  for bad_port in 0 65536; do
    expect_reject llm-d-router-standalone "router.coordinator.frontend.${port_key} must be from 1 to 65535" "${frontend_args[@]}" \
      --set "router.coordinator.frontend.${port_key}=${bad_port}"
  done
  expect_reject llm-d-router-standalone "router.coordinator.frontend.${port_key} and .Values.router.coordinator.port must differ" "${frontend_args[@]}" \
    --set "router.coordinator.frontend.${port_key}=8081"
  expect_reject llm-d-router-standalone "router.coordinator.frontend.${port_key} and .Values.router.coordinator.metricsPort must differ" "${frontend_args[@]}" \
    --set "router.coordinator.frontend.${port_key}=9090"
done
expect_reject llm-d-router-standalone 'router.coordinator.frontend.port and callbackPort must differ' "${frontend_args[@]}" \
  --set router.coordinator.frontend.callbackPort=8000
for bad_limit in -1 1.5 many; do
  expect_reject llm-d-router-standalone "router.coordinator.frontend.maxInflight must be a non-negative integer, got \"${bad_limit}\"" \
    "${frontend_args[@]}" --set "router.coordinator.frontend.maxInflight=${bad_limit}"
done
expect_reject llm-d-router-standalone 'router.coordinator.config.server.loopback is set by the chart' "${frontend_args[@]}" \
  --set router.coordinator.config.server.loopback.engine=vllm
expect_reject llm-d-router-standalone 'router.coordinator.terminationGracePeriodSeconds (30) must exceed' "${frontend_args[@]}" \
  --set router.coordinator.terminationGracePeriodSeconds=30 --set router.coordinator.config.server.drain_timeout=10s
expect_reject llm-d-router-standalone 'server.shutdown_timeout (35s)' "${frontend_args[@]}" \
  --set router.coordinator.terminationGracePeriodSeconds=35 --set router.coordinator.config.server.drain_timeout=10s \
  --set router.coordinator.config.server.shutdown_timeout=null
expect_reject llm-d-router-standalone 'server.shutdown_timeout (85s)' "${frontend_args[@]}" \
  --set router.coordinator.config.server.drain_timeout=1m
expect_reject llm-d-router-standalone 'server.shutdown_timeout (3625s)' "${frontend_args[@]}" \
  --set router.coordinator.config.server.drain_timeout=1h
for timeout_key in drain_timeout shutdown_timeout; do
  for bad_timeout in -10s 10sfoo 1m30s 10; do
    expect_reject llm-d-router-standalone "router.coordinator.config.server.${timeout_key} must be a whole number of seconds, minutes or hours such as 30s, got \"${bad_timeout}\"" \
      "${frontend_args[@]}" --set "router.coordinator.config.server.${timeout_key}=${bad_timeout}"
  done
done
render_coordinator "${frontend_args[@]}" --set router.coordinator.terminationGracePeriodSeconds=11 \
  --set router.coordinator.config.server.drain_timeout=10s --set router.coordinator.config.server.shutdown_timeout=0s > /dev/null
drain_args=("${frontend_args[@]}" --kube-version 1.30.0 --set router.coordinator.config.server.drain_timeout=10s)
expect_reject llm-d-router-standalone 'router.coordinator.terminationGracePeriodSeconds (50) must exceed the preStop sleep plus server.drain_timeout plus server.shutdown_timeout (50s)' \
  "${drain_args[@]}" --set router.coordinator.terminationGracePeriodSeconds=50
expect_reject llm-d-router-standalone 'router.coordinator.terminationGracePeriodSeconds (55) must exceed the preStop sleep plus server.drain_timeout plus server.shutdown_timeout (55s)' \
  "${drain_args[@]}" --set router.coordinator.terminationGracePeriodSeconds=55 --set router.coordinator.lifecycle.preStop.sleep.seconds=20
render_coordinator "${drain_args[@]}" --set router.coordinator.terminationGracePeriodSeconds=51 > /dev/null
for lifecycle in '{}' '{"preStop":null}' '{"preStop":{"sleep":null}}'; do
  render_coordinator "${drain_args[@]}" --set router.coordinator.terminationGracePeriodSeconds=36 \
    --set-json "router.coordinator.lifecycle=${lifecycle}" > /dev/null
done
for chart in llm-d-router-gateway llm-d-router-standalone; do
  expect_reject "${chart}" 'router.coordinator.enabled must be a boolean' \
    --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false \
    --set-string router.coordinator.enabled=false
done
# One EPP for each role.
per_role_flags=(--set router.coordinator.eppTopology=perRole)
expect_reject llm-d-router-standalone 'router.coordinator.eppTopology must be one of [single, perRole], got "perrole"' "${coordinator_args[@]}" \
  --set router.coordinator.eppTopology=perrole
# The first template that Helm renders in the gateway chart checks the values before it uses them.
expect_reject llm-d-router-gateway '.Values.router.coordinator.roles.decode.epp must be a map' \
  ${coordinator_gateway_flags} "${per_role_flags[@]}" --set-json 'router.coordinator.roles.decode.epp=["a"]'
# The gateway chart requires the labels of the model server pods also when each pool adds the label of its role.
expect_reject llm-d-router-gateway '.Values.router.modelServers.matchLabels is required' \
  ${coordinator_gateway_flags/--set router.modelServers.matchLabels.app=llm-instance-gateway/} "${per_role_flags[@]}"
# In the single topology, an EPP without the pool of the chart needs no labels: a discovery plugin can supply the endpoints, and the EPP rejects an --endpoint-selector with one.
"${HELM}" template "${SCRIPT_ROOT}/config/charts/llm-d-router-gateway" --set router.inferencePool.create=false --set router.modelServers.type=vllm > /dev/null \
  || { echo "The single topology rejected router.inferencePool.create=false without router.modelServers.matchLabels"; exit 1; }
# Each reader of a per-role pool uses the name of the InferencePool, which comes from the cut base name. An enabled encode role has its pool.
per_role_pool_query='select(.kind == "HTTPRoute" and .spec.rules[0].backendRefs[0].kind == "InferencePool") | (.spec.rules[0].matches[0].headers[] | select(.name == "x-llm-d-epp-profile") | .value) + "=" + .spec.rules[0].backendRefs[0].name'
key=coordinator-per-role-long-name
output=$("${HELM}" template "${SCRIPT_ROOT}/config/charts/llm-d-router-gateway" ${coordinator_gateway_flags} "${per_role_flags[@]}" --set router.coordinator.roles.encode.enabled=true \
  --set router.fullnameOverride=a-release-name-of-40-characters-abcdefgh --set 'router.inferenceObjectives[0].name=batch' --set 'router.inferenceObjectives[0].priority=1') || exit 1
per_role_pools="a-release-name-of-40-characters-a-decode,a-release-name-of-40-characters-a-encode,a-release-name-of-40-characters-prefill,"
expect_per_role "the InferencePools" "$("${YQ}" -N 'select(.kind == "InferencePool") | .metadata.name' <<<"${output}" | sort | tr '\n' ',')" "${per_role_pools}"
expect_per_role "the poolRefs of the InferenceObjective" "$("${YQ}" -N 'select(.kind == "InferenceObjective") | .spec.poolRefs[].name' <<<"${output}" | sort | tr '\n' ',')" "${per_role_pools}"
expect_per_role "the --pool-name of the EPPs" "$("${YQ}" -N 'select(.kind == "Deployment" and .metadata.name == "*-epp") | .spec.template.spec.containers[0].args | join(" ")' <<<"${output}" | grep -o -- '--pool-name[ =][^ ]*' | sed 's/.*[ =]//' | sort | tr '\n' ',')" "${per_role_pools}"
expect_per_role "the pools of the HTTPRoutes" "$("${YQ}" -N "${per_role_pool_query}" <<<"${output}" | sort | tr '\n' ',')" \
  "decode=a-release-name-of-40-characters-a-decode,encode=a-release-name-of-40-characters-a-encode,prefill=a-release-name-of-40-characters-prefill,"
# Without the pools of the chart, the routes name the pools that the user creates, and each EPP selects the pods of its role.
key=coordinator-per-role-no-pool
output=$("${HELM}" template "${SCRIPT_ROOT}/config/charts/llm-d-router-gateway" ${coordinator_gateway_flags} "${per_role_flags[@]}" --set router.inferencePool.create=false) || exit 1
expect_per_role "the InferencePools" "$("${YQ}" -N 'select(.kind == "InferencePool") | .metadata.name' <<<"${output}")" ""
expect_per_role "the --endpoint-selector of the EPPs" "$("${YQ}" -N 'select(.kind == "Deployment" and .metadata.name == "*-epp") | .spec.template.spec.containers[0].args | join(" ")' <<<"${output}" | grep -o -- '--endpoint-selector[ =][^ ]*' | sed 's/^--endpoint-selector[ =]//' | sort | tr '\n' ' ')" "app=llm-instance-gateway,llm-d.ai/role=decode app=llm-instance-gateway,llm-d.ai/role=prefill "
expect_per_role "the pools of the HTTPRoutes" "$("${YQ}" -N "${per_role_pool_query}" <<<"${output}" | sort | tr '\n' ',')" "decode=release-name-decode,encode=release-name-decode,prefill=release-name-prefill,"
# The paths of a route to a role pool are those of the EPP config of that role.
key=coordinator-per-role-parsers
output=$("${HELM}" template "${SCRIPT_ROOT}/config/charts/llm-d-router-gateway" ${coordinator_gateway_flags} "${per_role_flags[@]}" --set 'router.epp.parsers[0]=vllmgrpc-parser' \
  --set 'router.coordinator.roles.prefill.epp.parsers[0]=vllminference-parser' --set 'router.coordinator.roles.decode.epp.parsers[0]=vllminference-parser') || exit 1
expect_per_role "the gRPC generate paths of the HTTPRoutes" "$("${YQ}" -N 'select(.kind == "HTTPRoute") | .metadata.name + "=" + ([.spec.rules[0].matches[].path.value | select(test("/Generate"))] | join("+"))' <<<"${output}" | tr '\n' ',')" \
  "release-name=/vllm.grpc.engine.VllmEngine/Generate,release-name-encode=/vllm.Inference/Generate+/vllm.Inference/GenerateStream,release-name-prefill=/vllm.Inference/Generate+/vllm.Inference/GenerateStream,release-name-decode=/vllm.Inference/Generate+/vllm.Inference/GenerateStream,"
# A host of another provider is not a DestinationRule host.
"${HELM}" template "${SCRIPT_ROOT}/config/charts/llm-d-router-gateway" ${coordinator_gateway_flags} "${per_role_flags[@]}" --set provider.name=gke --set provider.istio.destinationRule.host=my-epp.example > /dev/null \
  || { echo "eppTopology=perRole rejected provider.istio.destinationRule.host without the Istio provider"; exit 1; }
# The reasons of the rejections hold in the gateway chart, which has no proxy.
expect_reject llm-d-router-gateway 'does not support router.epp.haMode=priority-routing: the chart renders priority routing only for the EPP of the release' \
  ${coordinator_gateway_flags} "${per_role_flags[@]}" --set router.epp.haMode=priority-routing
expect_reject llm-d-router-gateway 'roles.decode must be enabled: the decode role takes the calls that name no other enabled role' \
  ${coordinator_gateway_flags} "${per_role_flags[@]}" --set router.coordinator.roles.decode.enabled=false
# kubectl-validate has no DestinationRule schema, so the Istio provider is only in this unvalidated render.
per_role_rules=$("${HELM}" template "${SCRIPT_ROOT}/config/charts/llm-d-router-gateway" ${coordinator_gateway_flags} "${per_role_flags[@]}" --set provider.name=istio \
  | "${YQ}" -N 'select(.kind == "DestinationRule") | .metadata.name + " " + .spec.host' | sort | tr '\n' ',')
if [ "${per_role_rules}" != "release-name-decode-epp release-name-decode-epp.default.svc.cluster.local,release-name-prefill-epp release-name-prefill-epp.default.svc.cluster.local," ]; then
  echo "The perRole topology did not render one DestinationRule for each EPP: ${per_role_rules}"
  exit 1
fi
expect_reject llm-d-router-gateway 'eppTopology=perRole does not support provider.istio.destinationRule.host' \
  ${coordinator_gateway_flags} "${per_role_flags[@]}" --set provider.name=istio --set provider.istio.destinationRule.host=my-epp.example
# A router.proxy that is not a map gets the message of the chart with a coordinator too, and a null renders in the perRole topology.
expect_reject llm-d-router-gateway 'router.proxy="bad" is not supported in the llm-d-router-gateway chart' ${coordinator_gateway_flags} --set router.proxy=bad
"${HELM}" template "${SCRIPT_ROOT}/config/charts/llm-d-router-gateway" ${coordinator_gateway_flags} "${per_role_flags[@]}" --set router.proxy=null > /dev/null \
  || { echo "eppTopology=perRole rejected router.proxy=null"; exit 1; }
# Each DestinationRule has the TLS mode of its EPP and a host in router.clusterDomain.
key=coordinator-per-role-istio
expect_per_role "the hosts and the TLS modes of the DestinationRules" "$("${HELM}" template "${SCRIPT_ROOT}/config/charts/llm-d-router-gateway" ${coordinator_gateway_flags} "${per_role_flags[@]}" --set provider.name=istio \
  --set router.clusterDomain=test.local --set router.coordinator.roles.prefill.epp.flags.secure-serving=false \
  | "${YQ}" -N 'select(.kind == "DestinationRule") | .spec.host + " " + .spec.trafficPolicy.tls.mode' | sort | tr '\n' ',')" \
  "release-name-decode-epp.default.svc.test.local SIMPLE,release-name-prefill-epp.default.svc.test.local DISABLE,"
expect_reject llm-d-router-standalone 'eppTopology=perRole does not support an omni-stage step' "${coordinator_args[@]}" "${per_role_flags[@]}" \
  --set 'router.coordinator.config.pipeline.steps[0].type=omni-stage' --set 'router.coordinator.config.pipeline.steps[0].params.profile=decode'
expect_reject llm-d-router-standalone 'eppTopology=perRole does not support router.epp.haMode=priority-routing' "${coordinator_args[@]}" "${per_role_flags[@]}" \
  --set router.epp.haMode=priority-routing
expect_reject llm-d-router-standalone 'router.coordinator.roles.decode.epp applies only with eppTopology=perRole' "${coordinator_args[@]}" \
  --set router.coordinator.roles.decode.epp.replicas=3
for map_key in epp matchLabels; do
  expect_reject llm-d-router-standalone "router.coordinator.roles.decode.${map_key} must be a map" "${coordinator_args[@]}" "${per_role_flags[@]}" \
    --set-json "router.coordinator.roles.decode.${map_key}=[\"a\"]"
done
expect_reject llm-d-router-standalone 'the prefill EPP drops the body fields that the coordinator writes' "${coordinator_args[@]}" "${per_role_flags[@]}" \
  --set router.coordinator.roles.prefill.epp.pluginsConfigFile=custom.yaml \
  --set-string 'router.coordinator.roles.prefill.epp.pluginsCustomConfig.custom\.yaml=apiVersion: llm-d.ai/v1'
expect_reject llm-d-router-standalone 'the built-in payload-agnostic.yaml has no profile for each role' "${coordinator_args[@]}" "${per_role_flags[@]}" \
  --set router.coordinator.roles.prefill.epp.pluginsConfigFile=payload-agnostic.yaml
# The proxy selects a per-role EPP by the role, also when a custom config replaces the built-in one.
custom_epp_config=(--set router.epp.pluginsConfigFile=custom.yaml
  --set-string 'router.epp.pluginsCustomConfig.custom\.yaml=requestHandler: {trustedCallerAuth: {secretFile: /etc/key}}')
expect_reject llm-d-router-standalone 'router.coordinator.roles.decode must be enabled' "${coordinator_args[@]}" "${per_role_flags[@]}" \
  "${custom_epp_config[@]}" --set router.coordinator.roles.decode.enabled=false
expect_reject llm-d-router-standalone 'router.coordinator.roles.prefill is not enabled' "${coordinator_args[@]}" "${per_role_flags[@]}" \
  "${custom_epp_config[@]}" --set router.coordinator.roles.prefill.enabled=false
# Prints the seconds of the default preStop sleep of the Coordinator container, or "null". Parameters: helm arguments.
coordinator_pre_stop() {
  render_coordinator "$@" | "${YQ}" -N 'select(.kind == "Deployment") | .spec.template.spec.containers[] | select(.name == "coordinator") | .lifecycle.preStop.sleep.seconds'
}
# Each line is the expected preStop sleep and the helm arguments of the render.
while read -r want_pre_stop pre_stop_args; do
  # shellcheck disable=SC2086
  got_pre_stop="$(coordinator_pre_stop ${pre_stop_args})" || exit 1
  if [ "${got_pre_stop}" != "${want_pre_stop}" ]; then
    echo "Coordinator preStop sleep for '${pre_stop_args}': got '${got_pre_stop}', want '${want_pre_stop}'"
    exit 1
  fi
done <<'EOF_COORDINATOR_PRE_STOP'
15 --kube-version 1.30.0
null --kube-version 1.29.0
null --kube-version 1.30.0 --set-json router.coordinator.lifecycle={}
EOF_COORDINATOR_PRE_STOP
# A null topology keeps the default.
output=$(render_coordinator --set router.coordinator.eppTopology=null) || exit 1
if [ "$("${YQ}" -N 'select(.kind == "Deployment") | .metadata.name' <<<"${output}" | sort | tr '\n' ' ')" != "coordinator-validation-coordinator coordinator-validation-epp coordinator-validation-proxy " ]; then
  echo "router.coordinator.eppTopology=null did not render the single topology"
  exit 1
fi
# The settings of one role change only the EPP of that role.
output=$(render_coordinator "${per_role_flags[@]}" --set router.coordinator.roles.decode.epp.replicas=3 \
  --set router.coordinator.roles.decode.epp.haMode=all-active --set router.coordinator.roles.decode.matchLabels.tier=gold) || exit 1
if [ "$("${YQ}" -N 'select(.kind == "Deployment" and .metadata.name == "*-epp") | .metadata.name + " " + (.spec.replicas | tostring)' <<<"${output}" | sort | tr '\n' ' ')" != "coordinator-validation-decode-epp 3 coordinator-validation-prefill-epp 1 " ] \
  || [ "$(grep -c 'tier=gold' <<<"${output}")" != "1" ]; then
  echo "router.coordinator.roles.decode.epp or matchLabels did not apply to the decode EPP alone"
  exit 1
fi
# A false value of a role replaces a true value of router.epp.
output=$(render_coordinator "${per_role_flags[@]}" --set router.epp.podDisruptionBudget.enabled=true --set router.epp.podDisruptionBudget.maxUnavailable=1 \
  --set router.coordinator.roles.decode.epp.podDisruptionBudget.enabled=false) || exit 1
if [ "$("${YQ}" -N 'select(.kind == "PodDisruptionBudget") | .metadata.name' <<<"${output}")" != "coordinator-validation-prefill-epp" ]; then
  echo "router.coordinator.roles.decode.epp did not replace a true value of router.epp with false"
  exit 1
fi
# The base name is cut so that each per-role name has 40 characters or fewer, and the proxy uses the same names.
output=$(render_coordinator "${per_role_flags[@]}" --set router.fullnameOverride=a-release-name-of-40-characters-abcdefgh) || exit 1
for role_epp in a-release-name-of-40-characters-prefill-epp a-release-name-of-40-characters-a-decode-epp; do
  if ! grep -q "^  name: ${role_epp}-discovery$" <<<"${output}" || ! grep -q "address: ${role_epp}-discovery\." <<<"${output}"; then
    echo "The per-role EPP ${role_epp} and its proxy address do not match for a long name"
    exit 1
  fi
done
# A base name with "-" or "--" at the cut of 40 characters gives a label value that does not end with "-".
for base_name in abcdefghijabcdefghijabcdefghijabcdefghi-x abcdefghijabcdefghijabcdefghijabcdefgh--x; do
  output=$(render_coordinator "${per_role_flags[@]}" --set "router.fullnameOverride=${base_name}") || exit 1
  if [ "$("${YQ}" -N '.metadata.labels["app.kubernetes.io/name"] | select(. == "*-")' <<<"${output}" | sort -u)" != "" ]; then
    echo "The perRole topology rendered an app.kubernetes.io/name label that ends with '-' for the name ${base_name}"
    exit 1
  fi
done
# The proxy cluster of a role uses the ports and the TLS setting of the role, and the other clusters keep those of router.epp.
output=$(render_coordinator "${per_role_flags[@]}" --set router.coordinator.roles.prefill.epp.flags.grpc-port=9010 \
  --set router.coordinator.roles.prefill.epp.flags.secure-serving=false --set router.coordinator.roles.prefill.epp.grpcHealthPort=9013 \
  --set router.coordinator.roles.encode.enabled=true --set router.coordinator.roles.encode.epp.extProcPort=9020) || exit 1
role_clusters=$("${YQ}" 'select(.kind == "ConfigMap" and .metadata.name == "coordinator-validation-envoy") | .data["envoy.yaml"]' <<<"${output}" \
  | "${YQ}" '.static_resources.clusters[] | select(.name == "ext_proc*") | .name + " " + (.load_assignment.endpoints[0].lb_endpoints[0].endpoint | (.address.socket_address.port_value | tostring) + " " + (.health_check_config.port_value | tostring)) + " tls=" + (has("transport_socket") | tostring)' | sort)
if [ "${role_clusters}" != "ext_proc 9002 9003 tls=true
ext_proc_encode 9020 9003 tls=true
ext_proc_prefill 9010 9013 tls=false" ]; then
  echo "The proxy clusters do not use the ports and the TLS setting of each role:"
  echo "${role_clusters}"
  exit 1
fi
# A null value of a role drops the key, also when the chart has no default for it.
cat > "${TEMP_DIR}/role-null-values.yaml" <<EOF
router:
  epp:
    flags:
      v: 5
  coordinator:
    roles:
      decode:
        matchLabels:
          tier: null
        epp:
          flags:
            v: null
            kv-cache-usage-percentage-metric: null
EOF
output=$(render_coordinator "${per_role_flags[@]}" -f "${TEMP_DIR}/role-null-values.yaml") || exit 1
decode_args=$("${YQ}" -N 'select(.kind == "Deployment" and .metadata.name == "coordinator-validation-decode-epp") | .spec.template.spec.containers[0].args | join(" ")' <<<"${output}")
if grep -q 'nil\|tier\|--v=\|kv-cache-usage' <<<"${decode_args}" || ! grep -q -- "--v=5" <<<"${output}"; then
  echo "A null value of a role was rendered or changed another EPP: ${decode_args}"
  exit 1
fi
expect_reject llm-d-router-standalone 'router.coordinator.roles.encode.epp is set, but the role is not enabled' "${coordinator_args[@]}" "${per_role_flags[@]}" \
  --set router.coordinator.roles.encode.epp.replicas=5
expect_reject llm-d-router-standalone 'health-checking cannot be false) for the prefill EPP' "${coordinator_args[@]}" "${per_role_flags[@]}" \
  --set router.coordinator.roles.prefill.epp.flags.health-checking=false
expect_reject llm-d-router-standalone 'eppTopology=perRole does not support router.epp.haMode=gke-preferred-backends' "${coordinator_args[@]}" "${per_role_flags[@]}" \
  --set provider.name=gke --set router.epp.haMode=gke-preferred-backends
expect_reject llm-d-router-standalone 'eppTopology=perRole does not support router.monitoring.prometheus.auth.secretName' "${coordinator_args[@]}" "${per_role_flags[@]}" \
  --set router.monitoring.prometheus.auth.secretName=shared
# The autoscaling of the proxy is a setting of the release, and the metrics objects of each EPP have their own names.
output=$(render_coordinator "${per_role_flags[@]}" --set router.proxy.autoscaling.enabled=true --set router.proxy.autoscaling.minReplicas=2 \
  --set router.proxy.autoscaling.maxReplicas=4 --set router.monitoring.prometheus.enabled=true --set router.monitoring.prometheus.auth.enabled=true) || exit 1
if [ "$("${YQ}" -N 'select(.kind == "HorizontalPodAutoscaler") | .metadata.name' <<<"${output}")" != "coordinator-validation-proxy" ] \
  || [ "$("${YQ}" -N 'select(.kind == "Secret") | .metadata.name' <<<"${output}" | sort | tr '\n' ' ')" != "coordinator-validation-decode-metrics-reader-secret coordinator-validation-prefill-metrics-reader-secret " ]; then
  echo "The perRole topology did not render one proxy autoscaler and one metrics Secret for each EPP"
  exit 1
fi
echo "Coordinator validation checks passed."

echo "Verifying leader-election RBAC..."
verify_leader_election_rbac() {
  local chart="$1" expected="$2"
  shift 2
  local output="${TEMP_DIR}/${chart}-leader-election.yaml"
  local args=()
  if [ "${chart}" == "llm-d-router-standalone" ]; then
    args+=(--set router.inferencePool.create=false)
  fi
  if ! "${HELM}" template leader-election "${SCRIPT_ROOT}/config/charts/${chart}" \
    --namespace election-test --set router.modelServers.matchLabels.app=llm-instance-gateway \
    "${args[@]}" "$@" > "${output}"; then
    echo "Leader-election rendering failed for ${chart}: $*"
    exit 1
  fi
  local name actual
  for name in leader-election-epp-leader-election leader-election-epp-leader-election-binding; do
    if grep -q -- "^  name: ${name}$" "${output}"; then
      actual=true
    else
      actual=false
    fi
    if [ "${actual}" != "${expected}" ]; then
      echo "${chart}: expected ${name} present=${expected}, got ${actual}; flags: $*"
      exit 1
    fi
  done
  if [ "${expected}" == "true" ]; then
    if ! grep -Fq -- 'resources: [ "leases" ]' "${output}"; then
      echo "${chart}: leader-election Role is missing lease permissions"
      exit 1
    fi
  fi
}

for chart in llm-d-router-gateway llm-d-router-standalone; do
  verify_leader_election_rbac "${chart}" false
  verify_leader_election_rbac "${chart}" false --set router.epp.haMode=none
  verify_leader_election_rbac "${chart}" true --set router.epp.haMode=leader-elected
  verify_leader_election_rbac "${chart}" true --set router.epp.haMode=leader-elected --set router.epp.replicas=2
  verify_leader_election_rbac "${chart}" false --set router.epp.haMode=all-active --set router.epp.replicas=2
  verify_leader_election_rbac "${chart}" false --set router.epp.haMode=all-active --set router.epp.autoscaling.enabled=true
  # router.epp.haMode owns the flag; an explicit value renders only when it agrees with the mode.
  for value in true True TRUE t T 1; do
    verify_leader_election_rbac "${chart}" true --set router.epp.haMode=leader-elected \
      --set-string "router.epp.flags.ha-enable-leader-election=${value}"
  done
  for value in false False FALSE f F 0; do
    verify_leader_election_rbac "${chart}" false --set router.epp.haMode=all-active \
      --set-string "router.epp.flags.ha-enable-leader-election=${value}"
  done
  if [ "${chart}" == "llm-d-router-gateway" ]; then
    mode_flags=(--set provider.name=gke --set router.epp.haMode=gke-preferred-backends)
  else
    mode_flags=(--set router.proxy.mode=service --set router.epp.haMode=priority-routing --set router.inferencePool.create=false)
  fi
  verify_leader_election_rbac "${chart}" false "${mode_flags[@]}"
  echo "Leader-election RBAC checks passed for ${chart}."
done

echo "Verifying EPP autoscaling (HPA) rendering and validations..."
hpa_out="${TEMP_DIR}/hpa-render.yaml"
hpa_deploy="${TEMP_DIR}/hpa-deployment.yaml"
render() {
  "${HELM}" template hpa "${SCRIPT_ROOT}/config/charts/${chart}" \
    "${hpa_args[@]}" "$@"
}
# Renders the chart and extracts the EPP Deployment document into ${hpa_deploy}.
render_ok() {
  render "$@" > "${hpa_out}" || { echo "${chart}: render failed: $*"; exit 1; }
  awk 'BEGIN{RS="---"} (/\nkind: Deployment/ || /^kind: Deployment/) && /name: hpa-epp/ {print}' "${hpa_out}" > "${hpa_deploy}"
  [ -s "${hpa_deploy}" ] || { echo "${chart}: EPP Deployment not rendered: $*"; exit 1; }
}
expect_hpa_reject() {
  local message="$1"
  shift
  expect_reject "${chart}" "${message}" "${hpa_args[@]}" "$@"
}
require() { grep -q -- "$1" "$2" || { echo "${chart}: expected '$1' in $2"; exit 1; }; }
forbid() { ! grep -q -- "$1" "$2" || { echo "${chart}: unexpected '$1' in $2"; exit 1; }; }

for chart in llm-d-router-gateway llm-d-router-standalone; do
  hpa_args=(--set router.modelServers.matchLabels.app=test-app --set router.epp.autoscaling.enabled=true \
    --set router.epp.haMode=all-active)
  if [ "${chart}" == "llm-d-router-gateway" ]; then
    mode_flags=(--set provider.name=gke --set router.epp.haMode=gke-preferred-backends)
    mode_error='router.epp.haMode=gke-preferred-backends sizes a StatefulSet and cannot be combined'
  else
    hpa_args+=(--set router.inferencePool.create=false)
    mode_flags=(--set router.proxy.mode=service --set router.epp.haMode=priority-routing)
    mode_error='router.epp.haMode=priority-routing sizes a StatefulSet and cannot be combined'
  fi

  render_ok --set router.epp.autoscaling.enabled=false
  require '^  replicas: 1$' "${hpa_deploy}"
  forbid 'kind: HorizontalPodAutoscaler' "${hpa_out}"

  render_ok
  require 'kind: HorizontalPodAutoscaler' "${hpa_out}"
  require 'minReplicas: 1' "${hpa_out}"
  require 'maxReplicas: 5' "${hpa_out}"
  require 'averageUtilization: 80' "${hpa_out}"
  forbid '^  replicas:' "${hpa_deploy}"
  require 'maxUnavailable: 0' "${hpa_deploy}"
  require 'maxSurge: 1' "${hpa_deploy}"
  require 'ha-enable-leader-election=false' "${hpa_deploy}"

  render_ok --set router.epp.deploymentStrategy.type=Recreate
  require 'type: Recreate' "${hpa_deploy}"
  forbid 'maxSurge:' "${hpa_deploy}"

  render_ok --set router.epp.autoscaling.minReplicas=3 --set router.epp.autoscaling.maxReplicas=3
  require 'minReplicas: 3' "${hpa_out}"
  require 'maxReplicas: 3' "${hpa_out}"

  render_ok --set router.epp.autoscaling.behavior.scaleDown.stabilizationWindowSeconds=300
  require 'stabilizationWindowSeconds: 300' "${hpa_out}"

  expect_hpa_reject "${mode_error}" "${mode_flags[@]}"
  expect_hpa_reject 'contradicts router.epp.haMode=all-active' \
    --set router.epp.flags.ha-enable-leader-election=true
  expect_hpa_reject 'router.epp.autoscaling.maxReplicas must be greater than or equal to minReplicas' \
    --set router.epp.autoscaling.minReplicas=5 --set router.epp.autoscaling.maxReplicas=2
  for v in 0 -1; do
    expect_hpa_reject 'router.epp.autoscaling.minReplicas must be at least 1' --set router.epp.autoscaling.minReplicas="${v}"
    expect_hpa_reject 'router.epp.autoscaling.maxReplicas must be at least 1' --set router.epp.autoscaling.maxReplicas="${v}"
  done
  for v in 0 101; do
    expect_hpa_reject 'router.epp.autoscaling.targetCPUUtilizationPercentage must be between 1 and 100' \
      --set router.epp.autoscaling.targetCPUUtilizationPercentage="${v}"
    expect_hpa_reject 'router.epp.autoscaling.targetMemoryUtilizationPercentage must be between 1 and 100' \
      --set router.epp.autoscaling.targetMemoryUtilizationPercentage="${v}"
  done

  echo "EPP autoscaling checks passed for ${chart}."
done

echo "Verifying metrics authentication RBAC..."
verify_metrics_auth_rbac() {
  local chart="$1" expected_delegation="$2" expected_metrics_reader="$3"
  shift 3
  local output="${TEMP_DIR}/${chart}-metrics-auth.yaml"
  local args=()
  if [ "${chart}" == "llm-d-router-standalone" ]; then
    args+=(--set router.inferencePool.create=false)
  fi
  if ! "${HELM}" template metrics-auth "${SCRIPT_ROOT}/config/charts/${chart}" \
    --namespace metrics-test --set router.modelServers.matchLabels.app=llm-instance-gateway \
    "${args[@]}" "$@" > "${output}"; then
    echo "Metrics authentication rendering failed for ${chart}: $*"
    exit 1
  fi
  local resource actual
  for resource in tokenreviews subjectaccessreviews; do
    if grep -q -- "^    - ${resource}$" "${output}"; then
      actual=true
    else
      actual=false
    fi
    if [ "${actual}" != "${expected_delegation}" ]; then
      echo "${chart}: expected ${resource} rule present=${expected_delegation}, got ${actual}; flags: $*"
      exit 1
    fi
  done
  # The EPP ClusterRole quotes the path; the GMP metrics reader ClusterRole does not.
  if grep -q -- '^    - "/metrics"$' "${output}"; then
    actual=true
  else
    actual=false
  fi
  if [ "${actual}" != "${expected_metrics_reader}" ]; then
    echo "${chart}: expected EPP /metrics rule present=${expected_metrics_reader}, got ${actual}; flags: $*"
    exit 1
  fi
}

for chart in llm-d-router-gateway llm-d-router-standalone; do
  verify_metrics_auth_rbac "${chart}" true false
  verify_metrics_auth_rbac "${chart}" true true --set router.monitoring.prometheus.enabled=true
  verify_metrics_auth_rbac "${chart}" false false --set router.monitoring.prometheus.auth.enabled=false
  verify_metrics_auth_rbac "${chart}" false false --set router.monitoring.prometheus.enabled=true --set router.monitoring.prometheus.auth.enabled=false
  verify_metrics_auth_rbac "${chart}" true false --set router.monitoring.prometheus.enabled=true --set router.monitoring.provider.name=gmp
  echo "Metrics authentication RBAC checks passed for ${chart}."
done

echo "Verifying cluster RBAC names..."
render_cluster_rbac_name() {
  local chart="$1" release="$2" namespace="$3"
  local output="${TEMP_DIR}/${chart}-cluster-rbac-name.yaml"
  local args=()
  if [ "${chart}" == "llm-d-router-standalone" ]; then
    args+=(--set router.inferencePool.create=false)
  fi
  if ! "${HELM}" template "${release}" "${SCRIPT_ROOT}/config/charts/${chart}" \
    --namespace "${namespace}" --set router.modelServers.matchLabels.app=llm-instance-gateway \
    --set router.monitoring.prometheus.auth.enabled=true "${args[@]}" > "${output}"; then
    echo "Cluster RBAC rendering failed for ${chart}: ${release}/${namespace}"
    exit 1
  fi
  cluster_rbac_name=$("${YQ}" 'select(.kind == "ClusterRole" and .metadata.name == "*-epp") | .metadata.name' "${output}")
  local binding_name role_ref
  binding_name=$("${YQ}" 'select(.kind == "ClusterRoleBinding" and .metadata.name == "*-epp") | .metadata.name' "${output}")
  role_ref=$("${YQ}" 'select(.kind == "ClusterRoleBinding" and .metadata.name == "*-epp") | .roleRef.name' "${output}")
  if [ -z "${cluster_rbac_name}" ] || [ "${binding_name}" != "${cluster_rbac_name}" ] || [ "${role_ref}" != "${cluster_rbac_name}" ]; then
    echo "${chart}: ClusterRole '${cluster_rbac_name}', binding '${binding_name}' and roleRef '${role_ref}' must match for ${release}/${namespace}"
    exit 1
  fi
}

long_release=$(printf 'r%.0s' {1..40})
long_namespace=$(printf 'n%.0s' {1..40})
shared_prefix=llm-d-nightly-tiered-prefix-cache-gke-gpu
for chart in llm-d-router-gateway llm-d-router-standalone; do
  render_cluster_rbac_name "${chart}" short default
  if [ "${cluster_rbac_name}" != "short-default-epp" ]; then
    echo "${chart}: expected short-default-epp, got ${cluster_rbac_name}"
    exit 1
  fi

  render_cluster_rbac_name "${chart}" "${long_release}" "${long_namespace}"

  render_cluster_rbac_name "${chart}" tiered-prefix-cache "${shared_prefix}"
  first_name="${cluster_rbac_name}"
  render_cluster_rbac_name "${chart}" tiered-prefix-cache "${shared_prefix}-sglang"
  if [ "${cluster_rbac_name}" == "${first_name}" ]; then
    echo "${chart}: namespaces sharing their first 40 characters got the same ClusterRole name ${first_name}"
    exit 1
  fi
done

echo "Verifying metrics reader token Secret names..."
render_metrics_reader_secret() {
  local chart="$1" release="$2"
  shift 2
  local output="${TEMP_DIR}/${chart}-metrics-reader-secret.yaml"
  local args=()
  if [ "${chart}" == "llm-d-router-standalone" ]; then
    args+=(--set router.inferencePool.create=false)
  fi
  if ! "${HELM}" template "${release}" "${SCRIPT_ROOT}/config/charts/${chart}" \
    --namespace metrics-test --set router.modelServers.matchLabels.app=llm-instance-gateway \
    --set router.monitoring.prometheus.enabled=true "${args[@]}" "$@" > "${output}"; then
    echo "Metrics reader Secret rendering failed for ${chart}: ${release} $*"
    exit 1
  fi
  local credentials_name
  metrics_reader_secret=$("${YQ}" -N 'select(.kind == "Secret" and .type == "kubernetes.io/service-account-token") | .metadata.name' "${output}")
  credentials_name=$("${YQ}" -N 'select(.kind == "ServiceMonitor") | .spec.endpoints[].authorization.credentials.name' "${output}")
  if [ -z "${metrics_reader_secret}" ] || [ "${credentials_name}" != "${metrics_reader_secret}" ]; then
    echo "${chart}: ServiceMonitor credentials '${credentials_name}' must name the token Secret '${metrics_reader_secret}' for ${release}; flags: $*"
    exit 1
  fi
}

for chart in llm-d-router-gateway llm-d-router-standalone; do
  render_metrics_reader_secret "${chart}" alpha
  if [ "${metrics_reader_secret}" != "alpha-metrics-reader-secret" ]; then
    echo "${chart}: expected token Secret alpha-metrics-reader-secret, got ${metrics_reader_secret}"
    exit 1
  fi
  render_metrics_reader_secret "${chart}" alpha --set router.monitoring.prometheus.auth.secretName=custom-reader
  if [ "${metrics_reader_secret}" != "custom-reader" ]; then
    echo "${chart}: expected the secretName override custom-reader, got ${metrics_reader_secret}"
    exit 1
  fi
done

echo "Running llm-d-router-standalone negative validation tests..."
standalone_args=(--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false)
agentgateway_args=(--set router.proxy.proxyType=agentgateway "${standalone_args[@]}" --set 'router.modelServers.targetPorts[0].number=8000')

proxy_drain_args=("${standalone_args[@]}" --set router.proxy.mode=service --set router.proxy.gracefulDrain.enabled=true
  --set router.proxy.image=docker.io/envoyproxy/envoy:v1.40.2)
expect_reject llm-d-router-standalone 'requires a standalone Envoy proxy in service mode' \
  "${proxy_drain_args[@]}" --set router.proxy.mode=sidecar
expect_reject llm-d-router-standalone 'requires a standalone Envoy proxy in service mode' \
  "${proxy_drain_args[@]}" --set router.proxy.proxyType=agentgateway --set 'router.modelServers.targetPorts[0].number=8000'
expect_reject llm-d-router-standalone 'cannot be combined with router.proxy.lifecycle' \
  "${proxy_drain_args[@]}" --set 'router.proxy.lifecycle.preStop.exec.command={/bin/true}'
expect_reject llm-d-router-standalone 'requires an Envoy image with bash, GNU timeout, awk, sleep, and cat' \
  "${proxy_drain_args[@]}" --set router.proxy.image=docker.io/envoyproxy/envoy:distroless-v1.40.2
expect_reject llm-d-router-standalone 'requires a proxy termination grace period of at least 15 seconds' \
  "${proxy_drain_args[@]}" --set router.proxy.terminationGracePeriodSeconds=14
expect_reject llm-d-router-standalone 'router.proxy.gracefulDrain.enabled must be a boolean' \
  "${proxy_drain_args[@]}" --set-string router.proxy.gracefulDrain.enabled=false

expect_reject llm-d-router-standalone 'router.modelServers.matchLabels is required' \
  --set router.inferencePool.create=false --set router.modelServers.type=vllm --set 'router.modelServers.targetPorts[0].number=8000'
# The chart's default values, and an explicit null, must reach the required-field check instead of a nil pointer in the proxy fallback helper.
expect_reject llm-d-router-standalone 'Values.router.modelServers.matchLabels is required'
expect_reject llm-d-router-standalone 'router.modelServers.matchLabels is required' --set router.modelServers=null
expect_reject llm-d-router-standalone 'router.proxy.proxyType must be one of' "${standalone_args[@]}" --set router.proxy.proxyType=bogus
expect_reject llm-d-router-standalone 'router.latencyPredictor.mode must be one of' "${standalone_args[@]}" --set router.latencyPredictor.mode=bogus
expect_reject llm-d-router-standalone 'router.proxy.agentgateway is no longer supported' \
  "${standalone_args[@]}" --set router.proxy.proxyType=agentgateway --set router.proxy.agentgateway.service.name=foo
expect_reject llm-d-router-standalone 'router.inferencePool.create=false is required when proxyType=agentgateway' \
  --set router.proxy.proxyType=agentgateway --set router.inferencePool.create=true --set router.modelServers.matchLabels.app=llm-instance-gateway
expect_reject llm-d-router-standalone 'must contain exactly one port named "http"' "${agentgateway_args[@]}" \
  --set 'router.extraServicePorts[0].name=proxy' --set 'router.extraServicePorts[0].port=9000' --set 'router.extraServicePorts[0].protocol=TCP' --set 'router.extraServicePorts[0].targetPort=9000'
expect_reject llm-d-router-standalone 'targetPort must be omitted, "9000", or "http"' "${agentgateway_args[@]}" \
  --set 'router.extraServicePorts[0].name=http' --set 'router.extraServicePorts[0].port=9000' --set 'router.extraServicePorts[0].protocol=TCP' --set 'router.extraServicePorts[0].targetPort=9001'
expect_reject llm-d-router-standalone 'router.proxy.failOpen must be a boolean' "${standalone_args[@]}" --set router.proxy.failOpen=notabool
expect_reject llm-d-router-standalone 'priorityRouting.enabled must be a boolean' \
  "${standalone_args[@]}" --set router.proxy.mode=service --set-string router.proxy.priorityRouting.enabled=false
expect_reject llm-d-router-standalone 'router.epp.flags.health-checking must be a boolean' \
  "${standalone_args[@]}" --set router.proxy.mode=service --set router.epp.haMode=priority-routing --set-string router.epp.flags.health-checking=false
expect_reject llm-d-router-standalone 'router.tokenizer.flavor must be one of' \
  "${standalone_args[@]}" --set router.tokenizer.enabled=true --set router.tokenizer.modelName=test-model --set router.tokenizer.flavor=invalid
for label_path in router.epp.podLabels.llm-d-router-standalone router.proxy.podLabels.llm-d-router-proxy; do
  expect_reject llm-d-router-standalone 'must not set chart-owned label' \
    "${standalone_args[@]}" --set router.proxy.mode=service --set "${label_path}=override"
done

echo "Verifying llm-d-router-standalone extra flags render as --flag=value..."
flag_render_output="${TEMP_DIR}/llm-d-router-standalone-flag-render.yaml"
flag_render_command="${HELM} template ${SCRIPT_ROOT}/config/charts/llm-d-router-standalone --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set-string router.epp.flags.secure-serving=false > ${flag_render_output}"
echo "Executing: ${flag_render_command}"
eval "${flag_render_command}"
if ! grep -q -- '--secure-serving=false' "${flag_render_output}"; then
  echo "Helm template did not render extra flags as --flag=value"
  exit 1
fi

echo "Verifying router.epp.metricsDataSource.insecureSkipVerify renders the configured value..."
for chart in llm-d-router-gateway llm-d-router-standalone; do
  for skip_verify_case in "default:true" "true:true" "false:false"; do
    skip_verify_set="${skip_verify_case%%:*}"
    skip_verify_want="${skip_verify_case##*:}"
    skip_verify_args=""
    if [ "${skip_verify_set}" != "default" ]; then
      skip_verify_args="--set router.epp.metricsDataSource.insecureSkipVerify=${skip_verify_set}"
    fi
    skip_verify_render_output="${TEMP_DIR}/${chart}-insecure-skip-verify-${skip_verify_set}-render.yaml"
    skip_verify_render_command="${HELM} template ${SCRIPT_ROOT}/config/charts/${chart} --set router.modelServers.matchLabels.app=llm-instance-gateway ${skip_verify_args} > ${skip_verify_render_output}"
    echo "Executing: ${skip_verify_render_command}"
    eval "${skip_verify_render_command}"
    if ! grep -Eq -- "^[[:space:]]+insecureSkipVerify: ${skip_verify_want}$" "${skip_verify_render_output}"; then
      echo "${chart} did not render insecureSkipVerify: ${skip_verify_want} for router.epp.metricsDataSource.insecureSkipVerify=${skip_verify_set}"
      exit 1
    fi
  done
done

echo "Verifying router.epp.metricsDataSource.port renders and validates the configured value..."
for chart in llm-d-router-gateway llm-d-router-standalone; do
  for metrics_port_case in "default:absent" "null:absent" "8000:8000"; do
    metrics_port_set="${metrics_port_case%%:*}"
    metrics_port_want="${metrics_port_case##*:}"
    metrics_port_args=""
    if [ "${metrics_port_set}" != "default" ]; then
      metrics_port_args="--set router.epp.metricsDataSource.port=${metrics_port_set}"
    fi
    metrics_port_render_output="${TEMP_DIR}/${chart}-metrics-port-${metrics_port_set}-render.yaml"
    ${HELM} template "${SCRIPT_ROOT}/config/charts/${chart}" --set router.modelServers.matchLabels.app=llm-instance-gateway ${metrics_port_args} > "${metrics_port_render_output}" || exit 1
    if [ "${metrics_port_want}" = "absent" ]; then
      if awk '/- type: metrics-data-source/{m=1; next} m && /^    - /{m=0} m && /^[[:space:]]+port:/{found=1} END{exit !found}' "${metrics_port_render_output}"; then
        echo "${chart} unexpectedly rendered metrics-data-source port for router.epp.metricsDataSource.port=${metrics_port_set}"
        exit 1
      fi
    elif ! awk -v want="${metrics_port_want}" '/- type: metrics-data-source/{m=1; next} m && /^    - /{m=0} m && $1 == "port:" && $2 == want {found=1} END{exit !found}' "${metrics_port_render_output}"; then
      echo "${chart} did not render port: ${metrics_port_want} under metrics-data-source for router.epp.metricsDataSource.port=${metrics_port_set}"
      exit 1
    fi
  done
  for bad_metrics_port in 0 -1 65536 abc; do
    expect_reject "${chart}" 'router.epp.metricsDataSource.port must be' \
      --set router.modelServers.matchLabels.app=llm-instance-gateway --set "router.epp.metricsDataSource.port=${bad_metrics_port}"
  done
done

echo "Verifying router.epp.metricsDataSource.filterByQueryParam renders into both built-in configs only when set..."
for chart in llm-d-router-gateway llm-d-router-standalone; do
  for filter_case in "default:0" "false:2" "true:2"; do
    filter_set="${filter_case%%:*}"
    filter_want="${filter_case##*:}"
    filter_args=""
    filter_value="(true|false)"
    if [ "${filter_set}" != "default" ]; then
      filter_args="--set router.epp.metricsDataSource.filterByQueryParam=${filter_set}"
      filter_value="${filter_set}"
    fi
    filter_render_output="${TEMP_DIR}/${chart}-filter-by-query-param-${filter_set}-render.yaml"
    ${HELM} template "${SCRIPT_ROOT}/config/charts/${chart}" --set router.modelServers.matchLabels.app=llm-instance-gateway ${filter_args} > "${filter_render_output}" || exit 1
    filter_got=$(grep -Ec -- "^[[:space:]]+filterByQueryParam: ${filter_value}$" "${filter_render_output}" || true)
    if [ "${filter_got}" != "${filter_want}" ]; then
      echo "${chart} rendered filterByQueryParam ${filter_got} times, expected ${filter_want}, for router.epp.metricsDataSource.filterByQueryParam=${filter_set}"
      exit 1
    fi
  done
  for bad_filter_args in "--set-string router.epp.metricsDataSource.filterByQueryParam=false" "--set router.epp.metricsDataSource.filterByQueryParam=1"; do
    # shellcheck disable=SC2086 # bad_filter_args holds a flag and its value.
    if ${HELM} template "${SCRIPT_ROOT}/config/charts/${chart}" --set router.modelServers.matchLabels.app=llm-instance-gateway ${bad_filter_args} 2>&1 | grep -q "filterByQueryParam must be a boolean"; then
      continue
    fi
    echo "${chart} did not reject non-boolean ${bad_filter_args}"
    exit 1
  done
done

echo "Verifying router.modelServers.type and protocol case normalization..."
for chart in llm-d-router-gateway llm-d-router-standalone; do
  for engine_case in \
    "vLLM:GRPC:absent:vllminference-parser,vllmgrpc-parser,passthrough-parser" \
    "SGLang:GRPC:sglang:sglanggrpc-parser,passthrough-parser" \
    "SGLang:HTTP:sglang:openai-parser,anthropic-parser,sglanghttp-parser,systemone-parser,passthrough-parser" \
    "Triton:HTTP:triton:passthrough-parser"; do
    IFS=: read -r engine_set protocol_set engine_want parsers_want <<< "${engine_case}"
    engine_render_output="${TEMP_DIR}/${chart}-model-server-type-${engine_set}-${protocol_set}-render.yaml"
    ${HELM} template "${SCRIPT_ROOT}/config/charts/${chart}" \
      --set router.modelServers.matchLabels.app=llm-instance-gateway \
      --set "router.modelServers.type=${engine_set}" \
      --set "router.modelServers.protocol=${protocol_set}" > "${engine_render_output}" || exit 1
    engine_config=$("${YQ}" -N 'select(.kind == "ConfigMap" and (.data | has("default-plugins.yaml"))) | .data."default-plugins.yaml"' "${engine_render_output}")
    extractor_count=$(printf '%s\n' "${engine_config}" | "${YQ}" '[.plugins[] | select(.type == "core-metrics-extractor")] | length')
    if [ "${extractor_count}" != "1" ]; then
      echo "${chart} (${engine_set}/${protocol_set}): expected 1 core-metrics-extractor plugin, got ${extractor_count}"
      exit 1
    fi
    default_engine=$(printf '%s\n' "${engine_config}" | "${YQ}" '.plugins[] | select(.type == "core-metrics-extractor") | .parameters.defaultEngine // "absent"')
    if [ "${default_engine}" != "${engine_want}" ]; then
      echo "${chart} (${engine_set}/${protocol_set}): expected core-metrics-extractor defaultEngine=${engine_want}, got ${default_engine}"
      exit 1
    fi
    rendered_parsers=$(printf '%s\n' "${engine_config}" | "${YQ}" '.requestHandler.parsers // [] | map(.pluginRef) | join(",")')
    if [ "${rendered_parsers}" != "${parsers_want}" ]; then
      echo "${chart} (${engine_set}/${protocol_set}): expected requestHandler.parsers=${parsers_want}, got ${rendered_parsers}"
      exit 1
    fi
  done
done

echo "Verifying request handler path, method and body policies..."
rh_render() {
  ${HELM} template "${SCRIPT_ROOT}/config/charts/${chart}" --set router.modelServers.matchLabels.app=llm-instance-gateway "$@"
}
# Evaluates a yq expression on the requestHandler of a config file in the
# rendered ConfigMap and prints the result as JSON.
rh_query() {
  "${YQ}" -N "select(.kind == \"ConfigMap\" and (.data | has(\"$1\"))) | .data.\"$1\"" "${rh_out}" | "${YQ}" -o=json -I=0 "(.requestHandler // {}) | $2"
}
rh_expect() {
  rh_got=$(rh_query "$1" ".$2")
  if [ "${rh_got}" != "$3" ]; then
    echo "${chart}: expected requestHandler.$2=$3 in $1, got ${rh_got}"
    exit 1
  fi
}
# A key with a null value is still a key, and an EPP that does not know the
# field rejects it.
rh_expect_no_key() {
  if [ "$(rh_query "$1" "has(\"$2\")")" != "false" ]; then
    echo "${chart}: unexpected requestHandler.$2 key in $1"
    exit 1
  fi
}
# Usage: rh_expect_fail <message> <helm args...>
rh_expect_fail() {
  local message="$1"
  shift
  expect_reject "${chart}" "${message}" --set router.modelServers.matchLabels.app=llm-instance-gateway "$@"
}
for chart in llm-d-router-gateway llm-d-router-standalone; do
  rh_out="${TEMP_DIR}/${chart}-request-handler-render.yaml"
  rh_values=(--set-json 'router.clientHTTPAdditionalPaths=["/v1/example"]' --set-json 'router.epp.grpcAllowedMethods=["/vllm.Control/GetModelInfo","/vllm.Control/ListLoras"]' --set router.epp.bodyFieldsSanitizationPolicy=trustCaller)
  rh_methods_want='["/vllm.Control/GetModelInfo","/vllm.Control/ListLoras"]'

  # The fields are omitted by default, so an EPP image that does
  # not know grpcAllowedMethods still loads the config.
  rh_render --set router.modelServers.protocol=grpc > "${rh_out}" || exit 1
  for rh_file in default-plugins.yaml payload-agnostic.yaml; do
    rh_expect_no_key "${rh_file}" httpAllowedPaths
    rh_expect_no_key "${rh_file}" grpcAllowedMethods
    rh_expect_no_key "${rh_file}" bodyFieldsSanitizationPolicy
  done

  rh_render --set router.modelServers.protocol=grpc "${rh_values[@]}" > "${rh_out}" || exit 1
  for rh_file in default-plugins.yaml payload-agnostic.yaml; do
    rh_expect "${rh_file}" httpAllowedPaths '["/v1/example"]'
    rh_expect "${rh_file}" grpcAllowedMethods "${rh_methods_want}"
    rh_expect "${rh_file}" bodyFieldsSanitizationPolicy '"trustCaller"'
  done
  rh_expect default-plugins.yaml 'parsers | map(.pluginRef)' '["vllminference-parser","vllmgrpc-parser","passthrough-parser"]'
  rh_expect payload-agnostic.yaml 'parsers | map(.pluginRef)' '["passthrough-parser"]'

  # An HTTP pool renders no parser list. The values still render.
  rh_render "${rh_values[@]}" > "${rh_out}" || exit 1
  rh_expect default-plugins.yaml grpcAllowedMethods "${rh_methods_want}"
  rh_expect default-plugins.yaml bodyFieldsSanitizationPolicy '"trustCaller"'
  rh_expect_no_key default-plugins.yaml parsers

  for rh_policy in strip reject trustCaller; do
    rh_render --set "router.epp.bodyFieldsSanitizationPolicy=${rh_policy}" > "${rh_out}" || exit 1
    rh_expect default-plugins.yaml bodyFieldsSanitizationPolicy "\"${rh_policy}\""
  done
  for rh_policy in trust TrustCaller true false 0; do
    rh_expect_fail "router.epp.bodyFieldsSanitizationPolicy must be one of" \
      --set "router.epp.bodyFieldsSanitizationPolicy=${rh_policy}"
  done
  for rh_method in vllm.Control/GetModelInfo /vllm.Control /vllm.Control/ /vllm.Control/GetModelInfo/x '/vllm.Control/Get ModelInfo' '/vllm.Control/GetModelInfo?x=1' '/vllm.Control/Get\nModelInfo' '/vllm.Control/Get\tModelInfo'; do
    rh_expect_fail "router.epp.grpcAllowedMethods entries must have the form /package.Service/Method" \
      --set-json "router.epp.grpcAllowedMethods=[\"${rh_method}\"]"
  done
  rh_expect_fail "router.epp.grpcAllowedMethods must be a list" \
    --set router.epp.grpcAllowedMethods=/vllm.Control/GetModelInfo
  rh_expect_fail "router.epp.grpcAllowedMethods must be a list" \
    --set-json 'router.epp.grpcAllowedMethods={"a":"/vllm.Control/GetModelInfo"}'

  # Selecting the built-in payload-agnostic.yaml accepts the values; custom configs fail.
  rh_render "${rh_values[@]}" --set router.epp.pluginsConfigFile=payload-agnostic.yaml > "${rh_out}" || exit 1
  rh_expect payload-agnostic.yaml grpcAllowedMethods "${rh_methods_want}"
  rh_expect payload-agnostic.yaml bodyFieldsSanitizationPolicy '"trustCaller"'

  # The values edit the built-in configs. A selected config that the chart does
  # not write would ignore them, so the render fails.
  rh_custom_config_error="apply to the built-in EPP configs only"
  rh_expect_fail "${rh_custom_config_error}" "${rh_values[@]}" --set router.epp.pluginsConfigFile=custom-plugins.yaml \
    --set-string 'router.epp.pluginsCustomConfig.custom-plugins\.yaml=apiVersion: llm-d.ai/v1'
  rh_expect_fail "${rh_custom_config_error}" "${rh_values[@]}" --set-string 'router.epp.pluginsCustomConfig.default-plugins\.yaml=apiVersion: llm-d.ai/v1'
  rh_expect_fail "${rh_custom_config_error}" "${rh_values[@]}" --set router.epp.pluginsConfigFile=payload-agnostic.yaml \
    --set-string 'router.epp.pluginsCustomConfig.payload-agnostic\.yaml=apiVersion: llm-d.ai/v1'
  rh_expect_fail "${rh_custom_config_error}" "${rh_values[@]}" --set router.epp.pluginsConfig.kind=EndpointPickerConfig
done

echo "Verifying GOMEMLIMIT follows router.epp.resources.limits.memory..."
# Each case is name:GOMEMLIMIT entries:limits.memory references.
for chart in llm-d-router-gateway llm-d-router-standalone; do
  for gomemlimit_case in "default:1:1" "no-limit:0:0" "user-env:1:0"; do
    IFS=: read -r gomemlimit_set gomemlimit_want_env gomemlimit_want_ref <<< "${gomemlimit_case}"
    case "${gomemlimit_set}" in
      default) gomemlimit_args="" ;;
      no-limit) gomemlimit_args="--set router.epp.resources.limits.memory=null" ;;
      user-env) gomemlimit_args="--set 'router.epp.env[0].name=GOMEMLIMIT' --set-string 'router.epp.env[0].value=1GiB'" ;;
    esac
    gomemlimit_render_output="${TEMP_DIR}/${chart}-gomemlimit-${gomemlimit_set}-render.yaml"
    gomemlimit_render_command="${HELM} template ${SCRIPT_ROOT}/config/charts/${chart} --set router.modelServers.matchLabels.app=llm-instance-gateway ${gomemlimit_args} > ${gomemlimit_render_output}"
    echo "Executing: ${gomemlimit_render_command}"
    eval "${gomemlimit_render_command}"
    gomemlimit_env=$(grep -c -- '- name: GOMEMLIMIT$' "${gomemlimit_render_output}" || true)
    gomemlimit_ref=$(grep -c -- 'resource: limits.memory$' "${gomemlimit_render_output}" || true)
    if [ "${gomemlimit_env}" != "${gomemlimit_want_env}" ] || [ "${gomemlimit_ref}" != "${gomemlimit_want_ref}" ]; then
      echo "${chart} (${gomemlimit_set}): expected ${gomemlimit_want_env} GOMEMLIMIT and ${gomemlimit_want_ref} limits.memory reference, got ${gomemlimit_env} and ${gomemlimit_ref}"
      exit 1
    fi
  done
done

echo "Verifying namespace-only install renders no cluster RBAC..."
declare -A ns_only
ns_only[llm-d-router-gateway:no-auth]="--set router.monitoring.prometheus.auth.enabled=false"
ns_only[llm-d-router-gateway:prometheus-no-auth]="--set router.monitoring.prometheus.enabled=true --set router.monitoring.prometheus.auth.enabled=false"
ns_only[llm-d-router-standalone:default-pool-no-auth]="--set router.monitoring.prometheus.auth.enabled=false"
ns_only[llm-d-router-standalone:no-auth]="--set router.inferencePool.create=false --set router.monitoring.prometheus.auth.enabled=false"
ns_only[llm-d-router-standalone:prometheus-no-auth]="--set router.inferencePool.create=false --set router.monitoring.prometheus.enabled=true --set router.monitoring.prometheus.auth.enabled=false"
ns_only[llm-d-router-standalone:gmp-no-auth]="--set router.inferencePool.create=false --set router.monitoring.prometheus.enabled=true --set router.monitoring.prometheus.auth.enabled=false --set router.monitoring.provider.name=gmp"
ns_only[llm-d-router-gateway:gmp-no-auth]="--set provider.name=gke --set router.monitoring.prometheus.enabled=true --set router.monitoring.prometheus.auth.enabled=false --set router.monitoring.provider.name=gmp"
for key in "${!ns_only[@]}"; do
  out="${TEMP_DIR}/ns-only-${key//:/-}.yaml"
  read -ra extra <<< "${ns_only[$key]}"
  ${HELM} template ns-only "${SCRIPT_ROOT}/config/charts/${key%%:*}" --set router.modelServers.matchLabels.app=llm-instance-gateway "${extra[@]}" > "${out}" || exit 1
  if grep -Eq -- '^kind: ClusterRole(Binding)?$' "${out}"; then
    echo "Namespace-only case ${key} rendered cluster RBAC"
    exit 1
  fi
done
# Chart defaults keep metrics auth on, so they must render the cluster RBAC the README documents.
for chart in llm-d-router-gateway llm-d-router-standalone; do
  out="${TEMP_DIR}/default-rbac-${chart}.yaml"
  ${HELM} template default-rbac ${SCRIPT_ROOT}/config/charts/${chart} --set router.modelServers.matchLabels.app=llm-instance-gateway > "${out}" || exit 1
  for k in ClusterRole ClusterRoleBinding; do
    if ! grep -Eq -- "^kind: ${k}\$" "${out}"; then
      echo "Default render of ${chart} is missing ${k}; update the RBAC table in config/charts/README.md"
      exit 1
    fi
  done
done

if ! HELM="${HELM}" bash "${SCRIPT_ROOT}/hack/verify-plugins-config.sh"; then
  echo "Structured plugins configuration validation failed"
  exit 1
fi

if ! HELM="${HELM}" bash "${SCRIPT_ROOT}/hack/verify-cross-replica-config.sh"; then
  echo "Cross-replica configuration validation failed"
  exit 1
fi

if ! HELM="${HELM}" bash "${SCRIPT_ROOT}/hack/verify-shared-plugins-config.sh"; then
  echo "Shared plugins configuration validation failed"
  exit 1
fi

echo "Verifying standalone proxy sidecar preStop delays..."
proxy_pre_stop=$(printf '          lifecycle:\n            preStop:\n              sleep:\n                seconds: 5')
for proxy_type in envoy agentgateway; do
  for kube_version in 1.29.9 1.30.0; do
    proxy_sidecar_render_output="${TEMP_DIR}/proxy-sidecar-${proxy_type}-${kube_version}.yaml"
    if ! "${HELM}" template "${SCRIPT_ROOT}/config/charts/llm-d-router-standalone" \
      --kube-version "${kube_version}" --set router.proxy.mode=sidecar \
      --set router.proxy.proxyType="${proxy_type}" \
      --set router.modelServers.matchLabels.app=llm-instance-gateway \
      --set router.inferencePool.create=false \
      --set 'router.modelServers.targetPorts[0].number=8000' > "${proxy_sidecar_render_output}"; then
      echo "Proxy sidecar rendering failed for ${proxy_type} on Kubernetes ${kube_version}"
      exit 1
    fi
    if ! "${KUBECTL_VALIDATE}" "${proxy_sidecar_render_output}" --local-crds "${TEMP_DIR}"; then
      echo "Proxy sidecar validation failed for ${proxy_type} on Kubernetes ${kube_version}"
      exit 1
    fi
    for container_name in "${proxy_type}-proxy" epp; do
      container_spec=$(awk -v name="${container_name}" '
        $0 == "        - name: " name { in_container = 1; next }
        in_container && /^        - name:/ { exit }
        in_container { print }
      ' "${proxy_sidecar_render_output}")
      if [ -z "${container_spec}" ]; then
        echo "Container ${container_name} not found in proxy sidecar render"
        exit 1
      fi
      if [ "${kube_version}" == "1.30.0" ]; then
        if [ "$(grep -A3 -- '^          lifecycle:$' <<< "${container_spec}")" != "${proxy_pre_stop}" ]; then
          echo "Expected a five-second preStop sleep for ${container_name} on Kubernetes ${kube_version}"
          exit 1
        fi
      elif grep -q -- '^          lifecycle:$' <<< "${container_spec}"; then
        echo "Unexpected lifecycle hook for ${container_name} on Kubernetes ${kube_version}"
        exit 1
      fi
    done
  done
done

echo "Verifying the agentgateway sidecar mounts the release-scoped proxy ConfigMap..."
agentgateway_sidecar_render_output="${TEMP_DIR}/agentgateway-sidecar-proxy-config.yaml"
if ! "${HELM}" template agentgateway-scoped "${SCRIPT_ROOT}/config/charts/llm-d-router-standalone" \
  --set router.proxy.mode=sidecar \
  --set router.proxy.proxyType=agentgateway \
  --set router.modelServers.matchLabels.app=llm-instance-gateway \
  --set router.inferencePool.create=false \
  --set 'router.modelServers.targetPorts[0].number=8000' > "${agentgateway_sidecar_render_output}"; then
  echo "Agentgateway sidecar rendering failed"
  exit 1
fi
rendered_agentgateway_config_map=$("${YQ}" -N 'select(.kind == "ConfigMap" and .metadata.name == "agentgateway-scoped-agentgateway") | .metadata.name' "${agentgateway_sidecar_render_output}")
if [ "${rendered_agentgateway_config_map}" != "agentgateway-scoped-agentgateway" ]; then
  echo "Agentgateway sidecar did not render the release-scoped proxy ConfigMap"
  exit 1
fi
mounted_agentgateway_config_map=$("${YQ}" -N 'select(.kind == "Deployment" and (.metadata.name | test("-epp$"))) | .spec.template.spec.volumes[] | select(.name == "agentgateway-config-template") | .configMap.name' "${agentgateway_sidecar_render_output}")
if [ "${mounted_agentgateway_config_map}" != "agentgateway-scoped-agentgateway" ]; then
  echo "Agentgateway sidecar mounts ConfigMap ${mounted_agentgateway_config_map}, want agentgateway-scoped-agentgateway"
  exit 1
fi

echo "Verifying llm-d-router-standalone agentgateway renders plaintext EPP and custom listener ports..."
agentgateway_render_output="${TEMP_DIR}/llm-d-router-standalone-agentgateway-render.yaml"
agentgateway_render_command="${HELM} template ${SCRIPT_ROOT}/config/charts/llm-d-router-standalone --set router.proxy.proxyType=agentgateway --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set 'router.modelServers.targetPorts[0].number=8000' --set 'router.extraServicePorts[0].name=http' --set 'router.extraServicePorts[0].port=9000' --set 'router.extraServicePorts[0].protocol=TCP' --set 'router.extraServicePorts[0].targetPort=http' > ${agentgateway_render_output}"
echo "Executing: ${agentgateway_render_command}"
eval "${agentgateway_render_command}"
if ! grep -q -- '--secure-serving=false' "${agentgateway_render_output}"; then
  echo "Agentgateway Helm template did not render plaintext EPP serving"
  exit 1
fi
if ! grep -q -- 'containerPort: 9000' "${agentgateway_render_output}"; then
  echo "Agentgateway Helm template did not render the custom listener containerPort"
  exit 1
fi
if ! grep -A1 -- 'containerPort: 9000' "${agentgateway_render_output}" | grep -q -- 'name: http'; then
  echo "Agentgateway Helm template did not render the listener containerPort named http"
  exit 1
fi
if ! grep -q -- '    - port: 9000' "${agentgateway_render_output}"; then
  echo "Agentgateway Helm template did not render the custom listener bind port"
  exit 1
fi
if ! grep -q -- 'destinationMode: passthrough' "${agentgateway_render_output}"; then
  echo "Agentgateway Helm template did not render passthrough destination mode"
  exit 1
fi
if ! grep -q -- 'name: "default/llm-instance-gateway"' "${agentgateway_render_output}"; then
  echo "Agentgateway Helm template did not derive the logical backend name from modelServers"
  exit 1
fi
if ! grep -q -- 'hostname: "llm-instance-gateway"' "${agentgateway_render_output}"; then
  echo "Agentgateway Helm template did not derive the logical backend hostname from modelServers"
  exit 1
fi
if grep -q -- '# Source: llm-d-router-standalone/templates/agentgateway-service.yaml' "${agentgateway_render_output}"; then
  echo "Agentgateway model Service unexpectedly rendered"
  exit 1
fi

echo "Verifying llm-d-router-standalone proxy mode=service renders a separate proxy Deployment and Service..."
proxy_service_render_output="${TEMP_DIR}/llm-d-router-standalone-proxy-service-render.yaml"
proxy_service_render_command="${HELM} template proxy-svc ${SCRIPT_ROOT}/config/charts/llm-d-router-standalone --namespace proxy-ns --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.proxy.mode=service --set router.proxy.replicas=3 > ${proxy_service_render_output}"
echo "Executing: ${proxy_service_render_command}"
eval "${proxy_service_render_command}"
if ! grep -q -- 'name: proxy-svc-proxy' "${proxy_service_render_output}"; then
  echo "Proxy service mode did not render the separate proxy Deployment/Service named proxy-svc-proxy"
  exit 1
fi
if ! grep -q -- 'replicas: 3' "${proxy_service_render_output}"; then
  echo "Proxy service mode did not honor router.proxy.replicas"
  exit 1
fi
if ! grep -q -- 'type: STRICT_DNS' "${proxy_service_render_output}"; then
  echo "Proxy service mode did not switch the ext_proc cluster to STRICT_DNS"
  exit 1
fi
if ! grep -q -- 'address: proxy-svc-epp.proxy-ns.svc.cluster.local' "${proxy_service_render_output}"; then
  echo "Proxy service mode did not point ext_proc at the EPP Service FQDN"
  exit 1
fi
if ! grep -q -- 'failure_mode_allow: true' "${proxy_service_render_output}"; then
  echo "Proxy service mode did not enable fail-open on the ext_proc filter"
  exit 1
fi
# The proxy listener must be exposed by the separate proxy Service.
if ! grep -q -- 'port: 8081' "${proxy_service_render_output}"; then
  echo "Proxy service mode did not expose the proxy listener Service port"
  exit 1
fi
# In service mode the envoy-proxy container lives only in the standalone proxy
# Deployment, never as a sidecar in the EPP Deployment, so it appears once.
proxy_container_count=$(grep -c -- '- name: envoy-proxy$' "${proxy_service_render_output}")
if [ "${proxy_container_count}" -ne 1 ]; then
  echo "Proxy service mode rendered ${proxy_container_count} envoy-proxy containers, expected exactly 1 (in the proxy Deployment)"
  exit 1
fi
# The proxy Deployment selector/labels must be distinct from the EPP selector.
if ! grep -q -- 'llm-d-router-proxy: proxy-svc-proxy' "${proxy_service_render_output}"; then
  echo "Proxy service mode did not render the dedicated proxy selector label"
  exit 1
fi
# Fail-open (the service-mode default) adds a fallback route to the model servers
# for requests EPP did not schedule, via a headless Service selecting the pool.
if ! grep -q -- 'cluster: inference_pool_fallback' "${proxy_service_render_output}"; then
  echo "Proxy service mode with fail-open did not render the fallback route"
  exit 1
fi
if ! grep -q -- 'present_match: true' "${proxy_service_render_output}"; then
  echo "Proxy service mode with fail-open did not gate original_destination_cluster on the destination header"
  exit 1
fi
if ! grep -q -- 'address: proxy-svc-epp-model-servers.proxy-ns.svc.cluster.local' "${proxy_service_render_output}"; then
  echo "Proxy service mode with fail-open did not point the fallback cluster at the model-server Service FQDN"
  exit 1
fi
fallback_service=$(awk '/^kind: Service$/{svc=1} /^---/{svc=0} svc' "${proxy_service_render_output}" | grep -A12 -- 'name: proxy-svc-epp-model-servers$' || true)
if ! grep -q -- 'clusterIP: None' <<<"${fallback_service}" || ! grep -q -- 'app: llm-instance-gateway' <<<"${fallback_service}" || ! grep -q -- 'port: 8000' <<<"${fallback_service}"; then
  echo "Proxy service mode with fail-open did not render the headless model-server Service"
  exit 1
fi
# Only EPP may set the destination header; client-supplied values are removed before routing.
if ! grep -q -- 'remove: x-gateway-destination-endpoint' "${proxy_service_render_output}"; then
  echo "Proxy service mode did not strip client-supplied x-gateway-destination-endpoint headers"
  exit 1
fi
# The fallback route skips EPP, so it removes the client routing and screening headers EPP would remove.
fallback_route=$(grep -A30 -- 'cluster: inference_pool_fallback$' "${proxy_service_render_output}" | head -30)
for header in x-llm-d-prefiller-host-port x-prefiller-host-port x-llm-d-encoder-hosts-ports x-encoder-hosts-ports \
  x-data-parallel-host-port x-llm-d-kv-cache-source-host-port x-kv-cache-source-host-port x-llm-d-pin-host-port; do
  if ! grep -q -- "- ${header}$" <<<"${fallback_route}"; then
    echo "Fail-open fallback route does not remove client-supplied ${header}"
    exit 1
  fi
done
# Fail-open must not leave the ext_proc cluster in panic mode: with no healthy EPP host the
# ext_proc stream has to fail before the body is sent, or the request loses its body.
ext_proc_cluster=$(awk '/- name: ext_proc$/{c=1} c' "${proxy_service_render_output}" | head -40)
if ! grep -A1 -- 'healthy_panic_threshold:' <<<"${ext_proc_cluster}" | grep -q -- 'value: 0$'; then
  echo "Proxy service mode with fail-open did not disable panic mode on the ext_proc cluster"
  exit 1
fi

echo "Verifying Envoy active health checks require EPP's gRPC health service..."
for proxy_mode in sidecar service; do
  for fail_open in true false; do
    health_checking_render_output="${TEMP_DIR}/envoy-health-checking-${proxy_mode}-${fail_open}.yaml"
    if ! "${HELM}" template health-checking "${SCRIPT_ROOT}/config/charts/llm-d-router-standalone" \
      --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false \
      --set router.proxy.mode="${proxy_mode}" --set router.proxy.failOpen="${fail_open}" > "${health_checking_render_output}"; then
      echo "Envoy Helm render failed in ${proxy_mode} mode with failOpen=${fail_open}"
      exit 1
    fi
    if ! grep -q -- '--health-checking=true' "${health_checking_render_output}"; then
      echo "Envoy did not enable EPP's gRPC health service in ${proxy_mode} mode with failOpen=${fail_open}"
      exit 1
    fi

    for flag_type in --set --set-string; do
      if health_checking_error=$("${HELM}" template health-checking "${SCRIPT_ROOT}/config/charts/llm-d-router-standalone" \
        --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false \
        --set router.proxy.mode="${proxy_mode}" --set router.proxy.failOpen="${fail_open}" \
        "${flag_type}" router.epp.flags.health-checking=false 2>&1); then
        echo "Envoy accepted ${flag_type} router.epp.flags.health-checking=false in ${proxy_mode} mode with failOpen=${fail_open}"
        exit 1
      fi
      if ! grep -q -- 'router.epp.flags.health-checking' <<<"${health_checking_error}"; then
        echo "Unexpected Helm validation error: ${health_checking_error}"
        exit 1
      fi
    done
  done
done

for proxy_setting in router.proxy.enabled=false router.proxy.proxyType=agentgateway; do
  health_checking_render_output="${TEMP_DIR}/no-envoy-health-checking.yaml"
  if ! "${HELM}" template health-checking "${SCRIPT_ROOT}/config/charts/llm-d-router-standalone" \
    --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false \
    --set "${proxy_setting}" \
    --set router.epp.flags.health-checking=false > "${health_checking_render_output}"; then
    echo "Helm render rejected disabled health checking with ${proxy_setting}"
    exit 1
  fi
  if grep -q -- '--health-checking=true' "${health_checking_render_output}"; then
    echo "Unexpectedly enabled EPP health checking with ${proxy_setting}"
    exit 1
  fi
done

echo "Verifying priority routing discovers each standby through its own ClusterIP..."
standby_output="${TEMP_DIR}/priority-standby.yaml"
standby_args=(template ha "${SCRIPT_ROOT}/config/charts/llm-d-router-standalone" --namespace proxy-ns
  -f "${SCRIPT_ROOT}/config/charts/examples/ha/mode1-hot-standby-priority-routing.yaml"
  --set router.proxy.priorityRouting.primaryReplicas=2,router.proxy.priorityRouting.standbyReplicas=2
  --set router.epp.flags.grpc-port=9102,router.epp.grpcHealthPort=9103,router.clusterDomain=test.local)
# Only the Envoy proxy config carries the priority levels that reach the standby Services.
expect_reject llm-d-router-standalone 'router.epp.haMode=priority-routing requires router.proxy.proxyType=envoy' \
  "${standby_args[@]:3}" --set router.proxy.proxyType=agentgateway
"${HELM}" "${standby_args[@]}" > "${standby_output}" || exit 1
for ordinal in 0 1; do
  if grep -Eq "^[[:space:]]*name: ha-epp-standby-${ordinal}$" "${standby_output}"; then
    echo "Unexpected standby Service for primary ${ordinal}"
    exit 1
  fi
  if ! grep -Fq "address: ha-epp-${ordinal}.ha-epp-headless.proxy-ns.svc.test.local" "${standby_output}"; then
    echo "Expected direct pod DNS for primary ${ordinal}"
    exit 1
  fi
done
for ordinal in 2 3; do
  svc="ha-epp-standby-${ordinal}"
  if ! "${YQ}" -e "select(.kind == \"Service\" and .metadata.name == \"${svc}\") |
      .spec.type == \"ClusterIP\" and .spec.clusterIP != \"None\" and
      .spec.selector.\"statefulset.kubernetes.io/pod-name\" == \"ha-epp-${ordinal}\" and
      .spec.ports[0].port == 9102 and .spec.ports[1].port == 9103" "${standby_output}" >/dev/null ||
    ! grep -Fq "address: ${svc}.proxy-ns.svc.test.local" "${standby_output}"; then
    echo "Missing or incorrect standby Service or Envoy address for ${svc}"
    exit 1
  fi
done

echo "Verifying Envoy ext_proc health check intervals..."
while IFS='|' read -r hc_case hc_flags expected; do
  read -r -a hc_args <<<"${hc_flags}"
  hc_output="${TEMP_DIR}/envoy-intervals-${hc_case}.yaml"
  "${HELM}" "${standby_args[@]}" "${hc_args[@]}" > "${hc_output}" || exit 1
  got=$("${YQ}" -N 'select(.kind == "ConfigMap" and (.data | has("envoy.yaml")))
    | .data."envoy.yaml" | from_yaml
    | .static_resources.clusters[] | select(.name == "ext_proc")
    | .health_checks[0] | .interval + ":" + (.unhealthy_interval // "null") + ":" + .no_traffic_interval' "${hc_output}") || exit 1
  if [ "${got}" != "${expected}" ]; then
    echo "Envoy interval:unhealthy_interval:no_traffic_interval for ${hc_case}: got ${got}, want ${expected}"
    exit 1
  fi
done <<'EOF_HC_INTERVALS'
default||5s:5s:1s
override|--set router.proxy.healthCheckUnhealthyInterval=2s|5s:2s:1s
inherited|--set router.proxy.healthCheckInterval=10s|10s:10s:1s
empty|--set router.proxy.healthCheckInterval=8s,router.proxy.healthCheckUnhealthyInterval=|8s:8s:1s
independent|--set router.proxy.healthCheckInterval=7s,router.proxy.healthCheckUnhealthyInterval=1s,router.proxy.healthCheckNoTrafficInterval=3s|7s:1s:3s
EOF_HC_INTERVALS

echo "Verifying Envoy health-checks the EPP gRPC health port only where ext_proc resolves to EPP pods..."
# name | extra helm flags | health_check_config count | health port | plaintext health transport_socket_match_criteria | EPP --drain-timeout value or absent
while IFS='|' read -r hc_case hc_flags hc_count hc_port hc_tls hc_drain; do
  hc_render_output="${TEMP_DIR}/envoy-epp-health-port-${hc_case}.yaml"
  read -r -a hc_flag_args <<<"${hc_flags}"
  if ! "${HELM}" template hc "${SCRIPT_ROOT}/config/charts/llm-d-router-standalone" \
    --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false \
    "${hc_flag_args[@]}" > "${hc_render_output}"; then
    echo "Envoy Helm render failed for EPP health port case ${hc_case}"
    exit 1
  fi
  hc_found=$(grep -c -- 'health_check_config:' "${hc_render_output}" || true)
  if [[ "${hc_found}" != "${hc_count}" ]]; then
    echo "EPP health port case ${hc_case}: expected ${hc_count} ext_proc health_check_config, got ${hc_found}"
    exit 1
  fi
  if [[ "${hc_count}" != 0 ]]; then
    hc_port_found=$(grep -A1 -- 'health_check_config:' "${hc_render_output}" | grep -c -- "port_value: ${hc_port}" || true)
    if [[ "${hc_port_found}" != "${hc_count}" ]]; then
      echo "EPP health port case ${hc_case}: expected ${hc_count} health_check_config on port ${hc_port}, got ${hc_port_found}"
      exit 1
    fi
  fi
  if [[ "${hc_tls}" == present ]] && ! { grep -A1 -- 'transport_socket_match_criteria:' "${hc_render_output}" | grep -q -- 'health: plaintext' \
    && grep -A6 -- 'name: plaintext-health' "${hc_render_output}" | grep -q -- 'envoy.transport_sockets.raw_buffer'; }; then
    echo "EPP health port case ${hc_case}: plaintext health check transport socket match missing with EPP TLS on"
    exit 1
  fi
  if [[ "${hc_tls}" == present ]] && grep -q -- 'tls_options:' "${hc_render_output}"; then
    echo "EPP health port case ${hc_case}: health check tls_options rendered for the plaintext health port"
    exit 1
  fi
  if [[ "${hc_tls}" == absent ]] && grep -q -- 'transport_socket_match_criteria' "${hc_render_output}"; then
    echo "EPP health port case ${hc_case}: transport_socket_match_criteria rendered with EPP TLS off"
    exit 1
  fi
  if [[ "${hc_case}" == service-clusterip ]] && ! grep -A1 -- 'tls_options:' "${hc_render_output}" | grep -q -- 'alpn_protocols: \["h2"\]'; then
    echo "EPP health port case ${hc_case}: health check tls_options missing with EPP TLS on"
    exit 1
  fi
  hc_drain_found=$(grep -c -- '--drain-timeout=' "${hc_render_output}" || true)
  if [[ "${hc_drain}" == absent && "${hc_drain_found}" != 0 ]]; then
    echo "EPP health port case ${hc_case}: expected no EPP --drain-timeout arg, got ${hc_drain_found}"
    exit 1
  fi
  if [[ "${hc_drain}" != absent ]] && { [[ "${hc_drain_found}" != 1 ]] || ! grep -q -- "--drain-timeout=${hc_drain}\"" "${hc_render_output}"; }; then
    echo "EPP health port case ${hc_case}: expected one EPP --drain-timeout=${hc_drain} arg, got ${hc_drain_found} --drain-timeout args"
    exit 1
  fi
done <<'EOF_HC_CASES'
sidecar|--set router.proxy.mode=sidecar|1|9003|present|45s
service-priority|--set router.proxy.mode=service --set router.epp.haMode=priority-routing|2|9003|present|45s
service-discovery|--set router.proxy.mode=service --set router.epp.replicas=2 --set router.epp.haMode=all-active|1|9003|present|45s
service-clusterip|--set router.proxy.mode=service|0|9003|absent|absent
service-priority-plaintext|--set router.proxy.mode=service --set router.epp.haMode=priority-routing --set router.epp.grpcHealthPort=9100 --set-string router.epp.flags.secure-serving=false|2|9100|absent|45s
service-priority-drain-override|--set router.proxy.mode=service --set router.epp.haMode=priority-routing --set router.epp.flags.drain-timeout=60s|2|9003|present|60s
EOF_HC_CASES

echo "Verifying EPP StatefulSet rollout settings..."
while read -r chart setting expected; do
  if [[ "${chart}" == standalone ]]; then
    args=(-f "${SCRIPT_ROOT}/config/charts/examples/ha/mode1-hot-standby-priority-routing.yaml")
  else
    args=(--set router.modelServers.matchLabels.app=vllm --set provider.name=gke --set router.epp.haMode=gke-preferred-backends)
  fi
  if [[ "${setting}" == file ]]; then
    # Helm can format a large number from a values file in scientific notation.
    echo 'router: {epp: {minReadySeconds: 1000000}}' > "${TEMP_DIR}/rollout.yaml"
    args+=(-f "${TEMP_DIR}/rollout.yaml")
  elif [[ "${setting}" != unset ]]; then
    args+=(--set "router.epp.minReadySeconds=${setting}")
  fi
  if ! output=$("${HELM}" template rollout "${SCRIPT_ROOT}/config/charts/llm-d-router-${chart}" "${args[@]}" 2>&1); then
    if [[ "${expected}" == reject && "${output}" == *"router.epp.minReadySeconds must be a non-negative int32"* ]]; then
      continue
    fi
    echo "${chart} render failed with minReadySeconds=${setting}: ${output}"
    exit 1
  fi
  # JSON preserves the distinction between a number and a quoted string.
  actual=$("${YQ}" -o=json 'select(.kind == "StatefulSet") | .spec.minReadySeconds' <<<"${output}")
  if [[ "${actual}" != "${expected}" ]]; then
    echo "${chart} StatefulSet with minReadySeconds=${setting}: expected ${expected}, got ${actual}"
    exit 1
  fi
done <<'EOF_ROLLOUT'
standalone unset 10
standalone null 10
standalone 0 0
standalone 23 23
gateway unset null
gateway 0 0
gateway file 1000000
gateway 2147483648 reject
EOF_ROLLOUT

echo "Verifying llm-d-router-standalone fail-open fallback follows router.proxy.failOpen and targetPorts..."
fail_closed_render_output="${TEMP_DIR}/llm-d-router-standalone-proxy-fail-closed-render.yaml"
${HELM} template proxy-svc ${SCRIPT_ROOT}/config/charts/llm-d-router-standalone --namespace proxy-ns --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.proxy.mode=service --set router.proxy.failOpen=false > "${fail_closed_render_output}"
if grep -q -- 'inference_pool_fallback\|proxy-svc-epp-model-servers' "${fail_closed_render_output}"; then
  echo "Fail-open fallback rendered with router.proxy.failOpen=false"
  exit 1
fi
if ! grep -q -- 'remove: x-gateway-destination-endpoint' "${fail_closed_render_output}"; then
  echo "Destination header strip missing with router.proxy.failOpen=false"
  exit 1
fi
if grep -q -- 'healthy_panic_threshold' "${fail_closed_render_output}"; then
  echo "ext_proc panic mode changed with router.proxy.failOpen=false"
  exit 1
fi
priority_render_output="${TEMP_DIR}/llm-d-router-standalone-proxy-priority-failopen-render.yaml"
${HELM} template proxy-svc ${SCRIPT_ROOT}/config/charts/llm-d-router-standalone --namespace proxy-ns --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.proxy.mode=service --set router.epp.haMode=priority-routing > "${priority_render_output}"
if ! grep -A1 -- 'healthy_panic_threshold:' "${priority_render_output}" | grep -q -- 'value: 0$'; then
  echo "Priority routing with fail-open did not disable panic mode on the ext_proc cluster"
  exit 1
fi
${HELM} template proxy-svc ${SCRIPT_ROOT}/config/charts/llm-d-router-standalone --namespace proxy-ns --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.proxy.mode=service --set router.epp.haMode=priority-routing --set router.proxy.failOpen=false > "${priority_render_output}"
if ! grep -A1 -- 'healthy_panic_threshold:' "${priority_render_output}" | grep -q -- 'value: 10$'; then
  echo "Priority routing with fail-open off did not keep router.proxy.priorityRouting.healthyPanicThreshold"
  exit 1
fi
fallback_port_render_output="${TEMP_DIR}/llm-d-router-standalone-proxy-fallback-port-render.yaml"
${HELM} template proxy-svc ${SCRIPT_ROOT}/config/charts/llm-d-router-standalone --namespace proxy-ns --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set 'router.modelServers.targetPorts[0].number=8200' --set 'router.modelServers.targetPorts[1].number=8201' > "${fallback_port_render_output}"
if ! grep -q -- 'port_value: 8200' "${fallback_port_render_output}" || ! grep -q -- 'targetPort: 8200' "${fallback_port_render_output}"; then
  echo "Fail-open fallback did not use the first router.modelServers.targetPorts entry"
  exit 1
fi
agentgateway_fallback_output="${TEMP_DIR}/llm-d-router-standalone-agentgateway-fallback-render.yaml"
${HELM} template ag-svc ${SCRIPT_ROOT}/config/charts/llm-d-router-standalone --namespace ag-ns --set router.proxy.proxyType=agentgateway --set router.proxy.mode=service --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set 'router.modelServers.targetPorts[0].number=8000' > "${agentgateway_fallback_output}"
if grep -q -- 'ag-svc-epp-model-servers' "${agentgateway_fallback_output}"; then
  echo "Envoy fail-open fallback Service unexpectedly rendered for agentgateway"
  exit 1
fi
# Sidecar mode defaults to fail-open too, so it gets the fallback route and Service.
fallback_sidecar_output="${TEMP_DIR}/llm-d-router-standalone-fallback-sidecar-render.yaml"
${HELM} template proxy-sc ${SCRIPT_ROOT}/config/charts/llm-d-router-standalone --namespace proxy-ns --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.proxy.mode=sidecar > "${fallback_sidecar_output}"
if ! grep -q -- 'cluster: inference_pool_fallback' "${fallback_sidecar_output}" || ! grep -q -- 'name: proxy-sc-epp-model-servers$' "${fallback_sidecar_output}"; then
  echo "Sidecar mode with default fail-open did not render the fallback route and Service"
  exit 1
fi
# The fallback Service selects every pool label, and the cluster FQDN follows router.clusterDomain.
fallback_selector_output="${TEMP_DIR}/llm-d-router-standalone-fallback-selector-render.yaml"
${HELM} template proxy-svc ${SCRIPT_ROOT}/config/charts/llm-d-router-standalone --namespace proxy-ns --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.modelServers.matchLabels.tier=decode --set router.inferencePool.create=false --set router.clusterDomain=example.internal > "${fallback_selector_output}"
fallback_selector=$(awk '/^kind: Service$/{svc=1} /^---/{svc=0} svc' "${fallback_selector_output}" | grep -A12 -- 'name: proxy-svc-epp-model-servers$' || true)
if ! grep -q -- 'app: llm-instance-gateway' <<<"${fallback_selector}" || ! grep -q -- 'tier: decode' <<<"${fallback_selector}"; then
  echo "Fail-open fallback Service did not select every router.modelServers.matchLabels entry"
  exit 1
fi
if ! grep -q -- 'address: proxy-svc-epp-model-servers.proxy-ns.svc.example.internal' "${fallback_selector_output}"; then
  echo "Fail-open fallback cluster did not use router.clusterDomain"
  exit 1
fi
# Priority routing keeps the fallback: it applies when every EPP replica is unreachable.
fallback_priority_output="${TEMP_DIR}/llm-d-router-standalone-fallback-priority-render.yaml"
${HELM} template proxy-svc ${SCRIPT_ROOT}/config/charts/llm-d-router-standalone --namespace proxy-ns --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.proxy.mode=service --set router.epp.haMode=priority-routing > "${fallback_priority_output}"
if ! grep -q -- 'cluster: inference_pool_fallback' "${fallback_priority_output}"; then
  echo "Priority routing did not render the fail-open fallback route"
  exit 1
fi
# The gateway chart has no standalone proxy, so it renders neither the fallback nor the header strip.
fallback_gateway_output="${TEMP_DIR}/llm-d-router-gateway-fallback-render.yaml"
"${HELM}" template gw "${SCRIPT_ROOT}/config/charts/llm-d-router-gateway" --namespace gw-ns \
  --set router.modelServers.matchLabels.app=llm-instance-gateway --set httpRoute.create=true > "${fallback_gateway_output}" || exit 1
if grep -q -- 'inference_pool_fallback\|gw-epp-model-servers\|early_header_mutation' "${fallback_gateway_output}"; then
  echo "Gateway chart unexpectedly rendered the standalone fail-open fallback"
  exit 1
fi

echo "Verifying llm-d-router-standalone agentgateway in service mode reaches EPP over the Service..."
agentgateway_service_mode_output="${TEMP_DIR}/llm-d-router-standalone-agentgateway-service-render.yaml"
agentgateway_service_mode_command="${HELM} template ag-svc ${SCRIPT_ROOT}/config/charts/llm-d-router-standalone --namespace ag-ns --set router.proxy.proxyType=agentgateway --set router.proxy.mode=service --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set 'router.modelServers.targetPorts[0].number=8000' > ${agentgateway_service_mode_output}"
echo "Executing: ${agentgateway_service_mode_command}"
eval "${agentgateway_service_mode_command}"
if ! grep -q -- 'name: ag-svc-proxy' "${agentgateway_service_mode_output}"; then
  echo "Agentgateway service mode did not render the separate proxy Deployment/Service named ag-svc-proxy"
  exit 1
fi
# The agentgateway container lives only in the standalone proxy Deployment, not the EPP pod.
agentgateway_container_count=$(grep -c -- '- name: agentgateway-proxy$' "${agentgateway_service_mode_output}")
if [ "${agentgateway_container_count}" -ne 1 ]; then
  echo "Agentgateway service mode rendered ${agentgateway_container_count} agentgateway-proxy containers, expected exactly 1 (in the proxy Deployment)"
  exit 1
fi
# endpointPicker must target the EPP Service FQDN, not loopback.
if ! grep -q -- 'host: "ag-svc-epp.ag-ns.svc.cluster.local:9002"' "${agentgateway_service_mode_output}"; then
  echo "Agentgateway service mode did not point endpointPicker.host at the EPP Service FQDN"
  exit 1
fi
if grep -q -- 'host: "127.0.0.1:9002"' "${agentgateway_service_mode_output}"; then
  echo "Agentgateway service mode still points endpointPicker.host at loopback"
  exit 1
fi
# The agentgateway config must be mounted in the proxy Deployment.
if ! grep -q -- 'agentgateway-config-template' "${agentgateway_service_mode_output}"; then
  echo "Agentgateway service mode did not mount the agentgateway config in the proxy Deployment"
  exit 1
fi

echo "Verifying llm-d-router-standalone Envoy tracing follows router.proxy.tracing..."
for proxy_mode in sidecar service; do
  envoy_tracing_off_output="${TEMP_DIR}/llm-d-router-standalone-envoy-tracing-off-${proxy_mode}-render.yaml"
  ${HELM} template proxy-trace ${SCRIPT_ROOT}/config/charts/llm-d-router-standalone --namespace trace-ns --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.proxy.mode=${proxy_mode} > "${envoy_tracing_off_output}"
  if grep -q -- 'envoy.tracers.opentelemetry\|otel_collector' "${envoy_tracing_off_output}"; then
    echo "Envoy tracing rendered in ${proxy_mode} mode without router.proxy.tracing.enabled"
    exit 1
  fi
  envoy_tracing_output="${TEMP_DIR}/llm-d-router-standalone-envoy-tracing-${proxy_mode}-render.yaml"
  ${HELM} template proxy-trace ${SCRIPT_ROOT}/config/charts/llm-d-router-standalone --namespace trace-ns --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.proxy.mode=${proxy_mode} --set router.proxy.tracing.enabled=true --set router.tracing.otelExporterEndpoint=http://otel-collector.obs.svc:4317 > "${envoy_tracing_output}"
  for expected in 'name: envoy.tracers.opentelemetry' 'cluster_name: otel_collector' '- name: otel_collector' 'address: "otel-collector.obs.svc"' 'value: 10$' 'service_name: "envoy-proxy"'; do
    if ! grep -q -- "${expected}" "${envoy_tracing_output}"; then
      echo "Envoy tracing in ${proxy_mode} mode did not render '${expected}'"
      exit 1
    fi
  done
done
envoy_tracing_override_output="${TEMP_DIR}/llm-d-router-standalone-envoy-tracing-override-render.yaml"
${HELM} template proxy-trace ${SCRIPT_ROOT}/config/charts/llm-d-router-standalone --namespace trace-ns --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.proxy.tracing.enabled=true --set router.proxy.tracing.collectorEndpoint=collector.example:4318 --set router.proxy.tracing.serviceName=edge --set router.proxy.tracing.samplingPercentage=50 > "${envoy_tracing_override_output}"
for expected in 'address: "collector.example"' 'port_value: 4318' 'service_name: "edge"' 'value: 50$'; do
  if ! grep -q -- "${expected}" "${envoy_tracing_override_output}"; then
    echo "Envoy tracing overrides did not render '${expected}'"
    exit 1
  fi
done
expect_reject llm-d-router-standalone 'router.proxy.tracing.enabled requires' \
  --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.proxy.tracing.enabled=true --set router.tracing.otelExporterEndpoint=
envoy_tracing_agentgateway_output="${TEMP_DIR}/llm-d-router-standalone-envoy-tracing-agentgateway-render.yaml"
${HELM} template ag-trace ${SCRIPT_ROOT}/config/charts/llm-d-router-standalone --set router.proxy.proxyType=agentgateway --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set router.proxy.tracing.enabled=true > "${envoy_tracing_agentgateway_output}"
if grep -q -- 'envoy.tracers.opentelemetry\|otel_collector' "${envoy_tracing_agentgateway_output}"; then
  echo "Envoy tracing unexpectedly rendered for agentgateway"
  exit 1
fi

echo "Verifying standalone proxy autoscaling (HPA) rendering and validations..."
proxy_hpa_out="${TEMP_DIR}/proxy-hpa-render.yaml"
proxy_hpa_deploy="${TEMP_DIR}/proxy-hpa-deployment.yaml"
proxy_hpa_args=(--set router.modelServers.matchLabels.app=test-app --set router.inferencePool.create=false
  --set router.proxy.mode=service --set router.proxy.autoscaling.enabled=true)
render_proxy() {
  "${HELM}" template proxy-hpa "${SCRIPT_ROOT}/config/charts/llm-d-router-standalone" "${proxy_hpa_args[@]}" "$@"
}
render_proxy_ok() {
  render_proxy "$@" > "${proxy_hpa_out}" || { echo "llm-d-router-standalone: proxy render failed: $*"; exit 1; }
  awk 'BEGIN{RS="---"} (/\nkind: Deployment/ || /^kind: Deployment/) && /name: proxy-hpa-proxy/ {print}' "${proxy_hpa_out}" > "${proxy_hpa_deploy}"
  [ -s "${proxy_hpa_deploy}" ] || { echo "llm-d-router-standalone: Proxy Deployment not rendered: $*"; exit 1; }
}
# Usage: expect_proxy_fail <message> <helm args...>
expect_proxy_fail() {
  local message="$1"
  shift
  expect_reject llm-d-router-standalone "${message}" "${proxy_hpa_args[@]}" "$@"
}

render_proxy_ok --set router.proxy.autoscaling.enabled=false
require '^  replicas: 2$' "${proxy_hpa_deploy}"
forbid 'kind: HorizontalPodAutoscaler' "${proxy_hpa_out}"

render_proxy_ok
require 'name: proxy-hpa-proxy' "${proxy_hpa_out}"
require 'kind: HorizontalPodAutoscaler' "${proxy_hpa_out}"
require 'minReplicas: 1' "${proxy_hpa_out}"
require 'maxReplicas: 5' "${proxy_hpa_out}"
require 'averageUtilization: 80' "${proxy_hpa_out}"
forbid '^  replicas:' "${proxy_hpa_deploy}"
require 'terminationGracePeriodSeconds: 70' "${proxy_hpa_deploy}"

render_proxy_ok --set router.proxy.autoscaling.minReplicas=3 --set router.proxy.autoscaling.maxReplicas=3
require 'minReplicas: 3' "${proxy_hpa_out}"
require 'maxReplicas: 3' "${proxy_hpa_out}"

render_proxy_ok --set router.proxy.autoscaling.behavior.scaleDown.stabilizationWindowSeconds=300
require 'stabilizationWindowSeconds: 300' "${proxy_hpa_out}"

render_proxy_ok --set router.proxy.autoscaling.targetMemoryUtilizationPercentage=75
require 'averageUtilization: 75' "${proxy_hpa_out}"

render_proxy_ok --set router.proxy.autoscaling.targetCPUUtilizationPercentage=null --set 'router.proxy.autoscaling.metrics[0].type=Resource' --set 'router.proxy.autoscaling.metrics[0].resource.name=cpu' --set 'router.proxy.autoscaling.metrics[0].resource.target.type=Utilization' --set 'router.proxy.autoscaling.metrics[0].resource.target.averageUtilization=60'
require 'averageUtilization: 60' "${proxy_hpa_out}"

# Negative validations
expect_proxy_fail "Proxy autoscaling (.Values.router.proxy.autoscaling.enabled=true) is only supported" --set router.proxy.mode=sidecar
expect_proxy_fail "Proxy autoscaling (.Values.router.proxy.autoscaling.enabled=true) requires proxy to be enabled" \
  --set router.proxy.mode=sidecar --set router.proxy.enabled=false
expect_proxy_fail "router.proxy.enabled must be true when" --set router.proxy.enabled=false
expect_proxy_fail "router.proxy.autoscaling.maxReplicas must be greater than or equal to minReplicas" \
  --set router.proxy.autoscaling.minReplicas=5 --set router.proxy.autoscaling.maxReplicas=2
for v in 0 -1; do
  expect_proxy_fail "router.proxy.autoscaling.minReplicas must be at least 1" --set router.proxy.autoscaling.minReplicas="${v}"
  expect_proxy_fail "router.proxy.autoscaling.maxReplicas must be at least 1" --set router.proxy.autoscaling.maxReplicas="${v}"
done
for v in 0 101; do
  expect_proxy_fail "router.proxy.autoscaling.targetCPUUtilizationPercentage must be between 1 and 100" --set router.proxy.autoscaling.targetCPUUtilizationPercentage="${v}"
  expect_proxy_fail "router.proxy.autoscaling.targetMemoryUtilizationPercentage must be between 1 and 100" --set router.proxy.autoscaling.targetMemoryUtilizationPercentage="${v}"
done

echo "Proxy autoscaling checks passed for llm-d-router-standalone."

echo "Verifying llm-d-router-standalone proxy preset args..."
arg_rendered() { if [ -z "$3" ]; then grep -q -- "- \"$2\"\$" "$1"; else grep -A1 -- "- \"$2\"\$" "$1" | grep -q -- "- \"$3\"\$"; fi; }
envoy_default_output="${TEMP_DIR}/llm-d-router-standalone-envoy-default-render.yaml"
${HELM} template ${SCRIPT_ROOT}/config/charts/llm-d-router-standalone --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false > "${envoy_default_output}" || exit 1

echo "Verifying client path admission..."
client_gateway_chart="${SCRIPT_ROOT}/config/charts/llm-d-router-gateway"
client_standalone_chart="${SCRIPT_ROOT}/config/charts/llm-d-router-standalone"
client_gateway_args=(--set router.modelServers.matchLabels.app=llm-instance-gateway --set httpRoute.create=true)
client_standalone_args=(--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false)
client_gateway_expr='
  select(.kind == "HTTPRoute")
  | [.spec.rules[].matches[].path]
  | select(any_c(.type == "PathPrefix" and .value == "/v1/videos"))
  | select(all_c(.type == "Exact" or .type == "PathPrefix"))
  | map(.value)
'
client_agentgateway_expr='
  select(.kind == "ConfigMap" and (.data | has("config.yaml")))
  | .data."config.yaml" | from_yaml
  | [.binds[].listeners[].routes[].matches[].path]
  | select(any_c(.pathPrefix == "/v1/videos"))
  | map(.exact // .pathPrefix)
'
client_envoy_expr='
  select(.kind == "ConfigMap" and (.data | has("envoy.yaml")))
  | .data."envoy.yaml" | from_yaml
  | .static_resources.listeners[] | select(.name == "vllm")
  | .filter_chains[].filters[].typed_config.route_config.virtual_hosts[].routes
'
for mode in gateway agentgateway envoy-sidecar envoy-service; do
  for extended in false true; do
    client_output="${TEMP_DIR}/client-${mode}-${extended}.yaml"
    client_chart="${client_standalone_chart}"
    client_args=("${client_standalone_args[@]}")
    case "${mode}" in
      gateway)
        client_chart="${client_gateway_chart}"
        client_args=("${client_gateway_args[@]}")
        client_expr="${client_gateway_expr}"
        ;;
      agentgateway)
        client_args+=(--set router.proxy.proxyType=agentgateway --set 'router.modelServers.targetPorts[0].number=8000')
        client_expr="${client_agentgateway_expr}"
        ;;
      envoy-*) client_args+=(--set router.proxy.mode="${mode#envoy-}") ;;
    esac
    if [ "${extended}" = true ]; then
      client_args+=(--set 'router.clientHTTPAdditionalPaths[0]=/v1/example.extension'
        --set 'router.epp.grpcAllowedMethods[0]=/example.v1.Service/Predict'
        --set 'router.epp.parsers[0]=vertexai-parser')
    fi
    "${HELM}" template client-test "${client_chart}" "${client_args[@]}" > "${client_output}" || exit 1
    if [[ "${mode}" == envoy-* ]]; then
      if ! "${YQ}" -e "${client_envoy_expr}"'
        | (length == 3 and .[0].route.cluster == "original_destination_cluster"
          and .[1].route.cluster == "inference_pool_fallback"
          and .[0].match.safe_regex.regex == .[1].match.safe_regex.regex
          and .[2].match.prefix == "/" and .[2].direct_response.status == 404
          and .[2].typed_per_filter_config."envoy.filters.http.ext_proc".disabled == true)
      ' "${client_output}" >/dev/null; then
        echo "Expected a single fail-open route and a local 404 in ${mode}"
        exit 1
      fi
      client_regex=$("${YQ}" -N "${client_envoy_expr} | .[0].match.safe_regex.regex" "${client_output}") || exit 1
      if ! CLIENT_REGEX="${client_regex}" EXTENDED="${extended}" "${YQ}" -ne '
        (["/v1/chat/completions", "/v1/systemone", "/v1/messages/render", "/v1/videos/job", "/v1/videos/job/content", "/v1/rerank", "/score"]
         | all_c(test(strenv(CLIENT_REGEX))))
        and (["/pause_generation", "/v1/load_lora_adapter", "/health_generate", "/metrics", "/v1/videos/job/other",
              "/v1/exampleXextension", "/vllm.grpc.engine.VllmEngine/Embed", "/grpc.health.v1.Health/Watch"]
         | any_c(test(strenv(CLIENT_REGEX))) | not)
        and (["/v1/example.extension", "/example.v1.Service/Predict", "/google.cloud.aiplatform.v1beta1.PredictionService/ChatCompletions"]
         | all_c(test(strenv(CLIENT_REGEX)) == env(EXTENDED)))
      ' >/dev/null; then
        echo "Unexpected ${mode} path match (extended=${extended})"
        exit 1
      fi
    elif ! EXTENDED="${extended}" "${YQ}" -e "${client_expr}"'
      | (any_c(. == "/v1/chat/completions") and any_c(. == "/v1/systemone")
        and any_c(. == "/v1/messages/render") and any_c(. == "/v1/models")
        and any_c(. == "/v1/rerank") and any_c(. == "/score")
        and (any_c(. == "/" or . == "/v1" or . == "/health_generate" or . == "/v1/load_lora_adapter"
          or . == "/pause_generation" or . == "/metrics" or . == "/vllm.grpc.engine.VllmEngine/Embed"
          or . == "/grpc.health.v1.Health/Watch") | not)
        and (any_c(. == "/v1/example.extension") == env(EXTENDED))
        and (any_c(. == "/example.v1.Service/Predict") == env(EXTENDED))
        and (any_c(. == "/google.cloud.aiplatform.v1beta1.PredictionService/ChatCompletions") == env(EXTENDED)))
    ' "${client_output}" >/dev/null; then
      echo "Unexpected ${mode} path match (extended=${extended})"
      exit 1
    fi
  done
done

client_gateway_render() {
  "${HELM}" template client-test "${client_gateway_chart}" "${client_gateway_args[@]}" "$@"
}
expect_reject llm-d-router-gateway "router.clientHTTPAdditionalPaths must be a list" \
  "${client_gateway_args[@]}" --set-json 'router.clientHTTPAdditionalPaths="/v1/x"'
expect_reject llm-d-router-gateway "router.clientHTTPAdditionalPaths[0] must be a string" \
  "${client_gateway_args[@]}" --set-json 'router.clientHTTPAdditionalPaths=[false]'
for invalid in '["relative"]' '["/v1/*"]' '["/v1/%61"]' '["/v1/../x"]' '["/v1/x?a"]'; do
  expect_reject llm-d-router-gateway "router.clientHTTPAdditionalPaths[0] must be a literal URL path" \
    "${client_gateway_args[@]}" --set-json "router.clientHTTPAdditionalPaths=${invalid}"
done
client_gateway_output="${TEMP_DIR}/client-gateway-headers.yaml"
client_gateway_render --set router.modelServers.protocol=grpc > "${client_gateway_output}" || exit 1
if ! "${YQ}" -e "${client_gateway_expr}"'
  | (any_c(. == "/vllm.grpc.engine.VllmEngine/Embed") and any_c(. == "/vllm.Inference/GenerateStream"))
' "${client_gateway_output}" >/dev/null; then
  echo "Expected client matches for active vLLM gRPC parsers"
  exit 1
fi
client_gateway_render --set httpRoute.baseModel=selected \
  --set-json 'httpRoute.headerMatches={"x-gateway-base-model-name":"other","x-request-kind":"test"}' \
  > "${client_gateway_output}" || exit 1
if ! "${YQ}" -e 'select(.kind == "HTTPRoute") | [.spec.rules[].matches[].headers]
  | (length > 0 and all_c(length == 2 and any_c(.name == "X-Gateway-Base-Model-Name" and .value == "selected")
    and any_c(.name == "x-request-kind" and .value == "test")))' "${client_gateway_output}" >/dev/null; then
  echo "Expected the base model header exactly once per match"
  exit 1
fi
default_matches=$("${YQ}" -N 'select(.kind == "HTTPRoute") | .spec.rules[0].matches | length' "${client_gateway_output}") || exit 1
client_extras=()
for ((i=default_matches; i<64; i++)); do
  client_extras+=(--set "router.clientHTTPAdditionalPaths[$((i-default_matches))]=/extra-${i}")
done
client_gateway_render "${client_extras[@]}" >/dev/null || exit 1
expect_reject llm-d-router-gateway "HTTPRoute supports at most 64 client HTTP paths" \
  "${client_gateway_args[@]}" "${client_extras[@]}" --set "router.clientHTTPAdditionalPaths[$((64-default_matches))]=/one-too-many"

envoy_explicit_args_output="${TEMP_DIR}/llm-d-router-standalone-envoy-explicit-args-render.yaml"
${HELM} template ${SCRIPT_ROOT}/config/charts/llm-d-router-standalone --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set 'router.proxy.args={--concurrency,4,-c,/etc/envoy/envoy.yaml}' > "${envoy_explicit_args_output}" || exit 1
# name:file:flag:value:want (1 = rendered, 0 = absent; empty value = flag alone)
for c in "sidecar:${envoy_default_output}:--concurrency:8:1" "sidecar-cpuset:${envoy_default_output}:--cpuset-threads::0" \
         "service:${proxy_service_render_output}:--concurrency:8:1" \
         "agentgateway:${agentgateway_render_output}:--concurrency:8:0" "agentgateway-preset:${agentgateway_render_output}:-f:/config/config.yaml:1" \
         "explicit:${envoy_explicit_args_output}:--concurrency:4:1" "explicit-preset:${envoy_explicit_args_output}:--concurrency:8:0"; do
  IFS=: read -r name file flag value want <<< "${c}"
  if arg_rendered "${file}" "${flag}" "${value}"; then got=1; else got=0; fi
  if [ "${got}" != "${want}" ]; then
    echo "Proxy args for ${name}: ${flag} ${value} rendered=${got}, want ${want}"
    exit 1
  fi
done

echo "Verifying standalone proxy probes..."
expect_container_probe() {
  local file=$1 container=$2 query=$3 want=$4 got
  want=$("${YQ}" -o=json -I=0 'sort_keys(..)' <<< "${want}") || exit 1
  got=$("${YQ}" -N -o=json -I=0 "select(.kind == \"Deployment\") | .spec.template.spec.containers[]
    | select(.name == \"${container}\") | ${query} | sort_keys(..)" "${file}") || exit 1
  if [ "${got}" != "${want}" ]; then
    echo "${file}: expected ${container} ${query}=${want}, got ${got}"
    exit 1
  fi
}
envoy_liveness='{"failureThreshold":3,"httpGet":{"path":"/ready","port":19001,"scheme":"HTTP"},"initialDelaySeconds":10,"periodSeconds":10,"successThreshold":1,"terminationGracePeriodSeconds":10,"timeoutSeconds":2}'
for c in "${envoy_default_output}:130" "${proxy_service_render_output}:70"; do
  IFS=: read -r file pod_grace <<< "${c}"
  got=$("${YQ}" -N 'select(.kind == "Deployment") | .spec.template.spec
    | select(.containers | any_c(.name == "envoy-proxy")) | .terminationGracePeriodSeconds' "${file}") || exit 1
  if [ "${got}" != "${pod_grace}" ]; then
    echo "${file}: expected Envoy Pod terminationGracePeriodSeconds=${pod_grace}, got ${got}"
    exit 1
  fi
  expect_container_probe "${file}" envoy-proxy .livenessProbe "${envoy_liveness}"
  expect_container_probe "${file}" envoy-proxy .readinessProbe \
    '{"failureThreshold":1,"httpGet":{"path":"/ready","port":19001,"scheme":"HTTP"},"periodSeconds":5,"successThreshold":1,"timeoutSeconds":1}'
  expect_container_probe "${file}" epp .livenessProbe '{"grpc":{"port":9003,"service":"liveness"},"periodSeconds":10}'
done
for file in "${agentgateway_render_output}" "${agentgateway_service_mode_output}"; do
  expect_container_probe "${file}" agentgateway-proxy 'has("livenessProbe")' false
  expect_container_probe "${file}" agentgateway-proxy .readinessProbe \
    '{"failureThreshold":1,"httpGet":{"path":"/healthz/ready","port":15021,"scheme":"HTTP"},"periodSeconds":5,"successThreshold":1,"timeoutSeconds":1}'
  expect_container_probe "${file}" agentgateway-proxy .startupProbe \
    '{"failureThreshold":60,"httpGet":{"path":"/healthz/ready","port":15021,"scheme":"HTTP"},"periodSeconds":1,"successThreshold":1,"timeoutSeconds":2}'
done

probe_output="${TEMP_DIR}/envoy-probe-override.yaml"
for probe in '{"tcpSocket":{"port":8081}}' \
             '{"periodSeconds":15,"httpGet":{"port":8080,"path":"/live"}}' \
             '{"exec":{"command":["/check"]}}' \
             '{"grpc":{"port":9000}}' '{}' null; do
  "${HELM}" template "${client_standalone_chart}" "${client_standalone_args[@]}" \
    --set-json "router.proxy.livenessProbe=${probe}" > "${probe_output}" || exit 1
  case "${probe}" in
    '{}') expect_container_probe "${probe_output}" envoy-proxy 'has("livenessProbe")' false ;;
    null) expect_container_probe "${probe_output}" envoy-proxy .livenessProbe "${envoy_liveness}" ;;
    *) expect_container_probe "${probe_output}" envoy-proxy .livenessProbe "${probe}" ;;
  esac
done

echo "Verifying llm-d-router-standalone Envoy ext_proc HTTP/2 keepalive..."
# #4203: without PING keepalive a killed EPP hangs in-flight streamed responses until message_timeout.
for c in "sidecar:${envoy_default_output}" "service:${proxy_service_render_output}"; do
  IFS=: read -r name file <<< "${c}"
  got=$(${YQ} 'select(.kind == "ConfigMap" and (.data | has("envoy.yaml"))) | .data."envoy.yaml"' "${file}" | ${YQ} '.static_resources.clusters[] | select(.name == "ext_proc") | .typed_extension_protocol_options."envoy.extensions.upstreams.http.v3.HttpProtocolOptions".explicit_http_config.http2_protocol_options.connection_keepalive | (.interval // "null") + ":" + (.timeout // "null")')
  if [ "${got}" != "15s:3s" ]; then
    echo "Envoy ext_proc connection_keepalive for ${name}: got ${got}, want 15s:3s"
    exit 1
  fi
done

echo "Verifying the NOTES.txt warning for EPP images without keepalive support..."
# helm template does not print NOTES.txt, so a copy of each chart renders it into a manifest.
for chart in standalone gateway; do
  cp -r "${SCRIPT_ROOT}/config/charts/llm-d-router-${chart}" "${TEMP_DIR}/notes-${chart}" \
    && cp "${TEMP_DIR}/notes-${chart}/templates/NOTES.txt" "${TEMP_DIR}/notes-${chart}/notes.txt" || exit 1
  echo 'notes: {{ tpl (.Files.Get "notes.txt") . | toJson }}' > "${TEMP_DIR}/notes-${chart}/templates/notes.yaml"
done
# The first argument is "no", or the tag (and the role) that each expected warning names. A key other than
# router.epp.image.tag comes before the tag.
expect_keepalive_warning() {
  local want="$1" chart="$2" got
  shift 2
  "${HELM}" template "${TEMP_DIR}/notes-${chart}" --show-only templates/notes.yaml \
    --set router.modelServers.matchLabels.app=llm-instance-gateway "$@" > "${TEMP_DIR}/notes.out" || exit 1
  got=$(grep -oE 'WARNING: router\.[a-z.]*epp\.image\.tag [^ ]+( of the [a-z]+ EPP)? is older than v1\.1\.0' "${TEMP_DIR}/notes.out" \
    | sed 's/^WARNING: //; s/^router\.epp\.image\.tag //; s/ is older.*//' | paste -sd, -)
  if [ "${got:-no}" != "${want}" ]; then
    echo "NOTES.txt keepalive warning for ${chart} $*: got ${got:-no}, want ${want}"
    exit 1
  fi
}
for tag in v1.0.0 1.0.0 v0.11.0 0.9.0 v1.0.0-rc.2; do
  expect_keepalive_warning "${tag}" standalone --set-string "router.epp.image.tag=${tag}"
  expect_keepalive_warning no gateway --set-string "router.epp.image.tag=${tag}"
done
# v1.1.0-rc.1 already supports the keepalive.
for tag in v1.1.0 1.1.0 v1.1.0-rc.1 v1.10.0 v2.0.0 main latest 1.0 1.0.0.1 v1.0.0-rc.01 2956a2b342967bf85fe7e5a889c1c64b1b1d56fc; do
  expect_keepalive_warning no standalone --set-string "router.epp.image.tag=${tag}"
done
expect_keepalive_warning v1.0.0 standalone --set router.epp.image.tag=v1.0.0 --set router.proxy.mode=service
expect_keepalive_warning v1.0.0 standalone --set router.epp.image.tag=v1.0.0 --set router.epp.flags.secure-serving=false
expect_keepalive_warning no standalone --set router.epp.image.tag=v1.0.0 --set "router.epp.image.digest=sha256:$(printf 'a%.0s' {1..64})"
expect_keepalive_warning no standalone --set router.epp.image.tag=v1.0.0 --set router.proxy.enabled=false
# In the perRole topology only the images of the role EPPs count: the release has no EPP of its own.
read -ra per_role <<< "${coordinator_base_flags} --set router.callerAuth.secretName=caller-auth --set router.coordinator.eppTopology=perRole"
expect_keepalive_warning "v1.0.0 of the prefill EPP,v1.0.0 of the decode EPP" standalone "${per_role[@]}" --set router.epp.image.tag=v1.0.0
for role in prefill decode; do
  expect_keepalive_warning "router.coordinator.roles.${role}.epp.image.tag v1.0.0 of the ${role} EPP" standalone "${per_role[@]}" \
    --set router.epp.image.tag=v1.1.0 --set "router.coordinator.roles.${role}.epp.image.tag=v1.0.0"
done
# A role that sets another image field still takes its tag from router.epp.image.tag.
expect_keepalive_warning "router.coordinator.roles.prefill.epp.image.tag v0.9.0 of the prefill EPP,v1.0.0 of the decode EPP" standalone "${per_role[@]}" \
  --set router.epp.image.tag=v1.0.0 --set router.coordinator.roles.prefill.epp.image.tag=v0.9.0 --set router.coordinator.roles.decode.epp.image.pullPolicy=Always
expect_keepalive_warning no standalone "${per_role[@]}" --set router.epp.image.tag=v1.0.0 \
  --set router.coordinator.roles.prefill.epp.image.tag=v1.1.0 --set router.coordinator.roles.decode.epp.image.tag=v1.1.0
# User-supplied envoy.yaml: only the HTTP/2 keepalive of the ext_proc cluster counts, and a malformed config still renders.
expect_envoy_yaml_warning() {
  local want="$1" clusters="$2"
  shift 2
  printf '%s\n' "${static_key:-static_resources}: ${clusters}" > "${TEMP_DIR}/notes-envoy.yaml"
  expect_keepalive_warning "${want}" standalone --set router.epp.image.tag=v1.0.0 \
    --set-file "router.proxy.configMap.data.envoy\.yaml=${TEMP_DIR}/notes-envoy.yaml" "$@"
}
agentgateway=(--set router.proxy.proxyType=agentgateway --set router.inferencePool.create=false)
ext_proc_15s='{clusters: [{name: ext_proc, http2_protocol_options: {connection_keepalive: {interval: 15s}}}]}'
expect_keepalive_warning no standalone --set router.epp.image.tag=v1.0.0 "${agentgateway[@]}"
expect_envoy_yaml_warning no "${ext_proc_15s}" "${agentgateway[@]}"
expect_envoy_yaml_warning v1.0.0 "${ext_proc_15s}"
expect_envoy_yaml_warning v1.0.0 "${ext_proc_15s/15s/30s}"
expect_envoy_yaml_warning no '{clusters: [{name: ext_proc, http2_protocol_options: {initial_stream_window_size: 65536}}]}'
expect_envoy_yaml_warning no "${ext_proc_15s/ext_proc/other}"
expect_envoy_yaml_warning no '{clusters: [{name: ext_proc, metadata: {filter_metadata: {x: {http2_protocol_options: {connection_keepalive: {interval: 15s}}}}}}]}'
# Envoy accepts each field name in snake_case and in camelCase.
ext_proc_camel_15s='{clusters: [{name: ext_proc, typedExtensionProtocolOptions: {envoy.extensions.upstreams.http.v3.HttpProtocolOptions: {explicitHttpConfig: {http2ProtocolOptions: {connectionKeepalive: {interval: 15s}}}}}}]}'
expect_envoy_yaml_warning v1.0.0 "${ext_proc_15s/connection_keepalive/connectionKeepalive}"
expect_envoy_yaml_warning v1.0.0 '{clusters: [{name: ext_proc, http2ProtocolOptions: {connectionKeepalive: {interval: 15s}}}]}'
static_key=staticResources expect_envoy_yaml_warning v1.0.0 "${ext_proc_camel_15s}"
static_key=staticResources expect_envoy_yaml_warning v1.0.0 "${ext_proc_camel_15s/15s/30s}"
static_key=staticResources expect_envoy_yaml_warning no '{clusters: [{name: ext_proc, metadata: {filterMetadata: {x: {http2ProtocolOptions: {connectionKeepalive: {interval: 15s}}}}}}]}'
for malformed in disabled '{clusters: disabled}' '{clusters: [null]}'; do
  expect_envoy_yaml_warning no "${malformed}"
  static_key=staticResources expect_envoy_yaml_warning no "${malformed}"
done

echo "Verifying Envoy upstreamIdleTimeout and extraRoutes..."
for protocol in http grpc; do
  envoy_opts_output="${TEMP_DIR}/llm-d-router-standalone-envoy-opts-${protocol}.yaml"
  ${HELM} template ${SCRIPT_ROOT}/config/charts/llm-d-router-standalone --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.modelServers.protocol=${protocol} --set router.proxy.upstreamIdleTimeout=100s --set-json 'router.proxy.extraRoutes=[{"match":{"path":"/api/hello"},"direct_response":{"status":200}}]' > "${envoy_opts_output}" || exit 1
  envoy_opts=$(${YQ} 'select(.kind == "ConfigMap" and (.data | has("envoy.yaml"))) | .data."envoy.yaml"' "${envoy_opts_output}")
  for cluster in original_destination_cluster inference_pool_fallback; do
    got=$(echo "${envoy_opts}" | CLUSTER="${cluster}" ${YQ} '.static_resources.clusters[] | select(.name == strenv(CLUSTER)) | .typed_extension_protocol_options."envoy.extensions.upstreams.http.v3.HttpProtocolOptions" | .common_http_protocol_options.idle_timeout + " " + (.explicit_http_config | keys | .[0])')
    want="100s http_protocol_options"
    if [ "${protocol}" = grpc ]; then want="100s http2_protocol_options"; fi
    if [ "${got}" != "${want}" ]; then
      echo "Envoy ${cluster} (${protocol}): got '${got}', want '${want}'"
      exit 1
    fi
  done
  got=$(echo "${envoy_opts}" | ${YQ} '.static_resources.listeners[] | select(.name == "vllm") | .filter_chains[0].filters[0].typed_config.route_config.virtual_hosts[0].routes[0].match.path')
  if [ "${got}" != "/api/hello" ]; then
    echo "Envoy extraRoutes: first route is '${got}', want /api/hello"
    exit 1
  fi
done

echo "Verifying Envoy ext_proc message_timeout and GKE GCPBackendPolicy timeoutSec overrides..."
envoy_timeout_output="${TEMP_DIR}/llm-d-router-standalone-envoy-timeout-render.yaml"
${HELM} template ${SCRIPT_ROOT}/config/charts/llm-d-router-standalone --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.proxy.extProcMessageTimeout=2400s > "${envoy_timeout_output}" || exit 1
if ! grep -q -- 'message_timeout: 2400s$' "${envoy_timeout_output}"; then
  echo "Standalone Envoy override did not render message_timeout: 2400s"
  exit 1
fi
for pb in none gke-preferred-backends; do
  gke_timeout_output="${TEMP_DIR}/llm-d-router-gateway-gke-timeout-${pb}.yaml"
  ${HELM} template gke-timeout ${SCRIPT_ROOT}/config/charts/llm-d-router-gateway --set provider.name=gke --set router.epp.haMode=${pb} --set provider.gke.backendTimeoutSec=2400 --set router.modelServers.matchLabels.app=llm-instance-gateway > "${gke_timeout_output}" || exit 1
  if "${YQ}" -N 'select(.kind == "GCPBackendPolicy") | .spec.default.timeoutSec' "${gke_timeout_output}" | grep -qv '^2400$'; then
    echo "GCPBackendPolicy timeoutSec override missed policies (haMode=${pb})"
    exit 1
  fi
done

echo "Verifying Envoy preserveExternalRequestId..."
for preserve in false true; do
  envoy_request_id_output="${TEMP_DIR}/llm-d-router-standalone-envoy-request-id-${preserve}.yaml"
  ${HELM} template ${SCRIPT_ROOT}/config/charts/llm-d-router-standalone --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.proxy.preserveExternalRequestId=${preserve} > "${envoy_request_id_output}" || exit 1
  got=$(${YQ} 'select(.kind == "ConfigMap" and (.data | has("envoy.yaml"))) | .data."envoy.yaml"' "${envoy_request_id_output}" | ${YQ} -o=json -I=0 '.static_resources.listeners[] | select(.name == "vllm") | .filter_chains[0].filters[0].typed_config | {"preserve_external_request_id": .preserve_external_request_id, "pack_trace_reason": .request_id_extension.typed_config.pack_trace_reason}')
  want='{"preserve_external_request_id":null,"pack_trace_reason":null}'
  if [ "${preserve}" = true ]; then want='{"preserve_external_request_id":true,"pack_trace_reason":false}'; fi
  if [ "${got}" != "${want}" ]; then
    echo "Envoy request ID settings (preserveExternalRequestId=${preserve}): got ${got}, want ${want}"
    exit 1
  fi
done

echo "Verifying standalone Envoy access log formats..."
if ! "${YQ}" -e '
  select(.kind == "ConfigMap" and (.data | has("envoy.yaml")))
  | .data."envoy.yaml" | from_yaml
  | .static_resources.listeners[] | select(.name == "vllm")
  | .access_log[0].typed_config.log_format as $listener
  | (.filter_chains[].filters[] | select(.name == "envoy.filters.network.http_connection_manager")
     | .typed_config.access_log[0].typed_config.log_format) as $http
  | ($listener.json_format | sort_keys(..) | to_json) as $fields_json
  | select(
      $listener.omit_empty_values == true and $http.omit_empty_values == true
      and $fields_json == ($http.json_format | sort_keys(..) | to_json)
      and ($fields_json | contains("...") | not)
      and $listener.json_format.status == "%RESPONSE_CODE%"
      and $listener.json_format.details == "%RESPONSE_CODE_DETAILS%"
      and $listener.json_format.cluster == "%UPSTREAM_CLUSTER%"
    )
' "${envoy_default_output}" >/dev/null; then
  echo "Expected matching Envoy JSON access log fields and omit_empty_values on both logs" >&2
  exit 1
fi

echo "Verifying llm-d-router-standalone as two aliased dependencies of one umbrella chart..."
umbrella_dir="${TEMP_DIR}/umbrella"
mkdir -p "${umbrella_dir}"
standalone_chart_dir="$(cd "${SCRIPT_ROOT}/config/charts/llm-d-router-standalone" && pwd)"
cat > "${umbrella_dir}/Chart.yaml" <<UMBRELLA
apiVersion: v2
name: umbrella
version: 0.0.0
dependencies:
  - name: llm-d-router-standalone
    alias: router-qwen
    version: 0.0.0
    repository: file://${standalone_chart_dir}
  - name: llm-d-router-standalone
    alias: router-gemma
    version: 0.0.0
    repository: file://${standalone_chart_dir}
UMBRELLA
cat > "${umbrella_dir}/values.yaml" <<'UMBRELLA'
router-qwen:
  router:
    fullnameOverride: qwen
    inferencePool:
      create: false
    modelServers:
      matchLabels:
        app: qwen
router-gemma:
  router:
    fullnameOverride: gemma
    inferencePool:
      create: false
    modelServers:
      matchLabels:
        app: gemma
UMBRELLA
${HELM} dependency update "${umbrella_dir}" >/dev/null || { echo "Helm dependency update failed for the umbrella chart"; exit 1; }
umbrella_output_dir="${SCRIPT_ROOT}/bin/llm-d-router-standalone-umbrella-aliases"
rm -rf "${umbrella_output_dir}"
${HELM} template umbrella "${umbrella_dir}" --namespace umbrella-ns --output-dir="${umbrella_output_dir}" >/dev/null || { echo "Helm template failed for the umbrella chart"; exit 1; }
${KUBECTL_VALIDATE} "${umbrella_output_dir}" --local-crds "${TEMP_DIR}" || { echo "Kubectl validation failed for the umbrella chart"; exit 1; }
# kubectl-validate has no ServiceMonitor schema, so monitoring is enabled only in this unvalidated render.
umbrella_render="${TEMP_DIR}/umbrella-render.yaml"
${HELM} template umbrella "${umbrella_dir}" --namespace umbrella-ns --set router-qwen.router.monitoring.prometheus.enabled=true --set router-gemma.router.monitoring.prometheus.enabled=true > "${umbrella_render}" || { echo "Helm template failed for the umbrella chart with monitoring"; exit 1; }
umbrella_duplicates=$(${YQ} -N 'select(.kind) | .kind + "/" + .metadata.name' "${umbrella_render}" | sort | uniq -d)
if [ -n "${umbrella_duplicates}" ]; then
  echo "Umbrella chart rendered duplicate resources:"
  echo "${umbrella_duplicates}"
  exit 1
fi
for base in qwen gemma; do
  proxy_container=$(${YQ} -N "select(.kind == \"Deployment\" and .metadata.name == \"${base}-epp\") | .spec.template.spec.containers[] | select(.name == \"envoy-proxy\") | (.args | length | tostring) + \":\" + (.ports | length | tostring)" "${umbrella_render}")
  case "${proxy_container}" in
    ""|0:*|*:0) echo "Umbrella instance ${base}: Deployment ${base}-epp has no envoy-proxy container with args and ports (got '${proxy_container}')"; exit 1 ;;
  esac
  for resource in "ConfigMap/${base}-envoy" "Service/${base}-epp-model-servers" "Secret/${base}-metrics-reader-secret"; do
    if ! ${YQ} -N 'select(.kind) | .kind + "/" + .metadata.name' "${umbrella_render}" | grep -qx -- "${resource}"; then
      echo "Umbrella instance ${base}: ${resource} not rendered"
      exit 1
    fi
  done
done

echo "Verifying llm-d-router-standalone keeps its proxy presets when published under a suffixed name..."
suffixed_chart_dir="${TEMP_DIR}/suffixed/llm-d-router-standalone"
mkdir -p "$(dirname "${suffixed_chart_dir}")"
cp -r "${SCRIPT_ROOT}/config/charts/llm-d-router-standalone" "${suffixed_chart_dir}"
${YQ} -i '.name = .name + "-dev"' "${suffixed_chart_dir}/Chart.yaml"
suffixed_render="${TEMP_DIR}/suffixed-render.yaml"
${HELM} template suffixed "${suffixed_chart_dir}" --namespace suffixed-ns --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false > "${suffixed_render}" || { echo "Helm template failed for the suffixed chart"; exit 1; }
if ! arg_rendered "${suffixed_render}" --concurrency 8; then
  echo "Suffixed chart did not render the Envoy preset args"
  exit 1
fi
for resource in "ConfigMap/suffixed-envoy" "Service/suffixed-epp-model-servers"; do
  if ! ${YQ} -N 'select(.kind) | .kind + "/" + .metadata.name' "${suffixed_render}" | grep -qx -- "${resource}"; then
    echo "Suffixed chart: ${resource} not rendered"
    exit 1
  fi
done

echo "Verifying a whitespace-only router.fullnameOverride falls back to the release name..."
blank_override_render="${TEMP_DIR}/blank-override-render.yaml"
${HELM} template blank ${SCRIPT_ROOT}/config/charts/llm-d-router-standalone --set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false --set-string 'router.fullnameOverride= ' > "${blank_override_render}" || { echo "Helm template failed with a whitespace-only fullnameOverride"; exit 1; }
if ! ${YQ} -N 'select(.kind == "Deployment") | .metadata.name' "${blank_override_render}" | grep -qx -- "blank-epp"; then
  echo "Whitespace-only router.fullnameOverride did not fall back to the release name"
  exit 1
fi

echo "Verifying the configured EPP ext_proc port across chart modes..."
for mode in gateway envoy-sidecar envoy-service envoy-priority agentgateway legacy-flag; do
  chart=llm-d-router-standalone
  port=9102
  args=(--set router.epp.extProcPort=9102)
  case "${mode}" in
    gateway)
      chart=llm-d-router-gateway
      ;;
    envoy-service)
      args+=(--set router.proxy.mode=service)
      ;;
    envoy-priority)
      args+=(--set router.proxy.mode=service --set router.epp.haMode=priority-routing)
      ;;
    agentgateway)
      args+=(--set router.proxy.proxyType=agentgateway)
      ;;
    legacy-flag)
      port=9202
      args+=(--set router.epp.flags.grpc-port=9202)
      ;;
  esac
  if [ "${chart}" = llm-d-router-standalone ]; then
    args+=(--set router.inferencePool.create=false)
  fi
  ext_proc_render_output="${TEMP_DIR}/ext-proc-port-${mode}.yaml"
  "${HELM}" template "${SCRIPT_ROOT}/config/charts/${chart}" \
    --set router.modelServers.matchLabels.app=llm-instance-gateway \
    "${args[@]}" > "${ext_proc_render_output}" || exit 1

  if [ "$(grep -c -- '--grpc-port=' "${ext_proc_render_output}")" != 1 ] ||
     ! grep -q -- "--grpc-port=${port}" "${ext_proc_render_output}" ||
     ! grep -q -- "containerPort: ${port}$" "${ext_proc_render_output}" ||
     ! grep -q -- "port: ${port}$" "${ext_proc_render_output}"; then
    echo "${mode}: expected the EPP argument, container port and Service port to agree on ${port}"
    exit 1
  fi

  if [ "${mode}" = gateway ]; then
    expected="number: ${port}$"
  elif [ "${mode}" = agentgateway ]; then
    expected="host: .*:${port}\"$"
  else
    expected="port_value: ${port}$"
  fi
  if ! grep -q -- "${expected}" "${ext_proc_render_output}"; then
    echo "${mode}: expected the ext_proc client to use port ${port}"
    exit 1
  fi
done

echo "Verifying EPP config reload across chart upgrades..."
reload_config='{
  "apiVersion": "llm-d.ai/v1",
  "kind": "EndpointPickerConfig",
  "plugins": [
    {"type": "prefix-cache-scorer"},
    {"type": "metrics-data-source", "parameters": {"path": "/metrics"}}
  ],
  "schedulingProfiles": [
    {"name": "default", "plugins": [{"pluginRef": "prefix-cache-scorer", "weight": 1}]}
  ]
}'
reload_file_expr='select(.kind == "ConfigMap" and .metadata.name == "reload-epp") | .data."default-plugins.yaml"'
reload_config_expr="${reload_file_expr} | from_yaml"
reload_pod_template() {
  "${YQ}" -e -N '
    select(.metadata.name == "reload-epp" and (.kind == "Deployment" or .kind == "StatefulSet"))
    | .spec.template
    | select((.metadata.annotations."checksum/config" // "") != "")
  ' "$1" || { echo "$1: expected an EPP pod template with a config checksum" >&2; return 1; }
}

reload_startup_revision() {
  local manifest=$1 revision header
  revision=$(reload_pod_template "$manifest" | "${YQ}" -er '
    .spec.containers[] | select(.name == "epp") | .env[]
    | select(.name == "EPP_STARTUP_CONFIG_REVISION") | .value
  ') || return 1
  header=$("${YQ}" -er "${reload_file_expr}"' | split("\n") | .[0]' "$manifest") || return 1
  if [[ ! "$revision" =~ ^[0-9a-f]{64}$ || "$header" != "# llm-d-startup-config-revision: $revision" ]]; then
    echo "$manifest: expected the mounted config to carry the pod's startup revision" >&2
    return 1
  fi
  printf '%s\n' "$revision"
}

for chart in llm-d-router-gateway llm-d-router-standalone; do
  reload_args=(
    --set router.modelServers.matchLabels.app=test-app
    --set-json "router.epp.pluginsConfig=${reload_config}"
  )
  reload_base="${TEMP_DIR}/${chart}-reload-base.yaml"
  reload_weight="${TEMP_DIR}/${chart}-reload-weight.yaml"
  reload_static="${TEMP_DIR}/${chart}-reload-static.yaml"
  reload_name="${TEMP_DIR}/${chart}-reload-name.yaml"
  reload_chart="${SCRIPT_ROOT}/config/charts/${chart}"
  reload_weight_arg='router.epp.pluginsConfig.schedulingProfiles[0].plugins[0].weight=2'

  "${HELM}" template reload "${reload_chart}" "${reload_args[@]}" > "${reload_base}" || exit 1
  "${HELM}" template reload "${reload_chart}" "${reload_args[@]}" --set "${reload_weight_arg}" > "${reload_weight}" || exit 1
  reload_template=$(reload_pod_template "${reload_base}") || exit 1
  reload_weight_template=$(reload_pod_template "${reload_weight}") || exit 1
  if grep -Eq -- '--watch-config-file|EPP_STARTUP_CONFIG_REVISION' <<< "${reload_template}" ||
     [ "${reload_template}" = "${reload_weight_template}" ]; then
    echo "${chart}: config reload must be disabled by default and profile edits must roll EPP"
    exit 1
  fi

  reload_args+=(--set router.epp.watchConfigFile=true)
  "${HELM}" template reload "${reload_chart}" "${reload_args[@]}" > "${reload_base}" || exit 1
  "${HELM}" template reload "${reload_chart}" "${reload_args[@]}" --set "${reload_weight_arg}" > "${reload_weight}" || exit 1
  "${HELM}" template reload "${reload_chart}" "${reload_args[@]}" \
    --set 'router.epp.pluginsConfig.plugins[1].parameters.path=/alternate-metrics' > "${reload_static}" || exit 1
  "${HELM}" template reload "${reload_chart}" "${reload_args[@]}" \
    --set 'router.epp.pluginsConfig.schedulingProfiles[0].name=renamed' > "${reload_name}" || exit 1

  reload_template=$(reload_pod_template "${reload_base}") || exit 1
  reload_weight_template=$(reload_pod_template "${reload_weight}") || exit 1
  reload_revision=$(reload_startup_revision "${reload_base}") || exit 1
  reload_weight_revision=$(reload_startup_revision "${reload_weight}") || exit 1
  if ! grep -q -- '--watch-config-file=true' <<< "${reload_template}"; then
    echo "${chart}: the reload value must enable the EPP watcher"
    exit 1
  fi
  if [ "${reload_template}" != "${reload_weight_template}" ] ||
     [ "${reload_revision}" != "${reload_weight_revision}" ] ||
     ! "${YQ}" -e "${reload_config_expr}"' | .schedulingProfiles[0].plugins[0].weight == 2' "${reload_weight}" >/dev/null; then
    echo "${chart}: a profile edit must update the mounted config without changing the EPP pod template"
    exit 1
  fi
  for changed_config in "${reload_static}" "${reload_name}"; do
    changed_template=$(reload_pod_template "${changed_config}") || exit 1
    changed_revision=$(reload_startup_revision "${changed_config}") || exit 1
    if [ "${reload_template}" = "${changed_template}" ] ||
       [ "${reload_revision}" = "${changed_revision}" ]; then
      echo "${chart}: startup-only changes must roll EPP"
      exit 1
    fi
  done
  if ! "${YQ}" -e "${reload_config_expr}"' | .plugins[1].parameters.path == "/alternate-metrics"' "${reload_static}" >/dev/null ||
     ! "${YQ}" -e "${reload_config_expr}"' | .schedulingProfiles[0].name == "renamed"' "${reload_name}" >/dev/null; then
    echo "${chart}: startup-only changes must appear in the mounted config"
    exit 1
  fi

  reload_rewritten="${TEMP_DIR}/${chart}-reload-rewritten.yaml"
  "${HELM}" template reload "${reload_chart}" "${reload_args[@]}" \
    --set router.epp.sharedPlugins.shared-filter.type=label-selector-filter \
    --set router.epp.haMode=all-active \
    --set router.epp.crossReplica.enabled=true --set router.epp.crossReplica.type=redis \
    --set router.epp.crossReplica.redis.address=redis.example:6379 > "${reload_rewritten}" || exit 1
  reload_startup_revision "${reload_rewritten}" >/dev/null || exit 1
  if ! "${YQ}" -e "${reload_config_expr}"' | .plugins[] | select(.name == "shared-filter")' "${reload_rewritten}" >/dev/null ||
     ! "${YQ}" -e "${reload_config_expr}"' | .dataLayer.crossReplica.syncerPluginRef == "redis-syncer"' "${reload_rewritten}" >/dev/null; then
    echo "${chart}: the pinned config must include shared plugins and cross-replica settings"
    exit 1
  fi

  for override in config-file=/config/other.yaml config-text=inline; do
    expect_reject "${chart}" 'remove the config-file and config-text flag overrides' \
      "${reload_args[@]}" --set "router.epp.flags.${override}"
  done
  expect_reject "${chart}" 'router.epp.flags.watch-config-file conflicts with router.epp.watchConfigFile' \
    "${reload_args[@]}" --set router.epp.flags.watch-config-file=false

  for env_source in epp latency-predictor latency-predictor-padded-name; do
    case "${env_source}" in
      epp)
        revision_override=(--set-json 'router.epp.env=[{"name":"EPP_STARTUP_CONFIG_REVISION","value":"override"}]')
        ;;
      latency-predictor)
        revision_override=(--set router.latencyPredictor.enabled=true
          --set-string router.latencyPredictor.eppEnv.EPP_STARTUP_CONFIG_REVISION=override)
        ;;
      latency-predictor-padded-name)
        revision_override=(--set router.latencyPredictor.enabled=true
          --set-json 'router.latencyPredictor.eppEnv={"EPP_STARTUP_CONFIG_REVISION ":"override"}')
        ;;
    esac
    revision_error="${TEMP_DIR}/${chart}-reload-revision-error.log"
    if "${HELM}" template reload "${reload_chart}" "${reload_args[@]}" "${revision_override[@]}" >/dev/null 2>"${revision_error}" ||
       ! grep -Fq 'EPP_STARTUP_CONFIG_REVISION is reserved' "${revision_error}"; then
      echo "${chart}: watchConfigFile must reject an overridden startup revision from ${env_source}"
      cat "${revision_error}" >&2
      exit 1
    fi
  done

  "${HELM}" template reload "${reload_chart}" --set router.modelServers.matchLabels.app=test-app \
    --set router.epp.watchConfigFile=true > "${reload_base}" || exit 1
  reload_template=$(reload_pod_template "${reload_base}") || exit 1
  reload_startup_revision "${reload_base}" >/dev/null || exit 1
  if ! grep -q -- '--watch-config-file=true' <<< "${reload_template}"; then
    echo "${chart}: watchConfigFile must support the bundled config"
    exit 1
  fi
  expect_reject "${chart}" 'router.epp.watchConfigFile requires a bundled config' \
    --set router.modelServers.matchLabels.app=test-app \
    --set router.epp.watchConfigFile=true --set router.epp.pluginsConfigFile=raw.yaml \
    --set-json 'router.epp.pluginsCustomConfig={"raw.yaml":"apiVersion: llm-d.ai/v1"}'
done

reload_chart="${SCRIPT_ROOT}/config/charts/llm-d-router-standalone"
reload_proxy_args=(--set router.modelServers.matchLabels.app=test-app --set router.epp.watchConfigFile=true)
reload_proxy_before="${TEMP_DIR}/standalone-reload-proxy-before.yaml"
reload_proxy_after="${TEMP_DIR}/standalone-reload-proxy-after.yaml"
"${HELM}" template reload "${reload_chart}" "${reload_proxy_args[@]}" \
  --set-string router.proxy.configMap.data.test-value=before > "${reload_proxy_before}" || exit 1
"${HELM}" template reload "${reload_chart}" "${reload_proxy_args[@]}" \
  --set-string router.proxy.configMap.data.test-value=after > "${reload_proxy_after}" || exit 1
reload_proxy_revision_before=$(reload_startup_revision "${reload_proxy_before}") || exit 1
reload_proxy_revision_after=$(reload_startup_revision "${reload_proxy_after}") || exit 1
if [ "${reload_proxy_revision_before}" != "${reload_proxy_revision_after}" ]; then
  echo "llm-d-router-standalone: a proxy ConfigMap edit must preserve the EPP startup revision"
  exit 1
fi
reload_checksum_before=$(reload_pod_template "${reload_proxy_before}" | "${YQ}" -er '.metadata.annotations."checksum/config"') || exit 1
reload_checksum_after=$(reload_pod_template "${reload_proxy_after}" | "${YQ}" -er '.metadata.annotations."checksum/config"') || exit 1
if [ "${reload_checksum_before}" = "${reload_checksum_after}" ]; then
  echo "llm-d-router-standalone: a proxy ConfigMap edit must still change the pod rollout checksum"
  exit 1
fi

echo "Verifying HA reference recipes in config/charts/examples/ha..."
ha_recipes_dir="${SCRIPT_ROOT}/config/charts/examples/ha"
declare -A ha_recipe_charts=(
  ["mode1-hot-standby-priority-routing.yaml"]="llm-d-router-standalone"
  ["mode1-hot-standby-leader-elected.yaml"]="llm-d-router-gateway llm-d-router-standalone"
  ["mode2-hot-standby-p2p.yaml"]="llm-d-router-standalone"
  ["mode2-hot-standby-leader-elected-p2p.yaml"]="llm-d-router-gateway llm-d-router-standalone"
  ["mode2-hot-standby-redis.yaml"]="llm-d-router-standalone"
  ["mode2-hot-standby-gke-preferred-backends-p2p.yaml"]="llm-d-router-gateway"
  ["mode3-active-active-p2p.yaml"]="llm-d-router-standalone"
  ["mode3-active-active-redis.yaml"]="llm-d-router-standalone"
)
for recipe_path in "${ha_recipes_dir}"/*.yaml; do
  recipe="$(basename "${recipe_path}")"
  if [ -z "${ha_recipe_charts[${recipe}]+x}" ]; then
    echo "HA recipe ${recipe} is not registered in hack/verify-helm.sh"
    exit 1
  fi
done
for recipe in "${!ha_recipe_charts[@]}"; do
  recipe_path="${ha_recipes_dir}/${recipe}"
  if [ ! -f "${recipe_path}" ]; then
    echo "Registered HA recipe ${recipe_path} does not exist"
    exit 1
  fi
  for chart in ${ha_recipe_charts[${recipe}]}; do
    recipe_key="${recipe%.yaml}"
    recipe_output_dir="${TEMP_DIR}/ha-recipe-${chart}-${recipe_key}"
    extra_args=()
    if [ "${chart}" = "llm-d-router-standalone" ] && [[ "${recipe}" == *leader-elected* ]]; then
      extra_args=(--set router.inferencePool.create=false)
    fi
    echo "Validating HA recipe ${recipe} against ${chart}..."
    "${HELM}" template my-router "${SCRIPT_ROOT}/config/charts/${chart}" \
      -f "${recipe_path}" "${extra_args[@]}" \
      --output-dir="${recipe_output_dir}" >/dev/null || {
      echo "Helm template failed for HA recipe ${recipe} on ${chart}"
      exit 1
    }
    if [ "${recipe}" = "mode2-hot-standby-gke-preferred-backends-p2p.yaml" ]; then
      # gke-gateway-api v1.4.0 omits balancingMode and capacityScalerPercent from GCPBackendPolicy;
      # validate all other resources (including HealthCheckPolicy) with kubectl-validate and verify
      # the rendered GCPBackendPolicy tiers via yq.
      gke_yaml="${recipe_output_dir}/${chart}/templates/gke.yaml"
      gke_hc_yaml="${TEMP_DIR}/ha-recipe-${chart}-${recipe_key}-hc.yaml"
      "${YQ}" 'select(.kind == "HealthCheckPolicy")' "${gke_yaml}" > "${gke_hc_yaml}"
      gke_prefs=$("${YQ}" -N 'select(.kind == "GCPBackendPolicy") | .spec.default.backendPreference' "${gke_yaml}" | sort | tr '\n' ' ')
      if [ "${gke_prefs}" != "DEFAULT PREFERRED " ]; then
        echo "Expected PREFERRED and DEFAULT GCPBackendPolicy resources for HA recipe ${recipe}, got: ${gke_prefs}"
        exit 1
      fi
      "${KUBECTL_VALIDATE}" \
        "${recipe_output_dir}/${chart}/templates/epp.yaml" \
        "${recipe_output_dir}/${chart}/templates/rbac.yaml" \
        "${gke_hc_yaml}" \
        --local-crds "${TEMP_DIR}" || {
        echo "Kubectl validation failed for HA recipe ${recipe} on ${chart}"
        exit 1
      }
    else
      "${KUBECTL_VALIDATE}" "${recipe_output_dir}" --local-crds "${TEMP_DIR}" || {
        echo "Kubectl validation failed for HA recipe ${recipe} on ${chart}"
        exit 1
      }
    fi
  done
done
echo "HA reference recipes validation passed."

echo "Verifying the configured EPP metrics port across chart modes..."
metrics_null_base="${TEMP_DIR}/epp-metrics-port-null-base.yaml"
metrics_null_overlay="${TEMP_DIR}/epp-metrics-port-null-overlay.yaml"
cat > "${metrics_null_base}" <<'EOF'
router:
  metricsPort: 9190
  epp:
    flags:
      metrics-port: 9290
EOF
cat > "${metrics_null_overlay}" <<'EOF'
router:
  epp:
    flags:
      metrics-port: null
EOF

for mode in gateway standalone gke-preferred-backends flag-only flag-override flag-override-default flag-trimmed flag-leading-zero flag-null-fallback flag-empty-fallback; do
  chart=llm-d-router-standalone
  port=9190
  min_services=1
  args=(--set router.metricsPort=9190)
  case "${mode}" in
    gateway)
      chart=llm-d-router-gateway
      ;;
    gke-preferred-backends)
      chart=llm-d-router-gateway
      min_services=2
      args+=(--set provider.name=gke --set router.epp.haMode=gke-preferred-backends)
      ;;
    flag-only)
      port=9290
      args=(--set router.epp.flags.metrics-port=9290)
      ;;
    flag-override)
      port=9290
      args+=(--set router.epp.flags.metrics-port=9290)
      ;;
    flag-override-default)
      port=9090
      args+=(--set router.epp.flags.metrics-port=9090)
      ;;
    flag-trimmed)
      port=9290
      args=(--set-string 'router.epp.flags.metrics-port= 9290 ')
      ;;
    flag-leading-zero)
      port=9290
      args+=(--set-string router.epp.flags.metrics-port=09290)
      ;;
    flag-null-fallback)
      args=(-f "${metrics_null_base}" -f "${metrics_null_overlay}")
      ;;
    flag-empty-fallback)
      args+=(--set-string router.epp.flags.metrics-port=)
      ;;
  esac
  if [ "${chart}" = llm-d-router-standalone ]; then
    args+=(--set router.inferencePool.create=false)
  fi
  metrics_port_render_output="${TEMP_DIR}/epp-metrics-port-${mode}.yaml"
  "${HELM}" template "${SCRIPT_ROOT}/config/charts/${chart}" \
    --set router.modelServers.matchLabels.app=llm-instance-gateway \
    "${args[@]}" > "${metrics_port_render_output}" || exit 1

  metrics_args="$(${YQ} -N 'select(.kind == "Deployment" or .kind == "StatefulSet") | .spec.template.spec.containers[] | select(.name == "epp") | .args[] | select(test("^--metrics-port="))' "${metrics_port_render_output}")"
  container_port="$(${YQ} -N 'select(.kind == "Deployment" or .kind == "StatefulSet") | .spec.template.spec.containers[] | select(.name == "epp") | .ports[] | select(.name == "metrics") | .containerPort' "${metrics_port_render_output}")"
  service_ports="$(${YQ} -N 'select(.kind == "Service") | .spec.ports[] | select(.name == "http-metrics") | .port' "${metrics_port_render_output}")"
  service_count="$(printf '%s\n' "${service_ports}" | sed '/^$/d' | wc -l)"
  if [ "${metrics_args}" != "--metrics-port=${port}" ] ||
     [ "${container_port}" != "${port}" ] ||
     [ "${service_count}" -lt "${min_services}" ] ||
     printf '%s\n' "${service_ports}" | grep -qv "^${port}$"; then
    echo "${mode}: expected the EPP argument, container port and Service port to agree on ${port}"
    exit 1
  fi
done

for default_mode in unset explicit-9090; do
  default_args=(--set router.modelServers.matchLabels.app=llm-instance-gateway --set router.inferencePool.create=false)
  if [ "${default_mode}" = explicit-9090 ]; then
    default_args+=(--set router.metricsPort=9090)
  fi
  default_render_output="${TEMP_DIR}/epp-metrics-port-default-${default_mode}.yaml"
  "${HELM}" template "${SCRIPT_ROOT}/config/charts/llm-d-router-standalone" "${default_args[@]}" > "${default_render_output}" || exit 1
  metrics_args="$(${YQ} -N 'select(.kind == "Deployment" or .kind == "StatefulSet") | .spec.template.spec.containers[] | select(.name == "epp") | .args[] | select(test("^--metrics-port="))' "${default_render_output}")"
  container_port="$(${YQ} -N 'select(.kind == "Deployment" or .kind == "StatefulSet") | .spec.template.spec.containers[] | select(.name == "epp") | .ports[] | select(.name == "metrics") | .containerPort' "${default_render_output}")"
  service_ports="$(${YQ} -N 'select(.kind == "Service") | .spec.ports[] | select(.name == "http-metrics") | .port' "${default_render_output}")"
  if [ -n "${metrics_args}" ] || [ "${container_port}" != "9090" ] || [ "${service_ports}" != "9090" ]; then
    echo "${default_mode}: expected default metrics port 9090 with no explicit --metrics-port arg"
    exit 1
  fi
done

# Each case is <helm value>|<expected error>.
for invalid_case in \
  "router.metricsPort=0|router.metricsPort must be between 1 and 65535" \
  "router.epp.flags.metrics-port=0|router.epp.flags.metrics-port must be between 1 and 65535" \
  "router.metricsPort=65536|router.metricsPort must be between 1 and 65535" \
  "router.epp.flags.metrics-port=abc|router.epp.flags.metrics-port must be numeric"; do
  expect_reject llm-d-router-standalone "${invalid_case#*|}" \
    --set router.modelServers.matchLabels.app=llm-instance-gateway \
    --set router.inferencePool.create=false \
    --set "${invalid_case%%|*}"
done

echo "Verifying router.proxy reaches no workload outside the standalone chart..."
# The proxy is rendered only by llm-d-router-standalone, so the shared helper resolves to
# a disabled proxy elsewhere. The probe reads the resolved value, because every reader
# checks enabled first and would keep an unresolved proxy out of the render until a reader
# without that check is added.
for proxy_chart in llm-d-router-gateway llm-d-router-linked; do
  proxy_args=(--set router.modelServers.matchLabels.app=x)
  if [ "${proxy_chart}" == "llm-d-router-linked" ]; then
    # Its dependency is not built until the linked section below.
    ${HELM} dependency ${DEP_CMD} "${SCRIPT_ROOT}/config/charts/${proxy_chart}" > /dev/null || exit 1
    # The linked chart rejects router.epp.haMode: every replica of the router is active.
    proxy_args+=(--set router.linked.image.registry=ghcr.io/llm-d --set router.linked.image.repository=router --set router.linked.image.tag=dev)
    # It takes every router.proxy key but enabled, so the probe can carry real settings.
    proxy_probe_cases=("--set router.proxy.mode=service" "--set router.proxy.replicas=5" "--set router.proxy.failOpen=false")
  else
    # all-active is where an unresolved proxy added an endpoint-discovery Service.
    proxy_args+=(--set router.epp.haMode=all-active)
    proxy_probe_cases=("--set router.proxy=null" "--set router.proxy.enabled=false --set router.proxy.mode=")
  fi
  proxy_probe="${TEMP_DIR}/${proxy_chart}-proxy-probe"
  rm -rf "${proxy_probe}"
  cp -R "${SCRIPT_ROOT}/config/charts/${proxy_chart}" "${proxy_probe}"
  cat > "${proxy_probe}/templates/test-proxy.yaml" <<'PROBE'
apiVersion: v1
kind: ConfigMap
metadata:
  name: test-proxy
data:
  proxy: {{ include "llm-d-router.proxy" . | quote }}
PROBE
  for proxy_case in "" "${proxy_probe_cases[@]}"; do
    # shellcheck disable=SC2086 # each case is a list of helm flags.
    proxy_render=$("${HELM}" template proxy-isolation "${proxy_probe}" --show-only templates/test-proxy.yaml \
      "${proxy_args[@]}" ${proxy_case}) || exit 1
    proxy_resolved=$("${YQ}" -r '.data.proxy' <<<"${proxy_render}")
    if [ "${proxy_resolved}" != "enabled: false" ]; then
      echo "llm-d-router.proxy of the ${proxy_chart} chart resolved to '${proxy_resolved}' for '${proxy_case}', want 'enabled: false'"
      exit 1
    fi
  done
  proxy_plain=$("${HELM}" template proxy-isolation "${SCRIPT_ROOT}/config/charts/${proxy_chart}" "${proxy_args[@]}") || exit 1
  for proxy_case in "--set router.proxy=null" "--set router.proxy.enabled=false --set router.proxy.mode="; do
    # shellcheck disable=SC2086 # each case is a list of helm flags.
    proxy_set=$("${HELM}" template proxy-isolation "${SCRIPT_ROOT}/config/charts/${proxy_chart}" "${proxy_args[@]}" ${proxy_case}) || exit 1
    if [ "${proxy_plain}" != "${proxy_set}" ]; then
      echo "router.proxy changed the ${proxy_chart} render for ${proxy_case}:"
      diff <(echo "${proxy_plain}") <(echo "${proxy_set}") | head -20
      exit 1
    fi
  done
done
echo "Verifying the llm-d-router-gateway chart rejects router.proxy settings..."
gw_proxy_args=(--set router.modelServers.matchLabels.app=x)
# A value that carries no setting is accepted, so a release that stored one keeps rendering.
"${HELM}" template proxy-reject "${SCRIPT_ROOT}/config/charts/llm-d-router-gateway" "${gw_proxy_args[@]}" > /dev/null || exit 1
for gw_proxy_ok in "router.proxy=null" "router.proxy=" "router.proxy.enabled=null" "router.proxy.enabled=false" \
    "router.proxy.mode=" "router.proxy.priorityRouting.enabled=false" "router.proxy.extraRoutes=null" \
    "router.proxy.priorityRouting.primaryReplicas="; do
  "${HELM}" template proxy-reject "${SCRIPT_ROOT}/config/charts/llm-d-router-gateway" "${gw_proxy_args[@]}" \
    --set "${gw_proxy_ok}" > /dev/null || { echo "The gateway chart rejected ${gw_proxy_ok}, which carries no setting"; exit 1; }
done
# An empty map and an empty list carry no setting either, and no --set flag writes them.
cat > "${TEMP_DIR}/proxy-empty-map.yaml" <<EOF
router:
  proxy: {}
EOF
cat > "${TEMP_DIR}/proxy-empty-list.yaml" <<EOF
router:
  proxy: []
EOF
for gw_proxy_empty in proxy-empty-map proxy-empty-list; do
  "${HELM}" template proxy-reject "${SCRIPT_ROOT}/config/charts/llm-d-router-gateway" "${gw_proxy_args[@]}" \
    -f "${TEMP_DIR}/${gw_proxy_empty}.yaml" > /dev/null || { echo "The gateway chart rejected ${gw_proxy_empty}, which carries no setting"; exit 1; }
done
# Sprig empty reads false and 0 as unset, so a check built on it would drop these in silence.
# Each case is the flag and the value the message carries, which toJson quotes for a string.
for gw_proxy_bad in "router.proxy.enabled=true|true" "router.proxy.enabled=0|0" \
    "router.proxy.mode=service|\"service\"" "router.proxy.replicas=0|0" "router.proxy.replicas=5|5" \
    "router.proxy.failOpen=false|false" "router.proxy.autoscaling.enabled=false|false" \
    "router.proxy.futureKey=true|true"; do
  gw_proxy_flag="${gw_proxy_bad%%|*}"
  expect_reject llm-d-router-gateway \
    "${gw_proxy_flag%%=*}=${gw_proxy_bad##*|} is not supported in the llm-d-router-gateway chart" \
    "${gw_proxy_args[@]}" --set "${gw_proxy_flag}"
done
# A non-map value under the block reports the key rather than a template type error.
expect_reject llm-d-router-gateway 'router.proxy.priorityRouting="abc" is not supported in the llm-d-router-gateway chart' \
  "${gw_proxy_args[@]}" --set-string router.proxy.priorityRouting=abc
# A non-map router.proxy itself reaches the validations of the EPP first, so the check runs ahead of
# them too: without it the render ends on a raw index error.
expect_reject llm-d-router-gateway 'router.proxy=true is not supported in the llm-d-router-gateway chart' \
  "${gw_proxy_args[@]}" --set router.proxy=true
expect_reject llm-d-router-gateway 'router.proxy="abc" is not supported in the llm-d-router-gateway chart' \
  "${gw_proxy_args[@]}" --set-string router.proxy=abc
expect_reject llm-d-router-gateway 'router.proxy=123 is not supported in the llm-d-router-gateway chart' \
  "${gw_proxy_args[@]}" --set router.proxy=123
expect_reject llm-d-router-gateway 'router.proxy is not supported in the llm-d-router-gateway chart' \
  "${gw_proxy_args[@]}" --set 'router.proxy={a}'
# A value file decodes a YAML number as a float and a quoted boolean as a string, which the value in
# the message has to keep: the key is rejected because the chart renders no proxy, not for its type.
cat > "${TEMP_DIR}/proxy-enabled-string.yaml" <<EOF
router:
  proxy:
    enabled: "false"
EOF
expect_reject llm-d-router-gateway 'router.proxy.enabled="false" is not supported in the llm-d-router-gateway chart' \
  "${gw_proxy_args[@]}" -f "${TEMP_DIR}/proxy-enabled-string.yaml"
cat > "${TEMP_DIR}/proxy-replicas.yaml" <<EOF
router:
  proxy:
    replicas: 1000000
EOF
expect_reject llm-d-router-gateway 'router.proxy.replicas=1000000 is not supported in the llm-d-router-gateway chart' \
  "${gw_proxy_args[@]}" -f "${TEMP_DIR}/proxy-replicas.yaml"
# A null renders on a fresh install. Clearing a key that a release already stored needs
# helm upgrade --reset-then-reuse-values, which no render reaches.
expect_reject llm-d-router-gateway 'router.proxy.mode="service" is not supported' "${gw_proxy_args[@]}" --set router.proxy.mode=service
"${HELM}" template proxy-reject "${SCRIPT_ROOT}/config/charts/llm-d-router-gateway" "${gw_proxy_args[@]}" \
  --set router.proxy.mode=null > /dev/null || exit 1
# The priorityRouting migration of router.epp.haMode names a mode, so it has to come first.
expect_reject llm-d-router-gateway 'router.proxy.priorityRouting.enabled=true is not supported in the llm-d-router-gateway chart, which renders no per-standby Services' \
  "${gw_proxy_args[@]}" --set router.proxy.priorityRouting.enabled=true --set router.proxy.mode=service
# That migration also rejects the sizing keys, and removal is its only remedy here: this
# chart takes no value for them, so an explicit 1 is rejected as well.
expect_reject llm-d-router-gateway 'standbyReplicas above 1 is not supported in the llm-d-router-gateway chart, which renders no per-standby Services: remove the keys.' \
  "${gw_proxy_args[@]}" --set router.proxy.priorityRouting.primaryReplicas=2
for gw_sizing_field in primaryReplicas standbyReplicas; do
  for gw_sizing_count in 0 1; do
    expect_reject llm-d-router-gateway \
      "router.proxy.priorityRouting.${gw_sizing_field}=${gw_sizing_count} is not supported in the llm-d-router-gateway chart" \
      "${gw_proxy_args[@]}" --set "router.proxy.priorityRouting.${gw_sizing_field}=${gw_sizing_count}"
    if grep -Fq -- "must be a whole number of at least 1" "${TEMP_DIR}/reject.log"; then
      echo "router.proxy.priorityRouting.${gw_sizing_field}=${gw_sizing_count} asked for a count this chart takes no value for:"
      cat "${TEMP_DIR}/reject.log"
      exit 1
    fi
  done
done

# Only the standalone chart owns router.proxy.podLabels, so only it checks them: in the
# gateway chart the chart-owned label of a proxy it never renders is beside the point.
expect_reject llm-d-router-gateway 'router.proxy.podLabels.llm-d-router-proxy="x" is not supported in the llm-d-router-gateway chart' \
  "${gw_proxy_args[@]}" --set 'router.proxy.podLabels.llm-d-router-proxy=x'
expect_reject llm-d-router-standalone 'router.proxy.podLabels must not set chart-owned label' \
  --set router.modelServers.matchLabels.app=x --set router.proxy.mode=service \
  --set 'router.proxy.podLabels.llm-d-router-proxy=x'

echo "Verifying router.extraServicePorts stay with the workload that answers on them..."
# In service mode the standalone proxy has its own Service, and a per-role EPP runs no
# proxy, so the EPP Service drops the extra ports there. It keeps them in every other case.
extra_ports_args=(--set 'router.extraServicePorts[0].name=http' --set 'router.extraServicePorts[0].port=8081'
  --set 'router.extraServicePorts[0].protocol=TCP' --set 'router.extraServicePorts[0].targetPort=8081')
expect_service_ports() { # want, chart, service, extra helm flags...
  local want="$1" chart="$2" service="$3"
  shift 3
  local render got
  render=$("${HELM}" template extra-ports "${SCRIPT_ROOT}/config/charts/${chart}" \
    --set router.modelServers.matchLabels.app=x "${extra_ports_args[@]}" "$@") || exit 1
  got=$(SERVICE="${service}" "${YQ}" -N \
    'select(.kind == "Service" and .metadata.name == strenv(SERVICE)) | .spec.ports | map(.name) | join(",")' <<<"${render}")
  if [ "${got}" != "${want}" ]; then
    echo "Service ${service} of ${chart} has ports [${got}], want [${want}] for: $*"
    exit 1
  fi
}
expect_service_ports 'grpc-ext-proc,http-metrics,http' llm-d-router-standalone extra-ports-epp
# With no proxy at all nothing moved, so the ports stay where the release put them.
expect_service_ports 'grpc-ext-proc,http-metrics,http' llm-d-router-standalone extra-ports-epp --set router.proxy.enabled=false
expect_service_ports 'grpc-ext-proc,http-metrics' llm-d-router-standalone extra-ports-epp --set router.proxy.mode=service
expect_service_ports 'http' llm-d-router-standalone extra-ports-proxy --set router.proxy.mode=service
# roleRouter disables the proxy and leaves the mode at sidecar, so the mode alone would
# keep a port that no proxy answers on.
for extra_ports_role in prefill decode; do
  expect_service_ports 'grpc-ext-proc,http-metrics' llm-d-router-standalone "extra-ports-${extra_ports_role}-epp" \
    "${coordinator_args[@]}" "${per_role_flags[@]}"
done
expect_service_ports 'grpc-ext-proc,http-metrics,http' llm-d-router-gateway extra-ports-epp
for extra_ports_service in extra-ports-epp extra-ports-epp-backup; do
  expect_service_ports 'grpc-ext-proc,http-metrics,http' llm-d-router-gateway "${extra_ports_service}" \
    --set provider.name=gke --set router.epp.haMode=gke-preferred-backends
done

echo "Verifying the llm-d-router-linked chart..."
linked_chart="llm-d-router-linked"
${HELM} dependency ${DEP_CMD} "${SCRIPT_ROOT}/config/charts/${linked_chart}" || exit 1
linked_args=(--set router.modelServers.matchLabels.app=llm-instance-gateway)
linked_disaggregated_args=("${linked_args[@]}" --set router.linked.mode=disaggregated --set router.epp.flags.allow-experimental-plugins=true)
linked_p2p_args=("${linked_args[@]}" --set router.linked.replicas=3 --set router.epp.crossReplica.enabled=true --set router.epp.crossReplica.type=p2p)
linked_router='select(.kind == "Deployment") | .spec.template.spec.containers[] | select(.name == "router")'

linked_render_dir="${TEMP_DIR}/${linked_chart}"

# Renders the chart into linked_output. Parameters: test key, helm arguments.
render_linked() {
  local key="$1"
  shift
  local output_dir="${linked_render_dir}/${key}"
  "${HELM}" template "${SCRIPT_ROOT}/config/charts/${linked_chart}" "$@" --output-dir="${output_dir}" > /dev/null || exit 1
  linked_output="${output_dir}/${linked_chart}/templates/router.yaml"
}

# Prints the result of a yq expression on a file of a ConfigMap in linked_output. Parameters:
# ConfigMap name, file name, yq expression.
linked_file() {
  "${YQ}" -N "select(.kind == \"ConfigMap\" and .metadata.name == \"$1\") | .data[\"$2\"]" "${linked_output}" | "${YQ}" "$3"
}

linked_router_config() {
  linked_file release-name-router-config router.yaml "$1"
}

linked_epp_config() {
  linked_file release-name-router default-plugins.yaml "$1"
}

expect_linked() {
  local description="$1" got="$2" want="$3"
  if [ "${got}" != "${want}" ]; then
    echo "${linked_chart}: ${description}: got '${got}', want '${want}'"
    exit 1
  fi
}

render_linked passthrough "${linked_args[@]}" --kube-version 1.30.0
expect_linked "passthrough pipeline" "$(linked_router_config '.pipeline | to_entries | map(.key + "=" + (.value | length | tostring)) | join(",")')" "steps=0"
expect_linked "endpoint selection" "$(linked_router_config '.epp.endpoint_selector + " " + (.epp.endpoint_target_ports | join(",")) + " " + .epp.config_file')" "app=llm-instance-gateway 8000 /config/default-plugins.yaml"
expect_linked "server keys" "$(linked_router_config '.server | to_entries | map(.key + "=" + (.value | tostring)) | join(",")')" "listen_addr=:8080,metrics_endpoint_auth=true,metrics_port=9090,secure_serving=true"
expect_linked "kinds without p2p" "$("${YQ}" -N 'select(.kind != null) | .kind' "${linked_output}" | sort -u | paste -sd, -)" "ClusterRole,ClusterRoleBinding,ConfigMap,Deployment,Role,RoleBinding,Service,ServiceAccount"
expect_linked "router security context" "$("${YQ}" -N "${linked_router} | .securityContext | (.allowPrivilegeEscalation | tostring) + \" \" + (.readOnlyRootFilesystem | tostring) + \" \" + (.runAsNonRoot | tostring) + \" \" + (.capabilities.drop | join(\",\"))" "${linked_output}")" "false true true ALL"
expect_linked "default NetworkPolicy" "$("${YQ}" -N 'select(.kind == "NetworkPolicy") | .metadata.name' "${linked_output}")" ""
linked_checksum() {
  "${YQ}" -N 'select(.kind == "Deployment") | .spec.template.metadata.annotations["checksum/config"]' "${linked_output}"
}
linked_passthrough_checksum="$(linked_checksum)"
expect_linked "router container" "$("${YQ}" -N "${linked_router} | .image + \" \" + (.args | join(\" \")) + \" \" + .readinessProbe.httpGet.scheme + .readinessProbe.httpGet.path" "${linked_output}")" "ghcr.io/llm-d/llm-d-router:main --config /etc/router/router.yaml HTTPS/readyz"
expect_linked "default preStop" "$("${YQ}" -N "${linked_router} | .lifecycle.preStop.sleep.seconds" "${linked_output}")" "15"
expect_linked "env without watch and p2p" "$("${YQ}" -N "${linked_router} | .env | map(.name) | join(\",\")" "${linked_output}")" "NAMESPACE,POD_NAME,GOMEMLIMIT"
expect_linked "Service selects the router pods" "$("${YQ}" -N 'select(.kind == "Service") | (.spec.selector | to_entries | map(.key + "=" + .value) | join(",")) + " " + (.spec.ports | map(.name + ":" + (.port | tostring)) | join(","))' "${linked_output}")" "llm-d-router-linked=release-name-router https:8080,http-metrics:9090"

render_linked plaintext "${linked_args[@]}" --set router.linked.secureServing=false --set router.linked.port=8443 --set router.metricsPort=9091 --set router.monitoring.prometheus.auth.enabled=false --set router.tracing.enabled=true --set-json 'router.linked.lifecycle={}' --kube-version 1.30.0
expect_linked "plaintext server keys" "$(linked_router_config '(.server | to_entries | map(.key + "=" + (.value | tostring)) | join(",")) + " tracing=" + (.tracing | tostring)')" "listen_addr=:8443,metrics_endpoint_auth=false,metrics_port=9091,secure_serving=false tracing=true"
expect_linked "no lifecycle and no metrics RBAC" "$("${YQ}" -N "${linked_router} | has(\"lifecycle\")" "${linked_output}") $("${YQ}" -N 'select(.kind == "ClusterRole") | .metadata.name' "${linked_output}")" "false "
if [ "$(linked_checksum)" = "${linked_passthrough_checksum}" ]; then
  echo "${linked_chart}: checksum/config does not change with the router config"
  exit 1
fi
expect_linked "plaintext probe" "$("${YQ}" -N "${linked_router} | .livenessProbe.httpGet | .scheme + \":\" + (.port | tostring)" "${linked_output}")" "HTTP:8443"
expect_linked "tracing service name" "$("${YQ}" -N "${linked_router} | .env[] | select(.name == \"OTEL_SERVICE_NAME\") | .value" "${linked_output}")" "llm-d-router/router"

# An unset value turns the metrics authentication off in the config and in the RBAC together.
render_linked metrics-auth-null "${linked_args[@]}" --set router.monitoring.prometheus.auth.enabled=null --kube-version 1.29.0
expect_linked "metrics authentication for a null value" "$(linked_router_config '.server.metrics_endpoint_auth') $("${YQ}" -N 'select(.kind == "ClusterRole") | .metadata.name' "${linked_output}") $("${YQ}" -N "${linked_router} | has(\"lifecycle\")" "${linked_output}")" "false  false"

render_linked tokenize-once "${linked_args[@]}" --set router.linked.mode=tokenize-once --set router.linked.renderAddress=http://render:8000
expect_linked "tokenize-once pipeline" "$(linked_router_config '.pipeline.kv_connector + " " + (.pipeline.steps | map(.type) | join(",")) + " " + .pipeline.steps[0].params.address + " " + (.pipeline.steps[1].params.forward_prompt_token_ids | tostring)')" "kv-none render,decode http://render:8000 true"
expect_linked "tokenize-once profiles" "$(linked_epp_config '.schedulingProfiles | map(.name) | join(",")')" "default"

render_linked disaggregated "${linked_disaggregated_args[@]}"
expect_linked "disaggregated pipeline" "$(linked_router_config '.pipeline.kv_connector + " " + (.pipeline.steps | map(.type + ":" + (has("params") | tostring)) | join(","))')" "kv-nixl prefill:false,decode:false"
expect_linked "disaggregated profiles" "$(linked_epp_config '(.schedulingProfiles | map(.name) | join(",")) + " " + ([.plugins[] | select(.type == "header-profile-handler")] | length | tostring)')" "prefill,decode 1"
expect_linked "experimental plugins" "$(linked_router_config '(.epp.allow_experimental_plugins | tostring) + " " + (.epp | has("feature_gates") | tostring)')" "true false"

render_linked disaggregated-render "${linked_disaggregated_args[@]}" --set router.linked.renderAddress=http://render:8000
expect_linked "disaggregated pipeline with render" "$(linked_router_config '.pipeline.steps | map(.type + ":" + ((.params.forward_prompt_token_ids // false) | tostring)) | join(",")')" "render:false,prefill:false,decode:false"

# The prefill step rejects forward_prompt_token_ids with the tokens-in format.
render_linked disaggregated-tokens "${linked_disaggregated_args[@]}" --set router.linked.renderAddress=http://render:8000 --set router.linked.config.pipeline.worker_format=tokens
expect_linked "disaggregated pipeline with the tokens-in format" "$(linked_router_config '.pipeline.worker_format + " " + (.pipeline.steps | map(.type + ":" + ((.params.forward_prompt_token_ids // false) | tostring)) | join(","))')" "tokens render:false,prefill:false,decode:false"

render_linked request-handler "${linked_args[@]}" --set 'router.clientHTTPAdditionalPaths[0]=/v1/custom' --set 'router.epp.grpcAllowedMethods[0]=/vllm.Control/GetModelInfo' --set router.epp.bodyFieldsSanitizationPolicy=reject \
  --set 'router.linked.volumes[0].name=certs' --set 'router.linked.volumes[0].secret.secretName=router-certs' --set 'router.linked.volumeMounts[0].name=certs' --set 'router.linked.volumeMounts[0].mountPath=/certs' --set router.modelServers.matchLabels.tier=1
expect_linked "endpoint selector with a number label" "$(linked_router_config '.epp.endpoint_selector')" "app=llm-instance-gateway,tier=1"
expect_linked "front end settings of the requestHandler" "$(linked_router_config '.server | (.http_allowed_paths | join(",")) + " " + (.grpc_allowed_methods | join(",")) + " " + .body_fields_sanitization_policy')" "/v1/custom /vllm.Control/GetModelInfo reject"
expect_linked "volumes" "$("${YQ}" -N 'select(.kind == "Deployment") | .spec.template.spec | (.volumes | map(.name) | join(",")) + " " + (.containers[0].volumeMounts | map(.name + ":" + .mountPath) | join(","))' "${linked_output}")" "config,plugins-config-volume,certs config:/etc/router,plugins-config-volume:/config,certs:/certs"

# A number of a values file is a float64, unlike the int64 of --set.
linked_number_label_values="${TEMP_DIR}/linked-number-label-values.yaml"
cat > "${linked_number_label_values}" <<'EOF'
router:
  modelServers:
    matchLabels:
      build: 20261223
EOF
render_linked number-label "${linked_args[@]}" -f "${linked_number_label_values}"
expect_linked "endpoint selector with a large number label" "$(linked_router_config '.epp.endpoint_selector')" "app=llm-instance-gateway,build=20261223"

render_linked config-override "${linked_disaggregated_args[@]}" --set router.coordinator.roles.encode.enabled=true \
  --set router.linked.config.pipeline.kv_connector=kv-shared-storage --set 'router.linked.config.pipeline.steps[0].type=encode' \
  --set 'router.linked.config.pipeline.steps[1].type=prefill' --set 'router.linked.config.pipeline.steps[2].type=decode' --set router.linked.config.backend.timeout=30s
expect_linked "config override" "$(linked_router_config '.pipeline.kv_connector + " " + (.pipeline.steps | map(.type) | join(",")) + " " + .backend.timeout')" "kv-shared-storage encode,prefill,decode 30s"
expect_linked "encode profile" "$(linked_epp_config '.schedulingProfiles | map(.name) | join(",")')" "encode,prefill,decode"

render_linked p2p "${linked_p2p_args[@]}"
expect_linked "p2p NetworkPolicy" "$("${YQ}" -N 'select(.kind == "NetworkPolicy") | (.spec.podSelector.matchLabels | to_entries | map(.key + "=" + .value) | join(",")) + " " + (.spec.ingress | map((.ports | map(.port | tostring) | join("+")) + "<" + ((.from // []) | map(.podSelector.matchLabels | to_entries | map(.key + "=" + .value) | join(",")) | join("|"))) | join(" "))' "${linked_output}")" "llm-d-router-linked=release-name-router 8080+9090< 9005<llm-d-router-linked=release-name-router"
expect_linked "p2p env and port" "$("${YQ}" -N "${linked_router} | (.env | map(.name) | join(\",\")) + \" \" + (.ports | map(.name + \":\" + (.containerPort | tostring)) | join(\",\"))" "${linked_output}")" "NAMESPACE,POD_NAME,GOMEMLIMIT,POD_IP https:8080,metrics:9090,p2p:9005"
expect_linked "p2p peers" "$(linked_epp_config '(.plugins[] | select(.type == "k8s-peer-discovery") | .parameters.selector) + " " + .dataLayer.crossReplica.syncerPluginRef')" "llm-d-router-linked=release-name-router p2p-syncer"
expect_linked "p2p turns the experimental plugins on" "$(linked_router_config '.epp.allow_experimental_plugins')" "true"

render_linked p2p-extra-ingress "${linked_p2p_args[@]}" --set router.epp.crossReplica.p2p.port=9100 --set 'router.linked.networkPolicy.extraIngress[0].ports[0].port=6060'
expect_linked "NetworkPolicy ports" "$("${YQ}" -N 'select(.kind == "NetworkPolicy") | .spec.ingress | map(.ports | map(.port | tostring) | join("+")) | join(" ")' "${linked_output}")" "8080+9090 9100 6060"

render_linked p2p-no-network-policy "${linked_p2p_args[@]}" --set router.linked.networkPolicy.enabled=false
expect_linked "NetworkPolicy off" "$("${YQ}" -N 'select(.kind == "NetworkPolicy") | .metadata.name' "${linked_output}")" ""

render_linked p2p-null-enabled "${linked_p2p_args[@]}" --set router.linked.networkPolicy.enabled=null
expect_linked "NetworkPolicy for a null enabled value" "$("${YQ}" -N 'select(.kind == "NetworkPolicy") | .metadata.name' "${linked_output}")" "release-name-router"

render_linked p2p-null-network-policy "${linked_p2p_args[@]}" --set router.linked.networkPolicy=null
expect_linked "NetworkPolicy for a null value" "$("${YQ}" -N 'select(.kind == "NetworkPolicy") | .spec.ingress | length' "${linked_output}")" "2"

render_linked security-context-null "${linked_args[@]}" --set router.linked.securityContext=null
expect_linked "router securityContext for a null value" "$("${YQ}" -N "${linked_router} | has(\"securityContext\") | tostring" "${linked_output}")" "false"

render_linked watch "${linked_args[@]}" --set router.epp.watchConfigFile=true --set router.epp.flags.feature-gates=flowControl=true
linked_revision="$("${YQ}" -N "${linked_router} | .env[] | select(.name == \"EPP_STARTUP_CONFIG_REVISION\") | .value" "${linked_output}")"
linked_revision_header="$("${YQ}" -N 'select(.kind == "ConfigMap" and .metadata.name == "release-name-router") | .data["default-plugins.yaml"]' "${linked_output}" | head -n 1)"
if [[ ! "${linked_revision}" =~ ^[0-9a-f]{64}$ ]]; then
  echo "${linked_chart}: EPP_STARTUP_CONFIG_REVISION is '${linked_revision}', want a SHA-256 value"
  exit 1
fi
expect_linked "revision header of the EPP config" "${linked_revision_header}" "# llm-d-startup-config-revision: ${linked_revision}"
expect_linked "watch_config_file and feature gates" "$(linked_router_config '(.epp.watch_config_file | tostring) + " " + (.epp.feature_gates | join(","))')" "true flowControl=true"

linked_screener_values="${TEMP_DIR}/linked-screener-values.yaml"
cat > "${linked_screener_values}" <<'EOF_LINKED_SCREENER'
router:
  epp:
    pluginsConfig:
      apiVersion: llm-d.ai/v1
      kind: EndpointPickerConfig
      plugins:
        - type: disaggregatedset-rollout-screener
          name: unset
          parameters:
            revisionGating:
              mode: disabled
        - type: disaggregatedset-rollout-screener
          name: no-coordination
          parameters:
            revisionGating:
              mode: disabled
              disableCoordination: true
        - type: disaggregatedset-rollout-screener
          name: explicit
          parameters:
            revisionGating:
              mode: disabled
              localCoordination: false
        - type: prefix-cache-scorer
          parameters:
EOF_LINKED_SCREENER
render_linked local-coordination "${linked_args[@]}" -f "${linked_screener_values}"
expect_linked "localCoordination of each screener" "$(linked_epp_config '.plugins | map(select(.type == "disaggregatedset-rollout-screener")) | map(.name + "=" + (.parameters.revisionGating | to_entries | map(.key + ":" + (.value | tostring)) | join("+"))) | join(",")')" "unset=localCoordination:true+mode:disabled,no-coordination=disableCoordination:true+mode:disabled,explicit=localCoordination:false+mode:disabled"

# The router config of this render is the same as in the passthrough render.
if [ "$(linked_checksum)" = "${linked_passthrough_checksum}" ]; then
  echo "${linked_chart}: checksum/config does not change with the EPP config"
  exit 1
fi
for other_chart in llm-d-router-gateway llm-d-router-standalone; do
  expect_linked "${other_chart} does not set localCoordination" "$("${HELM}" template "${SCRIPT_ROOT}/config/charts/${other_chart}" "${linked_args[@]}" -f "${linked_screener_values}" | grep -c 'localCoordination: true')" "0"
done

render_linked custom-request-handler "${linked_args[@]}" -f "${linked_screener_values}" --set 'router.epp.pluginsConfig.requestHandler.httpAllowedPaths[0]=/v1/custom-config'
expect_linked "front end path of a custom EPP config" "$(linked_router_config '.server.http_allowed_paths | join(",")')" "/v1/custom-config"

# One call validates the objects of every render: each call loads the schemas again.
if ! "${KUBECTL_VALIDATE}" "${linked_render_dir}" --local-crds "${TEMP_DIR}"; then
  echo "Kubectl validation failed for the ${linked_chart} chart"
  exit 1
fi

echo "Verifying the llm-d-router-linked chart rejects values that have no effect on cmd/router..."
expect_reject "${linked_chart}" ".Values.router.modelServers.matchLabels is required"
expect_reject "${linked_chart}" ".Values.router.linked.mode must be one of" "${linked_args[@]}" --set router.linked.mode=loopback
expect_reject "${linked_chart}" ".Values.router.linked.port must be an integer from 1 to 65535" "${linked_args[@]}" --set router.linked.port=0
expect_reject "${linked_chart}" ".Values.router.linked.port 9090 collides" "${linked_args[@]}" --set router.linked.port=9090
expect_reject "${linked_chart}" ".Values.router.linked.port 9005 collides" "${linked_p2p_args[@]}" --set router.linked.port=9005
expect_reject "${linked_chart}" ".Values.router.linked.renderAddress is required when .Values.router.linked.mode=tokenize-once" "${linked_args[@]}" --set router.linked.mode=tokenize-once
expect_reject "${linked_chart}" ".Values.router.linked.config.pipeline.steps has a render step without params.address" "${linked_args[@]}" --set router.linked.mode=tokenize-once --set 'router.linked.config.pipeline.steps[0].type=render' --set 'router.linked.config.pipeline.steps[1].type=decode'
expect_reject "${linked_chart}" ".Values.router.linked.mode=passthrough runs no pipeline step" "${linked_args[@]}" --set router.linked.renderAddress=http://render:8000
expect_reject "${linked_chart}" ".Values.router.linked.mode=passthrough runs no pipeline step" "${linked_args[@]}" --set 'router.linked.config.pipeline.steps[0].type=decode'
expect_reject "${linked_chart}" ".Values.router.linked.renderAddress has no effect with router.linked.config.pipeline.steps" "${linked_disaggregated_args[@]}" --set router.linked.renderAddress=http://render:8000 --set 'router.linked.config.pipeline.steps[0].type=decode'
expect_reject "${linked_chart}" ".Values.router.linked.config.pipeline.steps has the step type prefill, which requires .Values.router.linked.mode=disaggregated" "${linked_args[@]}" --set router.linked.mode=tokenize-once --set 'router.linked.config.pipeline.steps[0].type=prefill' --set 'router.linked.config.pipeline.steps[1].type=decode'
expect_reject "${linked_chart}" ".Values.router.linked.mode=disaggregated uses the header-profile-handler plugin" "${linked_args[@]}" --set router.linked.mode=disaggregated
expect_reject "${linked_chart}" ".Values.router.coordinator.roles.prefill.epp is not supported in the llm-d-router-linked chart" "${linked_disaggregated_args[@]}" --set router.coordinator.roles.prefill.epp.replicas=2
expect_reject "${linked_chart}" ".Values.router.epp.flags.v is not supported in the llm-d-router-linked chart" "${linked_args[@]}" --set router.epp.flags.v=4
expect_reject "${linked_chart}" ".Values.router.coordinator.roles.decode must be enabled" "${linked_disaggregated_args[@]}" --set router.coordinator.roles.decode.enabled=false
expect_reject "${linked_chart}" ".Values.router.coordinator.roles.decode must be enabled" "${linked_disaggregated_args[@]}" --set router.coordinator=null
expect_reject "${linked_chart}" ".Values.router.linked.mode=disaggregated has the step type prefill, but .Values.router.coordinator.roles.prefill is not enabled" "${linked_disaggregated_args[@]}" --set router.coordinator.roles.prefill.enabled=false
expect_reject "${linked_chart}" ".Values.router.linked.config.pipeline.steps has the step type encode, which requires .Values.router.linked.mode=disaggregated" "${linked_args[@]}" --set router.linked.mode=tokenize-once --set 'router.linked.config.pipeline.steps[0].type=encode' --set 'router.linked.config.pipeline.steps[1].type=decode'
expect_reject "${linked_chart}" ".Values.router.linked.podAnnotations must not set chart-owned annotation \"checksum/config\"" "${linked_args[@]}" --set 'router.linked.podAnnotations.checksum/config=unchanged'
expect_reject "${linked_chart}" ".Values.router.linked.config.pipeline.steps must be a list" "${linked_args[@]}" --set router.linked.mode=tokenize-once --set router.linked.config.pipeline.steps=false
expect_reject "${linked_chart}" ".Values.router.linked.config.pipeline.steps must be a list" "${linked_args[@]}" --set router.linked.config.pipeline.steps=null
expect_reject "${linked_chart}" ".Values.router.linked.renderAddress must be an http or https URL with a host, got \"render:8000\"" "${linked_args[@]}" --set router.linked.mode=tokenize-once --set router.linked.renderAddress=render:8000
expect_reject "${linked_chart}" ".Values.router.linked.renderAddress must be an http or https URL with a host, got \"http://:8000\"" "${linked_args[@]}" --set router.linked.mode=tokenize-once --set router.linked.renderAddress=http://:8000
expect_reject "${linked_chart}" "invalid port \":bad\" after host" "${linked_args[@]}" --set router.linked.mode=tokenize-once --set router.linked.renderAddress=http://render:bad
expect_reject "${linked_chart}" "params.address of the render step in .Values.router.linked.config.pipeline.steps must be an http or https URL with a host, got \"http://\"" "${linked_args[@]}" --set router.linked.mode=tokenize-once --set 'router.linked.config.pipeline.steps[0].type=render' --set 'router.linked.config.pipeline.steps[0].params.address=http://' --set 'router.linked.config.pipeline.steps[1].type=decode'
expect_reject "${linked_chart}" ".Values.router.linked.env must not set COORDINATOR_SERVER_LISTEN_ADDR: use router.linked.port" "${linked_args[@]}" --set 'router.linked.env[0].name=COORDINATOR_SERVER_LISTEN_ADDR' --set 'router.linked.env[0].value=:8181'
expect_reject "${linked_chart}" ".Values.router.linked.env must not set COORDINATOR_GATEWAY_ADDRESS" "${linked_args[@]}" --set 'router.linked.env[0].name=COORDINATOR_GATEWAY_ADDRESS' --set 'router.linked.env[0].value=http://gw'
expect_reject "${linked_chart}" ".Values.router.epp.pluginsConfigFile must name a file of the chart ConfigMap" "${linked_args[@]}" --set router.epp.pluginsConfigFile=missing.yaml
expect_reject "${linked_chart}" "apply to the built-in EPP configs only" "${linked_args[@]}" -f "${linked_screener_values}" --set 'router.clientHTTPAdditionalPaths[0]=/v1/custom'
expect_reject "${linked_chart}" ".Values.router.linked.podLabels must not set chart-owned label \"llm-d-router-linked\"" "${linked_args[@]}" --set router.linked.podLabels.llm-d-router-linked=x
expect_reject "${linked_chart}" ".Values.router.epp.bodyFieldsSanitizationPolicy must be one of" "${linked_args[@]}" --set router.epp.bodyFieldsSanitizationPolicy=drop
expect_reject "${linked_chart}" ".Values.router.linked.config.pipeline.steps has the step type encode" "${linked_disaggregated_args[@]}" --set 'router.linked.config.pipeline.steps[0].type=encode' --set 'router.linked.config.pipeline.steps[1].type=decode'
expect_reject "${linked_chart}" ".Values.router.linked.mode=disaggregated requires the built-in default-plugins.yaml" "${linked_disaggregated_args[@]}" --set router.epp.pluginsConfigFile=payload-agnostic.yaml
# Each line is a values path that the chart rejects, a --set argument that sets it, and the start of the reason in the message.
while read -r linked_path linked_setting linked_reason; do
  expect_reject "${linked_chart}" ".Values.${linked_path} is not supported in the llm-d-router-linked chart: ${linked_reason}" "${linked_args[@]}" --set "${linked_setting}"
done <<'EOF_LINKED_UNSUPPORTED'
router.inferencePool.create router.inferencePool.create=true cmd/router selects the model server pods
router.inferenceObjectives router.inferenceObjectives[0].name=a the release has no InferencePool
router.callerAuth.secretName router.callerAuth.secretName=caller the pipeline calls the engine inside the router process
router.proxy.enabled router.proxy.enabled=true cmd/router sends each call to the pod
router.coordinator.enabled router.coordinator.enabled=true cmd/router runs the Coordinator pipeline
router.coordinator.eppTopology router.coordinator.eppTopology=perRole one engine schedules every role
router.latencyPredictor.enabled router.latencyPredictor.enabled=true the router pod has no sidecar
router.tokenizer.enabled router.tokenizer.enabled=true the router pod has no sidecar
router.epp.haMode router.epp.haMode=all-active the replicas of the router are all active
router.epp.autoscaling.enabled router.epp.autoscaling.enabled=true use router.linked.replicas
router.epp.podDisruptionBudget.enabled router.epp.podDisruptionBudget.enabled=true the chart renders no PodDisruptionBudget
router.epp.replicas router.epp.replicas=2 use router.linked.replicas
router.epp.env router.epp.env[0].name=A use router.linked.env
router.epp.podSecurityContext router.epp.podSecurityContext.runAsNonRoot=true use router.linked.podSecurityContext
router.epp.securityContext router.epp.securityContext.readOnlyRootFilesystem=true use router.linked.securityContext
router.epp.nodeSelector router.epp.nodeSelector.a=b use router.linked.nodeSelector
router.epp.affinity router.epp.affinity.nodeAffinity.a=b use router.linked.affinity
router.epp.tolerations router.epp.tolerations[0].key=a use router.linked.tolerations
router.epp.topologySpreadConstraints router.epp.topologySpreadConstraints[0].maxSkew=1 use router.linked.topologySpreadConstraints
router.epp.priorityClassName router.epp.priorityClassName=high use router.linked.priorityClassName
router.epp.podLabels router.epp.podLabels.a=b use router.linked.podLabels
router.epp.podAnnotations router.epp.podAnnotations.a=b use router.linked.podAnnotations
router.epp.lifecycle router.epp.lifecycle.preStop.sleep.seconds=1 use router.linked.lifecycle
router.epp.terminationGracePeriodSeconds router.epp.terminationGracePeriodSeconds=10 use router.linked.terminationGracePeriodSeconds
router.epp.volumes router.epp.volumes[0].name=a use router.linked.volumes
router.epp.volumeMounts router.epp.volumeMounts[0].name=a use router.linked.volumeMounts
router.epp.extraContainerPorts router.epp.extraContainerPorts[0].name=a the router Deployment has no such value
router.epp.annotations router.epp.annotations.foo=bar the router Deployment has no such value
router.epp.deploymentStrategy router.epp.deploymentStrategy.type=Recreate the router Deployment has no such value
router.epp.minReadySeconds router.epp.minReadySeconds=5 the router Deployment has no such value
EOF_LINKED_UNSUPPORTED
# Each line is a config key that the chart rejects and a --set argument, relative to router.linked.config, that sets it.
while read -r linked_path linked_setting; do
  expect_reject "${linked_chart}" ".Values.router.linked.config.${linked_path} must not be set" "${linked_args[@]}" --set "router.linked.config.${linked_setting}"
done <<'EOF_LINKED_OWNED'
gateway gateway.address=http://gw
tracing tracing=true
server.loopback server.loopback.port=1
server.listen_addr server.listen_addr=:1
server.secure_serving server.secure_serving=false
server.metrics_port server.metrics_port=1
server.metrics_endpoint_auth server.metrics_endpoint_auth=false
server.http_allowed_paths server.http_allowed_paths[0]=/v1/custom
server.grpc_allowed_methods server.grpc_allowed_methods[0]=/a.B/C
server.body_fields_sanitization_policy server.body_fields_sanitization_policy=reject
epp.config_file epp.config_file=/x
epp.config_text epp.config_text=x
epp.watch_config_file epp.watch_config_file=true
epp.allow_experimental_plugins epp.allow_experimental_plugins=true
epp.feature_gates epp.feature_gates[0]=flowControl=true
epp.pool_name epp.pool_name=pool
epp.endpoint_selector epp.endpoint_selector=a=b
epp.endpoint_target_ports epp.endpoint_target_ports[0]=1
EOF_LINKED_OWNED
expect_reject "${linked_chart}" "EPP_REDIS_PASSWORD is reserved" "${linked_args[@]}" --set router.epp.crossReplica.enabled=true --set router.epp.crossReplica.type=redis --set router.epp.crossReplica.redis.address=redis:6379 --set router.epp.crossReplica.redis.passwordSecretRef.name=redis-auth --set router.epp.crossReplica.redis.passwordSecretRef.key=password --set 'router.linked.env[0].name=EPP_REDIS_PASSWORD' --set 'router.linked.env[0].value=x'
expect_reject "${linked_chart}" "EPP_STARTUP_CONFIG_REVISION is reserved" "${linked_args[@]}" --set router.epp.watchConfigFile=true --set 'router.linked.env[0].name=EPP_STARTUP_CONFIG_REVISION' --set 'router.linked.env[0].value=x'

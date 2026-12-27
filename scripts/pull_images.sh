#!/bin/bash

# Copyright 2025 The llm-d Authors.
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


# Use the CONTAINER_RUNTIME from the environment, or default to docker if it's not set.
CONTAINER_RUNTIME="${CONTAINER_RUNTIME:-docker}"
echo "Using container tool: ${CONTAINER_RUNTIME}"

# Set a default EPP_TAG if not provided
EPP_TAG="${EPP_TAG:-dev}"
# Set the default routing side car image tag
SIDECAR_TAG="${SIDECAR_TAG:-dev}"

export EPP_IMAGE="${EPP_IMAGE:-ghcr.io/llm-d/llm-d-router-endpoint-picker:${EPP_TAG}}"
export VLLM_IMAGE="${VLLM_IMAGE:-$(env -u VLLM_IMAGE MAKEFLAGS= make -s --no-print-directory -C "$(dirname "$0")/.." print-vllm-image 2>/dev/null)}"
: "${VLLM_IMAGE:?could not read VLLM_IMAGE from 'make print-vllm-image'; set VLLM_IMAGE}"
export SIDECAR_IMAGE="${SIDECAR_IMAGE:-ghcr.io/llm-d/llm-d-router-disagg-sidecar:${SIDECAR_TAG}}"
export VLLM_RENDER_IMAGE="${VLLM_RENDER_IMAGE:-${VLLM_IMAGE}}"
# CI e2e jobs load image artifacts before invoking make. These toggles keep
# image-pull from fetching runner-only images that are already loaded locally.
PULL_EPP_IMAGE="${PULL_EPP_IMAGE:-true}"
PULL_SIDECAR_IMAGE="${PULL_SIDECAR_IMAGE:-true}"
PULL_VLLM_RENDER_IMAGE="${PULL_VLLM_RENDER_IMAGE:-true}"

TARGETOS="${TARGETOS:-linux}"
TARGETARCH="${TARGETARCH:-$(go env GOARCH)}"

# --- Helper Function to Ensure Image Availability ---
# This function checks the registry first, then falls back to a local-only check.
ensure_image() {
  local image_name="$1"
  echo "Checking for image: ${image_name}"

  if [ -n "$(${CONTAINER_RUNTIME} images -q "${image_name}")" ]; then
    echo " -> Found local image. Proceeding."
  elif ${CONTAINER_RUNTIME} manifest inspect "${image_name}" > /dev/null 2>&1; then
    echo " -> Image found on registry. Pulling..."
    if ! ${CONTAINER_RUNTIME} pull --platform ${TARGETOS}/${TARGETARCH} "${image_name}"; then
        echo "    ❌ ERROR: Failed to pull image '${image_name}'."
        exit 1
    fi
    echo "    ✅ Successfully pulled image."
  else
      echo "    ❌ ERROR: Image '${image_name}' is not available locally and could not be found on the registry."
      exit 1
  fi
}

# --- Print Final Images and Pull Dependencies ---
echo "--- Using the following images ---"
echo "Scheduler Image:     ${EPP_IMAGE}"
echo "Simulator Image:     ${VLLM_IMAGE}"
echo "Sidecar Image:       ${SIDECAR_IMAGE}"
echo "vLLM Render Image:   ${VLLM_RENDER_IMAGE}"
echo "----------------------------------------------------"

echo "Pulling dependencies..."
if [ "${PULL_EPP_IMAGE}" = "true" ]; then
  ensure_image "${EPP_IMAGE}"
fi
ensure_image "${VLLM_IMAGE}"
"${CONTAINER_RUNTIME}" image inspect --format '{{if .RepoDigests}}{{index .RepoDigests 0}}{{else}}{{.Id}}{{end}} revision={{with .Config.Labels}}{{index . "org.opencontainers.image.revision"}}{{end}}' "${VLLM_IMAGE}"
if [ "${PULL_SIDECAR_IMAGE}" = "true" ]; then
  ensure_image "${SIDECAR_IMAGE}"
fi
if [ "${PULL_VLLM_RENDER_IMAGE}" = "true" ]; then
  ensure_image "${VLLM_RENDER_IMAGE}"
fi
echo "Successfully pulled dependencies"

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

# Records one engine release's /metrics and KV events into the testdata trees
# that the release capture tests read:
#   pkg/epp/framework/plugins/datalayer/extractor/metrics/testdata/releases/<engine>/v<version>/metrics.prom
#   pkg/kvevents/engineadapter/testdata/releases/<engine>/v<version>/{capture.json,NNN.msgpack}
#
# Usage: hack/engine-capture/capture.sh <vllm|sglang> <image> [model]
# Env: OUT_ROOT (default: the repository root), DOCKER_ARGS (for example
# "--gpus all"), ENGINE_ARGS (extra engine flags), EXPECT_VERSION (stop when the
# image reports another version), HF_HOME (model cache, default ~/.cache/huggingface),
# VARIANT (records the KV events of a further model into v<version>-<VARIANT>, without
# /metrics), MAX_TOKENS (generated tokens per request, default 8), MAX_BATCHES and
# MAX_SECONDS (limits of the recording, default 8 and 60; it fails when it reaches one).

set -euo pipefail

engine=${1:?usage: capture.sh <vllm|sglang> <image> [model]}
image=${2:?usage: capture.sh <vllm|sglang> <image> [model]}
model=${3:-Qwen/Qwen3-0.6B}
here=$(cd "$(dirname "$0")" && pwd)
out_root=${OUT_ROOT:-$(git -C "${here}" rev-parse --show-toplevel)}
hf_home=${HF_HOME:-${HOME}/.cache/huggingface}
name="engine-capture-${engine}-$$"
work=$(mktemp -d)
topic="kv@capture:8000@${model}"
variant=${VARIANT:-} max_tokens=${MAX_TOKENS:-8}
max_batches=${MAX_BATCHES:-8} max_seconds=${MAX_SECONDS:-60}
kv_publisher="\"publisher\": \"zmq\", \"endpoint\": \"tcp://*:5557\", \"topic\": \"${topic}\""

cleanup() { docker rm -f "${name}" >/dev/null 2>&1 || true; rm -rf "${work}"; }
trap cleanup EXIT

mkdir -p "${work}/kv" "${hf_home}"
# Word-split on purpose: both hold several flags. Empty arrays are expanded
# with ${a[@]+...} for bash 3.2, which treats them as unset under set -u.
read -r -a docker_args <<<"${DOCKER_ARGS:-}"
read -r -a engine_args <<<"${ENGINE_ARGS:-}"
run=(docker run -d --name "${name}" --shm-size=1g -p 127.0.0.1::8000
  -v "${hf_home}:/root/.cache/huggingface" -v "${here}:/kit:ro" -v "${work}:/capture"
  -e VLLM_CPU_KVCACHE_SPACE=2 ${docker_args[@]+"${docker_args[@]}"} "${image}")
case "${engine}" in
  vllm)
    "${run[@]}" "${model}" --port 8000 --max-model-len 2048 \
      --kv-events-config "{\"enable_kv_cache_events\": true, ${kv_publisher}}" ${engine_args[@]+"${engine_args[@]}"} >/dev/null
    version_cmd='import vllm; print(vllm.__version__)' ;;
  sglang)
    "${run[@]}" python3 -m sglang.launch_server --model-path "${model}" --host 0.0.0.0 --port 8000 \
      --enable-metrics --kv-events-config "{${kv_publisher}}" ${engine_args[@]+"${engine_args[@]}"} >/dev/null
    version_cmd='import sglang; print(sglang.__version__)' ;;
  *) echo "engine must be vllm or sglang" >&2; exit 2 ;;
esac

port=$(docker port "${name}" 8000/tcp | head -n1 | sed 's/.*://')
url="http://127.0.0.1:${port}"
for _ in $(seq 1 180); do
  curl -sf "${url}/v1/models" >/dev/null && break
  docker ps -q -f "name=^${name}\$" | grep -q . || { docker logs "${name}" | tail -n 30; exit 1; }
  sleep 5
done
curl -sf "${url}/v1/models" >/dev/null || { echo "engine did not start in 15 minutes" >&2; exit 1; }

version=$(docker exec "${name}" python3 -c "${version_cmd}" 2>/dev/null | tail -n 1)
if [[ -n ${EXPECT_VERSION:-} && ${version} != "${EXPECT_VERSION}" ]]; then
  echo "image reports ${engine} ${version}, expected ${EXPECT_VERSION}" >&2
  exit 1
fi

docker exec "${name}" python3 /kit/subscribe.py tcp://127.0.0.1:5557 /capture/kv "${max_batches}" "${max_seconds}" \
  >"${work}/subscribe.log" 2>&1 &
sub_pid=$!
sleep 3
# The same prompt twice: the first request stores blocks, the second hits them.
prompt=$(printf 'The quick brown fox jumps over the lazy dog. %.0s' $(seq 1 60))
for _ in 1 2; do
  curl -sf "${url}/v1/completions" -H 'Content-Type: application/json' \
    -d "{\"model\": \"${model}\", \"prompt\": \"${prompt}\", \"max_tokens\": ${max_tokens}, \"ignore_eos\": true}" >/dev/null
done
# A subscriber that is gone by now missed the end of the last request.
kill -0 "${sub_pid}" 2>/dev/null || { cat "${work}/subscribe.log" >&2; echo "the recording is cut off: raise MAX_BATCHES or MAX_SECONDS" >&2; exit 1; }
wait "${sub_pid}" || { cat "${work}/subscribe.log" >&2; exit 1; }
docker exec "${name}" chmod -R a+rwX /capture
ls "${work}"/kv/*.msgpack >/dev/null 2>&1 || { echo "no KV event batch received" >&2; exit 1; }
if (($(ls "${work}"/kv/*.msgpack | wc -l) >= max_batches)); then
  echo "the recording reached its limit of ${max_batches} batches: raise MAX_BATCHES" >&2
  exit 1
fi
# The topic on the wire: SGLang appends /owner/<sha256> to the configured one.
wire_topic=$(<"${work}/kv/topic")

metrics_dir="${out_root}/pkg/epp/framework/plugins/datalayer/extractor/metrics/testdata/releases/${engine}/v${version}"
kv_dir="${out_root}/pkg/kvevents/engineadapter/testdata/releases/${engine}/v${version}${variant:+-${variant}}"
mkdir -p "${kv_dir}"
digest=$(docker image inspect --format '{{index .RepoDigests 0}}' "${image}" 2>/dev/null || echo "${image}")
captured=$(date -u +%Y-%m-%dT%H:%M:%SZ)
if [[ -z ${variant} ]]; then
  mkdir -p "${metrics_dir}"
  {
    echo "# Captured from ${engine} ${version} (${digest}), model ${model}, on ${captured} by hack/engine-capture/capture.sh."
    curl -sf "${url}/metrics"
  } >"${metrics_dir}/metrics.prom"
fi
rm -f "${kv_dir}"/*.msgpack
cp "${work}"/kv/*.msgpack "${kv_dir}/"
cat >"${kv_dir}/capture.json" <<JSON
{
  "engine": "${engine}",
  "version": "${version}",
  "image": "${digest}",
  "model": "${model}",
  "topic": "${wire_topic}",
  "captured": "${captured}"
}
JSON
[[ -n ${variant} ]] || echo "wrote ${metrics_dir}"
echo "wrote ${kv_dir} ($(ls "${kv_dir}"/*.msgpack | wc -l | tr -d ' ') KV event batches)"

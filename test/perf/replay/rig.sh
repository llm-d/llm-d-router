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

# Stands up the replay rig: two vLLM engines exchanging KV over NIXL, and
# cmd/router in front of them. No Kubernetes, one GPU.
#
#   ./rig.sh up      build the router, render the configs, start everything
#   ./rig.sh down    stop everything the rig started
#   ./rig.sh status  report what is listening
#
# Environment:
#   RUN_DIR   where configs, logs and pid files go (default ./.rig)
#   MODEL     model the engines serve (default Qwen/Qwen3-0.6B)
#   VLLM      vllm executable (default: vllm on PATH)
#   GPU_FRAC  per-engine gpu-memory-utilization (default 0.30, so both fit)

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
RUN_DIR="${RUN_DIR:-$here/.rig}"
MODEL="${MODEL:-Qwen/Qwen3-0.6B}"
VLLM="${VLLM:-vllm}"
GPU_FRAC="${GPU_FRAC:-0.30}"

engine() { # port side_channel_port logfile
  VLLM_NIXL_SIDE_CHANNEL_PORT="$2" setsid nohup "$VLLM" serve "$MODEL" \
    --port "$1" \
    --gpu-memory-utilization "$GPU_FRAC" \
    --max-model-len 2048 \
    --enforce-eager \
    --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_both","kv_buffer_device":"cuda"}' \
    > "$3" 2>&1 &
  echo $!
}

wait_for() { # url label timeout_seconds
  local waited=0
  until curl -sf -m 2 "$1" > /dev/null 2>&1; do
    waited=$((waited + 5))
    if [ "$waited" -ge "$3" ]; then
      echo "$2 did not come up within $3s; see $RUN_DIR" >&2
      tail -5 "$RUN_DIR"/*.log >&2 2>/dev/null || true
      return 1
    fi
    sleep 5
  done
  echo "$2 up"
}

up() {
  mkdir -p "$RUN_DIR"
  cp "$here/configs/endpoints.yaml" "$RUN_DIR/endpoints.yaml"
  for name in epp-config router; do
    sed "s|__RUN_DIR__|$RUN_DIR|g" "$here/configs/$name.yaml.tmpl" > "$RUN_DIR/$name.yaml"
  done

  echo "building cmd/router"
  (cd "$repo" && go build -o "$RUN_DIR/router" ./cmd/router)

  # Sequentially: an engine sizes its KV cache from the memory free when it
  # profiles, so two starting at once each leave the other none.
  engine 8001 5600 "$RUN_DIR/prefill.log" > "$RUN_DIR/prefill.pid"
  wait_for http://127.0.0.1:8001/health "engine 8001 (prefill)" 600 || exit 1
  engine 8002 5601 "$RUN_DIR/decode.log" > "$RUN_DIR/decode.pid"
  wait_for http://127.0.0.1:8002/health "engine 8002 (decode)" 600 || exit 1

  setsid nohup "$RUN_DIR/router" --config "$RUN_DIR/router.yaml" > "$RUN_DIR/router.log" 2>&1 &
  echo $! > "$RUN_DIR/router.pid"
  wait_for http://127.0.0.1:9090/metrics "router" 60 || exit 1
  echo "rig up; logs and configs in $RUN_DIR"
}

down() {
  for name in router prefill decode; do
    local file="$RUN_DIR/$name.pid"
    if [ -f "$file" ]; then
      local pid
      pid="$(cat "$file")"
      kill -- "-$pid" 2>/dev/null || kill "$pid" 2>/dev/null || true
      rm -f "$file"
    fi
  done
  echo "rig down"
}

status() {
  for port in 8001 8002 8080 9090; do
    if curl -sf -m 2 "http://127.0.0.1:$port/health" > /dev/null 2>&1 ||
       curl -sf -m 2 "http://127.0.0.1:$port/metrics" > /dev/null 2>&1; then
      echo "  $port up"
    else
      echo "  $port down"
    fi
  done
}

case "${1:-}" in
  up) up ;;
  down) down ;;
  status) status ;;
  *) echo "usage: $0 {up|down|status}" >&2; exit 2 ;;
esac

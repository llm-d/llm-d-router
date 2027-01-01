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

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)
SCRIPT="${SCRIPT_DIR}/verify-dockerfile-copy-coverage.sh"

TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

assert_pass() {
  local desc="$1" dir="$2"
  shift 2
  local out
  if ! out=$(cd "${dir}" && bash "${SCRIPT}" "$@" 2>&1); then
    echo "FAIL (${desc}): expected success, got:" >&2
    echo "${out}" >&2
    exit 1
  fi
}

assert_fail_contains() {
  local desc="$1" dir="$2" want="$3"
  shift 3
  local out
  if out=$(cd "${dir}" && bash "${SCRIPT}" "$@" 2>&1); then
    echo "FAIL (${desc}): expected failure, got success" >&2
    exit 1
  fi
  if [[ "${out}" != *"${want}"* ]]; then
    echo "FAIL (${desc}): expected output containing '${want}', got:" >&2
    echo "${out}" >&2
    exit 1
  fi
}

# 1. Real repository Dockerfiles pass against their build targets.
assert_pass "Dockerfile.epp" "${REPO_ROOT}" Dockerfile.epp go-builder cmd/epp/main.go
assert_pass "Dockerfile.sidecar" "${REPO_ROOT}" Dockerfile.sidecar builder cmd/pd-sidecar/main.go
assert_pass "Dockerfile.coordinator" "${REPO_ROOT}" Dockerfile.coordinator builder ./cmd/coordinator/...
assert_pass "Dockerfile.router" "${REPO_ROOT}" Dockerfile.router go-builder ./cmd/router

# 2. Removing a single-file COPY from Dockerfile.sidecar catches command-line-arguments main.go.
grep -v 'cmd/pd-sidecar/main.go' "${REPO_ROOT}/Dockerfile.sidecar" > "${TMP_DIR}/Dockerfile.sidecar.nomain"
assert_fail_contains "sidecar missing main.go" "${REPO_ROOT}" "cmd/pd-sidecar/main.go" \
  "${TMP_DIR}/Dockerfile.sidecar.nomain" builder cmd/pd-sidecar/main.go

# 3. Synthetic module covering edge cases: prefix boundary, --from, --chown,
#    multi-source COPY, backslash continuation, runtime stage isolation,
#    missing stage, JSON-array rejection, and //go:embed.
MOD="${TMP_DIR}/mod"
mkdir -p "${MOD}/cmd/app" "${MOD}/pkg/sidecar2" "${MOD}/pkg/assets"
cat > "${MOD}/go.mod" <<'EOF'
module example.com/testmod

go 1.27.4
EOF
: > "${MOD}/go.sum"
cat > "${MOD}/pkg/sidecar2/s.go" <<'EOF'
package sidecar2

const Name = "sidecar2"
EOF
cat > "${MOD}/pkg/assets/embed.txt" <<'EOF'
hello
EOF
cat > "${MOD}/pkg/assets/assets.go" <<'EOF'
package assets

import _ "embed"

//go:embed embed.txt
var Data string
EOF
cat > "${MOD}/cmd/app/main.go" <<'EOF'
package main

import (
	"fmt"

	"example.com/testmod/pkg/assets"
	"example.com/testmod/pkg/sidecar2"
)

func main() {
	fmt.Println(sidecar2.Name, assets.Data)
}
EOF

# Valid multi-source, --chown/--link flags, backslash continuation, and case-insensitive stage.
cat > "${MOD}/Dockerfile.ok" <<'EOF'
from --platform=${BUILDPLATFORM} golang:1.27.4 as Builder
WORKDIR /workspace
COPY --chown=65532:65532 go.mod go.sum ./
COPY --link \
  cmd/app/main.go \
  pkg/sidecar2/ \
  pkg/assets/ \
  ./
FROM scratch
COPY --from=builder /workspace/app /app
EOF
assert_pass "synthetic valid flags/continuation/multi-source/embed" "${MOD}" Dockerfile.ok builder cmd/app/main.go

# Prefix boundary: COPY pkg/sidecar must NOT match pkg/sidecar2/s.go.
cat > "${MOD}/Dockerfile.prefix" <<'EOF'
FROM golang:1.27.4 AS builder
COPY go.mod go.sum ./
COPY cmd/app/main.go cmd/app/main.go
COPY pkg/sidecar pkg/sidecar
COPY pkg/assets pkg/assets
EOF
assert_fail_contains "prefix boundary pkg/sidecar vs pkg/sidecar2" "${MOD}" "pkg/sidecar2/s.go" \
  Dockerfile.prefix builder cmd/app/main.go

# COPY --from= and runtime-stage COPY must be ignored.
cat > "${MOD}/Dockerfile.stages" <<'EOF'
FROM golang:1.27.4 AS other
FROM golang:1.27.4 AS builder
COPY go.mod go.sum ./
COPY cmd/app/main.go cmd/app/main.go
COPY --from=other /pkg/sidecar2 pkg/sidecar2
COPY pkg/assets/assets.go pkg/assets/assets.go
FROM scratch
COPY pkg/sidecar2 pkg/sidecar2
COPY pkg/assets/embed.txt pkg/assets/embed.txt
EOF
assert_fail_contains "ignore --from= and runtime COPY" "${MOD}" "pkg/sidecar2/s.go" \
  Dockerfile.stages builder cmd/app/main.go
assert_fail_contains "catch missing embed file" "${MOD}" "pkg/assets/embed.txt" \
  Dockerfile.stages builder cmd/app/main.go

# Missing builder stage fails loudly.
assert_fail_contains "missing stage name" "${MOD}" "Builder stage 'nonexistent' not found" \
  Dockerfile.ok nonexistent cmd/app/main.go

# JSON-array COPY form fails loudly.
cat > "${MOD}/Dockerfile.json" <<'EOF'
FROM golang:1.27.4 AS builder
COPY ["go.mod", "go.sum", "./"]
EOF
assert_fail_contains "JSON-array COPY rejected" "${MOD}" "JSON-array COPY syntax" \
  Dockerfile.json builder cmd/app/main.go

echo "PASS: all verify-dockerfile-copy-coverage tests passed"

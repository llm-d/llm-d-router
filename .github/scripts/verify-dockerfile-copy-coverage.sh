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

# Verify that every in-module source file required by `go build` for a target
# package is copied into the named Dockerfile build stage. Prevents runner-built
# E2E binaries from passing CI when a new cross-package import is missing from a
# component Dockerfile's COPY list.
#
# Usage: verify-dockerfile-copy-coverage.sh <dockerfile> <builder-stage> <go-package>

set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 <dockerfile> <builder-stage> <go-package>" >&2
  exit 2
fi

dockerfile="$1"
builder_stage="$2"
go_package="$3"

if [[ ! -f "${dockerfile}" ]]; then
  echo "::error::Dockerfile not found: ${dockerfile}" >&2
  exit 1
fi

gomod=$(go env GOMOD)
if [[ -z "${gomod}" || "${gomod}" == "/dev/null" ]]; then
  echo "::error::go env GOMOD did not resolve a module root" >&2
  exit 1
fi
mod_root=$(dirname "${gomod}")

copy_sources_raw=$(awk -v target_stage="${builder_stage}" '
  function process(line,    n, tok, cmd, i, s) {
    sub(/^[[:space:]]+/, "", line)
    sub(/[[:space:]]+$/, "", line)
    if (line == "") return
    n = split(line, tok, /[[:space:]]+/)
    cmd = tolower(tok[1])
    if (cmd == "from") {
      in_stage = 0
      for (i = 2; i < n; i++) {
        if (tolower(tok[i]) == "as" && tolower(tok[i + 1]) == tolower(target_stage)) {
          in_stage = 1
          found_stage = 1
          break
        }
      }
      return
    }
    if (!in_stage || cmd != "copy") return
    i = 2
    while (i <= n && tok[i] ~ /^--/) {
      if (tolower(tok[i]) ~ /^--from=/) return
      i++
    }
    if (i <= n && substr(tok[i], 1, 1) == "[") {
      printf "::error::JSON-array COPY syntax in %s (stage %s) is not supported: %s\n", FILENAME, target_stage, line > "/dev/stderr"
      bad_syntax = 1
      exit 2
    }
    if (n - i + 1 < 2) return
    for (; i < n; i++) {
      s = tok[i]
      while (sub(/^\.\//, "", s)) {}
      while (length(s) > 1 && sub(/\/$/, "", s)) {}
      if (s == "") s = "."
      print s
    }
  }
  {
    sub(/\r$/, "")
    if ($0 ~ /^[[:space:]]*$/ || $0 ~ /^[[:space:]]*#/) next
    if (buf != "") {
      buf = buf " " $0
    } else {
      buf = $0
    }
    if (sub(/\\[[:space:]]*$/, "", buf)) next
    process(buf)
    buf = ""
  }
  END {
    if (bad_syntax) exit 2
    if (buf != "") process(buf)
    if (!found_stage) {
      printf "::error::Builder stage '\''%s'\'' not found in %s\n", target_stage, FILENAME > "/dev/stderr"
      exit 3
    }
  }
' "${dockerfile}")

mapfile -t copy_sources <<< "${copy_sources_raw}"

# Include command-line-arguments because `go list` leaves .Module nil when given
# a single .go file path (e.g., cmd/epp/main.go or cmd/pd-sidecar/main.go).
go_files_raw=$(CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go list -deps -f \
  '{{if or (and .Module .Module.Main) (eq .ImportPath "command-line-arguments")}}{{$d := .Dir}}{{range .GoFiles}}{{$d}}/{{.}}{{"\n"}}{{end}}{{range .CgoFiles}}{{$d}}/{{.}}{{"\n"}}{{end}}{{range .SFiles}}{{$d}}/{{.}}{{"\n"}}{{end}}{{range .EmbedFiles}}{{$d}}/{{.}}{{"\n"}}{{end}}{{end}}' \
  "${go_package}")

req_files=()
while IFS= read -r abs_path; do
  [[ -z "${abs_path}" ]] && continue
  if [[ "${abs_path}" != "${mod_root}/"* ]]; then
    echo "::error::Resolved file outside module root (${mod_root}): ${abs_path}" >&2
    exit 1
  fi
  req_files+=("${abs_path#"${mod_root}/"}")
done <<< "${go_files_raw}"
req_files+=("go.mod" "go.sum")

mapfile -t unique_files < <(printf '%s\n' "${req_files[@]}" | sort -u)

missing=()
for f in "${unique_files[@]}"; do
  covered=0
  for src in "${copy_sources[@]}"; do
    [[ -z "${src}" ]] && continue
    if [[ "${src}" == "." || "${f}" == "${src}" || "${f}" == "${src}/"* ]]; then
      covered=1
      break
    fi
  done
  if [[ ${covered} -eq 0 ]]; then
    missing+=("${f}")
  fi
done

if [[ ${#missing[@]} -gt 0 ]]; then
  echo "::error::${dockerfile} (stage ${builder_stage}) does not COPY ${#missing[@]} file(s) required by ${go_package}:" >&2
  printf '  %s\n' "${missing[@]}" >&2
  exit 1
fi

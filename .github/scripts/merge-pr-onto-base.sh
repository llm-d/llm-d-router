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

MODE="${MODE:-merge}"
ON_ATTEMPT_MISMATCH="${ON_ATTEMPT_MISMATCH:-resolve}"
INPUT_BASE_SHA="${INPUT_BASE_SHA:-}"
BASE_REF="${BASE_REF:?BASE_REF is required}"
RUN_ATTEMPT="${RUN_ATTEMPT:?RUN_ATTEMPT is required}"
GITHUB_OUTPUT="${GITHUB_OUTPUT:?GITHUB_OUTPUT is required}"

case "$MODE" in
  resolve|merge) ;;
  *)
    echo "::error::Invalid mode '${MODE}'; expected 'merge' or 'resolve'."
    exit 1
    ;;
esac

case "$ON_ATTEMPT_MISMATCH" in
  resolve|use-cached) ;;
  *)
    echo "::error::Invalid on-attempt-mismatch '${ON_ATTEMPT_MISMATCH}'; expected 'resolve' or 'use-cached'."
    exit 1
    ;;
esac

resolve_live_base() {
  git ls-remote origin "refs/heads/${BASE_REF}" | awk -v ref="refs/heads/${BASE_REF}" '$2 == ref {print $1; exit}'
}

if [ "$MODE" = "resolve" ]; then
  target_base=$(resolve_live_base)
  if [[ ! "$target_base" =~ ^[0-9a-f]{40}$ ]]; then
    echo "::error::Failed to resolve live tip of refs/heads/${BASE_REF}."
    exit 1
  fi
  {
    echo "base_sha=${target_base}"
    echo "pinned_base_sha=${RUN_ATTEMPT}:${target_base}"
    echo "merged=false"
  } >> "$GITHUB_OUTPUT"
  echo "Resolved ${BASE_REF} to ${target_base} (attempt ${RUN_ATTEMPT})."
  exit 0
fi

PR_HEAD_SHA="${PR_HEAD_SHA:?PR_HEAD_SHA is required when mode=merge}"
PR_NUMBER="${PR_NUMBER:?PR_NUMBER is required when mode=merge}"

target_base=""
if [[ "$INPUT_BASE_SHA" =~ ^([0-9]+):([0-9a-f]{40})$ ]]; then
  cached_attempt="${BASH_REMATCH[1]}"
  cached_sha="${BASH_REMATCH[2]}"
  if [ "$cached_attempt" = "$RUN_ATTEMPT" ]; then
    target_base="$cached_sha"
  elif [ "$ON_ATTEMPT_MISMATCH" = "use-cached" ]; then
    target_base="$cached_sha"
    echo "Keeping cached base SHA ${cached_sha} from attempt ${cached_attempt} during attempt ${RUN_ATTEMPT} to match upstream artifacts (use \"Re-run all jobs\" to move to live ${BASE_REF})."
  else
    echo "Ignoring cached base SHA from attempt ${cached_attempt} during attempt ${RUN_ATTEMPT}."
  fi
elif [[ "$INPUT_BASE_SHA" =~ ^[0-9a-f]{40}$ ]]; then
  target_base="$INPUT_BASE_SHA"
elif [ -n "$INPUT_BASE_SHA" ]; then
  echo "::error::Invalid base-sha '${INPUT_BASE_SHA}'; expected a 40-char SHA or '<run_attempt>:<sha>'."
  exit 1
fi

if [ -z "$target_base" ]; then
  target_base=$(resolve_live_base)
fi
if [[ ! "$target_base" =~ ^[0-9a-f]{40}$ ]]; then
  echo "::error::Failed to resolve live tip of refs/heads/${BASE_REF}."
  exit 1
fi
{
  echo "base_sha=${target_base}"
  echo "pinned_base_sha=${RUN_ATTEMPT}:${target_base}"
} >> "$GITHUB_OUTPUT"

# Read raw parent headers so fetch-depth: 1 shallow grafts do not hide HEAD's parents.
mapfile -t parents < <(git cat-file -p HEAD | awk '/^parent / {print $2} /^$/ {exit}')
cur_p1="${parents[0]:-}"
cur_p2="${parents[1]:-}"
if [ "$cur_p1" = "$target_base" ] && [ "$cur_p2" = "$PR_HEAD_SHA" ]; then
  echo "HEAD already merges ${PR_HEAD_SHA} onto ${target_base} (${BASE_REF})."
  echo "merged=false" >> "$GITHUB_OUTPUT"
  exit 0
fi

echo "Re-merging PR #${PR_NUMBER} head ${PR_HEAD_SHA} onto ${BASE_REF} (${target_base}); previous base was ${cur_p1:-none}."
fetch_flags=(--no-tags)
if [ "$(git rev-parse --is-shallow-repository)" = "true" ]; then
  fetch_flags+=(--unshallow)
fi
git fetch "${fetch_flags[@]}" origin "refs/heads/${BASE_REF}" "refs/pull/${PR_NUMBER}/head"
if ! git cat-file -e "${target_base}^{commit}" 2>/dev/null; then
  git fetch --no-tags origin "$target_base"
fi
if ! git cat-file -e "${PR_HEAD_SHA}^{commit}" 2>/dev/null; then
  git fetch --no-tags origin "$PR_HEAD_SHA"
fi

git checkout --detach --force "$target_base"
if ! git -c user.name="github-actions[bot]" \
         -c user.email="41898282+github-actions[bot]@users.noreply.github.com" \
         merge --no-edit --no-ff "$PR_HEAD_SHA"; then
  conflicts=$(git diff --name-only --diff-filter=U | tr '\n' ' ')
  git merge --abort || true
  echo "::error::PR #${PR_NUMBER} (${PR_HEAD_SHA}) conflicts with ${BASE_REF} (${target_base}): ${conflicts}"
  exit 1
fi
echo "merged=true" >> "$GITHUB_OUTPUT"

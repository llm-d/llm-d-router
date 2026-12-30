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
SCRIPT="${SCRIPT_DIR}/merge-pr-onto-base.sh"

TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

git_commit() {
  git -c user.name="test" -c user.email="test@example.com" "$@"
}

assert_eq() {
  local want="$1" got="$2" msg="$3"
  if [ "$want" != "$got" ]; then
    echo "FAIL: ${msg}: want '${want}', got '${got}'" >&2
    exit 1
  fi
}

read_output() {
  local file="$1" key="$2"
  awk -F= -v k="$key" '$1 == k {sub(/^[^=]*=/, ""); print; exit}' "$file"
}

# Build a bare origin repository with:
# - base_v1 -> base_v2 -> base_v3 on refs/heads/main
# - pr_head branched from base_v1 (disjoint file)
# - synthetic refs/pull/42/merge merging pr_head onto base_v1
# - conflict_head branched from base_v1 (conflicting change to shared.txt)
# - synthetic refs/pull/99/merge merging conflict_head onto base_v1
ORIGIN="${TMP_DIR}/origin.git"
SEED="${TMP_DIR}/seed"
git init --bare -b main "$ORIGIN" >/dev/null 2>&1
git clone "$ORIGIN" "$SEED" >/dev/null 2>&1
(
  cd "$SEED"
  printf 'v1\n' > shared.txt
  printf 'stable-v1\n' > stable.txt
  git add shared.txt stable.txt
  git_commit commit -m "base v1" >/dev/null
  git push -u origin main >/dev/null 2>&1

  git checkout -b pr-clean >/dev/null 2>&1
  printf 'pr-change\n' > pr.txt
  git add pr.txt
  git_commit commit -m "pr clean" >/dev/null
  git push origin HEAD:refs/pull/42/head >/dev/null 2>&1

  git checkout main >/dev/null 2>&1
  git checkout -b synth-42 >/dev/null 2>&1
  git_commit merge --no-edit --no-ff pr-clean >/dev/null
  git push origin HEAD:refs/pull/42/merge >/dev/null 2>&1

  git checkout main >/dev/null 2>&1
  git checkout -b pr-conflict >/dev/null 2>&1
  printf 'from-pr\n' > shared.txt
  git add shared.txt
  git_commit commit -m "pr conflict" >/dev/null
  git push origin HEAD:refs/pull/99/head >/dev/null 2>&1

  git checkout main >/dev/null 2>&1
  git checkout -b synth-99 >/dev/null 2>&1
  git_commit merge --no-edit --no-ff pr-conflict >/dev/null
  git push origin HEAD:refs/pull/99/merge >/dev/null 2>&1

  git checkout main >/dev/null 2>&1
  printf 'v2-from-main\n' > shared.txt
  printf 'stable-v2-from-main\n' > stable.txt
  git add shared.txt stable.txt
  git_commit commit -m "base v2" >/dev/null
  git push origin main >/dev/null 2>&1
  git tag base-v2

  printf 'v3-from-main\n' > main-only.txt
  git add main-only.txt
  git_commit commit -m "base v3" >/dev/null
  git push origin main >/dev/null 2>&1
)

BASE_V1=$(git --git-dir="$ORIGIN" rev-parse main~2)
BASE_V2=$(git --git-dir="$ORIGIN" rev-parse main~1)
BASE_V3=$(git --git-dir="$ORIGIN" rev-parse main)
PR_CLEAN=$(git --git-dir="$ORIGIN" rev-parse refs/pull/42/head)
SYNTH_42=$(git --git-dir="$ORIGIN" rev-parse refs/pull/42/merge)
PR_CONFLICT=$(git --git-dir="$ORIGIN" rev-parse refs/pull/99/head)

checkout_pr() {
  local dir="$1" pr_num="$2" depth="$3"
  mkdir -p "$dir"
  (
    cd "$dir"
    git init >/dev/null 2>&1
    git remote add origin "file://${ORIGIN}"
    if [ "$depth" = "0" ]; then
      git fetch --no-tags origin "+refs/pull/${pr_num}/merge:refs/remotes/pull/${pr_num}/merge" >/dev/null 2>&1
    else
      git fetch --no-tags --depth="$depth" origin "+refs/pull/${pr_num}/merge:refs/remotes/pull/${pr_num}/merge" >/dev/null 2>&1
    fi
    git checkout --detach "refs/remotes/pull/${pr_num}/merge" >/dev/null 2>&1
  )
}

run_case() {
  echo "=== $1 ==="
}

# 1. mode=resolve writes base_sha and pinned_base_sha without modifying HEAD.
run_case "mode=resolve"
wt="${TMP_DIR}/wt-resolve"
out="${TMP_DIR}/out-resolve"
checkout_pr "$wt" 42 1
: > "$out"
(
  cd "$wt"
  MODE=resolve BASE_REF=main RUN_ATTEMPT=3 GITHUB_OUTPUT="$out" bash "$SCRIPT"
  assert_eq "$SYNTH_42" "$(git rev-parse HEAD)" "HEAD unchanged in resolve mode"
  assert_eq "true" "$(git rev-parse --is-shallow-repository)" "stays shallow in resolve mode"
)
assert_eq "$BASE_V3" "$(read_output "$out" base_sha)" "resolve base_sha"
assert_eq "3:${BASE_V3}" "$(read_output "$out" pinned_base_sha)" "resolve pinned_base_sha"
assert_eq "false" "$(read_output "$out" merged)" "resolve merged"

# 2. Shallow fast-path no-op when HEAD already merges PR_HEAD_SHA onto target_base.
run_case "shallow fast-path no-op"
wt="${TMP_DIR}/wt-noop"
out="${TMP_DIR}/out-noop"
checkout_pr "$wt" 42 1
: > "$out"
(
  cd "$wt"
  INPUT_BASE_SHA="1:${BASE_V1}" BASE_REF=main PR_HEAD_SHA="$PR_CLEAN" PR_NUMBER=42 RUN_ATTEMPT=1 GITHUB_OUTPUT="$out" bash "$SCRIPT"
  assert_eq "$SYNTH_42" "$(git rev-parse HEAD)" "HEAD unchanged on fast path"
  assert_eq "true" "$(git rev-parse --is-shallow-repository)" "stays shallow on fast path"
)
assert_eq "$BASE_V1" "$(read_output "$out" base_sha)" "fast-path base_sha"
assert_eq "false" "$(read_output "$out" merged)" "fast-path merged"

# 3. Shallow stale checkout re-merges onto live main and scopes base_sha...HEAD diff.
run_case "shallow stale re-merge and diff scoping"
wt="${TMP_DIR}/wt-stale-shallow"
out="${TMP_DIR}/out-stale-shallow"
checkout_pr "$wt" 42 1
: > "$out"
(
  cd "$wt"
  BASE_REF=main PR_HEAD_SHA="$PR_CLEAN" PR_NUMBER=42 RUN_ATTEMPT=1 GITHUB_OUTPUT="$out" bash "$SCRIPT"
  assert_eq "false" "$(git rev-parse --is-shallow-repository)" "unshallowed on re-merge"
  assert_eq "$BASE_V3" "$(git rev-parse HEAD^1)" "first parent is live main"
  assert_eq "$PR_CLEAN" "$(git rev-parse HEAD^2)" "second parent is PR head"
  assert_eq "v3-from-main" "$(cat main-only.txt)" "working tree has live main change"
  assert_eq "pr-change" "$(cat pr.txt)" "working tree has PR change"
  diff_files=$(git diff --name-only "${BASE_V3}...HEAD")
  assert_eq "pr.txt" "$diff_files" "base_sha...HEAD excludes files changed only on main"
)
assert_eq "$BASE_V3" "$(read_output "$out" base_sha)" "stale shallow base_sha"
assert_eq "true" "$(read_output "$out" merged)" "stale shallow merged"

# 4. Non-shallow (fetch-depth: 0) stale checkout re-merges onto live main.
run_case "non-shallow stale re-merge"
wt="${TMP_DIR}/wt-stale-full"
out="${TMP_DIR}/out-stale-full"
checkout_pr "$wt" 42 0
: > "$out"
(
  cd "$wt"
  BASE_REF=main PR_HEAD_SHA="$PR_CLEAN" PR_NUMBER=42 RUN_ATTEMPT=1 GITHUB_OUTPUT="$out" bash "$SCRIPT"
  assert_eq "$BASE_V3" "$(git rev-parse HEAD^1)" "non-shallow first parent"
  assert_eq "$PR_CLEAN" "$(git rev-parse HEAD^2)" "non-shallow second parent"
)
assert_eq "true" "$(read_output "$out" merged)" "non-shallow merged"

# 5. Attempt-matching pinned base SHA merges onto pinned commit instead of live tip.
run_case "attempt-matching pinned base SHA"
wt="${TMP_DIR}/wt-pinned"
out="${TMP_DIR}/out-pinned"
checkout_pr "$wt" 42 1
: > "$out"
(
  cd "$wt"
  INPUT_BASE_SHA="1:${BASE_V2}" BASE_REF=main PR_HEAD_SHA="$PR_CLEAN" PR_NUMBER=42 RUN_ATTEMPT=1 GITHUB_OUTPUT="$out" bash "$SCRIPT"
  assert_eq "$BASE_V2" "$(git rev-parse HEAD^1)" "pinned first parent is base_v2"
  assert_eq "$PR_CLEAN" "$(git rev-parse HEAD^2)" "pinned second parent is PR head"
  if [ -e main-only.txt ]; then
    echo "FAIL: main-only.txt from base_v3 should not exist when pinned to base_v2" >&2
    exit 1
  fi
)
assert_eq "$BASE_V2" "$(read_output "$out" base_sha)" "pinned base_sha"
assert_eq "true" "$(read_output "$out" merged)" "pinned merged"

# 6. Attempt mismatch with default on-attempt-mismatch=resolve uses live main.
run_case "attempt mismatch resolve"
wt="${TMP_DIR}/wt-mismatch-resolve"
out="${TMP_DIR}/out-mismatch-resolve"
checkout_pr "$wt" 42 1
: > "$out"
(
  cd "$wt"
  INPUT_BASE_SHA="1:${BASE_V2}" BASE_REF=main PR_HEAD_SHA="$PR_CLEAN" PR_NUMBER=42 RUN_ATTEMPT=2 GITHUB_OUTPUT="$out" bash "$SCRIPT"
  assert_eq "$BASE_V3" "$(git rev-parse HEAD^1)" "attempt mismatch resolves live main"
)
assert_eq "$BASE_V3" "$(read_output "$out" base_sha)" "mismatch-resolve base_sha"
assert_eq "2:${BASE_V3}" "$(read_output "$out" pinned_base_sha)" "mismatch-resolve pinned_base_sha"
assert_eq "true" "$(read_output "$out" merged)" "mismatch-resolve merged"

# 7. Attempt mismatch with on-attempt-mismatch=use-cached preserves attempt-1 SHA.
run_case "attempt mismatch use-cached"
wt="${TMP_DIR}/wt-mismatch-cached"
out="${TMP_DIR}/out-mismatch-cached"
checkout_pr "$wt" 42 1
: > "$out"
(
  cd "$wt"
  INPUT_BASE_SHA="1:${BASE_V2}" ON_ATTEMPT_MISMATCH=use-cached BASE_REF=main PR_HEAD_SHA="$PR_CLEAN" PR_NUMBER=42 RUN_ATTEMPT=2 GITHUB_OUTPUT="$out" bash "$SCRIPT"
  assert_eq "$BASE_V2" "$(git rev-parse HEAD^1)" "use-cached keeps attempt-1 base_v2"
  assert_eq "$PR_CLEAN" "$(git rev-parse HEAD^2)" "use-cached second parent is PR head"
)
assert_eq "$BASE_V2" "$(read_output "$out" base_sha)" "mismatch-cached base_sha"
assert_eq "true" "$(read_output "$out" merged)" "mismatch-cached merged"

# 8. Merge conflict aborts merge cleanly and emits ::error:: naming conflicted file.
run_case "merge conflict aborts cleanly"
wt="${TMP_DIR}/wt-conflict"
out="${TMP_DIR}/out-conflict"
log="${TMP_DIR}/log-conflict"
checkout_pr "$wt" 99 1
: > "$out"
if (
  cd "$wt"
  BASE_REF=main PR_HEAD_SHA="$PR_CONFLICT" PR_NUMBER=99 RUN_ATTEMPT=1 GITHUB_OUTPUT="$out" bash "$SCRIPT"
) >"$log" 2>&1; then
  echo "FAIL: expected conflict case to exit non-zero" >&2
  exit 1
fi
if ! grep -q '::error::.*shared\.txt' "$log"; then
  echo "FAIL: expected ::error:: mentioning shared.txt, got:" >&2
  cat "$log" >&2
  exit 1
fi
if git -C "$wt" rev-parse -q --verify MERGE_HEAD >/dev/null 2>&1; then
  echo "FAIL: MERGE_HEAD left behind after conflict abort" >&2
  exit 1
fi

# 9. Invalid inputs fail fast with ::error::.
run_case "invalid inputs rejected"
wt="${TMP_DIR}/wt-invalid"
out="${TMP_DIR}/out-invalid"
checkout_pr "$wt" 42 1
for env_spec in \
  "MODE=bogus" \
  "ON_ATTEMPT_MISMATCH=bogus" \
  "INPUT_BASE_SHA=not-a-sha"; do
  : > "$out"
  if (
    cd "$wt"
    # shellcheck disable=SC2086
    env $env_spec BASE_REF=main PR_HEAD_SHA="$PR_CLEAN" PR_NUMBER=42 RUN_ATTEMPT=1 GITHUB_OUTPUT="$out" bash "$SCRIPT"
  ) >"${TMP_DIR}/log-invalid" 2>&1; then
    echo "FAIL: expected ${env_spec} to fail" >&2
    exit 1
  fi
  if ! grep -q '^::error::' "${TMP_DIR}/log-invalid"; then
    echo "FAIL: expected ::error:: for ${env_spec}" >&2
    exit 1
  fi
done

echo "All merge-pr-onto-base.sh tests passed."

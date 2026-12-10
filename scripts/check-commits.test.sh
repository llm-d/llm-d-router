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

# check-commits.sh must agree with the DCO step in
# .github/workflows/ci-signed-commits.yaml, which is the source of truth:
# non-merge commits in base..HEAD each need a Signed-off-by trailer whose
# email matches the author email (case-insensitive); no signature required.

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPT="${SCRIPT_DIR}/check-commits.sh"

TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

# Keep a caller's repo or identity (e.g. from a git hook) out of the fixtures.
# shellcheck disable=SC2046
unset $(git rev-parse --local-env-vars) GIT_AUTHOR_NAME GIT_AUTHOR_EMAIL GIT_COMMITTER_NAME GIT_COMMITTER_EMAIL EMAIL
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1

FAILED=0

assert_pass() {
  local desc="$1" dir="$2"
  local out
  if ! out=$(cd "${dir}" && bash "${SCRIPT}" main 2>&1); then
    echo "FAIL (${desc}): expected success, got:" >&2
    echo "${out}" >&2
    FAILED=1
  fi
}

assert_fail_contains() {
  local desc="$1" dir="$2" want="$3"
  local out
  if out=$(cd "${dir}" && bash "${SCRIPT}" main 2>&1); then
    echo "FAIL (${desc}): expected failure, got success" >&2
    FAILED=1
  elif [[ "${out}" != *"${want}"* ]]; then
    echo "FAIL (${desc}): expected output containing '${want}', got:" >&2
    echo "${out}" >&2
    FAILED=1
  fi
}

# new_repo <name>: a repo whose main has one commit without a sign-off
# (base commits are out of range), checked out on branch "feature".
new_repo() {
  local dir="${TMP_DIR}/$1"
  git init -q -b main "${dir}"
  git -C "${dir}" config user.name Dev
  git -C "${dir}" config user.email dev@example.com
  git -C "${dir}" config commit.gpgsign false
  git -C "${dir}" commit -q --allow-empty -m "base without sign-off"
  git -C "${dir}" checkout -q -b feature
  echo "${dir}"
}

# 1. Unsigned (no gpgsig) commit signed off by its author passes.
r=$(new_repo signoff-only)
git -C "$r" commit -q -s --allow-empty -m "feature work"
assert_pass "signed off, no gpgsig" "$r"

# 2. A branch update merge commit (no trailer) is skipped.
r=$(new_repo branch-update)
git -C "$r" commit -q -s --allow-empty -m "feature work"
git -C "$r" checkout -q main
git -C "$r" commit -q --allow-empty -m "main moves on, no sign-off"
git -C "$r" checkout -q feature
git -C "$r" merge -q --no-ff --no-edit main
assert_pass "merge commit from main" "$r"

# 3. Trailer email differing from the author email only in case passes.
r=$(new_repo case-insensitive)
git -C "$r" commit -q --allow-empty -m "feature work" -m "Signed-off-by: Dev <DEV@Example.COM>"
git -C "$r" commit -q --allow-empty -m "more work" -m "Signed-off-by: Dev <dev@example.com>" --author 'Dev <Dev@EXAMPLE.com>'
assert_pass "trailer email case differs" "$r"

# 4. Trailer naming a different email than the author fails and names the commit.
r=$(new_repo wrong-email)
git -C "$r" commit -q --allow-empty -m "feature work" -m "Signed-off-by: Other <other@example.com>"
assert_fail_contains "trailer email mismatch" "$r" "Missing Signed-off-by matching the commit author email: $(git -C "$r" rev-parse --short HEAD)"

# 5. Commit with no Signed-off-by trailer fails and names the commit.
r=$(new_repo no-trailer)
git -C "$r" commit -q --allow-empty -m "feature work"
assert_fail_contains "missing trailer" "$r" "Missing Signed-off-by matching the commit author email: $(git -C "$r" rev-parse --short HEAD)"

# 6. An unsigned commit brought in by merging a side branch still fails.
r=$(new_repo side-branch)
git -C "$r" commit -q -s --allow-empty -m "feature work"
git -C "$r" checkout -q -b side main
git -C "$r" commit -q --allow-empty -m "side work, no sign-off"
side=$(git -C "$r" rev-parse --short HEAD)
git -C "$r" checkout -q feature
git -C "$r" merge -q --no-ff --no-edit side
assert_fail_contains "unsigned commit from merged side branch" "$r" "Missing Signed-off-by matching the commit author email: ${side}"

# 7. dependabot's trailer matches by name; the same trailer on a human commit fails.
r=$(new_repo dependabot)
git -C "$r" commit -q --allow-empty -m "bump deps" -m "Signed-off-by: dependabot[bot] <support@github.com>" \
  --author 'dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>'
assert_pass "dependabot trailer matched by name" "$r"
git -C "$r" commit -q --allow-empty -m "feature work" -m "Signed-off-by: dependabot[bot] <support@github.com>"
assert_fail_contains "dependabot trailer on a human commit" "$r" "Missing Signed-off-by matching the commit author email: $(git -C "$r" rev-parse --short HEAD)"
# CI's name match is case-sensitive.
r=$(new_repo dependabot-case)
git -C "$r" commit -q --allow-empty -m "bump deps" -m "Signed-off-by: Dependabot[bot] <support@github.com>" \
  --author 'dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>'
assert_fail_contains "dependabot name match is case-sensitive" "$r" "Missing Signed-off-by matching the commit author email: $(git -C "$r" rev-parse --short HEAD)"

exit "${FAILED}"

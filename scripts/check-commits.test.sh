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

# Expected verdicts follow the DCO step in .github/workflows/ci-signed-commits.yaml.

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
  local desc="$1" dir="$2" count="$3"
  local out
  if ! out=$(cd "${dir}" && bash "${SCRIPT}" main 2>&1) || [[ "${out}" != *"Checking ${count} commits ("* ]]; then
    echo "FAIL (${desc}): expected success checking ${count} commits, got:" >&2
    echo "${out}" >&2
    FAILED=1
  fi
}

assert_fail_contains() {
  local desc="$1" dir="$2" want="$3" base="${4:-main}"
  local out
  if out=$(cd "${dir}" && bash "${SCRIPT}" "${base}" 2>&1); then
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
  set -e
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
assert_pass "signed off, no gpgsig" "$r" 1

# 2. A branch update merge commit (no trailer) is skipped.
r=$(new_repo branch-update)
git -C "$r" commit -q -s --allow-empty -m "feature work"
git -C "$r" checkout -q main
git -C "$r" commit -q --allow-empty -m "main moves on, no sign-off"
git -C "$r" checkout -q feature
git -C "$r" merge -q --no-ff --no-edit main
assert_pass "merge commit from main" "$r" 1

# 3. Trailer email differing from the author email only in case passes.
r=$(new_repo case-insensitive)
git -C "$r" commit -q --allow-empty -m "feature work" -m "Signed-off-by: Dev <DEV@Example.COM>"
git -C "$r" commit -q --allow-empty -m "more work" -m "Signed-off-by: Dev <dev@example.com>" --author 'Dev <Dev@EXAMPLE.com>'
assert_pass "trailer email case differs" "$r" 2

# 4. Trailer naming a different email than the author fails and names the commit.
r=$(new_repo wrong-email)
git -C "$r" commit -q --allow-empty -m "feature work" -m "Signed-off-by: Other <other@example.com>"
assert_fail_contains "trailer email mismatch" "$r" "$(git -C "$r" rev-parse --short HEAD) (author email: dev@example.com)"

# 5. Commit with no Signed-off-by trailer fails and names the commit.
r=$(new_repo no-trailer)
git -C "$r" commit -q --allow-empty -m "feature work"
assert_fail_contains "missing trailer" "$r" "$(git -C "$r" rev-parse --short HEAD) (author email: dev@example.com)"

# 6. An unsigned commit brought in by merging a side branch still fails.
r=$(new_repo side-branch)
git -C "$r" commit -q -s --allow-empty -m "feature work"
git -C "$r" checkout -q -b side main
git -C "$r" commit -q --allow-empty -m "side work, no sign-off"
side=$(git -C "$r" rev-parse --short HEAD)
git -C "$r" checkout -q feature
git -C "$r" merge -q --no-ff --no-edit side
assert_fail_contains "unsigned commit from merged side branch" "$r" "${side} (author email: dev@example.com)"

# 7. dependabot's trailer matches by name; the same trailer on a human commit fails.
r=$(new_repo dependabot)
git -C "$r" commit -q --allow-empty -m "bump deps" -m "Signed-off-by: dependabot[bot] <support@github.com>" \
  --author 'dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>'
assert_pass "dependabot trailer matched by name" "$r" 1
git -C "$r" commit -q --allow-empty -m "feature work" -m "Signed-off-by: dependabot[bot] <support@github.com>"
assert_fail_contains "dependabot trailer on a human commit" "$r" "$(git -C "$r" rev-parse --short HEAD) (author email: dev@example.com)"
r=$(new_repo dependabot-folded)
git -C "$r" commit -q --allow-empty -m "bump deps" -m $'Signed-off-by:\n dependabot[bot] <support@github.com>' \
  --author 'dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>'
assert_pass "dependabot name on a continuation line" "$r" 1
# CI's name match is case-sensitive.
r=$(new_repo dependabot-case)
git -C "$r" commit -q --allow-empty -m "bump deps" -m "Signed-off-by: Dependabot[bot] <support@github.com>" \
  --author 'dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>'
assert_fail_contains "dependabot name match is case-sensitive" "$r" \
  "$(git -C "$r" rev-parse --short HEAD) (author email: 49699333+dependabot[bot]@users.noreply.github.com)"

r=$(new_repo author-email)
git -C "$r" commit -q --allow-empty -m "cherry-picked work" -m "Signed-off-by: Author <123+author@users.noreply.github.com>" \
  --author 'Author <123+author@users.noreply.github.com>'
assert_pass "noreply author differs from committer" "$r" 1
git -C "$r" commit -q --allow-empty -s -m "signed by committer" --author 'Other Author <Other@Example.com>'
assert_fail_contains "committer sign-off cannot replace author sign-off" "$r" \
  "$(git -C "$r" rev-parse --short HEAD) (author email: Other@Example.com)"

r=$(new_repo bot-email)
git -C "$r" commit -q --allow-empty -m "bot work" -m "Signed-off-by: release[bot] <123+release[bot]@users.noreply.github.com>" \
  --author 'release[bot] <123+release[bot]@users.noreply.github.com>'
assert_pass "non-allowlisted bot matches by email" "$r" 1

r=$(new_repo multiple-trailers)
git -C "$r" commit -qs --allow-empty -m "author signs last" -m "Signed-off-by: Other <other@example.com>"
git -C "$r" commit -q --allow-empty -m "author signs first" \
  -m $'Signed-off-by: Dev <dev@example.com>\nSigned-off-by: Other <other@example.com>'
assert_pass "matching sign-off can be first or last" "$r" 2

r=$(new_repo folded-trailer)
git -C "$r" commit -q --allow-empty -m "feature work" \
  -m $'Signed-off-by : Other <other@example.com>\n Dev <dev@example.com>'
git -C "$r" commit -q --allow-empty -m "feature work" \
  -m $'Signed-off-by: Other <other@example.com>\n Third <third@example.com>\n\tDev <dev@example.com>'
assert_pass "address on a continuation line counts" "$r" 2
git -C "$r" commit -q --allow-empty -m "feature work" \
  -m $'Signed-off-by: Other <other@example.com>\nReviewed-by: Other <other@example.com>\n Dev <dev@example.com>'
assert_fail_contains "continuation of another trailer does not count" "$r" \
  "$(git -C "$r" rev-parse --short HEAD) (author email: dev@example.com)"

r=$(new_repo similar-key)
git -C "$r" commit -q --allow-empty -m "feature work" -m "Not-signed-off-by: Dev <dev@example.com>"
assert_fail_contains "a longer key is not a sign-off" "$r" "(author email: dev@example.com)"
r=$(new_repo similar-key-suffix)
git -C "$r" commit -q --allow-empty -m "feature work" -m "Signed-off-by-extra: Dev <dev@example.com>"
assert_fail_contains "a key with a suffix is not a sign-off" "$r" "(author email: dev@example.com)"

r=$(new_repo similar-bot-name)
git -C "$r" commit -q --allow-empty -m "bump deps" -m "Signed-off-by: not-dependabot[bot] <support@github.com>" \
  --author 'dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>'
assert_fail_contains "a longer name is not dependabot" "$r" "(author email: 49699333+dependabot[bot]@users.noreply.github.com)"

r=$(new_repo missing-base)
assert_fail_contains "unresolvable base" "$r" "Cannot resolve commit range missing-base..HEAD" missing-base

# add_gpgsig <repo>: put a signature on HEAD. The fake gpg prints a line with
# the author email, which git shows when log.showSignature is on.
cat >"${TMP_DIR}/gpg" <<'EOF'
#!/bin/sh
touch "$0.ran"
echo "gpg: Good signature from Dev <dev@example.com>" >&2
EOF
chmod +x "${TMP_DIR}/gpg"
add_gpgsig() {
  local signed
  signed=$(
    git -C "$1" cat-file commit HEAD |
      sed '/^committer /a\
gpgsig -----BEGIN PGP SIGNATURE-----\
 fake signature\
 -----END PGP SIGNATURE-----
' |
      git -C "$1" hash-object -t commit -w --stdin
  )
  git -C "$1" update-ref HEAD "${signed}"
  git -C "$1" config gpg.program "${TMP_DIR}/gpg"
  git -C "$1" config log.showSignature true
}

r=$(new_repo show-signature)
git -C "$r" commit -qs --allow-empty -m "signed off with signature"
add_gpgsig "$r"
assert_pass "signature display does not hide the author email" "$r" 1

r=$(new_repo show-signature-bot)
git -C "$r" commit -q --allow-empty -m "bump deps" -m "Signed-off-by: dependabot[bot] <support@github.com>" \
  --author 'dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>'
add_gpgsig "$r"
assert_pass "signature display does not hide the author name" "$r" 1

r=$(new_repo show-signature-unsigned)
git -C "$r" commit -q --allow-empty -m "signature but no sign-off"
add_gpgsig "$r"
assert_fail_contains "signature text is not a sign-off" "$r" "(author email: dev@example.com)"
if [[ -e "${TMP_DIR}/gpg.ran" ]]; then
  echo "FAIL (signatures are not verified): the check ran gpg" >&2
  FAILED=1
fi

# The merged side branch is cut off after its last commit, so the unsigned
# commit is hidden while main and feature still share a merge base.
r=$(new_repo shallow-side-branch)
git -C "$r" commit -qs --allow-empty -m "feature work"
git -C "$r" checkout -q -b side main
git -C "$r" commit -q --allow-empty -m "missing sign-off"
git -C "$r" commit -qs --allow-empty -m "signed off"
git -C "$r" checkout -q feature
git -C "$r" merge -q --no-ff --no-edit side
git -C "$r" rev-parse side >"$r/.git/shallow"
assert_fail_contains "shallow clone hides an unsigned commit" "$r" "in a shallow clone"

r=$(new_repo trailer-separators)
git -C "$r" config trailer.separators '#'
git -C "$r" commit -q --allow-empty -m "feature work" -m "signed-off-by: Dev <dev@example.com>"
assert_pass "local trailer.separators does not hide a sign-off" "$r" 1
git -C "$r" config trailer.separators ':#'
git -C "$r" commit -q --allow-empty -m "feature work" -m "Signed-off-by# Dev <dev@example.com>"
assert_fail_contains "local trailer.separators does not add a sign-off" "$r" "$(git -C "$r" rev-parse --short HEAD) (author email: dev@example.com)"

r=$(new_repo trailer-alias)
git -C "$r" config trailer.sob.key 'Signed-off-by: '
git -C "$r" commit -q --allow-empty -m "feature work" -m "signed-off-by: Dev <dev@example.com>"
assert_pass "local trailer alias does not hide a sign-off" "$r" 1
git -C "$r" commit -q --allow-empty -m "feature work" -m "Reviewed-by: Dev <dev@example.com>"
assert_fail_contains "another trailer is not a sign-off" "$r" "$(git -C "$r" rev-parse --short HEAD) (author email: dev@example.com)"

r=$(new_repo trailer-alias-from-sign-off)
git -C "$r" config trailer.signed-off-by.key 'Reviewed-by: '
git -C "$r" commit -q --allow-empty -m "feature work" -m "Signed-off-by: Dev <dev@example.com>"
assert_pass "alias that renames sign-offs does not hide one" "$r" 1

r=$(new_repo trailer-alias-to-sign-off)
git -C "$r" config trailer.co-authored-by.key 'Signed-off-by: '
git -C "$r" commit -q --allow-empty -m "feature work" -m "Co-authored-by: Dev <dev@example.com>"
assert_fail_contains "alias that renames another trailer does not add a sign-off" "$r" "(author email: dev@example.com)"

r=$(new_repo divider)
git -C "$r" commit -q --allow-empty -m "feature work" -m "---" -m "Signed-off-by: Dev <dev@example.com>"
assert_pass "a --- line does not hide a sign-off" "$r" 1

r=$(new_repo comment-char)
git -C "$r" commit -q --allow-empty -s -m "feature work"
git -C "$r" config core.commentChar S
assert_pass "local core.commentChar does not hide a sign-off" "$r" 1

r=$(new_repo mixed-paragraph)
git -C "$r" config trailer.sob.key 'Signed-off-by: '
git -C "$r" commit -q --allow-empty -m "feature work" -m $'some prose\nmore prose\nsigned-off-by: Dev <dev@example.com>'
assert_fail_contains "local trailer alias does not turn prose into trailers" "$r" "(author email: dev@example.com)"

# Settings from outside the repository must not add a sign-off either.
r=$(new_repo outside-config)
git -C "$r" commit -q --allow-empty -m "feature work" -m "Co-authored-by: Dev <dev@example.com>"
printf '[trailer "co-authored-by"]\n\tkey = "Signed-off-by: "\n' >"${TMP_DIR}/alias.cfg"
GIT_CONFIG_GLOBAL="${TMP_DIR}/alias.cfg" \
  assert_fail_contains "global trailer alias does not add a sign-off" "$r" "(author email: dev@example.com)"
GIT_CONFIG_NOSYSTEM=0 GIT_CONFIG_SYSTEM="${TMP_DIR}/alias.cfg" \
  assert_fail_contains "system trailer alias does not add a sign-off" "$r" "(author email: dev@example.com)"
GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=trailer.Signed-off-by.command GIT_CONFIG_VALUE_0='echo "Dev <dev@example.com>"' \
  assert_fail_contains "trailer command does not add a sign-off" "$r" "(author email: dev@example.com)"

# A git wrapper that prints the real result and then fails one subcommand.
real_git=$(command -v git)
mkdir "${TMP_DIR}/bin"
cat >"${TMP_DIR}/bin/git" <<EOF
#!/bin/sh
"${real_git}" "\$@" || exit
case " \$* " in *" \${FAIL_GIT} "*) echo "git \${FAIL_GIT} failed" >&2; exit 128 ;; esac
EOF
chmod +x "${TMP_DIR}/bin/git"
r=$(new_repo git-failure)
git -C "$r" commit -q -s --allow-empty -m "feature work"
for step in --is-shallow-repository --format=%B interpret-trailers; do
  export FAIL_GIT="${step}"
  PATH="${TMP_DIR}/bin:${PATH}" assert_fail_contains "git ${step} fails" "$r" "git ${step} failed"
done

exit "${FAILED}"

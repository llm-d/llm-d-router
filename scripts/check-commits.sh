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


# Exit on error
set -e

# Use the first argument as the base, default to upstream/main
BASE_BRANCH=${1:-upstream/main}

# Applies the per-commit DCO rules in .github/workflows/ci-signed-commits.yaml.
# Merge commits are skipped; the commits they bring in are checked.
RANGE="$BASE_BRANCH..HEAD"
# A shallow clone can cut off a commit that belongs to the range.
shallow=$(git rev-parse --is-shallow-repository)
if [ "$shallow" != false ]; then
    echo "Cannot check $RANGE in a shallow clone. Run git fetch --unshallow first." >&2
    exit 1
fi
COMMITS=$(git rev-list --no-merges "$RANGE" --) || {
    echo "Cannot resolve commit range $RANGE. Fetch the base branch." >&2
    exit 1
}

echo "Checking $(printf '%s' "$COMMITS" | wc -w | tr -d ' ') commits ($RANGE)..."

failed=0
# Keep the pattern in a variable for Bash 3.2's conditional parser.
email_pattern='([][A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+)'

for commit in $COMMITS; do
    HASH=$(git rev-parse --short "$commit")
    # tr instead of ${var,,}: macOS ships bash 3.2. --no-show-signature keeps
    # log.showSignature=true from mixing signature text into the output.
    author_email=$(git show -s --no-show-signature --format='%ae' "$commit")
    author_email_lc=$(printf '%s' "$author_email" | tr '[:upper:]' '[:lower:]')
    author_name=$(git show -s --no-show-signature --format='%an' "$commit")
    # CI reads trailers without a contributor's git settings, so parse the
    # message outside the repository and without system or global settings.
    message=$(git show -s --no-show-signature --format='%B' "$commit")
    trailers=$(GIT_DIR=/dev/null GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null \
        git interpret-trailers --only-trailers --only-input --no-divider <<<"$message")
    # A line that starts with a space continues the trailer above it.
    signoffs=$(printf '%s\n' "$trailers" | LC_ALL=C awk '
        /^[ \t]/ { if (keep) print; next }
        { keep = tolower($0) ~ /^signed-off-by:/ }
        keep { sub(/^[^:]*: */, ""); print }')

    # A Signed-off-by trailer must carry the author email, compared without
    # regard to case. dependabot signs off with an address other than its
    # author email, so its trailer is matched by name, as CI does.
    match=0
    while IFS= read -r line; do
        if [[ "$line" =~ $email_pattern ]] &&
            [ "$(printf '%s' "${BASH_REMATCH[1]}" | tr '[:upper:]' '[:lower:]')" = "$author_email_lc" ]; then
            match=1
        fi
        if [ "$author_name" = "dependabot[bot]" ]; then
            case "$line" in "dependabot[bot] "*) match=1 ;; esac
        fi
    done <<<"$signoffs"
    if [ "$match" -ne 1 ]; then
        echo "Missing matching Signed-off-by for $HASH (author email: $author_email)"
        failed=1
    fi
done

if [ "$failed" -eq 0 ]; then
    echo "All checked commits satisfy the DCO check."
    exit 0
fi
echo ""
echo "If a listed commit came from the base branch, fetch the upstream base and re-run with the updated ref."
echo "If $BASE_BRANCH points to a fork, pass the refreshed upstream ref as the base argument."
echo "For commits you authored, add a Signed-off-by using the listed author email. Other authors must supply their own sign-off."
exit 1

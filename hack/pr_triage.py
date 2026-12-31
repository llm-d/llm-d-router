#!/usr/bin/env python3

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

"""Check issue acceptance using repository metadata only. No PR checkout."""
import argparse
from functools import cache
import json
import os
import re
import subprocess
import sys


def references(repo, body):
    """One tracking statement per line. Ignore examples and unrelated mentions."""
    body = re.sub(r"<!--.*?(?:-->|\Z)", "", body or "", flags=re.S)
    local = re.escape(repo)
    link = re.compile(
        rf"^ {{0,3}}(?:[-*] )?(?:fix(?:es|ed)?|clos(?:e|es|ed)|resolve[sd]?|part of):?[ \t]+"
        rf"(?:(?:{local})?#|https://github\.com/{local}/issues/)([1-9][0-9]{{0,9}})(?=$|[.\s,])",
        re.I)
    ids = {}
    more = re.compile(r"[ \t]*(?:,[ \t]*(?:and[ \t]+)?|and[ \t]+)#([1-9][0-9]{0,9})(?=$|[.\s,])", re.I)
    fence = None
    for line in body.splitlines():
        if fence:
            if re.fullmatch(r" {0,3}" + fence[0] + "{" + str(len(fence)) + r",}\s*", line):
                fence = None
        elif marker := re.match(r"^ {0,3}(`{3,}|~{3,})", line):
            fence = marker[1]
        elif match := link.match(line):
            while match:
                ids[int(match[1])] = None
                match = more.match(line, match.end())
    return list(ids)


def issue_state(data):
    if data is None:
        return 'unknown', 'issue unavailable'
    if 'pull_request' in data or data.get('state') != 'open':
        return 'waiting', 'expected an open issue'
    labels = {entry['name'] for entry in data['labels']}
    triage = {name for name in labels if name == 'needs-triage' or name.startswith('triage/')}
    if triage != {'triage/accepted'}:
        return 'waiting', 'needs a triager to confirm acceptance'
    for prefix in ('kind/', 'area/'):
        if not any(name.startswith(prefix) and len(name) > len(prefix) for name in labels):
            return 'waiting', 'needs a ' + prefix + '* label'
    return 'accepted', 'accepted'


def assess(repo, pr, lookup):
    if pr['draft']:
        return 'draft', 'Draft'
    ids = references(repo, pr['body'])
    if not ids:
        return 'missing', 'Link an issue with Fixes or Part of, or confirm a trivial change with a maintainer'
    for number in ids:
        state, why = issue_state(lookup(number))
        if state != 'accepted':
            return state, f'#{number} {why}'
    return 'accepted', 'Check scope against ' + ', '.join(f'#{n}' for n in ids)


def evaluate(repo, changes, lookup, changed_issue=None):
    for pr in changes:
        if changed_issue and changed_issue not in references(repo, pr['body']):
            continue
        state, reason = assess(repo, pr, lookup)
        yield dict(number=pr['number'], sha=pr['head']['sha'], state=state,
                   title=pr.get('title', ''), reason=reason, issues=references(repo, pr['body']))


def api(path, pages=False):
    flags = ['--paginate', '--slurp'] if pages else []
    data = subprocess.check_output(['gh', 'api', '--method', 'GET', *flags, path], timeout=90)
    return json.loads(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', default=os.environ.get('GITHUB_REPOSITORY', 'llm-d/llm-d-router'))
    parser.add_argument('--report', action='store_true', help='Emit all states for the advisory workflow')
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument('--pr', type=int)
    target.add_argument('--issue', type=int)
    target.add_argument('--all', action='store_true')
    args = parser.parse_args()
    if any(n is not None and n <= 0 for n in (args.pr, args.issue)):
        parser.error('Numbers must be positive')
    base = 'repos/' + args.repo
    if args.pr:
        changes = [api(f'{base}/pulls/{args.pr}')]
    else:
        pages = api(base + '/pulls?state=open&per_page=100', pages=True)
        changes = [pr for page in pages for pr in page]

    @cache
    def lookup(number):
        try:
            return api(f'{base}/issues/{number}')
        except (subprocess.SubprocessError, ValueError):
            return None

    result = list(evaluate(args.repo, changes, lookup, args.issue))
    print(json.dumps(result))
    if args.pr and not args.report and (changes[0]['state'] != 'open' or result[0]['state'] != 'accepted'):
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())

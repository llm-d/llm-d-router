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


import unittest

from pr_triage import assess, references, evaluate

REPO = 'llm-d/llm-d-router'


def issue(*labels, state='open', **fields):
    return dict(state=state, labels=[{'name': name} for name in labels], **fields)


def accepted():
    return issue('triage/accepted', 'area/epp', 'kind/bug')


def pr(body):
    return dict(body=body, number=41, draft=False, head={'sha': 'f' * 40})


class TestTriage(unittest.TestCase):
    def test_links(self):
        body = ('Fixes #21\nPart of #23.\nCloses https://github.com/llm-d/llm-d-router/issues/27\n'
                'Resolves llm-d/llm-d-router#30\nFixes #21')
        self.assertEqual(references(REPO, body), [21, 23, 27, 30])

    def test_non_links(self):
        body = ('See #1\n<!--\nFixes #2\n-->\n~~~md\nFixes #3\n~~~\n'
                '    Fixes #4\n> Fixes #5\nPart of llm-d/llm-d#6\n'
                'Fixes https://github.com/example/other/issues/7\n```\nFixes #8\n```')
        self.assertEqual(references(REPO, body), [])

    def test_multiple_local_links(self):
        self.assertEqual(references(REPO, 'Fixes #1, #2 and #3'), [1, 2, 3])
        self.assertEqual(references(REPO, 'Part of #1. Related to #2'), [1])

    def test_missing(self):
        for body in (None, '', 'trivial', '/triage accepted', 'Fixes #'):
            self.assertEqual(assess(REPO, pr(body), {}.__getitem__)[0], 'missing')

    def test_only_accepted(self):
        for name in ('needs-triage', 'triage/needs-design', 'triage/needs-information',
                     'triage/duplicate', 'triage/not-reproducible'):
            with self.subTest(label=name):
                self.assertEqual(assess(REPO, pr('Fixes #1'), lambda n: issue(name))[0], 'waiting')

    def test_invalid(self):
        for value in (issue('triage/accepted'), issue('triage/accepted', 'kind/bug'),
                      issue('triage/accepted', 'area/epp'), issue('triage/accepted', 'needs-triage'),
                      dict(accepted(), state='closed'), dict(accepted(), pull_request={}), None):
            self.assertNotEqual(assess(REPO, pr('Fixes #1'), lambda n: value)[0], 'accepted')

    def test_acceptance_removed_restored_and_link_edited(self):
        data = {1: accepted(), 2: issue('needs-triage')}
        change = pr('Part of #1')
        def state():
            return assess(REPO, change, data.get)[0]
        self.assertEqual(state(), 'accepted')
        data[1] = issue('triage/needs-design')
        self.assertEqual(state(), 'waiting')
        data[1] = accepted()
        self.assertEqual(state(), 'accepted')
        change['body'] += '\nFixes #2'
        self.assertEqual(state(), 'waiting')
        change['body'] = 'Fixes #3'
        self.assertEqual(state(), 'unknown')

    def test_issue_event(self):
        changes = [pr('Part of #2'), pr('Fixes #3'), dict(pr('Fixes #2'), draft=True)]
        results = list(evaluate(REPO, changes, lambda n: accepted(), changed_issue=2))
        self.assertEqual([x['state'] for x in results], ['accepted', 'draft'])


if __name__ == '__main__':
    unittest.main()

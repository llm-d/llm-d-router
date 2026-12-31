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

"""Exercise the PR check with separate base and candidate trees."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

TEST = """package router
import "testing"
func TestRoute(t *testing.T) {
    t.Run("required", func(t *testing.T) {
        if !prefill { t.Fatal("bypassed") }
    })
}
"""


class InvariantCheck(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name) / "policy"
        self.head = Path(tmp.name) / "candidate"
        self.runner = base / "hack/verify_invariants.py"
        self.runner.parent.mkdir(parents=True)
        shutil.copyfile(Path(__file__).with_name(self.runner.name), self.runner)
        (base / "go.mod").write_text("module github.com/llm-d/llm-d-router\n\ngo 1.23\n")
        (base / "pkg/router").mkdir(parents=True)
        (base / "pkg/router/route.go").write_text("package router\nconst prefill = true\n")
        (base / "pkg/router/route_test.go").write_text(TEST)
        (base / "pkg/worker").mkdir()
        (base / "pkg/router/AGENTS.md").write_text("Router")
        (base / "pkg/worker/AGENTS.md").write_text("Worker")
        rule = dict(id="PD", source="https://github.com/llm-d/llm-d-router/issues/3936",
                    scope="mandatory test fixture", invariant="Require prefill",
                    consumers={"pkg/worker": {"via": "target", "effect": "dispatch"}},
                    signal="dispatch", file="pkg/router/route_test.go",
                    test="TestRoute", cases=["required"])
        (base / "pkg/router/invariants.json").write_text(json.dumps([rule]))
        shutil.copytree(base, self.head)
        self.test_file = self.head / rule["file"]
        self.rules = self.head / "pkg/router/invariants.json"

    def check(self, code, message, *args):
        result = subprocess.run([sys.executable, str(self.runner), *args], cwd=self.head,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(result.returncode, code, result.stdout)
        self.assertIn(message, result.stdout)

    def test_pass(self):
        self.check(0, "PASS PD")

    def test_missing_case(self):
        self.test_file.write_text(TEST.replace("required", "other"))
        self.check(1, "missing TestRoute/required")

    def test_skipped_case(self):
        self.test_file.write_text(TEST.replace("if !prefill", 't.Skip("disabled"); if !prefill'))
        self.check(1, "skip TestRoute/required")

    def test_removed_rule(self):
        self.rules.write_text("[]")
        self.check(1, "empty invariant registry")

    def test_context_from_consumer(self):
        self.check(0, "Owner pkg/router/AGENTS.md", "--context", "pkg/worker/handle.go")

    def test_missing_source(self):
        rules = json.loads(self.rules.read_text())
        del rules[0]["source"]
        self.rules.write_text(json.dumps(rules))
        self.check(1, "needs a source", "--context", "pkg/router")

    def test_empty_scope(self):
        rules = json.loads(self.rules.read_text())
        rules[0]["scope"] = " "
        self.rules.write_text(json.dumps(rules))
        self.check(1, "needs a scope", "--context", "pkg/router")

    def test_changed_source(self):
        rules = json.loads(self.rules.read_text())
        rules[0]["source"] = "https://example.com/changed"
        self.rules.write_text(json.dumps(rules))
        self.check(1, "changed source")

    def test_evidence_visible_from_consumer(self):
        self.check(0, "issues/3936", "--context", "pkg/worker")

    def test_unknown_path(self):
        self.check(0, "No registered invariant", "--context", "pkg/worker2/handle.go")

    def test_removed_consumer(self):
        rules = json.loads(self.rules.read_text())
        del rules[0]["consumers"]
        self.rules.write_text(json.dumps(rules))
        self.check(1, "removed an inherited obligation")

    def test_missing_guidance(self):
        (self.head / "pkg/worker/AGENTS.md").unlink()
        self.check(1, "missing component guidance")

    def test_duplicate_id(self):
        shutil.copy(self.rules, self.head / "pkg/worker/invariants.json")
        self.check(1, "duplicate invariant ID")

    def test_weakened_assertion(self):
        (self.head / "pkg/router/route.go").write_text("package router\nconst prefill = false\n")
        self.test_file.write_text(TEST.replace("!prefill", "false"))
        self.check(1, "bypassed")


if __name__ == "__main__":
    unittest.main()

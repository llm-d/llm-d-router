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

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import go_bench_baseline as baseline


HEADERS = "goos: linux\ngoarch: amd64\ncpu: AMD EPYC 9V74\n"


class GoBenchBaselineTests(unittest.TestCase):
    def test_same_machine_across_packages(self):
        other = "pkg: example.org/other\ncpu:  AMD EPYC  9V74  \n    cpu: log message\n"
        self.assertEqual(
            baseline.timing_suite(HEADERS + other), "Go time (ns/op) - linux/amd64 - AMD EPYC 9V74"
        )

    def test_separate_histories(self):
        for old, new in (("9V74", "7763"), ("amd64", "arm64"), ("linux", "darwin")):
            with self.subTest(new=new):
                self.assertNotEqual(
                    baseline.timing_suite(HEADERS), baseline.timing_suite(HEADERS.replace(old, new))
                )

    def test_missing_or_conflicting_headers(self):
        for header in HEADERS.splitlines():
            key = header.split(":")[0]
            with self.subTest(key=key):
                self.assertIsNone(baseline.timing_suite(HEADERS.replace(header, "")))
                self.assertIsNone(baseline.timing_suite(HEADERS.replace(header, key + ":   ")))
                self.assertIsNone(baseline.timing_suite(HEADERS + key + ": other\n"))

    def run_step(self, raw, entries=None, *, history_text=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_file, history = root / "raw", root / "history.json"
            output, summary = root / "output", root / "summary"
            input_file.write_text(raw)
            output.touch()
            if entries is not None:
                history_text = json.dumps({"entries": entries})
            if history_text is not None:
                history.write_text(history_text)
            with mock.patch.dict(
                os.environ, GITHUB_OUTPUT=str(output), GITHUB_STEP_SUMMARY=str(summary), GITHUB_SHA="current"
            ):
                baseline.main([str(input_file), str(history)])
            return output.read_text(), summary.read_text()

    def test_seed_without_cross_cpu_or_same_commit_fallback(self):
        suite = baseline.timing_suite(HEADERS)
        other = baseline.timing_suite(HEADERS.replace("9V74", "7763"))
        old = [{"commit": {"id": "old"}, "date": 0}]
        for entries in (None, {"Benchmark": old, other: old}, {suite: [{"commit": {"id": "current"}}]}):
            with self.subTest(entries=entries):
                output, summary = self.run_step(HEADERS, entries)
                self.assertEqual(output, f"suite={suite}\n")
                self.assertIn("No matching baseline", summary)

    def test_latest_different_commit_in_same_suite(self):
        suite = baseline.timing_suite(HEADERS)
        runs = [
            {"commit": {"id": "first"}, "date": 0},
            {"commit": {"id": "previous"}, "date": 86400000},
            {"commit": {"id": "current"}, "date": 172800000},
        ]
        output, summary = self.run_step(HEADERS, {suite: runs})
        self.assertEqual(output, f"suite={suite}\n")
        self.assertIn("1970-01-02", summary)
        self.assertIn("previous", summary)

    def test_invalid_history_keeps_timing_suite(self):
        suite = baseline.timing_suite(HEADERS)
        for history in (
            '{"entries":',
            '{"entries": null}',
            json.dumps({"entries": {suite: [{"commit": {"id": "previous"}}]}}),
            json.dumps({"entries": {suite: [{"commit": {"id": "previous"}, "date": "invalid"}]}}),
            json.dumps({"entries": {suite: [{"commit": {"id": "previous"}, "date": 10**30}]}}),
        ):
            with self.subTest(history=history), redirect_stdout(io.StringIO()) as log:
                output, summary = self.run_step(HEADERS, history_text=history)
                self.assertEqual(output, f"suite={suite}\n")
                self.assertIn("Could not read baseline details", summary)
                self.assertIn(f"::warning::{summary.strip()}", log.getvalue())

    def test_unknown_machine_does_not_create_a_shared_history(self):
        with redirect_stdout(io.StringIO()) as log:
            output, summary = self.run_step("pkg: example.org/test\n")
        self.assertIn(f"::warning::{summary.strip()}", log.getvalue())
        self.assertEqual(output, "")
        self.assertIn("Skipping ns/op", summary)


if __name__ == "__main__":
    unittest.main()

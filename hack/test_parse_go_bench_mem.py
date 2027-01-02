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

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import parse_go_bench_mem as parser


SAMPLE_OUTPUT = """goos: linux
goarch: amd64
pkg: github.com/llm-d/llm-d-router/pkg/epp/handlers
cpu: Intel(R) Xeon(R) CPU @ 2.20GHz
BenchmarkRewriteModelName/equal_length-24         \t       1\t      3858 ns/op\t       0 B/op\t       0 allocs/op
BenchmarkHandleRequestHeadersAndMutate/20headers-24\t  100000\t    134824 ns/op\t    6528 B/op\t      56 allocs/op
pkg: github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/benchmark
BenchmarkFlowController_FullPath-24               \t   10000\t   1589575 ns/op\t     629.0 d/s\t   21568 B/op\t     473 allocs/op
BenchmarkProcessInFlightRetainedHeap/body=4KiB-24 \t       1\t  72210491 ns/op\t   22442 alloc-B/stream\t    6562 retained-B/stream
pkg: github.com/llm-d/llm-d-router/pkg/epp/datalayer
BenchmarkNoMemFlag                                \t    5000\t       420 ns/op
PASS
"""


class ParseGoBenchMemTests(unittest.TestCase):
    def test_extracts_bytes_and_allocs_with_multi_package_suffixes(self):
        bytes_entries, allocs_entries = parser.parse_go_bench_mem(SAMPLE_OUTPUT)

        self.assertEqual(
            bytes_entries,
            [
                {
                    "name": "BenchmarkRewriteModelName/equal_length (github.com/llm-d/llm-d-router/pkg/epp/handlers)",
                    "unit": "B/op",
                    "value": 0.0,
                    "extra": "1 times\n24 procs",
                },
                {
                    "name": "BenchmarkHandleRequestHeadersAndMutate/20headers (github.com/llm-d/llm-d-router/pkg/epp/handlers)",
                    "unit": "B/op",
                    "value": 6528.0,
                    "extra": "100000 times\n24 procs",
                },
                {
                    "name": "BenchmarkFlowController_FullPath (github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/benchmark)",
                    "unit": "B/op",
                    "value": 21568.0,
                    "extra": "10000 times\n24 procs",
                },
            ],
        )
        self.assertEqual(
            allocs_entries,
            [
                {
                    "name": "BenchmarkRewriteModelName/equal_length (github.com/llm-d/llm-d-router/pkg/epp/handlers)",
                    "unit": "allocs/op",
                    "value": 0.0,
                    "extra": "1 times\n24 procs",
                },
                {
                    "name": "BenchmarkHandleRequestHeadersAndMutate/20headers (github.com/llm-d/llm-d-router/pkg/epp/handlers)",
                    "unit": "allocs/op",
                    "value": 56.0,
                    "extra": "100000 times\n24 procs",
                },
                {
                    "name": "BenchmarkFlowController_FullPath (github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/benchmark)",
                    "unit": "allocs/op",
                    "value": 473.0,
                    "extra": "10000 times\n24 procs",
                },
            ],
        )

    def test_single_package_omits_package_suffix_and_filters_invalid_values(self):
        single = (
            "pkg: github.com/llm-d/llm-d-router/pkg/epp/handlers\n"
            "BenchmarkValid-8\t100\t10 ns/op\t128.5 B/op\t2 allocs/op\n"
            "BenchmarkBad-8\t100\t10 ns/op\tNaN B/op\t-1 allocs/op\n"
        )
        bytes_entries, allocs_entries = parser.parse_go_bench_mem(single)
        self.assertEqual(len(bytes_entries), 1)
        self.assertEqual(bytes_entries[0]["name"], "BenchmarkValid")
        self.assertAlmostEqual(bytes_entries[0]["value"], 128.5)
        self.assertEqual(len(allocs_entries), 1)
        self.assertEqual(allocs_entries[0]["value"], 2.0)

    def test_ignores_indented_pkg_lines_from_test_logs(self):
        output = (
            "pkg: github.com/llm-d/llm-d-router/pkg/epp/handlers\n"
            "    foo_test.go:12: pkg: fake\n"
            "    pkg: fake\n"
            "BenchmarkReal-8\t100\t10 ns/op\t64 B/op\t1 allocs/op\n"
        )
        bytes_entries, allocs_entries = parser.parse_go_bench_mem(output)
        self.assertEqual(len(bytes_entries), 1)
        self.assertEqual(bytes_entries[0]["name"], "BenchmarkReal")
        self.assertEqual(bytes_entries[0]["value"], 64.0)
        self.assertEqual(len(allocs_entries), 1)
        self.assertEqual(allocs_entries[0]["name"], "BenchmarkReal")
        self.assertEqual(allocs_entries[0]["value"], 1.0)

    def test_exclude_leaves_out_matching_benchmarks(self):
        output = (
            "pkg: github.com/llm-d/llm-d-router/pkg/kvcache\n"
            "BenchmarkMatchBlockKeys/keys=3750/pods=96-4\t826\t1263685 ns/op\t32754 B/op\t225 allocs/op\n"
            "BenchmarkMatchBlockKeysWithWriters-4\t460\t2536187 ns/op\t624028 B/op\t6401 allocs/op\n"
        )
        bytes_entries, allocs_entries = parser.parse_go_bench_mem(
            output, exclude=["^BenchmarkMatchBlockKeysWithWriters$"]
        )
        self.assertEqual([e["name"] for e in bytes_entries], ["BenchmarkMatchBlockKeys/keys=3750/pods=96"])
        self.assertEqual([e["name"] for e in allocs_entries], ["BenchmarkMatchBlockKeys/keys=3750/pods=96"])

    def test_cli_exclude_may_be_given_more_than_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            raw_path = tmp_dir / "bench-raw.txt"
            bytes_path = tmp_dir / "bench-bytes.json"
            allocs_path = tmp_dir / "bench-allocs.json"
            raw_path.write_text(SAMPLE_OUTPUT)

            with mock.patch("builtins.print"):
                rc = parser.main([
                    "--input", str(raw_path),
                    "--bytes-output", str(bytes_path),
                    "--allocs-output", str(allocs_path),
                    "--exclude", "^BenchmarkRewriteModelName/",
                    "--exclude", "^BenchmarkFlowController_FullPath$",
                ])

            self.assertEqual(rc, 0)
            want = ["BenchmarkHandleRequestHeadersAndMutate/20headers (github.com/llm-d/llm-d-router/pkg/epp/handlers)"]
            self.assertEqual([e["name"] for e in json.loads(bytes_path.read_text())], want)
            self.assertEqual([e["name"] for e in json.loads(allocs_path.read_text())], want)

    def test_cli_writes_json_and_github_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            raw_path = tmp_dir / "bench-raw.txt"
            bytes_path = tmp_dir / "bench-bytes.json"
            allocs_path = tmp_dir / "bench-allocs.json"
            gh_output = tmp_dir / "gh_output.txt"
            raw_path.write_text(SAMPLE_OUTPUT)

            with (
                mock.patch.dict(os.environ, {"GITHUB_OUTPUT": str(gh_output)}),
                mock.patch("builtins.print"),
            ):
                rc = parser.main([
                    "--input", str(raw_path),
                    "--bytes-output", str(bytes_path),
                    "--allocs-output", str(allocs_path),
                ])

            self.assertEqual(rc, 0)
            self.assertEqual(len(json.loads(bytes_path.read_text())), 3)
            self.assertEqual(len(json.loads(allocs_path.read_text())), 3)
            self.assertEqual(gh_output.read_text(), "has_bytes=true\nhas_allocs=true\n")

    def test_cli_reports_false_flags_when_no_mem_entries_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            raw_path = tmp_dir / "bench-raw.txt"
            bytes_path = tmp_dir / "bench-bytes.json"
            allocs_path = tmp_dir / "bench-allocs.json"
            gh_output = tmp_dir / "gh_output.txt"
            raw_path.write_text("pkg: example.com/pkg\nBenchmarkFast-4\t100\t10 ns/op\n")

            with (
                mock.patch.dict(os.environ, {"GITHUB_OUTPUT": str(gh_output)}),
                mock.patch("builtins.print"),
            ):
                rc = parser.main([
                    "--input", str(raw_path),
                    "--bytes-output", str(bytes_path),
                    "--allocs-output", str(allocs_path),
                ])

            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(bytes_path.read_text()), [])
            self.assertEqual(json.loads(allocs_path.read_text()), [])
            self.assertEqual(gh_output.read_text(), "has_bytes=false\nhas_allocs=false\n")


if __name__ == "__main__":
    unittest.main()

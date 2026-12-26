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

"""Parse Go benchmark output (-benchmem) into github-action-benchmark customSmallerIsBetter JSON."""

import argparse
import json
import math
import os
import re
import sys

BENCH_LINE_RE = re.compile(r"^(Benchmark\S+?)(?:-(\d+))?\s+(\d+)\s+(.+)$")


def _parse_finite_nonneg(raw):
    try:
        value = float(raw)
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def parse_go_bench_mem(text, exclude=()):
    """Return (bytes_entries, allocs_entries) formatted for customSmallerIsBetter.

    A benchmark whose name matches one of the exclude patterns is left out.
    """
    excluded = [re.compile(pattern) for pattern in exclude]
    current_pkg = ""
    raw_rows = []
    seen_pkgs = set()

    for line in (text or "").splitlines():
        if line.startswith("pkg:"):
            current_pkg = line[4:].strip()
            if current_pkg:
                seen_pkgs.add(current_pkg)
            continue

        match = BENCH_LINE_RE.match(line.rstrip())
        if not match:
            continue

        name, procs, iters, remainder = match.groups()
        if any(pattern.search(name) for pattern in excluded):
            continue
        pieces = remainder.split()
        metrics = {}
        for idx in range(0, len(pieces) - 1, 2):
            unit = pieces[idx + 1]
            if unit in ("B/op", "allocs/op"):
                val = _parse_finite_nonneg(pieces[idx])
                if val is not None:
                    metrics[unit] = val

        if not metrics:
            continue

        extra = f"{iters} times\n{procs} procs" if procs is not None else f"{iters} times"
        raw_rows.append((current_pkg, name, extra, metrics))

    multi_pkg = len(seen_pkgs) > 1
    bytes_entries = []
    allocs_entries = []

    for pkg, name, extra, metrics in raw_rows:
        bench_name = f"{name} ({pkg})" if multi_pkg and pkg and pkg not in name else name
        if "B/op" in metrics:
            bytes_entries.append({
                "name": bench_name,
                "unit": "B/op",
                "value": metrics["B/op"],
                "extra": extra,
            })
        if "allocs/op" in metrics:
            allocs_entries.append({
                "name": bench_name,
                "unit": "allocs/op",
                "value": metrics["allocs/op"],
                "extra": extra,
            })

    return bytes_entries, allocs_entries


def write_json(path, entries):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w") as f:
        json.dump(entries, f, indent=2)
        f.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Extract B/op and allocs/op from Go benchmark output for github-action-benchmark."
    )
    parser.add_argument("--input", required=True, help="Path to raw `go test -benchmem` output")
    parser.add_argument("--bytes-output", required=True, help="Output JSON path for B/op entries")
    parser.add_argument("--allocs-output", required=True, help="Output JSON path for allocs/op entries")
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="REGEX",
        help="Leave out benchmarks whose name matches REGEX; may be given more than once",
    )
    args = parser.parse_args(argv)

    with open(args.input, "r") as f:
        raw_text = f.read()

    bytes_entries, allocs_entries = parse_go_bench_mem(raw_text, args.exclude)
    write_json(args.bytes_output, bytes_entries)
    write_json(args.allocs_output, allocs_entries)

    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a") as f:
            f.write(f"has_bytes={'true' if bytes_entries else 'false'}\n")
            f.write(f"has_allocs={'true' if allocs_entries else 'false'}\n")

    print(f"Extracted {len(bytes_entries)} B/op and {len(allocs_entries)} allocs/op benchmark entries.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

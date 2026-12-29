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

"""Select the github-action-benchmark timing history for this runner."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path


def timing_suite(text):
    fields = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if not sep or key not in ("goos", "goarch", "cpu"):
            continue
        value = " ".join(value.split())
        if not value or (key in fields and fields[key] != value):
            return None
        fields[key] = value

    if len(fields) != 3:
        return None
    return f"Go time (ns/op) - {fields['goos']}/{fields['goarch']} - {fields['cpu']}"


def describe_baseline(history, suite, sha):
    # github-action-benchmark compares with the last different commit in the named suite.
    if history.exists():
        runs = json.loads(history.read_text())["entries"].get(suite, [])
        for run in reversed(runs):
            commit = run["commit"]["id"]
            if commit != sha:
                date = datetime.fromtimestamp(run["date"] / 1000, timezone.utc).date()
                return f"{suite} baseline from {date} UTC (`{commit[:12]}`)."
    return f"{suite}. No matching baseline for this run."


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("history", type=Path)
    args = parser.parse_args(argv)

    suite = timing_suite(args.input.read_text())
    if suite:
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            print(f"suite={suite}", file=output)

        # The action can seed a new history when it cannot parse the JSON.
        sha = os.environ["GITHUB_SHA"]
        try:
            message = describe_baseline(args.history, suite, sha)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
            message = f"Could not read baseline details for {suite} from {args.history}."
            print(f"::warning::{message}")
    else:
        message = "Skipping ns/op comparison because goos, goarch or cpu is missing or inconsistent."
        print(f"::warning::{message}")

    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
        print(message, file=summary)


if __name__ == "__main__":
    main()

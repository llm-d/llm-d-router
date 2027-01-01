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

"""Run the router invariants against the checkout in the working directory."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def registry(root):
    rules = {}
    for path in sorted((root / "pkg").rglob("invariants.json")):
        owner = str(path.parent.relative_to(root))
        for rule in json.loads(path.read_text()):
            key = rule["id"]
            if not key or key in rules:
                raise ValueError(f"empty or duplicate invariant ID in {path}: {key}")
            if not rule["invariant"] or not rule["signal"]:
                raise ValueError(f"{key} needs an invariant and signal")
            for field in ("source", "scope"):
                if not isinstance(rule.get(field), str) or not rule[field].strip():
                    raise ValueError(f"{key} needs a {field}")
            rule["owner"] = owner
            consumers = rule.setdefault("consumers", {})
            if not isinstance(consumers, dict) or owner in consumers:
                raise ValueError(f"{key} invalid consumers")
            for peer, relation in consumers.items():
                if not relation["via"] or not relation["effect"]:
                    raise ValueError(f"{key} missing relation to {peer}")
            for component in [owner, *consumers]:
                if (not re.fullmatch(r"pkg/(?:[\w-]+/)*[\w-]+", component)
                        or not (root / component / "AGENTS.md").is_file()):
                    raise ValueError(f"{key} missing component guidance for {component}")
            for source in rule.setdefault("inputs", []):
                if not re.fullmatch(r"pkg/(?:[\w-]+/)*[\w-]+\.go", source) or not (root / source).is_file():
                    raise ValueError(f"{key} missing input {source}")
            if not re.fullmatch(r"pkg/(?:[\w-]+/)+\w+_test\.go", rule["file"]):
                raise ValueError(f"{key} needs a package test file")
            if not (root / rule["file"]).is_file():
                raise ValueError(f"{key} missing {rule['file']}")
            if not re.fullmatch(r"Test\w+", rule["test"]) or not isinstance(rule["cases"], list):
                raise ValueError(f"{key} needs a Go test and a list of cases")
            rules[key] = rule
    if not rules:
        raise ValueError("empty invariant registry")
    return rules


def context(rules, paths):
    """Look up both ends of each contract without selecting a subset of CI tests."""
    shown = set()
    for path in paths:
        matched = False
        for key, rule in rules.items():
            components = [rule["owner"], *rule["consumers"]]
            if not (any(path.is_relative_to(c) for c in components)
                    or str(path) in [rule["file"], *rule["inputs"]]):
                continue
            matched = True
            if key in shown:
                continue
            shown.add(key)
            print(key, rule["invariant"])
            print("  Scope", rule["scope"])
            print("  Source", rule["source"])
            print("  Owner", rule["owner"] + "/AGENTS.md")
            for peer, relation in rule["consumers"].items():
                print("  Consumer", peer + "/AGENTS.md", "via", relation["via"])
                print("   ", relation["effect"])
            print("  Test", rule["file"], rule["test"])
            print("  Signal", rule["signal"])
        if not matched:
            print("No registered invariant for", path)


def check_results(rules, events):
    results = {}
    for event in events:
        action = event["Action"]
        if action in ("pass", "skip", "fail") and "Test" in event:
            results[event["Package"], event["Test"]] = action
        if action in ("output", "build-output"):
            print(event["Output"], end="")

    ok = True
    for key, rule in rules.items():
        package = "github.com/llm-d/llm-d-router/" + str(Path(rule["file"]).parent)
        test = rule["test"]
        required = [test] + [test + "/" + case for case in rule["cases"]]
        bad = {name: results.get((package, name), "missing") for name in required
               if results.get((package, name)) != "pass"}
        print("FAIL" if bad else "PASS", key, rule["invariant"])
        for name, status in bad.items():
            print(f"  {status} {name}")
        if bad:
            print(" ", rule["signal"])
            ok = False
    return ok


def run(rules, overlay):
    packages = sorted({"./" + str(Path(r["file"]).parent) for r in rules.values()})
    tests = "|".join(sorted({r["test"] for r in rules.values()}))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "overlay.json"
        path.write_text(json.dumps({"Replace": overlay}))
        cmd = ["go", "test", "-json", "-race", "-mod=readonly", "-count=1",
               "-tags=invariants", "-overlay=" + str(path), "-run", f"^({tests})$", *packages]
        result = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, check=False)
        ok = check_results(rules, map(json.loads, result.stdout.splitlines()))
        return ok and result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", nargs="+", type=Path, help="Look up repository-relative paths without running tests")
    args = parser.parse_args()
    # In CI the runner lives in a separate checkout of the PR base.
    base = Path(__file__).resolve().parents[1]
    head = Path.cwd()
    proposed = registry(head)
    if args.context:
        context(proposed, args.context)
        return True
    inherited = registry(base)
    overlay = {}
    for key, rule in inherited.items():
        if key not in proposed or any(not set(rule[k]) <= set(proposed[key][k])
                                      for k in ("cases", "consumers", "inputs")):
            raise ValueError(f"{key} removed an inherited obligation")
        for field in ("owner", "scope", "source"):
            if rule[field] != proposed[key][field]:
                raise ValueError(f"{key} changed {field} of an inherited obligation")
        file = rule["file"]
        if (base / file).read_bytes() != (head / file).read_bytes():
            overlay[str(head / file)] = str(base / file)

    ok = True
    if overlay or inherited != proposed:
        print("Checking inherited tests against the candidate code")
        ok = run(inherited, overlay)
    return run(proposed, {}) and ok


if __name__ == "__main__":
    try:
        sys.exit(0 if main() else 1)
    except (OSError, ValueError, TypeError, KeyError) as err:
        sys.exit(f"Invariant check failed: {err}")

"""Run one load profile and report the gate's own accounting around it.

Wraps load.py with before/after snapshots of the router's flow-control
counters and each engine's KV counters, so a run reports the two things the
starvation bug is about: how many requests finished, and how many the gate
dropped because their lease ran out.
"""

import argparse
import os
import re
import subprocess
import sys
import urllib.request

OUTCOMES = ("Dispatched", "RejectedCapacity", "RejectedNoEndpoints",
            "RejectedOther", "EvictedTTL", "EvictedNoEndpoints",
            "EvictedContextCancelled", "EvictedOther")

ENGINE_FIELDS = ("vllm:prompt_tokens_total", "vllm:generation_tokens_total",
                 "vllm:nixl_xfer_time_seconds_count",
                 "vllm:num_preemptions_total",
                 "vllm:request_success_total",
                 # The prefill engine counts the requests whose KV blocks
                 # expired before the decode engine read them. The decode
                 # engine counts the reads it declined because the lease had
                 # expired, and the notifications that arrived for a request it
                 # had already dropped. vLLM reports these only with the
                 # NixlConnector, and only from the release that added each.
                 "vllm:nixl_num_kv_expired_reqs",
                 "vllm:nixl_num_declined_expired_reads",
                 "vllm:nixl_num_notifications_after_expiry")


def spellings(field):
    """Both names a counter can carry.

    prometheus_client appends _total to a counter, so which spelling an engine
    publishes depends on the frontend that registered it. Reading one spelling
    reports a counter that is present as absent.
    """
    base = field[:-len("_total")] if field.endswith("_total") else field
    return (base, base + "_total")


def scrape(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            return resp.read().decode("utf-8", "replace")
    except Exception as exc:  # noqa: BLE001 - a down target is a reportable state
        return f"# unreachable: {exc}\n"


def flow_outcomes(text):
    """Map outcome label to its counter value."""
    found = {}
    for line in text.splitlines():
        if not line.startswith("llm_d_epp_flow_control_requests_total"):
            continue
        match = re.search(r'outcome="([^"]+)"', line)
        if match:
            found[match.group(1)] = found.get(match.group(1), 0.0) + float(line.rsplit(None, 1)[1])
    return found


def engine_counters(text):
    found = {}
    for line in text.splitlines():
        for field in ENGINE_FIELDS:
            for name in spellings(field):
                if line.startswith(name + "{") or line.startswith(name + " "):
                    found[field] = found.get(field, 0.0) + float(line.rsplit(None, 1)[1])
                    break
    return found


def absent(before, after, field):
    """A counter neither snapshot carried, which the engine does not publish."""
    return field not in before and field not in after


def snapshot(router_url, engines):
    return {
        "flow": flow_outcomes(scrape(router_url)),
        "engines": {name: engine_counters(scrape(url)) for name, url in engines.items()},
    }


def delta(before, after, keys):
    return {k: after.get(k, 0.0) - before.get(k, 0.0) for k in keys}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True, help="name of the build under test")
    p.add_argument("--router-metrics", default="http://127.0.0.1:9090/metrics")
    p.add_argument("--engine", action="append", default=[],
                   metavar="NAME=URL", help="repeatable, e.g. prefill=http://127.0.0.1:8001/metrics")
    p.add_argument("--json-out", default=None)
    args, load_args = p.parse_known_args()

    engines = dict(spec.split("=", 1) for spec in args.engine)
    # argparse leaves the "--" separator in the passthrough list.
    while load_args and load_args[0] == "--":
        load_args = load_args[1:]

    before = snapshot(args.router_metrics, engines)
    here = os.path.dirname(os.path.abspath(__file__))
    cmd = [sys.executable, "-I", os.path.join(here, "load.py"), *load_args]
    if args.json_out:
        cmd += ["--json-out", args.json_out]
    print(f"### {args.label}")
    print("$ " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=here)
    after = snapshot(args.router_metrics, engines)

    print("\nflow control (delta)")
    flow = delta(before["flow"], after["flow"], OUTCOMES)
    for name in OUTCOMES:
        if flow[name]:
            print(f"  {name:26s} {flow[name]:10.0f}")
    if not any(flow.values()):
        print("  (no change)")

    for name in engines:
        print(f"\nengine {name} (delta)")
        eng = delta(before["engines"][name], after["engines"][name], ENGINE_FIELDS)
        for field in ENGINE_FIELDS:
            if absent(before["engines"][name], after["engines"][name], field):
                print(f"  {field:48s}    not published")
            else:
                print(f"  {field:48s} {eng[field]:10.1f}")

    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())

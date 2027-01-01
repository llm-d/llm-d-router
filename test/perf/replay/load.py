"""Open-loop load generator for the llm-d P/D rig.

Replays an identical arrival schedule against any router build, so runs on
different commits are comparable. Reports what the starvation bug is about:
how many submitted requests ever finished.
"""

import argparse
import asyncio
import json
import random
import re
import time


def arrivals(rate, burst_rate, burst_start, burst_len, duration, seed):
    """Poisson arrival times, with a burst window at a higher rate.

    Returns a list of (offset_seconds, prompt_index). Deterministic for a seed,
    so every build under test sees the same schedule.
    """
    rng = random.Random(seed)
    times, t = [], 0.0
    while t < duration:
        in_burst = burst_start <= t < burst_start + burst_len
        lam = burst_rate if in_burst else rate
        t += rng.expovariate(lam)
        if t < duration:
            times.append(t)
    return [(t, i) for i, t in enumerate(times)]


def prompt_for(index, prompt_tokens):
    """A distinct prompt per request, so prefix caching cannot collapse them."""
    head = f"Request {index}. "
    filler = " ".join(f"w{(index * 7 + k) % 997}" for k in range(prompt_tokens))
    return head + filler + " Summarize the above in one sentence:"


async def one(session, url, model, index, prompt_tokens, output_tokens, timeout, out, scheduled, start):
    import aiohttp

    body = {
        "model": model,
        "prompt": prompt_for(index, prompt_tokens),
        "max_tokens": output_tokens,
        "stream": True,
        "temperature": 0.0,
    }
    sent = time.perf_counter()
    rec = {"index": index, "sent": sent, "scheduled": scheduled,
           "late": (sent - start) - scheduled,
           "ttft": None, "done": None, "tokens": 0, "status": None, "error": None}
    out.append(rec)
    try:
        async with session.post(url, json=body,
                                timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
            rec["status"] = resp.status
            if resp.status != 200:
                rec["error"] = (await resp.text())[:200]
                return
            async for raw in resp.content:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                text = (chunk.get("choices") or [{}])[0].get("text") or ""
                if text:
                    if rec["ttft"] is None:
                        rec["ttft"] = time.perf_counter() - sent
                    rec["tokens"] += 1
            rec["done"] = time.perf_counter() - sent
    except asyncio.TimeoutError:
        rec["error"] = "client-timeout"
    except Exception as exc:  # noqa: BLE001 - any transport failure is a datum
        rec["error"] = f"{type(exc).__name__}: {exc}"


async def drive(args):
    import aiohttp
    schedule = arrivals(args.rate, args.burst_rate, args.burst_start,
                        args.burst_len, args.duration, args.seed)
    url = f"{args.base_url}/v1/completions"
    out, tasks = [], []
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn) as session:
        start = time.perf_counter()
        for offset, index in schedule:
            delay = offset - (time.perf_counter() - start)
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(
                one(session, url, args.model, index, args.prompt_tokens,
                    args.output_tokens, args.timeout, out, offset, start)))
        submitted_for = time.perf_counter() - start
        print(f"submitted {len(tasks)} requests over {submitted_for:.1f}s; "
              f"draining up to {args.drain}s", flush=True)
        await asyncio.wait(tasks, timeout=args.drain)
    return schedule, out, time.perf_counter() - start


def normalize(message):
    """Collapse per-request identifiers so failures group by cause."""
    return re.sub(r"[0-9a-f]{8}-[0-9a-f-]{27,}", "<id>", message)[:160]


def pct(values, q):
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def classify(records):
    """Split records into the buckets the headline numbers are built from.

    A request whose stream closed cleanly after zero tokens is not a failure
    the transport can see, and it is not a request that was served either. The
    starvation this runner measures shows up exactly there: a declined expired
    read returns a well-formed empty response.

    An empty response returns quickly because nothing was generated, so it
    stays out of the latency and time-to-first-token percentiles. Counting it
    there lets a build that starves more requests report a lower p50.

    Returns (served, empty, failed).
    """
    served, empty, failed = [], [], []
    for r in records:
        if r["done"] is None:
            failed.append(r)
        elif r["tokens"] > 0:
            served.append(r)
        else:
            empty.append(r)
    return served, empty, failed


def report(schedule, records, wall, args):
    served, empty, failed = classify(records)
    ttfts = [r["ttft"] * 1000 for r in served if r["ttft"] is not None]
    lat = [r["done"] * 1000 for r in served]
    tokens = sum(r["tokens"] for r in served)

    print()
    print(f"submitted            {len(schedule)}")
    print(f"served               {len(served)}")
    print(f"empty (200, 0 tok)   {len(empty)}")
    print(f"unfinished           {len(failed)}")
    print(f"completion rate      {100.0 * len(served) / max(1, len(schedule)):.1f}%")
    if ttfts:
        print(f"TTFT (ms)            p50 {pct(ttfts, .50):8.1f}  "
              f"p90 {pct(ttfts, .90):8.1f}  p99 {pct(ttfts, .99):8.1f}")
    if lat:
        print(f"latency (ms)         p50 {pct(lat, .50):8.1f}  "
              f"p90 {pct(lat, .90):8.1f}  p99 {pct(lat, .99):8.1f}")
    print(f"throughput           {len(served) / wall:.2f} req/s   "
          f"{tokens / wall:.1f} output tok/s")

    lateness = [r["late"] * 1000 for r in records if r.get("late") is not None]
    if lateness:
        worst = max(lateness)
        print(f"send lateness (ms)   p50 {pct(lateness, .50):8.1f}  "
              f"p99 {pct(lateness, .99):8.1f}  max {worst:8.1f}")
        if worst > args.lateness_budget_ms:
            print(f"  WARNING: sends ran up to {worst:.0f} ms behind the schedule "
                  f"(budget {args.lateness_budget_ms:.0f} ms). Runs are not "
                  f"comparable: a slower build under test delays the sender and "
                  f"so receives less load than the schedule asks for.")

    reasons = {}
    for r in failed:
        key = normalize(r["error"]) if r["error"] else f"HTTP {r['status']}"
        reasons[key] = reasons.get(key, 0) + 1
    if reasons:
        print("\nunfinished by reason")
        for key, count in sorted(reasons.items(), key=lambda kv: -kv[1]):
            print(f"  {count:5d}  {key}")

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"args": vars(args), "records": records, "wall": wall}, f)
        print(f"\nper-request records: {args.json_out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8080")
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--rate", type=float, required=True,
                   help="steady arrivals per second")
    p.add_argument("--burst-rate", type=float, default=None,
                   help="arrivals per second inside the burst (default 3x rate)")
    p.add_argument("--burst-start", type=float, default=30.0)
    p.add_argument("--burst-len", type=float, default=20.0)
    p.add_argument("--duration", type=float, default=60.0,
                   help="seconds of arrivals")
    p.add_argument("--drain", type=float, default=180.0,
                   help="seconds to wait for in-flight requests after arrivals stop")
    p.add_argument("--prompt-tokens", type=int, default=200)
    p.add_argument("--output-tokens", type=int, default=50)
    p.add_argument("--timeout", type=float, default=240.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--lateness-budget-ms", type=float, default=50.0,
                   help="warn when a send runs this far behind its scheduled time")
    p.add_argument("--json-out", default=None)
    args = p.parse_args()
    if args.burst_rate is None:
        args.burst_rate = 3.0 * args.rate

    schedule, records, wall = asyncio.run(drive(args))
    report(schedule, records, wall, args)


if __name__ == "__main__":
    main()

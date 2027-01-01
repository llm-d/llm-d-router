# Replay runner

Sends an identical sequence of requests, at identical times, to whatever router
build is in front of it. Two builds measured this way differ only by the build.

The rig runs two vLLM engines that exchange KV over NIXL and one `cmd/router`
in front of them. No Kubernetes: `file-discovery` supplies the endpoints, so the
flow-control gate and the saturation detector run the same code they run in a
cluster.

## Requirements

- One GPU with room for two copies of a small model (a 16 GB card fits
  `Qwen/Qwen3-0.6B` twice at `GPU_FRAC=0.30`).
- `vllm` with `nixl` installed in the environment that runs it.
- Go, to build `cmd/router`.
- `aiohttp`, for the load generator.

## Running

```
./rig.sh up
python experiment.py --label main \
  --engine prefill=http://127.0.0.1:8001/metrics \
  --engine decode=http://127.0.0.1:8002/metrics \
  -- --rate 7 --duration 60 --drain 180 --json-out main.json
./rig.sh down
```

`rig.sh up` builds the router from the checked-out tree, so measuring another
build means checking it out and running `up` again. The schedule is fixed by
`--seed`, so every build receives the same arrivals.

## What a run reports

`load.py` reports what the client saw, in three buckets: `served` for a
response that carried tokens, `empty` for a response that closed cleanly with
none, and `unfinished` for a request that never completed. TTFT, latency and
throughput cover the served requests only, since an empty response returns as
soon as the engine declines the read and would otherwise lower the percentiles
of the build that starved it. The completion rate counts served requests, so a
request answered with nothing counts against it.

`experiment.py` adds the router's own accounting around the run:

- `llm_d_epp_flow_control_requests_total` by outcome. `EvictedTTL` counts the
  requests the gate dropped because their lease ran out while they waited.
- Per-engine KV counters, including `vllm:nixl_xfer_time_seconds_count`, which
  counts KV transfers and so confirms the request was disaggregated at all.
- `vllm:nixl_num_kv_expired_reqs` on the prefill engine, the requests whose KV
  blocks expired before the decode engine read them, alongside
  `vllm:nixl_num_declined_expired_reads` and
  `vllm:nixl_num_notifications_after_expiry` on the decode engine. Each is read
  under both its bare name and its `_total` form, because a counter carries the
  suffix only in the frontends that register it through `prometheus_client`. A
  counter the engine does not publish reads as `not published` rather than as
  zero, because an engine reporting no expiries and an engine reporting nothing
  are different results. Raising the prefill engine's `kv_lease_duration` is
  what a rising expiry count calls for.

## Load shape

`--rate` sets the steady arrival rate and `--burst-rate` the rate inside the
burst window, which defaults to three times `--rate` for
`--burst-len` seconds starting at `--burst-start`. Arrivals are Poisson around
those rates.

Choose `--rate` from the rig's measured capacity rather than from another
deployment's: capacity depends on the card, the model and `GPU_FRAC`.

## Send lateness

A run reports how far behind its own schedule the sender ran, and warns past
`--lateness-budget-ms`. The warning matters for comparisons: a build that
responds more slowly also delays the sender, so it receives less load than the
schedule asks for and reads better than it is. Treat a run that exceeds the
budget as not comparable.

## Tests

```
cd test/perf/replay && PYTHONPATH=. python -m unittest test_load
```

They cover the schedule rather than the measurements taken from it: that a seed
replays, that the burst window and the rate reach the arrivals, and that prompts
diverge early enough that the prefix cache cannot serve one request from
another's blocks.

## Against a cluster

`load.py` and `experiment.py` address the system under test by URL, so they
measure a deployed router as they measure a local one. Only `rig.sh` is local.

```
kubectl port-forward svc/<release>-router 8080:8080 &
kubectl port-forward svc/<release>-router 9090:9090 &
python experiment.py --label <build> \
  --router-metrics http://127.0.0.1:9090/metrics \
  --engine prefill=http://127.0.0.1:8001/metrics \
  --engine decode=http://127.0.0.1:8002/metrics \
  -- --rate 7 --duration 60 --drain 180
```

Port-forward each engine's metrics port as well to fill the per-engine columns;
without them a run still reports the client's view and the gate's outcomes.

`test/perf/run_nightly_perf.py` deploys a router on a cluster and runs
`inference-perf` against it. The two answer different questions: the nightly
job tracks one target against its own trailing median, and a replay run
compares one build against another on identical arrivals.

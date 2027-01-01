# Scheduling capture

A scheduling capture records the router's scheduling decisions for a bounded time, one NDJSON record per decision and scheduling profile, in the format `tools/doctor analyze` reads (`pkg/epp/scheduling/capture.Record`). `doctor analyze` replays a capture through cache models and prints the prefix-cache hit-rate ladder: the reuse the workload allows, what the fleet's KV capacity keeps of it, what the router's picks keep, and the hit rates the router predicted and the engines reported.

The endpoints are off by default. Enable them with `--enable-scheduling-capture`. The router refuses to start with the flag when metrics endpoint authentication is off (`--metrics-endpoint-auth=false`), and in file-discovery mode, whose metrics server has no authentication. In the [linked router](linked-router.md), `epp.enable_scheduling_capture: true` enables them, with the same two restrictions.

## Endpoints

| Path | Method | Effect |
|---|---|---|
| `/debug/capture/start` | `POST` | Starts a capture and returns its status. `409` while one runs. |
| `/debug/capture/status` | `GET` | Status of the most recent capture: state, stop reason, bounds and counters. |
| `/debug/capture/records` | `GET` | The most recent capture's records as NDJSON. On a running capture the response follows it until it stops, and closing the connection stops the capture. |
| `/debug/capture/stop` | `POST` | Stops the running capture and returns its status. |

`start` takes these query parameters:

| Parameter | Default | Meaning |
|---|---|---|
| `sampleRate` | `1` | Fraction of scheduling decisions recorded, in (0, 1]. |
| `duration` | `5m` | The capture stops after this long, at most `1h`. |
| `maxBytes` | `52428800` | The capture stops when the next decision's records would take its NDJSON past this size. No record after that is kept, so a capture has no gaps. The default is also the maximum. |
| `blockSize` | `64` | Tokens per block of the records' prompt hashes, at least 16. The default is the approximate prefix producer's. |
| `prefixMatchInfoProducerName` | `approx-prefix-cache-producer` | The prefix producer whose match a record holds as the predicted cached tokens. Set it to the name the scheduling plugins use, for example `precise-prefix-cache-producer`. If no producer has this name, the records hold no prediction. |

A capture keeps its records in memory until the next `start`. The status counts the decisions sampled, the records dropped because the write queue was full or the capture had reached `maxBytes` (`dropped`), and those whose response ended after the capture stopped (`unfinished`).

## Example

```shell
# METRICS is the router's metrics/admin server, reached with the credentials /metrics needs.
curl -X POST "$METRICS/debug/capture/start?duration=2m"
curl -N "$METRICS/debug/capture/records" > capture.ndjson
go run ./tools/doctor analyze --fleet-kv-blocks 20000 capture.ndjson
```

`records` returns when the capture stops. With several router replicas, capture each and pass all files to `doctor analyze`, which merges them by time. `--fleet-kv-blocks` counts KV-cache blocks of the capture's block size.

`doctor compare` takes two captures of the same requests, for example of two router versions:

```console
go run ./tools/doctor compare before.ndjson after.ndjson
```

It pairs the decisions of each profile in order, lists where the prompt blocks, the candidates, the endpoint or the predicted cached tokens differ, and fails if any do. It also fails on [records without block hashes](#what-a-record-holds), because nothing shows that both captures saw the same prompt.

## Where cache hits are lost

Below the ladder, `doctor analyze` prints the cached prefixes that the router's picks gave up, in the caches it replays for `Routed`:

```
LOST (longest prefix in the caches of Routed that the request did not get, in blocks)
  concurrency-detector                                     12.4%  in 310 of 5210 records
  scorers and picker                                        3.1%  in 95 of 5210 records
```

A filter is charged with the drop of the longest cached prefix across it, in the order the filters ran. When two filters remove endpoints that hold the same prefix, the later one is charged. `scorers and picker` is the rest: a candidate held a longer prefix than the picked endpoint. A role filter shows no loss, because the endpoints of the other role never serve the profile that is replayed.

## What a record holds

A record holds the request ID the router assigned, the scheduling profile, the endpoints each filter removed, the candidate endpoints the picker chose from, the picked endpoint, the prompt as prefix hashes of its token blocks (seeded with the target model and cache salt), the cached tokens the prefix producer predicted on the picked endpoint, and the `usage.prompt_tokens_details.cached_tokens` of the response. It holds no prompt text and no headers. A request that was not tokenized, or has several prompts, is recorded without hashes. A streamed response carries cached tokens only when its usage is reported, which `requestHandler.requestStreamUsage` can request.

When a request ran prefill, the response carries the prefill worker's cached tokens, because decode's own count would include the blocks it received. The prefill record holds them, next to the prediction for the same endpoint, and the decode record has none: use `doctor analyze --profile prefill`. The count can still be decode's, which makes the prefill rate read too high, if the prefill worker reports none (vLLM needs `--enable-prompt-tokens-details`), if Mooncake runs over vLLM gRPC, or if a client sends `cache_hit_threshold` with shared storage: decode goes first then, and when it meets the threshold no prefill runs. Behind the coordinator, prefill and decode are separate requests, and the decode record has decode's count.

A scheduling attempt that finds no endpoint has no record and is not in the status's `decisions`, so `doctor analyze` does not count it as failed. `llm_d_epp_scheduler_failures_total` counts these attempts by reason.

## Access control

The endpoints share the metrics/admin server with `/metrics` and [`/debug/plugins/state`](plugin_debug.md), so the same exposure rules apply. A client's service account needs RBAC for the four paths as `nonResourceURLs`, with verb `get` for `status` and `records` and `post` for `start` and `stop`. The [log-level endpoint's RBAC example](log_level_debug.md#minimal-rbac-example) shows the shape.

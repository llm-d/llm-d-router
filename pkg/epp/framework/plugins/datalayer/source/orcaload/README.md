# ORCA Load Source

**Type:** `orca-load-source` | **Stability:** Alpha

vLLM can report its load with each response, in an
[ORCA](https://github.com/cncf/xds/blob/main/xds/data/orca/v3/orca_load_report.proto)
header. `orca-load-source` asks for it and publishes the latest report of each
endpoint as its `LoadSnapshot`, the attribute that
[`load-snapshot-source`](../loadsnapshot/README.md) fills from SGLang's ZMQ
stream. It opens no connection and needs no flag on the engine.

- `PreRequest` adds `endpoint-load-metrics-format: TEXT` to a request. A client
  that sends this header itself keeps its format.
- `ResponseHeader` reads `endpoint-load-metrics` from the response, unless the proxy
  went on to another endpoint than the picked one:

  ```text
  endpoint-load-metrics: TEXT named_metrics.num_requests_running=4, named_metrics.num_requests_waiting=3, named_metrics.kv_cache_usage_perc=0.25
  ```

Reports are read only from an endpoint with one engine behind its port, which is
one `vllm:kv_cache_usage_perc` series in the scrape. With several, vLLM's Rust
frontend reports the mean of their KV-cache usage and the Python frontend one entry
per engine, while the scrape gives the maximum. Such an endpoint keeps its polled
values, and so does one that has not been scraped yet. A replica applies this to the
reports of its peers too.

## Several EPP replicas

A replica reads the responses that it routed. With `dataLayer.crossReplica`, the
replicas also share these reports, so each of them has the newest one of an
endpoint. A report carries its age, measured by the replica that read it, and
leaves the exchange when its `stalenessTTL` has passed. The clocks of the replicas
need not agree. A report that arrives late, as after a reconnect, keeps the time of its
response. Only the first ones from a replica can look newer than they are, by a second or
half of the `stalenessTTL`, whichever is more. So they do not replace a fresh report that the
receiving replica read itself. A later one replaces it when it is more than 10 ms newer,
because its time is late by the quickest delivery between the two replicas.

## Limits

- vLLM sends the header on `/v1/chat/completions` and `/v1/completions`, and only
  on responses that are not streamed.
- The Python frontend does not report running requests.
- An endpoint that gets no requests reports nothing. Keep polling as a fallback, and
  use `FreshAt` before trusting a snapshot.
- The header stays on the response that the client gets.

## Configuration

```yaml
plugins:
- type: orca-load-source
  parameters:
    stalenessTTL: 3s
    podLabelSelector: llm-d.ai/engine-type=vllm
```

| Field | Type | Default | Description |
|---|---|---|---|
| `stalenessTTL` | duration | `"3s"` | Freshness lease stamped on each `LoadSnapshot` (`FreshAt(now)`). |
| `podLabelSelector` | string | `""` | Optional Kubernetes label selector restricting which endpoints are asked. |
| `syncCrossReplicaState` | bool | `true` | Share the reports with the other EPP replicas when `dataLayer.crossReplica` configures a syncer. |

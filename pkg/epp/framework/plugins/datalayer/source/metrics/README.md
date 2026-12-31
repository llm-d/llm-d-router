# Metrics Data Source

**Type:** `metrics-data-source`

> [!NOTE]
> This plugin is enabled by default together with `core-metrics-extractor`. You do not need to explicitly declare it in your configuration, but it can be disabled if metrics collection is unnecessary. It is not injected when the config has a `multicluster-metrics-data-source`.

The Metrics Data Source is a data layer plugin that polls a Prometheus-compatible metrics endpoint of a model server and parses the response into a structured format for extraction.

## What it does

1.  Periodically (or when triggered) performs an HTTP GET request to a configured metrics endpoint (e.g., `http://<endpoint-ip>:8080/metrics`).
2.  Parses the Prometheus text format response into a `PrometheusMetricMap`. The parser reads at most 8 MiB of a response, and a response that reaches that cap fails the scrape. This applies to the pod source and the multi-cluster source. A gauge, counter or untyped family with one `TYPE` line, at most one `HELP` line, its lines together, a sample of 16 or more labels and no `_bucket`, `_sum` or `_count` suffix, such as `vllm:cache_config_info`, is cached and reused while its lines in the response stay the same. Each metrics source keeps up to 1024 such families of at most 64 KiB of text each, within an estimated 32 MiB of memory, and drops the least recently used ones first. A response in which a kept line has a quote in the metric name before its labels is parsed without the cache.
3.  Provides the parsed metrics to any registered extractors (like the `core-metrics-extractor`).

## Outputs produced

-   `PrometheusMetricType`: A map where keys are metric names and values are Prometheus `MetricFamily` objects.

## Configuration

The plugin config supports:

-   `scheme` (default "http"): The protocol scheme to use for metrics retrieval.
-   `path` (default "/metrics"): The URL path to use for metrics retrieval. The path can have a
    query string, for example `/v1/loads?format=prometheus` (see
    [SGLang load for each rank](#sglang-load-for-each-rank)).
-   `port` (int, optional): Override the endpoint inference port for metrics scrapes. On multi-port pools, set this only when one shared port exports per-rank series. Pair it with `filterByRank: true` on `core-metrics-extractor`.
-   `insecureSkipVerify` (default true): Whether to skip TLS certificate verification when using the "https" scheme.
-   `caCertPath`: PEM CA bundle to verify the target's server cert. Setting it enables verification regardless of `insecureSkipVerify`.
-   `clientCertPath` / `clientKeyPath`: client certificate for mTLS. Set both together. A rotated
    certificate is picked up without a restart; the CA bundle is read once at startup.
-   `proxyURL` (string, optional): HTTP proxy (`http://` or `https://`) that every scrape is
    sent to instead of dialing the endpoint, for model servers reachable only through a proxy,
    such as a local sidecar that adds mTLS. The request still names the endpoint, so the proxy
    reads the target from it. With the `https` scheme the proxy must accept `CONNECT`. Omit to
    dial endpoints directly.
-   `interval` (string, optional): Scrape period (e.g. `"100ms"`). Rounded to the nearest
    multiple of `--refresh-metrics-interval` (default 50ms). Omit to scrape every
    base tick. When the source runs `core-metrics-extractor`, keep the period at or below the
    `metricsStalenessThreshold` of the
    [utilization detector](../../../flowcontrol/saturationdetector/utilization/README.md).
-   `sharedScrapeTTL` (string, optional, default `"auto"`): Lets endpoints that resolve to the
    same scrape URL share one scrape, as on a data-parallel pool with several ranks behind one
    port (see
    [Data-parallel ranks behind one port](../../../../../../../docs/data-parallel-ranks.md)).
    Each rank still reads its own series from the shared payload, with the time of that scrape
    as the sample time. A failed shared scrape counts as a failed poll for every rank on the
    URL. If `pollFailureThreshold` and `pollFailureDuration` of the
    [endpoint health filter](../../../scheduling/filter/endpointhealth/README.md) are set low,
    those ranks can be marked unhealthy together. Set `sharedScrapeTTL: "0s"` to poll each rank
    independently.
    -   `"auto"`: the endpoints of one host and port are polled at the same time, and share the
        scrape of each URL in each scrape period, rounded as described for `interval`. Works with or
        without `interval`. An endpoint that is alone on its host and port scrapes for itself, as with
        `"0s"`. Ranks that are added within one base tick share their first scrape, and their
        second poll follows within one period. When a poll of a rank ends at or after the end of
        its period, its next poll scrapes the URL again instead of reading a result from before
        it. Each rank whose poll overran can scrape again, so with a 50ms
        period the number of scrapes can come close to the number without sharing. When the
        scrape address of an existing endpoint changes, one gap between its scrapes can be up to
        about one period longer.
    -   A duration (e.g. `"500ms"`): each URL is scraped once per TTL. Requires `interval` and
        must be shorter than it; `interval` is rounded to the base tick, so leave headroom. A
        new server that gets the address of a removed one can read the removed server's last
        result until the TTL ends.
    -   `""` or `"0s"`: every endpoint is scraped separately.
-   `families` (list of strings, optional): Metric families to keep in addition to the ones
    the source's extractors declare. Every other line of the response is dropped before
    parsing, which cuts the scrape's CPU and allocations when the model server exposes far
    more families than the extractors read. `core-metrics-extractor` declares the metrics of
    every configured engine, `multicluster-metrics-extractor` its two pool metrics. The list
    must cover the families of any other extractor on the source; when it is omitted, such an
    extractor makes the source parse the whole response. A family is named as it appears in
    the `# TYPE` line: a counter by its `_total` name, a histogram or summary by its base name,
    which keeps its `_bucket`, `_sum` and `_count` samples.
-   `filterByQueryParam` (bool, default true): Appends repeated Prometheus `name[]` query
    parameters to each scrape URL so supporting endpoints serialize only the requested
    metrics. Set it to `false` to stop sending the generated `name[]` values; `name[]`
    values in the configured `path` are still sent. It applies to
    `metrics-data-source` only; `multicluster-metrics-data-source` always scrapes unfiltered. Each endpoint's request names the families of its own engine, which
    `core-metrics-extractor` resolves from the endpoint's engine label (`engineLabelKey`). An
    endpoint whose label is missing, empty or not a configured engine gets the families of
    `defaultEngine`. The `families` list and the families of other `FamilyReader` extractors
    are included for every engine. When extractors read different engine label keys, every
    endpoint gets the union of all declared families instead, and the families an answer must
    carry come from the engine each reader resolves for that endpoint. Each name is also requested with
    the `_total`, `_bucket`, `_sum` and `_count` suffixes, and a name ending in `_bucket`,
    `_sum` or `_count` also requests its parent family with that family's `_bucket`, `_sum` and
    `_count` samples, because `prometheus_client` filters by
    sample name and `client_golang` by family name. The expansion creates no aliases: declare
    a counter by its exposed `_total` name. When the configured path, its own query and the
    encoded query together exceed 8 KiB less the request-line framing, the query is not sent
    and that engine is scraped unfiltered, keeping the request line under NGINX's default
    8 KiB header buffer. With `proxyURL` set, 267 bytes more are reserved for the scheme and
    authority that an `http` scrape's absolute-form request target carries to the proxy. An
    `https` scrape tunnels through `CONNECT` and does not need them.
    When an opaque extractor without `FamilyReader` is bound and `families` is empty,
    query filtering is disabled. If a filtered scrape returns an empty HTTP 200 payload (for
    example, multiprocess Prometheus servers without `support_collectors_without_names=True`)
    or, when an engine reader is bound, lacks a family whose absence fails extraction for the
    endpoint's engine (queue, running, KV usage, the configured cache families, or a custom
    metric not marked `optional`), the source retries unfiltered. Unless the unfiltered answer
    holds fewer of those families, the source keeps it and scrapes that base URL unfiltered for
    5 minutes before re-probing; otherwise it keeps the filtered answer. If the unfiltered
    scrape fails, a filtered answer holding some of the families is kept and the next poll
    sends `name[]` again, except when the poll was cancelled or reached its deadline, which
    fails the poll and starts the memo. A server that
    ignores `name[]` returns its full response. The source keeps that answer without a second
    fetch, even when it lacks a required family, and starts the same 5-minute memo. A filtered scrape answered with HTTP
    400, 413, 414 or 431 is retried once without `name[]` and starts the same memo whatever the
    retry returns. Servers known to ignore `name[]` are `client_golang` releases before 1.24 and
    vLLM builds affected by
    [vllm-project/vllm#53140](https://github.com/vllm-project/vllm/issues/53140). SGLang
    in multiprocess mode returns an empty filtered response and is scraped unfiltered
    ([sgl-project/sglang#35752](https://github.com/sgl-project/sglang/issues/35752)).

### Example Configuration

```yaml
type: metrics-data-source
parameters:
  scheme: "http"
  path: "/metrics"
  insecureSkipVerify: true
  interval: "100ms"
```

Keeping a vLLM counter for an extractor that does not declare its families, along with the
families the declaring extractors read. All other metrics are dropped before parsing:

```yaml
type: metrics-data-source
parameters:
  families:
  - vllm:prompt_tokens_total
```

### SGLang load for each rank

SGLang reports the load of each data-parallel rank as Prometheus text at
`/v1/loads?format=prometheus`. Use this path when `/metrics` of the scraped port does not have
every rank:

-   One SGLang HTTP server for a data-parallel group on several nodes. Its `/metrics` has only
    the ranks of its own node.
-   The SGLang Rust server (`SGLANG_RUST_SERVER`). Each rank has its own port, and only the port
    of the first rank serves `/metrics`.

`/v1/loads` uses other metric names than `/metrics`, so the built-in `sglang` engine config of
`core-metrics-extractor` finds no metric in the response. Set the names in `engineConfigs`:

```yaml
- type: metrics-data-source
  parameters:
    path: "/v1/loads?format=prometheus&include=core"
- type: core-metrics-extractor
  parameters:
    engineConfigs:
    - name: "sglang"
      queuedRequestsSpec: "sglang_num_waiting_reqs"
      runningRequestsSpec: "sglang_num_running_reqs"
      kvUsageSpec: "sglang_token_usage"
      rankLabelName: "dp_rank"
```

An `engineConfigs` entry replaces the built-in config of the same name, so the entry sets
`rankLabelName` itself. Without it, an endpoint that is one rank of the server reads the total of
all ranks (see
[Families with several series](../../extractor/metrics/README.md#families-with-several-series)).

`/v1/loads` has no page size and no page count. With this config, the extractor does not set
`CacheBlockSize` and `CacheNumBlocks`.

## Multi-cluster support

`multicluster-metrics-data-source` is the cluster-scoped variant. It scrapes a peer cluster's metrics like the pod source, and a distinct type lets a config pair it with `multicluster-metrics-extractor` independently of the pod pipeline. Because it crosses a cluster trust boundary it verifies the peer certificate by default, unlike the pod source. Set a `caCertPath` for a private cluster CA, or `insecureSkipVerify` to opt out. `proxyURL` applies as it does on the pod source, and `port` is rejected. See the [wiring example](../../../README.md#example).

A cluster with several EPP pools (P/D) lists one path per pool in a `metricsPaths` label (e.g. `/metrics/prefill,/metrics/decode`); the cluster is full when any pool is.

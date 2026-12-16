# Heavy Hitter Tracker

**Type:** `heavy-hitter-tracker`
**Interfaces:** `requesthandling.ResponseBodyProcessor`
**Stability:** Alpha

Reports the users carrying the highest load over a sliding time window. Load per completed request is token-weighted:

```
cost = costPerRequest + costPerInputToken*promptTokens + costPerOutputToken*completionTokens
```

The plugin rejects, delays, and reroutes nothing. It reports the heaviest users as metrics and through a Go read API for a future enforcement consumer; see [Reading the tracker from another plugin](#reading-the-tracker-from-another-plugin).

## What It Does

At end of stream, the plugin charges the request's cost to its user in a windowed Space-Saving summary: a ring of time slices, each holding at most `slotsPerSlice` keys, plus a merged view of each key's sum across the retained slices. Data older than the window is deleted when its slice rotates. Every termination cause is charged: a disconnected, evicted, or errored stream consumed capacity too.

Token counts come from `Response.ChargedTokens`, which `weighted-fair-share-fairness-policy` and `program-aware-fairness` also use, so the three plugins count the tokens of a response the same way. The model server's usage block is used when present; a streaming client must ask for it with `stream_options.include_usage`. When completion tokens are absent and the response streamed, the observed stream events stand in for them and the tokenized prompt for the prompt tokens. The tokenized-prompt fallback reads the count only when another configured plugin activates the default tokenizer: the tracker does not declare the token dependency, so it does not force a token producer onto every request. A non-error response with no usage and no stream events, such as one on a passthrough route, is charged by its observed size: the response size at 4 bytes per token for the output, and the tokenized prompt, else the request size at 4 bytes per token, for the prompt. Only an error response, or a response with an empty body, is charged `costPerRequest` alone. The byte-based charge is approximate; the `weighted-fair-share` README describes the same rule in full.

**Identity**: the tracked key is the user ID from the `x-llm-d-user-id` header inside the tenant that `x-llm-d-inference-fairness-id` names (its deprecated `x-gateway-inference-fairness-id` alias is accepted), joined as `<tenant>/<user>` with the tenant percent-escaped so the first `/`-separated segment of a key is exactly the tenant. A request with no user header keys on the tenant alone; one with a user but no tenant composes onto the default tenant, as the director does; one with neither identity falls back to the default flow. Keys longer than 256 bytes are truncated at a rune boundary, and distinct keys sharing the truncated prefix are tracked as one. A key that is not valid UTF-8, at any length, folds to `other`, so its load stays visible under that series. The key is independent of `requestHandler.composeFairnessIDs`: the tracker reads the headers as sent, not the composed fairness ID.

## Heavy users and table sizing

`heavyThreshold` is the windowed load at or above which a user is heavy, in cost units: with request counting (below) and a threshold of 200, a user sending 200 requests in the window is heavy. Heavy is decided on the lower bound `weight - error`, so a user is never called heavy on load it may not have sent. When a threshold is set, the per-ID metrics report every heavy user. Their number is at most `window total / heavyThreshold`, because the lower bounds sum to at most the window total; at the expected load that is at most half the derived slot count.

The Space-Saving table size follows from the threshold: every user whose windowed load exceeds the window total divided by the slot count is guaranteed tracked, so a table of `2 * expectedWindowLoad / heavyThreshold` slots keeps every heavy user tracked with headroom for total load above the estimate. `expectedWindowLoad` is the operator's estimate of the peak total load of all users in one window, in the same cost units. Set `slotsPerSlice` to bypass the derivation.

Worked example: 10 requests/second over a 5-minute window is 3000 requests per window; with a threshold of 200 requests, the derived table is `2 * 3000 / 200 = 30` slots per slice. Every user sending more than 200 requests in the window is guaranteed tracked even at twice the estimated load.

## Accuracy

- While the distinct active keys per slice stay at or below the table size, nothing is evicted and every reported weight is exact.
- Above that, `weight` is within `window total / slots per slice` of a key's true windowed load, and `weight - error` is a lower bound on it. `error` counts only load inherited at slot takeover: load lost to an eviction carries no `error`, so an `error` of 0 does not by itself mean the value is exact.
- The window boundary moves in slice steps: the retained span is between `window - slice` and `window` (the window must be a multiple of the slice).
- A nonzero rate of `llm_d_epp_heavy_hitter_evictions_total` means the reported loads are approximate and the table size is below the active key count per slice.
- Each request's cost is rounded up to a whole unit, so with fractional coefficients many cheap requests can outweigh one expensive one.

## Configuration

```yaml
plugins:
- type: heavy-hitter-tracker
  name: heavy-hitters
  parameters:
    windowSeconds: 300
    sliceSeconds: 15
    heavyThreshold: 200
    expectedWindowLoad: 3000
    costPerRequest: 1
    costPerInputToken: 0
    costPerOutputToken: 0
```

| Field | Default | Description |
|---|---|---|
| `windowSeconds` | `300` | Retained span of the sliding window; must be a multiple of `sliceSeconds`. |
| `sliceSeconds` | `15` | Slice length. `windowSeconds/sliceSeconds` must yield 2 to 3600 slices. |
| `heavyThreshold` | `0` | Windowed load at or above which a user is heavy. `0` reports the top `metricTopK` users instead of the heavy ones. |
| `expectedWindowLoad` | `0` | Peak total load of all users in one window, in cost units; with `heavyThreshold` it sizes the table. Not needed when `slotsPerSlice` is set. |
| `slotsPerSlice` | derived | Space-Saving table size per slice. `0` derives it as `2 * expectedWindowLoad / heavyThreshold`, or 256 when no threshold is set. `slices * slotsPerSlice` is capped at 131072. |
| `costPerRequest` | `0` | Fixed cost of one completed request. |
| `costPerInputToken` | `1` | Cost per prompt token. |
| `costPerOutputToken` | `2` | Cost per completion token. |
| `metricTopK` | `10` | Bounds the per-ID series while no `heavyThreshold` is set. `0` reports the totals only. Ignored when a threshold is set. |

An explicit `0` overrides a default, so `metricTopK: 0` disables the per-ID series of the top-k mode while `costPerRequest: 0` keeps the default zero.

### Counting requests instead of tokens

Set the request coefficient to 1 and the token coefficients to 0. Every completed request then weighs 1, whatever its token counts, so the reported load is the request count per user:

```yaml
parameters:
  costPerRequest: 1
  costPerInputToken: 0
  costPerOutputToken: 0
```

A user sending 200 requests in the window reads 200; a user sending 2 reads 2. With request counting, `heavyThreshold` and `expectedWindowLoad` are in requests.

## Sizing

Choose `expectedWindowLoad` as the peak total load you expect in one window and let the table derive from the threshold, or set `slotsPerSlice` directly above the number of distinct active keys per slice. Watch `llm_d_epp_heavy_hitter_evictions_total` to confirm the sizing holds. At the defaults with a set threshold (5-minute window, 15-second slices, derived slots m):

- 20 slices of m slots at 32 bytes each.
- A merged-map entry of roughly 100 bytes per distinct key in the window, bounded by `20 * m` entries.
- Key bytes: at most `20 * m` distinct keys of at most 256 bytes.

A scrape, `HeavyHitters`, and `Top` scan every tracked key while holding the window lock, which the update path on the end-of-stream response also takes. At the 131072-key cap one scan holds the lock for several milliseconds.

## Reading the tracker from another plugin

A consumer, for example an admission plugin, reads the tracker in-process. It names the tracker instance in its parameters, registers with `fwkplugin.RegisterWithPluginDependencies` so the config loader builds the tracker first, resolves the instance with `handle.Plugin(name)` in its factory, and checks the methods it calls through an interface it declares, as `max-saturation-detector` does for its child detectors. It builds the key with `heavyhitter.TrackingKey(request.Headers)`, which the update path uses too, so the key matches the entry the tracker wrote. `Entry` is declared in this package, so the consumer imports nothing else.

```go
type heavyHitterReader interface {
	IsHeavy(key string) bool
}

reader, ok := handle.Plugin(params.TrackerRef).(heavyHitterReader)
// ...
if reader.IsHeavy(heavyhitter.TrackingKey(request.Headers)) {
	// act on a heavy user
}
```

| Method | Returns |
|---|---|
| `IsHeavy(key)` | Whether the key's lower bound `weight - error` is at or above `heavyThreshold`; false while no threshold is set. One map lookup. |
| `Lookup(key)` | The key's windowed `Entry`. One map lookup. |
| `HeavyHitters()` | Every heavy key, in no particular order; nil while no threshold is set. One scan. |
| `Top(k)` | The `k` heaviest keys, heaviest first; all of them when `k` is negative. One scan. |

## Observability

| Metric | Type | Labels |
|---|---|---|
| `llm_d_epp_heavy_hitter_weight` | Gauge | `plugin_name`, `fairness_id` |
| `llm_d_epp_heavy_hitter_weight_error` | Gauge | `plugin_name`, `fairness_id` |
| `llm_d_epp_heavy_hitter_window_weight` | Gauge | `plugin_name` |
| `llm_d_epp_heavy_hitter_evictions_total` | Counter | `plugin_name` |

The `fairness_id` label carries the tracking key: `<tenant>/<user>` when the user header is present, the tenant alone otherwise. The key is built from the raw headers, so it can differ from the `fairness_id` on request and flow-control series, which carry the resolved fairness ID. Do not join these series with those on `fairness_id`.

The per-ID series do not pass through the shared fairness-ID label limiter that other `fairness_id` metrics use: they are rebuilt from scratch on every scrape, hold no state between scrapes, and are bounded per scrape by `metricTopK` or by the heavy-user count, so admitting tracking keys into the process-wide cap would spend it (roughly a hundred scrapes of a changing top-10 would fill the default cap of 1000, after which flow-control and request metrics would fold new tenants into `other`). Key length is bounded by truncation and validity by the fold to `other`. This departs from the shared-cap rule in `pkg/common/observability/metrics/cardinality.go`.

Share of window load per user:

```promql
llm_d_epp_heavy_hitter_weight
/
on(plugin_name) group_left llm_d_epp_heavy_hitter_window_weight
```

Series for users that leave the reported set disappear on the next scrape.

## Limits

- Each EPP replica tracks only the traffic it serves; there is no cross-replica aggregation.
- The tracked key comes from client-set headers, taken as sent. A client can charge load to a key it does not own, or spread its own load across many light keys. The header values, which can carry personal data such as an email address, are published as `fairness_id` label values on the metrics endpoint. An enforcement consumer must not treat the key as an authenticated identity; authenticate the headers upstream, for example at the gateway.
- With the disaggregation coordinator, the client request reaches the coordinator on the gateway's default route without passing through the EPP, and the coordinator forwards the client's headers on every phase call. Each phase call (encode, prefill, decode) is a separate EPP request charged to the user for the tokens its response reports, so the prompt is charged once per phase. A conditional-decode probe that the decode pod answers with 412 reports no usage and is charged `costPerRequest` only. With the P/D sidecar, the client request is a single EPP request and is charged once: the sidecar calls the prefill pod directly.

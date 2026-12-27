# Speculative Decoding Acceptance Rate Extractor

**Type:** `spec-accept-rate-extractor`

**Stability:** `Alpha` (requires `--allow-experimental-plugins`)

The `spec-accept-rate-extractor` plugin converts cumulative speculative-decoding token counters from `metrics-data-source` into a windowed, per-endpoint acceptance rate published as a lock-free `DynamicAttribute` (`SpecAcceptRateWindow`) for `endpoint-attribute-filter` and `endpoint-attribute-scorer`.

## How it works

1. Receives the parsed `PrometheusMetricMap` from `metrics-data-source` on the same HTTP scrape used by `core-metrics-extractor` (zero extra scrapes).
2. Declares both counter families via `FamilyReader`, adding them as optional extras without placing them in `EngineRequiredFamilies`. Pods that do not expose speculative-decoding metrics never receive the attribute. Missing spec-decode families alone do not force an unfiltered retry when the rest of the filtered `/metrics` response (for example, `core-metrics-extractor` families) is complete; `metrics-data-source`'s own empty-response fallback still applies if the filtered response is completely empty (for example, when `spec-accept-rate-extractor` is the sole extractor on a non-spec pod).
3. Sums matching series per endpoint, filtering by `rankLabelName` when `RankByHeader` is true or `filterByRank: true`.
4. Tracks per-endpoint counter deltas (`dAcc`, `dDraft`):
   - **Baseline (`phaseCold`):** Records initial counter values. Leaves the attribute unset when `draft < minSinceBootDrafts` to avoid small-sample lockouts (such as `2/10 = 0.20`). Publishes the clamped since-boot rate when `draft >= minSinceBootDrafts` so warm restarts have an immediate signal bounded by `staleAfter`.
   - **Counter reset (`dDraft < 0 || dAcc < 0`):** Clears pending deltas, pre-restart EWMA, and `lastWindowUpdate`, resets to `phaseCold`, and rebases to the new counters.
   - **Expiry before pooling:** If `phaseFreshWindow` exceeds `staleAfter` since the last completed window update, or if `phaseCold` exceeds `staleAfter` since the last draft progress (even while unpublished), the phase transitions to `phaseExpired`, pending deltas clear, and the attribute becomes unset (`nil`) until a fresh `minDraftTokensPerUpdate` window completes. In any phase, stale partial pending deltas older than `staleAfter` since `lastDraftProgress` are cleared.
   - **Non-atomic scrape skew (`dDraft == 0 && dAcc > 0`):** Folds `dAcc` into `pendingAccepted` only while `lastDraftProgress` is within `staleAfter`; never advances `lastDraftProgress`.
   - **Delta pooling & EWMA:** Accumulates deltas until `pendingDraft >= minDraftTokensPerUpdate`, then computes `sample = clamp01(pendingAccepted / pendingDraft)`. Seeds `ewma = sample` directly when entering `phaseFreshWindow` from `phaseCold` or `phaseExpired` (treating a genuine `0.0` acceptance window as valid, distinct from unset), and blends `ewma = ewmaAlpha*sample + (1-ewmaAlpha)*ewma` on subsequent fresh windows.
5. Lazily binds a `fwkdl.DynamicAttribute` backed by an `atomic.Pointer` so read-time expiry and reset clearing return `(nil, false)` lock-free (`AttributeMap` has no `Delete` method).
6. Drops tracked state on endpoint deletion, replacement (pointer, per-instance custom-map generation token, `Address`, `Port`, `MetricsHost`, or effective rank selection change including `RankByHeader` transitions), and opportunistic idle TTL sweep (`max(10m, 10*staleAfter)` saturating, running at most once per minute during valid scrapes or lifecycle events). Retired owners are tracked in a bounded LRU cache (`4096` entries, pruned after idle TTL) to fence delayed scrapes from recently retired endpoints; refreshing a deletion updates its recency.

## Single-source binding

`spec-accept-rate-extractor` keeps per-endpoint counter history and opts into `Runtime.Configure`'s single-source guard (`RequiresSingleSource() == true`), which rejects binding the same instance to more than one polling source with `ErrDuplicateExtractorBinding`. Stateless extractors such as `models-data-extractor` and `core-metrics-extractor` are unaffected. To track multiple independent metrics streams, configure separate named `spec-accept-rate-extractor` instances and reference each instance name in the consumer `producer` field. Both `core-metrics-extractor` and one `spec-accept-rate-extractor` can share a single `metrics-data-source`.

## Attribute produced

- **Attribute:** `SpecAcceptRateWindow`
- **Producer:** `spec-accept-rate-extractor` (or the configured instance `name`)
- **Value type:** `ScalarMetricValue` (from `attribute/metrics`), bounded to `[0.0, 1.0]`
- **Unset vs `0.0`:** Unset returns `(nil, false)` (missing attribute). A completed window with zero accepted tokens returns `(ScalarMetricValue(0.0), true)`.

### Consumer behavior

- **`endpoint-attribute-filter`:** Set `onMissing: "Pass"` and `fallbackOnEmpty: true` so cold-start, post-restart, and stale-expired endpoints stay eligible and locked-out pods reopen after `staleAfter`.
- **`endpoint-attribute-scorer`:** With `linear_higher_is_better`, an endpoint missing `SpecAcceptRateWindow` receives score `0.0` in both `fixedRange` and `adaptiveRange` modes (and is excluded from `adaptiveRange` min/max computation). Under `max-score-picker`, `staleAfter` expiry restores filter eligibility via `onMissing: "Pass"`, while a positive-rate peer continues winning unless another scorer or picker breaks the tie.

## Configuration

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `acceptedTokensMetric` | string | `vllm:spec_decode_num_accepted_tokens_total` | Prometheus counter/gauge selector for accepted draft tokens. |
| `draftTokensMetric` | string | `vllm:spec_decode_num_draft_tokens_total` | Prometheus counter/gauge selector for draft tokens. Same-family selectors must be provably disjoint under PromQL missing-label-as-empty semantics; contradictory matchers are rejected. |
| `minDraftTokensPerUpdate` | float64 | `200` | Minimum pooled draft-token delta required before updating the EWMA window. Must be finite and `> 0`. |
| `staleAfter` | duration string | `10s` | Go duration after which an unrefreshed window, cold fallback, or partial pending pool expires. Decoupled from `metricsStalenessThreshold` (`200ms`). Must be `> 0`. |
| `minSinceBootDrafts` | float64 | `1000` | Minimum cumulative draft tokens required before publishing a cold-start since-boot rate. Must be finite and `> 0`. |
| `ewmaAlpha` | float64 | `0.5` | EWMA smoothing weight for new completed windows. Must be finite and in `(0, 1]`. |
| `rankLabelName` | string | `engine` | Label naming the data-parallel rank of a series. Set to `""` to disable rank filtering. |
| `filterByRank` | bool | `false` | Filter series by endpoint `RankIndex` even when `RankByHeader` is false. |

Unknown JSON fields are rejected at factory initialization.

## Cross-replica scrape sharding

This plugin does not implement `ScrapeSharer`. When bound to `metrics-data-source` alongside `core-metrics-extractor`, every EPP replica continues polling endpoints locally so each replica observes a continuous counter stream for accurate deltas.

## EPP config example

Run EPP with `--allow-experimental-plugins`.

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - type: metrics-data-source
    name: metrics-data-source
  - type: core-metrics-extractor
    name: core-metrics-extractor
  - type: spec-accept-rate-extractor
    name: spec-accept-rate-extractor
    parameters:
      minDraftTokensPerUpdate: 200
      staleAfter: 10s
      minSinceBootDrafts: 1000
      ewmaAlpha: 0.5
  - type: endpoint-attribute-filter
    name: spec-accept-gate
    parameters:
      attributeKey: SpecAcceptRateWindow
      producer: spec-accept-rate-extractor
      onMissing: Pass
      fallbackOnEmpty: true
      algorithm:
        type: threshold
        threshold:
          operator: GreaterThanOrEqual
          value: 0.4
  - type: endpoint-attribute-scorer
    name: spec-accept-scorer
    parameters:
      attributeKey: SpecAcceptRateWindow
      producer: spec-accept-rate-extractor
      algorithm:
        type: linear_higher_is_better
        normalization:
          fixedRange:
            min: 0.0
            max: 1.0
dataLayer:
  sources:
    - pluginRef: metrics-data-source
      extractors:
        - pluginRef: core-metrics-extractor
        - pluginRef: spec-accept-rate-extractor
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: spec-accept-gate
      - pluginRef: spec-accept-scorer
        weight: 1.0
```

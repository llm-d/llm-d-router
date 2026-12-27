# Speculative Decoding Attributes

This package defines the endpoint attribute key for windowed speculative-decoding acceptance rates derived from cumulative Prometheus counters.

## `SpecAcceptRateWindowDataKey`

- **Attribute**: `SpecAcceptRateWindow`
- **Producer**: `spec-accept-rate-extractor`
- **Value type**: `ScalarMetricValue` (from `attribute/metrics`), bounded to `[0.0, 1.0]`

For configuration parameters, staleness semantics, and EPP config examples see [`extractor/specaccept/README.md`](../../extractor/specaccept/README.md).

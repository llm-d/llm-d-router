# TTFT Forecast Extractor

**Type:** `ttft-forecast-extractor`

The TTFT Forecast Extractor reads the time-to-first-token forecast a vLLM engine publishes in its
metrics endpoint and stores it as one `TTFTForecast` attribute per endpoint, consumed by the
`ttft-forecast-scorer`.

## What it does

1. Receives the parsed Prometheus metric families forwarded by `metrics-data-source`.
2. Reads `vllm:ttft_forecast_seconds{new_tokens, cached_tokens}` and
   `vllm:ttft_forecast_idle_seconds{new_tokens, cached_tokens}` and groups the samples into one
   curve per `cached_tokens` value, ordered by `new_tokens`. A knot is kept when both series
   carry it.
3. Reads `vllm:ttft_forecast_restore_seconds` and `vllm:ttft_forecast_busy_share` when the engine
   publishes them.
4. Stamps the read time, less `vllm:ttft_forecast_age_seconds` when the engine publishes it, and
   stores the result on the endpoint. An engine that is slow to answer its own scrape serves the
   gauges it last computed and reports their age there.

An engine that does not publish the forecast yields an extract error and no attribute, so the
scorer leaves that endpoint unscored.

An engine publishes no curve until it has timed enough of its own steps. Until then it exposes
the two curve families without samples next to the unlabeled gauges, and the extractor stores a
`TTFTForecast` with a read time and no curves.

The extractor declares its five families to `metrics-data-source` (`FamilyReader`), so the source
keeps parsing only the families its extractors read.

## Attributes produced

- **Type:** `*TTFTForecast` (from `attribute/forecast`)
- **Attribute:** `TTFTForecast`
- **Producer:** `ttft-forecast-extractor`

## Configuration

No configuration parameters.

## Engine prerequisites

The engine publishes the forecast gauges in `/metrics`, refreshed at each scrape. The forecast is
as old as the last scrape, so the accuracy of the scorer follows `--refresh-metrics-interval`.

## EPP config example

The extractor shares the scrape of the existing `metrics-data-source`:

```yaml
plugins:
  - type: metrics-data-source
    name: metrics-source
  - type: core-metrics-extractor
    name: core-metrics
  - type: ttft-forecast-extractor
    name: ttft-forecast
dataLayer:
  sources:
    - pluginRef: metrics-source
      extractors:
        - pluginRef: core-metrics
        - pluginRef: ttft-forecast
```

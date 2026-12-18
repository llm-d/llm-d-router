# TTFT Forecast Attribute

This package defines the data key for the time-to-first-token forecast an engine publishes about itself.

## `TTFTForecastDataKey`

- **Attribute**: `TTFTForecast`
- **Producer**: `ttft-forecast-extractor`
- **Value type**: `*TTFTForecast`

A `TTFTForecast` holds one curve per cached-prefix length: seconds to first token over the prompt
tokens the engine would have to compute, for a request arriving at the time of the read and for the
same request on the engine with nothing queued. `At(newTokens, cachedTokens)` interpolates both.
It also carries the engine's KV restore time and busy share.

For the metrics read and the EPP config see
[`extractor/forecast/README.md`](../../extractor/forecast/README.md).

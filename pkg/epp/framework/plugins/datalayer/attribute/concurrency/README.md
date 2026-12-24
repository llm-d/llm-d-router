# Concurrency Attributes

This package defines the data structures for tracking real-time concurrency and load on endpoints.

## `InFlightLoad`

Captures the current real-time load of an endpoint as tracked by the EPP.

- **Key**: `InFlightLoadDataKey`
- **Fields**:
  - `Tokens`: Number of tokens currently in-flight.
  - `Requests`: Number of requests currently in-flight.
  - `PendingRequests`: Number of in-flight requests whose tokens are still counted in `Tokens`.
  - `CompletionsPerSecond`: Requests per second that finished on this endpoint, over the last 30 s, or over the last 120 s when the last 30 s hold fewer than 5 completions.
  - `KVGrowthTokens`: Most KV cache tokens the requests running on this endpoint will need beyond what they hold, if each sequence decodes to its output limit. Zero unless the producer sets `kvGrowthMaxOutputTokens`.

## `UncachedRequestTokens`

Carries the current request's compute-token estimate for scoring and an optional
`ActiveBlockShadow` input-block observation for capacity estimation. The block
observation includes full cached input demand and deduplicates shared active
blocks; it is independent of the uncached compute-token estimate.

## Producers

The following plugins produce this attribute:

- **`inflight-load-producer`** (Request Control): Tracks real-time token and request counters as they are dispatched and completed by the EPP.

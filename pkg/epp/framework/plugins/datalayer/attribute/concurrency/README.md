# Concurrency Attributes

This package defines the data structures for tracking real-time concurrency and load on endpoints.

## `InFlightLoad`

Captures the current real-time load of an endpoint as tracked by the EPP.

- **Key**: `InFlightLoadDataKey`
- **Fields**:
  - `Tokens`: Number of tokens currently in-flight.
  - `Requests`: Number of requests currently in-flight.

## `UncachedRequestTokens`

Carries the current request's compute-token estimate for scoring and an optional
`ActiveBlockShadow` input-block observation for capacity estimation. The block
observation includes full cached input demand and deduplicates shared active
blocks; it is independent of the uncached compute-token estimate.

## Producers

The following plugins produce this attribute:

- **`inflight-load-producer`** (Request Control): Tracks real-time token and request counters as they are dispatched and completed by the EPP.

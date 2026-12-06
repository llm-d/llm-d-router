# Concurrency Attributes

This package defines the data structures for tracking real-time concurrency and load on endpoints.

## `InFlightLoad`

Captures the current real-time load of an endpoint as tracked by the EPP.

- **Key**: `InFlightLoadDataKey`
- **Fields**:
  - `Tokens`: Number of tokens currently in-flight.
  - `Requests`: Number of requests currently in-flight.
  - `PendingRequests`: Number of in-flight requests whose tokens are still counted in `Tokens`.

## `CompletionRate`

The rate at which requests routed by the EPP finish on an endpoint.

- **Key**: `CompletionRateDataKey`
- **Fields**:
  - `CompletionsPerSecond`: Requests per second that finished on this endpoint, over the last 30 s, or over the last 120 s when the last 30 s hold fewer than 5 completions.

## Producers

- **`inflight-load-producer`** (Request Control): produces `InFlightLoad`. Tracks real-time token and request counters as they are dispatched and completed by the EPP.
- **`completion-rate-producer`** (Request Control): produces `CompletionRate`. Counts the requests that finish on each endpoint.

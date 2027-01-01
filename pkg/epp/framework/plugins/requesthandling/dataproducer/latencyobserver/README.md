# Latency Observer Producer

**Type:** `latency-observer-producer-hub`

A black-box observer that measures each request's time-to-first-token and time-per-output-token from
the traffic the router already forwards, and publishes per-endpoint latency curves. The
[latency-observation scorer](../../../scheduling/scorer/latencyobservation/README.md) consumes the
time-to-first-token curves; the time-per-output-token curves have no consumer yet. It scrapes
nothing: any endpoint that answers requests can be scored.

## Motivation

The endpoint that is fastest when idle is not the endpoint that answers this request fastest. What
matters is how each endpoint behaves at the load it carries *right now*, which is why the scorer
predicts rather than ranking a measured latency directly.

To predict, the scorer needs a curve: latency as a function of load. That is what this producer
measures. Two properties of the measurement matter:

- **The load axis has to be the one that moves latency.** Per-token and first-token latency are
  driven by how much KV cache the running requests occupy, not by how many there are: a handful of
  long-context requests load an endpoint far more than many short ones. So the producer buckets by
  in-flight **tokens**, and publishes the in-flight **request** view of the same observations
  alongside it. Which one explains latency is a property of the workload, and measuring both is how
  a deployment finds out.
- **The curve has to aggregate.** In active-active HA each replica sees only a share of the traffic,
  so a window that cannot be merged builds its curve from a fraction of the samples. A sketch merges
  by adding bins, which makes the published state aggregatable across replicas and across time.

The black-box approach supports deployments where scraping the endpoint is not feasible: peer
clusters behind a hub, or pods behind a gateway that hides their metrics.

## Architecture

The producer passively observes the request/response traffic and publishes, once per interval, four
snapshots: time to first token and time per output token, each split by load axis. It hooks the
request-control sequence:

| hook | what it does |
|---|---|
| `Produce` | Pin every candidate's in-flight load, before this request joins it |
| `PreRequest` | Record the endpoint decision and the load it was carrying |
| `ResponseBody`, first chunk | Turn the wait into a TTFT observation and add it to that endpoint's bucket |
| `ResponseBody`, last chunk | Turn the completed request's decode span over its token count into a TPOT observation |
| `Dispatch` | Every `intervalDuration`, decay every window and publish the snapshots |

The load is read in `Produce` rather than `PreRequest` so it reflects the state the scorer scored
against, and it is carried in `PluginState` rather than on the endpoint, because the data-parallel
and disaggregated profile handlers rebuild endpoints with empty attribute maps.

Each snapshot is exposed through a `DynamicAttribute` attached once per endpoint, so each flush swaps
a pointer rather than writing the attribute map.

### What drives the recompute

The producer implements `PollingDispatcher`. The datalayer's collector visits every endpoint on a
tick and calls `Dispatch` once per `intervalDuration`. The plugin owns no goroutine, no request pays
for the recompute, and an endpoint that goes quiet is still visited, so its window ages out instead
of freezing on stale values.

> **Required:** a `PollingDispatcher` is only driven when it is listed under `dataLayer.sources`.
> Auto-creating the producer from the scorer's required data key wires the attribute but **not** the
> tick, so its snapshot would never be published and every endpoint would read as cold. See
> [Configuration](#configuration).

## The window

An observation is a latency value (time to first token, or time per output token for a completed
streaming request), tagged with the endpoint's load at dispatch. The window groups observations into
load buckets and keeps a `DDSketch` in each, so every published point is a distribution rather than a
single number.

**Bucket edges double.** They start at 0, step by the axis's resolution (1 request, 1k tokens), and
double up to the configured ceiling:

```
requestsInFlightCeiling: 64   ->  0, 1, 2, 4, 8, 16, 32, 64, and an open bucket above 64
tokensInFlightCeiling: 65536  ->  0, 1k, 2k, 4k, 8k, 16k, 32k, 64k, and an open bucket above
```

Doubling puts the resolution where load is small, which is where latency changes fastest. Buckets a
workload never reaches cost nothing: the sketch is allocated on first use.

**Each bucket reports the load it actually saw.** A bucket labelled `4-8` holding mostly 6s reports a
`MeanLoad` of 6, and the scorer interpolates on that, not on the nominal range.

**Decay replaces timestamps.** Every flush multiplies each bucket's mass and sketch counts by
`0.5^(elapsed / decayHalfLife)`, so recent traffic dominates without storing a timestamp per
observation. A bucket whose mass falls below the prune floor is released. The half-life is the one
parameter that must come from the deployment: the effective observation count of a decayed window is
roughly `1.44 x requests-per-minute-per-endpoint x halfLife`, so a half-life that is too short leaves
every bucket below the publish threshold.

**A sparse endpoint answers from `Overall`.** Buckets divide the same traffic, so a window too sparse
to fill any single bucket can still answer from `Overall`, the merged view of every observation. It is
gated at `minObservations`; an endpoint whose merged view has that much mass is trusted on its P50.

**The floor is long-term.** Each flush that publishes an `Overall` contributes its P10 to a bounded
history, at most one sample per 10 seconds, and the published `Floor` is a low percentile of that
history. The oldest sample is dropped once 128 are held, so the floor reaches back about twenty
minutes and follows an endpoint that becomes permanently slower. It outlives a lull in which the window
itself decays: an endpoint that has already calibrated does not read cold again after going briefly
idle.

## Published fields

Four snapshots are published per endpoint, identical in shape and differing only in metric and
`Axis`: time to first token, and time per output token, each split by requests and by tokens.

| key | metric | axis |
|---|---|---|
| `TTFTPercentilesByRequestsDataKey` | time to first token | in-flight requests: concurrency |
| `TTFTPercentilesByTokensDataKey` | time to first token | in-flight tokens: the KV footprint of the running requests |
| `TPOTPercentilesByRequestsDataKey` | time per output token | in-flight requests |
| `TPOTPercentilesByTokensDataKey` | time per output token | in-flight tokens |

The TPOT observation is one per completed streaming request: the decode span, from the first token to
the completion, divided by the output-token count less one. The count is the usage block's
`completion_tokens` when the response reported one, else the number of stream events the response
carried. A non-streaming response reports no decode span and produces no TPOT observation; a
response that ended on an error status or was cut short is skipped.

Usage is present when the client asks for it, when `requestHandler.requestStreamUsage: true` is set
(the EPP requests usage and strips that frame before it reaches the client), or with vLLM's
`--enable-force-include-usage`, which adds usage to every chat-completions and completions stream.
Without one of those the event count stands in, which approximates the token count and biases the
observation:

- an extra role chunk is one event: the OpenAI parser counts every `data:` line except `[DONE]`, and
  vLLM sends a role chunk first, so the events are N+1 and the denominator N instead of N-1. The
  observation is low by about 1/N - 2.5% at 40 tokens (41 events) and 10% at 10 tokens.
- `stream_interval` above 1 puts k tokens in each event: the event count is about N/k and the
  observation comes out about k times too high.

The `n` above 1 case applies with usage present too: the usage count is summed across samples, so the
observation is divided by about n. The existing request metrics share that issue.

Each snapshot carries:

| Field | Meaning |
|---|---|
| `Axis` | the coordinate `Buckets` are split on |
| `Buckets[].LoadMin` / `LoadMax` | the bucket's range; `LoadMax` of 0 is unbounded above |
| `Buckets[].MeanLoad` | the mean axis value the bucket's observations arrived at |
| `Buckets[].Requests` | the decayed observation count the percentiles rest on |
| `Buckets[].P10` / `P50` / `P90` / `P95` / `P99` | the distribution inside that bucket |
| `Overall` | the same percentiles over every observation, ignoring the load split |
| `Floor` | load-invariant service floor: a low percentile of the P10 history |
| `TotalRequests` | cumulative observations, so a calibrated endpoint never reads cold again |
| `CalibrationThreshold` | the mass `Overall` needs before it is published |
| `BucketThreshold` | the mass one bucket needs; lower, since a bucket claims less |

## Percentile accuracy

The sketch bounds every percentile's relative error at `relativeAccuracy`, default 1%. Measured on
samples spanning each metric's range, at 1%: 2.4 KB of bins per bucket for the TTFT range, with p50
and p95 within 1% of exact.

Values are clamped to `[0.1 ms, 30 s]` before insertion. A sketch's bin span follows the range it
observes, so one pathological observation would widen every bucket's store; a gap above the ceiling
is a stalled stream rather than a rate, and clamping keeps it in the distribution at the top instead
of stretching the span to fit it. Capping bin counts was measured instead and rejected: at 1%
accuracy a 128-bin cap turned the TTFT p50 into an 81% error once a 30 s outlier widened the range.

## Parameters

| Parameter | Default | Description |
|---|---|---|
| `intervalDuration` | `1s` | How often the window decays and publishes. Rounded to the datalayer's tick |
| `decayHalfLife` | `2m` | Time for an observation to lose half its weight. Up to about 0.55 requests/s per endpoint, a 2m half-life holds about as much as the last three minutes of traffic; faster than that, it holds more than 100 observations. **Calibrate it** to the measured per-endpoint request rate; see [The window](#the-window) |
| `tokensInFlightCeiling` | `65536` | Highest token edge; edges double from 1k up to it. Must be `>= 1024` |
| `requestsInFlightCeiling` | `64` | Highest request edge; edges double from 1 up to it. Must be `>= 1` |
| `minObservations` | `10` | Decayed mass `Overall` needs before it is published |
| `minBucketObservations` | `5` | Decayed mass one bucket needs, so a curve point is not drawn from a handful of samples. Must be `<= minObservations` |
| `relativeAccuracy` | `0.01` | Bound on every published percentile's relative error. Must satisfy `0 < accuracy < 1` |
| `inFlightLoadProducerName` | `""` | Which `inflight-load-producer` to read. Empty uses the default |

## Configuration

The producer must be named and listed under `dataLayer.sources`, which is what drives its recompute.
`inflight-load-producer` is auto-created from this producer's required data key.

```yaml
plugins:
  - type: latency-observer-producer-hub
    name: ttft-observer
    parameters:
      intervalDuration: 1s
      decayHalfLife: 10m
      minObservations: 10
      minBucketObservations: 5
  - type: latency-observation-scorer-hub
    name: ttft
    parameters:
      ttftPercentilesProducerName: ttft-observer
dataLayer:
  sources:
    # Drives the periodic recompute. Scrapes nothing, binds no extractors.
    - pluginRef: ttft-observer
```

The observer is `StabilityAlpha`, so the EPP refuses to load it unless
`--allow-experimental-plugins` is set.

`intervalDuration` is rounded to a multiple of the datalayer's base tick, and that base tick drops to
the smallest interval any configured source asks for, so a fast scrape source elsewhere in the
config can shift when this recompute lands.

See the [scorer README](../../../scheduling/scorer/latencyobservation/README.md) for how the curve is
interpolated and an end-to-end pipeline.

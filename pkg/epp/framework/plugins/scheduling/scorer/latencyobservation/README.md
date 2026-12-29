# Latency Observation Scorer

**Type:** `latency-observation-scorer-hub`

A black-box scorer that ranks endpoints by their predicted time-to-first-token.
It consumes the latency snapshot published by the
[latency observer](../../../requesthandling/dataproducer/latencyobserver/README.md) together with the
live in-flight load, and turns them into a prediction and a score.
It does not depend on polling data from the endpoints.

Both inputs are declared `Required`, so the observer and `inflight-load-producer` are auto-created
from the scorer's data keys. The observer additionally needs an entry under `dataLayer.sources` to
drive its recompute. See [Configuration](#configuration).

## Motivation

The endpoint that is fastest when idle is not the endpoint that will answer this request fastest.
What matters is how each endpoint behaves at the load it is carrying *right now*, which is why the
scorer predicts rather than ranks on a measured latency directly. A busy endpoint that degrades
gently can still beat a lightly loaded one that saturates sharply, and only a curve can express that.

The numbers come from responses the EPP already receives, so nothing has to be scraped. Metrics can be
missing, since an endpoint may expose none or sit behind a gateway that hides them, and they can lag by
a poll interval, by the endpoint's own reporting delay, or by whatever the network adds in between.
Neither limits this scorer: any endpoint that answers requests can be scored, and its load is read at
the moment of scoring.

The observer measures the curve; this package reads it. Measurement and prediction stay in separate
packages, so this one carries no windows, percentiles or observation state of its own.

> **Note:** intended for EPP hub deployments, which route across peer clusters rather than selecting
> model-serving endpoints.

## Prediction

Every endpoint has a latency curve: how long a request waits as a function of the load it joins. The
observer measures it as a set of buckets, each carrying a distribution and the mean load its
observations arrived at. This scorer interpolates between those points.

Each bucket contributes one point: `(MeanLoad, P50)`. Using the measured load rather than the bucket's
nominal range matters, because a bucket that happened to receive mostly one value should be placed
where it actually sits.

```
below the least-loaded bucket:  pred = floor + cur * (first.P50 - floor) / first.MeanLoad
between two buckets:            pred = low.P50 + (cur - low.MeanLoad) * (high.P50 - low.P50) / span
above the most-loaded bucket:   pred = max(floor + cur * (last.P50 - floor) / last.MeanLoad,
                                          extension of the last segment)
```

**Why the curve is joined at the floor below the first bucket.** Chaining the first segment's slope
backwards instead would predict a draining-but-still-loaded endpoint at its idle latency, so it would
win every decision it appeared in.

**Why the curve is fitted monotone.** When a bucket measures lower latency than a less-loaded one, one of the two is noise, often the less-loaded bucket while the endpoint warms up. The bucket P50s are fitted to a non-decreasing curve by weighted isotonic regression (pool-adjacent-violators) with each bucket's `Requests` as weight, so the curve reacts to load without pinning every later point to one noisy bucket.

**Why a narrow segment is not interpolated across.** Two buckets separated by less than
`minInflightGap` slope on noise, so the nearer bucket's P50 stands in for the slope.

**Why a curve at or below the floor is not trusted.** A bucket whose P50 equals the floor, or
whose only buckets have mean load zero, has a zero slope. The prediction is clamped at the floor,
so the endpoint would predict the same value at every load and win a burst outright. Calibration
keeps the endpoint on the exploration path until the fitted curve rises above the floor at a loaded
point; the merged view must likewise have a P50 above the floor.

**Why the curve keeps rising above the last bucket.** Extending the last segment alone leaves the
prediction flat when that segment has no slope - one bucket, buckets pooled by the isotonic fit, or
two closer than `minInflightGap`. A pod measured only at low load would then keep that low
prediction at any load and take a whole burst. The curve therefore rises at least as fast as the
chord from the floor through the last point; a single bucket follows that chord too.

## Endpoint states

The snapshot carries its own counts and thresholds, so the scorer classifies each endpoint without a
parameter of its own:

- **cold**: `Floor` is zero, or `TotalRequests` is below `CalibrationThreshold`. Never observed, or
  never observed enough. Seeded optimistically at the best prediction.
- **seed**: has a floor but no curve that rises above it: no published bucket, a bucket curve whose
  fitted P50 stays at or below the floor (idle-only, P50 equal to the floor, or pooled below it), or
  no merged view with enough mass. Predicts at the floor.
- **trusted**: has a floor and either a bucket curve whose fitted P50 rises above the floor at a
  loaded point, or no bucket and a merged view whose `Requests` reaches `CalibrationThreshold` and
  whose P50 exceeds the floor. The curve applies, or the merged view's P50 when there is no bucket.

An endpoint whose live in-flight load cannot be read is demoted to untrusted: the curve would be
evaluated at an unknown load, so exploration governs it instead.

The floor is a long-term statistic, so it survives a quiet spell: an endpoint that has already
calibrated does not read cold again after going briefly idle.

## Score

```
score = (maxTTFT - predictedTTFT) / (maxTTFT - minTTFT)
```

Lowest predicted TTFT scores highest. Cold endpoints seed at `minTTFT`; if every endpoint is cold,
all score 1.0 and the picker's tie-break spreads the traffic.

### Exploration

An under-observed endpoint can be starved: competing against a calibrated one it may never win the
traffic it needs to calibrate. `explorationRate` breaks that loop. Each under-observed endpoint is
flipped independently per request, and with probability `explorationRate` its final score is forced
to `1.0` so the picker sends it a probe; otherwise it is suppressed to `0`, but only when a
calibrated endpoint exists to take the traffic. The override applies to the **final score only**, so
a probe never distorts the trusted endpoints' normalisation.

Together with the observer's load confidence gate this reproduces what a manual warmup would do: a
new endpoint reads as cold, receives probes, crosses the calibration threshold, then competes on its
true latency.

Note the default is non-zero. At `0` an uncalibrated endpoint is seeded at the best observed TTFT
and ties for the win, taking a share of all traffic before anything is known about it.

## Parameters

| Parameter | Default | Description | Tuning |
|---|---|---|---|
| `explorationRate` | 0.1 | Per-endpoint probability of probing an under-observed endpoint. Range `[0, 1]` | Raise to give new or recovered endpoints a better chance of being tried; `0` sends everything to the trusted winner |
| `minInflightGap` | 2.0 | In-flight separation two buckets need before the segment between them is interpolated; below it the nearer bucket's P50 is used. Must be > 0 | Raise to be stricter about when a slope is trusted; lower to interpolate across endpoints whose load barely varies |
| `roundTTFTStep` | 0.0 | Rounding step for predictions, in seconds. `0` disables. Must be >= 0 | Set to about `0.01` (10 ms) when endpoints swap over differences too small to matter |
| `ttftPercentilesProducerName` | "" | Which `latency-observer-producer-hub` instance to read. Empty uses the default | n/a |
| `inFlightLoadProducerName` | "" | Which `inflight-load-producer` instance to read. Empty uses the default | n/a |


## Configuration

```yaml
plugins:
  - type: latency-observer-producer-hub
    name: ttft-observer
  - type: latency-observation-scorer-hub
    name: ttft
    parameters:
      explorationRate: 0.1
      minInflightGap: 2.0
      ttftPercentilesProducerName: ttft-observer
  - type: max-score-picker
  - type: single-profile-handler
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: ttft
      - pluginRef: max-score-picker
dataLayer:
  sources:
    # Drives the observer's periodic recompute. Scrapes nothing.
    - pluginRef: ttft-observer
```

Both plugins are Alpha, so the EPP must run with `--allow-experimental-plugins`.

Debug logging at `--v 5` (TRACE) emits one `latency-observation score` line per candidate with its
`predictedTTFT`, `score` and `hasBaseline`. The line is per candidate, so it sits above DEBUG: at a
hundred endpoints it is the bulk of the process output.

See the [observer README](../../../requesthandling/dataproducer/latencyobserver/README.md) for how the
buckets are measured, and why two load axes are published.

With [`multicluster-rendezvous-filter`](../../filter/rendezvous/README.md), this scorer (with
`multicluster-kv-cache-utilization-scorer`) picks the cluster for spilled conversations.

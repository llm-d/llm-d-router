# TTFT Forecast Scorer Plugin

**Type:** `ttft-forecast-scorer`

This plugin scores candidate endpoints by the seconds to first token each engine forecasts for the
request.

## What it does

Each engine publishes its own forecast as a curve: seconds to first token over the prompt tokens it
would have to compute, for a request arriving now. The engine builds it from its measured step
time, its queue, the cached part of every queued prompt and its scheduling rule. For each endpoint
the scorer:

1. Takes the request's new tokens on that endpoint: prompt tokens minus the tokens the prefix index
   says the endpoint holds.
2. Reads the endpoint's curve at that point, with the new tokens this router dispatched to the
   endpoint since the read added.
3. Moves the reading forward by its age: `max(idle, forecast - age)`. Queued work drains as time
   passes, the request's own compute does not. The age counts up to `maxAgeSeconds`: an engine
   whose forecast stops arriving gives no sign of progress, so its queue is credited with no more
   drain, and what this router keeps sending it stays ahead of the request (step 2).
4. Adds the engine's restore time when part of the prefix the endpoint holds is outside GPU memory.
5. Adds the delay the request causes to later arrivals on that endpoint:
   `costWeight * rate / (1 - busy) * (compute * wait + compute^2 / 2)`. `compute` is the request's
   idle-engine time, `wait` is the forecast minus `compute`, `busy` is the busy share the engine
   publishes and `rate` is this router's recent dispatch rate to the endpoint.

The totals, in seconds, are min-max normalized across endpoints: the lowest scores `1.0`, the
highest `0.0`. Endpoints without a forecast are left unscored.

An engine publishes no curve until it has timed enough of its own steps, and it needs traffic to
do so. Such an endpoint is scored on the idle-engine curve of another candidate that has one, with
the new tokens this router dispatched to it in the last 5 seconds ahead of the request. When no
candidate has a curve, none is scored and the picker chooses among them.

At `DEBUG` verbosity the scorer logs each request's forecast per endpoint, before step 5.

## Scheduling intent

The scorer returns category `Balance`. An endpoint holding the request's prefix has fewer new
tokens and so a lower forecast, until its queue costs more than recomputing the prompt elsewhere.
Affinity and load are one comparison in seconds, so the scorer is meant to run as the only scorer
of a profile with `max-score-picker`.

## Inputs consumed

- `attrforecast.TTFTForecastDataKey` (`*attrforecast.TTFTForecast`), produced by
  `ttft-forecast-extractor`
- `attrprefix.PrefixCacheMatchInfoDataKey` (`*attrprefix.PrefixCacheMatchInfo`), produced by a
  prefix cache producer. `CachedBlocksByTier` decides step 4; without tier data no restore time is
  added.

## Configuration

- `prefixMatchInfoProducerName` (string, optional): the producer of the `PrefixCacheMatchInfo` to
  read.
- `costWeight` (number, default: 1): scales step 5. `0` scores by the request's own forecast.
- `maxAgeSeconds` (number, default: 2): the most drain a forecast is credited with since it was
  read (step 3), and the oldest read of an engine without a curve the scorer uses.

**Configuration Example:**
```yaml
plugins:
  - type: ttft-forecast-scorer
    name: ttft-forecast-scorer
    parameters:
      prefixMatchInfoProducerName: precise-prefix-cache-producer
  - type: max-score-picker
    name: max-score
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: ttft-forecast-scorer
        weight: 1
      - pluginRef: max-score
```

## Limits

- The dispatch bookkeeping of steps 2 and 5 is per router replica.
- Every profile's first target endpoint that carries a forecast is counted as a dispatch, so a
  decode leg of a P/D request is counted at its prefill-side new tokens.

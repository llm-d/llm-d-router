# EngineCapacity Attributes

This package defines the data structure for the concurrency limits a serving
engine runs with, used by capacity-aware flow control plugins.

## `EngineCapacity`

Carries the engine-derived capacity of an endpoint. Parsed once per pod from
the serving container's command line.

- **Key**: `EngineCapacityAttributeKey` (`EngineCapacity`)
- **Fields**:
  - `MaxNumSeqs`: The engine's `--max-num-seqs`, the maximum number of
    sequences it runs concurrently. Nil when the engine's command line does
    not set it. The engine's `--max-num-batched-tokens` is deliberately not
    carried: it bounds the tokens of a single engine step, which is not
    in-flight token capacity.

## Producers

The following plugins produce this attribute:

- **`engine-capacity-extractor`** (Data Layer): Parses `--max-num-seqs` from
  the pod's serving container command line and stamps the value on every
  endpoint of the pod. An engine whose command line does not set it yields no
  attribute.

## Consumers

The following plugins consume this attribute:

- **`concurrency-detector`** (Flow Control): Supplies a limit when neither a matched
  `endpointOverrides` entry nor the pool-level configuration sets it.

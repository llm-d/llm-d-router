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
    not set it.
  - `MaxNumBatchedTokens`: The engine's `--max-num-batched-tokens`, the token
    budget of a single engine step. Nil when the engine's command line does
    not set it.

## Producers

The following plugins produce this attribute:

- **`engine-capacity-extractor`** (Data Layer): Parses `--max-num-seqs` and
  `--max-num-batched-tokens` from the pod's serving container command line
  and stamps the values on every endpoint of the pod. An engine whose command
  line sets neither limit yields no attribute.

## Consumers

The following plugins consume this attribute:

- **`concurrency-detector`** (Flow Control): Supplies a limit when neither a matched
  `endpointOverrides` entry nor the pool-level configuration sets it.

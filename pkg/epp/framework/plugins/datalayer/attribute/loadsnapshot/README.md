# LoadSnapshot Attribute

`loadsnapshot` defines an immutable, engine-agnostic endpoint attribute
(`LoadSnapshotDataKey`) for low-latency pushed engine load frames (such as
SGLang's ZMQ PUB `LoadStat` stream).

## `LoadSnapshot`

- **Key**: `LoadSnapshotDataKey` (default producer: `load-snapshot-source`)
- **Fields**:
  - `ObservedAt`, `StalenessTTL`, `Sequence`, `Present` (`FieldMask`)
  - Queue and KV occupancy: `RunningReqs`, `WaitingReqs`, `KVUsedTokens`,
    `KVMaxTokens`, `KVCacheUsage`, `DPRank`, `WaitingUncachedTokens`,
    `TotalTokens`, `MaxRunningReqs`
  - Prefill progress: `TotalPrefillUncachedTokens`, `TotalPrefillBusyMicros`,
    `TotalPrefillSteps`
  - External cache prefetch: `WaitingPrefetchTokens`, `TotalPrefetchTokens`,
    `TotalPrefetchBusyMicros`, `TotalPrefetchReqs`
  - Decode progress: `TotalDecodeSteps`, `TotalDecodeBusyMicros`

Each populated field sets a corresponding bit in `Present` so consumers can
distinguish unreported fields from reported zero values.

## Producers

- **`load-snapshot-source`** (Data Layer, Alpha): Subscribes to per-endpoint
  push streams (SGLang ZMQ PUB `LoadStat`) and exposes the latest frame via a
  lock-free `DynamicAttribute`.
- **`orca-load-source`** (Data Layer, Alpha): Reads the load that vLLM reports in
  the headers of its responses. Fills `RunningReqs`, `WaitingReqs` and
  `KVCacheUsage`.

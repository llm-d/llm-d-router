# LMCache Attributes

This package defines the data that describes the LMCache chunks an endpoint can read.

## `ResidencyMatchInfo`

Describes, for one request and one endpoint, the prefix of the prompt that the LMCache
server of the endpoint's node can supply, chunk by chunk.

- **Key**: `ResidencyDataKey` (`LMCacheResidencyMatchInfo`)
- **Fields**:
  - `Server`: ID of the LMCache server on the endpoint's node. Empty when the node has no
    registered server.
  - `Tiers`: Tier of each chunk of the contiguous cached prefix, in prompt order: `l1`
    (memory of the server), `l2` (a storage adapter) or `p2p` (another server).
  - `Backends`: L2 adapter of each chunk in `Tiers`. Empty for a chunk that is not on `l2`.
  - `ChunkSize`: Tokens per chunk.
  - `TotalChunks`: Full chunks in the prompt.
  - `PromptTokens`: Tokens in the prompt.
  - `Unknown`: The server sent no event for longer than the producer's `staleAfter`. Its
    placements are not reported.
  - `Incomplete`: The event stream of the server has a sequence gap. An `l1` placement can
    be out of date until the next directory snapshot.
  - `NoData`: The index holds no key. The producer has no snapshot.
  - `TiersByCount`: Number of chunks in `Tiers` for each tier.
  - `ServerRetrieves`, `ServerStores`: Retrieve and store operations in flight on the
    server, from its metrics endpoint. Zero when the producer does not poll it.
  - `ServerLoadAt`: Time of that sample. Zero when there is none.

`CachedChunks` returns the length of `Tiers`.

## Producers

- **`lmcache-residency-producer`** (Request Control): Hashes the tokenized prompt into
  LMCache chunk keys and reads them in an index of LMCache chunk placements.

## Consumers

- **`lmcache-ttft-scorer`** (Scheduling): Estimates the TTFT of each endpoint from the
  tier of each cached chunk.

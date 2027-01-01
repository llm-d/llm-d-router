# KV-Events Protocol

This document describes the KV-event stream the EPP decodes with its vLLM
adapter (`engineType: vllm`, the default). An engine whose own event format the
EPP does not decode, or a sidecar next to it, can translate its events into
this format and publish them on the pod's socket; the EPP then indexes that pod
as it indexes vLLM, with no new [engine adapter](../pkg/kvevents/engineadapter/README.md).
[Declarations per engine](#declarations-per-engine) compares the fields vLLM and
SGLang send for the declarations scoring depends on.

It covers per-pod subscriptions, where the EPP dials each pod's socket
([`kv-events-source`](../pkg/epp/framework/plugins/datalayer/source/kvevents/README.md),
or `discoverPods` in `kvEventsConfig`). The deprecated bound socket
(`zmqEndpoint`) and non-ZMQ transports are out of scope.

## Socket and frames

The publisher MUST bind a ZMQ PUB socket on the port the EPP dials:
`podDiscoveryConfig.socketPort` plus the endpoint's data-parallel rank (the
global rank with `grpcBasePort`), or the endpoint's `zmqPort` under file
discovery. Every message MUST have three frames:

| Frame | Content |
|-------|---------|
| 1 | Topic. |
| 2 | Sequence number: 8 bytes, big-endian, unsigned. |
| 3 | Payload: one MessagePack-encoded batch. |

## Topic and pod identity

The topic MUST be `kv@<model>` or `kv@<pod>@<model>`, and MUST start with
`topicFilter` (`kv@` by default), which ZMQ matches as a prefix.

- `<model>` MUST be the model name the EPP scores requests for. The EPP hashes
  request keys with it and keeps block hashes per model. It MUST NOT contain
  `@`.
- The EPP attributes every message to the endpoint it dialed, so the topic
  needs no pod. When present, `<pod>` MUST name that pod: its address, with or
  without a port, or its name. The EPP drops a message whose topic names
  another address.

## Sequence numbers

Sequence numbers MUST start at 0 when the publisher starts and grow by one per
batch, with no gap and no repeat.

- A number lower than the previous one means the publisher restarted: the EPP
  drops everything it indexed for the pod and indexes the new stream. Blocks an
  engine keeps across a sidecar restart stay out of the index until the engine
  stores them again or a snapshot restores them.
- The EPP does not request replay; `replaySocketPort` is ignored. Without
  `snapshotSocketPort` the EPP cannot recover a lost batch.
- With `snapshotSocketPort` set, the EPP loads the publisher's snapshot when it
  joins mid-stream and after a gap or a restart, using vLLM's snapshot protocol,
  which this document does not cover. Serving snapshots is optional.

## Batch

The payload is a MessagePack array:

| Index | Field | Type | Rule |
|-------|-------|------|------|
| 0 | `ts` | float | MUST. Seconds since the Unix epoch. Read only to measure how far the index lags behind the engine. |
| 1 | `events` | array of events | MUST. MAY be empty. |
| 2 | `data_parallel_rank` | int or nil | MAY. Not read: each rank is its own endpoint. |
| 3 | `publisher_id` | 16-byte binary | MAY. Read only with `snapshotSocketPort`, where a new value marks a restart. |

The EPP skips elements past these.

## Events

An event is either an array, `[tag, field, ...]` with the fields in the order
listed below, or a map that holds the tag under `type` and each field under its
name. The tag is the string `BlockStored`, `BlockRemoved` or `AllBlocksCleared`.
The EPP skips array fields past the last one listed and map keys it does not
know. It skips an event with any other tag, counts it in
`llm_d_epp_kv_cache_events_unknown_tags_skipped_total`, and indexes the rest of
the batch.

### BlockStored

| # | Field | Type | Required | Meaning |
|---|-------|------|----------|---------|
| 1 | `block_hashes` | array of hash | yes | One hash per engine block, in token order. |
| 2 | `parent_block_hash` | hash or nil | in arrays | Hash of the block before the first one, already stored; nil when the first block starts the prompt. |
| 3 | `token_ids` | array of int | yes | `block_size` tokens per block. |
| 4 | `block_size` | int | yes | Tokens per engine block. |
| 5 | `lora_id` | int or nil | no | LoRA adapter ID. |
| 6 | `medium` | string or nil | no | Tier that holds the blocks; nil means `gpu`. |
| 7 | `lora_name` | string or nil | no | Replaces `<model>` in the request keys of these blocks. |
| 8 | `extra_keys` | array or nil | no | Per block, nil or vLLM's extra keys: the LoRA name, one `[hash, offset]` pair per multimodal item, the cache salt. |
| 9 | `group_idx` | int or nil | no | KV-cache group; MUST NOT be negative. The EPP skips the group's stores until one names its kind. |
| 10 | `kv_cache_spec_kind` | string or nil | no | The group's cache kind, such as `full_attention`. The EPP remembers it per pod and group; [Prefix index admission](../pkg/kvevents/engineadapter/README.md#prefix-index-admission) lists the kinds it indexes. |
| 11 | `kv_cache_spec_sliding_window` | int or nil | no | The group's window, in tokens. |
| 12 | `locality` | string or nil | no | Not read. |
| 13 | `ownership` | string or nil | no | Not read. |
| 14 | `session_id` | string or nil | no | Read by the in-flight load producer. |
| 15 | `lookahead_token_ids` | array or nil | no | Per block, an array of the tokens after the block that its hash covers. |

`token_ids` MUST be empty or hold `block_size` tokens for each hash in
`block_hashes`. Only two kinds of store may list fewer hashes: `sliding_window`
those of the blocks still inside the window, and `mamba` the one block that
holds the saved state.

### BlockRemoved

| # | Field | Type | Required | Meaning |
|---|-------|------|----------|---------|
| 1 | `block_hashes` | array of hash | yes | Blocks that left the tier. |
| 2 | `medium` | string or nil | no | Tier they left; nil means `gpu`. |
| 3 | `group_idx` | int or nil | no | KV-cache group. |
| 4 | `locality` | string or nil | no | Not read. |
| 5 | `ownership` | string or nil | no | Not read. |

A publisher MUST send one removal for every store of a hash on a tier and
group: the EPP evicts the block after the last one.

### AllBlocksCleared

The EPP reads no fields and drops every block of the pod on every tier.

## Values

- A hash is a MessagePack integer, signed or unsigned, read as its 64-bit
  two's-complement value, or binary of 1 to 64 bytes, of which the EPP keeps
  the last 8 as a big-endian integer.
- Pods that serve the same model share the EPP's map from block hash to
  request key. Two blocks with different content MUST NOT share a hash, on one
  pod or across pods; hashes that differ only before their last 8 bytes
  collide. A removal and a child's `parent_block_hash` MUST repeat the hash the
  block was stored under. A block hash MUST NOT be 0, which reads as no parent.
  Hashes need not match vLLM's.
- A token ID is a MessagePack integer from 0 to 2^32-1; the EPP clamps other
  integers into that range.
- `block_size`, `lora_id`, `group_idx` and `kv_cache_spec_sliding_window` are
  MessagePack integers, and every string is a MessagePack string.

## What precise prefix-cache scoring reads

The EPP computes each stored block's request key from `token_ids`, the parent's
key, the model (or `lora_name`) and `extra_keys`, and scores a pod by the keys
it holds on each tier. `token_ids` MUST therefore be the tokens the router's
tokenizer produces for the same prompt. `block_hashes` only link stores,
removals and parents. A store with empty `token_ids` adds its tier to the blocks
its hashes already map to.

`medium`, lowercased, names the tier, and
[Cache tiers](../pkg/epp/framework/plugins/requesthandling/dataproducer/preciseprefixcache/README.md#cache-tiers)
sets each tier's weight. The default weights name `gpu`, `cpu`, `cpu_pinned`,
`storage`, `disk`, `shared_storage`, `external` and `object_store`.

A cache salt is a bare string in the extra keys of a prompt's first block. A
publisher that sends salts SHOULD set `group_idx` and `kv_cache_spec_kind`. In a
text-only event without `group_idx`, the EPP reads the string as a multimodal
hash, and if its `blockSizeTokens` is smaller than `block_size`, a salted prompt
matches only its first block.

The EPP sets each pod's key format from that pod's events. Without
`lookahead_token_ids`, a block is keyed by its own tokens. vLLM with EAGLE or MTP
hashes each block over the next token as well and reports that token per block,
and the EPP then keys the blocks by token pairs. Each block MUST list exactly one
token: the first token of the next block, and for the last block the token after
it. The EPP skips a store that lists more, and one without `token_ids` that lists
any.

A translator MUST take the key format from the engine's events and MUST NOT infer
it from a speculative-decoding flag: under EAGLE, SGLang keys pages by token pairs
unless the model's cache tree has a `state` family. Such pages belong in SGLang's
format (`engineType: sglang`): from this one the EPP would count a page too many
for a prompt that is one token longer than a whole number of pages.

## Declarations per engine

The EPP reads the fields in the last column and skips the others.

| Declaration | vLLM | SGLang | The EPP reads |
|-------------|------|--------|---------------|
| Key format | `lookahead_token_ids`: per block, the tokens after the block that its hash covers | `token_ids` as `[token, next]` pairs | both, as the token after the last block |
| Tier | `medium`: `GPU`, `CPU` or `STORAGE`; `locality`: `LOCAL` or `REMOTE` | `medium`: `GPU`, `CPU_PINNED`, `DISK` or `EXTERNAL` | `medium`, lowercased |
| KV group | `group_idx`, `kv_cache_spec_kind`, `kv_cache_spec_sliding_window` | none | all three; a store without `group_idx` is indexed without a kind check |
| Owner | `ownership` | `ownership`, and an `/owner/<digest>` suffix on the topic | none; the SGLang adapter strips the suffix from the model |

The SGLang adapter reads `block_hashes`, `parent_block_hash`, `token_ids`,
`block_size`, `lora_id`, `medium`, `cache_salt`, `session_id` and `lora_name`
from a store, `mm_routing_spans` and `request_cache_salt` from map events only,
and `block_hashes` and `medium` from a removal. Like the vLLM adapter, it skips
fields it does not list.

## Malformed input

- A message with another frame count or a sequence frame shorter than 8 bytes
  is dropped and counted as `reason="malformed_frame"` in
  `llm_d_epp_kv_cache_events_dropped_total`. One whose topic names another
  pod's address is dropped as `reason="topic_pod_mismatch"`.
- A payload that does not decode drops the whole batch, events before the error
  included (`reason="decode_error"`): a payload that is not an array of at least
  two elements, an event that is neither an array nor a map, a map without
  `type`, a known event that lacks a required field or holds a field of the
  wrong type, or a negative `group_idx`.
- Some decodable stores are skipped and counted by `reason` in
  `llm_d_epp_kv_cache_events_stores_skipped_total`: one whose
  `parent_block_hash` the EPP cannot resolve, one without `token_ids` whose
  blocks the EPP does not know, one with `lora_id` and no `lora_name`, one with
  `lookahead_token_ids` the EPP cannot use, and a grouped store whose kind the
  EPP does not index or whose tokens do not fill its blocks.

## Testing a translator

Decode each recorded payload with the adapter the EPP uses:

```go
_, _, batch, err := engineadapter.NewVLLMAdapter().ParseMessage(
	&kvevents.RawMessage{Topic: topic, Payload: payload})
```

A conforming payload returns no error and an empty `batch.SkippedTags`.
`TestReleaseCaptures` runs the same check in CI on batches recorded from engine
releases with [`hack/engine-capture`](../hack/engine-capture/README.md).

To check a running stream, set `kvEventsConfig.eventRecordingPath` for a capture
session ([Per-worker KV events](discovery.md#per-worker-kv-events)): the EPP
appends every event message it receives to that file, and `Pool.ReplayFile`
feeds the recording back through a pool.

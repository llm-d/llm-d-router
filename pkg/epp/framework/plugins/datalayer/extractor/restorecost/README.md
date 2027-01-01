# KV Restore Cost Extractor

**Type:** `kv-restore-cost-extractor`

Measures how long each endpoint takes to bring offloaded KV cache back into GPU
memory, per tier, from vLLM's transfer counters. It stores the result as a
`RestoreCost` attribute that a plugin can read to price a prefix hit outside GPU
memory.

## What it reads

| vLLM metric | Tier key | What it covers |
| --- | --- | --- |
| `vllm:kv_offload_load_bytes_total`, `vllm:kv_offload_load_time_total` | `cpu` | Finished loads from CPU memory into GPU memory |
| `vllm:kv_offload_tiering_read_bytes_total`, `vllm:kv_offload_tiering_read_time_total` | vLLM's `tier` label, such as `1:fs` | Finished reads from a secondary tier into CPU memory, with `TieringOffloadingSpec` |
| `vllm:kv_offload_config_info` | | The CPU tier's size in bytes and in tokens, which gives the bytes per token |

vLLM v0.33.0 is the first release with all of them. An endpoint that reports none
of them gets no attribute, and a tier that reports no read time, such as `p2p`,
gets no entry.

On each scrape the extractor adds the increase of a tier's counters, summed over
the engines behind the endpoint's port, to that tier's average of seconds per
byte. A transfer weighs by its size and its age, with a time constant of one
minute. A tier without new transfers keeps its average. The first scrape counts
every transfer since the engine started, and counters that went down count from
zero.

## Attribute produced

- **Type:** `*RestoreCost` (from `attribute/restorecost`)
- **Attribute:** `KVRestoreCost`
- **Producer:** the extractor's instance name

`SecondsPerToken(tier, shards)` returns the time to bring one token of KV from a
tier into GPU memory. A hit in a secondary tier is read into CPU memory and then
loaded, so its cost is the sum of both.

`shards` is the number of GPU workers that load a part of each token at the same
time. vLLM adds up the seconds of all workers and its metrics do not report how
many there are, so the caller passes the tensor-parallel size times the
pipeline-parallel size. It is 1 when the workers share one copy in CPU memory,
which vLLM does for MLA models on one host.

`UpdatedAt` and `WeightedBytes` tell how recent a tier's average is and how much
data is behind it.

The counters hold transfer time only. Lookups, queues, and the wait of a request
for its next scheduler step after an asynchronous load are not in them. The bytes
per token are those of a request with `max_model_len` tokens; a model with
sliding-window layers stores more per token for shorter requests.

## Configuration

The extractor takes no parameters. It is Alpha, so the EPP must run with
`--allow-experimental-plugins`. Listing the metrics source under
`dataLayer.sources` replaces the default wiring, so name both extractors:

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: metrics-data-source
- type: core-metrics-extractor
- type: kv-restore-cost-extractor
dataLayer:
  sources:
  - pluginRef: metrics-data-source
    extractors:
    - pluginRef: core-metrics-extractor
    - pluginRef: kv-restore-cost-extractor
```

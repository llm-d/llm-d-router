# Plugin Metric Protocol

This document describes the contract the EPP expects from model servers
it routes traffic to. Because the EPP uses a pluggable architecture, the
requirements below describe what is needed to use the built-in plugins;
individual plugins may relax or extend these requirements.

## Metrics Reporting

The inference extension scrapes metrics from the model servers to make optimal request scheduling
decisions. The model servers MUST provide the following metrics via a Prometheus endpoint. The exact
metric names don't necessarily need to be the same as the recommended names here, however the
metric types and semantics MUST follow this doc.

Each metric below lists the plugins that need it under **Required by**, and the plugins that read it when present under **Read by**: an `endpoint-attribute-scorer` scores an endpoint that does not expose the metric 0. You only need to expose metrics for plugins you are using.

### TotalQueuedRequests

The current total number of requests in the queue.

- **Type:** Gauge
- **Read by:** `endpoint-attribute-scorer` on `WaitingQueueSize` (in the default configuration)
- **Required by:** `queue-scorer`, `load-aware-scorer`, `latency-scorer` (via `predicted-latency`)

| Model server | Metric |
| --- | --- |
| vLLM | `vllm:num_requests_waiting` |
| SGLang | `sglang:num_queue_reqs{priority=""}` |
| ATOM | `atom:requests_waiting` |
| Glyd | `glyd_queue_depth` |
| Triton TensorRT-LLM | `nv_trt_llm_request_metrics{request_type=waiting}` |
| trtllm-serve | `trtllm_num_requests_waiting` |

### TotalRunningRequests

The current total number of requests actively being served on the model server.

- **Type:** Gauge
- **Read by:** `endpoint-attribute-scorer` on `RunningRequestsSize`
- **Required by:** `running-requests-size-scorer`, `latency-scorer` (via `predicted-latency`)

| Model server | Metric |
| --- | --- |
| vLLM | `vllm:num_requests_running` |
| SGLang | `sglang:num_running_reqs{priority=""}` |
| ATOM | `atom:requests_running` |
| Glyd | `glyd_sequences_running` |
| Triton TensorRT-LLM | `nv_trt_llm_request_metrics{request_type=scheduled}` |
| trtllm-serve | `trtllm_num_requests_running` |

### KVCacheUtilization

The current KV cache utilization in percentage.

- **Type:** Gauge
- **Read by:** `endpoint-attribute-scorer` on `KVCacheUsagePercent` (in the default configuration)
- **Required by:** `kv-cache-utilization-scorer`, `latency-scorer` (via `predicted-latency`)

| Model server | Metric |
| --- | --- |
| vLLM | `vllm:kv_cache_usage_perc` |
| SGLang | `sglang:token_usage` |
| ATOM | `atom:kv_cache_usage_ratio` |
| Glyd | `glyd_kv_cache_usage_ratio` |
| Triton TensorRT-LLM | `nv_trt_llm_kv_cache_block_metrics{kv_cache_block_type=fraction}` |
| trtllm-serve | `trtllm_kv_cache_utilization` |

### BlockSize (optional)

The block size in tokens to allocate memory. Used to auto-tune the approximate prefix cache.
If absent, the value is taken from the `approximate-prefix` plugin's `BlockSizeTokens` config.

- **Type:** Labeled/Gauge
- **Required by:** `prefix-cache-scorer`, `prefix-cache-affinity-filter` (via `approximate-prefix` when `AutoTune` is enabled)

| Model server | Metric | Label |
| --- | --- | --- |
| vLLM | `vllm:cache_config_info` | `block_size` |
| SGLang | `sglang:page_size` | — |
| Glyd | `glyd_cache_config_info` | `block_size` |
| Triton TensorRT-LLM | `nv_trt_llm_kv_cache_block_metrics{kv_cache_block_type=tokens_per}` | — |
| trtllm-serve | `trtllm_kv_cache_tokens_per_block` | — |

### NumGPUBlocks (optional)

The total number of blocks in the HBM KV cache. Used to auto-tune the approximate prefix cache.
If absent, the value is taken from the `approximate-prefix` plugin's `LRUCapacityPerServer` config.

- **Type:** Labeled/Gauge
- **Required by:** `prefix-cache-scorer`, `prefix-cache-affinity-filter` (via `approximate-prefix` when `AutoTune` is enabled)

| Model server | Metric | Label |
| --- | --- | --- |
| vLLM | `vllm:cache_config_info` | `num_gpu_blocks` |
| SGLang | `sglang:num_pages` | — |
| Glyd | `glyd_cache_config_info` | `num_gpu_blocks` |
| Triton TensorRT-LLM | `nv_trt_llm_kv_cache_block_metrics{kv_cache_block_type=max}` | — |
| trtllm-serve | `trtllm_kv_cache_max_blocks` | — |

With trtllm-serve's default KV cache manager, `trtllm_kv_cache_max_blocks` counts GPU and host
(`kv_cache_config.host_cache_size`) blocks together, so the auto-tuned capacity already covers the
host tier. With `use_kv_cache_manager_v2` the gauge counts GPU blocks only and the host tier is not
reported (NVIDIA/TensorRT-LLM#21395); set `lruCapacityPerServer` with `autoTune: false` on such
deployments.

With vLLM's TurboQuant KV cache (for example `--kv-cache-dtype turboquant_k8v4`),
`vllm:cache_config_info` also carries `cache_dtype` and a `kv_cache_dtype_skip_layers` list. The
router ignores both labels and reads `block_size` and `num_gpu_blocks` as the engine reports them.
With `autoTune: false`, `lruCapacityPerServer` keeps its configured value after a dtype change,
so re-check it against the new reported capacity.

### TotalKVCacheTokens (optional)

The capacity in tokens of the model server's offload-extended KV cache, for example a host-memory
tier that holds a copy of the HBM cache. Used to auto-tune the approximate prefix cache: the
per-pod index is sized to the larger of this value and NumGPUBlocks x BlockSize, or to one of
them when the producer's `capacityTiers` lists a single tier. Absent on model servers without an
offload tier.

- **Type:** Labeled/Gauge
- **Required by:** `prefix-cache-scorer`, `prefix-cache-affinity-filter` (via `approximate-prefix` when `AutoTune` is enabled)

| Model server | Metric | Label | Notes |
| --- | --- | --- | --- |
| vLLM | `vllm:kv_offload_config_info` | `cpu_kv_cache_size_tokens` | Releases after v0.32.0, with `CPUOffloadingSpec` or `TieringOffloadingSpec`. The series appears after the engine's first scheduler step. |
| SGLang | `sglang:hicache_host_total_tokens` | — | v0.5.10 and later, with `--enable-hierarchical-cache`. |
| Glyd | `glyd_kv_offload_config_info` | `cpu_kv_cache_size_tokens` | Present once the host tier holds a block (`--kv-host-memory`). |
| trtllm-serve | — | — | Not needed under the default KV cache manager, see NumGPUBlocks. |

### KVCacheOffloadDetection (optional)

A metric whose value above zero reports that the model server has offloaded KV cache to another
tier. When it is above zero and TotalKVCacheTokens is not reported, the approximate prefix cache
logs a warning, once per pod, that the index covers the HBM tier only.

| Model server | Metric |
| --- | --- |
| vLLM | `vllm:kv_offload_total_bytes_total`. The `OffloadingConnector` registers it at zero on startup, so a zero value does not count. |

## LoRA Adapter Serving

**Required by:** `lora-affinity-scorer`; `lora-residency-scorer` reads only `max_lora` and `running_lora_adapters`

Model servers that support dynamic LoRA serving can benefit from the LoRA affinity algorithm. Note
the current LoRA affinity algorithm in this EPP is highly biased towards vLLM's current
dynamic LoRA implementation.

The model servers MUST support serving a LoRA adapter specified in the `model` argument of the
request, provided the requested adapter is valid.

The model server MUST expose the following LoRA adapter metrics via the same Prometheus endpoint:

* Metric name implemented in vLLM: `vllm:lora_requests_info`
* Metric type: Gauge
* Metric value: The last updated timestamp (so the EPP can find the latest).
* Metric labels:
  * `max_lora`: The maximum number of adapters that can be loaded to GPU memory to serve a batch.
    Requests will be queued if the model server has reached MaxActiveAdapter and cannot load the
    requested adapter. Example: `"max_lora": "8"`.
  * `running_lora_adapters`: A comma separated list of adapters that are currently loaded in GPU
    memory and ready to serve requests. Example: `"running_lora_adapters": "adapter1, adapter2"`
  * `waiting_lora_adapters` (required by `lora-affinity-scorer` only): A comma separated list of
    adapters that are waiting to be served. Example: `"waiting_lora_adapters": "adapter1, adapter2"`

## Prefix Cache Reuse

**Required by:** `precise-prefix-cache-producer`, `prefix-cache-scorer`, `prefix-cache-affinity-filter`

The EPP supports prefix cache optimized request scheduling via the
[precise prefix cache producer](../pkg/epp/framework/plugins/requesthandling/dataproducer/preciseprefixcache/README.md).
To benefit from optimal prefix-aware request scheduling, model servers SHOULD support prefix
cache reuse, such as the [vllm automatic prefix caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html) feature.

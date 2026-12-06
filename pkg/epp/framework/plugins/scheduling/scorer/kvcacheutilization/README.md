# KV Cache Utilization Scorer Plugin

**Type:** `kv-cache-utilization-scorer`

This plugin scores candidate endpoints using each endpoint's current KV-cache utilization.


## What it does

For each candidate endpoint, the plugin computes:

```
  {score(endpoint)} = 1 - {kvCacheUsagePercent}
```

Where `kvCacheUsagePercent` is read from endpoint metrics.

This means:

- lower KV-cache usage -> higher score
- higher KV-cache usage -> lower score

Endpoints with no written metrics (nil metrics, or a zero `UpdateTime`) are left unscored.
The scheduler treats an omitted score as a zero contribution from this plugin.
An endpoint that has reported KV-cache usage of 0 still scores 1.0.

## Scheduling intent

The scorer returns category `Distribution`, so it helps spread traffic away from endpoints with high KV-cache pressure.

## Inputs consumed

The plugin consumes:

- `metrics.KVCacheUsagePercentKey` (`ScalarMetricValue`)

## Configuration

This scorer currently has no runtime parameters.

**Configuration Example:**
```yaml
plugins:
  - type: kv-cache-utilization-scorer
    name: kv-cache-util
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: kv-cache-util
        weight: 1
```

## vLLM-Omni pools

The built-in `vllm-omni` engine mapping in the core metrics extractor leaves
KV usage unmapped, because omni pipelines differ in stage topology (diffusion
stages have no KV cache, and thinkers such as NemotronH are Mamba hybrids).
This scorer therefore reads nothing and returns no score on those pools. To
enable it, configure a `core-metrics-extractor` override naming the stage
whose cache matters for your deployment; for Qwen3-Omni that is the Thinker:

```yaml
plugins:
- type: core-metrics-extractor
  parameters:
    engineConfigs:
    - name: vllm-omni
      queuedRequestsSpec: vllm_omni:num_requests_waiting
      runningRequestsSpec: vllm_omni:num_requests_running
      kvUsageSpec: 'vllm:kv_cache_usage_perc{stage="0"}'
```

## Multi-cluster support

`multicluster-kv-cache-utilization-scorer` is the cluster-scoped variant. The stock per-pod KV field is empty on a cluster-endpoint, so it scores on the `llm-d.ai/multicluster-kv-cache-utilization` attribute. The `multicluster-metrics-data-source` scrapes the peer cluster and the `multicluster-metrics-extractor` writes that attribute from the pool's aggregate KV metric. Configure both in `dataLayer`, otherwise this scorer sees no pool metric and returns no score. See the [wiring example](../../../README.md#example). With [`multicluster-rendezvous-filter`](../../filter/rendezvous/README.md), this scorer picks the cluster for spilled conversations and requests with no session key.

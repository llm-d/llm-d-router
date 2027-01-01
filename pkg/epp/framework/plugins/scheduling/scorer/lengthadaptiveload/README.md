# Length-Adaptive Load Scorer Plugin

**Type:** `length-adaptive-load-scorer`

This plugin scores candidate decode endpoints using the DualPath Section 6.1 decode scheduling rule ([arXiv:2602.21548](https://arxiv.org/pdf/2602.21548)), balancing active request concurrency and resident KV cache token load without static prompt-length thresholds.

## What it does

For each scheduling cycle with candidate endpoints `E` and an incoming request of estimated prompt length `len_r` (from `request.Body.TokenizedRequest.TokenCount()`, falling back to `request.RequestSizeBytes / 4`):

1. Read each endpoint's active request count `seq_e` (`InFlightLoad.Requests`) and active KV token load `tok_e` (`max(InFlightLoad.Tokens, decodeTokens[e])`, where `decodeTokens[e]` retains prompt tokens from `PreRequest` until `EndOfStream`).
2. Compute the dynamic per-endpoint token cap:

   ```text
   Z = tokenCapFactor * (len_r + sum_{e in E} tok_e) / |E|
   ```

3. Partition endpoints into three disjoint score bands so `max-score-picker` enforces DualPath's strict tier priority:
   - **Category 2 (`[0.6, 1.0]`):** Endpoints within HBM capacity (`tok_e + len_r <= cap_e`) and within the token cap (`tok_e + len_r <= Z`). Ranked by minimum `seq_e`, breaking ties by minimum `tok_e`.
   - **Category 1 (`[0.2, 0.5]`):** Endpoints within HBM capacity (`tok_e + len_r <= cap_e`) that exceed the token cap (`tok_e + len_r > Z`). Ranked by minimum `tok_e`, breaking ties by minimum `seq_e`.
   - **Over-HBM fallback (`[0.0, 0.1]`):** Endpoints exceeding HBM capacity (`cap_e > 0` and `tok_e + len_r > cap_e`). Ranked by minimum `tok_e`, breaking ties by minimum `seq_e`.

Endpoint HBM KV token capacity `cap_e` is resolved in three tiers:
1. Pod label `maxTokenCapacityLabel` (if present and positive).
2. Explicit `maxTokenCapacity` parameter (if positive).
3. Scraped engine metrics (`KvCacheMaxTokenCapacity`, or `CacheBlockSize * CacheNumBlocks`).

If all three are zero or unset, the HBM feasibility check is skipped and all endpoints are partitioned between Category 2 and Category 1 by `Z`.

## Scheduling intent

The scorer returns category `Distribution`, balancing both batch concurrency and KV cache token capacity across decode endpoints.

## Inputs consumed

The plugin consumes:
- `tokenizer.TokenizedPromptDataKey` (`fwkrequest.TokenizedRequest`)
- `attrconcurrency.InFlightLoadDataKey` (`*attrconcurrency.InFlightLoad`)

## Configuration

The scorer supports the following runtime parameters:

- `tokenCapFactor` (float, default: `1.05`): Positive multiplier applied to the projected mean token load when computing `Z`.
- `maxTokenCapacity` (integer, default: `0`): Default KV cache token capacity per endpoint. Leave at `0` to derive capacity from scraped engine metrics.
- `maxTokenCapacityLabel` (string, default: `"llm-d.ai/max-kv-tokens"`): Pod label key used to override KV token capacity per endpoint in heterogeneous pools.
- `inFlightLoadProducerName` (string, optional): Name of a specific `inflight-load-producer` instance to read from.

**Configuration Example (P/D Disaggregation):**
```yaml
plugins:
  - type: token-producer
  - type: inflight-load-producer
  - type: length-adaptive-load-scorer
    parameters:
      tokenCapFactor: 1.05
schedulingProfiles:
  - name: decode
    plugins:
      - pluginRef: decode-filter
      - pluginRef: length-adaptive-load-scorer
      - pluginRef: max-score-picker
```

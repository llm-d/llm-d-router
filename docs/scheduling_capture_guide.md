# Guide: reading a scheduling capture

A [scheduling capture](scheduling_capture.md) of your own traffic answers two questions: where prefix-cache reuse gets lost, and which `nonCachedTokens` fits the `prefix-based-pd-decider`. This guide takes a capture and reads it.

The outputs come from a test setup: four vLLM endpoints simulated by [llm-d-inference-sim](https://github.com/llm-d/llm-d-inference-sim), each with 1000 KV blocks of 64 tokens, and sessions of four turns that start from one of 40 system prompts.

## 1. Enable the endpoints

Set the flag in the chart values:

```yaml
router:
  epp:
    flags:
      enable-scheduling-capture: true
```

Create a service account that may use the endpoints, and open the metrics port of one router pod:

```shell
NAMESPACE=default
kubectl create serviceaccount capture -n "$NAMESPACE"
kubectl create clusterrole epp-scheduling-capture --verb=get,post --non-resource-url='/debug/capture/*'
kubectl create clusterrolebinding epp-scheduling-capture --clusterrole=epp-scheduling-capture --serviceaccount="${NAMESPACE}:capture"
TOKEN=$(kubectl create token capture -n "$NAMESPACE")

kubectl port-forward -n "$NAMESPACE" deployment/my-router-epp 9090 &
METRICS=http://localhost:9090
```

## 2. Take the capture

```shell
curl -X POST -H "Authorization: Bearer $TOKEN" "$METRICS/debug/capture/start?duration=2m"
curl -sN -H "Authorization: Bearer $TOKEN" "$METRICS/debug/capture/records" > capture.ndjson
curl -s -H "Authorization: Bearer $TOKEN" "$METRICS/debug/capture/status" | jq
```

If your plugins read a prefix producer other than `approx-prefix-cache-producer`, name it in the start call, for example with `&prefixMatchInfoProducerName=precise-prefix-cache-producer`. If no producer has the name, the records hold no prediction, and step 5 has nothing to count.

The second command returns when the capture is over. It is complete when the status says `"stopReason": "duration"` and `"dropped": 0`:

```json
{
  "state": "stopped",
  "stopReason": "duration",
  "startTime": "2026-12-24T19:39:32.888834538-05:00",
  "stopTime": "2026-12-24T19:41:32.898549029-05:00",
  "sampleRate": 1,
  "duration": "2m0s",
  "maxBytes": 52428800,
  "blockSize": 64,
  "prefixMatchInfoProducerName": "approx-prefix-cache-producer",
  "decisions": 1335,
  "sampled": 1335,
  "records": 1332,
  "bytes": 1544515,
  "dropped": 0,
  "unfinished": 3
}
```

Sources of error:

- **Sampling.** Leave `sampleRate` at 1, and choose a shorter `duration` if a capture stops at `maxBytes`. A sample misses requests that filled the cache. From a capture with 90.9% ideal reuse, a tenth of the records gives 74.2%.
- **A short capture.** The replay starts with empty caches, and the engines don't. When the observed rates are above the ideal, the capture was too short. The last 100 of 1362 records give 75.4% ideal and 91.0% observed, the last 900 give 89.8% and 91.9%.
- **Estimated tokens.** Without a configured [`token-producer`](../pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer/README.md) the router counts 4 bytes of text as one token. The blocks are then approximate, and the engine's rate can be off against the other lines. The `vllm` backend counts exactly.

## 3. Count the KV blocks of the fleet

`doctor analyze` needs the KV cache size of all pods together, in blocks of the capture's `blockSize`. vLLM reports the size of one pod:

```shell
curl -s "$POD_IP:8000/metrics" | grep '^vllm:cache_config_info'
```

```text
vllm:cache_config_info{block_size="64",cache_dtype="auto",num_cpu_blocks="0",num_gpu_blocks="1000"} 1
```

That is 1000 blocks of 64 tokens in one pod, and 4000 in a fleet of four. If `block_size` differs from the capture's `blockSize`, convert first: 4000 blocks of 16 tokens are 1000 blocks of 64.

## 4. Find the largest drop

```shell
go run ./tools/doctor analyze --fleet-kv-blocks 4000 capture.ndjson
```

```text
LADDER (prefix-cache hit rate, in blocks)
  Ideal              unbounded shared cache                90.9%
  Capacity bound     fleet KV capacity, one shared cache   90.9%
  Perfect routing    same capacity split per endpoint      90.4%
  Routed             the router's picks, same caches       79.1%
  Observed (router)  router-predicted cached tokens        79.1%
  Observed (engine)  engine-reported cached tokens         79.2%
records: 1332 (0 failed, 0 without block hashes), endpoints: 4, blocks: 50497
```

| Compare | A drop means | What helps |
|---|---|---|
| Ideal with 100% | New text, or prompts that share little | Put what the requests share at the start of the prompt |
| Capacity bound with ideal | Prefixes are evicted before they are used again | More KV cache: offloading, more pods |
| Perfect routing with capacity bound | The cache is split over the pods, and some of them run full | More KV cache per pod |
| Routed with perfect routing | The router picks pods that don't have the prefix | `prefix-cache-scorer`, or a higher weight for it |
| Observed (engine) with observed (router) | The router counts on blocks that the engine has evicted | `precise-prefix-cache-producer`, which follows the engine's KV events |

Routed can also be above perfect routing, because perfect routing follows the longest prefix without a look at the load. That fills some pods while others have room.

If the last line says `n/a`, the responses carry no cached tokens. vLLM reports them with `--enable-prompt-tokens-details`.

Here 11 points get lost between perfect routing and routed. This router ran without a `prefix-cache-scorer`. The same traffic with the scorer, at weight 3 next to two load scorers at weight 2:

```text
LADDER (prefix-cache hit rate, in blocks)
  Ideal              unbounded shared cache                90.9%
  Capacity bound     fleet KV capacity, one shared cache   90.9%
  Perfect routing    same capacity split per endpoint      90.9%
  Routed             the router's picks, same caches       90.7%
  Observed (router)  router-predicted cached tokens        90.7%
  Observed (engine)  engine-reported cached tokens         90.7%
records: 1362 (0 failed, 0 without block hashes), endpoints: 4, blocks: 51641
```

To see what another cache size would keep, run the command again with another `--fleet-kv-blocks`. It needs no new capture.

If the capture holds more than one scheduling profile, such as `prefill` and `decode`, choose one with `--profile` and count only the blocks of its pods.

## 5. Choose `nonCachedTokens`

The [`prefix-based-pd-decider`](disaggregation.md#prefix-based-pd-decider) sends a request to a prefill endpoint when at least `nonCachedTokens` of its prompt tokens are not cached on the decode endpoint. The decode records of a capture show how many requests that is for each value, and how much of the prompt work they carry:

```shell
jq -rs --argjson promptTokens 0 '
  [.[] | select(.profile == "decode" and .predictedCachedTokens != null)
       | ((.blockHashes | length) * .blockSize) as $prompt
       | {$prompt, uncached: ($prompt - .predictedCachedTokens)}] as $all
  | if $all == [] then error("no decode record has predicted cached tokens") else . end
  | ["nonCachedTokens", "requests", "uncached tokens"],
    (256, 512, 1024, 2048, 4096 | . as $n
      | [$all[] | select(.prompt >= $promptTokens and .uncached >= $n) | .uncached] as $remote
      | [$n, "\(100 * ($remote | length) / ($all | length) | round)%",
             "\(100 * ($remote | add // 0) / ([$all[].uncached] | add) | round)%"])
  | @tsv' capture.ndjson
```

If the decider sets `promptTokens`, put the same value into the first line: it keeps shorter prompts on the decode endpoint.

```text
nonCachedTokens	requests	uncached tokens
256	71%	96%
512	49%	89%
1024	33%	78%
2048	20%	58%
4096	1%	6%
```

This capture is from two prefill and two decode endpoints with 4000 KV blocks each, and turns of 32 to 4096 tokens. With 1024, a third of the requests go to prefill, and they carry 78% of the tokens that have to be computed.

The prompt length counts the last block in full, so a request can look up to 63 tokens longer than it is. The capture ran with `nonCachedTokens: 512`, and the router sent 421 of 912 requests (46%) to prefill.

Before you enable disaggregation, you get a first estimate from the one profile you have: replace `decode` with its name. The table does not say which value is the fastest, because that depends on the KV transfer in your cluster. Try two values and compare `llm_d_epp_request_ttft_seconds`.

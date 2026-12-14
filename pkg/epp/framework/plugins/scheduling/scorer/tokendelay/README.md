# Token Delay Scorer Plugin

**Type:** `token-delay-scorer` (Alpha)

`token-delay-scorer` ranks candidate endpoints in one shared physical unit: **equivalent uncached prefill tokens**. Homogeneous pools need no scorer weights or throughput calibration.

Separate scorers (`prefix-cache-scorer`, `token-load-scorer`, and `kv-cache-utilization-scorer`) mix incompatible units: hit ratio, token count, and memory fraction. Hard cold-KV percentage filters avoid weight tuning, but they introduce cliffs that pin warm hotspots to 100% KV until preemptions or false shedding occur. Percentage cutoffs also treat 5% free KV identically on an 80 GB GPU with 20,000 free tokens and on a smaller cache with less than one prompt left.

Under chunked prefill, running one uncached prefill token delays both the arriving request and every active decoder on that endpoint by roughly one prefill-token step. One uncached token therefore costs `1 + running` token-equivalents of aggregate wait. Adding queued prefill tokens, smooth KV-cache and sequence-slot headroom pressure, and an optional relative prefill speed puts every placement trade-off on the same scale.

## When to use this scorer

Use `token-delay-scorer` as the sole scorer on monolithic pools running co-located chunked prefill and decode when you want prefix locality, load balancing, and KV headroom in one objective without hand-tuned weights.

- Use `prefix-cache-scorer`, `token-load-scorer`, or `kv-cache-utilization-scorer` instead when you need separate per-signal weights or independent scoring stages.
- For disaggregated pools with separate prefill and decode stages, use stage-appropriate scorers on decode endpoints.

The scorer keeps no per-replica state. Active-active EPP replicas share in-flight load and prefix-cache windows through `inflight-load-producer` and `approx-prefix-cache-producer` when `syncCrossReplicaState` is enabled (the default for both producers).

## Quick start

`token-delay-scorer` is registered at `Alpha`, so start EPP with `--allow-experimental-plugins`. Run it as the sole scorer in a scheduling profile alongside two producers:

- `inflight-load-producer` is auto-registered by default with `addEstimatedOutputTokens: false`. Keep that default so queued prefill tokens exclude active decode growth, which this scorer accounts for separately.
- `approx-prefix-cache-producer` (or `precise-prefix-cache-producer`) must be listed explicitly. `inflight-load-producer` consumes prefix-match info as optional, so omitting a prefix producer loads cleanly and silently treats every request as 100% uncached. To read from `precise-prefix-cache-producer`, add an explicit `inflight-load-producer` entry with `prefixMatchInfoProducerName: precise-prefix-cache-producer`.

The config loader injects flow control's saturation detector as a scheduling `Filter` whenever that detector implements `Filter`, such as a bare `utilization-detector`. Skipping the wrapper drops endpoints past the threshold before scoring runs. Wrap `utilization-detector` in a single-child `max-saturation-detector` (which implements `SaturationDetector`, not `Filter`) so admission queueing stays active while `token-delay-scorer` scores every endpoint continuously.

With `featureGates: [flowControl]` enabled and `utilization-detector` gating dispatch (directly or inside `max-saturation-detector`), the loader also checks that detector's `inFlightLoadProducerName`. If you configure a custom `inFlightLoadProducerName` on `token-delay-scorer`, set the same name on `utilization-detector` so both share it instead of auto-registering a second default producer. An unconfigured name on `utilization-detector` fails startup validation.

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
  - flowControl
plugins:
  - type: approx-prefix-cache-producer
  - type: token-delay-scorer
    name: token-delay
  - type: utilization-detector
    name: pool-utilization
  # Single-child wrapper keeps flowControl active without auto-injecting a scheduling Filter.
  - type: max-saturation-detector
    name: pool-saturation
    parameters:
      detectors: [pool-utilization]
flowControl:
  defaultRequestTTL: 20s
  saturationDetector:
    pluginRef: pool-saturation
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: token-delay
        weight: 1
```

For heterogeneous GPU pools or tight sequence-slot caps without endpoint labels, add `maxNumSeqs` and `peakPrefillThroughputByLabel`. Only ratios between endpoints matter. Measured prefill tokens/second, spec-sheet BF16 TFLOPS, or normalized values such as `1.0` and `2.9` produce identical scores:

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
  - flowControl
plugins:
  - type: approx-prefix-cache-producer
  - type: token-delay-scorer
    name: token-delay
    parameters:
      maxNumSeqs: 16
      peakPrefillThroughputLabel: cloud.google.com/gke-accelerator
      # Example prefill tokens/s; only the relative ratio matters.
      peakPrefillThroughputByLabel:
        nvidia-tesla-a100: 13031
        nvidia-h100-80gb: 37832
  - type: utilization-detector
    name: pool-utilization
  # Single-child wrapper keeps flowControl active without auto-injecting a scheduling Filter.
  - type: max-saturation-detector
    name: pool-saturation
    parameters:
      detectors: [pool-utilization]
flowControl:
  defaultRequestTTL: 20s
  saturationDetector:
    pluginRef: pool-saturation
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: token-delay
        weight: 1
```

### Overload control (Layer 1 and optional Layer 2)

Routing balances load across healthy endpoints, while admission control protects the pool when aggregate demand exceeds cluster capacity:

- **Layer 1 (`featureGates: [flowControl]`):** Queues excess arrivals inside EPP using `flowControl.defaultRequestTTL` so all endpoints do not saturate together.
- **Optional Layer 2 (`prefix-cache-aware-admitter`):** Sheds cold requests above a pool saturation threshold so warm prefix hits finish during sustained overload. Set `sheddablePriorityBelow` (default `0`, shedding priorities `< 0`, or `1` when all traffic runs at default priority `0`) to match your traffic priorities.

## Configuration

All runtime parameters are optional:

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `inFlightLoadProducerName` | `string` | `""` | Named `inflight-load-producer` instance supplying in-flight load and uncached token counts. Match this on `utilization-detector` when `flowControl` is enabled. |
| `maxNumSeqs` | `int` | `0` | Pool-default `max_num_seqs` slot limit (`0` disables the slot barrier on unlabeled endpoints). |
| `maxNumSeqsLabel` | `string` | `"llm-d.ai/max-num-seqs"` | Endpoint label carrying a per-endpoint positive integer `max_num_seqs` override; safe no-op when absent on an endpoint. Set to `""` or `null` to disable label lookup. |
| `peakPrefillThroughputLabel` | `string` | `""` | Endpoint label carrying static prefill speed (key in `peakPrefillThroughputByLabel` when that map is non-empty, or a positive float when empty). Unmatched endpoints fall back to the slowest matched tier, or equal weighting when none match. |
| `peakPrefillThroughputByLabel` | `map[string]float64` | `{}` | Map from `peakPrefillThroughputLabel` value (such as GPU SKU) to a positive finite prefill speed (only relative ratios matter). |

## Inputs consumed

Required attributes and metrics:

- `attrconcurrency.InFlightLoadDataKey` (`attrconcurrency.InFlightLoad`)
- `attrconcurrency.UncachedRequestTokensDataKey` (`attrconcurrency.UncachedRequestTokens`)
- `extractormetrics.KVCacheUsagePercentKey` (`ScalarMetricValue`)
- `extractormetrics.RunningRequestsSizeKey` (`ScalarMetricValue`)
- `extractormetrics.WaitingQueueSizeKey` (`ScalarMetricValue`, declared when `maxNumSeqs > 0` or `maxNumSeqsLabel != ""`)

Optional attributes and metrics:

- `tokenproducer.TokenizedPromptDataKey` (`fwkrequest.TokenizedRequest`)
- `CacheBlockSize`, `CacheNumBlocks`, and `KvCacheMaxTokenCapacity` from `endpoint.GetMetrics()`

## Scope and operational boundaries

Keep these boundaries in mind when deploying `token-delay-scorer`:

- **Disaggregated decode-only pools are out of scope:** The decode-stall term models co-located prefill-decode interference. Use stage-appropriate scorers on decode-only endpoints.
- **All-endpoint KV saturation requires Layer 1 admission control:** With flow control off and every endpoint near 100% KV, KV pressure hits its `1000x` ceiling everywhere. Small KV scrape jitter can then outweigh queued prefill tokens and cause queuing spikes. Enable `featureGates: [flowControl]` (and optionally `prefix-cache-aware-admitter`) to hold KV below saturation.
- **Fixed 1:1 weighting between TTFT and decode stall:** The scorer weights an arriving request's own wait equally against each co-resident decoder's stall, with no tunable trade-off knob. Under heavy cold bursts (such as saturated multi-turn agent workloads), it protects active inter-token latency by trading higher queued time-to-first-token on the longest cold turns.
- **Tight-KV prefix replication under extreme memory caps:** When per-endpoint KV capacity is tight relative to the active working set, spilling warm prefixes earlier than hard-pinning filters can duplicate hot prefixes across endpoints and consume extra KV blocks.
- **Full-prefix hits with long unobserved decodes:** Without an arrival-time output-length estimate, a full-prompt hit allocates 1 uncached token and pays at most `1000` equivalent tokens of KV pressure. For prompts much longer than `1000` tokens, KV pressure alone cannot outbid cold recomputation; traffic stays pinned until slot pressure, queued prefill backlog, or KV eviction breaks the tie. Configure `maxNumSeqs` (or `llm-d.ai/max-num-seqs`) on those workloads.
- **High-slot-count sustained overload (`maxNumSeqs >= 64`) with extreme hit ratios:** One slot finishes quickly when 64 or more requests run concurrently. At one free slot under sustained overload with >97% prefix hits, the slot barrier can cold-spill even when waiting for one departure would beat recomputing the prompt.
- **Short-lived requests relative to the scrape interval:** When most requests finish faster than the metrics scrape period, scraped `RunningRequestsSize` and `KVCacheUsagePercent` lag actual turnover while `inflight-load-producer` continues tracking dispatch-time queues.

## Worked example across four regimes

Consider a 13,200-token prompt with a 12,000-token cached prefix on a warm endpoint (1,200 uncached tokens) versus a cold peer (13,200 uncached tokens). Each endpoint holds 400,000 KV tokens (25,000 blocks of 16 tokens), the slot barrier is disabled, and scores use $(L_{\min} + m) / (L_e + m)$ with $m = 13{,}200$:

| Regime | Warm endpoint | Cold endpoint | $L_{\text{warm}}$ | $L_{\text{cold}}$ | Score (warm / cold) | Decision |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| Idle pool | `KV=10%`, `Q=0`, `n_run=0` | `KV=10%`, `Q=0`, `n_run=0` | 1,200 | 13,200 | `1.000` / `0.545` | Keep warm hit |
| Localized hotspot | `KV=95%`, `Q=20k`, `n_run=30` | `KV=10%`, `Q=0`, `n_run=0` | 231,204 | 13,200 | `0.108` / `1.000` | Shed to idle peer |
| Pool-wide pressure | `KV=85%`, `Q=15k`, `n_run=25` | `KV=85%`, `Q=0`, `n_run=25` | 49,076 | 405,826 | `1.000` / `0.149` | Keep warm hit |
| Recovery wave | `KV=95%`, `Q=10k`, `n_run=30` | `KV=0%`, `Q=0`, `n_run=0` | 221,204 | 13,200 | `0.113` / `1.000` | Shift to fresh endpoint |

In the localized hotspot, 95% KV leaves 20,000 free tokens inside a ~69,000-token reserve, lifting the KV multiplier to `145x` and pushing the request onto the idle peer. Under pool-wide pressure, both endpoints share the same KV multiplier, so the warm endpoint still wins despite `Q=15k` because it allocates `11x` fewer uncached tokens.

## Mathematical derivation

For an arriving request $r$ and candidate endpoint $e$, the marginal delay in fast-endpoint equivalent prefill tokens is:

$$
L_e(r) = \frac{Q_e + \big(1 + n_{\text{run}, e} + \lambda_{\text{KV}, e}\big)\,u_e + \lambda_{\text{slot}, e}\,m}{f_{\text{scale}, e}}.
$$

### Notation and inputs

| Symbol | Source | Meaning |
| :--- | :--- | :--- |
| $m$ | $\max(1, \text{promptTokens}(r), \max_e u_e)$ | Prompt size in tokens. |
| $Q_e$ | `InFlightLoad.Tokens` | In-flight prefill tokens queued ahead of $r$. |
| $u_e$ | $\max(1, \text{UncachedRequestTokens}_e)$ | Uncached tokens $r$ computes and allocates on $e$ (floor of 1 for the first output token). |
| $n_{\text{run}, e}$ | `RunningRequestsSize` | Actively executing requests on $e$. |
| $n_{\text{tot}, e}$ | $\max(\text{RunningRequestsSize} + \text{WaitingQueueSize},\; \text{InFlightLoad.Requests})$ | Running plus waiting requests on $e$ for slot accounting (max avoids double-counting while covering scrape lag). |
| $\pi_e$ | `clamp(KVCacheUsagePercent, 0, 1)` | Scraped active KV cache utilization fraction in `[0, 1]`. |
| $B_e, H_{\text{KV}, e}$ | `CacheBlockSize`, `CacheBlockSize * CacheNumBlocks` | Physical KV block size and total KV token capacity (falls back to `KvCacheMaxTokenCapacity`). |
| $M_e, H_{\text{free}, e}$ | $\pi_e H_{\text{KV}, e}$, $(1 - \pi_e) H_{\text{KV}, e}$ | Active KV tokens and remaining free KV runway in tokens. |
| $C_e$ | `maxNumSeqsLabel` / `maxNumSeqs` | Per-endpoint sequence-slot limit (`0` disables the slot barrier). |
| $f_{\text{scale}, e}$ | $F_{\text{peak}, e} / \max_j F_{\text{peak}, j}$ | Static relative prefill speed (`1.0` on homogeneous pools). |

### Shared headroom law

Both $\lambda_{\text{KV}, e}$ and $\lambda_{\text{slot}, e}$ share one exponential multiplier, $\kappa(z) = 1000^{1 - z}$, where $z$ is free runway measured in reserve units. At $z = 1$, $\kappa(1) = 1$ matches one active decoder's stall. At $z = 0$, $\kappa(0) = 1000$ gives a finite, GPU-size-independent ceiling:

| Free runway ($z$) | Multiplier ($1000^{1 - z}$) | Routing behavior |
| :--- | :--- | :--- |
| `2.0` reserve units | `0.001x` | Negligible pressure; prefix cache hits dominate. |
| `1.0` reserve unit | `1.0x` | Matches one active decoder's stall. |
| `0.5` reserve units | `31.6x` | Sheds load to cooler peers with free runway. |
| `0.0` (full) | `1000x` | Finite saturation ceiling across all GPU memory sizes. |

### Why each term takes its form

1. **Sunk backlog ($Q_e$) vs. marginal decode stall ($(1 + n_{\text{run}, e})\,u_e$):** Prefill backlog $Q_e$ already queued ahead of $r$ will stall the $n_{\text{run}, e}$ active decoders regardless of where $r$ lands, so $Q_e$ adds only $r$'s own wait ($1 \cdot Q_e$). By contrast, $r$'s own uncached tokens $u_e$ delay both $r$ and the $n_{\text{run}, e}$ active decoders, contributing $(1 + n_{\text{run}, e})\,u_e$. Waiting requests are excluded from $n_{\text{run}, e}$ because they are not yet decoding.
2. **KV reserve and secant average ($\lambda_{\text{KV}, e}$):** Active KV memory $M_e$ fluctuates as $n_{\text{eff}, e} = \max(1, n_{\text{run}, e})$ independent streams decode and finish, giving a square-root safety margin $M_e / \sqrt{n_{\text{eff}, e}}$ (a Halfin-Whitt / 1-sigma reserve). Flooring by one block $B_e$ and one prompt size $m$ yields $G_{\text{KV}, e} = \max(B_e, m, M_e / \sqrt{n_{\text{eff}, e}})$, with runway before and after allocation $z_{0, e} = H_{\text{free}, e} / G_{\text{KV}, e}$ and $z_{1, e} = \max(0, H_{\text{free}, e} - u_e) / G_{\text{KV}, e}$. Averaging $\kappa(z)$ over $[z_{1, e}, z_{0, e}]$ prices the entire jump caused by $r$ rather than only its starting edge $z_{0, e}$:

   $$\lambda_{\text{KV}, e} = \frac{1000^{1 - z_{1, e}} - 1000^{1 - z_{0, e}}}{\ln(1000)\,(z_{0, e} - z_{1, e})}$$

   As $z_{1, e} \to z_{0, e}$, this reduces to $1000^{1 - z_{0, e}}$. When $H_{\text{KV}, e} = 0$ (unreported capacity), capacity cancels and $z_{0, e} = z_{1, e} = \sqrt{n_{\text{eff}, e}}(1 - \pi_e) / \pi_e$.
3. **Discrete sequence-slot barrier ($\lambda_{\text{slot}, e}$):** An admitted request holds one fixed slot until completion, so one reserve unit equals 1 slot. With $d = C_e - n_{\text{tot}, e}$ free slots, the barrier averages $\kappa(z)$ over $[d - 1, d]$. Past zero free slots ($z < 0$, i.e. $n_{\text{tot}, e} \ge C_e$), $\kappa(z)$ continues linearly with matching value and slope at $z = 0$, $1000(1 + \ln(1000)(-z))$, keeping overloaded endpoints ordered by slot backlog. Because a slot is consumed regardless of cache hit ratio, $\lambda_{\text{slot}, e}$ multiplies full prompt size $m$. With 2 or more free slots, $\lambda_{\text{slot}, e} \le 0.145$; on the final free slot, $\lambda_{\text{slot}, e} \approx 144.6$; at or past saturation, $\lambda_{\text{slot}, e} \ge 4453.88$.

### Score normalization

Marginal costs map into $(0, 1]$ via min-relative scaling anchored to prompt size $m$:

$$
\text{score}(e) = \frac{L_{\min} + m}{L_e + m}.
$$

The lowest-cost endpoint scores `1.0`. Anchoring to $m$ prevents an idle rounding cliff when $L_{\min}$ is small and keeps a single saturated outlier from compressing margins between healthy endpoints.

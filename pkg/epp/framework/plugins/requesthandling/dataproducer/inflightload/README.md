# In-Flight Load Producer Plugin

**Type:** `inflight-load-producer`

Tracks real-time in-flight request and token counts per endpoint by hooking into the request lifecycle. Writes an `InFlightLoad` attribute onto each endpoint in the `Produce` phase, consumed by the following plugins:
- `token-load-scorer`: Scores endpoints based on in-flight tokens.
- `active-request-scorer`: Scores endpoints based on in-flight requests.
- `concurrency-detector`: Provides admission control based on in-flight requests/tokens.
- `prefix-cache-affinity-filter`: Uses in-flight tokens and the completion rate as a load gate to break stickiness.

## Behavior

- **Prefix Cache Discounting** uses `PrefixCacheMatchInfo` to subtract cached tokens from the prompt length. Cached blocks in CPU and GPU memory count equally. When `token-producer` publishes a calibrated `TokenizedRequest.PromptTokenScale` (via `estimate.calibratePromptTokens`), the producer applies it once after any prefix subtraction, including for `KVGrowthTokens`.
    - Endpoints without an `llm-d.ai/engine-type` label default to vLLM. Endpoints labeled with another engine keep the discount.
    - For vLLM, the producer inspects JSON request bodies and charges the full prompt for `prompt_logprobs` or `prompt_logprob_token_ids` (Generate only). This also applies to Completions with `echo` and `logprobs`, and non-streaming Chat Completions with `echo`. Beam search keeps the discount.
    - On the Generate API, `sampling_params.skip_reading_prefix_cache: true` charges the full prompt even without prompt logprobs. An explicit `false` keeps the discount. With prompt logprobs, this can undercount work on vLLM 0.34 and later, which limit cache reuse to the prefix before `prompt_logprob_start`.
    - During scheduling, `encode`, `prefill`, and `encode-prefill` endpoints keep the discount. At dispatch, the encode and prefill stages keep the discount regardless of endpoint role. This can undercount prefill work when `pd-sidecar` forwards `skip_reading_prefix_cache: true`.
- **Token Release Timing**: 
    - Single-prompt streams use the first response chunk as the prefill completion signal. For streamed OpenAI completions with multiple prompts, the producer holds the whole input charge until each prompt has returned text or a finish reason. Choices with the same `index / n` (integer division) count once. Requests with a non-null `prompt_embeds` field or echo enabled wait for stream termination. Missing or unrecognized indices also leave the charge outstanding until termination if the remaining output cannot establish progress for every prompt.
    - Prefill completion releases the prefill profile and, with `addEstimatedOutputTokens: false` (default), the token charges of other profiles. With output estimation enabled, the other profiles retain their charges until `EndOfStream`.
- **Request Release**: The prefill profile releases its request count at prefill completion. Other profiles release theirs at `EndOfStream`, including on disconnect.
- **Prefill Completion from KV Events**: KV watches require a single tokenized prompt without `prompt_embeds`. A store event lacks a prompt index, so a block inside one prompt can look like the final block of another. Streaming batches use response progress and non-streaming batches release at response completion. With `kvEventsSourceRef` the producer consumes the engines' KV cache events from that `kv-events-source`. It matches each dispatched request against a session id according to the source's `engineType` and `stampSessionID` setting: for vLLM (the default, where `stampSessionID` defaults to `true`), it uses body `session_id`, the `X-Session-ID` header, or `vllm_xargs.session_id`, and stamps `X-Session-ID` with the request id when none is present and `stampSessionID` is enabled (on vLLM's HTTP `/inference/v1/generate` only the header counts, and on the gRPC `vllm.Inference/Generate` and `GenerateStream` methods only the request's `session_id` field counts, so a gRPC request without one is not stamped and completes at the first response byte); for SGLang (`engineType: sglang`), `stampSessionID` defaults to `false` because servers running `--enable-session-radix-cache` open a radix-native session for each distinct top-level `session_id` and hold its KV references until `release_radix_session` (which the router never sends). With `stampSessionID: true` on an SGLang source (safe only without `--enable-session-radix-cache`), the producer stamps the top-level body `session_id` field with the request id on JSON bodies that carry neither `session_id` nor `session_params` (SGLang rejects requests that set both); with `stampSessionID: false`, it leaves the body untouched and still matches client-supplied body `session_id` values. The engine echoes that id on the `BlockStored` events for the blocks the request stores. The decoding engine's store of the last full prompt block signals prefill completion. In disaggregated serving that engine is the decode target, which stores the blocks once it has pulled them from the prefill engine, so the prefill entry covers the prefill compute and the time the prefill engine holds the blocks for the transfer; a single engine serving both phases stores the blocks as it computes them. For a single-prompt request the producer stamped, a store of a block outside the prompt (the prompt's tail with generated tokens) releases as well, since the engine generates only after reading the prompt; this covers prompts the decode engine already held in full and stored nothing new for. A client-supplied session id may be shared by concurrent requests, so those release only on their own prompt's last full block. `StartOfStream` remains the fallback for prompts shorter than one block, for fully cached prompts under a client-supplied session id, for unstamped requests when `stampSessionID` is `false`, for SGLang requests carrying `session_params` or a non-JSON payload, and for endpoints whose event stream was reset. The counter `inflight_prefill_completions_total{signal="kv_event"|"first_byte"}` reports which signal completed each request, and the gauge `inflight_prefill_pending` the requests awaiting an event; a request leaves it at either signal or when its in-flight entries are evicted, so the gauge returns to zero when the pool is idle.
- **Stalled Streams**: The live request context protects load before the first response chunk. Each chunk then refreshes the inactivity timeout, including while other prompts are still pending. A stalled stream can expire even if its connection stays open.
- **Pending Requests**: `PendingRequests` is the number of in-flight requests whose tokens are still counted in `Tokens`, including requests that add 0 tokens (a full cache hit). It is released together with the request's tokens.
- **Completion Rate**: `CompletionsPerSecond` is the number of requests that finished on the endpoint over the last 30 s, divided by 30, or over the last 120 s, divided by 120, when the last 30 s hold fewer than 5. The endpoint chosen by the prefill profile counts a completion at the first response chunk for a single prompt or when the batch wait ends for streamed completions (at stream termination if the parser supplies no progress); every other endpoint at `EndOfStream`, which also runs when the stream ends early (client disconnect or error). An endpoint is counted once per request; one chosen by both the prefill profile and another profile is counted at `EndOfStream`. A request on a route that skips response processing (for example `/v1/messages/count_tokens`) is not counted, since the EPP closes its stream at dispatch and does not see it finish; its in-flight load is still released. Completions are counted only for endpoints the producer has registered, so a completion that arrives after an endpoint is deleted is dropped.
- **Cross-Replica State**: With a cross-replica syncer, `Tokens`, `Requests`, `PendingRequests`, `CompletionsPerSecond` and `KVGrowthTokens` are summed across EPP replicas (when `engineLoadAttributeKey` is set and fresh for an eligible endpoint, `Tokens` uses the engine gauge plus this replica's post-scrape dispatches, while `Requests`, `PendingRequests` and `CompletionsPerSecond` continue summing across replicas). Without it, each replica sees only its own completions, so its rate is lower than the endpoint's total.
- **Engine-Reported Token Load Reconciliation**: With `engineLoadAttributeKey` set, `InFlightLoad.Tokens` for eligible endpoints is anchored to the latest fresh, finite, non-negative `CustomScalarSample` reported by `core-metrics-extractor` plus any unreleased local dispatches stamped after `sample.ScrapeTime`. This prevents open-loop drift while keeping intra-scrape burst visibility across `token-load-scorer`, `prefix-cache-affinity-filter`, `concurrency-detector`, and `predicted-latency-producer`. Absent, stale (older than `engineLoadMaxAge`), negative, non-finite, or overflowing samples fall back to router-tracked tokens (including peer totals when cross-replica sync is active). Anchoring applies to `llm-d.ai/role: prefill` and `encode-prefill` endpoints, plus unlabeled and combined `prefill-decode` / `encode-prefill-decode` endpoints when `addEstimatedOutputTokens` is `false`; `decode`, `encode`, and unrecognized roles are never anchored. In disaggregated setups with `addEstimatedOutputTokens: false`, decode pods must carry `llm-d.ai/role: decode` so they are not treated as unlabeled and anchored to a prefill-only gauge. Because an engine gauge counts work from every EPP replica, anchored `Tokens` reflects the whole engine backlog even when `syncCrossReplicaState` is `false` (do not divide token concurrency limits per replica when anchoring is active). `sample.ScrapeTime` is stamped when metrics extraction runs, or, for a scrape shared between endpoints (`sharedScrapeTTL`), when its fetch finished, so dispatches while a scrape is in flight may be retired until the next fresh scrape; the `inflight_tokens` Prometheus gauge and `/debug/plugins/state` (`DumpState`) continue reporting raw local router-tracked counters.
- **KV Cache Growth**: With `kvGrowthMaxOutputTokens` set, `KVGrowthTokens` is the most KV cache tokens the requests running on an endpoint will need beyond what they hold, if every sequence decodes to its output limit and every request frees its tokens when it ends. After `t` more tokens per sequence the need is `t` times the sequences still running, minus the tokens held by the requests that have ended; it is largest just before a request ends. A request holds the uncached part of its prompt and the tokens it has generated. Its output limit is its own `max_tokens` (or the API's equivalent field) when that is lower than `kvGrowthMaxOutputTokens`, and it generates one sequence for each choice (`n`) of each prompt. `n` is read from OpenAI-compatible requests and from vLLM `/inference/v1/generate`, and the prompt count from `/v1/completions`; an SGLang `/generate` or gRPC request counts as one sequence. The tokens generated are the completion tokens a response chunk reports, or the stream events counted so far when it reports none, so a non-streaming request counts as having generated nothing until it ends. A request at its output limit is taken to keep its tokens. Only the endpoint of the primary profile is charged, unless its role is `prefill` or `encode-prefill`, and embeddings requests are not charged. The value is recomputed when a request starts or ends on the endpoint, and otherwise at most every 100 ms. Summed across EPP replicas it is an upper bound, because each replica reports the peak of its own requests and the peaks can fall at different times; a replica without `kvGrowthMaxOutputTokens` keeps it at zero. The `utilization-detector` adds it to the scraped KV cache usage (see [Projected KV cache growth](../../../flowcontrol/saturationdetector/utilization/README.md)); `/debug/plugins/state` shows it per endpoint.

The producer hooks three lifecycle phases:
- **Produce**: Writes current in-flight counts to each endpoint's attributes.
- **PreRequest**: Increments counters when a request is dispatched to an endpoint.
- **ResponseBody**: Decrements counters when a response completes or the request is aborted.

Endpoint departure events (pod removed from the pool) are handled via the `EndpointExtractor` interface to clean up stale counters.

## Parameters

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `addEstimatedOutputTokens` | `bool` | No | `false` | If true, adds an estimate of the generated output work to the in-flight counter. Text estimates are read from the output-length bucket published by the `outlen-bucket` plugin; enable that plugin and order it before this producer so requests are classified. Image requests use diffusion work instead. Embedding requests count only uncached input tokens, including on decode pods. Decode pods count only the estimated output of other requests, plus the uncached input when the `disagg-profile-handler` declined the prefill stage. |
| `maxEstimatedOutputTokens` | `int` | No | _(none)_ | Optional upper bound on the text output estimate added per request when `addEstimatedOutputTokens` is true. Must be non-negative. Unset means no cap. Image diffusion work is not capped. |
| `prefixMatchInfoProducerName` | `string` | No | _(none)_ | Optional `prefix-cache producer` name to read to find cached prefix discount. Unset reads `approx-prefix-cache-producer`, which can be a [name of the precise producer](../preciseprefixcache/README.md). |
| `syncCrossReplicaState` | `bool` | No | `true` | When a `CrossReplicaSyncer` is configured, publishes this producer's per-endpoint load and adds the other replicas' published load to the value its consumers read. Set `false` to count only this replica's requests (when `engineLoadAttributeKey` is active and fresh, anchored `Tokens` still reflects the whole engine backlog across replicas). See [Multiple active replicas](../../../../../flowcontrol/README.md#multiple-active-replicas). |
| `kvEventsSourceRef` | `string` | No | _(none)_ | Name of the `kv-events-source` covering the engines that decode the requests (the decode engines in disaggregated serving). With it set, the producer matches requests by the session id the engine reads on that route, stamps one where that route allows it, and completes their prefill accounting from those engines' `BlockStored` events. Requires a `token-producer` that emits exact engine tokens (`exact_tokens: "true"`, provided by `backend: vllm` or `backend: passthrough`): the match compares the request's token ids with the event's, so the producer requires that capability on the tokenized request and startup rejects `backend: estimate`. The engines have to run prefix caching with KV cache events enabled and echo the session id on `BlockStored`; requests without matching events use the response signals described under Token Release Timing. |
| `engineLoadAttributeKey` | `string` | No | _(none)_ | Optional `core-metrics-extractor` custom metric `attributeKey` carrying engine-reported pending prompt token load. When fresh within `engineLoadMaxAge`, finite, and non-negative, anchors `InFlightLoad.Tokens` on eligible endpoints to `round(sample.Value) + postScrapeLocalTokens`; falls back to router-tracked tokens otherwise. |
| `kvGrowthMaxOutputTokens` | `int` | No | _(none)_ | Output length per sequence assumed for a request that sets no lower limit of its own. Setting it enables `KVGrowthTokens`. Must be non-negative; `0` disables it. |
| `engineLoadMaxAge` | `duration` | No | `2s` (when key is set) | Maximum age of `engineLoadAttributeKey`'s `CustomScalarSample` before falling back to router-tracked tokens (e.g. `"2s"`). Must be positive and requires `engineLoadAttributeKey`. |
| `ttftPredictionMetrics.peakPrefillThroughput` | `float` | No | _(unset: off)_ | Enables TTFT prediction and cached-token check metrics using this prefill throughput `R` in tokens/s. Must be finite and `> 0` unless `ttftEstimator` is also configured (when `0`, only `pwl_ledger` is recorded). Match `prefix-cache-affinity-filter`'s `peakPrefillThroughput` to measure the estimate that filter acts on. |
| `ttftEstimator.prefillCostCurve` | `object` | Required when `ttftEstimator` is set | _(unset: off)_ | Piecewise-linear prefill cost curve `tau(u, c)` with offline-fitted coefficients (`overheadSeconds >= 0`, `secondsPerToken > 0`, strictly ascending `knots`, `slopeIncrements >= 0` of matching length, `cachedContextSecondsPerTokenPair >= 0`, `cachedSecondsPerToken >= 0`). |
| `ttftEstimator.startTime` | `string` | No | `dispatch` | Earliest start source for pending prefills in each endpoint's ledger: `dispatch` (dispatch time, re-anchored on earlier first chunks) or `engineQueue` (also reconciles scraped engine `num_requests_running` and `num_requests_waiting`). |
| `ttftEstimator.engineStepTokens` | `int` | No | `2048` | Model server per-step token budget (vLLM `max_num_batched_tokens`). Overdue entries and entries ahead of a first chunk are held one step (`tau` of this many tokens) from done. |
| `ttftEstimator.maxScrapeAgeMs` | `int` | No | `250` | Maximum scrape age in ms applied under `startTime: engineQueue`. |
| `ttftEstimator.transitDelayMs` | `int` | No | `0` | Dispatch-to-engine transit delay in ms; requests dispatched within this window before a scrape are not classified against that scrape under `startTime: engineQueue`. |
| `ttftEstimator.restoreMs` | `float` | No | `0` | Optional off-GPU KV restore latency in ms, charged once per request on endpoints whose confirmed cached prefix includes non-GPU blocks (for example, CPU RAM in tiered KV deployments). Must be finite and `>= 0`. |
| `ttftEstimator.handoffMs` | `float` | No | `0` | Optional post-prefill handoff latency in ms (for example, KV transfer in disaggregated Prefill/Decode serving). Added to each request's predicted TTFT without multiplying across the serial prefill queue. Must be finite and `>= 0`. |
| `ttftEstimator.scoreboard` | `object` | No | _(unset: off)_ | Extends the TTFT ledger with sequence-slot admission modeling, below-cap decode contention, and KV-pressure steering. See [Sequence slots (`scoreboard`)](#sequence-slots-scoreboard). |
| `ttftEstimator.publishEstimatedTTFT` | `bool` | No | `false` | Publishes each candidate endpoint's estimated TTFT in seconds as attribute `EstimatedTTFT` (consumed by `token-load-scorer` with `scoreBy: estimatedTTFT`). |
| `ttftEstimator.publishLatencyPredictionInfo` | `bool` | No | `false` | Publishes the same TTFT estimate (in ms) as attribute `LatencyPredictionInfo` under this producer's instance name (consumed by `latency-scorer` and `prefix-cache-affinity-filter` with `ttftSource: latencyPredictor`). |

When `addEstimatedOutputTokens` is true, a text request's estimated output is determined
by the output-length bucket published by the `outlen-bucket` plugin:

| Output-Length Bucket | Estimated output tokens |
|------------|------------------------|
| `LONG` (reasoning chains) | 4 096 |
| `SHORT` (tool-call JSON) | 100 |
| `UNKNOWN` (no reliable signal) | running average of the completion tokens of finished UNKNOWN requests, weighted toward roughly the last 100 (1 000 until the first one) |

For text requests, a positive client cap limits the estimate per completion.
For OpenAI Chat Completions, the producer counts the prompt once and
multiplies the per-completion estimate by `n`. The operator setting
`maxEstimatedOutputTokens` limits the total estimated output per request.

To bound the load attributed to a single request, the estimator uses at most
16,384 choices, the default value of vLLM's `VLLM_MAX_N_SEQUENCES`. This
local limit applies only to estimation. The router forwards the original `n`.
If the engine accepts more choices, the estimate can undercount output work
above this limit.

For naturally completed UNKNOWN chat requests, the producer divides the
final aggregate `usage.completion_tokens` by the requested `n` to obtain
one sample per request. Intermediate streaming usage does not train the
average. The UNKNOWN estimate stays within [100, 4 096] per completion.

Image requests are estimated as diffusion work (`num_inference_steps` x output
pixels x `n`, in token-equivalent units); they are not read from the bucket and
are not bounded by these caps. Layered image requests denoise `layers + 1`
frames and use `resolution`, or the 640px layered default, when `size` is
absent or `auto`.
Transcription and translation requests are estimated from the uploaded audio
duration at four output tokens per second, capped at 16,384, and do not use the
bucket. Their prompt and hotwords contribute input tokens, and
`max_completion_tokens` is applied per 30-second audio chunk with a 1-second
split window, matching vLLM's chunking.
Chat-completions requests that ask for audio output (`modalities` including
`audio`) scale the text estimate by 2, one frame per generated token. The caps
bound the token count before the scale. An omitted `modalities` field is treated
as text-only, although vLLM-Omni defaults it to include audio. The scale assumes
`completion_tokens` excludes audio tokens, as in vLLM-Omni; a backend that
includes them would charge the frames twice.
When the `outlen-bucket` plugin is not enabled, every request reads as UNKNOWN and the producer
logs a one-time warning.

### TTFT prediction metrics

`ttftPredictionMetrics` measures how accurately in-flight token TTFT estimates predict observed time to first token. It records metrics only and changes no counters or routing decisions.

At `PreRequest` for the primary profile's target endpoint, the producer records:
- `T`: the endpoint's in-flight tokens before adding this request;
- `u`: the request's uncached prompt tokens on that endpoint (excluding estimated output tokens);
- prompt length and dispatch timestamp.

On the first chunk of a streamed response, the producer observes TTFT once and compares it against `inflight` (`T / R`) and `inflight_plus_request` (`(T + u) / R`). Single-chunk responses (`EndOfStream` on the first chunk) are skipped because non-streaming latency includes decode.

| Metric | Labels | Meaning |
|--------|--------|---------|
| `llm_d_epp_ttft_prediction_observed_seconds` | `producer_name` | Observed TTFT |
| `llm_d_epp_ttft_prediction_predicted_seconds` | `producer_name`, `estimator` | Predicted TTFT |
| `llm_d_epp_ttft_prediction_ratio` | `producer_name`, `estimator`, `prompt_bucket` | Observed / predicted (skipped when prediction is 0) |
| `llm_d_epp_ttft_prediction_error_seconds` | `producer_name`, `estimator`, `prompt_bucket` | Observed minus predicted |

`prompt_bucket` is one of `lt512`, `512-2k`, `2k-8k`, `8k-32k`, `ge32k`. At log verbosity `DEBUG`, each observation is also logged as `ttft-prediction`.

The same setting enables a cached-token check at response completion when `usage.prompt_tokens_details.cached_tokens` is present (for example, vLLM `--enable-prompt-tokens-details`):
- `llm_d_epp_ttft_prediction_cached_check_{prompt,predicted,actual}_tokens_total`
- `llm_d_epp_ttft_prediction_cached_check_requests_total` (`outcome` in `match` within 64 tokens, `over`, `under`)
- `llm_d_epp_ttft_prediction_cached_fraction_error` (`(predicted - actual) / prompt_tokens`)

Each check is also logged at `DEBUG` as `cached-tokens-check`.

When `ttftEstimator` is also configured, TTFT prediction metrics record an additional `estimator="pwl_ledger"` series using the progress-aware prefill ledger below.

### TTFT estimator (`ttftEstimator`)

When `ttftEstimator` is set, the producer maintains a per-endpoint prefill ledger of requests dispatched to that endpoint that have not yet streamed a first chunk, ordered by dispatch time. Each entry carries its predicted prefill cost `w = tau(u, c)` from the convex piecewise-linear cost curve:

```text
tau(u, c) = overheadSeconds
          + secondsPerToken * u
          + sum_j slopeIncrements[j] * max(0, u - knots[j])
          + cachedContextSecondsPerTokenPair * u * c
          + cachedSecondsPerToken * c
```

Here `u` is the request's uncached prompt tokens (at least 1 for a non-empty prompt, since serving engines always compute the final token) and `c` is its cached prefix tokens on that endpoint.

Pending prefills run first come, first served under a per-step token budget:

```text
start(i)  = max(floor(i), finish(i - 1))
finish(i) = min(start(i) + w(i), cap(i))
```

Each entry's `floor` starts at dispatch time and tightens from runtime observations:
- **First chunk** of a streamed request `k` at `t`: removes `k`, caps earlier pending entries to `t + step`, and re-anchors later pending entries to `t` (unless a scrape saw an entry running earlier).
- **Non-streaming completion or abort**: removes the entry without shifting later floors.
- **Overdue floor**: an entry past its predicted finish without a first chunk is held `min(step, w)` from completion until its first chunk arrives.
- **`startTime: engineQueue`**: reconciles each fresh scrape (`num_requests_running`, `num_requests_waiting`, younger than `maxScrapeAgeMs`) against pending requests. The oldest `running - decoding` pending requests are marked admitted (all but the newest capped at `scrapeTime + step`), and the rest are marked queued (`floor >= scrapeTime`). Waiting requests beyond those tracked by this replica are exported via `llm_d_epp_ttft_estimator_external_waiting_requests`.

The ledger is local to each EPP replica.

#### Sequence slots (`scoreboard`)

Serving engines gate admission by both the per-step prefill token budget (modeled by the ledger) and sequence slots (`max_num_seqs`): a waiting request is admitted only while fewer than `C` requests are running, and each request holds its slot from admission until its final generated token. When `ttftEstimator.scoreboard` is set, the ledger also tracks active decoding requests (`D`) and projects each candidate endpoint with a min-heap of slot release times:

```text
heap   = slot free times of D: t_first_chunk + (out - 1) * poolTPOT, floored at now + poolTPOT
stream = now
for k in pending + [new], in dispatch order:
  slot   = now if len(heap) < C or k is admitted, else heap.pop()
  start  = max(slot, stream)
  ft_k   = start + remaining_k
  stream = ft_k
  heap.push(ft_k + (out_k - 1) * poolTPOT)
estimate = (ft_new - now) + decodeContention + kvPenalty
```

`out` comes from the producer's token estimator (output-length bucket or running mean, bounded by client `max_tokens`); `poolTPOT` starts at `tpotMs` and tracks a pool-wide EMA of completed requests' `(last_chunk - first_chunk) / (completion_tokens - 1)`. Slots are released on `EndOfStream`, client disconnect, or janitor eviction.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `scoreboard.slots` | `int` | `0` | Per-endpoint sequence slot limit `C` (vLLM `max_num_seqs`); `0` means unlimited unless `observeSlots` infers a cap. |
| `scoreboard.observeSlots` | `bool` | `false` | Infers `C` from engine scrapes (requires `startTime: engineQueue`): largest `running` across confirmed admission-stall episodes (`waiting > 0`, `running > 0`, no tracked prefill admitted, `kvUsage < 0.75`, and no first chunk completing across scrapes spanning at least one engine step, over the last 64 episodes), raised by any higher post-stall `running` count and shared to sibling endpoints without a local stall yet. When `slots` is also set, the smaller value wins. |
| `scoreboard.tpotMs` | `float` | `15` | Initial time per output token in ms. |
| `scoreboard.overdueHoldFraction` | `float` | `0` | Fraction in `[0, 1]` of `hold(out)` retained as the minimum remaining slot hold for an overdue decode not capped at or below `out` by client `max_tokens` (capped at `max_tokens` completion when `max_tokens > out`). `0` floors overdue decodes to one `poolTPOT`. |
| `scoreboard.decodeContentionFactor` | `float` | `0` | Scales below-cap decode-batch interference on TTFT when `busy > 0` (`steps = decodeContentionFactor * min(busy, C)`): adds `(0.5 + steps) * poolTPOT` for `steps <= 1.0`, else `1.5 * poolTPOT + (steps - 1.0) * baseTPOT`. |
| `scoreboard.kvHighWater` | `float` | `0` | When in `(0, 1)` (requires `startTime: engineQueue`), adds `min((kvUsage - kvHighWater) / (1 - kvHighWater), 1) * max(2*poolTPOT, 2*step)` when fresh scrapes report `kvUsage >= kvHighWater` and `busy > 0`. |

#### Publishing estimated TTFT for routing

Set `publishEstimatedTTFT: true` and/or `publishLatencyPredictionInfo: true` inside `ttftEstimator` to expose the estimate to downstream filters and scorers:

```yaml
plugins:
  - type: inflight-load-producer
    name: inflight-load
    parameters:
      prefixMatchInfoProducerName: precise-prefix-cache-producer
      ttftEstimator:
        prefillCostCurve:
          overheadSeconds: 0.012
          secondsPerToken: 0.0000368
          knots: [2048, 8192]
          slopeIncrements: [0.0000041, 0.0000102]
          cachedContextSecondsPerTokenPair: 0.0000000009
          cachedSecondsPerToken: 0.000007
        startTime: engineQueue
        publishEstimatedTTFT: true
        publishLatencyPredictionInfo: true
        scoreboard:
          slots: 256
          observeSlots: true
          overdueHoldFraction: 0.5
          decodeContentionFactor: 0.25
          kvHighWater: 0.85
  - type: token-load-scorer
    name: ttft-scorer
    parameters:
      inFlightLoadProducerName: inflight-load
      scoreBy: estimatedTTFT
```

---

## Related Documentation
- [Token Load Scorer](../../../scheduling/scorer/tokenload/README.md)
- [Active Request Scorer](../../../scheduling/scorer/activerequest/README.md)
- [Concurrency Detector](../../../flowcontrol/saturationdetector/concurrency/README.md)
- [Prefix Cache Affinity Filter](../../../scheduling/filter/prefixcacheaffinity/README.md)
- [Concurrency Attributes](../../../datalayer/attribute/concurrency/README.md)

**Configuration Example:**
```yaml
plugins:
  - type: inflight-load-producer
    name: inflight-load
    parameters:
      addEstimatedOutputTokens: true
```

**Prefill completion from KV events** in disaggregated serving, sharing the decode engines' event stream with a precise prefix-cache producer:
```yaml
plugins:
  - type: kv-events-source
    name: decode-events
    parameters:
      podDiscoveryConfig:
        podLabelSelector: llm-d.ai/role=decode
        socketPort: 5557
        snapshotSocketPort: 6557
  - type: token-producer
    parameters:
      modelName: model-name
  - type: precise-prefix-cache-producer
    name: decode-prefix-cache
    parameters:
      kvEventsSourceRef: decode-events
  - type: inflight-load-producer
    name: inflight-load
    parameters:
      kvEventsSourceRef: decode-events
```
A deployment without a prefill profile names the source covering its serving engines instead.

For SGLang disaggregated decode, decode workers publish KV events only when started with `--disaggregation-decode-enable-radix-cache` and `--kv-events-config '{"publisher":"zmq","endpoint":"tcp://*:<socketPort>","topic":"kv@<model-name>"}'`, and the `kv-events-source` sets `engineType: sglang` (see [SGLang disaggregated decode](../preciseprefixcache/README.md#sglang-disaggregated-decode)). Single-engine requests ignore `BlockStored` events at `blockSize == 1` (SGLang's default `--page-size 1`) and complete at `StartOfStream`, because per-chunk stores carry no token offset to disambiguate repeated single-token or bigram pages; raise `--page-size` above 1 to use KV-event completion on a single engine. Under `EAGLE` and `EAGLE3`, each `BlockStored` block of `P` bigram positions spans `P+1` tokens including its trailing lookahead token, so prompts with `P` or fewer tokens have no full bigram block and complete at `StartOfStream`. SGLang reads `session_id` from the request JSON payload and ignores the `X-Session-ID` header, so `BlockStored` carries a session id only when the request payload includes `session_id`; otherwise prefill completes at `StartOfStream`.

# MoRI-IO WRITE-mode and Wide-EP Feature

> **Status: ENABLED**
>
> This feature is enabled for AMD MoRI-IO WRITE-mode and Wide-EP deployments.

## Overview

This code adds support for AMD MoRI-IO WRITE-mode and Wide-EP (Expert Parallelism)
disaggregation topologies to the llm-d sidecar. The feature enables:

- **MoRI-IO WRITE-mode**: Prefill RDMA-writes KV cache directly to decode pods
- **Serial and parallel dispatch**: two WRITE-mode dispatch strategies (see below)
- **Wide-EP DP-rank routing**: Deterministic dispatch and prefill-rank propagation
- **Multi-pod fan-out (2P2D)**: Support for DP=EP=16 across 2 prefill + 2 decode pods
- **DNS hostname resolution**: Use hostnames (e.g., LWS pod names) instead of hardcoded IPs

## Dispatch modes

MoRI-IO is **off by default** (the sidecar keeps its standard NIXLv2 behavior). Once
`--moriio-write-mode` is set, WRITE mode runs in **serial** dispatch unless you also pass
`--moriio-parallel-dispatch`.

| Mode | Flags | Dispatch | How the decode DP rank is chosen |
|------|-------|----------|----------------------------------|
| Serial WRITE (default) | `--moriio-write-mode` | Prefill first, await its response, then decode | Prefill response, with a selected-pod fallback |
| Parallel WRITE | `--moriio-write-mode --moriio-parallel-dispatch` | Prefill and decode dispatched **concurrently** | **Pinned up front** from config/hash with `remote_dp_rank_override=true` (prefill has not returned yet), so both requests agree without waiting |

**Router-authoritative routing.** The sidecar supplies DP routing information to
the vLLM MoRI-IO connector:

- **Serial**: the prefill response's global `remote_dp_rank` is retained in decode
  KV metadata. The decode HTTP header uses its pod-local equivalent. A missing or
  invalid rank uses the selected prefill pod's position in `--moriio-remote-hosts`
  and the local rank sent to prefill: `pod_index * dp_size_local + local_rank`.
  Single-pod deployments use the request-ID hash fallback. Multi-pod requests fail
  with HTTP 502 if the fallback cannot identify the selected prefill pod.
  `is_request_leader=true` allows the selected decode worker to notify prefill
  when their global ranks differ.
- **Parallel**: the sidecar pins the rank itself and sets `remote_dp_rank_override=true`;
  the connector honors that pin on both requests.

READ-mode prefill HTTP headers also use pod-local ranks. READ decode requests
forward prefill transfer metadata without injecting rank overrides or leader flags.

**Per-rank ports (opt-in).** With `--data-parallel-size=N > 1` and
`--moriio-write-mode`, every vLLM DP rank is its own server
(`vllm serve --data-parallel-multi-port-external-lb` with
`kv_connector_extra_config.dp_size_local=N`) and the router picks the rank by
port: prefill rank `r` serves on `--port + r`, and decode rank `r` sits behind
the sidecar listener on `--port + r`. The sidecar derives both ranks from
the ports:

- decode rank = `decode_pod_index * N + (listen port - --port)`, where
  `decode_pod_index` is the position of `--moriio-local-pod-ip` in
  `--moriio-decode-hosts` (0 without hosts);
- prefill rank (serial fallback when the prefill response omits it) =
  `prefill_pod_index * N + (prefill port - --port)`; parallel dispatch sends the
  pod-local part only, as it does without per-rank ports.

No `x-data-parallel-rank` header is sent, since each server accepts only rank 0,
and `remote_dp_size_local` is always `N`. `--moriio-dp-size` stays the global DP
size, `--moriio-dp-size-local` defaults to `N`, and multi-pod deployments list
every pod in both host flags; startup fails otherwise.

**Which to use?** Serial is the **shipped default and the SLA-safe path**: parallel
dispatch is **OFF unless you explicitly pass `--moriio-parallel-dispatch`**, so with
defaults the sidecar always takes the serial `handleNIXLV2` path.

Parallel dispatch is an **opt-in latency optimization** that overlaps the two requests.
Because prefill and decode are issued concurrently, it now includes explicit
**prefill-failure handling** so it stays correct and never hangs:

- **Shared cancelable context.** Both requests derive from one cancelable context. If
  prefill returns any non-2xx status (or a transport error, which surfaces as `502`),
  the sidecar cancels that context so decode's in-flight request / KV wait aborts
  immediately instead of waiting for KV that will never arrive.
- **Commit point (buffered decode response).** Decode is dispatched concurrently but
  its HTTP status/headers/body are held until prefill's outcome is known. If prefill
  **fails**, decode's output is discarded and the **prefill error/status** is returned
  to the client (never a bogus `200`). If prefill **succeeds**, decode's response is
  committed and streamed through with its own status, headers, and body/SSE preserved.
- **Bounded KV-wait backstop.** As a last resort, `--moriio-parallel-decode-wait-timeout`
  (default `30s`) bounds how long decode may wait on the prefill outcome; on expiry both
  requests are cancelled and the request fails with `504` rather than hanging. Prefill in
  parallel dispatch is capped to one token, so it normally resolves well within this
  window.

Trade-off: because the client commit is deferred to the commit point, decode's response
is buffered until prefill is confirmed and then flushed/streamed. In practice prefill
(one token) resolves quickly, so streaming resumes almost immediately after the commit
point; the serial path retains fully incremental streaming from the first byte.

## Supported Topologies

| Topology | DP | EP | TP | Pods | Description |
|----------|----|----|----|----- |-------------|
| **1P1D** | 8  | 8  | 1  | 1 prefill + 1 decode | Intra-node Wide-EP |
| **2P2D** | 16 | 16 | 1  | 2 prefill + 2 decode | Inter-node Wide-EP with LeaderWorkerSet |

## CLI Flags

| Flag | Purpose |
|------|---------|
| `--moriio-write-mode` | Enable MoRI-IO WRITE-mode (serial dispatch by default) |
| `--moriio-parallel-dispatch` | Concurrent prefill/decode dispatch; **OFF by default (serial is the SLA-safe path); opt-in only**. Requires `--moriio-write-mode` |
| `--moriio-parallel-decode-wait-timeout` | Backstop for parallel dispatch: how long decode may wait on the prefill outcome/KV before being cancelled so the request fails (`504`) instead of hanging (default `30s`; only used with `--moriio-parallel-dispatch`) |
| `--moriio-dp-size` | Data parallel world size |
| `--moriio-dp-size-local` | Per-pod DP size for multi-pod (`pod_idx = dp_rank / dp_size_local`) |
| `--moriio-remote-hosts` | Prefill-side pod hosts for fan-out (DNS names preferred) |
| `--moriio-decode-hosts` | Decode-side pod hosts, emitted as the prefill request's `remote_hosts` (DNS names preferred) |
| `--moriio-tp-size` | Tensor parallel size |
| `--moriio-local-pod-ip` | Local pod address, DNS name or IP (defaults to `POD_IP` env); DNS names resolved to IP at startup |
| `--moriio-decode-handshake-port` | Decode handshake port |
| `--moriio-decode-notify-port` | Decode notify port |
| `--moriio-prefill-handshake-port` | Prefill handshake port |
| `--moriio-prefill-notify-port` | Prefill notify port |

## Host Address Configuration

Peer hosts are Kubernetes DNS names (LeaderWorkerSet / LWS):

```yaml
# LWS pod names — resolved to IPs at startup
- --moriio-remote-hosts=prefill-master.ns.svc,prefill-worker.ns.svc
- --moriio-decode-hosts=decode-master.ns.svc,decode-worker.ns.svc
```

A literal IP may be given in place of any DNS name; it is used as-is (no lookup).

**How host resolution works:**
1. At startup (`Complete()`), DNS names are resolved to IPs via Kubernetes DNS
   (IPv4 preferred) to seed the initial peer IPs, before the proxy starts.
2. On the request path, peer DNS names are **re-resolved under a short TTL**
   (default 30s) when building `kv_transfer_params`, so a peer pod that restarts
   with a new IP is picked up without a router restart. Re-resolution serves the
   last-known-good IP on a transient lookup failure, de-duplicates concurrent
   lookups for the same host via singleflight, and serves the cached IP
   immediately once past the TTL while refreshing asynchronously (only the very
   first, cold-start lookup blocks). A literal IP is used as-is (no lookup).

Both the boot-time and request-path lookups share the same IPv4-preference and
the same per-lookup timeout bound (see [Tuning](#tuning-environment-variables)).

**Why DNS:**
- Works with LeaderWorkerSet's predictable naming (`<lws-name>-<group>-<worker>`)
- Enables scalable topologies without hardcoded IP coordination
- Consistent with Kubernetes-native service discovery

## Tuning (environment variables)

The MoRI-IO DNS re-resolution behavior is tunable at runtime via environment
variables. Each is parsed as a **positive integer**; any non-positive or
non-numeric value falls back to the default.

| Env var | Default | Semantics |
|---------|---------|-----------|
| `MORIIO_DNS_RESOLVE_TTL_SECONDS` | `30` | Maximum age of a cached peer IP before the next request-path lookup re-resolves it. Lower = faster pickup of peer IP changes; higher = fewer DNS lookups under steady state. |
| `MORIIO_DNS_RESOLVE_TIMEOUT_SECONDS` | `5` | Per-lookup context deadline for a single DNS resolution (applied to both the boot-time and request-path lookups). Bounds how long a slow/hanging resolver can stall a cold-start lookup; the effective deadline is the smaller of this value and the remaining request-context deadline. |
| `MORIIO_METRICS_ADDR` | _(unset — disabled)_ | Backward-compatible fallback for the metrics listen address (e.g. `:9090`) when `--metrics-port` is not set. The `--metrics-port` flag takes precedence. Kept on a separate address from the data-plane proxy port. |

### Metrics

The preferred way to expose metrics is the first-class **`--metrics-port`** flag
(matching the EPP `--metrics-port` convention); `0` (the default) disables the
endpoint, and any positive port serves metrics at `/metrics` on that port. The
`MORIIO_METRICS_ADDR` env var remains as a backward-compatible fallback and is
only consulted when `--metrics-port` is unset.

The endpoint serves plain HTTP by default. Set **`--metrics-cert-dir`** to a
directory containing `tls.crt` and `tls.key` to serve it over TLS instead.
There is no self-signed fallback. This flag is independent of
`--secure-serving`/`--cert-path`, which secure the data-plane listener. If
either file is missing or invalid, the sidecar fails at startup; it does not
fall back to HTTP.

When enabled, the following counters are exposed at `GET /metrics` (unlabeled):

| Metric | Meaning |
|--------|---------|
| `moriio_dns_reresolve_total` | Successful request-path DNS re-resolutions (per actual lookup; singleflight-coalesced lookups count once). |
| `moriio_dns_ip_changed_total` | Re-resolutions where a peer resolved to a different IP than the cached value (peer likely restarted). |
| `moriio_dns_lookup_failures_total` | Failed request-path DNS lookups (resolver then serves the last-known-good IP, or the raw spec on cold start). |

## Example Configurations

### 1P1D (Single-pod, DP=EP=8) — serial WRITE (default)

```bash
--moriio-write-mode=true \
--moriio-dp-size=8 \
--moriio-tp-size=1
```

### 1P1D (Single-pod, DP=EP=8) — parallel WRITE

```bash
--moriio-write-mode=true \
--moriio-parallel-dispatch=true \
--moriio-dp-size=8 \
--moriio-tp-size=1
```

### 2P2D (Multi-pod, DP=EP=16, LeaderWorkerSet) — serial WRITE (default)

```bash
# On decode sidecar:
--moriio-write-mode=true \
--moriio-dp-size=16 \
--moriio-dp-size-local=8 \
--moriio-tp-size=1 \
--moriio-remote-hosts=prefill-master.ns.svc,prefill-worker.ns.svc \
--moriio-decode-hosts=decode-master.ns.svc,decode-worker.ns.svc
```

### 2P2D (Multi-pod, DP=EP=16, LeaderWorkerSet), serial WRITE, per-rank ports

```bash
# On decode sidecar (listens on 8000-8007, decode vLLM on 8200-8207):
--data-parallel-size=8 \
--moriio-write-mode=true \
--moriio-dp-size=16 \
--moriio-tp-size=1 \
--moriio-local-pod-ip=$(POD_IP) \
--moriio-remote-hosts=prefill-master.ns.svc,prefill-worker.ns.svc \
--moriio-decode-hosts=decode-master.ns.svc,decode-worker.ns.svc
```

### 2P2D (Multi-pod, DP=EP=16, LeaderWorkerSet) — parallel WRITE

```bash
# On decode sidecar:
--moriio-write-mode=true \
--moriio-parallel-dispatch=true \
--moriio-dp-size=16 \
--moriio-dp-size-local=8 \
--moriio-tp-size=1 \
--moriio-remote-hosts=prefill-master.ns.svc,prefill-worker.ns.svc \
--moriio-decode-hosts=decode-master.ns.svc,decode-worker.ns.svc
```

## Contact

For questions about this feature, please contact:
- AMD team
- llm-d maintainers

## Related PRs and Issues

- PR #1564: Initial MoRI-IO WRITE-mode + Wide-EP implementation
- vLLM PR #45043: companion vLLM MoRI-IO connector (Wide-EP 2P2D, router-authoritative DP-rank routing)

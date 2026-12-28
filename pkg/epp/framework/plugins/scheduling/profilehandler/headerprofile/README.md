# HeaderProfileHandler

**Type:** `header-profile-handler`

Runs exactly one scheduling profile per request: the one named by the value of a request
header. This lets a single EPP instance serve several profiles of a disaggregated
pipeline (e.g. `encode`, `prefill`, `decode`) whose caller already knows, out of band,
which profile each request is for, instead of needing one EPP instance per profile.

## What it does

Reads the configured header from the incoming request and looks up the
`schedulingProfiles` entry with that exact name:

- With exactly one profile configured, that profile always runs, regardless of the
  header (or its absence). There is nothing else to choose, so a deployment
  scaled down to a single stage -- or one that never chooses at all -- works
  without swapping to a different profile handler.
- With more than one profile configured and a matching profile named by the header, it
  runs that profile alone.
- With more than one profile configured and the header missing or blank, `defaultProfile`
  runs instead of failing. This covers calls that never carry the header at all, such as
  pass-through requests (e.g. `/models`) that don't go through profile-tagged scheduling.
- With more than one profile configured and the header naming a profile that isn't
  configured, no profile runs -- an unrecognized value is a real error, not treated the
  same as an absent header. The scheduler reports that no profile could be run at all,
  without a reason, which the EPP maps to a 429 response to the client -- misleading,
  since the scheduler doesn't distinguish a malformed request from exhausted capacity.
  The EPP logs the specific reason (missing header vs. unconfigured value) for operators.
  A 400 would be the accurate status here, but `Pick` has no way to carry a typed error
  through the scheduler to the client; that needs the same kind of `ProfileHandler`
  extension-point signature change tracked for the conditional-decode gate in
  [llm-d/llm-d-router#1686](https://github.com/llm-d/llm-d-router/issues/1686).

The header value is matched verbatim against `schedulingProfiles[].name`; keeping the
header values a caller sends in sync with the profiles actually configured is a
deployment-time convention today, not something this plugin validates. Automatic
validation (e.g. at plugin construction) is future work.

## How this differs from disagg-profile-handler

Both are `scheduling.ProfileHandler` implementations, but they answer a different
question. [`disagg-profile-handler`](../disagg/README.md) answers "which stages does
*this* request need?" for a caller that makes one scheduling call per request and needs
every needed pod picked up front. `header-profile-handler` answers "which single stage is
*this specific call* for?" for a caller (the coordinator) that already knows the answer
and makes one separate scheduling call per profile.

| | `header-profile-handler` | `disagg-profile-handler` |
|---|---|---|
| Selection signal | A request header naming the profile | Decider plugins, evaluated per optional stage |
| Profiles per request | Exactly one, ever | Decode always, plus encode/prefill when their decider approves -- up to three |
| Scheduling calls per request | One per profile (caller drives the cascade) | One cycle picks every stage the request needs |
| Primary profile | Whichever profile the header named | Always decode |
| `requesthandling.PreRequest` | Not implemented -- nothing downstream reads pod addresses from request headers | Implemented: stamps `x-llm-d-prefiller-host-port` / `x-llm-d-encoder-hosts-ports` for the decode sidecar |
| `requesthandling.ResponseHeaderProcessor` | Implemented when `prefillProfile` is set: reports the prefill pod on the response as `x-llm-d-prefiller-host-port` for the coordinator | Not implemented |
| Fits | The coordinator model, which tracks cross-profile state itself | The sidecar model (llm-d-router), where the decode sidecar orchestrates the remaining hops |

## Configuration

### Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `headerName` | string | `x-llm-d-epp-profile` | Request header whose value names the scheduling profile to run. Matched case-insensitively: the EPP lowercases every incoming header name, so this is normalized to lowercase regardless of how it's written here. |
| `defaultProfile` | string | `decode` | Scheduling profile to run when the header is missing or blank and more than one profile is configured. Matched case-sensitively against `schedulingProfiles` names, like the header value itself. An explicit name must match a configured scheduling profile. Ignored when only one profile is configured, since that profile always runs. |
| `prefillProfile` | string | empty | Scheduling profile whose endpoint `ResponseHeader` reports on the response as `x-llm-d-prefiller-host-port`. Matched case-sensitively. An explicit name must match a configured scheduling profile. Empty reports nothing. Set it only on an EPP that serves the coordinator, since the header names a pod address and reaches whoever receives the response. |
| `prefillProfileName` | string | empty | Scheduling profile that runs the prefill stage. The handler reports it in the `SchedulingResult` so prefill-aware plugins honor a prefill profile that is not named `prefill`. An explicit name must match a configured scheduling profile. Empty follows `prefillProfile`; with both empty the scheduler reports `prefill` when that profile ran. |
| `reportPrefillRank` | bool | `false` | Report the selected prefill endpoint `RankIndex` in `x-llm-d-prefiller-data-parallel-rank` even when `RankByHeader` is false. Set to `true` on multi-port prefill pools (such as SGLang Rust server) when the coordinator forwards `disagg_prefill_dp_rank` to decode. Rank-by-header endpoints always report their rank. |

### Example

```yaml
plugins:
- type: encode-filter
- type: prefill-filter
- type: decode-filter
- type: header-profile-handler
schedulingProfiles:
- name: encode
  plugins:
  - pluginRef: encode-filter
- name: prefill
  plugins:
  - pluginRef: prefill-filter
- name: decode
  plugins:
  - pluginRef: decode-filter
```

A request with `x-llm-d-epp-profile: prefill` runs only the `prefill` profile. A request with no
`x-llm-d-epp-profile` header at all -- e.g. `GET /models` -- runs `decode`, the default.

To use a different fallback than `decode`:

```yaml
- type: header-profile-handler
  parameters:
    defaultProfile: prefill
```

### Naming the prefill profile

Prefill-aware plugins (`p2p-source-producer`, the prefix-cache producers, the
`no-hit-lru` scorer, `predicted-latency-producer`) need to know which profile ran the
prefill stage, and they take it from `SchedulingResult.PrefillProfileName`. With
`prefillProfileName` set, this handler fills that field, so a deployment whose prefill
profile is named e.g. `prefill-h200` keeps its prefill handling.

The parameter is separate from `prefillProfile` because the two configure different
things. `prefillProfile` turns on a response header that carries a pod address to
whoever receives the response, which only a coordinator EPP can use;
`prefillProfileName` only names the prefill stage to the scheduling plugins and is safe
on any EPP. A coordinator EPP that already sets `prefillProfile` needs no second
parameter, since the handler falls back to it.

```yaml
- type: header-profile-handler
  parameters:
    prefillProfileName: prefill-h200
```

### Reporting the prefill pod to the coordinator

The coordinator makes one scheduling call per phase and cannot see which pod the
gateway forwarded its prefill request to. Some KV connectors learn it from the prefill
response body (vLLM returns `kv_transfer_params`), but `sglang.api.v1.GenerateResponse`
has no such field. With `prefillProfile` set, the handler adds
`x-llm-d-prefiller-host-port` to the prefill response when that profile ran, and the
coordinator reads the prefill pod address from there. This works on any gateway that
runs the EPP, with no gateway-specific route rules:

```yaml
plugins:
- type: header-profile-handler
  parameters:
    prefillProfile: prefill
```

The value is the endpoint the proxy reports it sent the request to
(`x-gateway-destination-endpoint-served` in the response metadata), so a fallback to
another endpoint from the picker's list is reported correctly. When the proxy reports no
served endpoint, the value is the first endpoint the EPP picked. On such a proxy the
prefill profile should pick exactly one endpoint.

The header is set on the response only. The prefill pod does not see it, so a routing
sidecar in front of the pod does not read it as a disaggregation instruction.

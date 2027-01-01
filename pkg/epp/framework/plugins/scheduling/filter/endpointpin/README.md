# Endpoint Pin Filter Plugin

**Type:** `endpoint-pin-filter`

This plugin keeps only the candidate endpoints that a request header names. Each instance reads its own header, so the profiles of one request, such as prefill and decode, can be pinned separately.

## What it does

- A request without the header, or whose header holds no entry, keeps every candidate.
- Otherwise the header holds a comma-separated list of entries, and the filter keeps the candidates that any entry names, in candidate order. An entry is one of:
  - `IP`: every endpoint at that address.
  - `IP:port`: every endpoint at that address and port, including every data-parallel rank served behind the port.
  - `IP:port/rank-N`: the data-parallel rank `N` of a model server that serves several ranks behind one port (see [Data-parallel ranks behind one port](../../../../../../../docs/data-parallel-ranks.md)). `N` is the rank the EPP sends in `x-data-parallel-rank`, and `/rank-N` is the suffix the KV-event index gives such an endpoint. A model server with one port for each rank is pinned by its port, and a `/rank-N` entry does not name it.
- IPv6 addresses are in brackets when a port follows, as in `[fd00::1]:8000`. Addresses are parsed, so every spelling of an address matches.
- When no candidate matches, the filter keeps none, so the profile has no endpoint for the request. The filter does not fall back to other candidates.
- When an entry does not parse, the filter keeps no candidate, even if other entries match, so a mistyped pin fails the request.

Pinning only narrows the candidates of the profile that holds the filter. The request still passes flow control and admission, data producers and PreRequest plugins run, and the request counts in the request metrics like any other. The profile's scorers and picker run on the endpoints that remain.

## Inputs consumed

- The request header named by `headerName`.

## Configuration

| Parameter | Required | Description |
|---|---|---|
| `headerName` | Yes | The request header the filter reads. It must start with `x-llm-d-pin-`. Header names are matched without regard to case. |

Configure one instance for each profile to pin, each with its own header. The filter is Alpha, so the EPP loads it only with `--allow-experimental-plugins` (see [Plugin Stability Levels](../../../README.md)).

**Configuration Example, P/D with a pin header for each profile:**
```yaml
plugins:
  - type: disagg-profile-handler
    parameters:
      deciders:
        prefill: always-disagg-pd-decider
  - type: always-disagg-pd-decider
  - type: prefill-filter
  - type: decode-filter
  - type: endpoint-pin-filter
    name: pin-prefill
    parameters:
      headerName: x-llm-d-pin-prefill
  - type: endpoint-pin-filter
    name: pin-decode
    parameters:
      headerName: x-llm-d-pin-decode
  - type: max-score-picker
schedulingProfiles:
  - name: prefill
    plugins:
      - pluginRef: prefill-filter
      - pluginRef: pin-prefill
      - pluginRef: max-score-picker
  - name: decode
    plugins:
      - pluginRef: decode-filter
      - pluginRef: pin-decode
      - pluginRef: max-score-picker
```

A request with `x-llm-d-pin-decode: 10.0.0.2:8000/rank-1` and `x-llm-d-pin-prefill: 10.0.0.5:8000` runs decode on rank 1 of the pod at `10.0.0.2:8000` and prefill on the pod at `10.0.0.5:8000`. A profile whose header the request does not carry schedules as usual.

EPP removes every `x-llm-d-pin-` header from the request it forwards to the model server.

## Limitations

- The EPP cannot tell a trusted pin from a client's. The coordinator drops a client's `x-llm-d-pin-` headers. A caller that reaches the EPP without the coordinator can pin a profile to any endpoint that the profile's other filters accept.
- An entry names an IP address, so an endpoint whose address is a hostname, as [`multicluster-file-discovery`](../../../datalayer/discovery/file/README.md) allows, cannot be pinned.

## See also

[`endpoint-pin-screener`](../../../requesthandling/screener/endpointpin/README.md) pins a whole request to the one `IP:port` in `x-llm-d-pin-host-port`, before the scheduling profiles run. This filter pins one profile, can name several endpoints, and can name one data-parallel rank behind a port.

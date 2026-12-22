# Dynamic Runtime Log-Level Endpoint

In Kubernetes mode, EPP registers `/debug/logging/level` on the metrics server (`--metrics-port`, default `9090`) only when `--metrics-endpoint-auth=true` (the default). Operators can inspect and change the log level of one EPP process without restarting the pod. A restart restores the startup setting.

## Methods and request contract

Only `GET` and `PUT` are accepted. Other methods return `405 Method Not Allowed` with `Allow: GET, PUT` once a request reaches the handler.

Successful requests return `200 OK` and `Content-Type: application/json`. Handler errors (`400`, `405`, `413`, `415`) return `Content-Type: text/plain; charset=utf-8`.

### GET

The response includes the current level and its numeric zap value.

```json
{"level":"default","verbosity":2,"zapLevel":-2}
```

The response omits `verbosity` when `zapLevel` is positive, as in `{"level":"error","zapLevel":2}`.

### PUT

Send one JSON object with exactly one non-null setting. The response uses the same format as `GET` and reflects the requested level.

- `verbosity` accepts integers from `0` to `10` and maps to `zapcore.Level(-verbosity)`.
- `level` accepts `"info"`, `"warn"`, or `"error"` (case-insensitive, surrounding whitespace trimmed).

Use `{"verbosity":4}` for `logging.DEBUG` or `{"verbosity":1}` for zap debug. The ambiguous name `"debug"` returns `400 Bad Request`. EPP rejects `"dpanic"`, `"panic"`, and `"fatal"` so runtime changes cannot silence `logger.Error`.

If present, `Content-Type` must be a single non-empty header with media type `application/json`. Invalid headers return `415 Unsupported Media Type`. Before JSON decoding, `http.MaxBytesReader` limits the body to 1024 bytes. Larger bodies return `413 Request Entity Too Large`.

The Go JSON decoder uses `DisallowUnknownFields` and checks for EOF after the object. Unknown fields, trailing tokens, invalid values and missing or conflicting settings return `400 Bad Request`. Field names match case-insensitively. For repeated keys, the last decoded value applies. A `null` field counts as absent.

## Change logging

EPP uses `ctrl.Log.WithName("logging")` to log `runtime log level updated` with `previous`, `current`, and `zapLevel`. The handler logs before `SetLevel` when the new threshold is above `info` and afterward at `info` or higher verbosity. This keeps the stdout `INFO` line enabled when either level is `info` or more verbose. Changes between `warn` and `error` and requests that leave the level unchanged produce no such line. Sampling and stdout backpressure can also drop records.

## Verbosity mapping

| `verbosity` (`-v`) | `level` | `zapLevel` | Scope |
| --- | --- | --- | --- |
| `0` | `info` | `0` | `logger.Info` and above |
| `1` | `v1` | `-1` | `zapcore.DebugLevel` |
| `2` | `default` | `-2` | `logging.DEFAULT` (default) |
| `3` | `verbose` | `-3` | `logging.VERBOSE` |
| `4` | `debug` | `-4` | `logging.DEBUG` |
| `5` | `trace` | `-5` | `logging.TRACE` |
| `6`..`10` | `v6`..`v10` | `-6`..`-10` | Extended verbosity levels |
| (omitted) | `warn` | `1` | Warnings and errors |
| (omitted) | `error` | `2` | Errors only |

## Access control

The metrics server authenticates bearer tokens with Kubernetes `TokenReview`. For each authenticated request, including every `PUT`, it checks the caller's identity, path and verb through `SubjectAccessReview`. Controller-runtime caches decisions, so the API server may receive fewer reviews than requests.

- Grant `get` for `GET` and `put` for `PUT` on `nonResourceURLs: ["/debug/logging/level"]`. Missing credentials return `401 Unauthorized`. The default Prometheus scraper role grants only `get` on `/metrics`, so a scraper with no other grants receives `403 Forbidden`.
- Authorization runs before method validation. An unauthorized `POST` can return `403` before the handler can return `405`.
- With metrics authentication enabled, `--metrics-client-ca-file` also requires a trusted client certificate and `--metrics-cert-dir`.
- With `--metrics-endpoint-auth=false`, EPP skips registration and the path returns `404 Not Found`. This includes mTLS-only configurations, even for clients with a trusted certificate. mTLS alone provides no path-specific authorization.
- File-discovery mode uses a standalone metrics server without an authentication filter. The path is unregistered and returns `404`.

### Minimal RBAC example

This example grants access to the `log-level-operator` service account in the `default` namespace.

```yaml
apiVersion: rbac.authorization.k8s.io/v1
kind: ClusterRole
metadata:
  name: epp-log-level-admin
rules:
  - nonResourceURLs:
      - /debug/logging/level
    verbs:
      - get
      - put
---
apiVersion: rbac.authorization.k8s.io/v1
kind: ClusterRoleBinding
metadata:
  name: epp-log-level-admin
subjects:
  - kind: ServiceAccount
    name: log-level-operator
    namespace: default
roleRef:
  apiGroup: rbac.authorization.k8s.io
  kind: ClusterRole
  name: epp-log-level-admin
```

## Examples

The metrics listener defaults to plain HTTP. Use a protected connection to a single pod, such as `kubectl port-forward` or metrics TLS. Save the initial `GET` response before changing verbosity. If the startup setting falls outside the accepted `PUT` values (for example, `-v=11`), restoring it requires a restart.

- If `GET` includes `verbosity`, restore with `{"verbosity": N}` using the saved number, including zero.
- If `GET` omits `verbosity`, restore with `{"level": "..."}` using the saved name, such as `{"level": "warn"}`.

Sending the full `GET` response, `{"level": "default"}`, or `{"level": "debug"}` to `PUT` returns `400 Bad Request`. The example assumes the initial response contained `"verbosity": 2`.

```sh
curl -H "Authorization: Bearer $TOKEN" "$METRICS_URL/debug/logging/level"

curl -X PUT \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"verbosity":4}' \
  "$METRICS_URL/debug/logging/level"

curl -X PUT \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"verbosity":2}' \
  "$METRICS_URL/debug/logging/level"
```

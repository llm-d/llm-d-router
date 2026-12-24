# Configuration Debug

The EPP (`cmd/epp`) returns its active `EndpointPickerConfig` on the metrics/admin server:

```text
/debug/config
```

The endpoint has no authentication of its own and relies on the filter that `--metrics-endpoint-auth` adds to the metrics server, so it is registered only when that flag is enabled (the default). Client certificate verification through `--metrics-client-ca-file` does not enable it on its own, and it is not available in file-discovery mode.

Callers need the `get` verb on `nonResourceURLs: ["/debug/config"]`. Missing credentials return `401 Unauthorized` and a missing grant returns `403 Forbidden`. An authorized request with a method other than `GET` returns `405 Method Not Allowed`.

The metrics listener defaults to plain HTTP. Use a protected connection to a single pod, such as `kubectl port-forward` or [metrics TLS](tls.md#metrics-endpoint-metrics).

## Response format

This example shows one plugin and leaves out the other fields of `config`:

```json
{
  "timestamp": "2025-01-01T00:00:00Z",
  "config": {
    "plugins": [{"name": "metrics-data-source", "type": "metrics-data-source", "parameters": "[REDACTED]"}]
  }
}
```

The configuration is captured at startup and after each successful reload. A rejected reload leaves `config` unchanged. `timestamp` is the time of the response.

## Redaction

`[REDACTED]` marks a field whose value the EPP removed before it stored the configuration for this response. These fields are redacted:

- The `parameters` of every plugin, whatever they contain and even when none are set. A reload that changes only plugin parameters is therefore not visible in this response.
- `requestHandler.trustedCallerAuth.secretFile`, when it is configured.

The response is the `v1` configuration after conversion and defaulting, so it can differ from the configuration file. The other fields are not redacted. For example, `secretEnv` shows the name of the environment variable that holds the secret. Plugin names and references are also shown, so do not use a secret as a name.

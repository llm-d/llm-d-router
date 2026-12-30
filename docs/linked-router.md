# Linked Router (`cmd/router`)

`cmd/router` runs the [Coordinator](coordinator_architecture.md) pipeline and one EPP engine in one process. The pipeline sends each worker call to the pod that the engine selects. The deployment has no proxy, no `ext_proc` connection between a proxy and the EPP, and no caller authentication secret between the Coordinator and the EPP.

| | Coordinator with a proxy and an EPP | Linked router |
| --- | --- | --- |
| Binaries | `cmd/coordinator`, a proxy (Envoy or Agentgateway), `cmd/epp` | `cmd/router` |
| Path of a worker call | Coordinator, proxy, worker pod; the proxy asks the EPP for the pod over `ext_proc` | router, worker pod |
| Replicas | Coordinator and proxy replicas are all active; the EPP can be active-active or leader-elected | All active |
| Helm chart | `llm-d-router-standalone`, `llm-d-router-gateway` | `llm-d-router-linked` |

## Modes

The `pipeline` block of the config selects the mode.

| Mode | `pipeline.steps` | `pipeline.kv_connector` | Behavior |
| --- | --- | --- | --- |
| Passthrough | `[]` | not set | The router selects a pod and forwards the request without a change. |
| Tokenize once | `render`, `decode` with `forward_prompt_token_ids: true` | `kv-none` | The `render` step tokenizes the prompt, and one pod serves the request from the token IDs (vLLM v0.27.0 or later). Without the parameter, or with an earlier vLLM version, the pod tokenizes the prompt again. |
| Disaggregated | `prefill`, `decode`, optionally after `render` and `encode` | `kv-nixl`, `kv-sglang`, `kv-offloading` or `kv-shared-storage` | Separate pods run the steps. |

In the disaggregated mode, the `EndpointPickerConfig` needs the `header-profile-handler` plugin and one scheduling profile with the name of each `encode`, `prefill` and `decode` step. The plugin has Alpha stability, so the config needs `epp.allow_experimental_plugins: true`. A `render` step calls its `params.address` and needs no profile. See [Per-phase scheduling profiles](coordinator_architecture.md#per-phase-scheduling-profiles).

## Configuration

`cmd/router` reads one YAML file, set with `--config`. [config/router/router.yaml](../config/router/router.yaml) is the annotated example.

- `log_level`, `tracing`, `server` and `pipeline` are the keys of the Coordinator. [config/coordinator/coordinator.yaml](../config/coordinator/coordinator.yaml) lists each of them.
- `backend` configures the connections to the worker pods.
- `epp` configures the engine. `epp.config_file` or `epp.config_text` holds the `EndpointPickerConfig`, with the same plugins as `cmd/epp`.
- `gateway` is rejected.
- `server.loopback` connects a [vLLM frontend](coordinator_architecture.md#pod-local-vllm-frontend) in the router pod, as in the Coordinator. `engine: sglang` is rejected. The router reaches the frontend with `backend.timeout` and the connection pool sizes of `backend`.

The engine reads these environment variables, as `cmd/epp` does:

| Variable | Use |
| --- | --- |
| `NAMESPACE` | The default of `epp.pool_namespace`. |
| `POD_NAME` | The name of the router pod. Required with `epp.endpoint_selector`: the engine derives the name of its Deployment or StatefulSet from it. |
| `POD_IP` | The address of the router pod. `k8s-peer-discovery` uses it to leave this replica out of its peers, and falls back to the hostname when it is unset. |
| `EPP_STARTUP_CONFIG_REVISION` | With `epp.watch_config_file`, the revision of the config file that the engine waits for at startup. The router starts to serve (`/healthz` and `/readyz` included) only when the first line of the file is `# llm-d-startup-config-revision: <revision>`. |

### Ports

| Port | Default | Serves |
| --- | --- | --- |
| `server.listen_addr` | `:8080` | Inference requests (HTTP and gRPC), `/healthz` and `/readyz`. TLS is on unless `server.secure_serving` is `false`. `/readyz` passes when the engine is ready and the router is not draining. |
| `server.metrics_port` | `9090` | The EPP and Coordinator metrics, and the admin handlers of the engine. |

### Routing headers

When the pipeline has steps and the `EndpointPickerConfig` has a `disaggregatedset-rollout-screener`, `pipeline.forward_response_headers` must keep the revision header of the screener (the default list has `x-llm-d-disagg-revision`). Without it, startup fails, because a client could set the header.

## Several replicas

The replicas are all active, and each one has its own engine state. To share the endpoint state between the replicas, configure a `CrossReplicaSyncer` in the `EndpointPickerConfig`. See [Operations, Sizing, and High Availability](operations.md) and [Peer Discovery](peer-discovery.md).

- **`p2p-syncer`.** The router pods connect to each other on the p2p port (`9005` by convention). The port has no encryption and no authentication, so restrict it to the router pods with a `NetworkPolicy`.
- **`disaggregatedset-rollout-screener`.** Set `revisionGating.localCoordination: true`. One router process takes every call of a request, so the revision decision does not need a syncer that supports `GetOrSet`.
- **Config reload.** With `epp.watch_config_file: true`, pin the startup revision with `EPP_STARTUP_CONFIG_REVISION` and the revision line of the config file, so that a new pod does not serve with a config file that is older than its pod spec.

## Helm chart

The `llm-d-router-linked` chart deploys the router and sets the items of [Several replicas](#several-replicas): the `NetworkPolicy` for the p2p port, `localCoordination`, and the startup revision.

```bash
helm install my-router ./config/charts/llm-d-router-linked --dependency-update \
  --set router.modelServers.matchLabels.app=my-model-server \
  --set router.linked.mode=tokenize-once \
  --set router.linked.renderAddress=http://my-model-server:8000
```

See [Linked Mode](../config/charts/README.md#3-linked-mode-llm-d-router-linked) in the chart documentation for the values.

## Limitations

- One engine schedules every role.
- No leader election. A deployment that needs a leader-elected EPP needs `cmd/epp`.
- The `llm-d-router-linked` chart deploys no pod-local frontend and rejects `server.loopback`.

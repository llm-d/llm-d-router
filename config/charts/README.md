# llm-d Router Helm Charts

This directory contains Helm charts for deploying the **llm-d Router** components: the **Endpoint Picker (EPP)** and the **InferencePool** resource.

## Charts Overview

We provide three charts depending on your deployment mode, all leveraging a shared core library chart (`routerlib`):

*   **`llm-d-router-gateway`**: Used for **Gateway Mode**. It deploys EPP and creates an `InferencePool` resource. It integrates with the Kubernetes Gateway API (typically via `HTTPRoute` pointing to the `InferencePool`) for multi-pool, dynamic routing.
*   **`llm-d-router-standalone`**: Used for **Standalone Mode** (Service-backed or direct pod routing). EPP can be deployed without creating an `InferencePool` resource (by setting `router.inferencePool.create=false`). It supports running a proxy (Envoy or Agentgateway) to intercept and route traffic, either as a sidecar in the EPP pod or as a separate horizontally scalable service.
*   **`llm-d-router-linked`**: Used for **Linked Mode**. It deploys the router (`cmd/router`), which runs the Coordinator pipeline and one EPP engine in one process and sends each call to the model server pod that the engine selects. It deploys no proxy and creates no `InferencePool` resource.
*   **`routerlib` (Library Chart)**: Encapsulates the core templates and default configurations for EPP and `InferencePool`. It is not deployable on its own.

---

## Prerequisites

Before installing the charts, ensure that the **Gateway API Inference Extension CRDs** are installed in your cluster. Refer to [Infrastructure Setup](https://github.com/llm-d/llm-d-router/blob/main/DEVELOPMENT.md#infrastructure-setup) for installation instructions.

---

## Installation & Usage

### 1. Standalone Mode (`llm-d-router-standalone`)

Standalone mode is useful when you want to run EPP as a local router/proxy for a specific model service, without integrating with a cluster-wide Gateway.

#### Standalone with Envoy Proxy (Default Standalone)
Deploys EPP with an Envoy sidecar proxy that intercepts incoming HTTP/gRPC traffic and routes it using EPP:

```bash
helm install my-standalone-router ./config/charts/llm-d-router-standalone \
  --set router.modelServers.matchLabels.app=my-vllm-service
```

#### Standalone with Agentgateway Proxy
Deploys EPP with an Agentgateway proxy. This mode requires disabling the `InferencePool` resource creation (`create=false`) and routes traffic directly to model servers:

```bash
helm install my-standalone-router ./config/charts/llm-d-router-standalone \
  --set router.inferencePool.create=false \
  --set router.proxy.proxyType=agentgateway \
  --set router.modelServers.matchLabels.app=my-model-service
```

#### Standalone with a Separate Proxy Service
Deploys the proxy as its own horizontally scalable Deployment and Service instead of as a sidecar in the EPP pod. Clients send requests to the `<release>-proxy` Service. The proxy reaches EPP over the EPP Service and fails open if EPP is unreachable, so the data path stays available across EPP active/passive failover:

```bash
helm install my-standalone-router ./config/charts/llm-d-router-standalone \
  --set router.modelServers.matchLabels.app=my-vllm-service \
  --set router.inferencePool.create=false \
  --set router.proxy.mode=service \
  --set router.proxy.replicas=3
```

#### Several Standalone Routers in One Umbrella Chart
An umbrella chart can declare `llm-d-router-standalone` once per model under different aliases. The instances share the release name, which is the default base of every resource name, so they would render the same objects. Each instance sets `router.fullnameOverride` to a distinct value, used as the base of its resource names in place of the release name: with the values below, the first instance creates `qwen-epp`, `qwen-envoy` and so on, the second `gemma-epp`, `gemma-envoy`.

Each instance also sets `router.inferencePool.create=false`. The `InferencePool` keeps the release name, so two instances creating one would collide.

Changing `router.fullnameOverride` on an installed release renames its resources: Helm deletes the old objects and creates new ones, which interrupts traffic.

```yaml
# Chart.yaml
dependencies:
  - name: llm-d-router-standalone
    alias: router-qwen
    version: <chart-version>
    repository: oci://ghcr.io/llm-d/charts
  - name: llm-d-router-standalone
    alias: router-gemma
    version: <chart-version>
    repository: oci://ghcr.io/llm-d/charts
```

```yaml
# values.yaml
router-qwen:
  router:
    fullnameOverride: qwen
    inferencePool:
      create: false
    modelServers:
      matchLabels:
        app: qwen
router-gemma:
  router:
    fullnameOverride: gemma
    inferencePool:
      create: false
    modelServers:
      matchLabels:
        app: gemma
```

---

### 2. Gateway Mode (`llm-d-router-gateway`)

To deploy an InferencePool named `vllm-qwen3-32b` that selects model servers with the label `app=vllm-qwen3-32b` and routes to port `8000`:

```bash
helm install vllm-qwen3-32b ./config/charts/llm-d-router-gateway \
  --set router.modelServers.matchLabels.app=vllm-qwen3-32b
```

The chart renders no proxy, so it rejects `router.proxy` settings with an error that names the key.
`enabled: false`, `priorityRouting.enabled: false` and empty values are accepted. To clear keys that a
release already stored, upgrade with `--reset-then-reuse-values --set router.proxy=null` (Helm 3.14 or
later). With `--reuse-values`, a `null` does not clear a stored key.

#### Install with a Specific Provider (GKE or Istio)
To deploy provider-specific resources (like health check policies or destination rules), specify the provider name:

```bash
helm install vllm-qwen3-32b ./config/charts/llm-d-router-gateway \
  --set router.modelServers.matchLabels.app=vllm-qwen3-32b \
  --set provider.name=gke # Options: [none, gke, istio]
```
### 3. Linked Mode (`llm-d-router-linked`)

Linked mode deploys the router (`cmd/router`): the Coordinator pipeline and one EPP engine in one process. The router sends each call to the model server pod that the engine selects, so the release has no proxy, no `ext_proc` connection and no `InferencePool`. The engine selects the pods by `router.modelServers.matchLabels` and `router.modelServers.targetPorts`. Clients send inference requests to the Service `<release>-router`, port `router.linked.port`.

`router.linked.mode` sets the pipeline of a request:

| Mode | Pipeline steps | KV connector | Requirements |
| --- | --- | --- | --- |
| `passthrough` (default) | none | none | none |
| `tokenize-once` | `render`, `decode` with `forward_prompt_token_ids: true` | `kv-none` | `router.linked.renderAddress` |
| `disaggregated` | `prefill`, `decode`, after `render` with `router.linked.renderAddress` | `kv-nixl` | none |

```bash
helm install my-router ./config/charts/llm-d-router-linked \
  --set router.modelServers.matchLabels.app=my-vllm-service \
  --set router.linked.mode=disaggregated
```

`router.linked.renderAddress` must be an `http` or `https` URL with a host. With `forward_prompt_token_ids: true` on a step, on text-only chat completions, Responses and Messages requests, a vLLM worker (v0.27.0 or later) uses the rendered token IDs and does not tokenize the prompt again. The `tokenize-once` mode sets the parameter. The `disaggregated` mode does not set it, because the `prefill` step rejects it with `pipeline.worker_format: tokens`. For vLLM v0.27.0 or later workers with the default `worker_format: passthrough`, set it on the two steps in the config:

```yaml
router:
  linked:
    mode: disaggregated
    config:
      pipeline:
        steps:
          - type: render
            params:
              address: http://my-render-service:8000
          - type: prefill
            params:
              forward_prompt_token_ids: true
          - type: decode
            params:
              forward_prompt_token_ids: true
```

In the disaggregated mode, the built-in EPP config has one scheduling profile for each enabled role of `router.coordinator.roles`, and each profile keeps the pods of its role by their `llm-d.ai/role` label. The EPP config of the other modes has no profile for a role, so the chart rejects an `encode` or `prefill` step in them.

`router.linked.config` is the `cmd/router` config. Its values replace the values of the mode, for example `pipeline.steps` and `pipeline.kv_connector`. The chart sets these keys from other values and rejects them in `router.linked.config`:

| Config key | Value |
| --- | --- |
| `server.listen_addr` | `router.linked.port` |
| `server.secure_serving` | `router.linked.secureServing` |
| `server.metrics_port` | `router.metricsPort` |
| `server.metrics_endpoint_auth` | `router.monitoring.prometheus.auth.enabled` |
| `server.http_allowed_paths` | `requestHandler.httpAllowedPaths` of the EPP config (`router.clientHTTPAdditionalPaths`) |
| `server.grpc_allowed_methods` | `requestHandler.grpcAllowedMethods` of the EPP config (`router.epp.grpcAllowedMethods`) |
| `server.body_fields_sanitization_policy` | `requestHandler.bodyFieldsSanitizationPolicy` of the EPP config (`router.epp.bodyFieldsSanitizationPolicy`) |
| `tracing` | `router.tracing.enabled` |
| `epp.config_file` | `router.epp.pluginsConfigFile` |
| `epp.watch_config_file` | `router.epp.watchConfigFile` |
| `epp.allow_experimental_plugins` | `router.epp.flags.allow-experimental-plugins` |
| `epp.feature_gates` | `router.epp.flags.feature-gates` |
| `epp.endpoint_selector` | `router.modelServers.matchLabels` |
| `epp.endpoint_target_ports` | `router.modelServers.targetPorts` |

The chart also rejects `gateway`, `server.loopback`, `epp.config_text` and `epp.pool_name`.

The EPP config of the engine comes from the same values as in the other charts: `router.epp.pluginsConfigFile`, `pluginsConfig`, `pluginsCustomConfig`, `sharedPlugins`, `parsers`, `metricsDataSource`, `watchConfigFile` and `crossReplica`. The front end of the router and the engine each check the path, the gRPC method and the body fields of a request. The chart copies the three `requestHandler` settings of the EPP config to the front end, so a custom path, a gRPC method or a sanitization policy needs one setting.

`router.linked` configures the router Deployment. The chart does not read `router.epp.image` and `router.epp.resources`: set `router.linked.image` and `router.linked.resources`. The chart rejects these values, which have no effect on `cmd/router`:

*   Each `router.epp.flags` key other than `allow-experimental-plugins` and `feature-gates`.
*   The other `router.epp.*` values for the EPP workload: `replicas`, `haMode`, `autoscaling`, `podDisruptionBudget`, `env`, `podSecurityContext`, `securityContext`, `nodeSelector`, `affinity`, `tolerations`, `topologySpreadConstraints`, `priorityClassName`, `podLabels`, `podAnnotations`, `lifecycle`, `terminationGracePeriodSeconds`, `volumes`, `volumeMounts`, `extraContainerPorts`, `annotations`, `deploymentStrategy` and `minReadySeconds`. The error message names the `router.linked` value to use, when there is one.
*   `router.proxy`, `router.coordinator.enabled`, `router.coordinator.eppTopology=perRole`, `router.coordinator.roles.<role>.epp`, `router.callerAuth`, `router.latencyPredictor`, `router.tokenizer`, `router.inferenceObjectives` and `router.inferencePool.create=true`.

The replicas of the router (`router.linked.replicas`) are all active. With more than one replica, set `router.epp.crossReplica` to share the endpoint state:

*   With `router.epp.crossReplica.enabled=true` and `type=p2p`, the chart renders a `NetworkPolicy` for the router pods, because the p2p port has no encryption and no authentication. The policy allows the p2p port from the router pods only, and the inference port and the metrics port from each source. `router.linked.networkPolicy.extraIngress` adds ingress rules, and `router.linked.networkPolicy.enabled=false` removes the policy. The cluster network plugin must enforce `NetworkPolicy` objects.
*   The chart sets `revisionGating.localCoordination: true` on each `disaggregatedset-rollout-screener` plugin of the EPP config that sets neither `localCoordination` nor `disableCoordination`. One router process takes every call of a request, so the revision decision does not need a syncer that supports `GetOrSet`.
*   With `router.epp.watchConfigFile=true`, the chart pins the startup revision of the EPP config: it writes the revision in the first line of the config file and sets `EPP_STARTUP_CONFIG_REVISION` on the router pods.

On Kubernetes >= 1.30, the router container has a preStop sleep of 15 seconds, so the Service drops a terminating pod before it stops taking requests. `router.linked.lifecycle` replaces the hook, and `{}` renders none. `router.linked.terminationGracePeriodSeconds` (default `70`) must exceed the preStop sleep plus `server.drain_timeout` and `server.shutdown_timeout` of the config.

---

## Migrating from gateway-api-inference-extension

If you previously used the `gateway-api-inference-extension` Helm charts (either `inferencepool` or `standalone`), please note that the `llm-d-router` charts have been restructured.

To prevent accidental misconfiguration, the new charts include strict validation checks that will **fail the installation** if they detect legacy top-level keys in your values file or command-line flags.

You must migrate your values according to the following mapping:

### Value Mapping Guide

| Legacy Key (Top-level) | New Key (Nested/Renamed) | Description |
| :--- | :--- | :--- |
| `inferenceExtension.*` | `router.epp.*` <br> `router.monitoring.*` <br> `router.tracing.*` <br> `router.latencyPredictor.*` | EPP configuration has been restructured and nested under the `router` block. |
| `inferencePool.*` | `router.modelServers.*` <br> `router.inferencePool.*` | Model server configuration and pool control flags have moved under `router`. |
| `inferenceObjectives` | `router.inferenceObjectives` | Objectives list has moved under `router`. |
| `experimentalHttpRoute` | `httpRoute` | Gateway HTTPRoute configuration has been renamed (Gateway chart only). |

For a detailed list of all new configuration options, refer to the [Configuration & Customization](#configuration--customization) section below.

---

## Configuration & Customization

Since both charts use `routerlib` under the hood, all configurations and customizations are shared under the `router` values block. EPP and the llm-d Router can be customized by grouping configuration blocks in your `values.yaml` file. Below is the complete documentation and reference for each component.

### Client-facing HTTP paths

The EPP checks HTTP paths even when an operator supplies the `HTTPRoute`.
It forwards [client APIs](../../docs/api-routing.md#client-http-paths) and paths
claimed by active parsers. The generated Gateway and standalone Agentgateway
routes use segment prefixes for resources such as `/v1/videos/{id}/content`.
EPP checks the complete path. Standalone Envoy checks complete paths on both
its scheduled and fail-open routes. Operator-defined `router.proxy.extraRoutes`
take precedence.

Set `router.clientHTTPAdditionalPaths` to add exact client-facing paths to the
built-in EPP configs and the generated routes.

```yaml
router:
  clientHTTPAdditionalPaths:
    - /v1/example-extension
```

Entries are literal absolute paths of up to 1024 bytes. Queries, wildcards,
percent escapes and dot segments are invalid. For a custom EPP config, set
`requestHandler.httpAllowedPaths` in the selected file. If the Coordinator
proxies the same path, include it in `server.http_allowed_paths` too.
Before downgrading to an EPP version without this field, see
[Rolling back the EPP image and configuration](#rolling-back-the-epp-image-and-configuration).

The generated `HTTPRoute` supports up to 64 matches per rule. The chart takes
gRPC generation methods from the selected parsers and adds methods listed in
`router.epp.grpcAllowedMethods`. To expose gRPC health streaming, include
`/grpc.health.v1.Health/Watch` in that list. Keep operator APIs on a separate,
authorized route.

---

### 1. EPP Core Configuration

Core settings for the Endpoint Picker Proxy (EPP) container and pod, including scaling, images, command-line flags, custom environment variables, resources, and plugins configuration.

> [!NOTE]
> **High Availability (HA) Modes**:
> `router.epp.haMode` selects the workload kind and whether leader election runs. Nothing else selects
> them: `crossReplica.enabled`, `autoscaling.enabled` and `router.proxy.mode` are checked against the
> mode and never change it.
>
> | `router.epp.haMode` | Workload | Leader election | Serving replicas |
> | --- | --- | --- | --- |
> | `none` (default) | Deployment | Off | 1 |
> | `leader-elected` | Deployment | On | 1, the rest standby |
> | `all-active` | Deployment | Off | every replica |
> | `priority-routing` | StatefulSet | Off | the primaries, standbys take over on ejection |
> | `gke-preferred-backends` | StatefulSet | Off | the PREFERRED tier, DEFAULT on failover |
>
> `none` accepts one replica only. It rejects `router.epp.replicas > 1`, `crossReplica.enabled: true`,
> `autoscaling.enabled: true` and `router.epp.flags.ha-enable-leader-election: true`, and names the
> mode that reproduces the earlier behavior. An explicit `ha-enable-leader-election: false` is
> accepted, because it matches what `none` renders. The two StatefulSet modes take their size from
> their own fields and reject `router.epp.replicas` other than `1`.
>
> A mode renders only where the chart can build the topology it names. `priority-routing` is
> supported in the standalone chart with `router.proxy.mode: service` and
> `router.proxy.proxyType: envoy`, because the per-standby Services and the priority levels that
> reach them are rendered only in the Envoy proxy config. `gke-preferred-backends` is supported in
> the gateway chart with `provider.name: gke`, because the `GCPBackendPolicy` and
> `HealthCheckPolicy` that carry `backendPreference` render only for that provider. Anything else
> fails the render.
>
> Any mode except `none` can be combined with `router.epp.crossReplica.enabled: true` (`p2p` or
> `redis`) to keep standby prefix-cache state warm before failover. The chart grants the EPP
> ServiceAccount the namespace-scoped lease permissions that `leader-elected` requires. See
> [High Availability (HA)](../../docs/operations.md#4-high-availability-ha) for mode selection,
> failover timing, state coverage, and how an upgrade rolls a StatefulSet mode.

#### Migrating to an explicit `router.epp.haMode`

A release that relied on the chart choosing an HA posture fails to render until it names one. Each
rejection names the mode that reproduces the earlier behavior.

| Earlier values | Earlier behavior | Set |
| --- | --- | --- |
| `replicas > 1`, nothing else | Leader election, one replica Ready | `haMode: leader-elected` |
| `replicas > 1`, `flags.ha-enable-leader-election: false` | Every replica serving | `haMode: all-active`; the mode sets the flag, so the flag can be removed |
| `flags.ha-enable-leader-election: true` | Leader election, one replica Ready | `haMode: leader-elected`, remove the flag |
| `crossReplica.enabled: true`, flag not `true` | Every replica serving | `haMode: all-active` |
| `autoscaling.enabled: true` | Every replica serving | `haMode: all-active` |
| `proxy.priorityRouting.enabled: true`, standalone chart | StatefulSet, primaries and standbys | `haMode: priority-routing`, remove `enabled` |
| `provider.gke.preferredBackends.enabled: true`, gateway chart with `provider.name: gke` | StatefulSet, PREFERRED and DEFAULT tiers | `haMode: gke-preferred-backends`, remove `enabled` |

A release that set several of these resolved to one posture, so the rejections are ordered the way
the chart resolved them: `autoscaling.enabled: true` first, then
`flags.ha-enable-leader-election: true`, then `crossReplica.enabled: true`, then the replica count.
The rejection names the mode for the combination as a whole, not for the setting it happens to
mention.

Each of those two keys has no mode to migrate to outside its own chart, so there the rejection says
to remove it:

*   `provider.gke.preferredBackends` in the standalone chart, which renders no `GCPBackendPolicy`.
    That chart's hot standby is `haMode: priority-routing` with `router.proxy.mode: service`, built
    on Envoy priority tiers rather than on backend preference.
*   `router.proxy.priorityRouting` in the gateway chart, which renders no per-standby Services. The
    gateway chart ran every EPP replica as serving, so `haMode: all-active` with
    `router.epp.replicas` set to the total is the closest match; for a hot standby use
    `haMode: gke-preferred-backends` with `provider.name: gke`, or `haMode: leader-elected`. That
    chart sized a StatefulSet for the key, and `all-active` renders a Deployment, so the upgrade
    replaces the EPP workload object rather than rolling its Pods.

Naming a mode changes the EPP pod template where the chart previously emitted no flag. `all-active`
renders `--ha-enable-leader-election=false`, which leader election being off already meant, so a
release moving to it from `autoscaling.enabled` alone rolls its EPP Pods once on the upgrade. A
release that set `crossReplica.enabled: true` already carried the flag and renders the same Pods.
No other part of the pod template changes for the rows above.

`helm upgrade --reuse-values` carries the stored values of the release forward, including an explicit
`enabled: false` on `router.proxy.priorityRouting` and `provider.gke.preferredBackends`, and an
explicit `router.epp.flags.ha-enable-leader-election: false`. A `false` value is therefore accepted
under every mode it does not contradict, and only `true` is rejected.

Under `priority-routing` and `gke-preferred-backends` the StatefulSet takes its size from
`router.proxy.priorityRouting.primaryReplicas` and `standbyReplicas`, or from
`provider.gke.preferredBackends.preferredReplicas` and `defaultReplicas`. Remove
`router.epp.replicas`, or set it to `1` when `--reuse-values` keeps it in the stored values.

Set the mode and remove `enabled` in the same upgrade: `true` is rejected under every mode,
including the one that replaces it, so neither change renders on its own. A sizing field above `1`
without its mode also fails the render, but both fields default to `1`, so a release sized `1`
primary and `1` standby is indistinguishable from a release that never configured the mode: dropping
`enabled` without adding `haMode` renders a single-replica EPP Deployment with no standby and no
error.

#### Cross-replica state synchronization (Alpha)

Enable `router.epp.crossReplica.enabled: true` to share `inflight-load-producer` state and a capped recent `approx-prefix-cache-producer` window across EPP replicas. Every `router.epp.haMode` but `none` is supported, alongside fixed `replicas` or `autoscaling` (`all-active` only).

Choose between two syncer backends via `router.epp.crossReplica.type`:

*   **`p2p` (recommended)**: Uses `p2p-syncer` and `k8s-peer-discovery` with no external store. Use `p2p` unless you already operate Redis 7.4+ (or Valkey 9+) or require `disaggregatedset-rollout-screener` `GetOrSet` coordination. The chart exposes TCP port `router.epp.crossReplica.p2p.port` (default `9005`), injects `POD_IP`, defaults `syncInterval` to `20ms`, and sets `includeNotReady: true` automatically in `leader-elected` mode so the leader streams state to `NotReady` standbys. Isolate the plaintext gRPC port with a Kubernetes `NetworkPolicy`; see [Peer-to-Peer Syncer Deployment](../../pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/README.md#deployment).
*   **`redis` (default for backwards compatibility)**: Uses `redis-syncer` with an externally provisioned **Redis 7.4+** (or Valkey 9+) server (`HPEXPIRE` required) and defaults `syncInterval` to `200ms`. The chart does not deploy Redis. Connections use unencrypted TCP to a standalone Redis server with optional password authentication for the default user (`passwordSecretRef`, exposed as `EPP_REDIS_PASSWORD`; plaintext `redis.password` is rejected). TLS, Redis ACL usernames, Sentinel, and Cluster are unsupported.

P2P active-active example:

```yaml
router:
  epp:
    replicas: 3
    haMode: all-active
    pluginsConfigFile: payload-agnostic.yaml
    crossReplica:
      enabled: true
      type: p2p
```

Redis active-active example:

```yaml
router:
  epp:
    replicas: 3
    haMode: all-active
    pluginsConfigFile: payload-agnostic.yaml
    crossReplica:
      enabled: true
      type: redis
      redis:
        address: redis.example:6379
        passwordSecretRef:
          name: redis-auth
          key: password
```

The chart appends the selected syncer plugin (and `k8s-peer-discovery` for `p2p`) to the selected `llm-d.ai/v1` EPP config, populates `dataLayer.crossReplica`, and sets `--allow-experimental-plugins=true`. When the `flowControl` feature gate is enabled in the config's `featureGates` or `router.epp.flags.feature-gates`, it also sets `flowControl.crossReplica` to the same syncer, `syncInterval`, and `publishTimeout`, so replicas share [queued demand per priority band](../../pkg/epp/flowcontrol/README.md#publishing-priority-band-demand). Under `router.epp.haMode=all-active` it also passes `--ha-enable-leader-election=false` and defaults to a `RollingUpdate` strategy with zero unavailable replicas.

In standalone Envoy `mode: service`, active-active configuration creates a `<release>-epp-discovery` headless Service so Envoy resolves Ready EPP pod addresses via `STRICT_DNS` and balances requests across them, including replicas added by scale-up. The chart enables EPP's gRPC health service for Envoy's active health checks; `router.epp.flags.health-checking` cannot be `false` in this mode. Upgrading an existing standalone Envoy service release with multiple active replicas or autoscaling fails if `health-checking: false` is set; remove that flag or set it to `true` before upgrading. The EPP `ClusterIP` Service is retained so enabling discovery upgrades an existing release without changing its immutable Service address. Agentgateway uses the EPP `ClusterIP` Service.

The unmodified `default-plugins.yaml` and `optimized-baseline` profiles share capped recent approximate prefix-cache windows, while sharing in-flight load requires selecting a consumer such as `active-request-scorer` (or `payload-agnostic.yaml`) in the scheduling profile with `syncCrossReplicaState` left at its default `true`. Automatic configuration supports `llm-d.ai/v1` built-in, structured `pluginsConfig`, and selected raw `pluginsCustomConfig` files, and rejects configs that already define the syncer plugin, `dataLayer.crossReplica`, `flowControl.crossReplica`, or (for `p2p`) `dataLayer.discovery.peers`.

For `redis`, `passwordSecretRef` exposes the Secret key as `EPP_REDIS_PASSWORD` and sets the plugin's `passwordEnv` without writing credentials to the ConfigMap. Omit `passwordSecretRef` for Redis without authentication, and restart EPP pods after rotating an environment-based password. Manual plugin configurations can use `passwordFile` with `router.epp.volumes` and `router.epp.volumeMounts`.

State sync is eventually consistent and does not provide an atomic cluster-wide admission quota. Flow control queues, fairness accounting, and capacity limits stay per replica; see [High Availability (HA)](../../docs/operations.md#4-high-availability-ha), [Peer-to-Peer Syncer](../../pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/README.md), and [Redis Syncer](../../pkg/epp/framework/plugins/datalayer/cross_plugin/redis/README.md).

#### Reference HA Recipes

CI-validated values files under [`examples/ha/`](examples/ha/) cover all three HA modes:

| Recipe | Mode | Chart | Description |
| :--- | :--- | :--- | :--- |
| [mode1-hot-standby-priority-routing.yaml](examples/ha/mode1-hot-standby-priority-routing.yaml) | Mode 1 (Hot standby) | `llm-d-router-standalone` | Standalone Envoy `priorityRouting` (1 primary, 1 standby), no state sync. |
| [mode1-hot-standby-leader-elected.yaml](examples/ha/mode1-hot-standby-leader-elected.yaml) | Mode 1 (Hot standby) | `llm-d-router-gateway` or standalone | Kubernetes Lease `leader-elected` (2 replicas) with Helm `--wait` strategy, no state sync. |
| [mode2-hot-standby-p2p.yaml](examples/ha/mode2-hot-standby-p2p.yaml) | Mode 2 (Hot standby + P2P) | `llm-d-router-standalone` | Standalone Envoy `priorityRouting` with `p2p-syncer` on port `9005`. |
| [mode2-hot-standby-leader-elected-p2p.yaml](examples/ha/mode2-hot-standby-leader-elected-p2p.yaml) | Mode 2 (Hot standby + P2P) | `llm-d-router-gateway` or standalone | `leader-elected` with `p2p-syncer` (`includeNotReady: true` wired automatically). |
| [mode2-hot-standby-gke-preferred-backends-p2p.yaml](examples/ha/mode2-hot-standby-gke-preferred-backends-p2p.yaml) | Mode 2 (Hot standby + P2P) | `llm-d-router-gateway` | GKE `preferredBackends` (`PREFERRED` + `DEFAULT`) with `p2p-syncer`. |
| [mode2-hot-standby-redis.yaml](examples/ha/mode2-hot-standby-redis.yaml) | Mode 2 (Hot standby + Redis) | `llm-d-router-standalone` | Standalone Envoy `priorityRouting` with external Redis 7.4+ syncer. |
| [mode3-active-active-p2p.yaml](examples/ha/mode3-active-active-p2p.yaml) | Mode 3 (Active-active + P2P) | `llm-d-router-standalone` | 3 active-active EPP replicas with `p2p-syncer`, `active-request-scorer`, PDB, and zone spread. |
| [mode3-active-active-redis.yaml](examples/ha/mode3-active-active-redis.yaml) | Mode 3 (Active-active + Redis) | `llm-d-router-standalone` | 3 active-active EPP replicas with external Redis 7.4+, `active-request-scorer`, PDB, and zone spread. |

#### Multi-replica EPP and Helm `--wait`

In active-passive mode only the elected leader passes its readiness probe; standby
replicas answer the `readiness` gRPC service with `NOT_SERVING` on purpose, so they
never become Service endpoints. That is deliberate, but it means the EPP Deployment
settles at `readyReplicas: 1` out of `replicas: N`.

With the default `Recreate` strategy, Kubernetes forces `maxUnavailable` to `0`, so
the Deployment reports `Available=False` / `MinimumReplicasUnavailable` and never
becomes available. Anything that gates on Deployment availability blocks:

```console
$ helm install my-release . --set router.epp.haMode=leader-elected --set router.epp.replicas=2 --wait --timeout 4m
Error: INSTALLATION FAILED: resource Deployment/.../my-release-epp not ready.
status: InProgress, message: Available: 1/2
```

With Flux, the `HelmRelease` stays `pending-upgrade` until its timeout and then
rolls back, and while it is pending no further EPP configuration change can start
a new upgrade.

Pick whichever of these fits your tooling:

**1. Let Helm treat the standbys as expected-unavailable** (Helm 3 and Flux only)

```yaml
router:
  epp:
    haMode: leader-elected
    replicas: 2
    deploymentStrategy:
      type: RollingUpdate
      rollingUpdate:
        maxUnavailable: 1   # must cover the standby replicas, i.e. >= replicas - 1
        maxSurge: 0
```

Helm 3 computes readiness as `readyReplicas >= replicas - maxUnavailable`, so the
release converges as soon as the leader is ready. Standbys remain `NotReady` and
stay out of the Service, so no traffic reaches them before they are elected.

> [!IMPORTANT]
> This does **not** help Helm 4, which uses `kstatus`. `kstatus` compares
> `availableReplicas` against `spec.replicas` directly and ignores `maxUnavailable`,
> so a multi-replica EPP still reports `Available: 1/2` there. Use option 2 on Helm 4.
>
> Moving off `Recreate` also changes upgrade behaviour: during a rollout the old
> leader holds the lease until it is terminated, so a new replica cannot become
> ready until the lease expires. Keep `maxSurge: 0` so the rollout does not stall
> waiting on a surge replica that can never be elected.

**2. Do not gate on Deployment availability**

Install without `--wait` (Flux: `spec.install.disableWait` and
`spec.upgrade.disableWait`), then gate on what actually indicates a serving EPP --
an elected leader and a Ready Service endpoint:

```bash
kubectl wait --for=jsonpath='{.subsets[0].addresses[0].ip}' \
  endpoints/<release>-epp -n <namespace> --timeout=5m
```

**3. Exclude the EPP Deployment from Argo CD Application health** (multi-replica EPP with leader election)

Argo CD counts the standby replicas when assessing the EPP Deployment. Its health
is `Progressing` until the rollout exceeds `progressDeadlineSeconds`, then
`Degraded`. Set the annotation below to exclude the EPP Deployment from the
Application's aggregate health status. See [Ignoring child resource health checks in Applications](https://argo-cd.readthedocs.io/en/stable/operator-manual/health/#ignoring-child-resource-health-check-in-applications).

```yaml
router:
  epp:
    replicas: 2
    haMode: leader-elected
    annotations:
      argocd.argoproj.io/ignore-healthcheck: "true"
```

The Application can report `Healthy` with zero ready EPP replicas if its
other resources are healthy.

#### EPP Core Configuration Parameters

The EPP limits buffered request body bytes across concurrent streams to prevent
OOM kills during large or concurrent uploads.

- `router.epp.flags.request-body-memory-limit` caps total buffered request body
  bytes across all active requests. The default is one sixteenth of
  `GOMEMLIMIT`, or `256MiB` when `GOMEMLIMIT` is unset. Peak Go heap during
  parsing, rewriting, and serialization is several times the buffered body
  bytes, so leave headroom for the Go runtime, plugins, and responses. When
  concurrent requests exhaust this budget, the EPP returns HTTP 429. If flow
  control queueing is enabled, queued requests hold their bodies until dispatch
  or rejection, so size flow-control queue `maxBytes` within this limit.
- `router.epp.flags.max-request-body-size` caps a single request body. The
  default is `32MiB` (or half of `request-body-memory-limit` if smaller). Larger
  bodies receive HTTP 413. Set it to `0` to disable the per-request cap.
- `router.epp.flags.request-body-timeout` bounds the total time to receive a
  complete request body. The default is `60s`. Requests that do not finish
  uploading within this duration receive HTTP 408 and release their buffered
  bytes. Time after the body completes (queueing, scheduling, and response
  streaming) is not bounded by this timeout. Set it to `0` to disable it.

| **Parameter Name** | **Description** | **Default** |
| :--- | :--- | :--- |
| `router.epp.parsers` | List of request parser types for EPP. Options: `[openai-parser, anthropic-parser, vllminference-parser, vllmgrpc-parser (deprecated), vllmhttp-parser, sglanggrpc-parser, sglanghttp-parser, systemone-parser, vertexai-parser, passthrough-parser]`. Empty for auto-selection. | `[]` |
| `router.epp.grpcAllowedMethods` | gRPC methods that a client may call in addition to the methods that a parser claims and the health checks. Each entry is a full method name, such as `/vllm.Control/GetModelInfo`. See [gRPC methods](#grpc-methods). | `[]` |
| `router.epp.bodyFieldsSanitizationPolicy` | How the EPP handles client copies of router-owned body fields: `strip`, `reject`, or `trustCaller`. Empty keeps the EPP default, `strip`. See [EPP behind a Coordinator](#epp-behind-a-coordinator). | `""` |
| `router.epp.metricsDataSource.scheme` | Scheme EPP uses to scrape model server metrics (`http` or `https`). | `http` |
| `router.epp.metricsDataSource.path` | URL path on model server pods that serves Prometheus metrics. | `/metrics` |
| `router.epp.metricsDataSource.port` | Port override for model server metrics scrapes (1-65535), such as `8000` when inference uses gRPC on `50051`. Unset scrapes each endpoint's inference port. Do not set on multi-port data-parallel pools. | `null` |
| `router.epp.metricsDataSource.filterByQueryParam` | Send `name[]` query parameters so model servers return only the metric families the EPP reads. Unset keeps the EPP default, `true`. Set `false` for a server or proxy that mishandles `name[]`. Applies to the built-in configs; a config in `pluginsConfig` or `pluginsCustomConfig` sets `filterByQueryParam` on its own `metrics-data-source`. | `null` |
| `router.epp.metricsDataSource.insecureSkipVerify` | Skip TLS certificate verification when `router.epp.metricsDataSource.scheme` is `https`. | `true` |
| `router.epp.replicas` | Number of EPP replicas. Set > 1 to enable multi-replica EPP. Ignored when `router.epp.autoscaling.enabled` is `true`. | `1` |
| `router.epp.haMode` | The HA posture: `none`, `leader-elected`, `all-active`, `priority-routing` or `gke-preferred-backends`. An empty value resolves to `none`. See [High Availability (HA) Modes](#1-epp-core-configuration) for the workload kind, leader election and the settings each mode rejects. | `none` |
| `router.epp.crossReplica.enabled` | Enable Alpha cross-replica state synchronization (`p2p` or `redis`) and allow experimental plugins. Requires a `router.epp.haMode` other than `none`, and never selects one. | `false` |
| `router.epp.crossReplica.type` | Syncer backend: `redis` (default for backwards compatibility) or `p2p` (recommended unless already operating Redis 7.4+). | `redis` |
| `router.epp.crossReplica.syncInterval` | Publication tick interval for endpoint state and, with the `flowControl` feature gate, priority band demand. Empty defaults to `20ms` for `p2p` and `200ms` for `redis`. A full publication cycle can take longer. | `""` (`20ms` for `p2p`, `200ms` for `redis`) |
| `router.epp.crossReplica.publishTimeout` | With `redis-syncer`, timeout applied per 100-endpoint batch chunk per contributor during publication, and shared across contributors during endpoint deletion. Ignored by `p2p-syncer` writes and deletes, though endpoint removal still waits this long before logging a slow import cancellation. Must be positive. | `1s` |
| `router.epp.crossReplica.p2p.port` | Plaintext TCP gRPC port EPP listens on for `p2p-syncer` (1-65535). Must not conflict with `extProcPort`, `grpcHealthPort`, or `metricsPort`. Isolate with a NetworkPolicy. | `9005` |
| `router.epp.crossReplica.p2p.protocolVersion` | Outbound peer sync protocol (`v1` or `v2`). Leave empty to use the `p2p-syncer` default (`v1`). | `""` |
| `router.epp.crossReplica.p2p.stateTTL` | Expiration of each peer replica's state after its last P2P message; minimum `1ms`. | `2s` |
| `router.epp.crossReplica.p2p.refreshInterval` | Maximum interval between resends of unchanged values and empty heartbeats in `p2p-syncer`; must be shorter than `stateTTL`. | `100ms` |
| `router.epp.crossReplica.p2p.maxEntriesPerKey` | Maximum number of endpoints with retained peer values under one state key in `p2p-syncer`. Set it above the number of endpoints in the pool and the number of priority bands. `0` uses the plugin default of `16384`. | `0` |
| `router.epp.crossReplica.redis.address` | External Redis `host:port`; required when `crossReplica.enabled` is true and `crossReplica.type` is `redis`. | `""` |
| `router.epp.crossReplica.redis.db` | Redis database number. Use a separate database or server for unrelated routing pools. | `0` |
| `router.epp.crossReplica.redis.stateTTL` | Expiration of each replica's endpoint state in Redis. Must exceed the observed successful per-endpoint refresh interval with margin for Redis latency; minimum `1ms`. | `2s` |
| `router.epp.crossReplica.redis.coordinationTTL` | Request-level coordination value expiration; minimum `1ms`. | `180s` |
| `router.epp.crossReplica.redis.passwordSecretRef` | Existing Secret reference with `name` and `key`, exposed through the plugin's `passwordEnv`. | `{}` |
| `router.epp.deploymentStrategy` | Overrides the EPP Deployment's `spec.strategy`. Defaults to `RollingUpdate` with `maxUnavailable: 0` and `maxSurge: 1` for `haMode: all-active`; otherwise `{type: Recreate}`. See [Multi-replica EPP and Helm `--wait`](#multi-replica-epp-and-helm---wait). | Mode-dependent |
| `router.epp.minReadySeconds` | Seconds an EPP pod must stay Ready before it counts as available. Explicit `0` counts it immediately. StatefulSets accept non-negative int32 values. With `Parallel` pod management on Kubernetes 1.31, this affects `status.availableReplicas` without delaying the next pod replacement. Deployments accept `0` to `599` because the value must be below `progressDeadlineSeconds`. | `10` with [priority routing](../../docs/operations.md#priority-routing-standalone-service-mode), `0` otherwise |
| `router.epp.autoscaling.enabled` | Enable Horizontal Pod Autoscaler (HPA v2) for the EPP Deployment. Requires `router.epp.haMode: all-active`. See [Horizontal Pod Autoscaling (HPA)](../../docs/operations.md#horizontal-pod-autoscaling-hpa). | `false` |
| `router.epp.autoscaling.minReplicas` | Minimum number of EPP replicas for the HPA. | `1` |
| `router.epp.autoscaling.maxReplicas` | Maximum number of EPP replicas for the HPA. Must be greater than or equal to `minReplicas`. | `5` |
| `router.epp.autoscaling.targetCPUUtilizationPercentage` | Target average CPU utilization percentage across EPP pods (1-100). | `80` |
| `router.epp.autoscaling.targetMemoryUtilizationPercentage` | Target average memory utilization percentage across EPP pods (1-100). | `""` |
| `router.epp.autoscaling.behavior` | Scaling behavior policies for HPA scale-up and scale-down. | `{}` |
| `router.epp.autoscaling.metrics` | Custom HPA v2 metrics override; replaces auto-generated CPU and memory metrics. Target percentage fields remain range-validated if defined. | `[]` |
| `router.epp.extProcPort` | Port used by the EPP listener and its chart-managed gRPC clients. An explicit `router.epp.flags.grpc-port` takes precedence. | `9002` |
| `router.epp.grpcHealthPort` | Plaintext gRPC port serving EPP liveness, readiness, and drain-aware health checks. | `9003` |
| `router.epp.image.registry` | EPP container image registry. | `ghcr.io/llm-d` |
| `router.epp.image.repository` | EPP container image repository. | `llm-d-router-endpoint-picker` |
| `router.epp.image.tag` | EPP container image tag. Ignored when `digest` is set. | `main` |
| `router.epp.image.digest` | Pins the EPP image by digest, e.g. `sha256:<64 hex characters>`. When set, the image renders as `registry/repository@digest` and the tag is dropped (CRI-O rejects references with both). An invalid digest fails the render. | `""` |
| `router.epp.image.pullPolicy` | EPP container image pull policy. | `Always` |
| `router.epp.env` | Extra environment variables for EPP container. | `[]` |
| `router.epp.extraContainerPorts` | Extra ports to expose on the EPP container. | `[]` |
| `router.extraServicePorts` | Extra ports to expose on the EPP Service. In the standalone chart they carry client traffic to the proxy, so with `router.proxy.mode=service` they are on the `<release>-proxy` Service instead, and a per-role EPP Service carries none. | `[]` |
| `router.clusterDomain` | Kubernetes cluster DNS domain used to build in-cluster Service FQDNs. | `cluster.local` |
| `router.imagePullSecrets` | Secrets holding credentials for pulling images from private registries. | `[]` |
| `router.callerAuth.secretName` | Existing Secret whose key `secret` holds the shared key for Coordinator calls. Empty mounts no Secret. See [EPP behind a Coordinator](#epp-behind-a-coordinator). | `""` |
| `router.epp.flags` | Map of command-line flags passed directly to the EPP binary. | `{}` |
| `router.epp.nodeSelector` | Node selector for EPP pods. | `{}` |
| `router.epp.affinity` | Affinity rules for EPP pods. | `{}` |
| `router.epp.tolerations` | Tolerations for EPP pods. | `[]` |
| `router.epp.topologySpreadConstraints` | Topology spread constraints for EPP pods. Each entry needs a `labelSelector` matching the EPP pod labels. | `[]` |
| `router.epp.priorityClassName` | PriorityClass for EPP pods. | `""` |
| `router.epp.annotations` | String-valued annotations added to `metadata.annotations` on the EPP Deployment or StatefulSet. | `{}` |
| `router.epp.podLabels` | Extra labels added to the EPP pod template. | `{}` |
| `router.epp.podSecurityContext` | Pod-level `securityContext` for EPP pods, inherited by the EPP, proxy sidecar, and sidecar-mode latency predictor containers. | `{}` |
| `router.epp.securityContext` | Container-level `securityContext` for the EPP container. | `{}` |
| `router.epp.podDisruptionBudget` | PodDisruptionBudget for EPP pods: `{enabled, minAvailable | maxUnavailable}` (exactly one disruption field). Disabled while unset. Integer `minAvailable` requires at least 2 effective replicas: `replicas` (or `autoscaling.minReplicas` when autoscaled), `preferredReplicas` + `defaultReplicas` with GKE `preferredBackends`, or `primaryReplicas` + `standbyReplicas` with `priorityRouting`. A single-replica budget blocks all voluntary disruptions, including node drains. In sidecar proxy mode this budget governs the shared pod. | `{}` |
| `router.epp.lifecycle` | Container lifecycle for the EPP container, rendered verbatim. Unset or null keeps the default preStop sleep of 5 seconds rendered on Kubernetes >= 1.30; an empty map (`{}`) disables the hook and renders no lifecycle. | `null` |
| `router.epp.resources` | EPP container resource requests and limits. `limits.memory` also sets the EPP's `GOMEMLIMIT`, unless `router.epp.env` sets `GOMEMLIMIT`. | `requests.cpu: "8"`, `requests.memory: 8Gi`, `limits.memory: 16Gi` |
| `router.epp.pluginsConfigFile` | EPP plugins configuration file name. | `default-plugins.yaml` |
| `router.epp.watchConfigFile` | Enable [hot reload of scheduling profiles](#hot-reload-scheduling-profiles). | `false` |
| `router.epp.pluginsConfig` | Structured EPP configuration rendered into `pluginsConfigFile`. | `{}` |
| `router.epp.pluginsCustomConfig` | Additional raw ConfigMap entries keyed by file name. | `{}` |
| `router.epp.sharedPlugins` | Plugins appended to the selected `pluginsConfigFile`, keyed by plugin name: `{<name>: {type, parameters}}`. See [Shared Plugins](#shared-plugins). | `{}` |
| `router.epp.volumes` | Extra volumes for EPP pod. | `[]` |
| `router.epp.volumeMounts` | Extra volume mounts for EPP container. | `[]` |

#### Complete Custom EPP Core Example

To fully customize the EPP core container and pod (e.g., HA scaling, custom image, debugging flags, custom environment variables, custom plugin scheduling, and resource allocations), define the `router` block in your `values.yaml` as follows:

```yaml
router:
  epp:
    # Run EPP in multi-replica mode, one active leader and two standbys
    replicas: 3
    haMode: leader-elected
    image:
      registry: my-registry.io
      repository: my-epp-dev
      tag: v1.2.3
      pullPolicy: IfNotPresent
    extProcPort: 9002
    parsers:
      - vllminference-parser
      - passthrough-parser
    flags:
      # Enable debug logging (verbosity 3)
      v: 3
      tracing: true
    env:
      - name: FEATURE_FLAG_ENABLED
        value: "true"
      - name: POD_IP
        valueFrom:
          fieldRef:
            fieldPath: status.podIP
    resources:
      requests:
        cpu: "8"
        memory: 16Gi
      limits:
        memory: 32Gi
    pluginsConfigFile: "custom-plugins.yaml"
    pluginsCustomConfig:
      custom-plugins.yaml: |
        apiVersion: llm-d.ai/v1
        kind: EndpointPickerConfig
        plugins:
        - name: queue-scorer
          type: endpoint-attribute-scorer
          parameters:
            attributeKey: WaitingQueueSize
            algorithm:
              type: linear_lower_is_better
              normalization:
                adaptiveRange: {}
        - type: custom-scorer
          parameters:
            threshold: 64
        schedulingProfiles:
        - name: default
          plugins:
          - pluginRef: queue-scorer
          - pluginRef: custom-scorer
    affinity:
      nodeAffinity:
        requiredDuringSchedulingIgnoredDuringExecution:
          nodeSelectorTerms:
          - matchExpressions:
            - key: topology.kubernetes.io/zone
              operator: In
              values:
              - us-central1-a
    tolerations:
      - key: "nvidia.com/gpu"
        operator: "Exists"
        effect: "NoSchedule"
    volumeMounts:
      - mountPath: /models
        name: model-volume
  volumes:
    - name: model-volume
      emptyDir: {}
```

#### Structured Plugins Configuration

Use `router.epp.pluginsConfig` to share an EPP configuration across Helm values files.
It provides the complete contents of `pluginsConfigFile`; it does not inherit plugins
from the chart's built-in configurations. An empty map leaves the built-in files unchanged.

For example, `base-values.yaml` defines the plugins and scheduling profiles:

```yaml
router:
  modelServers:
    matchLabels:
      app: vllm
  epp:
    pluginsConfigFile: custom-plugins.yaml
    pluginsConfig:
      apiVersion: llm-d.ai/v1
      kind: EndpointPickerConfig
      plugins:
        - name: queue-scorer
          type: endpoint-attribute-scorer
          parameters:
            attributeKey: WaitingQueueSize
            algorithm:
              type: linear_lower_is_better
              normalization:
                adaptiveRange: {}
      schedulingProfiles:
        - name: default
          plugins:
            - pluginRef: queue-scorer
```

An overlay, `feature-gates.yaml`, sets the feature gates:

```yaml
router:
  epp:
    pluginsConfig:
      featureGates:
        - flowControl
```

```shell
helm template router config/charts/llm-d-router-gateway \
  -f base-values.yaml -f feature-gates.yaml
```

Helm merges maps across values files and replaces lists as a whole. The overlay
preserves the base plugins and profiles, but replaces any base `featureGates` list.
YAML comments are not retained in the rendered structured configuration.
`pluginsCustomConfig` can provide other raw configuration files alongside it.
Defining the same filename through both settings is an error.

#### Shared Plugins

`plugins` is a list, so a values file cannot add to the plugins of another.
`router.epp.sharedPlugins` holds plugins keyed by name, and the chart appends
each one to the `plugins` of the selected `pluginsConfigFile`, whether that file
is bundled, structured, or raw. Because the entries form a map, they merge
across values files. Several releases, such as the prefill and decode routers of
one P/D deployment, can layer one values file that holds the plugins whose
settings must match:

```yaml
# shared.yaml
router:
  epp:
    sharedPlugins:
      token-producer:
        type: token-producer
        parameters:
          modelName: my-org/my-model
      prefill-concurrency-guard:
        type: concurrency-detector
        parameters:
          maxConcurrency: 12
```

```shell
helm template prefill config/charts/llm-d-router-standalone -f shared.yaml -f prefill.yaml
helm template decode config/charts/llm-d-router-standalone -f shared.yaml -f decode.yaml
```

A later values file can add parameters to a shared plugin, or skip it for one
release by setting the entry to `null`. Each entry takes `type` and optional
`parameters`; the map key is the plugin's `name`. A plugin with the same name in
the selected file is an error, and so are a shared syncer or peer-discovery
plugin (`redis-syncer`, `p2p-syncer`, or `k8s-peer-discovery`) together with
`router.epp.crossReplica.enabled` and a `config-file` or `config-text` flag
override. The chart re-renders the selected file, so YAML comments in a raw
`pluginsCustomConfig` file are not retained. Scheduling profiles and other lists
outside `plugins` are not shared this way.

An appended plugin runs only when the release's config references it: through a
scheduling profile `pluginRef`, a parameter of another plugin that names it, such
as `guardPluginName`, or another plugin's data dependency. A shared scorer or
filter that nothing references is instantiated but stays inactive. A data
dependency resolves the producer by its default name, the plugin type, unless a
consumer parameter such as `inFlightLoadProducerName` names it. Key a shared
producer whose consumers take no such parameter by its type, as `token-producer`
is above.

#### Rolling back the EPP image and configuration

EPP strictly decodes `EndpointPickerConfig` at startup. For example, EPP
v1.1.0 rejects `requestHandler.httpAllowedPaths` with
`unknown field "requestHandler.httpAllowedPaths"`. Check the EPP container
logs for the field name if a replacement pod fails to start.

Use `helm history RELEASE` to find a working revision, then
`helm rollback RELEASE REVISION --wait` to restore its rendered image and
ConfigMap together. Helm uses the stored manifests even if your local values
file still contains the newer field. Update that file before the next upgrade.

An image-only downgrade can leave newer fields in the ConfigMap. Before
changing `router.epp.image`, render the chart with the intended values.
Check the file selected by `router.epp.pluginsConfigFile`, including
fields from `router.epp.pluginsConfig`, `router.epp.pluginsCustomConfig` and
chart defaults. For example, `router.clientHTTPAdditionalPaths` sets
`requestHandler.httpAllowedPaths` in built-in configs. See
[Hot reload scheduling profiles](#hot-reload-scheduling-profiles) for the
`helm template` and `yq` commands to extract the selected config file and the
validation flags for cross-replica scheduling. Validate the rendered file with
the target EPP binary and the deployment's applicable flags, for example
`epp --validate-config --config-file epp-config.yaml --pool-name my-router`.
If `router.epp.crossReplica.enabled` is `true`, also pass
`--allow-experimental-plugins=true`.
If the target rejects a field, restore a compatible chart and values. Check
the target version's route restrictions before removing an allowlist.

#### Hot reload scheduling profiles

Set `router.epp.watchConfigFile: true` and provide the selected EPP config through
`router.epp.pluginsConfig`. Supported edits to the plugin lists of existing
scheduling profiles reload in place during `helm upgrade`.

Enabling the watcher or switching from bundled config to structured values
triggers a one-time EPP rollout. Adding, removing, or renaming a profile,
changing startup-only settings, or selecting a different file also triggers a
rollout. The watcher can also use the bundled config.

Before upgrading, render the proposed release using the same values as the
upgrade and validate the file and startup revision selected by the EPP container.
Use the EPP binary and flags from the deployment. If
`router.epp.crossReplica.enabled` is `true`, add
`--allow-experimental-plugins=true` to the validation command. This example
uses `yq` v4 and the default resource names for the `my-router` release.

```shell
helm template my-router ./config/charts/llm-d-router-gateway \
  --is-upgrade -f values.yaml > rendered.yaml &&
  epp_container=$(yq -er '
    select(.metadata.name == "my-router-epp" and (.kind == "Deployment" or .kind == "StatefulSet"))
    | .spec.template.spec.containers[] | select(.name == "epp")
  ' rendered.yaml) &&
  config_file=$(printf '%s\n' "$epp_container" | yq -er '
    .args as $args
    | ($args | to_entries | .[] | select(.value == "--config-file") | .key) as $index
    | $args[$index + 1] | select(test("^/config/[^/]+$")) | sub("^/config/", "")
  ') &&
  startup_revision=$(printf '%s\n' "$epp_container" | yq -er '
    .env[] | select(.name == "EPP_STARTUP_CONFIG_REVISION") | .value
    | select(test("^[0-9a-f]{64}$"))
  ') &&
  EPP_CONFIG_FILE="$config_file" yq -er '
    select(.kind == "ConfigMap" and .metadata.name == "my-router-epp")
    | .data[strenv(EPP_CONFIG_FILE)]
  ' rendered.yaml > epp-config.yaml &&
  EPP_STARTUP_CONFIG_REVISION="$startup_revision" \
    epp --validate-config --watch-config-file --config-file epp-config.yaml --pool-name my-router
```

After the upgrade, verify that EPP applied the change in its logs or
[reload metrics](../../docs/metrics.md#configuration-reload). A successful
`helm upgrade --wait` confirms Kubernetes resource readiness. Running EPP
pods retain the last valid scheduler after a rejected reload. If EPP rejects a profile edit, use
`helm rollback` to restore the last valid release revision.

With hot reload enabled, the chart records the expected startup config revision
in the EPP pod template. EPP waits for the mounted file to match that revision
before becoming Ready during an upgrade or rollback. Use EPP v1.2.0 or later
for startup revision pinning. Older EPP images with hot reload support ignore
the revision environment variable and YAML comment. They start without waiting
for a matching revision.

If a rollout stalls after the ConfigMap advances, a pod from the older template
that restarts can wait for a revision that is no longer mounted. The startup
probe allows about five minutes before Kubernetes restarts the container. A
persistent mismatch can leave the pod in `CrashLoopBackOff`. Check
`kubectl logs --previous` for the expected revision and the last observed reason.
Complete the upgrade or roll back the Helm release to restore a matching pod
template and ConfigMap. If a StatefulSet leaves a pod pinned to the superseded
revision, delete that pod after restoring the intended template and ConfigMap
so the controller recreates it.

---

#### Kubernetes-backed Endpoint Discovery

`dataLayer.discovery.endpoints.pluginRef` in the EPP configuration selects an
endpoint discovery plugin in place of the EPP's built-in pod discovery. When it
names a plugin that the EPP runs under its controller manager, such as
`endpointslice-discovery`, the chart:

- renders neither `--pool-name` nor `--endpoint-selector`, which the EPP
  rejects with such a plugin, and drops `--pool-namespace`, `--pool-group` and
  `--endpoint-target-ports` with them, since the plugin's own parameters
  describe the endpoints;
- grants the EPP ServiceAccount `get`, `list` and `watch` on the objects the
  plugin reads, with a `Role` and `RoleBinding` in the namespace the plugin's
  `namespace` parameter names. The EPP watches only that namespace, and the
  chart does not create it, so it has to exist before the install;
- requires `router.inferencePool.create=false`, because the EPP reads no
  `InferencePool`.

The EPP derives its leader election lease, metrics and flow control scope from
the name of its Deployment in this mode.

The `llm-d-router-linked` chart deploys `cmd/router`, which reads none of these
resources, so it ignores the selection and renders no `Role` for it.

`router.modelServers` selects pods, which the plugin does not report, so it has
no effect on endpoint discovery. The standalone Envoy fail-open fallback route
needs it and is left out: that route resolves a `Service` that selects the model
server pods by label. The standalone agentgateway proxy reads
`router.modelServers.targetPorts` for the port its logical service backend
declares, so that value stays required with
`router.proxy.proxyType: agentgateway`. An Alpha plugin also needs
`router.epp.flags.allow-experimental-plugins: true`.

```yaml
router:
  inferencePool:
    create: false
  epp:
    pluginsConfigFile: endpointslice-plugins.yaml
    flags:
      allow-experimental-plugins: true
    pluginsConfig:
      apiVersion: llm-d.ai/v1
      kind: EndpointPickerConfig
      plugins:
        - name: slice-discovery
          type: endpointslice-discovery
          parameters:
            namespace: model-servers
            selector: kubernetes.io/service-name=model-server
            portName: http
        - type: queue-scorer
      schedulingProfiles:
        - name: default
          plugins:
            - pluginRef: queue-scorer
      dataLayer:
        discovery:
          endpoints:
            pluginRef: slice-discovery
```

[Endpoint Discovery](../../docs/discovery.md) documents the plugins and their
parameters.

---

### 2. Model Server Configuration

Configuration for the backend model servers that EPP routes traffic to. These settings are used by EPP to parse requests and route traffic correctly.

#### Model Server Parameters

| **Parameter Name** | **Description** | **Default** |
| :--- | :--- | :--- |
| `router.modelServers.matchLabels` | **REQUIRED** (when `create=true`). Label selector to match model server pods. | `{}` |
| `router.modelServers.type` | Type of model servers in the pool. Options: `[vllm, sglang, triton-tensorrt-llm, trtllm-serve, triton]`. | `vllm` |
| `router.modelServers.protocol` | Protocol used by model servers. Options: `[http, grpc]`. | `http` |
| `router.modelServers.targetPorts` | Port(s) EPP routes traffic to on the model servers. | `[{number: 8000}]` |
| `router.modelServers.targetPortNumber` | Legacy fallback port number for GKE health check policies. | `8000` |
| `router.modelServers.grpcServiceName` | Optional service name passed to `grpc.health.v1.Health/Check` in GKE `HealthCheckPolicy` when `protocol=grpc`. Empty omits `grpcServiceName` to query overall server health. | `""` |

#### Complete Model Server Example

```yaml
router:
  modelServers:
    # Label selector to match your model server pods
    matchLabels:
      app: my-sglang-deployment
    type: sglang
    protocol: grpc
    targetPorts:
      - number: 50051
```

#### Data-parallel ranks

A model server with several data-parallel ranks has one of two port layouts. [Data-parallel ranks behind one port](../../docs/data-parallel-ranks.md) describes both.

One port for each rank: list the ports in rank order.

```yaml
router:
  modelServers:
    matchLabels:
      app: my-model-server
    targetPorts:
      - number: 8000 # rank 0
      - number: 8001 # rank 1
```

Several ranks behind one port: keep one target port. The rank count is an annotation on the model server pods, which the chart does not deploy.

```yaml
# Pod template of the model server
metadata:
  annotations:
    llm-d.ai/data-parallel-size-local: "2"
```

#### gRPC methods

The EPP forwards a gRPC call only when a parser claims the method, the method is a health check, or `router.epp.grpcAllowedMethods` names it. The EPP answers each other gRPC method with `PERMISSION_DENIED`. [Request Control](../../docs/architecture.md#request-control) lists the health checks.

The parsers that the chart selects for a vLLM or SGLang gRPC pool claim the generate methods. Add each other method by its full name:

```yaml
router:
  modelServers:
    type: vllm
    protocol: grpc
  epp:
    grpcAllowedMethods:
      - /vllm.Control/GetModelInfo
      - /vllm.Control/ListLoras
```

A pool whose only parser is `passthrough-parser` has no claimed method. The chart renders such a pool for `router.modelServers.type: triton` and for `router.epp.pluginsConfigFile: payload-agnostic.yaml`. On such a pool, list each gRPC method that clients call. For example, a pool that serves the KServe gRPC protocol lists `/inference.GRPCInferenceService/ModelInfer`.

#### EPP behind a Coordinator

The Coordinator writes KV transfer fields into the requests that it sends through the gateway. An EPP drops these fields by default, because a client can also send them.

To keep the fields of Coordinator requests and still sanitize direct clients, create a Secret whose key `secret` holds a shared key, and name it in `router.callerAuth.secretName`:

```sh
kubectl create secret generic caller-auth --from-literal=secret="$(openssl rand -hex 32)"
```

```yaml
router:
  callerAuth:
    secretName: caller-auth
```

The chart mounts the key `secret` of the Secret at `/etc/llm-d/caller-auth/secret` in the EPP and, with `router.coordinator.enabled`, in the Coordinator. It sets `gateway.auth_secret_file` in the Coordinator config and `requestHandler.trustedCallerAuth.secretFile` in the built-in EPP configs. The value cannot be combined with `router.epp.bodyFieldsSanitizationPolicy: trustCaller`. The Coordinator signs each call, and the EPP keeps the fields only on a signed call. On a call without a valid signature, the EPP removes the fields under the default `strip` policy, and the response is still `200`. With `router.epp.bodyFieldsSanitizationPolicy: reject`, the EPP returns `400` when such a call carries the fields. With `router.epp.pluginsConfig` or `router.epp.pluginsCustomConfig`, set `requestHandler.trustedCallerAuth.secretFile: /etc/llm-d/caller-auth/secret` in that config.

The Secret value can hold more than one key, one on each line: the Coordinator signs with the first line, and the EPP accepts each line. The EPP and the Coordinator read the Secret at startup, so restart them after a change of the Secret.

When only the Coordinator can send requests to the gateway or standalone proxy in front of this EPP, set `trustCaller` without a shared secret:

```yaml
router:
  epp:
    bodyFieldsSanitizationPolicy: trustCaller
```

[Caller fields](../../docs/coordinator_architecture.md#caller-fields) describes both modes.

`router.epp.grpcAllowedMethods` and `router.epp.bodyFieldsSanitizationPolicy` apply to the built-in configs, `default-plugins.yaml` and `payload-agnostic.yaml`. With `router.epp.pluginsConfig` or `router.epp.pluginsCustomConfig`, set `requestHandler.grpcAllowedMethods` and `requestHandler.bodyFieldsSanitizationPolicy` in that config. The chart rejects the two values when the selected config is not a built-in config.

#### Restrict access to model server ports

The EPP and the Coordinator check the requests that pass through them. They do not see a call that a client sends to a model server pod directly. A model server serves admin RPCs on its generation port, and it accepts token IDs and KV transfer fields from each caller. A `NetworkPolicy` on the model server pods closes their ports to each peer that has no reason to call them.

The chart does not render this policy, because the peers and the ports differ between clusters. Start from this example and adjust the selectors and the ports:

```yaml
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: model-server-ingress
spec:
  podSelector:
    matchLabels:
      app: my-model-server            # router.modelServers.matchLabels
  policyTypes: ["Ingress"]
  ingress:
  # Inference port and metrics port.
  - from:
    - namespaceSelector:
        matchLabels:
          kubernetes.io/metadata.name: <gateway namespace>
      podSelector:
        matchLabels:
          <gateway data plane pod label>
    - podSelector:
        matchLabels:
          llm-d-router-gateway: <router.fullnameOverride or release>-epp
    ports:
    - port: 50051                     # router.modelServers.targetPorts
      protocol: TCP
    - port: 8000                      # port that the EPP scrapes for metrics
      protocol: TCP
  # All ports between the model server pods, for KV transfer.
  - from:
    - podSelector:
        matchLabels:
          app: my-model-server
```

A `NetworkPolicy` with `policyTypes: ["Ingress"]` closes each port of the selected pods that no rule names. Add a rule for each other peer before you apply the policy:

| **Peer** | **Reason** | **Selector** |
| :--- | :--- | :--- |
| Gateway data plane | Sends the inference requests. The Coordinator sends its encode, prefill and decode calls through the gateway. | The gateway pods. For a load balancer outside the cluster, use `ipBlock` entries with the ranges of the load balancer and of its health checks. |
| EPP | Scrapes metrics on the target port, or on `router.epp.metricsDataSource.port` when it is set. | `llm-d-router-gateway: <router.fullnameOverride or release>-epp` in gateway mode, `llm-d-router-standalone: <router.fullnameOverride or release>-epp` in standalone mode. |
| Standalone proxy | Sends the inference requests. In `sidecar` mode it runs in the EPP pod. | In `service` mode, `llm-d-router-proxy: <router.fullnameOverride or release>-proxy`. |
| Coordinator | Calls the `/render` endpoints of the model server pods when `router.coordinator.renderService.enabled` is `true`. | `llm-d-router-coordinator: <router.fullnameOverride or release>-coordinator`, on `router.coordinator.renderService.targetPort`. |
| Model server pods of another pool | Prefill, decode, and encode pods exchange KV blocks and encoder outputs. A decode pod with a P/D sidecar calls the prefill pods. | The labels of each pool. |
| Monitoring | Scrapes the model server metrics. | The Prometheus pods or their namespace. |

A `NetworkPolicy` takes effect only when the network plugin of the cluster enforces it. [Restrict access to the sidecar port](../../docs/disaggregation.md#restrict-access-to-the-sidecar-port) has a policy for the P/D sidecar port.

---

### 3. InferencePool & InferenceObjectives Configuration

Settings for managing the `InferencePool` Kubernetes resource and optional `InferenceObjective` priority routing rules.

> [!IMPORTANT]
> `inferenceObjectives` can only be configured when `inferencePool.create` is `true`. Creating `InferenceObjectives` without creating an `InferencePool` is not supported and will trigger a chart validation error.

#### InferencePool & InferenceObjectives Parameters

| **Parameter Name** | **Description** | **Default** |
| :--- | :--- | :--- |
| `router.inferencePool.create` | Whether to create the `InferencePool` resource. Set to `false` in standalone mode for Service-backed routing. | `true` |
| `router.inferencePool.failureMode` | EPP failure mode when external processing fails (configured on the pool). Options: `[FailOpen, FailClose]`. | `FailOpen` |
| `router.inferenceObjectives` | List of names and priorities to create optional `InferenceObjective` resources. | `[]` |

#### Complete InferencePool & InferenceObjectives Example

```yaml
router:
  inferencePool:
    # Enable or disable InferencePool resource creation (false in standalone service-backed mode)
    create: true
    # If EPP fails to process the request, route anyway (FailOpen) or fail the request (FailClose)
    failureMode: FailClose
  
  # Optional: Define InferenceObjective(s) for this InferencePool
  inferenceObjectives:
    - name: high-priority
      priority: 100
    - name: background-batch
      priority: 10
```

---

### 4. Monitoring & Tracing Configuration

Configures metrics scraping via Prometheus (compatible with Google Managed Prometheus or standard Prometheus Operator) and OpenTelemetry distributed tracing endpoints.

#### Monitoring & Tracing Parameters

| **Parameter Name** | **Description** | **Default** |
| :--- | :--- | :--- |
| `router.metricsPort` | Port used by the EPP metrics endpoint, container port, and Service. An explicit `router.epp.flags.metrics-port` takes precedence. | `9090` |
| `router.monitoring.provider.name` | Metrics provider. Options: `[gmp, prometheusoperator]`. | `prometheusoperator` |
| `router.monitoring.provider.gmp.autopilot` | Set to `true` if deploying GMP on GKE Autopilot. | `false` |
| `router.tracing.enabled` | Enable OpenTelemetry tracing for EPP. | `false` |
| `router.tracing.otelExporterEndpoint` | OTLP gRPC collector endpoint. | `http://localhost:4317` |
| `router.tracing.sampling.sampler` | Trace sampler type. | `parentbased_traceidratio` |
| `router.tracing.sampling.samplerArg` | Sampler argument (e.g., sampling ratio `"0.1"`). | `"0.1"` |

With `prometheusoperator`, the ServiceMonitor takes the scrape `job` from the EPP Services'
`app.kubernetes.io/name` label, `<release>-epp`. All EPP replicas of a release share that job,
including the per-replica Services of GKE preferred backends; the `service` and `instance`
labels tell the replicas apart.

When tracing is enabled, EPP request-associated spans carry `llm_d.epp.fairness.id` and
`llm_d.epp.fairness.source` together. The value is the fairness identity the EPP resolved
for the request, and the source records which branch resolved it: `header` for the
`x-llm-d-inference-fairness-id` header or its deprecated alias
`x-gateway-inference-fairness-id`, `derived_root` when the agent-lineage plugin derives a
program root, `agent_identity` when the agent-identity plugin supplies the client's session
identifier, `tenant_key` when a RequestHeaderProcessor produces the tenant through `TenantKey`
(for example qos-contract from its team header), or `default` for the `default-flow` sentinel. Source
`header` identifies the resolution branch, not producer authentication. Requests that fail
before the identity resolves keep the value set at ingress: the fairness header value, or
`default-flow` with source `default` when the header is absent, even if the agent-identity
plugin would have supplied one. Span values are not subject to the `fairness_id`
metric-label cardinality cap. On sampled traces the EPP also hands the pair to the P/D
sidecar, so sidecar spans carry it too; see
[Sidecar Tracing](../../docs/disaggregation.md#sidecar-tracing).

The `request_orchestration` span also records the admission decision. Admission runs from the
admission controller (Flow Control when enabled) through endpoint candidate lookup, screening
and the Admitter plugins. `llm_d.epp.admission.decision` is `admitted` or `rejected`, absent when
the request failed before admission, and not changed by a later scheduling failure or eviction.
A rejection adds `llm_d.epp.admission.reason`: the `x-llm-d-request-dropped-reason` value, such
as `rejected-ttl-expired`, or the EPP error code when none is set. An Admitter plugin that denies
without an error code is recorded as `admitter:` plus its plugin type. When Flow Control dispatched
the request, `llm_d.epp.admission.queue_duration_ms` holds the time behind the
`x-llm-d-flow-queue-duration-ms` response header, in fractional milliseconds.

#### Complete Monitoring & Tracing Example

```yaml
router:
  monitoring:
    interval: "10s"
    provider:
      name: "gmp" # Use Google Managed Prometheus (GMP)
      gmp:
        autopilot: true # Enable if running on GKE Autopilot
    prometheus:
      enabled: true
      auth:
        enabled: true # Requires token authorization to scrape metrics on port 9090
  tracing:
    enabled: true
    otelExporterEndpoint: "http://otel-collector.monitoring.svc.cluster.local:4317"
    sampling:
      sampler: "parentbased_traceidratio"
      samplerArg: "0.1" # Sample 10% of requests
```

---

### 5. Sidecar Tokenizer Configuration (`router.tokenizer.*`)

Runs a tokenizer sidecar that EPP queries to tokenize incoming requests, enabling precise, token-count-aware routing policies (e.g., precise prefix-cache matching).

The sidecar runs vLLM's `vllm launch render <modelName>` (Python) or `vllm-rs render <modelName>` (Rust) and exposes `/v1/completions/render` and `/v1/chat/completions/render` over loopback HTTP. Wire EPP to it via `router.epp.pluginsCustomConfig` with `type: token-producer` and `vllm:`.

#### Tokenizer Sidecar Parameters

| **Parameter Name** | **Description** | **Default** |
| :--- | :--- | :--- |
| `router.tokenizer.enabled` | Enable the vLLM `/render` tokenizer sidecar in the EPP deployment. | `false` |
| `router.tokenizer.flavor` | Renderer backend: `"python"` runs `vllm launch render`; `"rust"` runs `vllm-rs render` (requires an image containing `vllm-rs`). | `"python"` |
| `router.tokenizer.modelName` | **REQUIRED** when enabled. Model name passed as the first positional arg to the sidecar's render command. | `""` |
| `router.tokenizer.image.registry` | Tokenizer container image registry. | `docker.io` |
| `router.tokenizer.image.repository` | Tokenizer container image repository. | `vllm/vllm-openai-cpu` |
| `router.tokenizer.image.tag` | Tokenizer container image tag. Ignored when `digest` is set. | `v0.31.0` |
| `router.tokenizer.image.digest` | Pins the tokenizer image by digest; same rules as `router.epp.image.digest`. | `""` |
| `router.tokenizer.image.pullPolicy` | Tokenizer container image pull policy. | `IfNotPresent` |
| `router.tokenizer.port` | Container port the sidecar listens on. | `8000` |
| `router.tokenizer.command` | Override container command. Empty renders `["vllm", "launch", "render"]` for `"python"` flavor or `["vllm-rs", "render"]` for `"rust"` flavor. | `[]` |
| `router.tokenizer.args` | Override container args. Empty renders `["<modelName>", "--port=<port>"]`. | `[]` |
| `router.tokenizer.extraArgs` | Extra args appended to the tokenizer container after the default or overridden args. | `[]` |
| `router.tokenizer.initContainers` | Pod-level init containers rendered when the tokenizer is enabled. | `[]` |
| `router.tokenizer.env` | Extra environment variables (e.g., HuggingFace token). | `[HF_TOKEN]` |
| `router.tokenizer.resources` | Tokenizer container resource requests and limits. | `requests.cpu: "4"`, `requests.memory: 8Gi` |
| `router.tokenizer.volumeMounts` | Extra volume mounts for the tokenizer container. | `[]` |
| `router.tokenizer.volumes` | Pod-level volumes rendered alongside `model-cache` when the tokenizer is enabled. | `[]` |
| `router.tokenizer.readinessProbe` | Readiness probe spec. | `httpGet /health on the render-http named port` |

#### Complete Tokenizer Render Sidecar Example

```yaml
router:
  epp:
    volumes:
      - name: model-cache-volume
        persistentVolumeClaim:
          claimName: pvc-model-cache
  tokenizer:
    enabled: true
    modelName: "Qwen/Qwen3-32B"
    image:
      registry: docker.io
      repository: vllm/vllm-openai-cpu
      tag: v0.31.0
    env:
      - name: HF_TOKEN
        valueFrom:
          secretKeyRef:
            name: my-hf-token-secret
            key: token
      - name: HF_HOME
          value: /models
    resources:
      requests:
        cpu: "4"
        memory: 8Gi
      limits:
        memory: 16Gi
    volumeMounts:
      # If pre-loading models from an external volume:
      - mountPath: /models
        name: model-cache-volume
```

---

### 6. Latency Predictor Configuration (`router.latencyPredictor.*`)

Runs a latency training server and one or more prediction servers that feed a latency scorer plugin, allowing EPP to route traffic based on real-time predicted latencies. EPP posts training samples to the training server and fetches predictions from the prediction servers; the prediction servers pull refreshed models from the training server over HTTP.

`router.latencyPredictor.mode` selects where the servers run:

*   `sidecar`: the training server and `predictionServers.count` prediction containers run inside the EPP pod and EPP reaches them over loopback.
*   `service`: the training server runs as a single-replica Deployment and the prediction servers as a Deployment with `predictionServers.count` replicas. Each Deployment has one ClusterIP Service, so all prediction replicas share a single Service. EPP reaches them through the two Service FQDNs, so the prediction pods scale independently of the EPP pod and the Service spreads EPP connections across them.

#### Latency Predictor Parameters

| **Parameter Name** | **Description** | **Default** |
| :--- | :--- | :--- |
| `router.latencyPredictor.enabled` | Enable latency-based routing (requires extra Borg/training setup). | `false` |
| `router.latencyPredictor.mode` | `sidecar` runs the servers in the EPP pod; `service` runs them as their own Deployments and Services. | `sidecar` |
| `router.latencyPredictor.podSecurityContext` | Pod-level `securityContext` for the training and prediction pods in `service` mode. | `{}` |
| `router.latencyPredictor.affinity` | Affinity for the training and prediction pods in `service` mode. Empty uses `router.epp.affinity`. | `{}` |
| `router.latencyPredictor.tolerations` | Tolerations for the training and prediction pods in `service` mode. Empty uses `router.epp.tolerations`. | `[]` |
| `router.latencyPredictor.trainingServer.image` | Latency training server image configuration (`registry`, `repository`, `tag`, `digest`, `pullPolicy`). `digest` follows the same rules as `router.epp.image.digest`. | |
| `router.latencyPredictor.predictionServers.image` | Latency prediction server image configuration (`registry`, `repository`, `tag`, `digest`, `pullPolicy`). `digest` follows the same rules as `router.epp.image.digest`. | |
| `router.latencyPredictor.predictionServers.count` | Number of prediction servers: containers in the EPP pod in `sidecar` mode, pods in `service` mode. | `1` |
| `router.latencyPredictor.trainingServer.securityContext` | Container-level `securityContext` for the training server container. | `{}` |
| `router.latencyPredictor.predictionServers.securityContext` | Container-level `securityContext` for each prediction server container. | `{}` |
| `router.latencyPredictor.trainingServer.command` | Training server container command. Empty uses the image default. | `[]` |
| `router.latencyPredictor.trainingServer.args` | Training server container arguments. Empty uses the image default. | `[]` |
| `router.latencyPredictor.predictionServers.command` | Prediction server container command. | `["uvicorn"]` |
| `router.latencyPredictor.predictionServers.args` | Prediction server container arguments. `$(PREDICT_PORT)` expands to the port of each replica. | `["prediction.prediction_server:app", "--host", "0.0.0.0", "--port", "$(PREDICT_PORT)", "--workers", "$(UVICORN_WORKERS)"]` |
| `router.latencyPredictor.eppEnv` | EPP tuning variables for Latency Predictor. | |

#### Complete Latency Predictor Example

```yaml
router:
  latencyPredictor:
    enabled: true
    trainingServer:
      image:
        registry: ghcr.io/llm-d
        repository: llm-d-latency-predictor-training-server
        tag: "1.1.0"
    predictionServers:
      image:
        registry: ghcr.io/llm-d
        repository: llm-d-latency-predictor-prediction-server
        tag: "1.1.0"
    eppEnv:
      LATENCY_MAX_SAMPLE_SIZE: "20000"
      LATENCY_MAX_CONCURRENT_DISPATCHES: "48"
      LATENCY_COALESCE_WINDOW_MS: "2"
```

Images with a different uvicorn module path need `args`. For the Gateway API Inference Extension `v1.5.0` prediction server:

```yaml
router:
  latencyPredictor:
    predictionServers:
      args: ["prediction_server:app", "--host", "0.0.0.0", "--port", "$(PREDICT_PORT)", "--workers", "$(UVICORN_WORKERS)"]
```

#### Latency Predictor as Separate Services

```bash
helm install vllm-qwen3-32b ./config/charts/llm-d-router-gateway \
  --set router.modelServers.matchLabels.app=vllm-qwen3-32b \
  --set router.latencyPredictor.enabled=true \
  --set router.latencyPredictor.mode=service \
  --set router.latencyPredictor.predictionServers.count=3
```

---

### 7. RBAC

The EPP caches pods, InferencePools, InferenceObjectives and InferenceModelRewrites, and holds its leader-election lease, in the release namespace only, so those permissions are namespaced `Role`s. Objects rendered by the charts, with names in Kind order (one name applies to both objects). `<name>` is `<release[:40]>-epp`, the release name truncated to 40 characters plus `-epp`; `<release>` is the full release name, or `router.fullnameOverride` when it is set in the standalone chart; `<ns>` is the release namespace.

| Name | Kind | Rendered when | Grants |
|---|---|---|---|
| `<name>-sa` | Role, RoleBinding | always | `pods` get/list/watch |
| `<name>-non-sa` | Role, RoleBinding | gateway chart always; standalone chart unless `router.inferencePool.create=false` | `inferencepools`, `inferenceobjectives`, `inferencemodelrewrites` get/list/watch |
| `<name>-leader-election`, `<name>-leader-election-binding` | Role, RoleBinding | `router.epp.haMode=leader-elected`. No other mode renders them: `router.epp.haMode` owns `ha-enable-leader-election`, and a value of the flag that contradicts the mode fails the render | `leases` (all verbs), `events` create/patch |
| `<release>-<ns>-epp` (if either is over 40 characters: `<release[:40]>-<ns[:40]>-<8-char hash>-epp`) | ClusterRole, ClusterRoleBinding | `router.monitoring.prometheus.auth.enabled` is true (the default) | `tokenreviews` and `subjectaccessreviews` create; `/metrics` get only when `router.monitoring.prometheus.enabled=true` and `router.monitoring.provider.name=prometheusoperator` |
| `<ns>-<release>-metrics-reader`, `<ns>-<release>-metrics-reader-role-binding` | ClusterRole, ClusterRoleBinding | `router.monitoring.prometheus.enabled`, `router.monitoring.prometheus.auth.enabled` and `router.monitoring.provider.name=gmp` (gateway chart also needs `provider.name=gke`) | `/metrics` get (GMP) |
| `<release>-metrics-reader-secret-read`, `gmp-system:collector:<ns>-<release>-metrics-reader-secret-read` (`gke-gmp-system:` prefix when `router.monitoring.provider.gmp.autopilot=true`) | Role, RoleBinding | `router.monitoring.prometheus.enabled`, `router.monitoring.prometheus.auth.enabled` and `router.monitoring.provider.name=gmp` (gateway chart also needs `provider.name=gke`) | one named Secret get/list/watch, bound to the GMP `collector` ServiceAccount |

Chart defaults render the ClusterRole above (`prometheus.auth.enabled` defaults to true), so a default install needs cluster-scoped permissions. Metrics authentication needs a ClusterRole: `TokenReview` and `SubjectAccessReview` are cluster-scoped, as is the `/metrics` non-resource URL, and a `Role` cannot grant them (see [Kubernetes RBAC](https://kubernetes.io/docs/reference/access-authn-authz/rbac/)).

**Namespace-only install:** set `router.monitoring.prometheus.auth.enabled=false`. The chart then renders no ClusterRole or ClusterRoleBinding and passes `--metrics-endpoint-auth=false`. Metrics are served unauthenticated, so restrict access with a NetworkPolicy. Prometheus Operator can still scrape through the ServiceMonitor; GMP PodMonitoring needs the authenticated path.

---

## Deployment Mode Specific Configurations

Depending on your target deployment architecture (Gateway Mode vs Standalone Mode), utilize the following specific configurations.

---

### Gateway Mode Configuration

Configures routing policies, target Gateway interfaces, and priority objectives exclusive to the Gateway implementation chart (`llm-d-router-gateway`).

#### Gateway-Specific Parameters

| **Parameter Name** | **Description** | **Default** |
| :--- | :--- | :--- |
| `provider.name` | Name of Gateway implementation. Options: `[none, gke, istio]`. | `none` |
| `provider.istio.destinationRule.host` | Custom host value for Istio DestinationRule. | `""` |
| `provider.istio.destinationRule.trafficPolicy.connectionPool` | Connection pool settings for Istio DestinationRule. | `{}` |
| `provider.gke.backendTimeoutSec` | `timeoutSec` of the `GCPBackendPolicy`. Raise it above the longest time EPP can hold a request in its flow-control queue. | `300` |
| `provider.gke.preferredBackends.enabled` | Superseded by `router.epp.haMode=gke-preferred-backends`, which selects the mode. A `true` value fails the render, including under that mode; `false` stays accepted, because `helm upgrade --reuse-values` carries it forward. | `false` |
| `provider.gke.preferredBackends.preferredReplicas` | Replica count for primary active pod ordinals pinned to PREFERRED tier. | `1` |
| `provider.gke.preferredBackends.defaultReplicas` | Replica count for standby backup pod ordinals pinned to DEFAULT tier. | `1` |
| `provider.gke.preferredBackends.balancingMode` | Load balancing calculation mode (`RATE`, `UTILIZATION`, `CONNECTION`). | `RATE` |
| `provider.gke.preferredBackends.maxRatePerEndpoint` | Maximum requests per second per pod instance before spilling over. | `100` |
| `provider.gke.preferredBackends.capacityScalerPercent` | Effective capacity ceiling percentage (`0` to `100`). | `100` |
| `httpRoute.create` | Deploy an `HTTPRoute` resource as part of the gateway chart. | `false` |
| `httpRoute.inferenceGatewayName` | Target Gateway name for the `HTTPRoute`. | `inference-gateway` |
| `httpRoute.inferenceGatewayNamespace` | Target Gateway namespace for the `HTTPRoute`. | `""` |
| `httpRoute.requestTimeout` | Request timeout for the `HTTPRoute` (Istio/non-GKE only). | `300s` |

#### Complete Gateway Example

```yaml
router:
  epp:
    haMode: gke-preferred-backends # Selects the hot-standby mode
provider:
  name: gke # Use GKE gateway implementation
  gke:
    preferredBackends:
      preferredReplicas: 1
      defaultReplicas: 1
      balancingMode: RATE
      maxRatePerEndpoint: 100
      capacityScalerPercent: 100
  
httpRoute:
  create: true
  inferenceGatewayName: "my-company-gateway"
  inferenceGatewayNamespace: "gateway-infra"
  requestTimeout: "120s"
```

---

### Standalone Mode Configuration

Configures EPP to run with a proxy (Envoy proxy or Agentgateway proxy) that intercepts and routes client traffic directly to model servers (exclusive to `llm-d-router-standalone`). The proxy runs as a sidecar in the EPP pod by default, or as a separate horizontally scalable service when `router.proxy.mode=service`.

#### Proxy Sidecar Parameters

| **Parameter Name** | **Description** | **Default** |
| :--- | :--- | :--- |
| `router.proxy.enabled` | Enable the proxy (Envoy or Agentgateway) in front of EPP (`routerlib` defaults to `false`). | `true` |
| `router.proxy.proxyType` | Type of proxy. Options: `[envoy, agentgateway]`. | `envoy` |
| `router.proxy.mode` | Proxy deployment mode. `sidecar` runs the proxy in the EPP pod; `service` runs it as its own horizontally scalable Deployment and Service reaching EPP over the EPP Service. | `sidecar` |
| `router.proxy.replicas` | Replica count for the proxy Deployment when `mode=service`. Ignored when `router.proxy.autoscaling.enabled` is `true`. | `2` |
| `router.proxy.terminationGracePeriodSeconds` | Grace period (seconds) before SIGKILL on the proxy pod. Applies in service mode only: in sidecar mode the proxy shares the EPP pod, so `router.epp.terminationGracePeriodSeconds` controls the grace period for both containers. | `70` |
| `router.proxy.gracefulDrain.enabled` | Opt in to waiting for active inference requests during standalone Envoy proxy shutdown in service mode. See [Standalone Envoy Proxy Graceful Drain](../../docs/operations.md#standalone-envoy-proxy-graceful-drain). | `false` |
| `router.proxy.deploymentStrategy` | Overrides the proxy Deployment's `spec.strategy` when `mode=service`. Unset leaves the Kubernetes default (`RollingUpdate` with 25% `maxUnavailable`, which can drop serving proxies before their replacements are Ready). Ignored in sidecar mode, where `router.epp.deploymentStrategy` governs the shared pod. | `null` |
| `router.proxy.minReadySeconds` | `spec.minReadySeconds` for the proxy Deployment when `mode=service`. Accepts whole numbers from `0` to `599`. Ignored in sidecar mode. | `null` |
| `router.proxy.nodeSelector` | Node selector for the proxy Deployment when `mode=service`. In sidecar mode the proxy shares the EPP pod. | `{}` |
| `router.proxy.affinity` | Affinity rules for the proxy Deployment when `mode=service`. | `{}` |
| `router.proxy.tolerations` | Tolerations for the proxy Deployment when `mode=service`. | `[]` |
| `router.proxy.topologySpreadConstraints` | Topology spread constraints for the proxy Deployment when `mode=service`. Each entry needs a `labelSelector` matching `llm-d-router-proxy: <release>-proxy`. | `[]` |
| `router.proxy.priorityClassName` | PriorityClass for the proxy Deployment when `mode=service`. | `""` |
| `router.proxy.podLabels` | Extra labels added to the proxy pod template when `mode=service`. | `{}` |
| `router.proxy.podAnnotations` | Annotations added to the proxy pod template when `mode=service`. | `{}` |
| `router.proxy.podSecurityContext` | Pod-level `securityContext` for the proxy Deployment when `mode=service`. | `{}` |
| `router.proxy.podDisruptionBudget` | PodDisruptionBudget for the service-mode proxy Deployment: `{enabled, minAvailable | maxUnavailable}`. Ignored in sidecar mode (the EPP budget governs the shared pod). Same single-replica rule as `router.epp.podDisruptionBudget`. | `{}` |
| `router.proxy.lifecycle` | Container lifecycle for the proxy container, rendered verbatim in both sidecar and service mode. Unset or null keeps the default preStop sleep of 5 seconds on Kubernetes >= 1.30. An empty map (`{}`) disables the hook. Allow time for custom preStop hooks in both the Pod and liveness probe grace periods. | `null` |
| `router.proxy.autoscaling.enabled` | Enable Horizontal Pod Autoscaler (HPA v2) for the proxy Deployment when `mode=service`. See [Standalone Proxy Autoscaling (Service Mode)](../../docs/operations.md#standalone-proxy-autoscaling-service-mode). | `false` |
| `router.proxy.autoscaling.minReplicas` | Minimum number of proxy replicas for the HPA. | `1` |
| `router.proxy.autoscaling.maxReplicas` | Maximum number of proxy replicas for the HPA. Must be greater than or equal to `minReplicas`. | `5` |
| `router.proxy.autoscaling.targetCPUUtilizationPercentage` | Target average CPU utilization percentage across proxy pods (1-100). | `80` |
| `router.proxy.autoscaling.targetMemoryUtilizationPercentage` | Target average memory utilization percentage across proxy pods (1-100). | `""` |
| `router.proxy.autoscaling.behavior` | Scaling behavior policies for proxy HPA scale-up and scale-down. | `{}` |
| `router.proxy.autoscaling.metrics` | Custom HPA v2 metrics override for the proxy; replaces auto-generated CPU and memory metrics. Target percentage fields remain range-validated if defined. | `[]` |
| `router.proxy.failOpen` | Whether the proxy passes traffic through (fail-open) when EPP is unreachable. Requests EPP did not schedule are load-balanced across the model servers through a headless Service (`<release>-epp-model-servers`) selecting `router.modelServers.matchLabels` on the first `router.modelServers.targetPorts` entry, without endpoint picking. Applies to `proxyType=envoy` only; Agentgateway exposes no fail-open setting and rejects requests (fails closed) when EPP is unreachable. | `true` |
| `router.proxy.extProcMessageTimeout` | Envoy `ext_proc` `message_timeout`: how long Envoy waits for each EPP response. Raise it above the longest time EPP can hold a request in its flow-control queue. Applies to `proxyType=envoy` only. | `1000s` |
| `router.proxy.upstreamIdleTimeout` | How long Envoy keeps an idle connection to a model server. Keep it below the model server's HTTP keep-alive: when the server closes first, a request sent on the connection as it closes fails with a 503. Empty uses Envoy's default (1h). Applies to `proxyType=envoy` only. | `""` |
| `router.proxy.preserveExternalRequestId` | Keep the `x-request-id` that a client sends, unchanged, so that EPP and the model servers log the client's ID. Otherwise Envoy replaces it: it sets `use_remote_address` and configures no internal addresses, so it treats every client as external. Applies to `proxyType=envoy` only. | `false` |
| `router.proxy.extraRoutes` | Envoy routes matched before the default route, rendered verbatim. Envoy sends a route's requests to EPP unless the route disables the `envoy.filters.http.ext_proc` filter. Applies to `proxyType=envoy` only. | `[]` |
| `router.proxy.priorityRouting.enabled` | Superseded by `router.epp.haMode=priority-routing`, which selects the mode. A `true` value fails the render, including under that mode; `false` stays accepted, because `helm upgrade --reuse-values` carries it forward. See [Priority Routing](../../docs/operations.md#priority-routing-standalone-service-mode). | `false` |
| `router.proxy.priorityRouting.primaryReplicas` | Number of active EPP pod ordinals in Priority 0 under `router.epp.haMode=priority-routing`. | `1` |
| `router.proxy.priorityRouting.standbyReplicas` | Number of Priority 1 EPP pods. Envoy uses one ClusterIP Service per standby ordinal. | `1` |
| `router.proxy.priorityRouting.connectTimeout` | Connection timeout for the `ext_proc` cluster under `router.epp.haMode=priority-routing`. | `"0.250s"` |
| `router.proxy.priorityRouting.dnsRefreshRate` | DNS refresh interval for primary pod names and standby Service names. | `"5s"` |
| `router.proxy.priorityRouting.healthyPanicThreshold` | Panic threshold percentage during primary ejection. Ignored when `router.proxy.failOpen` is `true`, where the `ext_proc` cluster never enters panic mode. | `10.0` |
| `router.proxy.dnsRefreshRate` | DNS refresh interval for discovering all-active EPP pods when `mode=service`. | `"1s"` |
| `router.proxy.healthCheckInterval` | Active gRPC health check probe interval for the Envoy `ext_proc` cluster. | `"5s"` |
| `router.proxy.healthCheckTimeout` | Active gRPC health check probe timeout for the Envoy `ext_proc` cluster. | `"2s"` |
| `router.proxy.healthCheckUnhealthyThreshold` | Failed probes required before Envoy marks an EPP endpoint unhealthy. | `2` |
| `router.proxy.healthCheckHealthyThreshold` | Passing probes required before Envoy marks an EPP endpoint healthy. | `1` |
| `router.proxy.healthCheckNoTrafficInterval` | Probe interval while the `ext_proc` cluster has not carried traffic (such as after an EPP pod starts). Empty uses `healthCheckInterval`. | `"1s"` |
| `router.proxy.healthCheckUnhealthyInterval` | Envoy probe interval for unhealthy EPP endpoints after the `ext_proc` cluster has carried traffic. Empty uses `healthCheckInterval`. | `""` |
| `router.proxy.tracing.enabled` | Enable OpenTelemetry tracing in Envoy. Envoy creates a span per request on the main listener and propagates the trace context on the ext_proc gRPC stream to EPP, so EPP spans (`router.tracing.enabled`) join the request trace. Applies to `proxyType=envoy` only. | `false` |
| `router.proxy.tracing.collectorEndpoint` | OTLP gRPC collector endpoint (`host:port`, scheme optional, port defaults to `4317`) for Envoy spans. Falls back to `router.tracing.otelExporterEndpoint` when empty. | `""` |
| `router.proxy.tracing.serviceName` | `service.name` reported on Envoy spans. | `envoy-proxy` |
| `router.proxy.tracing.samplingPercentage` | Percentage of requests without an incoming sampling decision that Envoy traces (`random_sampling`). | `10` |
| `router.proxy.name` | Name of the sidecar container. | `""` |
| `router.proxy.image` | Sidecar container image, as a full reference. To pin by digest, write `repository@sha256:...` without a tag. | `""` |
| `router.proxy.imagePullPolicy` | Sidecar container image pull policy. | `IfNotPresent` |
| `router.proxy.command` | Sidecar container command. | `""` |
| `router.proxy.args` | Sidecar container arguments. | `[]` |
| `router.proxy.env` | Sidecar container environment variables. | `[]` |
| `router.proxy.ports` | Sidecar container ports. | `[]` |
| `router.proxy.livenessProbe` | Liveness probe in sidecar and service modes. Omit or set to `null` to use the preset's probe. Supply a complete Kubernetes probe to replace it, or `{}` to disable it. To change only the restart grace period, set `router.proxy.presets.envoy.livenessProbe.terminationGracePeriodSeconds`. If your Envoy configuration removes the health check listener, override or disable this probe and update `router.proxy.readinessProbe` as well. | Envoy uses HTTP GET `/ready` on port `19001` every 10s after a 10s initial delay, with a 2s timeout. Three consecutive failures trigger a restart with a 10s termination grace period, including preStop. Normal Pod termination uses the Pod grace period. Agentgateway has no default liveness probe. |
| `router.proxy.readinessProbe` | Sidecar container readiness probe. | `{}` |
| `router.proxy.resources` | Sidecar container resource requests and limits. | `{}` |
| `router.proxy.volumeMounts` | Sidecar container volume mounts. | `[]` |
| `router.proxy.volumes` | Sidecar container volumes. | `[]` |
| `router.proxy.configMapData` | Key-value pairs to include in a ConfigMap created for the sidecar. | `{}` |
#### Complete Standalone Example with Agentgateway Proxy

To deploy EPP in standalone mode with an Agentgateway sidecar routing traffic directly to model servers matching the label `app=my-model-service` (bypassing `InferencePool` creation):

```yaml
router:
  inferencePool:
    create: false # Disable InferencePool creation

  modelServers:
    matchLabels:
      app: "my-model-service"
    targetPorts:
      - number: 8000

  proxy:
    enabled: true
    proxyType: agentgateway
    resources:
      requests:
        cpu: "2"
        memory: 4Gi
      limits:
        memory: 8Gi
```

#### Coordinator for Disaggregated Serving (`router.coordinator.*`)

`router.coordinator.enabled: true` deploys the [coordinator](../../cmd/coordinator). This section describes the standalone chart; [Coordinator behind a Gateway](#coordinator-behind-a-gateway) describes the differences of the gateway chart. The coordinator splits each client request into calls (for example prefill, then decode with the prefill's KV transfer parameters) and sends every call back through the proxy, which picks the call's endpoint with the EPP. The proxy then has two listeners:

- `vllm` (8081), for clients: every request goes to the coordinator, without EPP. `router.proxy.extraRoutes` stay on this listener, without their `ext_proc` settings. An extra route cannot send to `original_destination_cluster`, because no EPP picks its destination.
- `gateway` (`router.coordinator.gatewayPort`), for the coordinator's calls: `ext_proc` against the EPP of the release, or against the EPP of the call's role; see [Roles and the EPP config](#roles-and-the-epp-config). The proxy Service gets a port named `gateway`, and the coordinator's `gateway.address` defaults to it.

The coordinator requires `router.proxy.enabled=true`, `proxyType=envoy`, `mode=service` and `failOpen=false`: a call that skipped EPP would reach a model server without its scheduling profile. The chart renders a Deployment, a ConfigMap and a headless Service named `<release>-coordinator`; the proxy resolves the Ready coordinator pods through that Service. The coordinator pods do not call the Kubernetes API and run without a ServiceAccount token unless `serviceAccountName` is set.

The EPP must keep the body fields that the coordinator writes, as [EPP behind a Coordinator](#epp-behind-a-coordinator) describes. The chart fails to render when the EPP drops them. Set `router.callerAuth.secretName`. The `gateway` port is on the proxy Service, so a client in the cluster can send a request to it with a profile header. Use `trustCaller` only when a `NetworkPolicy` or an equal control lets only the coordinator pods reach that port.

| **Parameter Name** | **Description** | **Default** |
| :--- | :--- | :--- |
| `router.coordinator.enabled` | Deploy the coordinator and switch the Envoy proxy to the two listeners above. | `false` |
| `router.coordinator.replicas` | Coordinator replicas. | `2` |
| `router.coordinator.image.registry` / `repository` / `tag` / `digest` / `pullPolicy` | Coordinator image. A digest replaces the tag, as for `router.epp.image`. | `ghcr.io/llm-d` / `llm-d-router-coordinator` / `main` / `""` / `Always` |
| `router.coordinator.port` | Inference listener port; sets `server.listen_addr`. | `8080` |
| `router.coordinator.metricsPort` | Prometheus `/metrics` port; sets `server.metrics_port`. `0` serves no metrics. | `9090` |
| `router.coordinator.secureServing` | Serve the inference listener over TLS; sets `server.secure_serving`. The standalone proxy connects with TLS without verifying the certificate, the probes use HTTPS, and the port of the coordinator is named `https` (`http` without TLS). | `true` in the standalone chart; `false` in the gateway chart, which rejects `true` |
| `router.coordinator.gatewayPort` | Standalone chart: proxy listener for the coordinator's calls, and the `gateway` port of the proxy Service. | `8082` |
| `router.coordinator.eppTopology` | Which EPP takes a call: `single` or `perRole`; see [Roles and the EPP config](#roles-and-the-epp-config). | `single` |
| `router.coordinator.roles.<role>.enabled` | Schedule the role (`encode`, `prefill` or `decode`). The built-in EPP config and the `perRole` topology require `decode`. | `false` for `encode`, `true` for `prefill` and `decode` |
| `router.coordinator.roles.<role>.plugins` | Plugins that the role declares in the built-in EPP config, as `name: {type, parameters}`. A plugin that two roles declare must be equal in both. Set a name to `null` to drop a default. | `endpoint-health-filter`, `queue-scorer` |
| `router.coordinator.roles.<role>.profile` | The scheduling profile of the role: a list of `{pluginRef, weight}` that names filters, scorers and a picker from `plugins` or `router.epp.sharedPlugins`. A list replaces the default one. | `endpoint-health-filter`, `queue-scorer` |
| `router.coordinator.roles.<role>.matchLabels` | `perRole`: labels that select the pods of the role. A key set to `null` drops the default label. | `llm-d.ai/role: <role>` |
| `router.coordinator.roles.<role>.epp` | `perRole`: a map merged over `router.epp` for the EPP of the role, for example `replicas`, `resources` or `pluginsConfig`. Maps merge; lists and scalars are replaced. Rejected in the `single` topology and for a role that is not enabled. | unset |
| `router.coordinator.renderService.enabled` | Render a Service `<release>-render` over the model server pods, for the `render` step of the coordinator. A `render` step without `params.address` gets the address of this Service. Without the Service, the chart rejects such a step. | `false` |
| `router.coordinator.renderService.matchLabels` | Labels added to `router.modelServers.matchLabels` to select the pods that serve the vLLM `/render` endpoints. On a shared key, `router.modelServers.matchLabels` has precedence. Set the role label to the value on your pods when they have a combined role, such as `prefill-decode`. For a pipeline without the prefill role, set it to `decode`, or to `null` to select every pod of `router.modelServers.matchLabels`; an empty map keeps the default. With the built-in EPP config, the chart rejects the label of a role that is not enabled. | `llm-d.ai/role: prefill` |
| `router.coordinator.renderService.port` | Port of the Service. | `8000` |
| `router.coordinator.renderService.targetPort` | HTTP port of the pods. Required when `router.modelServers.protocol` is `grpc`. | first `router.modelServers.targetPorts` entry |
| `router.coordinator.upstreamIdleTimeout` | How long the proxy keeps an idle connection to a coordinator pod. Keep it below the coordinator's `server.read_timeout`. | `25s` |
| `router.coordinator.config` | The coordinator config (`coordinator.yaml`), rendered as YAML; see [config/coordinator/coordinator.yaml](../coordinator/coordinator.yaml). `server.listen_addr`, `server.metrics_port` and `server.secure_serving` are set by the chart; `gateway.address` defaults to this release's proxy, port `gatewayPort`, in the standalone chart and is required in the gateway chart, `gateway.auth_secret_file` defaults to the `router.callerAuth` Secret when one is set, and `params.address` of a `render` step defaults to the render Service when `renderService.enabled` is `true`. | prefill and decode steps over `kv-nixl` |
| `router.coordinator.terminationGracePeriodSeconds` | Grace period before SIGKILL. Must exceed the preStop sleep plus the coordinator's `server.drain_timeout` and `server.shutdown_timeout`. With `frontend.enabled`, the chart checks this and takes the two timeouts only as a whole number of seconds, minutes or hours: `0s`, `30s`, `2m`. | `70` |
| `router.coordinator.lifecycle` | Container lifecycle, rendered verbatim. Unset renders a 15-second preStop sleep on Kubernetes >= 1.30, so the proxy or the Gateway drops a terminating pod before it stops taking requests; `{}` renders none. | `null` |
| `router.coordinator.deploymentStrategy`, `minReadySeconds`, `podDisruptionBudget` | As the `router.proxy.*` settings of the same names. | unset |
| `router.coordinator.serviceAccountName`, `extraArgs`, `env`, `resources`, `nodeSelector`, `affinity`, `tolerations`, `topologySpreadConstraints`, `priorityClassName`, `podLabels`, `podAnnotations`, `podSecurityContext`, `securityContext` | Coordinator pod and container settings. Topology spread constraints select `llm-d-router-coordinator: <release>-coordinator`. | see `values.yaml` |
| `router.coordinator.frontend.enabled` | Run a pod-local engine frontend as a native sidecar of the coordinator (Kubernetes 1.29+). The chart sets `server.loopback` from `frontend.engine`, `port`, `callbackPort` and `maxInflight`, and rejects `server.loopback` in `router.coordinator.config`. | `false` |
| `router.coordinator.frontend.engine` | `vllm` (requires `config.pipeline.worker_protocol: grpc`) or `sglang` (requires `http`, the default, and `config.pipeline.kv_connector: kv-sglang`). | `vllm` |
| `router.coordinator.frontend.port` / `callbackPort` | Ports on `127.0.0.1` of the frontend and of the coordinator's generation callback. They must differ from each other and from `router.coordinator.port` and `metricsPort`. Set the same ports in `frontend.args`. | `8000` / `8001` |
| `router.coordinator.frontend.maxInflight` | Text requests that the frontend of one coordinator pod renders at once. `0` sets no limit. See [Loopback in-flight limit](../../docs/coordinator_architecture.md#loopback-in-flight-limit). | `0` |
| `router.coordinator.frontend.startupProbe`, `livenessProbe` | Probes of the frontend, rendered verbatim. The kubelet cannot reach `127.0.0.1` in the pod with a network probe. The coordinator starts only after `startupProbe` passes. | `{}` |
| `router.coordinator.frontend.*` | Image and container settings of the frontend. `image.registry`, `repository` and `tag` (or `digest`) are required. | see `values.yaml` |

##### Roles and the EPP config

The coordinator sets the `x-llm-d-epp-profile` header to the role of each call: `encode`, `prefill` or `decode`. `router.coordinator.eppTopology` selects which EPP takes the call:

| | `single` | `perRole` |
| :--- | :--- | :--- |
| EPPs | The EPP of the release, `<release>-epp`. It runs the scheduling profile that the header names. | One for each enabled role, `<release>-<role>-epp`. The proxy sends a call to the EPP of the role that the header names. The release has no EPP of its own. |
| Pods | One pool, `router.modelServers.matchLabels`, holds the pods of every role. | The pool of each EPP is `router.modelServers.matchLabels` plus `roles.<role>.matchLabels`. |
| Call without the header | The `decode` profile. | The decode EPP. |

In the two topologies, each profile of the built-in EPP config keeps the pods whose `llm-d.ai/role` label fits its role. In the `perRole` topology, a pod that serves two roles must match the labels of the two pools: change `roles.<role>.matchLabels`, because the default selects one exact `llm-d.ai/role` value.

The built-in decode profile also accepts pods labeled `prefill-decode` or `encode-prefill-decode`, and pods without the label, but the default `perRole` decode pool holds only pods labeled `decode`. Before you switch such a release to `perRole`, label these pods `decode`, or set `llm-d.ai/role: null` in `roles.decode.matchLabels`. The `null` puts every pod that matches `router.modelServers.matchLabels` in the decode pool, and the built-in decode profile then keeps the pods that fit the role.

Each per-role EPP renders as the EPP of a release named `<release>-<role>`, with the `router` values of the release and the `epp` map of the role. The chart cuts the `<release>` part so that this name has 40 characters or fewer. In the standalone chart, the proxy resolves the EPP pods through a headless Service, `<release>-<role>-epp-discovery`. The `perRole` topology requires the role of each `encode` or `prefill` step, also with a custom EPP config. It does not support an `omni-stage` step, `router.proxy.priorityRouting`, `provider.gke.preferredBackends`, `provider.istio.destinationRule.host` or `router.monitoring.prometheus.auth.secretName`. With `router.inferencePool.create=true`, each role has an `InferencePool` named `<release>-<role>`, and each `router.inferenceObjectives` entry renders one `llm-d.ai/v1` `InferenceObjective` whose `poolRefs` name these pools.

A change of the topology on an installed release deletes the EPPs of the old topology and creates the new ones, which interrupts traffic.

The built-in EPP config, `default-plugins.yaml`, has one profile for each role that the EPP schedules, built from `router.coordinator.roles.<role>.plugins` and `profile`. It adds a role filter to each profile and the `header-profile-handler` plugin, which selects the profile of a call. With the `prefill` role, the handler reports the prefill pod on the prefill response (`reportPrefillEndpoint: true`), and with `router.modelServers.type: sglang` also its rank (`reportPrefillRank: true`), for the SGLang gRPC prefill step. With the built-in config, each `encode` or `prefill` step in `config.pipeline.steps` requires its role. The built-in `payload-agnostic.yaml` has no role profiles, and the chart rejects it with the coordinator. Plugins that every role needs, such as a rollout screener, go in `router.epp.sharedPlugins`. The built-in config does not support `router.latencyPredictor.enabled`. A config set in `router.epp.pluginsConfig` or `router.epp.pluginsCustomConfig` replaces the built-in config. In the `perRole` topology, set these keys in `router.coordinator.roles.<role>.epp` to replace the config of one role.

The example schedules prefill by queue depth and decode by prefix cache, then by queue depth. The same values with `eppTopology: perRole` render a prefill EPP and a decode EPP.

```yaml
router:
  callerAuth:
    secretName: caller-auth
  inferencePool:
    create: false
  modelServers:
    matchLabels:
      app: my-model
  proxy:
    enabled: true
    mode: service
    failOpen: false
  coordinator:
    enabled: true
    roles:
      decode:
        plugins:
          prefix-cache-scorer:
            type: prefix-cache-scorer
        profile:
          - pluginRef: endpoint-health-filter
          - pluginRef: prefix-cache-scorer
            weight: 3
          - pluginRef: queue-scorer
            weight: 1
    config:
      pipeline:
        kv_connector: kv-nixl
        steps:
          - type: prefill
          - type: decode
```

##### Coordinator behind a Gateway

In the `llm-d-router-gateway` chart, `router.coordinator.enabled: true` deploys the coordinator behind the Gateway. The coordinator objects, the roles, the EPP config and the caller authentication are the same as in the standalone chart. These parts differ:

- `router.coordinator.config.gateway.address` is required. It is the address of the Gateway, to which the coordinator sends its calls.
- `router.inferencePool.failureMode` must be `FailClose`: a call that skipped EPP would reach a model server without its scheduling profile. With `router.inferencePool.create: false`, the chart cannot check this: set `FailClose` on the `InferencePool` that you create.
- `router.coordinator.secureServing` must be `false`, the default of this chart: a Gateway cannot verify the self-signed certificate of the coordinator. The port of the coordinator Service has `appProtocol: kubernetes.io/h2c`, because gRPC calls need HTTP/2.
- Caller authentication is required, and the chart rejects `trustCaller`: clients and the coordinator share the listener of the Gateway.
- The `<release>-coordinator` Service has a cluster IP.
- `router.coordinator.gatewayPort` and `router.coordinator.upstreamIdleTimeout` have no effect.

With `httpRoute.create: true`, the chart renders these `HTTPRoute` objects, all with the same `httpRoute.headerMatches`. The path matches come from the EPP config of the release, and with `eppTopology: perRole` those of a route to a role pool come from the EPP config of that role:

| `HTTPRoute` | Requests | Backend |
| :--- | :--- | :--- |
| `<release>` | Client requests. | The `<release>-coordinator` Service |
| `<release>-<profile>` | Calls of the coordinator, matched by the `x-llm-d-epp-profile` header. One route for each role, and one for the `profile` of each `omni-stage` step, which must be valid in an object name. | The `InferencePool` of the release. With `eppTopology: perRole`, the pool of the role, and the decode pool for a role that is not enabled. |

Without `httpRoute.create`, create equal routes. With `eppTopology: perRole`, the pool of a role is named `<base>-<role>`: `<base>` is `router.fullnameOverride`, or the release name without it, cut so that the pool name has 40 characters or fewer. With `router.inferencePool.create: false`, create an `InferencePool` with that name for each enabled role. A call whose profile has no route matches the client route and goes back to the coordinator.

In the two charts, an `omni-stage` step adds its path, `/v1/run`, to the built-in EPP config and to the generated routes. With a custom EPP config, add the path to `requestHandler.httpAllowedPaths`.

A client that sets the `x-llm-d-epp-profile` header reaches the EPP without the coordinator. `router.callerAuth.secretName` protects the body fields that the coordinator writes.

With `provider.name: gke`, the chart renders no `HealthCheckPolicy` and no `GCPBackendPolicy` for the coordinator Service. Create them: the coordinator serves its readiness at `/readyz` on `router.coordinator.port`.

```yaml
router:
  callerAuth:
    secretName: caller-auth
  inferencePool:
    failureMode: FailClose
  modelServers:
    matchLabels:
      app: my-model
  coordinator:
    enabled: true
    config:
      gateway:
        address: http://inference-gateway-istio.my-namespace.svc.cluster.local
httpRoute:
  create: true
provider:
  name: istio   # Istio names the Service of a Gateway <gateway>-istio
```

# LLM-D Coordinator

A Go service that orchestrates multi-phase LLM inference pipelines (Encode/Prefill/Decode) across specialized worker pools. It exposes OpenAI-compatible APIs and routes requests through an Inference Gateway to disaggregated vLLM workers.

For the architecture, request lifecycle, EPP integration, and plugin API, see [docs/coordinator_architecture.md](docs/coordinator_architecture.md). For the exact per-stage wire formats, see [docs/communication.md](docs/communication.md).

## Table of Contents

- [LLM-D Coordinator](#llm-d-coordinator)
  - [Quick Start](#quick-start)
  - [Configuration](#configuration)
  - [API Endpoints](#api-endpoints)
  - [Docker](#docker)
  - [Development](#development)
    - [Running Tests](#running-tests)
      - [Unit Tests](#unit-tests)
      - [End-to-End Tests](#end-to-end-tests)

## Quick Start

The coordinator targets live in `Makefile.coord.mk`, which the root `Makefile`
does not include, so pass it explicitly with `-f`:

```bash
# Build
make -f Makefile.coord.mk build

# Run with default config
make -f Makefile.coord.mk run

# Run with custom config
./bin/coordinator --config path/to/config.yaml

# Run tests
make -f Makefile.coord.mk test
```

The listener serves HTTPS on `:8080`. See [TLS](docs/tls.md) for the certificate and cipher suite flags, and for the self-signed certificate the listener uses without `--cert-path`.

## Configuration

Configuration is a YAML file passed via the `--config` flag. See `config/coordinator/coordinator.yaml` for the annotated default, and [Configuring the pipeline](docs/coordinator_architecture.md#configuring-the-pipeline) for the full reference (top-level structure, environment overrides, connector selection, and the built-in steps).

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/v1/chat/completions` | OpenAI Chat Completions API |
| POST | `/v1/completions` | OpenAI Completions API |
| GET | `/healthz` | Health check |
| GET | `/readyz` | Readiness check |

Both completion endpoints support `"stream": true` for Server-Sent Events streaming.

## Docker

```bash
docker build -t coordinator -f Dockerfile.coordinator .
docker run -p 8080:8080 -v $(pwd)/config/coordinator:/config/coordinator coordinator
```

## Development

The coordinator targets live in `Makefile.coord.mk`; pass it with `-f`:

```bash
make -f Makefile.coord.mk build   # Build binary to bin/coordinator
make -f Makefile.coord.mk lint    # Run golangci-lint
make -f Makefile.coord.mk tidy    # Run go mod tidy
make -f Makefile.coord.mk clean   # Remove build artifacts
```

### Running Tests

#### Unit Tests

```bash
make -f Makefile.coord.mk test   # run coordinator unit tests
```

#### End-to-End Tests

```bash
make -f Makefile.coord.mk test-e2e-coordinator
```

This creates a temporary Kind cluster named `e2e-coordinator-tests`, runs the coordinator e2e suite against it, and deletes the cluster on completion.

`test-e2e-coordinator` is the local entry point: it builds the builder, coordinator, and epp images first. CI invokes `test-e2e-coordinator-run` instead, which pulls the published builder image via `image-build-builder` (falling back to a local build if absent), fetches only the simulator via `image-pull`, and expects the coordinator and epp images (or router image with `E2E_GATEWAY=router`) to be already built and loaded into the container daemon. Running `test-e2e-coordinator-run` directly without prebuilt coordinator/epp (or router) images will use stale or missing ones.

**EPP topologies**

The same suite runs against two Endpoint Picker topologies, selected by `E2E_EPP_TOPOLOGY`:

```bash
make -f Makefile.coord.mk test-e2e-coordinator        # single-EPP (default)
make -f Makefile.coord.mk test-e2e-coordinator-3epp   # 3-EPP
```

- **single** (default): one EPP running a profile-per-phase, and one InferencePool spanning the encode, prefill, and decode workers.
- **3epp**: one role-scoped EPP and InferencePool per phase (encode, prefill, decode), with Envoy dispatching each `x-llm-d-epp-profile` request to that role's EPP.

`make -f Makefile.coord.mk test-e2e-coordinator-router` runs the single topology with `E2E_GATEWAY=router`.

**Running the tests in parallel**

The end to end tests run as parallel spec groups. Each process gets its own gateway NodePort and its own namespaces, so the groups do not interfere with each other. One vllm-render deployment is shared by every process and lives in the base namespace. `E2E_NUM_PROCS`, `NAMESPACE`, and `E2E_GATEWAY_PORT` in the variables table control the group count and the per-process names and ports. To run the suite serially:

```bash
E2E_NUM_PROCS=1 make -f Makefile.coord.mk test-e2e-coordinator
```

**Keeping the cluster on failure**

Set `E2E_KEEP_CLUSTER_ON_FAILURE=true` to preserve the cluster when any test fails. This is useful for inspecting pod logs, events, or cluster state after a failure.
```bash
E2E_KEEP_CLUSTER_ON_FAILURE=true make -f Makefile.coord.mk test-e2e-coordinator
```

When set, a successful run still cleans up normally: the cluster is only kept if there is at least one test failure.

**Accessing the cluster after a failure**

E2E tests do not update the host's kubeconfig to point at the `e2e-coordinator-tests` Kind cluster. After a preserved failure, export the kubeconfig manually:

```bash
# Merge into the default kubeconfig ($HOME/.kube/config or $KUBECONFIG)
kind export kubeconfig --name e2e-coordinator-tests

# Or write to a specific file
kind export kubeconfig --name e2e-coordinator-tests --kubeconfig /path/to/kubeconfig
```

Then use it as normal:

```bash
kubectl --context kind-e2e-coordinator-tests get pods
```

**Environment variables**

| Variable | Default | Description |
|---|---|---|
| `E2E_NUM_PROCS` | `5` | Number of spec groups run in parallel. `1` runs the suite serially |
| `E2E_KEEP_CLUSTER_ON_FAILURE` | `false` | Preserve the Kind cluster when the suite fails |
| `E2E_GATEWAY_PORT` | `30080` | Host port mapped to the gateway NodePort of the first process; each further process adds 100 |
| `E2E_PRINT_LOGS` | `false` | Print all pod logs (coordinator, EPPs, the gateway, workers) for every spec, not just on failure |
| `CONTAINER_RUNTIME` | `docker` | Container runtime used to load images into Kind (`docker` or `podman`) |
| `EPP_IMAGE` | `ghcr.io/llm-d/llm-d-router-endpoint-picker:dev` | EPP image loaded into the Kind cluster |
| `VLLM_IMAGE` | output of `make print-vllm-image` | vLLM image loaded into the Kind cluster |
| `VLLM_RENDER_IMAGE` | same as `VLLM_IMAGE` | vLLM render image loaded into the Kind cluster |
| `VLLM_RENDER_PORT` | `8082` | Port the vllm-render service listens on |
| `COORDINATOR_IMAGE` | _(empty)_ | Coordinator image loaded into the Kind cluster |
| `ROUTER_IMAGE` | _(empty)_ | `cmd/router` image loaded into the Kind cluster when `E2E_GATEWAY=router` |
| `MODEL_NAME` | `Qwen/Qwen3-VL-2B-Instruct` | Model name used by the test pools |
| `NAMESPACE` | `e2e-coordinator` in parallel, `default` when `E2E_NUM_PROCS=1` | Base namespace for test resources. By default each spec group gets its own namespace: `<base>-N-M` in parallel runs (process `N`, group `M`), `<base>-M` serially. When `NAMESPACE` is set, the groups share `<base>-N` per process, or `<base>` serially |
| `K8S_CONTEXT` | _(empty)_ | Use an existing cluster context instead of creating a Kind cluster |
| `READY_TIMEOUT` | `10m` | How long to wait for resources to become ready. The shared test helpers in `test/utils` read the same variable with a `3m` default, so an unset value gives the coordinator suite `10m` and helper waits such as namespace deletion `3m` |
| `E2E_EPP_TOPOLOGY` | `single` | EPP topology: `single` (one EPP + one pool) or `3epp` (per-role EPP + pool). `test-e2e-coordinator-3epp` sets `3epp` |
| `E2E_GATEWAY` | `envoy` | Gateway in front of the coordinator and EPP: `envoy`, `agentgateway`, or `router`. `router` deploys one `cmd/router` pod in place of the gateway, the EPP, and the coordinator; `test-e2e-coordinator-router` sets it. `agentgateway` and `router` support only the `single` topology |

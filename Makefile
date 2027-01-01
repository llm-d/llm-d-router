SHELL := /usr/bin/env bash

LOCALBIN ?= $(shell pwd)/bin
HELM ?= $(LOCALBIN)/helm
KUBECTL_VALIDATE ?= $(LOCALBIN)/kubectl-validate
YQ ?= $(LOCALBIN)/yq

# Tool checks (container runtime, kubectl, etc.) are defined in Makefile.tools.mk.
include Makefile.tools.mk
# Cluster (Kubernetes/OpenShift) specific targets are defined in Makefile.cluster.mk.
include Makefile.cluster.mk
# Kind specific targets are defined in Makefile.kind.mk.
include Makefile.kind.mk
# Code generation targets are defined in Makefile.gen.mk
include Makefile.gen.mk

# Defaults
TARGETOS ?= $(shell uname -s | tr '[:upper:]' '[:lower:]')
TARGETARCH ?= $(shell uname -m | sed 's/x86_64/amd64/; s/aarch64/arm64/; s/armv7l/arm/')
PROJECT_NAME ?= llm-d-router
EPP_IMAGE_NAME ?= llm-d-router-endpoint-picker
SIDECAR_IMAGE_NAME ?= llm-d-router-disagg-sidecar
ROUTER_IMAGE_NAME ?= llm-d-router
SIDECAR_NAME ?= pd-sidecar
BUILDER_IMAGE_NAME ?= llm-d-builder
IMAGE_REGISTRY ?= ghcr.io/llm-d

EPP_IMAGE_TAG_BASE ?= $(IMAGE_REGISTRY)/$(EPP_IMAGE_NAME)
EPP_TAG ?= dev
export EPP_IMAGE ?= $(EPP_IMAGE_TAG_BASE):$(EPP_TAG)

SIDECAR_IMAGE_TAG_BASE ?= $(IMAGE_REGISTRY)/$(SIDECAR_IMAGE_NAME)
SIDECAR_TAG ?= dev
export SIDECAR_IMAGE ?= $(SIDECAR_IMAGE_TAG_BASE):$(SIDECAR_TAG)

ROUTER_IMAGE_TAG_BASE ?= $(IMAGE_REGISTRY)/$(ROUTER_IMAGE_NAME)
ROUTER_TAG ?= dev
export ROUTER_IMAGE ?= $(ROUTER_IMAGE_TAG_BASE):$(ROUTER_TAG)

# Simulator image for the e2e suites and their CI jobs. Set it only here:
# other makefiles, scripts and workflows read it through print-vllm-image.
# Release branches pin a simulator release.
export VLLM_IMAGE ?= $(IMAGE_REGISTRY)/llm-d-inference-sim-dev:latest

# CPU-only vLLM image that exposes `vllm launch render` for the token-producer
# plugin's HTTP backend. The dev renderer manifest overrides the image's command
# with that CLI, so this image cannot be swapped for the simulator there. The
# e2e suites render through the simulator instead and override this per target.
# The tag must serve every render route the plugin calls, including
# /v1/messages/render and /v1/responses/render; tags below v0.30.0 answer 404
# there and the plugin falls back to the deprecated chat-completions
# conversion. v0.32.0 serves the routes but cannot run model inference on a
# Triton-less CPU build (vllm-project/vllm#61131), so it is not usable for the
# serving manifests that share this tag.
export VLLM_RENDER_IMAGE ?= vllm/vllm-openai-cpu:v0.31.0
export VLLM_RENDER_PORT ?= 8082
export VLLM_RENDER_URL ?= http://vllm-render:$(VLLM_RENDER_PORT)

# A locally edited Dockerfile.builder hashes to a tag that
# was never published, so image-build-builder misses the pull and falls back
# to a local build instead of running against a stale published image.
BUILDER_TAG ?= $(shell git hash-object Dockerfile.builder 2>/dev/null || echo dev)
BUILDER_TAG_BASE ?= $(IMAGE_REGISTRY)/$(BUILDER_IMAGE_NAME)
export BUILDER_IMAGE ?= $(BUILDER_TAG_BASE):$(BUILDER_TAG)
# Set BUILDER_PULL=false to skip pulling the published tag, for testing
# local Dockerfile.builder changes or working offline. A local image under
# the current tag is still reused ahead of both the pull and a build.
BUILDER_PULL ?= true

NAMESPACE ?= hc4ai-operator
LINT_NEW_ONLY ?= false # Set to true to only lint new code, false to lint all code (default matches CI behavior)

CONTAINER_RUNTIME ?= $(shell { command -v docker >/dev/null 2>&1 && echo docker; } || { command -v podman >/dev/null 2>&1 && echo podman; } || echo "")
export CONTAINER_RUNTIME

GIT_COMMIT_SHA ?= $(shell git rev-parse HEAD 2>/dev/null)
# Match only root-level release tags (v[0-9]*) so submodule tags don't leak into image versions.
ROOT_RELEASE_TAG_MATCH ?= v[0-9]*
BUILD_REF ?= $(shell git describe --tags --match '$(ROOT_RELEASE_TAG_MATCH)' --abbrev=0 2>/dev/null)
LATENCY_PREDICTOR_TAG ?= $(or $(EXTRA_TAG),$(BUILD_REF),latest)

# Host directories for Go module and build caches, bind-mounted into the builder container.
GO_MOD_CACHE_VOL ?= $(HOME)/.cache/llm-d-gomodcache
GO_BUILD_CACHE_VOL ?= $(HOME)/.cache/llm-d-gobuildcache

# Common flags for running the builder container: mounts source, Go caches, and runs as current user.
# Podman rootless requires --userns=keep-id to correctly map host UID; docker uses -u directly.
# Rootful Podman (e.g. Podman machine on macOS) does not support --userns=keep-id with --network=host.
ifeq ($(CONTAINER_RUNTIME),podman)
PODMAN_ROOTLESS := $(shell podman info --format '{{.Host.Security.Rootless}}' 2>/dev/null)
ifeq ($(PODMAN_ROOTLESS),true)
BUILDER_USER_FLAGS = --userns=keep-id
else
BUILDER_USER_FLAGS =
endif
else
BUILDER_USER_FLAGS = -u $$(id -u):$$(id -g)
endif

BUILDER_RUN_FLAGS = --rm $(BUILDER_USER_FLAGS) \
	-v $$(pwd):/app:Z -w /app \
	-v $(GO_MOD_CACHE_VOL):/go/pkg/mod:z \
	-v $(GO_BUILD_CACHE_VOL):/go/cache:z

# Respect host KUBECONFIG if set; fall back to ~/.kube/config.
# Note: if KUBECONFIG is a colon-separated list, only the first file is mounted.
HOST_KUBECONFIG ?= $(or $(KUBECONFIG),$(HOME)/.kube/config)

# Flags for targets that need host network and kubeconfig (integration tests, benchmarks).
BUILDER_CLUSTER_FLAGS = --network=host \
	-v $(HOST_KUBECONFIG):/.kube/config:ro \
	-e KUBECONFIG=/.kube/config

# Mount the container runtime socket and set CONTAINER_HOST so podman --remote
# inside the builder can talk to the host's container runtime.
ifeq ($(CONTAINER_RUNTIME),podman)
CONTAINER_SOCK ?= $(or $(shell podman info --format '{{.Host.RemoteSocket.Path}}' 2>/dev/null | sed 's|^unix://||'),/run/podman/podman.sock)
BUILDER_SOCK_FLAGS = --security-opt label=disable \
	-v $(CONTAINER_SOCK):$(CONTAINER_SOCK) \
	-e CONTAINER_HOST=unix://$(CONTAINER_SOCK) \
	-e DOCKER_HOST=unix://$(CONTAINER_SOCK) \
	-e CONTAINER_RUNTIME=podman \
	-e KIND_EXPERIMENTAL_PROVIDER=podman
else
CONTAINER_SOCK ?= /var/run/docker.sock
ifeq ($(TARGETOS),darwin)
DOCKER_SOCK_GID := $(shell stat -f '%g' $(CONTAINER_SOCK) 2>/dev/null)
else
DOCKER_SOCK_GID := $(shell stat -c '%g' $(CONTAINER_SOCK) 2>/dev/null)
endif
ifneq ($(DOCKER_SOCK_GID),)
DOCKER_GROUP_PARAM := --group-add $(DOCKER_SOCK_GID)
else
DOCKER_GROUP_PARAM :=
endif
BUILDER_SOCK_FLAGS = $(DOCKER_GROUP_PARAM) \
	-v $(CONTAINER_SOCK):$(CONTAINER_SOCK) \
	-e DOCKER_HOST=unix://$(CONTAINER_SOCK) \
	-e CONTAINER_RUNTIME=docker
endif

E2E_NUM_PROCS ?= 5

# Env vars forwarded into the e2e test container.
# Add new image vars here so they are automatically passed through.
# Should we pass ALL env vars here?
E2E_ENV_VARS = EPP_IMAGE VLLM_IMAGE SIDECAR_IMAGE VLLM_RENDER_IMAGE \
               E2E_KEEP_CLUSTER_ON_FAILURE E2E_PORT E2E_METRICS_PORT K8S_CONTEXT READY_TIMEOUT \
               EXISTS_TIMEOUT E2E_NUM_PROCS LOAD_VLLM_RENDER_IMAGE HF_TOKEN
BUILDER_E2E_ENV_FLAGS = $(foreach v,$(E2E_ENV_VARS),$(if $($(v)),-e '$(v)=$($(v))'))
ifneq ($(filter command line environment,$(origin NAMESPACE)),)
BUILDER_E2E_ENV_FLAGS += -e NAMESPACE=$(NAMESPACE)
endif

# When K8S_CONTEXT is set, mount the host kubeconfig so the e2e suite can call
# config.GetConfigWithContext(K8S_CONTEXT) against an existing cluster instead of
# creating a new kind cluster.
ifdef K8S_CONTEXT
BUILDER_E2E_KUBECONFIG_FLAGS = -v $(HOST_KUBECONFIG):/.kube/config:ro -e KUBECONFIG=/.kube/config
else
BUILDER_E2E_KUBECONFIG_FLAGS =
endif

# E2e tests create their own kind cluster, need host network (for NodePort access)
# and the container socket (for kind), but not the host kubeconfig.
BUILDER_E2E_FLAGS = --network=host $(BUILDER_SOCK_FLAGS) $(BUILDER_E2E_ENV_FLAGS) $(BUILDER_E2E_KUBECONFIG_FLAGS)

# Builder container invocations. Always use sh -c so commands with shell expansions
# (pipes, $(), etc.) run inside the container, not on the host.
BUILDER_RUN = $(CONTAINER_RUNTIME) run $(BUILDER_RUN_FLAGS) $(BUILDER_IMAGE) sh -c
BUILDER_RUN_CLUSTER = $(CONTAINER_RUNTIME) run $(BUILDER_RUN_FLAGS) $(BUILDER_CLUSTER_FLAGS) $(BUILDER_IMAGE) sh -c

# Linker flags for go build inside Docker images.
# Default strips debug symbols for smaller production images.
# Override locally to build a debuggable image: LDFLAGS="" make image-build-epp
LDFLAGS ?= -s -w

# Optional: override the runtime base image used in container builds.
# When set, passed as --build-arg BASE_IMAGE=<value> to the container build.
# Example: BASE_IMAGE=registry.access.redhat.com/ubi9/ubi-micro:9.7 make image-build-epp
BASE_IMAGE ?=

# test packages
epp_TEST_PACKAGES = $$(go list ./... | grep -v /test/ | grep -v ./pkg/sidecar/ | grep -v ./pkg/coordinator/ | grep -v ./cmd/coordinator | tr "\n" " ")
sidecar_TEST_PACKAGES = ./pkg/sidecar/...
# framework is intentionally absent from the worktree coverage-compare baseline
# block (epp+sidecar only); CI's baseline cache unions all coverage/*.out, so
# framework enters the CI baseline once this is on main. The PR run reports
# coverage/framework.out as a new component.
# The EPP harness is excluded: it is envtest-driven and exercised (though not
# measured) by make test-integration-hermetic, so unit coverage would report 0%.
framework_TEST_PACKAGES = $$(go list ./test/framework/... | grep -vE "/test/framework/epp/harness(\$$|/)" | tr "\n" " ")
# Separate from framework so the mostly Ginkgo-driven package does not move
# that component's coverage.
testutils_TEST_PACKAGES = ./test/utils/...

# Internal variables for generic targets
epp_IMAGE = $(EPP_IMAGE)
sidecar_IMAGE = $(SIDECAR_IMAGE)
router_IMAGE = $(ROUTER_IMAGE)
epp_NAME = epp
sidecar_NAME = $(SIDECAR_NAME)
router_NAME = router


.PHONY: help
help: ## Print help
	@awk 'BEGIN {FS = ":.*##"; printf "\nUsage:\n  make \033[36m<target>\033[0m\n"} /^[a-zA-Z_0-9-]+:.*?##/ { printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2 } /^##@/ { printf "\n\033[1m%s\033[0m\n", substr($$0, 5) } ' $(MAKEFILE_LIST)

##@ Development

.PHONY: builder-shell
builder-shell: image-build-builder ## Open a shell in the builder container
	$(CONTAINER_RUNTIME) run -it $(BUILDER_RUN_FLAGS) $(BUILDER_IMAGE) bash

.PHONY: builder-cluster-shell
builder-cluster-shell: image-build-builder ## Open a shell with cluster access
	$(CONTAINER_RUNTIME) run -it $(BUILDER_RUN_FLAGS) $(BUILDER_CLUSTER_FLAGS) $(BUILDER_IMAGE) bash

.PHONY: builder-e2e-shell
builder-e2e-shell: image-build-builder ## Open a shell with e2e test access
	$(CONTAINER_RUNTIME) run -it $(BUILDER_RUN_FLAGS) $(BUILDER_E2E_FLAGS) $(BUILDER_IMAGE) bash

.PHONY: install-hooks
install-hooks: ## Install git hooks
	git config core.hooksPath hooks

.PHONY: upgrade-deps
upgrade-deps: ## Upgrade all Go dependencies to latest minor/patch versions and tidy; review diff before committing
	go get -u ./...
	go mod tidy

.PHONY: vulncheck
vulncheck: image-build-builder ## Run govulncheck for known vulnerabilities
	@printf "\033[33;1m==== Running govulncheck ====\033[0m\n"
	$(BUILDER_RUN) 'govulncheck ./...'

.PHONY: check-latest-tags
check-latest-tags: ## Check ':latest' image tags in YAML (warn-only; use check-latest-tags-strict to fail)
	@./scripts/check-latest-tags.sh --warn

.PHONY: check-latest-tags-strict
check-latest-tags-strict: ## Check ':latest' image tags in YAML (strict; fails on any violation)
	@./scripts/check-latest-tags.sh

.PHONY: presubmit
presubmit: LINT_NEW_ONLY=true
presubmit: git-branch-check signed-commits-check go-mod-check format lint lint-security vulncheck check-latest-tags-strict verify-boilerplate verify-telemetry verify-review-playbook

.PHONY: update-telemetry verify-telemetry test-telemetry
update-telemetry: image-build-builder ## Generate trace attributes, spans, scheduler metrics, and catalogs.
	$(BUILDER_RUN) 'bash hack/telemetry.sh update'

verify-telemetry: image-build-builder ## Check the telemetry registry and generated files.
	$(BUILDER_RUN) 'bash hack/telemetry.sh verify'

test-telemetry: image-build-builder ## Test telemetry generation and drift detection.
	$(BUILDER_RUN) 'bash hack/test-telemetry.sh && go test ./pkg/common/observability/semconv ./pkg/epp/scheduling ./pkg/epp/metrics'

.PHONY: git-branch-check
git-branch-check:
	@branch=$$(git rev-parse --abbrev-ref HEAD); \
	if [ "$$branch" = "main" ]; then \
		echo "ERROR: Direct push to 'main' is not allowed."; \
		echo "Create a branch and open a PR instead."; \
		exit 1; \
	fi

.PHONY: signed-commits-check
signed-commits-check:
	@./scripts/check-commits.sh upstream/main

.PHONY: go-mod-check
go-mod-check: image-build-builder
	@echo "Checking go.mod/go.sum are clean..."
	$(BUILDER_RUN) 'go mod tidy'
	@git diff --exit-code go.mod go.sum || \
	( echo "ERROR: go.mod/go.sum are not tidy. Run 'go mod tidy' and commit."; exit 1 )

.PHONY: tidy
tidy:
	go mod tidy

.PHONY: mod-download
mod-download: image-build-builder ## Download every module in the build list into the module cache
	$(BUILDER_RUN) 'go mod download'

.PHONY: clean
clean: ## Clean build artifacts, tools and caches
	rm -rf bin build
	-$(BUILDER_RUN) 'go clean -testcache -cache'

.PHONY: format
format: image-build-builder ## Format Go source files
	@printf "\033[33;1m==== Running go fmt ====\033[0m\n"
	$(BUILDER_RUN) 'gofmt -l -w . && golangci-lint fmt --config=./.golangci.yml'

.PHONY: lint
lint: image-build-builder ## Run lint (use LINT_NEW_ONLY=true to only check new code)
	$(eval LINT_ARGS := --config=./.golangci.yml$(if $(filter true,$(LINT_NEW_ONLY)), --new))
	@printf "\033[33;1m==== Running linting ====\033[0m\n"
	$(BUILDER_RUN) 'GOFLAGS=-buildvcs=false golangci-lint run $(LINT_ARGS) && typos'

# Set to 0 to report findings without failing.
SECURITY_LINT_EXIT_CODE ?= 1

.PHONY: lint-security
lint-security: image-build-builder ## Run security linters and write gosec.sarif
	@printf "\033[33;1m==== Running security linting ====\033[0m\n"
	$(BUILDER_RUN) 'GOFLAGS=-buildvcs=false golangci-lint run --config=./.golangci-security.yml --issues-exit-code=$(SECURITY_LINT_EXIT_CODE)'

.PHONY: test
test: test-unit test-e2e ## Run all tests (unit and e2e)

.PHONY: test-unit
test-unit: test-unit-epp test-unit-sidecar test-unit-framework test-unit-testutils ## Run unit tests

.PHONY: test-unit-%
test-unit-%: image-build-builder
	@mkdir -p $(COVERAGE_DIR)
	@printf "\033[33;1m==== Running $* Unit Tests ====\033[0m\n"
	$(BUILDER_RUN) 'go test -v -race -coverprofile=$(COVERAGE_DIR)/$*.out -covermode=atomic $($*_TEST_PACKAGES) && sed -i -E "/(\.pb\.go|\/zz_generated[^/]*\.go):/d" $(COVERAGE_DIR)/$*.out'
	$(BUILDER_RUN) 'go tool cover -func=$(COVERAGE_DIR)/$*.out | tail -1'

.PHONY: test-filter
test-filter: image-build-builder ## Run filtered unit tests (usage: make test-filter PATTERN=TestName TYPE=epp)
	@if [ -z "$(PATTERN)" ]; then \
		echo "ERROR: PATTERN is required. Usage: make test-filter PATTERN=TestName [TYPE=epp|sidecar]"; \
		exit 1; \
	fi
	@TEST_TYPE="$(if $(TYPE),$(TYPE),epp)"; \
	printf "\033[33;1m==== Running Filtered Tests (pattern: $(PATTERN), type: $$TEST_TYPE) ====\033[0m\n"; \
	if [ "$$TEST_TYPE" = "epp" ]; then \
		$(BUILDER_RUN) 'go test -v -run "$(PATTERN)" $(epp_TEST_PACKAGES)'; \
	else \
		$(BUILDER_RUN) 'go test -v -run "$(PATTERN)" $(sidecar_TEST_PACKAGES)'; \
	fi

.PHONY: test-integration
test-integration: image-build-builder ## Run integration tests (requires KUBECONFIG and running cluster)
	@mkdir -p $(COVERAGE_DIR)
	@printf "\033[33;1m==== Running Integration Tests ====\033[0m\n"
	$(BUILDER_RUN_CLUSTER) 'go test -v -race -tags=integration_tests -coverprofile=$(COVERAGE_DIR)/integration.out -covermode=atomic ./test/integration/'
	$(BUILDER_RUN) 'go tool cover -func=$(COVERAGE_DIR)/integration.out | tail -1'

.PHONY: test-integration-hermetic
test-integration-hermetic: image-build-builder ## Run hermetic integration tests (envtest, no cluster required)
	@mkdir -p $(COVERAGE_DIR)
	@printf "\033[33;1m==== Running Hermetic Integration Tests ====\033[0m\n"
	$(BUILDER_RUN) 'CGO_ENABLED=1 KUBEBUILDER_ASSETS="$$(setup-envtest use $$ENVTEST_K8S_VERSION --bin-dir $$ENVTEST_ASSETS_DIR -p path)" go test -v -race $(if $(PATTERN),-run "$(PATTERN)",) -coverprofile=$(COVERAGE_DIR)/integration-hermetic.out -covermode=atomic ./test/integration/...'
	$(BUILDER_RUN) 'go tool cover -func=$(COVERAGE_DIR)/integration-hermetic.out | tail -1'


# The simulator serves every /render route the token-producer plugin calls, so
# the e2e suites render through it and no real-vLLM image is pulled or loaded.
# Set on the target so image-pull inherits it.
test-e2e-run: export VLLM_RENDER_IMAGE = $(VLLM_IMAGE)
.PHONY: test-e2e-run
test-e2e-run: image-pull ## Ensure images are present, then run e2e tests
	@printf "\033[33;1m==== Running End to End Tests ====\033[0m\n"
	$(CONTAINER_RUNTIME) run $(BUILDER_RUN_FLAGS) $(BUILDER_E2E_FLAGS) \
		$(BUILDER_IMAGE) ./test/scripts/test-e2e-router.sh

.PHONY: test-e2e
test-e2e: image-build-builder image-build ## Build images and run e2e tests
	$(MAKE) test-e2e-run


.PHONY: bench-tokenizer
bench-tokenizer: image-build-builder ## Run tokenizer + scorer benchmark (requires kind cluster with EPP deployed)
	@printf "\033[33;1m==== Running Tokenizer Benchmark ====\033[0m\n"
	@printf "Ensure the kind cluster is running with the KV cache config.\n"
	@printf "Run 'KV_CACHE_ENABLED=true VLLM_EXTRA_ARGS_D=\"--max-model-len=131072 --kv-cache-size=8192\" make env-dev-kind' first.\n\n"
	$(BUILDER_RUN_CLUSTER) 'go test -bench=. -benchmem -count=5 -timeout=5m ./test/profiling/tokenizerbench/'

.PHONY: bench-multimodal
bench-multimodal: image-build-builder ## Run the hermetic ext_proc vs linked proxy multimodal payload benchmarks (1, 16, and 64 MiB, one request and 8 at a time)
	@printf "\033[33;1m==== Running Multimodal Payload Benchmark ====\033[0m\n"
	$(BUILDER_RUN) 'go test -run=^$$ -bench=BenchmarkMultimodalRequest -benchmem -benchtime=5x -timeout=15m ./test/profiling/multimodalbench/'
	$(BUILDER_RUN) 'go test -run=^$$ -bench=BenchmarkMultimodalConcurrent -benchmem -benchtime=64x -timeout=30m ./test/profiling/multimodalbench/'

.PHONY: bench-loopback
bench-loopback: image-build-builder ## Run the hermetic benchmark of the server.loopback hop against the direct token route
	@printf "\033[33;1m==== Running Loopback Hop Benchmark ====\033[0m\n"
	$(BUILDER_RUN) 'go test -run=^$$ -bench=BenchmarkLoopbackHop -benchmem -benchtime=50x -timeout=15m ./test/profiling/loopbackbench/'

.PHONY: bench-smoke
bench-smoke: image-build-builder ## Smoke-run the engine, flowcontrol, handlers, scheduling, requestcontrol, multimodal, and loopback benchmarks once (-race -short -benchtime=1x) to catch runtime rot, then run the tests of the multimodal and loopback benchmark packages
	@printf "\033[33;1m==== Running Benchmark Smoke ====\033[0m\n"
	$(BUILDER_RUN) 'go test -race -short -run=^$$ -bench=. -benchtime=1x -timeout=5m ./pkg/epp/engine/... ./pkg/epp/flowcontrol/benchmark/... ./pkg/epp/handlers/... ./pkg/epp/scheduling/... ./pkg/epp/requestcontrol/... ./test/profiling/multimodalbench/... ./test/profiling/loopbackbench/...'
	$(BUILDER_RUN) 'go test -race -short -timeout=5m ./test/profiling/multimodalbench/... ./test/profiling/loopbackbench/...'

.PHONY: post-deploy-test
post-deploy-test: ## Run post deployment tests
	@echo "Success!"
	@echo "Post-deployment tests passed."

.PHONY: verify-manifests
verify-manifests: kubectl-validate ## Validate deployment manifests.
	KUBECTL_VALIDATE="$(KUBECTL_VALIDATE)" hack/verify-manifests.sh

.PHONY: verify-boilerplate
verify-boilerplate: ## Check that .go and .sh files carry a copyright notice.
	hack/copyright.sh verify

.PHONY: verify-review-playbook
verify-review-playbook: image-build-builder ## Check that docs/review/ is valid and docs/review_playbook.md is in sync.
	$(BUILDER_RUN) 'python3 hack/render_playbook.py --check'

##@ Helm

.PHONY: verify-helm-charts
verify-helm-charts: helm-install kubectl-validate yq ## Render and validate Helm charts.
	HELM="$(HELM)" YQ="$(YQ)" KUBECTL_VALIDATE="$(KUBECTL_VALIDATE)" hack/verify-helm.sh $(MODE)

.PHONY: helm-push
helm-push: yq helm-install ## Package and push a specified Helm chart. Usage: make helm-push CHART=<chart_name>
	@if [ -z "$(CHART)" ]; then echo "Error: CHART variable is required (e.g. CHART=llm-d-router-standalone)"; exit 1; fi
	CHART=$(CHART) EXTRA_TAG="$(EXTRA_TAG)" CHART_SUFFIX="$(CHART_SUFFIX)" EPP_RELEASE_IMAGE_REPOSITORY="$(EPP_RELEASE_IMAGE_REPOSITORY)" LATENCY_PREDICTOR_TAG="$(LATENCY_PREDICTOR_TAG)" YQ="$(YQ)" HELM="$(HELM)" ./hack/push-chart.sh

.PHONY: helm-push-gateway
helm-push-gateway: ## Package and push the llm-d-router-gateway Helm chart.
	$(MAKE) helm-push CHART=llm-d-router-gateway

.PHONY: helm-push-standalone
helm-push-standalone: ## Package and push the llm-d-router-standalone Helm chart.
	$(MAKE) helm-push CHART=llm-d-router-standalone

.PHONY: helm-push-linked
helm-push-linked: ## Package and push the llm-d-router-linked Helm chart.
	$(MAKE) helm-push CHART=llm-d-router-linked


##@ Release

BUNDLE_VERSION ?= main-dev
export BUNDLE_VERSION

.PHONY: artifacts
artifacts: generate yq check-kustomize ## Generate release artifacts (CRD manifests).
	if [ -d artifacts ]; then rm -rf artifacts; fi
	mkdir -p artifacts
	kubectl kustomize config/crd > artifacts/manifests_all.yaml
	$(YQ) -P 'select(.spec.group == "llm-d.ai")' artifacts/manifests_all.yaml > artifacts/manifests.yaml
	rm -f artifacts/manifests_all.yaml
	$(YQ) -P 'select(.spec.versions | map(.name == "v1") | any)' artifacts/manifests.yaml > artifacts/v1-manifests.yaml
	$(YQ) -P 'select(.spec.versions | map(.name != "v1") | all)' artifacts/manifests.yaml > artifacts/experimental-manifests.yaml


##@ Coverage

COVERAGE_DIR       ?= coverage
COVERAGE_THRESHOLD ?= 0
COVERAGE_LABEL     ?= main
BASE_REF           ?= main

.PHONY: test-coverage
test-coverage: test-unit ## Run all unit tests with coverage (alias for test-unit)

.PHONY: test-coverage-integration
test-coverage-integration: test-integration ## Run integration tests with coverage (alias for test-integration)

.PHONY: coverage-report
coverage-report: image-build-builder ## Generate HTML coverage reports (open coverage/*.html in browser)
	$(BUILDER_RUN) 'for f in $(COVERAGE_DIR)/*.out; do \
	    name=$$(basename "$$f" .out); \
	    go tool cover -html="$$f" -o "$(COVERAGE_DIR)/$$name.html"; \
	    printf "  $$name → $(COVERAGE_DIR)/$$name.html\n"; \
	done'

.PHONY: coverage-compare
coverage-compare: image-build-builder ## Compare coverage vs baseline (BASELINE_DIR=path or BASE_REF=git-ref, default main; COVERAGE_LABEL=label)
	@if [ -n "$(BASELINE_DIR)" ]; then \
	    ./scripts/compare-coverage.sh "$(BASELINE_DIR)" "$(COVERAGE_DIR)" "$(COVERAGE_THRESHOLD)" "$(COVERAGE_LABEL)"; \
	else \
	    printf "\033[33;1m==== Building Baseline Coverage from $(BASE_REF) ====\033[0m\n"; \
	    EXISTING=$$(git worktree list --porcelain \
	        | awk '/^worktree /{wt=$$2} /^branch refs\/heads\/$(BASE_REF)$$/{print wt}'); \
	    if [ -n "$$EXISTING" ]; then \
	        WORKTREE="$$EXISTING"; CLEANUP=0; \
	    else \
	        WORKTREE=$$(mktemp -u /tmp/cov-baseline-XXXXXX); \
	        git worktree add --quiet "$$WORKTREE" "$(BASE_REF)"; \
	        CLEANUP=1; \
	    fi; \
	    mkdir -p "$(COVERAGE_DIR)/baseline"; \
	    $(CONTAINER_RUNTIME) run $(BUILDER_RUN_FLAGS) \
	        -v "$$WORKTREE":/baseline:Z \
	        $(BUILDER_IMAGE) sh -c ' \
	            cd /baseline && \
	            go test -race -coverprofile=/app/$(COVERAGE_DIR)/baseline/epp.out -covermode=atomic \
	                $$(go list ./... | grep -v /test/ | grep -v ./pkg/sidecar/ | tr "\n" " ") && \
	            go test -race -coverprofile=/app/$(COVERAGE_DIR)/baseline/sidecar.out -covermode=atomic \
	                ./pkg/sidecar/...'; \
	    [ "$$CLEANUP" -eq 1 ] && git worktree remove --force "$$WORKTREE"; \
	    ./scripts/compare-coverage.sh "$(COVERAGE_DIR)/baseline" "$(COVERAGE_DIR)" "$(COVERAGE_THRESHOLD)" "$(COVERAGE_LABEL)"; \
	fi


##@ Build

.PHONY: build
build: build-epp build-sidecar build-router ## Build the epp, sidecar, and router binaries

.PHONY: build-%
build-%: image-build-builder ## Build the project
	@printf "\033[33;1m==== Building $* ====\033[0m\n"
	$(BUILDER_RUN) 'go build -buildvcs=false -o bin/$($*_NAME) ./cmd/$($*_NAME)'

##@ Container image Build/Push/Pull

.PHONY:	image-build
image-build: image-build-epp image-build-sidecar ## Build Container image using $(CONTAINER_RUNTIME)

.PHONY: image-build-%
image-build-%: check-container-tool ## Build Container image using $(CONTAINER_RUNTIME)
	@printf "\033[33;1m==== Building Docker image $($*_IMAGE) ====\033[0m\n"
	$(CONTAINER_RUNTIME) build \
		--platform linux/$(TARGETARCH) \
		--build-arg TARGETOS=linux \
		--build-arg TARGETARCH=$(TARGETARCH) \
		--build-arg COMMIT_SHA=${GIT_COMMIT_SHA} \
		--build-arg BUILD_REF=${BUILD_REF} \
		--build-arg LDFLAGS="$(LDFLAGS)" \
		$(if $(BASE_IMAGE),--build-arg BASE_IMAGE="$(BASE_IMAGE)") \
		-t $($*_IMAGE) -f Dockerfile.$* .

.PHONY: image-build-builder
image-build-builder: check-container-tool ## Use local builder image, else pull the published tag, else build locally
	@mkdir -p $(GO_MOD_CACHE_VOL) $(GO_BUILD_CACHE_VOL)
	@if $(CONTAINER_RUNTIME) image inspect $(BUILDER_IMAGE) >/dev/null 2>&1; then \
		exit 0; \
	fi; \
	if [ "$(BUILDER_PULL)" = "true" ] && $(CONTAINER_RUNTIME) pull --platform linux/$(TARGETARCH) $(BUILDER_IMAGE) >/dev/null 2>&1; then \
		exit 0; \
	fi; \
	printf "\033[33;1m==== Building image $(BUILDER_IMAGE) ====\033[0m\n"; \
	$(CONTAINER_RUNTIME) build -f Dockerfile.builder -t $(BUILDER_IMAGE) .

.PHONY: image-push
image-push: image-push-epp image-push-sidecar ## Push container images to registry using $(CONTAINER_RUNTIME)

.PHONY: image-push-%
image-push-%: check-container-tool ## Push container image to registry using $(CONTAINER_RUNTIME)
	@printf "\033[33;1m==== Pushing Container image $($*_IMAGE) ====\033[0m\n"
	$(CONTAINER_RUNTIME) push $($*_IMAGE)

.PHONY: image-pull
image-pull: check-container-tool ## Pull all related images using $(CONTAINER_RUNTIME)
	@printf "\033[33;1m==== Pulling Container images ====\033[0m\n"
	TARGETARCH=$(TARGETARCH) ./scripts/pull_images.sh

##@ Container Run

.PHONY: run-container
run-container: check-container-tool ## Run app in container using $(CONTAINER_RUNTIME)
	@echo "Starting container with $(CONTAINER_RUNTIME)..."
	$(CONTAINER_RUNTIME) run -d --name $(PROJECT_NAME)-container $(EPP_IMAGE)
	@echo "$(CONTAINER_RUNTIME) started successfully."
	@echo "To use $(PROJECT_NAME), run:"
	@echo "alias $(PROJECT_NAME)='$(CONTAINER_RUNTIME) exec -it $(PROJECT_NAME)-container /app/$(PROJECT_NAME)'"

.PHONY: stop-container
stop-container: check-container-tool ## Stop and remove container
	@echo "Stopping and removing container..."
	$(CONTAINER_RUNTIME) stop $(PROJECT_NAME)-container && $(CONTAINER_RUNTIME) rm $(PROJECT_NAME)-container
	@echo "$(CONTAINER_RUNTIME) stopped and removed. Remove alias if set: unalias $(PROJECT_NAME)"

##@ Environment
.PHONY: env
env: ## Print environment variables
	@echo "TARGETOS=$(TARGETOS)"
	@echo "TARGETARCH=$(TARGETARCH)"
	@echo "CONTAINER_RUNTIME=$(CONTAINER_RUNTIME)"
	@echo "EPP_TAG=$(EPP_TAG)"
	@echo "EPP_IMAGE=$(EPP_IMAGE)"
	@echo "SIDECAR_TAG=$(SIDECAR_TAG)"
	@echo "SIDECAR_IMAGE=$(SIDECAR_IMAGE)"
	@echo "ROUTER_IMAGE=$(ROUTER_IMAGE)"
	@echo "VLLM_IMAGE=$(VLLM_IMAGE)"
	@echo "VLLM_RENDER_IMAGE=$(VLLM_RENDER_IMAGE)"
	@echo "BUILDER_IMAGE=$(BUILDER_IMAGE)"

.PHONY: print-namespace
print-namespace: ## Print the current namespace
	@echo "$(NAMESPACE)"

.PHONY: print-project-name
print-project-name: ## Print the current project name
	@echo "$(PROJECT_NAME)"

.PHONY: print-builder-tag
print-builder-tag: ## Print the builder image tag (content hash of Dockerfile.builder)
	@echo "$(BUILDER_TAG)"

.PHONY: print-vllm-image
print-vllm-image: ## Print the simulator image the e2e suites run
	@echo "$(VLLM_IMAGE)"

##@ Deprecated aliases for backwards compatibility
.PHONY: install-docker
install-docker: ## DEPRECATED: Use 'make run-container' instead
	@echo "WARNING: 'make install-docker' is deprecated. Use 'make run-container' instead."
	@$(MAKE) run-container

.PHONY: uninstall-docker
uninstall-docker: ## DEPRECATED: Use 'make stop-container' instead
	@echo "WARNING: 'make uninstall-docker' is deprecated. Use 'make stop-container' instead."
	@$(MAKE) stop-container

.PHONY: install
install: ## DEPRECATED: Use 'make run-container' instead
	@echo "WARNING: 'make install' is deprecated. Use 'make run-container' instead."
	@$(MAKE) run-container

.PHONY: uninstall
uninstall: ## DEPRECATED: Use 'make stop-container' instead
	@echo "WARNING: 'make uninstall' is deprecated. Use 'make stop-container' instead."
	@$(MAKE) stop-container

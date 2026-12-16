# Governance and compatibility policy

## N+2 deprecation for shipped surfaces and zero shims for unshipped surfaces
When adding, renaming, or removing CLI flags, config API versions, fields, plugin types, headers, or metrics: keep `N+2` shims with startup warnings for shipped surfaces (check `IsSet` under Viper), migrate configs and new tests to `llm-d.ai/v1`, pair `llm-d/llm-d` `main` default changes with a guide PR, and change unshipped surfaces with zero shim.
- Accept: Failing closed behind an opt-in flag for a shipped security exposure.

## Plugin Alpha, Beta, and Stable graduation and frozen v1 fixtures
When registering plugins, changing params, or editing `apix/config/v1/` or `test/testdata/plugins/`: register new plugins at `Alpha`, keep Alpha/unsettled fields out of `apix/config/v1/`, keep two minor versions at `Beta` (defer no-op params), promote replacements to `Beta` before switching defaults, and freeze `Stable` fixtures. Require [graduation artifacts](../decisions/plugin_graduation_tiers.md) in `test/testdata/plugins/beta_maturity.yaml` (micro-benchmark, user guide, behavioral test, and config example) for non-grandfathered `Alpha`-to-`Beta` promotions and regression-free micro-benchmarks when modifying existing plugins.
- Accept: Registering parameterless or sibling model-server parsers at `Beta` when they parallel `Beta` parsers or default charts wire them.

## Unmerged upstream engine contracts and versioned GIE CRDs
When targeting engine flags, endpoints, transports, or wire formats, or updating GIE CRDs/protos: hold or split router changes coupled to unmerged upstream contracts, and consume versioned GIE CRDs/protos without vendoring (`test/e2e/artifacts/components/crds-istio` is the sole local-dev exception).
- Open: Whether unmodified upstream test CRDs should be fetched remotely on each run or cached in-repo.

## Helm charts in config/charts/ and local Kustomize in test/e2e/artifacts/
When changing deployment manifests or flags under `config/charts/` or `test/e2e/artifacts/`: ship end-user deployment surfaces solely via `config/charts/` Helm charts and structured config, keeping `test/e2e/artifacts/` Kustomize for local kind and E2E only.
- Accept: Updating `test/e2e/artifacts/` Kustomize manifests for local kind and E2E suites.

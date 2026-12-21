# Governance and compatibility policy

## N+2 deprecation for shipped surfaces and zero shims for unshipped surfaces
When adding, renaming, or removing CLI flags, config API versions, fields, plugin types, headers, or metrics: keep `N+2` shims with startup warnings for shipped surfaces (check `IsSet` under Viper), migrate configs and new tests to `llm-d.ai/v1`, pair `llm-d/llm-d` `main` default changes with a guide PR, and change unshipped surfaces with zero shim.
- Accept: Failing closed behind an opt-in flag for a shipped security exposure.

## Plugin Alpha, Beta, and Stable graduation and frozen v1 fixtures
When registering plugins, changing params, or editing `apix/config/v1/` or `test/testdata/plugins/`: start plugins at `Alpha`, keep unsettled fields out of `apix/config/v1/`, hold `Beta` for two minors (defer no-op params), promote replacements before switching defaults, and freeze `Stable` fixtures. Require [graduation artifacts](../decisions/plugin_graduation_tiers.md) in `test/testdata/plugins/beta_maturity.yaml` for non-grandfathered `Beta` registrations (including direct-to-`Beta` parsers) and regression-free micro-benchmarks on plugin edits.
- Accept: Parameterless or sibling parsers registered directly at `Beta` matching `Beta` parsers or default charts (still requires `beta_maturity.yaml`).

## Unmerged upstream engine contracts and versioned GIE CRDs
When targeting engine flags, endpoints, transports, or wire formats, or updating GIE CRDs/protos: hold or split router changes coupled to unmerged upstream contracts, and consume versioned GIE CRDs/protos without vendoring (`test/e2e/artifacts/components/crds-istio` is the sole local-dev exception).
- Open: Whether unmodified upstream test CRDs should be fetched remotely on each run or cached in-repo.

## Helm charts in config/charts/ and local Kustomize in test/e2e/artifacts/
When changing deployment manifests or flags under `config/charts/` or `test/e2e/artifacts/`: ship end-user deployment surfaces solely via `config/charts/` Helm charts and structured config, keeping `test/e2e/artifacts/` Kustomize for local kind and E2E only.
- Accept: Updating `test/e2e/artifacts/` Kustomize manifests for local kind and E2E suites.

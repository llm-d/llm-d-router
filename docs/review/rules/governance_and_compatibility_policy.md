# Governance and compatibility policy

## N+2 deprecation for shipped surfaces and zero shims for unshipped surfaces
When changing CLI flags, config APIs/fields, plugin types, headers, or metrics: keep `N+2` shims and startup warnings on shipped surfaces (check Viper `IsSet`), use `llm-d.ai/v1` in configs/tests, pair `llm-d/llm-d` `main` default changes with a guide PR, and drop unshipped shims.
- Accept: Failing closed behind an opt-in flag for a shipped security exposure.

## Plugin Alpha, Beta, and Stable graduation and frozen v1 fixtures
When registering plugins, changing params/interfaces, or editing `apix/config/` or `test/testdata/plugins/`: start at `Alpha`, keep unsettled fields out of `apix/config/v1/` and feature fields out of `v1alpha1/`, hold `Beta` two minors (defer no-op params; extend Beta/Stable interfaces via optional interfaces), promote replacements before switching defaults, and freeze `Stable` fixtures. Non-grandfathered `Beta` registrations (incl. direct-to-`Beta` parsers) require [graduation artifacts](../decisions/plugin_graduation_tiers.md) in `test/testdata/plugins/beta_maturity.yaml`, and plugin edits need regression-free micro-benchmarks.
- Accept: Parameterless or sibling parsers registered at `Beta` matching `Beta` parsers or default charts (still requires `beta_maturity.yaml`).

## Unmerged upstream engine contracts and versioned GIE CRDs
When targeting engine flags, endpoints, transports, or wire formats, or GIE CRDs/protos: hold or split changes coupled to unmerged upstream contracts (no temporary config workarounds), and use versioned GIE CRDs/protos without vendoring (`test/e2e/artifacts/components/crds-istio` is the sole local-dev exception).
- Open: Whether unmodified upstream test CRDs should be fetched remotely per run or cached in-repo.

## Helm charts in config/charts/ and local Kustomize in test/e2e/artifacts/
When changing manifests or flags under `config/charts/` or `test/e2e/artifacts/`: ship user deployments via `config/charts/` Helm charts and structured config, keeping `test/e2e/artifacts/` Kustomize for local kind/E2E only.
- Accept: Updating `test/e2e/artifacts/` Kustomize for local kind/E2E.

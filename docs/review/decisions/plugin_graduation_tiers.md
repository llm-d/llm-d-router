---
type: Decision
title: "Plugin graduation path across Alpha, Beta, and Stable tiers"
description: "Every new plugin starts at Alpha with no compatibility guarantee, graduates to Beta after meeting benchmark, docs, behavioral test, and config criteria, and reaches Stable with within-major compatibility."
tags: ["plugin-framework-contracts", "configuration-helm-and-compatibility", lifecycle]
status: stable
verified: { by: "human:liu-cong", at: "2026-10-29T00:00:00Z" }
---

# Context

Plugin authors and reviewers needed explicit backward-compatibility contracts and promotion criteria tied to plugin maturity tiers so experimental iteration does not lock in premature schemas while mature surfaces stay reliable.

# Tradeoff

Applying uniform deprecation shims and artifact requirements to brand-new plugins slows iteration, whereas promoting unmeasured or undocumented plugins to `Beta` or `Stable` creates maintenance and upgrade risk.

# Outcome

Plugins follow a three-tier graduation path enforced by `TestPluginMaturity` in `pkg/epp/engine/plugin_maturity_test.go`:

1. **New plugins (`StabilityAlpha`)**: Every new plugin starts at `Alpha` (`plugin.StabilityAlpha`), carrying no backward-compatibility guarantee and requiring `--allow-experimental-plugins` at runtime.
2. **`Beta` registration and `Alpha`-to-`Beta` promotion (`StabilityBeta`)**: `Beta` guarantees backward compatibility across two minor versions. Every non-grandfathered `Beta` registration (whether promoted from `Alpha` or registered directly at `Beta`, such as a sibling model-server parser) requires registering four artifacts in `test/testdata/plugins/beta_maturity.yaml`:
   - Micro-benchmark (`func Benchmark*`) covering the plugin's execution path.
   - User guide documentation.
   - Behavioral test (`func Test*`) validating the documented user-guide behavior.
   - Runnable config example or recipe.
   Existing `StabilityBeta` plugins are grandfathered in `test/testdata/plugins/beta_grandfather.txt` so unrelated bug fixes are not blocked. The grandfather list shrinks monotonically as plugins are removed, promoted, or backfilled into `test/testdata/plugins/beta_maturity.yaml`.
3. **`Beta` to `Stable` promotion (`StabilityStable`)**: `Stable` guarantees backward compatibility within a major version. Promotion requires passing the Alpha-to-Beta criteria and adding a frozen `EndpointPickerConfig` fixture at `test/testdata/plugins/stable/v1/<plugin-type>.yaml` verified by `TestStablePluginConfigs` (see [test/testdata/plugins/stable/README.md](../../../test/testdata/plugins/stable/README.md)). Existing `StabilityStable` plugins are listed in `test/testdata/plugins/stable_grandfather.txt`.
4. **Changes to existing plugins**: PRs modifying an existing plugin must pass its existing micro-benchmarks and behavioral tests with no regression, or explicitly justify any acceptable regression in the PR description. Changes to `Beta` and `Stable` plugins receive heightened review scrutiny.

Related rule: [Plugin Alpha, Beta, and Stable graduation and frozen v1 fixtures](../rules/governance_and_compatibility_policy.md#plugin-alpha-beta-and-stable-graduation-and-frozen-v1-fixtures).

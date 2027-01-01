# Router invariants

Run `python3 hack/verify_invariants.py` from the repository root. The command runs every registered test with the race detector. It exits nonzero if a test fails, a required case is missing or skipped, or the suite cannot run.

## Find the contract for a change

From the root, run `python3 hack/verify_invariants.py --context pkg/sidecar/proxy/dispatch.go`. The lookup follows incoming and outgoing relations. It lists the local rule, the shared rule, participant guides, boundary, effect, test and runtime signal. A path with no match has no declared coverage. Lookup never filters the full check.

## Which behavior belongs here?

Start with a failure that matters to a named consumer. A maintainer can define intended behavior. An operator can establish a requirement for a specific deployment. An incident can establish what went wrong under its observed conditions. A passing test shows which behavior happened on one build. Keep those claims separate.

Use the smallest test that distinguishes correct behavior from a plausible mistake. For example, a CPU lookup sharing 48 tokens with a single 64-token engine block earns no credit. With four independently retrievable 16-token blocks it earns three. Both cases have the same prefix length. See [the reported failure](https://github.com/llm-d/llm-d-router/issues/2889), [the owner](../../pkg/kvevents/invariants.json) and [the matcher](../../pkg/kvcache/AGENTS.md).

## Define a property

Keep the package's role, entry points and review instructions in its `AGENTS.md`. Include that file in version control. The root ignore list excludes agent files unless explicitly allowed. Put the executable definitions in a sibling `invariants.json` array. The directory determines ownership.

- Cite the decision or observation in `source`. State which workload, mode and limits it applies to in `scope`. The checker enforces presence and preserves inherited values. The maintainer verifies the evidence. When a new mode has different semantics, give it a separate case and retain coverage for the supported mode.
- Give each property a stable `id`, a condition and observable outcome in `invariant`, and a runtime `signal`.
- Set `file` to the repository-relative test file and `test` to its Go function. List required subtests in `cases` exactly as Go reports them. Use an empty list for a test without subtests.
- For a shared rule, key `consumers` by package path. State which field crosses the boundary in `via` and what happens in `effect`. Link the owning definition from each consumer guide. List shared source files outside the participating packages in `inputs` for reverse lookup.
- A component test can supply inputs. A cross-component test must pass the producer's actual output to each consumer. Keep the test beside the code that observes the outcome.

## Mandatory prefill

This local operator profile requires remote prefill for every admitted prompt. A single-handoff route must reject unsupported batches before scheduling. Work that is never sent cannot consume an in-flight reservation. Each reservation must drain when its work ends. The dispatch span must describe what the handler actually did. An optional route can explicitly decline remote prefill. This profile does not authorize changing that route.

The [scheduler](../../pkg/epp/framework/plugins/scheduling/profilehandler/disagg/AGENTS.md) produces a profile selection and a target header. [In-flight load](../../pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload/AGENTS.md) reads the selection. The [sidecar](../../pkg/sidecar/proxy/AGENTS.md) reads the header. It cannot infer fallback permission from the address. Compare the selection, outstanding charge, dispatch and final release for one request.

## What the dispatch test covers

[PD-4](../../pkg/sidecar/proxy/pd_invariant_test.go) runs the scheduler, copies its prefill header to the HTTP request and reads the in-flight counter for that endpoint. It records the calls at the connector and decode handlers. One prompt exercises the supported path. Two prompts expose the bypass. Both spans can be accurate while the routing decision is violated.

The test starts with an admitted request. It cannot prove early rejection or successful KV transfer. For a rejection policy, exercise the admission path and assert the client error, zero scheduling calls, unchanged load and zero dispatches. For per-prompt transfer support, check the KV handoff for each prompt at the connector.

## Check every PR

The proposed CI workflow runs on every PR. It checks the PR merge revision and merge queue without path filters. The base checkout supplies the runner and the inherited registry. If a registered test file changes, Go overlays the base copy on the candidate code for the inherited run. The candidate tests also have to pass. The check rejects missing guides, duplicate IDs, ownership changes and removal of an inherited ID, consumer, input or required case.

To reproduce that comparison locally, run `python3 ../policy/hack/verify_invariants.py` from the candidate checkout with the trusted base in a sibling directory named `policy`. Running the script from the same tree checks only that tree. Run `python3 hack/test_verify_invariants.py` to test the gate itself.

For rollout, land the runner and registry on the base branch first. Resolve the failing batch and retrieval cases before making the check mandatory. Install the workflow under `.github/workflows/` and require the check on the target branch. Protect the workflow and require owner review for changes to the runner, definitions, and tests. The overlay preserves the old assertions for one review. A reviewer still has to judge whether a proposed replacement preserves them for future changes.

The registry covers the listed cases only. The runner cannot infer a missing guarantee from new code or verify that a signal reaches a deployed telemetry backend.

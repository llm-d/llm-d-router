# P/D dispatch

This package owns the outbound handler choice and its trace. Read [PD-3](invariants.json) and the scheduler's [PD-4](../../epp/framework/plugins/scheduling/profilehandler/disagg/invariants.json).

## Author

Follow `routing.PrefillEndpointHeader` through [dispatch](dispatch.go). Check connector capability and prompt count. Identify every branch that clears the target or changes the pull source. The [load producer](../../epp/framework/plugins/requesthandling/dataproducer/inflightload/AGENTS.md) may already have charged the selected worker.

## Reviewer

Compare [the span and handler](dispatch_test.go) with [the scheduler decision and charge](pd_invariant_test.go). Exercise single and multiple prompts under mandatory P/D. A truthful `multiple_prompts` span can describe a policy violation.

## Maintainer

Own PD-3 here. A fallback decision changes PD-4. Verify who can authorize it and what happens to the charge. The dispatch test ends before KV transfer.

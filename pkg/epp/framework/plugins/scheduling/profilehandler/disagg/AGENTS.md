# Disaggregated scheduling

This package owns the decision to run prefill and the selected target. Read [PD-1 and PD-4](invariants.json) before changing [Pick, ProcessResults or PreRequest](disagg_profile_handler.go).

## Author

Trace the request path, decider result and selected profiles. Keep a declined stage distinct from a required stage that found no worker. For a selected prefill worker, follow both outputs of that decision.

- The [load producer](../../../requesthandling/dataproducer/inflightload/AGENTS.md) consumes `SchedulingResult.ProfileResults` and charges the first target of each profile.
- The [sidecar](../../../../../../sidecar/proxy/AGENTS.md) consumes `routing.PrefillEndpointHeader`. The header carries an address. It does not encode whether the decider permits fallback.

## Reviewer

Compare the selected target, its charge and the outbound handler for the same request. Exercise unavailable prefill and the two-prompt case separately. PD-1 can pass while PD-4 fails.

## Maintainer

Own changes to PD-4 here. Include both consumers in review when fallback semantics change. A new rejection policy needs evidence from admission through the first possible worker call.

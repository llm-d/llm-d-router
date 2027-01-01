# In-flight load

This package owns the lifetime of each endpoint charge. Read [PD-2](invariants.json) and the scheduler's [PD-4](../../../scheduling/profilehandler/disagg/invariants.json).

## Author

In [PreRequest and ResponseBody](producer.go), follow a request ID from `SchedulingResult.ProfileResults` to each increment and release. Track endpoint ID, profile, requests and tokens. Two profiles can select the same endpoint.

## Reviewer

Compare the charge with the worker that received the dispatch. Check stream start and termination separately. A counter that drains at termination can still bias routing while the request runs. See [load consumers](README.md).

## Maintainer

Own PD-2 here. A change to which worker is charged also affects PD-4. Trace the [sidecar decision](../../../../../../sidecar/proxy/AGENTS.md) before changing accounting to compensate for a bypass.

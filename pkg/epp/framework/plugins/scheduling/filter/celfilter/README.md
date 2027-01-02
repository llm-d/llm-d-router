# CEL Filter Plugin

**Type:** `cel-filter`

This plugin filters candidate endpoints with a CEL (Common Expression Language) expression.

## What it does

For each scheduling cycle the plugin evaluates an optional request-scope guard once for the request, and then evaluates the endpoint-scope expression once for each candidate endpoint. An endpoint is kept when the expression evaluates to true, and dropped when it evaluates to false.

Both expressions are compiled and type-checked when the configuration loads. A syntax error, an unknown variable, a comparison of values of different types, an expression that does not evaluate to a bool, and an expression whose estimated cost is above `maxEvalCost` all fail the load, so a broken expression never reaches a request.

An instance carries one predicate. Operators compose several instances to express a rule set, and each instance reports its own latency, its own eliminated-endpoint count, and its own error counters.

## Variables

### Request variables

| Variable | Type | Unit | Source | Value when absent |
|---|---|---|---|---|
| `request.headers` | map&lt;string,string&gt; | | the inbound request headers, with lowercased keys | an empty map |
| `request.targetModel` | string | | the resolved target model | `""` |
| `request.maxOutputTokens` | int | tokens | the request body's output-token cap | `0`, meaning no cap |
| `request.requestSizeBytes` | int | bytes | the request body size | never absent |
| `request.fairnessID` | string | | the fairness ID header, then the tenant | `""` |
| `request.priority` | int | | the request's priority, including a qos-contract downgrade and a band resolution | `0` |

### Endpoint variables

| Variable | Type | Unit | Source | Value when absent |
|---|---|---|---|---|
| `endpoint.labels` | map&lt;string,string&gt; | | the endpoint's labels | an empty map |
| `endpoint.kvCacheUsage` | double | fraction, 0 to 1 | the endpoint's KV cache usage | `0` |
| `endpoint.waitingQueueSize` | int | requests | the endpoint's waiting queue size | `0` |
| `endpoint.runningRequests` | int | requests | the endpoint's running request count | `0` |
| `endpoint.metricsAgeSeconds` | int | seconds | the age of the endpoint's metrics snapshot | the maximum int64, meaning the endpoint was never scraped |

The variable set is closed: a version adds variables and never removes or changes one. The table above is the normative record.

### Reading a header or a label

A CEL identifier cannot contain a hyphen, so a header and a label are read through the map index: `request.headers['x-team']` and `endpoint.labels['track']`. A key the request or the endpoint does not carry reads as the empty string, so the comparison is false rather than an error. The `in` operator tests for the presence of a key: `'x-team' in request.headers`. The `has()` macro tests the presence of a field and not of a map key, so it does not apply to a header or a label: the plugin refuses such an expression when the configuration loads.

The header keys are lowercased, so a literal key with a capital letter never matches. The plugin refuses such a key when the configuration loads and names the lowercased key to use. The endpoint labels keep the case they carry.

### Metrics and freshness

An endpoint that was never scraped reports `0` for every metric and the maximum int64 for `endpoint.metricsAgeSeconds`. A predicate that reads a metric and cares about freshness pairs the two: `endpoint.metricsAgeSeconds < 30 && endpoint.kvCacheUsage <= 0.7`. A predicate that reads a metric without the age accepts an endpoint that was never scraped.

### Attributes

The `using` list declares the request-store attributes the expressions may read. Each entry names the field the expression reads the attribute under, the request-store key it is read from, and its type:

```yaml
using:
- { name: qosClass, key: request-qos-class, type: string }
```

The attribute above is read as `request.qosClass`. Its type is one of `string`, `int`, `double` and `bool`, and its key is the data-type component of a request-store DataKey with an empty producer name, following `request-priority` and `request-tenant`. The `qos-contract` plugin publishes the service class the request is served at under `request-qos-class`, in report-only mode as well as in enforce-limits mode. In report-only mode it names the class enforcement would serve, and for a request enforcement would reject it names the class the team is committed to.

The endpoint attributes of the metrics extraction layer and the producer-scoped request attributes are not in this set. A follow-up adds them, either as a scope and a producer on each attribute entry, or as a registry in which each attribute's owner declares its CEL name and type in the key it produces.

An attribute the producer did not write resolves to the zero value of its declared type. Each declared attribute joins the plugin's consumed dependencies with the type witness of its declared type, so a producer that declares a different type fails the EPP at startup. A consumed key needs a producer, so an attribute declared in one scheduling profile requires its producer in every replica.

## Errors

An expression is checked in two places.

At load time the expression is parsed and type-checked. A failure rejects the configuration and the EPP does not start.

At run time an evaluation error is a value the expression could not produce, such as a conversion of a string that is not a number. The `onError` parameter decides what happens to it: `pass` keeps the endpoint, `fail` drops it. The default is `pass`.

Absence is not an error. A variable the request or the endpoint does not carry resolves to the value in the table above, and a map key that is absent resolves to the empty string.

A guard error follows the same `onError` action. Under `pass` every candidate is kept; under `fail` every candidate is dropped, and `fallbackOnEmpty` decides whether the candidates are returned or the request fails as unroutable.

The plugin counts the errors it takes an action on:

| Metric | Labels | Counts |
|---|---|---|
| `cel_filter_eval_errors_total` | `plugin_name`, `action` | an evaluation error, whatever the action taken |
| `cel_filter_fail_open_total` | `plugin_name` | an evaluation error that was passed through |

The expression text is never a metric label or a log field.

## Configuration

The filter is a plugin. Its `parameters` block holds the configuration, and a scheduling profile runs the filter with a `pluginRef`. Every parameter is optional except the `select`.

| Parameter | Required | What it is for |
|---|---|---|
| `when` | no | The guard that decides whether the filter applies to the request at all. It is evaluated once per request, over the request state only: a guard that is false keeps every candidate unchanged, and a guard that is true lets the selection run. Without it the filter applies to every request. |
| `select` | yes | The selection that decides which candidate endpoints are kept. It is evaluated once per candidate endpoint and must evaluate to a bool: true keeps the endpoint, false drops it. |
| `onError` | no | What an evaluation error does, at either scope: `pass` keeps the endpoint, `fail` drops it. It says nothing about a selection that evaluates to false. Default `pass`. |
| `fallbackOnEmpty` | no | Whether the request stays routable when the filter dropped every candidate. With `true` the unfiltered candidates are returned; with `false` the request fails as unroutable. Default `false`. |
| `maxEvalCost` | no | The cost ceiling of an expression. An expression whose estimated cost is above the ceiling fails the load, and an evaluation that exceeds it is cancelled. Default `10000`. |
| `using` | no | The request-store attributes the expressions may read. Each entry has a `name` (the name the expression reads it under), a `key` (the request-store key it is read from) and a `type` (`string`, `int`, `double` or `bool`). |

The parameters read as a sentence: *when* a request condition holds, *select* the endpoints that match, and *on error* or *on an empty result* behave as declared, *using* the listed attributes.

**Configuration example:**
```yaml
plugins:
  # The filter reads two request attributes, so the plugin that publishes them
  # is configured too.
  - name: identity
    type: agent-identity
  - name: shed-subagents-from-hot-kv
    type: cel-filter
    parameters:
      # The guard: the filter applies only to the requests of a sub-agent. A
      # sub-agent's request carries a thread that differs from its session.
      when: request.threadId != request.agentId
      # The selection: an endpoint is kept when its metrics are younger than 30
      # seconds and its KV cache is at most 70 percent full.
      select: endpoint.metricsAgeSeconds < 30 && endpoint.kvCacheUsage <= 0.7
      # An evaluation error drops the endpoint instead of keeping it.
      onError: fail
      # The request stays routable when the selection drops every candidate.
      fallbackOnEmpty: true
      # The request attributes the guard reads.
      using:
        - { name: threadId, key: thread-id, type: string }
        - { name: agentId, key: agent-identity, type: string }
schedulingProfiles:
  - name: default
    plugins:
      # The profile runs the filter before the scorers and the picker.
      - pluginRef: shed-subagents-from-hot-kv
```

The example sheds the requests of a sub-agent from the endpoints whose KV cache is full. A request of the main conversation keeps every candidate, and a request of a sub-agent reaches only an endpoint whose metrics are younger than 30 seconds and whose KV cache is at most 70 percent full. An expression that fails to evaluate drops the endpoint, and the request is routed to the candidates as they were when that leaves none.

The `qos-contract` plugin publishes the service class a request is served at under `request-qos-class`, so a configuration that conditions on the class maps that key instead:

```yaml
      using:
        - { name: qosClass, key: request-qos-class, type: string }
```

A selection that drops every endpoint needs `fallbackOnEmpty: true`, or the request the selection rejects becomes unroutable. `onError` decides what an evaluation error does, and plays no part in a selection that evaluates to false.

## Cost ceiling

`maxEvalCost` bounds the work an expression may do. The cost of a compiled expression is estimated when the configuration loads, and the estimate's lower bound is compared against the ceiling: an expression above the ceiling fails the load. The lower bound is the work the expression always does, so the ceiling rejects a long expression rather than a long string operation. The upper bound of the estimate is not used: for a string operation on a value whose size is unknown at compile time, such as `endpoint.labels['track'].contains('canary')`, the upper bound is the maximum representable size, which would reject ordinary label and header expressions.

The ceiling bounds the runtime cost of one evaluation as well. An expression whose cost depends on the request, such as a scan of the headers, is cancelled when it exceeds the ceiling, and the cancellation is an evaluation error: `onError` decides whether the endpoint is kept or dropped. The runtime limit is set only for an expression whose estimated cost can exceed the ceiling, so an expression whose cost is bounded pays nothing for the tracking.

The standard library is available, and the `timestamp`, `duration` and `now` functions are not: the endpoint metrics carry an age in seconds, so a timestamp or a duration has nothing to compare, and the clock would make a predicate change its verdict over time.

## Evaluation under a disaggregated handler

Under a disaggregated profile handler the filter runs once per scheduling profile, so a request-scope expression is evaluated once per profile.

## When not to use this plugin

The built-in filters cover the common cases and report their own metrics:

- The [`label-selector-filter`](../bylabel/README.md) selects endpoints by their labels.
- The [`utilization-filter`](../utilization/README.md) caps the utilization metrics of an endpoint.
- The [`endpoint-attribute-filter`](../endpointattribute/README.md) filters by a numeric endpoint attribute from the metrics extraction layer.
- The [`endpoint-health-filter`](../endpointhealth/README.md) drops the endpoints whose polls or responses fail.

Use this plugin for a condition those filters do not express, in particular one that reads the request and the endpoint together.

The `request-attribute-reporter` plugin also evaluates CEL, over the usage of a completed request rather than over the scheduling state. Its variables are untyped, so a typo in it passes the configuration and fails per request. The variables of this plugin are typed and checked at load time.

## See also

The [`qos-contract`](../../../requesthandling/requestheader/qoscontract/README.md) plugin publishes the service class the request is served at, which this plugin reads as `request.qosClass`.

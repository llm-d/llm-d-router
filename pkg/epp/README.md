# The EndPoint Picker (EPP)
This package provides the reference implementation for the Endpoint Picker (EPP). As demonstrated in the diagram below, it implements the [extension protocol](https://github.com/kubernetes-sigs/gateway-api-inference-extension/blob/main/docs/proposals/004-endpoint-picker-protocol/README.md), enabling a proxy or gateway to request endpoint hints from an extension, and interacts with the model servers through the defined [model server protocol](https://github.com/kubernetes-sigs/gateway-api-inference-extension/blob/main/docs/proposals/003-model-server-protocol/README.md).

![Architecture Diagram](https://github.com/kubernetes-sigs/gateway-api-inference-extension/blob/main/docs/proposals/0683-epp-architecture-proposal/images/epp_arch.svg)


## Core Functions

An EPP instance handles a single `InferencePool` (and so for each `InferencePool`, one must create a dedicated EPP deployment), it performs the following core functions:

- Endpoint Selection
  - The EPP determines the appropriate Pod endpoint for the load balancer (LB) to route requests.
  - It selects from the pool of ready Pods designated by the assigned InferencePool's [Selector](https://github.com/kubernetes-sigs/gateway-api-inference-extension/blob/main/api/v1/inferencepool_types.go) field.
- Request Priority
  - The `InferenceObjective` named by the `x-llm-d-inference-objective` request header sets the request's priority. Flow control uses it to order requests, and admission uses it to decide which requests can be shed under saturation.
  - Requests without a matching `InferenceObjective` use the default priority of 0.
- Traffic Splitting and ModelName Rewriting
  - The EPP facilitates controlled rollouts of new model or adapter versions by implementing weighted traffic splitting between models within the same `InferencePool`, as defined by the `InferenceModelRewrite`.
  - EPP rewrites the model name in the request to a [target model name](https://github.com/llm-d/llm-d-router/blob/main/apix/v1alpha2/inferencemodelrewrite_types.go) as defined on the `InferenceModelRewrite` object.
- Observability
  - The EPP generates metrics to enhance observability.
  - It reports model-level metrics, labeled by both the requested and the target model name.
  - Detailed information regarding metrics can be found in the [metrics documentation](../../docs/metrics.md).
  

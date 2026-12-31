# EPP Engine (`pkg/epp/engine`)

Package `engine` implements the transport-neutral Endpoint Picker (EPP) runtime.
It owns configuration loading, plugin instantiation, data layer assembly,
scheduling, flow control, per-request session execution, readiness checks, and
admin HTTP handlers. It binds no network listeners, owns no controller manager,
and does not depend on Envoy `ext_proc` types.

## Lifecycle

Callers embed `Engine` with this sequence:

1. Build configuration from `DefaultConfig()`, apply caller overrides, and call
   `cfg.Validate()`.
2. Create an engine with `New(servingCtx, cfg, opts...)`.
   - Create at most one `Engine` per process. `New` writes process-wide
     `PluginStateStalenessThreshold` and `FairnessIDMetricLabelLimit` globals,
     so concurrent calls race and a second call resets the `fairness_id`
     limiter.
   - `servingCtx` controls the lifetime of the datastore, plugins, data layer
     pollers, cross-replica syncing, and flow control.
   - Cancel `servingCtx` when `New` fails or after serving stops.
3. Start background components according to `eng.RunMode()`:
   - **Kubernetes mode (`RunModeK8s`)**:
     - Pass `eng.NotificationCacheOverride()` when creating the controller
       manager.
     - Register `eng.AdminHandlers()` on the metrics server.
       The map does not include the handler for `engine.ConfigDebugPath`. To
       serve that path, register `eng.ConfigDebugHandler()` yourself, only on a
       server that authenticates and authorizes requests.
     - Call `eng.SetupWithManager(mgr, controllerCfg)` before `mgr.Start`. This
       binds Kubernetes endpoint discovery, configures peer discovery, starts
       the data layer runtime and flow-control cross-replica publisher on
       `servingCtx`, registers Kubernetes reconcilers, and adds the config file
       watcher when enabled.
     - Run `eng.Start(serveCtx)` alongside your transport server.
   - **Non-Kubernetes mode (`RunModeNonK8s`)**:
     - Run `eng.Start(serveCtx)` to start polling sources, endpoint discovery,
       cross-replica syncing, the config file watcher, and the metrics logger.
     - Wait on `eng.EndpointDiscovery().Ready()` before opening listeners if
       traffic must not observe an empty datastore.
4. Check health:
   - Call `eng.Ready()` for readiness probes.
   - Call `eng.CheckLiveness()` for liveness probes that exclude plugin and
     discovery readiness.
   - Process-level state such as leader election, graceful drain, and listener
     binding remains in the host binary.
5. Serve requests:
   - Call `eng.NewSession(reqCtx)` for each request and always defer
     `sess.Close(reqCtx)`.
   - Call `sess.OnRequestHeaders(reqCtx, in)` first. When `sess.CallContext()`
     is non-nil, use it for later session calls. Derive any child contexts from
     `sess.CallContext()` to keep the request span, attribution, and logger.
     Keep the `OnRequestBody` context active until the request ends.
   - Pass the complete body to `eng.DecodeRequestBody` before `OnRequestBody`.
     When it returns a decoded body, use that one for `OnRequestBody` and for the
     upstream request.
   - Drive the session with `OnRequestBody`, `OnResponseHeaders`,
     `OnResponseBodyChunk`, and `OnResponseTrailers` (for transports that
     deliver response trailers).
   - Set the request ID and trace context from `sess.CorrelationHeaders()` on a
     reply the adapter builds itself, such as an error response. A reply the
     engine returns as a `LocalReply`, and the mutations `OnResponseHeaders`
     returns, already carry them.

## Offline Configuration Validation

Call `ValidateConfig(ctx, cfg, opts...)` to run configuration, discovery, peer
discovery, plugin stability, data layer, and scheduler checks against an empty
datastore. `ValidateConfig` requires no Kubernetes cluster, modifies no
process-wide settings, and starts no listeners or data sources.

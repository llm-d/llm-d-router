/*
Copyright 2026 The llm-d Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package asyncbroker

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

// asyncMode selects how an opted-in request is served.
type asyncMode string

const (
	// asyncModePassthrough labels the request (objective, fairness id,
	// quota classification) and lets the pipeline serve it normally.
	asyncModePassthrough asyncMode = "passthrough"
	// asyncModeEnqueue enqueues onto the broker and answers 202 with the
	// request id.
	asyncModeEnqueue asyncMode = "enqueue"
	// asyncModeWait enqueues and holds the connection until the result lands
	// or the wait cap expires (then falls back to the enqueue response).
	asyncModeWait asyncMode = "wait"
)

const (
	// defaultModeHeader selects the serving mode when mode_header is not
	// configured.
	defaultModeHeader = "x-llm-d-async-mode"
	// defaultTenantHeader resolves the tenant when tenant_header is not configured.
	defaultTenantHeader = "x-llm-d-tenant"
	// defaultTimeoutHeader carries a per-request deadline when timeout_header is
	// not configured.
	defaultTimeoutHeader = "x-llm-d-request-timeout-seconds"

	defaultAsyncTenant = "default"
	// resultKeyPrefix scopes the per-request result keys the async processor
	// delivers to; see resultKey.
	resultKeyPrefix = "results:req:"

	defaultAsyncTimeoutSecs   = 60
	defaultEnqueueTimeoutSecs = 3600
	// defaultWaitMaxSecs bounds client-requested wait deadlines when no
	// max_seconds is configured: every wait holds a live connection, so an
	// arbitrarily large requested deadline must not pin one for days.
	defaultWaitMaxSecs = 3600

	defaultPrimaryEvalQueue  = "eval:primary"
	defaultShadowEvalQueue   = "eval:shadow"
	defaultShadowQueue       = "shadow-request-sortedset"
	defaultShadowResultsKey  = "shadow-results"
	defaultShadowTimeoutSecs = 3600
)

// asyncRoute maps a request to a broker queue and tier. Empty Model or Tenant
// matches anything; the first matching route wins.
type asyncRoute struct {
	Model  string `json:"model,omitempty"`
	Tenant string `json:"tenant,omitempty"`
	Queue  string `json:"queue,omitempty"`
	Tier   string `json:"tier,omitempty"`
}

// asyncMirroringConfig configures one asynchronous shadow traffic mirror target
// on the async-broker step.
type asyncMirroringConfig struct {
	// RedisURL points at the Redis or Valkey instance (redis://, rediss://,
	// valkey://, valkeys://) holding this shadow pool's llm-d-async queues.
	// Must not point at the same database as the primary broker or another mirror.
	RedisURL string `json:"redis_url"`
	// RedisMode selects the topology: standalone (default), cluster, or sentinel.
	RedisMode string `json:"redis_mode,omitempty"`
	// RedisAddrs lists additional cluster seed nodes or sentinel addresses
	// beyond the host in RedisURL.
	RedisAddrs []string `json:"redis_addrs,omitempty"`
	// RedisMasterName is the sentinel-monitored master (required in sentinel mode).
	RedisMasterName string `json:"redis_master_name,omitempty"`
	// Models optionally restricts this mirror to requests whose incoming model
	// name is in this list (enabling multiple independent model A/B pairs behind
	// one coordinator). Empty matches all models.
	Models []string `json:"models,omitempty"`
	// Routes selects the shadow queue and tier per (model, tenant); first match
	// wins and empty fields match anything.
	Routes       []asyncRoute `json:"routes,omitempty"`
	DefaultQueue string       `json:"default_queue,omitempty"`
	DefaultTier  string       `json:"default_tier,omitempty"`
	// ResultQueue names the shadow llm-d-async result list that the coordinator
	// claims from via ReceiveResult and copies into EvalQueue.
	ResultQueue string `json:"result_queue,omitempty"`
	// EvalQueue names the durable evaluation queue storing this shadow pool's
	// request/response records keyed by tenant-scoped request id.
	EvalQueue string `json:"eval_queue,omitempty"`
	// Headers specifies additional HTTP headers stamped onto mirrored shadow
	// requests (e.g. x-llm-d-pool: shadow for Gateway HTTPRoute selection and
	// x-llm-d-model-name-rewrite for candidate model name rewriting).
	Headers map[string]string `json:"headers,omitempty"`
	// TrafficFraction in [0.0, 1.0] controls the fraction of eligible traffic
	// mirrored to this shadow pool. Defaults to 1.0.
	TrafficFraction *float64 `json:"traffic_fraction,omitempty"`
	// TimeoutSeconds sets the deadline (in seconds) for mirrored shadow copies.
	// Defaults to 3600s so shadow pools scaled to zero have time to scale up
	// before copies expire.
	TimeoutSeconds int64 `json:"timeout_seconds,omitempty"`
}

func (m *asyncMirroringConfig) trafficFraction() float64 {
	if m == nil || m.TrafficFraction == nil {
		return 1.0
	}
	return *m.TrafficFraction
}

func (m *asyncMirroringConfig) route(model, tenant string) (queue, tier string) {
	return matchAsyncRoute(m.Routes, m.DefaultQueue, m.DefaultTier, model, tenant)
}

func (m *asyncMirroringConfig) matchesModel(model string) bool {
	if len(m.Models) == 0 {
		return true
	}
	return slices.Contains(m.Models, model)
}

// targetModel returns the rewritten model name configured via
// x-llm-d-model-name-rewrite (or its deprecated alias) in Headers, or falls
// back to incomingModel when no rewrite header is configured.
func (m *asyncMirroringConfig) targetModel(incomingModel string) string {
	var legacy string
	for k, v := range m.Headers {
		if v == "" {
			continue
		}
		if strings.EqualFold(k, metadata.ModelNameRewriteKey) {
			return v
		}
		if strings.EqualFold(k, metadata.OldModelNameRewriteKey) {
			legacy = v
		}
	}
	if legacy != "" {
		return legacy
	}
	return incomingModel
}

func (m *asyncMirroringConfig) copyDeadline() time.Duration {
	if m.TimeoutSeconds > 0 {
		return time.Duration(m.TimeoutSeconds) * time.Second
	}
	return defaultShadowTimeoutSecs * time.Second
}

// asyncTimeoutBounds holds the default and maximum request deadline for a
// queued mode, in seconds.
type asyncTimeoutBounds struct {
	DefaultSeconds int64 `json:"default_seconds,omitempty"`
	MaxSeconds     int64 `json:"max_seconds,omitempty"`
}

// asyncObjectivePair holds the InferenceObjective names stamped for a tier,
// selected by the request's quota classification.
type asyncObjectivePair struct {
	Reserved string `json:"reserved,omitempty"`
	Overflow string `json:"overflow,omitempty"`
}

// asyncQuotaConfig configures passthrough quota classification. It mirrors
// the async processor's redis-quota gate concurrency mode and key scheme so
// the step and the AP's queue gates draw from the same counters. Queued modes
// are classified by the AP's gates at dequeue and are not counted here.
type asyncQuotaConfig struct {
	// Prefix + Attribute + ":" + tenant forms the counter key, matching the
	// redis-quota gate's fmt.Sprintf("%s%s:%s", prefix, attribute, value).
	Prefix    string `json:"prefix,omitempty"`
	Attribute string `json:"attribute,omitempty"`
	// Limits maps tenant name to reserved concurrency. Tenants without an
	// entry are always classified reserved.
	Limits map[string]int `json:"limits,omitempty"`
	// WindowSeconds is the counter TTL, matching the gate's window.
	WindowSeconds int `json:"window_seconds,omitempty"`
}

// asyncBrokerConfig is the async-broker step configuration, decoded from the
// step's params block.
type asyncBrokerConfig struct {
	// RedisURL points at the primary Redis or Valkey broker (redis://,
	// rediss://, valkey://, valkeys://).
	RedisURL string `json:"redis_url"`
	// RedisMode selects the topology: standalone (default), cluster, or sentinel.
	RedisMode string `json:"redis_mode,omitempty"`
	// RedisAddrs lists additional cluster seed nodes or sentinel addresses
	// beyond the host in RedisURL.
	RedisAddrs []string `json:"redis_addrs,omitempty"`
	// RedisMasterName is the sentinel-monitored master (required in sentinel mode).
	RedisMasterName string `json:"redis_master_name,omitempty"`

	// ModeHeader selects the serving mode per request (default x-llm-d-async-mode).
	ModeHeader string `json:"mode_header,omitempty"`
	// TenantHeader names the header carrying the tenant key (default x-llm-d-tenant).
	TenantHeader string `json:"tenant_header,omitempty"`
	// TimeoutHeader lets clients request a deadline in seconds for the queued
	// modes (default x-llm-d-request-timeout-seconds). Requested deadlines are
	// clamped by the mode's max_seconds.
	TimeoutHeader string `json:"timeout_header,omitempty"`

	// Timeouts holds the deadline bounds per queued mode ("enqueue", "wait").
	// Each field falls back independently when unset: default_seconds to 60
	// for wait and 3600 for enqueue (deferred work legitimately outlives any
	// connection). An unset max_seconds means no clamp for enqueue, but wait
	// holds a live connection per request, so its max defaults to 3600 (or
	// default_seconds when that is configured higher).
	Timeouts map[string]asyncTimeoutBounds `json:"timeouts,omitempty"`
	// WaitCapSeconds, when > 0, bounds how long wait mode holds a connection
	// before falling back to the enqueue response. Unset, the hold runs to
	// the request deadline.
	WaitCapSeconds int64 `json:"wait_cap_seconds,omitempty"`
	// FetchGraceSeconds is the mailbox TTL applied after a delivered fetch,
	// covering lost-response retries. Unset falls back to
	// resultFetchGraceTTL. Zero deletes the result on a delivered fetch.
	// Wait delivery of a success applies the same grace, with a floor of
	// waitGraceFloor.
	FetchGraceSeconds *int64 `json:"fetch_grace_seconds,omitempty"`

	// Routes select the broker queue and tier per request. The queues must
	// not set result_queue_name in the AP's queue config, so the per-request
	// result key routing applies.
	Routes       []asyncRoute `json:"routes,omitempty"`
	DefaultQueue string       `json:"default_queue,omitempty"`
	DefaultTier  string       `json:"default_tier,omitempty"`

	Quota asyncQuotaConfig `json:"quota,omitempty"`

	// ForwardHeaders lists client headers copied onto queued messages and
	// forwarded at dispatch. Defaults to the gateway SLO ordering headers.
	// The mode header and identity headers are rejected here: forwarding the
	// mode header would make AP dispatches re-enter the step, and identity
	// headers are step-owned.
	ForwardHeaders []string `json:"forward_headers,omitempty"`

	// WakeupMode selects how wait mode learns a result has landed.
	// "notify": multiplexed keyspace-notification wake-up (requires Redis
	// notify-keyspace-events to include K and l). "poll": periodic
	// non-destructive polling. "auto" (default): notify when the Redis
	// server's config supports it, else poll.
	WakeupMode string `json:"wakeup_mode,omitempty"`

	// Objectives maps tier -> objective names by classification, stamped on
	// passthrough requests as ObjectiveHeader. Tiers without an entry are not
	// stamped. Queued dispatches are stamped by the AP's merge policy
	// (lane_objectives), not here.
	Objectives      map[string]asyncObjectivePair `json:"objectives,omitempty"`
	ObjectiveHeader string                        `json:"objective_header,omitempty"`
	FairnessHeader  string                        `json:"fairness_header,omitempty"`

	// EvalQueue names the durable evaluation queue storing primary model
	// requests/responses keyed by tenant-scoped request id when mirroring is active.
	EvalQueue string `json:"eval_queue,omitempty"`
	// EvalTransport selects and configures the internal transport backing
	// EvalQueue and each mirror's eval_queue. Defaults to type "redis"
	// reusing the primary Redis client when omitted.
	EvalTransport *evalTransportConfig `json:"eval_transport,omitempty"`
	// MirroringConfig configures one or more asynchronous shadow traffic
	// mirrors (e.g., for concurrent A/B model evaluations).
	MirroringConfig []asyncMirroringConfig `json:"mirroring_config,omitempty"`
}

func (c *asyncBrokerConfig) applyDefaults() {
	if c.ModeHeader == "" {
		c.ModeHeader = defaultModeHeader
	}
	if c.TenantHeader == "" {
		c.TenantHeader = defaultTenantHeader
	}
	if c.TimeoutHeader == "" {
		c.TimeoutHeader = defaultTimeoutHeader
	}
	if c.DefaultQueue == "" {
		c.DefaultQueue = "request-sortedset"
	}
	if c.Quota.Prefix == "" {
		c.Quota.Prefix = "quota:"
	}
	// Matches the AP's redis-quota gate and fairness stamping defaults, so a
	// default-configured coordinator and AP share quota counters and stamp
	// fairness without explicit attribute alignment.
	if c.Quota.Attribute == "" {
		c.Quota.Attribute = "userid"
	}
	if c.Quota.WindowSeconds == 0 {
		c.Quota.WindowSeconds = 300
	}
	if c.WakeupMode == "" {
		c.WakeupMode = "auto"
	}
	if c.ForwardHeaders == nil {
		c.ForwardHeaders = []string{metadata.TTFTSLOHeaderKey, metadata.TPOTSLOHeaderKey}
	}
	if c.ObjectiveHeader == "" {
		c.ObjectiveHeader = metadata.ObjectiveKey
	}
	if c.FairnessHeader == "" {
		c.FairnessHeader = metadata.FlowFairnessIDKey
	}
	if len(c.MirroringConfig) > 0 {
		if c.EvalQueue == "" {
			c.EvalQueue = defaultPrimaryEvalQueue
		}
		if c.EvalTransport == nil {
			c.EvalTransport = &evalTransportConfig{Type: evalTransportTypeRedis}
		} else if c.EvalTransport.Type == "" {
			c.EvalTransport.Type = evalTransportTypeRedis
		}
		for i := range c.MirroringConfig {
			m := &c.MirroringConfig[i]
			if m.DefaultQueue == "" {
				m.DefaultQueue = defaultShadowQueue
			}
			if m.ResultQueue == "" {
				m.ResultQueue = defaultShadowResultsKey
			}
			if m.EvalQueue == "" {
				if len(c.MirroringConfig) == 1 {
					m.EvalQueue = defaultShadowEvalQueue
				} else {
					m.EvalQueue = fmt.Sprintf("%s:%d", defaultShadowEvalQueue, i)
				}
			}
			if m.TrafficFraction == nil {
				defaultFrac := 1.0
				m.TrafficFraction = &defaultFrac
			}
		}
	}
}

func (c *asyncBrokerConfig) validate() error {
	if c.RedisURL == "" {
		return errors.New("redis_url is required")
	}
	if err := validateRedisTopology("", c.RedisURL, c.RedisMode, c.RedisAddrs, c.RedisMasterName); err != nil {
		return err
	}
	switch c.WakeupMode {
	case "auto", "notify", "poll":
	default:
		return fmt.Errorf("wakeup_mode must be auto, notify, or poll, got %q", c.WakeupMode)
	}
	if c.WakeupMode == "notify" && normalizeRedisMode(c.RedisMode) == redisModeCluster {
		return errors.New("wakeup_mode notify is not supported with redis_mode cluster; use auto or poll")
	}
	if c.FetchGraceSeconds != nil && *c.FetchGraceSeconds < 0 {
		return fmt.Errorf("fetch_grace_seconds must not be negative, got %d", *c.FetchGraceSeconds)
	}
	if c.WaitCapSeconds < 0 {
		return fmt.Errorf("wait_cap_seconds must not be negative, got %d", c.WaitCapSeconds)
	}
	for mode, b := range c.Timeouts {
		if mode != string(asyncModeEnqueue) && mode != string(asyncModeWait) {
			return fmt.Errorf("timeouts keys must be enqueue or wait, got %q", mode)
		}
		if b.DefaultSeconds < 0 || b.MaxSeconds < 0 {
			return fmt.Errorf("timeouts.%s: seconds must not be negative", mode)
		}
		if b.MaxSeconds > 0 && b.DefaultSeconds > b.MaxSeconds {
			return fmt.Errorf("timeouts.%s: default_seconds %d exceeds max_seconds %d", mode, b.DefaultSeconds, b.MaxSeconds)
		}
	}
	primaryCluster := normalizeRedisMode(c.RedisMode) == redisModeCluster
	if c.Quota.WindowSeconds < 0 {
		return fmt.Errorf("quota.window_seconds must not be negative, got %d", c.Quota.WindowSeconds)
	}
	for tenant, limit := range c.Quota.Limits {
		if limit < 0 {
			return fmt.Errorf("quota.limits.%s must not be negative, got %d", tenant, limit)
		}
		if primaryCluster {
			counterKey := fmt.Sprintf("%s%s:%s", c.Quota.Prefix, c.Quota.Attribute, tenant)
			if err := validateClusterSlotKey("quota.limits."+tenant, counterKey); err != nil {
				return err
			}
		}
	}
	if primaryCluster && len(c.Quota.Limits) == 0 {
		if err := validateClusterSlotKey("quota", c.Quota.Prefix+c.Quota.Attribute); err != nil {
			return err
		}
	}
	for _, h := range c.ForwardHeaders {
		// The mode header must never ride a queued message: the AP forwards
		// message headers at dispatch, and a forwarded mode header would make
		// the dispatched request re-enter the step. Identity headers are
		// stamped by the step or the AP and cannot be forwarded from clients.
		for _, banned := range []string{c.ModeHeader, c.ObjectiveHeader, c.FairnessHeader} {
			if strings.EqualFold(h, banned) {
				return fmt.Errorf("forward_headers must not include %s", h)
			}
		}
	}
	if len(c.MirroringConfig) > 0 {
		if c.EvalTransport != nil {
			if err := validateEvalTransportType(c.EvalTransport.Type); err != nil {
				return err
			}
		}
		primaryEndpoints, err := redisEndpointKeys(c.RedisURL, c.RedisMode, c.RedisAddrs, c.RedisMasterName)
		if err != nil {
			return fmt.Errorf("invalid redis_url: %w", err)
		}
		seenRedis := make(map[string]string, len(primaryEndpoints))
		for _, ep := range primaryEndpoints {
			seenRedis[ep] = "primary redis_url"
		}
		evalCluster := c.evalTransportUsesCluster()
		if evalCluster {
			if err := validateClusterSlotKey("eval_queue", c.EvalQueue); err != nil {
				return err
			}
		}
		seenEvalQueues := map[string]string{c.EvalQueue: "eval_queue"}
		var seenReadyLists map[string]string
		if evalCluster {
			seenReadyLists = map[string]string{evalReadyListKey(c.EvalQueue, true): "eval_queue"}
		}
		for i := range c.MirroringConfig {
			m := &c.MirroringConfig[i]
			prefix := fmt.Sprintf("mirroring_config[%d]", i)
			if m.RedisURL == "" {
				return fmt.Errorf("%s.redis_url is required", prefix)
			}
			if err := validateRedisTopology(prefix+".", m.RedisURL, m.RedisMode, m.RedisAddrs, m.RedisMasterName); err != nil {
				return err
			}
			shadowEndpoints, err := redisEndpointKeys(m.RedisURL, m.RedisMode, m.RedisAddrs, m.RedisMasterName)
			if err != nil {
				return fmt.Errorf("%s.redis_url: %w", prefix, err)
			}
			for _, ep := range shadowEndpoints {
				if other, dup := seenRedis[ep]; dup {
					return fmt.Errorf("%s.redis_url must not share the same Redis database as %s (%s)", prefix, other, ep)
				}
			}
			for _, ep := range shadowEndpoints {
				seenRedis[ep] = prefix + ".redis_url"
			}

			frac := m.trafficFraction()
			if frac < 0 || frac > 1 || frac != frac {
				return fmt.Errorf("%s.traffic_fraction must be between 0.0 and 1.0, got %v", prefix, frac)
			}
			if m.TimeoutSeconds < 0 {
				return fmt.Errorf("%s.timeout_seconds must not be negative, got %d", prefix, m.TimeoutSeconds)
			}
			if evalCluster {
				if err := validateClusterSlotKey(prefix+".eval_queue", m.EvalQueue); err != nil {
					return err
				}
			}
			if other, dup := seenEvalQueues[m.EvalQueue]; dup {
				return fmt.Errorf("%s.eval_queue must differ from %s, both are %q", prefix, other, m.EvalQueue)
			}
			seenEvalQueues[m.EvalQueue] = prefix + ".eval_queue"
			if evalCluster {
				readyKey := evalReadyListKey(m.EvalQueue, true)
				if other, dup := seenReadyLists[readyKey]; dup {
					return fmt.Errorf("%s.eval_queue ready list %q collides with %s in Redis cluster mode", prefix, readyKey, other)
				}
				seenReadyLists[readyKey] = prefix + ".eval_queue"
			}
			for idx, modelName := range m.Models {
				if strings.TrimSpace(modelName) == "" {
					return fmt.Errorf("%s.models[%d] must not be empty", prefix, idx)
				}
			}
			for k := range m.Headers {
				if strings.EqualFold(k, c.ModeHeader) {
					return fmt.Errorf("%s.headers must not include %s", prefix, k)
				}
			}
		}
	}
	return nil
}

func (c *asyncBrokerConfig) evalTransportUsesCluster() bool {
	if c.EvalTransport != nil && c.EvalTransport.Params != nil {
		if rawURL, ok := c.EvalTransport.Params["redis_url"].(string); ok && rawURL != "" {
			rawMode, _ := c.EvalTransport.Params["redis_mode"].(string)
			return normalizeRedisMode(rawMode) == redisModeCluster
		}
	}
	return normalizeRedisMode(c.RedisMode) == redisModeCluster
}

// fetchGrace resolves the mailbox TTL applied after a delivered fetch, per
// FetchGraceSeconds.
func (c *asyncBrokerConfig) fetchGrace() time.Duration {
	if c.FetchGraceSeconds == nil {
		return resultFetchGraceTTL
	}
	// Clamp before scaling: a value above maxTimeoutSeconds would overflow
	// time.Duration to a negative TTL.
	return time.Duration(min(*c.FetchGraceSeconds, maxTimeoutSeconds)) * time.Second
}

// waitCap resolves WaitCapSeconds to a duration, or 0 when no cap is set. The
// value is clamped before scaling so a very large cap cannot overflow
// time.Duration to a negative one.
func (c *asyncBrokerConfig) waitCap() time.Duration {
	if c.WaitCapSeconds <= 0 {
		return 0
	}
	return time.Duration(min(c.WaitCapSeconds, maxTimeoutSeconds)) * time.Second
}

// waitGrace resolves the mailbox TTL applied after a wait delivery of a
// success: the fetch grace, raised to waitGraceFloor so that a zero or short
// grace does not reclaim the result under other waiters attached to the same
// id.
func (c *asyncBrokerConfig) waitGrace() time.Duration {
	return max(c.fetchGrace(), waitGraceFloor)
}

// timeoutBounds resolves the deadline bounds for a queued mode, applying the
// fallbacks documented on the Timeouts field. Each field falls back
// independently, so a partial timeouts entry (say, only max_seconds) never
// disturbs the other field's default.
func (c *asyncBrokerConfig) timeoutBounds(m asyncMode) asyncTimeoutBounds {
	b := c.Timeouts[string(m)]
	if b.DefaultSeconds <= 0 {
		if m == asyncModeEnqueue {
			b.DefaultSeconds = defaultEnqueueTimeoutSecs
		} else {
			b.DefaultSeconds = defaultAsyncTimeoutSecs
		}
	}
	if m == asyncModeWait && b.MaxSeconds == 0 {
		b.MaxSeconds = defaultWaitMaxSecs
		if b.DefaultSeconds > b.MaxSeconds {
			b.MaxSeconds = b.DefaultSeconds
		}
	}
	return b
}

// route returns the queue and tier for a (model, tenant) pair.
func (c *asyncBrokerConfig) route(model, tenant string) (queue, tier string) {
	return matchAsyncRoute(c.Routes, c.DefaultQueue, c.DefaultTier, model, tenant)
}

func matchAsyncRoute(routes []asyncRoute, defaultQueue, defaultTier, model, tenant string) (queue, tier string) {
	for _, r := range routes {
		if (r.Model == "" || r.Model == model) && (r.Tenant == "" || r.Tenant == tenant) {
			q, t := r.Queue, r.Tier
			if q == "" {
				q = defaultQueue
			}
			if t == "" {
				t = defaultTier
			}
			return q, t
		}
	}
	return defaultQueue, defaultTier
}

// parseAsyncBrokerConfig decodes the step's params block into a validated
// config. Params arrive as the viper-decoded map; the JSON round-trip gives
// typed decoding with unknown-key rejection.
func parseAsyncBrokerConfig(params map[string]any) (*asyncBrokerConfig, error) {
	clean := make(map[string]any, len(params))
	for k, v := range params {
		clean[k] = v
	}
	// The entrypoint injects connector and format defaults into every step's
	// params; they are not async-broker settings.
	delete(clean, steps.ParamKVConnector)
	delete(clean, steps.ParamKVConnectorParams)
	delete(clean, steps.ParamECConnector)
	delete(clean, config.ParamWorkerFormat)
	delete(clean, config.ParamUseOpenAIFormat)

	raw, err := json.Marshal(clean)
	if err != nil {
		return nil, fmt.Errorf("invalid params: %w", err)
	}
	var cfg asyncBrokerConfig
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&cfg); err != nil {
		return nil, fmt.Errorf("invalid params: %w", err)
	}
	cfg.applyDefaults()
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	return &cfg, nil
}

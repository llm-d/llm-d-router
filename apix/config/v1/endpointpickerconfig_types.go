/*
Copyright 2025 The Kubernetes Authors.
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

package v1

import (
	"encoding/json"
	"fmt"
	"strings"

	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

const nilString = "<nil>"

// +kubebuilder:object:root=true

// EndpointPickerConfig is the Schema for the endpointpickerconfigs API
type EndpointPickerConfig struct {
	metav1.TypeMeta `json:",inline"`

	// +optional
	// FeatureGates is a set of flags that toggle optional EPP features. Each entry is a gate name,
	// optionally suffixed with "=true" or "=false" (a bare name means "=true"). Gates carry
	// per-gate defaults that apply when omitted; some default to enabled.
	FeatureGates FeatureGates `json:"featureGates,omitempty"`

	// +required
	// +kubebuilder:validation:Required
	// Plugins is the list of plugins that will be instantiated.
	Plugins []PluginSpec `json:"plugins"`

	// +required
	// +kubebuilder:validation:Required
	// SchedulingProfiles is the list of named SchedulingProfiles
	// that will be created.
	SchedulingProfiles []SchedulingProfile `json:"schedulingProfiles"`

	// +optional
	// DataLayer configures the DataLayer. It is required if the new DataLayer is enabled.
	DataLayer *DataLayerConfig `json:"dataLayer"`

	// +optional
	// FlowControl configures the Flow Control layer.
	// This configuration is only respected if the "flowControl" FeatureGate is enabled.
	FlowControl *FlowControlConfig `json:"flowControl,omitempty"`

	// +optional
	// RequestHandler specifies the handling logic used by the EPP to process incoming requests.
	RequestHandler *RequestHandlerConfig `json:"requestHandler,omitempty"`

	// +optional
	// Metrics configures the EPP's own metric collectors. These are process-wide
	// and are built once at startup, so they are configured here rather than on a
	// plugin.
	Metrics *MetricsConfig `json:"metrics,omitempty"`
}

func (cfg EndpointPickerConfig) String() string {
	var parts []string
	if len(cfg.FeatureGates) > 0 {
		parts = append(parts, fmt.Sprintf("FeatureGates: %s", cfg.FeatureGates))
	}
	if len(cfg.Plugins) > 0 {
		parts = append(parts, fmt.Sprintf("Plugins: %v", cfg.Plugins))
	}
	if len(cfg.SchedulingProfiles) > 0 {
		parts = append(parts, fmt.Sprintf("SchedulingProfiles: %v", cfg.SchedulingProfiles))
	}
	if cfg.DataLayer != nil {
		parts = append(parts, fmt.Sprintf("DataLayer: %v", cfg.DataLayer))
	}
	if cfg.FlowControl != nil {
		parts = append(parts, fmt.Sprintf("FlowControl: %v", cfg.FlowControl))
	}
	if cfg.RequestHandler != nil {
		parts = append(parts, fmt.Sprintf("RequestHandler: %v", cfg.RequestHandler))
	}
	if cfg.Metrics != nil {
		parts = append(parts, fmt.Sprintf("Metrics: %v", cfg.Metrics))
	}
	return "{" + strings.Join(parts, ", ") + "}"
}

// PluginSpec contains the information that describes a plugin that
// will be instantiated.
type PluginSpec struct {
	// +optional
	// Name provides a name for plugin entries to reference. If
	// omitted, the value of the Plugin's Type field will be used.
	Name string `json:"name"`

	// +required
	// +kubebuilder:validation:Required
	// Type specifies the plugin type to be instantiated.
	Type string `json:"type"`

	// +optional
	// Parameters are the set of parameters to be passed to the plugin's
	// factory function. The factory function is responsible
	// to parse the parameters.
	Parameters json.RawMessage `json:"parameters"`
}

func (ps PluginSpec) String() string {
	var parts []string
	if ps.Name != "" {
		parts = append(parts, "Name: "+ps.Name)
	}
	parts = append(parts, "Type: "+ps.Type)
	if len(ps.Parameters) > 0 {
		parts = append(parts, "Parameters: "+string(ps.Parameters))
	}
	return "{" + strings.Join(parts, ", ") + "}"
}

// SchedulingProfile contains the information to create a SchedulingProfile
// entry to be used by the scheduler.
type SchedulingProfile struct {
	// +kubebuilder:validation:Required
	// Name specifies the name of this SchedulingProfile
	Name string `json:"name"`

	// +required
	// +kubebuilder:validation:Required
	// Plugins is the list of plugins for this SchedulingProfile. They are assigned
	// to the appropriate "slots" based on their type.
	Plugins []SchedulingPlugin `json:"plugins"`
}

func (sp SchedulingProfile) String() string {
	var parts []string
	parts = append(parts, "Name: "+sp.Name)
	if len(sp.Plugins) > 0 {
		parts = append(parts, fmt.Sprintf("Plugins: %v", sp.Plugins))
	}
	return "{" + strings.Join(parts, ", ") + "}"
}

// SchedulingPlugin describes a plugin that will be associated with a
// SchedulingProfile entry.
type SchedulingPlugin struct {
	// +required
	// +kubebuilder:validation:Required
	// PluginRef specifies a particular Plugin instance to be associated with
	// this SchedulingProfile. The reference is to the name of an
	// entry of the Plugins defined in the configuration's Plugins
	// section
	PluginRef string `json:"pluginRef"`

	// +optional
	// Weight is the weight to be used if this plugin is a Scorer.
	Weight *float64 `json:"weight"`
}

func (sp SchedulingPlugin) String() string {
	var parts []string
	parts = append(parts, "PluginRef: "+sp.PluginRef)
	if sp.Weight != nil {
		parts = append(parts, fmt.Sprintf("Weight: %.2f", *sp.Weight))
	}
	return "{" + strings.Join(parts, ", ") + "}"
}

// FeatureGates is a set of flags that toggle optional EPP features ("name", "name=true", or
// "name=false"); omitted gates use their registered defaults.
type FeatureGates []string

func (fg FeatureGates) String() string {
	if fg == nil {
		return "{}"
	}

	builder := strings.Builder{}
	for _, gate := range fg {
		builder.WriteString(gate + ",")
	}

	result := builder.String()
	if len(result) > 0 {
		result = result[:len(result)-1]
	}
	return "{" + result + "}"
}

// SaturationDetectorConfig contains the configuration for a saturation detector.
type SaturationDetectorConfig struct {
	// +optional
	// PluginRef specifies the name of the plugin instance to use for saturation detection.
	// The reference is to the name of an entry of the Plugins defined in the configuration's Plugins section.
	// If unspecified, "utilization-detector" is used by default.
	PluginRef string `json:"pluginRef,omitempty"`
}

func (sdc *SaturationDetectorConfig) String() string {
	if sdc == nil {
		return nilString
	}
	return fmt.Sprintf("{PluginRef: %s}", sdc.PluginRef)
}

// DataLayerConfig contains the configuration of the DataLayer feature
type DataLayerConfig struct {
	// +optional
	// InjectDefaults controls automatic injection of the default metrics source and extractor.
	// Defaults to true when omitted. Set to false to disable all default source injection.
	InjectDefaults *bool `json:"injectDefaults,omitempty"`
	// +optional
	// Sources is the list of sources to define to the DataLayer
	Sources []DataLayerSource `json:"sources,omitempty"`
	// +optional
	// Discovery groups configuration for all discovery plugins (endpoint discovery
	// and peer discovery). If omitted, the EPP uses Kubernetes-based discovery for
	// endpoints and disables peer discovery.
	Discovery *DiscoveryConfig `json:"discovery,omitempty"`
	// +optional
	// CrossReplica groups the settings that publish local per-endpoint state to
	// other EPP replicas and read theirs back. If omitted, no cross-replica syncer
	// is used and plugins that read cross-replica state fall back to local data.
	// Independent of flowControl.crossReplica.
	CrossReplica *CrossReplicaConfig `json:"crossReplica,omitempty"`
}

func (dlc *DataLayerConfig) String() string {
	if dlc == nil {
		return nilString
	}
	return fmt.Sprintf("{Sources: %v, Discovery: %v, CrossReplica: %v}",
		dlc.Sources, dlc.Discovery, dlc.CrossReplica)
}

// CrossReplicaConfig configures publication of local state to peer EPP replicas.
type CrossReplicaConfig struct {
	// +optional
	// SyncerPluginRef names the plugin instance to use as the cross-EPP cross-replica
	// syncer. The reference is to the name of an entry in the top-level Plugins section.
	SyncerPluginRef string `json:"syncerPluginRef,omitempty"`
	// +optional
	// SyncInterval is the cadence at which each replica publishes its local
	// per-endpoint state to the cross-replica syncer. This cadence is independent of
	// the datalayer polling interval. If omitted, a default is used.
	SyncInterval *metav1.Duration `json:"syncInterval,omitempty"`
	// +optional
	// PublishTimeout bounds one endpoint publish (shared by its concurrent
	// contributor writes), or one batch chunk per contributor when the syncer
	// supports batching. If omitted, a default is used.
	PublishTimeout *metav1.Duration `json:"publishTimeout,omitempty"`
}

func (crc *CrossReplicaConfig) String() string {
	if crc == nil {
		return nilString
	}

	var parts []string
	if crc.SyncerPluginRef != "" {
		parts = append(parts, "SyncerPluginRef: "+crc.SyncerPluginRef)
	}
	if crc.SyncInterval != nil {
		parts = append(parts, fmt.Sprintf("SyncInterval: %s", crc.SyncInterval.Duration))
	}
	if crc.PublishTimeout != nil {
		parts = append(parts, fmt.Sprintf("PublishTimeout: %s", crc.PublishTimeout.Duration))
	}
	return "{" + strings.Join(parts, ", ") + "}"
}

// DiscoveryConfig groups endpoint and peer discovery plugin references.
type DiscoveryConfig struct {
	// +optional
	// Endpoints specifies which EndpointDiscovery plugin to use for populating the
	// endpoint datastore. When set, the EPP bypasses Kubernetes CRD reconcilers and
	// relies entirely on the referenced plugin to enumerate and track inference
	// endpoints. This enables running the EPP without a Kubernetes cluster.
	Endpoints *EndpointDiscoveryConfig `json:"endpoints,omitempty"`
	// +optional
	// Peers specifies which PeerDiscovery plugin to use for discovering
	// peer EPP replicas. If omitted, peer discovery is disabled.
	Peers *PeerDiscoveryConfig `json:"peers,omitempty"`
}

func (dc *DiscoveryConfig) String() string {
	if dc == nil {
		return nilString
	}
	return fmt.Sprintf("{Endpoints: %v, Peers: %v}", dc.Endpoints, dc.Peers)
}

// EndpointDiscoveryConfig references the EndpointDiscovery plugin to use.
type EndpointDiscoveryConfig struct {
	// +required
	// +kubebuilder:validation:Required
	// PluginRef is the name of the plugin instance (from the Plugins list) that
	// implements EndpointDiscovery.
	PluginRef string `json:"pluginRef"`
}

func (edc *EndpointDiscoveryConfig) String() string {
	if edc == nil {
		return nilString
	}
	return fmt.Sprintf("{PluginRef: %s}", edc.PluginRef)
}

// PeerDiscoveryConfig references the PeerDiscovery plugin to use.
type PeerDiscoveryConfig struct {
	// +required
	// +kubebuilder:validation:Required
	// PluginRef is the name of the plugin instance (from the Plugins list) that
	// implements PeerDiscovery.
	PluginRef string `json:"pluginRef"`
}

func (pdc *PeerDiscoveryConfig) String() string {
	if pdc == nil {
		return nilString
	}
	return fmt.Sprintf("{PluginRef: %s}", pdc.PluginRef)
}

// DataLayerSource contains the configuration of a DataSource of the DataLayer feature
type DataLayerSource struct {
	// +required
	// +kubebuilder:validation:Required
	// PluginRef specifies a particular Plugin instance to be associated with
	// this Source. The reference is to the name of an entry of the Plugins
	// defined in the configuration's Plugins section
	PluginRef string `json:"pluginRef"`

	// +required
	// +kubebuilder:validation:Required
	// Extractors specifies the list of Plugin instances to be associated with
	// this Source. The entries are references to the names of entries of the Plugins
	// defined in the configuration's Plugins section
	Extractors []DataLayerExtractor `json:"extractors"`
}

func (dls DataLayerSource) String() string {
	var parts []string
	parts = append(parts, "PluginRef: "+dls.PluginRef)
	if len(dls.Extractors) > 0 {
		parts = append(parts, fmt.Sprintf("Extractors: %v", dls.Extractors))
	}
	return "{" + strings.Join(parts, ", ") + "}"
}

// DataLayerExtractor contains the configuration of an Extractor of the DataLayer feature
type DataLayerExtractor struct {
	// +required
	// +kubebuilder:validation:Required
	// PluginRef specifies a particular Plugin instance to be associated with
	// this Extractor. The reference is to the name of an entry of the Plugins
	// defined in the configuration's Plugins section
	PluginRef string `json:"pluginRef"`
}

func (dle DataLayerExtractor) String() string {
	return fmt.Sprintf("{PluginRef: %s}", dle.PluginRef)
}

// BodyFieldsSanitizationPolicy controls how caller-supplied router-owned body
// fields are handled on incoming requests.
// +kubebuilder:validation:Enum=strip;reject;trustCaller
type BodyFieldsSanitizationPolicy string

const (
	// BodyFieldsSanitizationPolicyStrip removes caller-supplied router-owned
	// body fields (default).
	BodyFieldsSanitizationPolicyStrip BodyFieldsSanitizationPolicy = "strip"
	// BodyFieldsSanitizationPolicyReject rejects external text-route requests
	// carrying caller-supplied router-owned body fields with 400 Bad Request,
	// and strips transfer fields on other non-render routes.
	BodyFieldsSanitizationPolicyReject BodyFieldsSanitizationPolicy = "reject"
	// BodyFieldsSanitizationPolicyTrustCaller preserves caller-supplied fields
	// when a trusted ingress sits in front of the component.
	BodyFieldsSanitizationPolicyTrustCaller BodyFieldsSanitizationPolicy = "trustCaller"
)

// TrustedCallerAuthConfig configures HMAC-SHA256 caller authentication so the
// EPP can preserve router-owned body fields from a trusted caller such as the
// Coordinator while still sanitizing requests from other callers.
type TrustedCallerAuthConfig struct {
	// +optional
	// SecretEnv names the environment variable holding the shared HMAC secret.
	// Newline-separated non-empty lines (each at least 32 bytes) are accepted
	// as distinct keys to support key rotation. Mutually exclusive with
	// SecretFile.
	SecretEnv string `json:"secretEnv,omitempty"`

	// +optional
	// SecretFile is the path to a file holding the shared HMAC secret, such as a
	// mounted Kubernetes Secret. Newline-separated non-empty lines (each at
	// least 32 bytes) are accepted as distinct keys to support key rotation.
	// Mutually exclusive with SecretEnv.
	SecretFile string `json:"secretFile,omitempty"`

	// +optional
	// MaxClockSkew bounds the allowed timestamp difference between the signing
	// caller and the EPP. Defaults to 60s when omitted. Must be at least 1s.
	MaxClockSkew *metav1.Duration `json:"maxClockSkew,omitempty"`
}

func (tcac *TrustedCallerAuthConfig) String() string {
	if tcac == nil {
		return nilString
	}
	var parts []string
	if tcac.SecretEnv != "" {
		parts = append(parts, "SecretEnv: "+tcac.SecretEnv)
	}
	if tcac.SecretFile != "" {
		parts = append(parts, "SecretFile: "+tcac.SecretFile)
	}
	if tcac.MaxClockSkew != nil {
		parts = append(parts, fmt.Sprintf("MaxClockSkew: %s", tcac.MaxClockSkew.Duration))
	}
	return "{" + strings.Join(parts, ", ") + "}"
}

// RequestHandlerConfig contains the configuration for incoming request handling.
type RequestHandlerConfig struct {
	// +optional
	// Parsers specifies the parsing plugins used by the EPP to process protocol messages.
	// If unspecified, default parsing behavior will be applied.
	Parsers []ParserConfig `json:"parsers,omitempty"`

	// +optional
	// PropagatePriority, when true, lets the EPP inject the resolved request
	// priority into the outbound request body's top-level "priority" field so the
	// backend's native priority scheduler can consume it. It is off by default:
	// when disabled the request body is forwarded unchanged.
	PropagatePriority bool `json:"propagatePriority,omitempty"`

	// +optional
	// ComposeFairnessIDs, when true, lets the EPP combine a request's
	// fairness-ID header (the tenant identity) with its agent-identity attribute
	// (the session identity) into a single "<tenant>/<session>" flow key. It is
	// off by default: the fairness-ID header wins and the session identity does
	// not key the flow. When enabled, "%" and "/" in the header are
	// percent-encoded so the tenant part stays unambiguous.
	ComposeFairnessIDs bool `json:"composeFairnessIDs,omitempty"`

	// +optional
	// RequestStreamUsage, when true, lets the EPP add
	// stream_options.include_usage to a streamed OpenAI chat completions,
	// completions or vLLM /inference/v1/generate request that does not ask for
	// usage, so the model server reports the token usage that the EPP's token
	// metrics and usage-reading plugins depend on. The EPP removes the usage-only
	// frame this adds from the response before it reaches the client. It is off
	// by default: when disabled the request body is forwarded unchanged.
	RequestStreamUsage bool `json:"requestStreamUsage,omitempty"`

	// +optional
	// ForwardInputControlHeaders, when true, lets the EPP pass the client's
	// input-control headers (objective, fairness ID, TTL, ...) to the chosen
	// endpoint unchanged instead of stripping them. Set it only on a multi-cluster
	// hub, whose endpoints are cluster EPPs that apply those headers themselves.
	// It is off by default: a model server has no use for them.
	ForwardInputControlHeaders bool `json:"forwardInputControlHeaders,omitempty"`

	// +optional
	// BodyFieldsSanitizationPolicy controls how the EPP handles caller-supplied
	// router-owned body fields (prompt_token_ids, prompt_render_fingerprint,
	// render_fingerprint, kv_transfer_params, ec_transfer_params, input_ids,
	// bootstrap_host, bootstrap_port, and bootstrap_room).
	//
	// - "strip" (default): removes those fields on external text routes and
	//   removes kv_transfer_params, ec_transfer_params, bootstrap_host,
	//   bootstrap_port, and bootstrap_room on non-render routes.
	// - "reject": rejects external text-route requests carrying any of those
	//   fields with 400 Bad Request, and strips transfer fields on other
	//   non-render routes.
	// - "trustCaller": preserves caller-supplied fields. Enable this only when a
	//   trusted ingress component such as the Coordinator sits in front of the
	//   EPP and sanitizes external client requests.
	BodyFieldsSanitizationPolicy BodyFieldsSanitizationPolicy `json:"bodyFieldsSanitizationPolicy,omitempty"`

	// +optional
	// TrustedCallerAuth configures shared-secret HMAC verification for trusted
	// internal callers such as the Coordinator. When a request carrying
	// router-owned body fields presents a valid x-llm-d-trusted-caller-auth
	// signature, the EPP preserves those fields without disabling sanitization
	// for other callers. Cannot be combined with bodyFieldsSanitizationPolicy:
	// trustCaller.
	TrustedCallerAuth *TrustedCallerAuthConfig `json:"trustedCallerAuth,omitempty"`

	// +optional
	// HTTPAllowedPaths adds exact client HTTP paths to the supported API
	// paths and the paths claimed by active parsers.
	HTTPAllowedPaths []string `json:"httpAllowedPaths,omitempty"`

	// +optional
	// GRPCAllowedMethods names gRPC methods that a client may call in addition
	// to the methods that a parser claims and the health checks
	// (/grpc.health.v1.Health/Check, /grpc.health.v1.Health/Watch,
	// /sglang.api.v1.SglangService/HealthCheck, and
	// /vllm.grpc.engine.VllmEngine/HealthCheck). The EPP answers a call to any
	// other gRPC method with PERMISSION_DENIED, because a model server serves
	// admin RPCs on its generation port. Each entry is a full method name, for
	// example "/vllm.Control/GetModelInfo".
	GRPCAllowedMethods []string `json:"grpcAllowedMethods,omitempty"`

	// +optional
	// DataProducers lists DataProducer plugins that run during request
	// handling, on the located endpoints before screeners. A DataProducer not
	// listed runs on the screened endpoints before admission and scheduling,
	// unless a screener or a listed producer consumes its data, directly or
	// through other producers; such a producer runs before screeners too.
	//
	// Each producer instance runs once per request, in one of the two phases;
	// producers do not run per scheduling profile. Data a producer writes
	// during request handling stays on the request and its endpoints, so
	// screeners, the remaining producers, admitters, and scheduling profile
	// plugins such as filters and scorers all read it from that one run, on the
	// endpoints the screeners keep. To also produce the data after screening,
	// configure a second instance under another name. That instance stays in
	// the later phase only if its data key differs from the listed instance's,
	// for example a key scoped by producer name as approx-prefix-cache-producer
	// uses, because every producer of a key that a screener or a listed
	// producer consumes runs before screeners.
	DataProducers []DataProducerConfig `json:"dataProducers,omitempty"`
}

func (rhc *RequestHandlerConfig) String() string {
	if rhc == nil {
		return nilString
	}
	var parts []string
	if len(rhc.Parsers) > 0 {
		parserStrs := make([]string, len(rhc.Parsers))
		for i := range rhc.Parsers {
			parserStrs[i] = rhc.Parsers[i].String()
		}
		parts = append(parts, fmt.Sprintf("Parsers: [%s]", strings.Join(parserStrs, ", ")))
	}
	if rhc.PropagatePriority {
		parts = append(parts, "PropagatePriority: true")
	}
	if rhc.ComposeFairnessIDs {
		parts = append(parts, "ComposeFairnessIDs: true")
	}
	if rhc.RequestStreamUsage {
		parts = append(parts, "RequestStreamUsage: true")
	}
	if rhc.ForwardInputControlHeaders {
		parts = append(parts, "ForwardInputControlHeaders: true")
	}
	if rhc.BodyFieldsSanitizationPolicy != "" {
		parts = append(parts, fmt.Sprintf("BodyFieldsSanitizationPolicy: %s", rhc.BodyFieldsSanitizationPolicy))
	}
	if rhc.TrustedCallerAuth != nil {
		parts = append(parts, fmt.Sprintf("TrustedCallerAuth: %v", rhc.TrustedCallerAuth))
	}
	if len(rhc.HTTPAllowedPaths) > 0 {
		parts = append(parts, fmt.Sprintf("HTTPAllowedPaths: [%s]", strings.Join(rhc.HTTPAllowedPaths, ", ")))
	}
	if len(rhc.GRPCAllowedMethods) > 0 {
		parts = append(parts, fmt.Sprintf("GRPCAllowedMethods: [%s]", strings.Join(rhc.GRPCAllowedMethods, ", ")))
	}
	if len(rhc.DataProducers) > 0 {
		producerStrs := make([]string, len(rhc.DataProducers))
		for i := range rhc.DataProducers {
			producerStrs[i] = rhc.DataProducers[i].String()
		}
		parts = append(parts, fmt.Sprintf("DataProducers: [%s]", strings.Join(producerStrs, ", ")))
	}
	return "{" + strings.Join(parts, ", ") + "}"
}

func (pc *ParserConfig) String() string {
	if pc == nil {
		return nilString
	}
	return fmt.Sprintf("{PluginRef: %s}", pc.PluginRef)
}

// MetricsConfig configures the EPP's own metrics. The histograms it covers are
// process-wide singletons created once during metric registration, so the
// settings here are read before that registration and cannot be changed later.
type MetricsConfig struct {
	// +optional
	// RequestTPOTBuckets overrides the bucket edges, in seconds, of the
	// request_streaming_tpot_seconds histogram. Omitted or empty keeps the
	// built-in edges. Edges must be finite, positive and strictly increasing;
	// the +Inf bucket is implicit. Every added edge is one more time series per
	// label combination.
	RequestTPOTBuckets []float64 `json:"requestTPOTBuckets,omitempty"`

	// +optional
	// RequestITLBuckets overrides the bucket edges, in seconds, of the
	// request_streaming_itl_seconds histogram, under the same rules and the same
	// cardinality cost as RequestTPOTBuckets.
	RequestITLBuckets []float64 `json:"requestITLBuckets,omitempty"`
}

func (mc *MetricsConfig) String() string {
	var parts []string
	if len(mc.RequestTPOTBuckets) > 0 {
		parts = append(parts, fmt.Sprintf("RequestTPOTBuckets: %v", mc.RequestTPOTBuckets))
	}
	if len(mc.RequestITLBuckets) > 0 {
		parts = append(parts, fmt.Sprintf("RequestITLBuckets: %v", mc.RequestITLBuckets))
	}
	return "{" + strings.Join(parts, ", ") + "}"
}

// DataProducerConfig names a DataProducer plugin that runs during request
// handling, before screeners.
type DataProducerConfig struct {
	// +required
	// +kubebuilder:validation:Required
	// PluginRef specifies a particular Plugin instance, by the name of an entry
	// of the Plugins defined in the configuration's Plugins section. The plugin
	// must implement DataProducer.
	PluginRef string `json:"pluginRef"`
}

func (dpc *DataProducerConfig) String() string {
	if dpc == nil {
		return nilString
	}
	return fmt.Sprintf("{PluginRef: %s}", dpc.PluginRef)
}

// ParserConfig contains the configuration for a parser.
type ParserConfig struct {
	// +required
	// +kubebuilder:validation:Required
	// PluginRef specifies a particular Plugin instance to be associated with
	// this Parser. The reference is to the name of an entry of the Plugins
	// defined in the configuration's Plugins section
	// Default: openai-parser
	PluginRef string `json:"pluginRef"`
}

// FlowControlConfig configures the Flow Control layer.
type FlowControlConfig struct {
	// +optional
	// MaxBytes defines the global maximum aggregate byte size of all queued requests across all
	// priority levels. A request that would exceed this limit is rejected even if its priority band
	// has capacity.
	// Accepts standard Kubernetes resource quantities (e.g., "1Gi", "500M").
	// If omitted or "0", it defaults to half of the EPP's --request-body-memory-limit.
	MaxBytes *resource.Quantity `json:"maxBytes,omitempty"`

	// +optional
	// MaxRequests defines the global maximum number of queued requests across all priority levels.
	// A request that would exceed this limit is rejected even if its priority band has capacity.
	// Accepts standard Kubernetes resource quantities (e.g., "100", "1k").
	// If omitted or "0", the limit follows the pool's live request capacity reported by the
	// saturation detector; no global request limit is enforced when no capacity is reported.
	MaxRequests *resource.Quantity `json:"maxRequests,omitempty"`

	// +optional
	// DefaultRequestTTL bounds how long a request may wait in the queue while the candidate pool has
	// endpoints; NoEndpointRequestTTL bounds that wait while it has none.
	// If omitted, it defaults to 60s. This is a queue-wait budget: a request that cannot dispatch
	// within it is shed with a retryable backpressure error rather than served late, and with no
	// client or gateway deadline it is the only bound on waiting against a pool that has endpoints.
	// Where such deadlines exist and fire sooner, they evict the request first (client disconnect).
	// An explicit "0s" disables eviction while the pool has endpoints, and, unless NoEndpointRequestTTL
	// overrides it, while the pool is empty as well: such requests then wait until client disconnect or
	// controller shutdown.
	DefaultRequestTTL *metav1.Duration `json:"defaultRequestTTL,omitempty"`

	// +optional
	// NoEndpointRequestTTL bounds queue wait while the candidate pool has no endpoints, replacing
	// DefaultRequestTTL for as long as that holds. The two regimes want opposite budgets: with no
	// endpoint to dispatch to, waiting is the only path to success and the budget should cover a cold
	// start (image pull plus weight load), whereas a saturated pool should shed early enough to keep
	// time-to-first-token within an SLO. A request that exhausts this budget is evicted as genuine
	// unavailability rather than as backpressure.
	// The budget in force is re-evaluated while the request is queued, so a pool that scales from zero
	// moves its queued requests onto DefaultRequestTTL, and each regime change starts a fresh budget.
	// Total queue wait stays bounded by the longer of the two budgets, plus a short expiry-sweep margin;
	// a regime change grants a fresh budget but does not extend that bound, so a request that changes
	// regime near the bound may be evicted before the fresh budget elapses.
	// If omitted, it follows DefaultRequestTTL, so splitting the regimes is opt-in and a configuration that
	// sets only DefaultRequestTTL keeps that bound in both; it defaults to 60s when neither is set. An
	// explicit "0s" disables eviction while the pool is empty: requests then wait until an endpoint
	// appears, the client disconnects, or the controller shuts down.
	NoEndpointRequestTTL *metav1.Duration `json:"noEndpointRequestTTL,omitempty"`

	// +optional
	// DefaultPriorityBand allows you to define a template for handling traffic with priority levels
	// that are not explicitly configured in `PriorityBands`.
	// This ensures that unforeseen traffic classes are still managed (e.g., given a default capacity
	// limit) rather than being rejected or treated arbitrarily.
	// If not specified, a system-default template is used to dynamically provision bands for new
	// priority levels. This template cascades to the standard `PriorityBandConfig` defaults.
	DefaultPriorityBand *PriorityBandConfig `json:"defaultPriorityBand,omitempty"`

	// +optional
	// DefaultNegativePriorityBand allows you to define a separate template for priority levels
	// strictly below zero. This enables designating negative-priority traffic as sheddable by
	// setting lower capacity limits (e.g., a small maxRequests, so that under saturation the band
	// fills quickly and subsequent requests are rejected immediately rather than queued).
	// Note that a value of "0" is treated as unset, not as zero capacity.
	// If not specified, negative priorities fall back to DefaultPriorityBand.
	DefaultNegativePriorityBand *PriorityBandConfig `json:"defaultNegativePriorityBand,omitempty"`

	// PriorityBands allows you to explicitly define policies (like capacity limits) for specific
	// priority levels. Traffic matching these priorities will be handled according to these rules.
	// If a priority band is not specified, it uses specific defaults.
	PriorityBands []PriorityBandConfig `json:"priorityBands,omitempty"`

	// +optional
	// UsageLimitPolicyPluginRef specifies the UsageLimitPolicy plugin to use for adaptive capacity management.
	// Must reference a named plugin instance defined in the top-level Plugins section.
	// If omitted, a default static policy (threshold=1.0, no gating) is used.
	UsageLimitPolicyPluginRef string `json:"usageLimitPolicyPluginRef,omitempty"`

	// +optional
	// BandSelectionPolicyPluginRef specifies the BandSelectionPolicy plugin that orders priority bands
	// within a dispatch cycle.
	// Must reference a named plugin instance defined in the top-level Plugins section.
	// If omitted, bands are offered a dispatch opportunity from highest to lowest priority.
	BandSelectionPolicyPluginRef string `json:"bandSelectionPolicyPluginRef,omitempty"`

	// +optional
	// SaturationDetector specifies which saturation detector plugin to use for both Admission and
	// Flow Control. If omitted, "utilization-detector" is used by default.
	SaturationDetector *SaturationDetectorConfig `json:"saturationDetector,omitempty"`

	// +optional
	// EnableEviction enables demand-driven in-flight eviction. When higher-priority requests are
	// blocked by pool saturation, lower-priority in-flight requests (priority < 0) may be
	// terminated to reclaim capacity. This setting does not evict queued requests. Pacing and
	// sizing self-configure from the selected saturation detector.
	// Defaults to false.
	EnableEviction bool `json:"enableEviction,omitempty"`

	// +optional
	// CrossReplica publishes this replica's queued requests and bytes per priority band to other
	// EPP replicas. It is independent of dataLayer.crossReplica. Any CrossReplicaSyncer works: the
	// publisher calls Set, or SetBatch when the syncer implements it, and Get to read the peers' band
	// demand after each publish. PublishTimeout bounds one band publish or one batch chunk. If
	// SyncerPluginRef is unset, nothing is published.
	CrossReplica *CrossReplicaConfig `json:"crossReplica,omitempty"`

	// +optional
	// DecodeOnlyAdmission admits a conditional-decode probe (a request carrying "Prefer: if-available") on decode
	// capacity alone when it is classified, before admission, as one the decode worker serves without remote
	// prefill. Such a probe is then not held back while only the prefill stage is saturated. Every other request,
	// and every probe that is not classified, is gated on both stages as before. Requires the flowControl feature
	// gate and one prefix-based-pd-decider with a positive nonCachedTokens. Omitted, the default, disables it.
	DecodeOnlyAdmission *DecodeOnlyAdmissionConfig `json:"decodeOnlyAdmission,omitempty"`
}

// DecodeOnlyAdmissionConfig configures which conditional-decode probes flow control admits on decode capacity
// alone. A probe is classified from the prompt token count known before admission, which only an in-process
// caller that tokenized the prompt (such as cmd/router after its render step) supplies; a probe without it is
// gated on both stages.
type DecodeOnlyAdmissionConfig struct {
	// +optional
	// ShortPromptTokens admits a probe whose prompt has at most this many tokens on decode capacity alone. It must
	// be below the larger of the prefix-based-pd-decider's nonCachedTokens and promptTokens, so the decider
	// forwards every such probe to the decode worker whatever the cache state. 0, the default, disables this class.
	ShortPromptTokens int `json:"shortPromptTokens,omitempty"`

	// +optional
	// CacheHit admits a probe whose estimated uncached suffix is below the decider's nonCachedTokens on decode
	// capacity alone. Omitted, the default, disables this class.
	CacheHit *DecodeOnlyCacheHitConfig `json:"cacheHit,omitempty"`
}

func (c *DecodeOnlyAdmissionConfig) String() string {
	if c == nil {
		return nilString
	}
	return fmt.Sprintf("{ShortPromptTokens: %d, CacheHit: %v}", c.ShortPromptTokens, c.CacheHit)
}

// DecodeOnlyCacheHitConfig configures the cache-hit class of DecodeOnlyAdmissionConfig. The estimate is a
// read-only lookup in the prefix index of the approximate prefix producer the decider reads, best over the decode
// endpoints, so it can be stale or name an endpoint the scheduler does not pick. A wrong estimate is caught by the
// decider, which answers the probe with 204, or costs a local prefill on the decode worker when the index claims
// blocks the worker no longer holds; MaxPromptTokens bounds that local prefill.
type DecodeOnlyCacheHitConfig struct {
	// +required
	// MaxPromptTokens is the largest prompt, in tokens, the cache-hit class admits. It must be positive.
	MaxPromptTokens int `json:"maxPromptTokens"`
}

func (c *DecodeOnlyCacheHitConfig) String() string {
	if c == nil {
		return nilString
	}
	return fmt.Sprintf("{MaxPromptTokens: %d}", c.MaxPromptTokens)
}

func (fcc *FlowControlConfig) String() string {
	if fcc == nil {
		return nilString
	}

	var parts []string
	if fcc.MaxBytes != nil {
		parts = append(parts, fmt.Sprintf("MaxBytes: %d", fcc.MaxBytes.Value()))
	} else {
		parts = append(parts, "MaxBytes: unlimited")
	}

	if fcc.MaxRequests != nil {
		parts = append(parts, fmt.Sprintf("MaxRequests: %d", fcc.MaxRequests.Value()))
	} else {
		parts = append(parts, "MaxRequests: unlimited")
	}

	if fcc.DefaultRequestTTL != nil {
		parts = append(parts, fmt.Sprintf("DefaultRequestTTL: %s", fcc.DefaultRequestTTL.Duration))
	}

	if fcc.NoEndpointRequestTTL != nil {
		parts = append(parts, fmt.Sprintf("NoEndpointRequestTTL: %s", fcc.NoEndpointRequestTTL.Duration))
	}

	if fcc.DefaultPriorityBand != nil {
		parts = append(parts, fmt.Sprintf("DefaultPriorityBand: %v", fcc.DefaultPriorityBand))
	}

	if fcc.DefaultNegativePriorityBand != nil {
		parts = append(parts, fmt.Sprintf("DefaultNegativePriorityBand: %v", fcc.DefaultNegativePriorityBand))
	}

	if len(fcc.PriorityBands) > 0 {
		parts = append(parts, fmt.Sprintf("PriorityBands: %v", fcc.PriorityBands))
	}

	if fcc.UsageLimitPolicyPluginRef != "" {
		parts = append(parts, "UsageLimitPolicyRef: "+fcc.UsageLimitPolicyPluginRef)
	}

	if fcc.BandSelectionPolicyPluginRef != "" {
		parts = append(parts, "BandSelectionPolicyRef: "+fcc.BandSelectionPolicyPluginRef)
	}

	if fcc.SaturationDetector != nil {
		parts = append(parts, fmt.Sprintf("SaturationDetector: %v", fcc.SaturationDetector))
	}

	if fcc.EnableEviction {
		parts = append(parts, "EnableEviction: true")
	}

	if fcc.CrossReplica != nil {
		parts = append(parts, fmt.Sprintf("CrossReplica: %v", fcc.CrossReplica))
	}

	if fcc.DecodeOnlyAdmission != nil {
		parts = append(parts, fmt.Sprintf("DecodeOnlyAdmission: %v", fcc.DecodeOnlyAdmission))
	}

	return "{" + strings.Join(parts, ", ") + "}"
}

// PriorityBandConfig configures a single priority band.
type PriorityBandConfig struct {
	// Priority is the integer priority level for this band.
	// Higher values indicate higher priority.
	Priority int `json:"priority"`

	// +optional
	// MaxBytes is the maximum number of queued request bytes for this priority band.
	// Accepts standard Kubernetes resource quantities (e.g., "1Gi", "500M").
	// If omitted or "0", the system default (1G) is used. Per-band limits are always bounded; to
	// effectively remove the bound, set an explicit large value.
	MaxBytes *resource.Quantity `json:"maxBytes,omitempty"`

	// +optional
	// MaxRequests is the maximum number of queued requests for this priority band.
	// Accepts standard Kubernetes resource quantities (e.g., "100", "1k").
	// If omitted or "0", the limit follows the pool's live request capacity reported by the
	// saturation detector, or is 5000 when no capacity is reported. Per-band limits are always
	// bounded; to effectively remove the bound, set an explicit large value.
	MaxRequests *resource.Quantity `json:"maxRequests,omitempty"`

	// +optional
	// MaxBytesPerFlow bounds the total queued request bytes for each flow in this priority band.
	// Accepts standard Kubernetes resource quantities (e.g., "1Mi"). Omitted or "0" disables this limit.
	MaxBytesPerFlow *resource.Quantity `json:"maxBytesPerFlow,omitempty"`

	// +optional
	// MaxRequestsPerFlow bounds the queued request count for each flow in this priority band.
	// Accepts standard Kubernetes resource quantities (e.g., "100"). Omitted or "0" disables this limit.
	MaxRequestsPerFlow *resource.Quantity `json:"maxRequestsPerFlow,omitempty"`

	// +optional
	// DefaultRequestTTL replaces the global DefaultRequestTTL for this priority band: the queue-wait bound
	// while the candidate pool has endpoints. NoEndpointRequestTTL is not band-scoped and still governs
	// queue wait while the pool is empty. If omitted, the global DefaultRequestTTL is used; "0s" disables
	// eviction in this band while the pool has endpoints.
	DefaultRequestTTL *metav1.Duration `json:"defaultRequestTTL,omitempty"`

	// +optional
	// FairnessPolicyRef specifies the name of the policy that governs flow selection.
	// If omitted, the system default ("global-strict-fairness-policy") is used.
	FairnessPolicyRef string `json:"fairnessPolicyRef,omitempty"`

	// +optional
	// OrderingPolicyRef specifies the name of the policy that governs request selection within a flow.
	// If omitted, the system default ("fcfs-ordering-policy") is used.
	OrderingPolicyRef string `json:"orderingPolicyRef,omitempty"`
}

func (pbc PriorityBandConfig) String() string {
	var parts []string
	parts = append(parts, fmt.Sprintf("Priority: %d", pbc.Priority))

	if pbc.MaxBytes != nil {
		parts = append(parts, fmt.Sprintf("MaxBytes: %d", pbc.MaxBytes.Value()))
	}

	if pbc.MaxRequests != nil {
		parts = append(parts, fmt.Sprintf("MaxRequests: %d", pbc.MaxRequests.Value()))
	}

	if pbc.MaxBytesPerFlow != nil {
		parts = append(parts, fmt.Sprintf("MaxBytesPerFlow: %d", pbc.MaxBytesPerFlow.Value()))
	}

	if pbc.MaxRequestsPerFlow != nil {
		parts = append(parts, fmt.Sprintf("MaxRequestsPerFlow: %d", pbc.MaxRequestsPerFlow.Value()))
	}

	if pbc.DefaultRequestTTL != nil {
		parts = append(parts, fmt.Sprintf("DefaultRequestTTL: %s", pbc.DefaultRequestTTL.Duration))
	}

	if pbc.FairnessPolicyRef != "" {
		parts = append(parts, "FairnessPolicyRef: "+pbc.FairnessPolicyRef)
	}

	if pbc.OrderingPolicyRef != "" {
		parts = append(parts, "OrderingPolicyRef: "+pbc.OrderingPolicyRef)
	}

	return "{" + strings.Join(parts, ", ") + "}"
}

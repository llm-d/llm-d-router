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

package concurrency

import (
	"errors"
	"fmt"
	"strings"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/utils/ptr"

	attrenginecapacity "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/enginecapacity"
)

// apiConfig represents the external configuration schema for the concurrency detector.
// It dictates how the plugin calculates pool-level saturation (to trigger backpressure) and
// endpoint-level limits (to filter out overloaded candidates during routing).
//
// It is designed to be deserialized from JSON via the plugin's raw parameters.
type apiConfig struct {
	// MaxConcurrency defines the request-based saturation threshold for an endpoint.
	//
	// This limit serves as the "ideal" request capacity for a single endpoint. The plugin aggregates
	// the active requests across all endpoints and compares them against the aggregate pool capacity
	// (the sum of each endpoint's capacity; this value applies to endpoints matching no
	// EndpointOverrides entry) to compute PoolSaturation. When the pool approaches or exceeds this
	// aggregate capacity, the Flow Controller triggers backpressure to buffer new traffic until
	// capacity becomes available.
	//
	// When set, this value is authoritative for every endpoint whose matched override entry
	// does not set the limit. When unset, the limit resolves from the engine's own
	// configuration (see EngineCapacityExtractorName) and then from the built-in default.
	//
	// Defaults to 100 if unset.
	MaxConcurrency *int64 `json:"maxConcurrency,omitempty"`

	// Headroom defines the allowed burst capacity above the ideal threshold (MaxConcurrency or
	// MaxTokenConcurrency), expressed as a multiplier (e.g., 0.2 for 20%).
	//
	// This parameter decouples pool-level backpressure from individual endpoint routing. While
	// PoolSaturation uses the strict ideal capacity to manage overall pool load, the Filter logic
	// uses EndpointLimit (Capacity * (1 + Headroom)) to determine if a specific endpoint can accept
	// more work.
	//
	// Example: MaxConcurrency=100, Headroom=0.2.
	//
	//   - Backpressure: An endpoint with 110 requests is considered 110% full, pushing pool averages up.
	//   - Routing: The endpoint's hard filter limit is 120. The scheduling layer can still send it
	//     requests (e.g., to satisfy high affinity) until it hits 120.
	//
	// Defaults to 0.0 (no burst allowed) if unset.
	Headroom *float64 `json:"headroom,omitempty"`

	// ConcurrencyMode defines the mode of concurrency detection.
	//
	// Valid values are:
	// - "requests": use discrete request counts for capacity accounting.
	// - "tokens": use estimated token counts for capacity accounting.
	// - "hybrid": evaluate each endpoint as the more constraining of its request and
	//   token ratios; pool saturation is the largest of the average of these across
	//   endpoints, the aggregate request ratio and the aggregate token ratio.
	//
	// Defaults to "requests" if unset.
	ConcurrencyMode *concurrencyMode `json:"concurrencyMode,omitempty"`

	// MaxTokenConcurrency defines the token-based saturation threshold for an endpoint.
	//
	// This is the "tokens" mode equivalent of MaxConcurrency. It represents the "ideal" token
	// capacity per endpoint. It drives both the pool saturation calculation (for backpressure) and,
	// combined with Headroom, the per-endpoint filtering limits (for routing). This value applies
	// to endpoints matching no EndpointOverrides entry.
	//
	// When set, this value is authoritative for every endpoint whose matched override entry
	// does not set the limit. The token limit never resolves from the engine: the engine's
	// --max-num-batched-tokens bounds one engine step, not in-flight tokens.
	//
	// Defaults to 1000000 if unset.
	MaxTokenConcurrency      *int64 `json:"maxTokenConcurrency,omitempty"`
	InFlightLoadProducerName string `json:"inFlightLoadProducerName,omitempty"`

	// FailOpen controls the scheduling filter when every candidate endpoint is over its limit.
	//
	// When true, the filter returns all candidates and the scorers pick the least loaded one.
	// When false, the filter returns no candidates, so the profile finds no endpoint and the
	// request fails instead of overloading an endpoint.
	//
	// Defaults to true if unset.
	FailOpen *bool `json:"failOpen,omitempty"`

	// DynamicBudget divides each endpoint's request capacity (MaxConcurrency or its
	// EndpointOverrides value) across the live EPP replicas, and compares the share against
	// this replica's own in-flight requests instead of the cross-replica aggregate. Token
	// capacity is not divided.
	//
	// Defaults to false if unset.
	DynamicBudget *bool `json:"dynamicBudget,omitempty"`

	// BudgetOversubscription scales each replica's share when DynamicBudget is set, to
	// tolerate load spread unevenly across replicas. Must be > 0.
	//
	// Defaults to 1.0 if unset.
	BudgetOversubscription *float64 `json:"budgetOversubscription,omitempty"`

	// ExpectedReplicas is the replica count DynamicBudget divides by before the cross-replica
	// syncer reports one. Zero keeps the full request limit and the aggregate in-flight load
	// until a count is known.
	//
	// Defaults to 0 if unset.
	ExpectedReplicas *int `json:"expectedReplicas,omitempty"`

	// CountQueuedRequestsOf names an EPP deployment, as the namespace/name it publishes priority
	// band demand under. The requests in its flow control queues, and the ones it dispatched and
	// has not placed yet, count toward this detector's request saturation. It is for an EPP that
	// gates on endpoints another EPP schedules, such as a prefill EPP that gates on decode. It
	// needs flowControl.crossReplica on both EPPs. The scheduling filter does not read it.
	//
	// Unset counts no other deployment.
	CountQueuedRequestsOf string `json:"countQueuedRequestsOf,omitempty"`

	// EndpointOverrides sets MaxConcurrency and MaxTokenConcurrency for endpoints whose pod
	// labels match a selector, so a pool that mixes hardware classes can give each class its
	// own capacity. Entries are evaluated in order and the first match applies; endpoints
	// matching no entry use the pool-level values. A limit left unset in an entry falls
	// through the capacity resolution chain: the configured pool-level value when set, else
	// the engine-derived value, else the built-in default.
	EndpointOverrides []apiEndpointOverride `json:"endpointOverrides,omitempty"`

	// EngineCapacityExtractorName selects the engine-capacity-extractor instance whose
	// EngineCapacity attribute supplies the engine-derived request capacity of an endpoint
	// (--max-num-seqs parsed from the pod's serving container). Defaults to the extractor's
	// default instance. The engine-derived tier applies to the request limit only and sits
	// beneath endpointOverrides and an explicitly configured maxConcurrency: a matched
	// override entry that sets the limit, or a configured maxConcurrency, wins; a request
	// limit left unset everywhere resolves from the engine when discoverable, else from
	// the built-in default.
	EngineCapacityExtractorName string `json:"engineCapacityExtractorName,omitempty"`
}

// apiEndpointOverride is one entry of EndpointOverrides. The embedded label selector supplies
// matchLabels and matchExpressions with Kubernetes semantics.
type apiEndpointOverride struct {
	metav1.LabelSelector
	// MaxConcurrency is the request capacity of matching endpoints.
	MaxConcurrency *int64 `json:"maxConcurrency,omitempty"`
	// MaxTokenConcurrency is the token capacity of matching endpoints.
	MaxTokenConcurrency *int64 `json:"maxTokenConcurrency,omitempty"`
}

// concurrencyMode is the concurrency detection mode.
type concurrencyMode string

const (
	// modeRequests uses request count for concurrency detection.
	modeRequests concurrencyMode = "requests"
	// modeTokens uses token count for concurrency detection.
	modeTokens concurrencyMode = "tokens"
	// modeHybrid uses endpoint average saturation across both request and token counts.
	modeHybrid concurrencyMode = "hybrid"
)

const (
	// defaultMaxConcurrency is the safe baseline for many LLM serving engines.
	defaultMaxConcurrency int64 = 100
	// defaultHeadroom is the default burst allowance (0%).
	defaultHeadroom float64 = 0.0
	// defaultConcurrencyMode is used when ConcurrencyMode is unset.
	defaultConcurrencyMode = modeRequests
	// defaultMaxTokenConcurrency is the default maximum number of tokens allowed per endpoint.
	defaultMaxTokenConcurrency int64 = 1000000
	// defaultFailOpen is used when FailOpen is unset.
	defaultFailOpen = true
	// defaultBudgetOversubscription is used when BudgetOversubscription is unset.
	defaultBudgetOversubscription = 1.0
)

// config is the internal, fully-validated configuration used by the detector.
type config struct {
	maxConcurrency           int64
	headroom                 float64
	mode                     concurrencyMode
	maxTokenConcurrency      int64
	inFlightLoadProducerName string
	// engineCapacityExtractorName names the engine-capacity-extractor instance whose
	// attribute supplies the engine-derived capacity of an endpoint.
	engineCapacityExtractorName string
	// failClosed makes the filter return no endpoints when every candidate is over its limit.
	failClosed bool
	// endpointOverrides are evaluated in order against an endpoint's labels; the first match
	// supplies the limits it sets.
	endpointOverrides []endpointOverride
	// explicitlySet records the limits the operator configured, as opposed to the defaults
	// applyDefaults filled in. A set limit is authoritative; an unset limit falls through to
	// the engine-derived value and then the built-in default.
	explicitMaxConcurrency      *int64
	explicitMaxTokenConcurrency *int64
	// dynamicBudget divides request capacity across the live replicas.
	dynamicBudget          bool
	budgetOversubscription float64
	expectedReplicas       int
	// countQueuedRequestsOf is the deployment whose waiting requests count; empty for none.
	countQueuedRequestsOf string
}

// endpointOverride is a resolved EndpointOverrides entry. A nil limit is not set by the
// entry, so that limit falls through to the pool-level resolution chain.
type endpointOverride struct {
	selector            labels.Selector
	maxConcurrency      *int64
	maxTokenConcurrency *int64
}

// buildConfig applies the configuration lifecycle (defaulting and validation) and translates the
// external schema into the internal domain model.
// The provided apiConfig is copied to prevent mutation side-effects.
func buildConfig(apiCfg *apiConfig) (*config, error) {
	var safeCfg apiConfig
	if apiCfg != nil {
		safeCfg = *apiCfg
	}

	// Capture the limits before defaulting, so resolution can tell an operator-configured
	// value from the built-in default.
	explicitMaxConcurrency := safeCfg.MaxConcurrency
	explicitMaxTokenConcurrency := safeCfg.MaxTokenConcurrency

	applyDefaults(&safeCfg)

	if err := validateConfig(&safeCfg); err != nil {
		return nil, fmt.Errorf("invalid concurrency detector configuration: %w", err)
	}

	overrides := make([]endpointOverride, 0, len(safeCfg.EndpointOverrides))
	for _, o := range safeCfg.EndpointOverrides {
		// validateConfig has already parsed every selector.
		selector, _ := metav1.LabelSelectorAsSelector(&o.LabelSelector)
		overrides = append(overrides, endpointOverride{
			selector:            selector,
			maxConcurrency:      o.MaxConcurrency,
			maxTokenConcurrency: o.MaxTokenConcurrency,
		})
	}

	engineCapacityExtractorName := safeCfg.EngineCapacityExtractorName
	if engineCapacityExtractorName == "" {
		engineCapacityExtractorName = attrenginecapacity.EngineCapacityExtractorType
	}

	return &config{
		maxConcurrency:              *safeCfg.MaxConcurrency,
		headroom:                    *safeCfg.Headroom,
		mode:                        *safeCfg.ConcurrencyMode,
		maxTokenConcurrency:         *safeCfg.MaxTokenConcurrency,
		inFlightLoadProducerName:    safeCfg.InFlightLoadProducerName,
		engineCapacityExtractorName: engineCapacityExtractorName,
		failClosed:                  !*safeCfg.FailOpen,
		endpointOverrides:           overrides,
		explicitMaxConcurrency:      explicitMaxConcurrency,
		explicitMaxTokenConcurrency: explicitMaxTokenConcurrency,
		dynamicBudget:               ptr.Deref(safeCfg.DynamicBudget, false),
		budgetOversubscription:      *safeCfg.BudgetOversubscription,
		expectedReplicas:            ptr.Deref(safeCfg.ExpectedReplicas, 0),
		countQueuedRequestsOf:       safeCfg.CountQueuedRequestsOf,
	}, nil
}

// applyDefaults populates unset fields in the external configuration with their standard defaults.
func applyDefaults(cfg *apiConfig) {
	if cfg.MaxConcurrency == nil {
		cfg.MaxConcurrency = ptr.To(defaultMaxConcurrency)
	}
	if cfg.Headroom == nil {
		cfg.Headroom = ptr.To(defaultHeadroom)
	}
	if cfg.ConcurrencyMode == nil {
		cfg.ConcurrencyMode = ptr.To(defaultConcurrencyMode)
	}
	if cfg.MaxTokenConcurrency == nil {
		cfg.MaxTokenConcurrency = ptr.To(defaultMaxTokenConcurrency)
	}
	if cfg.FailOpen == nil {
		cfg.FailOpen = ptr.To(defaultFailOpen)
	}
	if cfg.BudgetOversubscription == nil {
		cfg.BudgetOversubscription = ptr.To(defaultBudgetOversubscription)
	}
}

// validateConfig checks the constraints of the fully defaulted configuration.
// It aggregates all validation failures.
func validateConfig(cfg *apiConfig) error {
	var errs []error

	if cfg.MaxConcurrency != nil && *cfg.MaxConcurrency <= 0 {
		errs = append(errs, fmt.Errorf("maxConcurrency must be strictly positive, got %d", *cfg.MaxConcurrency))
	}
	if cfg.Headroom != nil && *cfg.Headroom < 0.0 {
		errs = append(errs, fmt.Errorf("headroom must be a non-negative value, got %f", *cfg.Headroom))
	}
	if cfg.MaxTokenConcurrency != nil && *cfg.MaxTokenConcurrency <= 0 {
		errs = append(errs, fmt.Errorf("maxTokenConcurrency must be strictly positive, got %d", *cfg.MaxTokenConcurrency))
	}
	if cfg.BudgetOversubscription != nil && !(*cfg.BudgetOversubscription > 0) {
		errs = append(errs, fmt.Errorf("budgetOversubscription must be strictly positive, got %f", *cfg.BudgetOversubscription))
	}
	if cfg.ExpectedReplicas != nil && *cfg.ExpectedReplicas < 0 {
		errs = append(errs, fmt.Errorf("expectedReplicas must be non-negative, got %d", *cfg.ExpectedReplicas))
	}

	mode := ptr.Deref(cfg.ConcurrencyMode, defaultConcurrencyMode)
	if ptr.Deref(cfg.DynamicBudget, false) && mode == modeTokens {
		errs = append(errs, fmt.Errorf("dynamicBudget has no effect in %q mode because token capacity is not divided", mode))
	}
	if deployment := cfg.CountQueuedRequestsOf; deployment != "" {
		if namespace, name, ok := strings.Cut(deployment, "/"); !ok || namespace == "" || name == "" || strings.Contains(name, "/") {
			errs = append(errs, fmt.Errorf("countQueuedRequestsOf must be namespace/name, got %q", deployment))
		}
		if mode == modeTokens {
			errs = append(errs, fmt.Errorf("countQueuedRequestsOf has no effect in %q mode because it counts requests", mode))
		}
		// dynamicBudget compares this replica's own requests with its share of the capacity, and
		// the waiting requests belong to all replicas.
		if ptr.Deref(cfg.DynamicBudget, false) {
			errs = append(errs, errors.New("countQueuedRequestsOf cannot be combined with dynamicBudget"))
		}
	}

	if cfg.ConcurrencyMode != nil {
		switch *cfg.ConcurrencyMode {
		case modeRequests, modeTokens, modeHybrid:
			// Valid
		default:
			errs = append(errs, fmt.Errorf("unsupported concurrencyMode: %q", *cfg.ConcurrencyMode))
		}
	}

	for i, o := range cfg.EndpointOverrides {
		if len(o.MatchLabels) == 0 && len(o.MatchExpressions) == 0 {
			errs = append(errs, fmt.Errorf("endpointOverrides[%d]: matchLabels or matchExpressions is required", i))
		} else if _, err := metav1.LabelSelectorAsSelector(&o.LabelSelector); err != nil {
			errs = append(errs, fmt.Errorf("endpointOverrides[%d]: invalid selector: %w", i, err))
		}
		if o.MaxConcurrency == nil && o.MaxTokenConcurrency == nil {
			errs = append(errs, fmt.Errorf("endpointOverrides[%d]: maxConcurrency or maxTokenConcurrency is required", i))
		}
		// An entry that sets only the limit the mode does not read would have no effect.
		mode := ptr.Deref(cfg.ConcurrencyMode, defaultConcurrencyMode)
		if mode == modeRequests && o.MaxConcurrency == nil && o.MaxTokenConcurrency != nil {
			errs = append(errs, fmt.Errorf("endpointOverrides[%d]: maxTokenConcurrency has no effect in %q mode; set maxConcurrency", i, mode))
		}
		if mode == modeTokens && o.MaxTokenConcurrency == nil && o.MaxConcurrency != nil {
			errs = append(errs, fmt.Errorf("endpointOverrides[%d]: maxConcurrency has no effect in %q mode; set maxTokenConcurrency", i, mode))
		}
		if o.MaxConcurrency != nil && *o.MaxConcurrency <= 0 {
			errs = append(errs, fmt.Errorf("endpointOverrides[%d]: maxConcurrency must be strictly positive, got %d", i, *o.MaxConcurrency))
		}
		if o.MaxTokenConcurrency != nil && *o.MaxTokenConcurrency <= 0 {
			errs = append(errs, fmt.Errorf("endpointOverrides[%d]: maxTokenConcurrency must be strictly positive, got %d", i, *o.MaxTokenConcurrency))
		}
	}

	return errors.Join(errs...)
}

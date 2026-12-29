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

package retryavoidance

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"time"

	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/trace"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	sessionutil "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/util/sessionaffinity"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

const (
	// RetryAvoidanceFilterType is the type of the RetryAvoidanceFilter.
	RetryAvoidanceFilterType = "retry-avoidance-filter"

	defaultTTL                  = 2 * time.Minute
	defaultMaxKeys              = 10000
	defaultMaxExcludedEndpoints = 2

	// pruneInterval is how often expired records and departed endpoints are dropped.
	pruneInterval = time.Minute
	// maxKeyLength is the longest key stored as is. A longer client-supplied
	// value is stored as its hash, so a key costs bounded memory.
	maxKeyLength = 128
)

var defaultFailureCodes = []int{502, 503, 504}

// keySource names one place the retry key is read from. Exactly one of
// Header, Attribute or TraceID must be set.
type keySource struct {
	sessionutil.SessionIDSource
	// TraceID reads the W3C trace ID from the request's traceparent header.
	TraceID bool `json:"traceId,omitempty"`
}

func (s keySource) validate() error {
	set := 0
	for _, v := range []bool{s.Header != "", s.Attribute != "", s.TraceID} {
		if v {
			set++
		}
	}
	if set != 1 {
		return errors.New("exactly one of header, attribute or traceId must be set")
	}
	if s.Producer != "" && s.Attribute == "" {
		return errors.New("producer is only valid with attribute")
	}
	return nil
}

// trimmed returns the source with surrounding whitespace removed, and the
// header name lower-cased as the EPP stores request headers.
func (s keySource) trimmed() keySource {
	s.Header = strings.ToLower(strings.TrimSpace(s.Header))
	s.Attribute = strings.TrimSpace(s.Attribute)
	s.Producer = strings.TrimSpace(s.Producer)
	return s
}

// parameters defines the parameters for RetryAvoidanceFilter.
type parameters struct {
	// Sources resolve the retry key in priority order. At least one is required.
	Sources []keySource `json:"sources"`

	// FailureCodes are the response statuses that fail an attempt. Defaults to
	// 502, 503 and 504.
	FailureCodes []int `json:"failureCodes,omitempty"`

	// RecordDisconnects opts in to treating a disconnect before the first
	// response bytes as a failure. A proxy drain can produce the same signal.
	RecordDisconnects bool `json:"recordDisconnects,omitempty"`

	// TTL is how long a key's failures are remembered after its latest
	// failure. Defaults to 2m.
	TTL *metav1.Duration `json:"ttl,omitempty"`

	// MaxKeys caps the keys remembered at once. When full, the least recently
	// used key is dropped. Defaults to 10000.
	MaxKeys *int `json:"maxKeys,omitempty"`

	// MaxExcludedEndpoints is the most endpoints excluded for one key. Once
	// attempts of a key fail on one endpoint more, the filter stops excluding
	// for the key until it expires. Defaults to 2.
	MaxExcludedEndpoints *int `json:"maxExcludedEndpoints,omitempty"`

	// RejectAfterInternalErrors rejects a request once this many distinct
	// endpoints answered attempts of its key with 500. Setting it makes 500 a
	// failure status. Defaults to 0, which never rejects.
	RejectAfterInternalErrors int `json:"rejectAfterInternalErrors,omitempty"`
}

// config is the validated, defaulted form of parameters.
type config struct {
	sources                   []keySource
	failureCodes              map[int]struct{}
	recordDisconnects         bool
	ttl                       time.Duration
	maxKeys                   int
	maxExcludedEndpoints      int
	rejectAfterInternalErrors int
}

func (p *parameters) applyDefaults() {
	if p.FailureCodes == nil {
		p.FailureCodes = slices.Clone(defaultFailureCodes)
	}
	if p.TTL == nil {
		p.TTL = &metav1.Duration{Duration: defaultTTL}
	}
	if p.MaxKeys == nil {
		p.MaxKeys = ptr.To(defaultMaxKeys)
	}
	if p.MaxExcludedEndpoints == nil {
		p.MaxExcludedEndpoints = ptr.To(defaultMaxExcludedEndpoints)
	}
}

// toConfig validates the defaulted parameters and converts them to a config.
func (p *parameters) toConfig() (config, error) {
	var errs []error
	if len(p.Sources) == 0 {
		errs = append(errs, errors.New("sources must contain at least one retry key source"))
	}
	sources := make([]keySource, len(p.Sources))
	for i, source := range p.Sources {
		sources[i] = source.trimmed()
		if err := sources[i].validate(); err != nil {
			errs = append(errs, fmt.Errorf("sources[%d]: %w", i, err))
		}
	}
	codes := make(map[int]struct{}, len(p.FailureCodes))
	for _, code := range p.FailureCodes {
		if code < 400 || code > 599 {
			errs = append(errs, fmt.Errorf("failureCodes must be 4xx or 5xx statuses, got %d", code))
		}
		codes[code] = struct{}{}
	}
	if p.RejectAfterInternalErrors < 0 {
		errs = append(errs, fmt.Errorf("rejectAfterInternalErrors must not be negative, got %d", p.RejectAfterInternalErrors))
	}
	if p.RejectAfterInternalErrors > 0 {
		codes[http.StatusInternalServerError] = struct{}{}
	}
	if len(codes) == 0 && !p.RecordDisconnects {
		errs = append(errs, errors.New("failureCodes is empty and recordDisconnects is false, so the filter would record no failure"))
	}
	if p.TTL.Duration <= 0 {
		errs = append(errs, fmt.Errorf("ttl must be positive, got %v", p.TTL.Duration))
	}
	if *p.MaxKeys < 1 {
		errs = append(errs, fmt.Errorf("maxKeys must be at least 1, got %d", *p.MaxKeys))
	}
	if *p.MaxExcludedEndpoints < 1 {
		errs = append(errs, fmt.Errorf("maxExcludedEndpoints must be at least 1, got %d", *p.MaxExcludedEndpoints))
	}
	if len(errs) > 0 {
		return config{}, errors.Join(errs...)
	}
	return config{
		sources:                   sources,
		failureCodes:              codes,
		recordDisconnects:         p.RecordDisconnects,
		ttl:                       p.TTL.Duration,
		maxKeys:                   *p.MaxKeys,
		maxExcludedEndpoints:      *p.MaxExcludedEndpoints,
		rejectAfterInternalErrors: p.RejectAfterInternalErrors,
	}, nil
}

// compile-time type assertions
var _ fwksched.Filter = &RetryAvoidanceFilter{}
var _ fwkrh.Admitter = &RetryAvoidanceFilter{}
var _ fwkrh.ResponseBodyProcessor = &RetryAvoidanceFilter{}
var _ fwkplugin.ConsumerPlugin = &RetryAvoidanceFilter{}

// Factory defines the factory function for RetryAvoidanceFilter.
func Factory(name string, rawParameters *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
	params := parameters{}
	if rawParameters != nil {
		if err := rawParameters.Decode(&params); err != nil {
			return nil, fmt.Errorf("failed to parse the parameters of the '%s' filter - %w", RetryAvoidanceFilterType, err)
		}
	}
	filter, err := NewRetryAvoidanceFilter(name, params)
	if err != nil {
		return nil, err
	}
	if handle != nil {
		if err := registerMetrics(handle.Metrics()); err != nil {
			return nil, err
		}
		go filter.pruneLoop(handle.Context(), handle)
	}
	return filter, nil
}

// NewRetryAvoidanceFilter validates the given parameters and returns a new
// RetryAvoidanceFilter with the given name.
func NewRetryAvoidanceFilter(name string, params parameters) (*RetryAvoidanceFilter, error) {
	if name == "" {
		name = RetryAvoidanceFilterType
	}
	params.applyDefaults()
	cfg, err := params.toConfig()
	if err != nil {
		return nil, fmt.Errorf("invalid parameters of the '%s' filter - %w", RetryAvoidanceFilterType, err)
	}
	f := &RetryAvoidanceFilter{
		typedName: fwkplugin.TypedName{Type: RetryAvoidanceFilterType, Name: name},
		cfg:       cfg,
		failures:  newFailureStore(cfg.ttl, cfg.maxKeys, cfg.maxExcludedEndpoints),
	}
	if cfg.rejectAfterInternalErrors > 0 {
		// A store exhausts a key on one endpoint more than its limit, so with
		// this limit the key is exhausted on rejectAfterInternalErrors endpoints.
		f.internalErrors = newFailureStore(cfg.ttl, cfg.maxKeys, cfg.rejectAfterInternalErrors-1)
	}
	return f, nil
}

// RetryAvoidanceFilter removes, for a request, the endpoints on which earlier
// attempts of the same request failed. Attempts are matched by a retry key the
// client sends on every attempt. When every candidate failed an earlier
// attempt, the filter keeps all of them.
type RetryAvoidanceFilter struct {
	typedName fwkplugin.TypedName
	cfg       config
	failures  *failureStore
	// internalErrors records, per key, the endpoints that answered an attempt
	// with 500. A key exhausted in it is rejected. Nil unless
	// rejectAfterInternalErrors is set.
	internalErrors *failureStore
}

// TypedName returns the typed name of the plugin.
func (f *RetryAvoidanceFilter) TypedName() fwkplugin.TypedName {
	return f.typedName
}

// Consumes declares the request attributes the configured sources read, as
// optional dependencies.
func (f *RetryAvoidanceFilter) Consumes() fwkplugin.DataDependencies {
	attributes := make([]sessionutil.SessionIDSource, 0, len(f.cfg.sources))
	for _, source := range f.cfg.sources {
		if source.Attribute != "" {
			attributes = append(attributes, source.SessionIDSource)
		}
	}
	return sessionutil.SourcesConsumes(attributes)
}

// Admit rejects a request once rejectAfterInternalErrors endpoints answered
// attempts of its key with 500.
func (f *RetryAvoidanceFilter) Admit(ctx context.Context, request *fwksched.InferenceRequest, _ []fwksched.Endpoint) error {
	if f.internalErrors == nil || !f.internalErrors.hasEntries() {
		return nil
	}
	if !f.internalErrors.exhausted(f.resolveKey(ctx, request)) {
		return nil
	}
	rejections.WithLabelValues(f.typedName.Name).Inc()
	return errcommon.Error{
		Code: errcommon.BadRequest,
		Msg: fmt.Sprintf("earlier attempts of this request were answered 500 by %d endpoints",
			f.cfg.rejectAfterInternalErrors),
		Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonFailedAttempts)},
	}
}

// Filter removes the candidates on which an earlier attempt of the request
// failed. It keeps every candidate when the request has no retry key, no
// failures are recorded for it, or every candidate failed an earlier attempt.
func (f *RetryAvoidanceFilter) Filter(ctx context.Context, request *fwksched.InferenceRequest,
	endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	if !f.failures.hasEntries() {
		return endpoints
	}
	key := f.resolveKey(ctx, request)
	if key == "" {
		return endpoints
	}
	failed := f.failures.excluded(key)
	if len(failed) == 0 {
		return endpoints
	}
	kept := make([]fwksched.Endpoint, 0, len(endpoints))
	for _, endpoint := range endpoints {
		if !failedOn(failed, endpoint.GetMetadata()) {
			kept = append(kept, endpoint)
		}
	}
	logger := log.FromContext(ctx)
	switch {
	case len(kept) == 0 && len(endpoints) > 0:
		failOpens.WithLabelValues(f.typedName.Name).Inc()
		logger.V(logutil.DEBUG).Info("Every candidate failed an earlier attempt of the request, keeping all",
			"plugin", f.typedName.Name, "candidates", len(endpoints))
		return endpoints
	case len(kept) < len(endpoints):
		exclusions.WithLabelValues(f.typedName.Name).Add(float64(len(endpoints) - len(kept)))
		logger.V(logutil.DEBUG).Info("Excluded endpoints that failed an earlier attempt of the request",
			"plugin", f.typedName.Name, "excluded", len(endpoints)-len(kept), "candidates", len(endpoints))
	}
	return kept
}

func failedOn(failed []endpointRef, md *fwkdl.EndpointMetadata) bool {
	for _, ref := range failed {
		if ref.matches(md) {
			return true
		}
	}
	return false
}

var _ fwkrh.ResponseBodyEndOfStreamOnly = (*RetryAvoidanceFilter)(nil)

// ResponseBodyEndOfStreamOnly implements fwkrh.ResponseBodyEndOfStreamOnly.
func (f *RetryAvoidanceFilter) ResponseBodyEndOfStreamOnly() bool {
	return true
}

// ResponseBody records failures at end of stream, when the director has
// folded gRPC trailers and SSE error events into the response headers.
func (f *RetryAvoidanceFilter) ResponseBody(ctx context.Context, request *fwksched.InferenceRequest,
	response *fwkrh.Response, _ *fwkdl.EndpointMetadata) {
	if response == nil || !response.EndOfStream || request == nil || request.SchedulingResult == nil {
		return
	}
	reason, code, failed := f.classifyFailure(request, response)
	if !failed {
		return
	}
	key := f.resolveKey(ctx, request)
	if key == "" {
		return
	}
	if ref, ok := failedEndpoint(request, response); ok {
		f.recordFailure(ctx, key, ref, reason)
		if code == http.StatusInternalServerError {
			f.recordInternalError(ctx, key, ref)
		}
	}
}

// failedEndpoint returns the endpoint that ran the failed stage. A
// disaggregated decode endpoint relays failures from every stage, so there the
// response's x-llm-d-failed-stage names the stage, as endpoint-health-filter
// reads it. A disaggregated failure without the marker, from a sidecar that
// predates it, an encode failure and an unattributed one are charged to no
// endpoint.
func failedEndpoint(request *fwksched.InferenceRequest, response *fwkrh.Response) (endpointRef, bool) {
	result := request.SchedulingResult
	if !disaggregated(result) {
		return servedEndpoint(result, response.ReqMetadata)
	}
	switch response.Headers[routing.FailedStageHeader] {
	case routing.StagePrefill:
		return prefillEndpoint(request)
	case routing.StageDecode, routing.StageNone, routing.StageNonePrefilled:
		return servedEndpoint(result, response.ReqMetadata)
	}
	return endpointRef{}, false
}

// prefillEndpoint returns the prefill endpoint at the address the request's
// prefill header names. Data-parallel ranks share an address, so a match on
// more than one endpoint names none.
func prefillEndpoint(request *fwksched.InferenceRequest) (endpointRef, bool) {
	host, port, err := net.SplitHostPort(request.Headers[routing.PrefillEndpointHeader])
	if err != nil {
		return endpointRef{}, false
	}
	result := request.SchedulingResult
	var match endpointRef
	found := 0
	for name, profile := range result.ProfileResults {
		if name == result.PrimaryProfileName || profile == nil {
			continue
		}
		for _, endpoint := range profile.TargetEndpoints {
			if ref, ok := refOf(endpoint.GetMetadata()); ok && ref.ip == host && ref.port == port {
				match = ref
				found++
			}
		}
	}
	return match, found == 1
}

// classifyFailure reports whether the attempt failed, why, and the HTTP status
// it ended with, which is 0 for a disconnect.
func (f *RetryAvoidanceFilter) classifyFailure(request *fwksched.InferenceRequest, response *fwkrh.Response) (reason string, code int, failed bool) {
	code, hasStatus := responseStatus(response.Headers)
	if hasStatus && code != http.StatusOK {
		return reasonStatus, code, f.failed(code) || stageTimeout(request, response, code)
	}
	if status := response.Headers[grpcframe.HeaderStatus]; status != "" && grpcResponse(response.Headers) {
		code = grpcframe.HTTPStatus(status)
		return reasonStatus, code, f.failed(code) || stageTimeout(request, response, code)
	}
	return reasonDisconnect, 0, f.cfg.recordDisconnects &&
		response.TerminationCause == fwkrh.TerminationCauseClientDisconnect && response.FirstTokenTimestamp.IsZero()
}

func (f *RetryAvoidanceFilter) failed(code int) bool {
	_, ok := f.cfg.failureCodes[code]
	return ok
}

// stageTimeout reports whether code is a timeout that the sidecar attributed
// to the prefill or decode stage. It fails the attempt even when failureCodes
// leaves 504 out, as in endpoint-health-filter.
func stageTimeout(request *fwksched.InferenceRequest, response *fwkrh.Response, code int) bool {
	if code != http.StatusGatewayTimeout || !disaggregated(request.SchedulingResult) {
		return false
	}
	stage := response.Headers[routing.FailedStageHeader]
	return stage == routing.StagePrefill || stage == routing.StageDecode
}

func (f *RetryAvoidanceFilter) recordFailure(ctx context.Context, key string, ref endpointRef, reason string) {
	if f.failures.recordFailure(key, ref) {
		exhaustions.WithLabelValues(f.typedName.Name).Inc()
		log.FromContext(ctx).V(logutil.DEFAULT).Info("Attempts of a request failed on more endpoints than maxExcludedEndpoints, no longer excluding for it",
			"plugin", f.typedName.Name, "maxExcludedEndpoints", f.cfg.maxExcludedEndpoints)
	}
	failures.WithLabelValues(f.typedName.Name, reason).Inc()
}

func (f *RetryAvoidanceFilter) recordInternalError(ctx context.Context, key string, ref endpointRef) {
	if f.internalErrors == nil || !f.internalErrors.recordFailure(key, ref) {
		return
	}
	log.FromContext(ctx).V(logutil.DEFAULT).Info("Attempts of a request were answered 500 by rejectAfterInternalErrors endpoints, rejecting it until it expires",
		"plugin", f.typedName.Name, "rejectAfterInternalErrors", f.cfg.rejectAfterInternalErrors)
}

// servedEndpoint uses the first pick unless the proxy reports a serving
// address. A shared address cannot distinguish data-parallel ranks.
func servedEndpoint(result *fwksched.SchedulingResult, reqMetadata map[string]any) (endpointRef, bool) {
	primary := result.PrimaryEndpoint()
	if primary == nil {
		return endpointRef{}, false
	}
	hostPort, reported := metadata.ServedEndpoint(reqMetadata)
	if !reported {
		return refOf(primary.GetMetadata())
	}
	host, port, err := net.SplitHostPort(hostPort)
	if err != nil {
		return endpointRef{}, false
	}
	var match endpointRef
	found := 0
	for _, endpoint := range result.ProfileResults[result.PrimaryProfileName].TargetEndpoints {
		if ref, ok := refOf(endpoint.GetMetadata()); ok && ref.ip == host && ref.port == port {
			match = ref
			found++
		}
	}
	return match, found == 1
}

// resolveKey returns the request's retry key from the first source that
// yields a usable value, or "" when none does. A value equal to the EPP's own
// request ID is not usable: the EPP sets x-request-id to it when the client
// sent none, and no retry can repeat it.
func (f *RetryAvoidanceFilter) resolveKey(ctx context.Context, request *fwksched.InferenceRequest) string {
	if request == nil {
		return ""
	}
	for _, source := range f.cfg.sources {
		var key string
		if source.TraceID {
			key = traceID(request.Headers)
		} else {
			key = sessionutil.ResolveSessionID(ctx, request, []sessionutil.SessionIDSource{source.SessionIDSource})
		}
		if key != "" && key != request.RequestID {
			return boundedKey(key)
		}
	}
	return ""
}

// boundedKey returns key, or its hash when key is longer than maxKeyLength.
func boundedKey(key string) string {
	if len(key) <= maxKeyLength {
		return key
	}
	sum := sha256.Sum256([]byte(key))
	return "sha256:" + hex.EncodeToString(sum[:])
}

// traceID returns the trace ID of a valid W3C traceparent header, or "".
func traceID(headers map[string]string) string {
	if headers == nil {
		return ""
	}
	ctx := propagation.TraceContext{}.Extract(context.Background(), propagation.MapCarrier(headers))
	sc := trace.SpanContextFromContext(ctx)
	if !sc.TraceID().IsValid() {
		return ""
	}
	return sc.TraceID().String()
}

// disaggregated reports whether a profile other than the primary one picked
// an endpoint, as a disaggregated prefill or encode stage does.
func disaggregated(result *fwksched.SchedulingResult) bool {
	for name, profile := range result.ProfileResults {
		if name != result.PrimaryProfileName && profile != nil && len(profile.TargetEndpoints) > 0 {
			return true
		}
	}
	return false
}

// grpcResponse reports whether the response headers describe a gRPC stream.
func grpcResponse(headers map[string]string) bool {
	return grpcframe.IsContentType(headers[reqcommon.HeaderContentType])
}

// responseStatus returns the response's HTTP status. A value that is not a
// three-digit status is ignored.
func responseStatus(headers map[string]string) (int, bool) {
	raw, ok := headers[reqcommon.PseudoHeaderStatus]
	if !ok {
		raw, ok = headers[reqcommon.HeaderStatus]
	}
	if !ok {
		return 0, false
	}
	code, err := strconv.Atoi(raw)
	if err != nil || code < 100 || code > 599 {
		return 0, false
	}
	return code, true
}

// pruneLoop frees expired failure records and drops endpoints that left the pool.
func (f *RetryAvoidanceFilter) pruneLoop(ctx context.Context, handle fwkplugin.Handle) {
	ticker := time.NewTicker(pruneInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			f.failures.pruneExpired()
			// internalErrors keeps an endpoint that left the pool: it still
			// counts as an endpoint that answered the request with 500.
			if f.internalErrors != nil {
				f.internalErrors.pruneExpired()
			}
			if ids := handle.PodList(); ids != nil {
				f.failures.prune(ids)
			}
		}
	}
}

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
	"sync"
	"sync/atomic"
	"time"

	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/trace"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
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

	// pruneInterval is how often failed endpoints that left the pool, and
	// attempts whose end was never observed, are dropped.
	pruneInterval = time.Minute
	// minAttemptTTL is the shortest time an attempt may stay open before its
	// state is dropped as never ending.
	minAttemptTTL = time.Hour
	// maxKeyLength is the longest key stored as is. A longer client-supplied
	// value is stored as its hash, so a key costs bounded memory.
	maxKeyLength = 128
)

// defaultFailureCodes are the statuses after which a retry should go
// elsewhere: the endpoint was overloaded (429), failed (500), or a proxy in
// front of it could not reach it or timed out (502, 503, 504).
var defaultFailureCodes = []int{429, 500, 502, 503, 504}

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
	// Sources resolve the retry key in priority order; the first non-empty
	// value wins. A request without a key is not affected. Defaults to the
	// x-request-id header.
	Sources []keySource `json:"sources,omitempty"`

	// FailureCodes are the response statuses that fail an attempt. Defaults to
	// 429, 500, 502, 503 and 504.
	FailureCodes []int `json:"failureCodes,omitempty"`

	// RecordDisconnects fails an attempt when the client disconnects before
	// any response body arrived and before the endpoint answered with a
	// status other than 200. Defaults to true.
	RecordDisconnects *bool `json:"recordDisconnects,omitempty"`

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
}

// config is the validated, defaulted form of parameters.
type config struct {
	sources              []keySource
	failureCodes         map[int]struct{}
	recordDisconnects    bool
	ttl                  time.Duration
	maxKeys              int
	maxExcludedEndpoints int
}

func (p *parameters) applyDefaults() {
	if len(p.Sources) == 0 {
		p.Sources = []keySource{{SessionIDSource: sessionutil.SessionIDSource{Header: reqcommon.RequestIDHeaderKey}}}
	}
	if p.FailureCodes == nil {
		p.FailureCodes = slices.Clone(defaultFailureCodes)
	}
	if p.RecordDisconnects == nil {
		p.RecordDisconnects = ptr.To(true)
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
	if len(codes) == 0 && !*p.RecordDisconnects {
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
		sources:              sources,
		failureCodes:         codes,
		recordDisconnects:    *p.RecordDisconnects,
		ttl:                  p.TTL.Duration,
		maxKeys:              *p.MaxKeys,
		maxExcludedEndpoints: *p.MaxExcludedEndpoints,
	}, nil
}

// compile-time type assertions
var _ fwksched.Filter = &RetryAvoidanceFilter{}
var _ fwkrh.PreRequest = &RetryAvoidanceFilter{}
var _ fwkrh.ResponseHeaderProcessor = &RetryAvoidanceFilter{}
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
	return &RetryAvoidanceFilter{
		typedName: fwkplugin.TypedName{Type: RetryAvoidanceFilterType, Name: name},
		cfg:       cfg,
		failures:  newFailureStore(cfg.ttl, cfg.maxKeys, cfg.maxExcludedEndpoints),
		now:       time.Now,
	}, nil
}

// RetryAvoidanceFilter removes, for a request, the endpoints on which earlier
// attempts of the same request failed. Attempts are matched by a retry key the
// client sends on every attempt. When every candidate failed an earlier
// attempt, the filter keeps all of them.
type RetryAvoidanceFilter struct {
	typedName fwkplugin.TypedName
	cfg       config
	failures  *failureStore
	// attempts maps the EPP request ID of each in-flight attempt that carries
	// a retry key to its state.
	attempts sync.Map
	now      func() time.Time
}

// attempt is the state of one in-flight attempt.
type attempt struct {
	key     string
	started time.Time
	// target is the endpoint the EPP picked first.
	target endpointRef
	// picked are all endpoints the EPP picked, in order, so the endpoint the
	// proxy reports serving the attempt can be identified.
	picked []endpointRef
	// served is the endpoint the proxy reports serving the attempt. It is set
	// once, when the response headers arrive.
	served atomic.Pointer[endpointRef]
	// unknownServer is set when the proxy reports an endpoint that is not
	// among those picked, so the failure cannot be attributed.
	unknownServer atomic.Bool
	// status is the HTTP status of the response headers, or 0 before they
	// arrive.
	status atomic.Int64
	// progressed is set once any response body arrived.
	progressed atomic.Bool
	// recorded is set once the attempt's failure was recorded.
	recorded atomic.Bool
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

// Filter removes the candidates on which an earlier attempt of the request
// failed. It keeps every candidate when the request has no retry key, no
// failures are recorded for it, or every candidate failed an earlier attempt.
func (f *RetryAvoidanceFilter) Filter(ctx context.Context, request *fwksched.InferenceRequest,
	endpoints []fwksched.Endpoint) []fwksched.Endpoint {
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

// PreRequest records the attempt, so its outcome can be charged to the
// endpoint that served it. An attempt that ran disaggregated prefill or encode
// is not recorded: the decode endpoint relays every stage's outcome, so its
// failure does not say which endpoint failed.
func (f *RetryAvoidanceFilter) PreRequest(ctx context.Context, request *fwksched.InferenceRequest,
	result *fwksched.SchedulingResult) error {
	if request == nil || request.RequestID == "" || result == nil || disaggregated(result) {
		return nil
	}
	key := f.resolveKey(ctx, request)
	if key == "" {
		return nil
	}
	primary := result.ProfileResults[result.PrimaryProfileName]
	if primary == nil || len(primary.TargetEndpoints) == 0 {
		return nil
	}
	a := &attempt{key: key, started: f.now()}
	for _, endpoint := range primary.TargetEndpoints {
		if ref, ok := refOf(endpoint.GetMetadata()); ok {
			a.picked = append(a.picked, ref)
		}
	}
	if len(a.picked) == 0 {
		return nil
	}
	a.target = a.picked[0]
	f.attempts.Store(request.RequestID, a)
	return nil
}

// ResponseHeader notes the endpoint the proxy reports serving the attempt, and
// records the attempt's failure when its status is in failureCodes. A gRPC
// response that the proxy accepted with 200 carries its status in the
// trailers, so it is read at the end of the stream instead.
func (f *RetryAvoidanceFilter) ResponseHeader(ctx context.Context, request *fwksched.InferenceRequest,
	response *fwkrh.Response, _ *fwkdl.EndpointMetadata) {
	if response == nil {
		return
	}
	a := f.attempt(request, response)
	if a == nil {
		return
	}
	if served, ok := metadata.ServedEndpoint(response.ReqMetadata); ok {
		if ref, found := a.pickedAt(served); found {
			a.served.Store(&ref)
		} else {
			a.unknownServer.Store(true)
		}
	}
	code, ok := responseStatus(response.Headers)
	if !ok {
		return
	}
	a.status.Store(int64(code))
	if code == http.StatusOK && grpcResponse(response.Headers) {
		return
	}
	if f.failed(code) {
		f.recordFailure(ctx, a, reasonStatus)
	}
}

// ResponseBody notes that the attempt made progress, and at the end of the
// stream records its failure: a gRPC status in failureCodes, or, with
// recordDisconnects, a client disconnect before any response body arrived and
// before the endpoint answered with a status other than 200.
func (f *RetryAvoidanceFilter) ResponseBody(ctx context.Context, request *fwksched.InferenceRequest,
	response *fwkrh.Response, _ *fwkdl.EndpointMetadata) {
	if response == nil {
		return
	}
	if !response.EndOfStream {
		if a := f.attempt(request, response); a != nil && !a.progressed.Load() {
			a.progressed.Store(true)
		}
		return
	}
	id := requestID(request, response)
	v, ok := f.attempts.LoadAndDelete(id)
	if !ok {
		return
	}
	a := v.(*attempt)
	if grpcResponse(response.Headers) {
		if status := response.Headers[grpcframe.HeaderStatus]; status != "" {
			if f.failed(grpcframe.HTTPStatus(status)) {
				f.recordFailure(ctx, a, reasonStatus)
			}
			return
		}
	}
	// Only a client disconnect says the client stopped waiting. A stream the
	// EPP ended itself, such as a request rejected before dispatch, is not the
	// endpoint's failure. A body counts as progress whether or not the parser
	// saw it: an opaque response's chunks bypass the plugins, but stamp the
	// first-token time.
	if !f.cfg.recordDisconnects || response.TerminationCause != fwkrh.TerminationCauseClientDisconnect ||
		a.progressed.Load() || !response.FirstTokenTimestamp.IsZero() {
		return
	}
	if code := a.status.Load(); code != 0 && code != http.StatusOK {
		// The endpoint already answered with a status outside failureCodes.
		return
	}
	f.recordFailure(ctx, a, reasonDisconnect)
}

func (f *RetryAvoidanceFilter) failed(code int) bool {
	_, ok := f.cfg.failureCodes[code]
	return ok
}

// recordFailure charges the attempt's failure, once, to the endpoint that
// served it.
func (f *RetryAvoidanceFilter) recordFailure(ctx context.Context, a *attempt, reason string) {
	if a.unknownServer.Load() || !a.recorded.CompareAndSwap(false, true) {
		return
	}
	ref := a.target
	if served := a.served.Load(); served != nil {
		ref = *served
	}
	failures.WithLabelValues(f.typedName.Name, reason).Inc()
	if f.failures.recordFailure(a.key, ref) {
		exhaustions.WithLabelValues(f.typedName.Name).Inc()
		log.FromContext(ctx).V(logutil.DEFAULT).Info("Attempts of a request failed on more endpoints than maxExcludedEndpoints, no longer excluding for it",
			"plugin", f.typedName.Name, "maxExcludedEndpoints", f.cfg.maxExcludedEndpoints)
	}
}

// attempt returns the state of the response's attempt, or nil when it is not
// recorded.
func (f *RetryAvoidanceFilter) attempt(request *fwksched.InferenceRequest, response *fwkrh.Response) *attempt {
	v, ok := f.attempts.Load(requestID(request, response))
	if !ok {
		return nil
	}
	return v.(*attempt)
}

// pickedAt returns the picked endpoint served at hostPort. An address shared
// by several picked endpoints, as data-parallel ranks behind one port share
// it, identifies none of them.
func (a *attempt) pickedAt(hostPort string) (endpointRef, bool) {
	host, port, err := net.SplitHostPort(hostPort)
	if err != nil {
		return endpointRef{}, false
	}
	var match endpointRef
	found := 0
	for _, ref := range a.picked {
		if ref.ip == host && ref.port == port {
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

// requestID returns the EPP request ID the attempt was recorded under.
func requestID(request *fwksched.InferenceRequest, response *fwkrh.Response) string {
	if response.RequestID != "" {
		return response.RequestID
	}
	if request != nil {
		return request.RequestID
	}
	return ""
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

// pruneLoop periodically frees expired failure records, drops failed
// endpoints that left the pool, and drops attempts that have stayed open too
// long to still be in flight.
func (f *RetryAvoidanceFilter) pruneLoop(ctx context.Context, handle fwkplugin.Handle) {
	ticker := time.NewTicker(pruneInterval)
	defer ticker.Stop()
	attemptTTL := max(minAttemptTTL, 2*f.cfg.ttl)
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			f.failures.pruneExpired()
			if ids := handle.PodList(); ids != nil {
				f.failures.prune(ids)
			}
			f.pruneAttempts(f.now(), attemptTTL)
		}
	}
}

// pruneAttempts drops attempts recorded more than ttl ago.
func (f *RetryAvoidanceFilter) pruneAttempts(now time.Time, ttl time.Duration) {
	f.attempts.Range(func(k, v any) bool {
		if now.Sub(v.(*attempt).started) > ttl {
			f.attempts.Delete(k)
		}
		return true
	})
}

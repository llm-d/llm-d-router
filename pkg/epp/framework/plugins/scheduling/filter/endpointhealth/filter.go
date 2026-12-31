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

package endpointhealth

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"strconv"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

const (
	// EndpointHealthFilterType is the type of the EndpointHealthFilter.
	EndpointHealthFilterType = "endpoint-health-filter"

	defaultPollFailureThreshold     = 3
	defaultPollFailureDuration      = 10 * time.Second
	defaultResponseFailureThreshold = 5
	defaultEjectionDuration         = 30 * time.Second
	defaultMaxEjectionDuration      = 5 * time.Minute
	defaultMaxEjectionPercent       = 10
	defaultStallMinRequests         = 2

	// pruneInterval is how often the state of endpoints that left the pool,
	// and of requests whose end was never observed, is dropped.
	pruneInterval = time.Minute
	// minPendingTTL is the shortest time a request may wait on an endpoint
	// before its state is dropped as never ending.
	minPendingTTL = time.Hour
)

// defaultResponseFailureCodes are the statuses a proxy in front of the model
// server returns when it cannot reach it. 500 and 504 are excluded: a model
// server returns 500 for errors specific to one request, and a proxy returns
// 504 when a slow but working model server exceeds its timeout.
var defaultResponseFailureCodes = []int{502, 503}

// parameters defines the parameters for EndpointHealthFilter.
type parameters struct {
	// PollSource is the name of the polling data source whose poll outcomes
	// decide poll health. Defaults to the default metrics data source.
	PollSource string `json:"pollSource,omitempty"`

	// PollFailureThreshold is the number of consecutive failed polls after
	// which an endpoint is marked unhealthy, provided they span at least
	// PollFailureDuration. Zero disables poll health. Defaults to 3.
	PollFailureThreshold *int `json:"pollFailureThreshold,omitempty"`

	// PollFailureDuration is how long polls must keep failing before an
	// endpoint is marked unhealthy. Defaults to 10s.
	PollFailureDuration *metav1.Duration `json:"pollFailureDuration,omitempty"`

	// ResponseFailureThreshold is the number of consecutive failed responses
	// after which an endpoint is ejected. Zero disables response health.
	// Defaults to 5.
	ResponseFailureThreshold *int `json:"responseFailureThreshold,omitempty"`

	// ResponseFailureCodes are the response statuses counted as failures.
	// Defaults to 502 and 503. A 504 attributed to the prefill or decode stage
	// always counts against that stage's endpoint regardless of this list. A
	// 503 that the proxy received from the model server does not count.
	ResponseFailureCodes []int `json:"responseFailureCodes,omitempty"`

	// EjectionDuration is how long the first response or stall ejection
	// lasts. Each further ejection before the endpoint shows it works lasts
	// one EjectionDuration longer. Defaults to 30s.
	EjectionDuration *metav1.Duration `json:"ejectionDuration,omitempty"`

	// MaxEjectionDuration caps the length of a response or stall ejection.
	// Defaults to 5m.
	MaxEjectionDuration *metav1.Duration `json:"maxEjectionDuration,omitempty"`

	// MaxEjectionPercent caps the endpoints under a response or stall
	// ejection at once, as a percentage of the endpoints the filter tracks,
	// rounded down. One endpoint can always be ejected. Defaults to 10.
	MaxEjectionPercent *int `json:"maxEjectionPercent,omitempty"`

	// StallDuration is how long an endpoint may return no body bytes of a
	// successful response while requests wait on it before it is ejected.
	// Zero disables stall health. Defaults to 0.
	StallDuration *metav1.Duration `json:"stallDuration,omitempty"`

	// StallMinRequests is the number of requests that must each have waited
	// at least StallDuration for the endpoint to be ejected. Defaults to 2.
	StallMinRequests *int `json:"stallMinRequests,omitempty"`
}

// config is the validated, defaulted form of parameters.
type config struct {
	pollSource               string
	pollFailureThreshold     int
	pollFailureDuration      time.Duration
	responseFailureThreshold int
	responseFailureCodes     map[int]struct{}
	ejectionDuration         time.Duration
	maxEjectionDuration      time.Duration
	maxEjectionPercent       int
	stallDuration            time.Duration
	stallMinRequests         int
}

func (p *parameters) applyDefaults() {
	if p.PollSource == "" {
		p.PollSource = sourcemetrics.MetricsDataSourceType
	}
	if p.PollFailureThreshold == nil {
		p.PollFailureThreshold = ptr.To(defaultPollFailureThreshold)
	}
	if p.PollFailureDuration == nil {
		p.PollFailureDuration = &metav1.Duration{Duration: defaultPollFailureDuration}
	}
	if p.ResponseFailureThreshold == nil {
		p.ResponseFailureThreshold = ptr.To(defaultResponseFailureThreshold)
	}
	if p.ResponseFailureCodes == nil {
		p.ResponseFailureCodes = defaultResponseFailureCodes
	}
	if p.EjectionDuration == nil {
		p.EjectionDuration = &metav1.Duration{Duration: defaultEjectionDuration}
	}
	if p.MaxEjectionDuration == nil {
		p.MaxEjectionDuration = &metav1.Duration{Duration: defaultMaxEjectionDuration}
	}
	if p.MaxEjectionPercent == nil {
		p.MaxEjectionPercent = ptr.To(defaultMaxEjectionPercent)
	}
	if p.StallDuration == nil {
		p.StallDuration = &metav1.Duration{}
	}
	if p.StallMinRequests == nil {
		p.StallMinRequests = ptr.To(defaultStallMinRequests)
	}
}

// toConfig validates the defaulted parameters and converts them to a config.
func (p *parameters) toConfig() (config, error) {
	var errs []error
	if *p.PollFailureThreshold < 0 {
		errs = append(errs, fmt.Errorf("pollFailureThreshold must be non-negative, got %d", *p.PollFailureThreshold))
	}
	if p.PollFailureDuration.Duration < 0 {
		errs = append(errs, fmt.Errorf("pollFailureDuration must be non-negative, got %v", p.PollFailureDuration.Duration))
	}
	if *p.ResponseFailureThreshold < 0 {
		errs = append(errs, fmt.Errorf("responseFailureThreshold must be non-negative, got %d", *p.ResponseFailureThreshold))
	}
	if p.StallDuration.Duration < 0 {
		errs = append(errs, fmt.Errorf("stallDuration must be non-negative, got %v", p.StallDuration.Duration))
	}
	stallHealth := p.StallDuration.Duration > 0
	if stallHealth && *p.StallMinRequests < 1 {
		errs = append(errs, fmt.Errorf("stallMinRequests must be at least 1, got %d", *p.StallMinRequests))
	}
	if *p.PollFailureThreshold == 0 && *p.ResponseFailureThreshold == 0 && p.StallDuration.Duration == 0 {
		errs = append(errs, errors.New("pollFailureThreshold, responseFailureThreshold and stallDuration are all zero, so the filter would keep every endpoint"))
	}
	codes := make(map[int]struct{}, len(p.ResponseFailureCodes))
	for _, code := range p.ResponseFailureCodes {
		if code < 500 || code > 599 {
			errs = append(errs, fmt.Errorf("responseFailureCodes must be 5xx statuses, got %d", code))
		}
		codes[code] = struct{}{}
	}
	if *p.ResponseFailureThreshold > 0 && len(codes) == 0 {
		errs = append(errs, errors.New("responseFailureCodes must not be empty when responseFailureThreshold is positive"))
	}
	if *p.ResponseFailureThreshold > 0 || stallHealth {
		if p.EjectionDuration.Duration <= 0 {
			errs = append(errs, fmt.Errorf("ejectionDuration must be positive, got %v", p.EjectionDuration.Duration))
		}
		if p.MaxEjectionDuration.Duration < p.EjectionDuration.Duration {
			errs = append(errs, fmt.Errorf("maxEjectionDuration (%v) must be at least ejectionDuration (%v)",
				p.MaxEjectionDuration.Duration, p.EjectionDuration.Duration))
		}
		if *p.MaxEjectionPercent < 1 || *p.MaxEjectionPercent > 100 {
			errs = append(errs, fmt.Errorf("maxEjectionPercent must be between 1 and 100, got %d", *p.MaxEjectionPercent))
		}
	}
	if len(errs) > 0 {
		return config{}, errors.Join(errs...)
	}
	return config{
		pollSource:               p.PollSource,
		pollFailureThreshold:     *p.PollFailureThreshold,
		pollFailureDuration:      p.PollFailureDuration.Duration,
		responseFailureThreshold: *p.ResponseFailureThreshold,
		responseFailureCodes:     codes,
		ejectionDuration:         p.EjectionDuration.Duration,
		maxEjectionDuration:      p.MaxEjectionDuration.Duration,
		maxEjectionPercent:       *p.MaxEjectionPercent,
		stallDuration:            p.StallDuration.Duration,
		stallMinRequests:         *p.StallMinRequests,
	}, nil
}

// compile-time type assertions
var _ fwksched.Filter = &EndpointHealthFilter{}
var _ fwkrh.PreRequest = &EndpointHealthFilter{}
var _ fwkrh.ResponseHeaderProcessor = &EndpointHealthFilter{}
var _ fwkrh.ResponseBodyProcessor = &EndpointHealthFilter{}
var _ fwkplugin.ConsumerPlugin = &EndpointHealthFilter{}
var _ fwkplugin.ProducerPlugin = &EndpointHealthFilter{}
var _ fwkdl.Registrant = &EndpointHealthFilter{}
var _ fwkdl.EndpointExtractor = &EndpointHealthFilter{}

// Factory defines the factory function for EndpointHealthFilter.
func Factory(name string, rawParameters *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
	params := parameters{}
	if rawParameters != nil {
		if err := rawParameters.Decode(&params); err != nil {
			return nil, fmt.Errorf("failed to parse the parameters of the '%s' filter - %w", EndpointHealthFilterType, err)
		}
	}
	filter, err := NewEndpointHealthFilter(name, params)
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

// NewEndpointHealthFilter validates the given parameters and returns a new
// EndpointHealthFilter with the given name.
func NewEndpointHealthFilter(name string, params parameters) (*EndpointHealthFilter, error) {
	if name == "" {
		name = EndpointHealthFilterType
	}
	params.applyDefaults()
	cfg, err := params.toConfig()
	if err != nil {
		return nil, fmt.Errorf("invalid parameters of the '%s' filter - %w", EndpointHealthFilterType, err)
	}
	return &EndpointHealthFilter{
		typedName:         fwkplugin.TypedName{Type: EndpointHealthFilterType, Name: name},
		pollStatusKey:     fwkdl.PollStatusDataKey(cfg.pollSource),
		responseStatusKey: fwkdl.ResponseStatusDataKey(name),
		tracker:           newTracker(cfg, name),
		now:               time.Now,
	}, nil
}

// EndpointHealthFilter drops endpoints that are failing. An endpoint is marked
// unhealthy when its metric polls keep failing, and ejected for a while when it
// returns consecutive failed responses or makes no progress while requests
// wait on it. When every candidate is unhealthy the filter keeps all of them.
type EndpointHealthFilter struct {
	typedName         fwkplugin.TypedName
	pollStatusKey     fwkplugin.DataKey
	responseStatusKey fwkplugin.DataKey
	tracker           *tracker
	now               func() time.Time
}

// TypedName returns the typed name of the plugin.
func (f *EndpointHealthFilter) TypedName() fwkplugin.TypedName {
	return f.typedName
}

// Consumes declares the poll status of the configured source when poll health
// is enabled, so a pollSource that names no configured source fails at startup.
func (f *EndpointHealthFilter) Consumes() fwkplugin.DataDependencies {
	if f.tracker.cfg.pollFailureThreshold == 0 {
		return fwkplugin.DataDependencies{}
	}
	return fwkplugin.DataDependencies{
		Required: map[fwkplugin.DataKey]any{f.pollStatusKey: &fwkdl.PollStatus{}},
	}
}

// Produces declares the run of failed responses of each endpoint when response
// health is enabled.
func (f *EndpointHealthFilter) Produces() map[fwkplugin.DataKey]any {
	if f.tracker.cfg.responseFailureThreshold == 0 {
		return nil
	}
	return map[fwkplugin.DataKey]any{f.responseStatusKey: &fwkdl.ResponseStatus{}}
}

// RegisterDependencies subscribes the filter to the endpoints of the pool, so it
// can attach their ResponseStatus.
func (f *EndpointHealthFilter) RegisterDependencies(r fwkdl.Registrar) error {
	if f.tracker.cfg.responseFailureThreshold == 0 {
		return nil
	}
	return r.Register(fwkdl.PendingRegistration{
		Owner:      f.typedName,
		SourceType: sourcenotifications.EndpointNotificationSourceType,
		Extractor:  f,
		DefaultSource: sourcenotifications.NewEndpointDataSource(
			sourcenotifications.EndpointNotificationSourceType,
			sourcenotifications.EndpointNotificationSourceType,
		),
	})
}

// Extract attaches the ResponseStatus of an endpoint that joined the pool. It is
// resolved on access, so a reader sees the latest response.
func (f *EndpointHealthFilter) Extract(_ context.Context, event fwkdl.EndpointEvent) error {
	endpoint := event.Endpoint
	if event.Type == fwkdl.EventDelete || endpoint == nil || endpoint.GetMetadata() == nil {
		return nil
	}
	id := any(endpoint.GetMetadata().ID) // boxed once, so a read does not allocate
	fwkdl.NewSlot[*fwkdl.DynamicAttribute](f.responseStatusKey).Put(endpoint.GetAttributes(), &fwkdl.DynamicAttribute{
		Get: func() fwkdl.Cloneable {
			md := endpoint.GetMetadata()
			if md == nil {
				return nil
			}
			return f.tracker.publishedRun(id, addressOf(md))
		},
	})
	return nil
}

// Filter keeps the endpoints that are not unhealthy, or every endpoint when
// none is healthy.
func (f *EndpointHealthFilter) Filter(ctx context.Context, _ *fwksched.InferenceRequest,
	endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	logger := log.FromContext(ctx)
	var statusBuf [64]*fwkdl.PollStatus // no allocation for pools of up to 64 endpoints
	var statuses []*fwkdl.PollStatus
	if f.tracker.cfg.pollFailureThreshold > 0 {
		statuses = statusBuf[:0]
		if len(endpoints) > len(statusBuf) {
			statuses = make([]*fwkdl.PollStatus, 0, len(endpoints))
		}
		for _, endpoint := range endpoints {
			statuses = append(statuses, peekPollStatus(endpoint, f.pollStatusKey))
		}
	}
	healthy := f.tracker.filter(logger, endpoints, statuses, f.now())

	if len(healthy) == 0 && len(endpoints) > 0 {
		failOpens.WithLabelValues(f.typedName.Name).Inc()
		logger.V(logutil.DEBUG).Info("Every candidate endpoint is unhealthy, keeping all", "candidates", len(endpoints))
		return endpoints
	}
	return healthy
}

// attributePeeker reads an attribute without cloning it.
type attributePeeker interface {
	Peek(fwkplugin.DataKey) (fwkdl.Cloneable, bool)
}

// peekPollStatus returns the endpoint's poll status, or nil when its source
// never failed. The tracker only reads it, so it is not cloned.
func peekPollStatus(endpoint fwksched.Endpoint, key fwkplugin.DataKey) *fwkdl.PollStatus {
	var raw fwkdl.Cloneable
	if peeker, ok := endpoint.(attributePeeker); ok {
		raw, _ = peeker.Peek(key)
	} else {
		raw, _ = endpoint.Get(key)
	}
	status, _ := raw.(*fwkdl.PollStatus)
	return status
}

// ResponseHeader counts the response status toward the serving endpoint's
// response health, stops a request served by another endpoint from counting
// toward the picked endpoint's stall health, and registers a disaggregated
// request on the decode endpoint once the sidecar's header confirms handoff.
// The status of a gRPC or event-stream response is not final when its headers
// arrive: a gRPC status is carried by the trailers, or by the headers of a
// trailers-only response, and a model server that fails after it sent the
// headers of an event stream reports the failure in an error event. Such
// responses are counted at the end of the stream in ResponseBody instead.
// Counting the header-time :status 200 as a success would reset the endpoint's
// failure run between two failures that only the end of the stream reports.
func (f *EndpointHealthFilter) ResponseHeader(ctx context.Context, request *fwksched.InferenceRequest,
	response *fwkrh.Response, targetEndpoint *fwkdl.EndpointMetadata) {
	if response == nil {
		return
	}
	if f.tracker.stallEnabled() && targetEndpoint != nil {
		f.observeStallHeader(request, response, targetEndpoint)
	}
	if grpcResponse(response.Headers) || eventStreamResponse(response.Headers) {
		return
	}
	code, ok := responseStatus(response.Headers)
	if !ok {
		return
	}
	f.observeResponseStatus(ctx, request, response, targetEndpoint, code)
}

var _ fwkrh.ResponseBodyEndOfStreamOnly = (*EndpointHealthFilter)(nil)

// ResponseBodyEndOfStreamOnly implements fwkrh.ResponseBodyEndOfStreamOnly.
// Intermediate chunks are only observed when stall tracking is enabled.
func (f *EndpointHealthFilter) ResponseBodyEndOfStreamOnly() bool {
	return !f.tracker.stallEnabled()
}

// ResponseBody records the body event toward the serving endpoint's stall
// health, and counts a gRPC or event-stream response's status toward its
// response health once the stream ended. A gRPC status is the grpc-status the
// headers or the trailers carried, mapped to the HTTP status it corresponds
// to. A gRPC stream that ended without a status the EPP could see, such as a
// disconnect before the trailers arrived, counts nothing toward response
// health. An event stream's status is the end-of-stream :status, which names
// the status of the error event a failed stream carried. An event stream cut
// short after its headers counts only an error status, so an aborted stream
// does not reset the endpoint's failure run.
func (f *EndpointHealthFilter) ResponseBody(ctx context.Context, request *fwksched.InferenceRequest,
	response *fwkrh.Response, targetEndpoint *fwkdl.EndpointMetadata) {
	if response == nil {
		return
	}
	f.observeStallBody(request, response, targetEndpoint)
	if !response.EndOfStream {
		return
	}
	switch {
	case grpcResponse(response.Headers):
		grpcStatus := response.Headers[grpcframe.HeaderStatus]
		if grpcStatus == "" {
			return
		}
		f.observeResponseStatus(ctx, request, response, targetEndpoint, grpcframe.HTTPStatus(grpcStatus))
	case eventStreamResponse(response.Headers):
		code, ok := responseStatus(response.Headers)
		if !ok || code < http.StatusBadRequest && response.TerminationCause != fwkrh.TerminationCauseNatural {
			return
		}
		f.observeResponseStatus(ctx, request, response, targetEndpoint, code)
	}
}

// PreRequest records the request on the endpoint the EPP sent it to, so stall
// health can tell how long it has waited. A request that ran disaggregated
// prefill or encode is not recorded here so upstream stage latency is not
// charged to the decode endpoint; streaming disaggregated requests are
// registered in ResponseHeader once the sidecar confirms handoff.
func (f *EndpointHealthFilter) PreRequest(_ context.Context, request *fwksched.InferenceRequest,
	result *fwksched.SchedulingResult) error {
	if !f.tracker.stallEnabled() || request == nil || request.RequestID == "" || disaggregated(result) {
		return nil
	}
	target := result.PrimaryEndpoint()
	if target == nil {
		return nil
	}
	md := target.GetMetadata()
	if md == nil {
		return nil
	}
	f.tracker.observeDispatch(md.ID, addressOf(md), request.RequestID, fwkdl.ID{}, f.now())
	return nil
}

// observeStallHeader removes a request served by another endpoint from the
// picked endpoint's stall wait, and registers a disaggregated request on its
// decode endpoint once a 2xx response header carries StageNonePrefilled or
// StageNone.
func (f *EndpointHealthFilter) observeStallHeader(request *fwksched.InferenceRequest,
	response *fwkrh.Response, targetEndpoint *fwkdl.EndpointMetadata) {
	address := addressOf(targetEndpoint)
	id := requestID(request, response)
	if servedElsewhere(response, address) {
		f.tracker.forget(targetEndpoint.ID, address, id)
		return
	}
	if id == "" {
		return
	}
	stage := failedStage(request, response)
	if stage != routing.StageNonePrefilled && stage != routing.StageNone {
		return
	}
	code, ok := responseStatus(response.Headers)
	if !ok || code < 200 || code > 299 {
		return
	}
	if grpcResponse(response.Headers) && response.Headers[grpcframe.HeaderStatus] != "" {
		return
	}
	var peer fwkdl.ID
	if prefill := prefillTarget(request); prefill != nil {
		peer = prefill.ID
	}
	f.tracker.observeDispatch(targetEndpoint.ID, address, id, peer, f.now())
}

// observeStallBody records a response body event toward stall health. Body
// bytes of a successful response are progress. A server returns the headers
// of a streaming request as soon as it accepts it, before it produces any
// output, so response headers do not count. The end of the response ends the
// request's wait, whatever its cause.
func (f *EndpointHealthFilter) observeStallBody(request *fwksched.InferenceRequest,
	response *fwkrh.Response, targetEndpoint *fwkdl.EndpointMetadata) {
	if !f.tracker.stallEnabled() || targetEndpoint == nil {
		return
	}
	// The body of an unattributed response can come from a rank the sidecar
	// picked, so it is no progress of this endpoint either. Such a request has no
	// entry in the tracker, because observeStallHeader adds none for this stage.
	if failedStage(request, response) == routing.StageUnattributed {
		return
	}
	address := addressOf(targetEndpoint)
	id := requestID(request, response)
	if servedElsewhere(response, address) {
		f.tracker.forget(targetEndpoint.ID, address, id)
		return
	}
	f.tracker.observeBody(targetEndpoint.ID, address, id, bodyProgress(response),
		response.EndOfStream, silentTermination(response), f.now())
}

// silentTermination reports whether an end-of-stream event ended without server
// output due to a disconnect, stream error, or unobserved termination rather
// than a natural response, flow-control eviction, or server error status.
func silentTermination(response *fwkrh.Response) bool {
	if !response.EndOfStream {
		return false
	}
	switch response.TerminationCause {
	case fwkrh.TerminationCauseClientDisconnect,
		fwkrh.TerminationCauseError,
		fwkrh.TerminationCauseNotObserved:
	default:
		return false
	}
	if code, ok := responseStatus(response.Headers); ok && (code < 200 || code > 299) {
		return false
	}
	if grpcResponse(response.Headers) {
		if gs := response.Headers[grpcframe.HeaderStatus]; gs != "" && gs != grpcframe.StatusOK {
			return false
		}
	}
	return true
}

// bodyProgress reports whether a response body event delivered output of a
// successful response. The end of a stream that did not complete delivers
// none: an intermediate call has already counted any bytes it carried.
func bodyProgress(response *fwkrh.Response) bool {
	if code, ok := responseStatus(response.Headers); !ok || code < 200 || code > 299 {
		return false
	}
	if response.EndOfStream && response.TerminationCause != fwkrh.TerminationCauseNatural {
		return false
	}
	if !grpcResponse(response.Headers) {
		return true
	}
	// The status of a gRPC stream arrives in its trailers, so an intermediate
	// message counts until a failed status is known.
	status := response.Headers[grpcframe.HeaderStatus]
	if response.EndOfStream {
		return status == grpcframe.StatusOK
	}
	return status == "" || status == grpcframe.StatusOK
}

// servedElsewhere reports whether the proxy served the request from an
// endpoint other than the one at address, which the EPP picked first.
func servedElsewhere(response *fwkrh.Response, address endpointAddress) bool {
	served, ok := metadata.ServedEndpoint(response.ReqMetadata)
	return ok && !address.is(served)
}

// requestID returns the ID the request was recorded under at PreRequest.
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
	if result == nil {
		return false
	}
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

func eventStreamResponse(headers map[string]string) bool {
	return reqcommon.IsEventStream(headers[reqcommon.HeaderContentType])
}

// failedStage returns the sidecar's failed-stage marker on response, or empty
// when the request carried no disaggregated routing headers. The sidecar drops
// a marker the model server set, but a pool without the sidecar forwards one
// through, and its failures must still count. The request headers, not the
// resolved prefill target, decide: an address that matches no scheduled
// endpoint still ran the sidecar.
func failedStage(request *fwksched.InferenceRequest, response *fwkrh.Response) string {
	if request == nil ||
		(request.Headers[routing.PrefillEndpointHeader] == "" && request.Headers[routing.EncoderEndpointsHeader] == "") {
		return ""
	}
	return response.Headers[routing.FailedStageHeader]
}

// observeResponseStatus charges code, the response status of the endpoint that
// served the request, to the endpoint's response health. A response for a
// request that ran disaggregated prefill is the decode endpoint's relay of
// every stage's outcome, so a failure is charged to the endpoint that ran the
// failed stage, named on the failed-stage header, and to no endpoint when the
// stage is not marked.
func (f *EndpointHealthFilter) observeResponseStatus(ctx context.Context, request *fwksched.InferenceRequest,
	response *fwkrh.Response, targetEndpoint *fwkdl.EndpointMetadata, code int) {
	if f.tracker.cfg.responseFailureThreshold == 0 || targetEndpoint == nil {
		return
	}
	address := addressOf(targetEndpoint)
	// The proxy can serve a request from a later endpoint of those picked, and
	// that response says nothing about the target.
	if servedElsewhere(response, address) {
		return
	}
	_, failed := f.tracker.cfg.responseFailureCodes[code]
	if code == http.StatusServiceUnavailable && answeredByUpstream(response.Headers) {
		// The model server's own 503. vLLM and SGLang return it when their
		// queue is full.
		failed = false
	}
	prefill := prefillTarget(request)
	stage := failedStage(request, response)

	switch stage {
	case routing.StageDecode, routing.StageNone:
		// The decode stage ran on the picked endpoint. StageNone covers a
		// decode failure the sidecar learned of only after the response was
		// written, and every successful response. A decode 504 reports a
		// sidecar-attributed decode timeout, so like a prefill 504 it counts
		// even when 504 is outside responseFailureCodes.
		if stage == routing.StageDecode && code == http.StatusGatewayTimeout {
			failed = true
		}
	case routing.StageNonePrefilled:
		// As StageNone, and the prefill stage completed, which resets the
		// prefill endpoint's failure run whatever the decode stage returned.
		if prefill != nil {
			f.tracker.observeResponse(log.FromContext(ctx), prefill.ID, addressOf(prefill), false, f.now())
		}
	case routing.StagePrefill:
		// A prefill 504 reports a sidecar-attributed prefill timeout, so it
		// counts against the prefill endpoint even when 504 is outside
		// responseFailureCodes.
		if code == http.StatusGatewayTimeout {
			failed = true
		}
		if prefill == nil || !failed {
			// No prefill endpoint to charge, or a status outside
			// responseFailureCodes, which is neither a failure nor a reset.
			return
		}
		f.tracker.observeResponse(log.FromContext(ctx), prefill.ID, addressOf(prefill), failed, f.now())
		return
	case "":
		if failed && prefill != nil {
			// The request ran prefill on a sidecar that predates the
			// failed-stage header, so the status cannot be attributed.
			return
		}
	default:
		// An encode failure names no single endpoint, and StageUnattributed or
		// an unknown stage says nothing about any of them.
		return
	}
	f.tracker.observeResponse(log.FromContext(ctx), targetEndpoint.ID, address, failed, f.now())
}

// answeredByUpstream reports whether the proxy received the response from the
// upstream rather than writing it. It is false for a gRPC response: the P/D
// sidecar reports an unreachable decoder or prefill endpoint as UNAVAILABLE,
// the status that maps to 503.
func answeredByUpstream(headers map[string]string) bool {
	return headers[reqcommon.HeaderEnvoyUpstreamServiceTime] != "" && !grpcResponse(headers)
}

// prefillTarget returns the endpoint the EPP picked to prefill request, or nil
// when the request names no prefill target or the scheduling result holds no
// endpoint at its address. The address the sidecar dials travels on the
// prefill routing header, which the disagg profile handler sets from the
// prefill profile's pick.
func prefillTarget(request *fwksched.InferenceRequest) *fwkdl.EndpointMetadata {
	if request == nil || request.SchedulingResult == nil {
		return nil
	}
	host, port, err := net.SplitHostPort(request.Headers[routing.PrefillEndpointHeader])
	if err != nil {
		return nil
	}
	address := endpointAddress{ip: host, port: port}
	for _, result := range request.SchedulingResult.ProfileResults {
		if result == nil {
			continue
		}
		for _, endpoint := range result.TargetEndpoints {
			if md := endpoint.GetMetadata(); md != nil && addressOf(md) == address {
				return md
			}
		}
	}
	return nil
}

// endpointAddress is the IP address and port an endpoint serves on. Building
// it from the endpoint's metadata does not allocate, so the response hooks
// can identify the endpoint on every body chunk.
type endpointAddress struct {
	ip   string
	port string
}

func addressOf(md *fwkdl.EndpointMetadata) endpointAddress {
	return endpointAddress{ip: md.GetIPAddress(), port: md.GetPort()}
}

// is reports whether hostPort, in the host:port form the proxy and the
// routing headers use, names the address.
func (a endpointAddress) is(hostPort string) bool {
	host, port, err := net.SplitHostPort(hostPort)
	return err == nil && host == a.ip && port == a.port
}

func responseStatus(headers map[string]string) (int, bool) {
	raw, ok := headers[reqcommon.PseudoHeaderStatus]
	if !ok {
		raw, ok = headers[reqcommon.HeaderStatus]
	}
	if !ok {
		return 0, false
	}
	code, err := strconv.Atoi(raw)
	return code, err == nil
}

// pruneLoop periodically drops the state of endpoints that left the pool, and
// of requests that have waited too long to still be waiting on an endpoint.
func (f *EndpointHealthFilter) pruneLoop(ctx context.Context, handle fwkplugin.Handle) {
	ticker := time.NewTicker(pruneInterval)
	defer ticker.Stop()
	pendingTTL := max(minPendingTTL, 2*f.tracker.cfg.stallDuration)
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			if ids := handle.PodList(); ids != nil {
				f.tracker.prune(ids)
			}
			if f.tracker.stallEnabled() {
				f.tracker.prunePending(f.now(), pendingTTL)
			}
		}
	}
}

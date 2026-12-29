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

// Package modelhealth observes inference output and checks inactive endpoints.
package modelhealth

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"net"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/wait"
	compbasemetrics "k8s.io/component-base/metrics"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrmodels "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/models"
	extmodels "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/models"
	srcmodels "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/models"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const InferenceHealthProducerType = "model-inference-health"

var InferenceHealthDataKey = fwkplugin.NewDataKey("InferenceHealth", InferenceHealthProducerType)

// InferenceHealth reports recent output for monitoring. Up is meaningful only when Known.
type InferenceHealth struct {
	Model, Reason             string
	Known, Up                 bool
	ObservedAt, LastSuccessAt time.Time
}

func (s InferenceHealth) Clone() fwkdl.Cloneable { return &s }

// Config configures checks for each aggregated endpoint's discovered base model.
type Config struct {
	InactivityInterval  metav1.Duration `json:"inactivityInterval,omitempty"`
	RequestTimeout      metav1.Duration `json:"requestTimeout,omitempty"`
	MaxObservationAge   metav1.Duration `json:"maxObservationAge,omitempty"`
	MaxConcurrentProbes int             `json:"maxConcurrentProbes,omitempty"`
	Scheme              string          `json:"scheme,omitempty"`
}

type endpointState struct {
	endpoint     fwkdl.Endpoint
	metadata     *fwkdl.EndpointMetadata
	cancel       context.CancelFunc
	ctx          context.Context
	busy         bool
	discoveredAt time.Time
	jitter       float64
	revision     uint64
	failures     int
	health       InferenceHealth
}

// Monitor owns inference-health judgments for the discovered endpoints.
type Monitor struct {
	name      fwkplugin.TypedName
	key       fwkplugin.DataKey
	cfg       Config
	ctx       context.Context
	client    *http.Client
	active    int
	maxDelay  time.Duration
	mu        sync.Mutex
	endpoints map[fwkdl.ID]*endpointState
}

// Factory creates an opt-in health monitor. Endpoint notifications start checks.
func Factory(name string, decoder *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
	if handle == nil || handle.Context() == nil || handle.Metrics() == nil {
		return nil, errors.New("plugin handle, context and metrics are required")
	}
	cfg := Config{
		InactivityInterval:  metav1.Duration{Duration: 10 * time.Second},
		RequestTimeout:      metav1.Duration{Duration: 3 * time.Second},
		MaxObservationAge:   metav1.Duration{Duration: time.Minute},
		MaxConcurrentProbes: 4, Scheme: "http",
	}
	if decoder != nil {
		if err := decoder.Decode(&cfg); err != nil {
			return nil, err
		}
	}
	if cfg.Scheme != "http" && cfg.Scheme != "https" {
		return nil, errors.New("scheme must be http or https")
	}
	if cfg.MaxConcurrentProbes < 1 || cfg.MaxConcurrentProbes > 64 {
		return nil, fmt.Errorf("maxConcurrentProbes %d must be between 1 and 64", cfg.MaxConcurrentProbes)
	}
	for field, d := range map[string]time.Duration{"inactivityInterval": cfg.InactivityInterval.Duration, "requestTimeout": cfg.RequestTimeout.Duration, "maxObservationAge": cfg.MaxObservationAge.Duration} {
		if d <= 0 || d > 24*time.Hour {
			return nil, fmt.Errorf("%s %v must be positive and at most 24h", field, d)
		}
	}
	tick := min(time.Second, max(time.Millisecond, cfg.InactivityInterval.Duration/10))
	refresh := cfg.MaxObservationAge.Duration - cfg.RequestTimeout.Duration - tick
	if refresh < cfg.InactivityInterval.Duration*11/10 {
		return nil, fmt.Errorf("maxObservationAge %v must cover inactivityInterval with jitter, requestTimeout and one tick (%v)", cfg.MaxObservationAge.Duration, tick)
	}
	for _, c := range []prometheus.Collector{healthUp, probeResults} {
		err := handle.Metrics().Register(c)
		var registered prometheus.AlreadyRegisteredError
		if err != nil && (!errors.As(err, &registered) || registered.ExistingCollector != c) {
			return nil, err
		}
	}
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.Proxy = nil
	p := &Monitor{
		name: fwkplugin.TypedName{Type: InferenceHealthProducerType, Name: name},
		key:  InferenceHealthDataKey.WithNonEmptyProducerName(name),
		cfg:  cfg, ctx: handle.Context(), maxDelay: refresh * 10 / 11,
		client:    &http.Client{Transport: transport, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }},
		endpoints: make(map[fwkdl.ID]*endpointState),
	}
	go p.run(tick)
	return p, nil
}

func (p *Monitor) TypedName() fwkplugin.TypedName { return p.name }
func (p *Monitor) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{p.key: InferenceHealth{}}
}
func (p *Monitor) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{Optional: map[fwkplugin.DataKey]any{attrmodels.ModelsAttributeKey: attrmodels.ModelDataCollection{}}}
}

func (p *Monitor) RegisterDependencies(r fwkdl.Registrar) error {
	if err := r.Register(fwkdl.PendingRegistration{Owner: p.name, SourceType: notifications.EndpointNotificationSourceType, Extractor: p,
		DefaultSource: notifications.NewEndpointDataSource(notifications.EndpointNotificationSourceType, notifications.EndpointNotificationSourceType)}); err != nil {
		return err
	}
	return r.Register(fwkdl.PendingRegistration{Owner: p.name, SourceType: srcmodels.ModelsDataSourceType, Extractor: extmodels.NewModelExtractor()})
}

func (p *Monitor) Extract(ctx context.Context, event fwkdl.EndpointEvent) error {
	if event.Endpoint == nil || event.Endpoint.GetMetadata() == nil {
		return nil
	}
	md := event.Endpoint.GetMetadata()
	p.mu.Lock()
	defer p.mu.Unlock()
	s := p.endpoints[md.ID]
	if event.Type == fwkdl.EventDelete {
		if s != nil && s.endpoint == event.Endpoint {
			p.removeLocked(s)
		}
		return nil
	}
	if s != nil {
		if s.endpoint == event.Endpoint && s.metadata.Equal(md) {
			return nil
		}
		p.removeLocked(s)
	}
	if p.ctx.Err() != nil || md.Labels[bylabel.RoleLabel] != "" || md.RankByHeader || md.RankIndex != 0 {
		log.FromContext(ctx).V(logging.DEBUG).Info("Skipping disaggregated or ranked endpoint", "endpoint", md.ID)
		return nil
	}
	child, cancel := context.WithCancel(p.ctx)
	s = &endpointState{endpoint: event.Endpoint, metadata: md.Clone(), ctx: child, cancel: cancel}
	p.endpoints[md.ID] = s
	p.refreshLocked(s, time.Now())
	event.Endpoint.GetAttributes().Put(p.key, &fwkdl.DynamicAttribute{Get: func() fwkdl.Cloneable {
		p.mu.Lock()
		defer p.mu.Unlock()
		if s.ctx.Err() != nil {
			return nil
		}
		p.refreshLocked(s, time.Now())
		return s.health.Clone()
	}})
	return nil
}

func (p *Monitor) removeLocked(s *endpointState) {
	s.cancel()
	delete(p.endpoints, s.metadata.ID)
	healthUp.DeleteLabelValues(p.labels(s)...)
}

// A changed base model invalidates outstanding probes and previous observations.
func (p *Monitor) refreshLocked(s *endpointState, now time.Time) {
	models, _ := fwkdl.ReadAttribute[attrmodels.ModelDataCollection](s.endpoint.GetAttributes(), attrmodels.ModelsAttributeKey)
	model := ""
	for _, m := range models {
		if m.Parent != "" {
			continue
		}
		if m.ID == "" || len(m.ID) > metricsutil.MaxLabelValueLength || strings.TrimSpace(m.ID) != m.ID || (model != "" && model != m.ID) {
			model = ""
			break
		}
		model = m.ID
	}
	h := &s.health
	if h.Model != model || s.discoveredAt.IsZero() {
		healthUp.DeleteLabelValues(p.labels(s)...)
		s.discoveredAt = now
		s.jitter = rand.Float64() / 10 // #nosec G404 -- scheduling jitter
		s.revision++
		s.failures = 0
		*h = InferenceHealth{Model: model, Reason: "unobserved"}
		if model == "" {
			h.Reason = "model-unavailable"
		}
		log.FromContext(p.ctx).V(logging.DEFAULT).Info("Inference model discovery", "endpoint", s.metadata.ID, "model", model, "reason", h.Reason)
	}
	if h.Known && now.Sub(h.ObservedAt) >= p.cfg.MaxObservationAge.Duration {
		h.Known, h.Up, h.Reason = false, false, "stale"
		healthUp.DeleteLabelValues(p.labels(s)...)
	}
}

func (p *Monitor) labels(s *endpointState) []string {
	id := s.metadata.ID
	return []string{id.Name, id.Namespace, s.metadata.Port, p.name.Name, s.health.Model}
}

func (p *Monitor) observeLocked(s *endpointState, reason string, now time.Time) {
	h := &s.health
	s.revision++
	s.jitter = rand.Float64() / 10 // #nosec G404 -- scheduling jitter
	h.ObservedAt, h.Reason, h.Known = now, reason, true
	h.Up = reason == "success" || reason == "business-output"
	value := 0.0
	if h.Up {
		value = 1
		h.LastSuccessAt = now
		s.failures = 0
	} else {
		s.failures++
	}
	if _, overflow := eppmetrics.BoundModelNameWithOverflow(h.Model); !overflow {
		healthUp.WithLabelValues(p.labels(s)...).Set(value)
	}
}

func (p *Monitor) due(s *endpointState, now time.Time) bool {
	since := cmp.Or(s.health.ObservedAt, s.discoveredAt)
	base := p.cfg.InactivityInterval.Duration
	metrics := s.endpoint.GetMetrics()
	load, ok := metrics.ScalarSample(fwkdl.ScalarFieldRunningRequestsSize)
	if !ok || !load.FreshWithin(p.cfg.MaxObservationAge.Duration) || load.Value > 0 || metrics.WaitingQueueSize > 0 {
		base = max(base, time.Minute)
	}
	// Apply backoff to the current load and leave room for jitter at the cap.
	for i := 0; i < s.failures && base < p.maxDelay; i++ {
		base *= 2
	}
	base = min(base, p.maxDelay)
	return now.Sub(since) >= base+time.Duration(float64(base)*s.jitter)
}

func (p *Monitor) run(tick time.Duration) {
	wait.NonSlidingUntilWithContext(p.ctx, func(context.Context) {
		p.mu.Lock()
		defer p.mu.Unlock()
		now := time.Now()
		for _, s := range p.endpoints {
			p.refreshLocked(s, now)
			if !s.busy && s.health.Model != "" && p.active < p.cfg.MaxConcurrentProbes && p.due(s, now) {
				s.busy = true
				p.active++
				go p.check(s, s.revision, s.health.Model)
			}
		}
	}, tick)
	p.mu.Lock()
	for _, s := range p.endpoints {
		p.removeLocked(s)
	}
	p.mu.Unlock()
	p.client.CloseIdleConnections()
}

func (p *Monitor) check(s *endpointState, revision uint64, model string) {
	reason := p.probe(s.ctx, s.metadata, model)
	p.mu.Lock()
	defer p.mu.Unlock()
	p.active--
	s.busy = false
	if s.ctx.Err() != nil {
		return
	}
	outcome := "error"
	if reason == "success" {
		outcome = "success"
	}
	probeResults.WithLabelValues(p.name.Name, outcome, reason).Inc()
	now := time.Now()
	p.refreshLocked(s, now)
	if s.revision == revision {
		p.observeLocked(s, reason, now)
	}
}

func (*Monitor) ResponseBodyEndOfStreamOnly() bool { return true }

// ResponseBody accepts parsed output only from the selected model and server.
func (p *Monitor) ResponseBody(_ context.Context, req *fwksched.InferenceRequest, resp *fwkrh.Response, target *fwkdl.EndpointMetadata) {
	if resp == nil || !resp.EndOfStream || resp.TerminationCause != fwkrh.TerminationCauseNatural || req == nil || target == nil {
		return
	}
	if resp.Usage.CompletionTokens <= 0 && (resp.Completion == nil || resp.Completion.Text == "") {
		return
	}
	status, err := strconv.Atoi(cmp.Or(resp.Headers[reqcommon.PseudoHeaderStatus], resp.Headers[reqcommon.HeaderStatus]))
	served, reported := metadata.ServedEndpoint(resp.ReqMetadata)
	failedGRPC := grpcframe.IsContentType(resp.Headers[reqcommon.HeaderContentType]) && resp.Headers[grpcframe.HeaderStatus] != grpcframe.StatusOK
	if err != nil || status < 200 || status >= 300 || failedGRPC || (reported && served != net.JoinHostPort(target.Address, target.Port)) {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	s := p.endpoints[target.ID]
	if s == nil || !s.metadata.Equal(target) {
		return
	}
	now := time.Now()
	p.refreshLocked(s, now)
	if s.health.Model != "" && req.TargetModel == s.health.Model && !resp.ReceivedTimestamp.Before(s.discoveredAt) {
		p.observeLocked(s, "business-output", now)
	}
}

const maxProbeBodyBytes = 1 << 20

func (p *Monitor) probe(parent context.Context, md *fwkdl.EndpointMetadata, model string) string {
	ctx, cancel := context.WithTimeout(parent, p.cfg.RequestTimeout.Duration)
	defer cancel()
	payload, _ := json.Marshal(map[string]any{
		reqcommon.FieldModel:     model,
		reqcommon.FieldMessages:  []map[string]string{{reqcommon.FieldRole: reqcommon.RoleUser, reqcommon.FieldContent: "Hi"}},
		reqcommon.FieldMaxTokens: 1, reqcommon.FieldStream: false,
		"ignore_eos": true, "temperature": 0,
	})
	target := url.URL{Scheme: p.cfg.Scheme, Host: net.JoinHostPort(md.Address, md.Port), Path: reqcommon.PathChatCompletions}
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, target.String(), bytes.NewReader(payload))
	if err != nil {
		return "invalid-request"
	}
	request.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
	if auth := reqcommon.VLLMAPIKeyAuthorization(); auth != "" {
		request.Header.Set("Authorization", auth)
	}
	response, err := p.client.Do(request)
	if err != nil {
		return probeError(ctx, err)
	}
	defer response.Body.Close()
	if response.StatusCode < http.StatusOK || response.StatusCode >= http.StatusMultipleChoices {
		_, _ = io.Copy(io.Discard, io.LimitReader(response.Body, maxProbeBodyBytes))
		log.FromContext(ctx).V(logging.DEFAULT).Info("Inference probe HTTP error", "endpoint", target.Host, "status", response.StatusCode)
		return "http-error"
	}
	body, err := io.ReadAll(io.LimitReader(response.Body, maxProbeBodyBytes+1))
	if err != nil {
		return probeError(ctx, err)
	}
	if len(body) > maxProbeBodyBytes {
		return "response-too-large"
	}
	var result struct {
		Object, Model string
		Error         *json.RawMessage
		Choices       []struct {
			Message      struct{ Content string }
			FinishReason string `json:"finish_reason"`
		}
		Usage struct {
			CompletionTokens int `json:"completion_tokens"`
		}
	}
	if err := json.Unmarshal(body, &result); err != nil || result.Model != model || result.Object != reqcommon.ObjectChatCompletion || len(result.Choices) != 1 || result.Error != nil {
		log.FromContext(ctx).V(logging.DEFAULT).Info("Invalid chat completion", "endpoint", target.Host, "decodeError", err, "modelMatch", result.Model == model, "objectMatch", result.Object == reqcommon.ObjectChatCompletion, "choices", len(result.Choices), "errorField", result.Error != nil)
		return "invalid-response"
	}
	choice := result.Choices[0]
	finished := choice.FinishReason == "stop" || choice.FinishReason == "length"
	if !finished || (choice.Message.Content == "" && result.Usage.CompletionTokens <= 0) {
		log.FromContext(ctx).V(logging.DEFAULT).Info("Incomplete chat completion", "endpoint", target.Host, "validFinish", finished)
		return "invalid-response"
	}
	if ctx.Err() != nil {
		return "timeout"
	}
	return "success"
}

func probeError(ctx context.Context, err error) string {
	log.FromContext(ctx).V(logging.DEFAULT).Info("Inference probe failed", "error", err)
	if errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return "timeout"
	}
	return "transport-error"
}

var (
	healthUp = prometheus.NewGaugeVec(prometheus.GaugeOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "model_inference_up",
		Help:      metricsutil.HelpMsgWithStability("Whether the latest valid model inference check passed. Unknown or expired results have no series.", compbasemetrics.ALPHA),
	}, []string{"endpoint_name", "namespace", "port", "producer_name", "target_model_name"})
	probeResults = prometheus.NewCounterVec(prometheus.CounterOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "model_inference_probes_total",
		Help:      metricsutil.HelpMsgWithStability("Total model inference probes by outcome and reason.", compbasemetrics.ALPHA),
	}, []string{"producer_name", "outcome", "reason"})
)

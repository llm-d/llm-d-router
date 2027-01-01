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

// Package latencyreporter provides a response plugin that records each completed request's
// outcome, time to first token and time per output token, labeled by priority, prompt-length
// bucket and prefill/decode path.
package latencyreporter

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"sync"

	"github.com/prometheus/client_golang/prometheus"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
)

const (
	// PluginType is the registered plugin type.
	PluginType = "latency-reporter"

	pathRemote = "remote"
	pathLocal  = "local"

	// Outcome values match llm_d_epp_request_outcome_total. A request rejected before dispatch
	// produces no response, so "rejected" never reaches this plugin.
	outcomeCompleted = "completed"
	outcomeEvicted   = "evicted"
	outcomeCancelled = "cancelled"
	outcomeFailed    = "failed"
)

var (
	_ plugin.ConsumerPlugin                       = &Plugin{}
	_ requesthandling.ResponseHeaderProcessor     = &Plugin{}
	_ requesthandling.ResponseBodyProcessor       = &Plugin{}
	_ requesthandling.ResponseBodyEndOfStreamOnly = &Plugin{}
)

// Parameters is the plugin configuration.
type Parameters struct {
	// PromptBuckets are increasing upper bounds, in prompt tokens. A request is labeled
	// "le<bound>" for the first bound it does not exceed, else "gt<last bound>". With no bounds
	// every request is labeled "all".
	PromptBuckets []int `json:"promptBuckets,omitempty"`
	// PrefillProfileName is the scheduling profile whose result marks a remote prefill.
	// Empty follows the prefill profile name in the scheduling result.
	PrefillProfileName string `json:"prefillProfileName,omitempty"`
	// Priorities limits recording to these served priorities. Empty records every priority.
	Priorities []int `json:"priorities,omitempty"`
}

// Plugin records per-request outcome and latency. See the package README.
type Plugin struct {
	typedName      plugin.TypedName
	buckets        []int
	bucketLabels   []string
	prefillProfile string
	priorities     map[int]struct{} // nil records every priority

	// sync.Map: a request stores its status at the response headers and removes it at end of
	// stream, so requests use disjoint keys (godoc case 2).
	statuses sync.Map // key: RequestID, value: HTTP status string
}

// PluginFactory builds the plugin from its parameters.
func PluginFactory(name string, rawParameters *json.Decoder, handle plugin.Handle) (plugin.Plugin, error) {
	var params Parameters
	if rawParameters != nil {
		if err := rawParameters.Decode(&params); err != nil {
			return nil, fmt.Errorf("failed to parse the parameters of the '%s' plugin - %w", PluginType, err)
		}
	}
	p, err := newPlugin(name, params)
	if err != nil {
		return nil, err
	}
	if handle != nil {
		if err := plugin.ValidateProfileName(handle, params.PrefillProfileName); err != nil {
			return nil, fmt.Errorf("%s plugin %q: invalid prefillProfileName: %w", PluginType, name, err)
		}
		if err := registerMetrics(handle.Metrics()); err != nil {
			return nil, err
		}
	}
	return p, nil
}

func newPlugin(name string, params Parameters) (*Plugin, error) {
	if !slices.IsSorted(params.PromptBuckets) || len(slices.Compact(slices.Clone(params.PromptBuckets))) != len(params.PromptBuckets) {
		return nil, fmt.Errorf("%s plugin %q: promptBuckets must strictly increase", PluginType, name)
	}
	labels := make([]string, 0, len(params.PromptBuckets)+1)
	for _, b := range params.PromptBuckets {
		if b <= 0 {
			return nil, fmt.Errorf("%s plugin %q: promptBuckets must be > 0", PluginType, name)
		}
		labels = append(labels, "le"+strconv.Itoa(b))
	}
	if n := len(params.PromptBuckets); n > 0 {
		labels = append(labels, "gt"+strconv.Itoa(params.PromptBuckets[n-1]))
	} else {
		labels = append(labels, "all")
	}
	var priorities map[int]struct{}
	if len(params.Priorities) > 0 {
		priorities = make(map[int]struct{}, len(params.Priorities))
		for _, prio := range params.Priorities {
			priorities[prio] = struct{}{}
		}
	}
	return &Plugin{
		typedName:      plugin.TypedName{Type: PluginType, Name: name},
		buckets:        params.PromptBuckets,
		bucketLabels:   labels,
		prefillProfile: params.PrefillProfileName,
		priorities:     priorities,
	}, nil
}

// TypedName returns the type and name tuple of this plugin instance.
func (p *Plugin) TypedName() plugin.TypedName { return p.typedName }

// Consumes declares TokenizedPromptDataKey when promptBuckets is configured so the
// framework instantiates the default tokenizer for the promptTokens fallback.
func (p *Plugin) Consumes() plugin.DataDependencies {
	if len(p.buckets) == 0 {
		return plugin.DataDependencies{}
	}
	return plugin.DataDependencies{
		Required: map[plugin.DataKey]any{
			tokenizer.TokenizedPromptDataKey: fwkrequest.TokenizedRequest{},
		},
	}
}

// ResponseHeader records the response status for use at end of stream.
func (p *Plugin) ResponseHeader(_ context.Context, request *scheduling.InferenceRequest, response *requesthandling.Response, _ *datalayer.EndpointMetadata) {
	if request == nil || response == nil {
		return
	}
	status := response.Headers[":status"]
	if status == "" {
		status = response.Headers["status"]
	}
	p.statuses.Store(request.RequestID, status)
}

// ResponseBodyEndOfStreamOnly implements requesthandling.ResponseBodyEndOfStreamOnly.
func (p *Plugin) ResponseBodyEndOfStreamOnly() bool {
	return true
}

// ResponseBody records the request's outcome and latency at end of stream.
func (p *Plugin) ResponseBody(_ context.Context, request *scheduling.InferenceRequest, response *requesthandling.Response, _ *datalayer.EndpointMetadata) {
	if request == nil || response == nil || !response.EndOfStream {
		return
	}
	v, _ := p.statuses.LoadAndDelete(request.RequestID)
	status, _ := v.(string)
	// A 2xx stream that carried an error event reports the event's status at end of stream.
	if end := response.Headers[":status"]; end != "" && errcommon.ModelServerStatusCode(end) != "" {
		status = end
	}
	// llm_d_epp_request_outcome_total leaves out a request whose ending the EPP did not see.
	// A request the EPP answered itself was not dispatched, so it has no latency to report.
	if response.TerminationCause == requesthandling.TerminationCauseNotObserved ||
		response.TerminationCause == requesthandling.TerminationCauseAnswered {
		return
	}

	priority := request.Objectives.Priority
	if p.priorities != nil {
		if _, ok := p.priorities[priority]; !ok {
			return
		}
	}
	bucket := p.bucket(promptTokens(request, response))
	path := p.path(request)
	prio := strconv.Itoa(priority)
	// A non-streaming response's first byte arrives with the whole answer, so its TTFT is its
	// end-to-end latency. The label keeps the two kinds apart, as llm_d_epp_request_ttft_seconds does.
	streaming := strconv.FormatBool(response.Streaming)

	result := outcome(status, response.TerminationCause)
	latencyRequests.WithLabelValues(prio, bucket, path, streaming, result).Inc()
	if result != outcomeCompleted {
		return
	}
	if !response.FirstTokenTimestamp.IsZero() && !response.ReceivedTimestamp.IsZero() && response.FirstTokenTimestamp.After(response.ReceivedTimestamp) {
		latencyTTFT.WithLabelValues(prio, bucket, path, streaming).Observe(response.FirstTokenTimestamp.Sub(response.ReceivedTimestamp).Seconds())
	}
	if tpot, ok := meanTPOT(response); ok {
		latencyTPOT.WithLabelValues(prio, path).Observe(tpot)
	}
}

// outcome classifies a dispatched request with the values and precedence of
// llm_d_epp_request_outcome_total: an eviction wins over the error that ends the stream, and a
// 4xx or 5xx status wins over a cancel. It sees only the response status and termination cause.
func outcome(status string, cause requesthandling.TerminationCause) string {
	switch {
	case cause == requesthandling.TerminationCauseEvicted:
		return outcomeEvicted
	case status != "" && errcommon.ModelServerStatusCode(status) != "":
		return outcomeFailed
	case cause == requesthandling.TerminationCauseNatural:
		return outcomeCompleted
	case cause == requesthandling.TerminationCauseClientDisconnect:
		return outcomeCancelled
	default:
		return outcomeFailed
	}
}

// meanTPOT is the per-request mean gap between output tokens, in seconds. It needs a streamed
// response with at least two output tokens and strictly increasing timestamps.
func meanTPOT(response *requesthandling.Response) (float64, bool) {
	n := response.Usage.CompletionTokens
	if !response.Streaming || n < 2 || response.ReceivedTimestamp.IsZero() || response.FirstTokenTimestamp.IsZero() || response.CompleteTimestamp.IsZero() || !response.FirstTokenTimestamp.After(response.ReceivedTimestamp) || !response.CompleteTimestamp.After(response.FirstTokenTimestamp) {
		return 0, false
	}
	return response.CompleteTimestamp.Sub(response.FirstTokenTimestamp).Seconds() / float64(n-1), true
}

func promptTokens(request *scheduling.InferenceRequest, response *requesthandling.Response) int {
	if response.Usage.PromptTokens > 0 {
		return response.Usage.PromptTokens
	}
	if request.Body != nil && request.Body.TokenizedRequest != nil {
		return request.Body.TokenizedRequest.TokenCount()
	}
	return 0
}

func (p *Plugin) bucket(tokens int) string {
	for i, b := range p.buckets {
		if tokens <= b {
			return p.bucketLabels[i]
		}
	}
	return p.bucketLabels[len(p.bucketLabels)-1]
}

// path is remote when the prefill profile picked an endpoint, and local when prefill ran on the
// serving pod. The disagg profile handler drops a declined prefill from the scheduling result,
// so a declined prefill and a deployment without P/D both read as local.
func (p *Plugin) path(request *scheduling.InferenceRequest) string {
	if request.SchedulingResult == nil {
		return pathLocal
	}
	prefillProfile := p.prefillProfile
	if prefillProfile == "" {
		prefillProfile = request.SchedulingResult.PrefillProfileName
	}
	if prefillProfile == "" {
		prefillProfile = scheduling.DefaultPrefillProfile
	}
	if res := request.SchedulingResult.ProfileResults[prefillProfile]; res != nil && len(res.TargetEndpoints) > 0 {
		return pathRemote
	}
	return pathLocal
}

func registerMetrics(registerer prometheus.Registerer) error {
	if registerer == nil {
		return nil
	}
	for _, collector := range []prometheus.Collector{latencyRequests, latencyTTFT, latencyTPOT} {
		if err := registerer.Register(collector); err != nil {
			var alreadyRegistered prometheus.AlreadyRegisteredError
			if errors.As(err, &alreadyRegistered) && alreadyRegistered.ExistingCollector == collector {
				continue
			}
			return fmt.Errorf("register latency reporter metric: %w", err)
		}
	}
	return nil
}

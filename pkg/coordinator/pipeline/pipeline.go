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

package pipeline

import (
	"context"
	"errors"
	"fmt"
	"io"
	"maps"
	"strings"
	"time"

	"github.com/google/uuid"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/trace"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
)

// ErrPipelineDone is returned by a step to signal successful early exit.
// The pipeline treats this as success and stops executing further steps.
var ErrPipelineDone = errors.New("pipeline done")

// ErrBadRequest marks a step failure as caused by invalid client input rather
// than an internal or upstream fault. Steps wrap it (with %w) when rejecting a
// malformed request so the server can answer 400 instead of 502.
var ErrBadRequest = errors.New("bad request")

// ErrServiceUnavailable marks a step failure as caused by an upstream service
// that cannot serve the request now: no connection could reach it, it answered
// an HTTP prefill with 503, or it aborted that prefill. Steps wrap it together
// with an UpstreamError naming the step, and the server answers 503 naming that
// step's service.
var ErrServiceUnavailable = errors.New("service unavailable")

// UpstreamError carries the HTTP status a step received from an upstream
// service (render, gateway). The server forwards a 4xx status to the client
// (the request was the root cause) and treats 5xx as a 502 gateway fault, unless
// the step also wraps ErrServiceUnavailable.
// Body holds the upstream response and stays out of Error() (which may be
// logged), since it can carry prompt or user data. For a 4xx the client gets
// only the message of a JSON error envelope in Body.
type UpstreamError struct {
	Step       string
	StatusCode int
	Body       string
}

func (e *UpstreamError) Error() string {
	if e.StatusCode == 0 {
		return e.Step + ": upstream transport error"
	}
	return fmt.Sprintf("%s: upstream returned HTTP %d", e.Step, e.StatusCode)
}

// UpstreamStreamedError signals that a streaming step (decode,
// conditional-decode) saw an upstream failure after the response was already
// committed to the client. The reverse proxy did one of the following:
//   - streamed a 4xx/5xx body from the worker; StatusCode carries that status.
//   - wrote 502 for an upstream 5xx that had no body; StatusCode carries the
//     upstream status and Cause is nil.
//   - wrote 502 on a transport failure; StatusCode is 0 and Cause carries the
//     transport error.
//
// Callers must classify this for request_error_total / step_errors_total but
// must not write another response body: the client is already committed.
type UpstreamStreamedError struct {
	Step       string
	StatusCode int
	Cause      error
}

func (e *UpstreamStreamedError) Error() string {
	if e.StatusCode == 0 {
		return fmt.Sprintf("%s: upstream transport error: %v", e.Step, e.Cause)
	}
	return fmt.Sprintf("%s: upstream returned HTTP %d (response already streamed to client)", e.Step, e.StatusCode)
}

func (e *UpstreamStreamedError) Unwrap() error { return e.Cause }

// ResponseWrittenError signals that a step answered the client itself with
// the error status StatusCode. StatusCode is informational and appears only in
// Error(); classification comes from Cause (ErrBadRequest, an UpstreamError,
// or an internal error). Callers must classify this for request_error_total /
// step_errors_total but must not write another response body.
type ResponseWrittenError struct {
	Step       string
	StatusCode int
	Cause      error
}

func (e *ResponseWrittenError) Error() string {
	return fmt.Sprintf("answered client with HTTP %d: %v", e.StatusCode, e.Cause)
}

func (e *ResponseWrittenError) Unwrap() error { return e.Cause }

// StepRerunError asks the pipeline to run a step again. A step returns it when
// an upstream call failed with a retryable error before any byte reached the
// client, and only while RequestContext.CanRerunStep reports true. From names
// the earliest step to run again: the step that produced the input that Step
// could not use. The pipeline restarts at the nearest earlier step with that
// name, or at Step itself when it has no such step.
type StepRerunError struct {
	Step  string
	From  string
	Cause error
}

func (e *StepRerunError) Error() string {
	return fmt.Sprintf("%s: re-run requested: %v", e.Step, e.Cause)
}

func (e *StepRerunError) Unwrap() error { return e.Cause }

// Pipeline orchestrates the sequential execution of steps.
type Pipeline struct {
	openScope              func(context.Context) (context.Context, RequestScopeHooks)
	steps                  []Step
	forwardResponseHeaders map[string]struct{}
	maxStepReruns          int
}

// New creates a pipeline from an ordered list of steps.
func New(steps []Step) *Pipeline {
	return &Pipeline{steps: steps}
}

// Steps returns the pipeline's steps in execution order. The server uses it
// to discover steps that serve auxiliary HTTP routes.
func (p *Pipeline) Steps() []Step {
	return p.steps
}

// Close releases resources held by any pipeline step implementing io.Closer.
func (p *Pipeline) Close() error {
	var errs []error
	for _, s := range p.steps {
		if c, ok := s.(io.Closer); ok {
			if err := c.Close(); err != nil {
				errs = append(errs, fmt.Errorf("%s: %w", s.Name(), err))
			}
		}
	}
	return errors.Join(errs...)
}

// RequestScopeHooks bind admission to one execution across worker calls and reruns.
type RequestScopeHooks struct {
	Close               func()
	SetRerunsRemaining  func(int)
	BeginDecodeFallback func()
	EndDecodeFallback   func(keepScope bool)
}

// SetRequestScopeFunc installs the admission hooks before the pipeline serves requests.
func (p *Pipeline) SetRequestScopeFunc(fn func(context.Context) (context.Context, RequestScopeHooks)) {
	p.openScope = fn
}

// SetMaxStepReruns sets how many times one request may honor a
// StepRerunError. Zero, the default, disables re-runs. Call it before the
// pipeline serves requests.
func (p *Pipeline) SetMaxStepReruns(n int) {
	p.maxStepReruns = n
}

// stepTiming holds one step's per-request timing for the summary log line
// emitted by Execute.
type stepTiming struct {
	name     string
	duration time.Duration
}

// NewWithForwardResponseHeaders creates a pipeline that relays selected
// response headers from each step to every later step.
func NewWithForwardResponseHeaders(steps []Step, headers []string) (*Pipeline, error) {
	forwardResponseHeaders := make(map[string]struct{}, len(headers))
	for index, name := range headers {
		name = strings.ToLower(strings.TrimSpace(name))
		if name == "" {
			return nil, fmt.Errorf("pipeline.forward_response_headers[%d] must not be empty", index)
		}
		if !isForwardableHeader(name) {
			return nil, fmt.Errorf("pipeline.forward_response_headers contains non-forwardable header %q", name)
		}
		if _, duplicate := forwardResponseHeaders[name]; duplicate {
			return nil, fmt.Errorf("pipeline.forward_response_headers contains duplicate header %q", name)
		}
		forwardResponseHeaders[name] = struct{}{}
	}
	return &Pipeline{steps: steps, forwardResponseHeaders: forwardResponseHeaders}, nil
}

// Execute runs all steps in order. Any error aborts immediately, except a
// StepRerunError while the request has a re-run left: the pipeline then runs
// the named steps again.
func (p *Pipeline) Execute(ctx context.Context, reqCtx *RequestContext) error {
	logger := log.FromContext(ctx)

	ctx, span := tracing.Tracer(TracerScope).Start(ctx, pipelineSpanName,
		trace.WithSpanKind(trace.SpanKindInternal),
	)
	defer func() {
		if r := recover(); r != nil {
			span.SetStatus(codes.Error, "step panicked")
			span.End()
			panic(r)
		}
		span.End()
	}()
	if span.IsRecording() {
		span.SetAttributes(semconv.LLMDCoordinatorPipelineStepCount(len(p.steps)))
		if reqCtx.Model != "" {
			span.SetAttributes(semconv.GenAIRequestModel(reqCtx.Model))
		}
	}

	reqCtx.forwardResponseHeaders = p.forwardResponseHeaders
	reqCtx.stepRerunsLeft = p.maxStepReruns
	if p.openScope != nil {
		ctx, reqCtx.ScopeHooks = p.openScope(ctx)
		if reqCtx.ScopeHooks.Close != nil {
			defer reqCtx.ScopeHooks.Close()
		}
		if reqCtx.ScopeHooks.SetRerunsRemaining != nil {
			reqCtx.ScopeHooks.SetRerunsRemaining(reqCtx.stepRerunsLeft)
		}
	}
	if reqCtx.RevisionDecisionID == "" {
		reqCtx.RevisionDecisionID = uuid.NewString()
	}
	defer reqCtx.RunDeferred()

	timings := make([]stepTiming, len(p.steps))
	var headersBeforeStep []map[string]string
	if p.maxStepReruns > 0 {
		headersBeforeStep = make([]map[string]string, len(p.steps))
	}
	started := map[string]bool{}
	executed := map[string]bool{}
	cancelledIn := ""
	doneBy := ""
	defer func() {
		stats := make([]any, 0, (len(timings)+1)*2)
		if reqCtx.ParseDuration > 0 {
			stats = append(stats, "parse", reqCtx.ParseDuration.String())
		}
		for _, t := range timings {
			if t.name != "" && t.duration > 0 {
				stats = append(stats, t.name, t.duration.String())
			}
		}
		logger.V(logutil.DEFAULT).Info("pipeline step timings", stats...)

		// Classify path from steps that ran, success or failure, so a
		// request that reached decode and failed there still contributes
		// to path totals. This defer is registered after the one that ends
		// the span, so it runs first and the attribute lands while the span
		// is still open.
		if path, ok := classifyExecutionPath(started, executed, doneBy, cancelledIn); ok {
			coordmetrics.IncExecutionPath(reqCtx.Model, path)
			span.SetAttributes(semconv.LLMDCoordinatorPipelineExecutionPath(path))
		}
		if executed["render"] && !reqCtx.IsGRPC() {
			if reqCtx.OriginalPath != reqcommon.PathSGLangGenerate {
				// An empty completions prompt is a valid zero-token observation.
				coordmetrics.RecordRequestInputTokens(reqCtx.Model, len(reqCtx.TokenIDs))
			} else if reqCtx.SGLangInputTokens != nil {
				coordmetrics.RecordRequestInputTokens(reqCtx.Model, *reqCtx.SGLangInputTokens)
			}
		}
		coordmetrics.RecordEncodeSubrequests(reqCtx.Route, reqCtx.EncodeFanout)
	}()

	for idx := 0; idx < len(p.steps); idx++ {
		step := p.steps[idx]
		if err := ctx.Err(); err != nil {
			cancelled := fmt.Errorf("pipeline cancelled: %w", err)
			span.SetStatus(codes.Error, cancelled.Error())
			return cancelled
		}
		if headersBeforeStep != nil {
			// Clone on every entry so a rewind sees the latest run of earlier steps
			// and mutations during the step cannot alter the restored snapshot.
			headersBeforeStep[idx] = maps.Clone(reqCtx.downstreamHeaders)
		}
		name := step.Name()
		started[name] = true
		logger.V(logutil.TRACE).Info("step starting", "step", name)
		if err := p.runStep(ctx, reqCtx, step, idx, timings); err != nil {
			if errors.Is(err, ErrPipelineDone) {
				// Clean early exit (e.g. conditional-decode cache hit); not an error.
				executed[name] = true
				doneBy = name
				return nil
			}
			var rerun *StepRerunError
			// A client that left gets no re-run: the error takes the usual path.
			if errors.As(err, &rerun) && reqCtx.stepRerunsLeft > 0 && ctx.Err() == nil {
				reqCtx.stepRerunsLeft--
				if reqCtx.ScopeHooks.SetRerunsRemaining != nil {
					reqCtx.ScopeHooks.SetRerunsRemaining(reqCtx.stepRerunsLeft)
				}
				restart := p.rerunStart(idx, rerun.From)
				if headersBeforeStep != nil {
					reqCtx.downstreamHeaders = headersBeforeStep[restart]
				}
				failedStep := rerun.Step
				if failedStep == "" {
					failedStep = name
				}
				coordmetrics.IncStepRerunTotal(failedStep)
				logger.V(logutil.DEFAULT).Info("re-running steps after a retryable upstream failure",
					"step", failedStep, "from", p.steps[restart].Name(), "rerunsLeft", reqCtx.stepRerunsLeft)
				// The loop increment moves idx to restart.
				idx = restart - 1
				continue
			}
			failed := fmt.Errorf("step %q failed: %w", name, err)
			if IsClientCancellation(ctx, err) {
				cancelledIn = name
				return failed
			}
			coordmetrics.IncStepErrorTotal(name, coordmetrics.ClassifyErrorCode(err, ClassifyOpts))
			// UpstreamError.Error omits the response body, so the status
			// message carries no prompt or user data.
			span.SetStatus(codes.Error, failed.Error())
			return failed
		}
		executed[name] = true
		logger.V(logutil.TRACE).Info("step complete", "step", name)
	}
	return nil
}

// rerunStart returns the index at which a re-run that the step at idx
// requested starts: the nearest earlier step named from, or idx when the
// pipeline has no such step.
func (p *Pipeline) rerunStart(idx int, from string) int {
	for i := idx - 1; i >= 0; i-- {
		if p.steps[i].Name() == from {
			return i
		}
	}
	return idx
}

// runStep executes one step with per-iteration observability. The defer
// covers all four step-observability signals on every exit path (normal
// return, error return, panic). On panic recovery, step_errors_total
// records the failure under error_code=internal and the panic
// re-propagates into the chi Recoverer at the server edge.
//
// The span is named after the step, which is why the step name is not also
// recorded as an attribute.
func (p *Pipeline) runStep(
	ctx context.Context,
	reqCtx *RequestContext,
	step Step,
	idx int,
	timings []stepTiming,
) error {
	name := step.Name()
	ctx, span := tracing.Tracer(TracerScope).Start(ctx, name,
		trace.WithSpanKind(trace.SpanKindInternal),
	)
	coordmetrics.IncStepRunning(name)
	start := time.Now()
	defer func() {
		d := time.Since(start)
		coordmetrics.RecordStepDuration(ctx, name, d)
		coordmetrics.DecStepRunning(name)
		reqCtx.StepDuration += d
		timings[idx] = stepTiming{name: name, duration: d}
		if r := recover(); r != nil {
			coordmetrics.IncStepErrorTotal(name, coordmetrics.ErrorCodeInternal)
			// The panic value can hold anything the step was working on, so
			// only the fact of it is recorded.
			span.SetStatus(codes.Error, "step panicked")
			span.End()
			panic(r)
		}
		span.End()
	}()

	err := step.Execute(ctx, reqCtx)
	// ErrPipelineDone is the cache-hit early exit and a client cancellation is
	// not the step's failure; neither shows as failed.
	if err != nil && !errors.Is(err, ErrPipelineDone) && !IsClientCancellation(ctx, err) {
		span.SetStatus(codes.Error, err.Error())
	}
	return err
}

// IsClientCancellation reports whether err derives from the request context
// ending. It relies on steps wrapping the context error with %w, which the
// outbound HTTP calls and the decode proxy's Cancelled outcome do.
func IsClientCancellation(ctx context.Context, err error) bool {
	ctxErr := ctx.Err()
	return ctxErr != nil && errors.Is(err, ctxErr)
}

// classifyExecutionPath maps the set of steps that ran (success or failure)
// to the execution_path_total label. Returns false when no decode-ish step
// started, so pipelines aborted before decode do not spuriously record a
// path. Step-name strings are hardcoded here because the pipeline package
// cannot import the steps package without introducing a dependency cycle.
// They match each step file's own StepName constant by contract; keep the
// two in sync.
func classifyExecutionPath(started, executed map[string]bool, doneBy, cancelledIn string) (string, bool) {
	// A conditional-decode probe is the decode phase unless it deferred to
	// prefill (cache miss) or the client abandoned it before the worker answered; in
	// those cases the decode phase is the decode step, so the path is unknown
	// until that step starts.
	probeDeferred := executed["conditional-decode"] && doneBy != "conditional-decode"
	probeAbandoned := cancelledIn == "conditional-decode"
	probeIsDecode := started["conditional-decode"] && !probeDeferred && !probeAbandoned
	if !started["decode"] && !probeIsDecode {
		return "", false
	}
	switch {
	case started["encode"] && started["prefill"]:
		return metricsutil.DisaggPathEncodePrefillDecode, true
	case started["prefill"]:
		return metricsutil.DisaggPathPrefillDecode, true
	default:
		return metricsutil.DisaggPathDecodeOnly, true
	}
}

// ClassifyOpts injects the pipeline's error sentinels into the shared
// coordmetrics.ClassifyErrorCode. Exported so step_errors_total (pipeline)
// and request_error_total (server) share one mapping. Treat as immutable.
var ClassifyOpts = coordmetrics.ClassifyOptions{
	BadRequest: ErrBadRequest,
	IsUpstream: func(err error) (int, bool) {
		var u *UpstreamError
		if errors.As(err, &u) {
			return u.StatusCode, true
		}
		var s *UpstreamStreamedError
		if errors.As(err, &s) {
			return s.StatusCode, true
		}
		return 0, false
	},
}

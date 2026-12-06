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

package requestcontrol

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/handlers"
)

// recordingAdmissionController records its Admit call in the shared order so a
// test can place the producer phases around flow control.
type recordingAdmissionController struct {
	recorder *phaseRecorder
	err      error
}

func (c *recordingAdmissionController) Admit(_ context.Context, _ *handlers.RequestContext, _ int) error {
	c.recorder.order = append(c.recorder.order, "admit")
	return c.err
}

// deadlineProducer records the budget left on the context its Produce received.
type deadlineProducer struct {
	name      string
	produces  fwkplugin.DataKey
	timeout   time.Duration
	remaining time.Duration
}

func (p *deadlineProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "deadline", Name: p.name}
}

func (p *deadlineProducer) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{p.produces: 0}
}

// ProduceTimeout declares a budget well above the pre-admission ceiling.
func (p *deadlineProducer) ProduceTimeout() time.Duration { return p.timeout }

func (p *deadlineProducer) Produce(ctx context.Context, _ *fwksched.InferenceRequest, _ []fwksched.Endpoint) error {
	if deadline, ok := ctx.Deadline(); ok {
		p.remaining = time.Until(deadline)
	}
	return nil
}

var _ fwkrh.TimeoutAwareProducer = &deadlineProducer{}

// TestDirector_RunsPreAdmissionProducersBeforeAdmission verifies that
// PreAdmission producers run before flow control admission, with no endpoint
// located, and that the later phases still run in order on the located and
// screened candidates.
func TestDirector_RunsPreAdmissionProducersBeforeAdmission(t *testing.T) {
	classKey := fwkplugin.NewDataKey("class", "recording")
	preKey := fwkplugin.NewDataKey("pre", "recording")
	schedKey := fwkplugin.NewDataKey("sched", "recording")
	recorder := &phaseRecorder{}
	class := &recordingProducer{name: "class", recorder: recorder, produces: classKey}
	pre := &recordingProducer{name: "pre", recorder: recorder, produces: preKey}
	sched := &recordingProducer{name: "sched", recorder: recorder, produces: schedKey}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{class, pre, sched})

	dir, ctx := newSinglePodDirector(t, singlePodSchedulingResult())
	dir.admissionController = &recordingAdmissionController{recorder: recorder}
	dir.requestControlPlugins = *NewConfig().
		WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
		WithPreAdmissionDataProducers(class).
		WithRequestHandlingDataProducers(pre).
		WithDataProducerPlugins(sched)

	reqCtx, request := requestHandlingTestRequest(t, "pre-admission-order")
	parseResult, err := reqCtx.Parser.ParseRequest(ctx, request.RawBody, request.Headers)
	require.NoError(t, err)
	_, err = dir.HandleRequest(ctx, reqCtx, parseResult.Body)
	require.NoError(t, err)

	assert.Equal(t, []string{"class", "admit", "pre", "sched"}, recorder.order)
	assert.Equal(t, 0, class.endpoints, "no endpoint is located before admission")
	assert.Equal(t, 1, pre.endpoints)
	assert.Equal(t, 1, sched.endpoints)
}

// TestDirector_PreAdmissionProducerFailureSkipsDependents verifies that a key a
// failed PreAdmission producer would have written counts as missing in the
// later phases, so a producer requiring it is skipped rather than run on
// absent data.
func TestDirector_PreAdmissionProducerFailureSkipsDependents(t *testing.T) {
	classKey := fwkplugin.NewDataKey("class", "recording")
	schedKey := fwkplugin.NewDataKey("sched", "recording")
	recorder := &phaseRecorder{}
	class := &recordingProducer{name: "class", recorder: recorder, produces: classKey, err: errors.New("unsupported body")}
	sched := &recordingProducer{name: "sched", recorder: recorder, produces: schedKey, requires: []fwkplugin.DataKey{classKey}}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{class, sched})

	dir, ctx := newSinglePodDirector(t, singlePodSchedulingResult())
	dir.requestControlPlugins = *NewConfig().
		WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
		WithPreAdmissionDataProducers(class).
		WithDataProducerPlugins(sched)

	reqCtx, request := requestHandlingTestRequest(t, "pre-admission-failure")
	parseResult, err := reqCtx.Parser.ParseRequest(ctx, request.RawBody, request.Headers)
	require.NoError(t, err)
	_, err = dir.HandleRequest(ctx, reqCtx, parseResult.Body)
	require.NoError(t, err, "a failed producer must not fail the request")

	assert.Equal(t, []string{"class"}, recorder.order)
}

// TestDirector_ReleasesPreAdmissionProducerStateOnFlowControlRejection
// verifies that per-request state a PreAdmission producer holds is released
// when flow control rejects the request it was written for.
func TestDirector_ReleasesPreAdmissionProducerStateOnFlowControlRejection(t *testing.T) {
	producer := newRequestStateProducer("state")
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{producer})

	dir, ctx := newSinglePodDirector(t, singlePodSchedulingResult())
	dir.admissionController = &recordingAdmissionController{
		recorder: &phaseRecorder{},
		err:      errcommon.Error{Code: errcommon.ResourceExhausted, Msg: "shed"},
	}
	dir.requestControlPlugins = *NewConfig().
		WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
		WithPreAdmissionDataProducers(producer).
		WithPreRequestPlugins(producer)

	reqCtx, request := requestHandlingTestRequest(t, "pre-admission-shed")
	parseResult, err := reqCtx.Parser.ParseRequest(ctx, request.RawBody, request.Headers)
	require.NoError(t, err)
	_, err = dir.HandleRequest(ctx, reqCtx, parseResult.Body)
	require.Error(t, err)

	require.Empty(t, producer.heldIDs(), "per-request state must not outlive HandleRequest")
	released, abandoned := producer.counts()
	assert.Equal(t, 0, released)
	assert.Equal(t, 1, abandoned)
}

// TestDirector_PreAdmissionProducerTimeoutIsCapped verifies that the phase
// lowers a longer budget a producer declares, while the same producer keeps it
// in the request handling phase.
func TestDirector_PreAdmissionProducerTimeoutIsCapped(t *testing.T) {
	declared := 10 * PreAdmissionDataProducerBudget
	preAdmission := &deadlineProducer{name: "capped", produces: fwkplugin.NewDataKey("capped", "deadline"), timeout: declared}
	requestHandling := &deadlineProducer{name: "uncapped", produces: fwkplugin.NewDataKey("uncapped", "deadline"), timeout: declared}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{preAdmission, requestHandling})

	dir, ctx := newSinglePodDirector(t, singlePodSchedulingResult())
	dir.requestControlPlugins = *NewConfig().
		WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
		WithPreAdmissionDataProducers(preAdmission).
		WithRequestHandlingDataProducers(requestHandling)

	reqCtx, request := requestHandlingTestRequest(t, "pre-admission-timeout")
	parseResult, err := reqCtx.Parser.ParseRequest(ctx, request.RawBody, request.Headers)
	require.NoError(t, err)
	_, err = dir.HandleRequest(ctx, reqCtx, parseResult.Body)
	require.NoError(t, err)

	assert.Positive(t, preAdmission.remaining)
	assert.LessOrEqual(t, preAdmission.remaining, PreAdmissionDataProducerBudget)
	assert.Greater(t, requestHandling.remaining, PreAdmissionDataProducerBudget)
}

// TestConfigApplyDataProducerPhasesPreAdmission verifies that a producer
// resolved into the PreAdmission phase leaves the Scheduling phase.
func TestConfigApplyDataProducerPhasesPreAdmission(t *testing.T) {
	a, b, c := newMockDataProducerPlugin("a"), newMockDataProducerPlugin("b"), newMockDataProducerPlugin("c")
	config := NewConfig()
	config.AddPlugins(a, b, c)
	config.ApplyDataProducerPhases(map[string]fwkrh.DataProducerPhase{
		"a": fwkrh.DataProducerPhasePreAdmission,
		"b": fwkrh.DataProducerPhaseRequestHandling,
	})
	assert.Equal(t, []fwkrh.DataProducer{a}, config.preAdmissionDataProducers)
	assert.Equal(t, []fwkrh.DataProducer{b}, config.requestHandlingDataProducers)
	assert.Equal(t, []fwkrh.DataProducer{c}, config.dataProducerPlugins)
}

// admissionObserver reads the request as flow control sees it: the attribute a
// PreAdmission producer published, and whether the forwarding headers still
// name the map the scheduling request carries.
type admissionObserver struct {
	class          string
	classPublished bool
	headersJoined  bool
	err            error
}

func (c *admissionObserver) Admit(_ context.Context, reqCtx *handlers.RequestContext, _ int) error {
	c.class, c.classPublished = fwksched.ReadRequestAttribute[string](reqCtx.SchedulingRequest, preAdmissionClassKey)
	// Writing through one reference and reading through the other proves the
	// two name one map, which a producer timeout would otherwise have split.
	reqCtx.SchedulingRequest.Headers[admissionProbeHeader] = "set"
	_, c.headersJoined = reqCtx.Request.Headers[admissionProbeHeader]
	return c.err
}

var (
	preAdmissionClassKey = fwkplugin.NewDataKey("class", "classifier")
	admissionProbeHeader = "x-admission-probe"
)

// classifyingProducer publishes a request attribute, after an optional delay
// that outlasts the pre-admission budget.
type classifyingProducer struct {
	name  string
	value string
	delay time.Duration
}

func (p *classifyingProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "classifier", Name: p.name}
}

func (p *classifyingProducer) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{preAdmissionClassKey: ""}
}

func (p *classifyingProducer) SupportsPreAdmission() bool { return true }

func (p *classifyingProducer) Produce(ctx context.Context, request *fwksched.InferenceRequest, _ []fwksched.Endpoint) error {
	if p.delay > 0 {
		select {
		case <-time.After(p.delay):
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	request.PutAttribute(preAdmissionClassKey, p.value)
	return nil
}

var _ fwkrh.PreAdmissionCapable = &classifyingProducer{}

// TestDirector_PreAdmissionDataIsVisibleToAdmission verifies the contract the
// phase exists for: an attribute a PreAdmission producer publishes is readable
// on the request flow control admits.
func TestDirector_PreAdmissionDataIsVisibleToAdmission(t *testing.T) {
	producer := &classifyingProducer{name: "classifier", value: "interactive"}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{producer})

	dir, ctx := newSinglePodDirector(t, singlePodSchedulingResult())
	observer := &admissionObserver{}
	dir.admissionController = observer
	dir.requestControlPlugins = *NewConfig().
		WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
		WithPreAdmissionDataProducers(producer)

	reqCtx, request := requestHandlingTestRequest(t, "pre-admission-visible")
	parseResult, err := reqCtx.Parser.ParseRequest(ctx, request.RawBody, request.Headers)
	require.NoError(t, err)
	_, err = dir.HandleRequest(ctx, reqCtx, parseResult.Body)
	require.NoError(t, err)

	require.True(t, observer.classPublished, "flow control must see the attribute the phase published")
	assert.Equal(t, "interactive", observer.class)
	assert.True(t, observer.headersJoined, "the forwarding headers must name the scheduling request's map")
}

// TestDirector_PreAdmissionTimeoutKeepsHeadersJoined verifies that the header
// clone a timed out producer leaves behind is adopted before admission, which
// reads the forwarding headers for the request TTL.
func TestDirector_PreAdmissionTimeoutKeepsHeadersJoined(t *testing.T) {
	producer := &classifyingProducer{name: "slow", value: "interactive", delay: 2 * PreAdmissionDataProducerBudget}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{producer})

	dir, ctx := newSinglePodDirector(t, singlePodSchedulingResult())
	observer := &admissionObserver{}
	dir.admissionController = observer
	dir.requestControlPlugins = *NewConfig().
		WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
		WithPreAdmissionDataProducers(producer)

	reqCtx, request := requestHandlingTestRequest(t, "pre-admission-timeout-headers")
	parseResult, err := reqCtx.Parser.ParseRequest(ctx, request.RawBody, request.Headers)
	require.NoError(t, err)
	_, err = dir.HandleRequest(ctx, reqCtx, parseResult.Body)
	require.NoError(t, err, "a timed out producer must not fail the request")

	assert.False(t, observer.classPublished, "the producer did not finish within the capped budget")
	assert.True(t, observer.headersJoined, "admission must not read a map the abandoned producer still holds")
}

// TestDirector_PreAdmissionProducerSkippedOnCancelledContext verifies that a
// request already cancelled when the phase starts runs no producer.
func TestDirector_PreAdmissionProducerSkippedOnCancelledContext(t *testing.T) {
	recorder := &phaseRecorder{}
	producer := &recordingProducer{name: "class", recorder: recorder, produces: fwkplugin.NewDataKey("class", "recording")}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{producer})

	dir, ctx := newSinglePodDirector(t, singlePodSchedulingResult())
	dir.requestControlPlugins = *NewConfig().
		WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
		WithPreAdmissionDataProducers(producer)

	reqCtx, request := requestHandlingTestRequest(t, "pre-admission-cancelled")
	parseResult, err := reqCtx.Parser.ParseRequest(ctx, request.RawBody, request.Headers)
	require.NoError(t, err)
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	// The request's outcome is the mocked scheduler's; the phase's contract is
	// that it starts nothing.
	_, _ = dir.HandleRequest(cancelled, reqCtx, parseResult.Body)

	assert.Empty(t, recorder.order, "no producer starts once the request is done")
}

// TestDirector_PreAdmissionProducersShareOnePhaseBudget verifies that the
// delay the phase adds before admission does not grow with the number of
// producers configured: the budget covers the phase, not each producer, so a
// producer that arrives after it is spent is skipped rather than given its own.
func TestDirector_PreAdmissionProducersShareOnePhaseBudget(t *testing.T) {
	first := &classifyingProducer{name: "first", value: "interactive", delay: 2 * PreAdmissionDataProducerBudget}
	second := &deadlineProducer{name: "second", produces: fwkplugin.NewDataKey("second", "deadline"),
		timeout: 10 * PreAdmissionDataProducerBudget}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{first, second})

	dir, ctx := newSinglePodDirector(t, singlePodSchedulingResult())
	dir.requestControlPlugins = *NewConfig().
		WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
		WithPreAdmissionDataProducers(first, second)

	reqCtx, request := requestHandlingTestRequest(t, "pre-admission-phase-budget")
	parseResult, err := reqCtx.Parser.ParseRequest(ctx, request.RawBody, request.Headers)
	require.NoError(t, err)

	started := time.Now()
	_, err = dir.HandleRequest(ctx, reqCtx, parseResult.Body)
	require.NoError(t, err)
	elapsed := time.Since(started)

	assert.Zero(t, second.remaining, "the first producer spent the phase budget, so the second never ran")
	// One budget, not one per producer. The bound is loose enough to survive a
	// loaded test machine while still failing if the budget multiplies.
	assert.Less(t, elapsed, 2*PreAdmissionDataProducerBudget,
		"the phase must not add more than its budget before admission")
}

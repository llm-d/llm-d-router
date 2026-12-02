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
	declared := 10 * preAdmissionDataProducerTimeout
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
	assert.LessOrEqual(t, preAdmission.remaining, preAdmissionDataProducerTimeout)
	assert.Greater(t, requestHandling.remaining, preAdmissionDataProducerTimeout)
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

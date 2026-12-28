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

// Note on Time-Based Lifecycle Tests:
// Tests validating the controller's handling of request TTLs (e.g., OnReqCtxTimeout*) rely on real-time timers
// (context.WithDeadline). The injected testclock.FakeClock is used to control the timing of internal loops,
// but it cannot manipulate the timers used by the standard context package. Therefore, these specific
// tests use time.Sleep or assertions on real-time durations.

package controller

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/trace"
	"k8s.io/utils/clock"
	testclock "k8s.io/utils/clock/testing"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	"github.com/llm-d/llm-d-router/pkg/common/clamp"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/controller/internal"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/crossreplica"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/bandselection"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/usagelimits"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// --- Test Harness & Fixtures ---

type mockSaturationDetector struct {
	flowcontrol.SaturationDetector
}

func (m *mockSaturationDetector) Saturation(_ context.Context, _ []datalayer.Endpoint) float64 {
	return 0.0
}

// testHarness holds the `FlowController` and its dependencies under test.
type testHarness struct {
	fc  *FlowController
	cfg *Config
	// clock is the clock interface used by the controller.
	clock        clock.WithTicker
	mockRegistry *mockRegistryClient
	// mockClock provides access to FakeClock methods (Step, HasWaiters) if and only if the underlying clock is a
	// FakeClock.
	mockClock            *testclock.FakeClock
	mockProcessorFactory *mockProcessorFactory
}

// unitHarnessOption allows configuring the test harness.
type unitHarnessOption func(*testHarnessOpts)

type testHarnessOpts struct {
	clock clock.WithTicker
}

func withHarnessClock(c clock.WithTicker) unitHarnessOption {
	return func(o *testHarnessOpts) {
		o.clock = c
	}
}

// newUnitHarness creates a test environment with a mock processor factory, suitable for focused unit tests of the
// controller's logic. It starts the controller's run loop using the provided context for lifecycle management.
func newUnitHarness(
	ctx context.Context,
	t *testing.T,
	cfg *Config,
	registry *mockRegistryClient,
	processor *mockProcessor,
	opts ...unitHarnessOption,
) *testHarness {
	t.Helper()

	harnessOpts := &testHarnessOpts{
		clock: testclock.NewFakeClock(time.Now()),
	}
	for _, opt := range opts {
		opt(harnessOpts)
	}

	mockDetector := &mockSaturationDetector{}
	mockEndpointCandidates := &mocks.MockEndpointCandidates{}

	mockProcessorFactory := &mockProcessorFactory{processor: processor}

	usageLimitPolicy := usagelimits.DefaultPolicy()

	// Default the registry if nil, simplifying tests that don't focus on registry interaction.
	if registry == nil {
		registry = &mockRegistryClient{FlowRegistryDataPlane: &mocks.MockRegistryDataPlane{}}
	}

	fc := NewFlowController(ctx, "test-pool", cfg, Deps{
		Registry:            registry,
		SaturationDetector:  mockDetector,
		EndpointCandidates:  mockEndpointCandidates,
		UsageLimitPolicy:    usageLimitPolicy,
		BandSelectionPolicy: bandselection.DefaultPolicy(),
		Clock:               harnessOpts.clock,
		ProcessorFactory:    mockProcessorFactory.new,
	})
	h := &testHarness{
		fc:                   fc,
		cfg:                  cfg,
		clock:                harnessOpts.clock,
		mockRegistry:         registry,
		mockProcessorFactory: mockProcessorFactory,
	}

	if fc, ok := harnessOpts.clock.(*testclock.FakeClock); ok {
		h.mockClock = fc
	}

	return h
}

// newIntegrationHarness creates a test environment that uses real `Processor`s, suitable for integration tests
// validating the controller-processor interaction.
func newIntegrationHarness(ctx context.Context, t *testing.T, cfg *Config, registry *mockRegistryClient) *testHarness {
	t.Helper()
	mockDetector := &mockSaturationDetector{}
	mockEndpointCandidates := &mocks.MockEndpointCandidates{}
	usageLimitPolicy := usagelimits.DefaultPolicy()

	// Align FakeClock with system time. See explanation in newUnitHarness.
	mockClock := testclock.NewFakeClock(time.Now())
	if registry == nil {
		registry = &mockRegistryClient{
			FlowRegistryDataPlane: &mocks.MockRegistryDataPlane{},
		}
	}

	fc := NewFlowController(ctx, "test-pool", cfg, Deps{
		Registry:            registry,
		SaturationDetector:  mockDetector,
		EndpointCandidates:  mockEndpointCandidates,
		UsageLimitPolicy:    usageLimitPolicy,
		BandSelectionPolicy: bandselection.DefaultPolicy(),
		Clock:               mockClock,
	})

	h := &testHarness{
		fc:           fc,
		cfg:          cfg,
		clock:        mockClock,
		mockRegistry: registry,
		mockClock:    mockClock,
	}
	return h
}

// mockActiveFlowConnection is a local mock for the `contracts.ActiveFlowConnection` interface.
type mockActiveFlowConnection struct {
	RegistryV             contracts.FlowRegistry
	RegistryFunc          func() contracts.FlowRegistry
	FlowKeyV              flowcontrol.FlowKey
	DefaultRequestTTLV    time.Duration
	DefaultRequestTTLSetV bool
}

func (m *mockActiveFlowConnection) GetDataPlane() contracts.FlowRegistryDataPlane {
	if m.RegistryFunc != nil {
		return m.RegistryFunc()
	}
	return m.RegistryV
}

func (m *mockActiveFlowConnection) FlowKey() flowcontrol.FlowKey {
	return m.FlowKeyV
}

func (m *mockActiveFlowConnection) DefaultRequestTTL() (time.Duration, bool) {
	return m.DefaultRequestTTLV, m.DefaultRequestTTLSetV
}

// mockRegistryClient is a mock for the controller's registry dependency.
type mockRegistryClient struct {
	contracts.FlowRegistryDataPlane
	WithConnectionFunc func(key flowcontrol.FlowKey, fn func(conn contracts.ActiveFlowConnection) error) error
}

func (m *mockRegistryClient) WithConnection(
	key flowcontrol.FlowKey,
	fn func(conn contracts.ActiveFlowConnection) error,
) error {
	if m.WithConnectionFunc != nil {
		return m.WithConnectionFunc(key, fn)
	}
	return fn(&mockActiveFlowConnection{RegistryV: m})
}

func (m *mockRegistryClient) SubmitDesiredPriorities(_ map[int]struct{}) {}

func (m *mockRegistryClient) PriorityBandUpdateChannel() <-chan map[int]struct{} {
	return nil
}

func (m *mockRegistryClient) FlowGCTimeout() time.Duration {
	return time.Minute
}

func (m *mockRegistryClient) ApplyDesiredPriorities(_ map[int]struct{}) {}

func (m *mockRegistryClient) ExecuteGCCycle() {}

// mockProcessor is a mock for the internal `Processor` interface.
type mockProcessor struct {
	SubmitFunc        func(item *internal.FlowItem) error
	SubmitOrBlockFunc func(ctx context.Context, item *internal.FlowItem) error
	// runCtx captures the context provided to the Run method for lifecycle assertions.
	runCtx   context.Context
	runCtxMu sync.RWMutex
	// runStarted is closed when the Run method is called, allowing tests to synchronize with worker startup.
	runStarted chan struct{}
}

func (m *mockProcessor) Submit(item *internal.FlowItem) error {
	if m.SubmitFunc != nil {
		return m.SubmitFunc(item)
	}
	return nil
}

func (m *mockProcessor) SubmitOrBlock(ctx context.Context, item *internal.FlowItem) error {
	if m.SubmitOrBlockFunc != nil {
		return m.SubmitOrBlockFunc(ctx, item)
	}
	return nil
}

func (m *mockProcessor) Run(ctx context.Context) {
	m.runCtxMu.Lock()
	m.runCtx = ctx
	m.runCtxMu.Unlock()
	if m.runStarted != nil {
		close(m.runStarted)
	}
	// Block until the context is cancelled, simulating a running worker.
	<-ctx.Done()
}

// Context returns the context captured during the Run method call.
func (m *mockProcessor) Context() context.Context {
	m.runCtxMu.RLock()
	defer m.runCtxMu.RUnlock()
	return m.runCtx
}

// mockProcessorFactory allows tests to inject specific `mockProcessor` instances.
type mockProcessorFactory struct {
	processor *mockProcessor
}

// new is the factory function conforming to the `ProcessorFactory` signature.
func (f *mockProcessorFactory) new(
	_ context.Context, // The factory does not use the lifecycle context; it's passed to the processor's Run method later.
	_ contracts.FlowRegistry,
	_ contracts.FlowRegistryBackground,
	_ flowcontrol.SaturationDetector,
	_ contracts.EndpointCandidates,
	_ flowcontrol.UsageLimitPolicy,
	_ flowcontrol.BandSelectionPolicy,
	_ clock.WithTicker,
	_ time.Duration,
	_ time.Duration,
	_ int,
	_ logr.Logger,
	_ *internal.ReclamationController,
) processor {
	if f.processor != nil {
		return f.processor
	}
	// Return a default mock processor if one is not explicitly registered by the test.
	return &mockProcessor{}
}

var defaultFlowKey = flowcontrol.FlowKey{ID: "test-flow", Priority: 100}

func newTestRequest(key flowcontrol.FlowKey) *fwkfcmocks.MockFlowControlRequest {
	return &fwkfcmocks.MockFlowControlRequest{
		FlowKeyV:  key,
		ByteSizeV: 100,
		IDV:       "req-" + key.ID,
	}
}

func TestCreateRequestContextResolvesTTL(t *testing.T) {
	t.Parallel()
	enqueueTime := time.Now()

	testCases := []struct {
		name       string
		globalTTL  time.Duration
		bandTTL    time.Duration
		bandSet    bool
		requestTTL time.Duration
		wantTTL    time.Duration
	}{
		{name: "global inherited", globalTTL: time.Minute, wantTTL: time.Minute},
		{name: "shorter band replaces global", globalTTL: time.Minute, bandTTL: 5 * time.Second, bandSet: true, wantTTL: 5 * time.Second},
		{name: "longer band replaces global", globalTTL: time.Minute, bandTTL: 5 * time.Minute, bandSet: true, wantTTL: 5 * time.Minute},
		{name: "request shortens band", globalTTL: time.Minute, bandTTL: 5 * time.Second, bandSet: true, requestTTL: time.Second, wantTTL: time.Second},
		{name: "request cannot extend band", globalTTL: time.Minute, bandTTL: 5 * time.Second, bandSet: true, requestTTL: time.Minute, wantTTL: 5 * time.Second},
		{name: "unbounded band", globalTTL: time.Minute, bandSet: true},
		{name: "request bounds unbounded band", globalTTL: time.Minute, bandSet: true, requestTTL: time.Second, wantTTL: time.Second},
		{name: "unbounded global"},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			fc := &FlowController{config: &Config{DefaultRequestTTL: tc.globalTTL}}
			req := newTestRequest(defaultFlowKey)
			req.InitialEffectiveTTLV = tc.requestTTL

			_, cancel, effectiveTTL := fc.createRequestContext(
				context.Background(), req, tc.bandTTL, tc.bandSet, enqueueTime,
			)
			defer cancel()
			assert.Equal(t, tc.wantTTL, effectiveTTL)
		})
	}
}

func TestCreateRequestContextPreservesEarlierParentDeadline(t *testing.T) {
	t.Parallel()
	enqueueTime := time.Now()
	parentDeadline := enqueueTime.Add(time.Second)
	parent, parentCancel := context.WithDeadline(context.Background(), parentDeadline)
	defer parentCancel()
	fc := &FlowController{config: &Config{DefaultRequestTTL: time.Minute}}

	ctx, cancel, effectiveTTL := fc.createRequestContext(
		parent, newTestRequest(defaultFlowKey), 5*time.Second, true, enqueueTime,
	)
	defer cancel()
	deadline, ok := ctx.Deadline()
	require.True(t, ok)
	assert.Equal(t, parentDeadline, deadline)
	assert.Equal(t, time.Second, effectiveTTL)
}

// --- Test Cases ---

// TestFlowController_EnqueueAndWait covers the primary API entry point, focusing on validation, distribution logic,
// retries, and the request lifecycle (including post-distribution cancellation/timeout).
func TestFlowController_EnqueueAndWait(t *testing.T) {
	t.Parallel()

	t.Run("Rejections", func(t *testing.T) {
		t.Parallel()

		t.Run("OnBandTTLExpiredDuringFlowAcquisition", func(t *testing.T) {
			t.Parallel()
			const bandTTL = 20 * time.Millisecond
			submitted := make(chan struct{}, 1)
			processor := &mockProcessor{
				SubmitFunc: func(_ *internal.FlowItem) error {
					submitted <- struct{}{}
					return nil
				},
			}
			h := newUnitHarness(t.Context(), t, &Config{DefaultRequestTTL: time.Minute}, nil, processor,
				withHarnessClock(clock.RealClock{}))
			h.mockRegistry.WithConnectionFunc = func(
				key flowcontrol.FlowKey,
				fn func(contracts.ActiveFlowConnection) error,
			) error {
				time.Sleep(2 * bandTTL)
				return fn(&mockActiveFlowConnection{
					RegistryV:             h.mockRegistry,
					FlowKeyV:              key,
					DefaultRequestTTLV:    bandTTL,
					DefaultRequestTTLSetV: true,
				})
			}

			outcome, err := h.fc.EnqueueAndWait(context.Background(), newTestRequest(defaultFlowKey))

			require.Error(t, err)
			assert.ErrorIs(t, err, types.ErrTTLExpired)
			assert.Equal(t, types.QueueOutcomeRejectedOther, outcome)
			assert.Empty(t, submitted, "expired request must not be submitted to the processor")
		})

		t.Run("OnReqCtxExpiredBeforeDistribution", func(t *testing.T) {
			t.Parallel()
			// Test that if the request context provided to EnqueueAndWait is already expired, it returns immediately.

			// Configure processor to block until context expiry.
			processor := &mockProcessor{
				SubmitFunc: func(_ *internal.FlowItem) error { return internal.ErrProcessorBusy },
				SubmitOrBlockFunc: func(ctx context.Context, _ *internal.FlowItem) error {
					<-ctx.Done()              // Wait for the context to be done.
					return context.Cause(ctx) // Return the cause.
				},
			}
			h := newUnitHarness(t.Context(), t, &Config{DefaultRequestTTL: 1 * time.Minute}, nil, processor)

			h.mockRegistry.WithConnectionFunc = func(key flowcontrol.FlowKey, fn func(_ contracts.ActiveFlowConnection) error) error {
				return fn(&mockActiveFlowConnection{
					RegistryV: h.mockRegistry,
					FlowKeyV:  key,
				})
			}
			h.mockRegistry.FlowRegistryDataPlane = &mocks.MockRegistryDataPlane{}

			req := newTestRequest(defaultFlowKey)
			// Use a context with a deadline in the past.
			reqCtx, cancel := context.WithDeadlineCause(
				context.Background(),
				h.clock.Now().Add(-1*time.Second),
				types.ErrTTLExpired)
			defer cancel()

			outcome, err := h.fc.EnqueueAndWait(reqCtx, req)
			require.Error(t, err, "EnqueueAndWait must fail if request context deadline is exceeded")
			assert.ErrorIs(t, err, types.ErrRejected, "error should wrap ErrRejected")
			assert.ErrorIs(t, err, types.ErrTTLExpired, "error should wrap types.ErrTTLExpired from the context cause")
			assert.Equal(t, types.QueueOutcomeRejectedOther, outcome, "outcome should be QueueOutcomeRejectedOther")
		})
		t.Run("OnControllerShutdown", func(t *testing.T) {
			t.Parallel()
			// Create a context specifically for the controller's lifecycle.
			ctx, cancel := context.WithCancel(t.Context())
			h := newUnitHarness(ctx, t, &Config{}, nil, nil)
			cancel() // Immediately stop the controller.

			req := newTestRequest(defaultFlowKey)
			// The request context is valid, but the controller itself is stopped.
			outcome, err := h.fc.EnqueueAndWait(context.Background(), req)
			require.Error(t, err, "EnqueueAndWait must reject requests if controller is not running")
			assert.ErrorIs(t, err, types.ErrRejected, "error should wrap ErrRejected")
			assert.ErrorIs(t, err, types.ErrFlowControllerNotRunning, "error should wrap ErrFlowControllerNotRunning")
			assert.Equal(t, types.QueueOutcomeRejectedOther, outcome,
				"outcome should be QueueOutcomeRejectedOther on shutdown")
		})
		t.Run("OnControllerShutdownDuringFinalization", func(t *testing.T) {
			t.Parallel()
			ctx, cancel := context.WithCancel(t.Context())
			h := newUnitHarness(ctx, t, &Config{}, nil, nil)
			item := internal.NewItem(context.Background(), newTestRequest(defaultFlowKey), 0, time.Now(), nil, logr.Discard())

			result := make(chan error, 1)
			go func() {
				result <- h.fc.awaitFinalization(context.Background(), item)
			}()

			cancel()
			select {
			case err := <-result:
				require.Error(t, err, "awaitFinalization must fail when controller shuts down")
				assert.ErrorIs(t, err, types.ErrFlowControllerNotRunning,
					"error should wrap ErrFlowControllerNotRunning")
				assert.Equal(t, types.QueueOutcomeRejectedOther, item.FinalState().Outcome,
					"outcome should be QueueOutcomeRejectedOther on shutdown")
			case <-time.After(time.Second):
				t.Fatal("awaitFinalization did not return after controller shutdown")
			}
		})
		t.Run("OnControllerShutdownTakesPrecedenceOverRequestCancellation", func(t *testing.T) {
			t.Parallel()
			ctx, cancel := context.WithCancel(t.Context())
			h := newUnitHarness(ctx, t, &Config{}, nil, nil)
			reqCtx, reqCancel := context.WithCancel(context.Background())
			item := internal.NewItem(context.Background(), newTestRequest(defaultFlowKey), 0, time.Now(), nil, logr.Discard())

			reqCancel()
			cancel()

			err := h.fc.awaitFinalization(reqCtx, item)
			require.Error(t, err, "awaitFinalization must fail when controller shuts down")
			assert.ErrorIs(t, err, types.ErrFlowControllerNotRunning,
				"controller shutdown should take precedence over request cancellation")
			assert.Equal(t, types.QueueOutcomeRejectedOther, item.FinalState().Outcome,
				"shutdown should return the rejected outcome")
		})
		t.Run("OnControllerShutdownPreservesQueuedOutcome", func(t *testing.T) {
			t.Parallel()
			ctx, cancel := context.WithCancel(t.Context())
			h := newUnitHarness(ctx, t, &Config{}, nil, nil)
			item := internal.NewItem(context.Background(), newTestRequest(defaultFlowKey), 0, time.Now(), nil, logr.Discard())
			item.SetHandle(&fwkfcmocks.MockQueueItemHandle{})

			cancel()

			err := h.fc.awaitFinalization(context.Background(), item)
			require.Error(t, err, "awaitFinalization must fail when controller shuts down")
			assert.ErrorIs(t, err, types.ErrEvicted,
				"a queued item should be evicted, not rejected, during shutdown")
			assert.ErrorIs(t, err, types.ErrFlowControllerNotRunning,
				"queued shutdown should preserve the shutdown cause")
			assert.Equal(t, types.QueueOutcomeEvictedOther, item.FinalState().Outcome,
				"a queued item should return the evicted outcome")
		})

		t.Run("OnRegistryConnectionError", func(t *testing.T) {
			t.Parallel()
			mockRegistry := &mockRegistryClient{FlowRegistryDataPlane: &mocks.MockRegistryDataPlane{}}
			h := newUnitHarness(t.Context(), t, &Config{}, mockRegistry, nil)

			expectedErr := errors.New("simulated connection failure")
			// Configure the registry to fail when attempting to retrieve ActiveFlowConnection.
			mockRegistry.WithConnectionFunc = func(
				_ flowcontrol.FlowKey,
				_ func(conn contracts.ActiveFlowConnection) error,
			) error {
				return expectedErr
			}

			req := newTestRequest(defaultFlowKey)
			outcome, err := h.fc.EnqueueAndWait(context.Background(), req)
			require.Error(t, err, "EnqueueAndWait must reject requests if registry connection fails")
			assert.ErrorIs(t, err, types.ErrRejected, "error should wrap ErrRejected")
			assert.ErrorIs(t, err, expectedErr, "error should wrap the underlying connection error")
			assert.Equal(t, types.QueueOutcomeRejectedOther, outcome,
				"outcome should be QueueOutcomeRejectedOther for transient registry errors")
		})

		t.Run("OnManagedQueueError", func(t *testing.T) {
			t.Parallel()
			mockRegistry := &mockRegistryClient{FlowRegistryDataPlane: &mocks.MockRegistryDataPlane{}}
			h := newUnitHarness(t.Context(), t, &Config{}, mockRegistry, nil)

			// Create a faulty setup that successfully leases the flow but fails to return the
			// ManagedQueue. The error wraps ErrPriorityBandNotFound (the realistic registry failure) to
			// prove the sentinel does not leak into the finalized error, where
			// withConnectionWithFallback would misread it as a lease-acquisition failure and retry at
			// priority 0.
			faultyRegistry := &mocks.MockRegistryDataPlane{
				ManagedQueueFunc: func(_ flowcontrol.FlowKey) (contracts.ManagedQueue, error) {
					return nil, fmt.Errorf("invariant violation: %w", contracts.ErrPriorityBandNotFound)
				},
			}
			var connectionAttempts int
			mockRegistry.WithConnectionFunc = func(
				key flowcontrol.FlowKey,
				fn func(conn contracts.ActiveFlowConnection) error,
			) error {
				connectionAttempts++
				return fn(&mockActiveFlowConnection{
					RegistryV: faultyRegistry,
					FlowKeyV:  key,
				})
			}

			req := newTestRequest(defaultFlowKey)
			outcome, err := h.fc.EnqueueAndWait(context.Background(), req)
			require.Error(t, err, "EnqueueAndWait must reject requests if queue doesn't exist for flow")
			assert.ErrorIs(t, err, types.ErrRejected, "error should wrap ErrRejected")
			assert.NotErrorIs(t, err, contracts.ErrPriorityBandNotFound,
				"registry sentinels must not leak into the finalized error")
			assert.Equal(t, types.QueueOutcomeRejectedOther, outcome,
				"outcome should be QueueOutcomeRejectedOther when queue doesn't exist for the flow")
			assert.Equal(t, 1, connectionAttempts,
				"an invariant violation on a leased flow must not trigger the priority-0 fallback retry")
		})
	})

	// Distribution tests validate the JSQ-Bytes algorithm, the two-phase submission strategy, and error handling during
	// the handoff, including time-based failures during blocking fallback.
	t.Run("Distribution", func(t *testing.T) {
		t.Parallel()

		// Define a long default TTL to prevent unexpected timeouts unless a test case explicitly sets a shorter one.
		const defaultTestTTL = 5 * time.Second

		testCases := []struct {
			name           string
			setupProcessor func(t *testing.T) *mockProcessor
			// requestTTL overrides the default TTL for time-sensitive tests.
			requestTTL      time.Duration
			expectedOutcome types.QueueOutcome
			expectErr       bool
			expectErrIs     error
		}{
			{
				name: "SubmitSucceeds_NonBlocking",
				setupProcessor: func(t *testing.T) *mockProcessor {
					return &mockProcessor{
						SubmitFunc: func(item *internal.FlowItem) error {
							// Simulate asynchronous processing and successful dispatch.
							go item.FinalizeWithError(nil)
							return nil
						},
					}
				},
				expectedOutcome: types.QueueOutcomeDispatched,
			},
			{
				// Validates the scenario where the request's TTL expires while the controller is blocked waiting for capacity.
				// NOTE: This relies on real time passing, as context.WithDeadline timers cannot be controlled by FakeClock.
				name:       "Rejects_AfterBlocking_WhenTTL_Expires",
				requestTTL: 50 * time.Millisecond, // Short TTL to keep the test fast.
				setupProcessor: func(t *testing.T) *mockProcessor {
					return &mockProcessor{
						// Reject the non-blocking attempt.
						SubmitFunc: func(_ *internal.FlowItem) error { return internal.ErrProcessorBusy },
						// Block the fallback attempt until the context (carrying the TTL deadline) expires.
						SubmitOrBlockFunc: func(ctx context.Context, _ *internal.FlowItem) error {
							<-ctx.Done()
							return ctx.Err()
						},
					}
				},
				// No runActions needed; we rely on the real-time timer to expire.
				// When the blocking call fails due to context expiry, the outcome is RejectedOther.
				expectedOutcome: types.QueueOutcomeRejectedOther,
				expectErr:       true,
				// The error must reflect the specific cause of the context cancellation (ErrTTLExpired).
				expectErrIs: types.ErrTTLExpired,
			},
			{
				name: "Rejects_OnProcessorShutdownDuringSubmit",
				setupProcessor: func(t *testing.T) *mockProcessor {
					return &mockProcessor{
						// Simulate the processor shutting down during the non-blocking handoff.
						SubmitFunc: func(_ *internal.FlowItem) error { return types.ErrFlowControllerNotRunning },
						SubmitOrBlockFunc: func(_ context.Context, _ *internal.FlowItem) error {
							return types.ErrFlowControllerNotRunning
						},
					}
				},
				expectedOutcome: types.QueueOutcomeRejectedOther,
				expectErr:       true,
				expectErrIs:     types.ErrFlowControllerNotRunning,
			},
			{
				name: "Rejects_OnProcessorShutdownDuringSubmitOrBlock",
				setupProcessor: func(t *testing.T) *mockProcessor {
					return &mockProcessor{
						SubmitFunc: func(_ *internal.FlowItem) error { return internal.ErrProcessorBusy },
						// Simulate the processor shutting down during the blocking handoff.
						SubmitOrBlockFunc: func(_ context.Context, _ *internal.FlowItem) error {
							return types.ErrFlowControllerNotRunning
						},
					}
				},
				expectedOutcome: types.QueueOutcomeRejectedOther,
				expectErr:       true,
				expectErrIs:     types.ErrFlowControllerNotRunning,
			},
		}

		for _, tc := range testCases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				// Arrange
				mockRegistry := &mockRegistryClient{FlowRegistryDataPlane: &mocks.MockRegistryDataPlane{}}

				// Configure the harness with the appropriate TTL.
				harnessConfig := &Config{DefaultRequestTTL: defaultTestTTL}
				if tc.requestTTL > 0 {
					harnessConfig.DefaultRequestTTL = tc.requestTTL
				}
				h := newUnitHarness(t.Context(), t, harnessConfig, mockRegistry, tc.setupProcessor(t))

				// Configure the registry to return the specified setup.
				mockRegistry.WithConnectionFunc = func(
					key flowcontrol.FlowKey,
					fn func(conn contracts.ActiveFlowConnection) error,
				) error {
					return fn(&mockActiveFlowConnection{
						RegistryV: h.mockRegistry,
						FlowKeyV:  key,
					})
				}

				// Act
				var outcome types.QueueOutcome
				var err error

				startTime := time.Now() // Capture real start time for duration checks.
				// Use a background context for the parent; the request lifecycle is governed by the config/derived context.
				outcome, err = h.fc.EnqueueAndWait(context.Background(), newTestRequest(defaultFlowKey))

				// Assert
				if tc.expectErr {
					require.Error(t, err, "expected an error during EnqueueAndWait but got nil")
					assert.ErrorIs(t, err, tc.expectErrIs, "error should wrap the expected underlying cause")
					// All failures during the distribution phase (capacity, timeout, shutdown) should result in a rejection.
					assert.ErrorIs(t, err, types.ErrRejected, "rejection errors must wrap types.ErrRejected")

					// Specific assertion for real-time TTL tests.
					if errors.Is(tc.expectErrIs, types.ErrTTLExpired) {
						duration := time.Since(startTime)
						// Ensure the test didn't return instantly. Use a tolerance for CI environments.
						// This validates that the real-time wait actually occurred.
						assert.GreaterOrEqual(t, duration, tc.requestTTL-30*time.Millisecond,
							"EnqueueAndWait returned faster than the TTL allows, indicating the timer did not function correctly")
					}

				} else {
					require.NoError(t, err, "expected no error during EnqueueAndWait but got: %v", err)
				}
				assert.Equal(t, tc.expectedOutcome, outcome, "outcome did not match expected value")
			})
		}
	})

	t.Run("Retry", func(t *testing.T) {
		t.Parallel()

		// This test specifically validates the behavior when the request context is cancelled externally while the
		// controller is blocked in the SubmitOrBlock phase.
		t.Run("Rejects_OnRequestContextCancelledWhileBlocking", func(t *testing.T) {
			t.Parallel()
			mockRegistry := &mockRegistryClient{FlowRegistryDataPlane: &mocks.MockRegistryDataPlane{}}
			mockRegistry.WithConnectionFunc = func(
				key flowcontrol.FlowKey,
				fn func(conn contracts.ActiveFlowConnection,
				) error) error {
				return fn(&mockActiveFlowConnection{
					RegistryV: mockRegistry,
					FlowKeyV:  key,
				})
			}
			// Use a long TTL to ensure the failure is due to cancellation, not timeout.
			processor := &mockProcessor{
				// Reject non-blocking attempt.
				SubmitFunc: func(_ *internal.FlowItem) error { return internal.ErrProcessorBusy },
				// Block the fallback attempt until the context is cancelled.
				SubmitOrBlockFunc: func(ctx context.Context, _ *internal.FlowItem) error {
					<-ctx.Done()
					return ctx.Err()
				},
			}
			h := newUnitHarness(t.Context(), t, &Config{DefaultRequestTTL: 10 * time.Second}, mockRegistry, processor)

			// Create a cancellable context for the request.
			reqCtx, cancelReq := context.WithCancel(context.Background())
			// Cancel the request shortly after starting the operation.
			// We use real time sleep here as we are testing external cancellation signals interacting with the context.
			go func() { time.Sleep(10 * time.Millisecond); cancelReq() }()

			outcome, err := h.fc.EnqueueAndWait(reqCtx, newTestRequest(defaultFlowKey))

			require.Error(t, err, "EnqueueAndWait must fail when context is cancelled during a blocking submit")
			assert.ErrorIs(t, err, types.ErrRejected, "error should wrap ErrRejected")
			assert.ErrorIs(t, err, context.Canceled, "error should wrap the underlying ctx.Err() (context.Canceled)")
			assert.Equal(t, types.QueueOutcomeRejectedOther, outcome,
				"outcome should be QueueOutcomeRejectedOther when cancelled during distribution")
		})
	})

	// Lifecycle covers the post-distribution phase, focusing on how the controller handles context cancellation and TTL
	// expiry while the request is buffered or queued by the processor (Asynchronous Finalization).
	t.Run("Lifecycle", func(t *testing.T) {
		t.Parallel()

		// Validates that the controller correctly initiates asynchronous finalization when the request context is cancelled
		// after ownership has been transferred to the processor.
		t.Run("OnReqCtxCancelledAfterDistribution", func(t *testing.T) {
			t.Parallel()
			// Use a long TTL to ensure the failure is due to cancellation.

			// Channel for synchronization.
			itemSubmitted := make(chan *internal.FlowItem, 1)

			// Configure the processor to accept the item but never finalize it, simulating a queued request.
			processor := &mockProcessor{
				SubmitFunc: func(item *internal.FlowItem) error {
					item.SetHandle(&fwkfcmocks.MockQueueItemHandle{})
					itemSubmitted <- item
					return nil
				},
			}
			h := newUnitHarness(t.Context(), t, &Config{DefaultRequestTTL: 10 * time.Second}, nil, processor)

			h.mockRegistry.WithConnectionFunc = func(key flowcontrol.FlowKey, fn func(_ contracts.ActiveFlowConnection) error) error {
				return fn(&mockActiveFlowConnection{
					RegistryV: h.mockRegistry,
					FlowKeyV:  key,
				})
			}
			h.mockRegistry.FlowRegistryDataPlane = &mocks.MockRegistryDataPlane{}

			reqCtx, cancelReq := context.WithCancel(context.Background())
			req := newTestRequest(defaultFlowKey)

			var outcome types.QueueOutcome
			var err error
			done := make(chan struct{})
			go func() {
				outcome, err = h.fc.EnqueueAndWait(reqCtx, req)
				close(done)
			}()

			// 1. Wait for the item to be successfully distributed.
			var item *internal.FlowItem
			select {
			case item = <-itemSubmitted:
				// Success. Ownership has transferred. EnqueueAndWait is now in the select loop.
			case <-time.After(1 * time.Second):
				t.Fatal("timed out waiting for item to be submitted to the processor")
			}

			// 2. Cancel the request context.
			cancelReq()

			// 3. Wait for EnqueueAndWait to return.
			select {
			case <-done:
				// Success. The controller detected the cancellation and unblocked the caller.
			case <-time.After(1 * time.Second):
				t.Fatal("timed out waiting for EnqueueAndWait to return after cancellation")
			}

			// 4. Assertions for EnqueueAndWait's return values.
			require.Error(t, err, "EnqueueAndWait should return an error when the request is cancelled post-distribution")
			// The outcome should be Evicted (as the handle was set).
			assert.ErrorIs(t, err, types.ErrEvicted, "error should wrap ErrEvicted")
			// The underlying cause must be propagated.
			assert.ErrorIs(t, err, types.ErrContextCancelled, "error should wrap ErrContextCancelled")
			assert.Equal(t, types.QueueOutcomeEvictedContextCancelled, outcome, "outcome should be EvictedContextCancelled")

			// 5. Assert that the FlowItem itself was indeed finalized by the controller.
			finalState := item.FinalState()
			require.NotNil(t, finalState, "Item should have been finalized asynchronously by the controller")
			assert.Equal(t, types.QueueOutcomeEvictedContextCancelled, finalState.Outcome,
				"Item's internal outcome must match the returned outcome")
		})

		// Validates the asynchronous finalization path due to TTL expiry.
		// Note: This relies on real time passing, as context.WithDeadline timers cannot be controlled by FakeClock.
		t.Run("OnReqCtxTimeoutAfterDistribution", func(t *testing.T) {
			t.Parallel()
			// Configure a short TTL to keep the test reasonably fast.

			itemSubmitted := make(chan *internal.FlowItem, 1)

			// Configure the processor to accept the item but never finalize it.
			processor := &mockProcessor{
				SubmitFunc: func(item *internal.FlowItem) error {
					item.SetHandle(&fwkfcmocks.MockQueueItemHandle{})
					itemSubmitted <- item
					return nil
				},
			}

			const requestTTL = 50 * time.Millisecond
			// Both budgets are set so a backstop is derived at all, and it spans the longer of the two: leaving the
			// no-endpoint budget unbounded would leave this request bounded only by the mock processor, which never
			// finalizes it. The backstop's margin over that budget scales with the sweep interval, so a short interval
			// keeps the deadline inside the test's window. No sweep runs behind a mock processor, so the context is
			// still the only finalizer.
			h := newUnitHarness(t.Context(), t, &Config{
				DefaultRequestTTL:     requestTTL,
				NoEndpointRequestTTL:  requestTTL,
				ExpiryCleanupInterval: 10 * time.Millisecond,
			}, nil, processor, withHarnessClock(clock.RealClock{}))

			h.mockRegistry.WithConnectionFunc = func(key flowcontrol.FlowKey, fn func(_ contracts.ActiveFlowConnection) error) error {
				return fn(&mockActiveFlowConnection{
					RegistryV: h.mockRegistry,
					FlowKeyV:  key,
				})
			}

			req := newTestRequest(defaultFlowKey)
			// Use a context for the call itself that won't time out independently.
			enqueueCtx, enqueueCancel := context.WithTimeout(context.Background(), 2*time.Second)
			defer enqueueCancel()

			var outcome types.QueueOutcome
			var err error
			done := make(chan struct{})

			startTime := time.Now() // Capture start time to validate duration.
			go func() {
				outcome, err = h.fc.EnqueueAndWait(enqueueCtx, req)
				close(done)
			}()

			// 1. Wait for the item to be submitted.
			var item *internal.FlowItem
			select {
			case item = <-itemSubmitted:
			case <-time.After(1 * time.Second):
				t.Fatal("timed out waiting for item to be submitted to the processor")
			}

			// 2.Wait for the TTL to expire (Real time). We do NOT call Step().
			// Wait for EnqueueAndWait to return due to the TTL expiry.
			select {
			case <-done:
				// Success. Now validate that enough time actually passed.
				duration := time.Since(startTime)
				assert.GreaterOrEqual(t, duration, requestTTL-30*time.Millisecond, // tolerance for CI environments
					"EnqueueAndWait returned faster than the TTL allows, indicating the timer did not function correctly")
			case <-time.After(1 * time.Second):
				t.Fatal("timed out waiting for EnqueueAndWait to return after TTL expiry")
			}

			// 4. Assertions for EnqueueAndWait's return values.
			require.Error(t, err, "EnqueueAndWait should return an error when TTL expires post-distribution")
			assert.ErrorIs(t, err, types.ErrEvicted, "error should wrap ErrEvicted")
			assert.ErrorIs(t, err, types.ErrTTLExpired, "error should wrap the underlying cause (types.ErrTTLExpired)")
			assert.Equal(t, types.QueueOutcomeEvictedTTL, outcome, "outcome should be EvictedTTL")

			// 5. Assert FlowItem final state.
			finalState := item.FinalState()
			require.NotNil(t, finalState, "Item should have been finalized asynchronously by the controller")
			assert.Equal(t, types.QueueOutcomeEvictedTTL, finalState.Outcome,
				"Item's internal outcome must match the returned outcome")
		})

		// Validates that the Flow Registry lease is held (pinned) for the entire duration of the request, including the
		// time spent blocking in the processor's queue. If the lease is released early, the Garbage Collector could delete
		// the flow while requests are queued.
		t.Run("LeaseHeldDuringQueueing", func(t *testing.T) {
			t.Parallel()

			// Synchronization channels
			leaseReleased := make(chan struct{})
			processorEntered := make(chan struct{})
			unblockProcessor := make(chan struct{})

			// 1. Setup Registry: Trace when the lease is released.
			mockRegistry := &mockRegistryClient{FlowRegistryDataPlane: &mocks.MockRegistryDataPlane{}}
			mockRegistry.WithConnectionFunc = func(
				key flowcontrol.FlowKey,
				fn func(conn contracts.ActiveFlowConnection) error,
			) error {
				// Execute the controller's logic.
				err := fn(&mockActiveFlowConnection{
					RegistryV: mockRegistry,
					FlowKeyV:  key,
				})
				// Signal that the closure has finished and the lease is about to be released.
				close(leaseReleased)
				return err
			}

			// 2. Setup Processor: Simulate a long wait in the queue.
			processor := &mockProcessor{
				SubmitFunc: func(_ *internal.FlowItem) error { return internal.ErrProcessorBusy },
				SubmitOrBlockFunc: func(ctx context.Context, item *internal.FlowItem) error {
					close(processorEntered) // Signal that we are now "queued"

					// Block until the test allows us to proceed.
					select {
					case <-unblockProcessor:
						item.FinalizeWithError(nil)
						return nil
					case <-ctx.Done():
						return ctx.Err()
					}
				},
			}

			h := newUnitHarness(t.Context(), t, &Config{}, mockRegistry, processor)

			// 3. Run EnqueueAndWait in the background.
			go func() {
				_, _ = h.fc.EnqueueAndWait(context.Background(), newTestRequest(defaultFlowKey))
			}()

			// 4. Wait for the request to enter the queue (Blocking phase).
			select {
			case <-processorEntered:
				// Success: The request is now blocked inside the processor.
			case <-time.After(1 * time.Second):
				t.Fatal("timed out waiting for request to enter processor")
			}

			// 5. Verify the lease is still held.
			// If leaseReleased is closed, it means the controller returned from WithConnection while the request was still
			// inside SubmitOrBlock.
			select {
			case <-leaseReleased:
				t.Fatal("registry lease was released while the request was still queued.")
			default:
				// Success: The lease is still held.
			}

			// 6. Cleanup: Unblock the processor and allow the lease to release.
			close(unblockProcessor)

			// Verify that the lease is eventually released after processing finishes.
			select {
			case <-leaseReleased:
				// Success
			case <-time.After(1 * time.Second):
				t.Fatal("timed out waiting for lease to release after processing finished")
			}
		})
	})
}

// TestFlowController_WorkerManagement covers the lifecycle of the processor (worker), including startup
func TestFlowController_WorkerManagement(t *testing.T) {
	t.Parallel()

	// Startup validates that the worker starts
	t.Run("Startup", func(t *testing.T) {
		t.Parallel()

		mockRegistry := &mockRegistryClient{
			FlowRegistryDataPlane: &mocks.MockRegistryDataPlane{},
		}

		// Initialize the processor mock with the channel needed to synchronize startup.
		processor := &mockProcessor{runStarted: make(chan struct{})}

		h := newUnitHarness(t.Context(), t, &Config{}, mockRegistry, processor)

		// Wait for the worker goroutine to have started and captured its context.
		select {
		case <-h.mockProcessorFactory.processor.runStarted:
			// Worker is running.
		case <-time.After(2 * time.Second):
			t.Fatalf("timed out waiting for worker to start")
		}
	})
}

// Helper function to create a realistic mock registry environment for integration/concurrency tests.
func setupRegistryForConcurrency(t *testing.T, flowKey flowcontrol.FlowKey) *mockRegistryClient {
	t.Helper()
	mockRegistry := &mockRegistryClient{}

	// Configure the registry and its dependencies required by the real Processor implementation.

	// Use high-fidelity mock queues (MockManagedQueue) that implement the necessary interfaces and synchronization.
	currentQueue := &mocks.MockManagedQueue{FlowKeyV: flowKey}

	dataplane := &mocks.MockRegistryDataPlane{
		ManagedQueueFunc: func(_ flowcontrol.FlowKey) (contracts.ManagedQueue, error) {
			return currentQueue, nil
		},
		// Configuration required for Processor initialization and dispatch logic.
		AllOrderedPriorityLevelsFunc: func() []int { return []int{flowKey.Priority} },
		PriorityBandAccessorFunc: func(priority int) (flowcontrol.PriorityBandAccessor, error) {
			if priority == flowKey.Priority {
				return &fwkfcmocks.MockPriorityBandAccessor{
					PriorityV: priority,
					IterateQueuesFunc: func(f func(flowcontrol.FlowQueueAccessor) bool) {
						f(currentQueue.FlowQueueAccessor())
					},
				}, nil
			}
			return nil, fmt.Errorf("unexpected priority %d", priority)
		},
		FairnessPolicyFunc: func(_ int) (flowcontrol.FairnessPolicy, error) {
			return &fwkfcmocks.MockFairnessPolicy{
				PickFunc: func(_ context.Context, _ flowcontrol.PriorityBandAccessor) (flowcontrol.FlowQueueAccessor, error) {
					return currentQueue.FlowQueueAccessor(), nil
				},
			}, nil
		},
		// Configure capacity reporting based on the live state of the mock queues.
		CapacitySnapshotFunc: func(int) (contracts.CapacitySnapshot, error) {
			queueLen := clamp.Uint64(currentQueue.Len())
			return contracts.CapacitySnapshot{
				Global: contracts.CapacityDimension{
					Len:      queueLen,
					ByteSize: currentQueue.ByteSize(),
				},
				Band: contracts.CapacityDimension{
					Len:           queueLen,
					ByteSize:      currentQueue.ByteSize(),
					CapacityBytes: 1e9, // Effectively unlimited capacity to ensure dispatch success.
				},
			}, nil
		},
	}

	// Configure the registry connection.
	mockRegistry.WithConnectionFunc = func(key flowcontrol.FlowKey, fn func(conn contracts.ActiveFlowConnection) error) error {
		return fn(&mockActiveFlowConnection{
			RegistryV: dataplane,
			FlowKeyV:  key,
		})
	}
	mockRegistry.FlowRegistryDataPlane = dataplane
	return mockRegistry
}

// TestFlowController_Concurrency_Distribution performs an integration test under high contention, using a real
// Processor.
// It validates the thread-safety of the distribution logic and the overall system throughput.
func TestFlowController_Concurrency_Distribution(t *testing.T) {
	const (
		numGoroutines = 50
		numRequests   = 200
	)

	// Arrange
	mockRegistry := setupRegistryForConcurrency(t, defaultFlowKey)

	// Initialize the integration harness with a real Processor.
	h := newIntegrationHarness(t.Context(), t, &Config{
		// Use a generous buffer to focus the test on distribution logic rather than backpressure.
		EnqueueChannelBufferSize: numRequests,
		DefaultRequestTTL:        5 * time.Second,
		ExpiryCleanupInterval:    100 * time.Millisecond,
	}, mockRegistry)

	// Act: Hammer the controller concurrently.
	var wg sync.WaitGroup
	wg.Add(numGoroutines)
	outcomes := make(chan types.QueueOutcome, numRequests)

	for i := range numGoroutines {
		goroutineID := i
		go func() {
			defer wg.Done()
			for j := range numRequests / numGoroutines {
				req := newTestRequest(defaultFlowKey)
				req.IDV = fmt.Sprintf("req-distrib-%d-%d", goroutineID, j)

				// Use a reasonable timeout for the individual request context.
				reqCtx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
				defer cancel()

				ctx := logr.NewContext(reqCtx, logr.Discard())
				outcome, err := h.fc.EnqueueAndWait(ctx, req)
				if err != nil {
					// Use t.Errorf for concurrent tests to report failures without halting execution.
					t.Errorf("EnqueueAndWait failed unexpectedly under load: %v", err)
				}
				outcomes <- outcome
			}
		}()
	}

	// Wait for all requests to complete.
	wg.Wait()
	close(outcomes)

	// Assert: All requests should be successfully dispatched.
	successCount := 0
	for outcome := range outcomes {
		if outcome == types.QueueOutcomeDispatched {
			successCount++
		}
	}
	require.Equal(t, numRequests, successCount,
		"all concurrent requests must be dispatched successfully without errors or data races")
}

// TestFlowController_Concurrency_Backpressure specifically targets the blocking submission path (SubmitOrBlock) by
// configuring the processors with zero buffer capacity.
func TestFlowController_Concurrency_Backpressure(t *testing.T) {
	if testing.Short() {
		t.Skip("Skipping concurrency integration test in short mode.")
	}
	t.Parallel()

	const (
		numGoroutines = 20
		// Fewer requests than the distribution test, as the blocking path is inherently slower.
		numRequests = 40
	)

	// Arrange: Set up the registry environment.
	mockRegistry := setupRegistryForConcurrency(t, defaultFlowKey)

	// Use the integration harness with a configuration designed to induce backpressure.
	h := newIntegrationHarness(t.Context(), t, &Config{
		// Zero buffer forces immediate use of SubmitOrBlock if the processor loop is busy.
		EnqueueChannelBufferSize: 0,
		// Generous TTL to ensure timeouts are not the cause of failure.
		DefaultRequestTTL:     10 * time.Second,
		ExpiryCleanupInterval: 100 * time.Millisecond,
	}, mockRegistry)

	// Act: Concurrently submit requests.
	var wg sync.WaitGroup
	wg.Add(numGoroutines)
	outcomes := make(chan types.QueueOutcome, numRequests)

	for i := range numGoroutines {
		goroutineID := i
		go func() {
			defer wg.Done()
			for j := range numRequests / numGoroutines {
				req := newTestRequest(defaultFlowKey)
				req.IDV = fmt.Sprintf("req-backpressure-%d-%d", goroutineID, j)

				// Use a reasonable timeout for the individual request context to ensure the test finishes promptly if a
				// deadlock occurs.
				reqCtx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
				defer cancel()

				outcome, err := h.fc.EnqueueAndWait(logr.NewContext(reqCtx, logr.Discard()), req)
				if err != nil {
					t.Errorf("EnqueueAndWait failed unexpectedly under backpressure for request %s: %v", req.ID(), err)
				}
				outcomes <- outcome
			}
		}()
	}
	wg.Wait()
	close(outcomes)

	// Assert: Verify successful dispatch despite high contention and zero buffer.
	successCount := 0
	for outcome := range outcomes {
		if outcome == types.QueueOutcomeDispatched {
			successCount++
		}
	}
	require.Equal(t, numRequests, successCount,
		"all concurrent requests should be dispatched successfully even under high contention and zero buffer capacity")
}

// TestFlowController_EnqueueAndWait_FallbackRewritesItemPriority verifies that when the requested priority band is not
// provisioned, the request is not only leased at the fallback priority (0) but also enqueued there: the FlowItem handed
// to the processor must report the fallback flow key, not the original (unprovisioned) priority. Without this, the
// processor looks up a managed queue at the missing band and rejects the request.
func TestFlowController_EnqueueAndWait_FallbackRewritesItemPriority(t *testing.T) {
	t.Parallel()
	metrics.Register()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	const (
		flowID           = "batch"
		poolName         = "fallback-pool"
		originalPriority = 100
	)

	gaugeValue := func(metricName, priority string) (float64, bool) {
		families, err := ctrlmetrics.Registry.Gather()
		require.NoError(t, err)
		for _, mf := range families {
			if mf.GetName() != metricName {
				continue
			}
			for _, m := range mf.GetMetric() {
				if hasLabels(m, map[string]string{
					"fairness_id":    flowID,
					"priority":       priority,
					"inference_pool": poolName,
				}) {
					return m.GetGauge().GetValue(), true
				}
			}
		}
		return 0, false
	}
	counterValue := func(priority string) (float64, bool) {
		families, err := ctrlmetrics.Registry.Gather()
		require.NoError(t, err)
		for _, mf := range families {
			if mf.GetName() != "llm_d_epp_flow_control_requests_total" {
				continue
			}
			for _, m := range mf.GetMetric() {
				if hasLabels(m, map[string]string{
					"outcome":        types.QueueOutcomeDispatched.String(),
					"priority":       priority,
					"inference_pool": poolName,
				}) {
					return m.GetCounter().GetValue(), true
				}
			}
		}
		return 0, false
	}

	var (
		capturedKey       flowcontrol.FlowKey
		inFlightQueueSize float64
		inFlightBytes     float64
		unprovisionedSize bool
		unprovisionedByte bool
	)
	processor := &mockProcessor{
		SubmitFunc: func(item *internal.FlowItem) error {
			capturedKey = item.OriginalRequest().FlowKey()
			inFlightQueueSize, _ = gaugeValue("llm_d_epp_flow_control_queue_size", "0")
			inFlightBytes, _ = gaugeValue("llm_d_epp_flow_control_queue_bytes", "0")
			_, unprovisionedSize = gaugeValue("llm_d_epp_flow_control_queue_size", "100")
			_, unprovisionedByte = gaugeValue("llm_d_epp_flow_control_queue_bytes", "100")
			go item.FinalizeWithError(nil)
			return nil
		},
	}

	registry := &mockRegistryClient{FlowRegistryDataPlane: &mocks.MockRegistryDataPlane{}}
	registry.WithConnectionFunc = func(key flowcontrol.FlowKey, fn func(conn contracts.ActiveFlowConnection) error) error {
		// Only priority 0 is provisioned; any other band is rejected, forcing the fallback.
		if key.Priority != 0 {
			return fmt.Errorf("band %d: %w", key.Priority, contracts.ErrPriorityBandNotFound)
		}
		return fn(&mockActiveFlowConnection{RegistryV: registry, FlowKeyV: key})
	}

	h := newUnitHarness(ctx, t, &Config{DefaultRequestTTL: time.Minute}, registry, processor)

	req := newTestRequest(flowcontrol.FlowKey{ID: flowID, Priority: originalPriority})
	req.InferencePoolNameV = poolName
	outcome, err := h.fc.EnqueueAndWait(ctx, req)

	require.NoError(t, err, "fallback request should be dispatched, not rejected")
	assert.Equal(t, types.QueueOutcomeDispatched, outcome)
	assert.Equal(t, 0, capturedKey.Priority,
		"fallback request must be enqueued at priority 0, not its original unprovisioned priority")
	assert.Equal(t, flowID, capturedKey.ID, "fallback must preserve the flow ID")

	assert.Equal(t, float64(1), inFlightQueueSize, "QueueSize must be incremented at priority 0 while queued")
	assert.Equal(t, float64(req.ByteSize()), inFlightBytes, "QueueBytes must be incremented at priority 0 while queued")
	assert.False(t, unprovisionedSize, "QueueSize must not record a series at the unprovisioned priority")
	assert.False(t, unprovisionedByte, "QueueBytes must not record a series at the unprovisioned priority")

	postQueueSize, ok := gaugeValue("llm_d_epp_flow_control_queue_size", "0")
	require.True(t, ok, "QueueSize series for fallback priority 0 should exist")
	assert.Zero(t, postQueueSize, "QueueSize for fallback priority 0 must return to 0 after completion")

	postQueueBytes, ok := gaugeValue("llm_d_epp_flow_control_queue_bytes", "0")
	require.True(t, ok, "QueueBytes series for fallback priority 0 should exist")
	assert.Zero(t, postQueueBytes, "QueueBytes for fallback priority 0 must return to 0 after completion")

	_, hasOrphanedSize := gaugeValue("llm_d_epp_flow_control_queue_size", "100")
	assert.False(t, hasOrphanedSize, "QueueSize must not leave an orphaned series at unprovisioned priority 100")
	_, hasOrphanedBytes := gaugeValue("llm_d_epp_flow_control_queue_bytes", "100")
	assert.False(t, hasOrphanedBytes, "QueueBytes must not leave an orphaned series at unprovisioned priority 100")

	dispatchedAtZero, ok := counterValue("0")
	require.True(t, ok, "RequestsTotal series for fallback priority 0 should exist")
	assert.Equal(t, float64(1), dispatchedAtZero, "RequestsTotal must be recorded under fallback priority 0")

	_, hasOrphanedTotal := counterValue("100")
	assert.False(t, hasOrphanedTotal, "RequestsTotal must not record a series at unprovisioned priority 100")
}

// TestFlowController_EnqueueAndWait_ResumedMetrics verifies that resumed requests emit
// band-scoped resumed queue size, outcome counter, and queue duration metrics under the leased
// priority (including on fallback to priority 0), while fresh requests emit no resumed series.
//
// Sequential because this test reads the process-global Prometheus registry.
func TestFlowController_EnqueueAndWait_ResumedMetrics(t *testing.T) {
	metrics.Register()

	const (
		resumedPool      = "resumed-fallback-metrics-pool"
		freshPool        = "fresh-no-resumed-metrics-pool"
		originalPriority = 100
	)

	resumedGauge := func(pool, priority string) (float64, bool) {
		families, err := ctrlmetrics.Registry.Gather()
		require.NoError(t, err)
		for _, mf := range families {
			if mf.GetName() != "llm_d_epp_flow_control_resumed_queue_size" {
				continue
			}
			for _, m := range mf.GetMetric() {
				if hasLabels(m, map[string]string{"priority": priority, "inference_pool": pool}) {
					return m.GetGauge().GetValue(), true
				}
			}
		}
		return 0, false
	}
	resumedCounter := func(pool, priority, outcome string) (float64, bool) {
		families, err := ctrlmetrics.Registry.Gather()
		require.NoError(t, err)
		for _, mf := range families {
			if mf.GetName() != "llm_d_epp_flow_control_resumed_requests_total" {
				continue
			}
			for _, m := range mf.GetMetric() {
				if hasLabels(m, map[string]string{
					"outcome":        outcome,
					"priority":       priority,
					"inference_pool": pool,
				}) {
					return m.GetCounter().GetValue(), true
				}
			}
		}
		return 0, false
	}
	resumedDurationCount := func(pool, priority, outcome string) (uint64, bool) {
		families, err := ctrlmetrics.Registry.Gather()
		require.NoError(t, err)
		for _, mf := range families {
			if mf.GetName() != "llm_d_epp_flow_control_resumed_request_queue_duration_seconds" {
				continue
			}
			for _, m := range mf.GetMetric() {
				if hasLabels(m, map[string]string{
					"priority":       priority,
					"outcome":        outcome,
					"inference_pool": pool,
				}) {
					return m.GetHistogram().GetSampleCount(), true
				}
			}
		}
		return 0, false
	}

	var (
		inFlightResumedZero float64
		inFlightResumedOrig bool
	)
	processor := &mockProcessor{
		SubmitFunc: func(item *internal.FlowItem) error {
			if item.OriginalRequest().InferencePoolName() == resumedPool {
				inFlightResumedZero, _ = resumedGauge(resumedPool, "0")
				_, inFlightResumedOrig = resumedGauge(resumedPool, "100")
			}
			go item.FinalizeWithError(nil)
			return nil
		},
	}

	reg := &mockRegistryClient{FlowRegistryDataPlane: &mocks.MockRegistryDataPlane{}}
	reg.WithConnectionFunc = func(key flowcontrol.FlowKey, fn func(conn contracts.ActiveFlowConnection) error) error {
		if key.Priority != 0 {
			return fmt.Errorf("band %d: %w", key.Priority, contracts.ErrPriorityBandNotFound)
		}
		return fn(&mockActiveFlowConnection{RegistryV: reg, FlowKeyV: key})
	}

	h := newUnitHarness(t.Context(), t, &Config{DefaultRequestTTL: time.Minute}, reg, processor)

	resumedReq := newTestRequest(flowcontrol.FlowKey{ID: "batch", Priority: originalPriority})
	resumedReq.InferencePoolNameV = resumedPool
	resumedReq.ResumedV = true
	outcome, err := h.fc.EnqueueAndWait(t.Context(), resumedReq)
	require.NoError(t, err)
	require.Equal(t, types.QueueOutcomeDispatched, outcome)

	assert.Equal(t, float64(1), inFlightResumedZero, "resumed queue size must be 1 at fallback priority 0 while queued")
	assert.False(t, inFlightResumedOrig, "resumed queue size must not emit a series at unprovisioned priority 100")

	postGauge, ok := resumedGauge(resumedPool, "0")
	require.True(t, ok)
	assert.Zero(t, postGauge, "resumed queue size must return to 0 after dispatch")
	_, orphanedGauge := resumedGauge(resumedPool, "100")
	assert.False(t, orphanedGauge)

	cnt, ok := resumedCounter(resumedPool, "0", types.QueueOutcomeDispatched.String())
	require.True(t, ok)
	assert.Equal(t, float64(1), cnt)
	_, orphanedCnt := resumedCounter(resumedPool, "100", types.QueueOutcomeDispatched.String())
	assert.False(t, orphanedCnt)

	durCnt, ok := resumedDurationCount(resumedPool, "0", types.QueueOutcomeDispatched.String())
	require.True(t, ok)
	assert.Equal(t, uint64(1), durCnt)
	_, orphanedDur := resumedDurationCount(resumedPool, "100", types.QueueOutcomeDispatched.String())
	assert.False(t, orphanedDur)

	// A fresh request must not emit any resumed metrics series.
	freshReq := newTestRequest(flowcontrol.FlowKey{ID: "batch", Priority: 0})
	freshReq.InferencePoolNameV = freshPool
	outcome, err = h.fc.EnqueueAndWait(t.Context(), freshReq)
	require.NoError(t, err)
	require.Equal(t, types.QueueOutcomeDispatched, outcome)

	_, hasFreshGauge := resumedGauge(freshPool, "0")
	_, hasFreshCounter := resumedCounter(freshPool, "0", types.QueueOutcomeDispatched.String())
	_, hasFreshDur := resumedDurationCount(freshPool, "0", types.QueueOutcomeDispatched.String())
	assert.False(t, hasFreshGauge)
	assert.False(t, hasFreshCounter)
	assert.False(t, hasFreshDur)
}

// TestFlowController_EnqueueAndWait_FallbackConnectionFailureUsesFallbackPriority verifies that a request whose
// fallback connection fails before the callback runs is still counted under priority 0.
func TestFlowController_EnqueueAndWait_FallbackConnectionFailureUsesFallbackPriority(t *testing.T) {
	t.Parallel()
	metrics.Register()

	const (
		poolName         = "fallback-conn-failure-pool"
		originalPriority = 100
	)

	registry := &mockRegistryClient{FlowRegistryDataPlane: &mocks.MockRegistryDataPlane{}}
	registry.WithConnectionFunc = func(key flowcontrol.FlowKey, _ func(conn contracts.ActiveFlowConnection) error) error {
		if key.Priority != 0 {
			return fmt.Errorf("band %d: %w", key.Priority, contracts.ErrPriorityBandNotFound)
		}
		return errors.New("fallback connection failed")
	}

	h := newUnitHarness(t.Context(), t, &Config{DefaultRequestTTL: time.Minute}, registry, &mockProcessor{})

	req := newTestRequest(flowcontrol.FlowKey{ID: "batch", Priority: originalPriority})
	req.InferencePoolNameV = poolName
	outcome, err := h.fc.EnqueueAndWait(t.Context(), req)

	require.ErrorIs(t, err, types.ErrRejected)
	assert.Equal(t, types.QueueOutcomeRejectedOther, outcome)

	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	priorities := map[string]float64{}
	for _, mf := range families {
		if mf.GetName() != "llm_d_epp_flow_control_requests_total" {
			continue
		}
		for _, m := range mf.GetMetric() {
			if !hasLabels(m, map[string]string{"inference_pool": poolName}) {
				continue
			}
			for _, lp := range m.GetLabel() {
				if lp.GetName() == "priority" {
					priorities[lp.GetValue()] += m.GetCounter().GetValue()
				}
			}
		}
	}
	assert.Equal(t, map[string]float64{"0": 1}, priorities,
		"RequestsTotal must be recorded only under fallback priority 0")
}

var rejectNonPositiveRunSeq atomic.Uint64

// TestFlowController_EnqueueAndWait_RejectsUnprovisionedNonPositivePriority verifies that
// unprovisioned negative and zero priorities fail closed instead of falling back to band 0 or
// another provisioned band, leaving no queue or resumed gauge series behind.
//
// Sequential because this test reads the process-global Prometheus registry.
func TestFlowController_EnqueueAndWait_RejectsUnprovisionedNonPositivePriority(t *testing.T) {
	metrics.Register()
	runID := rejectNonPositiveRunSeq.Add(1)

	testCases := []struct {
		name        string
		provisioned []int
		priority    int
		resumed     bool
	}{
		{
			name:        "negative_priority_only_band_zero",
			provisioned: []int{0},
			priority:    -1,
		},
		{
			name:        "negative_priority_other_negative_band_exists",
			provisioned: []int{100, 0, -1},
			priority:    -10,
		},
		{
			name:        "resumed_negative_priority_unprovisioned",
			provisioned: []int{0},
			priority:    -5,
			resumed:     true,
		},
		{
			name:        "zero_priority_band_missing",
			provisioned: []int{100},
			priority:    0,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			poolName := fmt.Sprintf("reject-nonpositive-pool-%d-%s", runID, tc.name)
			flowID := "flow-" + tc.name
			priorityStr := strconv.Itoa(tc.priority)

			var (
				attemptedPriorities []int
				submitCalls         atomic.Int32
			)
			processor := &mockProcessor{
				SubmitFunc: func(item *internal.FlowItem) error {
					submitCalls.Add(1)
					go item.FinalizeWithError(nil)
					return nil
				},
			}

			reg := &mockRegistryClient{
				FlowRegistryDataPlane: &mocks.MockRegistryDataPlane{
					AllOrderedPriorityLevelsFunc: func() []int { return tc.provisioned },
				},
			}
			reg.WithConnectionFunc = func(key flowcontrol.FlowKey, fn func(conn contracts.ActiveFlowConnection) error) error {
				attemptedPriorities = append(attemptedPriorities, key.Priority)
				if !slices.Contains(tc.provisioned, key.Priority) {
					return fmt.Errorf("band %d: %w", key.Priority, contracts.ErrPriorityBandNotFound)
				}
				return fn(&mockActiveFlowConnection{RegistryV: reg, FlowKeyV: key})
			}

			h := newUnitHarness(t.Context(), t, &Config{DefaultRequestTTL: time.Minute}, reg, processor)

			req := newTestRequest(flowcontrol.FlowKey{ID: flowID, Priority: tc.priority})
			req.InferencePoolNameV = poolName
			req.ResumedV = tc.resumed

			outcome, err := h.fc.EnqueueAndWait(t.Context(), req)

			require.Error(t, err)
			assert.ErrorIs(t, err, types.ErrRejected)
			assert.ErrorIs(t, err, contracts.ErrPriorityBandNotFound)
			assert.Equal(t, types.QueueOutcomeRejectedOther, outcome)
			assert.Equal(t, []int{tc.priority}, attemptedPriorities,
				"unprovisioned non-positive priority must not retry on band 0 or another band")
			assert.Zero(t, submitCalls.Load(), "rejected request must not be submitted to processor")

			families, gatherErr := ctrlmetrics.Registry.Gather()
			require.NoError(t, gatherErr)

			queueSizeSeries := 0
			queueBytesSeries := 0
			resumedQueueSizeSeries := 0
			resumedDurationSeries := 0
			requestsTotal := map[string]float64{}
			resumedRequestsTotal := map[string]float64{}

			for _, mf := range families {
				for _, m := range mf.GetMetric() {
					if !hasLabels(m, map[string]string{"inference_pool": poolName}) {
						continue
					}
					switch mf.GetName() {
					case "llm_d_epp_flow_control_queue_size":
						queueSizeSeries++
					case "llm_d_epp_flow_control_queue_bytes":
						queueBytesSeries++
					case "llm_d_epp_flow_control_resumed_queue_size":
						resumedQueueSizeSeries++
					case "llm_d_epp_flow_control_resumed_request_queue_duration_seconds":
						resumedDurationSeries++
					case "llm_d_epp_flow_control_requests_total":
						if hasLabels(m, map[string]string{"outcome": types.QueueOutcomeRejectedOther.String()}) {
							for _, lp := range m.GetLabel() {
								if lp.GetName() == "priority" {
									requestsTotal[lp.GetValue()] += m.GetCounter().GetValue()
								}
							}
						} else {
							requestsTotal["unexpected_outcome"] += m.GetCounter().GetValue()
						}
					case "llm_d_epp_flow_control_resumed_requests_total":
						if hasLabels(m, map[string]string{"outcome": types.QueueOutcomeRejectedOther.String()}) {
							for _, lp := range m.GetLabel() {
								if lp.GetName() == "priority" {
									resumedRequestsTotal[lp.GetValue()] += m.GetCounter().GetValue()
								}
							}
						} else {
							resumedRequestsTotal["unexpected_outcome"] += m.GetCounter().GetValue()
						}
					}
				}
			}

			assert.Zero(t, queueSizeSeries, "rejected request must not emit queue_size series")
			assert.Zero(t, queueBytesSeries, "rejected request must not emit queue_bytes series")
			assert.Zero(t, resumedQueueSizeSeries, "rejected request must not emit resumed_queue_size series")
			assert.Zero(t, resumedDurationSeries, "rejected request must not emit resumed duration series")
			assert.Equal(t, map[string]float64{priorityStr: 1}, requestsTotal,
				"requests_total must record only the original priority under RejectedOther")
			if tc.resumed {
				assert.Equal(t, map[string]float64{priorityStr: 1}, resumedRequestsTotal,
					"resumed_requests_total must record only the original priority under RejectedOther")
			} else {
				assert.Empty(t, resumedRequestsTotal,
					"non-resumed request must not emit resumed_requests_total series")
			}
		})
	}
}

func TestFlowController_EnqueueAndWait_CountsDispatchingUntilReleased(t *testing.T) {
	t.Parallel()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	processor := &mockProcessor{
		SubmitFunc: func(item *internal.FlowItem) error {
			go item.FinalizeWithError(nil)
			return nil
		},
	}
	registry := &mockRegistryClient{FlowRegistryDataPlane: &mocks.MockRegistryDataPlane{}}
	h := newUnitHarness(ctx, t, &Config{DefaultRequestTTL: time.Minute}, registry, processor)
	h.fc.dispatching = crossreplica.NewDispatching()

	req := newTestRequest(flowcontrol.FlowKey{ID: "chat", Priority: 60})
	outcome, err := h.fc.EnqueueAndWait(ctx, req)
	require.NoError(t, err)
	require.Equal(t, types.QueueOutcomeDispatched, outcome)
	assert.Equal(t, uint64(1), h.fc.dispatching.Count(60), "a dispatched request is band demand until it is placed")

	h.fc.ReleaseDispatchReservation(req.ID())
	assert.Zero(t, h.fc.dispatching.Count(60))
}

// TestFlowController_EnqueueAndWait_QueueDurationCarriesTraceExemplar checks that the queue duration exemplar links
// to the trace of the request passed to EnqueueAndWait, although the item is finalized on another goroutine.
func TestFlowController_EnqueueAndWait_QueueDurationCarriesTraceExemplar(t *testing.T) {
	t.Parallel()
	metrics.Register()

	tp := sdktrace.NewTracerProvider(sdktrace.WithSampler(sdktrace.AlwaysSample()))
	t.Cleanup(func() { require.NoError(t, tp.Shutdown(context.Background())) })
	recordingCtx, span := tp.Tracer("queue-exemplar-test").Start(context.Background(), "request")
	// The span must outlive the parallel subtests, which run after this function returns.
	t.Cleanup(func() { span.End() })

	callerSpan := func(flags trace.TraceFlags) context.Context {
		return trace.ContextWithSpanContext(context.Background(), trace.NewSpanContext(trace.SpanContextConfig{
			TraceID:    trace.TraceID{1},
			SpanID:     trace.SpanID{1},
			TraceFlags: flags,
		}))
	}

	testCases := []struct {
		name string
		ctx  context.Context
		// wantLabels is nil when no exemplar is expected.
		wantLabels map[string]string
	}{
		{
			name: "recording span",
			ctx:  recordingCtx,
			wantLabels: map[string]string{
				"trace_id": span.SpanContext().TraceID().String(),
				"span_id":  span.SpanContext().SpanID().String(),
			},
		},
		{
			name:       "sampled caller span",
			ctx:        callerSpan(trace.FlagsSampled),
			wantLabels: map[string]string{"trace_id": trace.TraceID{1}.String()},
		},
		{
			name: "unsampled caller span",
			ctx:  callerSpan(0),
		},
		{
			name: "no span",
			ctx:  context.Background(),
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			processor := &mockProcessor{
				SubmitFunc: func(item *internal.FlowItem) error {
					go item.FinalizeWithError(nil)
					return nil
				},
			}
			h := newUnitHarness(t.Context(), t, &Config{DefaultRequestTTL: time.Minute}, nil, processor)

			// A flow ID per case keeps each case on its own series.
			flowID := "queue-exemplar/" + tc.name
			outcome, err := h.fc.EnqueueAndWait(tc.ctx, newTestRequest(flowcontrol.FlowKey{ID: flowID, Priority: 100}))
			require.NoError(t, err)
			require.Equal(t, types.QueueOutcomeDispatched, outcome)

			hist := queueDurationHistogram(t, flowID)
			require.Equal(t, uint64(1), hist.GetSampleCount())
			var exemplars []map[string]string
			for _, bucket := range hist.GetBucket() {
				if bucket.GetExemplar() == nil {
					continue
				}
				labels := map[string]string{}
				for _, lp := range bucket.GetExemplar().GetLabel() {
					labels[lp.GetName()] = lp.GetValue()
				}
				exemplars = append(exemplars, labels)
			}
			if tc.wantLabels == nil {
				require.Empty(t, exemplars)
				return
			}
			require.Equal(t, []map[string]string{tc.wantLabels}, exemplars)
		})
	}
}

// queueDurationHistogram returns the flow control queue duration series recorded for a flow ID.
func queueDurationHistogram(t *testing.T, flowID string) *dto.Histogram {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, mf := range families {
		if mf.GetName() != "llm_d_epp_flow_control_request_queue_duration_seconds" {
			continue
		}
		for _, m := range mf.GetMetric() {
			for _, lp := range m.GetLabel() {
				if lp.GetName() == "fairness_id" && lp.GetValue() == flowID {
					return m.GetHistogram()
				}
			}
		}
	}
	require.FailNow(t, "no queue duration series recorded", "fairness_id %q", flowID)
	return nil
}

func hasLabels(m *dto.Metric, want map[string]string) bool {
	matched := 0
	for _, lp := range m.GetLabel() {
		if v, ok := want[lp.GetName()]; ok && lp.GetValue() == v {
			matched++
		}
	}
	return matched == len(want)
}

// setRecordingSyncer reports each published state key and ID, and answers Get with the live local value alone, as
// a syncer with no peers does. Only TypedName, Set and Get are implemented.
type setRecordingSyncer struct {
	datalayer.CrossReplicaSyncer
	sets chan string
}

func (s *setRecordingSyncer) TypedName() plugin.TypedName {
	return plugin.TypedName{Type: "set-recording-syncer", Name: "set-recording-syncer"}
}

func (s *setRecordingSyncer) Set(_ context.Context, spec datalayer.CrossReplicaSpec, id string) error {
	select {
	case s.sets <- string(spec.StateKey) + ":" + id:
	default:
	}
	return nil
}

func (s *setRecordingSyncer) Get(_ context.Context, spec datalayer.CrossReplicaSpec, id string) (any, bool, error) {
	return spec.Read(id), true, nil
}

func TestNewFlowController_PublishesBandDemandWithCrossReplicaSyncer(t *testing.T) {
	t.Parallel()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	registry := &mockRegistryClient{FlowRegistryDataPlane: &mocks.MockRegistryDataPlane{
		AllOrderedPriorityLevelsFunc: func() []int { return []int{5} },
	}}
	syncer := &setRecordingSyncer{sets: make(chan string, 1)}
	NewFlowController(ctx, "test-pool", &Config{DefaultRequestTTL: time.Minute}, Deps{
		Registry:            registry,
		SaturationDetector:  &mockSaturationDetector{},
		EndpointCandidates:  &mocks.MockEndpointCandidates{},
		UsageLimitPolicy:    usagelimits.DefaultPolicy(),
		BandSelectionPolicy: bandselection.DefaultPolicy(),
		ProcessorFactory:    (&mockProcessorFactory{processor: &mockProcessor{}}).new,
		CrossReplica:        CrossReplicaConfig{Syncer: syncer, SyncInterval: time.Millisecond, Scope: "test-ns/test-pool"},
	})

	select {
	case key := <-syncer.sets:
		assert.Equal(t, "flowcontrol-priorityband-demand:test-ns/test-pool:5", key)
	case <-time.After(time.Second):
		t.Fatal("band demand was not published")
	}
}

func TestNewFlowController_DeferCrossReplicaStart(t *testing.T) {
	t.Parallel()

	newDeps := func(clk clock.WithTicker, syncer datalayer.CrossReplicaSyncer) Deps {
		registry := &mockRegistryClient{FlowRegistryDataPlane: &mocks.MockRegistryDataPlane{
			AllOrderedPriorityLevelsFunc: func() []int { return []int{5} },
		}}
		deps := Deps{
			Registry:               registry,
			SaturationDetector:     &mockSaturationDetector{},
			EndpointCandidates:     &mocks.MockEndpointCandidates{},
			UsageLimitPolicy:       usagelimits.DefaultPolicy(),
			BandSelectionPolicy:    bandselection.DefaultPolicy(),
			Clock:                  clk,
			ProcessorFactory:       (&mockProcessorFactory{processor: &mockProcessor{}}).new,
			DeferCrossReplicaStart: true,
		}
		if syncer != nil {
			deps.CrossReplica = CrossReplicaConfig{
				Syncer:       syncer,
				SyncInterval: 10 * time.Millisecond,
				Scope:        "test-ns/test-pool",
			}
		}
		return deps
	}

	t.Run("starts_only_after_call", func(t *testing.T) {
		t.Parallel()
		ctx, cancel := context.WithCancel(t.Context())
		t.Cleanup(cancel)

		clk := testclock.NewFakeClock(time.Now())
		syncer := &setRecordingSyncer{sets: make(chan string, 2)}
		fc := NewFlowController(ctx, "test-pool", &Config{DefaultRequestTTL: time.Minute}, newDeps(clk, syncer))

		require.Never(t, clk.HasWaiters, 50*time.Millisecond, time.Millisecond,
			"publisher must not register a ticker before StartCrossReplicaPublisher")
		clk.Step(20 * time.Millisecond)
		select {
		case key := <-syncer.sets:
			t.Fatalf("unexpected publish before StartCrossReplicaPublisher: %s", key)
		default:
		}

		fc.StartCrossReplicaPublisher()
		require.Eventually(t, clk.HasWaiters, time.Second, time.Millisecond)
		fc.StartCrossReplicaPublisher()

		clk.Step(10 * time.Millisecond)
		select {
		case key := <-syncer.sets:
			assert.Equal(t, "flowcontrol-priorityband-demand:test-ns/test-pool:5", key)
		case <-time.After(time.Second):
			t.Fatal("band demand was not published after StartCrossReplicaPublisher")
		}
	})

	t.Run("canceled_context_skips_start", func(t *testing.T) {
		t.Parallel()
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		clk := testclock.NewFakeClock(time.Now())
		syncer := &setRecordingSyncer{sets: make(chan string, 1)}
		fc := NewFlowController(ctx, "test-pool", &Config{DefaultRequestTTL: time.Minute}, newDeps(clk, syncer))
		fc.StartCrossReplicaPublisher()
		require.Never(t, clk.HasWaiters, 20*time.Millisecond, time.Millisecond)
	})

	t.Run("disabled_is_noop", func(t *testing.T) {
		t.Parallel()
		clk := testclock.NewFakeClock(time.Now())
		fc := NewFlowController(t.Context(), "test-pool", &Config{DefaultRequestTTL: time.Minute}, newDeps(clk, nil))
		fc.StartCrossReplicaPublisher()
		require.Never(t, clk.HasWaiters, 20*time.Millisecond, time.Millisecond)
	})
}

// peerDemandRecordingPolicy is a usage limit policy that reads peer demand.
type peerDemandRecordingPolicy struct {
	flowcontrol.UsageLimitPolicy
	got chan flowcontrol.PeerDemand
}

func (p *peerDemandRecordingPolicy) SetPeerDemand(d flowcontrol.PeerDemand) { p.got <- d }

func TestNewFlowController_GivesPeerDemandToAConsumingPolicy(t *testing.T) {
	t.Parallel()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	registry := &mockRegistryClient{FlowRegistryDataPlane: &mocks.MockRegistryDataPlane{
		AllOrderedPriorityLevelsFunc: func() []int { return []int{5} },
	}}
	policy := &peerDemandRecordingPolicy{UsageLimitPolicy: usagelimits.DefaultPolicy(), got: make(chan flowcontrol.PeerDemand, 1)}
	NewFlowController(ctx, "test-pool", &Config{DefaultRequestTTL: time.Minute}, Deps{
		Registry:            registry,
		SaturationDetector:  &mockSaturationDetector{},
		EndpointCandidates:  &mocks.MockEndpointCandidates{},
		UsageLimitPolicy:    policy,
		BandSelectionPolicy: bandselection.DefaultPolicy(),
		ProcessorFactory:    (&mockProcessorFactory{processor: &mockProcessor{}}).new,
		CrossReplica: CrossReplicaConfig{
			Syncer:       &setRecordingSyncer{sets: make(chan string, 1)},
			SyncInterval: time.Millisecond,
		},
	})

	var peers flowcontrol.PeerDemand
	select {
	case peers = <-policy.got:
	case <-time.After(time.Second):
		t.Fatal("the policy was not given peer demand")
	}
	require.Eventually(t, func() bool {
		queued, ok := peers.QueuedRequests(5)
		return ok && queued == 0
	}, time.Second, time.Millisecond, "the publisher refreshes the view")
}

// peerDemandRecordingDetector is a saturation detector that reads peer demand.
type peerDemandRecordingDetector struct {
	flowcontrol.SaturationDetector
	got chan flowcontrol.PeerDemand
}

func (d *peerDemandRecordingDetector) SetPeerDemand(p flowcontrol.PeerDemand) { d.got <- p }

func (d *peerDemandRecordingDetector) TypedName() plugin.TypedName {
	return plugin.TypedName{Type: "recording-detector", Name: "recording-detector"}
}

func TestNewFlowController_GivesPeerDemandToAConsumingDetector(t *testing.T) {
	t.Parallel()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	detector := &peerDemandRecordingDetector{SaturationDetector: &mockSaturationDetector{}, got: make(chan flowcontrol.PeerDemand, 1)}
	policy := &peerDemandRecordingPolicy{UsageLimitPolicy: usagelimits.DefaultPolicy(), got: make(chan flowcontrol.PeerDemand, 1)}
	NewFlowController(ctx, "test-pool", &Config{DefaultRequestTTL: time.Minute}, Deps{
		Registry:            &mockRegistryClient{FlowRegistryDataPlane: &mocks.MockRegistryDataPlane{}},
		SaturationDetector:  detector,
		EndpointCandidates:  &mocks.MockEndpointCandidates{},
		UsageLimitPolicy:    policy,
		BandSelectionPolicy: bandselection.DefaultPolicy(),
		ProcessorFactory:    (&mockProcessorFactory{processor: &mockProcessor{}}).new,
		CrossReplica: CrossReplicaConfig{
			Syncer:       &setRecordingSyncer{sets: make(chan string, 1)},
			SyncInterval: time.Millisecond,
		},
	})

	var fromDetector, fromPolicy flowcontrol.PeerDemand
	select {
	case fromDetector = <-detector.got:
	case <-time.After(time.Second):
		t.Fatal("the detector was not given peer demand")
	}
	select {
	case fromPolicy = <-policy.got:
	case <-time.After(time.Second):
		t.Fatal("the policy was not given peer demand")
	}
	require.Same(t, fromPolicy, fromDetector, "the policy and the detector read one view")
}

func TestNewFlowController_NoPeerDemandWithoutCrossReplica(t *testing.T) {
	t.Parallel()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	detector := &peerDemandRecordingDetector{SaturationDetector: &mockSaturationDetector{}, got: make(chan flowcontrol.PeerDemand, 1)}
	policy := &peerDemandRecordingPolicy{UsageLimitPolicy: usagelimits.DefaultPolicy(), got: make(chan flowcontrol.PeerDemand, 1)}
	NewFlowController(ctx, "test-pool", &Config{DefaultRequestTTL: time.Minute}, Deps{
		Registry:            &mockRegistryClient{FlowRegistryDataPlane: &mocks.MockRegistryDataPlane{}},
		SaturationDetector:  detector,
		EndpointCandidates:  &mocks.MockEndpointCandidates{},
		UsageLimitPolicy:    policy,
		BandSelectionPolicy: bandselection.DefaultPolicy(),
		ProcessorFactory:    (&mockProcessorFactory{processor: &mockProcessor{}}).new,
	})

	select {
	case <-policy.got:
		t.Fatal("the policy was given peer demand without a syncer")
	case <-detector.got:
		t.Fatal("the detector was given peer demand without a syncer")
	case <-time.After(50 * time.Millisecond):
	}
}

func TestEnqueueAndWait_ReleasesRequestBodyOnControllerShutdownRace(t *testing.T) {
	t.Parallel()

	parentCtx, cancelParent := context.WithCancel(context.Background())
	defer cancelParent()

	// Simulate Submit succeeding right as the controller shuts down, without the processor draining the item.
	processor := &mockProcessor{
		SubmitFunc: func(_ *internal.FlowItem) error {
			cancelParent()
			return nil
		},
	}
	h := newUnitHarness(parentCtx, t, &Config{DefaultRequestTTL: time.Minute}, nil, processor)

	var refs atomic.Int32
	reqCtx := fwkrequest.WithRequestBodyRetention(context.Background(), func() func() {
		refs.Add(1)
		return sync.OnceFunc(func() { refs.Add(-1) })
	})

	outcome, err := h.fc.EnqueueAndWait(reqCtx, newTestRequest(flowcontrol.FlowKey{ID: "shutdown-race", Priority: 100}))
	require.ErrorIs(t, err, types.ErrFlowControllerNotRunning)
	require.Equal(t, types.QueueOutcomeRejectedOther, outcome)
	require.Zero(t, refs.Load(), "controller shutdown must release the item's request body reservation")
}

func TestFlowController_EnqueueAndWaitWithPriority(t *testing.T) {
	t.Parallel()

	t.Run("provisioned_positive_band", func(t *testing.T) {
		t.Parallel()
		var attempted []int
		registry := &mockRegistryClient{FlowRegistryDataPlane: &mocks.MockRegistryDataPlane{}}
		registry.WithConnectionFunc = func(key flowcontrol.FlowKey, fn func(conn contracts.ActiveFlowConnection) error) error {
			attempted = append(attempted, key.Priority)
			if key.Priority != 10 {
				return fmt.Errorf("band %d: %w", key.Priority, contracts.ErrPriorityBandNotFound)
			}
			return fn(&mockActiveFlowConnection{RegistryV: registry, FlowKeyV: key})
		}
		processor := &mockProcessor{
			SubmitFunc: func(item *internal.FlowItem) error {
				go item.FinalizeWithError(nil)
				return nil
			},
		}
		h := newUnitHarness(t.Context(), t, &Config{DefaultRequestTTL: time.Minute}, registry, processor)

		outcome, servedPriority, err := h.fc.EnqueueAndWaitWithPriority(t.Context(), newTestRequest(flowcontrol.FlowKey{ID: "flow", Priority: 10}))
		require.NoError(t, err)
		assert.Equal(t, types.QueueOutcomeDispatched, outcome)
		assert.Equal(t, 10, servedPriority)
		assert.Equal(t, []int{10}, attempted)
	})

	t.Run("provisioned_zero_band", func(t *testing.T) {
		t.Parallel()
		var attempted []int
		registry := &mockRegistryClient{FlowRegistryDataPlane: &mocks.MockRegistryDataPlane{}}
		registry.WithConnectionFunc = func(key flowcontrol.FlowKey, fn func(conn contracts.ActiveFlowConnection) error) error {
			attempted = append(attempted, key.Priority)
			return fn(&mockActiveFlowConnection{RegistryV: registry, FlowKeyV: key})
		}
		processor := &mockProcessor{
			SubmitFunc: func(item *internal.FlowItem) error {
				go item.FinalizeWithError(nil)
				return nil
			},
		}
		h := newUnitHarness(t.Context(), t, &Config{DefaultRequestTTL: time.Minute}, registry, processor)

		outcome, servedPriority, err := h.fc.EnqueueAndWaitWithPriority(t.Context(), newTestRequest(flowcontrol.FlowKey{ID: "flow", Priority: 0}))
		require.NoError(t, err)
		assert.Equal(t, types.QueueOutcomeDispatched, outcome)
		assert.Zero(t, servedPriority)
		assert.Equal(t, []int{0}, attempted)
	})

	t.Run("fallback_positive_to_zero", func(t *testing.T) {
		t.Parallel()
		var attempted []int
		registry := &mockRegistryClient{FlowRegistryDataPlane: &mocks.MockRegistryDataPlane{}}
		registry.WithConnectionFunc = func(key flowcontrol.FlowKey, fn func(conn contracts.ActiveFlowConnection) error) error {
			attempted = append(attempted, key.Priority)
			if key.Priority != 0 {
				return fmt.Errorf("band %d: %w", key.Priority, contracts.ErrPriorityBandNotFound)
			}
			return fn(&mockActiveFlowConnection{RegistryV: registry, FlowKeyV: key})
		}
		processor := &mockProcessor{
			SubmitFunc: func(item *internal.FlowItem) error {
				go item.FinalizeWithError(nil)
				return nil
			},
		}
		h := newUnitHarness(t.Context(), t, &Config{DefaultRequestTTL: time.Minute}, registry, processor)

		outcome, servedPriority, err := h.fc.EnqueueAndWaitWithPriority(t.Context(), newTestRequest(flowcontrol.FlowKey{ID: "flow", Priority: 10}))
		require.NoError(t, err)
		assert.Equal(t, types.QueueOutcomeDispatched, outcome)
		assert.Zero(t, servedPriority)
		assert.Equal(t, []int{10, 0}, attempted)
	})

	t.Run("unprovisioned_negative_rejected", func(t *testing.T) {
		t.Parallel()
		var attempted []int
		registry := &mockRegistryClient{FlowRegistryDataPlane: &mocks.MockRegistryDataPlane{}}
		registry.WithConnectionFunc = func(key flowcontrol.FlowKey, fn func(conn contracts.ActiveFlowConnection) error) error {
			attempted = append(attempted, key.Priority)
			if key.Priority != 0 {
				return fmt.Errorf("band %d: %w", key.Priority, contracts.ErrPriorityBandNotFound)
			}
			return fn(&mockActiveFlowConnection{RegistryV: registry, FlowKeyV: key})
		}
		var submitCalls atomic.Int32
		processor := &mockProcessor{
			SubmitFunc: func(item *internal.FlowItem) error {
				submitCalls.Add(1)
				go item.FinalizeWithError(nil)
				return nil
			},
		}
		h := newUnitHarness(t.Context(), t, &Config{DefaultRequestTTL: time.Minute}, registry, processor)

		outcome, servedPriority, err := h.fc.EnqueueAndWaitWithPriority(t.Context(), newTestRequest(flowcontrol.FlowKey{ID: "flow", Priority: -5}))
		require.ErrorIs(t, err, types.ErrRejected)
		assert.Equal(t, types.QueueOutcomeRejectedOther, outcome)
		assert.Zero(t, servedPriority)
		assert.Equal(t, []int{-5}, attempted)
		assert.Zero(t, submitCalls.Load())
	})

	t.Run("fallback_connection_failure_not_dispatch", func(t *testing.T) {
		t.Parallel()
		var attempted []int
		registry := &mockRegistryClient{FlowRegistryDataPlane: &mocks.MockRegistryDataPlane{}}
		registry.WithConnectionFunc = func(key flowcontrol.FlowKey, _ func(conn contracts.ActiveFlowConnection) error) error {
			attempted = append(attempted, key.Priority)
			if key.Priority != 0 {
				return fmt.Errorf("band %d: %w", key.Priority, contracts.ErrPriorityBandNotFound)
			}
			return errors.New("fallback connection failed")
		}
		h := newUnitHarness(t.Context(), t, &Config{DefaultRequestTTL: time.Minute}, registry, &mockProcessor{})

		outcome, servedPriority, err := h.fc.EnqueueAndWaitWithPriority(t.Context(), newTestRequest(flowcontrol.FlowKey{ID: "flow", Priority: 10}))
		require.ErrorIs(t, err, types.ErrRejected)
		assert.Equal(t, types.QueueOutcomeRejectedOther, outcome)
		assert.Zero(t, servedPriority)
		assert.Equal(t, []int{10, 0}, attempted)
	})

	t.Run("fallback_cancelled_while_queued_not_dispatch", func(t *testing.T) {
		t.Parallel()
		registry := &mockRegistryClient{FlowRegistryDataPlane: &mocks.MockRegistryDataPlane{}}
		registry.WithConnectionFunc = func(key flowcontrol.FlowKey, fn func(conn contracts.ActiveFlowConnection) error) error {
			if key.Priority != 0 {
				return fmt.Errorf("band %d: %w", key.Priority, contracts.ErrPriorityBandNotFound)
			}
			return fn(&mockActiveFlowConnection{RegistryV: registry, FlowKeyV: key})
		}
		reqCtx, reqCancel := context.WithCancel(t.Context())
		defer reqCancel()
		processor := &mockProcessor{
			SubmitFunc: func(item *internal.FlowItem) error {
				item.SetHandle(&fwkfcmocks.MockQueueItemHandle{})
				reqCancel()
				return nil
			},
		}
		h := newUnitHarness(t.Context(), t, &Config{DefaultRequestTTL: time.Minute}, registry, processor)

		outcome, servedPriority, err := h.fc.EnqueueAndWaitWithPriority(reqCtx, newTestRequest(flowcontrol.FlowKey{ID: "flow", Priority: 10}))
		require.ErrorIs(t, err, types.ErrEvicted)
		require.ErrorIs(t, err, types.ErrContextCancelled)
		assert.Equal(t, types.QueueOutcomeEvictedContextCancelled, outcome)
		assert.Zero(t, servedPriority)
	})

	t.Run("provisioned_positive_rejected_returns_zero_priority", func(t *testing.T) {
		t.Parallel()
		registry := &mockRegistryClient{FlowRegistryDataPlane: &mocks.MockRegistryDataPlane{}}
		registry.WithConnectionFunc = func(key flowcontrol.FlowKey, fn func(conn contracts.ActiveFlowConnection) error) error {
			return fn(&mockActiveFlowConnection{RegistryV: registry, FlowKeyV: key})
		}
		processor := &mockProcessor{
			SubmitFunc: func(item *internal.FlowItem) error {
				go item.FinalizeWithError(fmt.Errorf("%w: %w", types.ErrRejected, types.ErrQueueAtCapacity))
				return nil
			},
		}
		h := newUnitHarness(t.Context(), t, &Config{DefaultRequestTTL: time.Minute}, registry, processor)

		outcome, servedPriority, err := h.fc.EnqueueAndWaitWithPriority(t.Context(), newTestRequest(flowcontrol.FlowKey{ID: "flow", Priority: 10}))
		require.ErrorIs(t, err, types.ErrRejected)
		require.ErrorIs(t, err, types.ErrQueueAtCapacity)
		assert.Equal(t, types.QueueOutcomeRejectedCapacity, outcome)
		assert.Zero(t, servedPriority)
	})
}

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

package internal

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"sort"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"
	testclock "k8s.io/utils/clock/testing"
	"sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/log/zap"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/bandselection"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/bandselection/crossbandfairness"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/composite"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/utilization"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/usagelimits"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const (
	testTTL = 1 * time.Minute
	// testNoEndpointTTL matches testTTL so that harness defaults leave the two regimes indistinguishable; tests that
	// exercise the split set processor.noEndpointRequestTTL explicitly.
	testNoEndpointTTL = 1 * time.Minute
	testShortTTL      = 20 * time.Millisecond
	testCleanupTick   = 10 * time.Millisecond
	testWaitTimeout   = 1 * time.Second
)

var testFlow = flowcontrol.FlowKey{ID: "flow-a", Priority: 10}

// TestMain sets up the logger for all tests in the package.
func TestMain(m *testing.M) {
	log.SetLogger(zap.New(zap.WriteTo(os.Stderr), zap.UseDevMode(true)))
	os.Exit(m.Run())
}

type mockSaturationDetector struct {
	flowcontrol.SaturationDetector
	SaturationFunc                  func(ctx context.Context, candidatePods []fwkdl.Endpoint) float64
	ReserveDispatchFunc             func(requestID string) bool
	ReleaseDispatchFunc             func(requestID string) bool
	ReservationsBoundSaturationFunc func() bool
	RequiredStagesV                 []string
}

func (m *mockSaturationDetector) Saturation(ctx context.Context, candidatePods []fwkdl.Endpoint) float64 {
	if m.SaturationFunc != nil {
		return m.SaturationFunc(ctx, candidatePods)
	}
	return 0.0
}

func (m *mockSaturationDetector) ReserveDispatch(requestID string) bool {
	if m.ReserveDispatchFunc != nil {
		return m.ReserveDispatchFunc(requestID)
	}
	return false
}

func (m *mockSaturationDetector) ReleaseDispatch(requestID string) bool {
	if m.ReleaseDispatchFunc != nil {
		return m.ReleaseDispatchFunc(requestID)
	}
	return false
}

func (m *mockSaturationDetector) ReservationsBoundSaturation() bool {
	if m.ReservationsBoundSaturationFunc != nil {
		return m.ReservationsBoundSaturationFunc()
	}
	return false
}

func (m *mockSaturationDetector) RequiredStages() []string { return m.RequiredStagesV }

// testHarness provides a unified, mock-based testing environment for the Processor. It centralizes all mock state
// and provides helper methods for setting up tests and managing the processor's lifecycle.
type testHarness struct {
	t testing.TB
	*mocks.MockRegistryDataPlane

	// Concurrency and Lifecycle
	ctx         context.Context
	cancel      context.CancelFunc
	wg          sync.WaitGroup
	startSignal chan struct{}

	// Core components under test
	processor          *Processor
	clock              *testclock.FakeClock
	logger             logr.Logger
	saturationDetector *mockSaturationDetector
	endpointCandidates *mocks.MockEndpointCandidates

	// --- Centralized Mock State ---
	// The harness's mutex protects the single source of truth for all mock state.
	mu            sync.Mutex
	queues        map[flowcontrol.FlowKey]*mocks.MockManagedQueue
	priorityFlows map[int][]flowcontrol.FlowKey // Key: `priority`

	// Customizable policy logic for tests to override.
	fairnessPolicyPick func(context.Context, flowcontrol.PriorityBandAccessor) (flowcontrol.FlowQueueAccessor, error)
}

type harnessOption func(*harnessConfig)

type harnessConfig struct {
	saturationDetector            flowcontrol.SaturationDetector
	requiredStages                []string
	starvationProtectionThreshold time.Duration
}

func withStarvationProtectionThreshold(d time.Duration) harnessOption {
	return func(c *harnessConfig) {
		c.starvationProtectionThreshold = d
	}
}

// withRequiredStages makes the harness detector declare stages through flowcontrol.RequiredStagesDetector.
func withRequiredStages(stages ...string) harnessOption {
	return func(c *harnessConfig) {
		c.requiredStages = stages
	}
}

func withSaturationDetector(sd flowcontrol.SaturationDetector) harnessOption {
	return func(c *harnessConfig) {
		c.saturationDetector = sd
	}
}

// newTestHarness creates and wires up a complete testing harness.
func newTestHarness(t testing.TB, expiryCleanupInterval time.Duration, opts ...harnessOption) *testHarness {
	t.Helper()
	var cfg harnessConfig
	for _, opt := range opts {
		opt(&cfg)
	}

	h := &testHarness{
		t:                     t,
		MockRegistryDataPlane: &mocks.MockRegistryDataPlane{},
		clock:                 testclock.NewFakeClock(time.Now()),
		logger:                logr.Discard(),
		saturationDetector:    &mockSaturationDetector{RequiredStagesV: cfg.requiredStages},
		endpointCandidates:    &mocks.MockEndpointCandidates{Candidates: []fwkdl.Endpoint{fwkdl.NewEndpoint(nil, nil)}},
		startSignal:           make(chan struct{}),
		queues:                make(map[flowcontrol.FlowKey]*mocks.MockManagedQueue),
		priorityFlows:         make(map[int][]flowcontrol.FlowKey),
	}
	h.ctx, h.cancel = context.WithCancel(context.Background())

	// Wire up the harness to provide the mock implementations for the processor's dependencies.
	h.ManagedQueueFunc = h.managedQueue
	h.AllOrderedPriorityLevelsFunc = h.allOrderedPriorityLevels
	h.PriorityBandAccessorFunc = h.priorityBandAccessor
	h.FairnessPolicyFunc = h.fairnessPolicy

	// Provide a default capacity snapshot that is effectively infinite but still
	// reports real queue occupancy, so syncBusy can distinguish idle from queued.
	h.CapacitySnapshotFunc = func(priority int) (contracts.CapacitySnapshot, error) {
		h.mu.Lock()
		var bandLen, globalLen uint64
		for key, q := range h.queues {
			n := uint64(q.Len()) //#nosec G115 -- test queue length is small
			globalLen += n
			if key.Priority == priority {
				bandLen += n
			}
		}
		h.mu.Unlock()
		return contracts.CapacitySnapshot{
			Global: contracts.CapacityDimension{CapacityBytes: 1e9, Len: globalLen},
			Band:   contracts.CapacityDimension{CapacityBytes: 1e9, Len: bandLen},
		}, nil
	}

	sd := flowcontrol.SaturationDetector(h.saturationDetector)
	if cfg.saturationDetector != nil {
		sd = cfg.saturationDetector
	}

	h.processor = NewProcessor(
		h.ctx,
		"test-pool",
		h,
		nil,
		sd,
		h.endpointCandidates,
		usagelimits.DefaultPolicy(),
		bandselection.DefaultPolicy(),
		h.clock,
		testNoEndpointTTL,
		expiryCleanupInterval,
		cfg.starvationProtectionThreshold,
		100,
		h.logger,
		nil)
	require.NotNil(t, h.processor, "NewProcessor should not return nil")

	t.Cleanup(func() { h.Stop() })

	return h
}

// --- Test Lifecycle and Helpers ---

// Start prepares the processor to run in a background goroutine but pauses it until Go() is called.
func (h *testHarness) Start() {
	h.t.Helper()
	h.ctx, h.cancel = context.WithCancel(context.Background())
	h.wg.Go(func() {
		<-h.startSignal // Wait for the signal to begin execution.
		h.processor.Run(h.ctx)
	})
}

// Go unpauses the processor's main Run loop.
func (h *testHarness) Go() {
	h.t.Helper()
	close(h.startSignal)
}

// Stop gracefully shuts down the processor and waits for it to terminate.
func (h *testHarness) Stop() {
	h.t.Helper()
	if h.cancel != nil {
		h.cancel()
	}
	h.wg.Wait()
}

// waitForFinalization blocks until an item is finalized or a timeout is reached.
func (h *testHarness) waitForFinalization(item *FlowItem) (types.QueueOutcome, error) {
	h.t.Helper()
	select {
	case finalState := <-item.Done():
		return finalState.Outcome, finalState.Err
	case <-time.After(testWaitTimeout):
		h.t.Fatalf("Timed out waiting for item %q to be finalized", item.OriginalRequest().ID())
		return types.QueueOutcomeNotYetFinalized, nil
	}
}

// newTestItem creates a new FlowItem for testing purposes.
func (h *testHarness) newTestItem(id string, key flowcontrol.FlowKey, ttl time.Duration) *FlowItem {
	h.t.Helper()
	req := fwkfcmocks.NewMockFlowControlRequest(100, id, key)
	return NewItem(context.Background(), req, ttl, h.clock.Now(), h.clock, logr.Discard())
}

// addQueue centrally registers a new mock queue for a given flow, ensuring all harness components are aware of it.
func (h *testHarness) addQueue(key flowcontrol.FlowKey) *mocks.MockManagedQueue {
	h.t.Helper()
	h.mu.Lock()
	defer h.mu.Unlock()
	mockQueue := &mocks.MockManagedQueue{FlowKeyV: key}
	h.queues[key] = mockQueue
	h.priorityFlows[key.Priority] = append(h.priorityFlows[key.Priority], key)
	return mockQueue
}

// --- Mock Interface Implementations ---

// managedQueue provides the mock implementation for the `registry data-plane` interface.
func (h *testHarness) managedQueue(key flowcontrol.FlowKey) (contracts.ManagedQueue, error) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if q, ok := h.queues[key]; ok {
		return q, nil
	}
	return nil, fmt.Errorf("test setup error: no queue for %q", key)
}

// allOrderedPriorityLevels provides the mock implementation for the `registry data-plane` interface.
func (h *testHarness) allOrderedPriorityLevels() []int {
	h.mu.Lock()
	defer h.mu.Unlock()
	prios := make([]int, 0, len(h.priorityFlows))
	for p := range h.priorityFlows {
		prios = append(prios, p)
	}
	sort.Slice(prios, func(i, j int) bool {
		return prios[i] > prios[j]
	})

	return prios
}

// priorityBandAccessor provides the mock implementation for the `registry data-plane` interface. It acts as a factory for a
// fully-configured, stateless mock that is safe for concurrent use.
func (h *testHarness) priorityBandAccessor(p int) (flowcontrol.PriorityBandAccessor, error) {
	band := &fwkfcmocks.MockPriorityBandAccessor{PriorityV: p}

	// Safely get a snapshot of the flow IDs under a lock.
	h.mu.Lock()
	flowKeysForPriority := h.priorityFlows[p]
	h.mu.Unlock()

	// Configure the mock's behavior with a closure that reads from the harness's centralized, thread-safe state.
	band.IterateQueuesFunc = func(cb func(fqa flowcontrol.FlowQueueAccessor) bool) {
		// This closure safely iterates over the snapshot of flow IDs.
		for _, key := range flowKeysForPriority {
			// Get the queue using the thread-safe `managedQueue` method.
			q, err := h.managedQueue(key)
			if err == nil && q != nil {
				mq := q.(*mocks.MockManagedQueue)
				if !cb(mq.FlowQueueAccessor()) {
					break
				}
			}
		}
	}
	return band, nil
}

// fairnessPolicy provides the mock implementation for the registry data-plane interface.
func (h *testHarness) fairnessPolicy(p int) (flowcontrol.FairnessPolicy, error) {
	policy := &fwkfcmocks.MockFairnessPolicy{}
	// If the test provided a custom implementation, use it.
	if h.fairnessPolicyPick != nil {
		policy.PickFunc = h.fairnessPolicyPick
		return policy, nil
	}

	// Otherwise, use a default implementation that selects the first non-empty queue.
	policy.PickFunc = func(
		_ context.Context,
		flowGroup flowcontrol.PriorityBandAccessor,
	) (flowcontrol.FlowQueueAccessor, error) {
		var selectedQueue flowcontrol.FlowQueueAccessor
		flowGroup.IterateQueues(func(fqa flowcontrol.FlowQueueAccessor) bool {
			if fqa.Len() > 0 {
				selectedQueue = fqa
				return false // stop iterating
			}
			return true // continue
		})
		return selectedQueue, nil
	}
	return policy, nil
}

// TestProcessor contains all tests for the `Processor`.
func TestProcessor(t *testing.T) {
	t.Parallel()

	// Integration tests use the processor's main `Run` loop to verify the complete end-to-end lifecycle of a request, from
	// `Enqueue` to its final outcome.
	t.Run("Integration", func(t *testing.T) {
		t.Parallel()

		t.Run("should dispatch item successfully", func(t *testing.T) {
			t.Parallel()
			// --- ARRANGE ---
			h := newTestHarness(t, testCleanupTick)
			item := h.newTestItem("req-dispatch-success", testFlow, testTTL)
			h.addQueue(testFlow)

			// --- ACT ---
			h.Start()
			require.NoError(t, h.processor.Submit(item), "precondition: Submit should not fail")
			h.Go()

			// --- ASSERT ---
			outcome, err := h.waitForFinalization(item)
			assert.Equal(t, types.QueueOutcomeDispatched, outcome, "The final outcome should be Dispatched")
			require.NoError(t, err, "A successful dispatch should not produce an error")
		})

		t.Run("should evict item that expires in the enqueue buffer", func(t *testing.T) {
			t.Parallel()
			h := newTestHarness(t, testCleanupTick)
			item := h.newTestItem("req-expired-before-enqueue", testFlow, testShortTTL)
			q := h.addQueue(testFlow)

			h.Start()
			require.NoError(t, h.processor.Submit(item), "precondition: Submit should not fail")
			h.clock.Step(testShortTTL)
			h.Go()

			outcome, err := h.waitForFinalization(item)
			assert.Equal(t, types.QueueOutcomeEvictedTTL, outcome)
			require.Error(t, err)
			assert.ErrorIs(t, err, types.ErrTTLExpired)
			assert.Zero(t, q.Len(), "expired item must not enter the managed queue")
		})

		t.Run("should reject item when at capacity", func(t *testing.T) {
			t.Parallel()
			// --- ARRANGE ---
			h := newTestHarness(t, testCleanupTick)
			item := h.newTestItem("req-capacity-reject", testFlow, testTTL)
			h.addQueue(testFlow)
			h.CapacitySnapshotFunc = func(int) (contracts.CapacitySnapshot, error) {
				return contracts.CapacitySnapshot{
					Band: contracts.CapacityDimension{CapacityBytes: 50}, // 50 is less than item size of 100
				}, nil
			}

			// --- ACT ---
			h.Start()
			require.NoError(t, h.processor.Submit(item), "precondition: Submit should not fail")
			h.Go()

			// --- ASSERT ---
			outcome, err := h.waitForFinalization(item)
			assert.Equal(t, types.QueueOutcomeRejectedCapacity, outcome, "The final outcome should be RejectedCapacity")
			require.Error(t, err, "A capacity rejection should produce an error")
			assert.ErrorIs(t, err, types.ErrQueueAtCapacity, "The error should be of type ErrQueueAtCapacity")
		})

		t.Run("should reject item on registry lookup failure", func(t *testing.T) {
			t.Parallel()
			// --- ARRANGE ---
			h := newTestHarness(t, testCleanupTick)
			item := h.newTestItem("req-lookup-fail-reject", testFlow, testTTL)
			registryErr := errors.New("test registry lookup error")
			h.ManagedQueueFunc = func(flowcontrol.FlowKey) (contracts.ManagedQueue, error) {
				return nil, registryErr
			}

			// --- ACT ---
			h.Start()
			defer h.Stop()
			require.NoError(t, h.processor.Submit(item), "precondition: Submit should not fail")
			h.Go()

			// --- ASSERT ---
			outcome, err := h.waitForFinalization(item)
			assert.Equal(t, types.QueueOutcomeRejectedOther, outcome, "The final outcome should be RejectedOther")
			require.Error(t, err, "A rejection from a registry failure should produce an error")
			assert.ErrorContains(t, err, registryErr.Error(),
				"The registry error text should be preserved; the error itself is flattened so registry sentinels "+
					"cannot be misread by the fallback retry")
		})

		t.Run("should reject item if enqueued during shutdown", func(t *testing.T) {
			t.Parallel()
			// --- ARRANGE ---
			h := newTestHarness(t, testCleanupTick)
			item := h.newTestItem("req-shutdown-reject", testFlow, testTTL)
			h.addQueue(testFlow)

			// --- ACT ---
			h.Start()
			h.Go()
			h.Stop() // Stop the processor, then immediately try to enqueue.
			require.ErrorIs(t, h.processor.Submit(item), types.ErrFlowControllerNotRunning,
				"Submit should return ErrFlowControllerNotRunning on shutdown")

			// --- ASSERT ---
			assert.Nil(t, item.FinalState(), "Item should not be finalized by the processor")
		})

		t.Run("should evict a queued item on shutdown", func(t *testing.T) {
			t.Parallel()
			// --- ARRANGE ---
			h := newTestHarness(t, testCleanupTick)
			item := h.newTestItem("req-shutdown-evict", testFlow, testTTL)
			mockQueue := h.addQueue(testFlow)
			require.NoError(t, mockQueue.Add(item), "Adding item to mock queue should not fail")

			// Prevent dispatch to ensure we test shutdown eviction, not a successful dispatch.
			h.fairnessPolicyPick = func(
				context.Context,
				flowcontrol.PriorityBandAccessor,
			) (flowcontrol.FlowQueueAccessor, error) {
				return nil, errors.New("sentinel no item selected")
			}

			// --- ACT ---
			h.Start()
			h.Go()
			h.Stop() // Stop immediately to trigger eviction.

			// --- ASSERT ---
			outcome, err := h.waitForFinalization(item)
			assert.Equal(t, types.QueueOutcomeEvictedOther, outcome, "The outcome should be EvictedOther")
			require.Error(t, err, "An eviction on shutdown should produce an error")
			assert.ErrorIs(t, err, types.ErrFlowControllerNotRunning,
				"The error should be of type ErrFlowControllerNotRunning")
		})

		t.Run("should handle concurrent enqueues and dispatch all items", func(t *testing.T) {
			t.Parallel()
			// --- ARRANGE ---
			h := newTestHarness(t, testCleanupTick)
			const numConcurrentItems = 20
			q := h.addQueue(testFlow)
			itemsToTest := make([]*FlowItem, 0, numConcurrentItems)
			for i := range numConcurrentItems {
				item := h.newTestItem(fmt.Sprintf("req-concurrent-%d", i), testFlow, testTTL)
				itemsToTest = append(itemsToTest, item)
			}

			// --- ACT ---
			h.Start()
			defer h.Stop()
			var wg sync.WaitGroup
			for _, item := range itemsToTest {
				wg.Add(1)
				go func(fi *FlowItem) {
					defer wg.Done()
					require.NoError(t, h.processor.Submit(fi), "Submit should not fail")
				}(item)
			}
			h.Go()
			wg.Wait() // Wait for all enqueues to finish.

			// --- ASSERT ---
			for _, item := range itemsToTest {
				outcome, err := h.waitForFinalization(item)
				assert.Equal(t, types.QueueOutcomeDispatched, outcome,
					"Item %q should have been dispatched", item.OriginalRequest().ID())
				assert.NoError(t, err,
					"A successful dispatch of item %q should not produce an error", item.OriginalRequest().ID())
			}
			assert.Equal(t, 0, q.Len(), "The mock queue should be empty at the end of the test")
		})

		t.Run("should guarantee exactly-once finalization during dispatch vs. expiry race", func(t *testing.T) {
			t.Parallel()

			// --- ARRANGE ---
			h := newTestHarness(t, 1*time.Hour) // Disable background cleanup to isolate the race.
			item := h.newTestItem("req-race", testFlow, testShortTTL)
			q := h.addQueue(testFlow)

			// Use channels to pause the dispatch cycle right before it would remove the item.
			policyCanProceed := make(chan struct{})
			itemIsBeingDispatched := make(chan struct{})
			var signalOnce sync.Once
			var removedItem flowcontrol.QueueItemAccessor

			require.NoError(t, q.Add(item)) // Add the item directly to the queue.

			// Override the queue's `RemoveFunc` to pause the dispatch goroutine at a critical moment.
			q.RemoveFunc = func(h flowcontrol.QueueItemHandle) (flowcontrol.QueueItemAccessor, error) {
				var err error
				signalOnce.Do(func() {
					removedItem = item
					close(itemIsBeingDispatched) // 1. Signal that dispatch is happening.
					<-policyCanProceed           // 2. Wait for the test to tell us to continue.
					// 4. After we unblock, the item will have already been finalized by the cleanup logic.
					// We simulate the item no longer being found.
					err = fmt.Errorf("item with handle %v not found", h)
				})
				if removedItem == item {
					return item, nil // Return the item on the first call
				}
				return nil, err // Return error on subsequent calls
			}

			// --- ACT ---
			h.Start()
			defer h.Stop()
			h.Go()

			// Advance the test clock in small increments until the item is being dispatched or timeout
			// This is a more reliable way to ensure the processor has started and run the dispatch cycle
			timeout := time.After(testWaitTimeout)
			ticker := time.NewTicker(1 * time.Millisecond)
			defer ticker.Stop()

			dispatched := false
			for !dispatched {
				select {
				case <-itemIsBeingDispatched:
					dispatched = true
				case <-timeout:
					t.Fatal("Timed out waiting for item to be dispatched")
				case <-ticker.C:
					// Advance the test clock to trigger the dispatch ticker
					h.clock.Step(1 * time.Millisecond)
				}
			}

			// 3. The dispatch goroutine is now paused. We can now safely win the "race" by running cleanup logic.
			h.clock.Step(testShortTTL * 2)
			item.Finalize(types.ErrTTLExpired) // This will finalize the item with RejectedOther.

			// 5. Un-pause the dispatch goroutine.
			close(policyCanProceed)

			// --- ASSERT ---
			// The item's final state should be from the Finalize call above.
			outcome, err := h.waitForFinalization(item)
			assert.Equal(t, types.QueueOutcomeEvictedTTL, outcome, "The outcome should be EvictedTTL from the Finalize call")
			require.Error(t, err, "A TTL eviction should produce an error")
			assert.ErrorIs(t, err, types.ErrTTLExpired, "The error should be of type ErrTTLExpired")
		})

		t.Run("should shut down cleanly on context cancellation", func(t *testing.T) {
			t.Parallel()
			// --- ARRANGE ---
			h := newTestHarness(t, testCleanupTick)
			stopped := make(chan struct{})

			// --- ACT ---
			h.Start()
			h.Go()

			// Use a separate goroutine to wait for the processor to fully stop.
			go func() {
				h.Stop() // This cancels the context and waits on the WaitGroup.
				close(stopped)
			}()

			// --- ASSERT ---
			select {
			case <-stopped:
				// Success: The Stop() call completed without a deadlock.
			case <-time.After(testWaitTimeout):
				t.Fatal("Test timed out waiting for processor to stop")
			}
		})

		t.Run("should not panic on nil item from enqueue channel", func(t *testing.T) {
			t.Parallel()
			// --- ARRANGE ---
			h := newTestHarness(t, testCleanupTick)
			// This test is primarily checking that the processor doesn't panic or error on a nil input.

			// --- ACT ---
			h.Start()
			defer h.Stop()
			h.Go()
			require.NoError(t, h.processor.Submit(nil), "Submit should not fail")

			// --- ASSERT ---
			// Allow a moment for the processor to potentially process the nil item.
			// A successful test is one that completes without panicking.
			time.Sleep(50 * time.Millisecond)
		})

	})

	t.Run("Unit", func(t *testing.T) {
		t.Parallel()

		t.Run("enqueue", func(t *testing.T) {
			t.Parallel()
			testErr := errors.New("something went wrong")

			testCases := []struct {
				name         string
				setupHarness func(h *testHarness)
				item         *FlowItem
				assert       func(t *testing.T, h *testHarness, item *FlowItem)
			}{
				{
					name: "should reject item on registry queue lookup failure",
					setupHarness: func(h *testHarness) {
						h.ManagedQueueFunc = func(flowcontrol.FlowKey) (contracts.ManagedQueue, error) { return nil, testErr }
					},
					assert: func(t *testing.T, h *testHarness, item *FlowItem) {
						assert.Equal(t, types.QueueOutcomeRejectedOther, item.FinalState().Outcome,
							"Outcome should be RejectedOther")
						require.Error(t, item.FinalState().Err, "An error should be returned")
						assert.ErrorContains(t, item.FinalState().Err, testErr.Error(),
							"The registry error text should be preserved; the error itself is flattened")
					},
				},
				{
					name: "should reject item on registry capacity lookup failure",
					setupHarness: func(h *testHarness) {
						h.addQueue(testFlow)
						h.CapacitySnapshotFunc = func(int) (contracts.CapacitySnapshot, error) {
							return contracts.CapacitySnapshot{}, testErr
						}
					},
					assert: func(t *testing.T, h *testHarness, item *FlowItem) {
						assert.Equal(t, types.QueueOutcomeRejectedOther, item.FinalState().Outcome,
							"Outcome should be RejectedOther")
						require.Error(t, item.FinalState().Err, "An error should be returned")
						assert.ErrorContains(t, item.FinalState().Err, testErr.Error(),
							"The registry error text should be preserved; the error itself is flattened")
					},
				},
				{
					name: "should reject item on queue add failure",
					setupHarness: func(h *testHarness) {
						mockQueue := h.addQueue(testFlow)
						mockQueue.AddFunc = func(flowcontrol.QueueItemAccessor) error { return testErr }
					},
					assert: func(t *testing.T, h *testHarness, item *FlowItem) {
						assert.Equal(t, types.QueueOutcomeRejectedOther, item.FinalState().Outcome,
							"Outcome should be RejectedOther")
						require.Error(t, item.FinalState().Err, "An error should be returned")
						assert.ErrorIs(t, item.FinalState().Err, testErr, "The underlying error should be preserved")
					},
				},
				{
					name: "should reject item as no-endpoints when at capacity with an empty pool",
					setupHarness: func(h *testHarness) {
						h.addQueue(testFlow)
						// Pool scaled to zero: the queue acts as a scale-from-zero waiting room.
						h.endpointCandidates.Candidates = nil
						// Prime the regime via a dispatch cycle, mirroring the Run loop's periodic dispatch.
						h.processor.dispatchCycle(context.Background())
						h.CapacitySnapshotFunc = func(int) (contracts.CapacitySnapshot, error) {
							return contracts.CapacitySnapshot{
								Band: contracts.CapacityDimension{CapacityBytes: 50}, // 50 is less than item size of 100
							}, nil
						}
					},
					assert: func(t *testing.T, h *testHarness, item *FlowItem) {
						assert.Equal(t, types.QueueOutcomeRejectedNoEndpoints, item.FinalState().Outcome,
							"Outcome should be RejectedNoEndpoints when the pool is empty")
						require.Error(t, item.FinalState().Err, "A no-endpoints rejection should produce an error")
						assert.ErrorIs(t, item.FinalState().Err, types.ErrNoEndpoints, "The error should wrap ErrNoEndpoints")
						assert.ErrorIs(t, item.FinalState().Err, types.ErrRejected, "The error should wrap ErrRejected")
					},
				},
				{
					name: "should reject item as capacity when at capacity with a non-empty pool",
					setupHarness: func(h *testHarness) {
						h.addQueue(testFlow)
						// Non-empty pool (harness default): a capacity rejection is backpressure, not unavailability.
						h.processor.dispatchCycle(context.Background())
						h.CapacitySnapshotFunc = func(int) (contracts.CapacitySnapshot, error) {
							return contracts.CapacitySnapshot{
								Band: contracts.CapacityDimension{CapacityBytes: 50}, // 50 is less than item size of 100
							}, nil
						}
					},
					assert: func(t *testing.T, h *testHarness, item *FlowItem) {
						assert.Equal(t, types.QueueOutcomeRejectedCapacity, item.FinalState().Outcome,
							"Outcome should be RejectedCapacity when the pool is non-empty")
						require.Error(t, item.FinalState().Err, "A capacity rejection should produce an error")
						assert.ErrorIs(t, item.FinalState().Err, types.ErrQueueAtCapacity,
							"The error should wrap ErrQueueAtCapacity")
					},
				},
				{
					name: "should ignore an already-finalized item",
					setupHarness: func(h *testHarness) {
						mockQueue := h.addQueue(testFlow)
						var addCallCount int
						mockQueue.AddFunc = func(item flowcontrol.QueueItemAccessor) error {
							addCallCount++
							return nil
						}
						// Use Cleanup to assert after the test logic has run.
						t.Cleanup(func() {
							assert.Equal(t, 0, addCallCount, "Queue.Add should not have been called for a finalized item")
						})
					},
					item: func() *FlowItem {
						// Create a pre-finalized item.
						item := newTestHarness(t, 0).newTestItem("req-finalized", testFlow, testTTL)
						item.FinalizeWithError(nil)
						return item
					}(),
					assert: func(t *testing.T, h *testHarness, item *FlowItem) {
						// The item was already finalized, so its state should not change.
						assert.Equal(t, types.QueueOutcomeDispatched, item.FinalState().Outcome, "Outcome should remain unchanged")
						assert.NoError(t, item.FinalState().Err, "Error should remain unchanged")
					},
				},
			}

			for _, tc := range testCases {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()
					h := newTestHarness(t, testCleanupTick)
					tc.setupHarness(h)
					item := tc.item
					if item == nil {
						item = h.newTestItem("req-enqueue-test", testFlow, testTTL)
					}
					h.processor.enqueue(item)
					tc.assert(t, h, item)
				})
			}
		})

		t.Run("hasCapacity", func(t *testing.T) {
			t.Parallel()
			testCases := []struct {
				name            string
				itemByteSize    uint64
				flowLen         int
				flowByteSize    uint64
				snapshot        contracts.CapacitySnapshot
				expectHasCap    bool
				expectFlowLimit bool
			}{
				{
					name:         "should deny item if global byte capacity exceeded",
					itemByteSize: 1,
					snapshot: contracts.CapacitySnapshot{
						Global: contracts.CapacityDimension{ByteSize: 100, CapacityBytes: 100},
					},
					expectHasCap: false,
				},
				{
					name:         "should deny item if global request capacity exceeded",
					itemByteSize: 0,
					snapshot: contracts.CapacitySnapshot{
						Global: contracts.CapacityDimension{CapacityRequests: 10, Len: 10},
						Band:   contracts.CapacityDimension{CapacityRequests: 100, Len: 0},
					},
					expectHasCap: false,
				},
				{
					name:         "should deny item if band byte capacity exceeded",
					itemByteSize: 1,
					snapshot: contracts.CapacitySnapshot{
						Global: contracts.CapacityDimension{CapacityBytes: 200, ByteSize: 100},
						Band:   contracts.CapacityDimension{ByteSize: 50, CapacityBytes: 50},
					},
					expectHasCap: false,
				},
				{
					name:         "should deny item if band request capacity exceeded",
					itemByteSize: 0,
					snapshot: contracts.CapacitySnapshot{
						Band: contracts.CapacityDimension{CapacityRequests: 5, Len: 5},
					},
					expectHasCap: false,
				},
				{
					name:         "should allow item if both global and band have byte capacity",
					itemByteSize: 10,
					snapshot: contracts.CapacitySnapshot{
						Global: contracts.CapacityDimension{CapacityBytes: 200, ByteSize: 100},
						Band:   contracts.CapacityDimension{ByteSize: 50, CapacityBytes: 100},
					},
					expectHasCap: true,
				},
				{
					name:         "should allow item if both global and band have request capacity",
					itemByteSize: 0,
					snapshot: contracts.CapacitySnapshot{
						Global: contracts.CapacityDimension{CapacityRequests: 10, Len: 5},
						Band:   contracts.CapacityDimension{CapacityRequests: 8, Len: 3},
					},
					expectHasCap: true,
				},
				{
					name:         "should ignore zero-valued capacity limits",
					itemByteSize: 0,
					snapshot: contracts.CapacitySnapshot{
						Global: contracts.CapacityDimension{CapacityBytes: 0, ByteSize: 999, CapacityRequests: 0, Len: 999},
						Band:   contracts.CapacityDimension{CapacityBytes: 0, ByteSize: 999, CapacityRequests: 0, Len: 999},
					},
					expectHasCap: true,
				},
				// --- Mixed dimension tests ---
				{
					name:         "should deny if global bytes ok but band requests exceeded",
					itemByteSize: 10,
					snapshot: contracts.CapacitySnapshot{
						Global: contracts.CapacityDimension{CapacityBytes: 200, ByteSize: 50, CapacityRequests: 100, Len: 5},
						Band:   contracts.CapacityDimension{CapacityBytes: 100, ByteSize: 20, CapacityRequests: 5, Len: 5},
					},
					expectHasCap: false,
				},
				{
					name:         "should deny if global requests ok but band bytes exceeded",
					itemByteSize: 10,
					snapshot: contracts.CapacitySnapshot{
						Global: contracts.CapacityDimension{CapacityBytes: 200, ByteSize: 50, CapacityRequests: 100, Len: 5},
						Band:   contracts.CapacityDimension{CapacityBytes: 20, ByteSize: 20, CapacityRequests: 100, Len: 3},
					},
					expectHasCap: false,
				},
				{
					name:         "should allow if all four checks pass",
					itemByteSize: 10,
					snapshot: contracts.CapacitySnapshot{
						Global: contracts.CapacityDimension{CapacityBytes: 200, ByteSize: 50, CapacityRequests: 100, Len: 10},
						Band:   contracts.CapacityDimension{CapacityBytes: 100, ByteSize: 20, CapacityRequests: 50, Len: 5},
					},
					expectHasCap: true,
				},
				// --- Boundary value tests ---
				{
					name:         "should allow when global bytes exactly at capacity after add",
					itemByteSize: 10,
					snapshot: contracts.CapacitySnapshot{
						Global: contracts.CapacityDimension{CapacityBytes: 110, ByteSize: 100},
						Band:   contracts.CapacityDimension{CapacityBytes: 60, ByteSize: 50},
					},
					expectHasCap: true,
				},
				{
					name:         "should deny when global bytes one over capacity after add",
					itemByteSize: 11,
					snapshot: contracts.CapacitySnapshot{
						Global: contracts.CapacityDimension{CapacityBytes: 110, ByteSize: 100},
						Band:   contracts.CapacityDimension{CapacityBytes: 200, ByteSize: 50},
					},
					expectHasCap: false,
				},
				{
					name:         "should allow when global requests exactly at capacity after add",
					itemByteSize: 0,
					snapshot: contracts.CapacitySnapshot{
						Global: contracts.CapacityDimension{CapacityRequests: 10, Len: 9},
						Band:   contracts.CapacityDimension{CapacityRequests: 10, Len: 5},
					},
					expectHasCap: true,
				},
				{
					name:         "should deny when global requests one over capacity after add",
					itemByteSize: 0,
					snapshot: contracts.CapacitySnapshot{
						Global: contracts.CapacityDimension{CapacityRequests: 10, Len: 10},
						Band:   contracts.CapacityDimension{CapacityRequests: 100, Len: 5},
					},
					expectHasCap: false,
				},
				{
					name:         "should allow when band bytes exactly at capacity after add",
					itemByteSize: 10,
					snapshot: contracts.CapacitySnapshot{
						Global: contracts.CapacityDimension{CapacityBytes: 500, ByteSize: 100},
						Band:   contracts.CapacityDimension{CapacityBytes: 60, ByteSize: 50},
					},
					expectHasCap: true,
				},
				{
					name:         "should deny when band bytes one over capacity after add",
					itemByteSize: 11,
					snapshot: contracts.CapacitySnapshot{
						Global: contracts.CapacityDimension{CapacityBytes: 500, ByteSize: 100},
						Band:   contracts.CapacityDimension{CapacityBytes: 60, ByteSize: 50},
					},
					expectHasCap: false,
				},
				{
					name:         "should allow when band requests exactly at capacity after add",
					itemByteSize: 0,
					snapshot: contracts.CapacitySnapshot{
						Global: contracts.CapacityDimension{CapacityRequests: 100, Len: 10},
						Band:   contracts.CapacityDimension{CapacityRequests: 6, Len: 5},
					},
					expectHasCap: true,
				},
				{
					name:         "should deny when band requests one over capacity after add",
					itemByteSize: 0,
					snapshot: contracts.CapacitySnapshot{
						Global: contracts.CapacityDimension{CapacityRequests: 100, Len: 10},
						Band:   contracts.CapacityDimension{CapacityRequests: 5, Len: 5},
					},
					expectHasCap: false,
				},
				{
					name:         "should report the flow limit when it alone refuses the item",
					itemByteSize: 1,
					flowLen:      2,
					snapshot: contracts.CapacitySnapshot{
						Band:               contracts.CapacityDimension{CapacityRequests: 10, Len: 2},
						MaxRequestsPerFlow: 2,
					},
					expectFlowLimit: true,
				},
				{
					name:         "should report the per-flow byte limit when it alone refuses the item",
					itemByteSize: 5,
					flowByteSize: 6,
					snapshot: contracts.CapacitySnapshot{
						Band:            contracts.CapacityDimension{CapacityBytes: 100, ByteSize: 6},
						MaxBytesPerFlow: 10,
					},
					expectFlowLimit: true,
				},
				{
					name:         "should report band request capacity when the flow is also at its limit",
					itemByteSize: 1,
					flowLen:      2,
					snapshot: contracts.CapacitySnapshot{
						Band:               contracts.CapacityDimension{CapacityRequests: 2, Len: 2},
						MaxRequestsPerFlow: 2,
					},
				},
				{
					name:         "should report band byte capacity when the flow is also at its limit",
					itemByteSize: 1,
					flowLen:      2,
					snapshot: contracts.CapacitySnapshot{
						Band:               contracts.CapacityDimension{CapacityBytes: 2, ByteSize: 2},
						MaxRequestsPerFlow: 2,
					},
				},
				{
					name:         "should report global request capacity when the flow is also at its limit",
					itemByteSize: 1,
					flowLen:      2,
					snapshot: contracts.CapacitySnapshot{
						Global:             contracts.CapacityDimension{CapacityRequests: 2, Len: 2},
						MaxRequestsPerFlow: 2,
					},
				},
				{
					name:         "should report global byte capacity when the flow is also at its limit",
					itemByteSize: 1,
					flowLen:      2,
					snapshot: contracts.CapacitySnapshot{
						Global:             contracts.CapacityDimension{CapacityBytes: 2, ByteSize: 2},
						MaxRequestsPerFlow: 2,
					},
				},
				{
					name:         "should allow when the flow is one below its limit",
					itemByteSize: 1,
					flowLen:      1,
					snapshot: contracts.CapacitySnapshot{
						Band:               contracts.CapacityDimension{CapacityRequests: 10, Len: 1},
						MaxRequestsPerFlow: 2,
					},
					expectHasCap: true,
				},
			}

			for _, tc := range testCases {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()
					h := newTestHarness(t, testCleanupTick)
					h.CapacitySnapshotFunc = func(int) (contracts.CapacitySnapshot, error) { return tc.snapshot, nil }
					flowQueue := &fwkfcmocks.MockFlowQueueAccessor{FlowKeyV: testFlow, LenV: tc.flowLen, ByteSizeV: tc.flowByteSize}
					hasCap, flowLimit, _, err := h.processor.hasCapacity(flowQueue, tc.itemByteSize)
					require.NoError(t, err, "hasCapacity should not fail when the snapshot read succeeds")
					assert.Equal(t, tc.expectHasCap, hasCap, "Capacity check result should match expected value")
					assert.Equal(t, tc.expectFlowLimit, flowLimit, "Flow-limit attribution should match expected value")
				})
			}

			t.Run("should propagate the error when the priority band is not configured", func(t *testing.T) {
				t.Parallel()
				h := newTestHarness(t, testCleanupTick)
				h.CapacitySnapshotFunc = func(int) (contracts.CapacitySnapshot, error) {
					return contracts.CapacitySnapshot{}, contracts.ErrPriorityBandNotFound
				}
				hasCap, _, _, err := h.processor.hasCapacity(&fwkfcmocks.MockFlowQueueAccessor{FlowKeyV: testFlow}, 1)
				require.ErrorIs(t, err, contracts.ErrPriorityBandNotFound, "The lookup error should be propagated")
				assert.False(t, hasCap, "A failed capacity read should never report available capacity")
			})
		})

		t.Run("dispatchCycle", func(t *testing.T) {
			t.Parallel()

			t.Run("should handle various policy and registry scenarios", func(t *testing.T) {
				t.Parallel()
				policyErr := errors.New("policy failure")
				registryErr := errors.New("registry error")

				testCases := []struct {
					name              string
					setupHarness      func(h *testHarness)
					expectDidDispatch bool
				}{
					{
						name: "should do nothing if no items are queued",
						setupHarness: func(h *testHarness) {
							h.addQueue(testFlow) // Add a queue, but no items.
						},
						expectDidDispatch: false,
					},
					{
						name: "should block dispatch on HoL saturation",
						setupHarness: func(h *testHarness) {
							// Add a high-priority item that will be selected but is saturated.
							qHigh := h.addQueue(testFlow) // priority 10
							require.NoError(t, qHigh.Add(h.newTestItem("item-high", testFlow, testTTL)))

							// Add a low-priority, viable item.
							keyLow := flowcontrol.FlowKey{ID: "flow-low", Priority: 5}
							qLow := h.addQueue(keyLow)
							require.NoError(t, qLow.Add(h.newTestItem("item-low", keyLow, testTTL)))

							h.saturationDetector.SaturationFunc = func(_ context.Context, _ []fwkdl.Endpoint) float64 {
								return 1.0 // Saturated
							}
						},
						expectDidDispatch: false,
					},
					{
						name: "should skip band on priority band accessor error",
						setupHarness: func(h *testHarness) {
							h.PriorityBandAccessorFunc = func(int) (flowcontrol.PriorityBandAccessor, error) {
								return nil, registryErr
							}
						},
						expectDidDispatch: false,
					},
					{
						name: "should skip band on FairnessPolicy error",
						setupHarness: func(h *testHarness) {
							h.addQueue(testFlow)
							h.fairnessPolicyPick = func(
								context.Context,
								flowcontrol.PriorityBandAccessor,
							) (flowcontrol.FlowQueueAccessor, error) {
								return nil, policyErr
							}
						},
						expectDidDispatch: false,
					},
					{
						name: "should skip band if FairnessPolicy policy returns no queue",
						setupHarness: func(h *testHarness) {
							q := h.addQueue(testFlow)
							require.NoError(t, q.Add(h.newTestItem("item", testFlow, testTTL)))
							h.fairnessPolicyPick = func(
								context.Context,
								flowcontrol.PriorityBandAccessor,
							) (flowcontrol.FlowQueueAccessor, error) {
								// Simulate band being empty or policy choosing to pause.
								return nil, errors.New("sentinel no item selected")
							}
						},
						expectDidDispatch: false,
					},
					{
						name: "should skip band if selected queue is empty",
						setupHarness: func(h *testHarness) {
							q := h.addQueue(testFlow) // Empty queue
							h.fairnessPolicyPick = func(
								context.Context,
								flowcontrol.PriorityBandAccessor,
							) (flowcontrol.FlowQueueAccessor, error) {
								return q.FlowQueueAccessor(), nil
							}
						},
						expectDidDispatch: false,
					},
					{
						name: "should continue to lower priority band on FairnessPolicy policy error",
						setupHarness: func(h *testHarness) {
							// Create a failing high-priority queue and a working low-priority queue.
							keyHigh := flowcontrol.FlowKey{ID: "flow-high", Priority: testFlow.Priority}
							keyLow := flowcontrol.FlowKey{ID: "flow-low", Priority: 20}
							h.addQueue(keyHigh)
							qLow := h.addQueue(keyLow)

							itemLow := h.newTestItem("item-low", keyLow, testTTL)
							require.NoError(t, qLow.Add(itemLow))

							h.fairnessPolicyPick = func(
								_ context.Context,
								flowGroup flowcontrol.PriorityBandAccessor,
							) (flowcontrol.FlowQueueAccessor, error) {
								if flowGroup.Priority() == testFlow.Priority {
									return nil, errors.New("policy failure") // Fail high-priority.
								}
								// Succeed for low-priority.
								q, _ := h.managedQueue(keyLow)
								return q.FlowQueueAccessor(), nil
							}
						},
						expectDidDispatch: true,
					},
				}

				for _, tc := range testCases {
					t.Run(tc.name, func(t *testing.T) {
						t.Parallel()
						h := newTestHarness(t, testCleanupTick)
						tc.setupHarness(h)
						dispatched := h.processor.dispatchCycle(context.Background())
						assert.Equal(t, tc.expectDidDispatch, dispatched, "Dispatch result should match expected value")
					})
				}
			})

			t.Run("should guarantee strict priority by starving lower priority items", func(t *testing.T) {
				t.Parallel()
				// --- ARRANGE ---
				h := newTestHarness(t, testCleanupTick)
				keyHigh := flowcontrol.FlowKey{ID: "flow-high", Priority: 20}
				keyLow := flowcontrol.FlowKey{ID: "flow-low", Priority: 10}
				qHigh := h.addQueue(keyHigh)
				qLow := h.addQueue(keyLow)

				const numItems = 3
				highPrioItems := make([]*FlowItem, numItems)
				lowPrioItems := make([]*FlowItem, numItems)
				for i := range numItems {
					// Add high priority items.
					itemH := h.newTestItem(fmt.Sprintf("req-high-%d", i), keyHigh, testTTL)
					require.NoError(t, qHigh.Add(itemH))
					highPrioItems[i] = itemH

					// Add low priority items.
					itemL := h.newTestItem(fmt.Sprintf("req-low-%d", i), keyLow, testTTL)
					require.NoError(t, qLow.Add(itemL))
					lowPrioItems[i] = itemL
				}

				// --- ACT & ASSERT ---
				// First, dispatch all high-priority items.
				for i := range numItems {
					dispatched := h.processor.dispatchCycle(context.Background())
					require.True(t, dispatched, "Expected a high-priority dispatch on cycle %d", i+1)
				}

				// Verify all high-priority items are gone and low-priority items remain.
				for _, item := range highPrioItems {
					assert.Equal(t, types.QueueOutcomeDispatched, item.FinalState().Outcome,
						"High-priority item should be dispatched")
					assert.NoError(t, item.FinalState().Err, "Dispatched high-priority item should not have an error")
				}
				assert.Equal(t, numItems, qLow.Len(), "Low-priority queue should still be full")

				// Next, dispatch all low-priority items.
				for i := range numItems {
					dispatched := h.processor.dispatchCycle(context.Background())
					require.True(t, dispatched, "Expected a low-priority dispatch on cycle %d", i+1)
				}
				assert.Equal(t, 0, qLow.Len(), "Low-priority queue should be empty")
			})

			t.Run("should honor the band selection policy", func(t *testing.T) {
				t.Parallel()

				keyHigh := flowcontrol.FlowKey{ID: "flow-high", Priority: 20}
				keyLow := flowcontrol.FlowKey{ID: "flow-low", Priority: 10}

				// setup stocks both bands and returns the item queued in each.
				setup := func(h *testHarness) (high, low *FlowItem) {
					qHigh := h.addQueue(keyHigh)
					qLow := h.addQueue(keyLow)
					high = h.newTestItem("item-high", keyHigh, testTTL)
					low = h.newTestItem("item-low", keyLow, testTTL)
					require.NoError(t, qHigh.Add(high))
					require.NoError(t, qLow.Add(low))
					return high, low
				}

				t.Run("should dispatch in the ranked order", func(t *testing.T) {
					t.Parallel()
					h := newTestHarness(t, testCleanupTick)
					high, low := setup(h)

					policy := &fakeBandSelectionPolicy{order: []int{1, 0}}
					h.processor.bandSelectionPolicy = policy

					require.True(t, h.processor.dispatchCycle(context.Background()))

					assert.Equal(t, types.QueueOutcomeDispatched, low.FinalState().Outcome,
						"the band ranked first should dispatch")
					assert.Nil(t, high.FinalState(), "the band ranked second should not be reached")
				})

				t.Run("should report the dispatched priority", func(t *testing.T) {
					t.Parallel()
					h := newTestHarness(t, testCleanupTick)
					setup(h)

					policy := &fakeBandSelectionPolicy{order: []int{1, 0}}
					h.processor.bandSelectionPolicy = policy

					require.True(t, h.processor.dispatchCycle(context.Background()))

					assert.Equal(t, []int{keyLow.Priority}, policy.dispatched,
						"RecordDispatch should report the priority that actually dispatched")
				})

				t.Run("should not record a dispatch on an empty cycle", func(t *testing.T) {
					t.Parallel()
					h := newTestHarness(t, testCleanupTick)
					h.addQueue(keyHigh) // Provision the band but queue nothing.

					policy := &fakeBandSelectionPolicy{}
					h.processor.bandSelectionPolicy = policy

					require.False(t, h.processor.dispatchCycle(context.Background()))

					assert.Empty(t, policy.dispatched, "a cycle that dispatches nothing must not record one")
				})

				t.Run("should not record a dispatch for an already-finalized item", func(t *testing.T) {
					t.Parallel()
					h := newTestHarness(t, testCleanupTick)
					qHigh := h.addQueue(keyHigh)
					zombie := h.newTestItem("zombie", keyHigh, testTTL)
					require.NoError(t, qHigh.Add(zombie))
					zombie.Finalize(context.Canceled)

					policy := &fakeBandSelectionPolicy{}
					h.processor.bandSelectionPolicy = policy

					require.False(t, h.processor.dispatchCycle(context.Background()))

					assert.Empty(t, policy.dispatched, "a cycle that only removes a finalized item must not record a dispatch")
					assert.Equal(t, uint64(1), h.processor.dropCounts[types.QueueOutcomeEvictedContextCancelled].Load(),
						"removing an already-finalized item during dispatch must record its drop")
				})

				t.Run("should keep the higher band first in line when its head item is already finalized", func(t *testing.T) {
					t.Parallel()
					h := newTestHarness(t, testCleanupTick)
					qHigh := h.addQueue(keyHigh)
					qLow := h.addQueue(keyLow)

					zombieHigh := h.newTestItem("zombie-high", keyHigh, testTTL)
					liveHigh := h.newTestItem("live-high", keyHigh, testTTL)
					liveLow := h.newTestItem("live-low", keyLow, testTTL)
					require.NoError(t, qHigh.Add(zombieHigh))
					require.NoError(t, qHigh.Add(liveHigh))
					require.NoError(t, qLow.Add(liveLow))
					zombieHigh.Finalize(context.Canceled)

					policy := &fakeBandSelectionPolicy{}
					h.processor.bandSelectionPolicy = policy

					require.False(t, h.processor.dispatchCycle(context.Background()))
					assert.Nil(t, liveHigh.FinalState(), "first cycle only removes the finalized head item")
					assert.Nil(t, liveLow.FinalState(), "lower band must not dispatch ahead of live items in the higher band")
					assert.Empty(t, policy.dispatched, "a non-dispatched removal must not record a dispatch")
					assert.Equal(t, uint64(1), h.processor.dropCounts[types.QueueOutcomeEvictedContextCancelled].Load())

					require.True(t, h.processor.dispatchCycle(context.Background()))
					require.NotNil(t, liveHigh.FinalState())
					assert.Equal(t, types.QueueOutcomeDispatched, liveHigh.FinalState().Outcome,
						"next cycle should dispatch the live item queued behind the finalized one in the higher band")
					assert.Nil(t, liveLow.FinalState(), "lower band must remain queued while the higher band dispatches")
					assert.Equal(t, []int{keyHigh.Priority}, policy.dispatched,
						"RecordDispatch should charge only the band that actually dispatched")
				})

				t.Run("should not record a dispatch or drop when Remove fails", func(t *testing.T) {
					t.Parallel()
					h := newTestHarness(t, testCleanupTick)
					qHigh := h.addQueue(keyHigh)
					item := h.newTestItem("swept", keyHigh, testTTL)
					require.NoError(t, qHigh.Add(item))

					h.ManagedQueueFunc = func(flowcontrol.FlowKey) (contracts.ManagedQueue, error) {
						return &mocks.MockManagedQueue{
							RemoveFunc: func(flowcontrol.QueueItemHandle) (flowcontrol.QueueItemAccessor, error) {
								return nil, errors.New("already swept")
							},
						}, nil
					}

					policy := &fakeBandSelectionPolicy{}
					h.processor.bandSelectionPolicy = policy

					require.False(t, h.processor.dispatchCycle(context.Background()))

					assert.Empty(t, policy.dispatched, "a swept-item Remove failure must not record a dispatch")
					for outcome := range h.processor.dropCounts {
						assert.Zero(t, h.processor.dropCounts[outcome].Load(),
							"a swept-item Remove failure must not double-count a drop")
					}
				})

				t.Run("should not record a dispatch when the item is finalized during reserve", func(t *testing.T) {
					t.Parallel()
					h := newTestHarness(t, testCleanupTick)
					qHigh := h.addQueue(keyHigh)
					item := h.newTestItem("raced", keyHigh, testTTL)
					require.NoError(t, qHigh.Add(item))

					h.saturationDetector.ReserveDispatchFunc = func(string) bool {
						item.Finalize(context.Canceled)
						return true
					}
					var released []string
					h.saturationDetector.ReleaseDispatchFunc = func(requestID string) bool {
						released = append(released, requestID)
						return true
					}

					policy := &fakeBandSelectionPolicy{}
					h.processor.bandSelectionPolicy = policy

					require.False(t, h.processor.dispatchCycle(context.Background()))

					assert.Empty(t, policy.dispatched, "a lost dispatch race must not record a dispatch")
					assert.Equal(t, []string{"raced"}, released)
					assert.Equal(t, uint64(1), h.processor.dropCounts[types.QueueOutcomeEvictedContextCancelled].Load())
				})

				t.Run("should skip a gated band wherever it is ranked", func(t *testing.T) {
					t.Parallel()
					h := newTestHarness(t, testCleanupTick)
					high, low := setup(h)

					h.saturationDetector.SaturationFunc = func(_ context.Context, _ []fwkdl.Endpoint) float64 {
						return 0.6
					}
					// Monotone ceilings that gate the low band only: 0.6 < 1.0 but 0.6 >= 0.5.
					h.processor.usageLimitPolicy = usagelimits.NewPolicyFunc("test-ceilings",
						func(_ context.Context, _ float64, priorities []int, ceilings []float64) {
							for i, priority := range priorities {
								if priority == keyLow.Priority {
									ceilings[i] = 0.5
									continue
								}
								ceilings[i] = 1.0
							}
						})

					// Rank the gated band first; it must be skipped rather than ending the cycle.
					policy := &fakeBandSelectionPolicy{order: []int{1, 0}}
					h.processor.bandSelectionPolicy = policy

					require.True(t, h.processor.dispatchCycle(context.Background()))

					assert.Equal(t, types.QueueOutcomeDispatched, high.FinalState().Outcome,
						"the ungated band should dispatch even when ranked behind a gated one")
					assert.Nil(t, low.FinalState(), "the gated band must not dispatch")
					assert.Equal(t, []int{keyHigh.Priority}, policy.dispatched)
				})

				t.Run("should fall back to strict order when the policy ranks nothing", func(t *testing.T) {
					t.Parallel()
					h := newTestHarness(t, testCleanupTick)
					high, low := setup(h)

					// A policy that leaves the pre-filled buffer alone gets strict highest-first order.
					h.processor.bandSelectionPolicy = &fakeBandSelectionPolicy{}

					require.True(t, h.processor.dispatchCycle(context.Background()))

					assert.Equal(t, types.QueueOutcomeDispatched, high.FinalState().Outcome,
						"an unwritten order buffer should dispatch the highest priority band")
					assert.Nil(t, low.FinalState(), "the lower band should not be reached")
				})

				// The policy tests in the plugin package drive a reimplementation of this dispatch loop.
				// Running the real policy against the real processor is what catches the two drifting apart.
				t.Run("should converge on weighted shares with the cross-band fairness policy",
					func(t *testing.T) {
						t.Parallel()
						h := newTestHarness(t, testCleanupTick)

						// Linear weights by ordinal position are 3, 2 and 1, so the schedule repeats every
						// six opportunities and splits them 3:2:1.
						keys := []flowcontrol.FlowKey{
							{ID: "flow-high", Priority: 100},
							{ID: "flow-mid", Priority: 50},
							{ID: "flow-low", Priority: 10},
						}
						const (
							queuedPerBand = 40
							cycles        = 60
						)
						queues := make([]*mocks.MockManagedQueue, len(keys))
						for i, key := range keys {
							queues[i] = h.addQueue(key)
							for n := range queuedPerBand {
								item := h.newTestItem(fmt.Sprintf("item-%d-%d", key.Priority, n), key, testTTL)
								require.NoError(t, queues[i].Add(item))
							}
						}

						// Saturated, and the default usage limit policy holds every ceiling at 1.0, so the
						// bands compete ungated.
						h.saturationDetector.SaturationFunc = func(_ context.Context, _ []fwkdl.Endpoint) float64 {
							return 0.9
						}
						policy, err := crossbandfairness.PolicyFactory("wfq",
							plugin.StrictDecoder([]byte(`{"activationThreshold": 0.8}`)), nil)
						require.NoError(t, err)
						h.processor.bandSelectionPolicy = policy.(flowcontrol.BandSelectionPolicy)

						for range cycles {
							require.True(t, h.processor.dispatchCycle(context.Background()),
								"every cycle has work to dispatch")
						}

						// Strict order would give the highest band all 60.
						assert.Equal(t, 30, queuedPerBand-queues[0].Len(), "priority 100 should take 3/6")
						assert.Equal(t, 20, queuedPerBand-queues[1].Len(), "priority 50 should take 2/6")
						assert.Equal(t, 10, queuedPerBand-queues[2].Len(), "priority 10 should take 1/6")
					})
			})
		})

		t.Run("partitionEndpoints", func(t *testing.T) {
			t.Parallel()

			makeEndpoint := func(labels map[string]string) fwkdl.Endpoint {
				return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Labels: labels}, nil)
			}

			t.Run("should classify endpoints by role label", func(t *testing.T) {
				t.Parallel()
				endpoints := []fwkdl.Endpoint{
					makeEndpoint(map[string]string{bylabel.RoleLabel: bylabel.RolePrefill}),
					makeEndpoint(map[string]string{bylabel.RoleLabel: bylabel.RoleEncodePrefill}),
					makeEndpoint(map[string]string{bylabel.RoleLabel: bylabel.RoleDecode}),
					makeEndpoint(map[string]string{bylabel.RoleLabel: bylabel.RolePrefillDecode}),
					makeEndpoint(map[string]string{bylabel.RoleLabel: bylabel.RoleEncodePrefillDecode}),
				}

				prefill, decode := new(Processor).partitionEndpoints(endpoints)
				assert.Equal(t, []fwkdl.Endpoint{endpoints[0], endpoints[1], endpoints[3], endpoints[4]}, prefill,
					"prefill should contain RolePrefill, RoleEncodePrefill, RolePrefillDecode and RoleEncodePrefillDecode")
				assert.Equal(t, []fwkdl.Endpoint{endpoints[2], endpoints[3], endpoints[4]}, decode,
					"decode should contain RoleDecode, RolePrefillDecode and RoleEncodePrefillDecode")
			})

			t.Run("interleaved_endpoints_come_last_in_each_bucket", func(t *testing.T) {
				t.Parallel()
				endpoints := []fwkdl.Endpoint{
					makeEndpoint(map[string]string{bylabel.RoleLabel: bylabel.RolePrefillDecode}),
					makeEndpoint(map[string]string{bylabel.RoleLabel: bylabel.RolePrefill}),
					makeEndpoint(map[string]string{bylabel.RoleLabel: bylabel.RoleDecode}),
				}

				// A detector that adds float64 ratios in slice order depends on this order.
				// utilization-detector at queue depth threshold 5 reports 1.0 for depths 3, 7, 7, 3
				// and 0.9999999999999999 for 3, 3, 7, 7.
				prefill, decode := new(Processor).partitionEndpoints(endpoints)
				assert.Equal(t, []fwkdl.Endpoint{endpoints[1], endpoints[0]}, prefill)
				assert.Equal(t, []fwkdl.Endpoint{endpoints[2], endpoints[0]}, decode)
			})

			t.Run("should default unlabeled endpoints to decode", func(t *testing.T) {
				t.Parallel()
				endpoints := []fwkdl.Endpoint{
					makeEndpoint(nil),                                 // no labels map
					makeEndpoint(map[string]string{}),                 // empty labels
					makeEndpoint(map[string]string{"other": "value"}), // unrelated label
					fwkdl.NewEndpoint(nil, nil),                       // nil metadata gets defaulted by NewEndpoint
				}

				prefill, decode := new(Processor).partitionEndpoints(endpoints)
				assert.Empty(t, prefill)
				assert.Len(t, decode, 4, "all unlabeled endpoints should land in decode")
			})

			t.Run("should exclude unrecognized role from all buckets", func(t *testing.T) {
				t.Parallel()
				endpoints := []fwkdl.Endpoint{
					makeEndpoint(map[string]string{bylabel.RoleLabel: "unknown-role"}),
					// Every role filter rejects a label that is present with an empty value.
					makeEndpoint(map[string]string{bylabel.RoleLabel: ""}),
				}

				prefill, decode := new(Processor).partitionEndpoints(endpoints)
				assert.Empty(t, prefill)
				assert.Empty(t, decode)
			})

			t.Run("should exclude encode-only endpoints from all buckets", func(t *testing.T) {
				t.Parallel()
				endpoints := []fwkdl.Endpoint{
					makeEndpoint(map[string]string{bylabel.RoleLabel: bylabel.RoleEncode}),
				}

				prefill, decode := new(Processor).partitionEndpoints(endpoints)
				assert.Empty(t, prefill)
				assert.Empty(t, decode)
			})

			t.Run("should skip nil endpoints", func(t *testing.T) {
				t.Parallel()
				endpoints := []fwkdl.Endpoint{
					nil,
					makeEndpoint(map[string]string{bylabel.RoleLabel: bylabel.RolePrefill}),
				}

				prefill, decode := new(Processor).partitionEndpoints(endpoints)
				assert.Len(t, prefill, 1)
				assert.Empty(t, decode)
			})

			t.Run("should return empty slices for empty input", func(t *testing.T) {
				t.Parallel()
				prefill, decode := new(Processor).partitionEndpoints(nil)
				assert.Empty(t, prefill)
				assert.Empty(t, decode)
			})
		})

		t.Run("stage-aware saturation gating", func(t *testing.T) {
			t.Parallel()

			makeEndpoint := func(role string) fwkdl.Endpoint {
				return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
					Labels: map[string]string{bylabel.RoleLabel: role},
				}, nil)
			}

			t.Run("should gate on highest stage saturation", func(t *testing.T) {
				t.Parallel()
				h := newTestHarness(t, testCleanupTick)

				q := h.addQueue(testFlow)
				require.NoError(t, q.Add(h.newTestItem("item-1", testFlow, testTTL)))

				h.endpointCandidates.Candidates = []fwkdl.Endpoint{
					makeEndpoint(bylabel.RolePrefill),
					makeEndpoint(bylabel.RoleDecode),
				}

				h.saturationDetector.SaturationFunc = func(_ context.Context, endpoints []fwkdl.Endpoint) float64 {
					for _, ep := range endpoints {
						if ep.GetMetadata().Labels[bylabel.RoleLabel] != bylabel.RolePrefill {
							// Any mixed or decode set reads healthy: the flat average is
							// diluted by idle decode workers.
							return 0.3
						}
					}
					return 1.5 // homogeneous prefill subset: stage saturated
				}

				dispatched := h.processor.dispatchCycle(context.Background())
				assert.False(t, dispatched, "should block when any stage is saturated")
			})

			t.Run("should not gate when all stages are healthy", func(t *testing.T) {
				t.Parallel()
				h := newTestHarness(t, testCleanupTick)

				q := h.addQueue(testFlow)
				require.NoError(t, q.Add(h.newTestItem("item-1", testFlow, testTTL)))

				h.endpointCandidates.Candidates = []fwkdl.Endpoint{
					makeEndpoint(bylabel.RolePrefill),
					makeEndpoint(bylabel.RoleDecode),
				}

				h.saturationDetector.SaturationFunc = func(_ context.Context, _ []fwkdl.Endpoint) float64 {
					return 0.3
				}

				dispatched := h.processor.dispatchCycle(context.Background())
				assert.True(t, dispatched, "should dispatch when all stages are healthy")
			})

			t.Run("should skip empty partitions", func(t *testing.T) {
				t.Parallel()
				h := newTestHarness(t, testCleanupTick)

				q := h.addQueue(testFlow)
				require.NoError(t, q.Add(h.newTestItem("item-1", testFlow, testTTL)))

				// Only decode endpoints, no prefill. Empty prefill partition should
				// be skipped, not treated as saturated (detector returns 1.0 for empty slices).
				h.endpointCandidates.Candidates = []fwkdl.Endpoint{
					makeEndpoint(bylabel.RoleDecode),
				}

				h.saturationDetector.SaturationFunc = func(_ context.Context, endpoints []fwkdl.Endpoint) float64 {
					if len(endpoints) == 0 {
						return 1.0 // Would block if not skipped.
					}
					return 0.2
				}

				dispatched := h.processor.dispatchCycle(context.Background())
				assert.True(t, dispatched, "should dispatch when only non-empty partitions are healthy")
			})

			t.Run("should drop unpartitioned detector series once stages are evaluated", func(t *testing.T) {
				t.Parallel()
				metrics.Register()
				h := newTestHarness(t, testCleanupTick)
				const detector = "unpartitioned-series-test"

				h.saturationDetector.SaturationFunc = func(ctx context.Context, _ []fwkdl.Endpoint) float64 {
					metrics.RecordFlowControlDetectorSaturation(detector, flowcontrol.SaturationStageFromContext(ctx), 1.0)
					return 1.0
				}

				// Empty pool: the detector is evaluated without a stage.
				h.endpointCandidates.Candidates = nil
				h.processor.dispatchCycle(context.Background())

				h.endpointCandidates.Candidates = []fwkdl.Endpoint{makeEndpoint(bylabel.RoleDecode)}
				h.processor.dispatchCycle(context.Background())

				families, err := ctrlmetrics.Registry.Gather()
				require.NoError(t, err)
				var stages []string
				for _, mf := range families {
					if mf.GetName() != "llm_d_epp_flow_control_detector_saturation" {
						continue
					}
					for _, m := range mf.GetMetric() {
						labels := map[string]string{}
						for _, lp := range m.GetLabel() {
							labels[lp.GetName()] = lp.GetValue()
						}
						if labels["detector"] == detector {
							stages = append(stages, labels["stage"])
						}
					}
				}
				// Only this test writes to "unpartitioned-series-test", so asserting
				// absence of "" is race-free across parallel tests.
				assert.NotContains(t, stages, "", "unpartitioned series should have been deleted")
			})

			t.Run("should drop unpartitioned stale-endpoints series once stages are evaluated", func(t *testing.T) {
				t.Parallel()
				metrics.Register()
				h := newTestHarness(t, testCleanupTick)
				const detector = "unpartitioned-stale-test"

				h.saturationDetector.SaturationFunc = func(ctx context.Context, _ []fwkdl.Endpoint) float64 {
					metrics.RecordFlowControlStaleEndpoints(detector, flowcontrol.SaturationStageFromContext(ctx), 1)
					return 1.0
				}

				// Empty pool: the detector is evaluated without a stage.
				h.endpointCandidates.Candidates = nil
				h.processor.dispatchCycle(context.Background())

				h.endpointCandidates.Candidates = []fwkdl.Endpoint{makeEndpoint(bylabel.RoleDecode)}
				h.processor.dispatchCycle(context.Background())

				families, err := ctrlmetrics.Registry.Gather()
				require.NoError(t, err)
				var stages []string
				for _, mf := range families {
					if mf.GetName() != "llm_d_epp_flow_control_stale_endpoints" {
						continue
					}
					for _, m := range mf.GetMetric() {
						labels := map[string]string{}
						for _, lp := range m.GetLabel() {
							labels[lp.GetName()] = lp.GetValue()
						}
						if labels["detector"] == detector {
							stages = append(stages, labels["stage"])
						}
					}
				}
				assert.NotContains(t, stages, "", "unpartitioned series should have been deleted")
			})

			t.Run("should drop unpartitioned detector capacity series once stages are evaluated", func(t *testing.T) {
				t.Parallel()
				metrics.Register()
				h := newTestHarness(t, testCleanupTick)
				const detector = "unpartitioned-capacity-test"

				h.saturationDetector.SaturationFunc = func(ctx context.Context, _ []fwkdl.Endpoint) float64 {
					metrics.RecordFlowControlDetectorCapacity(detector, flowcontrol.SaturationStageFromContext(ctx), "requests", 1)
					return 1.0
				}

				// Empty pool: the detector is evaluated without a stage.
				h.endpointCandidates.Candidates = nil
				h.processor.dispatchCycle(context.Background())

				h.endpointCandidates.Candidates = []fwkdl.Endpoint{makeEndpoint(bylabel.RoleDecode)}
				h.processor.dispatchCycle(context.Background())

				assert.NotContains(t, capacityStages(t, detector), "", "unpartitioned series should have been deleted")
			})

			t.Run("should drop a stage's detector capacity series once the stage empties", func(t *testing.T) {
				t.Parallel()
				metrics.Register()
				h := newTestHarness(t, testCleanupTick)
				const detector = "emptied-stage-capacity-test"

				h.saturationDetector.SaturationFunc = func(ctx context.Context, _ []fwkdl.Endpoint) float64 {
					metrics.RecordFlowControlDetectorCapacity(detector, flowcontrol.SaturationStageFromContext(ctx), "requests", 1)
					return 1.0
				}

				// Both stages record a series, then prefill empties.
				h.endpointCandidates.Candidates = []fwkdl.Endpoint{
					makeEndpoint(bylabel.RolePrefill),
					makeEndpoint(bylabel.RoleDecode),
				}
				h.processor.dispatchCycle(context.Background())
				h.endpointCandidates.Candidates = []fwkdl.Endpoint{makeEndpoint(bylabel.RoleDecode)}
				h.processor.dispatchCycle(context.Background())

				// Stage cleanup deletes the stage for every detector, so a parallel test's empty
				// partition can remove this detector's series too; asserting absence is race-free.
				assert.NotContains(t, capacityStages(t, detector), flowcontrol.SaturationStagePrefill,
					"the emptied prefill stage's series should have been deleted")
			})

			t.Run("should include interleaved endpoints in both stage pools", func(t *testing.T) {
				t.Parallel()
				h := newTestHarness(t, testCleanupTick)

				q := h.addQueue(testFlow)
				require.NoError(t, q.Add(h.newTestItem("item-1", testFlow, testTTL)))

				h.endpointCandidates.Candidates = []fwkdl.Endpoint{
					makeEndpoint(bylabel.RolePrefill),
					makeEndpoint(bylabel.RoleDecode),
					makeEndpoint(bylabel.RolePrefillDecode), // interleaved
				}

				// Track which endpoints each Saturation call receives.
				var calls [][]string
				var stages []string
				h.saturationDetector.SaturationFunc = func(ctx context.Context, endpoints []fwkdl.Endpoint) float64 {
					roles := make([]string, 0, len(endpoints))
					for _, ep := range endpoints {
						roles = append(roles, ep.GetMetadata().Labels[bylabel.RoleLabel])
					}
					calls = append(calls, roles)
					stages = append(stages, flowcontrol.SaturationStageFromContext(ctx))
					return 0.2
				}

				h.processor.dispatchCycle(context.Background())

				require.Len(t, calls, 2, "detector should be called once per stage")
				assert.Equal(t, []string{"prefill", "decode"}, stages, "each call should name its stage in the context")
				// Prefill pool: prefill + interleaved
				assert.ElementsMatch(t, []string{bylabel.RolePrefill, bylabel.RolePrefillDecode}, calls[0])
				// Decode pool: decode + interleaved
				assert.ElementsMatch(t, []string{bylabel.RoleDecode, bylabel.RolePrefillDecode}, calls[1])
			})

			t.Run("should behave like monolithic when no role labels exist", func(t *testing.T) {
				t.Parallel()
				h := newTestHarness(t, testCleanupTick)

				q := h.addQueue(testFlow)
				require.NoError(t, q.Add(h.newTestItem("item-1", testFlow, testTTL)))

				// Unlabeled endpoints all land in decode, behaving like the pre-change single-pool path.
				h.endpointCandidates.Candidates = []fwkdl.Endpoint{
					fwkdl.NewEndpoint(nil, nil),
					fwkdl.NewEndpoint(nil, nil),
				}

				h.saturationDetector.SaturationFunc = func(_ context.Context, _ []fwkdl.Endpoint) float64 {
					return 0.4
				}

				dispatched := h.processor.dispatchCycle(context.Background())
				assert.True(t, dispatched, "monolithic deployment should dispatch normally")
			})
		})

		t.Run("dispatchItem", func(t *testing.T) {
			t.Parallel()

			t.Run("should fail on registry errors", func(t *testing.T) {
				t.Parallel()
				registryErr := errors.New("registry error")

				testCases := []struct {
					name        string
					setupMocks  func(h *testHarness)
					expectedErr error
				}{
					{
						name: "on ManagedQueue lookup failure",
						setupMocks: func(h *testHarness) {
							h.ManagedQueueFunc = func(flowcontrol.FlowKey) (contracts.ManagedQueue, error) { return nil, registryErr }
						},
						expectedErr: registryErr,
					},
				}

				for _, tc := range testCases {
					t.Run(tc.name, func(t *testing.T) {
						t.Parallel()
						h := newTestHarness(t, testCleanupTick)
						tc.setupMocks(h)
						item := h.newTestItem("req-dispatch-fail", testFlow, testTTL)
						dispatched, err := h.processor.dispatchItem(item)
						require.Error(t, err, "dispatchItem should return an error")
						assert.False(t, dispatched)
						assert.ErrorIs(t, err, tc.expectedErr, "The underlying registry error should be preserved")
					})
				}
			})

			t.Run("should not dispatch already finalized item", func(t *testing.T) {
				t.Parallel()
				// --- ARRANGE ---
				h := newTestHarness(t, testCleanupTick)
				item := h.newTestItem("req-already-finalized", testFlow, testTTL)
				item.FinalizeWithError(fmt.Errorf("%w: already done", types.ErrRejected))

				h.ManagedQueueFunc = func(flowcontrol.FlowKey) (contracts.ManagedQueue, error) {
					return &mocks.MockManagedQueue{
						RemoveFunc: func(flowcontrol.QueueItemHandle) (flowcontrol.QueueItemAccessor, error) {
							return item, nil
						},
					}, nil
				}

				// --- ACT ---
				dispatched, err := h.processor.dispatchItem(item)

				// --- ASSERT ---
				require.NoError(t, err, "dispatchItem should return no error for an already finalized item")
				assert.False(t, dispatched, "dispatchItem should report non-dispatch for an already finalized item")

				// Check the final state of the item itself - it should not have changed.
				finalState := item.FinalState()
				require.NotNil(t, finalState, "Item must be finalized")
				assert.Equal(t, types.QueueOutcomeRejectedOther, finalState.Outcome,
					"The item's final outcome should be RejectedOther")
				assert.ErrorContains(t, finalState.Err, "already done",
					"The error should be the one from the first Finalize call")
			})

			t.Run("should reserve before finalizing dispatch", func(t *testing.T) {
				t.Parallel()
				h := newTestHarness(t, testCleanupTick)
				item := h.newTestItem("req-reserved", testFlow, testTTL)
				q := h.addQueue(testFlow)
				require.NoError(t, q.Add(item))

				var reserved bool
				h.saturationDetector.ReserveDispatchFunc = func(requestID string) bool {
					require.Equal(t, "req-reserved", requestID)
					require.Nil(t, item.FinalState(), "reservation must precede dispatch finalization")
					reserved = true
					return true
				}

				dispatched, err := h.processor.dispatchItem(item)
				require.NoError(t, err)
				require.True(t, dispatched)
				require.True(t, reserved)
				require.Equal(t, types.QueueOutcomeDispatched, item.FinalState().Outcome)
			})

			t.Run("should release the reservation when the item is finalized during reserve", func(t *testing.T) {
				t.Parallel()
				h := newTestHarness(t, testCleanupTick)
				item := h.newTestItem("req-finalized-during-reserve", testFlow, testTTL)
				q := h.addQueue(testFlow)
				require.NoError(t, q.Add(item))

				h.saturationDetector.ReserveDispatchFunc = func(string) bool {
					item.FinalizeWithError(fmt.Errorf("%w: finalized during reserve", types.ErrRejected))
					return true
				}
				var released []string
				h.saturationDetector.ReleaseDispatchFunc = func(requestID string) bool {
					released = append(released, requestID)
					return true
				}

				dispatched, err := h.processor.dispatchItem(item)
				require.NoError(t, err)
				assert.False(t, dispatched)
				assert.Equal(t, types.QueueOutcomeRejectedOther, item.FinalState().Outcome,
					"The outcome set during reserve should be preserved")
				assert.Equal(t, []string{"req-finalized-during-reserve"}, released,
					"The reservation should be released exactly once")
			})
		})

		t.Run("cleanup and utility methods", func(t *testing.T) {
			t.Parallel()

			t.Run("should sweep externally finalized items", func(t *testing.T) {
				t.Parallel()
				// --- ARRANGE ---
				h := newTestHarness(t, testCleanupTick)
				item := h.newTestItem("req-external-finalized", testFlow, testTTL)
				q := h.addQueue(testFlow)
				require.NoError(t, q.Add(item), "Failed to add item to queue")

				// Externally finalize the item
				item.Finalize(context.Canceled)
				require.NotNil(t, item.FinalState(), "Item should be finalized")

				// --- ACT ---
				h.processor.sweepFinalizedItems()

				// --- ASSERT ---
				assert.Equal(t, 0, q.Len(), "Queue should be empty after sweep")
				finalState := item.FinalState()
				assert.Equal(t, types.QueueOutcomeEvictedContextCancelled, finalState.Outcome,
					"Outcome should be EvictedContextCancelled")
				assert.ErrorIs(t, finalState.Err, types.ErrContextCancelled, "Error should be ErrContextCancelled")

				// Verify the sweep path recorded the drop.
				assert.Equal(t, uint64(1), h.processor.dropCounts[types.QueueOutcomeEvictedContextCancelled].Load(),
					"Drop should be recorded for EvictedContextCancelled")
			})

			t.Run("should not sweep items not finalized", func(t *testing.T) {
				t.Parallel()
				// --- ARRANGE ---
				h := newTestHarness(t, testCleanupTick)
				item := h.newTestItem("req-not-finalized", testFlow, testTTL)
				q := h.addQueue(testFlow)
				require.NoError(t, q.Add(item), "Failed to add item to queue")

				// --- ACT ---
				h.processor.sweepFinalizedItems()

				// --- ASSERT ---
				assert.Equal(t, 1, q.Len(), "Queue should still contain the item")
				assert.Nil(t, item.FinalState(), "Item should not be finalized")
			})

			t.Run("should evict all items on shutdown", func(t *testing.T) {
				t.Parallel()
				// --- ARRANGE ---
				h := newTestHarness(t, testCleanupTick)
				item := h.newTestItem("req-pending", testFlow, testTTL)
				q := h.addQueue(testFlow)
				require.NoError(t, q.Add(item))

				// --- ACT ---
				h.processor.evictAll()

				// --- ASSERT ---
				assert.Equal(t, types.QueueOutcomeEvictedOther, item.FinalState().Outcome,
					"Item outcome should be EvictedOther")
				require.Error(t, item.FinalState().Err, "Item should have an error")
				assert.ErrorIs(t, item.FinalState().Err, types.ErrFlowControllerNotRunning,
					"Item error should be ErrFlowControllerNotRunning")
			})

			t.Run("should handle registry errors gracefully during concurrent processing", func(t *testing.T) {
				t.Parallel()
				// --- ARRANGE ---
				h := newTestHarness(t, testCleanupTick)
				h.AllOrderedPriorityLevelsFunc = func() []int { return []int{testFlow.Priority} }
				h.PriorityBandAccessorFunc = func(p int) (flowcontrol.PriorityBandAccessor, error) {
					return nil, errors.New("registry error")
				}

				// --- ACT & ASSERT ---
				// The test passes if this call completes without panicking.
				assert.NotPanics(t, func() {
					h.processor.processAllQueuesConcurrently("test", func(mq contracts.ManagedQueue, logger logr.Logger) {})
				}, "processAllQueuesConcurrently should not panic on registry errors")
			})

			t.Run("should process all queues with a worker pool", func(t *testing.T) {
				t.Parallel()
				// --- ARRANGE ---
				h := newTestHarness(t, testCleanupTick)

				// Create more queues than the fixed number of cleanup workers to ensure the pooling logic is exercised.
				const numQueues = maxCleanupWorkers + 5
				var processedCount atomic.Int32

				for i := range numQueues {
					key := flowcontrol.FlowKey{
						ID:       fmt.Sprintf("flow-%d", i),
						Priority: testFlow.Priority,
					}
					h.addQueue(key)
				}

				processFn := func(mq contracts.ManagedQueue, logger logr.Logger) {
					processedCount.Add(1)
				}

				// --- ACT ---
				h.processor.processAllQueuesConcurrently("test-worker-pool", processFn)

				// --- ASSERT ---
				assert.Equal(t, int32(numQueues), processedCount.Load(),
					"The number of processed queues should match the number created")
			})

			t.Run("should resolve ManagedQueue eagerly so late GC does not skip work", func(t *testing.T) {
				t.Parallel()
				// --- ARRANGE ---
				// Regression test: ManagedQueue must be resolved during IterateQueues
				// (Phase 1), not deferred to Phase 3 workers. A deferred lookup
				// races with flow GC which can delete the flow after collection.
				//
				// ManagedQueueFunc succeeds while IterateQueues is running and fails
				// after it returns, simulating GC firing between phases. With eager
				// resolution processFn is called; with deferred resolution it is not.
				h := newTestHarness(t, testCleanupTick)
				h.addQueue(testFlow)

				var iteratingDone atomic.Bool
				h.PriorityBandAccessorFunc = func(p int) (flowcontrol.PriorityBandAccessor, error) {
					h.mu.Lock()
					flowKeys := h.priorityFlows[p]
					h.mu.Unlock()

					band := &fwkfcmocks.MockPriorityBandAccessor{PriorityV: p}
					band.IterateQueuesFunc = func(cb func(fqa flowcontrol.FlowQueueAccessor) bool) {
						for _, key := range flowKeys {
							q, err := h.managedQueue(key)
							if err == nil && q != nil {
								mq := q.(*mocks.MockManagedQueue)
								if !cb(mq.FlowQueueAccessor()) {
									break
								}
							}
						}
						iteratingDone.Store(true)
					}
					return band, nil
				}

				h.ManagedQueueFunc = func(key flowcontrol.FlowKey) (contracts.ManagedQueue, error) {
					if iteratingDone.Load() {
						return nil, fmt.Errorf("failed to get managed queue for flow %q: %w",
							key, contracts.ErrFlowInstanceNotFound)
					}
					return h.managedQueue(key)
				}

				var processedCount atomic.Int32
				processFn := func(mq contracts.ManagedQueue, logger logr.Logger) {
					processedCount.Add(1)
				}

				// --- ACT ---
				h.processor.processAllQueuesConcurrently("test-eager-resolve", processFn)

				// --- ASSERT ---
				assert.Equal(t, int32(1), processedCount.Load(),
					"processFn must be called: ManagedQueue was resolved eagerly in Phase 1")
			})
		})
	})

	t.Run("Public API", func(t *testing.T) {
		t.Parallel()

		t.Run("Submit", func(t *testing.T) {
			t.Parallel()

			t.Run("should return ErrProcessorBusy when channel is full", func(t *testing.T) {
				t.Parallel()
				h := newTestHarness(t, testCleanupTick)
				h.processor.enqueueChan = make(chan *FlowItem, 1)
				h.processor.enqueueChan <- h.newTestItem("item-filler", testFlow, testTTL) // Fill the channel to capacity.

				// The next submit should be non-blocking and fail immediately.
				err := h.processor.Submit(h.newTestItem("item-to-reject", testFlow, testTTL))
				require.Error(t, err, "Submit must return an error when the channel is full")
				assert.ErrorIs(t, err, ErrProcessorBusy, "The returned error must be ErrProcessorBusy")
			})

			t.Run("should return ErrFlowControllerNotRunning if lifecycleCtx is cancelled", func(t *testing.T) {
				t.Parallel()
				h := newTestHarness(t, testCleanupTick)
				h.Start()
				h.Go()     // Ensure the Run loop has started
				h.cancel() // Cancel the lifecycle context
				h.Stop()   // Wait for the processor to fully stop

				item := h.newTestItem("item-ctx-cancel", testFlow, testTTL)
				err := h.processor.Submit(item)
				require.ErrorIs(t, err, types.ErrFlowControllerNotRunning,
					"Submit must return ErrFlowControllerNotRunning when lifecycleCtx is cancelled")
				assert.Nil(t, item.FinalState(), "Item should not be finalized by Submit")

				err = h.processor.SubmitOrBlock(context.Background(), item)
				require.ErrorIs(t, err, types.ErrFlowControllerNotRunning,
					"SubmitOrBlock must return ErrFlowControllerNotRunning when lifecycleCtx is cancelled")
				assert.Nil(t, item.FinalState(), "Item should not be finalized by SubmitOrBlock")
			})
		})

		t.Run("SubmitOrBlock", func(t *testing.T) {
			t.Parallel()

			t.Run("should block when channel is full and succeed when space becomes available", func(t *testing.T) {
				t.Parallel()
				h := newTestHarness(t, testCleanupTick)
				h.processor.enqueueChan = make(chan *FlowItem, 1)
				h.processor.enqueueChan <- h.newTestItem("item-filler", testFlow, testTTL) // Fill the channel to capacity.

				itemToSubmit := h.newTestItem("item-to-block", testFlow, testTTL)
				submitErr := make(chan error, 1)

				// Run `SubmitOrBlock` in a separate goroutine, as it will block.
				go func() {
					submitErr <- h.processor.SubmitOrBlock(context.Background(), itemToSubmit)
				}()

				// Prove that the call is blocking by ensuring it hasn't returned an error yet.
				time.Sleep(20 * time.Millisecond)
				require.Len(t, submitErr, 0, "SubmitOrBlock should be blocking and not have returned yet")
				<-h.processor.enqueueChan // Make space in the channel. This should unblock the goroutine.

				select {
				case err := <-submitErr:
					require.NoError(t, err, "SubmitOrBlock should succeed and return no error after being unblocked")
				case <-time.After(testWaitTimeout):
					t.Fatal("SubmitOrBlock did not return after space was made in the channel")
				}
			})

			t.Run("should unblock and return context error on cancellation", func(t *testing.T) {
				t.Parallel()
				h := newTestHarness(t, testCleanupTick)
				h.processor.enqueueChan = make(chan *FlowItem) // Use an unbuffered channel to guarantee the first send blocks.
				itemToSubmit := h.newTestItem("item-to-cancel", testFlow, testTTL)
				submitErr := make(chan error, 1)
				ctx, cancel := context.WithCancel(context.Background())

				// Run `SubmitOrBlock` in a separate goroutine, as it will block.
				go func() {
					submitErr <- h.processor.SubmitOrBlock(ctx, itemToSubmit)
				}()

				// Prove that the call is blocking.
				time.Sleep(20 * time.Millisecond)
				require.Len(t, submitErr, 0, "SubmitOrBlock should be blocking and not have returned yet")
				cancel() // Cancel the context. This should unblock the goroutine.

				select {
				case err := <-submitErr:
					require.Error(t, err, "SubmitOrBlock should return an error after context cancellation")
					assert.ErrorIs(t, err, context.Canceled, "The returned error must be context.Canceled")
				case <-time.After(testWaitTimeout):
					t.Fatal("SubmitOrBlock did not return after context was cancelled")
				}
			})

			t.Run("should reject immediately if shutting down", func(t *testing.T) {
				t.Parallel()
				h := newTestHarness(t, testCleanupTick)
				item := h.newTestItem("req-shutdown-reject", testFlow, testTTL)
				h.addQueue(testFlow)

				h.Start()
				h.Go()
				h.Stop() // Stop the processor, then immediately try to enqueue.
				err := h.processor.SubmitOrBlock(context.Background(), item)

				require.Error(t, err, "SubmitOrBlock should return an error when shutting down")
				assert.ErrorIs(t, err, types.ErrFlowControllerNotRunning, "The error should be ErrFlowControllerNotRunning")

				// Item should not be finalized by the processor
				assert.Nil(t, item.FinalState(), "Item should not be finalized by the processor")
			})
		})
	})
}

// TestProcessor_DropSummary verifies the periodic drop-count accounting introduced in #2101.
func TestProcessor_DropSummary(t *testing.T) {
	t.Parallel()

	// Verify that the dropCounts array is large enough to hold every QueueOutcome value.
	// If new outcomes are added in the future, this check will catch them at compile time.
	var _ = [types.NumQueueOutcomes]struct{}{}

	t.Run("capacity rejection increments counter", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, testCleanupTick)
		h.addQueue(testFlow)

		// Force capacity-full: band has 1 slot already used, CapacityRequests=1.
		h.CapacitySnapshotFunc = func(int) (contracts.CapacitySnapshot, error) {
			return contracts.CapacitySnapshot{
				Global: contracts.CapacityDimension{CapacityBytes: 1e9},
				Band:   contracts.CapacityDimension{CapacityRequests: 1, Len: 1},
			}, nil
		}

		item := h.newTestItem("req-cap", testFlow, testTTL)
		h.processor.enqueue(item)

		outcome, _ := h.waitForFinalization(item)
		require.Equal(t, types.QueueOutcomeRejectedCapacity, outcome)

		count := h.processor.dropCounts[types.QueueOutcomeRejectedCapacity].Load()
		assert.Equal(t, uint64(1), count, "RejectedCapacity counter should be 1 after one capacity rejection")
	})

	t.Run("counters reset after flush", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, testCleanupTick)
		h.addQueue(testFlow)

		// Force capacity-full.
		h.CapacitySnapshotFunc = func(int) (contracts.CapacitySnapshot, error) {
			return contracts.CapacitySnapshot{
				Global: contracts.CapacityDimension{CapacityBytes: 1e9},
				Band:   contracts.CapacityDimension{CapacityRequests: 1, Len: 1},
			}, nil
		}

		item := h.newTestItem("req-flush", testFlow, testTTL)
		h.processor.enqueue(item)
		h.waitForFinalization(item) //nolint:errcheck

		require.Equal(t, uint64(1), h.processor.dropCounts[types.QueueOutcomeRejectedCapacity].Load())

		// Flushing should zero out all counters.
		h.processor.flushDropSummary()
		assert.Equal(t, uint64(0), h.processor.dropCounts[types.QueueOutcomeRejectedCapacity].Load(),
			"Counter should be 0 after flush")
	})

	t.Run("multiple outcome types are counted independently", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, testCleanupTick)
		h.addQueue(testFlow)

		// Reject via capacity: band has 1 slot already used, CapacityRequests=1.
		h.CapacitySnapshotFunc = func(int) (contracts.CapacitySnapshot, error) {
			return contracts.CapacitySnapshot{
				Global: contracts.CapacityDimension{CapacityBytes: 1e9},
				Band:   contracts.CapacityDimension{CapacityRequests: 1, Len: 1},
			}, nil
		}
		for i := range 2 {
			item := h.newTestItem(fmt.Sprintf("req-multi-cap-%d", i), testFlow, testTTL)
			h.processor.enqueue(item)
			h.waitForFinalization(item) //nolint:errcheck
		}

		// Reject via configuration error (RejectedOther): fail the capacity lookup.
		h.CapacitySnapshotFunc = func(int) (contracts.CapacitySnapshot, error) {
			return contracts.CapacitySnapshot{}, errors.New("forced capacity lookup failure")
		}
		item := h.newTestItem("req-multi-other", testFlow, testTTL)
		h.processor.enqueue(item)
		h.waitForFinalization(item) //nolint:errcheck

		assert.Equal(t, uint64(2), h.processor.dropCounts[types.QueueOutcomeRejectedCapacity].Load(),
			"RejectedCapacity counter should be 2")
		assert.Equal(t, uint64(1), h.processor.dropCounts[types.QueueOutcomeRejectedOther].Load(),
			"RejectedOther counter should be 1")
	})

	t.Run("shutdown eviction counts unfinalized queued items exactly once", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, testCleanupTick)
		mockQueue := h.addQueue(testFlow)

		item := h.newTestItem("req-evict-shutdown", testFlow, testTTL)
		require.NoError(t, mockQueue.Add(item))
		require.Nil(t, item.FinalState(), "item must not be finalized before evictAll")

		// evictAll runs on shutdown to drain all queues.
		h.processor.evictAll()

		h.waitForFinalization(item) //nolint:errcheck

		assert.Equal(t, uint64(1), h.processor.dropCounts[types.QueueOutcomeEvictedOther].Load(),
			"evictAll should count the unfinalized queued item exactly once")
	})
}

// TestProcessor_QueueWaitBudget verifies that the queue-wait budget tracks the unavailability regime: the saturation
// budget while the pool has endpoints, the no-endpoint budget while it does not, re-evaluated as the request waits
// rather than fixed at admission.
func TestProcessor_QueueWaitBudget(t *testing.T) {
	t.Parallel()

	const (
		saturationTTL = 100 * time.Millisecond
		noEndpointTTL = 2 * time.Second
	)

	t.Run("budget in force", func(t *testing.T) {
		t.Parallel()

		base := time.Now()
		testCases := []struct {
			name string
			// itemTTL and noEndpointTTL default to the constants above when zero; use disabled to request an explicit
			// zero, which is what disables eviction in that regime.
			itemTTL       time.Duration
			noEndpointTTL time.Duration
			poolEmpty     bool
			// regimeAfter is how long after enqueue the regime last changed; zero means it never has.
			regimeAfter time.Duration
			elapsed     time.Duration
			wantExpired bool
		}{
			{
				name:        "SaturatedPool_HoldsWithinSaturationBudget",
				elapsed:     saturationTTL - time.Millisecond,
				wantExpired: false,
			},
			{
				name:        "SaturatedPool_ShedsAtSaturationBudget",
				elapsed:     saturationTTL,
				wantExpired: true,
			},
			{
				name:        "EmptyPool_HoldsPastSaturationBudget",
				poolEmpty:   true,
				elapsed:     noEndpointTTL - time.Millisecond,
				wantExpired: false,
			},
			{
				name:        "EmptyPool_ShedsAtNoEndpointBudget",
				poolEmpty:   true,
				elapsed:     noEndpointTTL,
				wantExpired: true,
			},
			{
				name:          "EmptyPool_ZeroBudgetWaitsIndefinitely",
				noEndpointTTL: -1, // Sentinel for an explicit zero; see the field comment.
				poolEmpty:     true,
				elapsed:       time.Hour,
				wantExpired:   false,
			},
			{
				name:        "SaturatedPool_ZeroBudgetWaitsIndefinitely",
				itemTTL:     -1, // Sentinel for an explicit zero; see the field comment.
				elapsed:     time.Hour,
				wantExpired: false,
			},
			{
				// The pool comes up long after the saturation budget would have elapsed. Charging against an already
				// spent budget would shed the request the instant it became dispatchable.
				name:        "PoolCameUp_StartsFreshSaturationBudget",
				regimeAfter: noEndpointTTL / 2,
				elapsed:     noEndpointTTL/2 + saturationTTL - time.Millisecond,
				wantExpired: false,
			},
			{
				name:        "PoolCameUp_ShedsAfterFreshSaturationBudget",
				regimeAfter: noEndpointTTL / 2,
				elapsed:     noEndpointTTL/2 + saturationTTL,
				wantExpired: true,
			},
			{
				// A regime change before the request arrived must not extend its budget.
				name:        "RegimeChangeBeforeEnqueue_DoesNotExtendBudget",
				regimeAfter: -saturationTTL,
				elapsed:     saturationTTL,
				wantExpired: true,
			},
		}

		for _, tc := range testCases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()

				itemTTL := saturationTTL
				if tc.itemTTL != 0 {
					itemTTL = max(tc.itemTTL, 0)
				}
				noEndpoint := noEndpointTTL
				if tc.noEndpointTTL != 0 {
					noEndpoint = max(tc.noEndpointTTL, 0)
				}
				var regimeSince time.Time
				if tc.regimeAfter != 0 {
					regimeSince = base.Add(tc.regimeAfter)
				}

				item := NewItem(context.Background(), fwkfcmocks.NewMockFlowControlRequest(100, "req-budget", testFlow), itemTTL, base, nil, logr.Discard())
				regime := &regimeSample{empty: tc.poolEmpty, since: regimeSince}
				expired := isExpired(item, base.Add(tc.elapsed), regime, noEndpoint)

				assert.Equal(t, tc.wantExpired, expired, "the budget in force decides whether the request is shed")
			})
		}
	})

	t.Run("expiry error carries the regime sentinels", func(t *testing.T) {
		t.Parallel()

		saturated := expiryError(false)
		assert.ErrorIs(t, saturated, types.ErrEvicted, "saturation expiry should classify as an eviction")
		assert.ErrorIs(t, saturated, types.ErrTTLExpired, "saturation expiry should carry the TTL sentinel")
		assert.NotErrorIs(t, saturated, types.ErrNoEndpoints, "saturation expiry must not claim unavailability")

		empty := expiryError(true)
		assert.ErrorIs(t, empty, types.ErrEvicted, "no-endpoint expiry should classify as an eviction")
		assert.ErrorIs(t, empty, types.ErrTTLExpired, "no-endpoint expiry should carry the TTL sentinel")
		assert.ErrorIs(t, empty, types.ErrNoEndpoints, "no-endpoint expiry should carry the no-endpoints sentinel")
	})

	t.Run("sweep holds a queued request across a scale-from-zero", func(t *testing.T) {
		t.Parallel()
		// --- ARRANGE ---
		h := newTestHarness(t, testCleanupTick)
		h.processor.noEndpointRequestTTL = noEndpointTTL
		h.processor.regime.Store(&regimeSample{empty: true})

		item := h.newTestItem("req-cold-start", testFlow, testShortTTL)
		q := h.addQueue(testFlow)
		require.NoError(t, q.Add(item), "Failed to add item to queue")

		// --- ACT & ASSERT ---
		// Well past the saturation budget, but the pool is empty, so the cold-start budget governs.
		h.clock.Step(2 * testShortTTL)
		h.processor.sweepFinalizedItems()
		assert.Nil(t, item.FinalState(), "an empty pool must not shed against the saturation budget")
		assert.Equal(t, 1, q.Len(), "the item should still be queued")

		// The pool comes up. The request only now became dispatchable, so it gets a fresh saturation budget.
		h.processor.regime.Store(&regimeSample{empty: false, since: h.clock.Now()})
		h.processor.sweepFinalizedItems()
		assert.Nil(t, item.FinalState(), "a request must not be shed the moment it becomes dispatchable")

		h.clock.Step(testShortTTL)
		h.processor.sweepFinalizedItems()
		require.NotNil(t, item.FinalState(), "the fresh saturation budget should have elapsed")
		assert.Equal(t, types.QueueOutcomeEvictedTTL, item.FinalState().Outcome,
			"a shed under a non-empty pool is backpressure, not unavailability")
		assert.Equal(t, 0, q.Len(), "the evicted item should be swept from the queue")
	})

	t.Run("sweep sheds an empty-pool request as unavailability", func(t *testing.T) {
		t.Parallel()
		// --- ARRANGE ---
		h := newTestHarness(t, testCleanupTick)
		h.processor.noEndpointRequestTTL = testShortTTL
		h.processor.regime.Store(&regimeSample{empty: true})

		// The saturation budget is long; only the no-endpoint budget can shed this request.
		item := h.newTestItem("req-no-endpoints", testFlow, testTTL)
		q := h.addQueue(testFlow)
		require.NoError(t, q.Add(item), "Failed to add item to queue")

		// --- ACT ---
		h.clock.Step(testShortTTL)
		h.processor.sweepFinalizedItems()

		// --- ASSERT ---
		require.NotNil(t, item.FinalState(), "the no-endpoint budget should have elapsed")
		finalState := item.FinalState()
		assert.Equal(t, types.QueueOutcomeEvictedNoEndpoints, finalState.Outcome,
			"Outcome should be EvictedNoEndpoints")
		assert.ErrorIs(t, finalState.Err, types.ErrEvicted, "Error should wrap ErrEvicted")
		assert.ErrorIs(t, finalState.Err, types.ErrTTLExpired, "Error should wrap ErrTTLExpired")
		assert.ErrorIs(t, finalState.Err, types.ErrNoEndpoints, "Error should wrap ErrNoEndpoints")
		assert.Equal(t, 0, q.Len(), "the evicted item should be swept from the queue")
		assert.Equal(t, uint64(1), h.processor.dropCounts[types.QueueOutcomeEvictedNoEndpoints].Load(),
			"Drop should be recorded for EvictedNoEndpoints")
	})

	t.Run("dispatch cycle timestamps the regime change", func(t *testing.T) {
		t.Parallel()
		// --- ARRANGE ---
		h := newTestHarness(t, testCleanupTick)
		h.addQueue(testFlow)
		ctx := context.Background()

		// --- ACT & ASSERT ---
		// The harness pool is non-empty; the first cycle establishes the regime without recording a change.
		h.processor.dispatchCycle(ctx)
		assert.False(t, h.processor.regime.Load().empty, "the harness pool starts non-empty")
		assert.Zero(t, h.processor.regime.Load().since, "settling on the initial regime is not a change")

		// The pool scales to zero.
		h.clock.Step(testShortTTL)
		h.endpointCandidates.Candidates = nil
		h.processor.dispatchCycle(ctx)
		require.True(t, h.processor.regime.Load().empty, "the pool should now read as empty")
		scaledDown := h.processor.regime.Load().since
		assert.Equal(t, h.clock.Now(), scaledDown, "the regime change should be timestamped")

		// A cycle that does not change the regime leaves the timestamp alone, so the budget keeps running.
		h.clock.Step(testShortTTL)
		h.processor.dispatchCycle(ctx)
		assert.Equal(t, scaledDown, h.processor.regime.Load().since,
			"an unchanged regime must not restart the budget")
	})
}

// roleEndpoints returns one endpoint per role; an empty role yields an endpoint without the role label.
func roleEndpoints(roles ...string) []fwkdl.Endpoint {
	endpoints := make([]fwkdl.Endpoint, 0, len(roles))
	for _, role := range roles {
		var meta *fwkdl.EndpointMetadata
		if role != "" {
			meta = &fwkdl.EndpointMetadata{Labels: map[string]string{bylabel.RoleLabel: role}}
		}
		endpoints = append(endpoints, fwkdl.NewEndpoint(meta, nil))
	}
	return endpoints
}

// Every present stage reads 0.2, so only a required stage without endpoints can gate the queued item.
func TestProcessor_RequiredStages_Dispatch(t *testing.T) {
	t.Parallel()
	both := []string{flowcontrol.SaturationStagePrefill, flowcontrol.SaturationStageDecode}
	for _, tc := range []struct {
		name           string
		required       []string
		roles          []string
		wantDispatched bool
	}{
		{"prefill_required_and_missing", both, []string{bylabel.RoleDecode}, false},
		{"decode_required_and_missing", both, []string{bylabel.RolePrefill}, false},
		{"prefill_missing_and_not_required", []string{flowcontrol.SaturationStageDecode}, []string{bylabel.RoleDecode}, true},
		{"none_required_unlabeled_pool", nil, []string{""}, true},
		{"none_required_decode_only_pool", nil, []string{bylabel.RoleDecode}, true},
		{"both_required_and_present", both, []string{bylabel.RolePrefill, bylabel.RoleDecode}, true},
		{"both_required_interleaved_endpoint", both, []string{bylabel.RolePrefillDecode}, true},
		{"both_required_empty_pool_read_from_detector", both, nil, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			h := newTestHarness(t, testCleanupTick, withRequiredStages(tc.required...))
			require.NoError(t, h.addQueue(testFlow).Add(h.newTestItem("item-1", testFlow, testTTL)))
			h.endpointCandidates.Candidates = roleEndpoints(tc.roles...)
			h.saturationDetector.SaturationFunc = func(context.Context, []fwkdl.Endpoint) float64 { return 0.2 }

			assert.Equal(t, tc.wantDispatched, h.processor.dispatchCycle(t.Context()))
		})
	}
}

// A request is queued on an empty pool at 0 s and a decode endpoint appears at 120 s. The detector reports 1.0, so
// the request stays queued and only its queue-wait budget differs: defaultRequestTTL is 60 s, noEndpointRequestTTL
// is 300 s.
func TestProcessor_RequiredStages_QueueWaitBudget(t *testing.T) {
	t.Parallel()
	both := []string{flowcontrol.SaturationStagePrefill, flowcontrol.SaturationStageDecode}
	for _, tc := range []struct {
		name             string
		required         []string
		prefillAt150s    bool
		wantExpiry       time.Duration
		wantFinalOutcome types.QueueOutcome
	}{
		{"none_required", nil, false, 180 * time.Second, types.QueueOutcomeEvictedTTL},
		{"prefill_required_and_missing", both, false, 300 * time.Second, types.QueueOutcomeEvictedNoEndpoints},
		{"prefill_required_and_present_at_150s", both, true, 210 * time.Second, types.QueueOutcomeEvictedTTL},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			h := newTestHarness(t, testCleanupTick, withRequiredStages(tc.required...))
			h.processor.noEndpointRequestTTL = 300 * time.Second
			h.saturationDetector.SaturationFunc = func(context.Context, []fwkdl.Endpoint) float64 { return 1.0 }
			h.endpointCandidates.Candidates = nil
			start := h.clock.Now()
			item := h.newTestItem("queued", testFlow, 60*time.Second)
			require.NoError(t, h.addQueue(testFlow).Add(item))
			require.False(t, h.processor.dispatchCycle(t.Context()))

			h.clock.Step(120 * time.Second)
			h.endpointCandidates.Candidates = roleEndpoints(bylabel.RoleDecode)
			require.False(t, h.processor.dispatchCycle(t.Context()))
			if tc.prefillAt150s {
				h.clock.Step(30 * time.Second)
				h.endpointCandidates.Candidates = roleEndpoints(bylabel.RoleDecode, bylabel.RolePrefill)
				require.False(t, h.processor.dispatchCycle(t.Context()))
			}

			h.clock.Step(tc.wantExpiry - h.clock.Since(start) - time.Millisecond)
			h.processor.sweepFinalizedItems()
			require.Nil(t, item.FinalState(), "the request must still be queued 1 ms before the expected expiry")
			h.clock.Step(time.Millisecond)
			h.processor.sweepFinalizedItems()
			require.NotNil(t, item.FinalState())
			assert.Equal(t, tc.wantFinalOutcome, item.FinalState().Outcome)
		})
	}
}

func TestProcessor_RequiredStages_CapacityRejection(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name        string
		required    []string
		wantOutcome types.QueueOutcome
	}{
		{"prefill_required_and_missing", []string{flowcontrol.SaturationStagePrefill}, types.QueueOutcomeRejectedNoEndpoints},
		{"prefill_missing_and_not_required", nil, types.QueueOutcomeRejectedCapacity},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			h := newTestHarness(t, testCleanupTick, withRequiredStages(tc.required...))
			h.addQueue(testFlow)
			h.endpointCandidates.Candidates = roleEndpoints(bylabel.RoleDecode)
			h.processor.dispatchCycle(t.Context())
			h.CapacitySnapshotFunc = func(int) (contracts.CapacitySnapshot, error) {
				return contracts.CapacitySnapshot{Band: contracts.CapacityDimension{CapacityBytes: 50}}, nil
			}

			item := h.newTestItem("req-full-queue", testFlow, testTTL)
			h.processor.enqueue(item)
			require.NotNil(t, item.FinalState())
			assert.Equal(t, tc.wantOutcome, item.FinalState().Outcome)
		})
	}
}

// TestProcessor_OldestQueuedRequestAge verifies the gauge the cleanup sweep exports per priority band: the wait of the
// oldest item the sweep leaves queued in any of the band's flows, 0 for a band that holds none, and no series for a
// band the registry removed.
func TestProcessor_OldestQueuedRequestAge(t *testing.T) {
	t.Parallel()
	metrics.Register()

	h := newTestHarness(t, testCleanupTick)
	// The gauge is keyed by pool, and every other harness in the package records under the default pool name.
	h.processor.poolName = t.Name()

	flowB := flowcontrol.FlowKey{ID: "flow-b", Priority: testFlow.Priority}
	flowC := flowcontrol.FlowKey{ID: "flow-c", Priority: testFlow.Priority}
	lowFlow := flowcontrol.FlowKey{ID: "flow-low", Priority: 5}
	qA, qB, qC, qLow := h.addQueue(testFlow), h.addQueue(flowB), h.addQueue(flowC), h.addQueue(lowFlow)

	enqueue := func(q *mocks.MockManagedQueue, age, ttl time.Duration) *FlowItem {
		req := fwkfcmocks.NewMockFlowControlRequest(100, "req", q.FlowKeyV)
		item := NewItem(t.Context(), req, ttl, h.clock.Now().Add(-age), h.clock, logr.Discard())
		require.NoError(t, q.Add(item))
		return item
	}
	enqueue(qA, 5*time.Second, testTTL)
	enqueue(qB, 9*time.Second, testTTL).Finalize(context.Canceled) // Swept: already finalized.
	enqueue(qB, 9*time.Second, testShortTTL)                       // Swept: its queue-wait budget is spent.
	enqueue(qB, 2*time.Second, testTTL)
	// The oldest left in band 10: between newer items of its own queue, in the flow scanned between the other two.
	enqueue(qB, 7*time.Second, testTTL)
	enqueue(qB, 4*time.Second, testTTL)
	enqueue(qC, 6*time.Second, testTTL)
	enqueue(qLow, 3*time.Second, testTTL)

	h.processor.sweepFinalizedItems()
	assert.Equal(t, map[string]float64{"10": 7, "5": 3}, oldestQueuedRequestAges(t, t.Name()),
		"a band should report its oldest live item, wherever it sits in its queue and whichever flow holds it")

	qA.Drain()
	qB.Drain()
	qC.Drain()
	h.AllOrderedPriorityLevelsFunc = func() []int { return []int{testFlow.Priority} }

	h.processor.sweepFinalizedItems()
	assert.Equal(t, map[string]float64{"10": 0}, oldestQueuedRequestAges(t, t.Name()),
		"a drained band should read 0 and a removed band should lose its series")
}

// oldestQueuedRequestAges returns the llm_d_epp_flow_control_oldest_queued_request_age_seconds gauge of every
// priority band recorded for inferencePool, keyed by the priority label.
func oldestQueuedRequestAges(t *testing.T, inferencePool string) map[string]float64 {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	ages := map[string]float64{}
	for _, mf := range families {
		if mf.GetName() != "llm_d_epp_flow_control_oldest_queued_request_age_seconds" {
			continue
		}
		for _, m := range mf.GetMetric() {
			labels := map[string]string{}
			for _, lp := range m.GetLabel() {
				labels[lp.GetName()] = lp.GetValue()
			}
			if labels["inference_pool"] == inferencePool {
				ages[labels["priority"]] = m.GetGauge().GetValue()
			}
		}
	}
	return ages
}

func TestProcessor_RetryAfterHintOnCapacityRejection(t *testing.T) {
	t.Parallel()

	t.Run("contended_drain_projects_retry_after", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, testCleanupTick)
		q := h.addQueue(testFlow)
		ctx := t.Context()

		h.CapacitySnapshotFunc = func(int) (contracts.CapacitySnapshot, error) {
			n := uint64(q.Len())
			return contracts.CapacitySnapshot{
				Band:   contracts.CapacityDimension{Len: n, CapacityRequests: 1, CapacityBytes: 1e9},
				Global: contracts.CapacityDimension{Len: n, CapacityRequests: 10, CapacityBytes: 1e9},
			}, nil
		}

		// Seed three contended dispatches spaced 3s, 1s, 1s:
		// EWMA updates 3.0 -> 2.4 -> 1.98s (ceil = 2s), whereas omitting recordDispatch
		// folds all three busy windows into a 5s retained stall.
		for i, gap := range []time.Duration{3 * time.Second, 1 * time.Second, 1 * time.Second} {
			h.saturationDetector.SaturationFunc = func(context.Context, []fwkdl.Endpoint) float64 { return 1.0 }
			h.processor.enqueue(h.newTestItem(fmt.Sprintf("req-seed-%d", i), testFlow, testTTL))
			assert.False(t, h.processor.dispatchCycle(ctx))

			h.clock.Step(gap)
			h.saturationDetector.SaturationFunc = func(context.Context, []fwkdl.Endpoint) float64 { return 0.0 }
			assert.True(t, h.processor.dispatchCycle(ctx))
		}

		// Re-saturate, park a filler, and reject an overflow item.
		h.saturationDetector.SaturationFunc = func(context.Context, []fwkdl.Endpoint) float64 { return 1.0 }
		h.processor.enqueue(h.newTestItem("req-filler", testFlow, testTTL))
		assert.False(t, h.processor.dispatchCycle(ctx))

		overflow := h.newTestItem("req-overflow", testFlow, testTTL)
		h.processor.enqueue(overflow)

		state := overflow.FinalState()
		require.NotNil(t, state)
		assert.Equal(t, types.QueueOutcomeRejectedCapacity, state.Outcome)
		assert.ErrorIs(t, state.Err, types.ErrRejected)
		assert.ErrorIs(t, state.Err, types.ErrQueueAtCapacity)
		var capErr *types.QueueCapacityError
		require.ErrorAs(t, state.Err, &capErr)
		assert.Equal(t, 2*time.Second, capErr.RetryAfterHint)
	})

	t.Run("pass_through_dispatch_produces_zero_hint", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, testCleanupTick)
		q := h.addQueue(testFlow)
		ctx := t.Context()

		h.CapacitySnapshotFunc = func(int) (contracts.CapacitySnapshot, error) {
			n := uint64(q.Len())
			return contracts.CapacitySnapshot{
				Band:   contracts.CapacityDimension{Len: n, CapacityRequests: 1, CapacityBytes: 1e9},
				Global: contracts.CapacityDimension{Len: n, CapacityRequests: 10, CapacityBytes: 1e9},
			}, nil
		}

		// Enqueue into an idle unsaturated band so the item dispatches in the same cycle.
		h.saturationDetector.SaturationFunc = func(context.Context, []fwkdl.Endpoint) float64 { return 0.0 }
		h.processor.enqueue(h.newTestItem("req-passthrough-1", testFlow, testTTL))
		assert.True(t, h.processor.dispatchCycle(ctx))
		h.clock.Step(3 * time.Second)
		h.processor.enqueue(h.newTestItem("req-passthrough-2", testFlow, testTTL))
		assert.True(t, h.processor.dispatchCycle(ctx))

		// Saturate, park a filler, and reject an overflow item immediately: pass-throughs left no estimate.
		h.saturationDetector.SaturationFunc = func(context.Context, []fwkdl.Endpoint) float64 { return 1.0 }
		h.processor.enqueue(h.newTestItem("req-filler", testFlow, testTTL))
		assert.False(t, h.processor.dispatchCycle(ctx))

		overflow := h.newTestItem("req-overflow", testFlow, testTTL)
		h.processor.enqueue(overflow)

		state := overflow.FinalState()
		require.NotNil(t, state)
		assert.Equal(t, types.QueueOutcomeRejectedCapacity, state.Outcome)
		var capErr *types.QueueCapacityError
		require.ErrorAs(t, state.Err, &capErr)
		assert.Zero(t, capErr.RetryAfterHint)
	})

	t.Run("per_flow_limit_omits_queue_capacity_error", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, testCleanupTick)
		q := h.addQueue(testFlow)
		ctx := t.Context()

		h.CapacitySnapshotFunc = func(int) (contracts.CapacitySnapshot, error) {
			n := uint64(q.Len())
			return contracts.CapacitySnapshot{
				Band:               contracts.CapacityDimension{Len: n, CapacityRequests: 10, CapacityBytes: 1e9},
				Global:             contracts.CapacityDimension{Len: n, CapacityRequests: 10, CapacityBytes: 1e9},
				MaxRequestsPerFlow: 1,
			}, nil
		}

		h.saturationDetector.SaturationFunc = func(context.Context, []fwkdl.Endpoint) float64 { return 1.0 }
		h.processor.enqueue(h.newTestItem("req-filler", testFlow, testTTL))
		assert.False(t, h.processor.dispatchCycle(ctx))

		h.clock.Step(5 * time.Second)
		overflow := h.newTestItem("req-flow-limit", testFlow, testTTL)
		h.processor.enqueue(overflow)

		state := overflow.FinalState()
		require.NotNil(t, state)
		assert.Equal(t, types.QueueOutcomeRejectedCapacity, state.Outcome)
		assert.ErrorIs(t, state.Err, types.ErrFlowAtCapacity)
		var capErr *types.QueueCapacityError
		assert.NotErrorAs(t, state.Err, &capErr)
	})

	t.Run("oversized_item_produces_zero_hint", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, testCleanupTick)
		h.addQueue(testFlow)
		ctx := t.Context()

		oversized := h.newTestItem("req-oversized", testFlow, testTTL)
		capBytes := oversized.OriginalRequest().ByteSize() - 1
		h.CapacitySnapshotFunc = func(int) (contracts.CapacitySnapshot, error) {
			return contracts.CapacitySnapshot{
				Band:   contracts.CapacityDimension{Len: 1, ByteSize: capBytes, CapacityBytes: capBytes},
				Global: contracts.CapacityDimension{Len: 1, ByteSize: capBytes, CapacityBytes: 1e9},
			}, nil
		}
		h.saturationDetector.SaturationFunc = func(context.Context, []fwkdl.Endpoint) float64 { return 1.0 }
		h.processor.dispatchCycle(ctx)
		h.clock.Step(5 * time.Second)

		h.processor.enqueue(oversized)

		state := oversized.FinalState()
		require.NotNil(t, state)
		assert.Equal(t, types.QueueOutcomeRejectedCapacity, state.Outcome)
		var capErr *types.QueueCapacityError
		require.ErrorAs(t, state.Err, &capErr)
		assert.Zero(t, capErr.RetryAfterHint)
	})
}

// fakeBandSelectionPolicy ranks bands in a fixed order and records the priorities reported back to it.
// An empty order leaves the framework's pre-filled identity permutation in place.
type fakeBandSelectionPolicy struct {
	order      []int
	dispatched []int
}

func (f *fakeBandSelectionPolicy) TypedName() plugin.TypedName {
	return plugin.TypedName{Type: "fake-band-selection-policy", Name: "fake"}
}

func (f *fakeBandSelectionPolicy) Rank(_ context.Context, _ flowcontrol.BandSelectionParameters, order []int) {
	if len(f.order) != len(order) {
		return
	}
	copy(order, f.order)
}

func (f *fakeBandSelectionPolicy) RecordDispatch(_ context.Context, priority int) {
	f.dispatched = append(f.dispatched, priority)
}

// capacityStages returns the stage label of every llm_d_epp_flow_control_detector_capacity
// series recorded for detector.
func capacityStages(t *testing.T, detector string) []string {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	var stages []string
	for _, mf := range families {
		if mf.GetName() != "llm_d_epp_flow_control_detector_capacity" {
			continue
		}
		for _, m := range mf.GetMetric() {
			labels := map[string]string{}
			for _, lp := range m.GetLabel() {
				labels[lp.GetName()] = lp.GetValue()
			}
			if labels["detector"] == detector {
				stages = append(stages, labels["stage"])
			}
		}
	}
	return stages
}

func TestProcessor_RequestBodyRetentionLifecycle(t *testing.T) {
	t.Parallel()

	newTrackedCtx := func() (context.Context, *atomic.Int32) {
		var refs atomic.Int32
		ctx := fwkrequest.WithRequestBodyRetention(context.Background(), func() func() {
			refs.Add(1)
			return sync.OnceFunc(func() { refs.Add(-1) })
		})
		return ctx, &refs
	}

	t.Run("cancelled queued item stays retained until sweepFinalizedItems", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, testCleanupTick)
		h.addQueue(testFlow)
		ctx, refs := newTrackedCtx()
		req := fwkfcmocks.NewMockFlowControlRequest(100, "req-cancel", testFlow)
		item := NewItem(ctx, req, testTTL, h.clock.Now(), h.clock, logr.Discard())
		require.Equal(t, int32(1), refs.Load())

		h.processor.enqueue(item)
		require.Equal(t, int32(1), refs.Load())

		// Client cancellation finalizes the item while it remains in the queue.
		item.Finalize(context.Canceled)
		require.Equal(t, int32(1), refs.Load(), "reservation must stay held until the processor sweeps the item")

		h.processor.sweepFinalizedItems()
		require.Zero(t, refs.Load(), "sweeping finalized item must release the reservation")
	})

	t.Run("rejected enqueue releases immediately", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, testCleanupTick)
		h.addQueue(testFlow)
		ctx, refs := newTrackedCtx()
		req := fwkfcmocks.NewMockFlowControlRequest(100, "req-pre-finalized", testFlow)
		item := NewItem(ctx, req, testTTL, h.clock.Now(), h.clock, logr.Discard())
		item.Finalize(context.Canceled)

		h.processor.enqueue(item)
		require.Zero(t, refs.Load())
	})

	t.Run("dispatchItem releases reservation on removal", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, testCleanupTick)
		h.addQueue(testFlow)
		ctx, refs := newTrackedCtx()
		req := fwkfcmocks.NewMockFlowControlRequest(100, "req-dispatch", testFlow)
		item := NewItem(ctx, req, testTTL, h.clock.Now(), h.clock, logr.Discard())

		h.processor.enqueue(item)
		require.Equal(t, int32(1), refs.Load())
		dispatched, err := h.processor.dispatchItem(item)
		require.NoError(t, err)
		require.True(t, dispatched)
		require.Zero(t, refs.Load())
	})

	t.Run("shutdown releases both queued and buffered items", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, testCleanupTick)
		h.addQueue(testFlow)
		ctxQueued, refsQueued := newTrackedCtx()
		queuedItem := NewItem(ctxQueued, fwkfcmocks.NewMockFlowControlRequest(100, "req-queued", testFlow), testTTL, h.clock.Now(), h.clock, logr.Discard())
		h.processor.enqueue(queuedItem)

		ctxBuffered, refsBuffered := newTrackedCtx()
		bufferedItem := NewItem(ctxBuffered, fwkfcmocks.NewMockFlowControlRequest(100, "req-buffered", testFlow), testTTL, h.clock.Now(), h.clock, logr.Discard())
		require.NoError(t, h.processor.Submit(bufferedItem))

		h.processor.shutdown()
		require.Zero(t, refsQueued.Load())
		require.Zero(t, refsBuffered.Load())
	})
}

func newConcurrencyDetectorForTest(t *testing.T, name, params string) flowcontrol.SaturationDetector {
	t.Helper()
	handle := plugin.NewEppHandle(t.Context(), nil, plugin.WithMetricsRecorder(prometheus.NewRegistry()))
	p, err := concurrency.ConcurrencyDetectorFactory(name, plugin.StrictDecoder([]byte(params)), handle)
	require.NoError(t, err)
	return p.(flowcontrol.SaturationDetector)
}

func newFreshEndpointForTest() fwkdl.Endpoint {
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID: k8stypes.NamespacedName{Name: "pod-0", Namespace: "default"},
	}, nil)
	ep.UpdateMetrics(&fwkdl.Metrics{
		UpdateTime: time.Now(),
	})
	return ep
}

func TestProcessor_BurstDrain(t *testing.T) {
	t.Parallel()

	t.Run("drains_until_saturated_then_resumes_as_capacity_frees", func(t *testing.T) {
		t.Parallel()
		synctest.Test(t, func(t *testing.T) {
			sd := newConcurrencyDetectorForTest(t, "conc-req", `{"concurrencyMode":"requests","maxConcurrency":5}`)
			tracker, ok := sd.(flowcontrol.DispatchReservationTracker)
			require.True(t, ok)

			h := newTestHarness(t, time.Hour, withSaturationDetector(sd))
			h.endpointCandidates.Candidates = []fwkdl.Endpoint{newFreshEndpointForTest()}
			q := h.addQueue(testFlow)

			items := make([]*FlowItem, 10)
			for i := range items {
				items[i] = h.newTestItem(fmt.Sprintf("req-%d", i), testFlow, testTTL)
				require.NoError(t, q.Add(items[i]))
			}

			h.Start()
			defer h.Stop()
			h.Go()
			synctest.Wait()

			// First tick drains up to capacity (5) and stops once pending reservations saturate the pool.
			h.clock.Step(time.Millisecond)
			synctest.Wait()
			assert.Equal(t, 5, q.Len(), "one tick should drain up to detector capacity")
			for i := range 5 {
				require.NotNil(t, items[i].FinalState())
				assert.Equal(t, types.QueueOutcomeDispatched, items[i].FinalState().Outcome)
			}
			for i := 5; i < 10; i++ {
				assert.Nil(t, items[i].FinalState(), "item %d should remain queued while saturated", i)
			}

			// Releasing 3 real ID-keyed reservations frees 3 slots for the next tick.
			for i := range 3 {
				require.True(t, tracker.ReleaseDispatch(fmt.Sprintf("req-%d", i)))
			}
			h.clock.Step(time.Millisecond)
			synctest.Wait()
			assert.Equal(t, 2, q.Len(), "second tick should drain the 3 newly freed slots")

			// Releasing the remaining reservations drains the rest on the next tick.
			for i := 3; i < 8; i++ {
				require.True(t, tracker.ReleaseDispatch(fmt.Sprintf("req-%d", i)))
			}
			h.clock.Step(time.Millisecond)
			synctest.Wait()
			assert.Equal(t, 0, q.Len(), "third tick should drain remaining items")
		})
	})

	t.Run("caps_single_tick_burst_and_resumes_next_tick", func(t *testing.T) {
		t.Parallel()
		synctest.Test(t, func(t *testing.T) {
			det := &mockSaturationDetector{
				ReservationsBoundSaturationFunc: func() bool { return true },
			}
			h := newTestHarness(t, time.Hour, withSaturationDetector(det))
			q := h.addQueue(testFlow)

			const overflow = 5
			const total = maxDispatchesPerTick + overflow
			for i := range total {
				require.NoError(t, q.Add(h.newTestItem(fmt.Sprintf("req-%d", i), testFlow, testTTL)))
			}

			h.Start()
			defer h.Stop()
			h.Go()
			synctest.Wait()

			h.clock.Step(time.Millisecond)
			synctest.Wait()
			assert.Equal(t, overflow, q.Len(), "first tick must stop at maxDispatchesPerTick")

			h.clock.Step(time.Millisecond)
			synctest.Wait()
			assert.Equal(t, 0, q.Len(), "second tick must drain the remaining items")
		})
	})

	t.Run("continues_past_finalized_zombie_items", func(t *testing.T) {
		t.Parallel()
		synctest.Test(t, func(t *testing.T) {
			sd := newConcurrencyDetectorForTest(t, "conc-zombie", `{"concurrencyMode":"requests","maxConcurrency":5}`)
			h := newTestHarness(t, time.Hour, withSaturationDetector(sd))
			h.endpointCandidates.Candidates = []fwkdl.Endpoint{newFreshEndpointForTest()}
			q := h.addQueue(testFlow)

			items := make([]*FlowItem, 6)
			for i := range items {
				items[i] = h.newTestItem(fmt.Sprintf("req-%d", i), testFlow, testTTL)
				require.NoError(t, q.Add(items[i]))
			}
			// Mark both the head item and a mid-queue item as externally canceled zombies.
			items[0].Finalize(context.Canceled)
			items[2].Finalize(context.Canceled)

			h.Start()
			defer h.Stop()
			h.Go()
			synctest.Wait()

			h.clock.Step(time.Millisecond)
			synctest.Wait()

			assert.Equal(t, 0, q.Len(), "burst must skip finalized zombies and drain all live items in one tick")
			for _, idx := range []int{0, 2} {
				require.NotNil(t, items[idx].FinalState())
				assert.Equal(t, types.QueueOutcomeEvictedContextCancelled, items[idx].FinalState().Outcome)
			}
			for _, idx := range []int{1, 3, 4, 5} {
				require.NotNil(t, items[idx].FinalState())
				assert.Equal(t, types.QueueOutcomeDispatched, items[idx].FinalState().Outcome)
			}
			assert.Equal(t, uint64(2), h.processor.dropCounts[types.QueueOutcomeEvictedContextCancelled].Load(),
				"each cleared zombie must be recorded as a drop")
		})
	})

	t.Run("preserves_priority_order_and_drain_estimator_state", func(t *testing.T) {
		t.Parallel()
		synctest.Test(t, func(t *testing.T) {
			sd := newConcurrencyDetectorForTest(t, "conc-prio", `{"concurrencyMode":"requests","maxConcurrency":5}`)
			bandPolicy := &fakeBandSelectionPolicy{}
			h := newTestHarness(t, time.Hour, withSaturationDetector(sd))
			h.processor.bandSelectionPolicy = bandPolicy
			h.endpointCandidates.Candidates = []fwkdl.Endpoint{newFreshEndpointForTest()}

			highFlow := flowcontrol.FlowKey{ID: "high", Priority: 20}
			lowFlow := flowcontrol.FlowKey{ID: "low", Priority: 5}
			qHigh := h.addQueue(highFlow)
			qLow := h.addQueue(lowFlow)

			h.CapacitySnapshotFunc = func(priority int) (contracts.CapacitySnapshot, error) {
				highLen := uint64(qHigh.Len())
				lowLen := uint64(qLow.Len())
				bandLen := lowLen
				if priority == highFlow.Priority {
					bandLen = highLen
				}
				return contracts.CapacitySnapshot{
					Band:   contracts.CapacityDimension{Len: bandLen, CapacityRequests: 10, CapacityBytes: 1e9},
					Global: contracts.CapacityDimension{Len: highLen + lowLen, CapacityRequests: 20, CapacityBytes: 1e9},
				}, nil
			}

			for i := range 3 {
				require.NoError(t, qHigh.Add(h.newTestItem(fmt.Sprintf("high-%d", i), highFlow, testTTL)))
				require.NoError(t, qLow.Add(h.newTestItem(fmt.Sprintf("low-%d", i), lowFlow, testTTL)))
			}

			h.Start()
			defer h.Stop()
			h.Go()
			synctest.Wait()

			h.clock.Step(time.Millisecond)
			synctest.Wait()

			assert.Equal(t, 0, qHigh.Len(), "high priority band should drain completely first")
			assert.Equal(t, 1, qLow.Len(), "low priority band should dispatch remaining 2 slots")
			assert.Equal(t, []int{20, 20, 20, 5, 5}, bandPolicy.dispatched,
				"bandSelectionPolicy must observe every dispatch in strict priority order")
			assert.False(t, h.processor.drain.perBand[highFlow.Priority].busy,
				"drained high-priority band must transition to idle")
			assert.True(t, h.processor.drain.perBand[lowFlow.Priority].busy,
				"partially drained low-priority band must remain busy")
		})
	})

	t.Run("yields_when_enqueue_channel_has_pending_item", func(t *testing.T) {
		t.Parallel()
		det := &mockSaturationDetector{
			ReservationsBoundSaturationFunc: func() bool { return true },
		}
		h := newTestHarness(t, time.Hour, withSaturationDetector(det))
		q := h.addQueue(testFlow)

		for i := range 10 {
			require.NoError(t, q.Add(h.newTestItem(fmt.Sprintf("req-%d", i), testFlow, testTTL)))
		}
		h.processor.enqueueChan <- h.newTestItem("req-arriving", testFlow, testTTL)

		h.processor.dispatchTick(t.Context())
		assert.Equal(t, 9, q.Len(), "a burst must yield after one dispatch when enqueueChan is non-empty")
	})

	t.Run("stops_immediately_when_context_is_canceled", func(t *testing.T) {
		t.Parallel()
		det := &mockSaturationDetector{
			ReservationsBoundSaturationFunc: func() bool { return true },
		}
		h := newTestHarness(t, time.Hour, withSaturationDetector(det))
		q := h.addQueue(testFlow)

		for i := range 5 {
			require.NoError(t, q.Add(h.newTestItem(fmt.Sprintf("req-%d", i), testFlow, testTTL)))
		}

		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		h.processor.dispatchTick(ctx)
		assert.Equal(t, 5, q.Len(), "a burst must not dispatch when context is already canceled")
	})

	t.Run("stops_mid_burst_when_context_is_canceled", func(t *testing.T) {
		t.Parallel()
		ctx, cancel := context.WithCancel(t.Context())
		var count int
		det := &mockSaturationDetector{
			ReservationsBoundSaturationFunc: func() bool { return true },
			ReserveDispatchFunc: func(string) bool {
				count++
				if count == 3 {
					cancel()
				}
				return true
			},
		}
		h := newTestHarness(t, time.Hour, withSaturationDetector(det))
		q := h.addQueue(testFlow)

		for i := range 10 {
			require.NoError(t, q.Add(h.newTestItem(fmt.Sprintf("req-%d", i), testFlow, testTTL)))
		}

		h.processor.dispatchTick(ctx)
		assert.Equal(t, 7, q.Len(), "a burst must stop after context cancellation mid-burst")
	})
}

func TestProcessor_BurstDrain_TimeBudget(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name           string
		stepCost       time.Duration
		wantDispatched int
	}{
		{name: "free_steps_stop_at_dispatch_cap", stepCost: 0, wantDispatched: maxDispatchesPerTick},
		{name: "stops_when_budget_is_spent", stepCost: burstDrainTimeBudget / 5, wantDispatched: 5},
		{name: "completes_step_that_crosses_budget", stepCost: burstDrainTimeBudget * 2 / 3, wantDispatched: 2},
		{name: "dispatches_once_when_step_exceeds_budget", stepCost: 2 * burstDrainTimeBudget, wantDispatched: 1},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			det := &mockSaturationDetector{
				ReservationsBoundSaturationFunc: func() bool { return true },
			}
			h := newTestHarness(t, time.Hour, withSaturationDetector(det))
			det.ReserveDispatchFunc = func(string) bool {
				h.clock.Step(tc.stepCost)
				return true
			}
			q := h.addQueue(testFlow)

			const total = maxDispatchesPerTick + 5
			for i := range total {
				require.NoError(t, q.Add(h.newTestItem(fmt.Sprintf("req-%d", i), testFlow, testTTL)))
			}

			h.processor.dispatchTick(t.Context())
			assert.Equal(t, total-tc.wantDispatched, q.Len(),
				"a burst must stop at the dispatch cap or after the step that spends the time budget")
		})
	}
}

func TestProcessor_BurstDrain_DetectorGating(t *testing.T) {
	t.Parallel()

	// Queue strictly more items than maxCapacity so bursting rows must stop on
	// reservation-driven saturation rather than draining an empty queue.
	const (
		maxCapacity = 4
		queuedItems = 6
	)

	newUtilization := func(name string) flowcontrol.SaturationDetector {
		t.Helper()
		handle := plugin.NewEppHandle(t.Context(), nil, plugin.WithMetricsRecorder(prometheus.NewRegistry()))
		p, err := utilization.UtilizationDetectorFactory(name,
			plugin.StrictDecoder([]byte(`{"queueDepthThreshold":5,"kvCacheUtilThreshold":0.8}`)), handle)
		require.NoError(t, err)
		return p.(flowcontrol.SaturationDetector)
	}
	newComposite := func(name string, childNames []string, children []flowcontrol.SaturationDetector) flowcontrol.SaturationDetector {
		t.Helper()
		handle := plugin.NewEppHandle(t.Context(), nil, plugin.WithMetricsRecorder(prometheus.NewRegistry()))
		for i, childName := range childNames {
			handle.AddPlugin(childName, children[i])
		}
		raw, err := json.Marshal(map[string][]string{"detectors": childNames})
		require.NoError(t, err)
		p, err := composite.MaxSaturationDetectorFactory(name, plugin.StrictDecoder(raw), handle)
		require.NoError(t, err)
		return p.(flowcontrol.SaturationDetector)
	}

	tests := []struct {
		name               string
		detector           flowcontrol.SaturationDetector
		wantDispatchedTick int
	}{
		{
			name:               "unbounded_detector_paces_one_per_tick",
			detector:           &fwkfcmocks.MockSaturationDetector{SaturationV: 0.0},
			wantDispatchedTick: 1,
		},
		{
			name: "reservations_not_bounding_paces_one_per_tick",
			detector: &mockSaturationDetector{
				ReservationsBoundSaturationFunc: func() bool { return false },
			},
			wantDispatchedTick: 1,
		},
		{
			name:               "concurrency_requests_mode_bursts_to_capacity",
			detector:           newConcurrencyDetectorForTest(t, "conc-req", `{"concurrencyMode":"requests","maxConcurrency":4}`),
			wantDispatchedTick: maxCapacity,
		},
		{
			name:               "concurrency_tokens_mode_paces_one_per_tick",
			detector:           newConcurrencyDetectorForTest(t, "conc-tok", `{"concurrencyMode":"tokens","maxTokenConcurrency":1000}`),
			wantDispatchedTick: 1,
		},
		{
			name:               "concurrency_hybrid_mode_paces_one_per_tick",
			detector:           newConcurrencyDetectorForTest(t, "conc-hyb", `{"concurrencyMode":"hybrid","maxConcurrency":4,"maxTokenConcurrency":1000}`),
			wantDispatchedTick: 1,
		},
		{
			name: "composite_all_tracking_bursts_to_capacity",
			detector: newComposite("comp-all", []string{"conc-1", "conc-2"}, []flowcontrol.SaturationDetector{
				newConcurrencyDetectorForTest(t, "conc-1", `{"concurrencyMode":"requests","maxConcurrency":4}`),
				newConcurrencyDetectorForTest(t, "conc-2", `{"concurrencyMode":"requests","maxConcurrency":4}`),
			}),
			wantDispatchedTick: maxCapacity,
		},
		{
			name: "composite_mixed_paces_one_per_tick",
			detector: newComposite("comp-mixed", []string{"conc-1", "util-1"}, []flowcontrol.SaturationDetector{
				newConcurrencyDetectorForTest(t, "conc-1", `{"concurrencyMode":"requests","maxConcurrency":4}`),
				newUtilization("util-1"),
			}),
			wantDispatchedTick: 1,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			synctest.Test(t, func(t *testing.T) {
				h := newTestHarness(t, time.Hour, withSaturationDetector(tc.detector))
				h.endpointCandidates.Candidates = []fwkdl.Endpoint{newFreshEndpointForTest()}

				q := h.addQueue(testFlow)
				for i := range queuedItems {
					require.NoError(t, q.Add(h.newTestItem(fmt.Sprintf("req-%d", i), testFlow, testTTL)))
				}

				h.Start()
				defer h.Stop()
				h.Go()
				synctest.Wait()

				h.clock.Step(time.Millisecond)
				synctest.Wait()

				assert.Equal(t, queuedItems-tc.wantDispatchedTick, q.Len(),
					"dispatched count in a single tick must match the detector and capacity")
			})
		})
	}
}

// capacityReporterDetector is a saturation detector that also implements flowcontrol.EndpointCapacityReporter,
// returning fixed per-source capacity sums.
type capacityReporterDetector struct {
	flowcontrol.SaturationDetector
	requests map[flowcontrol.CapacitySource]int64
	tokens   map[flowcontrol.CapacitySource]int64
}

func (m *capacityReporterDetector) EndpointCapacity([]fwkdl.Endpoint) (map[flowcontrol.CapacitySource]int64, map[flowcontrol.CapacitySource]int64) {
	return m.requests, m.tokens
}

// liveCapacityRegistry wraps the harness registry mock and records the live intake capacity the
// processor publishes.
type liveCapacityRegistry struct {
	*mocks.MockRegistryDataPlane
	live    atomic.Uint64
	updates atomic.Int64
}

func (r *liveCapacityRegistry) SetLiveRequestCapacity(capacity uint64) {
	r.live.Store(capacity)
	r.updates.Add(1)
}

func TestProcessor_PoolCapacitySampling(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sd := newConcurrencyDetectorForTest(t, "capacity-sampling", `{"concurrencyMode":"requests","maxConcurrency":10}`)
		h := newTestHarness(t, time.Hour, withSaturationDetector(sd))
		h.endpointCandidates.Candidates = []fwkdl.Endpoint{newFreshEndpointForTest()}
		reg := &liveCapacityRegistry{MockRegistryDataPlane: h.MockRegistryDataPlane}
		h.processor.registry = reg
		q := h.addQueue(testFlow)
		for i := range 4 {
			require.NoError(t, q.Add(h.newTestItem(fmt.Sprintf("req-%d", i), testFlow, testTTL)))
		}

		h.Start()
		defer h.Stop()
		h.Go()
		synctest.Wait()
		assert.EqualValues(t, 10, reg.live.Load(), "capacity must be available before the first arrival")

		require.NoError(t, h.processor.Submit(h.newTestItem("arrival", testFlow, testTTL)))
		synctest.Wait()
		require.Equal(t, 4, q.Len())
		assert.EqualValues(t, 1, reg.updates.Load(), "arrival must reuse the startup sample")

		h.clock.Step(time.Millisecond)
		synctest.Wait()
		require.Zero(t, q.Len())
		assert.EqualValues(t, 2, reg.updates.Load(), "the entire burst needs one sample")

		h.endpointCandidates.Candidates = nil
		h.clock.Step(idleDispatchInterval)
		synctest.Wait()
		assert.Zero(t, reg.live.Load(), "idle ticks must clear capacity when the pool scales to zero")
		assert.EqualValues(t, 3, reg.updates.Load())
	})
}

// poolCapacityTestPoolName is the inference pool the pool-capacity gauge test records under. A
// unique name isolates the test's series from other tests in the package that run the real
// concurrency detector under the harness pool name.
const poolCapacityTestPoolName = "pool-capacity-metrics-test"

// poolCapacityGaugeValue reads one series of the given flow_control_pool_capacity_* gauge for
// poolCapacityTestPoolName and the given capacity_source. It returns -1 when the series is absent.
func poolCapacityGaugeValue(t *testing.T, metric, source string) float64 {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, f := range families {
		if f.GetName() != metric {
			continue
		}
		for _, m := range f.GetMetric() {
			labels := map[string]string{}
			for _, l := range m.GetLabel() {
				labels[l.GetName()] = l.GetValue()
			}
			if labels["inference_pool"] == poolCapacityTestPoolName && labels["capacity_source"] == source {
				return m.GetGauge().GetValue()
			}
		}
	}
	return -1
}

// TestProcessor_PoolCapacityMetrics covers the flow_control_pool_capacity_* gauges: a saturation
// detector that reports endpoint capacity produces one series per capacity source and unit, and a
// detector that does not produce none. The subtests run sequentially because they share the
// Prometheus registry state.
func TestProcessor_PoolCapacityMetrics(t *testing.T) {
	t.Parallel()
	metrics.Register()

	t.Run("reporting detector produces one series per source", func(t *testing.T) {
		h := newTestHarness(t, testCleanupTick)
		h.processor.poolName = poolCapacityTestPoolName
		h.processor.saturationDetector = &capacityReporterDetector{
			SaturationDetector: h.saturationDetector,
			requests: map[flowcontrol.CapacitySource]int64{
				flowcontrol.CapacitySourceOverride: 30,
				flowcontrol.CapacitySourceEngine:   512,
				flowcontrol.CapacitySourceConfig:   20,
				flowcontrol.CapacitySourceDefault:  100,
			},
			tokens: map[flowcontrol.CapacitySource]int64{
				flowcontrol.CapacitySourceOverride: 3000,
				flowcontrol.CapacitySourceEngine:   0,
				flowcontrol.CapacitySourceConfig:   2000,
				flowcontrol.CapacitySourceDefault:  1000000,
			},
		}

		liveRegistry := &liveCapacityRegistry{MockRegistryDataPlane: h.MockRegistryDataPlane}
		h.processor.registry = liveRegistry
		h.processor.recordPoolCapacity(h.endpointCandidates.Candidates)

		require.Equal(t, uint64(662), liveRegistry.live.Load(),
			"the processor publishes the summed request capacity across all sources")

		for _, source := range []string{"override", "engine", "config", "default"} {
			require.Equalf(t, map[string]float64{
				"override": 30,
				"engine":   512,
				"config":   20,
				"default":  100,
			}[source], poolCapacityGaugeValue(t, "llm_d_epp_flow_control_pool_capacity_requests", source),
				"requests gauge for %s", source)
			require.Equalf(t, map[string]float64{
				"override": 3000,
				"engine":   0,
				"config":   2000,
				"default":  1000000,
			}[source], poolCapacityGaugeValue(t, "llm_d_epp_flow_control_pool_capacity_tokens", source),
				"tokens gauge for %s", source)
		}
	})

	t.Run("detector without capacity reporting produces no series", func(t *testing.T) {
		metrics.Reset()
		h := newTestHarness(t, testCleanupTick)
		h.processor.poolName = poolCapacityTestPoolName

		liveRegistry := &liveCapacityRegistry{MockRegistryDataPlane: h.MockRegistryDataPlane}
		h.processor.registry = liveRegistry
		h.processor.recordPoolCapacity(h.endpointCandidates.Candidates)

		require.Zero(t, liveRegistry.live.Load(),
			"a detector that does not report capacity publishes nothing")
		require.Equal(t, -1.0, poolCapacityGaugeValue(t, "llm_d_epp_flow_control_pool_capacity_requests", "config"),
			"a detector that does not report capacity records no series")
		require.Equal(t, -1.0, poolCapacityGaugeValue(t, "llm_d_epp_flow_control_pool_capacity_tokens", "config"),
			"a detector that does not report capacity records no series")
	})
}

// globalUtilizationTestPoolName is the inference pool the global utilization test records
// under. A unique name isolates the test's series from other tests in the package.
const globalUtilizationTestPoolName = "global-utilization-gone-pool"

// globalUtilizationValue reads the all-bands capacity utilization gauge for the given metric and
// globalUtilizationTestPoolName. It returns -1 when the series is absent.
func globalUtilizationValue(t *testing.T, metric string) float64 {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, f := range families {
		if f.GetName() != metric {
			continue
		}
		for _, m := range f.GetMetric() {
			for _, l := range m.GetLabel() {
				if l.GetName() == "inference_pool" && l.GetValue() == globalUtilizationTestPoolName {
					return m.GetGauge().GetValue()
				}
			}
		}
	}
	return -1
}

// TestProcessor_GlobalCapacityUtilizationGone covers the all-bands utilization gauges when the
// global capacity goes away, for example the live intake capacity when the pool scales to zero:
// the series is deleted instead of keeping its last sample.
func TestProcessor_GlobalCapacityUtilizationGone(t *testing.T) {
	metrics.Register()

	h := newTestHarness(t, testCleanupTick)
	h.processor.poolName = globalUtilizationTestPoolName
	h.addQueue(testFlow)
	h.CapacitySnapshotFunc = func(int) (contracts.CapacitySnapshot, error) {
		return contracts.CapacitySnapshot{
			Global: contracts.CapacityDimension{Len: 3, ByteSize: 50, CapacityRequests: 4, CapacityBytes: 100},
			Band:   contracts.CapacityDimension{Len: 3, ByteSize: 50, CapacityRequests: 4, CapacityBytes: 100},
		}, nil
	}

	h.processor.recordCapacityUtilization()
	require.Equal(t, 0.75, globalUtilizationValue(t, "llm_d_epp_flow_control_global_capacity_utilization_requests"))
	require.Equal(t, 0.5, globalUtilizationValue(t, "llm_d_epp_flow_control_global_capacity_utilization_bytes"))

	// The global capacity goes away: the gauges must be deleted rather than keep the last sample.
	h.CapacitySnapshotFunc = func(int) (contracts.CapacitySnapshot, error) {
		return contracts.CapacitySnapshot{
			Global: contracts.CapacityDimension{Len: 3, ByteSize: 50},
			Band:   contracts.CapacityDimension{Len: 3, ByteSize: 50, CapacityRequests: 5000},
		}, nil
	}
	h.processor.recordCapacityUtilization()
	require.Equal(t, -1.0, globalUtilizationValue(t, "llm_d_epp_flow_control_global_capacity_utilization_requests"),
		"the request utilization series is deleted when the global request capacity goes away")
	require.Equal(t, -1.0, globalUtilizationValue(t, "llm_d_epp_flow_control_global_capacity_utilization_bytes"),
		"the byte utilization series is deleted when the global byte capacity goes away")

	// Reinserting the series makes a second delete observable while both limits remain unset.
	metrics.RecordFlowControlGlobalCapacityUtilizationRequests(globalUtilizationTestPoolName, 0.25)
	metrics.RecordFlowControlGlobalCapacityUtilizationBytes(globalUtilizationTestPoolName, 0.5)
	t.Cleanup(func() {
		metrics.DeleteFlowControlGlobalCapacityUtilizationRequests(globalUtilizationTestPoolName)
		metrics.DeleteFlowControlGlobalCapacityUtilizationBytes(globalUtilizationTestPoolName)
	})
	h.processor.recordCapacityUtilization()
	assert.Equal(t, 0.25, globalUtilizationValue(t, "llm_d_epp_flow_control_global_capacity_utilization_requests"))
	assert.Equal(t, 0.5, globalUtilizationValue(t, "llm_d_epp_flow_control_global_capacity_utilization_bytes"))
}

func TestProcessor_StarvationProtection(t *testing.T) {
	t.Parallel()

	keyHigh := flowcontrol.FlowKey{ID: "flow-high", Priority: 100}
	keyMid := flowcontrol.FlowKey{ID: "flow-mid", Priority: 50}
	keyLow := flowcontrol.FlowKey{ID: "flow-low", Priority: 10}

	t.Run("disabled_preserves_strict_priority", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, testCleanupTick)
		qHigh := h.addQueue(keyHigh)
		qLow := h.addQueue(keyLow)

		lowItem := h.newTestItem("low-0", keyLow, testTTL)
		require.NoError(t, qLow.Add(lowItem))

		const highStreamCount = 50
		highDispatched := 0
		lowDispatchedBeforeDrain := 0
		for n := range highStreamCount {
			highItem := h.newTestItem(fmt.Sprintf("high-%d", n), keyHigh, testTTL)
			require.NoError(t, qHigh.Add(highItem))

			require.True(t, h.processor.dispatchCycle(context.Background()))
			if highItem.FinalState() != nil && highItem.FinalState().Outcome == types.QueueOutcomeDispatched {
				highDispatched++
			}
			if lowItem.FinalState() != nil && lowItem.FinalState().Outcome == types.QueueOutcomeDispatched {
				lowDispatchedBeforeDrain++
			}
			h.clock.Step(10 * time.Millisecond)
		}

		assert.Equal(t, highStreamCount, highDispatched, "all 50 dispatches should serve the higher priority band")
		assert.Equal(t, 0, lowDispatchedBeforeDrain, "low-priority item must not preempt when starvation protection is disabled")
		assert.Nil(t, lowItem.FinalState(), "low-priority item should remain queued until high-priority traffic drains")

		require.True(t, h.processor.dispatchCycle(context.Background()))
		require.NotNil(t, lowItem.FinalState())
		assert.Equal(t, types.QueueOutcomeDispatched, lowItem.FinalState().Outcome)
	})

	t.Run("continuous_high_priority_stream_promotes_starved_low_priority", func(t *testing.T) {
		t.Parallel()
		const (
			threshold       = 100 * time.Millisecond
			step            = 10 * time.Millisecond
			highStreamCount = 50
		)
		h := newTestHarness(t, testCleanupTick, withStarvationProtectionThreshold(threshold))
		qHigh := h.addQueue(keyHigh)
		qLow := h.addQueue(keyLow)

		policy := &fakeBandSelectionPolicy{}
		h.processor.bandSelectionPolicy = policy

		lowEnqueuedAt := h.clock.Now()
		lowItem := h.newTestItem("low-starved", keyLow, testTTL)
		require.NoError(t, qLow.Add(lowItem))

		lowDispatchedCycle := -1
		var lowWait time.Duration
		for n := range highStreamCount {
			highItem := h.newTestItem(fmt.Sprintf("high-%d", n), keyHigh, testTTL)
			require.NoError(t, qHigh.Add(highItem))

			require.True(t, h.processor.dispatchCycle(context.Background()))
			if lowDispatchedCycle == -1 && lowItem.FinalState() != nil {
				require.Equal(t, types.QueueOutcomeDispatched, lowItem.FinalState().Outcome)
				lowDispatchedCycle = n
				lowWait = h.clock.Now().Sub(lowEnqueuedAt)
			}
			h.clock.Step(step)
		}

		assert.Equal(t, 10, lowDispatchedCycle, "low-priority item should be promoted on the cycle its wait reaches the threshold")
		assert.Equal(t, threshold, lowWait, "promoted item wait should be bounded by the threshold")
		assert.Equal(t, keyLow.Priority, policy.dispatched[lowDispatchedCycle],
			"bandSelectionPolicy must record the promoted band's dispatch")
		assert.Equal(t, 1, qHigh.Len(), "one high-priority item should remain queued after low-priority took one slot")
	})

	t.Run("promotes_longest_starved_and_breaks_ties_by_order", func(t *testing.T) {
		t.Parallel()
		const threshold = 100 * time.Millisecond
		h := newTestHarness(t, testCleanupTick, withStarvationProtectionThreshold(threshold))
		qHigh := h.addQueue(keyHigh)
		qMid := h.addQueue(keyMid)
		qLow := h.addQueue(keyLow)

		lowOldest := h.newTestItem("low-oldest", keyLow, testTTL)
		require.NoError(t, qLow.Add(lowOldest))

		h.clock.Step(20 * time.Millisecond)
		midTied := h.newTestItem("mid-tied", keyMid, testTTL)
		lowTied := h.newTestItem("low-tied", keyLow, testTTL)
		require.NoError(t, qMid.Add(midTied))
		require.NoError(t, qLow.Add(lowTied))

		h.clock.Step(100 * time.Millisecond)
		highFresh := h.newTestItem("high-fresh", keyHigh, testTTL)
		require.NoError(t, qHigh.Add(highFresh))

		// At t=120ms: lowOldest waited 120ms, midTied & lowTied waited 100ms, highFresh waited 0ms.
		require.True(t, h.processor.dispatchCycle(context.Background()))
		require.NotNil(t, lowOldest.FinalState())
		assert.Equal(t, types.QueueOutcomeDispatched, lowOldest.FinalState().Outcome,
			"longest-starved item should dispatch first")

		// Next cycle: midTied and lowTied are tied at 100ms wait; higher-ranked band (mid) wins.
		require.True(t, h.processor.dispatchCycle(context.Background()))
		require.NotNil(t, midTied.FinalState())
		assert.Equal(t, types.QueueOutcomeDispatched, midTied.FinalState().Outcome,
			"equal starvation wait should break ties by band selection order")

		// Next cycle: lowTied is still starved at 100ms while highFresh is at 0ms.
		require.True(t, h.processor.dispatchCycle(context.Background()))
		require.NotNil(t, lowTied.FinalState())
		assert.Equal(t, types.QueueOutcomeDispatched, lowTied.FinalState().Outcome)

		// Finally no starved items remain and highFresh dispatches normally.
		require.True(t, h.processor.dispatchCycle(context.Background()))
		require.NotNil(t, highFresh.FinalState())
		assert.Equal(t, types.QueueOutcomeDispatched, highFresh.FinalState().Outcome)
	})

	t.Run("respects_saturation_and_usage_limit_ceilings", func(t *testing.T) {
		t.Parallel()
		const threshold = 50 * time.Millisecond
		h := newTestHarness(t, testCleanupTick, withStarvationProtectionThreshold(threshold))
		qHigh := h.addQueue(keyHigh)
		qLow := h.addQueue(keyLow)

		lowItem := h.newTestItem("low-gated", keyLow, testTTL)
		require.NoError(t, qLow.Add(lowItem))

		h.clock.Step(100 * time.Millisecond)
		highItem := h.newTestItem("high-open", keyHigh, testTTL)
		require.NoError(t, qHigh.Add(highItem))

		sat := 0.7
		h.saturationDetector.SaturationFunc = func(_ context.Context, _ []fwkdl.Endpoint) float64 {
			return sat
		}
		h.processor.usageLimitPolicy = usagelimits.NewPolicyFunc("gate-low",
			func(_ context.Context, _ float64, priorities []int, ceilings []float64) {
				for i, p := range priorities {
					if p == keyLow.Priority {
						ceilings[i] = 0.5
						continue
					}
					ceilings[i] = 1.0
				}
			})

		// Low band is gated (0.7 >= 0.5) so it must not be promoted despite waiting past threshold.
		require.True(t, h.processor.dispatchCycle(context.Background()))
		require.NotNil(t, highItem.FinalState())
		assert.Equal(t, types.QueueOutcomeDispatched, highItem.FinalState().Outcome)
		assert.Nil(t, lowItem.FinalState(), "gated band must not bypass UsageLimitPolicy ceiling")

		// Full pool saturation blocks promotion even when ceilings allow it.
		sat = 1.0
		highItem2 := h.newTestItem("high-blocked", keyHigh, testTTL)
		require.NoError(t, qHigh.Add(highItem2))
		assert.False(t, h.processor.dispatchCycle(context.Background()))
		assert.Nil(t, lowItem.FinalState())
		assert.Nil(t, highItem2.FinalState())
	})

	t.Run("skips_expired_ttl_and_cancelled_head_items", func(t *testing.T) {
		t.Parallel()
		const (
			threshold = 50 * time.Millisecond
			shortTTL  = 80 * time.Millisecond
		)
		h := newTestHarness(t, testCleanupTick, withStarvationProtectionThreshold(threshold))
		qHigh := h.addQueue(keyHigh)
		qMid := h.addQueue(keyMid)
		qLow := h.addQueue(keyLow)

		expiredLow := h.newTestItem("low-expired", keyLow, shortTTL)
		cancelledMid := h.newTestItem("mid-cancelled", keyMid, testTTL)
		require.NoError(t, qLow.Add(expiredLow))
		require.NoError(t, qMid.Add(cancelledMid))
		cancelledMid.Finalize(context.Canceled)

		// Advance past shortTTL so expiredLow is expired while cancelledMid is already finalized.
		h.clock.Step(90 * time.Millisecond)
		highFresh := h.newTestItem("high-live", keyHigh, testTTL)
		require.NoError(t, qHigh.Add(highFresh))

		require.True(t, h.processor.dispatchCycle(context.Background()))
		require.NotNil(t, highFresh.FinalState())
		assert.Equal(t, types.QueueOutcomeDispatched, highFresh.FinalState().Outcome,
			"expired and cancelled head items must not preempt live higher-priority work")
		assert.Nil(t, expiredLow.FinalState(), "expired item remains awaiting cleanup sweep")

		h.processor.sweepFinalizedItems()
		require.NotNil(t, expiredLow.FinalState())
		assert.Equal(t, types.QueueOutcomeEvictedTTL, expiredLow.FinalState().Outcome)
		assert.ErrorIs(t, expiredLow.FinalState().Err, types.ErrTTLExpired)
		assert.Zero(t, qLow.Len())
		assert.Zero(t, qMid.Len())
	})

	t.Run("handles_concurrent_finalization_during_promoted_dispatch", func(t *testing.T) {
		t.Parallel()
		const threshold = 50 * time.Millisecond
		h := newTestHarness(t, testCleanupTick, withStarvationProtectionThreshold(threshold))
		qHigh := h.addQueue(keyHigh)
		qLow := h.addQueue(keyLow)

		lowItem := h.newTestItem("low-raced", keyLow, testTTL)
		require.NoError(t, qLow.Add(lowItem))

		h.clock.Step(100 * time.Millisecond)
		highItem := h.newTestItem("high-live", keyHigh, testTTL)
		require.NoError(t, qHigh.Add(highItem))

		h.saturationDetector.ReserveDispatchFunc = func(string) bool {
			lowItem.Finalize(context.Canceled)
			return true
		}
		var released []string
		h.saturationDetector.ReleaseDispatchFunc = func(requestID string) bool {
			released = append(released, requestID)
			return true
		}
		policy := &fakeBandSelectionPolicy{}
		h.processor.bandSelectionPolicy = policy

		assert.False(t, h.processor.dispatchCycle(context.Background()))
		assert.Empty(t, policy.dispatched, "lost dispatch race on a promoted item must not record a dispatch")
		assert.Equal(t, []string{"low-raced"}, released)
		assert.Equal(t, uint64(1), h.processor.dropCounts[types.QueueOutcomeEvictedContextCancelled].Load())
		assert.Nil(t, highItem.FinalState())
	})

	t.Run("promotes_starved_flow_within_same_band", func(t *testing.T) {
		t.Parallel()
		const threshold = 50 * time.Millisecond
		h := newTestHarness(t, testCleanupTick, withStarvationProtectionThreshold(threshold))

		keyA := flowcontrol.FlowKey{ID: "flow-a", Priority: 10}
		keyB := flowcontrol.FlowKey{ID: "flow-b", Priority: 10}
		qA := h.addQueue(keyA)
		qB := h.addQueue(keyB)

		// Bias intra-band fairness exclusively toward flow-b.
		h.fairnessPolicyPick = func(_ context.Context, _ flowcontrol.PriorityBandAccessor) (flowcontrol.FlowQueueAccessor, error) {
			if qB.Len() > 0 {
				return qB.FlowQueueAccessor(), nil
			}
			return qA.FlowQueueAccessor(), nil
		}

		starvedA := h.newTestItem("a-starved", keyA, testTTL)
		require.NoError(t, qA.Add(starvedA))

		h.clock.Step(60 * time.Millisecond)
		freshB := h.newTestItem("b-fresh", keyB, testTTL)
		require.NoError(t, qB.Add(freshB))

		require.True(t, h.processor.dispatchCycle(context.Background()))
		require.NotNil(t, starvedA.FinalState())
		assert.Equal(t, types.QueueOutcomeDispatched, starvedA.FinalState().Outcome,
			"aged head item in flow-a should be promoted ahead of fresh flow-b")
		assert.Nil(t, freshB.FinalState())
	})

	t.Run("ignores_zero_enqueue_time", func(t *testing.T) {
		t.Parallel()
		const threshold = 50 * time.Millisecond
		h := newTestHarness(t, testCleanupTick, withStarvationProtectionThreshold(threshold))
		qHigh := h.addQueue(keyHigh)
		qLow := h.addQueue(keyLow)

		zeroTimeLow := NewItem(context.Background(), fwkfcmocks.NewMockFlowControlRequest(100, "low-zero-time", keyLow),
			testTTL, time.Time{}, h.clock, logr.Discard())
		require.NoError(t, qLow.Add(zeroTimeLow))
		highItem := h.newTestItem("high-normal", keyHigh, testTTL)
		require.NoError(t, qHigh.Add(highItem))

		require.True(t, h.processor.dispatchCycle(context.Background()))
		require.NotNil(t, highItem.FinalState())
		assert.Equal(t, types.QueueOutcomeDispatched, highItem.FinalState().Outcome,
			"an item with a zero enqueue time must not preempt higher-priority traffic")
		assert.Nil(t, zeroTimeLow.FinalState())
	})
}

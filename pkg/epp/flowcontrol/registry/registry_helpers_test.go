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

package registry

import (
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	testclock "k8s.io/utils/clock/testing"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/queue"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
)

const (
	// highPriority is the priority level for the "High" priority band in the test harness config.
	highPriority int = 20
	// lowPriority is the priority level for the "Low" priority band in the test harness config.
	lowPriority int = 10
	// nonExistentPriority is a priority that is known not to exist in the test harness config.
	nonExistentPriority int = 99
)

// --- Test Harness and Mocks ---

// testHarness holds all components for a `registry` test.
type testHarness struct {
	t                *testing.T
	registry         *FlowRegistry
	highPriorityKey1 flowcontrol.FlowKey
	highPriorityKey2 flowcontrol.FlowKey
	lowPriorityKey   flowcontrol.FlowKey
}

// newTestHarness initializes a `testHarness` with a default configuration.
func newTestHarness(t *testing.T) *testHarness {
	t.Helper()

	globalConfig, err := NewConfig(
		newTestPriorityBandPolicyDefaults(),
		WithPriorityBand(&PriorityBandConfig{Priority: highPriority}),
		WithPriorityBand(&PriorityBandConfig{Priority: lowPriority}),
	)
	require.NoError(t, err, "Test setup: validating and defaulting config should not fail")

	fakeClock := testclock.NewFakeClock(time.Now())
	registryOpts := []RegistryOption{withClock(fakeClock)}
	registry := NewFlowRegistry(globalConfig, logr.Discard(), registryOpts...)

	h := &testHarness{
		t:                t,
		registry:         registry,
		highPriorityKey1: flowcontrol.FlowKey{ID: "hp-flow-1", Priority: highPriority},
		highPriorityKey2: flowcontrol.FlowKey{ID: "hp-flow-2", Priority: highPriority},
		lowPriorityKey:   flowcontrol.FlowKey{ID: "lp-flow-1", Priority: lowPriority},
	}
	// Automatically sync some default flows for convenience.
	h.synchronizeFlow(h.highPriorityKey1)
	h.synchronizeFlow(h.highPriorityKey2)
	h.synchronizeFlow(h.lowPriorityKey)
	return h
}

// synchronizeFlow simulates the registry synchronizing a flow with a real queue.
func (h *testHarness) synchronizeFlow(key flowcontrol.FlowKey) {
	h.t.Helper()
	policy := h.registry.config.PriorityBands[key.Priority].OrderingPolicy
	h.registry.synchronizeFlow(key, policy, queue.New(policy))
}

// addItem adds an item to a specific flow's queue.
func (h *testHarness) addItem(key flowcontrol.FlowKey, size uint64) flowcontrol.QueueItemAccessor {
	h.t.Helper()
	mq, err := h.registry.ManagedQueue(key)
	require.NoError(h.t, err, "Helper addItem: failed to get queue for flow %s; ensure flow is synchronized", key)
	item := mocks.NewMockQueueItemAccessor(size, "req", key)
	require.NoError(h.t, mq.Add(item), "Helper addItem: failed to add item to queue for flow %s", key)
	return item
}

// removeItem removes an item from a specific flow's queue.
func (h *testHarness) removeItem(key flowcontrol.FlowKey, item flowcontrol.QueueItemAccessor) {
	h.t.Helper()
	mq, err := h.registry.ManagedQueue(key)
	require.NoError(h.t, err, "Helper removeItem: failed to get queue for flow %s; ensure flow is synchronized", key)
	_, err = mq.Remove(item.Handle())
	require.NoError(h.t, err, "Helper removeItem: failed to remove item from queue for flow %s", key)
}

// --- Basic Tests ---

func TestRegistry_New(t *testing.T) {
	t.Parallel()

	t.Run("ShouldInitializeCorrectly_WithDefaultConfig", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t)

		assert.Equal(t, []int{highPriority, lowPriority, 0}, h.registry.AllOrderedPriorityLevels(),
			"Registry must report configured priority levels sorted numerically (highest priority first)")

		val, ok := h.registry.priorityBands.Load(highPriority)
		bandHigh := val.(*priorityBand)
		require.True(t, ok, "Priority band %d (High) must be initialized", highPriority)
		require.NotNil(t, bandHigh.fairnessPolicy, "Fairness policy must be instantiated during construction")
		assert.Equal(t, DefaultFairnessPolicyRef, bandHigh.fairnessPolicy.TypedName().Name,
			"Must match the configured fairness policy implementation")
	})
}

func TestRegistry_Stats(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t)
	h.addItem(h.highPriorityKey1, 100)
	h.addItem(h.highPriorityKey1, 50)

	stats := h.registry.Stats()

	assert.Equal(t, uint64(2), stats.Global.Len, "Total length must aggregate counts from all bands")
	assert.Equal(t, uint64(150), stats.Global.ByteSize, "Total byte size must aggregate sizes from all bands")

	bandHighStats, ok := stats.PerPriorityBand[highPriority]
	require.True(t, ok, "Stats snapshot must include entries for all configured priority bands (e.g., %d)", highPriority)
	assert.Equal(t, uint64(2), bandHighStats.Len, "Priority band length must reflect the items queued at that level")
	assert.Equal(t, uint64(150), bandHighStats.ByteSize,
		"Priority band byte size must reflect the items queued at that level")
}

func TestRegistry_Accessors(t *testing.T) {
	t.Parallel()

	t.Run("SuccessPaths", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t)

		t.Run("ManagedQueue", func(t *testing.T) {
			t.Parallel()
			mq, err := h.registry.ManagedQueue(h.highPriorityKey1)
			require.NoError(t, err, "ManagedQueue accessor must succeed for a synchronized flow")
			require.NotNil(t, mq, "Returned ManagedQueue must not be nil")
			assert.Equal(t, h.highPriorityKey1, mq.FlowQueueAccessor().FlowKey(),
				"The returned queue instance must correspond to the requested FlowKey")
		})

		t.Run("FairnessPolicy", func(t *testing.T) {
			t.Parallel()
			policy, err := h.registry.FairnessPolicy(highPriority)
			require.NoError(t, err, "InterFlowDispatchPolicy accessor must succeed for a configured priority band")
			require.NotNil(t, policy, "Returned policy must not be nil (guaranteed by contract)")
			assert.Equal(t, DefaultFairnessPolicyRef, policy.TypedName().Name,
				"Must return the configured fairness policy implementation")
		})
	})

	t.Run("ErrorPaths", func(t *testing.T) {
		t.Parallel()
		testCases := []struct {
			name      string
			action    func(fr contracts.FlowRegistry) error
			expectErr error
		}{
			{
				name: "ManagedQueue_PriorityNotFound",
				action: func(fr contracts.FlowRegistry) error {
					_, err := fr.ManagedQueue(flowcontrol.FlowKey{Priority: nonExistentPriority})
					return err
				},
				expectErr: contracts.ErrPriorityBandNotFound,
			},
			{
				name: "ManagedQueue_FlowNotFound",
				action: func(fr contracts.FlowRegistry) error {
					_, err := fr.ManagedQueue(flowcontrol.FlowKey{ID: "missing", Priority: highPriority})
					return err
				},
				expectErr: contracts.ErrFlowInstanceNotFound,
			},
			{
				name: "FairnessPolicy_PriorityNotFound",
				action: func(fr contracts.FlowRegistry) error {
					_, err := fr.FairnessPolicy(nonExistentPriority)
					return err
				},
				expectErr: contracts.ErrPriorityBandNotFound,
			},
		}
		for _, tc := range testCases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				h := newTestHarness(t)
				err := tc.action(h.registry)
				require.Error(t, err, "The accessor method must return an error for this scenario")
				assert.ErrorIs(t, err, tc.expectErr,
					"The error must wrap the specific sentinel error defined in the contracts package")
			})
		}
	})
}

func TestRegistry_PriorityBandAccessor(t *testing.T) {
	t.Parallel()

	t.Run("ShouldFail_WhenPriorityDoesNotExist", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t)
		_, err := h.registry.PriorityBandAccessor(nonExistentPriority)
		assert.ErrorIs(t, err, contracts.ErrPriorityBandNotFound,
			"Requesting an accessor for an unconfigured priority must fail with ErrPriorityBandNotFound")
	})

	t.Run("ShouldSucceed_WhenPriorityExists", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t)
		accessor, err := h.registry.PriorityBandAccessor(h.highPriorityKey1.Priority)
		require.NoError(t, err, "Requesting an accessor for a configured priority must succeed")
		require.NotNil(t, accessor, "The returned accessor instance must not be nil")

		t.Run("Properties_ShouldReturnCorrectValues", func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, h.highPriorityKey1.Priority, accessor.Priority(),
				"Accessor Priority() must match the configured numerical priority")
		})

		t.Run("FlowKeys_ShouldReturnAllKeysInBand", func(t *testing.T) {
			t.Parallel()
			keys := accessor.FlowKeys()
			expectedKeys := []flowcontrol.FlowKey{h.highPriorityKey1, h.highPriorityKey2}
			assert.ElementsMatch(t, expectedKeys, keys,
				"FlowKeys() must return a complete snapshot of all flows registered in this band")
		})

		t.Run("Queue_ShouldReturnCorrectAccessor", func(t *testing.T) {
			t.Parallel()
			q := accessor.Queue(h.highPriorityKey1.ID)
			require.NotNil(t, q, "Queue() must return a non-nil accessor for a registered flow ID")
			assert.Equal(t, h.highPriorityKey1, q.FlowKey(), "The returned queue accessor must have the correct FlowKey")
			assert.Nil(t, accessor.Queue("non-existent"), "Queue() must return nil if the flow ID is not found in this band")
		})

		t.Run("IterateQueues", func(t *testing.T) {
			t.Parallel()

			t.Run("ShouldVisitAllActiveQueuesInBand", func(t *testing.T) {
				t.Parallel()
				h := newTestHarness(t) // Isolated harness: this subtest mutates queue contents.
				accessor, err := h.registry.PriorityBandAccessor(highPriority)
				require.NoError(t, err)
				h.addItem(h.highPriorityKey1, 100)
				h.addItem(h.highPriorityKey2, 100)

				var iteratedKeys []flowcontrol.FlowKey
				accessor.IterateQueues(func(queue flowcontrol.FlowQueueAccessor) bool {
					iteratedKeys = append(iteratedKeys, queue.FlowKey())
					return true
				})
				expectedKeys := []flowcontrol.FlowKey{h.highPriorityKey1, h.highPriorityKey2}
				assert.ElementsMatch(t, expectedKeys, iteratedKeys,
					"IterateQueues must visit every active (non-empty) flow in the band exactly once")
			})

			t.Run("ShouldSkipEmptyQueues", func(t *testing.T) {
				t.Parallel()
				h := newTestHarness(t) // Isolated harness: this subtest mutates queue contents.
				accessor, err := h.registry.PriorityBandAccessor(highPriority)
				require.NoError(t, err)
				h.addItem(h.highPriorityKey1, 100)

				var iteratedKeys []flowcontrol.FlowKey
				accessor.IterateQueues(func(queue flowcontrol.FlowQueueAccessor) bool {
					iteratedKeys = append(iteratedKeys, queue.FlowKey())
					return true
				})
				assert.Equal(t, []flowcontrol.FlowKey{h.highPriorityKey1}, iteratedKeys,
					"IterateQueues must visit only flows whose queues hold items; registered-but-empty flows are skipped")
			})

			t.Run("ShouldTrackEmptinessTransitions", func(t *testing.T) {
				t.Parallel()
				h := newTestHarness(t) // Isolated harness: this subtest mutates queue contents.
				accessor, err := h.registry.PriorityBandAccessor(highPriority)
				require.NoError(t, err)

				countVisited := func() int {
					var n int
					accessor.IterateQueues(func(queue flowcontrol.FlowQueueAccessor) bool {
						n++
						return true
					})
					return n
				}

				item := h.addItem(h.highPriorityKey1, 100)
				assert.Equal(t, 1, countVisited(), "A flow must become visible once its queue holds an item")
				h.removeItem(h.highPriorityKey1, item)
				assert.Equal(t, 0, countVisited(), "A flow must stop being visited once its queue drains")
				h.addItem(h.highPriorityKey1, 100)
				assert.Equal(t, 1, countVisited(), "A drained flow must become visible again on re-add")
			})

			t.Run("ShouldExitEarly_WhenCallbackReturnsFalse", func(t *testing.T) {
				t.Parallel()
				h := newTestHarness(t) // Isolated harness: this subtest mutates queue contents.
				accessor, err := h.registry.PriorityBandAccessor(highPriority)
				require.NoError(t, err)
				h.addItem(h.highPriorityKey1, 100)
				h.addItem(h.highPriorityKey2, 100)

				var iterationCount int
				accessor.IterateQueues(func(queue flowcontrol.FlowQueueAccessor) bool {
					iterationCount++
					return false
				})
				assert.Equal(t, 1, iterationCount, "IterateQueues must terminate immediately when the callback returns false")
			})

			t.Run("ShouldBeSafe_DuringConcurrentMapModification", func(t *testing.T) {
				t.Parallel()
				h := newTestHarness(t) // Isolated harness to avoid corrupting the state for other parallel tests
				accessor, err := h.registry.PriorityBandAccessor(highPriority)
				require.NoError(t, err)

				var wg sync.WaitGroup
				wg.Add(2)

				// Goroutine A: The Iterator (constantly reading)
				go func() {
					defer wg.Done()
					for range 100 {
						accessor.IterateQueues(func(queue flowcontrol.FlowQueueAccessor) bool {
							// Accessing data should not panic or race.
							_ = queue.FlowKey()
							return true
						})
					}
				}()

				// Goroutine B: The Modifier (constantly writing). Item add/remove cycles exercise the
				// active-queue index transitions racing against iteration; flow create/delete cycles
				// exercise registry topology changes.
				go func() {
					defer wg.Done()
					for i := range 100 {
						key := flowcontrol.FlowKey{ID: fmt.Sprintf("new-flow-%d", i), Priority: highPriority}
						h.synchronizeFlow(key)
						item := h.addItem(key, 100)
						h.removeItem(key, item)
						h.registry.mu.Lock()
						h.registry.deleteFlow(key)
						h.registry.mu.Unlock()
					}
				}()

				// The primary assertion is that this test completes without the race detector firing, which proves the
				// `RLock/WLock` separation is correct.
				wg.Wait()
			})
		})

		t.Run("OnEmptyBand", func(t *testing.T) {
			t.Parallel()
			h := newTestHarness(t)
			h.registry.mu.Lock()
			h.registry.deleteFlow(h.lowPriorityKey)
			h.registry.mu.Unlock()
			accessor, err := h.registry.PriorityBandAccessor(lowPriority)
			require.NoError(t, err, "Setup: getting an accessor for an empty band must succeed")

			keys := accessor.FlowKeys()
			assert.NotNil(t, keys, "FlowKeys() on an empty band must return a non-nil slice")
			assert.Empty(t, keys, "FlowKeys() on an empty band must return an empty slice")

			var callbackExecuted bool
			accessor.IterateQueues(func(queue flowcontrol.FlowQueueAccessor) bool {
				callbackExecuted = true
				return true
			})
			assert.False(t, callbackExecuted, "IterateQueues must not execute the callback for an empty band")
		})
	})
}

// TestRegistry_IterateQueues_StaleDrainDoesNotHideReincarnatedQueue exercises the interleaving
// where a cleanup-sweep worker drains a queue through a handle resolved before deleteFlow removed
// that queue, after a successor queue was registered under the same flow ID and became active. The
// stale drain's empty transition must not remove the successor's active-queue index entry: a
// non-empty registered queue that IterateQueues skips is invisible to both dispatch and future
// sweeps, so its requests would hang until flow GC.
func TestRegistry_IterateQueues_StaleDrainDoesNotHideReincarnatedQueue(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t)
	key := h.highPriorityKey1

	// A sweep worker resolves a handle to a queue holding finalized-but-unswept items.
	h.addItem(key, 100)
	staleMQ, err := h.registry.ManagedQueue(key)
	require.NoError(t, err, "Setup: resolving the pre-deletion queue handle must succeed")

	// GC collects the idle flow (deleteFlow tolerates non-empty queues by design).
	h.registry.mu.Lock()
	h.registry.deleteFlow(key)
	h.registry.mu.Unlock()

	// The flow is re-registered under the same ID and receives a new request.
	h.synchronizeFlow(key)
	h.addItem(key, 100)

	// The stale sweep drain must not delete the reincarnated queue's index entry.
	staleMQ.Cleanup(func(flowcontrol.QueueItemAccessor) bool { return true })

	accessor, err := h.registry.PriorityBandAccessor(highPriority)
	require.NoError(t, err, "Setup: getting the band accessor must succeed")
	var visited []string
	accessor.IterateQueues(func(q flowcontrol.FlowQueueAccessor) bool {
		visited = append(visited, q.FlowKey().ID)
		return true
	})
	assert.Contains(t, visited, key.ID,
		"a non-empty registered queue must remain visible to IterateQueues after a stale drain of its predecessor")
}

// --- Lifecycle and State Management Tests ---

func TestRegistry_SynchronizeFlow(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t)
	flowKey := flowcontrol.FlowKey{ID: "flow1", Priority: highPriority}

	h.synchronizeFlow(flowKey)
	mq1, err := h.registry.ManagedQueue(flowKey)
	require.NoError(t, err, "Flow instance should be accessible after synchronization")

	h.synchronizeFlow(flowKey)
	mq2, err := h.registry.ManagedQueue(flowKey)
	require.NoError(t, err, "Flow instance should remain accessible after idempotent re-synchronization")
	assert.Same(t, mq1, mq2, "Idempotent synchronization must not replace the existing queue instance")
}

func TestRegistry_DeleteFlow(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t)
	_, err := h.registry.ManagedQueue(h.highPriorityKey1)
	require.NoError(t, err, "Test setup: flow instance must exist before deletion")

	h.registry.mu.Lock()
	h.registry.deleteFlow(h.highPriorityKey1)
	h.registry.mu.Unlock()

	_, err = h.registry.ManagedQueue(h.highPriorityKey1)
	require.Error(t, err, "Flow instance should not be accessible after deletion")
	assert.ErrorIs(t, err, contracts.ErrFlowInstanceNotFound,
		"Accessing a deleted flow must return ErrFlowInstanceNotFound")
}

// TestRegistry_DeleteFlow_StaleHandleStats covers the interleaving where the cleanup sweep
// resolves a ManagedQueue handle (processAllQueuesConcurrently phase 1), GC deletes the still
// non-empty flow, and the sweep then mutates through the stale handle (phase 3). Each item must be
// deducted from the aggregates exactly once: the uint64 casts in Stats() require the aggregates to
// never go negative.
func TestRegistry_DeleteFlow_StaleHandleStats(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name    string
		staleOp func(t *testing.T, mq contracts.ManagedQueue, item flowcontrol.QueueItemAccessor)
	}{
		{
			name: "Drain",
			staleOp: func(t *testing.T, mq contracts.ManagedQueue, _ flowcontrol.QueueItemAccessor) {
				assert.Empty(t, mq.Drain(), "Stale handle must observe an empty queue after deleteFlow")
			},
		},
		{
			name: "Cleanup",
			staleOp: func(t *testing.T, mq contracts.ManagedQueue, _ flowcontrol.QueueItemAccessor) {
				items := mq.Cleanup(func(_ flowcontrol.QueueItemAccessor) bool { return true })
				assert.Empty(t, items, "Stale handle must observe an empty queue after deleteFlow")
			},
		},
		{
			name: "Remove",
			staleOp: func(t *testing.T, mq contracts.ManagedQueue, item flowcontrol.QueueItemAccessor) {
				_, err := mq.Remove(item.Handle())
				assert.Error(t, err, "Removing an item already accounted for by deleteFlow must fail")
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			h := newTestHarness(t)
			item := h.addItem(h.highPriorityKey1, 100)

			// The sweep resolves handles before processing, without holding registry locks in between.
			mq, err := h.registry.ManagedQueue(h.highPriorityKey1)
			require.NoError(t, err, "Test setup: resolving the ManagedQueue handle must succeed")

			h.registry.mu.Lock()
			h.registry.deleteFlow(h.highPriorityKey1)
			h.registry.mu.Unlock()

			stats := h.registry.Stats()
			assert.Zero(t, stats.Global.Len, "deleteFlow must deduct the unswept items from the total length")
			assert.Zero(t, stats.Global.ByteSize, "deleteFlow must deduct the unswept items from the total byte size")

			tc.staleOp(t, mq, item)

			stats = h.registry.Stats()
			assert.Zero(t, stats.Global.Len,
				"A stale-handle mutation after deleteFlow must not deduct the same items again (uint64 underflow)")
			assert.Zero(t, stats.Global.ByteSize,
				"A stale-handle mutation after deleteFlow must not deduct the same items again (uint64 underflow)")
			bandStats := stats.PerPriorityBand[highPriority]
			assert.Zero(t, bandStats.Len, "Per-band length must not underflow after a stale-handle mutation")
			assert.Zero(t, bandStats.ByteSize, "Per-band byte size must not underflow after a stale-handle mutation")
		})
	}
}

func TestRegistry_DynamicProvisioning(t *testing.T) {
	t.Parallel()

	t.Run("ShouldAddBandDynamically", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t)

		// Update the config definition first (simulating the Registry's job).
		dynamicPrio := 15
		newBandCfg, err := NewPriorityBandConfig(dynamicPrio, newTestPriorityBandPolicyDefaults())
		require.NoError(t, err)
		h.registry.config.PriorityBands[dynamicPrio] = newBandCfg

		h.registry.mu.Lock()
		h.registry.addPriorityBand(dynamicPrio)
		h.registry.mu.Unlock()

		expectedLevels := []int{highPriority, dynamicPrio, lowPriority, 0} // 20, 15, 10, 0
		assert.Equal(t, expectedLevels, h.registry.AllOrderedPriorityLevels(),
			"New priority must be inserted into the sorted order correctly")

		_, err = h.registry.PriorityBandAccessor(dynamicPrio)
		require.NoError(t, err, "Accessor should be available for the new band")
	})

	t.Run("ShouldBeIdempotent", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t)

		// Prepare config.
		dynamicPrio := 15
		newBandCfg, err := NewPriorityBandConfig(dynamicPrio, newTestPriorityBandPolicyDefaults())
		require.NoError(t, err)
		h.registry.config.PriorityBands[dynamicPrio] = newBandCfg

		// Call twice.
		h.registry.mu.Lock()
		h.registry.addPriorityBand(dynamicPrio)
		h.registry.addPriorityBand(dynamicPrio)
		h.registry.mu.Unlock()

		levelCount := 0
		for _, p := range h.registry.AllOrderedPriorityLevels() {
			if p == dynamicPrio {
				levelCount++
			}
		}
		assert.Equal(t, 1, levelCount, "Priority level should appear exactly once in ordered list")
	})

	t.Run("ShouldPanic_WhenConfigMissing", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t)

		// Try to add a band that is not in the registry config.
		assert.Panics(t, func() { h.registry.addPriorityBand(nonExistentPriority) },
			"Should fail if the definition layer hasn't been updated first")
	})
}

// --- Concurrency Test ---

// TestRegistry_Concurrency_MixedWorkload is a general stability test that simulates a realistic workload by having
// concurrent readers (e.g., dispatchers) and writers operating on the same registry.
// It provides high confidence that the fine-grained locking strategy is free of deadlocks and data races under
// sustained, mixed contention.
func TestRegistry_Concurrency_MixedWorkload(t *testing.T) {
	t.Parallel()
	const (
		numReaders   = 5
		numWriters   = 2
		opsPerWriter = 100
	)

	h := newTestHarness(t)
	stopCh := make(chan struct{})
	var readersWg, writersWg sync.WaitGroup

	readersWg.Add(numReaders)
	for range numReaders {
		go func() {
			defer readersWg.Done()
			for {
				select {
				case <-stopCh:
					return
				default:
					for _, priority := range h.registry.AllOrderedPriorityLevels() {
						accessor, err := h.registry.PriorityBandAccessor(priority)
						if err == nil {
							accessor.IterateQueues(func(q flowcontrol.FlowQueueAccessor) bool { return true })
						}
					}
				}
			}
		}()
	}

	writersWg.Add(numWriters)
	for range numWriters {
		go func() {
			defer writersWg.Done()
			for j := range opsPerWriter {
				// Alternate writing to different flows and priorities to increase contention.
				if j%2 == 0 {
					item := h.addItem(h.highPriorityKey1, 10)
					h.removeItem(h.highPriorityKey1, item)
				} else {
					item := h.addItem(h.lowPriorityKey, 5)
					h.removeItem(h.lowPriorityKey, item)
				}
			}
		}()
	}

	// Wait for all writers to complete first.
	writersWg.Wait()

	// Now stop the readers and wait for them to exit.
	close(stopCh)
	readersWg.Wait()

	// The primary assertion is that this test completes without the race detector firing; however, we can make some final
	// assertions on state consistency.
	finalStats := h.registry.Stats()
	assert.Zero(t, finalStats.Global.Len, "After all paired add/remove operations, the total length should be zero")
	assert.Zero(t, finalStats.Global.ByteSize, "After all paired add/remove operations, the total byte size should be zero")
}

// TestRegistry_Concurrency_AllOrderedPriorityLevels_RaceSafety verifies that AllOrderedPriorityLevels() is safe to call
// concurrently with addPriorityBand() and deletePriorityBand(). This test is designed to trigger the Go race detector
// if the implementation returns the internal slice without proper synchronization.
func TestRegistry_Concurrency_AllOrderedPriorityLevels_RaceSafety(t *testing.T) {
	t.Parallel()
	const (
		numReaders = 5
		iterations = 200
	)

	h := newTestHarness(t)

	dynamicPrio := 15
	newBandCfg, err := NewPriorityBandConfig(dynamicPrio, newTestPriorityBandPolicyDefaults())
	require.NoError(t, err)
	h.registry.config.PriorityBands[dynamicPrio] = newBandCfg

	stopCh := make(chan struct{})
	var readersWg, writerWg sync.WaitGroup

	// Readers: continuously call AllOrderedPriorityLevels() and iterate
	readersWg.Add(numReaders)
	for range numReaders {
		go func() {
			defer readersWg.Done()
			for {
				select {
				case <-stopCh:
					return
				default:
					levels := h.registry.AllOrderedPriorityLevels()
					// Force iteration over the returned slice to surface races on the backing array.
					sum := 0
					for _, p := range levels {
						sum += p
					}
				}
			}
		}()
	}

	// Writer: repeatedly add and delete a priority band, modifying orderedPriorityLevels.
	// deletePriorityBand also removes the config entry, so we must restore it before each add.
	writerWg.Add(1)
	go func() {
		defer writerWg.Done()
		for range iterations {
			h.registry.mu.Lock()
			h.registry.addPriorityBand(dynamicPrio)
			h.registry.mu.Unlock()

			h.registry.priorityBandStates.Delete(dynamicPrio)
			h.registry.cleanupPriorityBandResources([]int{dynamicPrio})

			h.registry.mu.Lock()
			h.registry.config.PriorityBands[dynamicPrio] = newBandCfg
			h.registry.mu.Unlock()
		}
	}()

	writerWg.Wait()
	close(stopCh)
	readersWg.Wait()

	// If we reach here without the race detector firing, the implementation is safe.
	// Final sanity: dynamic band should be removed. Priority 0 is always injected as a static band.
	assert.Equal(t, []int{highPriority, lowPriority, 0}, h.registry.AllOrderedPriorityLevels(),
		"After all add/delete cycles, only original priority levels should remain")
}

type releasableQueueItem struct {
	*mocks.MockQueueItemAccessor
	released int
}

func (r *releasableQueueItem) ReleaseRequestBody() {
	r.released++
}

func TestDeleteFlow_ReleasesDrainedItemRequestBody(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t)
	mq, err := h.registry.ManagedQueue(h.highPriorityKey1)
	require.NoError(t, err)

	item := &releasableQueueItem{
		MockQueueItemAccessor: mocks.NewMockQueueItemAccessor(128, "req-unswept", h.highPriorityKey1),
	}
	require.NoError(t, mq.Add(item))

	h.registry.mu.Lock()
	h.registry.deleteFlow(h.highPriorityKey1)
	h.registry.mu.Unlock()

	assert.Equal(t, 1, item.released, "deleteFlow must release request body reservations for unswept drained items")
}

// newStandingBandHarness builds a registry whose only configured band uses queue-wait budgets of 10s and 2s.
func newStandingBandHarness(t *testing.T) (*testHarness, *testclock.FakeClock) {
	t.Helper()
	long := 10 * time.Second
	cfg, err := NewConfig(newTestPriorityBandPolicyDefaults(), WithPriorityBand(&PriorityBandConfig{
		Priority: highPriority, DefaultRequestTTL: &long, StandingRequestTTL: 2 * time.Second,
	}))
	require.NoError(t, err)
	clk := testclock.NewFakeClock(time.Unix(100, 0))
	return &testHarness{t: t, registry: NewFlowRegistry(cfg, logr.Discard(), withClock(clk))}, clk
}

func TestStandingBandCoversRefilledFlow(t *testing.T) {
	h, clk := newStandingBandHarness(t)
	steady := flowcontrol.FlowKey{ID: "steady", Priority: highPriority}
	late := flowcontrol.FlowKey{ID: "late", Priority: highPriority}
	h.synchronizeFlow(steady)
	h.synchronizeFlow(late)

	h.addItem(steady, 1)
	enqueued := clk.Now()
	clk.Step(10 * time.Second)
	steadyQ, err := h.registry.ManagedQueue(steady)
	require.NoError(t, err)
	steadyQ.StandingQueue().LongBudgetExpired(enqueued, clk.Now())
	clk.Step(time.Second)
	h.addItem(late, 1)
	clk.Step(2 * time.Second)

	q, err := h.registry.ManagedQueue(late)
	require.NoError(t, err)
	assert.True(t, q.StandingQueue().ExpiryCutoff(clk.Now(), time.Time{}).Equal(clk.Now().Add(-2*time.Second)),
		"a flow that refilled 2s ago gets the short budget while its band stands")
}

func TestStandingBandStandsOnceCallersLeftMatchItsQueue(t *testing.T) {
	const short = 2 * time.Second // of newStandingBandHarness
	for _, tc := range []struct {
		name                  string
		held, left            int
		queued, sinceDispatch time.Duration
		wantStanding          bool
	}{
		{"fewer_callers_than_requests_held", 3, 2, short, 0, false},
		{"as_many_callers_as_requests_held", 3, 3, short, short, true},
		{"no_request_held", 0, 3, short, 0, false},
		{"queued_for_less_than_the_short_budget", 1, 3, short - time.Nanosecond, 0, false},
		{"queued_for_less_than_the_time_since_dispatch", 1, 3, 2 * short, 2*short + time.Nanosecond, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h, clk := newStandingBandHarness(t)
			queue := func(id string) *managedQueue {
				key := flowcontrol.FlowKey{ID: id, Priority: highPriority}
				h.synchronizeFlow(key)
				q, err := h.registry.ManagedQueue(key)
				require.NoError(t, err)
				return q.(*managedQueue)
			}
			a, b, held := queue("a"), queue("b"), queue("held")
			for range tc.held {
				h.addItem(held.key, 1)
			}

			// The band counts the callers of all its flows against the requests it holds.
			for i := range tc.left {
				[]*managedQueue{a, b}[i%2].StandingQueue().CallerLeft(tc.queued, tc.sinceDispatch, clk.Now())
			}

			// A request queued when a scope starts standing gets one short budget from that moment.
			now := clk.Now().Add(short)
			assert.Equal(t, tc.wantStanding, !held.StandingQueue().ExpiryCutoff(now, time.Time{}).IsZero(),
				"the band's budget covers a flow none of whose callers left")
			last := []*managedQueue{a, b}[(tc.left-1)%2]
			assert.Equal(t, tc.wantStanding, !last.standing.state.cutoff(now, time.Time{}).IsZero(),
				"the flow whose caller left last stands with the band")
			assert.True(t, held.standing.state.cutoff(now, time.Time{}).IsZero(),
				"a flow none of whose callers left stands only through its band")
		})
	}
}

func TestStandingBandComparesCallersLeftWithItsFullestQueue(t *testing.T) {
	const short = 2 * time.Second // of newStandingBandHarness
	h, clk := newStandingBandHarness(t)
	key := flowcontrol.FlowKey{ID: "a", Priority: highPriority}
	h.synchronizeFlow(key)
	q, err := h.registry.ManagedQueue(key)
	require.NoError(t, err)
	standing := func() bool {
		return !q.StandingQueue().ExpiryCutoff(clk.Now().Add(short), time.Time{}).IsZero()
	}
	callersLeave := func(n int) {
		for range n {
			q.StandingQueue().CallerLeft(short, 0, clk.Now())
		}
	}

	// A burst of six requests is seen at a dispatch, then its tail of four leaves the queue at once.
	items := make([]flowcontrol.QueueItemAccessor, 0, 6)
	for range 6 {
		items = append(items, h.addItem(key, 1))
	}
	q.StandingQueue().RecordDispatch(clk.Now(), clk.Now())
	for _, item := range items[2:] {
		h.removeItem(key, item)
	}
	callersLeave(4)
	assert.False(t, standing(), "four callers left a queue that held six, although it holds two now")

	callersLeave(1)
	assert.False(t, standing(), "five callers left a queue that held six")
	callersLeave(1)
	assert.True(t, standing(), "as many callers left as the queue held at its fullest")
}

func TestStandingBandCountsCallersLeftWithinOneBacklog(t *testing.T) {
	h, clk := newStandingBandHarness(t)
	key := flowcontrol.FlowKey{ID: "a", Priority: highPriority}
	h.synchronizeFlow(key)
	q, err := h.registry.ManagedQueue(key)
	require.NoError(t, err)
	hold := func() []flowcontrol.QueueItemAccessor {
		return []flowcontrol.QueueItemAccessor{h.addItem(key, 1), h.addItem(key, 1), h.addItem(key, 1)}
	}
	twoCallersLeave := func() {
		q.StandingQueue().CallerLeft(5*time.Second, 0, clk.Now())
		q.StandingQueue().CallerLeft(5*time.Second, 0, clk.Now())
	}

	items := hold()
	twoCallersLeave()
	for _, item := range items {
		h.removeItem(key, item)
	}
	// The band has drained, so the refill starts a new backlog.
	hold()
	twoCallersLeave()

	assert.True(t, q.StandingQueue().ExpiryCutoff(clk.Now().Add(2*time.Second), time.Time{}).IsZero(),
		"callers that left during an earlier backlog do not count against this one")
}

func TestStandingBandMeasuresItsFullestQueuePerBacklog(t *testing.T) {
	const short = 2 * time.Second // of newStandingBandHarness
	for _, tc := range []struct {
		name string
		// between ends the first backlog, in which the band held three requests and one caller left.
		between func(t *testing.T, h *testHarness, clk *testclock.FakeClock, q contracts.ManagedQueue, items []flowcontrol.QueueItemAccessor) time.Time
	}{
		{"after_the_band_drained", func(_ *testing.T, h *testHarness, _ *testclock.FakeClock, q contracts.ManagedQueue, items []flowcontrol.QueueItemAccessor) time.Time {
			for _, item := range items {
				h.removeItem(q.FlowQueueAccessor().FlowKey(), item)
			}
			h.addItem(q.FlowQueueAccessor().FlowKey(), 1)
			return time.Time{}
		}},
		{"after_an_empty_pool", func(t *testing.T, h *testHarness, clk *testclock.FakeClock, q contracts.ManagedQueue, items []flowcontrol.QueueItemAccessor) time.Time {
			for range 2 {
				q.StandingQueue().CallerLeft(short, 0, clk.Now())
			}
			clk.Step(short)
			require.False(t, q.StandingQueue().ExpiryCutoff(clk.Now(), time.Time{}).IsZero())
			endpointsBack := clk.Now()
			require.True(t, q.StandingQueue().ExpiryCutoff(clk.Now(), endpointsBack).IsZero())
			for _, item := range items[1:] {
				h.removeItem(q.FlowQueueAccessor().FlowKey(), item)
			}
			return endpointsBack
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h, clk := newStandingBandHarness(t)
			key := flowcontrol.FlowKey{ID: "a", Priority: highPriority}
			h.synchronizeFlow(key)
			q, err := h.registry.ManagedQueue(key)
			require.NoError(t, err)
			items := []flowcontrol.QueueItemAccessor{h.addItem(key, 1), h.addItem(key, 1), h.addItem(key, 1)}
			q.StandingQueue().CallerLeft(short, 0, clk.Now())

			regimeSince := tc.between(t, h, clk, q, items)
			q.StandingQueue().CallerLeft(short, 0, clk.Now())

			assert.False(t, q.StandingQueue().ExpiryCutoff(clk.Now().Add(short), regimeSince).IsZero(),
				"one caller left the one request the band holds now, whatever it held before")
		})
	}
}

func TestStandingBandCountsCallersLeftAnewAfterAnEmptyPool(t *testing.T) {
	h, clk := newStandingBandHarness(t)
	key := flowcontrol.FlowKey{ID: "a", Priority: highPriority}
	h.synchronizeFlow(key)
	q, err := h.registry.ManagedQueue(key)
	require.NoError(t, err)
	for range 3 {
		h.addItem(key, 1)
	}
	for range 3 {
		q.StandingQueue().CallerLeft(5*time.Second, 0, clk.Now())
	}
	clk.Step(2 * time.Second)
	require.False(t, q.StandingQueue().ExpiryCutoff(clk.Now(), time.Time{}).IsZero())

	// The pool lost its endpoints and got them back: the band stops standing and counts callers anew.
	endpointsBack := clk.Now()
	require.True(t, q.StandingQueue().ExpiryCutoff(clk.Now(), endpointsBack).IsZero())
	q.StandingQueue().CallerLeft(5*time.Second, 0, clk.Now())

	assert.True(t, q.StandingQueue().ExpiryCutoff(clk.Now().Add(2*time.Second), endpointsBack).IsZero(),
		"one caller leaving after the endpoints returned does not match the three requests held")
}

func TestStandingBandRelief(t *testing.T) {
	for _, tc := range []struct {
		name         string
		queuedBehind int
		every        time.Duration
		dispatches   int
		wantStanding bool
	}{
		// The window of recent dispatches is 1s. Every 300ms it holds up to 4 dispatches against 1 queued.
		{"relief_shorter_than_the_short_budget_is_ignored", 1, 300 * time.Millisecond, 4, true},
		{"relief_lasting_a_short_budget_ends_the_standing_state", 1, 300 * time.Millisecond, 8, false},
		// Every 600ms it holds 2 dispatches against 2 queued.
		{"backlog_equal_to_recent_dispatches_keeps_the_standing_state", 2, 600 * time.Millisecond, 8, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h, clk := newStandingBandHarness(t)
			steady := flowcontrol.FlowKey{ID: "steady", Priority: highPriority}
			late := flowcontrol.FlowKey{ID: "late", Priority: highPriority}
			h.synchronizeFlow(steady)
			h.synchronizeFlow(late)
			q, err := h.registry.ManagedQueue(steady)
			require.NoError(t, err)

			queued := []flowcontrol.QueueItemAccessor{h.addItem(steady, 1)}
			enqueued := []time.Time{clk.Now()}
			clk.Step(12 * time.Second)
			q.StandingQueue().LongBudgetExpired(enqueued[0], clk.Now())
			for range tc.dispatches {
				for len(queued) <= tc.queuedBehind {
					queued, enqueued = append(queued, h.addItem(steady, 1)), append(enqueued, clk.Now())
				}
				h.removeItem(steady, queued[0])
				q.StandingQueue().RecordDispatch(enqueued[0], clk.Now())
				queued, enqueued = queued[1:], enqueued[1:]
				clk.Step(tc.every)
			}

			h.addItem(late, 1)
			clk.Step(2 * time.Second)
			lateQ, err := h.registry.ManagedQueue(late)
			require.NoError(t, err)
			assert.Equal(t, tc.wantStanding, !lateQ.StandingQueue().ExpiryCutoff(clk.Now(), time.Time{}).IsZero())
		})
	}
}

func TestStandingBandRefillAfterIdleEndsStandingState(t *testing.T) {
	h, clk := newStandingBandHarness(t)
	steady := flowcontrol.FlowKey{ID: "steady", Priority: highPriority}
	h.synchronizeFlow(steady)
	q, err := h.registry.ManagedQueue(steady)
	require.NoError(t, err)

	first, second := h.addItem(steady, 1), h.addItem(steady, 1)
	enqueued := clk.Now()
	clk.Step(12 * time.Second)
	q.StandingQueue().LongBudgetExpired(enqueued, clk.Now())
	h.removeItem(steady, first)
	q.StandingQueue().RecordDispatch(enqueued, clk.Now())
	h.removeItem(steady, second)
	q.StandingQueue().RecordDispatch(enqueued, clk.Now())

	clk.Step(30 * time.Second)
	h.addItem(steady, 1)
	clk.Step(2 * time.Second)
	assert.True(t, q.StandingQueue().ExpiryCutoff(clk.Now(), time.Time{}).IsZero(),
		"a burst into a band that sat empty gets the long budget")
}

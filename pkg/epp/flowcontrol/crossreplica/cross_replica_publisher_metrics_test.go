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

package crossreplica

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/utils/clock"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// Each test uses its own scope: the metric vectors are process-wide, so a
// shared state key would let one test's publishes leak into another's assertions.

func newScopedPublisher(syncer fwkdl.CrossReplicaSyncer, scope string) (*Publisher, string) {
	p := NewPublisher(syncer, twoBands(), scope, "pool", time.Hour, time.Second, clock.RealClock{})
	return p, priorityBandDemandStateKeyPrefix + scope
}

func publishes(key, outcome string) float64 {
	return testutil.ToFloat64(metrics.LlmdCrossReplicaPublishesTotal.WithLabelValues(key, outcome))
}

func lastPublish(key string) float64 {
	return testutil.ToFloat64(metrics.LlmdCrossReplicaLastPublishTimestamp.WithLabelValues(key))
}

// seriesFor counts the series of c labeled state_key=key without creating any.
func seriesFor(c prometheus.Collector, key string) int {
	ch := make(chan prometheus.Metric, 64)
	go func() {
		c.Collect(ch)
		close(ch)
	}()
	n := 0
	for metric := range ch {
		var m dto.Metric
		if metric.Write(&m) != nil {
			continue
		}
		for _, label := range m.GetLabel() {
			if label.GetName() == "state_key" && label.GetValue() == key {
				n++
			}
		}
	}
	return n
}

func TestPublisherMetrics_CountsEachPublishedBand(t *testing.T) {
	t.Parallel()
	p, key := newScopedPublisher(newFakeDemandSyncer(), "metrics/success")
	before := time.Now()

	p.publishAll(context.Background())

	assert.Equal(t, 2.0, publishes(key, metrics.CrossReplicaPublishOutcomeSuccess))
	assert.Zero(t, publishes(key, metrics.CrossReplicaPublishOutcomeError))
	assert.GreaterOrEqual(t, lastPublish(key), float64(before.Unix()))
}

func TestPublisherMetrics_CountsFailuresAndKeepsTimestamp(t *testing.T) {
	t.Parallel()
	syncer := newFakeDemandSyncer()
	p, key := newScopedPublisher(syncer, "metrics/failure")

	p.publishAll(context.Background())
	stamped := lastPublish(key)
	require.NotZero(t, stamped)

	syncer.mu.Lock()
	syncer.setErr = errors.New("syncer unreachable")
	syncer.mu.Unlock()
	p.publishAll(context.Background())
	p.publishAll(context.Background())

	assert.Equal(t, 2.0, publishes(key, metrics.CrossReplicaPublishOutcomeSuccess))
	assert.Equal(t, 4.0, publishes(key, metrics.CrossReplicaPublishOutcomeError))
	assert.Equal(t, stamped, lastPublish(key), "a failing cycle must not advance the last-publish time")
}

func TestPublisherMetrics_TimeoutsAreSeparateFromErrors(t *testing.T) {
	t.Parallel()
	for _, err := range []error{
		context.DeadlineExceeded,
		fmt.Errorf("redis-syncer: set: %w", context.DeadlineExceeded),
	} {
		syncer := newFakeDemandSyncer()
		syncer.setErr = err
		p, key := newScopedPublisher(syncer, "metrics/timeout/"+err.Error())

		p.publishAll(context.Background())

		assert.Equal(t, 2.0, publishes(key, metrics.CrossReplicaPublishOutcomeTimeout), err.Error())
		assert.Zero(t, publishes(key, metrics.CrossReplicaPublishOutcomeError), err.Error())
		assert.Zero(t, seriesFor(metrics.LlmdCrossReplicaLastPublishTimestamp, key), err.Error())
	}
}

func TestPublisherMetrics_BatchCountsPartialFailure(t *testing.T) {
	t.Parallel()
	syncer := &fakeBatchDemandSyncer{
		fakeDemandSyncer: newFakeDemandSyncer(),
		failures:         map[string]error{"0": errors.New("chunk failed")},
	}
	p, key := newScopedPublisher(syncer, "metrics/batch-partial")

	p.publishAll(context.Background())

	assert.Equal(t, 1.0, publishes(key, metrics.CrossReplicaPublishOutcomeSuccess))
	assert.Equal(t, 1.0, publishes(key, metrics.CrossReplicaPublishOutcomeError))
	assert.Zero(t, seriesFor(metrics.LlmdCrossReplicaLastPublishTimestamp, key), "a partial failure is not a clean cycle")
}

func TestPublisherMetrics_SeriesExistBeforeFirstPublish(t *testing.T) {
	t.Parallel()
	_, key := newScopedPublisher(newFakeDemandSyncer(), "metrics/init")

	assert.Equal(t, 3, seriesFor(metrics.LlmdCrossReplicaPublishesTotal, key))
	assert.Zero(t, seriesFor(metrics.LlmdCrossReplicaLastPublishTimestamp, key))
}

func TestPublisherMetrics_ShutdownCycleIsNotRecorded(t *testing.T) {
	t.Parallel()
	syncer := newFakeDemandSyncer()
	syncer.setErr = context.Canceled
	p, key := newScopedPublisher(syncer, "metrics/shutdown")
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	p.publishAll(ctx)

	assert.Zero(t, publishes(key, metrics.CrossReplicaPublishOutcomeError))
	assert.Zero(t, publishes(key, metrics.CrossReplicaPublishOutcomeTimeout))
}

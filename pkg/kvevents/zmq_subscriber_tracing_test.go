// Copyright 2025 The llm-d Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package kvevents //nolint:testpackage // tests drive unexported addTask

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel/codes"

	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
)

// drainOne pulls the single queued message off whichever shard received it.
func drainOne(t *testing.T, pool *Pool) *RawMessage {
	t.Helper()
	for _, q := range pool.queues {
		if q.Len() == 0 {
			continue
		}
		msg, shutdown := q.Get()
		require.False(t, shutdown)
		q.Done(msg)
		return msg
	}
	t.Fatal("no message was enqueued")
	return nil
}

// addTask is the producing half of the receive-to-process trace link: it must
// both emit the span and stamp its identity onto the queued message.
func TestAddTask_EmitsReceiveSpanAndCarriesItsContext(t *testing.T) {
	recorder := setupEventSpanRecorder(t)
	pool := newTracingPool(t)
	z := newZMQSubscriber(pool, "pod-1", "10.0.0.1:8003", "tcp://10.0.0.1:5557", "", "kv@", false)

	z.addTask(context.Background(), "kv@10.0.0.1:8000@test-model", 42, []byte{1, 2, 3})

	span := findEventSpan(t, recorder, "events_receive")
	attrs := eventSpanAttrs(span)
	assert.Equal(t, "kv@10.0.0.1:8000@test-model", attrs[semconv.LLMDKVCacheEventsTopicKey].AsString())
	assert.Equal(t, int64(42), attrs[semconv.LLMDKVCacheEventsSequenceKey].AsInt64())
	assert.Equal(t, int64(3), attrs[semconv.LLMDKVCacheEventsPayloadSizeBytesKey].AsInt64())
	assert.Equal(t, "10.0.0.1:8003", attrs[semconv.LLMDKVCacheEventsSourceEndpointKey].AsString())

	// The queued message must carry the span's identity, or processing starts a
	// detached trace no matter how well the consuming side re-parents.
	msg := drainOne(t, pool)
	assert.Equal(t, span.SpanContext().TraceID(), msg.SpanContext.TraceID())
	assert.Equal(t, span.SpanContext().SpanID(), msg.SpanContext.SpanID())
}

// End to end across the queue boundary: the span the subscriber created must be
// the parent of the span the worker creates.
func TestAddTask_ReceiveSpanParentsProcessSpan(t *testing.T) {
	recorder := setupEventSpanRecorder(t)
	pool := newTracingPool(t)
	pool.adapter = &sourceEndpointAdapter{}
	z := newZMQSubscriber(pool, "pod-1", "", "tcp://10.0.0.1:5557", "", "kv@", false)

	z.addTask(context.Background(), "kv@10.0.0.1:8000@test-model", 7, []byte{1})
	pool.processRawMessage(context.Background(), drainOne(t, pool))

	receive := findEventSpan(t, recorder, "events_receive")
	process := findEventSpan(t, recorder, "events_process")
	require.Equal(t, receive.SpanContext().TraceID(), process.SpanContext().TraceID())
	assert.Equal(t, receive.SpanContext().SpanID(), process.Parent().SpanID())
}

func TestAddTask_RefusedEventEndsItsReceiveSpanWithAnError(t *testing.T) {
	recorder := setupEventSpanRecorder(t)
	pool := newBoundedTracingPool(t, 1)
	z := newZMQSubscriber(pool, "pod-1", "10.0.0.1:8003", "tcp://10.0.0.1:5557", "", "kv@", false)

	require.True(t, z.addTask(t.Context(), "kv@10.0.0.1:8000@test-model", 1, []byte{1}))
	require.False(t, z.addTask(t.Context(), "kv@10.0.0.1:8000@test-model", 2, []byte{1}))

	spans := recorder.Ended()
	require.Len(t, spans, 2)
	assert.Equal(t, codes.Unset, spans[0].Status().Code)
	assert.Equal(t, codes.Error, spans[1].Status().Code)
}

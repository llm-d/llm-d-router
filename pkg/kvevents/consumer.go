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

package kvevents

import (
	"context"

	"go.opentelemetry.io/otel/trace"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

// EventSource identifies a decoded batch's serving endpoint and wire sequence.
type EventSource struct {
	Endpoint  string
	ModelName string
	Sequence  uint64
	// Retired is set on Reset when the endpoint is removed.
	Retired bool
	// Resync marks a reset or batch that rebuilds the endpoint for the
	// consumers that requested a resync. On a Resync reset, Sequence is the
	// last wire sequence the rebuild covers.
	Resync bool
	// Replayed marks a batch delivered from a snapshot rebuild or a recording.
	// It carries the engine's original timestamp, which describes when the
	// batch was created rather than how current the index now is.
	Replayed bool
	// Evictor marks a batch of the endpoint's filesystem evictor, a stream of
	// its own: Sequence does not count in the engine's stream, and the batch
	// does not tell how current the index is.
	Evictor bool
}

// EventConsumer receives decoded events in place of the pool's token-keyed
// index path. Calls are ordered per source endpoint and concurrent across
// endpoints. Implementations must not mutate batches. An error from
// ProcessEvents resets that source.
type EventConsumer interface {
	// ProcessEvents delivers one decoded batch, including wire
	// AllBlocksCleared events.
	ProcessEvents(ctx context.Context, source EventSource, batch EventBatch) error
	// Reset invalidates observations from the endpoint's stream. The pool
	// calls it on a publisher restart, on a sequence gap with snapshot
	// recovery, before a rebuild from a snapshot, on subscriber attachment,
	// and on endpoint removal. Without snapshot recovery, a dropped frame
	// or undecodable payload does not trigger a reset by default. See
	// WithResetOnLoss for additional live-stream reset triggers.
	Reset(ctx context.Context, source EventSource) error
}

// NewConsumerPool uses the existing subscriber queues and snapshot handling with
// a consumer that owns event processing. It performs no token hashing.
func NewConsumerPool(cfg *Config, adapter EngineAdapter, consumer EventConsumer) (*Pool, error) {
	p, err := NewPool(cfg, nil, nil, adapter)
	if err != nil {
		return nil, err
	}
	p.consumer = consumer
	return p, nil
}

// NewIndexConsumer returns a Pool that indexes the decoded batches a
// subscribing pool hands it. It has no queues and no workers of its own.
func NewIndexConsumer(index kvblock.Index, tokenProcessor kvblock.TokenProcessor) *Pool {
	metrics.Register()
	return &Pool{
		index:          index,
		tokenProcessor: tokenProcessor,
		groupCatalog:   kvblock.NewGroupCatalog(),
		cacheFormats:   kvblock.NewCacheFormatCatalog(),
		dedup:          newEventDedupFilter(),
		anchors:        newPartialBlockAnchors(),
	}
}

// ProcessEvents indexes a decoded batch using this pool's token processor.
// The caller must serialize batches and resets for each endpoint.
func (p *Pool) ProcessEvents(ctx context.Context, source EventSource, batch EventBatch) error {
	p.processEventBatch(ctx, &batch, source.Endpoint, source.ModelName)
	// A consumer indexes into its own index, so it records the freshness of
	// that index rather than of the subscribing pool's. The caller's span is
	// the one that applied the batch, which is what a request trace links to.
	if !source.Replayed && !source.Evictor {
		if eventTime, ok := eventBatchTime(batch.Timestamp); ok {
			p.eventFreshness.Record(source.Endpoint, eventTime, trace.SpanContextFromContext(ctx))
		}
	}
	return nil
}

// Reset clears indexed residency and, for retired endpoints, learned formats.
func (p *Pool) Reset(ctx context.Context, source EventSource) error {
	p.clearPod(ctx, source.Endpoint, source.Retired)
	return nil
}

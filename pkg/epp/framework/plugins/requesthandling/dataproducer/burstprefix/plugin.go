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

// Package burstprefix provides a request-level data producer that co-locates
// bursts of prompt-sharing requests. Requests arriving within a configurable
// window are assigned jointly: samples that share a prompt are steered to the
// same replica(s) so the shared prefix is prefilled once instead of scattered
// across replicas on a cold cache. It emits PrefixCacheMatchInfo and reuses the
// prefix-cache-scorer (point its prefixMatchInfoProducerName at this producer).
package burstprefix

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"sync"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
)

// produceTimeoutMargin is added to the window so the director's per-producer
// timeout does not cancel a request still waiting for its batch to seal.
const produceTimeoutMargin = 300 * time.Millisecond

var (
	_ fwkrh.DataProducer         = &dataProducer{}
	_ fwkrh.TimeoutAwareProducer = &dataProducer{}
)

// dataProducer batches requests within a window and assigns each to a replica
// so prompt-sharing samples co-locate.
type dataProducer struct {
	typedName plugin.TypedName
	config    config
	window    time.Duration
	maxBlocks int
	dk        plugin.DataKey

	mu    sync.Mutex
	batch *batch
}

// TypedName returns the type and name of the plugin.
func (p *dataProducer) TypedName() plugin.TypedName {
	return p.typedName
}

// Produces returns the data produced by the plugin.
func (p *dataProducer) Produces() map[plugin.DataKey]any {
	return map[plugin.DataKey]any{p.dk: attrprefix.PrefixCacheMatchInfo{}}
}

// Consumes declares the TokenizedRequest dependency so the token-producer runs
// before this producer and one is auto-created when none is configured.
func (p *dataProducer) Consumes() plugin.DataDependencies {
	return plugin.DataDependencies{
		Required: map[plugin.DataKey]any{tokenproducer.TokenizedPromptDataKey: fwkrequest.TokenizedRequest{}},
	}
}

// ProduceTimeout extends the producer timeout to cover the batch window.
func (p *dataProducer) ProduceTimeout() time.Duration {
	return p.window + produceTimeoutMargin
}

// newDataProducer initializes a new burst prefix cache producer.
func newDataProducer(_ context.Context, name string, cfg config) (*dataProducer, error) {
	if cfg.WindowDurationMs <= 0 {
		return nil, fmt.Errorf("invalid configuration: windowDurationMs must be > 0 (current value: %d)", cfg.WindowDurationMs)
	}
	if cfg.WindowDurationMs > maxWindowDurationMs {
		return nil, fmt.Errorf("invalid configuration: windowDurationMs must be <= %d (current value: %d)", maxWindowDurationMs, cfg.WindowDurationMs)
	}
	if cfg.MaxPerReplica != unlimitedPerReplica && cfg.MaxPerReplica < 1 {
		return nil, fmt.Errorf("invalid configuration: maxPerReplica must be -1 (unlimited) or >= 1 (current value: %d)", cfg.MaxPerReplica)
	}
	if cfg.BlockSizeTokens <= 0 {
		return nil, fmt.Errorf("invalid configuration: blockSizeTokens must be > 0 (current value: %d)", cfg.BlockSizeTokens)
	}
	if cfg.MaxPrefixTokensToMatch < 0 {
		return nil, fmt.Errorf("invalid configuration: maxPrefixTokensToMatch must be >= 0 (current value: %d)", cfg.MaxPrefixTokensToMatch)
	}
	if cfg.MaxPrefixTokensToMatch > 0 && cfg.MaxPrefixTokensToMatch < cfg.BlockSizeTokens {
		return nil, fmt.Errorf("invalid configuration: maxPrefixTokensToMatch (%d) must be 0 or >= blockSizeTokens (%d); a smaller positive value yields zero prefix blocks", cfg.MaxPrefixTokensToMatch, cfg.BlockSizeTokens)
	}
	if cfg.MinColocateBlocks < 0 {
		return nil, fmt.Errorf("invalid configuration: minColocateBlocks must be >= 0 (current value: %d)", cfg.MinColocateBlocks)
	}
	if cfg.MaxBatchSize != unlimitedBatchSize && cfg.MaxBatchSize < 1 {
		return nil, fmt.Errorf("invalid configuration: maxBatchSize must be -1 (unlimited) or >= 1 (current value: %d)", cfg.MaxBatchSize)
	}
	if cfg.BalanceBy == "" {
		cfg.BalanceBy = balanceByRequests
	}
	if cfg.BalanceBy != balanceByRequests && cfg.BalanceBy != balanceByTokens {
		return nil, fmt.Errorf("invalid configuration: balanceBy must be %q or %q (current value: %q)", balanceByRequests, balanceByTokens, cfg.BalanceBy)
	}

	maxBlocks := defaultMaxPrefixBlocks
	if cfg.MaxPrefixTokensToMatch > 0 {
		maxBlocks = cfg.MaxPrefixTokensToMatch / cfg.BlockSizeTokens
	}

	return &dataProducer{
		typedName: plugin.TypedName{Type: PluginType, Name: name},
		config:    cfg,
		window:    time.Duration(cfg.WindowDurationMs) * time.Millisecond,
		maxBlocks: maxBlocks,
		dk:        attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(name),
	}, nil
}

// Produce collects the request into the current batch window, waits for the
// window to seal, then attaches PrefixCacheMatchInfo reflecting the joint
// assignment: a full match on the assigned replica and zero elsewhere.
func (p *dataProducer) Produce(ctx context.Context, request *fwksched.InferenceRequest, pods []fwksched.Endpoint) error {
	hashes := prefixhash.GetBlockHashes(ctx, request, p.config.BlockSizeTokens, p.maxBlocks)
	e := &entry{hashes: hashes, candidates: snapshotCandidates(pods), enqueued: time.Now()}

	p.mu.Lock()
	if err := ctx.Err(); err != nil {
		p.mu.Unlock()
		return err
	}
	if p.batch == nil {
		p.batch = &batch{sealed: make(chan struct{})}
		b := p.batch
		time.AfterFunc(p.window, func() { p.seal(b) })
	}
	b := p.batch
	if p.config.MaxBatchSize != unlimitedBatchSize && b.live >= p.config.MaxBatchSize {
		p.mu.Unlock()
		return fmt.Errorf("burst prefix batch full: maxBatchSize %d reached", p.config.MaxBatchSize)
	}
	if len(b.entries)-b.live > b.live {
		b.pruneCanceled()
	}
	b.entries = append(b.entries, e)
	b.live++
	p.mu.Unlock()

	select {
	case <-b.sealed:
		if err := ctx.Err(); err != nil {
			return err
		}
	case <-ctx.Done():
		p.mu.Lock()
		// Once sealed, assign owns the entries outside the lock.
		if !b.closed {
			e.canceled = true
			e.hashes = nil
			e.candidates = nil
			b.live--
		}
		p.mu.Unlock()
		return ctx.Err()
	}

	log.FromContext(ctx).V(logutil.DEBUG).Info("burst batch sealed", "wait_ms", time.Since(e.enqueued).Milliseconds())

	total := totalBlocks(hashes)
	matched := false
	slot := datalayer.NewSlot[*attrprefix.PrefixCacheMatchInfo](p.dk)
	for _, pod := range pods {
		matchLen := 0
		if e.assigned != nil && pod.GetMetadata().ID == *e.assigned {
			matchLen = total
			matched = true
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		slot.Put(pod, attrprefix.NewPrefixCacheMatchInfo(matchLen, total, p.config.BlockSizeTokens))
	}
	if e.assigned != nil && !matched {
		// The endpoint set changed between batching and release (rolling update or
		// scale event): the assigned replica is not among this request's pods, so
		// no affinity is produced. Surface it rather than degrading silently.
		log.FromContext(ctx).V(logutil.DEBUG).Info("assigned replica absent from request pods; producing zero affinity",
			"assigned", e.assigned.String())
	}
	return nil
}

// seal finalizes a batch: it detaches the batch so later requests start a fresh
// one, computes the joint assignment, and releases all waiting requests.
func (p *dataProducer) seal(b *batch) {
	if p.detach(b) {
		p.finish(b)
	}
}

func (p *dataProducer) detach(b *batch) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	if b.closed {
		return false
	}
	b.closed = true
	if p.batch == b {
		p.batch = nil
	}
	return true
}

func (p *dataProducer) finish(b *batch) {
	if len(b.entries) != b.live {
		b.pruneCanceled()
	}
	assign(b.entries, p.config.MaxPerReplica, p.config.MinColocateBlocks, p.config.BalanceBy == balanceByTokens)
	close(b.sealed)
}

func (b *batch) pruneCanceled() {
	b.entries = slices.DeleteFunc(b.entries, func(e *entry) bool { return e.canceled })
}

// Factory is the factory function for the burst prefix cache producer plugin.
func Factory(name string, rawParameters *json.Decoder, handle plugin.Handle) (plugin.Plugin, error) {
	parameters := defaultConfig
	if rawParameters != nil {
		if err := rawParameters.Decode(&parameters); err != nil {
			return nil, fmt.Errorf("failed to unmarshal burst prefix cache parameters: %w", err)
		}
	}
	if handle == nil {
		return nil, errors.New("plugin handle is required")
	}
	log.FromContext(handle.Context()).V(logutil.DEFAULT).Info("Burst prefix DataProducer initialized", "config", parameters)
	return newDataProducer(handle.Context(), name, parameters)
}

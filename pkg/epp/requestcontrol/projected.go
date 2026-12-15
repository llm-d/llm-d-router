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
	"sync"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	dl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/handlers"
)

type projectedGuard interface {
	ProjectedAdmissionProducer() string
	SetDispatchCost(string, []fwksched.Endpoint)
	EligibleForDispatch([]dl.Endpoint, []fwksched.Endpoint, float64) []fwksched.Endpoint
}

// Preparation runs outside the queue loop. The queue processor checks the result without blocking.
type projectedDispatch struct {
	ctx        context.Context
	d          *Director
	req        *handlers.RequestContext
	guard      projectedGuard
	mu         sync.Mutex
	stopped    bool
	waited     bool
	cancel     context.CancelFunc
	prepared   chan struct{}
	pool       map[*dl.EndpointMetadata]struct{}
	candidates []fwksched.Endpoint
	err        error
}

func (p *projectedDispatch) Prepare() {
	p.mu.Lock()
	defer p.mu.Unlock()
	if !p.stopped && p.prepared == nil {
		p.waited = true
		p.start(false)
	}
}

// start requires mu. The result is published by closing prepared.
func (p *projectedDispatch) start(refresh bool) {
	ctx, cancel := context.WithCancel(p.ctx)
	p.cancel = cancel
	p.prepared = make(chan struct{})
	go func() {
		defer close(p.prepared)
		defer cancel()
		if refresh {
			p.err = p.refreshCost(ctx)
			return
		}
		pool := p.d.endpointCandidates.Locate(ctx, nil)
		p.pool = make(map[*dl.EndpointMetadata]struct{}, len(pool))
		for _, ep := range pool {
			if ep == nil {
				continue
			}
			p.pool[ep.GetMetadata()] = struct{}{}
		}
		p.candidates, p.err = p.d.prepareCandidates(ctx, p.req)
	}()
}

// Recheck prefix credit without repeating tokenization or unrelated producers.
func (p *projectedDispatch) refreshCost(ctx context.Context) error {
	cfg := &p.d.requestControlPlugins
	for _, phase := range []struct {
		name      string
		producers []fwkrh.DataProducer
	}{
		{fwkrh.RequestHandlingDataProducerExtensionPoint, cfg.requestHandlingDataProducers},
		{fwkrh.DataProducerExtensionPoint, cfg.dataProducerPlugins},
	} {
		for _, producer := range phase.producers {
			name := producer.TypedName().Name
			_, match := producer.Produces()[prefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(name)]
			if name != p.guard.ProjectedAdmissionProducer() && !match {
				continue
			}
			if err := p.d.runDataProducers(ctx, phase.name, []fwkrh.DataProducer{producer}, p.req.SchedulingRequest, p.candidates, map[string]struct{}{}); err != nil {
				return errcommon.Error{Code: errcommon.ResourceExhausted, Msg: "cannot refresh request cost"}
			}
		}
	}
	return nil
}

func (p *projectedDispatch) samePool(pool []dl.Endpoint) bool {
	if len(pool) != len(p.pool) {
		return false
	}
	for _, ep := range pool {
		if ep == nil {
			return false
		}
		if _, ok := p.pool[ep.GetMetadata()]; !ok {
			return false
		}
	}
	return true
}

func (p *projectedDispatch) TryDispatch(pool []dl.Endpoint, ceiling float64) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.stopped || p.ctx.Err() != nil {
		return false
	}
	if p.prepared != nil {
		select {
		case <-p.prepared:
		default:
			p.waited = false
			return false
		}
	}
	if p.prepared == nil || !p.samePool(pool) {
		p.waited = false
		p.start(false)
		return false
	}
	if p.err != nil {
		return true
	}
	request := p.req.SchedulingRequest
	if request.Body.TokenizedRequest.TokenCount() == 0 || request.RequestID == "" {
		p.err = errcommon.Error{Code: errcommon.ResourceExhausted, Msg: "missing input for projected admission"}
		return true
	}
	eligible := p.guard.EligibleForDispatch(pool, p.candidates, ceiling)
	if len(eligible) == 0 {
		p.waited = true
		return false
	}
	// A load change can make a previously blocked estimate fit. Check the
	// prefix again before giving credit for the old hit.
	if p.waited {
		p.waited = false
		p.start(true)
		return false
	}
	p.candidates = eligible
	return true
}

func (p *projectedDispatch) Reserved(requestID string) {
	if p.err == nil {
		p.guard.SetDispatchCost(requestID, p.candidates)
	}
}

// Cancellation may win while the processor is selecting or preparing this
// request. Stop future attempts and join preparation before releasing state.
func (p *projectedDispatch) finish() {
	p.mu.Lock()
	p.stopped = true
	p.mu.Unlock()
	if p.prepared != nil {
		p.cancel()
		<-p.prepared
	}
}

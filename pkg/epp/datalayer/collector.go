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

package datalayer

import (
	"context"
	"errors"
	"sync"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const (
	defaultCollectionTimeout = time.Second
)

// Ticker implements a time source for periodic invocation.
// The Ticker is passed in as parameter a Collector to allow control over time
// progress in tests, ensuring tests are deterministic and fast.
type Ticker interface {
	Channel() <-chan time.Time
	Stop()
}

// TimeTicker implements a Ticker based on time.Ticker.
type TimeTicker struct {
	*time.Ticker
}

// NewTimeTicker returns a new time.Ticker with the configured duration.
func NewTimeTicker(d time.Duration) Ticker {
	return &TimeTicker{
		Ticker: time.NewTicker(d),
	}
}

// Channel exposes the ticker's channel.
func (t *TimeTicker) Channel() <-chan time.Time {
	return t.C
}

// Collector runs data collection for a single endpoint.
//
// Lifecycle contract: any in-flight write the collection goroutine performs
// against the endpoint completes before Stop returns. Callers may therefore
// mutate or release endpoint state immediately after Stop returns without
// racing the collection goroutine.
type Collector struct {
	mu     sync.Mutex
	cancel context.CancelFunc
	done   chan struct{}
}

// NewCollector returns a new collector.
func NewCollector() *Collector {
	return &Collector{done: make(chan struct{})}
}

// Start launches the collection goroutine.
// Each PollingDispatcher owns its extractors; the Collector calls Dispatch per tick.
func (c *Collector) Start(ctx context.Context, ticker Ticker, ep fwkdl.Endpoint, dispatchers []fwkdl.PollingDispatcher) error {
	if len(dispatchers) == 0 {
		return errors.New("cannot start collector with empty dispatchers")
	}
	for _, d := range dispatchers {
		if d == nil {
			return errors.New("cannot add nil dispatcher")
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	if c.cancel != nil {
		return errors.New("collector start called multiple times")
	}
	ctx, cancel := context.WithCancel(ctx)
	c.cancel = cancel
	// Expose every outcome series at zero before the first poll, so a first
	// error or timeout after a healthy run is a 0 -> 1 step that rate() and
	// increase() can see, rather than a series born at 1.
	for _, d := range dispatchers {
		metrics.InitDataLayerPollMetrics(d.TypedName().Type)
	}
	now := time.Now()
	for _, d := range dispatchers {
		if aligned, ok := d.(*alignedDispatcher); ok {
			aligned.start(now)
		}
	}
	go c.run(ctx, ticker, ep, dispatchers)
	return nil
}

// Stop cancels the collection goroutine and blocks until it has exited. Idempotent.
func (c *Collector) Stop() {
	c.mu.Lock()
	cancel := c.cancel
	c.mu.Unlock()
	if cancel != nil {
		cancel()
		<-c.done
	}
}

// pollAddresses returns the addresses in meta that a source can poll.
func pollAddresses(meta *fwkdl.EndpointMetadata) [4]string {
	return [4]string{meta.GetMetricsHost(), meta.GetNodeAddress(), meta.GetIPAddress(), meta.GetPort()}
}

func (c *Collector) run(ctx context.Context, ticker Ticker, ep fwkdl.Endpoint, dispatchers []fwkdl.PollingDispatcher) {
	defer func() {
		for _, d := range dispatchers {
			if aligned, ok := d.(*alignedDispatcher); ok {
				aligned.leave()
			}
		}
		close(c.done)
		ticker.Stop()
	}()
	logger := log.FromContext(ctx).WithValues("endpoint", ep.GetMetadata().GetIPAddress())

	statuses := make([]pollStatusRecorder, len(dispatchers))
	for i, disp := range dispatchers {
		statuses[i].slot = fwkdl.NewSlot[*fwkdl.PollStatus](fwkdl.PollStatusDataKey(disp.TypedName().Name))
	}

	hasClock := false // the dispatchers are aligned
	for _, disp := range dispatchers {
		if _, ok := disp.(*alignedDispatcher); ok {
			hasClock = true
			break
		}
	}
	var lastPolled [][4]string // the addresses each dispatcher last polled, or the first ones
	if hasClock {
		addresses := pollAddresses(ep.GetMetadata())
		lastPolled = make([][4]string, len(dispatchers))
		for i := range lastPolled {
			lastPolled[i] = addresses
		}
	}
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.Channel():
			var ticked time.Time
			if hasClock {
				ticked = time.Now()
			}
			for i, disp := range dispatchers {
				if ctx.Err() != nil {
					return
				}
				// Only polls that run are recorded, so a source with a longer
				// interval does not report a success on the ticks it skips.
				// due records the tick, so the source is dispatched without its
				// wrapper, whose Dispatch would record it again.
				var aligned *alignedDispatcher
				switch d := disp.(type) {
				case *intervalDispatcher:
					if !d.due() {
						continue
					}
					disp = d.PollingDispatcher
				case *alignedDispatcher:
					if !d.due(ticked) {
						continue
					}
					aligned, disp = d, d.PollingDispatcher
				}
				dispCtx, cancel := context.WithTimeout(ctx, defaultCollectionTimeout)
				var addresses [4]string
				if aligned != nil && aligned.peers != nil {
					// The first poll after a change of address does not share,
					// because the last scrape can be from the server that had the
					// address before.
					meta := ep.GetMetadata()
					addresses = pollAddresses(meta)
					if lastPolled[i] == addresses && aligned.shared {
						slot := aligned.slot
						slot.Metadata = meta
						dispCtx = fwkdl.WithScrapeSlot(dispCtx, slot)
					}
				}
				deadline, _ := dispCtx.Deadline()
				start := time.Now()
				err := disp.Dispatch(dispCtx, ep)
				end := time.Now()
				cancel()
				skipped := errors.Is(err, fwkdl.ErrPollSkipped)
				if !skipped && aligned != nil && aligned.peers != nil {
					lastPolled[i] = addresses
					aligned.polled(end)
				}
				// Classified against the same instant the duration uses, so a
				// deadline that passes after Dispatch returned is not charged
				// to this poll.
				timedOut := !end.Before(deadline)
				// A poll cut short by Stop says nothing about the endpoint.
				if ctx.Err() != nil {
					return
				}
				if skipped {
					// No poll to count. The endpoint answers another replica, so an
					// earlier failure run of this one is over.
					statuses[i].record(ep, nil, end)
					continue
				}
				tn := disp.TypedName()
				metrics.RecordDataLayerPoll(tn.Type, pollOutcome(err, timedOut), end.Sub(start))
				if err != nil {
					metrics.RecordDataLayerPollError(tn.Type)
					logger.V(logging.DEBUG).Info("dispatch failed", "source", tn, "err", err)
				}
				statuses[i].record(ep, err, end)
			}
		}
	}
}

// pollOutcome classifies a poll the parent context did not cancel. An expired
// deadline takes precedence over the return value, so a nil or unrelated error
// returned after the deadline counts as a timeout. The poll error counter and
// PollStatus keep following the returned error alone.
func pollOutcome(err error, timedOut bool) string {
	switch {
	case timedOut:
		return metrics.DataLayerPollOutcomeTimeout
	case err != nil:
		return metrics.DataLayerPollOutcomeError
	default:
		return metrics.DataLayerPollOutcomeSuccess
	}
}

// pollStatusRecorder tracks one source's failure run for one endpoint and
// writes it to the endpoint as a PollStatus attribute. It writes only when the
// status changes, so a source that keeps succeeding costs nothing.
type pollStatusRecorder struct {
	slot   *fwkdl.Slot[*fwkdl.PollStatus]
	status fwkdl.PollStatus
}

func (r *pollStatusRecorder) record(ep fwkdl.Endpoint, err error, now time.Time) {
	if err == nil {
		if r.status.ConsecutiveFailures == 0 {
			return
		}
		r.status = fwkdl.PollStatus{}
	} else {
		if r.status.ConsecutiveFailures == 0 {
			r.status.FailingSince = now
		}
		r.status.ConsecutiveFailures++
	}
	// AttributeMap does not require Put to clone, so pass a copy the next
	// record cannot modify.
	status := r.status
	r.slot.Put(ep.GetAttributes(), &status)
}

const pollStatusProducerName = "datalayer-poll-status"

// pollStatusProducer declares the PollStatus the collector records for each
// polling source in the data layer configuration.
type pollStatusProducer struct {
	keys map[fwkplugin.DataKey]any
}

// NewPollStatusProducer returns a plugin that declares the PollStatus of each
// polling source in cfg. Added to the plugin handle before data dependencies
// are validated, it makes a consumer of a source's PollStatus fail startup
// unless the runtime polls that source.
func NewPollStatusProducer(cfg *Config) fwkplugin.ProducerPlugin {
	keys := map[fwkplugin.DataKey]any{}
	if cfg != nil {
		for _, src := range cfg.Sources {
			if _, ok := src.Plugin.(fwkdl.PollingDispatcher); ok {
				keys[fwkdl.PollStatusDataKey(src.Plugin.TypedName().Name)] = &fwkdl.PollStatus{}
			}
		}
	}
	return &pollStatusProducer{keys: keys}
}

func (p *pollStatusProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: pollStatusProducerName, Name: pollStatusProducerName}
}

func (p *pollStatusProducer) Produces() map[fwkplugin.DataKey]any { return p.keys }

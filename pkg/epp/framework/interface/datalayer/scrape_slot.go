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

package datalayer

import (
	"context"
	"time"
)

// ScrapeSlot is the scrape interval a poll belongs to. Endpoints that scrape
// one host and port have the same slots, and one endpoint polls a source at most
// once per slot, so a scrape made for a slot can serve the other polls of that
// slot. A later slot has a higher Index. The Index of an endpoint's first poll is
// that of the base tick, which can be inside a longer interval.
type ScrapeSlot struct {
	Index int64
	End   time.Time
	// Fresh is set for the first poll after one that outlasted its slot. That
	// poll may join a fetch in flight, but does not read an earlier result.
	Fresh bool
	// Metadata is what the endpoint had when it got the slot. The poll does not
	// share if the endpoint has other metadata by then: the address can be new.
	Metadata *EndpointMetadata
}

type scrapeSlotKey struct{}

// WithScrapeSlot returns a context for a poll that belongs to slot.
func WithScrapeSlot(ctx context.Context, slot ScrapeSlot) context.Context {
	return context.WithValue(ctx, scrapeSlotKey{}, slot)
}

// ScrapeSlotFrom returns the slot of the poll ctx was made for. ok is false
// when the poll has none.
func ScrapeSlotFrom(ctx context.Context) (slot ScrapeSlot, ok bool) {
	slot, ok = ctx.Value(scrapeSlotKey{}).(ScrapeSlot)
	return slot, ok
}

// ScrapeHostProvider is an optional interface for a PollingDispatcher whose
// source can share one scrape between endpoints without a configured TTL. The
// runtime polls the endpoints of one host and port together and shares the scrape
// of each URL in each scrape period.
type ScrapeHostProvider interface {
	// ScrapeHost returns the host and port that the source scrapes for meta.
	// ok is false when the source does not share scrapes automatically.
	ScrapeHost(meta *EndpointMetadata) (host string, ok bool)
}

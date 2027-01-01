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

package utilization

import (
	"sync"
	"time"

	"k8s.io/apimachinery/pkg/types"
)

// scrapeBaselines remembers, for each endpoint, this replica's in-flight request count when the
// detector first read the endpoint's latest scrape.
type scrapeBaselines struct {
	mu         sync.Mutex
	byEndpoint map[types.NamespacedName]scrapeBaseline
}

type scrapeBaseline struct {
	scrapedAt time.Time
	inFlight  int64
}

// inFlightAt returns the count remembered for the scrape taken at scrapedAt. The first call for a
// newer scrape remembers inFlight.
func (b *scrapeBaselines) inFlightAt(endpoint types.NamespacedName, scrapedAt time.Time, inFlight int64) int64 {
	b.mu.Lock()
	defer b.mu.Unlock()
	baseline, ok := b.byEndpoint[endpoint]
	if ok && !scrapedAt.After(baseline.scrapedAt) {
		return baseline.inFlight
	}
	if b.byEndpoint == nil {
		b.byEndpoint = make(map[types.NamespacedName]scrapeBaseline)
	}
	b.byEndpoint[endpoint] = scrapeBaseline{scrapedAt: scrapedAt, inFlight: inFlight}
	return inFlight
}

func (b *scrapeBaselines) clear() {
	b.mu.Lock()
	defer b.mu.Unlock()
	clear(b.byEndpoint)
}

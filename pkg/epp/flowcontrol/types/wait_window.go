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

package types

import "time"

// RecentWaitWindow is how far back the recent wait of a priority band looks, both on the EPP that
// exports it and on the multi-cluster hub that scrapes it. Scrapes are seconds apart and most see
// no request leave a busy band, so a per-scrape mean would be 0 between departures and hide the backlog.
const RecentWaitWindow = 30 * time.Second

// RecentWaitTotals returns the sum and count of a band's recent wait from those of all the requests
// that left its queue and of the cancelled ones among them. A cancel shows only that the request
// waited at least that long, so cancels count only when they raise the mean: clients that give up
// after a long wait show an overloaded band, but many that give up fast would hide it.
// Cancels are kept or dropped as one group, so fast ones can pull long ones down and long ones can
// be dropped with fast ones. When only cancels left the queue, they all count.
func RecentWaitTotals(sum, count, cancelledSum, cancelledCount float64) (float64, float64) {
	if kept := count - cancelledCount; cancelledCount > 0 && kept > 0 && cancelledSum/cancelledCount < (sum-cancelledSum)/kept {
		return sum - cancelledSum, kept
	}
	return sum, count
}

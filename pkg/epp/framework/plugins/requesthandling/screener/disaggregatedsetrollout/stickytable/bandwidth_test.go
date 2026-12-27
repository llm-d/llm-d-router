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

package stickytable

import (
	"fmt"
	"math/rand/v2"
	"testing"
	"time"
)

// BenchmarkPublishBytesPerPeer reports the bytes one replica publishes per
// second to each peer with sessions live sessions.
// Every 250ms, as the Screener publishes, a fortieth of the sessions send a
// request, so each session sends one every 10s, and a 4000th are replaced by
// new sessions.
func BenchmarkPublishBytesPerPeer(b *testing.B) {
	for _, sessions := range []int{1000, 10000, 65536} {
		b.Run(fmt.Sprintf("sessions=%d", sessions), func(b *testing.B) {
			for b.Loop() {
				c := &clock{t: time.Unix(1_800_000_000, 0)}
				table := New(Config{StateKey: "k", Replica: rand.Uint64(), IdleTTL: 30 * time.Minute, MaxSessions: 1 << 18, Timeout: time.Second, Now: c.now})
				rng := rand.New(rand.NewPCG(1, 2))
				revision := "llama-70b-7f9c4d8b6d"
				keys := make([]uint64, sessions)
				for i := range keys {
					keys[i] = rng.Uint64()
					mustAssign(b, table, nil, keys[i], always, revision, revision)
				}
				syncer := newFakeSyncer()
				const seconds = 60
				for range seconds * 4 {
					c.advance(250 * time.Millisecond)
					for range sessions / 40 {
						mustAssign(b, table, nil, keys[rng.IntN(sessions)], always, revision, revision)
					}
					for range max(1, sessions/4000) {
						i := rng.IntN(sessions)
						keys[i] = rng.Uint64()
						mustAssign(b, table, nil, keys[i], always, revision, revision)
					}
					mustPublish(b, table, batchSyncer{syncer})
				}
				b.ReportMetric(float64(syncer.bytes)/seconds, "bytes/s/peer")
				b.ReportMetric(float64(table.Len()), "entries")
			}
		})
	}
}

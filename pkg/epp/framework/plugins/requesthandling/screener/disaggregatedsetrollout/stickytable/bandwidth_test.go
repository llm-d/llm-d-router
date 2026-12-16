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
	"bytes"
	"context"
	"encoding/gob"
	"fmt"
	"math/rand/v2"
	"testing"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/local"
)

// recordingSyncer records the shard IDs of every SetBatch and the bytes their
// values encode to, which is what a syncer sends to each peer.
type recordingSyncer struct {
	*local.LocalSyncer
	batches [][]string
	bytes   int64
	fail    map[string]error
	// peer, when set, serves PeerSnapshot.
	peer func(spec fwkdl.CrossReplicaSpec, id string) any
}

func (s *recordingSyncer) SetBatch(_ context.Context, spec fwkdl.CrossReplicaSpec, ids []string, _ time.Duration) map[string]error {
	s.batches = append(s.batches, ids)
	for _, id := range ids {
		var buf bytes.Buffer
		if err := gob.NewEncoder(&buf).Encode(spec.Read(id)); err != nil {
			panic(err)
		}
		s.bytes += int64(buf.Len())
	}
	failures := map[string]error{}
	for id, err := range s.fail {
		failures[id] = err
	}
	return failures
}

func (s *recordingSyncer) PeerSnapshot(spec fwkdl.CrossReplicaSpec, id string) (any, uint64, bool) {
	if s.peer == nil {
		return nil, 0, false
	}
	return s.peer(spec, id), 1, true
}

func (s *recordingSyncer) last() []string {
	if len(s.batches) == 0 {
		return nil
	}
	return s.batches[len(s.batches)-1]
}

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
				ctx := context.Background()
				revision := "llama-70b-7f9c4d8b6d"
				keys := make([]uint64, sessions)
				for i := range keys {
					keys[i] = rng.Uint64()
					if _, _, err := table.Assign(ctx, nil, keys[i], always, pick(revision)); err != nil {
						b.Fatal(err)
					}
				}
				syncer := &recordingSyncer{LocalSyncer: local.NewLocalSyncer("l", "a")}
				const seconds = 60
				for range seconds * 4 {
					c.advance(250 * time.Millisecond)
					for range sessions / 40 {
						if _, _, err := table.Assign(ctx, nil, keys[rng.IntN(sessions)], always, pick(revision)); err != nil {
							b.Fatal(err)
						}
					}
					for range max(1, sessions/4000) {
						i := rng.IntN(sessions)
						keys[i] = rng.Uint64()
						if _, _, err := table.Assign(ctx, nil, keys[i], always, pick(revision)); err != nil {
							b.Fatal(err)
						}
					}
					if err := table.Publish(ctx, syncer); err != nil {
						b.Fatal(err)
					}
				}
				b.ReportMetric(float64(syncer.bytes)/seconds, "bytes/s/peer")
				b.ReportMetric(float64(table.Len()), "entries")
			}
		})
	}
}

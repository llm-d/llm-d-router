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

package approximateprefix

import (
	"bytes"
	"encoding/gob"
	"fmt"
	"testing"

	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

var replicationShapes = []struct{ prompts, hashes int }{
	{defaultLRUCapacityPerServer / 8, 8},
	{1000, 500},
	{defaultLRUCapacityPerServer, 1},
}

func replicationWindow(prompts, hashes, extra int) (*dataProducer, []blockHash) {
	p := &dataProducer{recent: newRecentWindow((prompts + extra) * hashes), syncCrossReplicaState: true}
	prompt := make([]blockHash, hashes)
	for i := range prompts {
		for j := range prompt {
			prompt[j] = blockHash(i+1)<<32 | blockHash(j+1)
		}
		p.recent.record("ep", prompt)
	}
	return p, prompt
}

func BenchmarkReadSnapshot(b *testing.B) {
	for _, shape := range replicationShapes {
		for _, state := range []string{"idle", "active_append", "active_trim"} {
			b.Run(fmt.Sprintf("%dx%d/%s", shape.prompts, shape.hashes, state), func(b *testing.B) {
				// Refill outside the timer to bound non-evicting append runs.
				extra := 0
				if state == "active_append" {
					extra = 64
				}
				p, prompt := replicationWindow(shape.prompts, shape.hashes, extra)
				spec := p.CrossReplicaState()
				spec.Read("ep")
				appended := 0
				b.ReportAllocs()
				for b.Loop() {
					if extra > 0 && appended == extra {
						b.StopTimer()
						p, prompt = replicationWindow(shape.prompts, shape.hashes, extra)
						spec = p.CrossReplicaState()
						spec.Read("ep")
						appended = 0
						b.StartTimer()
					}
					if state != "idle" {
						p.recent.record("ep", prompt)
						appended++
					}
					spec.Read("ep")
				}
			})
		}
	}
}

func BenchmarkReplicationTick(b *testing.B) {
	for _, shape := range replicationShapes {
		for _, mode := range []string{"full", "incremental"} {
			for _, state := range []string{"idle", "active"} {
				b.Run(fmt.Sprintf("%dx%d/%s/%s", shape.prompts, shape.hashes, mode, state), func(b *testing.B) {
					p, prompt := replicationWindow(shape.prompts, shape.hashes, 0)
					spec := p.CrossReplicaState()
					tip := spec.Read("ep").(*attrprefix.PrefixHashSet).SequenceTip()
					b.ReportAllocs()
					for b.Loop() {
						if state == "active" {
							p.recent.record("ep", prompt)
						}
						set := spec.Read("ep").(*attrprefix.PrefixHashSet)
						if mode == "full" {
							var buf bytes.Buffer
							if err := gob.NewEncoder(&buf).Encode(set); err != nil {
								b.Fatal(err)
							}
							continue
						}
						for gen := max(tip, set.SequenceBase()); gen < set.SequenceTip(); gen++ {
							dst := make([]byte, 0, set.ElementSize(gen))
							set.AppendElement(dst, gen)
						}
						tip = set.SequenceTip()
					}
				})
			}
		}
	}
}

func BenchmarkReadSnapshotEarlyRetract(b *testing.B) {
	p := &dataProducer{recent: newRecentWindow(defaultLRUCapacityPerServer), syncCrossReplicaState: true}
	p.recent.record("ep", []blockHash{1})
	second := p.recent.record("ep", []blockHash{2})
	p.recent.replace("ep", second, []blockHash{3})
	for i := 4; i < defaultLRUCapacityPerServer; i++ {
		p.recent.record("ep", []blockHash{blockHash(i)})
	}
	buf := p.recent.pending["ep"]
	if got := len(buf.slots) - buf.start; got != defaultLRUCapacityPerServer || !buf.slots[buf.start+2].drop {
		b.Fatalf("unexpected early-retract window: slots=%d start=%d", got, buf.start)
	}
	spec := p.CrossReplicaState()
	b.ReportAllocs()
	for b.Loop() {
		buf.mu.Lock()
		buf.cached = nil
		buf.mu.Unlock()
		spec.Read("ep")
	}
}

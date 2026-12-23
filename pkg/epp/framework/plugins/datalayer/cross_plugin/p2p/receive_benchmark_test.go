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

package p2p

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/internal/crossreplica"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/internal/v2pb"
)

// BenchmarkReceive measures concurrent peers applying messages through each
// receive path. One op is one message that changes the peer's value for every
// endpoint of one state key. Run it with -mutexprofile to see the time spent
// waiting for recvMu.
func BenchmarkReceive(b *testing.B) {
	const endpoints = 100
	endpointIDs := make([]string, endpoints)
	for i := range endpointIDs {
		endpointIDs[i] = fmt.Sprintf("%s/backend-%d", testNamespace, i)
	}
	// A peer alternates between two payloads, because an unchanged value skips
	// the decode.
	var v1Values [2]map[string][]byte
	var v2Values [2][]*v2pb.EndpointValue
	for i := range v1Values {
		raw, err := crossreplica.EncodeValue(&attrconcurrency.InFlightLoad{Requests: int64(i + 1), Tokens: 4096})
		require.NoError(b, err)
		v1Values[i] = make(map[string][]byte, endpoints)
		for _, id := range endpointIDs {
			v1Values[i][id] = raw
			v2Values[i] = append(v2Values[i], &v2pb.EndpointValue{EndpointId: id, Payload: raw})
		}
	}
	paths := map[string]func(s *P2PSyncer, key fwkdl.StateKey, peer string, payload int){
		"v1": func(s *P2PSyncer, key fwkdl.StateKey, peer string, payload int) {
			s.apply(key, envelope{Replica: peer, Pod: peer, Values: v1Values[payload]}, time.Now())
		},
		"v2": func(s *P2PSyncer, key fwkdl.StateKey, peer string, payload int) {
			s.applySnapshotV2(key, peer, peer, v2Values[payload], nil, 0, time.Now())
		},
	}
	for path, apply := range paths {
		for _, keyCount := range []int{1, 4} {
			for _, peers := range []int{1, 4, 16, maxPeers - 1} {
				b.Run(fmt.Sprintf("path=%s/keys=%d/peers=%d", path, keyCount, peers), func(b *testing.B) {
					dst := newReplica(b, "dst", time.Hour, time.Hour)
					keys := make([]fwkdl.StateKey, keyCount)
					for k := range keys {
						spec := dst.loads.spec()
						spec.StateKey = fwkdl.StateKey(fmt.Sprintf("inflight:%d", k))
						keys[k] = spec.StateKey
						require.Empty(b, dst.syncer.SetBatch(context.Background(), spec, endpointIDs, time.Second))
						for p := range peers {
							apply(dst.syncer, spec.StateKey, fmt.Sprintf("peer-%d", p), 1)
						}
					}
					var next atomic.Int64
					var wg sync.WaitGroup
					b.ReportAllocs()
					b.ResetTimer()
					for p := range peers {
						wg.Go(func() {
							peer := fmt.Sprintf("peer-%d", p)
							for i := 0; next.Add(1) <= int64(b.N); i++ {
								apply(dst.syncer, keys[(p+i)%keyCount], peer, i/keyCount%2)
							}
						})
					}
					wg.Wait()
				})
			}
		}
	}
}

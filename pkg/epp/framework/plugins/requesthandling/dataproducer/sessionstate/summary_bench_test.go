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

package sessionstate

import (
	"context"
	"encoding/json"
	"fmt"
	"testing"

	"k8s.io/apimachinery/pkg/types"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

type benchPrefixPeeker struct {
	typedName fwkplugin.TypedName
	blockSize int
	held      map[string]map[uint64]struct{}
}

func (p *benchPrefixPeeker) TypedName() fwkplugin.TypedName {
	return p.typedName
}

func (p *benchPrefixPeeker) PeekPrefixMatch(hashes []uint64, endpointID string) (int, int, bool) {
	epSet := p.held[endpointID]
	matched := 0
	for _, h := range hashes {
		if _, ok := epSet[h]; !ok {
			break
		}
		matched++
	}
	return matched, p.blockSize, true
}

func setupSummaryBenchmark(b *testing.B, numSessions, numEndpoints int) (*Producer, []fwkdl.Endpoint) {
	b.Helper()

	ctx := context.Background()
	handle := fwkplugin.NewEppHandle(ctx, nil)
	peeker := &benchPrefixPeeker{
		typedName: fwkplugin.TypedName{Type: "approx-prefix-cache-producer", Name: "approx-prefix-cache-producer"},
		blockSize: 64,
		held:      make(map[string]map[uint64]struct{}, numEndpoints),
	}
	handle.AddPlugin(peeker.TypedName().Name, peeker)

	plg, err := Factory(SessionStateProducerType, fwkplugin.StrictDecoder(json.RawMessage(`{"evictionTtlSeconds":0,"summaryRefreshSeconds":0}`)), handle)
	if err != nil {
		b.Fatal(err)
	}
	producer := plg.(*Producer)

	endpoints := make([]fwkdl.Endpoint, numEndpoints)
	epIDs := make([]string, numEndpoints)
	for i := range numEndpoints {
		name := fmt.Sprintf("pod-%03d", i)
		ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: name}}, nil)
		if err := producer.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}); err != nil {
			b.Fatal(err)
		}
		endpoints[i] = ep
		epIDs[i] = "default/" + name
		peeker.held[epIDs[i]] = map[uint64]struct{}{1: {}, 2: {}, 3: {}, 4: {}}
	}

	for i := range numSessions {
		epIdx := i % numEndpoints
		epID := epIDs[epIdx]
		uniqueBase := uint64(1000 + i*4)
		hashes := []uint64{1, 2, 3, 4, uniqueBase, uniqueBase + 1, uniqueBase + 2, uniqueBase + 3}
		for _, h := range hashes[4:] {
			peeker.held[epID][h] = struct{}{}
		}
		identity := fmt.Sprintf("sess-%04d", i)
		reqID := fmt.Sprintf("req-%04d", i)
		producer.registry.RecordDispatch(identity, reqID, epID, 512, attrprefix.PromptBlockHashes{
			ProducerName:    peeker.TypedName().Name,
			BlockSizeTokens: 64,
			Hashes:          hashes,
		})
		switch i % 4 {
		case 0:
			// Leave running.
		case 1:
			producer.registry.RecordResponse(identity, reqID, true, TurnUsage{InputTokens: 512, OutputTokens: 32, TotalTokens: 544}, ResponseSignal{FinishReason: reqcommon.FinishReasonToolCalls, HasToolCalls: true})
		case 2:
			producer.registry.RecordResponse(identity, reqID, true, TurnUsage{InputTokens: 512, OutputTokens: 32, TotalTokens: 544}, ResponseSignal{FinishReason: reqcommon.FinishReasonStop})
		case 3:
			producer.registry.RecordResponse(identity, reqID, true, TurnUsage{InputTokens: 512, OutputTokens: 32, TotalTokens: 544}, ResponseSignal{FinishReason: reqcommon.FinishReasonStop})
			producer.registry.mu.Lock()
			rec := producer.registry.sessions[identity]
			rec.state.Status = LifecycleStatusArchived
			rec.publishLocked()
			producer.registry.mu.Unlock()
		}
	}

	producer.RefreshEndpointSummaries()
	return producer, endpoints
}

// BenchmarkEndpointSessionSummary_PickRead verifies that reading the published
// EndpointSessionSummary DynamicAttribute stays O(1) with zero allocations
// regardless of how many sessions are tracked on the endpoint.
func BenchmarkEndpointSessionSummary_PickRead(b *testing.B) {
	for _, numSessions := range []int{1, 100, 1000} {
		b.Run(fmt.Sprintf("sessions=%d", numSessions), func(b *testing.B) {
			_, endpoints := setupSummaryBenchmark(b, numSessions, 1)
			ep := endpoints[0]
			var sink int64
			b.ReportAllocs()
			b.ResetTimer()
			for b.Loop() {
				summary, ok := PeekEndpointSessionSummary(ep)
				if !ok {
					b.Fatal("expected EndpointSessionSummary")
				}
				sink += summary.ActingTokens + summary.IdleTokens + summary.ArchivedTokens + int64(summary.Sessions.Len())
				if summary.Sessions.Has("sess-0000") {
					sink++
				}
			}
			_ = sink
		})
	}
}

// BenchmarkEndpointSessionSummary_Refresh_1000Sessions_64Endpoints measures the
// off-dispatch refresh cost across 1,000 sessions and 64 endpoints.
func BenchmarkEndpointSessionSummary_Refresh_1000Sessions_64Endpoints(b *testing.B) {
	producer, _ := setupSummaryBenchmark(b, 1000, 64)
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		producer.RefreshEndpointSummaries()
	}
}

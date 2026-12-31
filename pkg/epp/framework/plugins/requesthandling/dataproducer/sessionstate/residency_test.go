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
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

type stubPrefixPeeker struct {
	blockSize     int
	held          map[string]map[uint64]struct{}
	unsupported   bool
	overrideMatch int
	useOverride   bool
}

func (s *stubPrefixPeeker) PeekPrefixMatch(hashes []uint64, endpointID string) (int, int, bool) {
	if s.unsupported {
		return 0, s.blockSize, false
	}
	if s.useOverride {
		return s.overrideMatch, s.blockSize, true
	}
	epSet := s.held[endpointID]
	matched := 0
	for _, h := range hashes {
		if _, ok := epSet[h]; !ok {
			break
		}
		matched++
	}
	return matched, s.blockSize, true
}

func TestProducerCapturesPromptBlockHashesLastCompletionAndVisitedEndpoints(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	producer := newTestProducer(t)

	epA := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-a"}}, nil)
	epB := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-b"}}, nil)
	producer.registry.RegisterEndpoint("default/pod-a", epA)
	producer.registry.RegisterEndpoint("default/pod-b", epB)

	req1 := requestWithAgentIdentity("session-kv")
	req1.PutAttribute(producer.promptHashesDK, attrprefix.PromptBlockHashes{
		ProducerName:    "approx-prefix-cache-producer",
		BlockSizeTokens: 64,
		Hashes:          []uint64{101, 102, 103},
	})
	require.NoError(t, producer.RequestHeader(ctx, req1))
	// The director hands the plugin a request confined to its declared keys.
	scoped, _ := datalayer.ScopeRequest(logr.Discard(), fwkrh.PreRequestExtensionPoint, producer, req1)
	require.NoError(t, producer.PreRequest(ctx, scoped, resultWithNamedEndpoint("pod-a")))
	producer.ResponseBody(ctx, req1, finalResponse(fwkrh.TerminationCauseNatural, 192, 48), nil)

	state, ok := ReadSessionState(req1)
	require.True(t, ok)
	assert.Equal(t, "approx-prefix-cache-producer", state.PromptBlockHashes.ProducerName)
	assert.Equal(t, 64, state.PromptBlockHashes.BlockSizeTokens)
	assert.Equal(t, []uint64{101, 102, 103}, state.PromptBlockHashes.Hashes)
	assert.Equal(t, int64(48), state.LastCompletionTokens)
	assert.Equal(t, "default/pod-a", state.LastCompletionEndpoint)
	assert.Equal(t, []string{"default/pod-a"}, state.VisitedEndpoints)

	// Moving to pod-b appends pod-b to VisitedEndpoints while retaining pod-a.
	req2 := requestWithAgentIdentity("session-kv")
	require.NoError(t, producer.RequestHeader(ctx, req2))
	require.NoError(t, producer.PreRequest(ctx, req2, resultWithNamedEndpoint("pod-b")))
	state, _ = ReadSessionState(req2)
	assert.Equal(t, []string{"default/pod-a", "default/pod-b"}, state.VisitedEndpoints)

	// Unregistering pod-a removes pod-a from VisitedEndpoints even though pod-b is bound.
	assert.True(t, producer.registry.UnregisterEndpoint("default/pod-a", epA))
	state, _ = ReadSessionState(req2)
	assert.Equal(t, []string{"default/pod-b"}, state.VisitedEndpoints)
}

func TestDeduplicatedEndpointTokens_SharedPrefixNotDoubleCounted(t *testing.T) {
	t.Parallel()

	peeker := &stubPrefixPeeker{
		blockSize: 64,
		held: map[string]map[uint64]struct{}{
			"default/pod-a": {
				1: {}, 2: {}, 3: {}, 4: {}, // shared system prompt (4 blocks = 256 tokens)
				10: {}, 11: {}, // session 1 unique blocks (2 blocks = 128 tokens)
				20: {}, 21: {}, // session 2 unique blocks (2 blocks = 128 tokens)
			},
		},
	}
	resolve := func(name string) attrprefix.PrefixCachePeeker {
		if name == "approx" {
			return peeker
		}
		return nil
	}

	s1 := SessionState{
		SessionID:              "s1",
		Endpoint:               "default/pod-a",
		LastCompletionTokens:   20,
		LastCompletionEndpoint: "default/pod-a",
		PromptBlockHashes: attrprefix.PromptBlockHashes{
			ProducerName:    "approx",
			BlockSizeTokens: 64,
			Hashes:          []uint64{1, 2, 3, 4, 10, 11},
		},
	}
	s2 := SessionState{
		SessionID:              "s2",
		Endpoint:               "default/pod-a",
		LastCompletionTokens:   30,
		LastCompletionEndpoint: "default/pod-a",
		PromptBlockHashes: attrprefix.PromptBlockHashes{
			ProducerName:    "approx",
			BlockSizeTokens: 64,
			Hashes:          []uint64{1, 2, 3, 4, 20, 21},
		},
	}

	// 8 distinct blocks * 64 = 512 prompt tokens + 20 + 30 completion tokens = 562.
	// Double-counting shared blocks would give 12 * 64 + 50 = 818.
	total := DeduplicatedEndpointTokens([]SessionState{s1, s2}, "default/pod-a", resolve)
	assert.Equal(t, int64(8*64+20+30), total)
}

func TestEstimateSessionEndpointResidency_FallbackWhenProducerMissing(t *testing.T) {
	t.Parallel()

	state := SessionState{
		SessionID:            "s-fallback",
		Endpoint:             "default/pod-a",
		ContextTokens:        500,
		LastCompletionTokens: 50,
		PromptBlockHashes: attrprefix.PromptBlockHashes{
			ProducerName:    "missing-producer",
			BlockSizeTokens: 64,
			Hashes:          []uint64{1, 2},
		},
	}

	// Missing producer falls back to ContextTokens on bound endpoint and 0 elsewhere.
	estBound := EstimateSessionEndpointResidency(state, "default/pod-a", func(string) attrprefix.PrefixCachePeeker { return nil })
	assert.False(t, estBound.FromPrefixPeeker)
	assert.Equal(t, int64(500), estBound.ResidentTokens)

	estOther := EstimateSessionEndpointResidency(state, "default/pod-b", nil)
	assert.False(t, estOther.FromPrefixPeeker)
	assert.Zero(t, estOther.ResidentTokens)

	// DeduplicatedEndpointTokens also falls back cleanly when the producer is missing.
	assert.Equal(t, int64(500), DeduplicatedEndpointTokens([]SessionState{state}, "default/pod-a", nil))
	assert.Zero(t, DeduplicatedEndpointTokens([]SessionState{state}, "default/pod-b", nil))
}

func TestResidencyFallbackWhenPeekerUnsupportedAndMatchedClamping(t *testing.T) {
	t.Parallel()

	state := SessionState{
		SessionID:              "s-unsupported",
		Endpoint:               "default/pod-a",
		ContextTokens:          500,
		LastCompletionTokens:   50,
		LastCompletionEndpoint: "default/pod-a",
		PromptBlockHashes: attrprefix.PromptBlockHashes{
			ProducerName:    "precise",
			BlockSizeTokens: 64,
			Hashes:          []uint64{1, 2},
		},
	}

	unsupported := &stubPrefixPeeker{blockSize: 64, unsupported: true}
	resolveUnsupported := func(string) attrprefix.PrefixCachePeeker { return unsupported }

	estBound := EstimateSessionEndpointResidency(state, "default/pod-a", resolveUnsupported)
	assert.False(t, estBound.FromPrefixPeeker)
	assert.Equal(t, int64(500), estBound.ResidentTokens, "unsupported backend must fall back to ContextTokens on bound endpoint")

	estOther := EstimateSessionEndpointResidency(state, "default/pod-b", resolveUnsupported)
	assert.False(t, estOther.FromPrefixPeeker)
	assert.Zero(t, estOther.ResidentTokens)

	assert.Equal(t, int64(500), DeduplicatedEndpointTokens([]SessionState{state}, "default/pod-a", resolveUnsupported))
	assert.Zero(t, DeduplicatedEndpointTokens([]SessionState{state}, "default/pod-b", resolveUnsupported))

	// Matched blocks returned by a peeker must be clamped to [0, len(Hashes)].
	overMatch := &stubPrefixPeeker{blockSize: 64, overrideMatch: 99, useOverride: true}
	estClampedHigh := EstimateSessionEndpointResidency(state, "default/pod-a", func(string) attrprefix.PrefixCachePeeker { return overMatch })
	assert.True(t, estClampedHigh.FromPrefixPeeker)
	assert.Equal(t, 2, estClampedHigh.MatchedBlocks)
	assert.Equal(t, int64(2*64+50), estClampedHigh.ResidentTokens)

	negMatch := &stubPrefixPeeker{blockSize: 64, overrideMatch: -5, useOverride: true}
	estClampedLow := EstimateSessionEndpointResidency(state, "default/pod-a", func(string) attrprefix.PrefixCachePeeker { return negMatch })
	assert.True(t, estClampedLow.FromPrefixPeeker)
	assert.Equal(t, 0, estClampedLow.MatchedBlocks)
	assert.Zero(t, estClampedLow.ResidentTokens)
}

func TestLastCompletionTokensAttribution_EndpointDeleteAndMigrationAbort(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	peeker := &stubPrefixPeeker{
		blockSize: 64,
		held: map[string]map[uint64]struct{}{
			"default/pod-a": {1: {}, 2: {}},
			"default/pod-b": {1: {}, 2: {}},
			"default/pod-c": {1: {}, 2: {}},
		},
	}
	resolve := func(name string) attrprefix.PrefixCachePeeker {
		if name == "approx" {
			return peeker
		}
		return nil
	}
	hashes := attrprefix.PromptBlockHashes{
		ProducerName:    "approx",
		BlockSizeTokens: 64,
		Hashes:          []uint64{1, 2},
	}

	t.Run("endpoint deletion clears completion tokens instead of crediting other visited endpoints", func(t *testing.T) {
		t.Parallel()

		producer := newTestProducer(t)
		epA := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-a"}}, nil)
		epB := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-b"}}, nil)
		epC := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-c"}}, nil)
		producer.registry.RegisterEndpoint("default/pod-a", epA)
		producer.registry.RegisterEndpoint("default/pod-b", epB)
		producer.registry.RegisterEndpoint("default/pod-c", epC)

		producer.registry.RecordDispatch("sess-del", "r1", "default/pod-a", 128, hashes)
		producer.registry.RecordResponse("sess-del", "r1", true, TurnUsage{InputTokens: 128, OutputTokens: 10, TotalTokens: 138}, ResponseSignal{})
		producer.registry.RecordDispatch("sess-del", "r2", "default/pod-b", 128, hashes)
		producer.registry.RecordResponse("sess-del", "r2", true, TurnUsage{InputTokens: 128, OutputTokens: 20, TotalTokens: 148}, ResponseSignal{})
		producer.registry.RecordDispatch("sess-del", "r3", "default/pod-c", 128, hashes)
		producer.registry.RecordResponse("sess-del", "r3", true, TurnUsage{InputTokens: 128, OutputTokens: 500, TotalTokens: 628}, ResponseSignal{})

		// Delete pod-c; state.Endpoint becomes "" and LastCompletionTokens/Endpoint must clear.
		require.True(t, producer.registry.UnregisterEndpoint("default/pod-c", epC))
		state := producer.registry.GetState("sess-del")
		assert.Empty(t, state.Endpoint)
		assert.Empty(t, state.LastCompletionEndpoint)
		assert.Zero(t, state.LastCompletionTokens)
		assert.Equal(t, []string{"default/pod-a", "default/pod-b"}, state.VisitedEndpoints)

		// Neither pod-a nor pod-b may receive phantom 500 completion tokens.
		assert.Equal(t, int64(2*64), EstimateSessionEndpointResidency(state, "default/pod-a", resolve).ResidentTokens)
		assert.Equal(t, int64(2*64), EstimateSessionEndpointResidency(state, "default/pod-b", resolve).ResidentTokens)
		assert.Equal(t, int64(2*64), DeduplicatedEndpointTokens([]SessionState{state}, "default/pod-a", resolve))
		assert.Equal(t, int64(2*64), DeduplicatedEndpointTokens([]SessionState{state}, "default/pod-b", resolve))
	})

	t.Run("migration then abort attributes completion tokens only to producing endpoint", func(t *testing.T) {
		t.Parallel()

		producer := newTestProducer(t)
		epA := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-a"}}, nil)
		epB := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-b"}}, nil)
		producer.registry.RegisterEndpoint("default/pod-a", epA)
		producer.registry.RegisterEndpoint("default/pod-b", epB)

		req1 := requestWithAgentIdentity("sess-mig")
		req1.RequestID = "r1"
		req1.PutAttribute(producer.promptHashesDK, hashes)
		require.NoError(t, producer.RequestHeader(ctx, req1))
		require.NoError(t, producer.PreRequest(ctx, req1, resultWithNamedEndpoint("pod-a")))
		producer.ResponseBody(ctx, req1, finalResponse(fwkrh.TerminationCauseNatural, 128, 500), nil)

		// Turn 2 migrates to pod-b and aborts abnormally.
		req2 := requestWithAgentIdentity("sess-mig")
		req2.RequestID = "r2"
		req2.PutAttribute(producer.promptHashesDK, hashes)
		require.NoError(t, producer.RequestHeader(ctx, req2))
		require.NoError(t, producer.PreRequest(ctx, req2, resultWithNamedEndpoint("pod-b")))
		producer.ResponseBody(ctx, req2, finalResponse(fwkrh.TerminationCauseError, 0, 0), nil)

		state, ok := ReadSessionState(req2)
		require.True(t, ok)
		assert.Equal(t, "default/pod-b", state.Endpoint)
		assert.Equal(t, "default/pod-a", state.LastCompletionEndpoint)
		assert.Equal(t, int64(500), state.LastCompletionTokens)

		// pod-a holds the 500 completion tokens; pod-b holds only the shared prompt blocks.
		assert.Equal(t, int64(2*64+500), EstimateSessionEndpointResidency(state, "default/pod-a", resolve).ResidentTokens)
		assert.Equal(t, int64(2*64), EstimateSessionEndpointResidency(state, "default/pod-b", resolve).ResidentTokens)
		assert.Equal(t, int64(2*64+500), DeduplicatedEndpointTokens([]SessionState{state}, "default/pod-a", resolve))
		assert.Equal(t, int64(2*64), DeduplicatedEndpointTokens([]SessionState{state}, "default/pod-b", resolve))

		// Unregistering pod-a must still clear LastCompletionTokens even though state.Endpoint is pod-b.
		require.True(t, producer.registry.UnregisterEndpoint("default/pod-a", epA))
		state, _ = ReadSessionState(req2)
		assert.Equal(t, "default/pod-b", state.Endpoint)
		assert.Empty(t, state.LastCompletionEndpoint)
		assert.Zero(t, state.LastCompletionTokens)
	})
}

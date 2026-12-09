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

package implicitidentity

import (
	"testing"
	"testing/synctest"
	"time"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// testIndex builds an index with 4-token blocks and the rest of cfg.
func testIndex(cfg Config) *Index {
	cfg.BlockSizeTokens = 4
	cfg.ApplyDefaults()
	return NewIndex(cfg)
}

// tokens returns n distinct tokens counting up from start.
func tokens(start, n int) []uint32 {
	out := make([]uint32, n)
	for i := range out {
		out[i] = uint32(start + i)
	}
	return out
}

func join(parts ...[]uint32) []uint32 {
	var out []uint32
	for _, p := range parts {
		out = append(out, p...)
	}
	return out
}

// request builds a request with one prompt per element of prompts.
func request(prompts ...[]uint32) *scheduling.InferenceRequest {
	r := &scheduling.InferenceRequest{TargetModel: "m", Body: &fwkrequest.InferenceRequestBody{}}
	if len(prompts) > 0 {
		r.Body.TokenizedRequest = fwkrequest.NewTokenizedRequest(prompts)
	}
	return r
}

func resolve(t *testing.T, ix *Index, prompts ...[]uint32) string {
	t.Helper()
	return ix.ResolveRequest(t.Context(), request(prompts...))
}

func TestResolveContinuesConversation(t *testing.T) {
	ix := testIndex(Config{})
	system := tokens(0, 8)
	turn1 := join(system, tokens(100, 8))

	a := resolve(t, ix, turn1)
	if a == "" {
		t.Fatal("no thread for a new conversation")
	}
	if got := resolve(t, ix, join(turn1, tokens(200, 8))); got != a {
		t.Errorf("next turn got thread %q, want %q", got, a)
	}
	if got := resolve(t, ix, join(system, tokens(300, 8))); got == a {
		t.Error("a conversation sharing only the system prompt continued another thread")
	}
}

func TestResolveSlack(t *testing.T) {
	ix := testIndex(Config{})
	tip := tokens(0, 20) // 5 full blocks: the next request must match the first 4

	a := resolve(t, ix, tip)
	if got := resolve(t, ix, join(tip[:16], tokens(500, 8))); got != a {
		t.Errorf("request changing only the last full block got thread %q, want %q", got, a)
	}
	if got := resolve(t, ix, join(tip[:12], tokens(600, 12))); got == a {
		t.Error("request changing a block before the slack continued the thread")
	}
}

func TestResolveZeroSlack(t *testing.T) {
	zero := 0
	ix := testIndex(Config{ContinuationSlackTokens: &zero})
	tip := tokens(0, 20)

	a := resolve(t, ix, tip)
	if got := resolve(t, ix, join(tip[:16], tokens(500, 8))); got == a {
		t.Error("with no slack, a request changing the last full block continued the thread")
	}
	if got := resolve(t, ix, join(tip, tokens(600, 8))); got != a {
		t.Errorf("with no slack, a request extending the tip got thread %q, want %q", got, a)
	}
}

// TestResolveTokenSlack: a slack smaller than a block forgives only the
// tip's trailing tokens, not its whole last block.
func TestResolveTokenSlack(t *testing.T) {
	two := 2
	ix := testIndex(Config{ContinuationSlackTokens: &two})
	tip := tokens(0, 22) // 5 full blocks + 2 tokens; the first 5 blocks (20 tokens) are required

	a := resolve(t, ix, tip)
	// A request changing the tip's last full block does not continue the
	// thread: the slack covers only the 2 trailing tokens.
	if got := resolve(t, ix, join(tip[:16], tokens(500, 8))); got == a {
		t.Error("request changing the last full block continued the thread under a sub-block slack")
	}
	// Changing only the trailing 2 tokens stays within the slack: the first
	// 5 blocks still match.
	if got := resolve(t, ix, join(tip[:20], tokens(700, 8))); got != a {
		t.Errorf("request changing only the trailing tokens got thread %q, want %q", got, a)
	}
	// A request extending that request continues the thread.
	if got := resolve(t, ix, join(tip[:20], tokens(700, 8), tokens(600, 8))); got != a {
		t.Errorf("request extending the tip got thread %q, want %q", got, a)
	}
}

// TestResolveMultiPromptTokenSlack: earlier prompts' partial tails shift
// block end positions, so the slack cut must use absolute token positions,
// not the block count. Two 2-token prompts before a 12-token prompt make the
// last block end at token 16 of 16: with the default 4-token slack it is
// inside the slack and must not be required.
func TestResolveMultiPromptTokenSlack(t *testing.T) {
	ix := testIndex(Config{})
	head := tokens(0, 2)
	mid := tokens(10, 2)
	tail := tokens(20, 12) // 3 blocks, ending at absolute tokens 8, 12, 16

	a := resolve(t, ix, head, mid, tail)
	// The last block of the third prompt ends inside the slack, so changing
	// it still continues the thread.
	if got := resolve(t, ix, head, mid, join(tail[:8], tokens(500, 4))); got != a {
		t.Errorf("request changing a block inside the slack got thread %q, want %q", got, a)
	}
	// The block ending at token 12 is required: changing it forks.
	if got := resolve(t, ix, head, mid, join(tail[:4], tokens(600, 8))); got == a {
		t.Error("request changing a block below the slack continued the thread")
	}
}

// TestResolveOneBlockTip: a tip with no more full blocks than the slack still
// requires its first block.
func TestResolveOneBlockTip(t *testing.T) {
	ix := testIndex(Config{})

	a := resolve(t, ix, tokens(0, 4))
	if got := resolve(t, ix, tokens(0, 8)); got != a {
		t.Errorf("request extending a one-block tip got thread %q, want %q", got, a)
	}
}

// TestResolveRejectsKeyOfAnotherLength: a byPrefix entry found at a prefix
// length other than its own comes from a hash collision and is not a match.
func TestResolveRejectsKeyOfAnotherLength(t *testing.T) {
	ix := testIndex(Config{})
	prompt := tokens(0, 16)
	rc := getChainHashes(t.Context(), request(prompt), 4)
	ix.byPrefix[rc.hashes[1]] = &threadRecord{id: "collision", prefixLen: 3}

	if got := resolve(t, ix, prompt); got == "collision" {
		t.Error("request continued a thread found under a key of another length")
	}
}

func TestResolveTipOnlyMovesForward(t *testing.T) {
	ix := testIndex(Config{})
	tip := tokens(0, 20)

	a := resolve(t, ix, tip)
	// A shorter request within the slack, such as a retry of the last turn,
	// continues the thread without shrinking its tip.
	if got := resolve(t, ix, tip[:16]); got != a {
		t.Fatalf("shorter request within the slack got thread %q, want %q", got, a)
	}
	// The tip still requires its first 4 blocks, not the 3 the shorter
	// request would require.
	if got := resolve(t, ix, join(tip[:12], tokens(600, 12))); got == a {
		t.Error("request matching only the shorter request's prefix continued the thread")
	}
	if got := resolve(t, ix, join(tip, tokens(500, 8))); got != a {
		t.Errorf("request extending the longer tip got thread %q, want %q", got, a)
	}
}

func TestResolveMultiPrompt(t *testing.T) {
	ix := testIndex(Config{})
	a, b, c := tokens(0, 8), tokens(100, 12), tokens(200, 8)

	first := resolve(t, ix, a, b)
	// A later prompt is chained onto the prompts before it, so sharing only
	// the later prompt is not a continuation.
	if got := resolve(t, ix, c, b); got == first {
		t.Error("request sharing only its second prompt continued another thread")
	}
	if got := resolve(t, ix, a, join(b, tokens(300, 8))); got != first {
		t.Errorf("request extending the second prompt got thread %q, want %q", got, first)
	}
}

func TestResolveRequestsNotRecorded(t *testing.T) {
	ix := testIndex(Config{})

	if got := resolve(t, ix); got != "" {
		t.Errorf("request without tokens got thread %q, want none", got)
	}
	if got := resolve(t, ix, tokens(0, 3)); got != "" {
		t.Errorf("request shorter than a block got thread %q, want none", got)
	}
	if len(ix.threads) != 0 {
		t.Errorf("recorded %d threads, want none", len(ix.threads))
	}
}

func TestResolveMaxThreads(t *testing.T) {
	ix := testIndex(Config{MaxThreads: 1})

	a := resolve(t, ix, tokens(0, 16))
	if got := resolve(t, ix, tokens(100, 16)); got != "" {
		t.Errorf("new conversation in a full table got thread %q, want none", got)
	}
	if got := resolve(t, ix, tokens(0, 24)); got != a {
		t.Errorf("next turn in a full table got thread %q, want %q", got, a)
	}
}

// TestEvictIdle: a thread is removed once it had no request for the eviction
// TTL, counted from its newest request.
func TestEvictIdle(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ix := testIndex(Config{EvictionTTLSeconds: 600})
		a := resolve(t, ix, tokens(0, 16))
		time.Sleep(400 * time.Second)
		resolve(t, ix, tokens(0, 24))
		time.Sleep(400 * time.Second)

		ix.EvictIdle(time.Now())
		if ix.threads[a] == nil {
			t.Fatal("thread with a request within the TTL was removed")
		}
		time.Sleep(300 * time.Second)
		ix.EvictIdle(time.Now())
		if len(ix.threads) != 0 || len(ix.byPrefix) != 0 {
			t.Errorf("eviction after the TTL left threads=%d byPrefix=%d, want 0", len(ix.threads), len(ix.byPrefix))
		}
	})
}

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

// testIndex builds an index with 4-token blocks, a 4-token slack, and the
// rest of cfg. The slack is pinned because the tests were written around
// one block of forgiveness; the default is larger.
func testIndex(cfg Config) *Index {
	cfg.BlockSizeTokens = 4
	if cfg.ContinuationSlackTokens == nil {
		slack := 4
		cfg.ContinuationSlackTokens = &slack
	}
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

// done reports the thread's request as finished, as the plugin's response
// hooks do between one turn and the next.
func done(t *testing.T, ix *Index, id string) {
	t.Helper()
	ix.RequestDone(id, "")
}

func TestResolveContinuesConversation(t *testing.T) {
	ix := testIndex(Config{})
	system := tokens(0, 8)
	turn1 := join(system, tokens(100, 8))

	a := resolve(t, ix, turn1)
	if a == "" {
		t.Fatal("no thread for a new conversation")
	}
	done(t, ix, a)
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
	done(t, ix, a)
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
	done(t, ix, a)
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
	done(t, ix, a)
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
	done(t, ix, a)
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
	done(t, ix, a)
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
	done(t, ix, a)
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
	ix.byPrefix[rc.hashes[1]] = []*threadRecord{{id: "collision", prefixLen: 3}}

	if got := resolve(t, ix, prompt); got == "collision" {
		t.Error("request continued a thread found under a key of another length")
	}
}

func TestResolveTipOnlyMovesForward(t *testing.T) {
	ix := testIndex(Config{})
	tip := tokens(0, 20)

	a := resolve(t, ix, tip)
	done(t, ix, a)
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
	done(t, ix, a)
	if got := resolve(t, ix, join(tip, tokens(500, 8))); got != a {
		t.Errorf("request extending the longer tip got thread %q, want %q", got, a)
	}
}

func TestResolveMultiPrompt(t *testing.T) {
	ix := testIndex(Config{})
	a, b, c := tokens(0, 8), tokens(100, 12), tokens(200, 8)

	first := resolve(t, ix, a, b)
	done(t, ix, first)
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

// TestResolveInFlight: a request arriving while the thread's request is in
// flight cannot be that conversation's next turn, so it starts a thread of
// its own; after RequestDone the conversation's next turn joins again.
func TestResolveInFlight(t *testing.T) {
	ix := testIndex(Config{})
	tip := tokens(0, 20)

	a := resolve(t, ix, tip)
	// A second conversation with the same first message, sent before the
	// first response completes, gets its own thread; both remain reachable
	// under the shared prefix key.
	b := resolve(t, ix, tip)
	if b == a || b == "" {
		t.Fatalf("concurrent conversation got thread %q, want a new one distinct from %q", b, a)
	}
	// A's response completes first. A's next turn then arrives while B is
	// still in flight and joins A's thread: the only idle candidate under the
	// shared key, because B's conversation cannot have sent its next turn.
	ix.RequestDone(a, "")
	if got := resolve(t, ix, join(tip, tokens(500, 8))); got != a {
		t.Errorf("next turn while the other thread is in flight got thread %q, want %q", got, a)
	}
	// B's response completes. B's next turn joins B's thread: A's tip has
	// moved on to A's longer history, so B is the remaining candidate.
	ix.RequestDone(b, "")
	if got := resolve(t, ix, join(tip, tokens(600, 8))); got != b {
		t.Errorf("the other conversation's next turn got thread %q, want %q", got, b)
	}
	// An unknown id, such as a thread from a header or an evicted thread, is
	// a no-op, and so is a report naming another request.
	ix.RequestDone("", "")
	ix.RequestDone("no-such-thread", "")
	ix.RequestDone(a, "another-request")
	if !ix.threads[a].inFlight {
		t.Error("a report naming another request cleared the in-flight flag")
	}
}

// TestResolveRequestScopedDone: the completion report is scoped to the
// request that marked the thread in flight, so a stale duplicate report for
// an earlier request cannot free a thread whose next request is still being
// served.
func TestResolveRequestScopedDone(t *testing.T) {
	ix := testIndex(Config{})
	mk := func(rid string, ids []uint32) *scheduling.InferenceRequest {
		r := &scheduling.InferenceRequest{RequestID: rid, TargetModel: "m", Body: &fwkrequest.InferenceRequestBody{}}
		r.Body.TokenizedRequest = fwkrequest.NewTokenizedRequest([][]uint32{ids})
		return r
	}
	tip := tokens(0, 20)

	a := ix.ResolveRequest(t.Context(), mk("r1", tip))
	ix.RequestDone(a, "r1")
	a2 := ix.ResolveRequest(t.Context(), mk("r2", join(tip, tokens(500, 8))))
	if a2 != a {
		t.Fatalf("next turn got thread %q, want %q", a2, a)
	}
	// A stale duplicate report for r1 arrives while r2 is in flight.
	ix.RequestDone(a, "r1")
	// An identical concurrent request must still fork: a is in flight as r2.
	if twin := ix.ResolveRequest(t.Context(), mk("r3", join(tip, tokens(500, 8)))); twin == a {
		t.Error("a stale report for an earlier request freed the thread")
	}
}

// TestResolveDefaultConfig: the defaults keep the reviewer's scenario in
// miniature — two conversations behind one system prompt with distinct
// first messages — on separate, stable threads.
func TestResolveDefaultConfig(t *testing.T) {
	cfg := Config{}
	cfg.ApplyDefaults()
	if *cfg.ContinuationSlackTokens != defaultContinuationSlackTokens {
		t.Fatalf("default continuationSlackTokens = %d, want %d", *cfg.ContinuationSlackTokens, defaultContinuationSlackTokens)
	}
	ix := NewIndex(cfg)
	mk := func(ids []uint32) *scheduling.InferenceRequest {
		r := &scheduling.InferenceRequest{TargetModel: "m", Body: &fwkrequest.InferenceRequestBody{}}
		r.Body.TokenizedRequest = fwkrequest.NewTokenizedRequest([][]uint32{ids})
		return r
	}
	system := tokens(0, 8000)
	firstA := join(system, tokens(10_000, 30))
	firstB := join(system, tokens(20_000, 30))

	a := ix.ResolveRequest(t.Context(), mk(firstA))
	ix.RequestDone(a, "")
	b := ix.ResolveRequest(t.Context(), mk(firstB))
	ix.RequestDone(b, "")
	if a == b {
		t.Fatal("two conversations with distinct first messages shared a thread")
	}
	if got := ix.ResolveRequest(t.Context(), mk(join(firstA, tokens(30_000, 200), tokens(40_000, 50)))); got != a {
		t.Errorf("next turn got thread %q, want %q", got, a)
	}
	if got := ix.ResolveRequest(t.Context(), mk(join(firstB, tokens(50_000, 200), tokens(60_000, 50)))); got != b {
		t.Errorf("the other conversation's next turn got thread %q, want %q", got, b)
	}
}

// TestResolveNoDescentOntoShorterThread: when every content match at the
// longest matching prefix is in flight, the request starts a thread of its
// own instead of descending to a shorter thread that only shares the prefix;
// that shorter thread keeps serving its own conversation.
func TestResolveNoDescentOntoShorterThread(t *testing.T) {
	ix := testIndex(Config{})
	long := tokens(0, 20)

	u := resolve(t, ix, tokens(0, 4)) // a conversation with a short history
	a := resolve(t, ix, long)         // forks: U is in flight at the shared first block
	if a == u {
		t.Fatal("the longer conversation joined the shorter thread")
	}
	done(t, ix, u)
	// A is still in flight. A request extending A's content matches A's
	// prefix, finds it busy, and must not fall back to idle U.
	if got := resolve(t, ix, join(long, tokens(700, 8))); got == u {
		t.Error("request whose match is in flight hijacked a shorter thread")
	}
	// U's own next turn still joins U.
	if got := resolve(t, ix, join(tokens(0, 4), tokens(800, 8))); got != u {
		t.Errorf("the shorter conversation's next turn got thread %q, want %q", got, u)
	}
}

// TestResolveEarliestCompletedWins: among idle threads with identical tips,
// the one whose request completed first takes the next turn.
func TestResolveEarliestCompletedWins(t *testing.T) {
	ix := testIndex(Config{})
	tip := tokens(0, 20)

	a := resolve(t, ix, tip)
	b := resolve(t, ix, tip)
	done(t, ix, b) // B's response completes first
	done(t, ix, a)
	if got := resolve(t, ix, join(tip, tokens(500, 8))); got != b {
		t.Errorf("next turn got thread %q, want the earliest-completed %q", got, b)
	}
}

// TestResolveTailCheck: two requests sharing every required block but
// differing in the tokens between the last required block and the slack are
// different conversations.
func TestResolveTailCheck(t *testing.T) {
	two := 2
	ix := testIndex(Config{ContinuationSlackTokens: &two})
	// 25 tokens: 5 required blocks (ending at 20), tail tokens 20..22.
	a := resolve(t, ix, tokens(0, 25))
	done(t, ix, a)
	if got := resolve(t, ix, join(tokens(0, 20), tokens(500, 3), tokens(900, 2))); got == a {
		t.Error("request differing only in the tail continued the thread")
	}
	if got := resolve(t, ix, join(tokens(0, 25), tokens(600, 8))); got != a {
		t.Errorf("request extending the tip got thread %q, want %q", got, a)
	}
}

// TestResolveMultiPromptPartialBlockEnd: a prompt's final partial block ends
// at the prompt's end, not at the next block boundary, so a request changing
// an earlier prompt's partial block does not continue the thread.
func TestResolveMultiPromptPartialBlockEnd(t *testing.T) {
	ix := testIndex(Config{})
	head := tokens(0, 6)  // a full block and a partial one ending at token 6
	tail := tokens(10, 4) // a full block ending at token 10

	a := resolve(t, ix, head, tail)
	if got := resolve(t, ix, join(tokens(0, 4), tokens(700, 2)), tail); got == a {
		t.Error("request changing the head prompt's partial block continued the thread")
	}
}

// TestResolveLargeBlocks: blocks larger than the tail hash's stack buffer
// must not panic; the tip's tail is then heap-buffered and matching works as
// usual.
func TestResolveLargeBlocks(t *testing.T) {
	cfg := Config{BlockSizeTokens: 512}
	cfg.ApplyDefaults()
	ix := NewIndex(cfg)
	tip := tokens(0, 1023)

	a := resolve(t, ix, tip)
	ix.RequestDone(a, "")
	if got := resolve(t, ix, join(tip, tokens(500, 513))); got != a {
		t.Errorf("next turn with 512-token blocks got thread %q, want %q", got, a)
	}
}

func TestResolveMaxThreads(t *testing.T) {
	ix := testIndex(Config{MaxThreads: 1})

	a := resolve(t, ix, tokens(0, 16))
	done(t, ix, a)
	if got := resolve(t, ix, tokens(100, 16)); got != "" {
		t.Errorf("new conversation in a full table got thread %q, want none", got)
	}
	if got := resolve(t, ix, tokens(0, 24)); got != a {
		t.Errorf("next turn in a full table got thread %q, want %q", got, a)
	}
}

// TestEvictIdle: a thread is removed once it had no request for the eviction
// TTL, counted from the end of its newest response.
func TestEvictIdle(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ix := testIndex(Config{EvictionTTLSeconds: 600})
		a := resolve(t, ix, tokens(0, 16))
		done(t, ix, a)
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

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

package proxy

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
)

const testNIXLPushEndpoint = testPrefillHostIP1 + ":8000"

func testNIXLPushIdentity(engineID string) nixlPushIdentity {
	return nixlPushIdentity{
		engineID: engineID,
		host:     testPrefillHostIP1,
		port:     5600,
		tpSize:   2,
	}
}

func newTestNIXLPushIdentityCache(t *testing.T, size int) *nixlPushIdentityCache {
	t.Helper()
	cache, err := newNIXLPushIdentityCache(size)
	require.NoError(t, err)
	return cache
}

func TestExtractNIXLPushIdentity(t *testing.T) {
	// kv_transfer_params of a prefill answer from vLLM's NixlPushConnector.
	const pushAnswerKV = `{
		"do_remote_prefill": true,
		"do_remote_decode": false,
		"remote_block_ids": [1, 2, 3],
		"remote_engine_id": "prefill-engine",
		"remote_request_id": "cmpl-prefill",
		"remote_host": "10.0.0.1",
		"remote_port": 5600,
		"tp_size": 2,
		"pp_size": 1,
		"dcp_size": 4,
		"remote_num_tokens": 64,
		"transfer_mode": "push"
	}`
	withSizes := testNIXLPushIdentity("prefill-engine")
	withSizes.ppSize, withSizes.dcpSize = 1, 4

	tests := []struct {
		name   string
		drop   []string
		set    map[string]any
		want   nixlPushIdentity
		wantOK bool
	}{
		{name: "identity_fields", want: withSizes, wantOK: true},
		{name: "absent_optional_sizes", drop: []string{requestFieldPPSize, requestFieldDCPSize}, want: testNIXLPushIdentity("prefill-engine"), wantOK: true},
		{name: "pull_mode", set: map[string]any{requestFieldTransferMode: "pull"}},
		{name: "no_remote_engine_id", drop: []string{reqcommon.FieldRemoteEngineID}},
		{name: "no_remote_host", drop: []string{reqcommon.FieldRemoteHost}},
		{name: "remote_port_as_string", set: map[string]any{reqcommon.FieldRemotePort: "5600"}},
		{name: "no_tp_size", drop: []string{requestFieldTPSize}},
		{name: "null_pp_size", set: map[string]any{requestFieldPPSize: nil}},
		{name: "null_dcp_size", set: map[string]any{requestFieldDCPSize: nil}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var kv map[string]any
			require.NoError(t, json.Unmarshal([]byte(pushAnswerKV), &kv))
			for _, field := range tt.drop {
				delete(kv, field)
			}
			maps.Copy(kv, tt.set)

			got, ok := extractNIXLPushIdentity(kv)
			require.Equal(t, tt.wantOK, ok)
			require.Equal(t, tt.want, got)
		})
	}
}

func TestNIXLPushIdentityCache_PutReplaces(t *testing.T) {
	cache := newTestNIXLPushIdentityCache(t, 4)
	cache.put(testNIXLPushEndpoint, testNIXLPushIdentity("prefill-engine"))
	require.False(t, cache.put(testNIXLPushEndpoint, testNIXLPushIdentity("restarted-engine")))

	got, ok, multipleEngines := cache.get(testNIXLPushEndpoint)
	require.True(t, ok)
	require.False(t, multipleEngines)
	require.Equal(t, testNIXLPushIdentity("restarted-engine"), got)
}

func TestNIXLPushIdentityCache_DropIfMatches(t *testing.T) {
	cache := newTestNIXLPushIdentityCache(t, 4)
	older := testNIXLPushIdentity("prefill-engine")
	newer := testNIXLPushIdentity("restarted-engine")
	cache.put(testNIXLPushEndpoint, newer)

	require.False(t, cache.dropIfMatches(testNIXLPushEndpoint, older))
	require.False(t, cache.dropIfMatches(testPrefillHostIP2+":8000", newer))
	got, ok, _ := cache.get(testNIXLPushEndpoint)
	require.True(t, ok)
	require.Equal(t, newer, got)

	require.True(t, cache.dropIfMatches(testNIXLPushEndpoint, newer))
	_, ok, _ = cache.get(testNIXLPushEndpoint)
	require.False(t, ok)
	require.False(t, cache.dropIfMatches(testNIXLPushEndpoint, newer))
}

// Report a shared endpoint only once. A late failure must not clear that decision.
func TestNIXLPushIdentityCache_FindsMultipleEngines(t *testing.T) {
	onPort := func(engineID string, port float64) nixlPushIdentity {
		identity := testNIXLPushIdentity(engineID)
		identity.port = port
		return identity
	}
	movedHost := testNIXLPushIdentity("prefill-engine-moved")
	movedHost.host = testPrefillHostIP2
	movedHost.port = 5601

	tests := []struct {
		name         string
		answers      []nixlPushIdentity
		wantFound    []bool
		wantMultiple bool
	}{
		{
			name:         "data_parallel_ranks_on_their_own_side_channel_ports",
			answers:      []nixlPushIdentity{onPort("prefill-engine_dp0", 5600), onPort("prefill-engine_dp1", 5601)},
			wantFound:    []bool{false, true},
			wantMultiple: true,
		},
		{
			name: "identity_that_comes_back_after_another_one",
			answers: []nixlPushIdentity{
				testNIXLPushIdentity("prefill-engine_dp0"), testNIXLPushIdentity("prefill-engine_dp1"),
				testNIXLPushIdentity("prefill-engine_dp0"), testNIXLPushIdentity("prefill-engine_dp1"),
			},
			wantFound:    []bool{false, false, true, false},
			wantMultiple: true,
		},
		{
			name:         "engine_on_another_host",
			answers:      []nixlPushIdentity{testNIXLPushIdentity("prefill-engine"), movedHost},
			wantFound:    []bool{false, false},
			wantMultiple: false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cache := newTestNIXLPushIdentityCache(t, 4)
			found := make([]bool, 0, len(tt.answers))
			for _, identity := range tt.answers {
				found = append(found, cache.put(testNIXLPushEndpoint, identity))
			}

			require.Equal(t, tt.wantFound, found)
			if tt.wantMultiple {
				for _, identity := range tt.answers {
					require.False(t, cache.dropIfMatches(testNIXLPushEndpoint, identity))
				}
			}
			_, ok, multipleEngines := cache.get(testNIXLPushEndpoint)
			require.Equal(t, !tt.wantMultiple, ok)
			require.Equal(t, tt.wantMultiple, multipleEngines)
		})
	}
}

func TestNIXLPushIdentityCache_ForgetsOldestReplacedIdentity(t *testing.T) {
	cache := newTestNIXLPushIdentityCache(t, 4)
	cache.put(testNIXLPushEndpoint, testNIXLPushIdentity("prefill-engine"))
	// Restart enough times to remove the original engine from the history.
	for i := range nixlPushReplacedIdentities + 1 {
		cache.put(testNIXLPushEndpoint, testNIXLPushIdentity(fmt.Sprintf("restarted-engine-%d", i)))
	}

	require.False(t, cache.put(testNIXLPushEndpoint, testNIXLPushIdentity("prefill-engine")))
	_, ok, _ := cache.get(testNIXLPushEndpoint)
	require.True(t, ok)
}

func TestNIXLPushCacheKey(t *testing.T) {
	cases := []struct {
		name   string
		header string
		// An empty string clears the client's rank. A nil value keeps it.
		eppRank any
		want    string
	}{
		{name: "no_rank", want: testNIXLPushEndpoint},
		{name: "gateway_pinned_rank", header: "3", want: testNIXLPushEndpoint + "#3"},
		{name: "epp_rank", header: "0", eppRank: "1", want: testNIXLPushEndpoint + "#1"},
		{name: "epp_sends_no_rank", header: "0", eppRank: "", want: testNIXLPushEndpoint},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, nil)
			r.Header.Set(routing.DataParallelRankHeader, tc.header)
			r = r.WithContext(context.WithValue(r.Context(), prefillDPRankKey, tc.eppRank))

			require.Equal(t, tc.want, nixlPushCacheKey(testNIXLPushEndpoint, r))
		})
	}
}

func TestNIXLPushIdentityCache_ConcurrentUse(t *testing.T) {
	cache := newTestNIXLPushIdentityCache(t, 4)
	identity := testNIXLPushIdentity("prefill-engine")
	restarted := testNIXLPushIdentity("restarted-engine")
	// Start all cache users together to help the race detector catch missing locks.
	start := make(chan struct{})
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			<-start
			for range 100 {
				cache.put(testNIXLPushEndpoint, identity)
				cache.put(testNIXLPushEndpoint, restarted)
				_, _, _ = cache.get(testNIXLPushEndpoint)
				cache.dropIfMatches(testNIXLPushEndpoint, identity)
				cache.remove(testNIXLPushEndpoint)
			}
		})
	}
	close(start)
	wg.Wait()
}

// All ranks share one cache and one warning.
func TestStoreNIXLPushIdentity_WarnsOnceWithoutIdentity(t *testing.T) {
	var logged []string
	logger := funcr.New(func(_, args string) {
		logged = append(logged, args)
	}, funcr.Options{Verbosity: logging.DEFAULT})
	ctx := log.IntoContext(context.Background(), logger)
	s := NewProxy(Config{NIXLPushMode: true})
	rankServer := s.Clone()

	pullAnswer := map[string]any{requestFieldTransferMode: "pull"}
	s.storeNIXLPushIdentity(ctx, testNIXLPushEndpoint, pullAnswer)
	s.storeNIXLPushIdentity(ctx, testPrefillHostIP2+":8000", pullAnswer)
	rankServer.storeNIXLPushIdentity(ctx, testNIXLPushEndpoint, pullAnswer)

	require.Len(t, logged, 1)
	require.Contains(t, logged[0], "carries no NIXL push identity")
	require.Contains(t, logged[0], `"target"="`+testNIXLPushEndpoint+`"`)
	require.Contains(t, logged[0], `"transfer_mode"="pull"`)
}

func TestStoreNIXLPushIdentity_WarnsWhenSeveralEnginesAnswer(t *testing.T) {
	var logged []string
	logger := funcr.New(func(_, args string) {
		logged = append(logged, args)
	}, funcr.Options{Verbosity: logging.DEFAULT})
	ctx := log.IntoContext(context.Background(), logger)
	s := NewProxy(Config{NIXLPushMode: true})
	answer := func(engineID string) map[string]any {
		kv := testNIXLPushIdentity(engineID).kvTransferParams()
		kv[requestFieldTransferMode] = nixlTransferModePush
		return kv
	}

	for _, engineID := range []string{"prefill-engine_dp0", "prefill-engine_dp1", "prefill-engine_dp0", "prefill-engine_dp1"} {
		_, ok := s.storeNIXLPushIdentity(ctx, testNIXLPushEndpoint, answer(engineID))
		require.True(t, ok)
	}

	require.Len(t, logged, 1)
	require.Contains(t, logged[0], "several vLLM engines answer")
	require.Contains(t, logged[0], `"target"="`+testNIXLPushEndpoint+`"`)
}

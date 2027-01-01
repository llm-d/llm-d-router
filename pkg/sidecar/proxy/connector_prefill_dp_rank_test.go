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
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
	"github.com/llm-d/llm-d-router/test/sidecar/mock"
)

// prefillRankPath is a running proxy on one of the paths that send a prefill request.
type prefillRankPath struct {
	srv             *Server
	baseAddr        string
	prefillHostPort string
	prefill, decode *mock.ChatCompletionHandler
}

// startPrefillRankTestProxy starts a proxy with mock prefill and decode backends.
// mutate edits the proxy Config after the defaults are set.
func startPrefillRankTestProxy(t *testing.T, connector string, moriWriteParallel bool, bootstrapPort int, mutate ...func(*Config)) prefillRankPath {
	t.Helper()

	decodeHandler := &mock.ChatCompletionHandler{
		Connector:       connector,
		Role:            mock.RoleDecode,
		MoRIIOWriteMode: moriWriteParallel,
	}
	decodeBackend := httptest.NewServer(decodeHandler)
	t.Cleanup(decodeBackend.Close)

	prefillHandler := &mock.ChatCompletionHandler{
		Connector:       connector,
		Role:            mock.RolePrefill,
		MoRIIOWriteMode: moriWriteParallel,
	}
	prefillBackend := httptest.NewServer(prefillHandler)
	t.Cleanup(prefillBackend.Close)

	decodeURL, err := url.Parse(decodeBackend.URL)
	require.NoError(t, err)

	cfg := Config{
		Port:                  "0",
		DecoderURL:            decodeURL,
		KVConnector:           connector,
		MooncakeBootstrapPort: bootstrapPort,
	}
	if moriWriteParallel {
		cfg.MoRIIOWriteMode = true
		cfg.MoRIIOParallelDispatch = true
		cfg.MoRIIODecodePodIP = decodeURL.Hostname()
		cfg.MoRIIODecodeNotifyPort = 61005
		cfg.MoRIIODecodeHandshakePort = 6301
		cfg.MoRIIOPrefillNotifyPort = 61006
		cfg.MoRIIOPrefillHandshakePort = 6302
		cfg.MoRIIOTPSize = 1
		cfg.MoRIIODPSize = 1
	}
	for _, m := range mutate {
		m(&cfg)
	}

	srv := NewProxy(cfg)
	srv.allowlistValidator = &AllowlistValidator{enabled: false}

	ctx, cancel := context.WithCancel(t.Context())
	errCh := make(chan error, 1)
	go func() {
		errCh <- srv.Start(ctx)
	}()

	select {
	case <-srv.readyCh:
	case err := <-errCh:
		cancel()
		require.NoError(t, err)
		t.Fatal("proxy stopped before becoming ready")
	}

	t.Cleanup(func() {
		cancel()
		require.NoError(t, <-errCh)
	})

	return prefillRankPath{
		srv:             srv,
		baseAddr:        "http://" + srv.addr.String(),
		prefillHostPort: strings.TrimPrefix(prefillBackend.URL, "http://"),
		prefill:         prefillHandler,
		decode:          decodeHandler,
	}
}

func sendChatCompletionsRequest(t *testing.T, baseAddr string, headers map[string]string) *http.Response {
	t.Helper()

	req, err := http.NewRequestWithContext(
		t.Context(),
		http.MethodPost,
		baseAddr+reqcommon.PathChatCompletions,
		bytes.NewBufferString(chatCompletionsRequestBody),
	)
	require.NoError(t, err)
	req.Header.Set("Content-Type", "application/json")
	for k, v := range headers {
		req.Header.Set(k, v)
	}

	resp, err := http.DefaultClient.Do(req)
	require.NoError(t, err)
	return resp
}

type mooncakeBootstrapStub struct {
	port    int
	queries atomic.Int32

	mu      sync.RWMutex
	status  int
	body    string
	onQuery func()
}

func startMooncakeBootstrapStub(t *testing.T, initialBody string) *mooncakeBootstrapStub {
	t.Helper()

	stub := &mooncakeBootstrapStub{
		status: http.StatusOK,
		body:   initialBody,
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		stub.queries.Add(1)
		stub.mu.RLock()
		onQuery := stub.onQuery
		stub.mu.RUnlock()
		if onQuery != nil {
			onQuery()
		}
		stub.mu.RLock()
		status := stub.status
		body := stub.body
		stub.mu.RUnlock()
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = w.Write([]byte(body))
	}))
	t.Cleanup(srv.Close)

	u, err := url.Parse(srv.URL)
	require.NoError(t, err)
	port, err := strconv.Atoi(u.Port())
	require.NoError(t, err)
	stub.port = port
	return stub
}

func (b *mooncakeBootstrapStub) setResponse(status int, body string) {
	b.mu.Lock()
	b.status = status
	b.body = body
	b.mu.Unlock()
}

func waitForCompletionCount(t *testing.T, h *mock.ChatCompletionHandler, want int) {
	t.Helper()

	require.EventuallyWithT(t, func(c *assert.CollectT) {
		assert.Len(c, h.GetCompletionRequests(), want)
	}, 2*time.Second, 10*time.Millisecond)
}

func decodeRemoteEngineID(t *testing.T, h *mock.ChatCompletionHandler, idx int) string {
	t.Helper()

	reqs := h.GetCompletionRequests()
	require.Greater(t, len(reqs), idx)
	kvParams, ok := reqs[idx][reqcommon.FieldKVTransferParams].(map[string]any)
	require.True(t, ok)
	engineID, ok := kvParams[reqcommon.FieldRemoteEngineID].(string)
	require.True(t, ok)
	return engineID
}

func kvTransferParamsAt(t *testing.T, h *mock.ChatCompletionHandler, idx int) map[string]any {
	t.Helper()

	reqs := h.GetCompletionRequests()
	require.Greater(t, len(reqs), idx)
	kvParams, ok := reqs[idx][reqcommon.FieldKVTransferParams].(map[string]any)
	require.True(t, ok)
	return kvParams
}

func (b *mooncakeBootstrapStub) setOnQuery(fn func()) {
	b.mu.Lock()
	b.onQuery = fn
	b.mu.Unlock()
}

// Each path builds its prefill request from the client request, which carries the
// decode rank. The NIXL v2 serial, Mooncake, and vllm.Inference paths have
// rank tests of their own.
func TestPrefillDataParallelRank(t *testing.T) {
	cases := []struct {
		name              string
		connector         string
		moriWriteParallel bool
		decodeRank        string
		prefillRankHeader string
		wantPrefillRank   string
	}{
		{
			name:              "offloading_explicit_prefill_rank",
			connector:         constants.KVConnectorOffloading,
			decodeRank:        "0",
			prefillRankHeader: "1",
			wantPrefillRank:   "1",
		},
		{
			name:              "offloading_none_removes_decode_rank",
			connector:         constants.KVConnectorOffloading,
			decodeRank:        "1",
			prefillRankHeader: routing.NoDataParallelRank,
			wantPrefillRank:   "",
		},
		{
			name:              "shared_storage_explicit_prefill_rank",
			connector:         constants.KVConnectorSharedStorage,
			decodeRank:        "0",
			prefillRankHeader: "1",
			wantPrefillRank:   "1",
		},
		{
			name:              "shared_storage_none_removes_decode_rank",
			connector:         constants.KVConnectorSharedStorage,
			decodeRank:        "1",
			prefillRankHeader: routing.NoDataParallelRank,
			wantPrefillRank:   "",
		},
		{
			name:              "nixl_write_parallel_explicit_prefill_rank",
			connector:         constants.KVConnectorNIXLV2,
			moriWriteParallel: true,
			decodeRank:        "0",
			prefillRankHeader: "1",
			wantPrefillRank:   "1",
		},
		{
			name:              "nixl_write_parallel_none_removes_decode_rank",
			connector:         constants.KVConnectorNIXLV2,
			moriWriteParallel: true,
			decodeRank:        "1",
			prefillRankHeader: routing.NoDataParallelRank,
			wantPrefillRank:   "",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			path := startPrefillRankTestProxy(t, tc.connector, tc.moriWriteParallel, 0)
			resp := sendChatCompletionsRequest(t, path.baseAddr, map[string]string{
				routing.PrefillEndpointHeader:         path.prefillHostPort,
				routing.KVCachePrefillHeader:          prefillP2PHostPort(path.prefillHostPort),
				routing.DataParallelRankHeader:        tc.decodeRank,
				routing.PrefillDataParallelRankHeader: tc.prefillRankHeader,
				// SGLang applies the override ahead of the body, so a copy on the
				// prefill request would send it to the decode rank.
				reqcommon.SGLangOverrideRoutedDPRankHeaderKey: tc.decodeRank,
			})
			defer resp.Body.Close()
			require.Equal(t, http.StatusOK, resp.StatusCode)

			waitForCompletionCount(t, path.prefill, 1)
			prefillHeaders := path.prefill.GetCompletionHeaders()[0]
			decodeHeaders := path.decode.GetCompletionHeaders()[0]
			require.Equal(t, tc.wantPrefillRank, prefillHeaders.Get(routing.DataParallelRankHeader))
			require.Equal(t, tc.decodeRank, decodeHeaders.Get(routing.DataParallelRankHeader))
			require.Empty(t, prefillHeaders.Values(reqcommon.SGLangOverrideRoutedDPRankHeaderKey))
			require.Empty(t, decodeHeaders.Values(reqcommon.SGLangOverrideRoutedDPRankHeaderKey))
		})
	}
}

// A request without a prefill or encoder stage keeps the EPP's override, which
// SGLang's native /generate reads in place of x-data-parallel-rank.
func TestDecodeOnlyKeepsSGLangRankOverride(t *testing.T) {
	path := startPrefillRankTestProxy(t, constants.KVConnectorNIXLV2, false, 0)
	resp := sendChatCompletionsRequest(t, path.baseAddr, map[string]string{
		routing.DataParallelRankHeader:                "2",
		reqcommon.SGLangOverrideRoutedDPRankHeaderKey: "2",
	})
	defer resp.Body.Close()
	require.Equal(t, http.StatusOK, resp.StatusCode)

	waitForCompletionCount(t, path.decode, 1)
	require.Equal(t, "2", path.decode.GetCompletionHeaders()[0].Get(reqcommon.SGLangOverrideRoutedDPRankHeaderKey))
	require.Zero(t, path.prefill.RequestCount.Load())
}

// With --moriio-dp-size 1 the sidecar keeps the rank headers, so both MoRI-IO
// WRITE-mode bodies name the rank the prefill request is sent to. The decode
// body's remote_dp_rank is the prefill rank vLLM notifies, and the leader flag
// lets a decode rank that differs from it send that notification.
func TestNIXLV2WriteSingleDPBodiesNamePrefillRank(t *testing.T) {
	cases := []struct {
		name              string
		parallel          bool
		decodeRank        string
		prefillRankHeader string
		wantPrefillRank   string
		wantBodyRank      int
	}{
		{
			name:              "serial_explicit_prefill_rank",
			decodeRank:        "2",
			prefillRankHeader: "1",
			wantPrefillRank:   "1",
			wantBodyRank:      1,
		},
		{
			name:              "serial_none_removes_decode_rank",
			decodeRank:        "2",
			prefillRankHeader: routing.NoDataParallelRank,
			wantPrefillRank:   "",
			wantBodyRank:      0,
		},
		{
			name:            "serial_gateway_rank_on_both_legs",
			decodeRank:      "3",
			wantPrefillRank: "3",
			wantBodyRank:    3,
		},
		{
			name:              "parallel_explicit_prefill_rank",
			parallel:          true,
			decodeRank:        "2",
			prefillRankHeader: "1",
			wantPrefillRank:   "1",
			wantBodyRank:      1,
		},
		{
			name:              "parallel_none_removes_decode_rank",
			parallel:          true,
			decodeRank:        "2",
			prefillRankHeader: routing.NoDataParallelRank,
			wantPrefillRank:   "",
			wantBodyRank:      0,
		},
		{
			name:            "parallel_gateway_rank_on_both_legs",
			parallel:        true,
			decodeRank:      "3",
			wantPrefillRank: "3",
			wantBodyRank:    3,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			path := startPrefillRankTestProxy(t, constants.KVConnectorNIXLV2, true, 0, func(c *Config) {
				c.MoRIIOParallelDispatch = tc.parallel
			})
			resp := sendChatCompletionsRequest(t, path.baseAddr, map[string]string{
				routing.PrefillEndpointHeader:         path.prefillHostPort,
				routing.DataParallelRankHeader:        tc.decodeRank,
				routing.PrefillDataParallelRankHeader: tc.prefillRankHeader,
			})
			defer resp.Body.Close()
			require.Equal(t, http.StatusOK, resp.StatusCode)

			waitForCompletionCount(t, path.prefill, 1)
			waitForCompletionCount(t, path.decode, 1)
			assert.Equal(t, tc.wantPrefillRank, path.prefill.GetCompletionHeaders()[0].Get(routing.DataParallelRankHeader))
			assert.Equal(t, tc.decodeRank, path.decode.GetCompletionHeaders()[0].Get(routing.DataParallelRankHeader))

			pkv := kvTransferParamsAt(t, path.prefill, 0)
			assert.EqualValues(t, tc.wantBodyRank, pkv[requestFieldRemoteDPRank])
			assert.Equal(t, true, pkv[requestFieldRemoteDPRankOverride])
			dkv := kvTransferParamsAt(t, path.decode, 0)
			assert.EqualValues(t, tc.wantBodyRank, dkv[requestFieldRemoteDPRank])
			assert.Equal(t, true, dkv[requestFieldRemoteDPRankOverride])
			assert.Equal(t, true, dkv["is_request_leader"])
		})
	}
}

// Serial dispatch sends decode the rank the prefill response returns, which is
// the rank the prefill worker ran on when the request named none.
func TestNIXLV2SerialWriteSingleDPKeepsReturnedRank(t *testing.T) {
	path := startPrefillRankTestProxy(t, constants.KVConnectorNIXLV2, true, 0, func(c *Config) {
		c.MoRIIOParallelDispatch = false
	})
	path.prefill.RawResponse = `{"kv_transfer_params":{"remote_block_ids":[1,2,3],"remote_engine_id":"prefill-engine",` +
		`"remote_host":"ahost","remote_port":4032,"remote_dp_rank":3,"remote_dp_rank_override":true,"remote_dp_size":4},` +
		`"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65}}`

	resp := sendChatCompletionsRequest(t, path.baseAddr, map[string]string{
		routing.PrefillEndpointHeader: path.prefillHostPort,
	})
	defer resp.Body.Close()
	require.Equal(t, http.StatusOK, resp.StatusCode)

	waitForCompletionCount(t, path.decode, 1)
	assert.Empty(t, path.decode.GetCompletionHeaders()[0].Get(routing.DataParallelRankHeader))
	dkv := kvTransferParamsAt(t, path.decode, 0)
	assert.EqualValues(t, 3, dkv[requestFieldRemoteDPRank])
	assert.Equal(t, true, dkv[requestFieldRemoteDPRankOverride])
	assert.Equal(t, true, dkv["is_request_leader"])
}

func TestMooncakePrefillDPRankRefreshesStaleCache(t *testing.T) {
	const (
		rank0Body   = `{"0": {"engine_id": "engine-dp0"}}`
		rank01Body  = `{"0": {"engine_id": "engine-dp0"}, "1": {"engine_id": "engine-dp1"}}`
		engineRank0 = "engine-dp0"
		engineRank1 = "engine-dp1"
	)

	bootstrap := startMooncakeBootstrapStub(t, rank0Body)
	path := startPrefillRankTestProxy(t, constants.KVConnectorMooncake, false, bootstrap.port)

	resp0 := sendChatCompletionsRequest(t, path.baseAddr, map[string]string{
		routing.PrefillEndpointHeader:         path.prefillHostPort,
		routing.PrefillDataParallelRankHeader: "0",
		routing.DataParallelRankHeader:        "0",
	})
	defer resp0.Body.Close()
	require.Equal(t, http.StatusOK, resp0.StatusCode)
	waitForCompletionCount(t, path.prefill, 1)
	require.Equal(t, int32(1), bootstrap.queries.Load())
	require.Equal(t, engineRank0, decodeRemoteEngineID(t, path.decode, 0))

	bootstrap.setResponse(http.StatusOK, rank01Body)

	resp1 := sendChatCompletionsRequest(t, path.baseAddr, map[string]string{
		routing.PrefillEndpointHeader:         path.prefillHostPort,
		routing.PrefillDataParallelRankHeader: "1",
		routing.DataParallelRankHeader:        "0",
	})
	defer resp1.Body.Close()
	require.Equal(t, http.StatusOK, resp1.StatusCode)
	waitForCompletionCount(t, path.prefill, 2)
	require.Equal(t, int32(2), bootstrap.queries.Load())
	require.Equal(t, "1", path.prefill.GetCompletionHeaders()[1].Get(routing.DataParallelRankHeader))
	require.Equal(t, engineRank1, decodeRemoteEngineID(t, path.decode, 1))
	require.Equal(t, "0", path.decode.GetCompletionHeaders()[1].Get(routing.DataParallelRankHeader))
}

func TestMooncakePrefillDPRankMissingReturnsBadGateway(t *testing.T) {
	const rank0Body = `{"0": {"engine_id": "engine-dp0"}}`

	t.Run("cold_cache_queries_once", func(t *testing.T) {
		bootstrap := startMooncakeBootstrapStub(t, rank0Body)
		path := startPrefillRankTestProxy(t, constants.KVConnectorMooncake, false, bootstrap.port)

		resp := sendChatCompletionsRequest(t, path.baseAddr, map[string]string{
			routing.PrefillEndpointHeader:         path.prefillHostPort,
			routing.PrefillDataParallelRankHeader: "2",
			routing.DataParallelRankHeader:        "0",
		})
		defer resp.Body.Close()
		require.Equal(t, http.StatusBadGateway, resp.StatusCode)
		require.Equal(t, int32(1), bootstrap.queries.Load())
		require.Empty(t, path.prefill.GetCompletionRequests())
		require.Empty(t, path.decode.GetCompletionRequests())
	})

	t.Run("warm_cache_refreshes_once", func(t *testing.T) {
		bootstrap := startMooncakeBootstrapStub(t, rank0Body)
		path := startPrefillRankTestProxy(t, constants.KVConnectorMooncake, false, bootstrap.port)

		seed := sendChatCompletionsRequest(t, path.baseAddr, map[string]string{
			routing.PrefillEndpointHeader:         path.prefillHostPort,
			routing.PrefillDataParallelRankHeader: "0",
		})
		defer seed.Body.Close()
		require.Equal(t, http.StatusOK, seed.StatusCode)
		waitForCompletionCount(t, path.prefill, 1)

		resp := sendChatCompletionsRequest(t, path.baseAddr, map[string]string{
			routing.PrefillEndpointHeader:         path.prefillHostPort,
			routing.PrefillDataParallelRankHeader: "2",
		})
		defer resp.Body.Close()
		require.Equal(t, http.StatusBadGateway, resp.StatusCode)
		require.Equal(t, int32(2), bootstrap.queries.Load())
		require.Len(t, path.prefill.GetCompletionRequests(), 1)
		require.Len(t, path.decode.GetCompletionRequests(), 1)
	})

	t.Run("refresh_error_preserves_cached_ranks", func(t *testing.T) {
		bootstrap := startMooncakeBootstrapStub(t, rank0Body)
		path := startPrefillRankTestProxy(t, constants.KVConnectorMooncake, false, bootstrap.port)

		seed := sendChatCompletionsRequest(t, path.baseAddr, map[string]string{
			routing.PrefillEndpointHeader:         path.prefillHostPort,
			routing.PrefillDataParallelRankHeader: "0",
		})
		defer seed.Body.Close()
		require.Equal(t, http.StatusOK, seed.StatusCode)
		waitForCompletionCount(t, path.prefill, 1)

		bootstrap.setResponse(http.StatusInternalServerError, "")
		missing := sendChatCompletionsRequest(t, path.baseAddr, map[string]string{
			routing.PrefillEndpointHeader:         path.prefillHostPort,
			routing.PrefillDataParallelRankHeader: "1",
		})
		defer missing.Body.Close()
		require.Equal(t, http.StatusBadGateway, missing.StatusCode)
		require.Equal(t, int32(2), bootstrap.queries.Load())

		cached := sendChatCompletionsRequest(t, path.baseAddr, map[string]string{
			routing.PrefillEndpointHeader:         path.prefillHostPort,
			routing.PrefillDataParallelRankHeader: "0",
		})
		defer cached.Body.Close()
		require.Equal(t, http.StatusOK, cached.StatusCode)
		waitForCompletionCount(t, path.prefill, 2)
		require.Equal(t, int32(2), bootstrap.queries.Load())
		require.Equal(t, "engine-dp0", decodeRemoteEngineID(t, path.decode, 1))
	})
}

func TestMooncakePrefillDPRankNoneSelectsRandomRank(t *testing.T) {
	engines := map[string]string{"0": "engine-dp0", "1": "engine-dp1"}
	bootstrap := startMooncakeBootstrapStub(t, `{"0": {"engine_id": "engine-dp0"}, "1": {"engine_id": "engine-dp1"}}`)
	path := startPrefillRankTestProxy(t, constants.KVConnectorMooncake, false, bootstrap.port)

	resp := sendChatCompletionsRequest(t, path.baseAddr, map[string]string{
		routing.PrefillEndpointHeader:         path.prefillHostPort,
		routing.PrefillDataParallelRankHeader: routing.NoDataParallelRank,
		routing.DataParallelRankHeader:        "0",
	})
	defer resp.Body.Close()
	require.Equal(t, http.StatusOK, resp.StatusCode)
	waitForCompletionCount(t, path.prefill, 1)

	gotRank := path.prefill.GetCompletionHeaders()[0].Get(routing.DataParallelRankHeader)
	wantEngine, ok := engines[gotRank]
	require.True(t, ok, "unexpected prefill rank %q", gotRank)
	require.Equal(t, wantEngine, decodeRemoteEngineID(t, path.decode, 0))
}

func TestMooncakePrefillDPRankCanonicalizesNumericHeader(t *testing.T) {
	bootstrap := startMooncakeBootstrapStub(t, `{"0": {"engine_id": "engine-dp0"}, "1": {"engine_id": "engine-dp1"}}`)
	path := startPrefillRankTestProxy(t, constants.KVConnectorMooncake, false, bootstrap.port)

	for i, rawRank := range []string{"01", "+1"} {
		resp := sendChatCompletionsRequest(t, path.baseAddr, map[string]string{
			routing.PrefillEndpointHeader:         path.prefillHostPort,
			routing.PrefillDataParallelRankHeader: rawRank,
			routing.DataParallelRankHeader:        "0",
		})
		defer resp.Body.Close()
		require.Equal(t, http.StatusOK, resp.StatusCode)
		waitForCompletionCount(t, path.prefill, i+1)
		require.Equal(t, "1", path.prefill.GetCompletionHeaders()[i].Get(routing.DataParallelRankHeader))
		require.Equal(t, "engine-dp1", decodeRemoteEngineID(t, path.decode, i))
	}
	require.Equal(t, int32(1), bootstrap.queries.Load())
}

// Under hybrid/external LB the bootstrap registry is keyed by LOCAL dp ranks
// while the EPP-picked rank is GLOBAL, and the prefill frontend routes
// X-data-parallel-rank over the pod-local rank space. The sidecar must resolve
// the EPP rank through the engine_id "_dpN" suffix and pin prefill to the raw
// registry key of that same engine, so decode pulls KV from the engine that
// ran the prefill.
func TestMooncakePrefillDPRankGlobalResolvesRegistryKey(t *testing.T) {
	tests := []struct {
		name            string
		bootstrapBody   string
		eppRank         string
		wantPrefillRank string
		wantEngineID    string
	}{
		{
			name: "start_rank_six_resolves_global_rank_through_suffix",
			// Pod started with --data-parallel-start-rank 6: local keys,
			// global suffixes.
			bootstrapBody:   `{"0": {"engine_id": "engine-abc_dp6"}, "1": {"engine_id": "engine-abc_dp7"}}`,
			eppRank:         "6",
			wantPrefillRank: "0",
			wantEngineID:    "engine-abc_dp6",
		},
		{
			name: "overlapping_local_keys_do_not_shadow_global_rank",
			// dp_size 8, dp_size_local 6, start-rank 2: key "3" exists in
			// both spaces; the EPP rank must resolve through the suffix to
			// key "1" (_dp3), not run prefill on key "3" (_dp5).
			bootstrapBody:   `{"0": {"engine_id": "engine-abc_dp2"}, "1": {"engine_id": "engine-abc_dp3"}, "2": {"engine_id": "engine-abc_dp4"}, "3": {"engine_id": "engine-abc_dp5"}}`,
			eppRank:         "3",
			wantPrefillRank: "1",
			wantEngineID:    "engine-abc_dp3",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			bootstrap := startMooncakeBootstrapStub(t, tc.bootstrapBody)
			path := startPrefillRankTestProxy(t, constants.KVConnectorMooncake, false, bootstrap.port)

			resp := sendChatCompletionsRequest(t, path.baseAddr, map[string]string{
				routing.PrefillEndpointHeader:         path.prefillHostPort,
				routing.PrefillDataParallelRankHeader: tc.eppRank,
				routing.DataParallelRankHeader:        "0",
			})
			defer resp.Body.Close()
			require.Equal(t, http.StatusOK, resp.StatusCode)
			waitForCompletionCount(t, path.prefill, 1)

			require.Equal(t, tc.wantPrefillRank, path.prefill.GetCompletionHeaders()[0].Get(routing.DataParallelRankHeader))
			require.Equal(t, tc.wantEngineID, decodeRemoteEngineID(t, path.decode, 0))
		})
	}
}

// With MooncakeDPRankHeaderMode "global" the prefill header carries the
// resolved engine's dp rank from the engine_id _dpN suffix: the Rust
// engine-core client validates the header against the connected engines'
// global ranks, which a raw registry key does not name on pods with a
// non-zero start rank.
func TestMooncakePrefillDPRankGlobalModeHeader(t *testing.T) {
	tests := []struct {
		name            string
		bootstrapBody   string
		eppRank         string
		wantPrefillRank string
		wantEngineID    string
	}{
		{
			name: "epp_rank_six_sends_suffix_rank",
			// Pod started with --data-parallel-start-rank 6: local keys,
			// global suffixes.
			bootstrapBody:   `{"0": {"engine_id": "engine-abc_dp6"}, "1": {"engine_id": "engine-abc_dp7"}}`,
			eppRank:         "6",
			wantPrefillRank: "6",
			wantEngineID:    "engine-abc_dp6",
		},
		{
			// No EPP rank: the sidecar auto-picks a bootstrap entry, and Go map
			// order makes the pick random across two engines. The invariant is
			// that the header equals the picked engine's suffix rank, checked
			// against the engine_id decode received.
			name:          "auto_picked_engine_sends_its_suffix_rank",
			bootstrapBody: `{"0": {"engine_id": "engine-abc_dp6"}, "1": {"engine_id": "engine-abc_dp7"}}`,
			eppRank:       "",
			wantEngineID:  "",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			bootstrap := startMooncakeBootstrapStub(t, tc.bootstrapBody)
			path := startPrefillRankTestProxy(t, constants.KVConnectorMooncake, false, bootstrap.port)
			path.srv.config.MooncakeDPRankHeaderMode = dpRankHeaderModeGlobal

			headers := map[string]string{
				routing.PrefillEndpointHeader: path.prefillHostPort,
			}
			if tc.eppRank != "" {
				headers[routing.PrefillDataParallelRankHeader] = tc.eppRank
			}
			resp := sendChatCompletionsRequest(t, path.baseAddr, headers)
			defer resp.Body.Close()
			require.Equal(t, http.StatusOK, resp.StatusCode)
			waitForCompletionCount(t, path.prefill, 1)

			gotEngineID := decodeRemoteEngineID(t, path.decode, 0)
			if tc.wantEngineID != "" {
				require.Equal(t, tc.wantEngineID, gotEngineID)
				require.Equal(t, tc.wantPrefillRank, path.prefill.GetCompletionHeaders()[0].Get(routing.DataParallelRankHeader))
				return
			}
			wantRank, ok := mooncakeGlobalRank(gotEngineID)
			require.True(t, ok, "engine_id %q has no dp suffix", gotEngineID)
			require.Equal(t, wantRank, path.prefill.GetCompletionHeaders()[0].Get(routing.DataParallelRankHeader))
		})
	}
}

func TestMooncakePrefillDPRankRefreshCoalescesAndAppliesCooldown(t *testing.T) {
	const (
		rank0Body  = `{"0": {"engine_id": "engine-dp0"}}`
		rank02Body = `{"0": {"engine_id": "engine-dp0"}, "2": {"engine_id": "engine-dp2"}}`
	)

	bootstrap := startMooncakeBootstrapStub(t, rank0Body)
	path := startPrefillRankTestProxy(t, constants.KVConnectorMooncake, false, bootstrap.port)

	// Seed the cache with rank 0 (query #1).
	seed := sendChatCompletionsRequest(t, path.baseAddr, map[string]string{
		routing.PrefillEndpointHeader:         path.prefillHostPort,
		routing.PrefillDataParallelRankHeader: "0",
	})
	defer seed.Body.Close()
	require.Equal(t, http.StatusOK, seed.StatusCode)
	waitForCompletionCount(t, path.prefill, 1)
	require.Equal(t, int32(1), bootstrap.queries.Load())

	// Block the refresh query so concurrent missing-rank requests overlap and coalesce.
	inFlight := make(chan struct{})
	release := make(chan struct{})
	var notifyOnce sync.Once
	bootstrap.setOnQuery(func() {
		notifyOnce.Do(func() { close(inFlight) })
		<-release
	})

	const concurrency = 6
	statuses := make([]int, concurrency)
	errs := make([]error, concurrency)
	var wg sync.WaitGroup
	for i := range concurrency {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			req, err := http.NewRequestWithContext(
				t.Context(),
				http.MethodPost,
				path.baseAddr+reqcommon.PathChatCompletions,
				bytes.NewBufferString(chatCompletionsRequestBody),
			)
			if err != nil {
				errs[idx] = err
				return
			}
			req.Header.Set("Content-Type", "application/json")
			req.Header.Set(routing.PrefillEndpointHeader, path.prefillHostPort)
			req.Header.Set(routing.PrefillDataParallelRankHeader, "2")
			resp, err := http.DefaultClient.Do(req)
			if err != nil {
				errs[idx] = err
				return
			}
			defer resp.Body.Close()
			statuses[idx] = resp.StatusCode
		}(i)
	}

	<-inFlight
	// Release after the first refresh enters the bootstrap stub; any request that
	// arrives while in flight joins the singleflight call, and any request that
	// arrives right after hits the refresh cooldown.
	close(release)
	wg.Wait()
	bootstrap.setOnQuery(nil)

	for i, err := range errs {
		require.NoError(t, err)
		require.Equal(t, http.StatusBadGateway, statuses[i])
	}
	require.Equal(t, int32(2), bootstrap.queries.Load())

	// Repeated miss inside the cooldown window must not query the bootstrap endpoint.
	bootstrap.setResponse(http.StatusOK, rank02Body)
	throttled := sendChatCompletionsRequest(t, path.baseAddr, map[string]string{
		routing.PrefillEndpointHeader:         path.prefillHostPort,
		routing.PrefillDataParallelRankHeader: "2",
	})
	defer throttled.Body.Close()
	require.Equal(t, http.StatusBadGateway, throttled.StatusCode)
	require.Equal(t, int32(2), bootstrap.queries.Load())

	// Once the cooldown has elapsed, the next miss refreshes and discovers rank 2.
	path.srv.mooncakeRefreshAt.Add(path.prefillHostPort, time.Now().Add(-mooncakeBootstrapRefreshCooldown-time.Second))
	recovered := sendChatCompletionsRequest(t, path.baseAddr, map[string]string{
		routing.PrefillEndpointHeader:         path.prefillHostPort,
		routing.PrefillDataParallelRankHeader: "2",
		routing.DataParallelRankHeader:        "0",
	})
	defer recovered.Body.Close()
	require.Equal(t, http.StatusOK, recovered.StatusCode)
	waitForCompletionCount(t, path.prefill, 2)
	require.Equal(t, int32(3), bootstrap.queries.Load())
	require.Equal(t, "2", path.prefill.GetCompletionHeaders()[1].Get(routing.DataParallelRankHeader))
	require.Equal(t, "engine-dp2", decodeRemoteEngineID(t, path.decode, 1))
}

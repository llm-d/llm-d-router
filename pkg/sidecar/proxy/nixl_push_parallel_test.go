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
	"io"
	"maps"
	"net/http"
	"net/http/httptest"
	"net/url"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
	"github.com/llm-d/llm-d-router/test/sidecar/mock"
)

const (
	testNIXLPushEngineID  = "prefill-engine"
	testNIXLPushRequestID = "00000000-0000-0000-0000-000000000003"
	// Use different counts to check which engine supplied the final usage.
	testNIXLPushCachedTokens = 7
)

const streamingChatCompletionsRequestBody = `{
				"model": "Qwen/Qwen2-0.5B",
				"messages": [
				  {"role": "user", "content": "Hello"}
				],
				"max_tokens": 50,
				"stream": true,
				"stream_options": {"include_usage": true}
			}`

type nixlPushParallelEnv struct {
	srv         *Server
	addr        string
	prefillHost string
}

// Start with a cached identity so the first request can run in parallel.
func startNIXLPushParallelProxy(t *testing.T, prefill, decode http.Handler, mutate func(cfg *Config)) *nixlPushParallelEnv {
	t.Helper()
	decodeBackend := httptest.NewServer(decode)
	t.Cleanup(decodeBackend.Close)
	prefillBackend := httptest.NewServer(prefill)
	t.Cleanup(prefillBackend.Close)
	decodeURL, err := url.Parse(decodeBackend.URL)
	require.NoError(t, err)

	cfg := Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorNIXLV2, NIXLPushMode: true}
	if mutate != nil {
		mutate(&cfg)
	}
	env := &nixlPushParallelEnv{prefillHost: strings.TrimPrefix(prefillBackend.URL, "http://")}
	env.addr = startCustomSidecar(t, cfg, func(s *Server) {
		s.nixlPushIdentities.put(env.prefillHost, testNIXLPushIdentity(testNIXLPushEngineID))
		env.srv = s
	})
	return env
}

func (env *nixlPushParallelEnv) send(t *testing.T, body string, clientTimeout time.Duration) (int, string) {
	t.Helper()
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost,
		"http://"+env.addr+reqcommon.PathChatCompletions, strings.NewReader(body))
	require.NoError(t, err)
	req.Header.Add(routing.PrefillEndpointHeader, env.prefillHost)
	resp, err := (&http.Client{Timeout: clientTimeout}).Do(req)
	require.NoError(t, err)
	defer resp.Body.Close()
	respBody, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	return resp.StatusCode, string(respBody)
}

func (env *nixlPushParallelEnv) requireSent(t *testing.T) {
	t.Helper()
	status, body := env.send(t, chatCompletionsRequestBody, 10*time.Second)
	require.Equal(t, http.StatusOK, status, body)
}

func (env *nixlPushParallelEnv) cachedIdentity() (nixlPushIdentity, bool) {
	identity, ok, _ := env.srv.nixlPushIdentities.get(env.prefillHost)
	return identity, ok
}

// The sidecar may remove the identity after the client reads the response.
func (env *nixlPushParallelEnv) requireIdentityDropped(t *testing.T) {
	t.Helper()
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		_, cached := env.cachedIdentity()
		assert.False(c, cached)
	}, time.Second, 10*time.Millisecond)
}

// Cancel when all signals arrive. Wait for the handler before checking the cache.
func (env *nixlPushParallelEnv) serveUntil(t *testing.T, leaveAfter ...<-chan struct{}) {
	t.Helper()
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	req := httptest.NewRequestWithContext(ctx, http.MethodPost, reqcommon.PathChatCompletions,
		strings.NewReader(chatCompletionsRequestBody))
	handled := make(chan struct{})
	go func() {
		defer close(handled)
		env.srv.handleNIXLV2(httptest.NewRecorder(), req, env.prefillHost, p2pRouting{}, reqcommon.APITypeChatCompletions)
	}()
	for _, ch := range leaveAfter {
		requireClosed(t, ch, "the client to leave")
	}
	cancel()
	requireClosed(t, handled, "handleNIXLV2 to return")
}

func requireClosed(t *testing.T, ch <-chan struct{}, what string) {
	t.Helper()
	select {
	case <-ch:
	case <-time.After(time.Second):
		t.Fatalf("timed out waiting for %s", what)
	}
}

func nixlPushPrefillAnswer(t *testing.T, engineID string) string {
	t.Helper()
	return nixlPushPrefillAnswerWith(t, testNIXLPushIdentity(engineID))
}

func nixlPushPrefillAnswerWith(t *testing.T, identity nixlPushIdentity) string {
	t.Helper()
	kv := identity.kvTransferParams()
	kv[requestFieldTransferMode] = nixlTransferModePush
	return nixlPrefillAnswerWith(t, kv)
}

func nixlPrefillAnswerWith(t *testing.T, kv map[string]any) string {
	t.Helper()
	kv[reqcommon.FieldDoRemotePrefill] = true
	kv[reqcommon.FieldDoRemoteDecode] = false
	kv[reqcommon.FieldRemoteBlockIDs] = []int{1, 2, 3}
	kv[reqcommon.FieldRemoteRequestID] = "cmpl-prefill"
	answer, err := json.Marshal(map[string]any{
		reqcommon.FieldKVTransferParams: kv,
		reqcommon.FieldUsage: map[string]any{
			reqcommon.FieldPromptTokensDetails: map[string]any{reqcommon.FieldCachedTokens: testNIXLPushCachedTokens},
		},
	})
	require.NoError(t, err)
	return string(answer)
}

// Wait for decode before answering prefill. Serial dispatch will time out.
func overlapping(prefill, decode http.Handler) (http.Handler, http.Handler) {
	decodeArrived := make(chan struct{})
	var once sync.Once
	wrappedPrefill := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-decodeArrived:
			prefill.ServeHTTP(w, r)
		case <-time.After(5 * time.Second):
			w.WriteHeader(http.StatusInternalServerError)
		}
	})
	wrappedDecode := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		once.Do(func() { close(decodeArrived) })
		decode.ServeHTTP(w, r)
	})
	return wrappedPrefill, wrappedDecode
}

// The HTTP server can detect cancellation only after it reads the request body.
func blockUntilCancelled(arrived, cancelled, stop chan struct{}) http.Handler {
	return http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
		close(arrived)
		select {
		case <-r.Context().Done():
			close(cancelled)
		case <-stop:
		}
	})
}

func newNIXLPushMocks(t *testing.T) (prefill, decode *mock.ChatCompletionHandler) {
	t.Helper()
	prefill = &mock.ChatCompletionHandler{Connector: constants.KVConnectorNIXLV2, Role: mock.RolePrefill,
		RawResponse: nixlPushPrefillAnswer(t, testNIXLPushEngineID)}
	decode = &mock.ChatCompletionHandler{Connector: constants.KVConnectorNIXLV2, Role: mock.RoleDecode}
	return prefill, decode
}

const resentDecodeBody = `{"id":"resent-decode","choices":[]}`

// Record KV parameters on every attempt. The first response stalls after a few bytes
// until the sidecar cancels it. Later attempts return resentDecodeBody.
func staleThenResentDecode(arrived, cancelled, stop chan struct{}, kvParams chan<- map[string]any) http.Handler {
	var requests atomic.Int32
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var request map[string]any
		_ = json.Unmarshal(body, &request)
		kv, _ := request[reqcommon.FieldKVTransferParams].(map[string]any)
		kvParams <- kv
		if requests.Add(1) > 1 {
			statusHandler(http.StatusOK, resentDecodeBody).ServeHTTP(w, r)
			return
		}
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, `{"id":"stale-decode",`)
		_ = http.NewResponseController(w).Flush()
		close(arrived)
		select {
		case <-r.Context().Done():
			close(cancelled)
		case <-stop:
		}
	})
}

func TestNIXLPushSerial_CachesIdentityForNextRequest(t *testing.T) {
	prefill, decode := newNIXLPushMocks(t)
	env := startNIXLPushParallelProxy(t, prefill, decode, nil)
	env.srv.nixlPushIdentities.remove(env.prefillHost)

	env.requireSent(t)

	transferID, ok := kvTransferParamsAt(t, prefill, 0)[requestFieldTransferID].(string)
	require.True(t, ok)
	require.Regexp(t, `^xfer-[0-9a-f-]{36}$`, transferID)
	var answer map[string]any
	require.NoError(t, json.Unmarshal([]byte(prefill.RawResponse), &answer))
	want, ok := answer[reqcommon.FieldKVTransferParams].(map[string]any)
	require.True(t, ok)
	want[requestFieldTransferID] = transferID
	require.Equal(t, want, kvTransferParamsAt(t, decode, 0))
	identity, cached := env.cachedIdentity()
	require.True(t, cached)
	require.Equal(t, testNIXLPushIdentity(testNIXLPushEngineID), identity)

	env.requireSent(t)

	require.NotContains(t, kvTransferParamsAt(t, decode, 1), reqcommon.FieldRemoteBlockIDs)
}

func TestNIXLPushSerial_CachesNoIdentityOutsidePushMode(t *testing.T) {
	prefill, decode := newNIXLPushMocks(t)
	env := startNIXLPushParallelProxy(t, prefill, decode, func(cfg *Config) { cfg.NIXLPushMode = false })
	env.srv.nixlPushIdentities.remove(env.prefillHost)

	env.requireSent(t)

	_, cached := env.cachedIdentity()
	require.False(t, cached)
}

func TestNIXLPush_MultipleChoicesUseDecoderOnly(t *testing.T) {
	for _, tt := range []struct {
		name   string
		cached bool
	}{
		{name: "cold_cache"},
		{name: "warm_cache", cached: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			prefill, decode := newNIXLPushMocks(t)
			env := startNIXLPushParallelProxy(t, prefill, decode, nil)
			if !tt.cached {
				env.srv.nixlPushIdentities.remove(env.prefillHost)
			}
			before := disaggCount(t, metricsutil.DisaggPathPrefillDecode)
			body := `{"model":"m","messages":[{"role":"user","content":"Hi"}],"n":2}`

			status, response := env.send(t, body, 5*time.Second)

			require.Equal(t, http.StatusOK, status, response)
			require.Zero(t, prefill.RequestCount.Load())
			require.Equal(t, [][]byte{[]byte(body)}, decode.GetCompletionRawBodies())
			require.Equal(t, before, disaggCount(t, metricsutil.DisaggPathPrefillDecode))
		})
	}
}

// The EPP picks the pull source for the prefill pod, so it can name the decode pod itself.
func TestNIXLPush_MultipleChoicesDropPullSource(t *testing.T) {
	prefill, decode := newNIXLPushMocks(t)
	env := startNIXLPushParallelProxy(t, prefill, decode, func(cfg *Config) { cfg.EnableP2PPull = true })
	req := httptest.NewRequestWithContext(t.Context(), http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(
		`{"kv_transfer_params":{"remote_kv_source":{"kv_request_id":"k","remote_host":"10.0.0.9","remote_port":7777}},"messages":[{"role":"user","content":"Hi"}],"model":"m","n":2}`))
	req.Header.Set(routing.PrefillEndpointHeader, env.prefillHost)
	req.Header.Set(routing.KVCacheSourceHeader, "10.0.0.9:7777")
	rec := httptest.NewRecorder()

	env.srv.disaggregatedPrefillHandler(reqcommon.APITypeChatCompletions)(rec, req)

	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	require.Zero(t, prefill.RequestCount.Load())
	require.Equal(t, [][]byte{[]byte(`{"messages":[{"role":"user","content":"Hi"}],"model":"m","n":2}`)}, decode.GetCompletionRawBodies())
}

// Both requests must use one transfer ID, even when the engine omits optional sizes.
func TestNIXLPushParallel_TransferParams(t *testing.T) {
	tests := []struct {
		name            string
		ppSize, dcpSize float64
		wantSizes       map[string]any
	}{
		{
			name:      "pp_size_and_dcp_size",
			ppSize:    2,
			dcpSize:   4,
			wantSizes: map[string]any{requestFieldPPSize: float64(2), requestFieldDCPSize: float64(4)},
		},
		{name: "no_pp_size_or_dcp_size"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			identity := testNIXLPushIdentity(testNIXLPushEngineID)
			identity.ppSize, identity.dcpSize = tt.ppSize, tt.dcpSize
			prefillMock, decodeMock := newNIXLPushMocks(t)
			prefillMock.RawResponse = nixlPushPrefillAnswerWith(t, identity)
			prefill, decode := overlapping(prefillMock, decodeMock)
			env := startNIXLPushParallelProxy(t, prefill, decode, nil)
			env.srv.nixlPushIdentities.put(env.prefillHost, identity)
			env.srv.nixlRequestIDFn = func() (string, error) { return testNIXLPushRequestID, nil }

			env.requireSent(t)

			prefillKV := kvTransferParamsAt(t, prefillMock, 0)
			transferID, ok := prefillKV[requestFieldTransferID].(string)
			require.True(t, ok)
			require.Regexp(t, `^xfer-[0-9a-f-]{36}$`, transferID)
			require.Equal(t, map[string]any{
				reqcommon.FieldDoRemoteDecode:  true,
				reqcommon.FieldDoRemotePrefill: false,
				reqcommon.FieldRemoteEngineID:  nil,
				reqcommon.FieldRemoteBlockIDs:  nil,
				reqcommon.FieldRemoteHost:      nil,
				reqcommon.FieldRemotePort:      nil,
				requestFieldTransferID:         transferID,
			}, prefillKV)

			want := map[string]any{
				reqcommon.FieldRemoteEngineID:  testNIXLPushEngineID,
				reqcommon.FieldRemoteHost:      testPrefillHostIP1,
				reqcommon.FieldRemotePort:      float64(5600),
				requestFieldTPSize:             float64(2),
				reqcommon.FieldDoRemotePrefill: true,
				reqcommon.FieldDoRemoteDecode:  false,
				reqcommon.FieldRemoteRequestID: testNIXLPushRequestID,
				requestFieldTransferID:         transferID,
			}
			maps.Copy(want, tt.wantSizes)
			require.Equal(t, want, kvTransferParamsAt(t, decodeMock, 0))
			require.Equal(t, testNIXLPushRequestID, prefillMock.GetCompletionHeaders()[0].Get(reqcommon.RequestIDHeaderKey))
			require.Equal(t, testNIXLPushRequestID, decodeMock.GetCompletionHeaders()[0].Get(reqcommon.RequestIDHeaderKey))
		})
	}
}

func TestNIXLPushParallel_SendsDecodeAsOneRequestDespiteDecodeChunkSize(t *testing.T) {
	prefill, decode := newNIXLPushMocks(t)
	// Below the request's max_tokens, so the serial path splits decode.
	env := startNIXLPushParallelProxy(t, prefill, decode, func(cfg *Config) { cfg.DecodeChunkSize = 5 })

	env.requireSent(t)

	require.Len(t, decode.GetCompletionRequests(), 1)
}

func TestNIXLPushParallel_PrefillFailureCancelsDecodeAndDropsIdentity(t *testing.T) {
	decodeCancelled, stop := make(chan struct{}), make(chan struct{})
	prefillMock := &mock.ChatCompletionHandler{FailForFirstN: 1, FailStatusCode: http.StatusInternalServerError}
	prefill, decode := overlapping(prefillMock, blockUntilCancelled(make(chan struct{}), decodeCancelled, stop))
	// A 500 must reach the client even when retries remain.
	env := startNIXLPushParallelProxy(t, prefill, decode, func(cfg *Config) { cfg.PrefillMaxRetries = 2 })
	t.Cleanup(func() { close(stop) })

	status, _ := env.send(t, chatCompletionsRequestBody, 8*time.Second)
	require.Equal(t, http.StatusInternalServerError, status)
	require.Equal(t, int32(1), prefillMock.RequestCount.Load())
	requireClosed(t, decodeCancelled, "the decode request to be cancelled")
	env.requireIdentityDropped(t)
}

func TestNIXLPushParallel_PrefillTimeoutAnswers504AndDropsIdentity(t *testing.T) {
	prefillCancelled, decodeCancelled, stop := make(chan struct{}), make(chan struct{}), make(chan struct{})
	env := startNIXLPushParallelProxy(t,
		blockUntilCancelled(make(chan struct{}), prefillCancelled, stop),
		blockUntilCancelled(make(chan struct{}), decodeCancelled, stop),
		func(cfg *Config) { cfg.NIXLPushPrefillTimeout = 500 * time.Millisecond },
	)
	t.Cleanup(func() { close(stop) })

	status, body := env.send(t, chatCompletionsRequestBody, 8*time.Second)
	require.Equal(t, http.StatusGatewayTimeout, status)
	require.Contains(t, body, nixlPushPrefillTimeoutMessage)
	requireClosed(t, prefillCancelled, "the prefill request to be cancelled")
	requireClosed(t, decodeCancelled, "the decode request to be cancelled")
	env.requireIdentityDropped(t)
}

func TestNIXLPushParallel_ClientGoneKeepsIdentity(t *testing.T) {
	prefillArrived, decodeArrived, stop := make(chan struct{}), make(chan struct{}), make(chan struct{})
	env := startNIXLPushParallelProxy(t,
		blockUntilCancelled(prefillArrived, make(chan struct{}), stop),
		blockUntilCancelled(decodeArrived, make(chan struct{}), stop),
		nil,
	)
	t.Cleanup(func() { close(stop) })

	before := snapshotStageMetrics(t)
	env.serveUntil(t, prefillArrived, decodeArrived)

	require.Equal(t, stageMetrics{prefillCount: 1}, snapshotStageMetrics(t).delta(before))
	_, cached := env.cachedIdentity()
	require.True(t, cached)
}

// The 503 arrived before the client left, so it still counts as a prefill error.
func TestNIXLPushParallel_ClientGoneDuringRetryBackoffKeepsIdentity(t *testing.T) {
	decodeCancelled, stop := make(chan struct{}), make(chan struct{})
	prefillMock := &mock.ChatCompletionHandler{FailForFirstN: 1, FailStatusCode: http.StatusServiceUnavailable}
	prefill, decode := overlapping(prefillMock, blockUntilCancelled(make(chan struct{}), decodeCancelled, stop))
	env := startNIXLPushParallelProxy(t, prefill, decode, func(cfg *Config) {
		cfg.PrefillMaxRetries = 1
		cfg.PrefillRetryBackoff = time.Minute
	})
	t.Cleanup(func() { close(stop) })
	before := snapshotStageMetrics(t)

	env.serveUntil(t, decodeCancelled)

	require.Equal(t, int32(1), prefillMock.RequestCount.Load())
	require.Equal(t, stageMetrics{prefillCount: 1, prefillErrors: 1}, snapshotStageMetrics(t).delta(before))
	_, cached := env.cachedIdentity()
	require.True(t, cached)
}

func TestNIXLPushParallel_CachesIdentityPerPrefillRank(t *testing.T) {
	prefill, decode := newNIXLPushMocks(t)
	prefill.RawResponse = nixlPushPrefillAnswer(t, "prefill-engine_dp1")
	env := startNIXLPushParallelProxy(t, prefill, decode, nil)

	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost,
		"http://"+env.addr+reqcommon.PathChatCompletions, strings.NewReader(chatCompletionsRequestBody))
	require.NoError(t, err)
	req.Header.Set(routing.PrefillEndpointHeader, env.prefillHost)
	req.Header.Set(routing.PrefillDataParallelRankHeader, "1")
	resp, err := (&http.Client{Timeout: 10 * time.Second}).Do(req)
	require.NoError(t, err)
	_, _ = io.Copy(io.Discard, resp.Body)
	require.NoError(t, resp.Body.Close())
	require.Equal(t, http.StatusOK, resp.StatusCode)

	identity, cached, _ := env.srv.nixlPushIdentities.get(env.prefillHost + "#1")
	require.True(t, cached)
	require.Equal(t, testNIXLPushIdentity("prefill-engine_dp1"), identity)
	identity, cached = env.cachedIdentity()
	require.True(t, cached)
	require.Equal(t, testNIXLPushIdentity(testNIXLPushEngineID), identity)
}

func TestNIXLPushParallel_InvalidPrefillCancelsDecode(t *testing.T) {
	cancelled, stop := make(chan struct{}), make(chan struct{})
	prefill, decode := overlapping(statusHandler(http.StatusOK, "not json"),
		blockUntilCancelled(make(chan struct{}), cancelled, stop))
	env := startNIXLPushParallelProxy(t, prefill, decode, func(cfg *Config) { cfg.PrefillMaxRetries = 1 })
	t.Cleanup(func() { close(stop) })
	before := snapshotStageMetrics(t)

	status, body := env.send(t, chatCompletionsRequestBody, 5*time.Second)

	require.Equal(t, http.StatusBadGateway, status)
	require.NotContains(t, body, "not json")
	require.True(t, json.Valid([]byte(body)))
	requireClosed(t, cancelled, "decode to be cancelled")
	env.requireIdentityDropped(t)
	require.Equal(t, stageMetrics{prefillCount: 1, prefillErrors: 1}, snapshotStageMetrics(t).delta(before))
}

func TestNIXLPushParallel_ResendsDecodeWithPrefillResponse(t *testing.T) {
	tests := []struct {
		name          string
		prefillAnswer string
		wantCached    nixlPushIdentity
	}{
		{
			name:          "another_nixl_push_identity",
			prefillAnswer: nixlPushPrefillAnswer(t, "restarted-engine"),
			wantCached:    testNIXLPushIdentity("restarted-engine"),
		},
		{
			name:          "no_nixl_push_identity",
			prefillAnswer: nixlPrefillAnswerWith(t, testNIXLPushIdentity(testNIXLPushEngineID).kvTransferParams()),
			wantCached:    nixlPushIdentity{},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			decodeArrived, decodeCancelled, stop := make(chan struct{}), make(chan struct{}), make(chan struct{})
			decodeKV := make(chan map[string]any, 4)
			prefillMock, _ := newNIXLPushMocks(t)
			prefillMock.RawResponse = tt.prefillAnswer
			prefill := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				select {
				case <-decodeArrived:
					prefillMock.ServeHTTP(w, r)
				case <-stop:
				}
			})
			env := startNIXLPushParallelProxy(t, prefill, staleThenResentDecode(decodeArrived, decodeCancelled, stop, decodeKV), nil)
			t.Cleanup(func() { close(stop) })

			status, body := env.send(t, chatCompletionsRequestBody, 10*time.Second)
			require.Equal(t, http.StatusOK, status)
			require.Equal(t, resentDecodeBody, body)
			requireClosed(t, decodeCancelled, "the first decode request to be cancelled")

			// The second decode uses the new identity and the original transfer ID.
			transferID := kvTransferParamsAt(t, prefillMock, 0)[requestFieldTransferID]
			require.NotNil(t, transferID)
			require.Equal(t, transferID, (<-decodeKV)[requestFieldTransferID])
			var answer map[string]any
			require.NoError(t, json.Unmarshal([]byte(prefillMock.RawResponse), &answer))
			want, ok := answer[reqcommon.FieldKVTransferParams].(map[string]any)
			require.True(t, ok)
			want[requestFieldTransferID] = transferID
			require.Equal(t, want, <-decodeKV)

			identity, _ := env.cachedIdentity()
			require.Equal(t, tt.wantCached, identity)
		})
	}
}

func failDecodeAfterPrefill(arrived, stop <-chan struct{}) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-arrived:
			statusHandler(http.StatusInternalServerError, `{"error":"decode boom"}`).ServeHTTP(w, r)
		case <-stop:
		}
	})
}

func TestNIXLPushParallel_DecodeFailureCancelsPrefillAndDropsIdentity(t *testing.T) {
	prefillArrived, prefillCancelled, stop := make(chan struct{}), make(chan struct{}), make(chan struct{})
	decode := failDecodeAfterPrefill(prefillArrived, stop)
	env := startNIXLPushParallelProxy(t, blockUntilCancelled(prefillArrived, prefillCancelled, stop), decode, nil)
	t.Cleanup(func() { close(stop) })

	status, body := env.send(t, chatCompletionsRequestBody, 8*time.Second)
	require.Equal(t, http.StatusInternalServerError, status)
	require.Contains(t, body, "decode boom")
	requireClosed(t, prefillCancelled, "the prefill request to be cancelled")
	env.requireIdentityDropped(t)
}

func TestNIXLPushParallel_ReportsPrefillCachedTokens(t *testing.T) {
	const streamedDecodeResponse = "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n" +
		"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":64,\"completion_tokens\":1,\"total_tokens\":65,\"prompt_tokens_details\":{\"cached_tokens\":49}}}\n\n" +
		"data: [DONE]\n\n"
	tests := []struct {
		name               string
		requestBody        string
		decodeResponseType string
		decodeResponse     string
		// A different prefill engine triggers a second decode request.
		prefillEngine string
	}{
		{name: "json_response", requestBody: chatCompletionsRequestBody, prefillEngine: testNIXLPushEngineID},
		{
			name:               "streamed_response",
			requestBody:        streamingChatCompletionsRequestBody,
			decodeResponseType: eventStreamContentType,
			decodeResponse:     streamedDecodeResponse,
			prefillEngine:      testNIXLPushEngineID,
		},
		{name: "json_response_sent_again", requestBody: chatCompletionsRequestBody, prefillEngine: "restarted-engine"},
		{
			name:               "streamed_response_sent_again",
			requestBody:        streamingChatCompletionsRequestBody,
			decodeResponseType: eventStreamContentType,
			decodeResponse:     streamedDecodeResponse,
			prefillEngine:      "restarted-engine",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			prefillMock, decodeMock := newNIXLPushMocks(t)
			prefillMock.RawResponse = nixlPushPrefillAnswer(t, tt.prefillEngine)
			decodeMock.RawResponseType = tt.decodeResponseType
			decodeMock.RawResponse = tt.decodeResponse
			prefill, decode := overlapping(prefillMock, decodeMock)
			env := startNIXLPushParallelProxy(t, prefill, decode, nil)

			status, body := env.send(t, tt.requestBody, 10*time.Second)
			require.Equal(t, http.StatusOK, status, body)
			require.Contains(t, body, fmt.Sprintf(`"cached_tokens":%d`, testNIXLPushCachedTokens))
		})
	}
}

func TestNIXLPushParallel_RetriesPrefillOnSerialPath(t *testing.T) {
	// Only prefill needs the encoder's cache.
	const requestBody = `{"model":"Qwen/Qwen2-0.5B","messages":[{"role":"user","content":"Hello"}],"max_tokens":50,` +
		`"ec_transfer_params":{"hash-0":{"peer_host":"10.0.0.1"}}}`
	tests := []struct {
		name            string
		prefillStatuses []int
		wantAttempts    int
		wantStatus      int
		wantBody        string
		// Which prefill attempt supplied the final decode transfer ID.
		wantDecodeAttempt int
	}{
		{
			name:              "returns_the_response_of_the_attempt_that_succeeds",
			prefillStatuses:   []int{http.StatusServiceUnavailable, http.StatusServiceUnavailable},
			wantAttempts:      3,
			wantStatus:        http.StatusOK,
			wantBody:          resentDecodeBody,
			wantDecodeAttempt: 3,
		},
		{
			name:              "no_more_often_than_prefill_max_retries_allows",
			prefillStatuses:   []int{http.StatusServiceUnavailable, http.StatusBadGateway, http.StatusGatewayTimeout},
			wantAttempts:      3,
			wantStatus:        http.StatusGatewayTimeout,
			wantBody:          `{"error":"prefill attempt 3"}`,
			wantDecodeAttempt: 1,
		},
		{
			name:              "until_prefill_answers_a_status_that_is_not_retryable",
			prefillStatuses:   []int{http.StatusServiceUnavailable, http.StatusInternalServerError},
			wantAttempts:      2,
			wantStatus:        http.StatusInternalServerError,
			wantBody:          `{"error":"prefill attempt 2"}`,
			wantDecodeAttempt: 1,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			decodeArrived, decodeCancelled, stop := make(chan struct{}), make(chan struct{}), make(chan struct{})
			answer := nixlPushPrefillAnswer(t, testNIXLPushEngineID)
			var mu sync.Mutex
			var requests []map[string]any
			prefill := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var request map[string]any
				_ = json.NewDecoder(r.Body).Decode(&request)
				mu.Lock()
				requests = append(requests, request)
				attempt := len(requests)
				mu.Unlock()
				if attempt == 1 {
					// Wait for decode so the test can observe its cancellation.
					select {
					case <-decodeArrived:
					case <-stop:
						return
					}
				}
				if attempt > len(tt.prefillStatuses) {
					statusHandler(http.StatusOK, answer).ServeHTTP(w, r)
					return
				}
				statusHandler(tt.prefillStatuses[attempt-1], fmt.Sprintf(`{"error":"prefill attempt %d"}`, attempt)).ServeHTTP(w, r)
			})
			decodeKV := make(chan map[string]any, 4)
			decode := staleThenResentDecode(decodeArrived, decodeCancelled, stop, decodeKV)
			env := startNIXLPushParallelProxy(t, prefill, decode, func(cfg *Config) {
				cfg.PrefillMaxRetries = 2
				cfg.PrefillRetryBackoff = time.Millisecond
			})
			t.Cleanup(func() { close(stop) })

			status, body := env.send(t, requestBody, 10*time.Second)
			require.Equal(t, tt.wantStatus, status)
			require.Equal(t, tt.wantBody, body)
			requireClosed(t, decodeCancelled, "the first decode request to be cancelled")

			// Only the transfer ID should change between attempts.
			mu.Lock()
			attempts := slices.Clone(requests)
			mu.Unlock()
			require.Len(t, attempts, tt.wantAttempts)
			require.Contains(t, attempts[0], reqcommon.FieldECTransferParams)
			transferIDs := make([]any, 0, len(attempts))
			for _, request := range attempts {
				kv, _ := request[reqcommon.FieldKVTransferParams].(map[string]any)
				require.Regexp(t, `^xfer-`, kv[requestFieldTransferID])
				require.NotContains(t, transferIDs, kv[requestFieldTransferID])
				transferIDs = append(transferIDs, kv[requestFieldTransferID])
				delete(kv, requestFieldTransferID)
				require.Equal(t, attempts[0], request)
			}
			var lastDecodeKV map[string]any
			for len(decodeKV) > 0 {
				lastDecodeKV = <-decodeKV
			}
			require.Equal(t, transferIDs[tt.wantDecodeAttempt-1], lastDecodeKV[requestFieldTransferID])

			identity, cached := env.cachedIdentity()
			require.True(t, cached)
			require.Equal(t, testNIXLPushIdentity(testNIXLPushEngineID), identity)
		})
	}
}

// Call the handler directly to capture its error logs and response.
func serveNIXLPushUnstarted(t *testing.T, prefill, decode http.Handler, prefillMaxRetries int) (*httptest.ResponseRecorder, []string) {
	t.Helper()
	prefillBackend := httptest.NewServer(prefill)
	t.Cleanup(prefillBackend.Close)
	prefillURL, err := url.Parse(prefillBackend.URL)
	require.NoError(t, err)

	proxy := NewProxy(Config{Port: "0", DecoderURL: prefillURL, NIXLPushMode: true,
		PrefillMaxRetries: prefillMaxRetries, PrefillRetryBackoff: time.Millisecond})
	sink := &errorCaptureSink{}
	proxy.logger = logr.New(sink)
	proxy.decoderProxy = decode
	proxy.nixlPushIdentities.put(prefillURL.Host, testNIXLPushIdentity(testNIXLPushEngineID))

	rw := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(chatCompletionsRequestBody))
	proxy.handleNIXLV2(rw, withContextLogger(proxy, req), prefillURL.Host, p2pRouting{}, reqcommon.APITypeChatCompletions)

	captured := sink.snapshot()
	logged := make([]string, 0, len(captured))
	for _, e := range captured {
		logged = append(logged, e.msg)
	}
	return rw, logged
}

func TestNIXLPushParallel_LogsNoErrorForDecodeCancelledToSendAgain(t *testing.T) {
	answer := nixlPushPrefillAnswer(t, testNIXLPushEngineID)
	tests := []struct {
		name string
		// Only the first prefill attempt waits for decode. Retries succeed.
		first   http.Handler
		retries int
	}{
		{name: "another_identity_answered", first: statusHandler(http.StatusOK, nixlPushPrefillAnswer(t, "restarted-engine"))},
		{name: "prefill_retried_on_the_serial_path", first: statusHandler(http.StatusServiceUnavailable, `{"error":"busy"}`), retries: 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			decodeArrived, stop := make(chan struct{}), make(chan struct{})
			defer close(stop)
			var attempts atomic.Int32
			prefill := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if attempts.Add(1) > 1 {
					statusHandler(http.StatusOK, answer).ServeHTTP(w, r)
					return
				}
				select {
				case <-decodeArrived:
				case <-stop:
					return
				}
				tt.first.ServeHTTP(w, r)
			})
			stale := staleThenResentDecode(decodeArrived, make(chan struct{}), stop, make(chan map[string]any, 2))
			decode := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				stale.ServeHTTP(w, r)
				// A partial response makes the reverse proxy panic with http.ErrAbortHandler.
				if r.Context().Err() != nil {
					panic(http.ErrAbortHandler)
				}
			})

			rw, logged := serveNIXLPushUnstarted(t, prefill, decode, tt.retries)

			require.Equal(t, http.StatusOK, rw.Code)
			require.Equal(t, resentDecodeBody, rw.Body.String())
			require.Empty(t, logged)
		})
	}
}

func TestNIXLPushParallel_LogsOnlyPrefillProxyErrorWhenDecodeFails(t *testing.T) {
	prefillArrived, stop := make(chan struct{}), make(chan struct{})
	defer close(stop)
	decode := failDecodeAfterPrefill(prefillArrived, stop)

	rw, logged := serveNIXLPushUnstarted(t, blockUntilCancelled(prefillArrived, make(chan struct{}), stop), decode, 0)

	require.Equal(t, http.StatusInternalServerError, rw.Code)
	require.ElementsMatch(t, []string{"http: proxy error"}, logged)
}

func TestNIXLPushParallel_LogsErrorWhenDecodeAbortsUncancelled(t *testing.T) {
	prefillArrived, stop := make(chan struct{}), make(chan struct{})
	defer close(stop)
	decode := http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		select {
		case <-prefillArrived:
		case <-stop:
			return
		}
		panic(http.ErrAbortHandler)
	})

	rw, logged := serveNIXLPushUnstarted(t, blockUntilCancelled(prefillArrived, make(chan struct{}), stop), decode, 0)

	require.Equal(t, http.StatusBadGateway, rw.Code)
	require.Contains(t, logged, "concurrent-dispatch decode handler aborted")
}

// MoRI-IO shares the parallel code but has its own timeout and retry rules.
func TestMoRIIOParallelDispatch_RunsWithoutPushSteps(t *testing.T) {
	tests := []struct {
		name          string
		prefillStatus int
		wantStatus    int
	}{
		{name: "prefill_timeout_does_not_apply", prefillStatus: http.StatusOK, wantStatus: http.StatusOK},
		{name: "retryable_prefill_status_is_relayed", prefillStatus: http.StatusServiceUnavailable, wantStatus: http.StatusServiceUnavailable},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var prefillRequests atomic.Int32
			prefill := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				prefillRequests.Add(1)
				statusHandler(tt.prefillStatus, `{"kv_transfer_params":{}}`).ServeHTTP(w, r)
			})
			env := startNIXLPushParallelProxy(t, prefill, statusHandler(http.StatusOK, `{"choices":[]}`), func(cfg *Config) {
				cfg.NIXLPushMode = false
				cfg.MoRIIOWriteMode = true
				cfg.MoRIIOParallelDispatch = true
				cfg.MoRIIODecodePodIP = cfg.DecoderURL.Hostname()
				cfg.MoRIIODecodeNotifyPort = 61005
				cfg.MoRIIODecodeHandshakePort = 6301
				cfg.MoRIIOPrefillNotifyPort = 61006
				cfg.MoRIIOPrefillHandshakePort = 6302
				cfg.MoRIIOTPSize = 1
				cfg.MoRIIODPSize = 1
				cfg.PrefillTimeout = time.Nanosecond
				cfg.PrefillMaxRetries = 2
				cfg.PrefillRetryBackoff = time.Millisecond
			})

			status, body := env.send(t, chatCompletionsRequestBody, 10*time.Second)
			require.Equal(t, tt.wantStatus, status, body)
			require.Equal(t, int32(1), prefillRequests.Load())
		})
	}
}

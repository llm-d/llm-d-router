/*
Copyright 2025 The llm-d Authors.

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
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	. "github.com/onsi/ginkgo/v2" //nolint:revive
	. "github.com/onsi/gomega"    //nolint:revive
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/codes"
	"google.golang.org/protobuf/proto"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

var _ = Describe("Mooncake Connector", func() {

	var testInfo *sidecarTestInfo
	var bootstrapServer *httptest.Server
	var bootstrapResponse string

	BeforeEach(func() {
		// single dp rank bootstrap response
		bootstrapResponse = `{"0": {"engine_id": "test-engine-abc123", "worker_addr": {"0": {"0": "10.0.0.1:5000"}}}}`

		// start a mock bootstrap server that returns map
		bootstrapServer = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(bootstrapResponse))
		}))
		DeferCleanup(bootstrapServer.Close)

		// Extract the bootstrap server port
		bootstrapURL, err := url.Parse(bootstrapServer.URL)
		Expect(err).ToNot(HaveOccurred())
		var bootstrapPort int
		_, err = fmt.Sscanf(bootstrapURL.Port(), "%d", &bootstrapPort)
		Expect(err).ToNot(HaveOccurred())

		testInfo = sidecarConnectionTestSetup(constants.KVConnectorMooncake)
		testInfo.proxy.config.MooncakeBootstrapPort = bootstrapPort
	})

	It("should send concurrent requests with correct mooncake kv_transfer_params", func() {
		proxyBaseAddr := testInfo.startProxy()

		body := chatCompletionsRequestBodyWithMaxCompletionCap
		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, bytes.NewReader([]byte(body)))
		Expect(err).ToNot(HaveOccurred())

		// Use the bootstrap server's host as the prefill host so engine_id discovery works
		prefillHostPort := testInfo.prefillBackend.URL[len("http://"):]
		req.Header.Add(routing.PrefillEndpointHeader, prefillHostPort)

		resp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())

		if resp.StatusCode != 200 {
			bp, _ := io.ReadAll(resp.Body)
			Fail(string(bp))
		}

		// Wait for async prefill request to be fully recorded
		Eventually(func() int {
			return len(testInfo.prefillHandler.GetCompletionRequests())
		}).Should(Equal(1))

		// Validate prefill request
		prefillReqs := testInfo.prefillHandler.GetCompletionRequests()
		Expect(prefillReqs).To(HaveLen(1))
		preq := prefillReqs[0]

		// Prefill should have kv_transfer_params with do_remote_decode=true
		Expect(preq).To(HaveKey(reqcommon.FieldKVTransferParams))
		prefillKVParams, ok := preq[reqcommon.FieldKVTransferParams].(map[string]any)
		Expect(ok).To(BeTrue())
		Expect(prefillKVParams[reqcommon.FieldDoRemoteDecode]).To(BeTrue())
		Expect(prefillKVParams[reqcommon.FieldDoRemotePrefill]).To(BeFalse())
		Expect(prefillKVParams[requestFieldTransferID]).ToNot(BeEmpty())

		// Prefill should have max_tokens=1, max_completion_tokens=1 and stream=false
		Expect(preq[reqcommon.FieldMaxTokens]).To(BeNumerically("==", 1))
		Expect(preq).To(HaveKeyWithValue(reqcommon.FieldMaxCompletionTokens, BeNumerically("==", 1)))
		Expect(preq[reqcommon.FieldStream]).To(BeFalse())

		// Validate decode request
		Expect(testInfo.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 1))
		decodeReqs := testInfo.decodeHandler.GetCompletionRequests()
		Expect(decodeReqs).To(HaveLen(1))
		dreq := decodeReqs[0]

		// Decode should have kv_transfer_params with do_remote_prefill=true
		Expect(dreq).To(HaveKey(reqcommon.FieldKVTransferParams))
		decodeKVParams, ok := dreq[reqcommon.FieldKVTransferParams].(map[string]any)
		Expect(ok).To(BeTrue())
		Expect(decodeKVParams[reqcommon.FieldDoRemotePrefill]).To(BeTrue())
		Expect(decodeKVParams[reqcommon.FieldDoRemoteDecode]).To(BeFalse())
		Expect(decodeKVParams[requestFieldTransferID]).To(HavePrefix("xfer-"))
		Expect(decodeKVParams[reqcommon.FieldRemoteEngineID]).To(Equal("test-engine-abc123"))
		Expect(decodeKVParams[requestFieldRemoteBootstrapAddr]).To(ContainSubstring(fmt.Sprintf(":%d", testInfo.proxy.config.MooncakeBootstrapPort)))

		// Transfer IDs must match between prefill and decode
		Expect(decodeKVParams[requestFieldTransferID]).To(Equal(prefillKVParams[requestFieldTransferID]))

		// Prefill must be pinned to the dp rank whose engine_id is sent to decode
		prefillHeaders := testInfo.prefillHandler.GetCompletionHeaders()
		Expect(prefillHeaders).To(HaveLen(1))
		Expect(prefillHeaders[0].Get(routing.DataParallelRankHeader)).To(Equal("0"))

		// Decode should preserve original max_tokens and max_completion_tokens from request
		Expect(dreq[reqcommon.FieldMaxTokens]).To(BeNumerically("==", 50))
		Expect(dreq).To(HaveKeyWithValue(reqcommon.FieldMaxCompletionTokens, BeNumerically("==", 100)))

		testInfo.cancelFn()
		<-testInfo.stoppedCh
	})

	It("should strip min_tokens from the prefill request and restore it in decode", func() {
		proxyBaseAddr := testInfo.startProxy()

		body := chatCompletionsRequestBodyWithMinCap
		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, bytes.NewReader([]byte(body)))
		Expect(err).ToNot(HaveOccurred())

		prefillHostPort := testInfo.prefillBackend.URL[len("http://"):]
		req.Header.Add(routing.PrefillEndpointHeader, prefillHostPort)

		resp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())
		if resp.StatusCode != 200 {
			bp, _ := io.ReadAll(resp.Body)
			Fail(string(bp))
		}

		Eventually(func() int {
			return len(testInfo.prefillHandler.GetCompletionRequests())
		}).Should(Equal(1))

		preq := testInfo.prefillHandler.GetCompletionRequests()[0]
		Expect(preq[reqcommon.FieldMaxTokens]).To(BeNumerically("==", 1))
		Expect(preq).ToNot(HaveKey(reqcommon.FieldMinTokens))

		Expect(testInfo.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 1))
		dreq := testInfo.decodeHandler.GetCompletionRequests()[0]
		Expect(dreq).To(HaveKeyWithValue(reqcommon.FieldMinTokens, BeNumerically("==", 5)))

		testInfo.cancelFn()
		<-testInfo.stoppedCh
	})

	It("should cap sampling_params in the prefill request and restore originals in decode", func() {
		expectGenerateRequestTokenLimits(testInfo)

		testInfo.cancelFn()
		<-testInfo.stoppedCh
	})

	It("should not panic when prefill response is slower than decode response", func() {
		// Stop previously injected servers
		testInfo.decodeBackend.Close()
		testInfo.prefillBackend.Close()

		var prefillFinished atomic.Bool

		// create a delay on prefill
		slowPrefill := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			testInfo.prefillHandler.ServeHTTP(w, r)
			time.Sleep(300 * time.Millisecond)
			prefillFinished.Store(true)
		})
		testInfo.prefillBackend = httptest.NewServer(slowPrefill)

		fastDecode := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			testInfo.decodeHandler.ServeHTTP(w, r)
		})
		testInfo.decodeBackend = httptest.NewServer(fastDecode)
		testInfo.decodeURL, _ = url.Parse(testInfo.decodeBackend.URL)

		var bootstrapPort int
		bURL, _ := url.Parse(bootstrapServer.URL)
		_, _ = fmt.Sscanf(bURL.Port(), "%d", &bootstrapPort)

		cfg := Config{
			Port:                  "0",
			DecoderURL:            testInfo.decodeURL,
			KVConnector:           constants.KVConnectorMooncake,
			MooncakeBootstrapPort: bootstrapPort,
		}
		testInfo.proxy = NewProxy(cfg)

		proxyBaseAddr := testInfo.startProxy()

		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, bytes.NewReader([]byte(chatCompletionsRequestBody)))
		Expect(err).ToNot(HaveOccurred())

		prefillHostPort := testInfo.prefillBackend.URL[len("http://"):]
		req.Header.Add(routing.PrefillEndpointHeader, prefillHostPort)

		resp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())
		if resp.StatusCode != 200 {
			bp, _ := io.ReadAll(resp.Body)
			Fail(string(bp))
		}

		Eventually(prefillFinished.Load).Should(BeTrue()) // use default timeout from gomega
		Expect(testInfo.prefillHandler.RequestCount.Load()).To(BeNumerically("==", 1))
		Expect(testInfo.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 1))

		testInfo.cancelFn()
		<-testInfo.stoppedCh
	})

	It("should pin prefill to the selected dp rank and send its engine_id to decode", func() {
		engineByRank := map[string]string{"0": "engine-dp0", "1": "engine-dp1"}
		bootstrapResponse = `{
			"0": {"engine_id": "engine-dp0", "worker_addr": {"0": {"0": "10.0.0.1:5000"}}},
			"1": {"engine_id": "engine-dp1", "worker_addr": {"0": {"0": "10.0.0.2:5000"}}}
		}`

		proxyBaseAddr := testInfo.startProxy()

		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, bytes.NewReader([]byte(chatCompletionsRequestBody)))
		Expect(err).ToNot(HaveOccurred())

		prefillHostPort := testInfo.prefillBackend.URL[len("http://"):]
		req.Header.Add(routing.PrefillEndpointHeader, prefillHostPort)

		resp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())
		if resp.StatusCode != 200 {
			bp, _ := io.ReadAll(resp.Body)
			Fail(string(bp))
		}

		// Wait for async prefill request to be fully recorded
		Eventually(func() int {
			return len(testInfo.prefillHandler.GetCompletionRequests())
		}).Should(Equal(1))

		// header includes rank_id
		prefillHeaders := testInfo.prefillHandler.GetCompletionHeaders()
		Expect(prefillHeaders).To(HaveLen(1))
		pinnedRank := prefillHeaders[0].Get(routing.DataParallelRankHeader)
		Expect(engineByRank).To(HaveKey(pinnedRank))

		// decode payload body has rank_id's engine_id
		decodeReqs := testInfo.decodeHandler.GetCompletionRequests()
		Expect(decodeReqs).To(HaveLen(1))
		decodeKVParams, ok := decodeReqs[0][reqcommon.FieldKVTransferParams].(map[string]any)
		Expect(ok).To(BeTrue())
		Expect(decodeKVParams[reqcommon.FieldRemoteEngineID]).To(Equal(engineByRank[pinnedRank]))

		testInfo.cancelFn()
		<-testInfo.stoppedCh
	})

	It("should pin prefill to the dp rank the EPP picked and send its engine_id to decode", func() {
		bootstrapResponse = `{
			"0": {"engine_id": "engine-dp0", "worker_addr": {"0": {"0": "10.0.0.1:5000"}}},
			"1": {"engine_id": "engine-dp1", "worker_addr": {"0": {"0": "10.0.0.2:5000"}}}
		}`

		proxyBaseAddr := testInfo.startProxy()

		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, bytes.NewReader([]byte(chatCompletionsRequestBody)))
		Expect(err).ToNot(HaveOccurred())
		req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])
		req.Header.Set(routing.PrefillDataParallelRankHeader, "1")
		req.Header.Set(routing.DataParallelRankHeader, "0")

		resp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())
		if resp.StatusCode != 200 {
			bp, _ := io.ReadAll(resp.Body)
			Fail(string(bp))
		}

		Eventually(func() int {
			return len(testInfo.prefillHandler.GetCompletionRequests())
		}).Should(Equal(1))

		Expect(testInfo.prefillHandler.GetCompletionHeaders()[0].Get(routing.DataParallelRankHeader)).To(Equal("1"))
		decodeReqs := testInfo.decodeHandler.GetCompletionRequests()
		Expect(decodeReqs).To(HaveLen(1))
		decodeKVParams, ok := decodeReqs[0][reqcommon.FieldKVTransferParams].(map[string]any)
		Expect(ok).To(BeTrue())
		Expect(decodeKVParams[reqcommon.FieldRemoteEngineID]).To(Equal("engine-dp1"))
		Expect(testInfo.decodeHandler.GetCompletionHeaders()[0].Get(routing.DataParallelRankHeader)).To(Equal("0"))

		testInfo.cancelFn()
		<-testInfo.stoppedCh
	})

	// Reproduces llm-d/llm-d-router#4936: under hybrid/external LB the bootstrap
	// registry is keyed by LOCAL dp ranks while the EPP-picked rank is GLOBAL.
	// A pod started with --data-parallel-start-rank 6 registers keys "0"-"5"
	// whose engine_ids carry the global ranks "_dp6"-"_dp11". The sidecar must
	// resolve the global rank "6" against the engine_id suffix for decode, and
	// pin the prefill header to the RAW registry key of that same engine: the
	// prefill frontend routes the header over pod-local ranks, and decode must
	// pull from the engine that actually ran the prefill.
	It("should resolve the EPP global rank against locally-keyed bootstrap entries with a dp-suffixed engine_id", func() {
		bootstrapResponse = `{
			"0": {"engine_id": "engine-abc_dp6", "worker_addr": {"0": {"0": "10.0.0.1:5000"}}},
			"1": {"engine_id": "engine-abc_dp7", "worker_addr": {"0": {"0": "10.0.0.2:5000"}}}
		}`

		proxyBaseAddr := testInfo.startProxy()

		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, bytes.NewReader([]byte(chatCompletionsRequestBody)))
		Expect(err).ToNot(HaveOccurred())
		req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])
		req.Header.Set(routing.PrefillDataParallelRankHeader, "6")
		req.Header.Set(routing.DataParallelRankHeader, "0")

		resp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())
		if resp.StatusCode != 200 {
			bp, _ := io.ReadAll(resp.Body)
			Fail(string(bp))
		}

		Eventually(func() int {
			return len(testInfo.prefillHandler.GetCompletionRequests())
		}).Should(Equal(1))

		// The prefill header is the RAW registry key of the resolved engine:
		// pod-local rank space, what the vLLM frontend routes by.
		Expect(testInfo.prefillHandler.GetCompletionHeaders()[0].Get(routing.DataParallelRankHeader)).To(Equal("0"))

		// Decode receives the engine_id whose suffix matches the global rank.
		decodeReqs := testInfo.decodeHandler.GetCompletionRequests()
		Expect(decodeReqs).To(HaveLen(1))
		decodeKVParams, ok := decodeReqs[0][reqcommon.FieldKVTransferParams].(map[string]any)
		Expect(ok).To(BeTrue())
		Expect(decodeKVParams[reqcommon.FieldRemoteEngineID]).To(Equal("engine-abc_dp6"))
		Expect(testInfo.decodeHandler.GetCompletionHeaders()[0].Get(routing.DataParallelRankHeader)).To(Equal("0"))

		testInfo.cancelFn()
		<-testInfo.stoppedCh
	})

	// The overlap case from the review of this PR: dp_size 8, dp_size_local 6,
	// start-rank 2. Local keys 0-5 overlap the global space, so a raw-key hit
	// for EPP rank "3" would silently select the wrong engine (_dp5, key "3")
	// while the resolved engine is _dp3 (key "1"). The global index must win
	// for the engine_id AND the header must be the resolved engine's key.
	It("should not let overlapping raw keys shadow the EPP global rank", func() {
		bootstrapResponse = `{
			"0": {"engine_id": "engine-abc_dp2", "worker_addr": {"0": {"0": "10.0.0.1:5000"}}},
			"1": {"engine_id": "engine-abc_dp3", "worker_addr": {"0": {"0": "10.0.0.2:5000"}}},
			"2": {"engine_id": "engine-abc_dp4", "worker_addr": {"0": {"0": "10.0.0.3:5000"}}},
			"3": {"engine_id": "engine-abc_dp5", "worker_addr": {"0": {"0": "10.0.0.4:5000"}}}
		}`

		proxyBaseAddr := testInfo.startProxy()

		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, bytes.NewReader([]byte(chatCompletionsRequestBody)))
		Expect(err).ToNot(HaveOccurred())
		req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])
		req.Header.Set(routing.PrefillDataParallelRankHeader, "3")
		req.Header.Set(routing.DataParallelRankHeader, "0")

		resp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())
		if resp.StatusCode != 200 {
			bp, _ := io.ReadAll(resp.Body)
			Fail(string(bp))
		}

		Eventually(func() int {
			return len(testInfo.prefillHandler.GetCompletionRequests())
		}).Should(Equal(1))

		// Prefill runs on registry key "1" (_dp3), not key "3" (_dp5).
		Expect(testInfo.prefillHandler.GetCompletionHeaders()[0].Get(routing.DataParallelRankHeader)).To(Equal("1"))

		decodeReqs := testInfo.decodeHandler.GetCompletionRequests()
		Expect(decodeReqs).To(HaveLen(1))
		decodeKVParams, ok := decodeReqs[0][reqcommon.FieldKVTransferParams].(map[string]any)
		Expect(ok).To(BeTrue())
		Expect(decodeKVParams[reqcommon.FieldRemoteEngineID]).To(Equal("engine-abc_dp3"))

		testInfo.cancelFn()
		<-testInfo.stoppedCh
	})
})

// mooncakeEngineMapTest wires a Mooncake sidecar to a prefill backend, a decode
// backend reached through the production decoder proxy, and a bootstrap server
// whose engine_id changes on its second query, the observable effect of a
// prefill container restarting in place.
type mooncakeEngineMapTest struct {
	proxy       *Server
	prefillHost string

	bootstrapQueries atomic.Int32
	// prefillStatusCode and decodeStatusCode are returned by every request to
	// that stage once set; 0 means 200.
	prefillStatusCode atomic.Int32
	decodeStatusCode  atomic.Int32
	// decodeHold keeps the decode backend in flight until the prefill leg
	// cancels the decode request, so a failed prefill is relayed to the client
	// by the decoder proxy instead of racing a 200 from the decode backend.
	decodeHold atomic.Bool

	decodeMu      sync.Mutex
	decodeEngines []string // remote_engine_id carried by each decode request, in order
}

func newMooncakeEngineMapTest(t *testing.T) *mooncakeEngineMapTest {
	t.Helper()
	fx := &mooncakeEngineMapTest{}

	bootstrap := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		engineID := "engine-v1"
		if fx.bootstrapQueries.Add(1) > 1 {
			engineID = "engine-v2"
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{"0": {"engine_id": %q}}`, engineID)
	}))
	t.Cleanup(bootstrap.Close)
	bootstrapURL, err := url.Parse(bootstrap.URL)
	require.NoError(t, err)
	bootstrapPort, err := strconv.Atoi(bootstrapURL.Port())
	require.NoError(t, err)

	prefill := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.WriteHeader(fx.statusOrDefault(&fx.prefillStatusCode))
	}))
	t.Cleanup(prefill.Close)
	prefillURL, err := url.Parse(prefill.URL)
	require.NoError(t, err)
	fx.prefillHost = prefillURL.Host

	decode := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			KVTransferParams struct {
				RemoteEngineID string `json:"remote_engine_id"`
			} `json:"kv_transfer_params"`
		}
		raw, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(raw, &body)
		fx.decodeMu.Lock()
		fx.decodeEngines = append(fx.decodeEngines, body.KVTransferParams.RemoteEngineID)
		fx.decodeMu.Unlock()

		if fx.decodeHold.Load() {
			// The prefill failure cancels this request; the decoder proxy
			// relays the prefill status to the client.
			<-r.Context().Done()
			return
		}
		w.WriteHeader(fx.statusOrDefault(&fx.decodeStatusCode))
	}))
	t.Cleanup(decode.Close)
	decodeURL, err := url.Parse(decode.URL)
	require.NoError(t, err)

	fx.proxy = NewProxy(Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorMooncake, MooncakeBootstrapPort: bootstrapPort})
	fx.proxy.decoderProxy = fx.proxy.createDecoderProxyHandler(decodeURL, false)

	return fx
}

// sendStreaming runs one streaming chat completions request through the
// Mooncake handler and returns the status the client receives.
func (fx *mooncakeEngineMapTest) sendStreaming(t *testing.T) int {
	t.Helper()
	const streamingBody = `{
				"model": "Qwen/Qwen2-0.5B",
				"messages": [{"role": "user", "content": "Hello"}],
				"max_tokens": 50,
				"stream": true
			}`
	r := withContextLogger(fx.proxy, httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(streamingBody)))
	rec := httptest.NewRecorder()
	fx.proxy.handleMooncake(rec, r, fx.prefillHost, p2pRouting{}, reqcommon.APITypeChatCompletions)
	return rec.Code
}

// send runs one chat completions request through the Mooncake handler and
// returns the status the client receives.
func (fx *mooncakeEngineMapTest) send(t *testing.T) int {
	t.Helper()
	r := withContextLogger(fx.proxy, httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(chatCompletionsRequestBody)))
	rec := httptest.NewRecorder()
	fx.proxy.handleMooncake(rec, r, fx.prefillHost, p2pRouting{}, reqcommon.APITypeChatCompletions)
	return rec.Code
}

// decodeEngineIDs returns the remote_engine_id named by each decode request so far.
func (fx *mooncakeEngineMapTest) decodeEngineIDs() []string {
	fx.decodeMu.Lock()
	defer fx.decodeMu.Unlock()
	return append([]string(nil), fx.decodeEngines...)
}

// statusOrDefault returns the configured status of a stage, or 200 when unset.
func (fx *mooncakeEngineMapTest) statusOrDefault(stage *atomic.Int32) int {
	if code := int(stage.Load()); code != 0 {
		return code
	}
	return http.StatusOK
}

func TestMooncakePrefillCachedTokens(t *testing.T) {
	const decodeUsage = `{"id":"chatcmpl-test","object":"chat.completion","choices":[],"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65,"prompt_tokens_details":{"cached_tokens":49}}}`
	const prefillUsage = `{"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65,"prompt_tokens_details":{"cached_tokens":7}}}`
	const prefillUsageZero = `{"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65,"prompt_tokens_details":{"cached_tokens":0}}}`
	const streamRequest = `{"model":"Qwen/Qwen2-0.5B","messages":[{"role":"user","content":"Hello"}],"max_tokens":50,"stream":true,"stream_options":{"include_usage":true}}`
	const streamDecodeResponse = "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n" +
		"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":64,\"completion_tokens\":1,\"total_tokens\":65,\"prompt_tokens_details\":{\"cached_tokens\":49}}}\n\n" +
		"data: [DONE]\n"

	for _, tc := range []struct {
		name            string
		prefillResponse string
		decodeFirst     bool
		streaming       bool
		want            int
	}{
		{name: "prefill_first", prefillResponse: prefillUsage, want: 7},
		{name: "zero_cached_tokens", prefillResponse: prefillUsageZero, want: 0},
		{name: "decode_does_not_wait", prefillResponse: prefillUsage, decodeFirst: true, want: 49},
		{name: "no_prefill_usage", prefillResponse: `{}`, want: 49},
		{name: "stream_prefill_first", prefillResponse: prefillUsage, streaming: true, want: 7},
		{name: "stream_decode_first", prefillResponse: prefillUsage, decodeFirst: true, streaming: true, want: 7},
		{name: "stream_no_prefill_usage", prefillResponse: `{}`, streaming: true, want: 49},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				const prefillHost = "prefill:8000"
				decodeURL := &url.URL{Scheme: "http", Host: "decode:8000"}
				s := NewProxy(Config{DecoderURL: decodeURL, KVConnector: constants.KVConnectorMooncake})
				s.mooncakeEngineIDs.Add(prefillHost, map[string]string{"0": "engine"})

				prefillReady, decodeReady := make(chan struct{}), make(chan struct{})
				s.prefillerProxies.Add(prefillHost, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					<-prefillReady
					w.Header().Set("Content-Type", "application/json")
					_, _ = io.WriteString(w, tc.prefillResponse)
				}))
				request, contentType, response := chatCompletionsRequestBody, "application/json", decodeUsage
				if tc.streaming {
					request, contentType, response = streamRequest, eventStreamContentType, streamDecodeResponse
				}
				s.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					<-decodeReady
					w.Header().Set("Content-Type", contentType)
					_, _ = io.WriteString(w, response)
				})

				r := httptest.NewRequestWithContext(t.Context(), http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(request))
				rec := httptest.NewRecorder()
				done := make(chan struct{})
				go func() {
					defer close(done)
					s.handleMooncake(rec, withContextLogger(s, r), prefillHost, p2pRouting{}, reqcommon.APITypeChatCompletions)
				}()

				first, second := prefillReady, decodeReady
				if tc.decodeFirst {
					first, second = decodeReady, prefillReady
				}
				close(first)
				// Let the proxy process the first response while the other handler is blocked.
				synctest.Wait()
				returned := false
				select {
				case <-done:
					returned = true
				default:
				}
				close(second)
				<-done

				require.Equal(t, tc.decodeFirst && !tc.streaming, returned, "unexpected completion while the second backend was blocked")
				require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
				if tc.streaming {
					require.Contains(t, rec.Body.String(), fmt.Sprintf(`"cached_tokens":%d`, tc.want))
					if tc.want != 49 {
						require.NotContains(t, rec.Body.String(), `"cached_tokens":49`)
					}
					return
				}
				var result struct {
					Usage struct {
						PromptTokensDetails struct {
							CachedTokens *int `json:"cached_tokens"`
						} `json:"prompt_tokens_details"`
					} `json:"usage"`
				}
				require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &result))
				require.NotNil(t, result.Usage.PromptTokensDetails.CachedTokens)
				require.Equal(t, tc.want, *result.Usage.PromptTokensDetails.CachedTokens)
			})
		})
	}
}

// A failed request must drop the cached engine map: vLLM mints a new engine_id
// at every start, so the next request has to re-query the bootstrap server and
// name the current engine.
func TestMooncakeEngineMapDroppedAfterFailedRequest(t *testing.T) {
	fx := newMooncakeEngineMapTest(t)

	require.Equal(t, http.StatusOK, fx.send(t))

	fx.decodeStatusCode.Store(http.StatusBadGateway)
	require.Equal(t, http.StatusBadGateway, fx.send(t))
	fx.decodeStatusCode.Store(http.StatusOK)

	require.Equal(t, http.StatusOK, fx.send(t))
	require.Equal(t, []string{"engine-v1", "engine-v1", "engine-v2"}, fx.decodeEngineIDs())
	require.Equal(t, int32(2), fx.bootstrapQueries.Load(), "the request after the failure must re-query the bootstrap server")
}

// A 4xx the client observes must keep the cached engine map: the prefill is
// still the engine it was, and dropping the map on a load-shedding rejection
// makes every rejected request pay a bootstrap /query on top of the overload.
func TestMooncakeEngineMapKeptAfterClientError(t *testing.T) {
	fx := newMooncakeEngineMapTest(t)

	require.Equal(t, http.StatusOK, fx.send(t))

	fx.decodeStatusCode.Store(http.StatusTooManyRequests)
	require.Equal(t, http.StatusTooManyRequests, fx.send(t))
	fx.decodeStatusCode.Store(http.StatusOK)

	require.Equal(t, http.StatusOK, fx.send(t))
	require.Equal(t, []string{"engine-v1", "engine-v1", "engine-v1"}, fx.decodeEngineIDs())
	require.Equal(t, int32(1), fx.bootstrapQueries.Load(), "a 4xx must not force a bootstrap re-query")
}

// A prefill failure the client observes also invalidates the cached engine
// map: the decoder proxy relays the prefill status onto the response writer
// handleMooncake wraps.
func TestMooncakeEngineMapDroppedAfterPrefillError(t *testing.T) {
	fx := newMooncakeEngineMapTest(t)

	require.Equal(t, http.StatusOK, fx.send(t))

	fx.prefillStatusCode.Store(http.StatusServiceUnavailable)
	fx.decodeHold.Store(true)
	require.Equal(t, http.StatusServiceUnavailable, fx.send(t))

	_, ok := fx.proxy.mooncakeEngineIDs.Get(fx.prefillHost)
	require.False(t, ok, "the observed prefill failure did not drop the cached engine map")
}

// A streaming request holds the decode response until the prefill outcome is
// known, so a failed prefill reaches the client by a different route than the
// decoder proxy's error handler. The eviction must fire on that route too.
func TestMooncakeEngineMapDroppedAfterStreamingPrefillError(t *testing.T) {
	fx := newMooncakeEngineMapTest(t)

	require.Equal(t, http.StatusOK, fx.send(t))

	fx.prefillStatusCode.Store(http.StatusServiceUnavailable)
	fx.decodeHold.Store(true)
	status := fx.sendStreaming(t)
	require.GreaterOrEqual(t, status, http.StatusInternalServerError, "the streaming prefill failure must reach the client as a server error")

	_, ok := fx.proxy.mooncakeEngineIDs.Get(fx.prefillHost)
	require.False(t, ok, "the observed streaming prefill failure did not drop the cached engine map")
}

// A gRPC model server reports its outcome as a grpc-status on a 200, so the
// eviction predicate has to classify that status like an HTTP one: a server-side
// failure is evidence the cached engine is gone, a client error is not.
func TestMooncakeUpstreamFailedClassifiesGRPCStatus(t *testing.T) {
	tests := []struct {
		name    string
		status  string
		trailer bool
		want    bool
	}{
		{name: "no grpc status", want: false},
		{name: "OK", status: grpcframe.StatusOK, want: false},
		{name: "Internal", status: strconv.Itoa(int(codes.Internal)), want: true},
		{name: "Unavailable", status: strconv.Itoa(int(codes.Unavailable)), want: true},
		{name: "Unknown", status: strconv.Itoa(int(codes.Unknown)), want: true},
		{name: "Internal as a trailer", status: strconv.Itoa(int(codes.Internal)), trailer: true, want: true},
		{name: "InvalidArgument", status: strconv.Itoa(int(codes.InvalidArgument)), want: false},
		{name: "ResourceExhausted", status: strconv.Itoa(int(codes.ResourceExhausted)), want: false},
		{name: "Canceled", status: strconv.Itoa(int(codes.Canceled)), want: false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			header := http.Header{}
			if tc.status != "" {
				key := grpcframe.HeaderStatus
				if tc.trailer {
					key = http.TrailerPrefix + grpcframe.HeaderStatus
				}
				header.Set(key, tc.status)
			}
			status := &responseStatus{statusCode: http.StatusOK, header: header}
			require.Equal(t, tc.want, status.upstreamFailed())
		})
	}
}

// newMooncakeStalledStreamTest wires a Mooncake sidecar whose decode backend
// commits a 200 and then stalls, as a KV pull that never completes does. When
// prefix is non-empty the backend streams it before stalling.
func newMooncakeStalledStreamTest(t *testing.T, prefix string) (*Server, string, string) {
	t.Helper()

	bootstrap := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"0":{"engine_id":"engine-v1"}}`)
	}))
	t.Cleanup(bootstrap.Close)
	bootstrapURL, err := url.Parse(bootstrap.URL)
	require.NoError(t, err)
	bootstrapPort, err := strconv.Atoi(bootstrapURL.Port())
	require.NoError(t, err)

	prefill := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(prefill.Close)
	prefillURL, err := url.Parse(prefill.URL)
	require.NoError(t, err)

	decode := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		w.(http.Flusher).Flush()
		if prefix != "" {
			_, _ = w.Write([]byte(prefix))
			w.(http.Flusher).Flush()
		}
		<-r.Context().Done()
	}))
	t.Cleanup(decode.Close)
	decodeURL, err := url.Parse(decode.URL)
	require.NoError(t, err)

	var server *Server
	addr := startCustomSidecar(t, Config{
		Port:                  "0",
		DecoderURL:            decodeURL,
		KVConnector:           constants.KVConnectorMooncake,
		MooncakeBootstrapPort: bootstrapPort,
	}, func(s *Server) {
		server = s
	})
	return server, addr, prefillURL.Host
}

// sendStreamUntilClientGivesUp sends a streaming request, reads the response
// until the client context expires, and leaves the request cancelled. The
// backend's stall is what ends the read, so the sidecar sees the cancellation.
func sendStreamUntilClientGivesUp(t *testing.T, addr, prefillHost string) {
	t.Helper()

	const body = `{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}`
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://"+addr+reqcommon.PathChatCompletions, strings.NewReader(body))
	require.NoError(t, err)
	req.Header.Set(routing.PrefillEndpointHeader, prefillHost)
	resp, err := http.DefaultClient.Do(req)
	require.NoError(t, err)
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, resp.Body)
}

// A streamed transfer that stalls after its 200 headers is only visible to the
// sidecar as a cancellation, so a client that gives up without receiving a byte
// must still drop the cached engine map; otherwise a prefill restart only ever
// recovers for non-streaming clients.
func TestMooncakeEngineMapDroppedAfterAbandonedStream(t *testing.T) {
	server, addr, prefillHost := newMooncakeStalledStreamTest(t, "")

	sendStreamUntilClientGivesUp(t, addr, prefillHost)

	require.Eventually(t, func() bool {
		_, cached := server.mooncakeEngineIDs.Get(prefillHost)
		return !cached
	}, 3*time.Second, 20*time.Millisecond, "a stream abandoned before its first byte must drop the cached engine map")
}

// A client that gives up after part of the body arrived is not evidence the
// engine is gone, so the cached map must survive: it was the client that left.
func TestMooncakeEngineMapKeptAfterAbandonedStreamThatDeliveredData(t *testing.T) {
	server, addr, prefillHost := newMooncakeStalledStreamTest(t, "data: {\"choices\":[]}\n\n")

	sendStreamUntilClientGivesUp(t, addr, prefillHost)

	require.Never(t, func() bool {
		_, cached := server.mooncakeEngineIDs.Get(prefillHost)
		return !cached
	}, 500*time.Millisecond, 20*time.Millisecond, "a stream that delivered body bytes must keep the cached engine map")
}

// The bootstrap server runs inside the prefill engine, so a bootstrap /query
// that cannot reach it is a prefill failure: the 502 must carry the prefill
// stage marker, or the endpoint-health filter charges it to the decode
// endpoint. A client that disconnected cancelled the query itself, which is
// not a prefill failure.
func TestMooncakeBootstrapQueryFailureMarksPrefill(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	closedPort := ln.Addr().(*net.TCPAddr).Port
	require.NoError(t, ln.Close())
	prefillHostPort := net.JoinHostPort("127.0.0.1", strconv.Itoa(closedPort))

	generate, err := proto.Marshal(&vllmpb.GenerateRequest{
		RequestId: "mc-bootstrap-fail",
		Prompt:    &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2, 3}}},
	})
	require.NoError(t, err)
	grpcBody, err := grpcframe.FramePayload(generate)
	require.NoError(t, err)

	newRequest := map[string]func() *http.Request{
		"http": func() *http.Request {
			return httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(chatCompletionsRequestBody))
		},
		"grpc": func() *http.Request {
			req := httptest.NewRequest(http.MethodPost, vllmpb.Inference_Generate_FullMethodName, bytes.NewReader(grpcBody))
			req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			return req
		},
	}
	for name, newReq := range newRequest {
		for _, clientGone := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/client_gone=%t", name, clientGone), func(t *testing.T) {
				decodeURL, err := url.Parse("http://127.0.0.1:1")
				require.NoError(t, err)
				s := NewProxy(Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorMooncake, MooncakeBootstrapPort: closedPort})
				s.logger = log.Log
				s.allowlistValidator = &AllowlistValidator{}
				s.decoderProxy = http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
					t.Error("decode must not run without the prefill engine_id")
				})

				req := newReq()
				req.Header.Set(routing.PrefillEndpointHeader, prefillHostPort)
				if clientGone {
					ctx, cancel := context.WithCancel(req.Context())
					cancel()
					req = req.WithContext(ctx)
				}
				rec := httptest.NewRecorder()
				before := snapshotStageMetrics(t)
				s.disaggregatedPrefillHandler(reqcommon.APITypeChatCompletions)(rec, req)
				delta := snapshotStageMetrics(t).delta(before)

				if name == "grpc" {
					code, ok := grpcframe.Status(rec.Header())
					require.True(t, ok, "expected a grpc-status")
					require.Equal(t, strconv.Itoa(int(codes.Unavailable)), code)
				} else {
					require.Equal(t, http.StatusBadGateway, rec.Code, rec.Body.String())
				}
				if clientGone {
					require.Equal(t, routing.StageNone, rec.Header().Get(routing.FailedStageHeader))
					require.Equal(t, stageMetrics{}, delta)
				} else {
					require.Equal(t, routing.StagePrefill, rec.Header().Get(routing.FailedStageHeader))
					require.Equal(t, stageMetrics{prefillErrors: 1}, delta)
				}
			})
		}
	}
}

func TestMooncakeBootstrapRejectsRedirect(t *testing.T) {
	target := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		t.Error("unexpected request to redirect target")
	}))
	defer target.Close()
	source := httptest.NewServer(http.RedirectHandler(target.URL, http.StatusFound))
	defer source.Close()

	fx := newMooncakeEngineMapTest(t)
	_, err := fx.proxy.fetchMooncakeEngineMap(t.Context(), fx.prefillHost, source.URL)
	require.ErrorContains(t, err, "status 302")
	_, cached := fx.proxy.mooncakeEngineIDs.Get(fx.prefillHost)
	require.False(t, cached)
}

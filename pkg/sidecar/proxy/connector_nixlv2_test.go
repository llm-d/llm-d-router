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
	"io"
	"maps"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/llm-d/llm-d-router/test/sidecar/mock"
	. "github.com/onsi/ginkgo/v2" //nolint:revive
	. "github.com/onsi/gomega"    //nolint:revive
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

const eventStreamContentType = "text/event-stream"
const testMoRIRequestID = "00000000-0000-0000-0000-000000000002"

// testInboundRequestID stands in for the x-request-id Envoy stamps on requests
// through the gateway.
const testInboundRequestID = "inbound-request-id"

var _ = Describe("NIXL Connector (v2)", func() {

	var testInfo *sidecarTestInfo

	BeforeEach(func() {
		testInfo = sidecarConnectionTestSetup(constants.KVConnectorNIXLV2)
		testInfo.proxy.config.ForwardPromptTokenIDs = true
	})

	startProxy := func() string {
		go func() {
			defer GinkgoRecover()

			testInfo.proxy.allowlistValidator = &AllowlistValidator{enabled: false}
			err := testInfo.proxy.Start(testInfo.ctx)
			Expect(err).ToNot(HaveOccurred())

			testInfo.stoppedCh <- struct{}{}
		}()

		<-testInfo.proxy.readyCh
		DeferCleanup(func() {
			testInfo.cancelFn()
			<-testInfo.stoppedCh
		})

		return "http://" + testInfo.proxy.addr.String()
	}

	sendChatCompletionsRequest := func(proxyBaseAddr string) map[string]any {
		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, bytes.NewReader([]byte(chatCompletionsRequestBody)))
		Expect(err).ToNot(HaveOccurred())
		req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])

		rp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())
		defer rp.Body.Close()

		responseBody, err := io.ReadAll(rp.Body)
		Expect(err).ToNot(HaveOccurred())
		Expect(rp.StatusCode).To(Equal(http.StatusOK), string(responseBody))

		var response map[string]any
		Expect(json.Unmarshal(responseBody, &response)).To(Succeed())
		return response
	}

	sendStreamingChatCompletionsRequest := func(proxyBaseAddr string) string {
		body := `{
				"model": "Qwen/Qwen2-0.5B",
				"messages": [
				  {"role": "user", "content": "Hello"}
				],
				"max_tokens": 50,
				"stream": true,
				"stream_options": {"include_usage": true}
			}`

		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, bytes.NewReader([]byte(body)))
		Expect(err).ToNot(HaveOccurred())
		req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])

		rp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())
		defer rp.Body.Close()

		responseBody, err := io.ReadAll(rp.Body)
		Expect(err).ToNot(HaveOccurred())
		Expect(rp.StatusCode).To(Equal(http.StatusOK), string(responseBody))
		Expect(rp.Header.Get("Content-Type")).To(ContainSubstring(eventStreamContentType))
		return string(responseBody)
	}

	// usageDetail reads the numeric field a chat completion response's
	// prompt_tokens_details carries.
	usageDetail := func(response map[string]any, field string) float64 {
		usage, ok := response["usage"].(map[string]any)
		Expect(ok).To(BeTrue())
		details, ok := usage["prompt_tokens_details"].(map[string]any)
		Expect(ok).To(BeTrue())
		count, ok := details[field].(float64)
		Expect(ok).To(BeTrue())
		return count
	}
	cachedTokensFromResponse := func(response map[string]any) float64 {
		return usageDetail(response, "cached_tokens")
	}
	createdCacheTokensFromResponse := func(response map[string]any) float64 {
		return usageDetail(response, "created_cache_tokens")
	}

	It("should successfully send request to 1. prefill 2. decode with the correct fields", func() {
		proxyBaseAddr := startProxy()

		By("sending a /v1/chat/completions request with prefill header")
		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, bytes.NewReader([]byte(chatCompletionsRequestBody)))
		Expect(err).ToNot(HaveOccurred())
		req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])

		rp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())

		if rp.StatusCode != 200 {
			bp, _ := io.ReadAll(rp.Body)
			Fail(string(bp))
		}

		Expect(testInfo.prefillHandler.RequestCount.Load()).To(BeNumerically("==", 1))

		Expect(testInfo.prefillHandler.CompletionRequests).To(HaveLen(1))
		prq1 := testInfo.prefillHandler.CompletionRequests[0]

		Expect(prq1).To(HaveKey(reqcommon.FieldKVTransferParams))
		kvTransferParams, ok := prq1[reqcommon.FieldKVTransferParams].(map[string]any)
		Expect(ok).To(BeTrue())

		Expect(kvTransferParams).To(HaveKeyWithValue(reqcommon.FieldDoRemoteDecode, true))
		Expect(kvTransferParams).To(HaveKeyWithValue(reqcommon.FieldDoRemotePrefill, false))
		Expect(kvTransferParams).To(HaveKeyWithValue(reqcommon.FieldRemoteBlockIDs, BeNil()))
		Expect(kvTransferParams).To(HaveKeyWithValue(reqcommon.FieldRemoteEngineID, BeNil()))
		Expect(kvTransferParams).To(HaveKeyWithValue(reqcommon.FieldRemoteHost, BeNil()))
		Expect(kvTransferParams).To(HaveKeyWithValue(reqcommon.FieldRemotePort, BeNil()))

		Expect(prq1).To(HaveKeyWithValue("max_tokens", BeNumerically("==", 1)))
		Expect(prq1).To(HaveKeyWithValue("stream", false))
		Expect(prq1).ToNot(HaveKey("stream_options"))

		Expect(testInfo.prefillHandler.CompletionResponses).To(HaveLen(1))
		prp1 := testInfo.prefillHandler.CompletionResponses[0]
		Expect(prp1).To(HaveKey(reqcommon.FieldKVTransferParams))

		Expect(testInfo.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 1))
		Expect(testInfo.decodeHandler.CompletionRequests).To(HaveLen(1))

		responseBody, err := io.ReadAll(rp.Body)
		Expect(err).ToNot(HaveOccurred())
		var response map[string]any
		Expect(json.Unmarshal(responseBody, &response)).To(Succeed())
		usage := response["usage"].(map[string]any)
		details := usage["prompt_tokens_details"].(map[string]any)
		Expect(details["cached_tokens"]).To(BeNumerically("==", 7))

	})

	It("should carry client prompt_token_ids into both the prefill and decode kv_transfer_params", func() {
		proxyBaseAddr := startProxy()

		body := `{"model": "Qwen/Qwen2-0.5B", "messages": [{"role": "user", "content": "Hello"}],
			"max_tokens": 50, "kv_transfer_params": {"prompt_token_ids": [5, 6, 7]}}`
		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, bytes.NewReader([]byte(body)))
		Expect(err).ToNot(HaveOccurred())
		req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])
		rp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())
		defer rp.Body.Close()
		Expect(rp.StatusCode).To(Equal(http.StatusOK))

		want := []any{float64(5), float64(6), float64(7)}
		Expect(testInfo.prefillHandler.CompletionRequests).To(HaveLen(1))
		pkv := testInfo.prefillHandler.CompletionRequests[0][reqcommon.FieldKVTransferParams].(map[string]any)
		Expect(pkv).To(HaveKeyWithValue("prompt_token_ids", want))
		Expect(pkv).To(HaveKeyWithValue(reqcommon.FieldDoRemoteDecode, true))

		Expect(testInfo.decodeHandler.CompletionRequests).To(HaveLen(1))
		dkv := testInfo.decodeHandler.CompletionRequests[0][reqcommon.FieldKVTransferParams].(map[string]any)
		Expect(dkv).To(HaveKeyWithValue("prompt_token_ids", want))
	})

	// When the prefill response omits kv_transfer_params (the decode-recompute
	// fallback), the client's forwarded prompt_token_ids must still reach the decode
	// request instead of being wiped by a nil kv_transfer_params.
	It("should carry client prompt_token_ids to decode when prefill omits kv_transfer_params", func() {
		testInfo.prefillHandler.RawResponse = `{"usage": {"prompt_tokens": 64, "completion_tokens": 1, "total_tokens": 65, "prompt_tokens_details": {}}}`
		proxyBaseAddr := startProxy()

		body := `{"model": "Qwen/Qwen2-0.5B", "messages": [{"role": "user", "content": "Hello"}],
			"max_tokens": 50, "kv_transfer_params": {"prompt_token_ids": [5, 6, 7]}}`
		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, bytes.NewReader([]byte(body)))
		Expect(err).ToNot(HaveOccurred())
		req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])
		rp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())
		defer rp.Body.Close()
		Expect(rp.StatusCode).To(Equal(http.StatusOK))

		want := []any{float64(5), float64(6), float64(7)}
		Expect(testInfo.prefillHandler.CompletionRequests).To(HaveLen(1))
		pkv := testInfo.prefillHandler.CompletionRequests[0][reqcommon.FieldKVTransferParams].(map[string]any)
		Expect(pkv).To(HaveKeyWithValue("prompt_token_ids", want))

		Eventually(func() int { return len(testInfo.decodeHandler.CompletionRequests) }).Should(Equal(1))
		dkv := testInfo.decodeHandler.CompletionRequests[0][reqcommon.FieldKVTransferParams].(map[string]any)
		Expect(dkv).To(HaveKeyWithValue("prompt_token_ids", want))
	})

	It("should not add prompt_token_ids when the client sent none", func() {
		proxyBaseAddr := startProxy()
		sendChatCompletionsRequest(proxyBaseAddr)
		pkv := testInfo.prefillHandler.CompletionRequests[0][reqcommon.FieldKVTransferParams].(map[string]any)
		Expect(pkv).ToNot(HaveKey("prompt_token_ids"))
		dkv := testInfo.decodeHandler.CompletionRequests[0][reqcommon.FieldKVTransferParams].(map[string]any)
		Expect(dkv).ToNot(HaveKey("prompt_token_ids"))
	})

	It("should forward untouched fields byte-for-byte, preserving nested key order", func() {
		proxyBaseAddr := startProxy()

		tools := `[{"type":"function","function":{"name":"example","parameters":{"properties":{"some-parameter":{"type":"string"},"xyz":{"type":"string"},"123":{"type":"string"},"another-parameter":{"type":"string"}}}}}]`
		messages := `[{"role":"user","content":[{"type":"text","text":"Hello"}]}]`
		body := `{"model":"Qwen/Qwen2-0.5B","messages":` + messages + `,"max_tokens":50,"tools":` + tools + `}`

		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, bytes.NewReader([]byte(body)))
		Expect(err).ToNot(HaveOccurred())
		req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])

		rp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())
		defer rp.Body.Close()
		Expect(rp.StatusCode).To(Equal(http.StatusOK))

		prefillBodies := testInfo.prefillHandler.GetCompletionRawBodies()
		Expect(prefillBodies).To(HaveLen(1))
		Expect(string(prefillBodies[0])).To(ContainSubstring(`"tools":` + tools))
		Expect(string(prefillBodies[0])).To(ContainSubstring(`"messages":` + messages))
		decodeBodies := testInfo.decodeHandler.GetCompletionRawBodies()
		Expect(decodeBodies).To(HaveLen(1))
		Expect(string(decodeBodies[0])).To(ContainSubstring(`"tools":` + tools))
		Expect(string(decodeBodies[0])).To(ContainSubstring(`"messages":` + messages))
	})

	It("should add prefiller cached tokens when decoder usage details omit cached_tokens", func() {
		testInfo.decodeHandler.RawResponse = `{"id":"chatcmpl-test","object":"chat.completion","choices":[],"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65,"prompt_tokens_details":{}}}`
		proxyBaseAddr := startProxy()

		response := sendChatCompletionsRequest(proxyBaseAddr)

		Expect(cachedTokensFromResponse(response)).To(BeNumerically("==", 7))
		Expect(testInfo.prefillHandler.RequestCount.Load()).To(BeNumerically("==", 1))
		Expect(testInfo.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 1))
	})

	It("should create prompt token details when decoder usage omits them", func() {
		testInfo.decodeHandler.RawResponse = `{"id":"chatcmpl-test","object":"chat.completion","choices":[],"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65}}`
		proxyBaseAddr := startProxy()

		response := sendChatCompletionsRequest(proxyBaseAddr)

		Expect(cachedTokensFromResponse(response)).To(BeNumerically("==", 7))
	})

	It("should keep the decoder cached tokens when the prefiller reports no count", func() {
		// An empty details object carries no number, so nothing was measured
		// and the decoder's own count is the only one there is.
		testInfo.prefillHandler.RawResponse = `{"kv_transfer_params":{"remote_block_ids":[1,2,3],"remote_engine_id":"5b5fb28f-3f30-4bdd-9a36-958d52459200","remote_host":"ahost","remote_port":4032},"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65,"prompt_tokens_details":{}}}`
		testInfo.decodeHandler.RawResponse = `{"id":"chatcmpl-test","object":"chat.completion","choices":[],"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65,"prompt_tokens_details":{"cached_tokens":49}}}`
		proxyBaseAddr := startProxy()

		response := sendChatCompletionsRequest(proxyBaseAddr)

		Expect(cachedTokensFromResponse(response)).To(BeNumerically("==", 49))
	})

	It("should keep the decoder cached tokens when the prefiller usage has no details", func() {
		// vLLM without --enable-prompt-tokens-details sends no details object
		// however many tokens were cached, so the count was never measured.
		testInfo.prefillHandler.RawResponse = `{"kv_transfer_params":{"remote_block_ids":[1,2,3],"remote_engine_id":"5b5fb28f-3f30-4bdd-9a36-958d52459200","remote_host":"ahost","remote_port":4032},"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65}}`
		testInfo.decodeHandler.RawResponse = `{"id":"chatcmpl-test","object":"chat.completion","choices":[],"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65,"prompt_tokens_details":{"cached_tokens":49}}}`
		proxyBaseAddr := startProxy()

		response := sendChatCompletionsRequest(proxyBaseAddr)

		Expect(cachedTokensFromResponse(response)).To(BeNumerically("==", 49))
	})

	It("should leave the decoder usage without details unchanged", func() {
		testInfo.prefillHandler.RawResponse = `{"kv_transfer_params":{"remote_block_ids":[1,2,3],"remote_engine_id":"5b5fb28f-3f30-4bdd-9a36-958d52459200","remote_host":"ahost","remote_port":4032},"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65}}`
		testInfo.decodeHandler.RawResponse = `{"id":"chatcmpl-test","object":"chat.completion","choices":[],"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65}}`
		proxyBaseAddr := startProxy()

		response := sendChatCompletionsRequest(proxyBaseAddr)

		usage, ok := response["usage"].(map[string]any)
		Expect(ok).To(BeTrue())
		_, hasDetails := usage["prompt_tokens_details"]
		Expect(hasDetails).To(BeFalse(), "a count that was never measured stays absent")
	})

	It("should keep the decoder cached tokens when the prefiller reports no usage block", func() {
		// A prefill response without usage measured nothing, so the decoder's
		// own count is the only one there is.
		testInfo.prefillHandler.RawResponse = `{"kv_transfer_params":{"remote_block_ids":[1,2,3],"remote_engine_id":"5b5fb28f-3f30-4bdd-9a36-958d52459200","remote_host":"ahost","remote_port":4032}}`
		testInfo.decodeHandler.RawResponse = `{"id":"chatcmpl-test","object":"chat.completion","choices":[],"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65,"prompt_tokens_details":{"cached_tokens":49}}}`
		proxyBaseAddr := startProxy()

		response := sendChatCompletionsRequest(proxyBaseAddr)

		Expect(cachedTokensFromResponse(response)).To(BeNumerically("==", 49))
	})

	It("should keep the decoder cached tokens when the handoff produced no transfer params", func() {
		// No blocks moved, so the decoder recomputes the prompt and nothing
		// inflates the count it reports.
		testInfo.prefillHandler.RawResponse = `{"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65,"prompt_tokens_details":{"cached_tokens":7}}}`
		testInfo.decodeHandler.RawResponse = `{"id":"chatcmpl-test","object":"chat.completion","choices":[],"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65,"prompt_tokens_details":{"cached_tokens":49}}}`
		proxyBaseAddr := startProxy()

		response := sendChatCompletionsRequest(proxyBaseAddr)

		Expect(cachedTokensFromResponse(response)).To(BeNumerically("==", 49))
	})

	It("should overwrite decoder cached tokens when prefiller reports zero cached tokens", func() {
		testInfo.prefillHandler.RawResponse = `{"kv_transfer_params":{"remote_block_ids":[1,2,3],"remote_engine_id":"5b5fb28f-3f30-4bdd-9a36-958d52459200","remote_host":"ahost","remote_port":4032},"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65,"prompt_tokens_details":{"cached_tokens":0}}}`
		testInfo.decodeHandler.RawResponse = `{"id":"chatcmpl-test","object":"chat.completion","choices":[],"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65,"prompt_tokens_details":{"cached_tokens":49}}}`
		proxyBaseAddr := startProxy()

		response := sendChatCompletionsRequest(proxyBaseAddr)

		Expect(cachedTokensFromResponse(response)).To(BeNumerically("==", 0))
	})

	It("should replace cached tokens in streamed usage chunks", func() {
		testInfo.decodeHandler.RawResponseType = eventStreamContentType
		testInfo.decodeHandler.RawResponse = "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":64,\"completion_tokens\":1,\"total_tokens\":65,\"prompt_tokens_details\":{\"cached_tokens\":49}}}\n\ndata: [DONE]\n"
		proxyBaseAddr := startProxy()

		responseBody := sendStreamingChatCompletionsRequest(proxyBaseAddr)

		Expect(responseBody).To(ContainSubstring(`"content":"hello"`))
		Expect(responseBody).To(ContainSubstring(`"cached_tokens":7`))
		Expect(responseBody).ToNot(ContainSubstring(`"cached_tokens":49`))
		Expect(responseBody).To(ContainSubstring("data: [DONE]"))
	})

	It("should create cached token details in streamed usage chunks that omit them", func() {
		testInfo.decodeHandler.RawResponseType = eventStreamContentType
		testInfo.decodeHandler.RawResponse = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":64,\"completion_tokens\":1,\"total_tokens\":65}}\n\ndata: [DONE]\n"
		proxyBaseAddr := startProxy()

		responseBody := sendStreamingChatCompletionsRequest(proxyBaseAddr)

		Expect(responseBody).To(ContainSubstring(`"prompt_tokens_details":{"cached_tokens":7}`))
		Expect(responseBody).To(ContainSubstring("data: [DONE]"))
	})

	It("should keep the decoder cached tokens in streamed usage when the prefiller reports no count", func() {
		testInfo.prefillHandler.RawResponse = `{"kv_transfer_params":{"remote_block_ids":[1,2,3],"remote_engine_id":"5b5fb28f-3f30-4bdd-9a36-958d52459200","remote_host":"ahost","remote_port":4032},"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65,"prompt_tokens_details":{}}}`
		testInfo.decodeHandler.RawResponseType = eventStreamContentType
		testInfo.decodeHandler.RawResponse = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":64,\"completion_tokens\":1,\"total_tokens\":65,\"prompt_tokens_details\":{\"cached_tokens\":49}}}\n\ndata: [DONE]\n"
		proxyBaseAddr := startProxy()

		responseBody := sendStreamingChatCompletionsRequest(proxyBaseAddr)

		Expect(responseBody).ToNot(ContainSubstring(`"cached_tokens":0`))
		Expect(responseBody).To(ContainSubstring(`"cached_tokens":49`))
		Expect(responseBody).To(ContainSubstring("data: [DONE]"))
	})

	It("should leave a streamed decoder usage without details unchanged", func() {
		testInfo.prefillHandler.RawResponse = `{"kv_transfer_params":{"remote_block_ids":[1,2,3],"remote_engine_id":"5b5fb28f-3f30-4bdd-9a36-958d52459200","remote_host":"ahost","remote_port":4032},"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65}}`
		testInfo.decodeHandler.RawResponseType = eventStreamContentType
		testInfo.decodeHandler.RawResponse = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":64,\"completion_tokens\":1,\"total_tokens\":65}}\n\ndata: [DONE]\n"
		proxyBaseAddr := startProxy()

		responseBody := sendStreamingChatCompletionsRequest(proxyBaseAddr)

		Expect(responseBody).ToNot(ContainSubstring(`prompt_tokens_details`))
		Expect(responseBody).To(ContainSubstring("data: [DONE]"))
	})

	It("should overwrite decoder created cache tokens with the prefiller's", func() {
		// vLLM PD: the prefill stage writes the KV/prefix cache and reports the
		// count at created_cache_tokens, while the decoder, which never runs the
		// prefill, reports zero. The proxy must substitute the prefiller's
		// measurement the way it does for cached_tokens.
		testInfo.prefillHandler.RawResponse = `{"kv_transfer_params":{"remote_block_ids":[1,2,3],"remote_engine_id":"5b5fb28f-3f30-4bdd-9a36-958d52459200","remote_host":"ahost","remote_port":4032},"usage":{"prompt_tokens":6440,"completion_tokens":30,"total_tokens":6470,"prompt_tokens_details":{"cached_tokens":0,"created_cache_tokens":4608}}}`
		testInfo.decodeHandler.RawResponse = `{"id":"chatcmpl-test","object":"chat.completion","choices":[],"usage":{"prompt_tokens":6440,"completion_tokens":30,"total_tokens":6470,"prompt_tokens_details":{"cached_tokens":6440,"created_cache_tokens":0}}}`
		proxyBaseAddr := startProxy()

		response := sendChatCompletionsRequest(proxyBaseAddr)

		Expect(createdCacheTokensFromResponse(response)).To(BeNumerically("==", 4608))
		Expect(cachedTokensFromResponse(response)).To(BeNumerically("==", 0))
	})

	It("should add prefiller created cache tokens when decoder usage details omit them", func() {
		testInfo.prefillHandler.RawResponse = `{"kv_transfer_params":{"remote_block_ids":[1,2,3],"remote_engine_id":"5b5fb28f-3f30-4bdd-9a36-958d52459200","remote_host":"ahost","remote_port":4032},"usage":{"prompt_tokens":6440,"completion_tokens":30,"total_tokens":6470,"prompt_tokens_details":{"cached_tokens":0,"created_cache_tokens":4608}}}`
		testInfo.decodeHandler.RawResponse = `{"id":"chatcmpl-test","object":"chat.completion","choices":[],"usage":{"prompt_tokens":6440,"completion_tokens":30,"total_tokens":6470,"prompt_tokens_details":{"cached_tokens":6440}}}`
		proxyBaseAddr := startProxy()

		response := sendChatCompletionsRequest(proxyBaseAddr)

		Expect(createdCacheTokensFromResponse(response)).To(BeNumerically("==", 4608))
	})

	It("should keep the decoder created cache tokens when the prefiller reports no count", func() {
		// The default mock prefiller reports cached_tokens only; a decoder
		// reporting created_cache_tokens measured the writes itself, so its
		// count is the measurement that reaches the client.
		testInfo.decodeHandler.RawResponse = `{"id":"chatcmpl-test","object":"chat.completion","choices":[],"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65,"prompt_tokens_details":{"cached_tokens":49,"created_cache_tokens":1920}}}`
		proxyBaseAddr := startProxy()

		response := sendChatCompletionsRequest(proxyBaseAddr)

		Expect(createdCacheTokensFromResponse(response)).To(BeNumerically("==", 1920))
	})

	It("should keep the decoder created cache tokens when the handoff produced no transfer params", func() {
		// No blocks moved, so the decoder recomputes the prompt and writes the
		// cache itself: its own count is the measurement that reaches the client.
		testInfo.prefillHandler.RawResponse = `{"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65,"prompt_tokens_details":{"cached_tokens":7,"created_cache_tokens":4608}}}`
		testInfo.decodeHandler.RawResponse = `{"id":"chatcmpl-test","object":"chat.completion","choices":[],"usage":{"prompt_tokens":64,"completion_tokens":1,"total_tokens":65,"prompt_tokens_details":{"cached_tokens":49,"created_cache_tokens":1920}}}`
		proxyBaseAddr := startProxy()

		response := sendChatCompletionsRequest(proxyBaseAddr)

		Expect(createdCacheTokensFromResponse(response)).To(BeNumerically("==", 1920))
	})

	It("should replace created cache tokens in streamed usage chunks", func() {
		testInfo.prefillHandler.RawResponse = `{"kv_transfer_params":{"remote_block_ids":[1,2,3],"remote_engine_id":"5b5fb28f-3f30-4bdd-9a36-958d52459200","remote_host":"ahost","remote_port":4032},"usage":{"prompt_tokens":6440,"completion_tokens":30,"total_tokens":6470,"prompt_tokens_details":{"cached_tokens":0,"created_cache_tokens":4608}}}`
		testInfo.decodeHandler.RawResponseType = eventStreamContentType
		testInfo.decodeHandler.RawResponse = "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":6440,\"completion_tokens\":30,\"total_tokens\":6470,\"prompt_tokens_details\":{\"cached_tokens\":6440,\"created_cache_tokens\":0}}}\n\ndata: [DONE]\n"
		proxyBaseAddr := startProxy()

		responseBody := sendStreamingChatCompletionsRequest(proxyBaseAddr)

		Expect(responseBody).To(ContainSubstring(`"content":"hello"`))
		Expect(responseBody).To(ContainSubstring(`"created_cache_tokens":4608`))
		Expect(responseBody).ToNot(ContainSubstring(`"created_cache_tokens":0`))
		Expect(responseBody).To(ContainSubstring(`"cached_tokens":0`))
		Expect(responseBody).ToNot(ContainSubstring(`"cached_tokens":6440`))
		Expect(responseBody).To(ContainSubstring("data: [DONE]"))
	})

	It("should create created cache tokens in streamed usage chunks that omit them", func() {
		testInfo.prefillHandler.RawResponse = `{"kv_transfer_params":{"remote_block_ids":[1,2,3],"remote_engine_id":"5b5fb28f-3f30-4bdd-9a36-958d52459200","remote_host":"ahost","remote_port":4032},"usage":{"prompt_tokens":6440,"completion_tokens":30,"total_tokens":6470,"prompt_tokens_details":{"cached_tokens":0,"created_cache_tokens":4608}}}`
		testInfo.decodeHandler.RawResponseType = eventStreamContentType
		testInfo.decodeHandler.RawResponse = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":6440,\"completion_tokens\":30,\"total_tokens\":6470}}\n\ndata: [DONE]\n"
		proxyBaseAddr := startProxy()

		responseBody := sendStreamingChatCompletionsRequest(proxyBaseAddr)

		Expect(responseBody).To(ContainSubstring(`"created_cache_tokens":4608`))
		Expect(responseBody).To(ContainSubstring("data: [DONE]"))
	})

	sendChatCompletionsRequestWithBody := func(proxyBaseAddr, body string) {
		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, bytes.NewReader([]byte(body)))
		Expect(err).ToNot(HaveOccurred())
		req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])

		rp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())
		defer rp.Body.Close()

		responseBody, err := io.ReadAll(rp.Body)
		Expect(err).ToNot(HaveOccurred())
		Expect(rp.StatusCode).To(Equal(http.StatusOK), string(responseBody))
	}

	It("should cap token limits in prefill and restore originals in decode", func() {
		proxyBaseAddr := startProxy()

		sendChatCompletionsRequestWithBody(proxyBaseAddr, `{
				"model": "Qwen/Qwen2-0.5B",
				"messages": [
				  {"role": "user", "content": "Hello"}
				],
				"max_tokens": 100,
				"min_tokens": 5
			}`)

		prefillReq := testInfo.prefillHandler.CompletionRequests[0]
		Expect(prefillReq).To(HaveKeyWithValue(reqcommon.FieldMaxTokens, BeNumerically("==", 1)))
		Expect(prefillReq).ToNot(HaveKey(reqcommon.FieldMinTokens))

		decodeReq := testInfo.decodeHandler.CompletionRequests[0]
		Expect(decodeReq).To(HaveKeyWithValue(reqcommon.FieldMaxTokens, BeNumerically("==", 100)))
		Expect(decodeReq).To(HaveKeyWithValue(reqcommon.FieldMinTokens, BeNumerically("==", 5)))
	})

	It("should cap prefill and drop the caps in decode when the request omits them", func() {
		proxyBaseAddr := startProxy()

		sendChatCompletionsRequestWithBody(proxyBaseAddr, `{
				"model": "Qwen/Qwen2-0.5B",
				"messages": [
				  {"role": "user", "content": "Hello"}
				]
			}`)

		prefillReq := testInfo.prefillHandler.CompletionRequests[0]
		Expect(prefillReq).To(HaveKeyWithValue(reqcommon.FieldMaxTokens, BeNumerically("==", 1)))
		Expect(prefillReq).ToNot(HaveKey(reqcommon.FieldMinTokens))

		decodeReq := testInfo.decodeHandler.CompletionRequests[0]
		Expect(decodeReq).ToNot(HaveKey(reqcommon.FieldMaxTokens))
		Expect(decodeReq).ToNot(HaveKey(reqcommon.FieldMinTokens))
	})

	// Messages API tests. /v1/messages routes through the disaggregation handler
	// and caps only max_tokens, the one output cap the API defines.

	It("should successfully send messages API request to 1. prefill 2. decode with the correct fields", func() {
		proxyBaseAddr := startProxy()

		By("sending a /v1/messages request with prefill header")
		body := `{
				"model": "claude-3-5-sonnet-20241022",
				"messages": [
				  {"role": "user", "content": "Hello"}
				],
				"max_tokens": 50
			}`

		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathMessages, bytes.NewReader([]byte(body)))
		Expect(err).ToNot(HaveOccurred())
		req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])

		rp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())
		defer rp.Body.Close()

		responseBody, err := io.ReadAll(rp.Body)
		Expect(err).ToNot(HaveOccurred())
		Expect(rp.StatusCode).To(Equal(http.StatusOK), string(responseBody))

		Expect(testInfo.prefillHandler.RequestCount.Load()).To(BeNumerically("==", 1))

		Expect(testInfo.prefillHandler.CompletionRequests).To(HaveLen(1))
		prq1 := testInfo.prefillHandler.CompletionRequests[0]

		Expect(prq1).To(HaveKey(reqcommon.FieldKVTransferParams))
		kvTransferParams, ok := prq1[reqcommon.FieldKVTransferParams].(map[string]any)
		Expect(ok).To(BeTrue())

		Expect(kvTransferParams).To(HaveKeyWithValue(reqcommon.FieldDoRemoteDecode, true))
		Expect(kvTransferParams).To(HaveKeyWithValue(reqcommon.FieldDoRemotePrefill, false))

		Expect(prq1).To(HaveKeyWithValue("max_tokens", BeNumerically("==", 1)))
		Expect(prq1).ToNot(HaveKey("max_completion_tokens"))
		Expect(prq1).To(HaveKeyWithValue("stream", false))

		Expect(testInfo.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 1))
		Expect(testInfo.decodeHandler.CompletionRequests).To(HaveLen(1))
	})

	It("should pass through messages API request when no prefill header is set", func() {
		proxyBaseAddr := startProxy()

		By("sending a /v1/messages request without prefill header")
		body := `{
				"model": "claude-3-5-sonnet-20241022",
				"messages": [
				  {"role": "user", "content": "Hello"}
				],
				"max_tokens": 50
			}`

		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathMessages, bytes.NewReader([]byte(body)))
		Expect(err).ToNot(HaveOccurred())

		rp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())
		defer rp.Body.Close()

		responseBody, err := io.ReadAll(rp.Body)
		Expect(err).ToNot(HaveOccurred())
		Expect(rp.StatusCode).To(Equal(http.StatusOK), string(responseBody))

		Expect(testInfo.prefillHandler.RequestCount.Load()).To(BeNumerically("==", 0))
		Expect(testInfo.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 1))
	})

	// Responses API tests — exercise the same NIXL v2 connector with
	// /v1/responses and the max_output_tokens field instead of max_tokens.

	It("should successfully send responses API request to 1. prefill 2. decode with the correct fields", func() {
		By("starting the proxy")
		go func() {
			defer GinkgoRecover()

			testInfo.proxy.allowlistValidator = &AllowlistValidator{enabled: false}
			err := testInfo.proxy.Start(testInfo.ctx)
			Expect(err).ToNot(HaveOccurred())

			testInfo.stoppedCh <- struct{}{}
		}()

		<-testInfo.proxy.readyCh
		proxyBaseAddr := "http://" + testInfo.proxy.addr.String()

		By("sending a /v1/responses request with prefill header")
		body := `{
				"model": "gpt-4o",
				"input": "Hello, how are you?",
				"max_output_tokens": 50
			}`

		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathResponses, strings.NewReader(body))
		Expect(err).ToNot(HaveOccurred())
		req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])

		rp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())

		if rp.StatusCode != 200 {
			bp, _ := io.ReadAll(rp.Body)
			Fail(string(bp))
		}

		Expect(testInfo.prefillHandler.RequestCount.Load()).To(BeNumerically("==", 1))

		Expect(testInfo.prefillHandler.CompletionRequests).To(HaveLen(1))
		prq1 := testInfo.prefillHandler.CompletionRequests[0]

		Expect(prq1).To(HaveKey(reqcommon.FieldKVTransferParams))
		kvTransferParams, ok := prq1[reqcommon.FieldKVTransferParams].(map[string]any)
		Expect(ok).To(BeTrue())

		Expect(kvTransferParams).To(HaveKeyWithValue(reqcommon.FieldDoRemoteDecode, true))
		Expect(kvTransferParams).To(HaveKeyWithValue(reqcommon.FieldDoRemotePrefill, false))
		Expect(kvTransferParams).To(HaveKeyWithValue(reqcommon.FieldRemoteBlockIDs, BeNil()))
		Expect(kvTransferParams).To(HaveKeyWithValue(reqcommon.FieldRemoteEngineID, BeNil()))
		Expect(kvTransferParams).To(HaveKeyWithValue(reqcommon.FieldRemoteHost, BeNil()))
		Expect(kvTransferParams).To(HaveKeyWithValue(reqcommon.FieldRemotePort, BeNil()))

		Expect(prq1).To(HaveKeyWithValue("max_output_tokens", BeNumerically("==", 1)))
		Expect(prq1).To(HaveKeyWithValue("stream", false))
		Expect(prq1).ToNot(HaveKey("stream_options"))

		Expect(testInfo.prefillHandler.CompletionResponses).To(HaveLen(1))
		prp1 := testInfo.prefillHandler.CompletionResponses[0]
		Expect(prp1).To(HaveKey(reqcommon.FieldKVTransferParams))

		Expect(testInfo.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 1))
		Expect(testInfo.decodeHandler.CompletionRequests).To(HaveLen(1))

		testInfo.cancelFn()
		<-testInfo.stoppedCh
	})

	It("should refuse a Responses request carrying stateful fields", func() {
		By("starting the proxy")
		go func() {
			defer GinkgoRecover()

			testInfo.proxy.allowlistValidator = &AllowlistValidator{enabled: false}
			err := testInfo.proxy.Start(testInfo.ctx)
			Expect(err).ToNot(HaveOccurred())

			testInfo.stoppedCh <- struct{}{}
		}()

		<-testInfo.proxy.readyCh
		proxyBaseAddr := "http://" + testInfo.proxy.addr.String()

		By("sending a /v1/responses request carrying stateful fields")
		body := `{
				"model": "gpt-4o",
				"input": "Hello, how are you?",
				"previous_response_id": "resp-123",
				"conversation": "conv-123",
				"store": true,
				"background": true
			}`

		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathResponses, strings.NewReader(body))
		Expect(err).ToNot(HaveOccurred())
		req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])

		rp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())

		By("verifying the client got a 400 naming the field")
		Expect(rp.StatusCode).To(Equal(http.StatusBadRequest))
		bp, err := io.ReadAll(rp.Body)
		Expect(err).ToNot(HaveOccurred())
		Expect(string(bp)).To(ContainSubstring(reqcommon.FieldPreviousResponseID))

		By("verifying neither backend was dispatched")
		Expect(testInfo.prefillHandler.CompletionRequests).To(BeEmpty())
		Expect(testInfo.decodeHandler.CompletionRequests).To(BeEmpty())

		testInfo.cancelFn()
		<-testInfo.stoppedCh
	})

	It("should set max_output_tokens=1 in prefill and restore original value in decode", func() {
		By("starting the proxy")
		go func() {
			defer GinkgoRecover()

			testInfo.proxy.allowlistValidator = &AllowlistValidator{enabled: false}
			err := testInfo.proxy.Start(testInfo.ctx)
			Expect(err).ToNot(HaveOccurred())

			testInfo.stoppedCh <- struct{}{}
		}()

		<-testInfo.proxy.readyCh
		proxyBaseAddr := "http://" + testInfo.proxy.addr.String()

		By("sending a /v1/responses request with max_output_tokens set")
		body := `{
				"model": "gpt-4o",
				"input": "Tell me a story",
				"max_output_tokens": 100
			}`

		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathResponses, strings.NewReader(body))
		Expect(err).ToNot(HaveOccurred())
		req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])

		rp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())

		if rp.StatusCode != 200 {
			bp, _ := io.ReadAll(rp.Body)
			Fail(string(bp))
		}

		By("verifying prefill request has max_output_tokens=1")
		Expect(testInfo.prefillHandler.RequestCount.Load()).To(BeNumerically("==", 1))
		Expect(testInfo.prefillHandler.CompletionRequests).To(HaveLen(1))
		prefillReq := testInfo.prefillHandler.CompletionRequests[0]

		Expect(prefillReq).To(HaveKeyWithValue("max_output_tokens", BeNumerically("==", 1)))

		By("verifying prefill request pins store=false so it leaves no stored response object")
		Expect(prefillReq).To(HaveKeyWithValue("store", false))

		By("verifying decode request has original max_output_tokens=100")
		Expect(testInfo.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 1))
		Expect(testInfo.decodeHandler.CompletionRequests).To(HaveLen(1))
		decodeReq := testInfo.decodeHandler.CompletionRequests[0]

		Expect(decodeReq).To(HaveKeyWithValue("max_output_tokens", BeNumerically("==", 100)))

		By("verifying decode request carries no store, the pin being prefill-only")
		Expect(decodeReq).ToNot(HaveKey("store"))

		testInfo.cancelFn()
		<-testInfo.stoppedCh
	})

	It("should handle responses API request without max_output_tokens", func() {
		By("starting the proxy")
		go func() {
			defer GinkgoRecover()

			testInfo.proxy.allowlistValidator = &AllowlistValidator{enabled: false}
			err := testInfo.proxy.Start(testInfo.ctx)
			Expect(err).ToNot(HaveOccurred())

			testInfo.stoppedCh <- struct{}{}
		}()

		<-testInfo.proxy.readyCh
		proxyBaseAddr := "http://" + testInfo.proxy.addr.String()

		By("sending a /v1/responses request without max_output_tokens")
		body := `{
				"model": "gpt-4o",
				"input": "Hello!"
			}`

		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathResponses, strings.NewReader(body))
		Expect(err).ToNot(HaveOccurred())
		req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])

		rp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())

		if rp.StatusCode != 200 {
			bp, _ := io.ReadAll(rp.Body)
			Fail(string(bp))
		}

		By("verifying prefill request has max_output_tokens=1")
		Expect(testInfo.prefillHandler.RequestCount.Load()).To(BeNumerically("==", 1))
		Expect(testInfo.prefillHandler.CompletionRequests).To(HaveLen(1))
		prefillReq := testInfo.prefillHandler.CompletionRequests[0]

		Expect(prefillReq).To(HaveKeyWithValue("max_output_tokens", BeNumerically("==", 1)))

		By("verifying prefill request pins store=false so it leaves no stored response object")
		Expect(prefillReq).To(HaveKeyWithValue("store", false))

		By("verifying decode request does not have max_output_tokens since it wasn't in original request")
		Expect(testInfo.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 1))
		Expect(testInfo.decodeHandler.CompletionRequests).To(HaveLen(1))
		decodeReq := testInfo.decodeHandler.CompletionRequests[0]

		Expect(decodeReq).ToNot(HaveKey("max_output_tokens"))

		By("verifying decode request carries no store, the pin being prefill-only")
		Expect(decodeReq).ToNot(HaveKey("store"))

		testInfo.cancelFn()
		<-testInfo.stoppedCh
	})

	It("should pass through responses API request when no prefill header is set", func() {
		By("starting the proxy")
		go func() {
			defer GinkgoRecover()

			testInfo.proxy.allowlistValidator = &AllowlistValidator{enabled: false}
			err := testInfo.proxy.Start(testInfo.ctx)
			Expect(err).ToNot(HaveOccurred())

			testInfo.stoppedCh <- struct{}{}
		}()

		<-testInfo.proxy.readyCh
		proxyBaseAddr := "http://" + testInfo.proxy.addr.String()

		By("sending a /v1/responses request without prefill header")
		body := `{
				"model": "gpt-4o",
				"input": "Hello, how are you?",
				"max_output_tokens": 50
			}`

		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathResponses, strings.NewReader(body))
		Expect(err).ToNot(HaveOccurred())

		rp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())

		if rp.StatusCode != 200 {
			bp, _ := io.ReadAll(rp.Body)
			Fail(string(bp))
		}

		Expect(testInfo.prefillHandler.RequestCount.Load()).To(BeNumerically("==", 0))

		Expect(testInfo.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 1))

		testInfo.cancelFn()
		<-testInfo.stoppedCh
	})

	DescribeTable("should retry prefill on retryable status and succeed",
		func(statusCode int) {
			testInfo.prefillHandler.FailForFirstN = 1
			testInfo.prefillHandler.FailStatusCode = statusCode
			testInfo.proxy.config.PrefillMaxRetries = 2
			testInfo.proxy.config.PrefillRetryBackoff = time.Millisecond

			proxyBaseAddr := startProxy()

			req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, bytes.NewReader([]byte(chatCompletionsRequestBody)))
			Expect(err).ToNot(HaveOccurred())
			req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])

			rp, err := http.DefaultClient.Do(req)
			Expect(err).ToNot(HaveOccurred())
			defer rp.Body.Close()
			Expect(rp.StatusCode).To(Equal(http.StatusOK))

			By("verifying prefill was called twice (1 fail + 1 success)")
			Expect(testInfo.prefillHandler.RequestCount.Load()).To(BeNumerically("==", 2))

			By("verifying decode received kv_transfer_params from the successful prefill")
			Expect(testInfo.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 1))
			decodeReq := testInfo.decodeHandler.CompletionRequests[0]
			Expect(decodeReq).To(HaveKey(reqcommon.FieldKVTransferParams))
		},
		Entry("502 Bad Gateway", http.StatusBadGateway),
		Entry("503 Service Unavailable", http.StatusServiceUnavailable),
		Entry("504 Gateway Timeout", http.StatusGatewayTimeout),
	)

	It("should return error to client when retries are disabled and prefill fails", func() {
		testInfo.prefillHandler.FailForFirstN = 1
		testInfo.prefillHandler.FailStatusCode = http.StatusBadGateway
		testInfo.proxy.config.PrefillMaxRetries = 0

		proxyBaseAddr := startProxy()

		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, bytes.NewReader([]byte(chatCompletionsRequestBody)))
		Expect(err).ToNot(HaveOccurred())
		req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])

		rp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())
		defer rp.Body.Close()

		By("verifying the error is returned to the client")
		Expect(rp.StatusCode).To(Equal(http.StatusBadGateway))

		By("verifying prefill was called only once (no retry)")
		Expect(testInfo.prefillHandler.RequestCount.Load()).To(BeNumerically("==", 1))

		By("verifying decode was NOT called")
		Expect(testInfo.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 0))
	})

	It("should return error to client after exhausting all retries", func() {
		testInfo.prefillHandler.FailForFirstN = 100
		testInfo.prefillHandler.FailStatusCode = http.StatusBadGateway
		testInfo.proxy.config.PrefillMaxRetries = 2
		testInfo.proxy.config.PrefillRetryBackoff = time.Millisecond

		proxyBaseAddr := startProxy()

		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, bytes.NewReader([]byte(chatCompletionsRequestBody)))
		Expect(err).ToNot(HaveOccurred())
		req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])

		rp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())
		defer rp.Body.Close()

		By("verifying the error is returned to the client")
		Expect(rp.StatusCode).To(Equal(http.StatusBadGateway))

		By("verifying prefill was called 3 times (1 initial + 2 retries)")
		Expect(testInfo.prefillHandler.RequestCount.Load()).To(BeNumerically("==", 3))

		By("verifying decode was NOT called")
		Expect(testInfo.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 0))
	})

	It("should not retry on non-retryable 500 and return error to client", func() {
		testInfo.prefillHandler.FailForFirstN = 1
		testInfo.prefillHandler.FailStatusCode = http.StatusInternalServerError
		testInfo.proxy.config.PrefillMaxRetries = 2
		testInfo.proxy.config.PrefillRetryBackoff = time.Millisecond

		proxyBaseAddr := startProxy()

		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, bytes.NewReader([]byte(chatCompletionsRequestBody)))
		Expect(err).ToNot(HaveOccurred())
		req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])

		rp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())
		defer rp.Body.Close()

		By("verifying the error is returned to the client")
		Expect(rp.StatusCode).To(Equal(http.StatusInternalServerError))

		By("verifying prefill was called only once (no retry despite PrefillMaxRetries=2)")
		Expect(testInfo.prefillHandler.RequestCount.Load()).To(BeNumerically("==", 1))

		By("verifying decode was NOT called")
		Expect(testInfo.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 0))
	})

	It("should preserve stream settings in responses API request", func() {
		By("starting the proxy")
		go func() {
			defer GinkgoRecover()

			testInfo.proxy.allowlistValidator = &AllowlistValidator{enabled: false}
			err := testInfo.proxy.Start(testInfo.ctx)
			Expect(err).ToNot(HaveOccurred())

			testInfo.stoppedCh <- struct{}{}
		}()

		<-testInfo.proxy.readyCh
		proxyBaseAddr := "http://" + testInfo.proxy.addr.String()

		By("sending a /v1/responses request with streaming enabled")
		body := `{
				"model": "gpt-4o",
				"input": "Hello!",
				"max_output_tokens": 50,
				"stream": true
			}`

		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathResponses, strings.NewReader(body))
		Expect(err).ToNot(HaveOccurred())
		req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])

		rp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())

		if rp.StatusCode != 200 {
			bp, _ := io.ReadAll(rp.Body)
			Fail(string(bp))
		}

		By("verifying prefill request has stream=false")
		Expect(testInfo.prefillHandler.RequestCount.Load()).To(BeNumerically("==", 1))
		prefillReq := testInfo.prefillHandler.CompletionRequests[0]
		Expect(prefillReq).To(HaveKeyWithValue("stream", false))

		By("verifying decode request has stream=true restored")
		Expect(testInfo.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 1))
		decodeReq := testInfo.decodeHandler.CompletionRequests[0]
		Expect(decodeReq).To(HaveKeyWithValue("stream", true))

		testInfo.cancelFn()
		<-testInfo.stoppedCh
	})

	// Generate API tests — exercise the same NIXL v2 connector with
	// /inference/v1/generate, whose token limits live under sampling_params.

	startProxyAndSendGenerate := func(body string, withPrefillHeader bool) {
		go func() {
			defer GinkgoRecover()

			testInfo.proxy.allowlistValidator = &AllowlistValidator{enabled: false}
			err := testInfo.proxy.Start(testInfo.ctx)
			Expect(err).ToNot(HaveOccurred())

			testInfo.stoppedCh <- struct{}{}
		}()

		<-testInfo.proxy.readyCh
		DeferCleanup(func() {
			testInfo.cancelFn()
			<-testInfo.stoppedCh
		})

		proxyBaseAddr := "http://" + testInfo.proxy.addr.String()

		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathVLLMGenerate, strings.NewReader(body))
		Expect(err).ToNot(HaveOccurred())
		if withPrefillHeader {
			req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])
		}

		rp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())
		defer rp.Body.Close()
		if rp.StatusCode != 200 {
			bp, readErr := io.ReadAll(rp.Body)
			Expect(readErr).ToNot(HaveOccurred())
			Fail(string(bp))
		}
	}

	samplingParamsOf := func(req map[string]any) map[string]any {
		sp, ok := req[reqcommon.FieldSamplingParams].(map[string]any)
		Expect(ok).To(BeTrue())
		return sp
	}

	It("should successfully send generate API request to 1. prefill 2. decode with the correct fields", func() {
		startProxyAndSendGenerate(`{
				"model": "Qwen/Qwen2-0.5B",
				"token_ids": [1, 2, 3, 4],
				"sampling_params": {"max_tokens": 50}
			}`, true)

		Expect(testInfo.prefillHandler.RequestCount.Load()).To(BeNumerically("==", 1))
		Expect(testInfo.prefillHandler.CompletionRequests).To(HaveLen(1))
		prq1 := testInfo.prefillHandler.CompletionRequests[0]

		kvTransferParams, ok := prq1[reqcommon.FieldKVTransferParams].(map[string]any)
		Expect(ok).To(BeTrue())
		Expect(kvTransferParams).To(HaveKeyWithValue(reqcommon.FieldDoRemoteDecode, true))
		Expect(kvTransferParams).To(HaveKeyWithValue(reqcommon.FieldDoRemotePrefill, false))

		Expect(samplingParamsOf(prq1)).To(HaveKeyWithValue(reqcommon.FieldMaxTokens, BeNumerically("==", 1)))
		Expect(samplingParamsOf(prq1)).ToNot(HaveKey(reqcommon.FieldMinTokens))
		Expect(prq1).To(HaveKeyWithValue("stream", false))

		Expect(testInfo.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 1))
		Expect(testInfo.decodeHandler.CompletionRequests).To(HaveLen(1))
	})

	It("should cap sampling_params token limits in prefill and restore originals in decode", func() {
		startProxyAndSendGenerate(`{
				"model": "Qwen/Qwen2-0.5B",
				"token_ids": [1, 2, 3, 4],
				"sampling_params": {"max_tokens": 100, "min_tokens": 5}
			}`, true)

		prefillSP := samplingParamsOf(testInfo.prefillHandler.CompletionRequests[0])
		Expect(prefillSP).To(HaveKeyWithValue(reqcommon.FieldMaxTokens, BeNumerically("==", 1)))
		Expect(prefillSP).ToNot(HaveKey(reqcommon.FieldMinTokens))

		decodeSP := samplingParamsOf(testInfo.decodeHandler.CompletionRequests[0])
		Expect(decodeSP).To(HaveKeyWithValue(reqcommon.FieldMaxTokens, BeNumerically("==", 100)))
		Expect(decodeSP).To(HaveKeyWithValue(reqcommon.FieldMinTokens, BeNumerically("==", 5)))
	})

	It("should cap prefill and drop the caps in decode when sampling_params omits them", func() {
		startProxyAndSendGenerate(`{
				"model": "Qwen/Qwen2-0.5B",
				"token_ids": [1, 2, 3, 4],
				"sampling_params": {"temperature": 0.7}
			}`, true)

		prefillSP := samplingParamsOf(testInfo.prefillHandler.CompletionRequests[0])
		Expect(prefillSP).To(HaveKeyWithValue(reqcommon.FieldMaxTokens, BeNumerically("==", 1)))
		Expect(prefillSP).ToNot(HaveKey(reqcommon.FieldMinTokens))

		decodeSP := samplingParamsOf(testInfo.decodeHandler.CompletionRequests[0])
		Expect(decodeSP).ToNot(HaveKey(reqcommon.FieldMaxTokens))
		Expect(decodeSP).ToNot(HaveKey(reqcommon.FieldMinTokens))
		Expect(decodeSP).To(HaveKeyWithValue("temperature", BeNumerically("==", 0.7)))
	})

	It("should cap prefill and drop synthesized sampling_params in decode when the request omits it", func() {
		startProxyAndSendGenerate(`{
				"model": "Qwen/Qwen2-0.5B",
				"token_ids": [1, 2, 3, 4]
			}`, true)

		prefillSP := samplingParamsOf(testInfo.prefillHandler.CompletionRequests[0])
		Expect(prefillSP).To(HaveKeyWithValue(reqcommon.FieldMaxTokens, BeNumerically("==", 1)))
		Expect(prefillSP).ToNot(HaveKey(reqcommon.FieldMinTokens))

		decodeReq := testInfo.decodeHandler.CompletionRequests[0]
		Expect(decodeReq).ToNot(HaveKey(reqcommon.FieldSamplingParams))
	})

	It("should pass through generate API request when no prefill header is set", func() {
		startProxyAndSendGenerate(`{
				"model": "Qwen/Qwen2-0.5B",
				"token_ids": [1, 2, 3, 4],
				"sampling_params": {"max_tokens": 50}
			}`, false)

		Expect(testInfo.prefillHandler.RequestCount.Load()).To(BeNumerically("==", 0))
		Expect(testInfo.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 1))
	})

	// MoRI-IO WRITE-mode regression test.
	// When --moriio-write-mode is enabled, the sidecar must populate
	// remote_host / remote_notify_port / transfer_id on the prefill request
	// (rather than leaving them nil as the standard NIXLv2 contract does) so
	// the prefill engine's MoRIIOConnector can issue RDMA Write to decode.
	// The same transfer_id must also be carried forward into the decode request
	// so the consumer side can bind notifications to the right transfer.
	It("populates MoRI-IO WRITE-mode kv_transfer_params when MoRIIOWriteMode is enabled", func() {
		// Manual setup because sidecarConnectionTestSetup does not accept
		// MoRI-IO config knobs.  Mirrors the helper exactly otherwise.
		ctx := newTestContext()
		ctx, cancelFn := context.WithCancel(ctx)
		stoppedCh := make(chan struct{})

		decodeHandler := &mock.ChatCompletionHandler{
			Connector:       constants.KVConnectorNIXLV2,
			Role:            mock.RoleDecode,
			MoRIIOWriteMode: true,
		}
		decodeBackend := httptest.NewServer(decodeHandler)
		DeferCleanup(decodeBackend.Close)

		prefillHandler := &mock.ChatCompletionHandler{
			Connector:       constants.KVConnectorNIXLV2,
			Role:            mock.RolePrefill,
			MoRIIOWriteMode: true,
		}
		prefillBackend := httptest.NewServer(prefillHandler)
		DeferCleanup(prefillBackend.Close)

		decodeURL, err := url.Parse(decodeBackend.URL)
		Expect(err).ToNot(HaveOccurred())

		cfg := Config{
			Port:                   "0",
			DecoderURL:             decodeURL,
			KVConnector:            constants.KVConnectorNIXLV2,
			MoRIIOWriteMode:        true,
			MoRIIODecodeNotifyPort: 61005,
			// r6: kv_transfer_params["remote_host"] is sourced from this
			// field (the decode pod's routable IP) instead of
			// DecoderURL.Hostname().  Set it so the assertion at
			// line 195 (remote_host == decodeURL.Hostname()) holds.
			MoRIIODecodePodIP: decodeURL.Hostname(),
		}
		proxy := NewProxy(cfg)

		By("starting the proxy")
		go func() {
			defer GinkgoRecover()
			proxy.allowlistValidator = &AllowlistValidator{enabled: false}
			err := proxy.Start(ctx)
			Expect(err).ToNot(HaveOccurred())
			stoppedCh <- struct{}{}
		}()

		<-proxy.readyCh
		proxyBaseAddr := "http://" + proxy.addr.String()

		By("sending a /v1/chat/completions request")
		body := `{
			"model": "Qwen/Qwen2-0.5B",
			"messages": [{"role": "user", "content": "Hello"}],
			"max_tokens": 50
		}`

		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, strings.NewReader(body))
		Expect(err).ToNot(HaveOccurred())
		req.Header.Add(routing.PrefillEndpointHeader, prefillBackend.URL[len("http://"):])

		rp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())
		if rp.StatusCode != 200 {
			bp, _ := io.ReadAll(rp.Body)
			Fail(string(bp))
		}

		By("verifying prefill request has WRITE-mode kv_transfer_params populated")
		Expect(prefillHandler.RequestCount.Load()).To(BeNumerically("==", 1))
		Expect(prefillHandler.CompletionRequests).To(HaveLen(1))
		prq := prefillHandler.CompletionRequests[0]

		Expect(prq).To(HaveKey(reqcommon.FieldKVTransferParams))
		kv, ok := prq[reqcommon.FieldKVTransferParams].(map[string]any)
		Expect(ok).To(BeTrue())

		// New WRITE-mode fields must be non-nil and match config / request UUID.
		Expect(kv).To(HaveKeyWithValue(reqcommon.FieldRemoteHost, decodeURL.Hostname()))
		Expect(kv).To(HaveKeyWithValue(requestFieldRemoteNotifyPort, BeNumerically("==", 61005)))
		Expect(kv).To(HaveKeyWithValue(requestFieldRemoteDPRank, BeNumerically("==", 0)))
		Expect(kv).To(HaveKey(requestFieldTransferID))
		Expect(kv[requestFieldTransferID]).ToNot(BeEmpty())

		// Pre-existing nil fields are still nil because they are populated by
		// the prefill engine's request_finished, not the sidecar.
		Expect(kv).To(HaveKeyWithValue(reqcommon.FieldDoRemoteDecode, true))
		Expect(kv).To(HaveKeyWithValue(reqcommon.FieldDoRemotePrefill, false))
		Expect(kv).To(HaveKeyWithValue(reqcommon.FieldRemoteEngineID, BeNil()))
		Expect(kv).To(HaveKeyWithValue(reqcommon.FieldRemoteBlockIDs, BeNil()))
		Expect(kv).To(HaveKeyWithValue(reqcommon.FieldRemotePort, BeNil()))

		transferID := kv[requestFieldTransferID]

		By("verifying decode request carries the same transfer_id")
		Expect(decodeHandler.RequestCount.Load()).To(BeNumerically("==", 1))
		Expect(decodeHandler.CompletionRequests).To(HaveLen(1))
		drq := decodeHandler.CompletionRequests[0]

		Expect(drq).To(HaveKey(reqcommon.FieldKVTransferParams))
		dkv, ok := drq[reqcommon.FieldKVTransferParams].(map[string]any)
		Expect(ok).To(BeTrue())
		Expect(dkv).To(HaveKey(requestFieldTransferID))
		Expect(dkv[requestFieldTransferID]).To(Equal(transferID))

		cancelFn()
		<-stoppedCh
	})

	// MoRI-IO Wide-EP DP-rank pinning and multi-pod fan-out coverage for the
	// 1P1D DP=8 and 2P2D DP=16 topologies, plus the flags-off legacy path.
	//
	// These tests use mocks and build Config directly - they don't need the
	// MoRIIOFeatureEnabled gate since they bypass Options.Complete().

	// 1P1D DP=8, concurrent dispatch: both requests pinned to one DP rank, decode
	// flips do_remote_prefill, remote_dp_size carries the DP world size.
	It("parallel-dispatch 1P1D DP=8 pins both requests to one DP rank and emits remote_dp_size", func() {
		env := startMoRIProxy(func(c *Config) {
			c.MoRIIOParallelDispatch = true
			c.MoRIIODPSize = 8
		})
		env.send()

		Expect(env.prefillHandler.RequestCount.Load()).To(BeNumerically("==", 1))
		Expect(env.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 1))

		By("prefill request carries WRITE-mode + Wide-EP fields")
		pkv := kvParams(env.prefillHandler, 0)
		Expect(pkv).To(HaveKeyWithValue(reqcommon.FieldDoRemoteDecode, true))
		Expect(pkv).To(HaveKeyWithValue(reqcommon.FieldDoRemotePrefill, false))
		Expect(pkv).To(HaveKeyWithValue(reqcommon.FieldRemoteHost, env.decodePodIP))
		Expect(pkv).To(HaveKeyWithValue("remote_dp_size", BeNumerically("==", 8)))
		Expect(pkv).To(HaveKeyWithValue(requestFieldRemoteDPRankOverride, true))
		// Single-pod: the multi-pod fan-out keys must be omitted entirely.
		Expect(pkv).ToNot(HaveKey("remote_hosts"))
		Expect(pkv).ToNot(HaveKey("remote_dp_size_local"))
		pRank, ok := pkv[requestFieldRemoteDPRank].(float64)
		Expect(ok).To(BeTrue())
		Expect(pRank).To(And(BeNumerically(">=", 0), BeNumerically("<", 8)))

		By("decode request flips do_remote_prefill and reuses the same rank + transfer_id")
		dkv := kvParams(env.decodeHandler, 0)
		Expect(dkv).To(HaveKeyWithValue(reqcommon.FieldDoRemotePrefill, true))
		Expect(dkv).To(HaveKeyWithValue(reqcommon.FieldDoRemoteDecode, false))
		Expect(dkv).To(HaveKeyWithValue("remote_dp_size", BeNumerically("==", 8)))
		Expect(dkv[requestFieldRemoteDPRank]).To(Equal(pRank))
		Expect(dkv[requestFieldTransferID]).To(Equal(pkv[requestFieldTransferID]))
		Expect(dkv[requestFieldTransferID]).ToNot(BeEmpty())

		By("decode remote_request_id matches its request ID header")
		requestID := env.decodeHandler.GetCompletionHeaders()[0].Get(reqcommon.RequestIDHeaderKey)
		Expect(requestID).ToNot(BeEmpty())
		Expect(dkv).To(HaveKeyWithValue("remote_request_id", requestID))

		By("both HTTP requests share the same X-Data-Parallel-Rank header")
		ph := dpRankHeader(env.prefillHandler, 0)
		Expect(ph).To(Equal(strconv.Itoa(int(pRank))))
		Expect(dpRankHeader(env.decodeHandler, 0)).To(Equal(ph))
	})

	// 2P2D DP=16: the prefill request gets all decode hosts; the decode request
	// gets the one prefill pod it was scheduled to.
	It("parallel-dispatch 2P2D DP=EP=16 keeps the rank pod-local and pairs pods by host", func() {
		prefillHosts := []string{testPrefillHostIP1, testPrefillHostIP2}
		decodeHosts := []string{testDecodeHostIP, testDecodeHostIP2}
		env := startMoRIProxy(func(c *Config) {
			c.MoRIIOParallelDispatch = true
			c.MoRIIODPSize = 16
			c.MoRIIODPSizeLocal = 8
			c.MoRIIORemoteHosts = prefillHosts
			c.MoRIIODecodeHosts = decodeHosts
		})
		env.send()

		Expect(env.prefillHandler.RequestCount.Load()).To(BeNumerically("==", 1))
		Expect(env.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 1))

		By("prefill request carries the whole DECODE-side host list")
		pkv := kvParams(env.prefillHandler, 0)
		Expect(pkv["remote_hosts"]).To(Equal([]any{testDecodeHostIP, testDecodeHostIP2}))
		Expect(pkv).To(HaveKeyWithValue("remote_dp_size_local", BeNumerically("==", 8)))
		Expect(pkv).To(HaveKeyWithValue("remote_dp_size", BeNumerically("==", 16)))

		By("decode request carries only the prefill pod it was sent to")
		dkv := kvParams(env.decodeHandler, 0)
		Expect(dkv["remote_hosts"]).To(Equal([]any{dkv[reqcommon.FieldRemoteHost]}))
		Expect(dkv).To(HaveKeyWithValue("remote_dp_size_local", BeNumerically("==", 8)))
		Expect(dkv).To(HaveKeyWithValue("remote_dp_size", BeNumerically("==", 8)))
		Expect(dkv).To(HaveKeyWithValue(reqcommon.FieldDoRemotePrefill, true))
		Expect(dkv).To(HaveKeyWithValue("is_request_leader", true))

		By("both requests share one pinned DP rank in [0, dp_size_local)")
		Expect(dpRankHeader(env.prefillHandler, 0)).To(Equal(dpRankHeader(env.decodeHandler, 0)))
		pRank, ok := pkv[requestFieldRemoteDPRank].(float64)
		Expect(ok).To(BeTrue())
		Expect(pRank).To(And(BeNumerically(">=", 0), BeNumerically("<", 8)))
		Expect(dkv[requestFieldRemoteDPRank]).To(Equal(pRank))
	})

	// The concurrent-dispatch path stages its own prefill body rather than going
	// through the serial path's token-limit handling, so it caps min_tokens too.
	It("concurrent WRITE-mode dispatch caps min_tokens in prefill and restores it in decode", func() {
		env := startMoRIProxy(func(c *Config) {
			c.MoRIIOParallelDispatch = true
		})
		env.sendTo(reqcommon.PathChatCompletions, `{
				"model": "Qwen/Qwen2-0.5B",
				"messages": [
				  {"role": "user", "content": "Hello"}
				],
				"max_tokens": 100,
				"min_tokens": 5
			}`)

		prefillReq := env.prefillHandler.GetCompletionRequests()[0]
		Expect(prefillReq).To(HaveKeyWithValue(reqcommon.FieldMaxTokens, BeNumerically("==", 1)))
		Expect(prefillReq).ToNot(HaveKey(reqcommon.FieldMinTokens))

		decodeReq := env.decodeHandler.GetCompletionRequests()[0]
		Expect(decodeReq).To(HaveKeyWithValue(reqcommon.FieldMaxTokens, BeNumerically("==", 100)))
		Expect(decodeReq).To(HaveKeyWithValue(reqcommon.FieldMinTokens, BeNumerically("==", 5)))
	})

	// The same path on a non-chat API: concurrent dispatch stages its own prefill
	// body, so it caps the fields the client's API defines on its own rather than
	// through the serial path.
	It("concurrent WRITE-mode dispatch caps the generate API inside sampling_params", func() {
		env := startMoRIProxy(func(c *Config) {
			c.MoRIIOParallelDispatch = true
		})
		env.sendTo(reqcommon.PathVLLMGenerate, generateRequestBodyWithTokenLimits)

		expectGenerateRequestTokenLimitsOn(env.prefillHandler, env.decodeHandler)
	})

	// 1P1D DP=8, serial dispatch: the prefill request sets the DP-rank header and
	// the decode request's kv_transfer_params are backfilled with the same rank.
	It("serial WRITE-mode DP=8 pins prefill and decode HTTP requests to the same DP rank", func() {
		env := startMoRIProxy(func(c *Config) {
			c.MoRIIODPSize = 8 // ParallelDispatch stays false -> strictly-serial path
		})
		env.send()

		pkv := kvParams(env.prefillHandler, 0)
		Expect(pkv).To(HaveKeyWithValue(requestFieldRemoteDPRankOverride, true))
		pRank, ok := pkv[requestFieldRemoteDPRank].(float64)
		Expect(ok).To(BeTrue())
		Expect(pRank).To(And(BeNumerically(">=", 0), BeNumerically("<", 8)))

		ph := dpRankHeader(env.prefillHandler, 0)
		Expect(ph).To(Equal(strconv.Itoa(int(pRank))))
		Expect(dpRankHeader(env.decodeHandler, 0)).To(Equal(ph))

		By("decode kv_transfer_params (from prefill response) is backfilled with the same rank")
		dkv := kvParams(env.decodeHandler, 0)
		Expect(dkv[requestFieldRemoteDPRank]).To(Equal(pRank))
		Expect(dkv).To(HaveKeyWithValue(requestFieldRemoteDPRankOverride, true))
		Expect(dkv).To(HaveKeyWithValue("is_request_leader", true))
	})

	DescribeTable("serial WRITE-mode 2P2D routes notify to the selected prefill pod",
		func(prefillPod, decodePod int, returnedRank any) {
			env := startMoRIProxy(func(c *Config) {
				c.MoRIIODPSize = 16
				c.MoRIIODPSizeLocal = 8
				c.MoRIIORemoteHosts = []string{testPrefillHostIP1, testPrefillHostIP2}
				c.MoRIIODecodeHosts = []string{testDecodeHostIP, testDecodeHostIP2}
				c.MoRIIORemoteHosts[prefillPod] = testLoopbackIP
				c.MoRIIODecodeHosts[decodePod] = testLoopbackIP
			})
			env.proxy.nixlRequestIDFn = func() (string, error) {
				return testMoRIRequestID, nil
			}
			responseKV := map[string]any{
				reqcommon.FieldDoRemotePrefill:   true,
				reqcommon.FieldDoRemoteDecode:    false,
				reqcommon.FieldRemoteBlockIDs:    []int{1, 2, 3},
				reqcommon.FieldRemoteEngineID:    "prefill-engine",
				reqcommon.FieldRemoteHost:        testLoopbackIP,
				requestFieldRemoteHandshakePort:  6302,
				requestFieldRemoteNotifyPort:     61006,
				requestFieldRemoteDPRankOverride: true,
				requestFieldTransferID:           "tx" + testMoRIRequestID,
				"remote_dp_size":                 16,
				"remote_dp_size_local":           8,
				"tp_size":                        1,
			}
			if returnedRank != nil {
				responseKV[requestFieldRemoteDPRank] = returnedRank
			}
			response, err := json.Marshal(map[string]any{
				reqcommon.FieldKVTransferParams: responseKV,
				"usage":                         map[string]any{"prompt_tokens_details": nil},
			})
			Expect(err).ToNot(HaveOccurred())
			env.prefillHandler.RawResponse = string(response)
			env.send()

			prefillRank, err := strconv.Atoi(dpRankHeader(env.prefillHandler, 0))
			Expect(err).ToNot(HaveOccurred())
			decodeRank, err := strconv.Atoi(dpRankHeader(env.decodeHandler, 0))
			Expect(err).ToNot(HaveOccurred())

			Expect(env.prefillHandler.GetCompletionHeaders()[0].Values(reqcommon.RequestIDHeaderKey)).To(Equal([]string{testMoRIRequestID}))
			Expect(env.decodeHandler.GetCompletionHeaders()[0].Values(reqcommon.RequestIDHeaderKey)).To(Equal([]string{testMoRIRequestID}))
			requestID := env.prefillHandler.GetCompletionHeaders()[0].Get(reqcommon.RequestIDHeaderKey)
			expectedGlobalRank, expectedLocalRank := pickDPRanks(requestID, 16, 8)
			Expect(expectedGlobalRank).To(Equal(15))
			Expect(expectedLocalRank).To(Equal(7))
			expectedDecodeRank := prefillPod*8 + expectedLocalRank
			if rank, ok := returnedRank.(int); ok && rank >= 0 && rank < 16 {
				expectedDecodeRank = rank
			}
			Expect(prefillRank).To(Equal(expectedLocalRank))
			Expect(decodeRank).To(Equal(expectedDecodeRank % 8))

			Expect(kvParams(env.prefillHandler, 0)).To(HaveKeyWithValue(
				requestFieldRemoteDPRank, BeNumerically("==", expectedGlobalRank)))
			dkv := kvParams(env.decodeHandler, 0)
			decodeBodyRank, ok := dkv[requestFieldRemoteDPRank].(float64)
			Expect(ok).To(BeTrue())
			Expect(decodeBodyRank).To(BeNumerically("==", expectedDecodeRank))
			Expect(dkv).To(HaveKeyWithValue(requestFieldRemoteDPRankOverride, true))
			Expect(dkv).To(HaveKeyWithValue(requestFieldRemoteNotifyPort, BeNumerically("==", 61006)))
			Expect(dkv).To(HaveKeyWithValue("remote_dp_size", BeNumerically("==", 16)))
			Expect(dkv).To(HaveKeyWithValue("remote_dp_size_local", BeNumerically("==", 8)))

			hosts, ok := dkv["remote_hosts"].([]any)
			Expect(ok).To(BeTrue())
			Expect(hosts).To(HaveLen(2))
			Expect(hosts[int(decodeBodyRank)/8]).To(Equal(testLoopbackIP))

			// vLLM gives the leader flag priority over its global-rank match.
			shouldNotify := decodePod*8+decodeRank == int(decodeBodyRank)
			if leader, present := dkv["is_request_leader"].(bool); present {
				shouldNotify = leader
			}
			Expect(shouldNotify).To(BeTrue())
			Expect(dkv).To(HaveKeyWithValue("is_request_leader", true))
		},
		Entry("P0/D0 with returned rank 7", 0, 0, 7),
		Entry("P0/D1 with returned rank 7", 0, 1, 7),
		Entry("P1/D0 with returned rank 15", 1, 0, 15),
		Entry("P1/D1 with returned rank 15", 1, 1, 15),
		Entry("P0/D1 with returned local rank 5", 0, 1, 5),
		Entry("P1/D0 with returned local rank 5", 1, 0, 13),
		Entry("P0/D0 with an omitted rank", 0, 0, nil),
		Entry("P0/D1 with an omitted rank", 0, 1, nil),
		Entry("P1/D0 with an omitted rank", 1, 0, nil),
		Entry("P1/D1 with an omitted rank", 1, 1, nil),
		Entry("P0/D1 with a non-numeric rank", 0, 1, "invalid"),
		Entry("P0/D1 with an out-of-range rank", 0, 1, 16),
		Entry("P0/D1 with a fractional rank", 0, 1, 7.5),
	)

	DescribeTable("serial WRITE-mode 2P2D maps a DNS prefill endpoint to its pod rank",
		func(seedDNS bool) {
			env := startMoRIProxy(func(c *Config) {
				c.MoRIIODPSize = 16
				c.MoRIIODPSizeLocal = 8
				c.MoRIIORemoteHosts = []string{testLoopbackIP, testPrefillHostIP2}
				if seedDNS {
					c.MoRIIORemoteHostSpecs = []string{testLocalHostname, testPrefillHostIP2}
				}
			})
			env.proxy.nixlRequestIDFn = func() (string, error) {
				return testMoRIRequestID, nil
			}
			prefillURL, err := url.Parse(env.prefillBackend.URL)
			Expect(err).ToNot(HaveOccurred())
			req, err := http.NewRequest(http.MethodPost, env.baseAddr+reqcommon.PathChatCompletions,
				strings.NewReader(chatCompletionsRequestBody))
			Expect(err).ToNot(HaveOccurred())
			req.Header.Set(routing.PrefillEndpointHeader, net.JoinHostPort(testLocalHostname, prefillURL.Port()))
			client := &http.Client{Timeout: 5 * time.Second}
			rp, err := client.Do(req)
			Expect(err).ToNot(HaveOccurred())
			defer rp.Body.Close()
			response, err := io.ReadAll(rp.Body)
			Expect(err).ToNot(HaveOccurred())
			Expect(rp.StatusCode).To(Equal(http.StatusOK), string(response))

			requestID := env.prefillHandler.GetCompletionHeaders()[0].Get(reqcommon.RequestIDHeaderKey)
			Expect(pickDPRank(requestID, 16)).To(Equal(15))
			Expect(dpRankHeader(env.prefillHandler, 0)).To(Equal("7"))
			Expect(dpRankHeader(env.decodeHandler, 0)).To(Equal("7"))
			dkv := kvParams(env.decodeHandler, 0)
			Expect(dkv).To(HaveKeyWithValue(requestFieldRemoteDPRank, BeNumerically("==", 7)))
			Expect(dkv).To(HaveKeyWithValue(requestFieldRemoteDPRankOverride, true))
			Expect(dkv).To(HaveKeyWithValue("is_request_leader", true))
			Expect(dkv["remote_hosts"]).To(Equal([]any{testLoopbackIP, testPrefillHostIP2}))
		},
		Entry("with a cold DNS lookup", false),
		Entry("with a startup DNS mapping", true),
	)

	It("serial WRITE-mode 2P2D rejects fallback routing to an unknown prefill pod", func() {
		env := startMoRIProxy(func(c *Config) {
			c.MoRIIODPSize = 16
			c.MoRIIODPSizeLocal = 8
			c.MoRIIORemoteHosts = []string{testPrefillHostIP1, testPrefillHostIP2}
		})
		req, err := http.NewRequest(http.MethodPost, env.baseAddr+reqcommon.PathChatCompletions,
			strings.NewReader(chatCompletionsRequestBody))
		Expect(err).ToNot(HaveOccurred())
		req.Header.Set(routing.PrefillEndpointHeader, env.prefillBackend.URL[len("http://"):])
		client := &http.Client{Timeout: 5 * time.Second}
		rp, err := client.Do(req)
		Expect(err).ToNot(HaveOccurred())
		defer rp.Body.Close()
		response, err := io.ReadAll(rp.Body)
		Expect(err).ToNot(HaveOccurred())
		Expect(rp.StatusCode).To(Equal(http.StatusBadGateway), string(response))
		Expect(string(response)).To(ContainSubstring("internal error"))
		Expect(env.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 0))
	})

	It("serial READ-mode 2P2D uses a pod-local prefill header without changing decode metadata", func() {
		env := startMoRIProxy(func(c *Config) {
			c.MoRIIOWriteMode = false
			c.MoRIIODPSize = 16
			c.MoRIIODPSizeLocal = 8
		})
		env.prefillHandler.MoRIIOWriteMode = false
		env.proxy.nixlRequestIDFn = func() (string, error) {
			return testMoRIRequestID, nil
		}
		env.send()

		Expect(dpRankHeader(env.prefillHandler, 0)).To(Equal("7"))
		Expect(dpRankHeader(env.decodeHandler, 0)).To(BeEmpty())
		dkv := kvParams(env.decodeHandler, 0)
		Expect(dkv).ToNot(HaveKey(requestFieldRemoteDPRank))
		Expect(dkv).ToNot(HaveKey(requestFieldRemoteDPRankOverride))
		Expect(dkv).ToNot(HaveKey("is_request_leader"))
		Expect(dkv).To(HaveKeyWithValue(reqcommon.FieldRemoteHost, "ahost"))
		Expect(dkv).To(HaveKeyWithValue(reqcommon.FieldRemotePort, BeNumerically("==", 4032)))
	})

	// Flags-off path: the sidecar must produce the legacy NIXLv2 wire shape
	// (remote_host nil, no transfer_id / remote_dp_size) with no DP-rank header.
	It("keeps the legacy NIXLv2 wire shape and omits the DP-rank header when MoRI flags are off", func() {
		proxyBaseAddr := startProxy()
		sendChatCompletionsRequest(proxyBaseAddr)

		pkv, ok := testInfo.prefillHandler.CompletionRequests[0][reqcommon.FieldKVTransferParams].(map[string]any)
		Expect(ok).To(BeTrue())
		Expect(pkv).To(HaveKeyWithValue(reqcommon.FieldRemoteHost, BeNil()))
		Expect(pkv).ToNot(HaveKey(requestFieldTransferID))
		Expect(pkv).ToNot(HaveKey("remote_dp_size"))
		Expect(pkv).ToNot(HaveKey("remote_hosts"))

		Expect(testInfo.prefillHandler.GetCompletionHeaders()[0].Get(routing.DataParallelRankHeader)).To(BeEmpty())
		Expect(testInfo.decodeHandler.GetCompletionHeaders()[0].Get(routing.DataParallelRankHeader)).To(BeEmpty())
	})

	// Standard READ-mode parity: DP-rank propagation is a MoRI-IO WRITE-mode
	// concern. With WRITE mode off, neither the decode body's remote_dp_rank /
	// remote_dp_rank_override nor the x-data-parallel-rank header may be injected,
	// even when a DP size > 1 is configured.
	It("omits DP-rank body fields and header in standard NIXLv2 mode even with DP size set", func() {
		testInfo.proxy.config.MoRIIODPSize = 8
		proxyBaseAddr := startProxy()
		sendChatCompletionsRequest(proxyBaseAddr)

		dkv, _ := testInfo.decodeHandler.CompletionRequests[0][reqcommon.FieldKVTransferParams].(map[string]any)
		Expect(dkv).ToNot(HaveKey(requestFieldRemoteDPRank))
		Expect(dkv).ToNot(HaveKey(requestFieldRemoteDPRankOverride))

		Expect(testInfo.decodeHandler.GetCompletionHeaders()[0].Get(routing.DataParallelRankHeader)).To(BeEmpty())
	})

	sendWithRankHeaders := func(proxyBaseAddr string, headers map[string]string) {
		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, bytes.NewReader([]byte(chatCompletionsRequestBody)))
		Expect(err).ToNot(HaveOccurred())
		req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])
		for name, value := range headers {
			req.Header.Set(name, value)
		}

		rp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())
		defer rp.Body.Close()
		responseBody, err := io.ReadAll(rp.Body)
		Expect(err).ToNot(HaveOccurred())
		Expect(rp.StatusCode).To(Equal(http.StatusOK), string(responseBody))
	}

	It("sends the EPP's prefill rank to the prefill worker and keeps the decode rank for decode", func() {
		proxyBaseAddr := startProxy()
		sendWithRankHeaders(proxyBaseAddr, map[string]string{
			routing.DataParallelRankHeader:        "0",
			routing.PrefillDataParallelRankHeader: "1",
		})

		prefillHeaders := testInfo.prefillHandler.GetCompletionHeaders()[0]
		Expect(prefillHeaders.Get(routing.DataParallelRankHeader)).To(Equal("1"))
		Expect(prefillHeaders.Get(routing.PrefillDataParallelRankHeader)).To(BeEmpty())
		decodeHeaders := testInfo.decodeHandler.GetCompletionHeaders()[0]
		Expect(decodeHeaders.Get(routing.DataParallelRankHeader)).To(Equal("0"))
		Expect(decodeHeaders.Get(routing.PrefillDataParallelRankHeader)).To(BeEmpty())
	})

	It("does not send the decode rank to the prefill worker when the EPP sent none", func() {
		proxyBaseAddr := startProxy()
		sendWithRankHeaders(proxyBaseAddr, map[string]string{
			routing.DataParallelRankHeader:        "1",
			routing.PrefillDataParallelRankHeader: routing.NoDataParallelRank,
		})

		Expect(testInfo.prefillHandler.GetCompletionHeaders()[0].Get(routing.DataParallelRankHeader)).To(BeEmpty())
		Expect(testInfo.decodeHandler.GetCompletionHeaders()[0].Get(routing.DataParallelRankHeader)).To(Equal("1"))
	})

	It("preserves a gateway-pinned rank on both legs when neither pool uses rank endpoints", func() {
		proxyBaseAddr := startProxy()
		sendWithRankHeaders(proxyBaseAddr, map[string]string{routing.DataParallelRankHeader: "3"})

		Expect(testInfo.prefillHandler.GetCompletionHeaders()[0].Get(routing.DataParallelRankHeader)).To(Equal("3"))
		Expect(testInfo.decodeHandler.GetCompletionHeaders()[0].Get(routing.DataParallelRankHeader)).To(Equal("3"))
	})

	It("ignores a prefill rank that is not a non-negative integer", func() {
		proxyBaseAddr := startProxy()
		for i, invalid := range []string{"one", "-1"} {
			sendWithRankHeaders(proxyBaseAddr, map[string]string{
				routing.DataParallelRankHeader:        "2",
				routing.PrefillDataParallelRankHeader: invalid,
			})

			prefillHeaders := testInfo.prefillHandler.GetCompletionHeaders()[i]
			Expect(prefillHeaders.Get(routing.DataParallelRankHeader)).To(Equal("2"))
			Expect(prefillHeaders.Get(routing.PrefillDataParallelRankHeader)).To(BeEmpty())
		}
	})

	// A valid inbound x-request-id is the sidecar's ID. The generator is set to
	// a different value so that ignoring the inbound header fails the test.
	It("reuses a valid inbound x-request-id as the serial NIXLv2 request ID", func() {
		env := startMoRIProxy(nil)
		env.proxy.nixlRequestIDFn = func() (string, error) {
			return testMoRIRequestID, nil
		}
		env.sendWithRequestID(reqcommon.PathChatCompletions, chatCompletionsRequestBody, testInboundRequestID)

		Expect(env.prefillHandler.GetCompletionHeaders()[0].Values(reqcommon.RequestIDHeaderKey)).To(Equal([]string{testInboundRequestID}))
		Expect(env.decodeHandler.GetCompletionHeaders()[0].Values(reqcommon.RequestIDHeaderKey)).To(Equal([]string{testInboundRequestID}))
		// transfer_id stays sidecar-generated so a reused inbound ID cannot collide.
		Expect(kvParams(env.prefillHandler, 0)).To(HaveKeyWithValue(requestFieldTransferID, "tx"+testMoRIRequestID))
	})

	It("generates the serial NIXLv2 request ID when the inbound x-request-id is invalid", func() {
		env := startMoRIProxy(nil)
		env.proxy.nixlRequestIDFn = func() (string, error) {
			return testMoRIRequestID, nil
		}
		env.sendWithRequestID(reqcommon.PathChatCompletions, chatCompletionsRequestBody, "not valid!")

		Expect(env.prefillHandler.GetCompletionHeaders()[0].Values(reqcommon.RequestIDHeaderKey)).To(Equal([]string{testMoRIRequestID}))
		Expect(env.decodeHandler.GetCompletionHeaders()[0].Values(reqcommon.RequestIDHeaderKey)).To(Equal([]string{testMoRIRequestID}))
	})

	It("reuses a valid inbound x-request-id in MoRI-IO parallel dispatch", func() {
		env := startMoRIProxy(func(c *Config) {
			c.MoRIIOParallelDispatch = true
		})
		env.proxy.nixlRequestIDFn = func() (string, error) {
			return testMoRIRequestID, nil
		}
		env.sendWithRequestID(reqcommon.PathChatCompletions, chatCompletionsRequestBody, testInboundRequestID)

		Expect(env.prefillHandler.GetCompletionHeaders()[0].Values(reqcommon.RequestIDHeaderKey)).To(Equal([]string{testInboundRequestID}))
		Expect(env.decodeHandler.GetCompletionHeaders()[0].Values(reqcommon.RequestIDHeaderKey)).To(Equal([]string{testInboundRequestID}))
		Expect(kvParams(env.decodeHandler, 0)).To(HaveKeyWithValue("remote_request_id", testInboundRequestID))
		Expect(kvParams(env.prefillHandler, 0)).To(HaveKeyWithValue(requestFieldTransferID, "tx"+testMoRIRequestID))
		Expect(kvParams(env.decodeHandler, 0)).To(HaveKeyWithValue(requestFieldTransferID, "tx"+testMoRIRequestID))
	})

	It("gives requests that share an inbound x-request-id distinct MoRI-IO transfer_ids", func() {
		env := startMoRIProxy(func(c *Config) {
			c.MoRIIOParallelDispatch = true
		})
		env.sendWithRequestID(reqcommon.PathChatCompletions, chatCompletionsRequestBody, testInboundRequestID)
		env.sendWithRequestID(reqcommon.PathChatCompletions, chatCompletionsRequestBody, testInboundRequestID)

		Expect(env.prefillHandler.GetCompletionHeaders()[1].Values(reqcommon.RequestIDHeaderKey)).To(Equal([]string{testInboundRequestID}))
		first := kvParams(env.prefillHandler, 0)[requestFieldTransferID]
		second := kvParams(env.prefillHandler, 1)[requestFieldTransferID]
		Expect(first).To(HavePrefix("tx"))
		Expect(second).To(HavePrefix("tx"))
		Expect(first).ToNot(Equal("tx" + testInboundRequestID))
		Expect(second).ToNot(Equal(first))
		Expect(kvParams(env.decodeHandler, 1)).To(HaveKeyWithValue(requestFieldTransferID, second))
	})

	It("sets one transfer_id on the prefill and decode requests in NIXL push mode", func() {
		testInfo.proxy.config.NIXLPushMode = true
		proxyBaseAddr := startProxy()
		sendChatCompletionsRequest(proxyBaseAddr)

		transferID, ok := kvParams(testInfo.prefillHandler, 0)[requestFieldTransferID].(string)
		Expect(ok).To(BeTrue())
		Expect(transferID).To(MatchRegexp(`^xfer-[0-9a-f-]{36}$`))

		By("forwarding the prefill response's kv_transfer_params to decode with the transfer_id added")
		prefillResponseKV, ok := testInfo.prefillHandler.CompletionResponses[0][reqcommon.FieldKVTransferParams].(map[string]any)
		Expect(ok).To(BeTrue())
		want := maps.Clone(prefillResponseKV)
		want[requestFieldTransferID] = transferID
		Expect(kvParams(testInfo.decodeHandler, 0)).To(Equal(want))
	})

	It("gives each prefill attempt its own transfer_id in NIXL push mode and sends decode the successful one", func() {
		testInfo.proxy.config.NIXLPushMode = true
		testInfo.proxy.config.PrefillMaxRetries = 2
		testInfo.proxy.config.PrefillRetryBackoff = time.Millisecond
		testInfo.prefillHandler.FailForFirstN = 2
		testInfo.prefillHandler.FailStatusCode = http.StatusServiceUnavailable

		// The mock rejects a failing attempt before reading its body, so the
		// transfer_id of every attempt is recorded in front of it.
		transferIDs := make(chan string, 3)
		testInfo.prefillBackend = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, _ := io.ReadAll(r.Body)
			var request map[string]any
			_ = json.Unmarshal(body, &request)
			kv, _ := request[reqcommon.FieldKVTransferParams].(map[string]any)
			transferID, _ := kv[requestFieldTransferID].(string)
			transferIDs <- transferID
			r.Body = io.NopCloser(bytes.NewReader(body))
			testInfo.prefillHandler.ServeHTTP(w, r)
		}))
		DeferCleanup(testInfo.prefillBackend.Close)

		proxyBaseAddr := startProxy()
		sendChatCompletionsRequest(proxyBaseAddr)

		Expect(transferIDs).To(HaveLen(3))
		seen := map[string]bool{}
		var last string
		for range 3 {
			last = <-transferIDs
			Expect(last).To(HavePrefix("xfer-"))
			seen[last] = true
		}
		Expect(seen).To(HaveLen(3))

		By("sending decode the transfer_id of the attempt that succeeded")
		Expect(kvParams(testInfo.decodeHandler, 0)).To(HaveKeyWithValue(requestFieldTransferID, last))
	})

	// pushPrefillAnswer returns a prefill answer shaped like one from vLLM's
	// NixlPushConnector with transferMode as its transfer_mode. An empty
	// transferMode leaves the field out.
	pushPrefillAnswer := func(transferMode string) string {
		kv := map[string]any{
			reqcommon.FieldDoRemotePrefill: true,
			reqcommon.FieldDoRemoteDecode:  false,
			reqcommon.FieldRemoteBlockIDs:  []int{1, 2, 3},
			reqcommon.FieldRemoteEngineID:  "prefill-engine",
			"remote_request_id":            "cmpl-prefill",
			reqcommon.FieldRemoteHost:      testPrefillHostIP1,
			reqcommon.FieldRemotePort:      5600,
			requestFieldTPSize:             2,
			requestFieldPPSize:             1,
			"remote_num_tokens":            64,
		}
		if transferMode != "" {
			kv[requestFieldTransferMode] = transferMode
		}
		answer, err := json.Marshal(map[string]any{reqcommon.FieldKVTransferParams: kv})
		Expect(err).ToNot(HaveOccurred())
		return string(answer)
	}

	It("caches the prefill endpoint's identity from a NIXL push answer without changing the decode request", func() {
		testInfo.proxy.config.NIXLPushMode = true
		testInfo.prefillHandler.RawResponse = pushPrefillAnswer(nixlTransferModePush)
		proxyBaseAddr := startProxy()
		sendChatCompletionsRequest(proxyBaseAddr)

		identity, ok := testInfo.proxy.nixlPushIdentities.get(testInfo.prefillBackend.URL[len("http://"):])
		Expect(ok).To(BeTrue())
		Expect(identity).To(Equal(nixlPushIdentity{
			engineID: "prefill-engine",
			host:     testPrefillHostIP1,
			port:     5600,
			tpSize:   2,
			ppSize:   1,
		}))

		By("forwarding the prefill answer's kv_transfer_params to decode with only the transfer_id added")
		prefillResponseKV, ok := testInfo.prefillHandler.CompletionResponses[0][reqcommon.FieldKVTransferParams].(map[string]any)
		Expect(ok).To(BeTrue())
		want := maps.Clone(prefillResponseKV)
		want[requestFieldTransferID] = kvParams(testInfo.prefillHandler, 0)[requestFieldTransferID]
		Expect(kvParams(testInfo.decodeHandler, 0)).To(Equal(want))
	})

	DescribeTable("does not cache a NIXL push identity",
		func(pushMode bool, transferMode string) {
			testInfo.proxy.config.NIXLPushMode = pushMode
			testInfo.prefillHandler.RawResponse = pushPrefillAnswer(transferMode)
			proxyBaseAddr := startProxy()
			sendChatCompletionsRequest(proxyBaseAddr)

			_, ok := testInfo.proxy.nixlPushIdentities.get(testInfo.prefillBackend.URL[len("http://"):])
			Expect(ok).To(BeFalse())
		},
		Entry("from a prefill answer without transfer_mode", true, ""),
		Entry("from a prefill answer in pull mode", true, "pull"),
		Entry("when NIXL push mode is off", false, nixlTransferModePush),
	)

	// serialPushDecodeKV returns the kv_transfer_params the serial path sends
	// the i-th decode request: the i-th prefill answer's, plus the transfer_id of
	// the i-th prefill request.
	serialPushDecodeKV := func(i int) map[string]any {
		GinkgoHelper()
		answerKV, ok := testInfo.prefillHandler.CompletionResponses[i][reqcommon.FieldKVTransferParams].(map[string]any)
		Expect(ok).To(BeTrue())
		want := maps.Clone(answerKV)
		want[requestFieldTransferID] = kvParams(testInfo.prefillHandler, i)[requestFieldTransferID]
		return want
	}

	It("sends a NIXL push request serially on a cache miss and the next one to that prefill endpoint in parallel", func() {
		testInfo.proxy.config.NIXLPushMode = true
		testInfo.prefillHandler.RawResponse = pushPrefillAnswer(nixlTransferModePush)
		proxyBaseAddr := startProxy()

		sendChatCompletionsRequest(proxyBaseAddr)
		Expect(kvParams(testInfo.decodeHandler, 0)).To(Equal(serialPushDecodeKV(0)))

		sendChatCompletionsRequest(proxyBaseAddr)
		decodeKV := kvParams(testInfo.decodeHandler, 1)
		Expect(decodeKV).ToNot(HaveKey(reqcommon.FieldRemoteBlockIDs))
		Expect(decodeKV).To(HaveKeyWithValue(reqcommon.FieldRemoteRequestID,
			testInfo.decodeHandler.GetCompletionHeaders()[1].Get(reqcommon.RequestIDHeaderKey)))

		By("sending prefill the request of the serial path apart from the transfer_id")
		prefillRequests := testInfo.prefillHandler.GetCompletionRequests()
		for _, request := range prefillRequests {
			delete(request[reqcommon.FieldKVTransferParams].(map[string]any), requestFieldTransferID)
		}
		Expect(prefillRequests[1]).To(Equal(prefillRequests[0]))
	})

	// The parallel dispatch sends decode straight to the decoder, as in MoRI-IO
	// WRITE mode, so chunked decode applies on the serial path only.
	It("sends a NIXL push request with chunked decode in parallel and decode as one request on a cache hit", func() {
		testInfo.proxy.config.NIXLPushMode = true
		// Below the request's max_tokens, so the serial path splits decode.
		testInfo.proxy.config.DecodeChunkSize = 5
		testInfo.prefillHandler.RawResponse = pushPrefillAnswer(nixlTransferModePush)
		var answer map[string]any
		Expect(json.Unmarshal([]byte(testInfo.prefillHandler.RawResponse), &answer)).To(Succeed())
		identity, ok := extractNIXLPushIdentity(answer[reqcommon.FieldKVTransferParams])
		Expect(ok).To(BeTrue())
		testInfo.proxy.nixlPushIdentities.put(testInfo.prefillBackend.URL[len("http://"):], identity)
		proxyBaseAddr := startProxy()

		sendChatCompletionsRequest(proxyBaseAddr)

		Expect(testInfo.decodeHandler.GetCompletionRequests()).To(HaveLen(1))
		Expect(kvParams(testInfo.decodeHandler, 0)).ToNot(HaveKey(reqcommon.FieldRemoteBlockIDs))
	})
})

// moriProxyEnv bundles a running MoRI-IO proxy with its mock prefill/decode
// backends for the Wide-EP integration tests.
type moriProxyEnv struct {
	proxy          *Server
	prefillHandler *mock.ChatCompletionHandler
	decodeHandler  *mock.ChatCompletionHandler
	prefillBackend *httptest.Server
	decodeBackend  *httptest.Server
	baseAddr       string
	decodePodIP    string
}

// startMoRIProxy spins up prefill + decode mock backends and a proxy whose
// Config is seeded with MoRI-IO WRITE-mode defaults, then customised by mutate.
// Both mock backends run with MoRIIOWriteMode so the prefill-side validation
// tolerates the populated remote_host / transfer_id fields.  Cleanup is
// registered via DeferCleanup, so callers just invoke this from within an It.
func startMoRIProxy(mutate func(cfg *Config)) *moriProxyEnv {
	ctx, cancelFn := context.WithCancel(newTestContext())
	stoppedCh := make(chan struct{})
	env := &moriProxyEnv{}

	env.decodeHandler = &mock.ChatCompletionHandler{
		Connector:       constants.KVConnectorNIXLV2,
		Role:            mock.RoleDecode,
		MoRIIOWriteMode: true,
	}
	env.decodeBackend = httptest.NewServer(env.decodeHandler)
	DeferCleanup(env.decodeBackend.Close)

	env.prefillHandler = &mock.ChatCompletionHandler{
		Connector:       constants.KVConnectorNIXLV2,
		Role:            mock.RolePrefill,
		MoRIIOWriteMode: true,
	}
	env.prefillBackend = httptest.NewServer(env.prefillHandler)
	DeferCleanup(env.prefillBackend.Close)

	decodeURL, err := url.Parse(env.decodeBackend.URL)
	Expect(err).ToNot(HaveOccurred())
	env.decodePodIP = decodeURL.Hostname()

	cfg := Config{
		Port:                       "0",
		DecoderURL:                 decodeURL,
		KVConnector:                constants.KVConnectorNIXLV2,
		MoRIIOWriteMode:            true,
		MoRIIODecodePodIP:          env.decodePodIP,
		MoRIIODecodeNotifyPort:     61005,
		MoRIIODecodeHandshakePort:  6301,
		MoRIIOPrefillNotifyPort:    61006,
		MoRIIOPrefillHandshakePort: 6302,
		MoRIIOTPSize:               1,
		MoRIIODPSize:               1,
	}
	if mutate != nil {
		mutate(&cfg)
	}
	env.proxy = NewProxy(cfg)

	go func() {
		defer GinkgoRecover()
		env.proxy.allowlistValidator = &AllowlistValidator{enabled: false}
		err := env.proxy.Start(ctx)
		Expect(err).ToNot(HaveOccurred())
		stoppedCh <- struct{}{}
	}()

	<-env.proxy.readyCh
	env.baseAddr = "http://" + env.proxy.addr.String()
	DeferCleanup(func() {
		cancelFn()
		<-stoppedCh
	})
	return env
}

// send issues a /v1/chat/completions request with the prefill header and
// asserts a 200. Both requests have completed (wg.Wait in the concurrent path,
// sequential in the serial path) by the time this returns, so the captured
// requests / headers are safe to read afterwards.
func (env *moriProxyEnv) send() {
	env.sendTo(reqcommon.PathChatCompletions, chatCompletionsRequestBody)
}

// sendTo sends a caller-supplied body to one of the proxy's inference paths
// without an inbound x-request-id, so the sidecar generates the request ID.
func (env *moriProxyEnv) sendTo(path, body string) {
	env.sendWithRequestID(path, body, "")
}

// sendWithRequestID sends body with requestID as the inbound x-request-id when
// it is non-empty.
func (env *moriProxyEnv) sendWithRequestID(path, body, requestID string) {
	req, err := http.NewRequest(http.MethodPost, env.baseAddr+path, strings.NewReader(body))
	Expect(err).ToNot(HaveOccurred())
	req.Header.Add(routing.PrefillEndpointHeader, env.prefillBackend.URL[len("http://"):])
	if requestID != "" {
		req.Header.Set(reqcommon.RequestIDHeaderKey, requestID)
	}

	rp, err := http.DefaultClient.Do(req)
	Expect(err).ToNot(HaveOccurred())
	defer rp.Body.Close()
	responseBody, _ := io.ReadAll(rp.Body)
	Expect(rp.StatusCode).To(Equal(http.StatusOK), string(responseBody))
}

// kvParams returns the kv_transfer_params map of the i-th request captured by h.
func kvParams(h *mock.ChatCompletionHandler, i int) map[string]any {
	reqs := h.GetCompletionRequests()
	ExpectWithOffset(1, len(reqs)).To(BeNumerically(">", i))
	kv, ok := reqs[i][reqcommon.FieldKVTransferParams].(map[string]any)
	ExpectWithOffset(1, ok).To(BeTrue())
	return kv
}

// dpRankHeader returns the X-Data-Parallel-Rank header of the i-th request
// captured by h (empty string when unset).
func dpRankHeader(h *mock.ChatCompletionHandler, i int) string { //nolint:unparam // i kept for future multi-request tests
	hdrs := h.GetCompletionHeaders()
	ExpectWithOffset(1, len(hdrs)).To(BeNumerically(">", i))
	return hdrs[i].Get(routing.DataParallelRankHeader)
}

// Each NIXLv2 leg's GetBody returns the body that leg sent, not the client body.
func TestNIXLV2LegsReplayDispatchedBody(t *testing.T) {
	for _, tc := range []struct {
		name     string
		parallel bool
	}{
		{name: "serial"},
		{name: "parallel", parallel: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var (
				mu      sync.Mutex
				sent    = map[string][]byte{}
				replays = map[string][]byte{}
			)
			capture := func(leg, reply string) http.Handler {
				return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					body, _ := io.ReadAll(r.Body)
					var replay []byte
					if r.GetBody != nil {
						if rc, err := r.GetBody(); err == nil {
							replay, _ = io.ReadAll(rc)
						}
					}
					mu.Lock()
					sent[leg], replays[leg] = body, replay
					mu.Unlock()
					statusHandler(http.StatusOK, reply).ServeHTTP(w, r)
				})
			}
			decoderURL, err := url.Parse("http://127.0.0.1:8000")
			require.NoError(t, err)
			s := NewProxy(Config{DecoderURL: decoderURL, KVConnector: constants.KVConnectorNIXLV2,
				MoRIIOWriteMode: tc.parallel, MoRIIOParallelDispatch: tc.parallel,
				MoRIIODecodePodIP: "127.0.0.1", MoRIIOParallelDecodeWaitTimeout: time.Second})
			s.allowlistValidator = &AllowlistValidator{}
			s.prefillerProxies.Add("prefill:8000", capture("prefill", `{"kv_transfer_params":{}}`))
			s.decoderProxy = capture("decode", `{"choices":[]}`)

			// The KV-cache-source path hands the connector a request whose
			// GetBody replays the client body.
			client := []byte(`{"model":"m","messages":[{"role":"user","content":"hi"}],"logprobs":true,"logprob_token_ids":[32,33]}`)
			inbound := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, nil)
			r := cloneRequestWithBody(t.Context(), inbound, client)
			rw := httptest.NewRecorder()
			s.handleNIXLV2(rw, r, "prefill:8000", p2pRouting{}, reqcommon.APITypeChatCompletions)
			require.Equal(t, http.StatusOK, rw.Code, rw.Body.String())

			mu.Lock()
			defer mu.Unlock()
			for _, leg := range []string{"prefill", "decode"} {
				require.NotEmpty(t, sent[leg], "%s leg did not run", leg)
				require.Equal(t, string(sent[leg]), string(replays[leg]), "%s GetBody must replay the dispatched body", leg)
			}
			var prefill, decode map[string]any
			require.NoError(t, json.Unmarshal(sent["prefill"], &prefill))
			require.NoError(t, json.Unmarshal(sent["decode"], &decode))
			require.NotContains(t, prefill, reqcommon.FieldLogprobs)
			require.NotContains(t, prefill, reqcommon.FieldLogprobTokenIDs)
			require.Equal(t, true, decode[reqcommon.FieldLogprobs])
			require.Equal(t, []any{float64(32), float64(33)}, decode[reqcommon.FieldLogprobTokenIDs])
		})
	}
}

func TestNIXLV2OversizedPrefill(t *testing.T) {
	for _, tc := range []struct {
		name     string
		parallel bool
		status   int
	}{
		{"serial_no_retry", false, http.StatusServiceUnavailable},
		{"serial_success_status", false, http.StatusOK},
		{"parallel_cancels_decode", true, http.StatusOK},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), concurrentPDTestWait)
			defer cancel()
			decoderURL, err := url.Parse("http://127.0.0.1:8000")
			require.NoError(t, err)
			s := NewProxy(Config{DecoderURL: decoderURL, KVConnector: constants.KVConnectorNIXLV2,
				PrefillMaxRetries: 2, MoRIIOWriteMode: tc.parallel, MoRIIOParallelDispatch: tc.parallel,
				MoRIIODecodePodIP: "127.0.0.1", MoRIIOParallelDecodeWaitTimeout: concurrentPDTestWait})
			s.allowlistValidator = &AllowlistValidator{}
			var attempts atomic.Int32
			started := make(chan struct{})
			s.prefillerProxies.Add("prefill:8000", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				attempts.Add(1)
				if tc.parallel {
					select {
					case <-started:
					case <-r.Context().Done():
						return
					}
				}
				w.Header().Set("X-Worker", "upstream")
				w.WriteHeader(tc.status)
				_, _ = w.Write(make([]byte, reqcommon.MaxPrefillResponseBytes+1))
			}))
			var canceled atomic.Bool
			s.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				close(started)
				if !tc.parallel {
					t.Error("serial decode ran after rejected prefill")
					return
				}
				_, _ = io.WriteString(w, "uncommitted")
				<-r.Context().Done()
				canceled.Store(true)
			})
			r := httptest.NewRequestWithContext(ctx, http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`))
			rw := httptest.NewRecorder()
			s.handleNIXLV2(rw, r, "prefill:8000", p2pRouting{}, reqcommon.APITypeChatCompletions)
			require.NoError(t, ctx.Err())
			require.Equal(t, int32(1), attempts.Load())
			require.Equal(t, tc.parallel, canceled.Load())
			require.Equal(t, http.StatusBadGateway, rw.Code)
			require.Empty(t, rw.Header().Get("X-Worker"))
			require.NotContains(t, rw.Body.String(), "uncommitted")
		})
	}
}

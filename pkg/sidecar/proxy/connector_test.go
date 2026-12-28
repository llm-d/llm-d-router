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
	"sync/atomic"

	. "github.com/onsi/ginkgo/v2" //nolint:revive
	. "github.com/onsi/gomega"    //nolint:revive

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
	"github.com/llm-d/llm-d-router/test/sidecar/mock"
)

const chatCompletionsRequestBody = `{
				"model": "Qwen/Qwen2-0.5B",
				"messages": [
				  {"role": "user", "content": "Hello"}
				],
				"max_tokens": 50
			}`

const chatCompletionsRequestBodyWithMaxCompletionCap = `{
				"model": "Qwen/Qwen2-0.5B",
				"messages": [
				  {"role": "user", "content": "Hello"}
				],
				"max_tokens": 50,
				"max_completion_tokens": 100
			}`

const chatCompletionsRequestBodyWithMinCap = `{
				"model": "Qwen/Qwen2-0.5B",
				"messages": [
				  {"role": "user", "content": "Hello"}
				],
				"max_tokens": 50,
				"min_tokens": 5
			}`

// #nosec G101 -- JSON test-fixture string, not a credential
const generateRequestBodyWithTokenLimits = `{
				"model": "Qwen/Qwen2-0.5B",
				"token_ids": [1, 2, 3, 4],
				"sampling_params": {"max_tokens": 100, "min_tokens": 5}
			}`

// expectGenerateRequestTokenLimits starts the proxy, posts a generate request
// carrying client token limits, and asserts the generate-API token-limit
// contract on the two requests the connector produces: the prefill request is
// capped to a single output token inside sampling_params, and the decode request
// still carries the client's own limits. It is the regression test for the
// sampling_params sharing that reqcommon.CapSingleToken documents.
func expectGenerateRequestTokenLimits(testInfo *sidecarTestInfo) {
	GinkgoHelper()

	proxyBaseAddr := testInfo.startProxy()

	req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathVLLMGenerate,
		bytes.NewReader([]byte(generateRequestBodyWithTokenLimits)))
	Expect(err).ToNot(HaveOccurred())
	addPrefillRouting(req, testInfo.prefillBackend.URL[len("http://"):])

	resp, err := http.DefaultClient.Do(req)
	Expect(err).ToNot(HaveOccurred())
	defer resp.Body.Close()

	if resp.StatusCode != 200 {
		bp, _ := io.ReadAll(resp.Body)
		Fail(string(bp))
	}

	expectGenerateRequestTokenLimitsOn(testInfo.prefillHandler, testInfo.decodeHandler)
}

// expectGenerateRequestTokenLimitsOn asserts that contract on the requests
// captured by the two mock backends, for a client body carrying max_tokens 100
// and min_tokens 5 under sampling_params. The top-level assertions pin the caps
// to the API the client spoke: a request builder that names the chat fields
// regardless of the API type writes max_tokens beside sampling_params instead of
// inside it, where the engine never reads it.
func expectGenerateRequestTokenLimitsOn(prefillHandler, decodeHandler *mock.ChatCompletionHandler) {
	GinkgoHelper()

	// Eventually covers the connectors that dispatch prefill asynchronously and
	// is already satisfied for the synchronous ones.
	Eventually(func() int { return len(prefillHandler.GetCompletionRequests()) }).Should(Equal(1))
	Eventually(func() int { return len(decodeHandler.GetCompletionRequests()) }).Should(Equal(1))

	prefillReq := prefillHandler.GetCompletionRequests()[0]
	decodeReq := decodeHandler.GetCompletionRequests()[0]

	prefillSP, ok := prefillReq[reqcommon.FieldSamplingParams].(map[string]any)
	Expect(ok).To(BeTrue())
	Expect(prefillSP).To(HaveKeyWithValue(reqcommon.FieldMaxTokens, BeNumerically("==", 1)))
	Expect(prefillSP).ToNot(HaveKey(reqcommon.FieldMinTokens))
	Expect(prefillReq).ToNot(HaveKey(reqcommon.FieldMaxTokens))
	Expect(prefillReq).ToNot(HaveKey(reqcommon.FieldMaxCompletionTokens))

	decodeSP, ok := decodeReq[reqcommon.FieldSamplingParams].(map[string]any)
	Expect(ok).To(BeTrue())
	Expect(decodeSP).To(HaveKeyWithValue(reqcommon.FieldMaxTokens, BeNumerically("==", 100)))
	Expect(decodeSP).To(HaveKeyWithValue(reqcommon.FieldMinTokens, BeNumerically("==", 5)))
	Expect(decodeReq).ToNot(HaveKey(reqcommon.FieldMaxCompletionTokens))
}

type sidecarTestInfo struct {
	ctx            context.Context
	cancelFn       context.CancelFunc
	stoppedCh      chan struct{}
	decodeBackend  *httptest.Server
	decodeHandler  *mock.ChatCompletionHandler
	prefillBackend *httptest.Server
	prefillHandler *mock.ChatCompletionHandler
	decodeURL      *url.URL
	proxy          *Server
}

// startProxy launches the proxy in a goroutine, waits for it to be ready, and
// returns its base address. Pair with testInfo.cancelFn() / <-testInfo.stoppedCh
// for teardown.
func (testInfo *sidecarTestInfo) startProxy() string {
	go func() {
		defer GinkgoRecover()

		testInfo.proxy.allowlistValidator = &AllowlistValidator{enabled: false}
		err := testInfo.proxy.Start(testInfo.ctx)
		Expect(err).ToNot(HaveOccurred())

		testInfo.stoppedCh <- struct{}{}
	}()

	<-testInfo.proxy.readyCh
	return "http://" + testInfo.proxy.addr.String()
}

// SGLang and Mooncake excluded: async prefill requires Eventually and bootstrap server setup.
var connectors = []string{constants.KVConnectorSharedStorage, constants.KVConnectorNIXLV2}

var _ = Describe("Common Connector tests", func() {

	for _, connector := range connectors {
		When(fmt.Sprintf("running with the %s connector", connector), func() {
			// Regression test for commit bb181d6: Ensure that max_completion_tokens=1 in Prefill
			It("should set max_completion_tokens=1 in prefill and restore original value in decode", func() {
				testInfo := sidecarConnectionTestSetup(connector)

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

				By("sending a /v1/chat/completions request with max_completion_tokens set")
				body := chatCompletionsRequestBodyWithMaxCompletionCap

				req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, bytes.NewReader([]byte(body)))
				Expect(err).ToNot(HaveOccurred())
				req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])

				rp, err := http.DefaultClient.Do(req)
				Expect(err).ToNot(HaveOccurred())

				if rp.StatusCode != 200 {
					bp, _ := io.ReadAll(rp.Body)
					Fail(string(bp))
				}

				By("verifying prefill request has max_completion_tokens=1")
				Expect(testInfo.prefillHandler.RequestCount.Load()).To(BeNumerically("==", 1))
				Expect(testInfo.prefillHandler.CompletionRequests).To(HaveLen(1))
				prefillReq := testInfo.prefillHandler.CompletionRequests[0]

				Expect(prefillReq).To(HaveKeyWithValue("max_tokens", BeNumerically("==", 1)))
				Expect(prefillReq).To(HaveKeyWithValue("max_completion_tokens", BeNumerically("==", 1)))

				By("verifying decode request has original max_completion_tokens=100")
				Expect(testInfo.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 1))
				Expect(testInfo.decodeHandler.CompletionRequests).To(HaveLen(1))
				decodeReq := testInfo.decodeHandler.CompletionRequests[0]

				// The decode request should have the original max_completion_tokens value
				Expect(decodeReq).To(HaveKeyWithValue("max_completion_tokens", BeNumerically("==", 100)))

				testInfo.cancelFn()
				<-testInfo.stoppedCh
			})

			// Regression test for commit bb181d6: Ensure max_completion_tokens is handled when not provided
			It("should set max_completion_tokens=1 in prefill when not provided in original request", func() {
				testInfo := sidecarConnectionTestSetup(connector)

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

				By("sending a /v1/chat/completions request without max_completion_tokens")
				//nolint:goconst
				body := `{
				    "model": "Qwen/Qwen2-0.5B",
				    "messages": [
				      {"role": "user", "content": "Hello"}
				    ],
				    "max_tokens": 50
			    }`

				req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, bytes.NewReader([]byte(body)))
				Expect(err).ToNot(HaveOccurred())
				req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])

				rp, err := http.DefaultClient.Do(req)
				Expect(err).ToNot(HaveOccurred())

				if rp.StatusCode != 200 {
					bp, _ := io.ReadAll(rp.Body)
					Fail(string(bp))
				}

				By("verifying prefill request has max_completion_tokens=1")
				Expect(testInfo.prefillHandler.RequestCount.Load()).To(BeNumerically("==", 1))
				Expect(testInfo.prefillHandler.CompletionRequests).To(HaveLen(1))
				prefillReq := testInfo.prefillHandler.CompletionRequests[0]

				Expect(prefillReq).To(HaveKeyWithValue("max_tokens", BeNumerically("==", 1)))
				Expect(prefillReq).To(HaveKeyWithValue("max_completion_tokens", BeNumerically("==", 1)))

				By("verifying decode request does not have max_completion_tokens since it wasn't in original request")
				Expect(testInfo.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 1))
				Expect(testInfo.decodeHandler.CompletionRequests).To(HaveLen(1))
				decodeReq := testInfo.decodeHandler.CompletionRequests[0]

				// The decode request should not have max_completion_tokens if it wasn't in the original request
				Expect(decodeReq).ToNot(HaveKey("max_completion_tokens"))

				testInfo.cancelFn()
				<-testInfo.stoppedCh
			})

			// Regression test for stripping min_tokens from the prefill request;
			// reqcommon.CapSingleToken documents why.
			It("should strip min_tokens in prefill and restore original value in decode", func() {
				testInfo := sidecarConnectionTestSetup(connector)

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

				By("sending a /v1/chat/completions request with min_tokens set")
				body := chatCompletionsRequestBodyWithMinCap

				req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, bytes.NewReader([]byte(body)))
				Expect(err).ToNot(HaveOccurred())
				req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])

				rp, err := http.DefaultClient.Do(req)
				Expect(err).ToNot(HaveOccurred())

				if rp.StatusCode != 200 {
					bp, _ := io.ReadAll(rp.Body)
					Fail(string(bp))
				}

				By("verifying prefill request drops min_tokens")
				Expect(testInfo.prefillHandler.RequestCount.Load()).To(BeNumerically("==", 1))
				Expect(testInfo.prefillHandler.CompletionRequests).To(HaveLen(1))
				prefillReq := testInfo.prefillHandler.CompletionRequests[0]

				Expect(prefillReq).To(HaveKeyWithValue("max_tokens", BeNumerically("==", 1)))
				Expect(prefillReq).ToNot(HaveKey(reqcommon.FieldMinTokens))

				By("verifying decode request keeps the client's original min_tokens=5")
				Expect(testInfo.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 1))
				Expect(testInfo.decodeHandler.CompletionRequests).To(HaveLen(1))
				decodeReq := testInfo.decodeHandler.CompletionRequests[0]

				Expect(decodeReq).To(HaveKeyWithValue("min_tokens", BeNumerically("==", 5)))

				testInfo.cancelFn()
				<-testInfo.stoppedCh
			})

			It("should cap sampling_params in prefill and restore originals in decode", func() {
				testInfo := sidecarConnectionTestSetup(connector)
				expectGenerateRequestTokenLimits(testInfo)

				testInfo.cancelFn()
				<-testInfo.stoppedCh
			})
		})
	}
})

var _ = Describe("IPv6 endpoint address construction", func() {
	DescribeTable("mooncake bootstrapAddr brackets IPv6 host",
		func(prefillHostPort string, port int, want string) {
			got := "http://" + net.JoinHostPort(routing.ExtractHost(prefillHostPort), strconv.Itoa(port))
			Expect(got).To(Equal(want))
		},
		Entry("IPv4", "10.0.0.1:8080", 9090, "http://10.0.0.1:9090"),
		Entry("IPv6", "[fd00::1]:8080", 9090, "http://[fd00::1]:9090"),
	)

	DescribeTable("nixlv2 remoteEngineID brackets IPv6 host",
		func(prefillPodHostPort string, handshakePort int, want string) {
			host, _, err := net.SplitHostPort(prefillPodHostPort)
			if err != nil {
				host = prefillPodHostPort
			}
			got := net.JoinHostPort(host, strconv.Itoa(handshakePort))
			Expect(got).To(Equal(want))
		},
		Entry("IPv4", "10.0.0.1:8080", 61000, "10.0.0.1:61000"),
		Entry("IPv6", "[fd00::2]:8080", 61000, "[fd00::2]:61000"),
	)
})

// Every connector copies the parsed request body and writes into the copy. A
// body that is not a JSON object parses to a nil map, which accepts no writes,
// so it must be refused before it reaches a connector.
var _ = Describe("Non-object request body", func() {
	DescribeTable("is refused with 400 before the connector runs",
		func(connector, body string) {
			testInfo := sidecarConnectionTestSetup(connector)
			proxyBaseAddr := testInfo.startProxy()

			req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, bytes.NewReader([]byte(body)))
			Expect(err).ToNot(HaveOccurred())
			addPrefillRouting(req, testInfo.prefillBackend.URL[len("http://"):])

			resp, err := http.DefaultClient.Do(req)
			Expect(err).ToNot(HaveOccurred())
			defer resp.Body.Close()

			Expect(resp.StatusCode).To(Equal(http.StatusBadRequest))
			respBody, err := io.ReadAll(resp.Body)
			Expect(err).ToNot(HaveOccurred())
			expectErrorEnvelope(respBody)

			By("verifying neither the prefill nor the decode request was dispatched")
			Expect(testInfo.prefillHandler.RequestCount.Load()).To(BeZero())
			Expect(testInfo.decodeHandler.RequestCount.Load()).To(BeZero())

			testInfo.cancelFn()
			<-testInfo.stoppedCh
		},
		Entry("nixlv2 null", constants.KVConnectorNIXLV2, `null`),
		Entry("shared-storage null", constants.KVConnectorSharedStorage, `null`),
		Entry("mooncake null", constants.KVConnectorMooncake, `null`),
		Entry("p2p null", constants.KVConnectorOffloading, `null`),
		Entry("sglang null", constants.KVConnectorSGLang, `null`),
	)
})

// Every entry point reads the client body through readJSONBody before it does
// anything else, so a client that drops the connection mid-body must get the
// same error envelope whichever path the sidecar is configured for. The
// decoder-only paths are covered too: they write into the parsed body as well.
var _ = Describe("Unreadable request body", func() {
	DescribeTable("is refused with the OpenAI error envelope",
		func(config Config, handle func(*Server, http.ResponseWriter, *http.Request)) {
			proxy := NewProxy(config)
			w := httptest.NewRecorder()
			r := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, errReader{})

			handle(proxy, w, r)

			Expect(w.Code).To(Equal(http.StatusBadRequest))
			Expect(expectErrorEnvelope(w.Body.Bytes())).To(ContainSubstring("failed to read request body"))
		},
		Entry("nixlv2", Config{Port: "0", KVConnector: constants.KVConnectorNIXLV2},
			func(s *Server, w http.ResponseWriter, r *http.Request) {
				s.handleNIXLV2(w, r, "10.0.0.1:8080", p2pRouting{}, reqcommon.APITypeChatCompletions)
			}),
		Entry("shared-storage", Config{Port: "0", KVConnector: constants.KVConnectorSharedStorage},
			func(s *Server, w http.ResponseWriter, r *http.Request) {
				s.handleSharedStorage(w, r, "10.0.0.1:8080", reqcommon.APITypeChatCompletions)
			}),
		Entry("mooncake", Config{Port: "0", KVConnector: constants.KVConnectorMooncake},
			func(s *Server, w http.ResponseWriter, r *http.Request) {
				s.handleMooncake(w, r, "10.0.0.1:8080", p2pRouting{}, reqcommon.APITypeChatCompletions)
			}),
		Entry("p2p", Config{Port: "0", KVConnector: constants.KVConnectorOffloading},
			func(s *Server, w http.ResponseWriter, r *http.Request) {
				s.handleP2P(w, r, "10.0.0.1:8080", p2pRouting{prefill: &p2pPeer{host: "10.0.0.1", port: p2pConnectorPort}}, reqcommon.APITypeChatCompletions)
			}),
		Entry("sglang", Config{Port: "0", KVConnector: constants.KVConnectorSGLang},
			func(s *Server, w http.ResponseWriter, r *http.Request) {
				s.handleSGLang(w, r, "10.0.0.1:8080")
			}),
		Entry("ec-nixl", Config{Port: "0", KVConnector: constants.KVConnectorNIXLV2, ECConnector: constants.ECConnectorNIXL},
			func(s *Server, w http.ResponseWriter, r *http.Request) {
				s.handleECNIXL(w, r, "10.0.0.1:8080", []string{"10.0.0.2:8080"}, p2pRouting{}, reqcommon.APITypeChatCompletions)
			}),
		Entry("ec-shared-storage", Config{Port: "0", KVConnector: constants.KVConnectorSharedStorage, ECConnector: constants.ECExampleConnector},
			func(s *Server, w http.ResponseWriter, r *http.Request) {
				s.handleECSharedStorage(w, r, "10.0.0.1:8080", []string{"10.0.0.2:8080"}, p2pRouting{}, reqcommon.APITypeChatCompletions)
			}),
		Entry("ec-mooncake", Config{Port: "0", KVConnector: constants.KVConnectorNIXLV2, ECConnector: constants.ECConnectorMooncake},
			func(s *Server, w http.ResponseWriter, r *http.Request) {
				s.handleECMooncake(w, r, "10.0.0.1:8080", []string{"10.0.0.2:8080"}, p2pRouting{}, reqcommon.APITypeChatCompletions)
			}),
		Entry("p2p decoder-only pull", Config{Port: "0", KVConnector: constants.KVConnectorOffloading},
			func(s *Server, w http.ResponseWriter, r *http.Request) {
				s.decodeWithP2PSource(w, r, p2pRouting{source: &kvSource{kvRequestID: "k", p2pPeer: p2pPeer{host: "10.0.0.2", port: p2pConnectorPort}}})
			}),
		Entry("chunked decode", Config{Port: "0", DecodeChunkSize: 16},
			func(s *Server, w http.ResponseWriter, r *http.Request) {
				s.runChunkedDecode(w, r)
			}),
	)
})

// The connectors that wait for prefill relay its error response to the client,
// so a prefill pod that cannot be reached must still produce an error envelope.
var _ = Describe("Unreachable prefill", func() {
	DescribeTable("is answered with a 502 in the Anthropic envelope on the Messages path",
		func(config Config, handle func(*Server, http.ResponseWriter, *http.Request, string)) {
			prefill := httptest.NewServer(http.NotFoundHandler())
			prefillHostPort := prefill.Listener.Addr().String()
			prefill.Close()

			proxy := NewProxy(config)
			w := httptest.NewRecorder()
			r := httptest.NewRequest(http.MethodPost, reqcommon.PathMessages,
				strings.NewReader(`{"model":"m","max_tokens":5,"messages":[{"role":"user","content":"hi"}]}`))
			r.Header.Set(reqcommon.RequestIDHeaderKey, "req-1")

			handle(proxy, w, r, prefillHostPort)

			Expect(w.Code).To(Equal(http.StatusBadGateway))
			Expect(w.Header().Get("Content-Type")).To(Equal("application/json"))
			var got reqcommon.AnthropicErrorResponse
			Expect(json.Unmarshal(w.Body.Bytes(), &got)).To(Succeed(), "body=%q", w.Body.String())
			Expect(got.Type).To(Equal("error"))
			Expect(got.Error.Type).To(Equal("api_error"))
			Expect(got.Error.Message).To(Equal("internal error (request_id: req-1)"))
		},
		Entry("nixlv2", Config{Port: "0", KVConnector: constants.KVConnectorNIXLV2},
			func(s *Server, w http.ResponseWriter, r *http.Request, prefill string) {
				s.handleNIXLV2(w, r, prefill, p2pRouting{}, reqcommon.APITypeMessages)
			}),
		Entry("shared-storage", Config{Port: "0", KVConnector: constants.KVConnectorSharedStorage},
			func(s *Server, w http.ResponseWriter, r *http.Request, prefill string) {
				s.handleSharedStorage(w, r, prefill, reqcommon.APITypeMessages)
			}),
		Entry("p2p", Config{Port: "0", KVConnector: constants.KVConnectorOffloading},
			func(s *Server, w http.ResponseWriter, r *http.Request, prefill string) {
				s.handleP2P(w, r, prefill, p2pRouting{prefill: &p2pPeer{host: routing.ExtractHost(prefill), port: p2pConnectorPort}}, reqcommon.APITypeMessages)
			}),
		// The concurrent-dispatch connectors relay the prefill response through
		// the decoder proxy's error handler, so the decode leg needs the real
		// proxy against a backend that waits for cancellation. The transport
		// does not close the connection on cancellation, so release the backend
		// handler for Close.
		Entry("sglang", Config{Port: "0", KVConnector: constants.KVConnectorSGLang},
			func(s *Server, w http.ResponseWriter, r *http.Request, prefill string) {
				release := make(chan struct{})
				decode := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, dr *http.Request) {
					select {
					case <-dr.Context().Done():
					case <-release:
					}
				}))
				defer decode.Close()
				defer close(release)
				decodeURL, err := url.Parse(decode.URL)
				Expect(err).ToNot(HaveOccurred())
				s.config.DecoderURL = decodeURL
				s.decoderProxy = s.createDecoderProxyHandler(decodeURL, false)
				s.handleSGLang(w, r, prefill)
			}),
	)
})

// Each entry point refuses a stateful Responses request and reaches neither
// the prefill nor the decode upstream. The dispatch assertion comes first: a
// handler that forwards the request and only then answers 400 satisfies the
// status assertions on their own.
var _ = Describe("Stateful Responses fields", func() {
	DescribeTable("are refused before any upstream is dispatched",
		func(config Config, handle func(*Server, http.ResponseWriter, *http.Request, string)) {
			var dispatched atomic.Bool
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				dispatched.Store(true)
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{}`))
			}))
			DeferCleanup(upstream.Close)

			upstreamURL, err := url.Parse(upstream.URL)
			Expect(err).ToNot(HaveOccurred())

			// A guard that stops running must surface as a recorded dispatch,
			// not a nil deref or a dial failure: the decode spans read
			// DecoderURL, and handleMooncake queries a bootstrap endpoint on
			// MooncakeBootstrapPort before it dispatches.
			config.DecoderURL = upstreamURL
			config.MooncakeBootstrapPort, err = strconv.Atoi(upstreamURL.Port())
			Expect(err).ToNot(HaveOccurred())

			proxy := NewProxy(config)
			proxy.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				dispatched.Store(true)
				w.WriteHeader(http.StatusOK)
			})

			w := httptest.NewRecorder()
			r := httptest.NewRequest(http.MethodPost, reqcommon.PathResponses, strings.NewReader(statefulResponsesTestBody))

			handle(proxy, w, r, upstreamURL.Host)

			Expect(dispatched.Load()).To(BeFalse(), "request reached an upstream despite an unsupported field")
			Expect(w.Code).To(Equal(http.StatusBadRequest))
			Expect(expectErrorEnvelope(w.Body.Bytes())).To(ContainSubstring(reqcommon.FieldPreviousResponseID))
		},
		Entry("nixlv2", Config{Port: "0", KVConnector: constants.KVConnectorNIXLV2},
			func(s *Server, w http.ResponseWriter, r *http.Request, upstream string) {
				s.handleNIXLV2(w, r, upstream, p2pRouting{}, reqcommon.APITypeResponses)
			}),
		Entry("shared-storage", Config{Port: "0", KVConnector: constants.KVConnectorSharedStorage},
			func(s *Server, w http.ResponseWriter, r *http.Request, upstream string) {
				s.handleSharedStorage(w, r, upstream, reqcommon.APITypeResponses)
			}),
		Entry("mooncake", Config{Port: "0", KVConnector: constants.KVConnectorMooncake},
			func(s *Server, w http.ResponseWriter, r *http.Request, upstream string) {
				s.handleMooncake(w, r, upstream, p2pRouting{}, reqcommon.APITypeResponses)
			}),
		Entry("p2p", Config{Port: "0", KVConnector: constants.KVConnectorOffloading},
			func(s *Server, w http.ResponseWriter, r *http.Request, upstream string) {
				s.handleP2P(w, r, upstream, p2pRouting{prefill: &p2pPeer{host: routing.ExtractHost(upstream), port: p2pConnectorPort}}, reqcommon.APITypeResponses)
			}),
		Entry("sglang", Config{Port: "0", KVConnector: constants.KVConnectorSGLang},
			func(s *Server, w http.ResponseWriter, r *http.Request, upstream string) {
				s.handleSGLang(w, r, upstream)
			}),
		Entry("ec-nixl", Config{Port: "0", KVConnector: constants.KVConnectorNIXLV2, ECConnector: constants.ECConnectorNIXL},
			func(s *Server, w http.ResponseWriter, r *http.Request, upstream string) {
				s.handleECNIXL(w, r, upstream, []string{upstream}, p2pRouting{}, reqcommon.APITypeResponses)
			}),
		Entry("ec-shared-storage", Config{Port: "0", KVConnector: constants.KVConnectorSharedStorage, ECConnector: constants.ECExampleConnector},
			func(s *Server, w http.ResponseWriter, r *http.Request, upstream string) {
				s.handleECSharedStorage(w, r, upstream, []string{upstream}, p2pRouting{}, reqcommon.APITypeResponses)
			}),
		Entry("ec-mooncake", Config{Port: "0", KVConnector: constants.KVConnectorNIXLV2, ECConnector: constants.ECConnectorMooncake},
			func(s *Server, w http.ResponseWriter, r *http.Request, upstream string) {
				s.handleECMooncake(w, r, upstream, []string{upstream}, p2pRouting{}, reqcommon.APITypeResponses)
			}),
		Entry("p2p decoder-only pull", Config{Port: "0", KVConnector: constants.KVConnectorOffloading},
			func(s *Server, w http.ResponseWriter, r *http.Request, upstream string) {
				s.decodeWithP2PSource(w, r, p2pRouting{source: &kvSource{kvRequestID: "k", p2pPeer: p2pPeer{host: routing.ExtractHost(upstream), port: p2pConnectorPort}}})
			}),
	)
})

// postChatCompletions sends body to the proxy's chat completions path with
// headers and fails the spec on a non-200 answer.
func postChatCompletions(proxyBaseAddr, body string, headers map[string]string) *http.Response {
	GinkgoHelper()
	req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions,
		bytes.NewReader([]byte(body)))
	Expect(err).ToNot(HaveOccurred())
	for k, v := range headers {
		req.Header.Add(k, v)
	}
	resp, err := http.DefaultClient.Do(req)
	Expect(err).ToNot(HaveOccurred())
	if resp.StatusCode != 200 {
		bp, _ := io.ReadAll(resp.Body)
		Fail(string(bp))
	}
	return resp
}

func sidecarConnectionTestSetup(connector string) *sidecarTestInfo {
	testInfo := sidecarTestInfo{}

	testInfo.ctx = newTestContext()
	testInfo.ctx, testInfo.cancelFn = context.WithCancel(testInfo.ctx)
	testInfo.stoppedCh = make(chan struct{})

	// Decoder
	testInfo.decodeHandler = &mock.ChatCompletionHandler{
		Connector: connector,
		Role:      mock.RoleDecode,
	}
	testInfo.decodeBackend = httptest.NewServer(testInfo.decodeHandler)
	DeferCleanup(testInfo.decodeBackend.Close)

	// Prefiller
	testInfo.prefillHandler = &mock.ChatCompletionHandler{
		Connector: connector,
		Role:      mock.RolePrefill,
	}
	testInfo.prefillBackend = httptest.NewServer(testInfo.prefillHandler)
	DeferCleanup(testInfo.prefillBackend.Close)

	// Proxy
	url, err := url.Parse(testInfo.decodeBackend.URL)
	Expect(err).ToNot(HaveOccurred())
	testInfo.decodeURL = url
	cfg := Config{Port: "0", DecoderURL: testInfo.decodeURL, KVConnector: connector}
	testInfo.proxy = NewProxy(cfg)

	return &testInfo
}

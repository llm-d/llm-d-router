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
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr/funcr"
	. "github.com/onsi/ginkgo/v2" //nolint:revive
	. "github.com/onsi/gomega"    //nolint:revive
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/metadata"
	"google.golang.org/protobuf/proto"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

var _ = Describe("SGLang Connector", func() {

	var testInfo *sidecarTestInfo

	BeforeEach(func() {
		// Mock testing setup using the SGLang connector mode
		testInfo = sidecarConnectionTestSetup(constants.KVConnectorSGLang)
	})

	It("should successfully send concurrent requests to prefill and decode with bootstrap info", func() {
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

		By("sending a /v1/chat/completions request with prefill header")
		body := `{
				"model": "Qwen/Qwen2-0.5B",
				"messages": [
				  {"role": "user", "content": "Hello"}
				],
				"max_tokens": 50
			}`

		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, bytes.NewReader([]byte(body)))
		Expect(err).ToNot(HaveOccurred())

		prefillHostPort := testInfo.prefillBackend.URL[len("http://"):]
		req.Header.Add(routing.PrefillEndpointHeader, prefillHostPort)

		rp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())

		if rp.StatusCode != 200 {
			bp, _ := io.ReadAll(rp.Body)
			Fail(string(bp))
		}

		// Because SGLang connector sends requests concurrently (prefill in goroutine),
		// wait until the prefill handler has finished processing before reading its
		// state. The wait polls the recorded requests rather than RequestCount: the
		// mock counts a request on entry and records it after reading the body, so
		// the counter reaches 1 while the slice is still empty.
		Eventually(func() int { return len(testInfo.prefillHandler.GetCompletionRequests()) }).Should(Equal(1))

		// Validate prefill request
		prefillReqs := testInfo.prefillHandler.GetCompletionRequests()
		Expect(prefillReqs).To(HaveLen(1))
		prq1 := prefillReqs[0]

		// Validate decode request
		Expect(testInfo.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 1))
		decodeReqs := testInfo.decodeHandler.GetCompletionRequests()
		Expect(decodeReqs).To(HaveLen(1))
		drq1 := decodeReqs[0]

		// Bootstrap validations for prefill
		Expect(prq1).To(HaveKey(reqcommon.FieldBootstrapHost))
		Expect(prq1).To(HaveKey(reqcommon.FieldBootstrapPort))
		Expect(prq1).To(HaveKey(reqcommon.FieldBootstrapRoom))

		expectedHost := routing.ExtractHost(prefillHostPort)
		Expect(prq1[reqcommon.FieldBootstrapHost]).To(Equal(expectedHost))
		Expect(prq1[reqcommon.FieldBootstrapPort]).To(Equal(float64(sglangBootstrapPort)))
		Expect(prq1[reqcommon.FieldBootstrapRoom]).ToNot(BeNil())

		// Bootstrap validations for decode
		Expect(drq1).To(HaveKey(reqcommon.FieldBootstrapHost))
		Expect(drq1).To(HaveKey(reqcommon.FieldBootstrapPort))
		Expect(drq1).To(HaveKey(reqcommon.FieldBootstrapRoom))

		Expect(drq1[reqcommon.FieldBootstrapHost]).To(Equal(expectedHost))
		Expect(drq1[reqcommon.FieldBootstrapPort]).To(Equal(float64(sglangBootstrapPort)))
		Expect(drq1[reqcommon.FieldBootstrapRoom]).To(Equal(prq1[reqcommon.FieldBootstrapRoom])) // Room ID must match

		testInfo.cancelFn()
		<-testInfo.stoppedCh
	})

	// sendRankedBody sends body as a chat completion with the given extra headers and
	// returns the recorded prefill and decode bodies and headers.
	sendRankedBody := func(body string, headers map[string]string) (map[string]any, map[string]any, http.Header, http.Header) {
		go func() {
			defer GinkgoRecover()
			testInfo.proxy.allowlistValidator = &AllowlistValidator{enabled: false}
			Expect(testInfo.proxy.Start(testInfo.ctx)).To(Succeed())
			testInfo.stoppedCh <- struct{}{}
		}()
		<-testInfo.proxy.readyCh
		DeferCleanup(func() {
			testInfo.cancelFn()
			<-testInfo.stoppedCh
		})

		req, err := http.NewRequest(http.MethodPost, "http://"+testInfo.proxy.addr.String()+reqcommon.PathChatCompletions,
			bytes.NewReader([]byte(body)))
		Expect(err).ToNot(HaveOccurred())
		req.Header.Add(routing.PrefillEndpointHeader, testInfo.prefillBackend.URL[len("http://"):])
		for name, value := range headers {
			req.Header.Set(name, value)
		}
		rp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())
		defer rp.Body.Close()
		Expect(rp.StatusCode).To(Equal(http.StatusOK))

		Eventually(func() int { return len(testInfo.prefillHandler.GetCompletionRequests()) }).Should(Equal(1))
		return testInfo.prefillHandler.GetCompletionRequests()[0], testInfo.decodeHandler.GetCompletionRequests()[0],
			testInfo.prefillHandler.GetCompletionHeaders()[0], testInfo.decodeHandler.GetCompletionHeaders()[0]
	}
	sendRanked := func(headers map[string]string) (map[string]any, map[string]any, http.Header, http.Header) {
		return sendRankedBody(`{"model": "Qwen/Qwen2-0.5B", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 50}`, headers)
	}

	// The router sets disagg_prefill_dp_rank and routed_dp_rank. Client values
	// would bypass EPP rank selection or send decode to the wrong prefill rank.
	It("drops client DP rank fields when the EPP sent no rank", func() {
		prefill, decode, _, _ := sendRankedBody(
			`{"model": "Qwen/Qwen2-0.5B", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 50, "disagg_prefill_dp_rank": 9, "routed_dp_rank": 7}`, nil)
		Expect(prefill).ToNot(HaveKey(reqcommon.FieldDisaggPrefillDPRank))
		Expect(prefill).ToNot(HaveKey(reqcommon.FieldRoutedDPRank))
		Expect(decode).ToNot(HaveKey(reqcommon.FieldDisaggPrefillDPRank))
		Expect(decode).ToNot(HaveKey(reqcommon.FieldRoutedDPRank))
	})

	It("sends prefill-only rank and strips client routed_dp_rank from decode", func() {
		prefill, decode, prefillHeaders, decodeHeaders := sendRankedBody(
			`{"model": "Qwen/Qwen2-0.5B", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 50, "disagg_prefill_dp_rank": 9, "routed_dp_rank": 7}`,
			map[string]string{routing.PrefillDataParallelRankHeader: "3"},
		)
		Expect(prefill).To(HaveKeyWithValue(reqcommon.FieldDisaggPrefillDPRank, float64(3)))
		Expect(prefill).To(HaveKeyWithValue(reqcommon.FieldRoutedDPRank, float64(3)))
		Expect(decode).To(HaveKeyWithValue(reqcommon.FieldDisaggPrefillDPRank, float64(3)))
		Expect(decode).ToNot(HaveKey(reqcommon.FieldRoutedDPRank))
		Expect(prefillHeaders.Get(routing.DataParallelRankHeader)).To(Equal("3"))
		Expect(decodeHeaders.Get(routing.DataParallelRankHeader)).To(BeEmpty())
	})

	It("omits disagg_prefill_dp_rank and prefill routed_dp_rank when prefill rank header is absent", func() {
		prefill, decode, prefillHeaders, decodeHeaders := sendRanked(map[string]string{
			routing.DataParallelRankHeader: "3",
		})
		Expect(prefill).ToNot(HaveKey(reqcommon.FieldDisaggPrefillDPRank))
		Expect(prefill).ToNot(HaveKey(reqcommon.FieldRoutedDPRank))
		Expect(decode).ToNot(HaveKey(reqcommon.FieldDisaggPrefillDPRank))
		Expect(decode).To(HaveKeyWithValue(reqcommon.FieldRoutedDPRank, float64(3)))
		Expect(prefillHeaders.Get(routing.DataParallelRankHeader)).To(Equal("3"))
		Expect(decodeHeaders.Get(routing.DataParallelRankHeader)).To(Equal("3"))
	})

	It("sends identical rank fields when prefill and decode share a rank", func() {
		prefill, decode, prefillHeaders, decodeHeaders := sendRanked(map[string]string{
			routing.DataParallelRankHeader:        "2",
			routing.PrefillDataParallelRankHeader: "2",
		})
		Expect(prefill).To(HaveKeyWithValue(reqcommon.FieldDisaggPrefillDPRank, float64(2)))
		Expect(prefill).To(HaveKeyWithValue(reqcommon.FieldRoutedDPRank, float64(2)))
		Expect(decode).To(HaveKeyWithValue(reqcommon.FieldDisaggPrefillDPRank, float64(2)))
		Expect(decode).To(HaveKeyWithValue(reqcommon.FieldRoutedDPRank, float64(2)))
		Expect(prefillHeaders.Get(routing.DataParallelRankHeader)).To(Equal("2"))
		Expect(decodeHeaders.Get(routing.DataParallelRankHeader)).To(Equal("2"))
	})

	// SGLang's prefill must know its rank was picked externally, or it requires
	// rank bootstrap_room % dp_size; decode uses it to find the prefill rank.
	// Writing routed_dp_rank into each leg's body also covers native /generate.
	It("sends the EPP's prefill and decode ranks in both request bodies and headers", func() {
		prefill, decode, prefillHeaders, decodeHeaders := sendRanked(map[string]string{
			routing.DataParallelRankHeader:        "0",
			routing.PrefillDataParallelRankHeader: "3",
		})
		Expect(prefill).To(HaveKeyWithValue(reqcommon.FieldDisaggPrefillDPRank, float64(3)))
		Expect(prefill).To(HaveKeyWithValue(reqcommon.FieldRoutedDPRank, float64(3)))
		Expect(decode).To(HaveKeyWithValue(reqcommon.FieldDisaggPrefillDPRank, float64(3)))
		Expect(decode).To(HaveKeyWithValue(reqcommon.FieldRoutedDPRank, float64(0)))
		Expect(prefillHeaders.Get(routing.DataParallelRankHeader)).To(Equal("3"))
		Expect(decodeHeaders.Get(routing.DataParallelRankHeader)).To(Equal("0"))
	})

	It("omits disagg_prefill_dp_rank and prefill routed_dp_rank when the EPP sent none", func() {
		prefill, decode, prefillHeaders, _ := sendRanked(map[string]string{
			routing.DataParallelRankHeader:        "1",
			routing.PrefillDataParallelRankHeader: routing.NoDataParallelRank,
		})
		Expect(prefill).ToNot(HaveKey(reqcommon.FieldDisaggPrefillDPRank))
		Expect(prefill).ToNot(HaveKey(reqcommon.FieldRoutedDPRank))
		Expect(decode).ToNot(HaveKey(reqcommon.FieldDisaggPrefillDPRank))
		Expect(decode).To(HaveKeyWithValue(reqcommon.FieldRoutedDPRank, float64(1)))
		Expect(prefillHeaders.Get(routing.DataParallelRankHeader)).To(BeEmpty())
	})

	It("should not panic when prefill response is slower than decode response", func() {
		// Stop previously injected servers
		testInfo.decodeBackend.Close()
		testInfo.prefillBackend.Close()

		var prefillFinished atomic.Bool

		slowPrefill := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			testInfo.prefillHandler.ServeHTTP(w, r)
			time.Sleep(300 * time.Millisecond) // Simulated load delay on KV Cache
			prefillFinished.Store(true)
		})
		testInfo.prefillBackend = httptest.NewServer(slowPrefill)

		fastDecode := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			testInfo.decodeHandler.ServeHTTP(w, r)
		})
		testInfo.decodeBackend = httptest.NewServer(fastDecode)
		testInfo.decodeURL, _ = url.Parse(testInfo.decodeBackend.URL)

		// Re-initialize proxy to fetch the new mock addresses
		cfg := Config{
			Port:        "0",
			DecoderURL:  testInfo.decodeURL,
			KVConnector: constants.KVConnectorSGLang,
		}
		testInfo.proxy = NewProxy(cfg)

		go func() {
			defer GinkgoRecover()
			testInfo.proxy.allowlistValidator = &AllowlistValidator{enabled: false}
			err := testInfo.proxy.Start(testInfo.ctx)
			Expect(err).ToNot(HaveOccurred())
			testInfo.stoppedCh <- struct{}{}
		}()

		<-testInfo.proxy.readyCh
		proxyBaseAddr := "http://" + testInfo.proxy.addr.String()

		body := `{"model": "Qwen", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 50}`
		req, err := http.NewRequest(http.MethodPost, proxyBaseAddr+reqcommon.PathChatCompletions, bytes.NewReader([]byte(body)))
		Expect(err).ToNot(HaveOccurred())

		prefillHostPort := testInfo.prefillBackend.URL[len("http://"):]
		req.Header.Add(routing.PrefillEndpointHeader, prefillHostPort)

		// Submit request. This will complete as soon as fastDecode completes.
		rp, err := http.DefaultClient.Do(req)
		Expect(err).ToNot(HaveOccurred())
		Expect(rp.StatusCode).To(Equal(200))

		// The original panicking goroutine takes 300ms total. Give it time to attempt finishing up!
		time.Sleep(500 * time.Millisecond)

		Expect(prefillFinished.Load()).To(BeTrue())
		Expect(testInfo.prefillHandler.RequestCount.Load()).To(BeNumerically("==", 1))
		Expect(testInfo.decodeHandler.RequestCount.Load()).To(BeNumerically("==", 1))

		testInfo.cancelFn()
		<-testInfo.stoppedCh
	})

	// startGRPCProxy replaces the HTTP mock backends with cfg and starts the
	// sidecar. It stops the sidecar when the spec ends.
	startGRPCProxy := func(cfg Config) {
		testInfo.decodeBackend.Close()
		testInfo.prefillBackend.Close()
		cfg.Port = "0"
		testInfo.proxy = NewProxy(cfg)
		go func() {
			defer GinkgoRecover()
			testInfo.proxy.allowlistValidator = &AllowlistValidator{enabled: false}
			Expect(testInfo.proxy.Start(testInfo.ctx)).To(Succeed())
			testInfo.stoppedCh <- struct{}{}
		}()
		<-testInfo.proxy.readyCh
		DeferCleanup(func() {
			testInfo.cancelFn()
			<-testInfo.stoppedCh
		})
	}

	// generateTexts sends req through the sidecar with the given gRPC
	// metadata and returns the frame texts of the stream.
	generateTexts := func(req *sglangapiv1.GenerateRequest, md ...string) []string {
		conn, err := grpc.NewClient(testInfo.proxy.addr.String(), grpc.WithTransportCredentials(insecure.NewCredentials()))
		Expect(err).ToNot(HaveOccurred())
		DeferCleanup(func() { _ = conn.Close() })
		stream, err := sglangapiv1.NewSglangServiceClient(conn).Generate(metadata.AppendToOutgoingContext(testInfo.ctx, md...), req)
		Expect(err).ToNot(HaveOccurred())
		var texts []string
		for {
			item, recvErr := stream.Recv()
			if errors.Is(recvErr, io.EOF) {
				return texts
			}
			Expect(recvErr).ToNot(HaveOccurred())
			texts = append(texts, item.GetFrame().GetText())
		}
	}

	decoderURLOf := func(m *mockSGLangGRPCServer) *url.URL {
		u, err := url.Parse("http://" + m.addr)
		Expect(err).ToNot(HaveOccurred())
		return u
	}

	It("should coordinate native gRPC SglangService/Generate P/D over h2c with bootstrap fields", func() {
		prefillBackend := newMockSGLangGRPCServer([]string{""})
		DeferCleanup(prefillBackend.Stop)
		decodeBackend := newMockSGLangGRPCServer([]string{"Hi", "Hi world"})
		DeferCleanup(decodeBackend.Stop)
		startGRPCProxy(Config{DecoderURL: decoderURLOf(decodeBackend), KVConnector: constants.KVConnectorSGLang})

		Expect(generateTexts(&sglangapiv1.GenerateRequest{
			Text: &sglangapiv1.StringOrList{
				Value: &sglangapiv1.StringOrList_One{One: "Hello from gRPC"},
			},
			Stream: proto.Bool(true),
		}, routing.PrefillEndpointHeader, prefillBackend.addr)).To(Equal([]string{"Hi", "Hi world"}))

		Eventually(prefillBackend.RequestCount).Should(Equal(1))
		Expect(decodeBackend.RequestCount()).To(Equal(1))

		prefillReq := prefillBackend.LastRequest()
		decodeReq := decodeBackend.LastRequest()
		Expect(prefillReq.GetText().GetOne()).To(Equal("Hello from gRPC"))
		Expect(decodeReq.GetText().GetOne()).To(Equal("Hello from gRPC"))

		expectedHost := routing.ExtractHost(prefillBackend.addr)
		Expect(prefillReq.GetBootstrapHost().GetOne().GetValue()).To(Equal(expectedHost))
		Expect(decodeReq.GetBootstrapHost().GetOne().GetValue()).To(Equal(expectedHost))
		Expect(prefillReq.GetBootstrapPort().GetOne().GetValue()).To(Equal(int64(sglangBootstrapPort)))
		Expect(decodeReq.GetBootstrapPort().GetOne().GetValue()).To(Equal(int64(sglangBootstrapPort)))

		roomID := prefillReq.GetBootstrapRoom().GetOne().GetValue()
		Expect(roomID).To(BeNumerically(">", 0))
		Expect(decodeReq.GetBootstrapRoom().GetOne().GetValue()).To(Equal(roomID))
	})

	It("should send prefill and decode DP ranks on native gRPC SglangService/Generate", func() {
		prefillBackend := newMockSGLangGRPCServer([]string{""})
		DeferCleanup(prefillBackend.Stop)
		decodeBackend := newMockSGLangGRPCServer([]string{"ranked"})
		DeferCleanup(decodeBackend.Stop)
		startGRPCProxy(Config{DecoderURL: decoderURLOf(decodeBackend), KVConnector: constants.KVConnectorSGLang})

		Expect(generateTexts(&sglangapiv1.GenerateRequest{
			Text: &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "Hello"}},
		},
			routing.PrefillEndpointHeader, prefillBackend.addr,
			routing.DataParallelRankHeader, "1",
			routing.PrefillDataParallelRankHeader, "3",
		)).To(Equal([]string{"ranked"}))

		Eventually(prefillBackend.RequestCount).Should(Equal(1))
		prefillReq := prefillBackend.LastRequest()
		decodeReq := decodeBackend.LastRequest()
		Expect(prefillReq.RoutedDpRank).To(Equal(proto.Int64(3)))
		Expect(prefillReq.DisaggPrefillDpRank).To(Equal(proto.Int64(3)))
		Expect(decodeReq.RoutedDpRank).To(Equal(proto.Int64(1)))
		Expect(decodeReq.DisaggPrefillDpRank).To(Equal(proto.Int64(3)))
	})

	DescribeTable("should handle SglangService/Generate DP rank edge cases",
		func(extraHeaders []string, wantPrefillRouted, wantPrefillDisagg, wantDecodeRouted, wantDecodeDisagg *int64) {
			prefillBackend := newMockSGLangGRPCServer([]string{""})
			DeferCleanup(prefillBackend.Stop)
			decodeBackend := newMockSGLangGRPCServer([]string{"ok"})
			DeferCleanup(decodeBackend.Stop)
			startGRPCProxy(Config{DecoderURL: decoderURLOf(decodeBackend), KVConnector: constants.KVConnectorSGLang})

			md := append([]string{routing.PrefillEndpointHeader, prefillBackend.addr}, extraHeaders...)
			Expect(generateTexts(&sglangapiv1.GenerateRequest{
				Text:                &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "Hello"}},
				RoutedDpRank:        proto.Int64(7),
				DisaggPrefillDpRank: proto.Int64(9),
			}, md...)).To(Equal([]string{"ok"}))

			Eventually(prefillBackend.RequestCount).Should(Equal(1))
			prefillReq := prefillBackend.LastRequest()
			decodeReq := decodeBackend.LastRequest()
			Expect(prefillReq.RoutedDpRank).To(Equal(wantPrefillRouted))
			Expect(prefillReq.DisaggPrefillDpRank).To(Equal(wantPrefillDisagg))
			Expect(decodeReq.RoutedDpRank).To(Equal(wantDecodeRouted))
			Expect(decodeReq.DisaggPrefillDpRank).To(Equal(wantDecodeDisagg))
		},
		Entry("none strips client DP rank fields on prefill",
			[]string{routing.DataParallelRankHeader, "1", routing.PrefillDataParallelRankHeader, routing.NoDataParallelRank},
			nil, nil, proto.Int64(1), nil,
		),
		Entry("prefill-only rank strips client routed_dp_rank on decode",
			[]string{routing.PrefillDataParallelRankHeader, "3"},
			proto.Int64(3), proto.Int64(3), nil, proto.Int64(3),
		),
		Entry("absent prefill rank header omits disagg_prefill_dp_rank and prefill routed_dp_rank",
			[]string{routing.DataParallelRankHeader, "3"},
			nil, nil, proto.Int64(3), nil,
		),
		Entry("same prefill and decode rank shares the leg payload",
			[]string{routing.DataParallelRankHeader, "2", routing.PrefillDataParallelRankHeader, "2"},
			proto.Int64(2), proto.Int64(2), proto.Int64(2), proto.Int64(2),
		),
	)

	It("should pass through SglangService/Generate over h2c when prefill header is absent", func() {
		decodeBackend := newMockSGLangGRPCServer([]string{"direct decode"})
		DeferCleanup(decodeBackend.Stop)
		startGRPCProxy(Config{DecoderURL: decoderURLOf(decodeBackend), KVConnector: constants.KVConnectorSGLang})

		Expect(generateTexts(&sglangapiv1.GenerateRequest{
			Text: &sglangapiv1.StringOrList{
				Value: &sglangapiv1.StringOrList_One{One: "Passthrough"},
			},
		})).To(Equal([]string{"direct decode"}))

		gotReq := decodeBackend.LastRequest()
		Expect(gotReq.GetBootstrapHost()).To(BeNil())
		Expect(gotReq.GetBootstrapRoom()).To(BeNil())

		// Coordinator P/D decode legs arrive without x-llm-d-prefiller-host-port
		// and carry coordinator-injected bootstrap fields that must pass through
		// unread. Decoder-only JSON requests drop top-level bootstrap fields: the
		// Coordinator's HTTP legs send them inside kv_transfer_params.
		Expect(generateTexts(&sglangapiv1.GenerateRequest{
			Text:          &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "CoordDecode"}},
			BootstrapHost: &sglangapiv1.OptionalStringOrList{Value: &sglangapiv1.OptionalStringOrList_One{One: &sglangapiv1.OptionalString{Value: proto.String("10.0.0.5")}}},
			BootstrapPort: &sglangapiv1.OptionalInt64OrList{Value: &sglangapiv1.OptionalInt64OrList_One{One: &sglangapiv1.OptionalInt64{Value: proto.Int64(8998)}}},
			BootstrapRoom: &sglangapiv1.OptionalInt64OrList{Value: &sglangapiv1.OptionalInt64OrList_One{One: &sglangapiv1.OptionalInt64{Value: proto.Int64(77)}}},
		})).To(Equal([]string{"direct decode"}))

		coordReq := decodeBackend.LastRequest()
		Expect(coordReq.GetBootstrapHost().GetOne().GetValue()).To(Equal("10.0.0.5"))
		Expect(coordReq.GetBootstrapPort().GetOne().GetValue()).To(Equal(int64(8998)))
		Expect(coordReq.GetBootstrapRoom().GetOne().GetValue()).To(Equal(int64(77)))
	})

	It("should replace client bootstrap fields with the sidecar's values", func() {
		prefillBackend := newMockSGLangGRPCServer([]string{""})
		DeferCleanup(prefillBackend.Stop)
		decodeBackend := newMockSGLangGRPCServer([]string{"ok"})
		DeferCleanup(decodeBackend.Stop)
		startGRPCProxy(Config{DecoderURL: decoderURLOf(decodeBackend), KVConnector: constants.KVConnectorSGLang})

		Expect(generateTexts(&sglangapiv1.GenerateRequest{
			Text: &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "hi"}},
			BootstrapHost: &sglangapiv1.OptionalStringOrList{Value: &sglangapiv1.OptionalStringOrList_Many{
				Many: &sglangapiv1.OptionalStringList{Items: []*sglangapiv1.OptionalString{{Value: proto.String("attacker.example")}}},
			}},
			BootstrapPort: &sglangapiv1.OptionalInt64OrList{Value: &sglangapiv1.OptionalInt64OrList_One{One: &sglangapiv1.OptionalInt64{Value: proto.Int64(1)}}},
			BootstrapRoom: &sglangapiv1.OptionalInt64OrList{Value: &sglangapiv1.OptionalInt64OrList_One{One: &sglangapiv1.OptionalInt64{Value: proto.Int64(42)}}},
		}, routing.PrefillEndpointHeader, prefillBackend.addr)).To(Equal([]string{"ok"}))

		Eventually(prefillBackend.RequestCount).Should(Equal(1))
		expectedHost := routing.ExtractHost(prefillBackend.addr)
		for _, got := range []*sglangapiv1.GenerateRequest{prefillBackend.LastRequest(), decodeBackend.LastRequest()} {
			Expect(got.GetBootstrapHost().GetMany()).To(BeNil())
			Expect(got.GetBootstrapHost().GetOne().GetValue()).To(Equal(expectedHost))
			Expect(got.GetBootstrapPort().GetOne().GetValue()).To(Equal(int64(sglangBootstrapPort)))
			Expect(got.GetBootstrapRoom().GetOne().GetValue()).ToNot(Equal(int64(42)))
		}
		Expect(decodeBackend.LastRequest().GetBootstrapRoom().GetOne().GetValue()).
			To(Equal(prefillBackend.LastRequest().GetBootstrapRoom().GetOne().GetValue()))
	})

	It("should run P/D instead of the EC connector for a gRPC request with encoder headers", func() {
		var logMu sync.Mutex
		var logged []string
		testInfo.ctx = log.IntoContext(testInfo.ctx, funcr.New(func(_, args string) {
			logMu.Lock()
			defer logMu.Unlock()
			logged = append(logged, args)
		}, funcr.Options{}))

		prefillBackend := newMockSGLangGRPCServer([]string{""})
		DeferCleanup(prefillBackend.Stop)
		decodeBackend := newMockSGLangGRPCServer([]string{"ok"})
		DeferCleanup(decodeBackend.Stop)
		startGRPCProxy(Config{
			DecoderURL:  decoderURLOf(decodeBackend),
			KVConnector: constants.KVConnectorSGLang,
			ECConnector: constants.ECConnectorNIXL,
		})

		Expect(generateTexts(&sglangapiv1.GenerateRequest{
			Text: &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "hi"}},
		}, routing.PrefillEndpointHeader, prefillBackend.addr, routing.EncoderEndpointsHeader, "127.0.0.1:1")).To(Equal([]string{"ok"}))

		Eventually(prefillBackend.RequestCount).Should(Equal(1))
		Expect(decodeBackend.LastRequest().GetBootstrapRoom().GetOne().GetValue()).
			To(Equal(prefillBackend.LastRequest().GetBootstrapRoom().GetOne().GetValue()))

		logMu.Lock()
		defer logMu.Unlock()
		for _, entry := range logged {
			Expect(entry).ToNot(ContainSubstring("all encoder targets filtered out"))
		}
	})

	It("should forward SglangService/Generate decode-only when kv-connector is not sglang", func() {
		prefillBackend := newMockSGLangGRPCServer([]string{""})
		DeferCleanup(prefillBackend.Stop)
		decodeBackend := newMockSGLangGRPCServer([]string{"direct decode"})
		DeferCleanup(decodeBackend.Stop)
		startGRPCProxy(Config{DecoderURL: decoderURLOf(decodeBackend), KVConnector: constants.KVConnectorNIXLV2})

		Expect(generateTexts(&sglangapiv1.GenerateRequest{
			Text: &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "hi"}},
		}, routing.PrefillEndpointHeader, prefillBackend.addr)).To(Equal([]string{"direct decode"}))

		Expect(prefillBackend.RequestCount()).To(Equal(0))
		Expect(decodeBackend.LastRequest().GetBootstrapRoom()).To(BeNil())
	})

	compressedFrame := []byte{0x01, 0, 0, 0, 0}

	DescribeTable("should reject a bad gRPC request with a gRPC status",
		func(path, contentType string, rawBody []byte, wantCode codes.Code) {
			prefillBackend := newMockSGLangGRPCServer(nil)
			DeferCleanup(prefillBackend.Stop)
			decodeBackend := newMockSGLangGRPCServer(nil)
			DeferCleanup(decodeBackend.Stop)
			startGRPCProxy(Config{DecoderURL: decoderURLOf(decodeBackend), KVConnector: constants.KVConnectorSGLang})

			req, err := http.NewRequestWithContext(testInfo.ctx, http.MethodPost, "http://"+testInfo.proxy.addr.String()+path, bytes.NewReader(rawBody))
			Expect(err).ToNot(HaveOccurred())
			if contentType != "" {
				req.Header.Set(reqcommon.HeaderContentType, contentType)
			}
			req.Header.Set(routing.PrefillEndpointHeader, prefillBackend.addr)

			resp, err := grpctest.NewH2CClient().Do(req)
			Expect(err).ToNot(HaveOccurred())
			defer resp.Body.Close()
			_, err = io.ReadAll(resp.Body)
			Expect(err).ToNot(HaveOccurred())

			Expect(resp.StatusCode).To(Equal(http.StatusOK))
			status, ok := grpcframe.Status(resp.Header)
			if !ok {
				status, ok = grpcframe.Status(resp.Trailer)
			}
			Expect(ok).To(BeTrue())
			Expect(status).To(Equal(strconv.FormatUint(uint64(wantCode), 10)))
			Expect(prefillBackend.RequestCount()).To(Equal(0))
			Expect(decodeBackend.RequestCount()).To(Equal(0))
		},
		Entry("truncated frame header", sglangapiv1.SglangService_Generate_FullMethodName, grpcframe.MediaType,
			[]byte{0x00, 0x01}, codes.InvalidArgument),
		Entry("header declares more bytes than sent", sglangapiv1.SglangService_Generate_FullMethodName, grpcframe.MediaType,
			[]byte{0, 0, 0, 0, 10, 'a'}, codes.InvalidArgument),
		Entry("frame header exceeds max frame size", sglangapiv1.SglangService_Generate_FullMethodName, grpcframe.MediaType,
			[]byte{0x00, 0xff, 0xff, 0xff, 0xff}, codes.ResourceExhausted),
		Entry("compressed frame", sglangapiv1.SglangService_Generate_FullMethodName, grpcframe.MediaType,
			compressedFrame, codes.Unimplemented),
		Entry("corrupt protobuf payload", sglangapiv1.SglangService_Generate_FullMethodName, grpcframe.MediaType,
			func() []byte {
				framed, err := grpcframe.FramePayload([]byte{0xff, 0xff, 0xff})
				Expect(err).ToNot(HaveOccurred())
				return framed
			}(), codes.InvalidArgument),
		Entry("trailing bytes after first frame", sglangapiv1.SglangService_Generate_FullMethodName, grpcframe.MediaType,
			func() []byte {
				framed, err := grpcframe.MarshalProto(&sglangapiv1.GenerateRequest{})
				Expect(err).ToNot(HaveOccurred())
				return append(framed, framed...)
			}(), codes.InvalidArgument),
		// The next two entries pin each half of the gRPC check in handleSGLang:
		// the JSON path would answer HTTP 400 without a grpc-status.
		Entry("Generate path without a gRPC content type", sglangapiv1.SglangService_Generate_FullMethodName, "",
			compressedFrame, codes.Unimplemented),
		Entry("JSON generate path with a gRPC content type", reqcommon.PathSGLangGenerate, grpcframe.MediaType,
			compressedFrame, codes.Unimplemented),
	)
})

type mockSGLangGRPCServer struct {
	sglangapiv1.UnimplementedSglangServiceServer
	addr      string
	grpcSrv   *grpc.Server
	responses []string

	mu   sync.Mutex
	reqs []*sglangapiv1.GenerateRequest
}

func newMockSGLangGRPCServer(responses []string) *mockSGLangGRPCServer {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	Expect(err).ToNot(HaveOccurred())

	m := &mockSGLangGRPCServer{
		addr:      ln.Addr().String(),
		grpcSrv:   grpc.NewServer(),
		responses: responses,
	}
	sglangapiv1.RegisterSglangServiceServer(m.grpcSrv, m)
	go func() {
		_ = m.grpcSrv.Serve(ln)
	}()
	return m
}

func (m *mockSGLangGRPCServer) Stop() {
	m.grpcSrv.Stop()
}

func (m *mockSGLangGRPCServer) RequestCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.reqs)
}

func (m *mockSGLangGRPCServer) LastRequest() *sglangapiv1.GenerateRequest {
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(m.reqs) == 0 {
		return nil
	}
	return m.reqs[len(m.reqs)-1]
}

func (m *mockSGLangGRPCServer) Generate(req *sglangapiv1.GenerateRequest, stream grpc.ServerStreamingServer[sglangapiv1.GenerateStreamItem]) error {
	m.mu.Lock()
	m.reqs = append(m.reqs, proto.Clone(req).(*sglangapiv1.GenerateRequest))
	m.mu.Unlock()

	for _, text := range m.responses {
		if err := stream.Send(&sglangapiv1.GenerateStreamItem{
			Item: &sglangapiv1.GenerateStreamItem_Frame{
				Frame: &sglangapiv1.GenerateResponse{
					Text: text,
				},
			},
		}); err != nil {
			return err
		}
	}
	return nil
}

// Every decode sidecar sends rooms to the same prefill pods, so rooms must not
// repeat across concurrent requests, and they must stay exact in JSON decoders
// that read numbers as float64.
func TestGenerateSGLangRoomIDIsUniqueAndFloat64Exact(t *testing.T) {
	s := &Server{}
	seen := make(map[int64]struct{}, 10000)
	for range 10000 {
		room := s.generateSGLangRoomID()
		require.GreaterOrEqual(t, room, int64(0))
		require.Less(t, room, int64(1<<53))
		_, dup := seen[room]
		require.False(t, dup, "room %d repeated", room)
		seen[room] = struct{}{}
	}
}

// Serves one SGLang gRPC request through the sidecar routes with the given legs.
func serveSGLangGRPC(ctx context.Context, t *testing.T, frame []byte, prefillRank, decodeRank *int64, prefill, decode http.HandlerFunc) *httptest.ResponseRecorder {
	t.Helper()
	decoderURL, err := url.Parse("http://127.0.0.1:8000")
	require.NoError(t, err)
	s := NewProxy(Config{DecoderURL: decoderURL, KVConnector: constants.KVConnectorSGLang})
	s.allowlistValidator = &AllowlistValidator{}
	s.prefillerProxies.Add("127.0.0.1:9000", prefill)
	req := httptest.NewRequestWithContext(ctx, http.MethodPost, sglangapiv1.SglangService_Generate_FullMethodName, bytes.NewReader(frame))
	req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
	req.Header.Set(routing.PrefillEndpointHeader, "127.0.0.1:9000")
	if prefillRank != nil {
		req.Header.Set(routing.PrefillDataParallelRankHeader, strconv.FormatInt(*prefillRank, 10))
	}
	if decodeRank != nil {
		req.Header.Set(routing.DataParallelRankHeader, strconv.FormatInt(*decodeRank, 10))
	}
	routes := s.createRoutes()
	s.decoderProxy = decode // createRoutes installs its own
	rec := httptest.NewRecorder()
	routes.ServeHTTP(rec, req)
	return rec
}

type sglangLeg struct {
	body, replay  []byte
	contentLength int64
	err           error
}

// Each leg receives the client payload followed by its own bootstrap fields,
// and can replay it, while the other leg reads the shared payload.
func TestSGLangGRPCLegWireBytes(t *testing.T) {
	payload, err := proto.Marshal(&sglangapiv1.GenerateRequest{
		Stream: proto.Bool(true),
		Text:   &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "prompt"}},
	})
	require.NoError(t, err)
	emptyPayload, err := proto.Marshal(&sglangapiv1.GenerateRequest{})
	require.NoError(t, err)
	optInt := func(v int64) *sglangapiv1.OptionalInt64OrList {
		return &sglangapiv1.OptionalInt64OrList{Value: &sglangapiv1.OptionalInt64OrList_One{One: &sglangapiv1.OptionalInt64{Value: &v}}}
	}
	cases := []struct {
		name                    string
		prefillRank, decodeRank *int64
		payload                 []byte
	}{
		{name: "equal_ranks", prefillRank: proto.Int64(3), decodeRank: proto.Int64(3), payload: payload},
		{name: "different_ranks", prefillRank: proto.Int64(3), decodeRank: proto.Int64(1), payload: payload},
		{name: "prefill_only_rank", prefillRank: proto.Int64(3), payload: payload},
		{name: "decode_only_rank", decodeRank: proto.Int64(1), payload: payload},
		{name: "no_ranks", payload: payload},
		{name: "empty_payload", prefillRank: proto.Int64(3), decodeRank: proto.Int64(1), payload: emptyPayload},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), concurrentPDTestWait)
			defer cancel()
			meet := make(chan struct{})
			capture := func(out chan<- sglangLeg, leg string) http.HandlerFunc {
				return func(w http.ResponseWriter, r *http.Request) {
					select {
					case meet <- struct{}{}:
					case <-meet:
					case <-ctx.Done():
					}
					body, bodyErr := io.ReadAll(r.Body)
					again, getErr := r.GetBody()
					if getErr != nil {
						again = http.NoBody
					}
					replay, replayErr := io.ReadAll(again)
					out <- sglangLeg{body: body, replay: replay, contentLength: r.ContentLength, err: errors.Join(bodyErr, getErr, replayErr)}
					w.Header().Set("X-Leg", leg)
					w.Header().Set(grpcframe.HeaderStatus, grpcframe.StatusOK)
					w.WriteHeader(http.StatusOK)
				}
			}
			prefillOut, decodeOut := make(chan sglangLeg, 1), make(chan sglangLeg, 1)
			rec := serveSGLangGRPC(ctx, t, grpctest.FramePayload(t, tc.payload), tc.prefillRank, tc.decodeRank, capture(prefillOut, "prefill"), capture(decodeOut, "decode"))
			require.NoError(t, ctx.Err(), "both legs must run concurrently")
			resp := rec.Result()
			defer resp.Body.Close()
			require.Equal(t, http.StatusOK, resp.StatusCode)
			require.Equal(t, grpcframe.StatusOK, resp.Header.Get(grpcframe.HeaderStatus))
			require.Equal(t, "decode", resp.Header.Get("X-Leg"))
			var prefill, decode sglangLeg
			select {
			case prefill = <-prefillOut:
			case <-ctx.Done():
				t.Fatal("missing prefill result")
			}
			select {
			case decode = <-decodeOut:
			case <-ctx.Done():
				t.Fatal("missing decode result")
			}

			require.NoError(t, prefill.err)
			var sent sglangapiv1.GenerateRequest
			grpctest.Unmarshal(t, prefill.body, &sent)
			for _, want := range []struct {
				name string
				leg  sglangLeg
				rank *int64
			}{{"prefill", prefill, tc.prefillRank}, {"decode", decode, tc.decodeRank}} {
				suffix, err := proto.Marshal(&sglangapiv1.GenerateRequest{
					BootstrapHost: &sglangapiv1.OptionalStringOrList{Value: &sglangapiv1.OptionalStringOrList_One{
						One: &sglangapiv1.OptionalString{Value: proto.String("127.0.0.1")}}},
					BootstrapPort:       optInt(int64(sglangBootstrapPort)),
					BootstrapRoom:       optInt(sent.GetBootstrapRoom().GetOne().GetValue()),
					RoutedDpRank:        want.rank,
					DisaggPrefillDpRank: tc.prefillRank,
				})
				require.NoError(t, err)
				expected := grpctest.FramePayload(t, append(bytes.Clone(tc.payload), suffix...))
				require.NoError(t, want.leg.err, want.name)
				require.Equal(t, expected, want.leg.body, want.name)
				require.Equal(t, expected, want.leg.replay, "%s GetBody", want.name)
				require.Equal(t, int64(len(expected)), want.leg.contentLength, want.name)
			}
		})
	}
}

// Dispatching both legs must not cost a copy of the prompt beyond reading it.
func TestSGLangGRPCLegsDoNotCopyPayload(t *testing.T) {
	const size = 8 << 20
	payload, err := proto.Marshal(&sglangapiv1.GenerateRequest{
		Text: &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: strings.Repeat("p", size)}},
	})
	require.NoError(t, err)
	frame := grpctest.FramePayload(t, payload)
	for _, tc := range []struct {
		name                    string
		prefillRank, decodeRank *int64
	}{
		{name: "equal_ranks", prefillRank: proto.Int64(3), decodeRank: proto.Int64(3)},
		{name: "different_ranks", prefillRank: proto.Int64(3), decodeRank: proto.Int64(1)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), time.Minute)
			defer cancel()
			received := make(chan int64, 2)
			drain := func(w http.ResponseWriter, r *http.Request) {
				n, _ := io.Copy(io.Discard, r.Body)
				w.Header().Set(grpcframe.HeaderStatus, grpcframe.StatusOK)
				w.WriteHeader(http.StatusOK)
				received <- n
			}
			handled := allocedBytesPerRun(func() {
				serveSGLangGRPC(ctx, t, frame, tc.prefillRank, tc.decodeRank, drain, drain)
				for range 2 {
					select {
					case n := <-received:
						require.Greater(t, n, int64(len(frame)))
					case <-ctx.Done():
						require.FailNow(t, "leg did not run")
					}
				}
			})
			read := allocedBytesPerRun(func() {
				req := httptest.NewRequest(http.MethodPost, "/", bytes.NewReader(frame))
				_, _, err := grpcframe.ReadUnaryRequest(req, grpcframe.MaxPayloadLen)
				require.NoError(t, err)
			})
			extra := int64(handled) - int64(read) //#nosec G115 -- allocation counts fit int64
			t.Logf("handler %d, frame read %d, extra %d bytes per run", handled, read, extra)
			require.Less(t, extra, int64(size/2), "extra bytes allocated per request for a %d byte payload", size)
		})
	}
}

// Mean bytes allocated by f, after a warm-up run.
func allocedBytesPerRun(f func()) uint64 {
	const runs = 5
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
	f()
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	for range runs {
		f()
	}
	runtime.ReadMemStats(&after)
	return (after.TotalAlloc - before.TotalAlloc) / runs
}

func BenchmarkHandleSGLangGRPC(b *testing.B) {
	sizes := []struct {
		name string
		size int
	}{
		{name: "24B", size: 24},
		{name: "1MiB", size: 1 << 20},
		{name: "8MiB", size: 8 << 20},
	}
	ranks := []struct {
		name                    string
		prefillRank, decodeRank string
	}{
		{name: "3to3", prefillRank: "3", decodeRank: "3"},
		{name: "3to1", prefillRank: "3", decodeRank: "1"},
		{name: "3to128", prefillRank: "3", decodeRank: "128"},
	}
	for _, sz := range sizes {
		for _, rk := range ranks {
			b.Run(sz.name+"/"+rk.name, func(b *testing.B) {
				frame, err := grpcframe.MarshalProto(&sglangapiv1.GenerateRequest{
					Text:   &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: strings.Repeat("p", sz.size)}},
					Stream: proto.Bool(true),
				})
				require.NoError(b, err)
				minDrain := int64(len(frame))
				s := NewProxy(Config{Port: "0", DecoderURL: &url.URL{Scheme: "http", Host: "decode:8000"}})
				handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					n, err := io.Copy(io.Discard, r.Body)
					if err != nil {
						b.Error("body read:", err)
						return
					}
					if n < minDrain {
						b.Errorf("handler drained %d bytes, want >= %d", n, minDrain)
					}
					w.Header().Set(grpcframe.HeaderStatus, grpcframe.StatusOK)
					w.WriteHeader(http.StatusOK)
				})
				s.prefillerProxies.Add("prefill:8000", handler)
				s.decoderProxy = handler
				ctx := context.WithValue(b.Context(), prefillDPRankKey, rk.prefillRank)
				b.ReportAllocs()
				b.SetBytes(int64(len(frame)))
				for b.Loop() {
					rec := httptest.NewRecorder()
					req := httptest.NewRequestWithContext(ctx, http.MethodPost, sglangapiv1.SglangService_Generate_FullMethodName, bytes.NewReader(frame))
					req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
					req.Header.Set(routing.DataParallelRankHeader, rk.decodeRank)
					s.handleSGLangGRPC(rec, req, "prefill:8000")
					if rec.Code != http.StatusOK {
						b.Errorf("HTTP %d, want 200", rec.Code)
					}
					if gs := rec.Header().Get(grpcframe.HeaderStatus); gs != grpcframe.StatusOK {
						b.Errorf("grpc-status %q, want %q", gs, grpcframe.StatusOK)
					}
				}
			})
		}
	}
}

var _ = DescribeTable("parseDPRank",
	func(raw string, want *int64) {
		got := parseDPRank(raw)
		if want == nil {
			Expect(got).To(BeNil())
			return
		}
		Expect(got).To(HaveValue(Equal(*want)))
	},
	Entry("a rank", "2", proto.Int64(2)),
	Entry("a rank with spaces", " 2 ", proto.Int64(2)),
	Entry("no value", "", nil),
	Entry("a negative number", "-1", nil),
	Entry("not a number", "one", nil),
)

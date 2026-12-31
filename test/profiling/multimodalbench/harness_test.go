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

// Package multimodalbench compares Coordinator + ext_proc against linked
// in-process proxy routing (pkg/epp/proxy) on large multimodal payloads
// (1 MiB, 16 MiB, and 64 MiB), reporting TTFT, process CPU, allocations,
// and the live heap while a request is in flight. It also compares them on
// concurrent chat requests with a long streamed response.
package multimodalbench

import (
	"bufio"
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/go-logr/logr"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline/builder"
	"github.com/llm-d/llm-d-router/pkg/coordinator/server"
	"github.com/llm-d/llm-d-router/pkg/epp/controller"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/proxy"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
	eppserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

const (
	// envoyBodyChunkBytes is the size of the body chunks the gateway sends to
	// ext_proc. It matches the 32 KiB per_connection_buffer_limit_bytes of the
	// standalone chart's Envoy listener, not envoy.BodyByteLimit, which is the
	// size of the chunks the EPP sends back.
	envoyBodyChunkBytes = 32 << 10

	// The ext_proc cluster of the standalone chart uses these HTTP/2 windows.
	envoyExtProcStreamWindow = 64 << 10
	envoyExtProcConnWindow   = 1 << 20

	benchModelName      = "bench-multimodal-model"
	benchTrustToken     = "in-process"
	benchMaxBodyMB      = 128
	benchMaxBodyBytes   = benchMaxBodyMB << 20
	benchMemoryLimit    = 1 << 30
	benchBodyTimeout    = 30 * time.Second
	benchRequestTimeout = 60 * time.Second

	contentChunkInterval = 2 * time.Millisecond
)

// The SSE frames the mock worker streams for a decode request: contentChunks
// copies of sseChunk1, then the usage frame sseChunk2, then sseDone. They are
// at package scope so TestStreamedChatTopologies can assert the exact body.
const (
	sseChunk1 = "data: {\"id\":\"cmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"" + benchModelName + "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"ok\"}}]}\n\n"
	sseChunk2 = "data: {\"id\":\"cmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"" + benchModelName + "\",\"choices\":[],\"usage\":{\"prompt_tokens\":1024,\"completion_tokens\":4,\"total_tokens\":1028}}\n\n"
	sseDone   = "data: [DONE]\n\n"
)

type topologyKind string

const (
	topologyExtProc topologyKind = "ext_proc"
	topologyLinked  topologyKind = "linked"
)

type routingMode string

const (
	modePassthrough  routingMode = "passthrough"
	modeDecode       routingMode = "decode"
	modeDisaggPD     routingMode = "disagg_pd"
	modeRenderDecode routingMode = "render_decode"
)

var allModes = []routingMode{modePassthrough, modeDecode, modeDisaggPD, modeRenderDecode}

// buildMultimodalChatBody returns a valid OpenAI /v1/chat/completions JSON body
// with an inline base64 image_url padded to targetBytes.
func buildMultimodalChatBody(targetBytes int) []byte {
	const prefix = `{"model":"` + benchModelName + `","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":[{"type":"text","text":"Describe this image."},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,`
	const suffix = `"}}]}]}`
	overhead := len(prefix) + len(suffix)
	padLen := max(targetBytes-overhead, 16)
	buf := make([]byte, 0, overhead+padLen)
	buf = append(buf, prefix...)
	const b64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
	for i := range padLen {
		buf = append(buf, b64[i%len(b64)])
	}
	buf = append(buf, suffix...)
	return buf
}

// buildChatBody returns a valid OpenAI /v1/chat/completions JSON body with a
// text prompt padded to targetBytes.
func buildChatBody(targetBytes int) []byte {
	const prefix = `{"model":"` + benchModelName + `","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"`
	const suffix = `"}]}`
	text := strings.Repeat("lorem ipsum ", targetBytes/len("lorem ipsum ")+1)
	return []byte(prefix + text[:max(targetBytes-len(prefix)-len(suffix), 1)] + suffix)
}

// benchDirector routes every scheduled request to a single mock worker pod.
type benchDirector struct {
	pod *fwkdl.EndpointMetadata
}

func (d *benchDirector) HandleRequest(_ context.Context, reqCtx *requestcontrol.RequestContext, body *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	reqCtx.IncomingModelName = benchModelName
	reqCtx.TargetModelName = benchModelName
	reqCtx.TargetEndpoint = net.JoinHostPort(d.pod.Address, d.pod.Port)
	reqCtx.TargetPod = d.pod
	reqCtx.SchedulingRequest = &fwksched.InferenceRequest{Body: body}
	return reqCtx, nil
}

func (d *benchDirector) HandleResponseHeader(_ context.Context, reqCtx *requestcontrol.RequestContext) *requestcontrol.RequestContext {
	return reqCtx
}

func (d *benchDirector) HandleResponseBody(_ context.Context, reqCtx *requestcontrol.RequestContext, _ bool) *requestcontrol.RequestContext {
	return reqCtx
}

func (d *benchDirector) HandleResponseEnd(_ context.Context, reqCtx *requestcontrol.RequestContext) *requestcontrol.RequestContext {
	return reqCtx
}

func (d *benchDirector) GetRandomEndpoint() *fwkdl.EndpointMetadata {
	return d.pod
}

// mockWorkerStats tracks request counts and body bytes received by the worker
// and the mock render service.
// When onBody is set, both call it after they read a request body and before
// they answer, while the rest of the path still holds the request.
// When contentChunks is set, the worker streams that many content chunks at
// contentChunkInterval instead of one.
type mockWorkerStats struct {
	renderHits  atomic.Int64
	prefillHits atomic.Int64
	decodeHits  atomic.Int64
	lastBytes   atomic.Int64
	onBody      atomic.Pointer[func()]

	contentChunks atomic.Int64
}

func startMockWorker(tb testing.TB) (*httptest.Server, *fwkdl.EndpointMetadata, *mockWorkerStats) {
	tb.Helper()
	stats := &mockWorkerStats{}
	const prefillResp = `{"id":"cmpl-prefill","object":"chat.completion","model":"` + benchModelName + `","choices":[{"index":0,"message":{"role":"assistant","content":""},"finish_reason":"length"}],"usage":{"prompt_tokens":1024,"completion_tokens":1,"total_tokens":1025},"kv_transfer_params":{"remote_block_ids":[1,2,3],"remote_engine_id":"prefill-worker-1","remote_host":"127.0.0.1","remote_port":5557}}`

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n, err := io.Copy(io.Discard, r.Body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		stats.lastBytes.Store(n)
		if onBody := stats.onBody.Load(); onBody != nil {
			(*onBody)()
		}

		if r.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhasePrefill {
			stats.prefillHits.Add(1)
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = io.WriteString(w, prefillResp)
			return
		}

		stats.decodeHits.Add(1)
		w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
		w.Header().Set("Cache-Control", "no-cache")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)
		for i := range max(stats.contentChunks.Load(), 1) {
			if i > 0 {
				time.Sleep(contentChunkInterval)
			}
			_, _ = io.WriteString(w, sseChunk1)
			if flusher != nil {
				flusher.Flush()
			}
		}
		_, _ = io.WriteString(w, sseChunk2)
		_, _ = io.WriteString(w, sseDone)
		if flusher != nil {
			flusher.Flush()
		}
	}))
	tb.Cleanup(srv.Close)

	host, port, err := net.SplitHostPort(srv.Listener.Addr().String())
	if err != nil {
		tb.Fatalf("split worker addr: %v", err)
	}
	pod := &fwkdl.EndpointMetadata{
		Address: host,
		Port:    port,
	}
	return srv, pod, stats
}

// startMockRenderer serves the render endpoint for a chat request with one
// image: 1024 prompt tokens, the image hash and its placeholder range.
func startMockRenderer(tb testing.TB, stats *mockWorkerStats) (url string) {
	tb.Helper()
	tokens := strings.TrimSuffix(strings.Repeat("7,", 1024), ",")
	resp := `{"token_ids":[` + tokens + `],"features":{"mm_hashes":{"image":["h"]},"mm_placeholders":{"image":[{"offset":1,"length":576}]}}}`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if _, err := io.Copy(io.Discard, r.Body); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if onBody := stats.onBody.Load(); onBody != nil {
			(*onBody)()
		}
		stats.renderHits.Add(1)
		w.Header().Set("Content-Type", reqcommon.ContentTypeJSON)
		_, _ = io.WriteString(w, resp)
	}))
	tb.Cleanup(srv.Close)
	return srv.URL
}

// newBenchPlugins returns the plugins of an EPP that routes on tokens. The linked
// EPP looks at them to decide whether it can reuse the request that the
// Coordinator has parsed. The mock directors run none of them.
func newBenchPlugins(tb testing.TB) fwkplugin.HandlePlugins {
	tb.Helper()
	handle := fwkplugin.NewEppHandle(tb.Context(), nil)
	params := json.NewDecoder(strings.NewReader(`{"modelName":"` + benchModelName + `","vllm":{"url":"http://render"}}`))
	producer, err := tokenizer.PluginFactory(tokenizer.PluginType, params, handle)
	if err != nil {
		tb.Fatalf("new token-producer: %v", err)
	}
	handle.AddPlugin(tokenizer.PluginType, producer)
	return handle
}

func newBenchEngine(tb testing.TB, pod *fwkdl.EndpointMetadata, spanKind trace.SpanKind) *engine.Engine {
	tb.Helper()
	registry := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard())
	cfg := engine.DefaultConfig()
	cfg.MaxRequestBodySize = benchMaxBodyBytes
	cfg.RequestBodyMemoryLimit = benchMemoryLimit
	return engine.NewWithDependencies(engine.Dependencies{
		Director:       &benchDirector{pod: pod},
		ParserRegistry: registry,
		PluginHandle:   newBenchPlugins(tb),
		SpanKind:       spanKind,
		Config:         cfg,
	})
}

// extProcGateway emulates Envoy's HTTP gateway plus the FULL_DUPLEX_STREAMED
// ext_proc gRPC hop to an EPP ext_proc server on localhost.
type extProcGateway struct {
	grpcConn   *grpc.ClientConn
	httpServer *httptest.Server
}

func startExtProcGateway(tb testing.TB, eng *engine.Engine, podTransport *http.Transport) *extProcGateway {
	tb.Helper()

	grpcLis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		tb.Fatalf("listen ext_proc grpc: %v", err)
	}
	// Serve ext_proc as cmd/epp does: TLS with a self-signed certificate, and
	// the server options and receive windows of the real runner.
	opts := eppserver.NewOptions()
	opts.RequestBodyTimeout = benchBodyTimeout
	runner := eppserver.NewExtProcServerRunner(opts, controller.NewDefaultControllerConfig(), eng)
	runner.GrpcListener = grpcLis
	srvCtx, cancelSrv := context.WithCancel(context.Background())
	srvDone := make(chan struct{})
	go func() {
		defer close(srvDone)
		_ = runner.AsRunnable(logr.Discard()).Start(srvCtx)
	}()
	stopSrv := func() {
		cancelSrv()
		<-srvDone
	}

	// Dial like the ext_proc cluster of the standalone chart's Envoy.
	grpcConn, err := grpc.NewClient(
		grpcLis.Addr().String(),
		// The EPP serves a self-signed certificate on loopback.
		grpc.WithTransportCredentials(credentials.NewTLS(&tls.Config{
			InsecureSkipVerify: true, //nolint:gosec // G402: loopback test server with a self-signed certificate.
			MinVersion:         tls.VersionTLS12,
		})),
		grpc.WithInitialWindowSize(envoyExtProcStreamWindow),
		grpc.WithInitialConnWindowSize(envoyExtProcConnWindow),
		grpc.WithDefaultCallOptions(
			grpc.MaxCallRecvMsgSize(benchMaxBodyBytes),
			grpc.MaxCallSendMsgSize(benchMaxBodyBytes),
		),
	)
	if err != nil {
		stopSrv()
		tb.Fatalf("dial ext_proc grpc: %v", err)
	}
	epClient := extProcPb.NewExternalProcessorClient(grpcConn)
	podClient := &http.Client{Transport: podTransport}

	httpSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := handleExtProcRequest(w, r, epClient, podClient); err != nil {
			http.Error(w, err.Error(), http.StatusBadGateway)
		}
	}))

	gw := &extProcGateway{
		grpcConn:   grpcConn,
		httpServer: httpSrv,
	}
	tb.Cleanup(func() {
		httpSrv.Close()
		_ = grpcConn.Close()
		stopSrv()
	})
	return gw
}

func handleExtProcRequest(w http.ResponseWriter, r *http.Request, epClient extProcPb.ExternalProcessorClient, podClient *http.Client) error {
	ctx := r.Context()
	stream, err := epClient.Process(ctx)
	if err != nil {
		return fmt.Errorf("open ext_proc stream: %w", err)
	}

	reqHeaders := make([]*configPb.HeaderValue, 0, len(r.Header)+4)
	reqHeaders = append(reqHeaders,
		&configPb.HeaderValue{Key: ":method", RawValue: []byte(r.Method)},
		&configPb.HeaderValue{Key: ":path", RawValue: []byte(r.URL.RequestURI())},
		&configPb.HeaderValue{Key: ":scheme", RawValue: []byte("http")},
		&configPb.HeaderValue{Key: ":authority", RawValue: []byte(r.Host)},
	)
	for k, vals := range r.Header {
		lk := strings.ToLower(k)
		for _, v := range vals {
			reqHeaders = append(reqHeaders, &configPb.HeaderValue{Key: lk, RawValue: []byte(v)})
		}
	}

	if err := stream.Send(&extProcPb.ProcessingRequest{
		Request: &extProcPb.ProcessingRequest_RequestHeaders{
			RequestHeaders: &extProcPb.HttpHeaders{
				Headers:     &configPb.HeaderMap{Headers: reqHeaders},
				EndOfStream: false,
			},
		},
	}); err != nil {
		return fmt.Errorf("send request headers: %w", err)
	}

	// Stream the HTTP body into ext_proc in Envoy-sized chunks.
	chunkBuf := make([]byte, envoyBodyChunkBytes)
	for {
		n, readErr := r.Body.Read(chunkBuf)
		eos := errors.Is(readErr, io.EOF)
		if readErr != nil && !eos {
			return fmt.Errorf("read request body: %w", readErr)
		}
		if n > 0 || eos {
			payload := make([]byte, n)
			copy(payload, chunkBuf[:n])
			if err := stream.Send(&extProcPb.ProcessingRequest{
				Request: &extProcPb.ProcessingRequest_RequestBody{
					RequestBody: &extProcPb.HttpBody{
						Body:        payload,
						EndOfStream: eos,
					},
				},
			}); err != nil {
				return fmt.Errorf("send request body chunk: %w", err)
			}
		}
		if eos {
			break
		}
	}

	// Receive mutated headers and chunked request body from EPP.
	outHeaders := r.Header.Clone()
	var targetEndpoint string
	var forwardBody bytes.Buffer
	if r.ContentLength > 0 {
		forwardBody.Grow(int(r.ContentLength))
	}

	gotHeaders := false
	for {
		resp, err := stream.Recv()
		if err != nil {
			return fmt.Errorf("recv request phase: %w", err)
		}
		switch v := resp.GetResponse().(type) {
		case *extProcPb.ProcessingResponse_ImmediateResponse:
			// The bench director never rejects a request.
			return fmt.Errorf("unexpected ext_proc immediate response: %v", v.ImmediateResponse.GetStatus().GetCode())
		case *extProcPb.ProcessingResponse_RequestHeaders:
			gotHeaders = true
			hm := v.RequestHeaders.GetResponse().GetHeaderMutation()
			for _, rm := range hm.GetRemoveHeaders() {
				outHeaders.Del(rm)
			}
			for _, set := range hm.GetSetHeaders() {
				k := set.GetHeader().GetKey()
				val := string(set.GetHeader().GetRawValue())
				if strings.EqualFold(k, metadata.DestinationEndpointKey) {
					targetEndpoint = val
				}
				outHeaders.Set(k, val)
			}
		case *extProcPb.ProcessingResponse_RequestBody:
			sr := v.RequestBody.GetResponse().GetBodyMutation().GetStreamedResponse()
			if len(sr.GetBody()) > 0 {
				forwardBody.Write(sr.GetBody())
			}
			if sr.GetEndOfStream() {
				goto forwardUpstream
			}
		}
	}

forwardUpstream:
	if !gotHeaders || targetEndpoint == "" {
		return errors.New("ext_proc did not return a destination endpoint")
	}

	outURL := "http://" + targetEndpoint + r.URL.RequestURI()
	outReq, err := http.NewRequestWithContext(ctx, r.Method, outURL, bytes.NewReader(forwardBody.Bytes()))
	if err != nil {
		return fmt.Errorf("build upstream request: %w", err)
	}
	outReq.Header = outHeaders
	outReq.Header.Del("Content-Length")
	outReq.ContentLength = int64(forwardBody.Len())

	upResp, err := podClient.Do(outReq)
	if err != nil {
		return fmt.Errorf("dial worker: %w", err)
	}
	defer func() { _ = upResp.Body.Close() }()

	// Send response headers through ext_proc.
	respHeaders := make([]*configPb.HeaderValue, 0, len(upResp.Header)+1)
	respHeaders = append(respHeaders, &configPb.HeaderValue{
		Key:      ":status",
		RawValue: []byte(strconv.Itoa(upResp.StatusCode)),
	})
	for k, vals := range upResp.Header {
		lk := strings.ToLower(k)
		for _, v := range vals {
			respHeaders = append(respHeaders, &configPb.HeaderValue{Key: lk, RawValue: []byte(v)})
		}
	}
	if err := stream.Send(&extProcPb.ProcessingRequest{
		Request: &extProcPb.ProcessingRequest_ResponseHeaders{
			ResponseHeaders: &extProcPb.HttpHeaders{
				Headers:     &configPb.HeaderMap{Headers: respHeaders},
				EndOfStream: false,
			},
		},
	}); err != nil {
		return fmt.Errorf("send response headers: %w", err)
	}

	respHdrMsg, err := stream.Recv()
	if err != nil {
		return fmt.Errorf("recv response headers: %w", err)
	}
	clientHdr := w.Header()
	for k, vals := range upResp.Header {
		for _, v := range vals {
			clientHdr.Add(k, v)
		}
	}
	if hm := respHdrMsg.GetResponseHeaders().GetResponse().GetHeaderMutation(); hm != nil {
		for _, rm := range hm.GetRemoveHeaders() {
			clientHdr.Del(rm)
		}
		for _, set := range hm.GetSetHeaders() {
			clientHdr.Set(set.GetHeader().GetKey(), string(set.GetHeader().GetRawValue()))
		}
	}
	w.WriteHeader(upResp.StatusCode)
	flusher, _ := w.(http.Flusher)

	// Stream response body chunks through ext_proc.
	respBuf := make([]byte, envoyBodyChunkBytes)
	for {
		n, readErr := upResp.Body.Read(respBuf)
		eos := errors.Is(readErr, io.EOF)
		if readErr != nil && !eos {
			return fmt.Errorf("read upstream response: %w", readErr)
		}
		if n > 0 || eos {
			payload := make([]byte, n)
			copy(payload, respBuf[:n])
			if err := stream.Send(&extProcPb.ProcessingRequest{
				Request: &extProcPb.ProcessingRequest_ResponseBody{
					ResponseBody: &extProcPb.HttpBody{
						Body:        payload,
						EndOfStream: eos,
					},
				},
			}); err != nil {
				return fmt.Errorf("send response body: %w", err)
			}
			for {
				msg, err := stream.Recv()
				if err != nil {
					return fmt.Errorf("recv response body: %w", err)
				}
				sr := msg.GetResponseBody().GetResponse().GetBodyMutation().GetStreamedResponse()
				if len(sr.GetBody()) > 0 {
					if _, err := w.Write(sr.GetBody()); err != nil {
						return err
					}
					if flusher != nil {
						flusher.Flush()
					}
				}
				if !eos || sr.GetEndOfStream() {
					break
				}
			}
		}
		if eos {
			break
		}
	}

	_ = stream.CloseSend()
	return nil
}

type benchHarness struct {
	baseURL string
	client  *http.Client
	stats   *mockWorkerStats
}

func startHarness(tb testing.TB, topo topologyKind, mode routingMode) *benchHarness {
	tb.Helper()

	_, pod, stats := startMockWorker(tb)
	podTransport := &http.Transport{
		MaxIdleConns:          1000,
		MaxIdleConnsPerHost:   16,
		IdleConnTimeout:       90 * time.Second,
		ResponseHeaderTimeout: benchRequestTimeout,
	}
	tb.Cleanup(podTransport.CloseIdleConnections)

	spanKind := trace.SpanKindServer
	if topo == topologyLinked {
		spanKind = trace.SpanKindInternal
	}
	eng := newBenchEngine(tb, pod, spanKind)

	var gwClient *gateway.Client
	switch topo {
	case topologyExtProc:
		gw := startExtProcGateway(tb, eng, podTransport)
		gwClient = gateway.New(config.GatewayConfig{
			Address:             gw.httpServer.URL,
			Timeout:             benchRequestTimeout,
			MaxIdleConnsPerHost: 16,
			IdleConnTimeout:     90 * time.Second,
		})
	case topologyLinked:
		rt := proxy.NewRoundTripper(eng, proxy.Config{
			PodTransport:  podTransport,
			BackendScheme: "http",
			HeaderTimeout: benchRequestTimeout,
			TrustToken:    benchTrustToken,
		})
		// The EPP reuses what a trusted caller has rendered, parsed and scanned.
		gwClient = gateway.NewWithRoundTripper(rt, "http://in-process", gateway.WithInProcessTrustToken(benchTrustToken))
	default:
		tb.Fatalf("unknown topology %q", topo)
	}

	cfg := &config.Config{
		Server: config.ServerConfig{
			MaxRequestBodySize: benchMaxBodyMB,
		},
	}
	switch mode {
	case modePassthrough:
		// Empty steps enables pure passthroughHandler.
	case modeDecode:
		cfg.Pipeline = config.PipelineConfig{
			KVConnector: kv.None,
			Steps:       []config.StepConfig{{Type: "decode"}},
		}
	case modeDisaggPD:
		cfg.Pipeline = config.PipelineConfig{
			KVConnector: kv.NIXL,
			Steps: []config.StepConfig{
				{Type: "prefill"},
				{Type: "decode"},
			},
		}
	case modeRenderDecode:
		cfg.Pipeline = config.PipelineConfig{
			KVConnector: kv.None,
			Steps: []config.StepConfig{
				{Type: "replace-media-urls"},
				{Type: "render", Params: map[string]any{"address": startMockRenderer(tb, stats), "mm_payload": "none"}},
				{Type: "decode"},
			},
		}
	default:
		tb.Fatalf("unknown routing mode %q", mode)
	}

	baseURL := startCoordinator(tb, cfg, gwClient)

	clientTransport := &http.Transport{
		MaxIdleConns:        16,
		MaxIdleConnsPerHost: 16,
		IdleConnTimeout:     90 * time.Second,
	}
	tb.Cleanup(clientTransport.CloseIdleConnections)

	return &benchHarness{
		baseURL: baseURL,
		client:  &http.Client{Transport: clientTransport, Timeout: benchRequestTimeout},
		stats:   stats,
	}
}

// startCoordinator serves a Coordinator that sends its calls through gwClient.
func startCoordinator(tb testing.TB, cfg *config.Config, gwClient *gateway.Client) (baseURL string) {
	tb.Helper()

	p, err := builder.Build(cfg, gwClient)
	if err != nil {
		tb.Fatalf("build pipeline: %v", err)
	}

	srv, err := server.New(cfg.Server, p, gwClient)
	if err != nil {
		tb.Fatalf("new coordinator server: %v", err)
	}

	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		tb.Fatalf("listen coordinator: %v", err)
	}
	srvCtx, cancel := context.WithCancel(context.Background())
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		_ = srv.Serve(srvCtx, lis)
	}()
	tb.Cleanup(func() {
		cancel()
		shutCtx, shutCancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer shutCancel()
		_ = srv.Shutdown(shutCtx)
		wg.Wait()
	})
	return "http://" + lis.Addr().String()
}

// doStreamingRequest posts body to /v1/chat/completions and measures time to
// first SSE data line (TTFT) and full stream completion.
func doStreamingRequest(ctx context.Context, client *http.Client, baseURL string, body []byte) (ttft, total time.Duration, err error) {
	start := time.Now()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, baseURL+reqcommon.PathChatCompletions, bytes.NewReader(body))
	if err != nil {
		return 0, 0, err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := client.Do(req)
	if err != nil {
		return 0, 0, err
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusOK {
		errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return 0, 0, fmt.Errorf("unexpected status %d: %s", resp.StatusCode, string(errBody))
	}

	scanner := bufio.NewScanner(resp.Body)
	gotFirst := false
	for scanner.Scan() {
		line := scanner.Text()
		if !gotFirst && strings.HasPrefix(line, "data:") {
			ttft = time.Since(start)
			gotFirst = true
		}
	}
	if err := scanner.Err(); err != nil {
		return 0, 0, err
	}
	if !gotFirst {
		return 0, 0, errors.New("stream ended before first SSE data chunk")
	}
	return ttft, time.Since(start), nil
}

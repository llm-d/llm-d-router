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

// Package loopbackbench measures what the pod-local server.loopback hop of the
// Coordinator adds to a streamed request. It sends a text request that goes
// through a frontend and the callback listener, and the same token request
// straight to the Coordinator, both to one mock worker.
package loopbackbench

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"golang.org/x/sync/errgroup"
	"google.golang.org/grpc/codes"
	"google.golang.org/protobuf/proto"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline/builder"
	"github.com/llm-d/llm-d-router/pkg/coordinator/server"
	fwknet "github.com/llm-d/llm-d-router/test/framework/net"
)

const (
	benchModel     = "bench-loopback-model"
	requestTimeout = 60 * time.Second

	// The mock worker streams responseChunks chunks of one token each,
	// chunkInterval apart, which is 50 tokens/s per request.
	responseChunks = 32
	chunkInterval  = 20 * time.Millisecond
)

// epoch is the start of the clock that the mock worker stamps its chunks with.
var epoch = time.Now()

// sample holds the timings of one streamed request. request is the time from
// the client send until the worker has the request, and chunks the time from
// each worker write until the client has that chunk.
type sample struct {
	request time.Duration
	chunks  []time.Duration
}

func (s *sample) add(start, received time.Time, stamp time.Duration) {
	if len(s.chunks) == 0 {
		s.request = epoch.Add(stamp).Sub(start)
	}
	s.chunks = append(s.chunks, received.Sub(epoch.Add(stamp)))
}

type harness struct {
	addr   string // public listener of the Coordinator
	text   []byte // chat request for the loopback path
	tokens []byte // framed GenerateRequest, sent by the client or the frontend
	http1  *http.Client
	h2c    *http.Client

	frontendCalls atomic.Int64
	workerCalls   atomic.Int64
	workerBody    atomic.Pointer[[]byte] // framed request of the last worker call
}

// startHarness runs a Coordinator with server.loopback and a [decode] pipeline
// between a mock frontend and a mock worker, all on 127.0.0.1.
func startHarness(tb testing.TB, promptTokens int) *harness {
	tb.Helper()
	log.SetLogger(logr.Discard())
	ids := make([]uint32, promptTokens)
	for i := range ids {
		ids[i] = uint32(i%100_000 + 1)
	}
	h := &harness{
		text: []byte(`{"model":"` + benchModel + `","stream":true,"messages":[{"role":"user","content":"` + strings.Repeat("word ", promptTokens) + `"}]}`),
		tokens: grpctest.Frame(tb, &vllmpb.GenerateRequest{
			Model:    benchModel,
			Prompt:   &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: ids}},
			Stopping: &vllmpb.StoppingCriteria{MaxNewTokens: responseChunks},
		}),
		http1: &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: 1000}, Timeout: requestTimeout},
		h2c:   grpctest.NewH2CClient(),
	}
	tb.Cleanup(h.http1.CloseIdleConnections)
	tb.Cleanup(h.h2c.CloseIdleConnections)

	port, err := fwknet.GetFreePort()
	require.NoError(tb, err)
	callback := net.JoinHostPort("127.0.0.1", strconv.Itoa(port))
	worker := grpctest.NewH2CServer(tb, http.HandlerFunc(h.serveWorker))
	frontend := httptest.NewServer(h.frontend(callback))
	tb.Cleanup(frontend.Close)

	cfg := &config.Config{
		Server: config.ServerConfig{Loopback: config.FrontendLoopbackConfig{
			Engine:       config.LoopbackEngineVLLM,
			FrontendAddr: frontend.Listener.Addr().String(),
			CallbackAddr: callback,
		}},
		Pipeline: config.PipelineConfig{
			KVConnector:    kv.None,
			WorkerProtocol: config.WorkerProtocolGRPC,
			Steps:          []config.StepConfig{{Type: "decode"}},
		},
	}
	gw := gateway.New(config.GatewayConfig{Address: worker.URL, Timeout: requestTimeout, MaxIdleConnsPerHost: 1000})
	pipe, err := builder.Build(cfg, gw)
	require.NoError(tb, err)
	srv, err := server.New(cfg.Server, pipe, gw, server.WithWorkerProtocol(config.WorkerProtocolGRPC))
	require.NoError(tb, err)
	public, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(tb, err)
	h.addr = public.Addr().String()

	done := make(chan error, 1)
	go func() { done <- srv.Serve(context.Background(), public) }()
	tb.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		assert.NoError(tb, srv.Shutdown(ctx))
		assert.ErrorIs(tb, <-done, http.ErrServerClosed)
	})
	return h
}

// serveWorker answers vllm.Inference/GenerateStream. The token IDs of each
// chunk hold the time the worker wrote it.
func (h *harness) serveWorker(w http.ResponseWriter, r *http.Request) {
	h.workerCalls.Add(1)
	body, code, err := grpcframe.ReadUnaryRequest(r, grpcframe.MaxPayloadLen)
	if err != nil {
		grpcframe.WriteError(w, code, err.Error())
		return
	}
	h.workerBody.Store(&body)
	w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
	rc := http.NewResponseController(w)
	for i := range responseChunks {
		if i > 0 {
			time.Sleep(chunkInterval)
		}
		stamp := uint64(time.Since(epoch))
		frame, err := grpcframe.MarshalProto(&vllmpb.GenerateResponse{Outputs: &vllmpb.SequenceOutput{
			NumTokens: 1, TokenIds: []uint32{uint32(stamp >> 32), uint32(stamp)},
		}})
		if err != nil {
			grpctest.WriteStatusTrailer(w, codes.Internal, err.Error())
			return
		}
		if _, err := w.Write(frame); err != nil {
			return
		}
		_ = rc.Flush()
	}
	grpctest.WriteStatusTrailer(w, codes.OK, "")
}

// frontend stands in for vllm-rs. It reads the text request, sends the token
// request to the callback listener, and writes one SSE event per chunk. It
// runs no chat template, tokenizer, or output parser.
func (h *harness) frontend(callback string) http.Handler {
	client := grpctest.NewH2CClient()
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		h.frontendCalls.Add(1)
		if _, err := io.Copy(io.Discard, r.Body); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		rc := http.NewResponseController(w)
		err := generateStream(r.Context(), client, callback, h.tokens, func(stamp time.Duration) error {
			w.Header().Set(reqcommon.HeaderContentType, reqcommon.MediaTypeEventStream)
			if _, err := fmt.Fprintf(w, "data: %d\n\n", stamp); err != nil {
				return err
			}
			return rc.Flush()
		})
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadGateway)
			return
		}
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	})
}

// generateStream calls vllm.Inference/GenerateStream on addr and passes the
// stamp of each chunk to onChunk.
func generateStream(ctx context.Context, client *http.Client, addr string, frame []byte, onChunk func(time.Duration) error) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://"+addr+vllmpb.Inference_GenerateStream_FullMethodName, bytes.NewReader(frame))
	if err != nil {
		return err
	}
	req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
	req.Header.Set(grpcframe.HeaderTE, "trailers")
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer func() { _ = resp.Body.Close() }()
	frames := grpcframe.NewReader(resp.Body, grpcframe.MaxPayloadLen)
	defer frames.Release()
	for {
		frame, err := frames.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return err
		}
		var msg vllmpb.GenerateResponse
		if err := proto.Unmarshal(frame[grpcframe.HeaderLen:], &msg); err != nil {
			return err
		}
		ids := msg.GetOutputs().GetTokenIds()
		if len(ids) != 2 {
			return fmt.Errorf("chunk without a stamp: %v", &msg)
		}
		if err := onChunk(time.Duration(uint64(ids[0])<<32 | uint64(ids[1]))); err != nil {
			return err
		}
	}
	if status, _ := grpcframe.Status(resp.Trailer); status != grpcframe.StatusOK {
		status, _ := grpcframe.Status(resp.Header)
		return fmt.Errorf("grpc-status %q: %s", status, grpcframe.Message(resp.Header))
	}
	return nil
}

// sendDirect sends the token request to the public listener.
func (h *harness) sendDirect(ctx context.Context) (sample, error) {
	s := sample{chunks: make([]time.Duration, 0, responseChunks)}
	start := time.Now()
	err := generateStream(ctx, h.h2c, h.addr, h.tokens, func(stamp time.Duration) error {
		s.add(start, time.Now(), stamp)
		return nil
	})
	return s, err
}

// sendLoopback sends the text request to the public listener.
func (h *harness) sendLoopback(ctx context.Context) (sample, error) {
	s := sample{chunks: make([]time.Duration, 0, responseChunks)}
	start := time.Now()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://"+h.addr+reqcommon.PathChatCompletions, bytes.NewReader(h.text))
	if err != nil {
		return s, err
	}
	req.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
	resp, err := h.http1.Do(req)
	if err != nil {
		return s, err
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return s, fmt.Errorf("status %d: %s", resp.StatusCode, body)
	}
	for scanner := bufio.NewScanner(resp.Body); scanner.Scan(); {
		received := time.Now()
		data, ok := reqcommon.SSEDataPayload(scanner.Bytes())
		if !ok {
			continue
		}
		if reqcommon.SSEIsDone(data) {
			return s, nil
		}
		stamp, err := strconv.ParseInt(string(data), 10, 64)
		if err != nil {
			return s, err
		}
		s.add(start, received, time.Duration(stamp))
	}
	return s, errors.New("the stream ended without [DONE]")
}

// run sends rounds requests on each of streams parallel streams and returns
// their timings. The streams start spread over one response, so neither their
// requests nor their chunks fall together.
func run(ctx context.Context, rounds, streams int, send func(context.Context) (sample, error)) ([]sample, error) {
	const response = (responseChunks - 1) * chunkInterval
	samples := make([]sample, rounds*streams)
	group, ctx := errgroup.WithContext(ctx)
	group.SetLimit(streams)
	for i := range samples {
		group.Go(func() (err error) {
			if i < streams {
				time.Sleep(response * time.Duration(i) / time.Duration(streams))
			}
			samples[i], err = send(ctx)
			return err
		})
	}
	return samples, group.Wait()
}

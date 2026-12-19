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

package handlers

import (
	"bytes"
	"context"
	"errors"
	"net/http"
	"strconv"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	envoyTypePb "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

type bodyBudgetDirector struct {
	mockDirector
	entered chan struct{}
	proceed chan struct{}
	calls   atomic.Int32
}

func (d *bodyBudgetDirector) HandleRequest(ctx context.Context, req *requestcontrol.RequestContext, _ *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	if d.calls.Add(1) == 1 {
		close(d.entered)
		select {
		case <-d.proceed:
		case <-ctx.Done():
			return req, ctx.Err()
		}
	}
	return req, nil
}

type stallingProcessServer struct {
	replayProcessServer
	onStall func()
}

func (m *stallingProcessServer) Recv() (*extProcPb.ProcessingRequest, error) {
	if len(m.reqs) > 0 {
		return m.replayProcessServer.Recv()
	}
	if m.onStall != nil {
		m.onStall()
	}
	<-m.ctx.Done()
	return nil, m.ctx.Err()
}

type tricklingProcessServer struct {
	replayProcessServer
	interval time.Duration
	sent     int
}

func (m *tricklingProcessServer) Recv() (*extProcPb.ProcessingRequest, error) {
	if m.sent > 0 {
		select {
		case <-time.After(m.interval):
		case <-m.ctx.Done():
			return nil, m.ctx.Err()
		}
	}
	m.sent++
	return m.replayProcessServer.Recv()
}

type slowDirector struct {
	mockDirector
	delay time.Duration
}

func (d *slowDirector) HandleRequest(ctx context.Context, req *requestcontrol.RequestContext, body *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	time.Sleep(d.delay)
	return d.mockDirector.HandleRequest(ctx, req, body)
}

func immediateStatus(responses []*extProcPb.ProcessingResponse) envoyTypePb.StatusCode {
	for _, resp := range responses {
		if immediate := resp.GetImmediateResponse(); immediate != nil {
			return immediate.GetStatus().GetCode()
		}
	}
	return 0
}

func newBudgetTestServer(director Director, limit int64) *StreamingServer {
	return newBudgetTestServerWith(director, limit, 0, 0)
}

func newBudgetTestServerWith(director Director, limit int64, maxBodySize int, timeout time.Duration) *StreamingServer {
	registry := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard())
	eng := engine.NewWithDependencies(engine.Dependencies{
		Config: engine.Config{
			MaxRequestBodySize:     maxBodySize,
			RequestBodyMemoryLimit: limit,
		},
		Director:       director,
		ParserRegistry: registry,
	})
	return newStreamingServerWithEngine(eng, 64<<10, timeout)
}

func TestRequestBodyBudgetRejectsConcurrentOverflow(t *testing.T) {
	const body = `{"model":"m","prompt":"hello"}`
	director := &bodyBudgetDirector{entered: make(chan struct{}), proceed: make(chan struct{})}
	server := newBudgetTestServerWith(director, int64(len(body)), len(body), 0)

	unblock := sync.OnceFunc(func() { close(director.proceed) })
	t.Cleanup(unblock)
	newStream := func() *replayProcessServer {
		return &replayProcessServer{
			ctx:  context.Background(),
			reqs: requestMessages(reqcommon.PathCompletions, []byte(body), 8),
		}
	}

	firstResult := make(chan error, 1)
	go func() { firstResult <- server.Process(newStream()) }()
	select {
	case <-director.entered:
	case err := <-firstResult:
		t.Fatalf("first request returned early: %v", err)
	case <-time.After(time.Second):
		t.Fatal("first request did not reach director")
	}

	second := newStream()
	require.NoError(t, server.Process(second))
	require.Equal(t, envoyTypePb.StatusCode_TooManyRequests, immediateStatus(second.sentResponses))
	require.EqualValues(t, len(body), server.requestBodyBudget.UsedBytes())

	unblock()
	require.NoError(t, <-firstResult)
	require.Zero(t, server.requestBodyBudget.UsedBytes())
	require.NoError(t, server.Process(newStream()))
	require.EqualValues(t, 2, director.calls.Load())
}

func TestRequestBodyBudgetStalledHeaderOnlyStreamsReserveZero(t *testing.T) {
	const body = `{"model":"m","prompt":"hello"}`
	server := newBudgetTestServer(&mockDirector{}, int64(len(body)))

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var ready sync.WaitGroup
	var wg sync.WaitGroup
	for range 100 {
		ready.Add(1)
		markReady := sync.OnceFunc(ready.Done)
		stream := &stallingProcessServer{
			replayProcessServer: replayProcessServer{
				ctx:  ctx,
				reqs: []*extProcPb.ProcessingRequest{newRequestHeaders(map[string]string{":path": reqcommon.PathCompletions})},
			},
			onStall: markReady,
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			defer markReady()
			_ = server.Process(stream)
		}()
	}
	ready.Wait()
	require.Zero(t, server.requestBodyBudget.UsedBytes())

	normal := &replayProcessServer{
		ctx:  context.Background(),
		reqs: requestMessages(reqcommon.PathCompletions, []byte(body), len(body)),
	}
	require.NoError(t, server.Process(normal))
	require.Zero(t, immediateStatus(normal.sentResponses))
	require.Zero(t, server.requestBodyBudget.UsedBytes())

	cancel()
	wg.Wait()
}

func TestRequestBodyBudgetHeaderFastRejects(t *testing.T) {
	t.Run("content-length exceeds max body size returns 413 even when budget is full", func(t *testing.T) {
		server := newBudgetTestServerWith(&mockDirector{}, 1024, 1024, 0)
		require.True(t, server.requestBodyBudget.TryReserve(1024))
		defer server.requestBodyBudget.Release(1024)

		stream := &replayProcessServer{
			ctx: context.Background(),
			reqs: []*extProcPb.ProcessingRequest{
				newRequestHeaders(map[string]string{
					":path":          reqcommon.PathCompletions,
					"content-length": strconv.Itoa(2048),
				}),
			},
		}
		require.NoError(t, server.Process(stream))
		require.Equal(t, envoyTypePb.StatusCode_PayloadTooLarge, immediateStatus(stream.sentResponses))
		require.EqualValues(t, 1024, server.requestBodyBudget.UsedBytes())
	})

	t.Run("content-length exceeds remaining budget returns 429", func(t *testing.T) {
		server := newBudgetTestServerWith(&mockDirector{}, 1024, 1024, 0)
		require.True(t, server.requestBodyBudget.TryReserve(600))
		defer server.requestBodyBudget.Release(600)

		stream := &replayProcessServer{
			ctx: context.Background(),
			reqs: []*extProcPb.ProcessingRequest{
				newRequestHeaders(map[string]string{
					":path":          reqcommon.PathCompletions,
					"content-length": strconv.Itoa(500),
				}),
			},
		}
		require.NoError(t, server.Process(stream))
		require.Equal(t, envoyTypePb.StatusCode_TooManyRequests, immediateStatus(stream.sentResponses))
		require.EqualValues(t, 600, server.requestBodyBudget.UsedBytes())
	})

	t.Run("content-length zero with EndOfStream false passes header check when budget is full", func(t *testing.T) {
		server := newBudgetTestServer(&mockDirector{}, 1024)
		require.True(t, server.requestBodyBudget.TryReserve(1024))
		defer server.requestBodyBudget.Release(1024)

		reqCtx := &RequestContext{
			RequestContext: requestcontrol.RequestContext{
				Request:  &requestcontrol.Request{Headers: make(map[string]string), Metadata: make(map[string]any)},
				Response: &requestcontrol.Response{Headers: make(map[string]string)},
			},
		}
		headers := newRequestHeaders(map[string]string{
			":path":          reqcommon.PathCompletions,
			"content-length": "0",
		}).Request.(*extProcPb.ProcessingRequest_RequestHeaders)
		require.NoError(t, server.HandleRequestHeaders(context.Background(), reqCtx, headers))

		// A peer that sends non-empty body bytes despite Content-Length: 0 is still rejected at chunk reservation.
		stream := &replayProcessServer{
			ctx: context.Background(),
			reqs: []*extProcPb.ProcessingRequest{
				newRequestHeaders(map[string]string{
					":path":          reqcommon.PathCompletions,
					"content-length": "0",
				}),
				{
					Request: &extProcPb.ProcessingRequest_RequestBody{
						RequestBody: &extProcPb.HttpBody{Body: []byte("unexpected"), EndOfStream: true},
					},
				},
			},
		}
		require.NoError(t, server.Process(stream))
		require.Equal(t, envoyTypePb.StatusCode_TooManyRequests, immediateStatus(stream.sentResponses))
		require.EqualValues(t, 1024, server.requestBodyBudget.UsedBytes())
	})

	t.Run("bodyless RequestHeaders EndOfStream succeeds when budget is full", func(t *testing.T) {
		server := newBudgetTestServer(&mockDirector{}, 1024)
		require.True(t, server.requestBodyBudget.TryReserve(1024))
		defer server.requestBodyBudget.Release(1024)

		headers := newRequestHeaders(map[string]string{":path": "/v1/models"})
		headers.GetRequestHeaders().EndOfStream = true
		stream := &replayProcessServer{
			ctx:  context.Background(),
			reqs: []*extProcPb.ProcessingRequest{headers},
		}
		require.NoError(t, server.Process(stream))
		require.Zero(t, immediateStatus(stream.sentResponses))
		require.EqualValues(t, 1024, server.requestBodyBudget.UsedBytes())
	})
}

func TestRequestBodyBudgetMidBodyRejectionsRollBackChunks(t *testing.T) {
	t.Run("mid-body budget overflow returns 429 and rolls back earlier chunks", func(t *testing.T) {
		server := newBudgetTestServerWith(&mockDirector{}, 100, 100, 0)
		require.True(t, server.requestBodyBudget.TryReserve(90))
		defer server.requestBodyBudget.Release(90)

		stream := &replayProcessServer{
			ctx: context.Background(),
			reqs: []*extProcPb.ProcessingRequest{
				newRequestHeaders(map[string]string{":path": reqcommon.PathCompletions}),
				{
					Request: &extProcPb.ProcessingRequest_RequestBody{
						RequestBody: &extProcPb.HttpBody{Body: []byte("12345678"), EndOfStream: false},
					},
				},
				{
					Request: &extProcPb.ProcessingRequest_RequestBody{
						RequestBody: &extProcPb.HttpBody{Body: []byte("12345678"), EndOfStream: true},
					},
				},
			},
		}
		require.NoError(t, server.Process(stream))
		require.Equal(t, envoyTypePb.StatusCode_TooManyRequests, immediateStatus(stream.sentResponses))
		require.EqualValues(t, 90, server.requestBodyBudget.UsedBytes())
	})

	t.Run("mid-body max size violation returns 413 and rolls back earlier chunks", func(t *testing.T) {
		server := newBudgetTestServerWith(&mockDirector{}, 1024, 16, 0)

		stream := &replayProcessServer{
			ctx: context.Background(),
			reqs: []*extProcPb.ProcessingRequest{
				newRequestHeaders(map[string]string{":path": reqcommon.PathCompletions}),
				{
					Request: &extProcPb.ProcessingRequest_RequestBody{
						RequestBody: &extProcPb.HttpBody{Body: []byte("1234567890"), EndOfStream: false},
					},
				},
				{
					Request: &extProcPb.ProcessingRequest_RequestBody{
						RequestBody: &extProcPb.HttpBody{Body: []byte("1234567890"), EndOfStream: true},
					},
				},
			},
		}
		require.NoError(t, server.Process(stream))
		require.Equal(t, envoyTypePb.StatusCode_PayloadTooLarge, immediateStatus(stream.sentResponses))
		require.Zero(t, server.requestBodyBudget.UsedBytes())
	})
}

func TestRequestBodyBudgetFinalEmptyChunkSucceedsAtFullBudget(t *testing.T) {
	const body = `{"model":"m","prompt":"hello"}`
	server := newBudgetTestServer(&mockDirector{}, int64(len(body)))

	reqs := requestMessages(reqcommon.PathCompletions, []byte(body), len(body))
	reqs[len(reqs)-1].GetRequestBody().EndOfStream = false
	reqs = append(reqs, &extProcPb.ProcessingRequest{
		Request: &extProcPb.ProcessingRequest_RequestBody{
			RequestBody: &extProcPb.HttpBody{EndOfStream: true},
		},
	})
	stream := &replayProcessServer{ctx: context.Background(), reqs: reqs}
	require.NoError(t, server.Process(stream))
	require.Zero(t, immediateStatus(stream.sentResponses))
	require.Zero(t, server.requestBodyBudget.UsedBytes())
}

func TestRequestBodyBudgetRejectsMessagesAfterEndOfBody(t *testing.T) {
	const body = `{"model":"m","prompt":"hello"}`

	t.Run("trailing request body", func(t *testing.T) {
		server := newBudgetTestServer(&mockDirector{}, 1024)
		reqs := requestMessages(reqcommon.PathCompletions, []byte(body), len(body))
		reqs = append(reqs, &extProcPb.ProcessingRequest{
			Request: &extProcPb.ProcessingRequest_RequestBody{
				RequestBody: &extProcPb.HttpBody{Body: []byte("extra"), EndOfStream: true},
			},
		})
		stream := &replayProcessServer{ctx: context.Background(), reqs: reqs}
		require.NoError(t, server.Process(stream))
		require.Equal(t, envoyTypePb.StatusCode_BadRequest, immediateStatus(stream.sentResponses))
		require.Zero(t, server.requestBodyBudget.UsedBytes())
	})

	t.Run("trailing request headers", func(t *testing.T) {
		server := newBudgetTestServer(&mockDirector{}, 1024)
		reqs := requestMessages(reqcommon.PathCompletions, []byte(body), len(body))
		reqs = append(reqs, newRequestHeaders(map[string]string{":path": reqcommon.PathCompletions}))
		stream := &replayProcessServer{ctx: context.Background(), reqs: reqs}
		require.NoError(t, server.Process(stream))
		require.Equal(t, envoyTypePb.StatusCode_BadRequest, immediateStatus(stream.sentResponses))
		require.Zero(t, server.requestBodyBudget.UsedBytes())
	})

	t.Run("duplicate request headers mid-body releases reserved bytes", func(t *testing.T) {
		server := newBudgetTestServer(&mockDirector{}, 1024)
		dupHeaders := newRequestHeaders(map[string]string{":path": reqcommon.PathCompletions})
		dupHeaders.GetRequestHeaders().EndOfStream = true
		reqs := []*extProcPb.ProcessingRequest{
			newRequestHeaders(map[string]string{":path": reqcommon.PathCompletions}),
			{
				Request: &extProcPb.ProcessingRequest_RequestBody{
					RequestBody: &extProcPb.HttpBody{Body: []byte("partial"), EndOfStream: false},
				},
			},
			dupHeaders,
		}
		stream := &replayProcessServer{ctx: context.Background(), reqs: reqs}
		require.NoError(t, server.Process(stream))
		require.Equal(t, envoyTypePb.StatusCode_BadRequest, immediateStatus(stream.sentResponses))
		require.Zero(t, server.requestBodyBudget.UsedBytes())
	})

	t.Run("body chunk after bodyless request headers", func(t *testing.T) {
		server := newBudgetTestServer(&mockDirector{}, 1024)
		headers := newRequestHeaders(map[string]string{":path": "/v1/models"})
		headers.GetRequestHeaders().EndOfStream = true
		reqs := []*extProcPb.ProcessingRequest{
			headers,
			{
				Request: &extProcPb.ProcessingRequest_RequestBody{
					RequestBody: &extProcPb.HttpBody{Body: []byte("extra"), EndOfStream: false},
				},
			},
		}
		stream := &replayProcessServer{ctx: context.Background(), reqs: reqs}
		require.NoError(t, server.Process(stream))
		require.Equal(t, envoyTypePb.StatusCode_BadRequest, immediateStatus(stream.sentResponses))
		require.Zero(t, server.requestBodyBudget.UsedBytes())
	})
}

func TestRequestBodyBudgetReleasedAfterForwardingAndOnError(t *testing.T) {
	const body = `{"model":"m","prompt":"hello"}`

	t.Run("released after forwarding", func(t *testing.T) {
		server := newBudgetTestServer(&mockDirector{}, 1024)
		stream := newInFlightProcessServer(requestMessages(reqcommon.PathCompletions, []byte(body), 8))
		stream.start(t, server)
		t.Cleanup(func() { require.NoError(t, stream.finish()) })
		require.Eventually(t, func() bool { return server.requestBodyBudget.UsedBytes() == 0 }, time.Second, time.Millisecond)
	})

	t.Run("released on send error", func(t *testing.T) {
		server := newBudgetTestServer(&mockDirector{}, 1024)
		stream := &replayProcessServer{
			ctx:     context.Background(),
			reqs:    requestMessages(reqcommon.PathCompletions, []byte(body), 8),
			sendErr: errors.New("send failed"),
		}
		require.ErrorContains(t, server.Process(stream), "send failed")
		require.Zero(t, server.requestBodyBudget.UsedBytes())
	})

	t.Run("trailers end body", func(t *testing.T) {
		director := &rejectingDirector{err: errcommon.Error{Code: errcommon.ServiceUnavailable, Msg: "no endpoints"}}
		server := newBudgetTestServer(director, 1024)
		reqs := requestMessages(reqcommon.PathCompletions, []byte(body), 8)
		reqs[len(reqs)-1].GetRequestBody().EndOfStream = false
		reqs = append(reqs, &extProcPb.ProcessingRequest{
			Request: &extProcPb.ProcessingRequest_RequestTrailers{RequestTrailers: &extProcPb.HttpTrailers{}},
		})
		stream := &replayProcessServer{ctx: context.Background(), reqs: reqs}
		require.NoError(t, server.Process(stream))
		require.Equal(t, envoyTypePb.StatusCode_ServiceUnavailable, immediateStatus(stream.sentResponses))
		require.Zero(t, server.requestBodyBudget.UsedBytes())
	})
}

func TestRequestBodyBudgetReusesBufferPool(t *testing.T) {
	const body = `{"model":"m","prompt":"hello world from pooled buffer"}`
	server := newBudgetTestServer(&mockDirector{}, 1024)

	var poolCreates atomic.Int32
	server.bufferPool.New = func() any {
		poolCreates.Add(1)
		return new(bytes.Buffer)
	}

	const iterations = 20
	for range iterations {
		stream := &replayProcessServer{
			ctx:  context.Background(),
			reqs: requestMessages(reqcommon.PathCompletions, []byte(body), 8),
		}
		require.NoError(t, server.Process(stream))
	}
	require.Positive(t, poolCreates.Load(), "bufferPool must be used when requestBodyBudget is enabled")
	require.Less(t, poolCreates.Load(), int32(iterations), "bufferPool should reuse buffers across requests")
}

func TestRequestBodyTimeout(t *testing.T) {
	const body = `{"model":"m","prompt":"hello world"}`
	const timeout = 30 * time.Millisecond

	t.Run("stalled upload gets 408 and releases bytes", func(t *testing.T) {
		server := newBudgetTestServerWith(&mockDirector{}, 1024, 0, timeout)
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		reqs := requestMessages(reqcommon.PathCompletions, []byte(body), 8)[:2]
		stream := &stallingProcessServer{replayProcessServer: replayProcessServer{ctx: ctx, reqs: reqs}}
		require.NoError(t, server.Process(stream))
		require.Equal(t, envoyTypePb.StatusCode_RequestTimeout, immediateStatus(stream.sentResponses))
		require.Zero(t, server.requestBodyBudget.UsedBytes())
	})

	t.Run("slow-loris trickle gets 408", func(t *testing.T) {
		server := newBudgetTestServerWith(&mockDirector{}, 1024, 0, timeout)
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		// 1-byte chunks spaced at 10ms exceed the 30ms total deadline even though each gap is shorter.
		reqs := requestMessages(reqcommon.PathCompletions, []byte(body), 1)
		stream := &tricklingProcessServer{
			replayProcessServer: replayProcessServer{ctx: ctx, reqs: reqs},
			interval:            10 * time.Millisecond,
		}
		require.NoError(t, server.Process(stream))
		require.Equal(t, envoyTypePb.StatusCode_RequestTimeout, immediateStatus(stream.sentResponses))
		require.Zero(t, server.requestBodyBudget.UsedBytes())
	})

	t.Run("time after body completes is not bounded", func(t *testing.T) {
		server := newBudgetTestServerWith(&slowDirector{delay: 3 * timeout}, 1024, 0, timeout)
		stream := &replayProcessServer{
			ctx:  context.Background(),
			reqs: requestMessages(reqcommon.PathCompletions, []byte(body), 8),
		}
		require.NoError(t, server.Process(stream))
		require.Zero(t, immediateStatus(stream.sentResponses))
	})

	t.Run("bodyless request response wait is not bounded", func(t *testing.T) {
		server := newBudgetTestServerWith(&mockDirector{}, 1024, 0, timeout)
		headers := newRequestHeaders(map[string]string{":path": "/v1/models"})
		headers.GetRequestHeaders().EndOfStream = true
		ctx, cancel := context.WithTimeout(context.Background(), 3*timeout)
		defer cancel()
		stream := &stallingProcessServer{replayProcessServer: replayProcessServer{ctx: ctx, reqs: []*extProcPb.ProcessingRequest{headers}}}
		require.ErrorIs(t, server.Process(stream), context.DeadlineExceeded)
		require.Zero(t, immediateStatus(stream.sentResponses))
	})

	t.Run("disabled when zero", func(t *testing.T) {
		server := newBudgetTestServerWith(&mockDirector{}, 1024, 0, 0)
		ctx, cancel := context.WithTimeout(context.Background(), 3*timeout)
		defer cancel()
		reqs := requestMessages(reqcommon.PathCompletions, []byte(body), 8)[:2]
		stream := &stallingProcessServer{replayProcessServer: replayProcessServer{ctx: ctx, reqs: reqs}}
		require.ErrorIs(t, server.Process(stream), context.DeadlineExceeded)
		require.Zero(t, immediateStatus(stream.sentResponses))
		require.Zero(t, server.requestBodyBudget.UsedBytes())
	})
}

type budgetRetainingDirector struct {
	mockDirector
	onHandle func() error
	mu       sync.Mutex
	releases []func()
}

func (d *budgetRetainingDirector) HandleRequest(ctx context.Context, req *requestcontrol.RequestContext, _ *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	release := fwkrequest.RetainRequestBody(ctx)
	d.mu.Lock()
	d.releases = append(d.releases, release)
	d.mu.Unlock()
	if d.onHandle != nil {
		return req, d.onHandle()
	}
	return req, nil
}

func TestRequestBodyBudgetRetainedAcrossAsyncHolder(t *testing.T) {
	const body = `{"model":"m","prompt":"retained-across-cancel"}`
	limit := int64(len(body))

	t.Run("cancelled request holds budget until async holder releases", func(t *testing.T) {
		streamCtx, cancel := context.WithCancel(context.Background())
		defer cancel()
		dir := &budgetRetainingDirector{
			onHandle: func() error {
				cancel()
				return context.Canceled
			},
		}
		server := newBudgetTestServer(dir, limit)

		stream1 := &replayProcessServer{
			ctx:  streamCtx,
			reqs: requestMessages(reqcommon.PathCompletions, []byte(body), 16),
		}
		require.ErrorIs(t, server.Process(stream1), context.Canceled)
		require.Equal(t, limit, server.requestBodyBudget.UsedBytes(), "budget must stay reserved while async holder still owns the body")

		// A concurrent request must see the exhausted budget until the async holder releases.
		stream2 := &replayProcessServer{
			ctx:  context.Background(),
			reqs: requestMessages(reqcommon.PathCompletions, []byte(body), 16),
		}
		require.NoError(t, server.Process(stream2))
		require.Equal(t, envoyTypePb.StatusCode_TooManyRequests, immediateStatus(stream2.sentResponses))

		require.Len(t, dir.releases, 1)
		// Calling release twice must be idempotent and never drive usedBytes negative.
		dir.releases[0]()
		dir.releases[0]()
		require.Zero(t, server.requestBodyBudget.UsedBytes())

		// Once released, a subsequent request can reserve the budget again.
		dir.onHandle = nil
		stream3 := &replayProcessServer{
			ctx:  context.Background(),
			reqs: requestMessages(reqcommon.PathCompletions, []byte(body), 16),
		}
		require.NoError(t, server.Process(stream3))
		require.Zero(t, immediateStatus(stream3.sentResponses))
		require.Equal(t, limit, server.requestBodyBudget.UsedBytes(), "normal completion must still wait for async holder")
		dir.releases[1]()
		require.Zero(t, server.requestBodyBudget.UsedBytes())
	})

	t.Run("retain after release is a no-op", func(t *testing.T) {
		b := engine.NewRequestBodyBudget(64)
		require.True(t, b.TryReserve(32))
		res := b.NewReservation(32)
		res.Release()
		require.Zero(t, b.UsedBytes())

		lateRelease := res.Retain()
		lateRelease()
		require.Zero(t, b.UsedBytes())
	})
}

type earlyExitCleanupDirector struct {
	mockDirector
	answerStatus int
	answerReason string
	entered      chan struct{}
	release      chan struct{}
	calls        atomic.Int32
}

func (d *earlyExitCleanupDirector) HandleRequest(_ context.Context, req *requestcontrol.RequestContext, _ *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	req.TargetPod = &fwkdl.EndpointMetadata{}
	req.TargetEndpoint = "10.0.0.1:8000"
	req.AnswerStatus = d.answerStatus
	req.AnswerReason = d.answerReason
	return req, nil
}

func (d *earlyExitCleanupDirector) HandleResponseBody(_ context.Context, req *requestcontrol.RequestContext, _ bool) *requestcontrol.RequestContext {
	if d.calls.Add(1) == 1 {
		close(d.entered)
		<-d.release
	}
	return req
}

func TestRequestBodyBudgetHeldDuringCloseOnEarlyExit(t *testing.T) {
	const body = `{"model":"m","prompt":"hello"}`
	limit := int64(len(body))

	tests := []struct {
		name         string
		path         string
		answerStatus int
		answerReason string
		wantStatus   envoyTypePb.StatusCode
	}{
		{
			name: "skipped response",
			path: reqcommon.PathCompletions + "/render",
		},
		{
			name:         "conditional decode miss",
			path:         reqcommon.PathCompletions,
			answerStatus: http.StatusNoContent,
			answerReason: requestcontrol.AnswerReasonCacheMiss,
			wantStatus:   envoyTypePb.StatusCode_NoContent,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			dir := &earlyExitCleanupDirector{
				answerStatus: tc.answerStatus,
				answerReason: tc.answerReason,
				entered:      make(chan struct{}),
				release:      make(chan struct{}),
			}
			var releaseOnce sync.Once
			releaseCleanup := func() { releaseOnce.Do(func() { close(dir.release) }) }
			t.Cleanup(releaseCleanup)

			server := newBudgetTestServer(dir, limit)
			stream1 := &replayProcessServer{
				ctx:  context.Background(),
				reqs: requestMessages(tc.path, []byte(body), 8),
			}
			done := make(chan error, 1)
			go func() {
				done <- server.Process(stream1)
			}()

			select {
			case <-dir.entered:
			case err := <-done:
				t.Fatalf("Process exited before cleanup hook ran: %v", err)
			case <-time.After(5 * time.Second):
				t.Fatal("timed out waiting for cleanup hook")
			}

			require.Equal(t, limit, server.requestBodyBudget.UsedBytes(), "budget must stay reserved while Close runs cleanup hooks")
			stream2 := &replayProcessServer{
				ctx:  context.Background(),
				reqs: requestMessages(tc.path, []byte(body), 8),
			}
			require.NoError(t, server.Process(stream2))
			require.Equal(t, envoyTypePb.StatusCode_TooManyRequests, immediateStatus(stream2.sentResponses))

			releaseCleanup()
			require.NoError(t, <-done)
			require.Equal(t, tc.wantStatus, immediateStatus(stream1.sentResponses))
			require.Zero(t, server.requestBodyBudget.UsedBytes())
		})
	}
}

func TestNewStreamingServerWithEngineSharesBudgetAndLimits(t *testing.T) {
	dir := &budgetRetainingDirector{}
	registry := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard())
	eng := engine.NewWithDependencies(engine.Dependencies{
		Config: engine.Config{
			MaxRequestBodySize:     32,
			RequestBodyMemoryLimit: 64,
		},
		Director:       dir,
		ParserRegistry: registry,
	})
	server := NewStreamingServerWithEngine(eng, 64<<10, 0)
	body := []byte(`{"model":"m","prompt":"hi"}`)

	// Exhaust eng's shared budget externally and verify the server rejects with 429.
	require.True(t, eng.RequestBodyBudget().TryReserve(64))
	stream := &replayProcessServer{
		ctx:  t.Context(),
		reqs: requestMessages(reqcommon.PathCompletions, body, 8),
	}
	require.NoError(t, server.Process(stream))
	require.Equal(t, envoyTypePb.StatusCode_TooManyRequests, immediateStatus(stream.sentResponses))
	eng.RequestBodyBudget().Release(64)

	// Exceed eng's per-request MaxRequestBodySize while the budget has headroom.
	oversized := `{"model":"m","prompt":"` + string(bytes.Repeat([]byte("a"), 32)) + `"}`
	stream2 := &replayProcessServer{
		ctx:  t.Context(),
		reqs: requestMessages(reqcommon.PathCompletions, []byte(oversized), 16),
	}
	require.NoError(t, server.Process(stream2))
	require.Equal(t, envoyTypePb.StatusCode_PayloadTooLarge, immediateStatus(stream2.sentResponses))
	require.Zero(t, eng.RequestBodyBudget().UsedBytes())

	// Route a valid request through eng's director and retain its charge until released.
	stream3 := &replayProcessServer{
		ctx:  t.Context(),
		reqs: requestMessages(reqcommon.PathCompletions, body, 8),
	}
	require.NoError(t, server.Process(stream3))
	require.Zero(t, immediateStatus(stream3.sentResponses))
	require.Len(t, dir.releases, 1)
	require.Equal(t, int64(len(body)), eng.RequestBodyBudget().UsedBytes())
	dir.releases[0]()
	require.Zero(t, eng.RequestBodyBudget().UsedBytes())
}

func TestNewStreamingServerWithEngineEnforcesRequestBodyTimeout(t *testing.T) {
	registry := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard())
	eng := engine.NewWithDependencies(engine.Dependencies{
		Config: engine.Config{
			MaxRequestBodySize:     32,
			RequestBodyMemoryLimit: 64,
		},
		Director:       &budgetRetainingDirector{},
		ParserRegistry: registry,
	})
	timedServer := NewStreamingServerWithEngine(eng, 64<<10, 30*time.Millisecond)
	body := []byte(`{"model":"m","prompt":"hi"}`)
	timeoutCtx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	stalled := &stallingProcessServer{
		replayProcessServer: replayProcessServer{
			ctx:  timeoutCtx,
			reqs: requestMessages(reqcommon.PathCompletions, body, 8)[:2],
		},
	}
	require.NoError(t, timedServer.Process(stalled))
	require.Equal(t, envoyTypePb.StatusCode_RequestTimeout, immediateStatus(stalled.sentResponses))
	require.Zero(t, eng.RequestBodyBudget().UsedBytes())
}

func BenchmarkProcessMultiChunkBody(b *testing.B) {
	body := chatCompletionsBody(64 << 10)
	reqs := requestMessages(reqcommon.PathChatCompletions, body, 8<<10)
	server := newBudgetTestServerWith(&mockDirector{}, 256<<20, 32<<20, 60*time.Second)

	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		cloned := make([]*extProcPb.ProcessingRequest, len(reqs))
		cloned[0] = reqs[0]
		for i := 1; i < len(reqs); i++ {
			rb := reqs[i].GetRequestBody()
			cloned[i] = &extProcPb.ProcessingRequest{
				Request: &extProcPb.ProcessingRequest_RequestBody{
					RequestBody: &extProcPb.HttpBody{Body: rb.Body, EndOfStream: rb.EndOfStream},
				},
			}
		}
		stream := &replayProcessServer{ctx: context.Background(), reqs: cloned}
		if err := server.Process(stream); err != nil {
			b.Fatal(err)
		}
	}
}

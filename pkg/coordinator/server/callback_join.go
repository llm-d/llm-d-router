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

package server

import (
	"context"
	"net/http"
	"sync"

	"github.com/google/uuid"
	"go.opentelemetry.io/contrib/instrumentation/net/http/otelhttp"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/baggage"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/trace"
	"golang.org/x/sys/cpu"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// forwardedRequest is the client side of a request forwarded to the frontend.
// Its callbacks run concurrently, so its fields are read-only.
type forwardedRequest struct {
	ctx       context.Context
	requestID string
	headers   http.Header
	slot      *renderSlot
}

const forwardedShardCount = 64

type forwardedShard struct {
	mu   sync.Mutex
	byID map[uuid.UUID]*forwardedRequest
	_    cpu.CacheLinePad
}

// forwardedRequests holds the open forwarded requests by correlation ID. The
// zero value is ready to use.
type forwardedRequests struct {
	shards [forwardedShardCount]forwardedShard
}

// shard returns the shard of id. Every bit of byte 0 of a version 4 UUID is random.
func (f *forwardedRequests) shard(id uuid.UUID) *forwardedShard {
	return &f.shards[id[0]%forwardedShardCount]
}

// add registers req under a new correlation ID until release is called.
// Client request IDs can repeat across concurrent requests, so they cannot key
// the join. release also cancels the callbacks that joined req.
func (f *forwardedRequests) add(ctx context.Context, req *pipeline.RequestContext, slot *renderSlot) (correlationID string, release func()) {
	ctx, cancel := context.WithCancel(ctx)
	id := uuid.New()
	shard := f.shard(id)
	shard.mu.Lock()
	defer shard.mu.Unlock()
	if shard.byID == nil {
		shard.byID = make(map[uuid.UUID]*forwardedRequest)
	}
	shard.byID[id] = &forwardedRequest{
		ctx:       ctx,
		requestID: req.RequestID,
		headers:   req.OriginalHeaders,
		slot:      slot,
	}
	return id.String(), func() {
		shard.mu.Lock()
		delete(shard.byID, id)
		shard.mu.Unlock()
		cancel()
	}
}

// find returns the open request whose correlation ID is value, or nil.
func (f *forwardedRequests) find(value string) *forwardedRequest {
	id, err := uuid.Parse(value)
	if err != nil {
		return nil
	}
	shard := f.shard(id)
	shard.mu.Lock()
	defer shard.mu.Unlock()
	return shard.byID[id]
}

type forwardedRequestKey struct{}

// joinedRequest returns the client request that joinCallback found, or nil.
func joinedRequest(ctx context.Context) *forwardedRequest {
	client, _ := ctx.Value(forwardedRequestKey{}).(*forwardedRequest)
	return client
}

// callbackPropagator makes the client request the trace parent of a joined
// callback, whatever trace headers the callback carries.
type callbackPropagator struct {
	propagation.TextMapPropagator
}

func (p callbackPropagator) Extract(ctx context.Context, carrier propagation.TextMapCarrier) context.Context {
	client := joinedRequest(ctx)
	if client == nil {
		return p.TextMapPropagator.Extract(ctx, carrier)
	}
	ctx = trace.ContextWithSpanContext(ctx, trace.SpanContextFromContext(client.ctx))
	return baggage.ContextWithBaggage(ctx, baggage.FromContext(client.ctx))
}

// joinCallback serves next in a server span and runs each POST /generate under
// the client request that its x-request-id names: the call is cancelled when
// that request ends, and its trace parent is the client's span. A POST
// /generate that matches no open client request is counted and answered with
// 403. Every other request reaches next unjoined.
func (s *Server) joinCallback(next http.Handler) http.Handler {
	next = otelHandler(next, otelhttp.WithPropagators(callbackPropagator{otel.GetTextMapPropagator()}))
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != reqcommon.PathSGLangGenerate {
			next.ServeHTTP(w, r)
			return
		}
		value := r.Header.Get(reqcommon.RequestIDHeaderKey)
		client := s.forwarded.find(value)
		if client == nil {
			reason := coordmetrics.CallbackUnmatchedUnknownID
			if value == "" {
				reason = coordmetrics.CallbackUnmatchedMissingID
			}
			coordmetrics.IncCallbackUnmatched(reason)
			serverLog.V(logutil.DEFAULT).Info("rejected callback that matches no open client request",
				"reason", reason, "headers", pickHeaders(r.Header, []string{reqcommon.RequestIDHeaderKey}))
			http.Error(w, "callback matches no open client request", http.StatusForbidden)
			return
		}
		client.slot.release()

		ctx, cancel := context.WithCancel(r.Context())
		defer cancel()
		defer context.AfterFunc(client.ctx, cancel)()
		next.ServeHTTP(w, r.WithContext(context.WithValue(ctx, forwardedRequestKey{}, client)))
	})
}

// callbackHeaders returns a copy of the client headers for a joined callback.
// The frontend chooses the data-parallel rank, so that header comes from the
// callback. The frontend also reads the response, so the client's async
// mode header is dropped.
func (s *Server) callbackHeaders(client *forwardedRequest, callback http.Header) http.Header {
	headers := client.headers.Clone()
	headers.Del(routing.DataParallelRankHeader)
	if rank := callback.Get(routing.DataParallelRankHeader); rank != "" {
		headers.Set(routing.DataParallelRankHeader, rank)
	}
	for _, name := range s.asyncModeHeaders {
		headers.Del(name)
	}
	return headers
}

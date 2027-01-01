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
	"net/http/httputil"
	"net/url"
	"sync"
	"time"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

const frontendBufferSize = 32 * 1024

type frontendBufferPool struct {
	pool sync.Pool
}

func (p *frontendBufferPool) Get() []byte {
	if buf, ok := p.pool.Get().(*[]byte); ok {
		return *buf
	}
	return make([]byte, frontendBufferSize)
}

func (p *frontendBufferPool) Put(buf []byte) {
	p.pool.Put(&buf)
}

// proxiedRequestIDs holds the x-request-id values of a request forwarded to the
// frontend. They differ when the frontend receives a correlation ID.
type proxiedRequestIDs struct {
	frontend, client string
}

type proxiedRequestIDsKey struct{}

func requestIDsOf(r *http.Request) proxiedRequestIDs {
	ids, _ := r.Context().Value(proxiedRequestIDsKey{}).(proxiedRequestIDs)
	return ids
}

func newFrontendProxy(frontendAddr string, transport http.RoundTripper) *httputil.ReverseProxy {
	target := &url.URL{Scheme: "http", Host: frontendAddr}
	return &httputil.ReverseProxy{
		Transport:  transport,
		BufferPool: &frontendBufferPool{},
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.SetURL(target)
			pr.Out.Header.Set(reqcommon.RequestIDHeaderKey, requestIDsOf(pr.In).frontend)
			// The body is already read.
			pr.Out.Header.Del("Expect")
			// The body may be rewritten; ContentLength carries its length.
			pr.Out.Header.Del("Content-Length")
			if pr.Out.Header.Get("Accept-Encoding") == "" {
				pr.Out.Header.Set("Accept-Encoding", "identity")
			}
		},
		ModifyResponse: func(resp *http.Response) error {
			pipeline.StripInternalHeaders(resp.Header)
			// A value set on the ResponseWriter before the call would not survive:
			// ReverseProxy clears its headers after a 1xx response.
			resp.Header.Set(reqcommon.RequestIDHeaderKey, requestIDsOf(resp.Request).client)
			return nil
		},
		ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
			w.Header().Set(reqcommon.RequestIDHeaderKey, requestIDsOf(r).client)
			w.(*countingResponseWriter).transportErr = err
		},
	}
}

// forwardToFrontend proxies req to the frontend with the body segments, which
// are the client's body or, for a request with media, the body with its media
// inlined. The frontend receives frontendRequestID in x-request-id.
func (s *Server) forwardToFrontend(ctx context.Context, r *http.Request, req *pipeline.RequestContext, frontendRequestID string, body [][]byte) {
	out := r.WithContext(context.WithValue(ctx, proxiedRequestIDsKey{},
		proxiedRequestIDs{frontend: frontendRequestID, client: req.RequestID}))
	// Callbacks read these headers concurrently, so only the proxy's copy may change.
	out.Header = req.OriginalHeaders
	reqcommon.SetSegmentedBody(out, body)
	out.TransferEncoding = nil
	out.Trailer = nil
	start := time.Now()
	defer func() {
		req.StepDuration += time.Since(start)
		// ReverseProxy aborts the copy when a streaming client disconnects.
		if rec := recover(); rec != nil && (rec != http.ErrAbortHandler || ctx.Err() == nil) {
			panic(rec)
		}
	}()
	s.frontendProxy.ServeHTTP(req.ResponseWriter, out)
}

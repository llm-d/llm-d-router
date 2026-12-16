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

func newFrontendProxy(frontendAddr string, transport http.RoundTripper) *httputil.ReverseProxy {
	target := &url.URL{Scheme: "http", Host: frontendAddr}
	return &httputil.ReverseProxy{
		Transport:  transport,
		BufferPool: &frontendBufferPool{},
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.SetURL(target)
			if pr.Out.Header.Get("Accept-Encoding") == "" {
				pr.Out.Header.Set("Accept-Encoding", "identity")
			}
		},
		ModifyResponse: func(resp *http.Response) error {
			pipeline.StripInternalHeaders(resp.Header)
			return nil
		},
		ErrorHandler: func(w http.ResponseWriter, _ *http.Request, err error) {
			w.(*countingResponseWriter).transportErr = err
		},
	}
}

func (s *Server) forwardToFrontend(ctx context.Context, r *http.Request, req *pipeline.RequestContext) {
	out := r.WithContext(ctx)
	out.Header = req.OriginalHeaders
	out.Header.Set(reqcommon.RequestIDHeaderKey, req.RequestID)
	reqcommon.SetSegmentedBody(out, [][]byte{req.OriginalBody})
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
	s.frontend.ServeHTTP(req.ResponseWriter, out) //#nosec G704 -- the target is a validated loopback address.
}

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

	"go.opentelemetry.io/contrib/instrumentation/net/http/otelhttp"
	"sigs.k8s.io/controller-runtime/pkg/log"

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

type frontendProxy struct {
	proxy     *httputil.ReverseProxy
	transport *http.Transport
}

func newFrontendProxy(frontendAddr string, transport *http.Transport) *frontendProxy {
	target := &url.URL{Scheme: "http", Host: frontendAddr}
	transport.DisableCompression = true
	proxy := &httputil.ReverseProxy{
		Transport:  otelhttp.NewTransport(transport),
		BufferPool: &frontendBufferPool{},
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.SetURL(target)
			pr.Out.URL.RawQuery = pr.In.URL.RawQuery
		},
		ModifyResponse: func(resp *http.Response) error {
			pipeline.StripInternalHeaders(resp.Header)
			return nil
		},
		ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
			if r.Context().Err() != nil {
				return
			}
			log.FromContext(r.Context()).Error(err, "frontend request failed")
			w.WriteHeader(http.StatusBadGateway)
		},
	}
	return &frontendProxy{proxy: proxy, transport: transport}
}

func (f *frontendProxy) forward(ctx context.Context, r *http.Request, req *pipeline.RequestContext) {
	out := r.WithContext(ctx)
	out.Header = req.OriginalHeaders
	out.Header.Set(reqcommon.RequestIDHeaderKey, req.RequestID)
	// Sanitization may have changed the body length.
	out.Header.Del("Content-Length")
	reqcommon.SetSegmentedBody(out, [][]byte{req.OriginalBody})
	out.TransferEncoding = nil
	out.Trailer = nil
	defer func() {
		// ReverseProxy aborts the copy when a streaming client disconnects.
		if rec := recover(); rec != nil && (rec != http.ErrAbortHandler || ctx.Err() == nil) {
			panic(rec)
		}
	}()
	f.proxy.ServeHTTP(req.ResponseWriter, out) //#nosec G704 -- the target is a validated loopback address.
}

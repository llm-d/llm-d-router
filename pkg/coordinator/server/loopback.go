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
	"bytes"
	"context"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"sync"
	"time"

	"go.opentelemetry.io/contrib/instrumentation/net/http/otelhttp"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

const loopbackProxyBufferSize = 32 * 1024

type loopbackProxyBufferPool struct {
	pool sync.Pool
}

func (p *loopbackProxyBufferPool) Get() []byte {
	return *p.pool.Get().(*[]byte)
}

func (p *loopbackProxyBufferPool) Put(b []byte) {
	p.pool.Put(&b)
}

type loopbackForwarder struct {
	transport *http.Transport
	proxy     *httputil.ReverseProxy
}

type loopbackRequestKey struct{}

func newLoopbackForwarder(addr string, timeout time.Duration) *loopbackForwarder {
	target := url.URL{Scheme: "http", Host: addr}
	transport := &http.Transport{
		DialContext:           (&net.Dialer{Timeout: 30 * time.Second}).DialContext,
		IdleConnTimeout:       90 * time.Second,
		MaxIdleConnsPerHost:   100,
		ResponseHeaderTimeout: timeout,
		DisableCompression:    true,
	}
	proxy := &httputil.ReverseProxy{
		BufferPool: &loopbackProxyBufferPool{pool: sync.Pool{New: func() any {
			buf := make([]byte, loopbackProxyBufferSize)
			return &buf
		}}},
		Rewrite: func(pr *httputil.ProxyRequest) {
			req := pr.In.Context().Value(loopbackRequestKey{}).(*pipeline.RequestContext)
			pr.SetURL(&target)
			pr.Out.Header.Del("Content-Length")
			pr.Out.Header.Del("X-Render-Fingerprint")
			pr.Out.Header.Set(reqcommon.RequestIDHeaderKey, req.RequestID)
		},
		ModifyResponse: func(resp *http.Response) error {
			pipeline.StripInternalHeaders(resp.Header)
			if resp.StatusCode >= http.StatusBadRequest {
				req := resp.Request.Context().Value(loopbackRequestKey{}).(*pipeline.RequestContext)
				err := &pipeline.UpstreamError{StatusCode: resp.StatusCode}
				coordmetrics.IncRequestErrorTotal(req.Model, coordmetrics.ClassifyErrorCode(err, pipeline.ClassifyOpts))
			}
			return nil
		},
		Transport:     otelhttp.NewTransport(transport),
		FlushInterval: -1,
		ErrorLog:      log.New(&passthroughErrorLogWriter{logger: serverLog}, "", 0),
		ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
			req := r.Context().Value(loopbackRequestKey{}).(*pipeline.RequestContext)
			logger := serverLog.WithValues(reqcommon.RequestIDHeaderKey, req.RequestID)
			if r.Context().Err() != nil {
				logger.V(logutil.VERBOSE).Info("loopback forward cancelled")
				return
			}
			logger.Error(err, "loopback forward failed")
			coordmetrics.IncRequestErrorTotal(req.Model, coordmetrics.ErrorCodeUpstreamTransport)
			rejectInference(logger, w, reqcommon.DetectAPIType(r.URL.Path), http.StatusBadGateway, reqcommon.InternalErrorMessage(req.RequestID))
		},
	}

	return &loopbackForwarder{transport: transport, proxy: proxy}
}

func (f *loopbackForwarder) forward(w http.ResponseWriter, r *http.Request, req *pipeline.RequestContext) {
	out := r.Clone(context.WithValue(r.Context(), loopbackRequestKey{}, req))
	out.Header = req.OriginalHeaders
	out.Body = io.NopCloser(bytes.NewReader(req.OriginalBody))
	out.ContentLength = int64(len(req.OriginalBody))
	out.TransferEncoding = nil
	out.Trailer = nil
	f.proxy.ServeHTTP(w, out) //#nosec G704 -- target is an operator-configured loopback address
}

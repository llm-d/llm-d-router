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
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"time"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

type loopbackForwarder struct {
	target    url.URL
	transport *http.Transport
}

func newLoopbackForwarder(addr string) *loopbackForwarder {
	return &loopbackForwarder{
		target: url.URL{Scheme: "http", Host: addr},
		transport: &http.Transport{
			DialContext:           (&net.Dialer{Timeout: 30 * time.Second}).DialContext,
			IdleConnTimeout:       90 * time.Second,
			ResponseHeaderTimeout: config.DefaultGatewayTimeout,
		},
	}
}

func isLoopbackTextRequest(apiType reqcommon.APIType, prompt any) bool {
	if apiType == reqcommon.APITypeCompletions {
		_, isString := prompt.(string)
		return isString
	}
	return reqcommon.IsExternalTextRoute(apiType, prompt)
}

func (f *loopbackForwarder) forward(w http.ResponseWriter, r *http.Request, req *pipeline.RequestContext) {
	logger := serverLog.WithValues(reqcommon.RequestIDHeaderKey, req.RequestID)
	proxy := httputil.ReverseProxy{
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.SetURL(&f.target)
			pr.Out.Header.Del("X-Render-Fingerprint")
			pr.Out.Header.Set(reqcommon.RequestIDHeaderKey, req.RequestID)
		},
		ModifyResponse: func(resp *http.Response) error {
			pipeline.StripInternalHeaders(resp.Header)
			return nil
		},
		Transport:     f.transport,
		FlushInterval: -1,
		ErrorLog:      log.New(&passthroughErrorLogWriter{logger: logger}, "", 0),
		ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
			if r.Context().Err() != nil {
				logger.V(logutil.VERBOSE).Info("loopback forward cancelled")
				return
			}
			logger.Error(err, "loopback forward failed")
			coordmetrics.IncRequestErrorTotal(req.Model, coordmetrics.ErrorCodeUpstreamTransport)
			rejectInference(logger, w, reqcommon.DetectAPIType(r.URL.Path), http.StatusBadGateway, reqcommon.InternalErrorMessage(req.RequestID))
		},
	}

	out := r.Clone(r.Context())
	out.Header = req.OriginalHeaders
	out.Header.Del("Content-Length")
	out.Body = io.NopCloser(bytes.NewReader(req.OriginalBody))
	out.ContentLength = int64(len(req.OriginalBody))
	out.TransferEncoding = nil
	out.Trailer = nil
	proxy.ServeHTTP(w, out) //#nosec G704 -- target is an operator-configured loopback address
}

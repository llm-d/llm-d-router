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

// Package frontendproxy streams HTTP requests to the model frontend.
package frontendproxy

import (
	"context"
	"errors"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"
)

// NewHTTP forwards HTTP requests with bodies up to maxBytes.
func NewHTTP(socketPath string, maxBytes int64) http.Handler {
	rejectTooLarge := func(w http.ResponseWriter) {
		http.Error(w, "request body too large", http.StatusRequestEntityTooLarge)
	}
	target := &url.URL{Scheme: "http", Host: "localhost"}
	var dialer net.Dialer
	proxy := httputil.ReverseProxy{
		Transport: &http.Transport{
			DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
				return dialer.DialContext(ctx, "unix", socketPath)
			},
			DisableCompression: true,
			IdleConnTimeout:    90 * time.Second,
		},
		Rewrite: func(r *httputil.ProxyRequest) {
			r.SetURL(target)
			r.Out.URL.RawQuery = r.In.URL.RawQuery
		},
		ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
			if _, ok := errors.AsType[*http.MaxBytesError](err); ok {
				rejectTooLarge(w)
				return
			}
			if r.Context().Err() == nil {
				log.FromContext(r.Context()).Error(err, "frontend request failed")
			}
			w.WriteHeader(http.StatusBadGateway)
		},
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.ContentLength > maxBytes {
			rejectTooLarge(w)
			return
		}
		r.Body = http.MaxBytesReader(w, r.Body, maxBytes)
		proxy.ServeHTTP(w, r) //#nosec G704 -- the frontend origin is configured at startup
	})
}

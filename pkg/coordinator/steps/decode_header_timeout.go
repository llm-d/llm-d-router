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

package steps

import (
	"context"
	"net/http"
	"time"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"

	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// SetDecodeHeaderTimeout bounds how long the decode and conditional-decode
// steps wait for the response headers of an HTTP call that streams its reply:
// the pass-through of a streaming request and the forced attempt of a
// non-streaming one. A worker sends the headers of any other reply once it has
// generated it, so only gateway.timeout bounds that wait.
func SetDecodeHeaderTimeout(steps []pipeline.Step, d time.Duration) {
	for _, step := range steps {
		switch s := step.(type) {
		case *DecodeStep:
			s.headerTimeout = d
		case *ConditionalDecodeStep:
			s.headerTimeout = d
		}
	}
}

// errDecodeHeaderTimeout ends a decode call whose response headers did not
// arrive within pipeline.decode_header_timeout. Like the error http.Transport
// returns on gateway.timeout, it is a net.Error with Timeout() true.
var errDecodeHeaderTimeout error = decodeHeaderTimeoutError{}

type decodeHeaderTimeoutError struct{}

func (decodeHeaderTimeoutError) Error() string   { return "decode response headers timed out" }
func (decodeHeaderTimeoutError) Timeout() bool   { return true }
func (decodeHeaderTimeoutError) Temporary() bool { return true }

// decodeHeaderTimeoutKey is the context key of a proxied decode call's header
// timeout.
type decodeHeaderTimeoutKey struct{}

// withDecodeHeaderTimeout returns ctx carrying d, the header timeout that
// headerTimeoutTransport applies to a request made with ctx.
func withDecodeHeaderTimeout(ctx context.Context, d time.Duration) context.Context {
	if d <= 0 {
		return ctx
	}
	return context.WithValue(ctx, decodeHeaderTimeoutKey{}, d)
}

// headerTimeoutTransport applies the header timeout that the context of a
// request carries, if any.
type headerTimeoutTransport struct {
	next http.RoundTripper
}

func (t headerTimeoutTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	d, ok := req.Context().Value(decodeHeaderTimeoutKey{}).(time.Duration)
	if !ok {
		return t.next.RoundTrip(req)
	}
	return reqcommon.SendWithHeaderTimeout(req.Context(), d, errDecodeHeaderTimeout, func(ctx context.Context) (*http.Response, error) {
		return t.next.RoundTrip(req.WithContext(ctx))
	})
}

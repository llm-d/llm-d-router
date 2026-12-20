/*
Copyright 2025 The Kubernetes Authors.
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

package http

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"time"

	"k8s.io/apimachinery/pkg/types"
)

// Client is an interface for retrieving the data from an endpoint URL.
type Client interface {
	Get(ctx context.Context, target *url.URL, ep Addressable, parser func(io.Reader) (any, error)) (any, error)
}

// Addressable supports getting an IP address and a namespaced name.
type Addressable interface {
	GetIPAddress() string
	GetNodeAddress() string
	GetPort() string
	GetMetricsHost() string
	GetID() types.NamespacedName
}

const (
	// the maximum idle connection count is shared by all endpoints. The value is
	// set high to ensure the number of idle connection is above the expected
	// endpoint count. Setting it too low would cause thrashing of the idle connection
	// pool and incur higher overheads for every GET (e.g., socket initiation, certificate
	// exchange, connections in timed wait state, etc.).
	maxIdleConnections = 5000
	maxIdleTime        = 10 * time.Second // once an endpoint goes down, allow closing.
	timeout            = 10 * time.Second // mostly guard against unresponsive endpoints.
	// allow some grace when connections are not made idle immediately (e.g., parsing
	// and updating might take some time). This allows maintaining up to two idle connections
	// per endpoint (defined as scheme://host:port).
	maxIdleConnsPerHost = 2
	// net/http can continue establishing a connection after Dispatch cancels its poll.
	dialTimeout              = 5 * time.Second
	tlsHandshakeTimeout      = 5 * time.Second
	maxScrapeErrorDrainBytes = 4 << 10
)

var (
	baseDialer = &net.Dialer{Timeout: dialTimeout}

	baseTransport = &http.Transport{
		MaxIdleConns:        maxIdleConnections,
		MaxIdleConnsPerHost: maxIdleConnsPerHost,
		IdleConnTimeout:     maxIdleTime,
		DialContext:         baseDialer.DialContext,
		TLSHandshakeTimeout: tlsHandshakeTimeout,
	}
)

type client struct {
	http.Client
	// authorization, when non-empty, is sent as the Authorization header.
	authorization string
}

func (cl *client) Get(ctx context.Context, target *url.URL, _ Addressable,
	parser func(io.Reader) (any, error)) (result any, err error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, target.String(), nil)
	if err != nil {
		return nil, fmt.Errorf("failed to create request: %v", err)
	}
	if cl.authorization != "" {
		req.Header.Set("Authorization", cl.authorization)
	}
	resp, err := cl.Do(req) //#nosec -- target URL is constructed from operator endpoint metadata
	if err != nil {
		var urlErr *url.Error
		if errors.As(err, &urlErr) {
			urlErr.URL = redactScrapeURL(urlErr.URL)
		}
		return nil, fmt.Errorf("failed to fetch data: %w", err)
	}
	defer func() {
		if err != nil && ctx.Err() == nil {
			// A short unread tail can reach EOF and release the connection for reuse.
			_, _ = io.CopyN(io.Discard, resp.Body, maxScrapeErrorDrainBytes)
		}
		_ = resp.Body.Close()
	}()

	if resp.StatusCode != http.StatusOK {
		return nil, &statusError{code: resp.StatusCode, url: redactScrapeURL(target.String())}
	}

	return parser(resp.Body)
}

// statusError is a scrape answered with a status other than 200.
type statusError struct {
	code int
	url  string
}

func (e *statusError) Error() string {
	return fmt.Sprintf("unexpected status code %d from %s", e.code, e.url)
}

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

package http

import (
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"runtime"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

type fakeClient struct {
	value any
	err   error
}

func (c *fakeClient) Get(_ context.Context, _ *url.URL, _ Addressable,
	parser func(io.Reader) (any, error)) (any, error) {
	if c.err != nil {
		return nil, c.err
	}
	if c.value != nil {
		return c.value, nil
	}
	return parser(nil)
}

type stubExtractor struct {
	extType string
	err     error
	block   time.Duration

	mu        sync.Mutex
	callCount int
	lastCtx   context.Context
}

func newStubExtractor(extType string) *stubExtractor {
	return &stubExtractor{extType: extType}
}

func (e *stubExtractor) withError(err error) *stubExtractor { e.err = err; return e }
func (e *stubExtractor) withBlock(d time.Duration) *stubExtractor {
	e.block = d
	return e
}

func (e *stubExtractor) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: e.extType, Name: e.extType}
}

func (e *stubExtractor) Extract(ctx context.Context, _ fwkdl.PollInput[int]) error {
	e.mu.Lock()
	e.callCount++
	e.lastCtx = ctx
	e.mu.Unlock()
	if e.block > 0 {
		select {
		case <-time.After(e.block):
		case <-ctx.Done():
		}
	}
	return e.err
}

func (e *stubExtractor) calls() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.callCount
}

// wrongTypedExtractor satisfies plugin.Plugin but not Extractor[PollInput[int]].
type wrongTypedExtractor struct{}

func (wrongTypedExtractor) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "wrong", Name: "wrong"}
}

func newDS(t *testing.T, srcType string, fc *fakeClient) *HTTPDataSource[int] {
	t.Helper()
	return &HTTPDataSource[int]{
		typedName: fwkplugin.TypedName{Type: srcType, Name: srcType},
		scheme:    "http",
		path:      "/test",
		client:    fc,
		parser:    func(_ io.Reader) (int, error) { return 0, nil },
	}
}

func newTestEndpoint() fwkdl.Endpoint {
	return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: "10.0.0.1:8000"}, fwkdl.NewMetrics())
}

func extDelta(t *testing.T, srcType, extType string, before float64) float64 {
	t.Helper()
	return testutil.ToFloat64(metrics.LlmdDataLayerExtractErrorsTotal.WithLabelValues(srcType, extType)) - before
}

func extBefore(t *testing.T, srcType, extType string) float64 {
	t.Helper()
	return testutil.ToFloat64(metrics.LlmdDataLayerExtractErrorsTotal.WithLabelValues(srcType, extType))
}

func TestPollSinglePathInline(t *testing.T) {
	for _, tc := range []struct {
		name   string
		labels map[string]string
	}{
		{name: "default_path"},
		{name: "single_labeled_path", labels: map[string]string{"metricsPaths": "/custom"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			pc, _, _, ok := runtime.Caller(0)
			require.True(t, ok)
			caller := runtime.FuncForPC(pc).Name()
			parser := func(io.Reader) (bool, error) {
				var pcs [32]uintptr
				n := runtime.Callers(1, pcs[:])
				frames := runtime.CallersFrames(pcs[:n])
				for {
					frame, more := frames.Next()
					if frame.Function == caller {
						return true, nil
					}
					if !more {
						return false, nil
					}
				}
			}
			s, err := NewHTTPDataSource("http", "/metrics", TLSOptions{}, "test", "test", parser,
				WithEndpointPaths("metricsPaths", func(parts []any, _ []string) any { return parts[0] }))
			require.NoError(t, err)
			s.client = &fakeClient{}
			ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Labels: tc.labels}, fwkdl.NewMetrics())
			inline, err := s.Poll(t.Context(), ep)
			require.NoError(t, err)
			require.True(t, inline, "parser must run on the goroutine calling Poll")
		})
	}
}

func TestDispatch_PollFailure_ReturnsError(t *testing.T) {
	wantErr := errors.New("upstream offline")
	s := newDS(t, "src-poll-fail", &fakeClient{err: wantErr})
	require.NoError(t, s.AppendExtractor(newStubExtractor("ext")))

	err := s.Dispatch(context.Background(), newTestEndpoint())
	require.ErrorIs(t, err, wantErr, "poll-level failure must surface as the returned error")
}

func TestDispatch_ExtractorFailure_ReturnsNil(t *testing.T) {
	const src, ext = "src-ext-fail", "ext-fail"
	s := newDS(t, src, &fakeClient{value: 42})
	require.NoError(t, s.AppendExtractor(newStubExtractor(ext).withError(errors.New("bad data"))))

	before := extBefore(t, src, ext)
	require.NoError(t, s.Dispatch(context.Background(), newTestEndpoint()),
		"extractor failure must not surface as a returned error")
	assert.Equal(t, float64(1), extDelta(t, src, ext, before),
		"extractor failure must record one LlmdDataLayerExtractErrorsTotal increment")
}

func TestDispatch_ExtractorFailure_LabelsBothSrcAndExt(t *testing.T) {
	const src, ext = "src-label", "ext-label"
	s := newDS(t, src, &fakeClient{value: 1})
	require.NoError(t, s.AppendExtractor(newStubExtractor(ext).withError(errors.New("x"))))

	before := extBefore(t, src, ext)
	require.NoError(t, s.Dispatch(context.Background(), newTestEndpoint()))
	assert.Equal(t, float64(1), extDelta(t, src, ext, before),
		"counter must be incremented under (src=%q, ext=%q); any other label tuple is a regression",
		src, ext)
	assert.Zero(t, testutil.ToFloat64(metrics.LlmdDataLayerExtractErrorsTotal.WithLabelValues(src, src)),
		"counter must not appear under (src, src)")
	assert.Zero(t, testutil.ToFloat64(metrics.LlmdDataLayerExtractErrorsTotal.WithLabelValues(ext, ext)),
		"counter must not appear under (ext, ext)")
}

func TestDispatch_MultipleExtractorFailures_BothRecorded(t *testing.T) {
	const src, extA, extB = "src-multi", "ext-a", "ext-b"
	s := newDS(t, src, &fakeClient{value: 1})
	require.NoError(t, s.AppendExtractor(newStubExtractor(extA).withError(errors.New("a"))))
	require.NoError(t, s.AppendExtractor(newStubExtractor(extB).withError(errors.New("b"))))

	beforeA := extBefore(t, src, extA)
	beforeB := extBefore(t, src, extB)
	require.NoError(t, s.Dispatch(context.Background(), newTestEndpoint()))

	assert.Equal(t, float64(1), extDelta(t, src, extA, beforeA),
		"each failing extractor must record its own increment")
	assert.Equal(t, float64(1), extDelta(t, src, extB, beforeB))
}

func TestDispatch_SlowExtractor_DoesNotStarveNext(t *testing.T) {
	slow := newStubExtractor("ext-slow").
		withBlock(2 * defaultStepTimeout).
		withError(context.DeadlineExceeded)
	fast := newStubExtractor("ext-fast")

	s := newDS(t, "src-isolation", &fakeClient{value: 1})
	require.NoError(t, s.AppendExtractor(slow))
	require.NoError(t, s.AppendExtractor(fast))

	start := time.Now()
	require.NoError(t, s.Dispatch(context.Background(), newTestEndpoint()))
	elapsed := time.Since(start)

	assert.Equal(t, 1, fast.calls(), "fast extractor must still run after slow extractor timed out")
	assert.Less(t, elapsed, 2*defaultStepTimeout+500*time.Millisecond,
		"total Dispatch time must be ~one step-timeout (slow) + epsilon (fast); got %s", elapsed)
}

func TestDispatch_ParentCtxCancelled_StopsRemainingExtractors(t *testing.T) {
	first := newStubExtractor("ext-first")
	second := newStubExtractor("ext-second")
	third := newStubExtractor("ext-third")

	ctx, cancel := context.WithCancel(context.Background())
	firstWithSideEffect := &cancelOnExtract{stub: first, cancel: cancel}

	s := newDS(t, "src-cancel", &fakeClient{value: 1})
	require.NoError(t, s.AppendExtractor(firstWithSideEffect))
	require.NoError(t, s.AppendExtractor(second))
	require.NoError(t, s.AppendExtractor(third))

	require.NoError(t, s.Dispatch(ctx, newTestEndpoint()))

	assert.Equal(t, 1, firstWithSideEffect.stub.calls(), "first extractor runs before cancel observed")
	assert.Equal(t, 0, second.calls(), "second extractor must be skipped once parent ctx is cancelled")
	assert.Equal(t, 0, third.calls(), "third extractor must be skipped once parent ctx is cancelled")
}

type cancelOnExtract struct {
	stub   *stubExtractor
	cancel context.CancelFunc
}

func (c *cancelOnExtract) TypedName() fwkplugin.TypedName { return c.stub.TypedName() }
func (c *cancelOnExtract) Extract(ctx context.Context, in fwkdl.PollInput[int]) error {
	err := c.stub.Extract(ctx, in)
	c.cancel()
	return err
}

func TestGetEndpoint_PortOverride(t *testing.T) {
	parser := func(r io.Reader) (int, error) { return 0, nil }
	ep := &fwkdl.EndpointMetadata{
		Address:     "10.0.0.1",
		NodeAddress: "192.168.1.10",
		MetricsHost: "10.0.0.1:8000",
	}

	cases := []struct {
		name     string
		opts     []Option
		wantHost string
	}{
		{
			name:     "no option uses MetricsHost as-is",
			opts:     nil,
			wantHost: "10.0.0.1:8000",
		},
		{
			name:     "WithPortOverride overrides port with pod IP",
			opts:     []Option{WithPortOverride(9400)},
			wantHost: "10.0.0.1:9400",
		},
		{
			name:     "WithUseNodeAddress scrapes node IP with port override",
			opts:     []Option{WithPortOverride(9400), WithUseNodeAddress()},
			wantHost: "192.168.1.10:9400",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s, err := NewHTTPDataSource("http", "/metrics", TLSOptions{SkipVerify: true}, "test", "test", parser, tc.opts...)
			assert.NoError(t, err)
			got := s.getEndpoint(ep)
			assert.Equal(t, tc.wantHost, got.Host)
			assert.Equal(t, "http", got.Scheme)
			assert.Equal(t, "/metrics", got.Path)
		})
	}
}

// WithUseInferenceEndpoint targets Address:Port instead of MetricsHost unless
// a port override is set or the endpoint lacks an address or port.
func TestGetEndpoint_UseInferenceEndpoint(t *testing.T) {
	parser := func(r io.Reader) (int, error) { return 0, nil }
	cases := []struct {
		name     string
		ep       *fwkdl.EndpointMetadata
		opts     []Option
		wantHost string
	}{
		{
			name:     "without the option MetricsHost is used",
			ep:       &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000", MetricsHost: "10.9.9.9:9090"},
			wantHost: "10.9.9.9:9090",
		},
		{
			name:     "inference address replaces a different MetricsHost",
			ep:       &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000", MetricsHost: "10.9.9.9:9090"},
			opts:     []Option{WithUseInferenceEndpoint()},
			wantHost: "10.0.0.1:8000",
		},
		{
			name:     "IPv6 address is bracketed",
			ep:       &fwkdl.EndpointMetadata{Address: "2001:db8::1", Port: "8000", MetricsHost: "10.9.9.9:9090"},
			opts:     []Option{WithUseInferenceEndpoint()},
			wantHost: "[2001:db8::1]:8000",
		},
		{
			name:     "empty port falls back to MetricsHost",
			ep:       &fwkdl.EndpointMetadata{Address: "10.0.0.1", MetricsHost: "10.9.9.9:9090"},
			opts:     []Option{WithUseInferenceEndpoint()},
			wantHost: "10.9.9.9:9090",
		},
		{
			name:     "empty address falls back to MetricsHost",
			ep:       &fwkdl.EndpointMetadata{Port: "8000", MetricsHost: "10.9.9.9:9090"},
			opts:     []Option{WithUseInferenceEndpoint()},
			wantHost: "10.9.9.9:9090",
		},
		{
			name:     "port override wins",
			ep:       &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000", MetricsHost: "10.9.9.9:9090"},
			opts:     []Option{WithUseInferenceEndpoint(), WithPortOverride(8200)},
			wantHost: "10.0.0.1:8200",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s, err := NewHTTPDataSource("http", "/health", TLSOptions{SkipVerify: true}, "test", "test", parser, tc.opts...)
			assert.NoError(t, err)
			assert.Equal(t, tc.wantHost, s.getEndpoint(tc.ep).Host)
		})
	}
}

// A path may carry a query string, as for SGLang's /v1/loads?format=prometheus,
// and escaped path separators such as %2F stay preserved.
func TestGetEndpoint_PathWithQuery(t *testing.T) {
	parser := func(r io.Reader) (int, error) { return 0, nil }
	ep := &fwkdl.EndpointMetadata{Address: "10.0.0.1", MetricsHost: "10.0.0.1:8000"}
	cases := []struct {
		name string
		path string
		want string
	}{
		{
			name: "path with query string",
			path: "/v1/loads?format=prometheus&include=core",
			want: "http://10.0.0.1:8000/v1/loads?format=prometheus&include=core",
		},
		{
			name: "escaped path separator preserved",
			path: "/tenant%2Fmodel/metrics?format=prometheus",
			want: "http://10.0.0.1:8000/tenant%2Fmodel/metrics?format=prometheus",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s, err := NewHTTPDataSource("http", tc.path, TLSOptions{}, "test", "test", parser)
			require.NoError(t, err)
			got := s.getEndpoint(ep)
			assert.Equal(t, tc.want, got.String())
		})
	}
}

func TestNewHTTPDataSource_RejectsMalformedPath(t *testing.T) {
	parser := func(r io.Reader) (int, error) { return 0, nil }
	cases := []struct {
		name string
		path string
	}{
		{name: "invalid query escape", path: "/v1/loads?%zz"},
		{name: "full URL with scheme and host", path: "http://10.0.0.1:8000/v1/loads?format=prometheus"},
		{name: "scheme-relative host", path: "//10.0.0.1:8000/metrics"},
		{name: "userinfo and host", path: "//user@10.0.0.1/metrics"},
		{name: "opaque URI", path: "http:metrics"},
		{name: "fragment", path: "/v1/loads?format=prometheus#frag"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := NewHTTPDataSource("http", tc.path, TLSOptions{}, "test", "test", parser)
			require.Error(t, err)
		})
	}
}

func TestNewHTTPDataSource_UseNodeAddressWithoutPortOverride(t *testing.T) {
	parser := func(r io.Reader) (int, error) { return 0, nil }
	_, err := NewHTTPDataSource("http", "/metrics", TLSOptions{SkipVerify: true}, "test", "test", parser,
		WithUseNodeAddress())
	require.Error(t, err)
	assert.Contains(t, err.Error(), "WithUseNodeAddress requires a non-zero WithPortOverride")
}

func TestGetEndpoint_UseNodeAddress_FallsBackToPodIP(t *testing.T) {
	parser := func(r io.Reader) (int, error) { return 0, nil }
	ep := &fwkdl.EndpointMetadata{
		Address:     "10.0.0.1",
		NodeAddress: "",
		MetricsHost: "10.0.0.1:8000",
	}
	s, err := NewHTTPDataSource("http", "/metrics", TLSOptions{SkipVerify: true}, "test", "test", parser,
		WithPortOverride(9400), WithUseNodeAddress())
	require.NoError(t, err)
	got := s.getEndpoint(ep)
	assert.Equal(t, "10.0.0.1:9400", got.Host,
		"empty NodeAddress must fall back to pod IP")
}

func TestAppendExtractor(t *testing.T) {
	cases := []struct {
		name      string
		preBound  []fwkplugin.Plugin
		appending fwkplugin.Plugin
		wantErr   error
		wantCount int
	}{
		{
			name:      "valid first append",
			appending: newStubExtractor("ext-a"),
			wantCount: 1,
		},
		{
			name:      "different type appends successfully",
			preBound:  []fwkplugin.Plugin{newStubExtractor("ext-a")},
			appending: newStubExtractor("ext-b"),
			wantCount: 2,
		},
		{
			name:      "wrong type returns error",
			appending: wrongTypedExtractor{},
			wantErr:   ErrExtractorTypeMismatch,
			wantCount: 0,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := newDS(t, "src", &fakeClient{value: 1})
			for _, ext := range tc.preBound {
				require.NoError(t, s.AppendExtractor(ext), "pre-bind setup must succeed")
			}
			err := s.AppendExtractor(tc.appending)
			if tc.wantErr != nil {
				require.ErrorIs(t, err, tc.wantErr)
			} else {
				require.NoError(t, err)
			}
			s.mu.RLock()
			defer s.mu.RUnlock()
			assert.Len(t, s.exts, tc.wantCount)
		})
	}
}

func TestAppendExtractor_PreservesInsertionOrder(t *testing.T) {
	s := newDS(t, "src-order", &fakeClient{value: 1})
	calls := make([]string, 0, 3)
	var mu sync.Mutex
	for _, name := range []string{"a", "b", "c"} {
		wrapped := &orderedStub{stub: newStubExtractor(name), name: name, log: &calls, mu: &mu}
		require.NoError(t, s.AppendExtractor(wrapped))
	}
	require.NoError(t, s.Dispatch(context.Background(), newTestEndpoint()))

	mu.Lock()
	defer mu.Unlock()
	assert.Equal(t, []string{"a", "b", "c"}, calls,
		"contract: extractors run in AppendExtractor-insertion order")
}

type orderedStub struct {
	stub *stubExtractor
	name string
	log  *[]string
	mu   *sync.Mutex
}

func (o *orderedStub) TypedName() fwkplugin.TypedName { return o.stub.TypedName() }
func (o *orderedStub) Extract(ctx context.Context, in fwkdl.PollInput[int]) error {
	o.mu.Lock()
	*o.log = append(*o.log, o.name)
	o.mu.Unlock()
	return o.stub.Extract(ctx, in)
}

func TestTransportPhaseTimeouts(t *testing.T) {
	parser := func(io.Reader) (int, error) { return 0, nil }
	assert.Equal(t, 5*time.Second, baseDialer.Timeout)
	assert.Zero(t, baseDialer.KeepAlive)
	assertTransport := func(t *testing.T, transport *http.Transport) {
		t.Helper()
		assert.NotNil(t, transport.DialContext, "the bounded dialer must be wired")
		assert.Equal(t, 5*time.Second, transport.TLSHandshakeTimeout)
		assert.Equal(t, maxIdleTime, transport.IdleConnTimeout)
	}

	sentinel := errors.New("sentinel dial error")
	// Tests that mutate the shared baseDialer must run without t.Parallel()
	// and restore each field they change.
	originalControlContext := baseDialer.ControlContext
	baseDialer.ControlContext = func(ctx context.Context, network, address string, c syscall.RawConn) error {
		return sentinel
	}
	t.Cleanup(func() { baseDialer.ControlContext = originalControlContext })

	handler := http.HandlerFunc(func(http.ResponseWriter, *http.Request) {})
	// Each scheme scrapes its own server, so the https clone is exercised
	// through its real TLS dial path rather than a plain-http target.
	server := httptest.NewServer(handler)
	defer server.Close()
	tlsServer := httptest.NewTLSServer(handler)
	defer tlsServer.Close()

	for _, tc := range []struct {
		scheme string
		url    string
	}{
		{scheme: "http", url: server.URL},
		{scheme: "https", url: tlsServer.URL},
	} {
		t.Run(tc.scheme, func(t *testing.T) {
			s, err := NewHTTPDataSource(tc.scheme, "/metrics", TLSOptions{SkipVerify: true}, "test", "test", parser)
			require.NoError(t, err)
			cl, ok := s.client.(*client)
			require.True(t, ok, "client must be the concrete scrape client")
			transport, ok := cl.Transport.(*http.Transport)
			require.True(t, ok, "client transport must be an *http.Transport")
			assertTransport(t, transport)

			u, err := url.Parse(tc.url)
			require.NoError(t, err)
			endpoint := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: u.Host}, fwkdl.NewMetrics())
			// The scrape must dial through the shared baseDialer, so the
			// sentinel error must surface instead of a successful scrape.
			_, err = s.Poll(context.Background(), endpoint)
			require.ErrorIs(t, err, sentinel, "scrapes must dial through baseDialer")
		})
	}
}

func TestDispatchClosesStalledTLSHandshake(t *testing.T) {
	listener, err := net.ListenTCP("tcp4", &net.TCPAddr{IP: net.IPv4(127, 0, 0, 1)})
	require.NoError(t, err)
	defer listener.Close()
	// The peer accepts the ClientHello but never sends a ServerHello.
	deadline := time.Now().Add(tlsHandshakeTimeout + 3*time.Second)
	require.NoError(t, listener.SetDeadline(deadline))
	source, err := NewHTTPDataSource("https", "/metrics", TLSOptions{SkipVerify: true}, "test", "stalled",
		func(io.Reader) (int, error) { return 0, nil })
	require.NoError(t, err)
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: listener.Addr().String()}, fwkdl.NewMetrics())
	done := make(chan error, 1)
	go func() { done <- source.Dispatch(t.Context(), ep) }()

	conn, err := listener.AcceptTCP()
	require.NoError(t, err)
	defer conn.Close()
	require.NoError(t, conn.SetReadDeadline(deadline))
	var hello [1]byte
	_, err = io.ReadFull(conn, hello[:])
	require.NoError(t, err)
	require.ErrorIs(t, <-done, context.DeadlineExceeded)
	// Dispatch has returned. Only the transport's handshake deadline bounds the pending connection.
	_, err = io.Copy(io.Discard, conn)
	require.NoError(t, err, "expected EOF from the client before the peer read deadline")
}

// sharingExtractor is a stubExtractor that shares its scrapes with other replicas.
type sharingExtractor struct {
	*stubExtractor
	needs bool
	urls  []string
}

func (*sharingExtractor) SharesScrapes() bool                { return true }
func (*sharingExtractor) SetPeerSource(fwkdl.PeerSource)     {}
func (*sharingExtractor) SetScrapeTiming(_, _ time.Duration) {}
func (e *sharingExtractor) NeedsScrape(_ fwkdl.Endpoint, url string) bool {
	e.urls = append(e.urls, url)
	return e.needs
}

func TestDispatchLeavesEndpointToAnotherReplica(t *testing.T) {
	src := newDS(t, "http", &fakeClient{value: 1})
	first, second := &sharingExtractor{stubExtractor: newStubExtractor("first")}, &sharingExtractor{stubExtractor: newStubExtractor("second")}
	require.NoError(t, src.AppendExtractor(first))
	require.NoError(t, src.AppendExtractor(second))
	rank := func(name string) fwkdl.Endpoint {
		return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: fwkdl.ID{Namespace: "ns", Name: name}, MetricsHost: "10.0.0.1:8000"}, nil)
	}

	require.ErrorIs(t, src.Dispatch(t.Context(), rank("pod-rank-0")), fwkdl.ErrPollSkipped)
	require.ErrorIs(t, src.Dispatch(t.Context(), rank("pod-rank-1")), fwkdl.ErrPollSkipped)
	assert.Zero(t, first.calls())
	assert.Equal(t, []string{"http://10.0.0.1:8000/test", "http://10.0.0.1:8000/test"}, first.urls, "ranks behind one port have one URL")

	second.needs = true
	require.NoError(t, src.Dispatch(t.Context(), rank("pod-rank-0")))
	assert.Equal(t, 1, first.calls(), "one extractor that needs the scrape is enough, and all get it")

	second.needs = false
	local := newStubExtractor("local")
	require.NoError(t, src.AppendExtractor(local))
	require.NoError(t, src.Dispatch(t.Context(), rank("pod-rank-0")))
	assert.Equal(t, 1, local.calls(), "an extractor that does not share needs every scrape")
}

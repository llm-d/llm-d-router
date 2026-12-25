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

package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/go-logr/logr/funcr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"

	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
)

// The gateway reaches in-cluster destinations (Inference Gateway, EPP, model-serving pods).
// Its client must NOT route through HTTP_PROXY/HTTPS_PROXY: it builds an explicit
// http.Transport and leaves the Proxy field nil ("never proxy"). This is the
// opposite of the multimedia downloader, which relies on http.DefaultTransport to
// honor the proxy env. This test fails if someone adds a Proxy to the transport,
// which would send in-cluster traffic through an external forward proxy.
func TestClient_IgnoresProxyEnv(t *testing.T) {
	if newTransport(config.GatewayConfig{}).Proxy != nil {
		t.Fatal("gateway transport must not set Proxy: in-cluster traffic must not route through HTTP(S)_PROXY")
	}
}

func TestClient_RequestPhaseResponseLimit(t *testing.T) {
	payload := bytes.Repeat([]byte("x"), reqcommon.MaxPrefillResponseBytes+1)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write(payload)
	}))
	defer server.Close()
	client := New(config.GatewayConfig{Address: server.URL})
	for _, phase := range []string{PhasePrefill, PhaseEncode, PhaseDecode} {
		for _, trace := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s_trace_%t", phase, trace), func(t *testing.T) {
				ctx := t.Context()
				if trace {
					ctx = log.IntoContext(ctx, funcr.NewJSON(func(string) {}, funcr.Options{Verbosity: logutil.TRACE}))
				}
				resp, err := client.Request(ctx, http.MethodPost, reqcommon.PathCompletions, nil, map[string]string{
					reqcommon.EPPProfileHeaderKey: phase,
				})
				if err != nil {
					t.Fatal(err)
				}
				defer resp.Body.Close()
				n, err := io.Copy(io.Discard, resp.Body)
				if phase == PhaseDecode {
					if n != int64(len(payload)) || err != nil {
						t.Errorf("decode read %d bytes, error %v", n, err)
					}
					return
				}
				var limit *http.MaxBytesError
				if n != reqcommon.MaxPrefillResponseBytes || !errors.As(err, &limit) {
					t.Errorf("expected response limit error after %d bytes, got %d bytes and %v", reqcommon.MaxPrefillResponseBytes, n, err)
				}
			})
		}
	}
}

// redactStrings is the log-redaction safety net: it keeps base64 blobs,
// credential-bearing URLs, and oversized arrays out of trace logs. These cases
// pin each branch.
func TestRedactStrings(t *testing.T) {
	const shortStr = "keep me"
	longBase64 := "data:image/png;base64," + strings.Repeat("A", 60)
	longURL := "https://example.com/" + strings.Repeat("a", 60)
	longHTTP := "http://example.com/" + strings.Repeat("a", 60)
	longPlain := strings.Repeat("x", 60)

	tests := []struct {
		name string
		in   any
		want any
	}{
		{"short string unchanged", shortStr, shortStr},
		{"exactly max length unchanged", strings.Repeat("a", maxRedactStringLen), strings.Repeat("a", maxRedactStringLen)},
		{"long data URI redacted", longBase64, "[base64]"},
		{"long https URL redacted", longURL, "[url]"},
		{"long http URL redacted", longHTTP, "[url]"},
		{"long plain string truncated", longPlain, "..."},
		{"non-string scalar unchanged", 42.0, 42.0},
		{
			"map recurses into values",
			map[string]any{"keep": shortStr, "blob": longBase64},
			map[string]any{"keep": shortStr, "blob": "[base64]"},
		},
		{
			"small array recurses elementwise",
			[]any{shortStr, longURL},
			[]any{shortStr, "[url]"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := redactStrings(tt.in); !reflect.DeepEqual(got, tt.want) {
				t.Errorf("redactStrings(%v) = %v, want %v", tt.in, got, tt.want)
			}
		})
	}
}

// An array longer than the cap keeps the first 10 elements (redacted) and a
// trailing count marker, so a long prompt list cannot flood the log.
func TestRedactStrings_TruncatesLongArray(t *testing.T) {
	const extra = 5
	in := make([]any, maxRedactElems+extra)
	for i := range in {
		in[i] = "elem"
	}

	got, ok := redactStrings(in).([]any)
	if !ok {
		t.Fatalf("expected []any, got %T", redactStrings(in))
	}
	if len(got) != maxRedactElems+1 {
		t.Fatalf("expected %d elements + marker, got %d", maxRedactElems, len(got))
	}
	if marker, want := got[maxRedactElems], fmt.Sprintf("... +%d more", extra); marker != want {
		t.Errorf("truncation marker = %v, want %q", marker, want)
	}
}

// Deeply nested input is cut off at maxRedactDepth with a sentinel, so an
// adversarial body cannot drive recursion toward the encoding/json limit.
func TestRedactStrings_CapsDepth(t *testing.T) {
	var v any = "leaf"
	for i := 0; i < maxRedactDepth+10; i++ {
		v = map[string]any{"k": v}
	}

	got := redactStrings(v)
	for i := 0; i < maxRedactDepth; i++ {
		m, ok := got.(map[string]any)
		if !ok {
			t.Fatalf("level %d: expected map, got %T (%v)", i, got, got)
		}
		got = m["k"]
	}
	if got != "[truncated]" {
		t.Errorf("at depth %d = %v, want %q", maxRedactDepth, got, "[truncated]")
	}
}

func TestRedactBody(t *testing.T) {
	t.Run("valid JSON redacts string values", func(t *testing.T) {
		blob := strings.Repeat("Z", 60)
		body, err := json.Marshal(map[string]any{"model": "m", "image": blob})
		if err != nil {
			t.Fatal(err)
		}

		got, ok := RedactBody(body).(map[string]any)
		if !ok {
			t.Fatalf("expected map[string]any, got %T", RedactBody(body))
		}
		if got["model"] != "m" {
			t.Errorf("short value changed: %v", got["model"])
		}
		if got["image"] != "..." {
			t.Errorf("long value not redacted: %v", got["image"])
		}
	})

	t.Run("non-JSON under max length returned verbatim", func(t *testing.T) {
		if got := RedactBody([]byte("not json")); got != "not json" {
			t.Errorf("redactBody = %v, want verbatim string", got)
		}
	})

	t.Run("non-JSON exactly max length returned verbatim", func(t *testing.T) {
		raw := strings.Repeat("q", maxRedactRawBodyLen)
		if got := RedactBody([]byte(raw)); got != raw {
			t.Errorf("redactBody = %v, want verbatim (boundary is > not >=)", got)
		}
	})

	t.Run("non-JSON over max length truncated", func(t *testing.T) {
		raw := strings.Repeat("q", maxRedactRawBodyLen+50)
		got, ok := RedactBody([]byte(raw)).(string)
		if !ok {
			t.Fatalf("expected string, got %T", RedactBody([]byte(raw)))
		}
		if want := raw[:maxRedactRawBodyLen] + "..."; got != want {
			t.Errorf("redactBody truncation = %q, want %q", got, want)
		}
	})
}

// Request returns a readable body regardless of log level: buffered only at
// TRACE, otherwise the unread stream. This round-trip pins that contract: the
// returned body is fully readable and carries the upstream status.
func TestClient_RequestReturnsReadableBody(t *testing.T) {
	const want = `{"ok":true}`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get(ContentTypeHeader) != reqcommon.ContentTypeJSON {
			t.Errorf("content-type = %q, want %q", r.Header.Get(ContentTypeHeader), reqcommon.ContentTypeJSON)
		}
		if got := r.Header.Get("X-Custom"); got != "v" {
			t.Errorf("custom header not forwarded, got %q", got)
		}
		w.WriteHeader(http.StatusCreated)
		_, _ = io.WriteString(w, want)
	}))
	defer srv.Close()

	c := New(config.GatewayConfig{Address: srv.URL})
	resp, err := c.Post(context.Background(), "/v1/chat/completions", []byte(`{"q":1}`), map[string]string{"X-Custom": "v"})
	if err != nil {
		t.Fatalf("Post: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusCreated {
		t.Errorf("status = %d, want %d", resp.StatusCode, http.StatusCreated)
	}
	got, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("reading body: %v", err)
	}
	if string(got) != want {
		t.Errorf("body = %q, want %q", got, want)
	}
}

// At TRACE the body is buffered into an in-memory reader so it can be logged
// and still handed to the caller; with TRACE off it is left unread to avoid
// holding large prefill/encode responses in memory.
func TestClient_RequestBuffersBodyOnlyAtTrace(t *testing.T) {
	const want = `{"ok":true}`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, want)
	}))
	defer srv.Close()

	c := New(config.GatewayConfig{Address: srv.URL})
	bufferedType := reflect.TypeOf(io.NopCloser(bytes.NewReader(nil)))

	t.Run("trace off leaves body unread", func(t *testing.T) {
		resp, err := c.Post(context.Background(), "/v1/chat/completions", []byte(`{"q":1}`), nil)
		if err != nil {
			t.Fatalf("Post: %v", err)
		}
		defer resp.Body.Close()
		if got := reflect.TypeOf(resp.Body); got == bufferedType {
			t.Errorf("resp.Body buffered with trace off, type = %v", got)
		}
	})

	t.Run("trace on buffers body", func(t *testing.T) {
		logger := funcr.NewJSON(func(string) {}, funcr.Options{Verbosity: logutil.TRACE})
		ctx := log.IntoContext(context.Background(), logger)
		resp, err := c.Post(ctx, "/v1/chat/completions", []byte(`{"q":1}`), nil)
		if err != nil {
			t.Fatalf("Post: %v", err)
		}
		defer resp.Body.Close()
		if got := reflect.TypeOf(resp.Body); got != bufferedType {
			t.Errorf("resp.Body type = %v, want buffered %v", got, bufferedType)
		}
		got, err := io.ReadAll(resp.Body)
		if err != nil {
			t.Fatalf("reading buffered body: %v", err)
		}
		if string(got) != want {
			t.Errorf("body = %q, want %q", got, want)
		}
	})
}

// A declared Content-Length longer than the body ends the TRACE pre-read in
// io.ErrUnexpectedEOF; the caller must still see the status and that error.
func TestClient_RequestTraceReplaysInterruptedBody(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Length", "100")
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = io.WriteString(w, "partial")
	}))
	defer srv.Close()

	logger := funcr.NewJSON(func(string) {}, funcr.Options{Verbosity: logutil.TRACE})
	resp, err := New(config.GatewayConfig{Address: srv.URL}).Post(log.IntoContext(context.Background(), logger), "/v1/chat/completions", []byte(`{}`), nil)
	if err != nil {
		t.Fatalf("Post: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("status = %d, want 503", resp.StatusCode)
	}
	got, readErr := io.ReadAll(resp.Body)
	if string(got) != "partial" {
		t.Errorf("body = %q, want the bytes that arrived", got)
	}
	if !errors.Is(readErr, io.ErrUnexpectedEOF) {
		t.Errorf("read error = %v, want io.ErrUnexpectedEOF", readErr)
	}
}

func TestClient_BaseURLAndTransport(t *testing.T) {
	c := New(config.GatewayConfig{Address: "http://gw:80"})
	if c.BaseURL() != "http://gw:80" {
		t.Errorf("BaseURL = %q, want %q", c.BaseURL(), "http://gw:80")
	}
	if c.Transport() == nil {
		t.Error("Transport must not be nil")
	}
}

// A plaintext gateway client must send gRPC over h2c, which gRPC requires,
// and keep JSON calls on HTTP/1.1 for upstreams that do not speak HTTP/2.
func TestClient_PlaintextGRPCUsesH2CAndJSONStaysHTTP1(t *testing.T) {
	protos := make(chan int, 2)
	srv := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		protos <- r.ProtoMajor
		w.WriteHeader(http.StatusOK)
	}))

	c := New(config.GatewayConfig{Address: srv.URL})

	resp, err := c.Post(context.Background(), "/v1/completions", []byte(`{}`), nil)
	if err != nil {
		t.Fatalf("Post: %v", err)
	}
	_ = resp.Body.Close()
	if got := <-protos; got != 1 {
		t.Errorf("JSON request used HTTP/%d, want HTTP/1", got)
	}

	resp, err = c.StreamGRPC(context.Background(), "/sglang.api.v1.SglangService/Generate", nil, []byte{0, 0, 0, 0, 0})
	if err != nil {
		t.Fatalf("StreamGRPC: %v", err)
	}
	_ = resp.Body.Close()
	if got := <-protos; got != 2 {
		t.Errorf("gRPC request used HTTP/%d, want HTTP/2 (h2c)", got)
	}
}

// StreamGRPC sends its segments in order as one body, with the total length,
// as request.SetSegmentedBody installs it.
func TestClient_StreamGRPCSegmentedBody(t *testing.T) {
	type got struct {
		body          []byte
		contentLength int64
		te            string
	}
	gotCh := make(chan got, 1)
	srv := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		gotCh <- got{body: body, contentLength: r.ContentLength, te: r.Header.Get("TE")}
		w.WriteHeader(http.StatusOK)
	}))

	c := New(config.GatewayConfig{Address: srv.URL})
	head, payload, tail := []byte{0, 0, 0, 0, 7}, []byte("payload"), []byte(nil)
	resp, err := c.StreamGRPC(context.Background(), "/x", nil, head, nil, payload, tail)
	if err != nil {
		t.Fatalf("StreamGRPC: %v", err)
	}
	_ = resp.Body.Close()
	g := <-gotCh
	if want := append(append([]byte{}, head...), payload...); !bytes.Equal(g.body, want) {
		t.Fatalf("body = %q, want %q", g.body, want)
	}
	if g.te != "trailers" {
		t.Fatalf("TE = %q, want trailers", g.te)
	}
	if g.contentLength != int64(len(head)+len(payload)) {
		t.Fatalf("Content-Length = %d, want %d", g.contentLength, len(head)+len(payload))
	}

	// grpcframe.TestSetSegmentedBody covers GetBody replay and the empty body.
}

func TestCheckServerErrorBody(t *testing.T) {
	readErr := errors.New("connection reset")
	for _, tc := range []struct {
		name     string
		status   int
		body     io.Reader
		wantErr  error
		wantBody string
	}{
		{name: "empty_5xx", status: http.StatusInternalServerError, body: strings.NewReader(""), wantErr: ErrEmptyServerError},
		{name: "5xx_with_body", status: http.StatusInternalServerError, body: strings.NewReader("boom"), wantBody: "boom"},
		{name: "5xx_read_error", status: http.StatusBadGateway, body: &failingReader{err: readErr}, wantErr: readErr},
		{name: "empty_4xx_not_read", status: http.StatusTooManyRequests, body: &failingReader{err: readErr}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			resp := &http.Response{StatusCode: tc.status, Body: io.NopCloser(tc.body)}

			err := CheckServerErrorBody(resp)

			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("err = %v, want %v", err, tc.wantErr)
			}
			got, _ := io.ReadAll(resp.Body)
			if string(got) != tc.wantBody {
				t.Fatalf("body = %q, want %q", got, tc.wantBody)
			}
		})
	}
}

type failingReader struct{ err error }

func (r *failingReader) Read([]byte) (int, error) { return 0, r.err }

func TestClient_SignsOutboundRequestsWhenAuthConfigured(t *testing.T) {
	auth, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte("test-shared-secret-key-000000001")}, 0)
	if err != nil {
		t.Fatalf("NewTrustedCallerAuth: %v", err)
	}

	type captured struct {
		profile        string
		authHdr        string
		routingAuthHdr string
		headers        http.Header
		body           []byte
	}
	gotCh := make(chan captured, 2)
	srv := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		gotCh <- captured{
			profile:        r.Header.Get(reqcommon.EPPProfileHeaderKey),
			authHdr:        r.Header.Get(reqcommon.TrustedCallerAuthHeaderKey),
			routingAuthHdr: r.Header.Get(reqcommon.TrustedRoutingAuthHeaderKey),
			headers:        r.Header.Clone(),
			body:           body,
		}
		w.WriteHeader(http.StatusOK)
	}))

	recv := func(t *testing.T) captured {
		t.Helper()
		timer := time.NewTimer(5 * time.Second)
		defer timer.Stop()
		select {
		case got := <-gotCh:
			return got
		case <-t.Context().Done():
			t.Fatal("test context done before the gateway received the request")
		case <-timer.C:
			t.Fatal("timed out waiting for the gateway to receive the request")
		}
		return captured{}
	}

	const revisionHeader = "x-rollout-revision"
	const revision = "ready-revision"
	routing := url.Values{revisionHeader: {revision}}.Encode()

	c := New(config.GatewayConfig{Address: srv.URL}, WithTrustedCallerAuth(auth))

	t.Run("http_post_signs_and_overwrites_forged_header", func(t *testing.T) {
		body := []byte(`{"model":"m","kv_transfer_params":{"do_remote_prefill":true}}`)
		resp, err := c.Post(context.Background(), "/v1/chat/completions", body, map[string]string{
			reqcommon.EPPProfileHeaderKey:        PhasePrefill,
			reqcommon.TrustedCallerAuthHeaderKey: "v1=0.forged",
		})
		if err != nil {
			t.Fatalf("Post: %v", err)
		}
		_ = resp.Body.Close()
		got := recv(t)
		if err := auth.Verify(got.authHdr, got.profile, got.body); err != nil {
			t.Fatalf("Verify(Post) failed: %v", err)
		}
	})

	t.Run("http_post_segments_signs_and_overwrites_forged_header", func(t *testing.T) {
		segments := [][]byte{
			[]byte(`{"messages":`),
			[]byte(`[{"role":"user","content":"` + strings.Repeat("a", 4096) + `"}]`),
			[]byte(`,"kv_transfer_params":{"do_remote_prefill":true}}`),
		}
		resp, err := c.PostSegments(t.Context(), "/v1/chat/completions", segments, map[string]string{
			reqcommon.EPPProfileHeaderKey:        PhasePrefill,
			reqcommon.TrustedCallerAuthHeaderKey: "v1=0.forged",
		})
		if err != nil {
			t.Fatalf("PostSegments: %v", err)
		}
		_ = resp.Body.Close()
		got := recv(t)
		if err := auth.Verify(got.authHdr, got.profile, got.body); err != nil {
			t.Fatalf("Verify(PostSegments) failed: %v", err)
		}
	})

	t.Run("grpc_stream_signs_segmented_body", func(t *testing.T) {
		seg1, seg2 := []byte{0, 0, 0, 0, 5}, []byte("hello")
		resp, err := c.StreamGRPC(context.Background(), "/vllm.Inference/Generate", map[string]string{
			reqcommon.EPPProfileHeaderKey: PhaseDecode,
		}, seg1, seg2)
		if err != nil {
			t.Fatalf("StreamGRPC: %v", err)
		}
		_ = resp.Body.Close()
		got := recv(t)
		if err := auth.Verify(got.authHdr, got.profile, got.body); err != nil {
			t.Fatalf("Verify(StreamGRPC) failed: %v", err)
		}
	})

	t.Run("grpc_stream_unsigned_skips_signing_and_strips_forged_header", func(t *testing.T) {
		seg1, seg2 := []byte{0, 0, 0, 0, 5}, []byte("hello")
		resp, err := c.StreamGRPCUnsigned(context.Background(), "/vllm.Inference/Generate", map[string]string{
			reqcommon.EPPProfileHeaderKey:        PhaseEncode,
			reqcommon.TrustedCallerAuthHeaderKey: "v1=0.forged",
		}, seg1, seg2)
		if err != nil {
			t.Fatalf("StreamGRPCUnsigned: %v", err)
		}
		_ = resp.Body.Close()
		got := recv(t)
		if got.authHdr != "" {
			t.Fatalf("%s = %q, want empty on StreamGRPCUnsigned", reqcommon.TrustedCallerAuthHeaderKey, got.authHdr)
		}
	})

	t.Run("unconfigured_client_strips_preexisting_auth_header", func(t *testing.T) {
		plain := New(config.GatewayConfig{Address: srv.URL})
		resp, err := plain.Post(context.Background(), "/v1/chat/completions", []byte(`{}`), map[string]string{
			reqcommon.EPPProfileHeaderKey:        PhasePrefill,
			reqcommon.TrustedCallerAuthHeaderKey: "v1=0.forged",
		})
		if err != nil {
			t.Fatalf("Post: %v", err)
		}
		_ = resp.Body.Close()
		got := recv(t)
		if got.authHdr != "" {
			t.Fatalf("%s = %q, want empty when auth is unconfigured", reqcommon.TrustedCallerAuthHeaderKey, got.authHdr)
		}
	})
	t.Run("post_signs_routing_headers", func(t *testing.T) {
		body := []byte(`{"model":"m"}`)
		resp, err := c.Post(t.Context(), "/v1/chat/completions", body, map[string]string{
			reqcommon.EPPProfileHeaderKey:         PhaseDecode,
			revisionHeader:                        revision,
			reqcommon.TrustedRoutingAuthHeaderKey: routing,
		})
		if err != nil {
			t.Fatalf("Post: %v", err)
		}
		_ = resp.Body.Close()
		got := recv(t)
		if err := auth.Verify(got.authHdr, got.profile, got.body); err != nil {
			t.Fatalf("Verify(Post) failed: %v", err)
		}
		verified, err := auth.VerifyRoutingHeaders(got.routingAuthHdr, PhaseDecode, got.body)
		if err != nil {
			t.Fatalf("VerifyRoutingHeaders(Post) failed: %v", err)
		}
		if v := verified.Get(revisionHeader); v != revision {
			t.Fatalf("verified %s = %q, want %q", revisionHeader, v, revision)
		}
	})

	t.Run("grpc_stream_unsigned_signs_routing_headers", func(t *testing.T) {
		seg1, seg2 := []byte{0, 0, 0, 0, 5}, []byte("hello")
		resp, err := c.StreamGRPCUnsigned(t.Context(), "/vllm.Inference/Generate", map[string]string{
			reqcommon.EPPProfileHeaderKey:         PhaseDecode,
			revisionHeader:                        revision,
			reqcommon.TrustedRoutingAuthHeaderKey: routing,
		}, seg1, seg2)
		if err != nil {
			t.Fatalf("StreamGRPCUnsigned: %v", err)
		}
		_ = resp.Body.Close()
		got := recv(t)
		if got.authHdr != "" {
			t.Fatalf("%s = %q, want empty on StreamGRPCUnsigned", reqcommon.TrustedCallerAuthHeaderKey, got.authHdr)
		}
		if v := got.headers.Get(revisionHeader); v != revision {
			t.Fatalf("forwarded %s = %q, want %q", revisionHeader, v, revision)
		}
		verified, err := auth.VerifyRoutingHeaders(got.routingAuthHdr, PhaseDecode, got.body)
		if err != nil {
			t.Fatalf("VerifyRoutingHeaders(StreamGRPCUnsigned) failed: %v", err)
		}
		if v := verified.Get(revisionHeader); v != revision {
			t.Fatalf("verified %s = %q, want %q", revisionHeader, v, revision)
		}
	})

	t.Run("post_overwrites_forged_routing_proof", func(t *testing.T) {
		resp, err := c.Post(t.Context(), "/v1/chat/completions", []byte(`{}`), map[string]string{
			reqcommon.EPPProfileHeaderKey:         PhaseDecode,
			revisionHeader:                        "evil",
			reqcommon.TrustedRoutingAuthHeaderKey: revisionHeader + "=evil;v1=0.forged",
		})
		if err != nil {
			t.Fatalf("Post: %v", err)
		}
		_ = resp.Body.Close()
		got := recv(t)
		if got.routingAuthHdr != "" {
			t.Fatalf("%s = %q, want forged proof stripped", reqcommon.TrustedRoutingAuthHeaderKey, got.routingAuthHdr)
		}
		if err := auth.Verify(got.authHdr, got.profile, got.body); err != nil {
			t.Fatalf("Verify(Post) failed: %v", err)
		}
	})

	t.Run("unconfigured_client_strips_routing_auth_header", func(t *testing.T) {
		plain := New(config.GatewayConfig{Address: srv.URL})
		headers := map[string]string{
			reqcommon.EPPProfileHeaderKey:         PhaseDecode,
			revisionHeader:                        revision,
			reqcommon.TrustedRoutingAuthHeaderKey: routing,
		}
		resp, err := plain.Post(t.Context(), "/v1/chat/completions", []byte(`{}`), headers)
		if err != nil {
			t.Fatalf("Post: %v", err)
		}
		_ = resp.Body.Close()
		if got := recv(t); got.routingAuthHdr != "" {
			t.Fatalf("Post %s = %q, want empty when auth is unconfigured", reqcommon.TrustedRoutingAuthHeaderKey, got.routingAuthHdr)
		}
		resp, err = plain.StreamGRPCUnsigned(t.Context(), "/vllm.Inference/Generate", headers, []byte{0, 0, 0, 0, 5}, []byte("hello"))
		if err != nil {
			t.Fatalf("StreamGRPCUnsigned: %v", err)
		}
		_ = resp.Body.Close()
		if got := recv(t); got.routingAuthHdr != "" {
			t.Fatalf("StreamGRPCUnsigned %s = %q, want empty when auth is unconfigured", reqcommon.TrustedRoutingAuthHeaderKey, got.routingAuthHdr)
		}
	})
}

// recordingTransport answers 200 and keeps the headers of every request.
type recordingTransport struct {
	headers []http.Header
}

func (rt *recordingTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.Body != nil {
		_, _ = io.Copy(io.Discard, req.Body)
		_ = req.Body.Close()
	}
	rt.headers = append(rt.headers, req.Header.Clone())
	return &http.Response{StatusCode: http.StatusOK, Header: http.Header{}, Body: http.NoBody, Request: req}, nil
}

// segmentedBodyTransport records whether the in-process RoundTripper could take
// each request body without copying.
type segmentedBodyTransport struct {
	segmented []bool
}

func (rt *segmentedBodyTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	_, ok := reqcommon.SegmentedBody(req)
	rt.segmented = append(rt.segmented, ok)
	if req.Body != nil {
		_, _ = io.Copy(io.Discard, req.Body)
		_ = req.Body.Close()
	}
	return &http.Response{StatusCode: http.StatusOK, Header: http.Header{}, Body: http.NoBody, Request: req}, nil
}

func TestClient_SetSegmentedBodyInProcessOnly(t *testing.T) {
	tests := []struct {
		name      string
		inProcess bool
	}{
		{name: "in_process", inProcess: true},
		{name: "remote", inProcess: false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rt := &segmentedBodyTransport{}
			c := newClient(rt, "http://epp.local", tc.inProcess)
			resp, err := c.Post(t.Context(), "/v1/completions", []byte(`{}`), nil)
			if err != nil {
				t.Fatalf("Post: %v", err)
			}
			_ = resp.Body.Close()
			if resp, err = c.StreamGRPC(t.Context(), "/vllm.Inference/Generate", nil, []byte{0, 0, 0, 0, 0}); err != nil {
				t.Fatalf("StreamGRPC: %v", err)
			}
			_ = resp.Body.Close()

			want := []bool{tc.inProcess, tc.inProcess}
			if !reflect.DeepEqual(rt.segmented, want) {
				t.Errorf("SegmentedBody per call = %v, want %v", rt.segmented, want)
			}
		})
	}
}

func TestClient_InProcessTrustTokenOnEveryCall(t *testing.T) {
	const token = "process-token"
	const revisionHeader = "x-rollout-revision"
	rt := &recordingTransport{}
	c := NewWithRoundTripper(rt, "http://epp.local", WithInProcessTrustToken(token))
	headers := map[string]string{
		reqcommon.EPPProfileHeaderKey:         PhaseEncode,
		reqcommon.TrustedCallerAuthHeaderKey:  "v1=0.forged",
		reqcommon.TrustedRoutingAuthHeaderKey: url.Values{revisionHeader: {"r1"}}.Encode(),
		revisionHeader:                        "r1",
	}
	seg := []byte{0, 0, 0, 0, 0}

	resp, err := c.Post(t.Context(), "/v1/completions", []byte(`{}`), headers)
	if err != nil {
		t.Fatalf("Post: %v", err)
	}
	_ = resp.Body.Close()
	if resp, err = c.StreamGRPC(t.Context(), "/vllm.Inference/Generate", headers, seg); err != nil {
		t.Fatalf("StreamGRPC: %v", err)
	}
	_ = resp.Body.Close()
	if resp, err = c.StreamGRPCUnsigned(t.Context(), "/vllm.Inference/Generate", headers, seg); err != nil {
		t.Fatalf("StreamGRPCUnsigned: %v", err)
	}
	_ = resp.Body.Close()
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://epp.local/v1/completions", nil)
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	c.SignRequest(req)
	rt.headers = append(rt.headers, req.Header)

	if len(rt.headers) != 4 {
		t.Fatalf("recorded %d calls, want 4", len(rt.headers))
	}
	for i, h := range rt.headers {
		if got := h.Get(reqcommon.TrustedCallerAuthHeaderKey); got != token {
			t.Errorf("call %d: %s = %q, want %q", i, reqcommon.TrustedCallerAuthHeaderKey, got, token)
		}
		if got := h.Get(reqcommon.TrustedRoutingAuthHeaderKey); got != "" {
			t.Errorf("call %d: %s = %q, want empty without a signing key", i, reqcommon.TrustedRoutingAuthHeaderKey, got)
		}
		if got := h.Get(revisionHeader); got != "r1" {
			t.Errorf("call %d: %s = %q, want %q", i, revisionHeader, got, "r1")
		}
	}
}

func TestClient_InProcessTrustTokenWithSigningKey(t *testing.T) {
	const token = "process-token"
	const revisionHeader = "x-rollout-revision"
	auth, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte("test-shared-secret-key-000000001")}, 0)
	if err != nil {
		t.Fatalf("NewTrustedCallerAuth: %v", err)
	}
	rt := &recordingTransport{}
	c := NewWithRoundTripper(rt, "http://epp.local", WithInProcessTrustToken(token), WithTrustedCallerAuth(auth))
	body := []byte(`{}`)
	resp, err := c.Post(t.Context(), "/v1/completions", body, map[string]string{
		reqcommon.EPPProfileHeaderKey:         PhaseDecode,
		reqcommon.TrustedRoutingAuthHeaderKey: url.Values{revisionHeader: {"r1"}}.Encode(),
		revisionHeader:                        "r1",
	})
	if err != nil {
		t.Fatalf("Post: %v", err)
	}
	_ = resp.Body.Close()

	h := rt.headers[0]
	if got := h.Get(reqcommon.TrustedCallerAuthHeaderKey); got != token {
		t.Errorf("%s = %q, want the token %q in place of a signature", reqcommon.TrustedCallerAuthHeaderKey, got, token)
	}
	verified, err := auth.VerifyRoutingHeaders(h.Get(reqcommon.TrustedRoutingAuthHeaderKey), PhaseDecode, body)
	if err != nil {
		t.Fatalf("VerifyRoutingHeaders: %v", err)
	}
	if got := verified.Get(revisionHeader); got != "r1" {
		t.Errorf("verified %s = %q, want %q", revisionHeader, got, "r1")
	}
}

func TestClient_PostSegments(t *testing.T) {
	longBlob := strings.Repeat("x", 60)
	segments := [][]byte{
		[]byte(`{"image":"`),
		[]byte(longBlob),
		[]byte(`","model":"m"}`),
	}
	wantBody := `{"image":"` + longBlob + `","model":"m"}`

	type captured struct {
		body             string
		contentLength    int64
		transferEncoding []string
		header           string
	}
	gotCh := make(chan captured, 2)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		gotCh <- captured{
			body:             string(body),
			contentLength:    r.ContentLength,
			transferEncoding: r.TransferEncoding,
			header:           r.Header.Get("X-Custom"),
		}
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, `{"ok":true}`)
	}))
	defer srv.Close()

	c := New(config.GatewayConfig{Address: srv.URL})

	t.Run("sends_exact_content_length_without_chunking", func(t *testing.T) {
		resp, err := c.PostSegments(context.Background(), "/v1/chat/completions", segments, map[string]string{"X-Custom": "v"})
		if err != nil {
			t.Fatalf("PostSegments: %v", err)
		}
		_ = resp.Body.Close()

		got := <-gotCh
		if got.body != wantBody {
			t.Errorf("body = %q, want %q", got.body, wantBody)
		}
		if got.contentLength != int64(len(wantBody)) {
			t.Errorf("Content-Length = %d, want %d", got.contentLength, len(wantBody))
		}
		if len(got.transferEncoding) != 0 {
			t.Errorf("Transfer-Encoding = %v, want empty (known Content-Length)", got.transferEncoding)
		}
		if got.header != "v" {
			t.Errorf("X-Custom = %q, want %q", got.header, "v")
		}
	})

	t.Run("trace_joins_and_redacts_segments", func(t *testing.T) {
		var logs []string
		logger := funcr.NewJSON(func(line string) { logs = append(logs, line) }, funcr.Options{Verbosity: logutil.TRACE})
		ctx := log.IntoContext(context.Background(), logger)

		resp, err := c.PostSegments(ctx, "/v1/chat/completions", segments, nil)
		if err != nil {
			t.Fatalf("PostSegments: %v", err)
		}
		_ = resp.Body.Close()
		<-gotCh

		joinedLogs := strings.Join(logs, "\n")
		if !strings.Contains(joinedLogs, `"image":"..."`) {
			t.Errorf("TRACE log did not redact segmented body: %s", joinedLogs)
		}
		if strings.Contains(joinedLogs, longBlob) {
			t.Errorf("TRACE log leaked unredacted blob: %s", joinedLogs)
		}
	})
}

func TestClientReturnsRedirect(t *testing.T) {
	target := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		t.Error("unexpected request to redirect target")
	}))
	defer target.Close()
	source := httptest.NewServer(http.RedirectHandler(target.URL, http.StatusTemporaryRedirect))
	defer source.Close()

	client := NewWithTransport(nil, source.URL)
	resp, err := client.Post(t.Context(), reqcommon.PathChatCompletions, []byte(`{}`), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusTemporaryRedirect {
		t.Fatalf("got status %d, want temporary redirect", resp.StatusCode)
	}
}

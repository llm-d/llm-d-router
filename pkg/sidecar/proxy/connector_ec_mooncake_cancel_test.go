/*
Copyright 2027 The llm-d Authors.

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

package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"syscall"
	"testing"
	"testing/synctest"
	"time"

	"github.com/felixge/httpsnoop"
	"github.com/go-logr/logr"
	"github.com/go-zeromq/zmq4"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

func readECMooncakeTransferID(t *testing.T, r *http.Request) string {
	t.Helper()
	var req struct {
		EC struct {
			Items []map[string]string `json:"ec_items"`
		} `json:"ec_transfer_params"`
	}
	if !assert.NoError(t, json.NewDecoder(r.Body).Decode(&req)) || !assert.Len(t, req.EC.Items, 1) {
		return ""
	}
	return req.EC.Items[0][ecMooncakeFieldTransferID]
}

func recordECMooncakePushes(t *testing.T, srv *Server) <-chan string {
	t.Helper()
	pushed := make(chan string, 2)
	srv.encoderProxies.Add("encoder:8000", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		id := readECMooncakeTransferID(t, r)
		select {
		case pushed <- id:
		default:
			t.Error("unexpected extra encoder request")
			return
		}
		_, _ = fmt.Fprintf(w, `{"ec_transfer_params":{"hash-%s":{"metadata":{"image_grid_thw":[[1,4,6]]}}}}`, id)
	}))
	return pushed
}

func runECMooncakeConsumer(t *testing.T, port, prefill, decode int, logger logr.Logger) []string {
	t.Helper()
	cfg := Config{
		DecoderURL:     &url.URL{Scheme: "http", Host: "decoder:8000"},
		KVConnector:    constants.KVConnectorNIXLV2,
		ECConnector:    constants.ECConnectorMooncake,
		ECMooncakePort: port,
	}
	if prefill == 0 {
		cfg.ECMooncakePodIP = "127.0.0.1"
	}
	srv := NewProxy(cfg)
	srv.logger = logger
	srv.allowlistValidator = &AllowlistValidator{}

	pushed := recordECMooncakePushes(t, srv)

	const refusal = `{"error":"refused"}`
	backend := func(code int) http.Handler {
		if code == http.StatusOK {
			return statusHandler(code, `{"kv_transfer_params":{}}`)
		}
		return statusHandler(code, refusal)
	}
	srv.decoderProxy = backend(decode)
	if decode == 0 {
		srv.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			t.Error("unexpected decode after prefill rejection")
			w.WriteHeader(http.StatusInternalServerError)
		})
	}
	body, err := json.Marshal(userMessageRequest(imageURLItem("https://example.com/a.jpg"), imageURLItem("https://example.com/b.jpg")))
	require.NoError(t, err)
	req := httptest.NewRequestWithContext(t.Context(), http.MethodPost, reqcommon.PathChatCompletions, bytes.NewReader(body))
	req.Header.Set(routing.EncoderEndpointsHeader, "encoder:8000")
	if prefill != 0 {
		const host = "127.0.0.1:8000"
		srv.prefillerProxies.Add(host, backend(prefill))
		req.Header.Set(routing.PrefillEndpointHeader, host)
	}
	rec := httptest.NewRecorder()
	srv.disaggregatedPrefillHandler(reqcommon.APITypeChatCompletions)(rec, req)
	want := decode
	if prefill >= http.StatusBadRequest {
		want = prefill
	}
	require.Equal(t, want, rec.Code, rec.Body.String())
	if want != http.StatusOK {
		assert.JSONEq(t, refusal, rec.Body.String())
	}
	require.Len(t, pushed, 2)
	ids := []string{<-pushed, <-pushed}
	require.NotEmpty(t, ids[0])
	require.NotEmpty(t, ids[1])
	require.NotEqual(t, ids[0], ids[1])
	return ids
}

// vLLM binds rank 1 at the port immediately after rank 0. Keep rank 0
// bound while trying its neighbor so another listener cannot take its port.
func listenECMooncakeRanks(ctx context.Context, t *testing.T) (zmq4.Socket, zmq4.Socket) {
	t.Helper()
	for range 10 {
		first := zmq4.NewRep(ctx)
		if err := first.Listen("tcp://127.0.0.1:0"); err != nil {
			_ = first.Close()
			t.Fatalf("listen on rank 0: %v", err)
		}
		port := first.Addr().(*net.TCPAddr).Port + 1
		if !routing.IsTCPPort(port) {
			_ = first.Close()
			continue
		}
		second := zmq4.NewRep(ctx)
		err := second.Listen(fmt.Sprintf("tcp://127.0.0.1:%d", port))
		if err == nil {
			return first, second
		}
		_ = first.Close()
		_ = second.Close()
		require.ErrorIs(t, err, syscall.EADDRINUSE)
	}
	t.Fatal("could not bind two consecutive EC Mooncake ports")
	return nil, nil
}

func replyECMooncake(t *testing.T, control zmq4.Socket, reply string) map[string]string {
	t.Helper()
	msg, err := control.Recv()
	require.NoError(t, err, "waiting for control request on %s", control.Addr())
	require.Len(t, msg.Frames, 1)
	var req map[string]string
	require.NoError(t, json.Unmarshal(msg.Frames[0], &req))
	require.NoError(t, control.Send(zmq4.NewMsgString(reply)))
	return req
}

const ecMooncakeCancelled = `{"ok":true,"result":{"cancelled":true}}`

func checkECMooncakeCancellations(t *testing.T, first, second zmq4.Socket, pushed []string) {
	t.Helper()
	port := first.Addr().(*net.TCPAddr).Port
	peers := fmt.Sprintf(`{"ok":true,"result":{"ports":[%d,%d]}}`, port, port+1)
	require.Equal(t, map[string]string{"op": "peers"}, replyECMooncake(t, first, peers))
	for rank, control := range []zmq4.Socket{first, second} {
		cancelled := make([]string, 0, len(pushed))
		for range pushed {
			req := replyECMooncake(t, control, ecMooncakeCancelled)
			require.Equal(t, "cancel", req["op"])
			cancelled = append(cancelled, req[ecMooncakeFieldTransferID])
		}
		assert.ElementsMatch(t, pushed, cancelled, "rank %d", rank)
	}
}

func TestECMooncakeConsumerRejection(t *testing.T) {
	for _, tc := range []struct {
		name            string
		prefill, decode int
	}{
		{name: "decoder_rejects", decode: http.StatusBadRequest},
		{name: "prefiller_rejects", prefill: http.StatusUnprocessableEntity},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
			defer cancel()
			first, second := listenECMooncakeRanks(ctx, t)
			defer first.Close()
			defer second.Close()
			port := first.Addr().(*net.TCPAddr).Port
			pushed := runECMooncakeConsumer(t, port, tc.prefill, tc.decode, logr.Discard())
			checkECMooncakeCancellations(t, first, second, pushed)
		})
	}
}

func TestECMooncakeAbandonedBeforeDispatch(t *testing.T) {
	for _, tc := range []struct {
		name       string
		prefill    string
		status     int
		body       string
		disconnect bool
		pending    bool
		wantCode   int
	}{
		{name: "partial_encoder_failure", status: http.StatusInternalServerError, wantCode: http.StatusBadGateway},
		{name: "sibling_in_flight", status: http.StatusBadRequest, pending: true, wantCode: http.StatusBadGateway},
		{name: "invalid_metadata", prefill: "127.0.0.1:8000", status: http.StatusOK, body: `{"ec_transfer_params":{"a":{},"b":{}}}`, wantCode: http.StatusBadGateway},
		{name: "disconnect_during_encode", status: http.StatusBadGateway, disconnect: true},
		{name: "disconnect_before_decode", status: http.StatusOK, body: `{"ec_transfer_params":{"b":{"metadata":{"image_grid_thw":[[1,4,6]]}}}}`, disconnect: true},
		{name: "disconnect_before_prefill", prefill: "127.0.0.1:8000", status: http.StatusOK, body: `{"ec_transfer_params":{"b":{"metadata":{"image_grid_thw":[[1,4,6]]}}}}`, disconnect: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			controlCtx, stop := context.WithTimeout(t.Context(), 3*time.Second)
			defer stop()
			first, second := listenECMooncakeRanks(controlCtx, t)
			defer first.Close()
			defer second.Close()
			srv := NewProxy(Config{
				DecoderURL:      &url.URL{Scheme: "http", Host: "decoder:8000"},
				ECMooncakePort:  first.Addr().(*net.TCPAddr).Port,
				ECMooncakePodIP: "127.0.0.1",
			})
			srv.logger = logr.Discard()
			srv.allowlistValidator = &AllowlistValidator{}
			srv.handlePDConnector = func(http.ResponseWriter, *http.Request, string, p2pRouting, reqcommon.APIType) {
				t.Error("unexpected prefill after abandoned encode")
			}
			srv.decoderProxy = http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
				t.Error("unexpected decode after abandoned encode")
			})

			ctx, disconnect := context.WithCancel(t.Context())
			defer disconnect()
			ids := make([]string, 2)
			pushed := make(chan struct{})
			srv.encoderProxies.Add("first:8000", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				ids[0] = readECMooncakeTransferID(t, r)
				if tc.pending {
					close(pushed)
					select {
					case <-r.Context().Done():
						w.WriteHeader(http.StatusBadGateway)
					case <-controlCtx.Done():
						t.Error("failed encoder did not cancel its sibling")
					}
					return
				}
				_, _ = w.Write([]byte(`{"ec_transfer_params":{"a":{"metadata":{"image_grid_thw":[[1,4,6]]}}}}`))
				close(pushed)
			}))
			srv.encoderProxies.Add("second:8000", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				ids[1] = readECMooncakeTransferID(t, r)
				select {
				case <-pushed:
				case <-controlCtx.Done():
					t.Error("first encoder did not push")
					return
				}
				statusHandler(tc.status, tc.body).ServeHTTP(w, r)
				if tc.disconnect {
					disconnect()
				}
			}))

			req := chatRequest(t, userMessageRequest(imageURLItem("https://example.com/a.jpg"), imageURLItem("https://example.com/b.jpg"))).WithContext(ctx)
			rec := httptest.NewRecorder()
			rec.Code = 0 // A disconnected client must receive no response.
			srv.handleECMooncake(rec, withContextLogger(srv, req), tc.prefill, []string{"first:8000", "second:8000"}, p2pRouting{}, reqcommon.APITypeChatCompletions)
			assert.Equal(t, tc.wantCode, rec.Code, rec.Body.String())
			require.NotEmpty(t, ids[0])
			require.NotEmpty(t, ids[1])
			require.NotEqual(t, ids[0], ids[1])
			checkECMooncakeCancellations(t, first, second, ids)
		})
	}
}

func TestECMooncakeDisconnectDuringBootstrap(t *testing.T) {
	controlCtx, stop := context.WithTimeout(t.Context(), 3*time.Second)
	defer stop()
	first, second := listenECMooncakeRanks(controlCtx, t)
	defer first.Close()
	defer second.Close()

	ctx, disconnect := context.WithCancel(t.Context())
	defer disconnect()
	bootstrap := startMooncakeBootstrapStub(t, `{"0":{"engine_id":"prefill-engine"}}`)
	release := make(chan struct{})
	bootstrap.setOnQuery(func() {
		disconnect()
		select {
		case <-release:
		case <-controlCtx.Done():
		}
	})
	srv := NewProxy(Config{
		DecoderURL:            &url.URL{Scheme: "http", Host: "decoder:8000"},
		KVConnector:           constants.KVConnectorMooncake,
		MooncakeBootstrapPort: bootstrap.port,
		ECConnector:           constants.ECConnectorMooncake,
		ECMooncakePort:        first.Addr().(*net.TCPAddr).Port,
	})
	srv.logger = logr.Discard()
	srv.allowlistValidator = &AllowlistValidator{}
	pushed := recordECMooncakePushes(t, srv)
	host := "127.0.0.1:8000"
	srv.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		t.Error("unexpected inference during bootstrap")
		w.WriteHeader(http.StatusBadGateway)
	})
	srv.prefillerProxies.Add(host, srv.decoderProxy)
	req := chatRequest(t, userMessageRequest(imageURLItem("https://example.com/a.jpg"))).WithContext(ctx)
	req.Header.Set(routing.PrefillEndpointHeader, host)
	req.Header.Set(routing.EncoderEndpointsHeader, "encoder:8000")
	rec := httptest.NewRecorder()
	before := snapshotStageMetrics(t)
	srv.disaggregatedPrefillHandler(reqcommon.APITypeChatCompletions)(rec, req)
	close(release)
	require.ErrorIs(t, ctx.Err(), context.Canceled)
	require.Len(t, pushed, 1)
	id := <-pushed
	require.NotEmpty(t, id)
	require.Equal(t, http.StatusBadGateway, rec.Code)
	assert.Equal(t, routing.StageUnattributed, rec.Header().Get(routing.FailedStageHeader))
	assert.Equal(t, stageMetrics{encodeCount: 1}, snapshotStageMetrics(t).delta(before))
	checkECMooncakeCancellations(t, first, second, []string{id})

	// A disconnected waiter must leave the shared query running.
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		engines, ok := srv.mooncakeEngineIDs.Get(host)
		assert.True(c, ok)
		assert.Equal(c, "prefill-engine", engines["0"])
	}, time.Second, time.Millisecond)
	assert.EqualValues(t, 1, bootstrap.queries.Load())
}

func TestECMooncakeDisconnectWithCachedBootstrap(t *testing.T) {
	ctx, stop := context.WithTimeout(t.Context(), 3*time.Second)
	defer stop()
	first, second := listenECMooncakeRanks(ctx, t)
	defer first.Close()
	defer second.Close()
	pushes := &ecMooncakePushes{host: "127.0.0.1", port: first.Addr().(*net.TCPAddr).Port, transferIDs: []string{"test-id"}}
	srv := NewProxy(Config{DecoderURL: &url.URL{Scheme: "http", Host: "decoder:8000"}, KVConnector: constants.KVConnectorMooncake})
	srv.logger = logr.Discard()
	srv.allowlistValidator = &AllowlistValidator{}
	host := "127.0.0.1:8000"
	srv.mooncakeEngineIDs.Add(host, map[string]string{"0": "cached"})
	srv.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		t.Error("unexpected inference after disconnect")
		w.WriteHeader(http.StatusBadGateway)
	})
	srv.prefillerProxies.Add(host, srv.decoderProxy)
	// A cached lookup can succeed even if the request was canceled on entry.
	client, disconnect := context.WithCancel(context.WithValue(ctx, ecMooncakePushesKey, pushes))
	req := chatRequest(t, textChatBody()).WithContext(client)
	disconnect()
	srv.handleMooncake(httptest.NewRecorder(), withContextLogger(srv, req), host, p2pRouting{}, reqcommon.APITypeChatCompletions)
	checkECMooncakeCancellations(t, first, second, pushes.transferIDs)
	assert.True(t, srv.mooncakeEngineIDs.Contains(host))
}

func newECMooncakeChunkedProxy(t *testing.T, port int, logger logr.Logger) (*Server, <-chan string) {
	t.Helper()
	srv := NewProxy(Config{
		DecoderURL:      &url.URL{Scheme: "http", Host: "decoder:8000"},
		KVConnector:     constants.KVConnectorNIXLV2,
		EnableP2PPull:   true,
		DecodeChunkSize: 2,
		ECMooncakePort:  port,
		ECMooncakePodIP: "127.0.0.1",
	})
	srv.logger = logger
	srv.allowlistValidator = &AllowlistValidator{}
	return srv, recordECMooncakePushes(t, srv)
}

func TestECMooncakeDisconnectBeforeFirstChunk(t *testing.T) {
	controlCtx, stop := context.WithTimeout(t.Context(), 3*time.Second)
	defer stop()
	first, second := listenECMooncakeRanks(controlCtx, t)
	defer first.Close()
	defer second.Close()
	srv, pushed := newECMooncakeChunkedProxy(t, first.Addr().(*net.TCPAddr).Port, logr.Discard())
	srv.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		t.Error("unexpected first chunk")
		w.WriteHeader(http.StatusBadGateway)
	})
	ctx, disconnect := context.WithCancel(t.Context())
	defer disconnect()
	// SSE headers are prepared after P2P routing and before the first chunk.
	rec := httptest.NewRecorder()
	writer := httpsnoop.Wrap(rec, httpsnoop.Hooks{
		Header: func(next httpsnoop.HeaderFunc) httpsnoop.HeaderFunc {
			return func() http.Header {
				h := next()
				if h.Get(reqcommon.HeaderContentType) == reqcommon.MediaTypeEventStream {
					disconnect()
				}
				return h
			}
		},
	})
	body := userMessageRequest(imageURLItem("https://example.com/a.jpg"))
	body[reqcommon.FieldStream] = true
	body[reqcommon.FieldMaxTokens] = 6
	req := chatRequest(t, body).WithContext(ctx)
	p2p := p2pRouting{source: &kvSource{kvRequestID: "prior", p2pPeer: p2pPeer{host: "127.0.0.1", port: 7778}}}
	srv.handleECMooncake(writer, withContextLogger(srv, req), "", []string{"encoder:8000"}, p2p, reqcommon.APITypeChatCompletions)
	require.ErrorIs(t, ctx.Err(), context.Canceled)
	require.Len(t, pushed, 1)
	id := <-pushed
	require.NotEmpty(t, id)
	assert.Empty(t, rec.Body.String())
	checkECMooncakeCancellations(t, first, second, []string{id})
}

type cancelOnChunkMarshal context.CancelFunc

func (cancel cancelOnChunkMarshal) MarshalJSON() ([]byte, error) {
	cancel()
	return []byte(`"test-model"`), nil
}

func TestECMooncakeDisconnectMarshalingFirstChunk(t *testing.T) {
	controlCtx, stop := context.WithTimeout(t.Context(), 3*time.Second)
	defer stop()
	first, second := listenECMooncakeRanks(controlCtx, t)
	defer first.Close()
	defer second.Close()
	pushes := &ecMooncakePushes{
		host:              "127.0.0.1",
		port:              first.Addr().(*net.TCPAddr).Port,
		transferIDs:       []string{"test-id"},
		decoderIsConsumer: true,
	}
	ctx, disconnect := context.WithCancel(context.WithValue(t.Context(), ecMooncakePushesKey, pushes))
	defer disconnect()
	srv := NewProxy(Config{DecodeChunkSize: 2})
	srv.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		t.Error("unexpected dispatch of canceled first chunk")
		w.WriteHeader(http.StatusBadGateway)
	})
	raw := []byte(`{"model":"test-model","messages":[],"max_tokens":6}`)
	body, err := decodeRequestBody(raw)
	require.NoError(t, err)
	body[reqcommon.FieldModel] = cancelOnChunkMarshal(disconnect)
	req := httptest.NewRequestWithContext(ctx, http.MethodPost, reqcommon.PathChatCompletions, bytes.NewReader(raw))
	srv.runChunkedDecodeFromMap(httptest.NewRecorder(), req, body, raw, nil)
	require.ErrorIs(t, ctx.Err(), context.Canceled)
	checkECMooncakeCancellations(t, first, second, pushes.transferIDs)
}

func TestECMooncakeChunkedDecodeAfterHandoff(t *testing.T) {
	for _, tc := range []struct {
		name, prefill, response string
	}{
		{name: "after_prefill", prefill: "127.0.0.1:8000", response: `{"kv_transfer_params":{}}`},
		{name: "after_first_chunk", response: chatResponse("ab", finishReasonLength, 3, 2)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				sink := &errorCaptureSink{}
				srv, pushed := newECMooncakeChunkedProxy(t, invalidECMooncakePort, logr.New(sink))
				ctx, disconnect := context.WithCancel(t.Context())
				defer disconnect()
				var consumed []string
				consumer := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					consumed = append(consumed, readECMooncakeTransferID(t, r))
					statusHandler(http.StatusOK, tc.response).ServeHTTP(w, r)
					disconnect()
				})
				srv.decoderProxy = consumer
				if tc.prefill != "" {
					srv.prefillerProxies.Add(tc.prefill, consumer)
					srv.decoderProxy = http.HandlerFunc(func(http.ResponseWriter, *http.Request) { t.Error("unexpected decode after prefill") })
				}
				body := userMessageRequest(imageURLItem("https://example.com/a.jpg"))
				body[reqcommon.FieldMaxTokens] = 6
				req := chatRequest(t, body).WithContext(ctx)
				p2p := p2pRouting{source: &kvSource{kvRequestID: "prior", p2pPeer: p2pPeer{host: "127.0.0.1", port: 7778}}}
				srv.handleECMooncake(httptest.NewRecorder(), withContextLogger(srv, req), tc.prefill, []string{"encoder:8000"}, p2p, reqcommon.APITypeChatCompletions)
				require.Len(t, pushed, 1)
				id := <-pushed
				require.NotEmpty(t, id)
				require.Equal(t, []string{id}, consumed)
				synctest.Sleep(time.Second)
				assert.Empty(t, sink.snapshot(), "unexpected cancellation after handoff")
			})
		})
	}
}

func TestECMooncakeMarshalFailureBeforeDispatch(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	first, second := listenECMooncakeRanks(ctx, t)
	defer first.Close()
	defer second.Close()
	pushes := &ecMooncakePushes{
		host:        "127.0.0.1",
		port:        first.Addr().(*net.TCPAddr).Port,
		transferIDs: []string{"test-id"},
	}
	req := chatRequest(t, textChatBody()).WithContext(context.WithValue(ctx, ecMooncakePushesKey, pushes))
	srv := NewProxy(Config{DecoderURL: &url.URL{Scheme: "http", Host: "decoder:8000"}})
	rec := httptest.NewRecorder()
	body := map[string]any{reqcommon.FieldMessages: json.RawMessage("{")}
	srv.runPDPipeline(rec, req, body, "", "request", p2pRouting{encodeRan: true}, reqcommon.APITypeChatCompletions)
	require.Equal(t, http.StatusBadRequest, rec.Code)
	checkECMooncakeCancellations(t, first, second, pushes.transferIDs)
}

func TestECMooncakeDisconnectDuringDecode(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sink := &errorCaptureSink{}
		srv := NewProxy(Config{
			DecoderURL:      &url.URL{Scheme: "http", Host: "decoder:8000"},
			ECMooncakePort:  invalidECMooncakePort,
			ECMooncakePodIP: "127.0.0.1",
		})
		srv.logger = logr.New(sink)
		srv.allowlistValidator = &AllowlistValidator{}
		var id string
		srv.encoderProxies.Add("encoder:8000", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			id = readECMooncakeTransferID(t, r)
			_, _ = w.Write([]byte(`{"ec_transfer_params":{"a":{"metadata":{"image_grid_thw":[[1,4,6]]}}}}`))
		}))
		ctx, disconnect := context.WithCancel(t.Context())
		defer disconnect()
		srv.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			assert.NotEmpty(t, id)
			assert.Equal(t, id, readECMooncakeTransferID(t, r))
			disconnect()
			w.WriteHeader(http.StatusBadGateway)
		})

		req := chatRequest(t, userMessageRequest(imageURLItem("https://example.com/a.jpg"))).WithContext(ctx)
		rec := httptest.NewRecorder()
		srv.handleECMooncake(rec, withContextLogger(srv, req), "", []string{"encoder:8000"}, p2pRouting{}, reqcommon.APITypeChatCompletions)
		require.ErrorIs(t, ctx.Err(), context.Canceled)
		require.Equal(t, http.StatusBadGateway, rec.Code)
		synctest.Sleep(time.Second)
		assert.Empty(t, sink.snapshot(), "unexpected cancellation after dispatch")
	})
}

// An invalid port makes a cleanup attempt observable as a dial error
// without opening an OS socket inside synctest.
const invalidECMooncakePort = 65536

func TestECMooncakeConsumerNoCancellation(t *testing.T) {
	for _, tc := range []struct {
		name            string
		prefill, decode int
	}{
		{name: "decoder_accepts", decode: http.StatusOK},
		{name: "decoder_rejects_after_prefill", prefill: http.StatusOK, decode: http.StatusBadRequest},
		{name: "decoder_outcome_unknown", decode: http.StatusBadGateway},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				sink := &errorCaptureSink{}
				runECMooncakeConsumer(t, invalidECMooncakePort, tc.prefill, tc.decode, logr.New(sink))
				synctest.Sleep(time.Second)
				assert.Empty(t, sink.snapshot(), "unexpected cancellation")
			})
		})
	}
}

func TestECMooncakeCancelFailurePreservesRejection(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sink := &errorCaptureSink{}
		runECMooncakeConsumer(t, invalidECMooncakePort, 0, http.StatusBadRequest, logr.New(sink))
		synctest.Wait()
		logged := sink.snapshot()
		require.Len(t, logged, 1)
		var addrErr *net.AddrError
		assert.ErrorAs(t, logged[0].err, &addrErr)
	})
}

func TestECMooncakeCancelHandshakeTimeout(t *testing.T) {
	// The TCP listener accepts a connection into its backlog but never speaks ZMTP.
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	defer listener.Close()
	pushes := ecMooncakePushes{host: "127.0.0.1", port: listener.Addr().(*net.TCPAddr).Port, transferIDs: []string{"test-id"}}
	result := make(chan error, 1)
	ctx := t.Context()
	go func() { result <- pushes.cancel(ctx, time.Now().Add(50*time.Millisecond)) }()
	select {
	case err := <-result:
		var netErr net.Error
		require.ErrorAs(t, err, &netErr)
		assert.True(t, netErr.Timeout())
	case <-time.After(2 * time.Second):
		t.Fatal("control handshake outlived its deadline")
	}
}

func cancelECMooncakePair(t *testing.T, firstReply string) error {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	control := zmq4.NewRep(ctx)
	defer control.Close()
	require.NoError(t, control.Listen("tcp://127.0.0.1:0"))
	port := control.Addr().(*net.TCPAddr).Port
	pushes := ecMooncakePushes{host: "127.0.0.1", port: port, transferIDs: []string{"first", "second"}}
	result := make(chan error, 1)
	go func() { result <- pushes.cancel(ctx, time.Now().Add(time.Second)) }()

	peers := fmt.Sprintf(`{"ok":true,"result":{"ports":[%d]}}`, port)
	require.Equal(t, map[string]string{"op": "peers"}, replyECMooncake(t, control, peers))
	assert.Equal(t, map[string]string{"op": "cancel", "transfer_id": "first"}, replyECMooncake(t, control, firstReply))
	assert.Equal(t, map[string]string{"op": "cancel", "transfer_id": "second"}, replyECMooncake(t, control, ecMooncakeCancelled))
	return <-result
}

func TestECMooncakeCancelAcknowledged(t *testing.T) {
	require.NoError(t, cancelECMooncakePair(t, ecMooncakeCancelled))
}

func TestECMooncakeCancelContinuesAfterRefusal(t *testing.T) {
	for _, tc := range []struct {
		name, reply string
	}{
		{name: "request_refused", reply: `{"ok":false,"error":"refused"}`},
		{name: "transfer_not_cancelled", reply: `{"ok":true,"result":{"cancelled":false}}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := cancelECMooncakePair(t, tc.reply)
			require.Error(t, err)
			var netErr net.Error
			assert.NotErrorAs(t, err, &netErr)
		})
	}
}

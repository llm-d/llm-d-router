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

	"github.com/go-logr/logr"
	"github.com/go-zeromq/zmq4"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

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

	pushed := make(chan string, 2)
	srv.encoderProxies.Add("encoder:8000", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			EC struct {
				Items []map[string]string `json:"ec_items"`
			} `json:"ec_transfer_params"`
		}
		if !assert.NoError(t, json.NewDecoder(r.Body).Decode(&req)) || !assert.Len(t, req.EC.Items, 1) {
			return
		}
		id := req.EC.Items[0][ecMooncakeFieldTransferID]
		select {
		case pushed <- id:
		default:
			t.Error("unexpected extra encoder request")
			return
		}
		_, _ = fmt.Fprintf(w, `{"ec_transfer_params":{"hash-%s":{"metadata":{"image_grid_thw":[[1,4,6]]}}}}`, id)
	}))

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
		})
	}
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

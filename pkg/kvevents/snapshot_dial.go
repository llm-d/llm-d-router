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

package kvevents

import (
	"context"
	"fmt"
	"net"
	"strings"

	"github.com/go-zeromq/zmq4"
	"github.com/go-zeromq/zmq4/transport"
)

// zmq4 does not let a transport replace its own tcp one, so ctxTransport takes
// another scheme.
const ctxTCPScheme = "kvevents-tcp"

func init() {
	if err := zmq4.RegisterTransport(ctxTCPScheme, ctxTransport{transport.New("tcp")}); err != nil {
		panic(err)
	}
}

// ctxTransport closes each dialed connection when the context of its socket
// ends, as it does on Close. A zmq4 socket waits for the peer's handshake
// without a deadline, and neither its context nor Close reaches a connection
// in that state.
type ctxTransport struct{ transport.Transport }

func (t ctxTransport) Dial(ctx context.Context, dialer transport.Dialer, addr string) (net.Conn, error) {
	conn, err := t.Transport.Dial(ctx, dialer, addr)
	if err != nil {
		return nil, err
	}
	context.AfterFunc(ctx, func() { _ = conn.Close() })
	return conn, nil
}

// dialSnapshot connects sock, created with ctx, to a tcp snapshot endpoint. The
// handshake and every later read on the connection fail once ctx ends.
func dialSnapshot(ctx context.Context, sock zmq4.Socket, endpoint string) error {
	if addr, ok := strings.CutPrefix(endpoint, "tcp://"); ok {
		endpoint = ctxTCPScheme + "://" + addr
	}
	return withCtxErr(ctx, sock.Dial(endpoint))
}

// withCtxErr adds the error of ctx, if it ended, to err. The error of a read on
// a connection that ctxTransport closed says only that the connection is closed.
func withCtxErr(ctx context.Context, err error) error {
	if err != nil && ctx.Err() != nil {
		return fmt.Errorf("%w: %w", ctx.Err(), err)
	}
	return err
}

/*
Copyright 2025 The llm-d Authors.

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
	"context"
	"net"
	"net/url"
	"testing"
	"time"

	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

// startOn starts a proxy with the given ListenHost on an ephemeral port and
// returns the address it listens on.
func startOn(t *testing.T, host string) net.Addr {
	t.Helper()
	ctx, cancel := context.WithCancel(newTestContext())
	decoder, _ := url.Parse("http://127.0.0.1:1")
	proxy := NewProxy(Config{Port: "0", ListenHost: host, DecoderURL: decoder, KVConnector: constants.KVConnectorNIXLV2})
	proxy.allowlistValidator = &AllowlistValidator{enabled: false}
	done := make(chan error, 1)
	go func() { done <- proxy.Start(ctx) }()
	select {
	case <-proxy.readyCh:
	case err := <-done:
		t.Fatalf("proxy exited before listening: %v", err)
	case <-time.After(10 * time.Second):
		t.Fatal("proxy did not start")
	}
	t.Cleanup(func() {
		cancel()
		<-done
	})
	return proxy.addr
}

func TestListenHostBindsTheGivenAddress(t *testing.T) {
	addr := startOn(t, "127.0.0.1").(*net.TCPAddr)
	if !addr.IP.Equal(net.IPv4(127, 0, 0, 1)) {
		t.Fatalf("listening on %v, want 127.0.0.1", addr)
	}
}

func TestListenHostEmptyBindsEveryInterface(t *testing.T) {
	addr := startOn(t, "").(*net.TCPAddr)
	if !addr.IP.IsUnspecified() {
		t.Fatalf("listening on %v, want the unspecified address", addr)
	}
}

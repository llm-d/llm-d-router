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

package p2p

import (
	"context"
	"encoding/json"
	"net"
	"net/netip"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"golang.org/x/net/dns/dnsmessage"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/discovery/dnspeer"
	"github.com/llm-d/llm-d-router/pkg/epp/statesync"
)

// serveDNS answers every A query with addrs and returns the server's address.
func serveDNS(t *testing.T, addrs ...netip.Addr) string {
	t.Helper()
	conn, err := net.ListenPacket("udp", "127.0.0.1:0")
	require.NoError(t, err)
	t.Cleanup(func() { _ = conn.Close() })
	go func() {
		packet := make([]byte, 512)
		for {
			n, client, err := conn.ReadFrom(packet)
			if err != nil {
				return
			}
			var message dnsmessage.Message
			if message.Unpack(packet[:n]) != nil || len(message.Questions) != 1 {
				continue
			}
			message.Response = true
			message.Additionals = nil
			for _, addr := range addrs {
				message.Answers = append(message.Answers, dnsmessage.Resource{
					Header: dnsmessage.ResourceHeader{Name: message.Questions[0].Name, Type: dnsmessage.TypeA, Class: dnsmessage.ClassINET},
					Body:   &dnsmessage.AResource{A: addr.As4()},
				})
			}
			if reply, err := message.Pack(); err == nil {
				_, _ = conn.WriteTo(reply, client)
			}
		}
	}()
	return conn.LocalAddr().String()
}

// Two replicas find each other through one DNS name, as behind a headless Service, and sync over v2.
func TestV2SyncWithDNSPeerDiscovery(t *testing.T) {
	addrs := []netip.Addr{netip.MustParseAddr("127.0.0.1"), netip.MustParseAddr("127.0.0.2")}
	// dns-peer-discovery dials every replica on the same port.
	listeners := make([]net.Listener, len(addrs))
	port := "0"
	for i, addr := range addrs {
		listener, err := net.Listen("tcp", net.JoinHostPort(addr.String(), port))
		if err != nil {
			t.Skipf("the replicas need two loopback addresses: %v", err)
		}
		t.Cleanup(func() { _ = listener.Close() })
		listeners[i] = listener
		_, port, err = net.SplitHostPort(listener.Addr().String())
		require.NoError(t, err)
	}

	server := serveDNS(t, addrs...)
	system := net.DefaultResolver
	t.Cleanup(func() { net.DefaultResolver = system })
	net.DefaultResolver = &net.Resolver{PreferGo: true, Dial: func(ctx context.Context, network, _ string) (net.Conn, error) {
		return (&net.Dialer{}).DialContext(ctx, network, server)
	}}
	params := json.RawMessage(`{"hostname":"epp-peers.router.svc.cluster.local.","port":"` + port + `"}`)
	replicas := make([]*replica, len(addrs))
	for i, addr := range addrs {
		t.Setenv("POD_IP", addr.String())
		plugin, err := dnspeer.Factory("peers", fwkplugin.StrictDecoder(params), nil)
		require.NoError(t, err)
		discovery := plugin.(fwkdl.PeerDiscovery)
		store := statesync.NewMemoryPeerStore()
		store.SetReady(discovery.Ready())
		go func() { _ = discovery.Start(t.Context(), fwkdl.NewPeerNotifier(store)) }()

		syncer := newP2PSyncer(t.Context(), "p2p", addr.String(), listeners[i].Addr().String(), "", 30*time.Second, 10*time.Second)
		syncer.protocolVersion = protocolVersionV2
		// Traffic between the two addresses has the source 127.0.0.1.
		syncer.acceptAnyAddress = true
		syncer.SetPeerSource(store)
		require.NoError(t, listeners[i].Close())
		require.NoError(t, syncer.Start(t.Context()))
		replicas[i] = &replica{syncer: syncer, loads: newLoads()}
	}

	a, b := replicas[0], replicas[1]
	a.loads.set(testEndpointID, 2)
	b.loads.set(testEndpointID, 1)
	publishUntil(t, func() bool { return a.requests(testEndpointID) == 3 && b.requests(testEndpointID) == 3 }, a, b)
	for i, r := range replicas {
		r.syncer.linksMu.Lock()
		link := r.syncer.links[types.NamespacedName{Name: addrs[1-i].String()}]
		r.syncer.linksMu.Unlock()
		require.NotNil(t, link)
		require.EqualValues(t, linkProtocolV2, link.protocol())
	}
}

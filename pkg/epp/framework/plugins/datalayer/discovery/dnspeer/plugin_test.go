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

package dnspeer

import (
	"context"
	"encoding/json"
	"errors"
	"net/netip"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/statesync"
)

func newPlugin(t *testing.T, params string) *Plugin {
	t.Helper()
	p, err := Factory("peers", fwkplugin.StrictDecoder(json.RawMessage(params)), nil)
	require.NoError(t, err)
	return p.(*Plugin)
}

func addresses(store *statesync.MemoryPeerStore) []string {
	found := make([]string, 0, 2)
	for _, peer := range store.Peers() {
		found = append(found, peer.Address+":"+peer.Port)
	}
	return found
}

func TestStartFollowsTheLookups(t *testing.T) {
	t.Setenv("POD_IP", "10.0.0.1")
	p := newPlugin(t, `{"hostname":"epp-peers.ns.svc","port":"9002"}`)
	require.Equal(t, types.NamespacedName{Name: "10.0.0.1"}, p.SelfID())

	steps := []struct {
		answer []string
		err    error
		want   []string
		ready  bool
	}{
		{err: errors.New("no such host"), want: []string{}},
		{answer: []string{"10.0.0.1", "10.0.0.2", "10.0.0.3"}, want: []string{"10.0.0.2:9002", "10.0.0.3:9002"}, ready: true},
		{err: errors.New("server misbehaving"), want: []string{"10.0.0.2:9002", "10.0.0.3:9002"}, ready: true},
		{answer: []string{"10.0.0.4", "::ffff:10.0.0.1", "10.0.0.3"}, want: []string{"10.0.0.3:9002", "10.0.0.4:9002"}, ready: true},
		{answer: []string{"10.0.0.1"}, want: []string{}, ready: true},
	}
	synctest.Test(t, func(t *testing.T) {
		var lookups atomic.Int32
		p.ready = make(chan struct{})
		p.lookup = func(ctx context.Context, network, host string) ([]netip.Addr, error) {
			step := steps[lookups.Add(1)-1]
			deadline, ok := ctx.Deadline()
			if network != "ip4" || host != "epp-peers.ns.svc" || !ok || time.Until(deadline) != refreshInterval {
				t.Errorf("lookup of %s %s with %s left", network, host, time.Until(deadline))
			}
			found := make([]netip.Addr, 0, len(step.answer))
			for _, addr := range step.answer {
				found = append(found, netip.MustParseAddr(addr))
			}
			return found, step.err
		}
		store := statesync.NewMemoryPeerStore()
		ctx, cancel := context.WithCancel(t.Context())
		done := make(chan error, 1)
		go func() { done <- p.Start(ctx, fwkdl.NewPeerNotifier(store)) }()

		for i, step := range steps {
			synctest.Wait()
			require.EqualValues(t, i+1, lookups.Load())
			require.Equal(t, step.want, addresses(store))
			select {
			case <-p.Ready():
				require.True(t, step.ready, "step %d", i)
			default:
				require.False(t, step.ready, "step %d", i)
			}
			if i < len(steps)-1 {
				time.Sleep(refreshInterval)
			}
		}
		cancel()
		require.NoError(t, <-done)
	})
}

func TestResolveUsesTheSystemResolver(t *testing.T) {
	t.Setenv("POD_IP", "127.0.0.2")
	found, err := newPlugin(t, `{"hostname":"localhost","port":"9002"}`).resolve(t.Context())
	require.NoError(t, err)
	require.Equal(t, map[netip.Addr]struct{}{netip.MustParseAddr("127.0.0.1"): {}}, found)
}

// A second Start announces the peers again and leaves Ready closed.
func TestStartAgain(t *testing.T) {
	t.Setenv("POD_IP", "10.0.0.1")
	p := newPlugin(t, `{"hostname":"epp-peers","port":"9002"}`)
	synctest.Test(t, func(t *testing.T) {
		p.ready = make(chan struct{})
		p.lookup = func(context.Context, string, string) ([]netip.Addr, error) {
			return []netip.Addr{netip.MustParseAddr("10.0.0.1"), netip.MustParseAddr("10.0.0.2")}, nil
		}
		for range 2 {
			store := statesync.NewMemoryPeerStore()
			ctx, cancel := context.WithCancel(t.Context())
			done := make(chan error, 1)
			go func() { done <- p.Start(ctx, fwkdl.NewPeerNotifier(store)) }()
			<-p.Ready()
			synctest.Wait()
			require.Equal(t, []string{"10.0.0.2:9002"}, addresses(store))
			cancel()
			require.NoError(t, <-done)
		}
	})
}

// The lookup asks for the family of POD_IP, and a replica is not its own peer.
func TestPodIPForms(t *testing.T) {
	for _, tc := range []struct {
		name, podIP, network, self string
	}{
		{name: "ipv4", podIP: "10.0.0.1", network: "ip4", self: "10.0.0.1"},
		{name: "ipv4_mapped", podIP: "::ffff:10.0.0.1", network: "ip4", self: "10.0.0.1"},
		{name: "ipv6", podIP: "fd00::1", network: "ip6", self: "fd00::1"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("POD_IP", tc.podIP)
			p := newPlugin(t, `{"hostname":"epp-peers","port":"9002"}`)
			p.lookup = func(_ context.Context, network, _ string) ([]netip.Addr, error) {
				require.Equal(t, tc.network, network)
				return []netip.Addr{netip.MustParseAddr(tc.self)}, nil
			}
			found, err := p.resolve(t.Context())
			require.NoError(t, err)
			require.Empty(t, found)
			require.Equal(t, types.NamespacedName{Name: tc.self}, p.SelfID())
		})
	}
}

func TestHostnameIsTrimmed(t *testing.T) {
	require.Equal(t, "epp-peers", newPlugin(t, `{"hostname":" epp-peers ","port":"9002"}`).hostname)
}

func TestStartNeedsPodIP(t *testing.T) {
	t.Setenv("POD_IP", "")
	p := newPlugin(t, `{"hostname":"epp-peers","port":"9002"}`)
	require.Empty(t, p.SelfID())
	require.ErrorContains(t, p.Start(t.Context(), fwkdl.NewPeerNotifier(statesync.NewMemoryPeerStore())), "POD_IP")
}

func TestFactoryErrors(t *testing.T) {
	tests := []struct {
		name    string
		params  string
		wantErr string
	}{
		{name: "no_hostname", params: `{"port":"9002"}`, wantErr: "'hostname' parameter is required"},
		{name: "blank_hostname", params: `{"hostname":"   ","port":"9002"}`, wantErr: "'hostname' parameter is required"},
		{name: "hostname_with_space", params: `{"hostname":"epp peers","port":"9002"}`, wantErr: `invalid 'hostname' "epp peers"`},
		{name: "hostname_with_port", params: `{"hostname":"epp-peers:9002","port":"9002"}`, wantErr: `invalid 'hostname' "epp-peers:9002"`},
		{name: "no_port", params: `{"hostname":"epp-peers"}`, wantErr: "'port' must be in the range"},
		{name: "port_zero", params: `{"hostname":"epp-peers","port":"0"}`, wantErr: "'port' must be in the range"},
		{name: "port_out_of_range", params: `{"hostname":"epp-peers","port":"65536"}`, wantErr: "'port' must be in the range"},
		{name: "unknown_field", params: `{"hostname":"epp-peers","port":"9002","selector":"app=epp"}`, wantErr: "unknown field"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Factory("peers", fwkplugin.StrictDecoder(json.RawMessage(tc.params)), nil)
			require.ErrorContains(t, err, tc.wantErr)
		})
	}
}

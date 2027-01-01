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

package filepeer

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/statesync"
)

func newPlugin(t *testing.T, path string, watch bool) *Plugin {
	t.Helper()
	params, err := json.Marshal(map[string]any{"path": path, "watchFile": watch})
	require.NoError(t, err)
	p, err := Factory("peers", fwkplugin.StrictDecoder(params), nil)
	require.NoError(t, err)
	return p.(*Plugin)
}

func TestFactoryErrors(t *testing.T) {
	for _, tc := range []struct {
		name, params, want string
	}{
		{"missing_path", `{}`, "'path' parameter is required"},
		{"blank_path", `{"path":"  "}`, "'path' parameter is required"},
		{"unknown_parameter", `{"path":"peers.yaml","hostname":"epp"}`, "unknown field"},
		{"invalid_watch", `{"path":"peers.yaml","watchFile":"yes"}`, "watchFile"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Factory("peers", fwkplugin.StrictDecoder(json.RawMessage(tc.params)), nil)
			require.ErrorContains(t, err, tc.want)
		})
	}
}

func TestStartNeedsPodIP(t *testing.T) {
	t.Setenv("POD_IP", "")
	p := newPlugin(t, "absent.yaml", false)
	require.Empty(t, p.SelfID())
	require.ErrorContains(t, p.Start(t.Context(), fwkdl.NewPeerNotifier(statesync.NewMemoryPeerStore())), "POD_IP")
}

func TestInvalidInitialFile(t *testing.T) {
	t.Setenv("POD_IP", "10.0.0.1")
	for _, tc := range []struct {
		name, content, want string
	}{
		{"missing", "", "open"},
		{"empty", "\n", "initial load"},
		{"no_peers", "{}", "peers"},
		{"null_peers", "peers: null", "peers"},
		{"unknown_field", "peers: [{address: 10.0.0.2, port: 9002, addr: localhost}]", "addr"},
		{"second_document", "peers: []\n---\npeers: []", "one document"},
		{"invalid_address", "peers: [{address: epp, port: 9002}]", "address"},
		{"unspecified_address", "peers: [{address: 0.0.0.0, port: 9002}]", "address"},
		{"no_port", "peers: [{address: 10.0.0.2}]", "port"},
		{"zero_port", "peers: [{address: 10.0.0.2, port: 0}]", "port"},
		{"port_too_large", "peers: [{address: 10.0.0.2, port: 65536}]", "port"},
		{"duplicate_ip", "peers: [{address: 10.0.0.2, port: 9002}, {address: '::ffff:10.0.0.2', port: 9003}]", "duplicate"},
		{"too_large", "peers: []\n#" + strings.Repeat("x", 1<<20), "1 MiB"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "peers.yaml")
			if tc.content != "" {
				require.NoError(t, os.WriteFile(path, []byte(tc.content), 0o600))
			}
			p := newPlugin(t, path, true)
			store := statesync.NewMemoryPeerStore()
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			require.ErrorContains(t, p.Start(ctx, fwkdl.NewPeerNotifier(store)), tc.want)
			require.Empty(t, store.Peers())
			select {
			case <-p.Ready():
				t.Fatal("discovery became ready after a failed initial load")
			default:
			}
		})
	}
}

func TestStartReloadsWholePeerSets(t *testing.T) {
	t.Setenv("POD_IP", "::ffff:10.0.0.1")
	path := filepath.Join(t.TempDir(), "peers.yaml")
	require.NoError(t, os.WriteFile(path, []byte(`peers:
- address: 10.0.0.1
  port: "9002"
- address: 10.0.0.2
  port: "9002"
- address: fd00::3
  port: "9003"
`), 0o600))
	synctest.Test(t, func(t *testing.T) {
		p := newPlugin(t, path, true)
		require.Equal(t, types.NamespacedName{Name: "10.0.0.1"}, p.SelfID())
		store := statesync.NewMemoryPeerStore()
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		done := make(chan error, 1)
		go func() { done <- p.Start(ctx, fwkdl.NewPeerNotifier(store)) }()
		select {
		case <-p.Ready():
		case err := <-done:
			t.Fatalf("discovery stopped before readiness: %v", err)
		}
		initial := []fwkdl.PeerMetadata{
			{ID: types.NamespacedName{Name: "10.0.0.2"}, Address: "10.0.0.2", Port: "9002"},
			{ID: types.NamespacedName{Name: "fd00::3"}, Address: "fd00::3", Port: "9003"},
		}
		require.Equal(t, initial, store.Peers())
		tick := func() {
			time.Sleep(refreshInterval)
			synctest.Wait()
		}
		require.NoError(t, os.WriteFile(path, []byte("peers: [{address: 10.0.0.4, port: 9002}, {address: bad, port: 9002}]"), 0o600))
		tick()
		require.Equal(t, initial, store.Peers())
		require.NoError(t, os.Remove(path))
		tick()
		require.Equal(t, initial, store.Peers())

		replacement := path + ".new"
		require.NoError(t, os.WriteFile(replacement, []byte(`{"peers":[{"address":"10.0.0.2","port":"9004"},{"address":"10.0.0.5","port":"9002"}]}`), 0o600))
		require.NoError(t, os.Rename(replacement, path))
		tick()
		require.Equal(t, []fwkdl.PeerMetadata{
			{ID: types.NamespacedName{Name: "10.0.0.2"}, Address: "10.0.0.2", Port: "9004"},
			{ID: types.NamespacedName{Name: "10.0.0.5"}, Address: "10.0.0.5", Port: "9002"},
		}, store.Peers())
		require.NoError(t, os.WriteFile(path, []byte("peers: []"), 0o600))
		tick()
		require.Empty(t, store.Peers())
		cancel()
		require.NoError(t, <-done)
	})
}

// Without watchFile, changes take effect on the next Start.
func TestStartReadsOnceByDefault(t *testing.T) {
	t.Setenv("POD_IP", "fd00::1")
	path := filepath.Join(t.TempDir(), "peers.yaml")
	require.NoError(t, os.WriteFile(path, []byte("peers: []"), 0o600))
	synctest.Test(t, func(t *testing.T) {
		params, err := json.Marshal(map[string]string{"path": path})
		require.NoError(t, err)
		plugin, err := Factory("", fwkplugin.StrictDecoder(params), nil)
		require.NoError(t, err)
		p := plugin.(*Plugin)
		require.Equal(t, types.NamespacedName{Name: "fd00::1"}, p.SelfID())
		store := statesync.NewMemoryPeerStore()
		run := func() context.CancelFunc {
			ctx, cancel := context.WithCancel(t.Context())
			done := make(chan error, 1)
			go func() { done <- p.Start(ctx, fwkdl.NewPeerNotifier(store)) }()
			synctest.Wait()
			select {
			case <-p.Ready():
			default:
				t.Fatal("discovery did not become ready")
			}
			return func() {
				cancel()
				require.NoError(t, <-done)
			}
		}
		stop := run()
		require.NoError(t, os.WriteFile(path, []byte("peers: [{address: 'fd00::2', port: 9002}]"), 0o600))
		time.Sleep(2 * refreshInterval)
		synctest.Wait()
		require.Empty(t, store.Peers())
		stop()
		stop = run()
		require.Equal(t, []fwkdl.PeerMetadata{
			{ID: types.NamespacedName{Name: "fd00::2"}, Address: "fd00::2", Port: "9002"},
		}, store.Peers())
		stop()
	})
}

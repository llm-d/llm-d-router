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

package file

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

// recordingNotifier captures Upsert and Delete calls for assertions.
type recordingNotifier struct {
	mu       sync.Mutex
	upserted []*fwkdl.EndpointMetadata
	deleted  []types.NamespacedName
	events   []string
}

func (r *recordingNotifier) Upsert(meta *fwkdl.EndpointMetadata) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.upserted = append(r.upserted, meta)
	r.events = append(r.events, "upsert:"+meta.ID.String()+":"+string(meta.RankSpace))
}

func (r *recordingNotifier) Delete(id types.NamespacedName) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.deleted = append(r.deleted, id)
	r.events = append(r.events, "delete:"+id.String())
}

func (r *recordingNotifier) upsertedNames() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	names := make([]string, len(r.upserted))
	for i, m := range r.upserted {
		names[i] = m.ID.String()
	}
	return names
}

func writeTemp(t *testing.T, content string) string {
	t.Helper()
	f, err := os.CreateTemp(t.TempDir(), "endpoints-*.yaml")
	require.NoError(t, err)
	_, err = f.WriteString(content)
	require.NoError(t, err)
	require.NoError(t, f.Close())
	return f.Name()
}

func newFD(path string, watch bool) *FileDiscovery {
	return &FileDiscovery{
		path:            path,
		watchFile:       watch,
		validateAddress: validateIPv4Address,
		pollInterval:    defaultPollInterval,
		endpoints:       make(map[types.NamespacedName]struct{}),
		ready:           make(chan struct{}),
	}
}

const validYAML = `
endpoints:
  - name: ep1
    namespace: ns1
    address: "10.0.0.1"
    port: "8000"
  - name: ep2
    address: "10.0.0.2"
    port: "8001"
`

func TestFactory_MissingPath(t *testing.T) {
	_, err := Factory("", fwkplugin.StrictDecoder(json.RawMessage(`{}`)), nil)
	assert.ErrorContains(t, err, "'path' parameter is required")
}

func TestFactory_InvalidJSON(t *testing.T) {
	_, err := Factory("", fwkplugin.StrictDecoder(json.RawMessage(`{bad json`)), nil)
	assert.ErrorContains(t, err, "failed to parse parameters")
}

func TestFactory_ValidParams(t *testing.T) {
	path := writeTemp(t, validYAML)
	plugin, err := Factory("my-discovery", fwkplugin.StrictDecoder(json.RawMessage(`{"path":"`+path+`"}`)), nil)
	require.NoError(t, err)
	assert.Equal(t, PluginType, plugin.TypedName().Type)
	assert.Equal(t, "my-discovery", plugin.TypedName().Name)
}

func TestFactory_DefaultName(t *testing.T) {
	path := writeTemp(t, validYAML)
	plugin, err := Factory("", fwkplugin.StrictDecoder(json.RawMessage(`{"path":"`+path+`"}`)), nil)
	require.NoError(t, err)
	assert.Equal(t, PluginType, plugin.TypedName().Name)
}

func TestStart_LoadsEndpoints(t *testing.T) {
	path := writeTemp(t, validYAML)
	notifier := &recordingNotifier{}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	fd := newFD(path, false)
	require.NoError(t, fd.Start(ctx, notifier))

	assert.ElementsMatch(t, []string{"ns1/ep1", "default/ep2"}, notifier.upsertedNames())
	assert.Empty(t, notifier.deleted)

	select {
	case <-fd.Ready():
	default:
		t.Fatal("Ready() channel should be closed after a successful initial load")
	}
}

func TestReady_StaysOpenWhenInitialLoadFails(t *testing.T) {
	fd := newFD("/nonexistent/endpoints.yaml", false)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	err := fd.Start(ctx, &recordingNotifier{})
	require.Error(t, err)

	select {
	case <-fd.Ready():
		t.Fatal("Ready() must not be closed when initial load fails")
	default:
	}
}

func TestStart_DefaultNamespace(t *testing.T) {
	path := writeTemp(t, `
endpoints:
  - name: ep1
    address: "10.0.0.1"
    port: "8000"
`)
	notifier := &recordingNotifier{}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	require.NoError(t, newFD(path, false).Start(ctx, notifier))
	assert.Equal(t, "default", notifier.upserted[0].ID.Namespace)
}

func TestStart_MetricsHostIsAddressPort(t *testing.T) {
	path := writeTemp(t, `
endpoints:
  - name: ep1
    address: "10.0.0.1"
    port: "8000"
`)
	notifier := &recordingNotifier{}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	require.NoError(t, newFD(path, false).Start(ctx, notifier))
	assert.Equal(t, "10.0.0.1:8000", notifier.upserted[0].MetricsHost)
}

func TestStart_AttributesSectionCarriedIntoMetadata(t *testing.T) {
	path := writeTemp(t, `
endpoints:
  - name: ep1
    address: "10.0.0.1"
    port: "8000"
    attributes:
      pathPrefix: /laneA
      model: fp8
  - name: ep2
    address: "10.0.0.2"
    port: "8000"
`)
	notifier := &recordingNotifier{}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	require.NoError(t, newFD(path, false).Start(ctx, notifier))
	require.Len(t, notifier.upserted, 2)
	assert.Equal(t, map[string]string{"pathPrefix": "/laneA", "model": "fp8"}, notifier.upserted[0].Attributes)
	assert.Empty(t, notifier.upserted[1].Attributes)
}

func TestStart_MissingFile(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	err := newFD("/nonexistent/endpoints.yaml", false).Start(ctx, &recordingNotifier{})
	assert.ErrorContains(t, err, "initial load failed")
}

func TestStart_InvalidIP(t *testing.T) {
	path := writeTemp(t, `
endpoints:
  - name: ep1
    address: "not-an-ip"
    port: "8000"
`)
	err := newFD(path, false).Start(context.Background(), &recordingNotifier{})
	assert.ErrorContains(t, err, "invalid IPv4 address")
}

func TestStart_RejectsIPv6(t *testing.T) {
	path := writeTemp(t, `
endpoints:
  - name: ep1
    address: "::1"
    port: "8000"
`)
	err := newFD(path, false).Start(context.Background(), &recordingNotifier{})
	assert.ErrorContains(t, err, "invalid IPv4 address")
}

func TestStart_RankIndex(t *testing.T) {
	path := writeTemp(t, `
endpoints:
  - name: ep1
    address: "10.0.0.1"
    port: "8000"
  - name: ep2
    address: "10.0.0.1"
    port: "8001"
    rankIndex: 1
`)
	notifier := &recordingNotifier{}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	require.NoError(t, newFD(path, false).Start(ctx, notifier))
	require.Len(t, notifier.upserted, 2)
	assert.Equal(t, "10.0.0.1", notifier.upserted[0].Address)
	assert.Equal(t, 0, notifier.upserted[0].RankIndex)
	assert.Equal(t, "10.0.0.1", notifier.upserted[1].Address)
	assert.Equal(t, 1, notifier.upserted[1].RankIndex)
}

// Ranks behind one port are one entry for each rank, with the same address
// and port. The marker tells them from the ports of a multi-port server.
func TestStart_RankByHeader(t *testing.T) {
	path := writeTemp(t, `
endpoints:
  - name: decode-rank-0
    address: "10.0.0.1"
    port: "8000"
    rankByHeader: true
  - name: decode-rank-1
    address: "10.0.0.1"
    port: "8000"
    rankIndex: 1
    rankByHeader: true
  - name: other-port
    address: "10.0.0.2"
    port: "8001"
    rankIndex: 1
`)
	notifier := &recordingNotifier{}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	require.NoError(t, newFD(path, false).Start(ctx, notifier))
	require.Len(t, notifier.upserted, 3)
	for i, want := range []struct {
		rankIndex    int
		rankByHeader bool
		rankSpace    routing.DataParallelRankSpace
	}{
		{0, true, routing.DataParallelRankSpaceLocal},
		{1, true, routing.DataParallelRankSpaceLocal},
		{1, false, ""},
	} {
		assert.Equal(t, want.rankIndex, notifier.upserted[i].RankIndex, "entry %d", i)
		assert.Equal(t, want.rankByHeader, notifier.upserted[i].RankByHeader, "entry %d", i)
		assert.Equal(t, want.rankSpace, notifier.upserted[i].RankSpace, "entry %d", i)
	}
}

const (
	localRanks = `endpoints:
  - {name: a, address: 10.0.0.1, port: '8000', rankIndex: 0, rankByHeader: true, rankSpace: local}
  - {name: b, address: 10.0.0.1, port: '8000', rankIndex: 1, rankByHeader: true, rankSpace: local}`
	globalRanks = `endpoints:
  - {name: a, address: 10.0.0.2, port: '8000', rankIndex: 2, rankByHeader: true, rankSpace: global}
  - {name: b, address: 10.0.0.2, port: '8000', rankIndex: 3, rankByHeader: true, rankSpace: global}`
	plainRank = "endpoints: [{name: a, address: 10.0.0.1, port: '8000', rankSpace: local}]"
)

func (r *recordingNotifier) checkSwitch(t *testing.T, space string) {
	t.Helper()
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		r.mu.Lock()
		defer r.mu.Unlock()
		if assert.Len(c, r.events, 4) {
			assert.ElementsMatch(c, []string{"delete:default/a", "delete:default/b"}, r.events[:2])
			assert.ElementsMatch(c, []string{"upsert:default/a:" + space, "upsert:default/b:" + space}, r.events[2:])
		}
	}, 2*time.Second, time.Millisecond)
}

func TestStart_RankSpace(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	t.Run("explicit_global_accepted", func(t *testing.T) {
		n := &recordingNotifier{}
		path := writeTemp(t, strings.Replace(globalRanks, "global", "GLOBAL", 1))
		require.NoError(t, newFD(path, false).Start(ctx, n))
		assert.Equal(t, []string{"upsert:default/a:global", "upsert:default/b:global"}, n.events)
	})
	for _, tc := range []struct{ name, yaml, wantErr string }{
		{"rank_space_without_rank_by_header_rejected", plainRank, "requires rankByHeader"},
		{"invalid_rank_space_rejected", strings.Replace(localRanks, "local", "cluster", 1), "invalid rankSpace"},
		{"mixed_local_and_global_rejected", strings.Replace(globalRanks, "global", "local", 1), `rankSpace "global" conflicts with "local"`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			n := &recordingNotifier{}
			require.ErrorContains(t, newFD(writeTemp(t, tc.yaml), false).Start(ctx, n), tc.wantErr)
			assert.Empty(t, n.events)
		})
	}
}

func TestReload_AtomicValidationPreservesState(t *testing.T) {
	dump := func(t *testing.T, fd *FileDiscovery) string {
		t.Helper()
		raw, err := fd.DumpState()
		require.NoError(t, err)
		return string(raw)
	}
	load := func(t *testing.T, fd *FileDiscovery, yaml string) (*recordingNotifier, error) {
		t.Helper()
		n := &recordingNotifier{}
		require.NoError(t, os.WriteFile(fd.path, []byte(yaml), 0o600))
		changed, err := fd.load(n)
		require.True(t, changed)
		return n, err
	}
	reject := func(t *testing.T, fd *FileDiscovery, yaml, wantErr, baseline string) {
		t.Helper()
		n, err := load(t, fd, yaml)
		require.ErrorContains(t, err, wantErr)
		assert.Empty(t, n.events)
		assert.JSONEq(t, baseline, dump(t, fd))
	}
	fd := newFD(writeTemp(t, ""), false)
	n, err := load(t, fd, localRanks)
	require.NoError(t, err)
	require.Len(t, n.upserted, 2)
	baseline := dump(t, fd)
	for _, tc := range []struct{ name, yaml, wantErr string }{
		{"mixed_global_and_local", strings.Replace(localRanks, "local", "global", 1), `rankSpace "local" conflicts with "global"`},
		{"invalid_rank_space_on_all_entries", strings.ReplaceAll(localRanks, "local", "other"), `invalid rankSpace "other"`},
		{"rank_space_without_rank_by_header", plainRank, "requires rankByHeader"},
		{"bad_port_during_global_switch", strings.Replace(globalRanks, "8000", "99999", 1), `endpoint "a": invalid port "99999"`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reject(t, fd, tc.yaml, tc.wantErr, baseline)
			assert.Equal(t, routing.DataParallelRankSpaceLocal, fd.lastRankSpace)
		})
	}
	n, err = load(t, fd, globalRanks)
	require.NoError(t, err)
	n.checkSwitch(t, "global")

	const empty = "endpoints: []"
	for name, initial := range map[string]string{
		"initial_empty_then_invalid_reload": empty, "non_empty_drain_to_empty_then_invalid_reload": validYAML,
	} {
		t.Run(name, func(t *testing.T) {
			fd := newFD(writeTemp(t, initial), false)
			n := &recordingNotifier{}
			ctx, cancel := context.WithCancel(t.Context())
			cancel()
			require.NoError(t, fd.Start(ctx, n))
			select {
			case <-fd.Ready():
			default:
				t.Fatal("initial load did not signal readiness")
			}
			if initial == validYAML {
				require.Len(t, n.upserted, 2)
				drain, err := load(t, fd, empty)
				require.NoError(t, err)
				assert.ElementsMatch(t, []string{"delete:ns1/ep1", "delete:default/ep2"}, drain.events)
			} else {
				assert.Empty(t, n.events)
			}
			baseline := dump(t, fd)
			assert.JSONEq(t, fmt.Sprintf(`{"endpoints":[], "totalEndpoints":0, "maxEndpoints":%d}`, fwkplugin.MaxDebugDumpEndpoints), baseline)
			dup := strings.NewReplacer("rankIndex: 1", "rankIndex: 0", "local", "global").Replace(localRanks)
			reject(t, fd, dup, `endpoint "b": duplicate rank 0 for 10.0.0.1:8000`, baseline)
		})
	}
}

func TestReload_RankSpaceSwitchDeletesBeforeUpserts(t *testing.T) {
	fd := newFD(writeTemp(t, localRanks), true)
	ticks := make(chan time.Time)
	fd.pollTick = ticks
	n := &recordingNotifier{}
	done := make(chan error, 1)
	go func() { done <- fd.Start(t.Context(), n) }()
	t.Cleanup(func() { require.NoError(t, <-done) })
	<-fd.Ready()
	for _, tc := range []struct{ yaml, space string }{{globalRanks, "global"}, {localRanks, "local"}} {
		n.mu.Lock()
		n.events = nil
		n.mu.Unlock()
		require.NoError(t, os.WriteFile(fd.path+".next", []byte(tc.yaml), 0o600))
		require.NoError(t, os.Rename(fd.path+".next", fd.path))
		ticks <- time.Now()
		n.checkSwitch(t, tc.space)
	}
}

func TestStart_DuplicateRankByHeaderRejected(t *testing.T) {
	path := writeTemp(t, `
endpoints:
  - name: decode-rank-0
    address: "10.0.0.1"
    port: "8000"
    rankByHeader: true
  - name: decode-rank-0-dup
    address: "10.0.0.1"
    port: "8000"
    rankByHeader: true
  - name: decode-rank-1
    address: "10.0.0.1"
    port: "8000"
    rankIndex: 1
    rankByHeader: true
`)
	notifier := &recordingNotifier{}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	err := newFD(path, false).Start(ctx, notifier)
	require.ErrorContains(t, err, `endpoint "decode-rank-0-dup": duplicate rank 0 for 10.0.0.1:8000`)
	require.Len(t, notifier.upserted, 2)
	assert.Equal(t, "decode-rank-0", notifier.upserted[0].Name)
	assert.Equal(t, "decode-rank-1", notifier.upserted[1].Name)
}

func TestStart_NegativeRankIndex(t *testing.T) {
	path := writeTemp(t, `
endpoints:
  - name: ep1
    address: "10.0.0.1"
    port: "8000"
    rankIndex: -1
`)
	err := newFD(path, false).Start(context.Background(), &recordingNotifier{})
	assert.ErrorContains(t, err, "invalid rankIndex")
}

func TestStart_ZMQPort(t *testing.T) {
	tests := []struct {
		name     string
		zmqPort  string // YAML line; empty means the field is omitted
		wantErr  bool
		wantPort int
	}{
		{name: "unset keeps default", zmqPort: "", wantPort: 0},
		{name: "zero is rejected", zmqPort: "zmqPort: 0", wantErr: true},
		{name: "negative is rejected", zmqPort: "zmqPort: -1", wantErr: true},
		{name: "above range is rejected", zmqPort: "zmqPort: 65536", wantErr: true},
		{name: "lower bound", zmqPort: "zmqPort: 1", wantPort: 1},
		{name: "upper bound", zmqPort: "zmqPort: 65535", wantPort: 65535},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			path := writeTemp(t, `
endpoints:
  - name: ep1
    address: "10.0.0.1"
    port: "8000"
    `+tc.zmqPort+`
`)
			// A cancelled context makes a successful Start return right after the load.
			ctx, cancel := context.WithCancel(context.Background())
			cancel()
			n := &recordingNotifier{}
			err := newFD(path, false).Start(ctx, n)
			if tc.wantErr {
				assert.ErrorContains(t, err, "invalid zmqPort")
				return
			}
			require.NoError(t, err)
			require.Len(t, n.upserted, 1)
			assert.Equal(t, tc.wantPort, n.upserted[0].ZMQPort)
		})
	}
}

func TestStart_InvalidPort(t *testing.T) {
	path := writeTemp(t, `
endpoints:
  - name: ep1
    address: "10.0.0.1"
    port: "99999"
`)
	err := newFD(path, false).Start(context.Background(), &recordingNotifier{})
	assert.ErrorContains(t, err, "invalid port")
}

func TestStart_MissingName(t *testing.T) {
	path := writeTemp(t, `
endpoints:
  - address: "10.0.0.1"
    port: "8000"
`)
	notifier := &recordingNotifier{}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	err := newFD(path, false).Start(ctx, notifier)
	assert.ErrorContains(t, err, "name is required")
	assert.Empty(t, notifier.upserted)
}

func TestStart_DuplicateName(t *testing.T) {
	path := writeTemp(t, `
endpoints:
  - name: ep1
    address: "10.0.0.1"
    port: "8000"
  - name: ep1
    address: "10.0.0.2"
    port: "8000"
`)
	notifier := &recordingNotifier{}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	err := newFD(path, false).Start(ctx, notifier)
	assert.ErrorContains(t, err, "duplicate name")
	require.Len(t, notifier.upserted, 1)
	assert.Equal(t, "10.0.0.1", notifier.upserted[0].Address)
}

func TestStart_FileTooLarge(t *testing.T) {
	content := strings.Repeat("x", maxEndpointsFileSize+1)
	path := writeTemp(t, content)
	err := newFD(path, false).Start(context.Background(), &recordingNotifier{})
	assert.ErrorContains(t, err, "exceeds 1 MiB limit")
}

func TestStart_DeletesRemovedEndpoints(t *testing.T) {
	path := writeTemp(t, validYAML)
	fd := newFD(path, false)
	notifier := &recordingNotifier{}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	require.NoError(t, fd.Start(ctx, notifier))
	assert.Len(t, notifier.upserted, 2)

	require.NoError(t, os.WriteFile(path, []byte(`
endpoints:
  - name: ep1
    namespace: ns1
    address: "10.0.0.1"
    port: "8000"
`), 0o600))
	notifier2 := &recordingNotifier{}
	ctx2, cancel2 := context.WithCancel(context.Background())
	cancel2()
	require.NoError(t, fd.Start(ctx2, notifier2))

	assert.Len(t, notifier2.upserted, 1)
	assert.Len(t, notifier2.deleted, 1)
	assert.Equal(t, types.NamespacedName{Name: "ep2", Namespace: "default"}, notifier2.deleted[0])
}

func TestStart_WatchFileReloadsOnWrite(t *testing.T) {
	path := writeTemp(t, validYAML)
	fd := newFD(path, true)
	notifier := &recordingNotifier{}

	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()

	done := make(chan error, 1)
	go func() { done <- fd.Start(ctx, notifier) }()

	newContent := []byte(`
endpoints:
  - name: ep3
    address: "10.0.0.3"
    port: "9000"
`)
	// Re-touch the file each poll so the write that lands after the watcher
	// is attached is the one that triggers the reload. Avoids racing on the
	// gap between Start()'s initial load and watcher.Add().
	require.Eventually(t, func() bool {
		if err := os.WriteFile(path, newContent, 0o600); err != nil {
			return false
		}
		notifier.mu.Lock()
		defer notifier.mu.Unlock()
		for _, m := range notifier.upserted {
			if m.ID.Name == "ep3" {
				return true
			}
		}
		return false
	}, 2*time.Second, 50*time.Millisecond)

	cancel()
	assert.NoError(t, <-done)
}

func TestStart_WatchFileReloadsAfterAtomicReplace(t *testing.T) {
	path := writeTemp(t, validYAML)
	fd := newFD(path, true)
	notifier := &recordingNotifier{}

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	done := make(chan error, 1)
	go func() { done <- fd.Start(ctx, notifier) }()

	upserted := func(name string) bool {
		notifier.mu.Lock()
		defer notifier.mu.Unlock()
		for _, m := range notifier.upserted {
			if m.ID.Name == name {
				return true
			}
		}
		return false
	}
	endpointYAML := func(name string) []byte {
		return []byte("endpoints:\n  - name: " + name + "\n    address: \"10.0.0.9\"\n    port: \"9000\"\n")
	}

	// An in-place write confirms the watcher is attached.
	require.Eventually(t, func() bool {
		if err := os.WriteFile(path, endpointYAML("in-place-1"), 0o600); err != nil {
			return false
		}
		return upserted("in-place-1")
	}, 2*time.Second, 50*time.Millisecond)

	// Write a sibling file and rename it over the watched path, as editors
	// and config tools do for atomic saves.
	tmp := path + ".tmp"
	require.Eventually(t, func() bool {
		if err := os.WriteFile(tmp, endpointYAML("replaced"), 0o600); err != nil {
			return false
		}
		if err := os.Rename(tmp, path); err != nil {
			return false
		}
		return upserted("replaced")
	}, 2*time.Second, 50*time.Millisecond, "reload missed after atomic replace")

	// The watch must follow the new file, so later in-place writes still reload.
	require.Eventually(t, func() bool {
		if err := os.WriteFile(path, endpointYAML("in-place-2"), 0o600); err != nil {
			return false
		}
		return upserted("in-place-2")
	}, 2*time.Second, 50*time.Millisecond, "reload missed for in-place write after atomic replace")

	cancel()
	assert.NoError(t, <-done)
}

func TestStart_WatchFileReloadsAfterRenameAway(t *testing.T) {
	path := writeTemp(t, validYAML)
	fd := newFD(path, true)
	ticks := make(chan time.Time)
	fd.pollTick = ticks
	notifier := &recordingNotifier{}

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	done := make(chan error, 1)
	go func() { done <- fd.Start(ctx, notifier) }()

	upserted := func(name string) bool {
		notifier.mu.Lock()
		defer notifier.mu.Unlock()
		for _, m := range notifier.upserted {
			if m.ID.Name == name {
				return true
			}
		}
		return false
	}
	endpointYAML := func(name string) []byte {
		return []byte("endpoints:\n  - name: " + name + "\n    address: \"10.0.0.9\"\n    port: \"9000\"\n")
	}

	// An in-place write confirms the watcher is attached. Wait for the initial load first, so
	// it cannot read this write before the watch exists.
	<-fd.Ready()
	require.Eventually(t, func() bool {
		if err := os.WriteFile(path, endpointYAML("in-place-1"), 0o600); err != nil {
			return false
		}
		return upserted("in-place-1")
	}, 2*time.Second, 50*time.Millisecond)

	// Move the file aside as a backup, write a new one at the watched path, then send one poll
	// tick: the poll re-attaches the lost watch and loads the new file.
	require.NoError(t, os.Rename(path, path+".bak"))
	require.NoError(t, os.WriteFile(path, endpointYAML("replaced"), 0o600))
	ticks <- time.Now()
	require.Eventually(t, func() bool { return upserted("replaced") },
		2*time.Second, 50*time.Millisecond, "reload missed after renaming the file away")

	// No poll tick is sent, so only a re-attached watch can deliver this write.
	require.NoError(t, os.WriteFile(path, endpointYAML("in-place-2"), 0o600))
	require.Eventually(t, func() bool { return upserted("in-place-2") },
		2*time.Second, 50*time.Millisecond, "reload missed for in-place write after renaming the file away")

	cancel()
	assert.NoError(t, <-done)
}

func TestStart_PollSkipsUnchangedFile(t *testing.T) {
	path := writeTemp(t, validYAML)
	fd := newFD(path, true)
	fd.pollInterval = 10 * time.Millisecond
	notifier := &recordingNotifier{}

	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()

	done := make(chan error, 1)
	go func() { done <- fd.Start(ctx, notifier) }()
	<-fd.Ready()

	notifier.mu.Lock()
	loaded := len(notifier.upserted)
	notifier.mu.Unlock()
	require.Never(t, func() bool {
		notifier.mu.Lock()
		defer notifier.mu.Unlock()
		return len(notifier.upserted) > loaded
	}, 300*time.Millisecond, 20*time.Millisecond, "unchanged file was reloaded")

	cancel()
	assert.NoError(t, <-done)
}

func TestStart_WatchFileReloadsAfterDeleteAndCreate(t *testing.T) {
	path := writeTemp(t, validYAML)
	fd := newFD(path, true)
	ticks := make(chan time.Time)
	fd.pollTick = ticks
	notifier := &recordingNotifier{}

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	done := make(chan error, 1)
	go func() { done <- fd.Start(ctx, notifier) }()

	upserted := func(name string) bool {
		notifier.mu.Lock()
		defer notifier.mu.Unlock()
		for _, m := range notifier.upserted {
			if m.ID.Name == name {
				return true
			}
		}
		return false
	}
	endpointYAML := func(name string) []byte {
		return []byte("endpoints:\n  - name: " + name + "\n    address: \"10.0.0.9\"\n    port: \"9000\"\n")
	}

	// An in-place write confirms the watcher is attached. Wait for the initial load first, so
	// it cannot read this write before the watch exists.
	<-fd.Ready()
	require.Eventually(t, func() bool {
		if err := os.WriteFile(path, endpointYAML("in-place-1"), 0o600); err != nil {
			return false
		}
		return upserted("in-place-1")
	}, 2*time.Second, 50*time.Millisecond)

	// Delete the file and give the Remove event time to be handled while no file exists, so its
	// own re-attach fails and only the poll can recover the watch. Then create a new file and
	// send one poll tick, which re-attaches the watch and loads it.
	require.NoError(t, os.Remove(path))
	time.Sleep(200 * time.Millisecond)
	require.NoError(t, os.WriteFile(path, endpointYAML("recreated"), 0o600))
	ticks <- time.Now()
	require.Eventually(t, func() bool { return upserted("recreated") },
		2*time.Second, 50*time.Millisecond, "reload missed after deleting and creating the file")

	// No poll tick is sent, so only a re-attached watch can deliver this write.
	require.NoError(t, os.WriteFile(path, endpointYAML("in-place-2"), 0o600))
	require.Eventually(t, func() bool { return upserted("in-place-2") },
		2*time.Second, 50*time.Millisecond, "reload missed for in-place write after deleting and creating the file")

	cancel()
	assert.NoError(t, <-done)
}

// TestStart_WatchFileReloadsAfterConfigMapSwap reproduces the kubelet ConfigMap
// volume layout, where the endpoints file is a symlink through ..data into a
// timestamped directory and an update swaps ..data without touching the file
// symlink itself.
func TestStart_WatchFileReloadsAfterConfigMapSwap(t *testing.T) {
	dir := t.TempDir()
	endpointYAML := func(name string) []byte {
		return []byte("endpoints:\n  - name: " + name + "\n    address: \"10.0.0.9\"\n    port: \"9000\"\n")
	}

	generation := 0
	current := ""
	// swap follows the kubelet atomic writer: write a new timestamped
	// directory, repoint ..data at it with a rename, then remove the old one.
	swap := func(name string) error {
		generation++
		next := fmt.Sprintf("..gen_%d", generation)
		if err := os.Mkdir(filepath.Join(dir, next), 0o700); err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(dir, next, "endpoints.yaml"), endpointYAML(name), 0o600); err != nil {
			return err
		}
		tmpLink := filepath.Join(dir, "..data_tmp")
		if err := os.Symlink(next, tmpLink); err != nil {
			return err
		}
		if err := os.Rename(tmpLink, filepath.Join(dir, "..data")); err != nil {
			return err
		}
		if current != "" {
			if err := os.RemoveAll(filepath.Join(dir, current)); err != nil {
				return err
			}
		}
		current = next
		return nil
	}

	require.NoError(t, swap("initial"))
	path := filepath.Join(dir, "endpoints.yaml")
	require.NoError(t, os.Symlink(filepath.Join("..data", "endpoints.yaml"), path))

	fd := newFD(path, true)
	notifier := &recordingNotifier{}

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	done := make(chan error, 1)
	go func() { done <- fd.Start(ctx, notifier) }()
	// A swap before the initial load would be read by it and pass without a watch.
	<-fd.Ready()

	upserted := func(name string) bool {
		notifier.mu.Lock()
		defer notifier.mu.Unlock()
		for _, m := range notifier.upserted {
			if m.ID.Name == name {
				return true
			}
		}
		return false
	}

	require.Eventually(t, func() bool {
		return swap("swapped-1") == nil && upserted("swapped-1")
	}, 2*time.Second, 50*time.Millisecond, "reload missed after ConfigMap swap")

	// A second swap confirms the watch follows the new target.
	require.Eventually(t, func() bool {
		return swap("swapped-2") == nil && upserted("swapped-2")
	}, 2*time.Second, 50*time.Millisecond, "reload missed after second ConfigMap swap")

	cancel()
	assert.NoError(t, <-done)
}

func TestStart_WatchFileReloadsOnSymlinkTargetWrite(t *testing.T) {
	target := writeTemp(t, validYAML)
	path := filepath.Join(t.TempDir(), "endpoints.yaml")
	require.NoError(t, os.Symlink(target, path))

	fd := newFD(path, true)
	notifier := &recordingNotifier{}

	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()

	done := make(chan error, 1)
	go func() { done <- fd.Start(ctx, notifier) }()
	// A write before the initial load would be read by it and pass without a watch.
	<-fd.Ready()

	newContent := []byte("endpoints:\n  - name: ep3\n    address: \"10.0.0.3\"\n    port: \"9000\"\n")
	require.Eventually(t, func() bool {
		if err := os.WriteFile(target, newContent, 0o600); err != nil {
			return false
		}
		notifier.mu.Lock()
		defer notifier.mu.Unlock()
		for _, m := range notifier.upserted {
			if m.ID.Name == "ep3" {
				return true
			}
		}
		return false
	}, 2*time.Second, 50*time.Millisecond, "reload missed for write to symlink target in another directory")

	cancel()
	assert.NoError(t, <-done)
}

func TestDumpState(t *testing.T) {
	f := &FileDiscovery{
		endpoints: map[types.NamespacedName]struct{}{
			{Namespace: "default", Name: "pod-b"}: {},
			{Namespace: "default", Name: "pod-a"}: {},
		},
	}

	payload, err := f.DumpState()
	require.NoError(t, err)

	var state fwkplugin.EndpointIdentitiesDump
	require.NoError(t, json.Unmarshal(payload, &state))
	assert.Equal(t, []string{"default/pod-a", "default/pod-b"}, state.Endpoints)
	assert.Equal(t, 2, state.TotalEndpoints)
	assert.Equal(t, fwkplugin.MaxDebugDumpEndpoints, state.MaxEndpoints)
	// The full set fits, so the dump is complete (TotalEndpoints does not exceed MaxEndpoints).
	assert.LessOrEqual(t, state.TotalEndpoints, state.MaxEndpoints)
}

func TestDumpStateCaps(t *testing.T) {
	eps := make(map[types.NamespacedName]struct{}, fwkplugin.MaxDebugDumpEndpoints+5)
	for i := 0; i < fwkplugin.MaxDebugDumpEndpoints+5; i++ {
		eps[types.NamespacedName{Namespace: "default", Name: fmt.Sprintf("pod-%03d", i)}] = struct{}{}
	}
	f := &FileDiscovery{endpoints: eps}

	payload, err := f.DumpState()
	require.NoError(t, err)

	var state fwkplugin.EndpointIdentitiesDump
	require.NoError(t, json.Unmarshal(payload, &state))
	// The dump is partial: TotalEndpoints exceeds the returned count, capped at MaxEndpoints.
	assert.Equal(t, fwkplugin.MaxDebugDumpEndpoints+5, state.TotalEndpoints)
	assert.Greater(t, state.TotalEndpoints, state.MaxEndpoints)
	assert.Len(t, state.Endpoints, fwkplugin.MaxDebugDumpEndpoints)
	// Sorted ascending, then capped, so the first fwkplugin.MaxDebugDumpEndpoints names are kept.
	assert.Equal(t, "default/pod-000", state.Endpoints[0])
	assert.Equal(t, fmt.Sprintf("default/pod-%03d", fwkplugin.MaxDebugDumpEndpoints-1), state.Endpoints[fwkplugin.MaxDebugDumpEndpoints-1])
}

func TestDumpStateConcurrentWithLoad(t *testing.T) {
	path := writeTemp(t, "endpoints:\n- name: ep1\n  address: 10.0.0.1\n  port: \"8000\"\n")
	f := &FileDiscovery{path: path, validateAddress: validateIPv4Address, endpoints: map[types.NamespacedName]struct{}{}}
	notifier := &recordingNotifier{}

	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		for i := 0; i < 100; i++ {
			f.lastHash = [sha256.Size]byte{} // force a full load each time, not the unchanged-file skip
			_, _ = f.load(notifier)
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 100; i++ {
			if _, err := f.DumpState(); err != nil {
				t.Errorf("DumpState returned error: %v", err)
			}
		}
	}()
	wg.Wait()
}

func TestDumpStateEmpty(t *testing.T) {
	f := &FileDiscovery{endpoints: map[types.NamespacedName]struct{}{}}

	payload, err := f.DumpState()
	require.NoError(t, err)
	assert.True(t, json.Valid(payload))

	var state fwkplugin.EndpointIdentitiesDump
	require.NoError(t, json.Unmarshal(payload, &state))
	assert.Empty(t, state.Endpoints)
	assert.Equal(t, 0, state.TotalEndpoints)
	assert.Equal(t, fwkplugin.MaxDebugDumpEndpoints, state.MaxEndpoints)
}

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
}

func (r *recordingNotifier) Upsert(meta *fwkdl.EndpointMetadata) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.upserted = append(r.upserted, meta)
}

func (r *recordingNotifier) Delete(id types.NamespacedName) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.deleted = append(r.deleted, id)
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

type orderedNotifier struct {
	mu     sync.Mutex
	events []string
}

func (o *orderedNotifier) Upsert(meta *fwkdl.EndpointMetadata) {
	o.mu.Lock()
	defer o.mu.Unlock()
	o.events = append(o.events, "upsert:"+meta.ID.String()+":"+string(meta.RankSpace))
}

func (o *orderedNotifier) Delete(id types.NamespacedName) {
	o.mu.Lock()
	defer o.mu.Unlock()
	o.events = append(o.events, "delete:"+id.String())
}

func (o *orderedNotifier) snapshot() []string {
	o.mu.Lock()
	defer o.mu.Unlock()
	return append([]string(nil), o.events...)
}

func (o *orderedNotifier) reset() {
	o.mu.Lock()
	defer o.mu.Unlock()
	o.events = nil
}

func TestStart_RankSpace(t *testing.T) {
	t.Parallel()

	t.Run("explicit_global_accepted", func(t *testing.T) {
		t.Parallel()
		path := writeTemp(t, `
endpoints:
  - name: decode-rank-2
    address: "10.0.0.2"
    port: "8000"
    rankIndex: 2
    rankByHeader: true
    rankSpace: global
  - name: decode-rank-3
    address: "10.0.0.2"
    port: "8000"
    rankIndex: 3
    rankByHeader: true
    rankSpace: GLOBAL
`)
		notifier := &recordingNotifier{}
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		require.NoError(t, newFD(path, false).Start(ctx, notifier))
		require.Len(t, notifier.upserted, 2)
		for _, ep := range notifier.upserted {
			assert.Equal(t, routing.DataParallelRankSpaceGlobal, ep.RankSpace)
		}
	})

	t.Run("rank_space_without_rank_by_header_rejected", func(t *testing.T) {
		t.Parallel()
		path := writeTemp(t, `
endpoints:
  - name: plain
    address: "10.0.0.1"
    port: "8000"
    rankSpace: local
`)
		notifier := &recordingNotifier{}
		err := newFD(path, false).Start(t.Context(), notifier)
		require.ErrorContains(t, err, "requires rankByHeader")
		assert.Empty(t, notifier.upserted)
		assert.Empty(t, notifier.deleted)
	})

	t.Run("invalid_rank_space_rejected", func(t *testing.T) {
		t.Parallel()
		path := writeTemp(t, `
endpoints:
  - name: bad
    address: "10.0.0.1"
    port: "8000"
    rankByHeader: true
    rankSpace: cluster
`)
		notifier := &recordingNotifier{}
		err := newFD(path, false).Start(t.Context(), notifier)
		require.ErrorContains(t, err, "invalid rankSpace")
		assert.Empty(t, notifier.upserted)
		assert.Empty(t, notifier.deleted)
	})

	t.Run("mixed_local_and_global_rejected", func(t *testing.T) {
		t.Parallel()
		path := writeTemp(t, `
endpoints:
  - name: ep-local
    address: "10.0.0.1"
    port: "8000"
    rankIndex: 0
    rankByHeader: true
    rankSpace: local
  - name: ep-global
    address: "10.0.0.2"
    port: "8000"
    rankIndex: 2
    rankByHeader: true
    rankSpace: global
`)
		notifier := &recordingNotifier{}
		err := newFD(path, false).Start(t.Context(), notifier)
		require.ErrorContains(t, err, `rankSpace "global" conflicts with "local"`)
		assert.Empty(t, notifier.upserted)
		assert.Empty(t, notifier.deleted)
	})
}

func TestReload_RankSpaceValidationFailurePreservesLivePool(t *testing.T) {
	t.Parallel()

	initialYAML := `
endpoints:
  - name: a
    address: "10.0.0.1"
    port: "8000"
    rankIndex: 0
    rankByHeader: true
    rankSpace: local
  - name: b
    address: "10.0.0.1"
    port: "8000"
    rankIndex: 1
    rankByHeader: true
    rankSpace: local
`
	path := writeTemp(t, initialYAML)
	fd := newFD(path, false)
	notifier := &recordingNotifier{}
	changed, err := fd.load(notifier)
	require.NoError(t, err)
	require.True(t, changed)
	baselineDump, err := fd.DumpState()
	require.NoError(t, err)
	require.Len(t, notifier.upserted, 2)

	tests := []struct {
		name    string
		yaml    string
		wantErr string
	}{
		{
			name: "mixed_global_and_local",
			yaml: `
endpoints:
  - name: a
    address: "10.0.0.1"
    port: "8000"
    rankIndex: 0
    rankByHeader: true
    rankSpace: global
  - name: b
    address: "10.0.0.1"
    port: "8000"
    rankIndex: 1
    rankByHeader: true
    rankSpace: local
`,
			wantErr: `rankSpace "local" conflicts with "global"`,
		},
		{
			name: "invalid_rank_space_on_all_entries",
			yaml: `
endpoints:
  - name: a
    address: "10.0.0.1"
    port: "8000"
    rankIndex: 0
    rankByHeader: true
    rankSpace: other
  - name: b
    address: "10.0.0.1"
    port: "8000"
    rankIndex: 1
    rankByHeader: true
    rankSpace: other
`,
			wantErr: `invalid rankSpace "other"`,
		},
		{
			name: "rank_space_without_rank_by_header",
			yaml: `
endpoints:
  - name: a
    address: "10.0.0.1"
    port: "8000"
    rankSpace: local
`,
			wantErr: "requires rankByHeader",
		},
	}

	for _, tc := range tests {
		reloadNotifier := &recordingNotifier{}
		require.NoError(t, os.WriteFile(path, []byte(tc.yaml), 0o600))
		changed, err := fd.load(reloadNotifier)
		require.True(t, changed, tc.name)
		require.ErrorContains(t, err, tc.wantErr, tc.name)
		assert.Empty(t, reloadNotifier.upserted, tc.name)
		assert.Empty(t, reloadNotifier.deleted, tc.name)
		afterDump, dumpErr := fd.DumpState()
		require.NoError(t, dumpErr, tc.name)
		assert.JSONEq(t, string(baselineDump), string(afterDump), tc.name)
	}
}

func TestReload_NonRankValidationFailureDuringSwitchPreservesLivePool(t *testing.T) {
	t.Parallel()

	localYAML := `
endpoints:
  - name: a
    address: "10.0.0.1"
    port: "8000"
    rankIndex: 0
    rankByHeader: true
    rankSpace: local
  - name: b
    address: "10.0.0.1"
    port: "8000"
    rankIndex: 1
    rankByHeader: true
    rankSpace: local
`
	badPortGlobalYAML := `
endpoints:
  - name: a
    address: "10.0.0.2"
    port: "99999"
    rankIndex: 2
    rankByHeader: true
    rankSpace: global
  - name: b
    address: "10.0.0.2"
    port: "8000"
    rankIndex: 3
    rankByHeader: true
    rankSpace: global
`
	validGlobalYAML := `
endpoints:
  - name: a
    address: "10.0.0.2"
    port: "8000"
    rankIndex: 2
    rankByHeader: true
    rankSpace: global
  - name: b
    address: "10.0.0.2"
    port: "8000"
    rankIndex: 3
    rankByHeader: true
    rankSpace: global
`
	path := writeTemp(t, localYAML)
	fd := newFD(path, false)
	initNotifier := &recordingNotifier{}
	changed, err := fd.load(initNotifier)
	require.NoError(t, err)
	require.True(t, changed)
	baselineDump, err := fd.DumpState()
	require.NoError(t, err)

	require.NoError(t, os.WriteFile(path, []byte(badPortGlobalYAML), 0o600))
	failedNotifier := &recordingNotifier{}
	changed, err = fd.load(failedNotifier)
	require.True(t, changed)
	require.ErrorContains(t, err, `endpoint "a": invalid port "99999"`)
	assert.Empty(t, failedNotifier.upserted)
	assert.Empty(t, failedNotifier.deleted)
	afterDump, err := fd.DumpState()
	require.NoError(t, err)
	assert.JSONEq(t, string(baselineDump), string(afterDump))
	assert.Equal(t, routing.DataParallelRankSpaceLocal, fd.lastRankSpace)

	// A subsequent valid global reload succeeds with deletes before upserts.
	require.NoError(t, os.WriteFile(path, []byte(validGlobalYAML), 0o600))
	switchNotifier := &orderedNotifier{}
	changed, err = fd.load(switchNotifier)
	require.NoError(t, err)
	require.True(t, changed)
	events := switchNotifier.snapshot()
	require.Len(t, events, 4)
	for i := range 2 {
		assert.True(t, strings.HasPrefix(events[i], "delete:"), "event %d: %v", i, events)
	}
	for i := 2; i < 4; i++ {
		assert.True(t, strings.HasPrefix(events[i], "upsert:") && strings.HasSuffix(events[i], ":global"), "event %d: %v", i, events)
	}
}

func TestReload_RankSpaceSwitchDeletesBeforeUpserts(t *testing.T) {
	t.Parallel()

	localYAML := `
endpoints:
  - name: a
    address: "10.0.0.1"
    port: "8000"
    rankIndex: 0
    rankByHeader: true
    rankSpace: local
  - name: b
    address: "10.0.0.1"
    port: "8000"
    rankIndex: 1
    rankByHeader: true
    rankSpace: local
`
	globalYAML := `
endpoints:
  - name: a
    address: "10.0.0.2"
    port: "8000"
    rankIndex: 2
    rankByHeader: true
    rankSpace: global
  - name: b
    address: "10.0.0.2"
    port: "8000"
    rankIndex: 3
    rankByHeader: true
    rankSpace: global
`
	path := writeTemp(t, localYAML)
	fd := newFD(path, true)
	ticks := make(chan time.Time)
	fd.pollTick = ticks
	notifier := &orderedNotifier{}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- fd.Start(ctx, notifier) }()
	<-fd.Ready()

	assertDeletesBeforeUpserts := func(events []string, wantSpace string) {
		t.Helper()
		require.Len(t, events, 4)
		for i := range 2 {
			assert.True(t, strings.HasPrefix(events[i], "delete:"), "event %d: %v", i, events)
		}
		for i := 2; i < 4; i++ {
			assert.True(t, strings.HasPrefix(events[i], "upsert:") && strings.HasSuffix(events[i], ":"+wantSpace), "event %d: %v", i, events)
		}
	}

	// Switch local -> global via watch/poll reload.
	notifier.reset()
	require.NoError(t, os.WriteFile(path, []byte(globalYAML), 0o600))
	ticks <- time.Now()
	require.Eventually(t, func() bool {
		return len(notifier.snapshot()) == 4
	}, 2*time.Second, 20*time.Millisecond)
	assertDeletesBeforeUpserts(notifier.snapshot(), string(routing.DataParallelRankSpaceGlobal))

	// Switch global -> local via watch/poll reload.
	notifier.reset()
	require.NoError(t, os.WriteFile(path, []byte(localYAML), 0o600))
	ticks <- time.Now()
	require.Eventually(t, func() bool {
		return len(notifier.snapshot()) == 4
	}, 2*time.Second, 20*time.Millisecond)
	assertDeletesBeforeUpserts(notifier.snapshot(), string(routing.DataParallelRankSpaceLocal))

	cancel()
	require.NoError(t, <-done)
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

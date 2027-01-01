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

// Package filepeer discovers EPP replicas from a YAML or JSON file.
package filepeer

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/netip"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"go.yaml.in/yaml/v3"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

const (
	PluginType       = "file-peer-discovery"
	refreshInterval  = 5 * time.Second
	maxPeersFileSize = 1 << 20 // 1 MiB
)

type params struct {
	Path      string `json:"path"`
	WatchFile bool   `json:"watchFile"`
}

type peersFile struct {
	Peers []struct {
		Address string `yaml:"address"`
		Port    string `yaml:"port"`
	} `yaml:"peers"`
}

type Plugin struct {
	typedName fwkplugin.TypedName
	path      string
	watchFile bool
	self      netip.Addr
	ready     chan struct{}
	readyOnce sync.Once
}

var _ fwkdl.PeerDiscovery = (*Plugin)(nil)
var _ fwkdl.SelfIdentifier = (*Plugin)(nil)

func Factory(name string, parameters *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	var p params
	if parameters != nil {
		if err := parameters.Decode(&p); err != nil {
			return nil, fmt.Errorf("%s: failed to parse parameters: %w", PluginType, err)
		}
	}
	if strings.TrimSpace(p.Path) == "" {
		return nil, errors.New(PluginType + ": 'path' parameter is required")
	}
	if name == "" {
		name = PluginType
	}
	// Config validation can run outside the replica, before the file is mounted.
	return &Plugin{
		typedName: fwkplugin.TypedName{Type: PluginType, Name: name},
		path:      p.Path,
		watchFile: p.WatchFile,
		self:      peerIP(os.Getenv("POD_IP")),
		ready:     make(chan struct{}),
	}, nil
}

func (p *Plugin) TypedName() fwkplugin.TypedName { return p.typedName }
func (p *Plugin) Ready() <-chan struct{}         { return p.ready }

func (p *Plugin) SelfID() types.NamespacedName {
	if !p.self.IsValid() {
		return types.NamespacedName{}
	}
	return types.NamespacedName{Name: p.self.String()}
}

func peerIP(s string) netip.Addr {
	addr, err := netip.ParseAddr(s)
	if err != nil || addr.Zone() != "" {
		return netip.Addr{}
	}
	addr = addr.Unmap()
	if !addr.IsGlobalUnicast() && !addr.IsLoopback() && !addr.IsLinkLocalUnicast() {
		return netip.Addr{}
	}
	return addr
}

// Start publishes the initial file before signalling readiness. Reopening the
// path on each poll follows atomic replacements and ConfigMap symlink swaps.
func (p *Plugin) Start(ctx context.Context, notifier fwkdl.PeerNotifier) error {
	if !p.self.IsValid() {
		return errors.New(PluginType + ": POD_IP must hold the IP address of this replica")
	}
	peers, err := p.load()
	if err != nil {
		return fmt.Errorf("%s: initial load of %s failed: %w", PluginType, p.path, err)
	}
	publish(notifier, nil, peers)
	p.readyOnce.Do(func() { close(p.ready) })
	if !p.watchFile {
		<-ctx.Done()
		return nil
	}

	logger := log.FromContext(ctx).WithName(PluginType)
	ticker := time.NewTicker(refreshInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return nil
		case <-ticker.C:
			next, err := p.load()
			if err != nil {
				logger.Error(err, "Reload failed, keeping the peer set", "path", p.path, "peers", len(peers))
				continue
			}
			publish(notifier, peers, next)
			peers = next
		}
	}
}

func publish(notifier fwkdl.PeerNotifier, previous, next map[netip.Addr]string) {
	for addr, port := range next {
		if previous[addr] != port {
			notifier.Upsert(&fwkdl.PeerMetadata{
				ID: types.NamespacedName{Name: addr.String()}, Address: addr.String(), Port: port,
			})
		}
	}
	for addr := range previous {
		if _, ok := next[addr]; !ok {
			notifier.Delete(types.NamespacedName{Name: addr.String()})
		}
	}
}

func (p *Plugin) load() (map[netip.Addr]string, error) {
	f, err := os.Open(p.path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, maxPeersFileSize+1))
	if err != nil {
		return nil, err
	}
	if len(data) > maxPeersFileSize {
		return nil, errors.New("peers file exceeds 1 MiB limit")
	}
	var file peersFile
	dec := yaml.NewDecoder(bytes.NewReader(data))
	dec.KnownFields(true)
	if err := dec.Decode(&file); err != nil {
		return nil, err
	}
	if err := dec.Decode(new(yaml.Node)); !errors.Is(err, io.EOF) {
		return nil, errors.New("peers file must contain exactly one document")
	}
	// A truncated file must not remove all peers. Require an explicit empty list.
	if file.Peers == nil {
		return nil, errors.New("peers file must contain a peers list")
	}
	peers := make(map[netip.Addr]string, len(file.Peers))
	for i, entry := range file.Peers {
		addr := peerIP(entry.Address)
		if !addr.IsValid() {
			return nil, fmt.Errorf("peers[%d]: invalid IP address %q", i, entry.Address)
		}
		port, err := strconv.ParseUint(entry.Port, 10, 16)
		if err != nil || port == 0 {
			return nil, fmt.Errorf("peers[%d]: invalid port %q, expected 1 through 65535", i, entry.Port)
		}
		if _, ok := peers[addr]; ok {
			return nil, fmt.Errorf("peers[%d]: duplicate IP address %s", i, addr)
		}
		peers[addr] = strconv.FormatUint(port, 10)
	}
	delete(peers, p.self)
	return peers, nil
}

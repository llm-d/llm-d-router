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

// Package dnspeer provides a PeerDiscovery plugin that resolves a DNS name with
// one address per EPP replica, such as a headless Service. It does not use the
// Kubernetes API.
package dnspeer

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/netip"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

const PluginType = "dns-peer-discovery"

// refreshInterval is the time between two lookups, and the limit for one.
const refreshInterval = 5 * time.Second

type params struct {
	// Hostname is the DNS name that resolves to the addresses of this EPP
	// deployment's replicas. Required.
	Hostname string `json:"hostname"`
	// Port is the port peer replicas listen on for state sync. Required.
	Port string `json:"port"`
}

// Plugin implements PeerDiscovery.
type Plugin struct {
	typedName fwkplugin.TypedName
	hostname  string
	port      string
	self      netip.Addr
	// network is "ip4" or "ip6". A dual-stack Service lists every replica under
	// both families, which would count it as two peers.
	network   string
	lookup    func(ctx context.Context, network, host string) ([]netip.Addr, error)
	ready     chan struct{}
	readyOnce sync.Once
}

var _ fwkdl.PeerDiscovery = (*Plugin)(nil)
var _ fwkdl.SelfIdentifier = (*Plugin)(nil)

func Factory(name string, parameters *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	p := &params{}
	if parameters != nil {
		if err := parameters.Decode(p); err != nil {
			return nil, fmt.Errorf("%s: failed to parse parameters: %w", PluginType, err)
		}
	}
	p.Hostname = strings.TrimSpace(p.Hostname)
	if p.Hostname == "" {
		return nil, errors.New(PluginType + ": 'hostname' parameter is required")
	}
	if strings.ContainsAny(p.Hostname, " \t\r\n:") {
		return nil, fmt.Errorf("%s: invalid 'hostname' %q", PluginType, p.Hostname)
	}
	if port, err := strconv.Atoi(p.Port); err != nil || port < 1 || port > 65535 {
		return nil, fmt.Errorf("%s: 'port' must be in the range 1 through 65535, got %q", PluginType, p.Port)
	}
	// Start checks POD_IP, so that --validate-config also runs outside a Pod.
	self, _ := netip.ParseAddr(os.Getenv("POD_IP"))
	self = self.Unmap()
	network := "ip4"
	if self.Is6() {
		network = "ip6"
	}
	if name == "" {
		name = PluginType
	}
	return &Plugin{
		typedName: fwkplugin.TypedName{Type: PluginType, Name: name},
		hostname:  p.Hostname,
		port:      p.Port,
		self:      self,
		network:   network,
		lookup:    net.DefaultResolver.LookupNetIP,
		ready:     make(chan struct{}),
	}, nil
}

func (p *Plugin) TypedName() fwkplugin.TypedName { return p.typedName }

// SelfID returns this replica's address, the name its peers find it under.
func (p *Plugin) SelfID() types.NamespacedName {
	if !p.self.IsValid() {
		return types.NamespacedName{}
	}
	return peerID(p.self)
}

func (p *Plugin) Ready() <-chan struct{} { return p.ready }

func peerID(addr netip.Addr) types.NamespacedName {
	return types.NamespacedName{Name: addr.String()}
}

// Start applies the changes between lookups to notifier until ctx is cancelled.
// A failed lookup keeps the peer set.
func (p *Plugin) Start(ctx context.Context, notifier fwkdl.PeerNotifier) error {
	if !p.self.IsValid() {
		return errors.New(PluginType + ": POD_IP must hold the IP address of this replica, which would otherwise sync with itself")
	}
	logger := log.FromContext(ctx).WithName(PluginType)
	ticker := time.NewTicker(refreshInterval)
	defer ticker.Stop()

	var peers map[netip.Addr]struct{}
	for {
		found, err := p.resolve(ctx)
		switch {
		case ctx.Err() != nil:
			return nil
		case err != nil:
			logger.Error(err, "Lookup failed, keeping the peer set", "hostname", p.hostname, "peers", len(peers))
		default:
			for addr := range found {
				if _, ok := peers[addr]; !ok {
					notifier.Upsert(&fwkdl.PeerMetadata{ID: peerID(addr), Address: addr.String(), Port: p.port})
				}
			}
			for addr := range peers {
				if _, ok := found[addr]; !ok {
					notifier.Delete(peerID(addr))
				}
			}
			peers = found
			p.readyOnce.Do(func() { close(p.ready) })
		}
		select {
		case <-ctx.Done():
			return nil
		case <-ticker.C:
		}
	}
}

// resolve returns the addresses of the other replicas.
func (p *Plugin) resolve(ctx context.Context) (map[netip.Addr]struct{}, error) {
	ctx, cancel := context.WithTimeout(ctx, refreshInterval)
	defer cancel()
	addrs, err := p.lookup(ctx, p.network, p.hostname)
	if err != nil {
		return nil, err
	}
	found := make(map[netip.Addr]struct{}, len(addrs))
	for _, addr := range addrs {
		if addr = addr.Unmap(); addr != p.self {
			found[addr] = struct{}{}
		}
	}
	return found, nil
}

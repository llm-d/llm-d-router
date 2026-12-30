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

// Package file provides a file-based EndpointDiscovery implementation that reads
// a YAML (or JSON) file listing inference endpoints.
package file

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"strconv"
	"sync"
	"time"

	"github.com/fsnotify/fsnotify"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/yaml"

	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

const PluginType = "file-discovery"

// EndpointEntry is the YAML/JSON representation of a single endpoint.
type EndpointEntry struct {
	Name      string            `json:"name"                yaml:"name"`
	Namespace string            `json:"namespace,omitempty" yaml:"namespace,omitempty"`
	Address   string            `json:"address"             yaml:"address"`
	Port      string            `json:"port"                yaml:"port"`
	Labels    map[string]string `json:"labels,omitempty"    yaml:"labels,omitempty"`
	// Attributes declares string attributes to stamp onto the endpoint's
	// attribute map at construction (keyed with
	// fwkdl.DiscoveryAttributesProducer) — e.g. routing hints a downstream
	// plugin reads, without going through label-to-attribute mapping.
	Attributes map[string]string `json:"attributes,omitempty" yaml:"attributes,omitempty"`
	// RankIndex is the endpoint's data-parallel rank index (pod-local when
	// RankSpace is "local" or unset, or group-global when RankSpace is
	// "global"). Also offsets well-known ports (for example the KV-events
	// socket) when multiple engines are co-located on the same address and
	// ZMQPort is unset. Defaults to 0.
	RankIndex int `json:"rankIndex,omitempty" yaml:"rankIndex,omitempty"`
	// RankByHeader marks an endpoint whose model server serves several
	// data-parallel ranks behind this address and port. List one entry for
	// each rank, with the rank in RankIndex. The EPP then sends RankIndex in
	// the x-data-parallel-rank request header.
	RankByHeader bool `json:"rankByHeader,omitempty" yaml:"rankByHeader,omitempty"`
	// RankSpace declares the coordinate space ("local" or "global") of RankIndex
	// when RankByHeader is true. Defaults to "local" when omitted on a
	// RankByHeader entry. Rejected when RankByHeader is false.
	RankSpace routing.DataParallelRankSpace `json:"rankSpace,omitempty" yaml:"rankSpace,omitempty"`
	// ZMQPort is the endpoint's KV-events socket port, used as-is instead of
	// the producer's socketPort + rankIndex. Optional; when set, 1-65535.
	ZMQPort *int `json:"zmqPort,omitempty" yaml:"zmqPort,omitempty"`
}

// EndpointsFile is the top-level structure of the endpoints YAML/JSON file.
type EndpointsFile struct {
	Endpoints []EndpointEntry `json:"endpoints" yaml:"endpoints"`
}

// params is the user-facing configuration for the file-discovery plugin.
// It is unmarshalled from the plugin's "parameters" block in the EPP config.
type params struct {
	// Path is the absolute path to the YAML/JSON file listing endpoints.
	// Required.
	Path string `json:"path"`
	// WatchFile enables hot-reload via fsnotify: edits, atomic renames, and
	// ConfigMap-style symlink swaps trigger a reload of the file. When
	// false (default), the file is read once at startup and never re-read.
	WatchFile bool `json:"watchFile"`
}

// FileDiscovery implements EndpointDiscovery by reading a static endpoints file.
type FileDiscovery struct {
	typedName fwkplugin.TypedName
	path      string
	watchFile bool
	// validateAddress checks an endpoint address. Injected at construction so a
	// variant can loosen it without load() branching on the plugin type.
	validateAddress func(string) error
	// pollInterval is how often the file is re-read while watching, to recover
	// changes the watch misses, such as the file being moved aside or deleted
	// and recreated.
	pollInterval time.Duration
	// pollTick replaces the poll ticker when set; tests send on it to drive polls.
	pollTick <-chan time.Time
	// lastHash is the hash of the content last read, so an unchanged file is not
	// reloaded.
	lastHash [sha256.Size]byte
	// mu guards endpoints, which DumpState reads concurrently with load.
	mu sync.RWMutex
	// endpoints is the set of endpoint identities applied to the datastore
	// from the last successful load. Used as a key set only -- values are
	// zero-byte structs. Compared against the entries parsed during a
	// reload to compute which endpoints to delete from the datastore.
	endpoints map[types.NamespacedName]struct{}
	// lastRankSpace records the RankSpace of rank-by-header endpoints applied
	// by the last load, so a reload switching spaces deletes stale entries first.
	lastRankSpace routing.DataParallelRankSpace
	// hasLoaded tracks completion of at least one successful load, including an
	// empty snapshot, so subsequent live reloads validate atomically.
	hasLoaded bool

	ready     chan struct{}
	readyOnce sync.Once
}

var (
	_ fwkdl.EndpointDiscovery = (*FileDiscovery)(nil)
	_ fwkplugin.StateDumper   = (*FileDiscovery)(nil)
)

// Factory is the plugin factory for file-discovery. Endpoint addresses must be IPv4.
func Factory(name string, parameters *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	return newFileDiscovery(PluginType, name, parameters, validateIPv4Address)
}

// newFileDiscovery decodes the shared file-discovery parameters and builds a
// FileDiscovery with the given address validator. name defaults to pluginType.
func newFileDiscovery(pluginType, name string, parameters *json.Decoder, validateAddress func(string) error) (*FileDiscovery, error) {
	p := &params{}
	if parameters != nil {
		if err := parameters.Decode(p); err != nil {
			return nil, fmt.Errorf("file-discovery: failed to parse parameters: %w", err)
		}
	}
	if p.Path == "" {
		return nil, errors.New("file-discovery: 'path' parameter is required")
	}
	if name == "" {
		name = pluginType
	}
	return &FileDiscovery{
		typedName:       fwkplugin.TypedName{Type: pluginType, Name: name},
		path:            p.Path,
		watchFile:       p.WatchFile,
		validateAddress: validateAddress,
		pollInterval:    defaultPollInterval,
		endpoints:       make(map[types.NamespacedName]struct{}),
		ready:           make(chan struct{}),
	}, nil
}

// validateIPv4Address requires the address to be an IPv4 literal, matching the pod
// discovery contract.
func validateIPv4Address(address string) error {
	if ip := net.ParseIP(address); ip == nil || ip.To4() == nil {
		return fmt.Errorf("invalid IPv4 address %q", address)
	}
	return nil
}

func (f *FileDiscovery) TypedName() fwkplugin.TypedName { return f.typedName }

// DumpState reports the endpoint identities currently loaded from the file,
// never their addresses or labels, sorted and capped to
// fwkplugin.MaxDebugDumpEndpoints so the payload stays bounded. The set is
// snapshotted under a read lock, so a concurrent reload may not yet be
// reflected; best-effort visibility is enough for a debug endpoint.
func (f *FileDiscovery) DumpState() (json.RawMessage, error) {
	f.mu.RLock()
	names := make([]string, 0, len(f.endpoints))
	for id := range f.endpoints {
		names = append(names, id.String())
	}
	f.mu.RUnlock()
	return json.Marshal(fwkplugin.NewEndpointIdentitiesDump(names))
}

// Ready returns a channel closed after the first successful load of the
// endpoints file. See EndpointDiscovery.Ready for the contract.
func (f *FileDiscovery) Ready() <-chan struct{} { return f.ready }

// Start loads the endpoints file, notifies the datastore, then optionally watches
// for changes. Blocks until ctx is cancelled or a fatal error occurs.
func (f *FileDiscovery) Start(ctx context.Context, notifier fwkdl.DiscoveryNotifier) error {
	logger := log.FromContext(ctx).WithValues("plugin", PluginType, "path", f.path)

	if _, err := f.load(notifier); err != nil {
		return fmt.Errorf("file-discovery: initial load failed: %w", err)
	}
	f.readyOnce.Do(func() { close(f.ready) })

	if !f.watchFile {
		<-ctx.Done()
		return nil
	}

	watcher, err := fsnotify.NewWatcher()
	if err != nil {
		return fmt.Errorf("file-discovery: failed to create watcher: %w", err)
	}
	defer watcher.Close()

	if err := watcher.Add(f.path); err != nil {
		return fmt.Errorf("file-discovery: failed to watch %s: %w", f.path, err)
	}

	pollTick := f.pollTick
	if pollTick == nil {
		poll := time.NewTicker(f.pollInterval)
		defer poll.Stop()
		pollTick = poll.C
	}

	// reload logs only a reload that changed the content, whichever path triggered it.
	reload := func() {
		changed, err := f.load(notifier)
		if err != nil {
			logger.Error(err, "failed to reload endpoints file")
		} else if changed {
			logger.Info("endpoints file changed, reloaded")
		}
	}

	logger.Info("watching endpoints file for changes")
	for {
		select {
		case <-ctx.Done():
			return nil
		case <-pollTick:
			// Re-attach in case the watch was lost, then reload if the content changed.
			_ = watcher.Add(f.path)
			reload()
		case event, ok := <-watcher.Events:
			if !ok {
				return nil
			}
			if event.Has(fsnotify.Remove) || event.Has(fsnotify.Create) {
				// Re-attach to the new inode at f.path after atomic rename
				// (editor safe-write) or ConfigMap symlink swap. Safe to
				// ignore error: if the file isn't present yet the subsequent
				// Create event will re-add it.
				_ = watcher.Add(f.path)
			}
			if event.Has(fsnotify.Write) || event.Has(fsnotify.Create) || event.Has(fsnotify.Remove) {
				reload()
			}
		case err, ok := <-watcher.Errors:
			if !ok {
				return nil
			}
			logger.Error(err, "watcher error")
		}
	}
}

const maxEndpointsFileSize = 1 << 20 // 1 MiB

const defaultPollInterval = 10 * time.Second

// load reads the endpoints file and applies it. changed reports whether the content
// differs from the last read; an unchanged file is skipped.
func (f *FileDiscovery) load(notifier fwkdl.DiscoveryNotifier) (changed bool, err error) {
	fh, err := os.Open(f.path)
	if err != nil {
		return false, fmt.Errorf("reading %s: %w", f.path, err)
	}
	defer fh.Close()

	data, err := io.ReadAll(io.LimitReader(fh, maxEndpointsFileSize+1))
	if err != nil {
		return false, fmt.Errorf("reading %s: %w", f.path, err)
	}
	if len(data) > maxEndpointsFileSize {
		return false, fmt.Errorf("endpoints file %s exceeds 1 MiB limit", f.path)
	}
	hash := sha256.Sum256(data)
	if hash == f.lastHash {
		return false, nil
	}
	f.lastHash = hash

	jsonData, err := yaml.YAMLToJSON(data)
	if err != nil {
		return true, fmt.Errorf("parsing %s: %w", f.path, err)
	}

	var ef EndpointsFile
	if err := json.Unmarshal(jsonData, &ef); err != nil {
		return true, fmt.Errorf("unmarshalling %s: %w", f.path, err)
	}
	if err := validateRankSpaces(ef.Endpoints); err != nil {
		return true, err
	}

	type rankKey struct {
		address   string
		port      string
		rankIndex int
	}
	incoming := make(map[types.NamespacedName]struct{}, len(ef.Endpoints))
	pending := make([]*fwkdl.EndpointMetadata, 0, len(ef.Endpoints))
	seenRanks := make(map[rankKey]struct{})
	var poolRankSpace routing.DataParallelRankSpace
	var errs []error
	for i, e := range ef.Endpoints {
		if e.Name == "" {
			errs = append(errs, fmt.Errorf("endpoints[%d]: name is required", i))
			continue
		}
		if err := f.validateAddress(e.Address); err != nil {
			errs = append(errs, fmt.Errorf("endpoint %q: %w", e.Name, err))
			continue
		}
		if portNum, err := strconv.Atoi(e.Port); err != nil || portNum < 1 || portNum > 65535 {
			errs = append(errs, fmt.Errorf("endpoint %q: invalid port %q", e.Name, e.Port))
			continue
		}
		if e.RankIndex < 0 {
			errs = append(errs, fmt.Errorf("endpoint %q: invalid rankIndex %d", e.Name, e.RankIndex))
			continue
		}
		var rankSpace routing.DataParallelRankSpace
		if e.RankByHeader {
			if e.RankSpace == "" {
				rankSpace = routing.DataParallelRankSpaceLocal
			} else {
				rankSpace, _ = routing.ParseDataParallelRankSpace(string(e.RankSpace))
			}
		}
		zmqPort := 0 // 0 means unset downstream
		if e.ZMQPort != nil {
			if *e.ZMQPort < 1 || *e.ZMQPort > 65535 {
				errs = append(errs, fmt.Errorf("endpoint %q: invalid zmqPort %d", e.Name, *e.ZMQPort))
				continue
			}
			zmqPort = *e.ZMQPort
		}
		ns := e.Namespace
		if ns == "" {
			ns = "default"
		}
		id := types.NamespacedName{Name: e.Name, Namespace: ns}
		if _, exists := incoming[id]; exists {
			errs = append(errs, fmt.Errorf("endpoint %q: duplicate name in namespace %q", e.Name, ns))
			continue
		}
		if e.RankByHeader {
			key := rankKey{address: e.Address, port: e.Port, rankIndex: e.RankIndex}
			if _, exists := seenRanks[key]; exists {
				errs = append(errs, fmt.Errorf("endpoint %q: duplicate rank %d for %s:%s", e.Name, e.RankIndex, e.Address, e.Port))
				continue
			}
			seenRanks[key] = struct{}{}
			poolRankSpace = rankSpace
		}
		meta := &fwkdl.EndpointMetadata{
			ID:           id,
			Name:         e.Name,
			Address:      e.Address,
			Port:         e.Port,
			MetricsHost:  net.JoinHostPort(e.Address, e.Port),
			Labels:       e.Labels,
			Attributes:   e.Attributes,
			RankIndex:    e.RankIndex,
			RankByHeader: e.RankByHeader,
			RankSpace:    rankSpace,
			ZMQPort:      zmqPort,
		}
		incoming[meta.ID] = struct{}{}
		pending = append(pending, meta)
	}

	f.mu.Lock()
	if len(errs) > 0 && (f.hasLoaded || len(f.endpoints) > 0 || (f.lastRankSpace != "" && poolRankSpace != "" && poolRankSpace != f.lastRankSpace)) {
		f.mu.Unlock()
		return true, errors.Join(errs...)
	}
	old := f.endpoints
	oldRankSpace := f.lastRankSpace
	f.endpoints = incoming
	f.lastRankSpace = poolRankSpace
	if len(errs) == 0 {
		f.hasLoaded = true
	}
	f.mu.Unlock()

	if oldRankSpace != "" && poolRankSpace != "" && poolRankSpace != oldRankSpace {
		for id := range old {
			notifier.Delete(id)
		}
		for _, meta := range pending {
			notifier.Upsert(meta)
		}
	} else {
		for _, meta := range pending {
			notifier.Upsert(meta)
		}
		for id := range old {
			if _, ok := incoming[id]; !ok {
				notifier.Delete(id)
			}
		}
	}
	return true, errors.Join(errs...)
}

// validateRankSpaces checks every entry's rankSpace syntax, rankByHeader
// requirement, and cross-entry consistency before live state is mutated.
func validateRankSpaces(entries []EndpointEntry) error {
	var (
		poolRankSpace routing.DataParallelRankSpace
		errs          []error
	)
	for _, e := range entries {
		if !e.RankByHeader {
			if e.RankSpace != "" {
				errs = append(errs, fmt.Errorf("endpoint %q: rankSpace %q requires rankByHeader", e.Name, e.RankSpace))
			}
			continue
		}
		var rankSpace routing.DataParallelRankSpace
		if e.RankSpace == "" {
			rankSpace = routing.DataParallelRankSpaceLocal
		} else {
			parsed, ok := routing.ParseDataParallelRankSpace(string(e.RankSpace))
			if !ok {
				errs = append(errs, fmt.Errorf("endpoint %q: invalid rankSpace %q", e.Name, e.RankSpace))
				continue
			}
			rankSpace = parsed
		}
		if poolRankSpace != "" && rankSpace != poolRankSpace {
			errs = append(errs, fmt.Errorf("endpoint %q: rankSpace %q conflicts with %q", e.Name, rankSpace, poolRankSpace))
			continue
		}
		poolRankSpace = rankSpace
	}
	return errors.Join(errs...)
}

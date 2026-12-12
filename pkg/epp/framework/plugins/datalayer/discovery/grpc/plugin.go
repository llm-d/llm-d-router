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

// Package grpcdiscovery subscribes to full endpoint snapshots from a discovery service.
package grpcdiscovery

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	api "github.com/llm-d/llm-d-router/apix/discovery/v1alpha1"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials"
	"google.golang.org/grpc/credentials/insecure"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

const PluginType = "grpc-discovery"

const maxRetryDelay = 15 * time.Second

type registrationNotifier interface {
	fwkdl.DiscoveryNotifier
	fwkdl.EndpointUpserter
}

type params struct {
	Address        string `json:"address"`
	CACertPath     string `json:"caCertPath"`
	AllowPlaintext bool   `json:"allowPlaintext"`
	Namespace      string `json:"namespace"`
	PoolName       string `json:"poolName"`
}

type discovery struct {
	name  fwkplugin.TypedName
	cfg   params
	creds credentials.TransportCredentials
	ready chan struct{}
	once  sync.Once
	// Ready gates startup. Track later removals until an existing pool is applied.
	poolMissing atomic.Bool
	previous    map[types.NamespacedName]struct{}
}

var _ fwkdl.EndpointDiscovery = (*discovery)(nil)
var _ fwkplugin.ReadinessChecker = (*discovery)(nil)

func Factory(name string, parameters *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	var cfg params
	if parameters == nil {
		return nil, fmt.Errorf("%s requires parameters", PluginType)
	}
	if err := parameters.Decode(&cfg); err != nil {
		return nil, err
	}
	host, port, err := net.SplitHostPort(cfg.Address)
	n, portErr := strconv.Atoi(port)
	if err != nil || host == "" || portErr != nil || n < 1 || n > 65535 || cfg.Namespace == "" || cfg.PoolName == "" {
		return nil, fmt.Errorf("%s requires host:port, namespace and poolName", PluginType)
	}
	creds := insecure.NewCredentials()
	if cfg.CACertPath != "" {
		if cfg.AllowPlaintext {
			return nil, errors.New("allowPlaintext and caCertPath are mutually exclusive")
		}
		creds, err = credentials.NewClientTLSFromFile(cfg.CACertPath, "")
		if err != nil {
			return nil, fmt.Errorf("load discovery CA: %w", err)
		}
	} else if !cfg.AllowPlaintext && !net.ParseIP(host).IsLoopback() {
		return nil, fmt.Errorf("%s requires caCertPath or explicit allowPlaintext for non-loopback addresses", PluginType)
	}
	if name == "" {
		name = PluginType
	}
	return &discovery{name: fwkplugin.TypedName{Type: PluginType, Name: name}, cfg: cfg, creds: creds, ready: make(chan struct{})}, nil
}

func (d *discovery) TypedName() fwkplugin.TypedName { return d.name }
func (d *discovery) Ready() <-chan struct{}         { return d.ready }
func (d *discovery) CheckReady() error {
	if d.poolMissing.Load() {
		return errors.New("waiting for a snapshot of an existing discovery pool")
	}
	return nil
}

func (d *discovery) Start(ctx context.Context, n fwkdl.DiscoveryNotifier) error {
	notifier, ok := n.(registrationNotifier)
	if !ok {
		return fmt.Errorf("%s requires a notifier that reports endpoint registration errors", PluginType)
	}
	conn, err := grpc.NewClient("passthrough:///"+d.cfg.Address, grpc.WithTransportCredentials(d.creds))
	if err != nil {
		return err
	}
	defer conn.Close()
	cli := api.NewEndpointDiscoveryClient(conn)
	pool := &api.Pool{Namespace: d.cfg.Namespace, Name: d.cfg.PoolName}
	delay := time.Second
	for ctx.Err() == nil {
		streamCtx, cancel := context.WithCancel(ctx)
		stream, err := cli.WatchEndpoints(streamCtx, pool, grpc.WaitForReady(true))
		if err == nil {
			var synced bool
			synced, err = d.consume(streamCtx, stream, notifier)
			if synced {
				delay = time.Second
			}
		}
		cancel()
		if ctx.Err() != nil {
			break
		}
		log.FromContext(ctx).Error(err, "Discovery subscription interrupted; retaining candidates", "pool", pool.Name)
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(delay):
		}
		delay = min(2*delay, maxRetryDelay)
	}
	return ctx.Err()
}

func (d *discovery) consume(ctx context.Context, stream grpc.ServerStreamingClient[api.Snapshot], n registrationNotifier) (bool, error) {
	type frame struct {
		snapshot *api.Snapshot
		err      error
	}
	frames := make(chan frame)
	go func() {
		for {
			s, err := stream.Recv()
			select {
			case frames <- frame{s, err}:
			case <-ctx.Done():
				return
			}
			if err != nil {
				return
			}
		}
	}()

	var last uint64
	var synced bool
	var pending []*fwkdl.EndpointMetadata
	var retry <-chan time.Time
	delay := time.Second
	for {
		select {
		case <-ctx.Done():
			return synced, ctx.Err()
		case f := <-frames:
			if f.err != nil {
				return synced, f.err
			}
			if f.snapshot.Revision <= last {
				return synced, fmt.Errorf("out-of-order snapshot revision %d after %d", f.snapshot.Revision, last)
			}
			var err error
			pending, err = d.apply(ctx, f.snapshot, n)
			if err != nil {
				return synced, err
			}
			last = f.snapshot.Revision
			delay = time.Second
			if f.snapshot.PoolMissing {
				retry = nil
				synced = true
				continue
			}
		case <-retry:
			pending = registerEndpoints(ctx, n, pending)
		}
		if len(pending) > 0 {
			retry = time.After(delay)
			delay = min(2*delay, maxRetryDelay)
			continue
		}
		retry = nil
		synced = true
		d.poolMissing.Store(false)
		d.once.Do(func() { close(d.ready) })
		log.FromContext(ctx).Info("Applied discovery snapshot", "namespace", d.cfg.Namespace, "pool", d.cfg.PoolName, "revision", last, "endpoints", len(d.previous))
	}
}

func (d *discovery) apply(ctx context.Context, s *api.Snapshot, n registrationNotifier) ([]*fwkdl.EndpointMetadata, error) {
	if s.GetPool().GetName() != d.cfg.PoolName || s.GetPool().GetNamespace() != d.cfg.Namespace {
		return nil, errors.New("snapshot pool mismatch")
	}
	if s.PoolMissing {
		if len(s.Endpoints) != 0 {
			return nil, errors.New("missing pool snapshot contains endpoints")
		}
		d.poolMissing.Store(true)
	}
	next := make(map[types.NamespacedName]struct{}, len(s.Endpoints))
	entries := make([]*fwkdl.EndpointMetadata, 0, len(s.Endpoints))
	for _, e := range s.Endpoints {
		rank := e.GetRank()
		if e.GetId() == "" || e.GetPodName() == "" || net.ParseIP(e.GetAddress()) == nil || e.GetPort() == 0 || e.GetPort() > 65535 || rank > math.MaxInt {
			return nil, fmt.Errorf("invalid endpoint in snapshot revision %d", s.Revision)
		}
		id := types.NamespacedName{Namespace: d.cfg.Namespace, Name: e.Id}
		if _, ok := next[id]; ok {
			return nil, fmt.Errorf("duplicate endpoint %s", id)
		}
		next[id] = struct{}{}
		port := strconv.FormatUint(uint64(e.Port), 10)
		entries = append(entries, &fwkdl.EndpointMetadata{
			ID: id, Name: e.PodName,
			Address: e.Address, NodeAddress: e.NodeAddress, Port: port,
			MetricsHost: net.JoinHostPort(e.Address, port), Labels: e.Labels,
			RankIndex: int(rank), RankByHeader: e.RankByHeader,
		})
	}
	pending := registerEndpoints(ctx, n, entries)
	for id := range d.previous {
		if _, ok := next[id]; !ok {
			n.Delete(id)
		}
	}
	d.previous = next
	return pending, nil
}

func registerEndpoints(ctx context.Context, n fwkdl.EndpointUpserter, entries []*fwkdl.EndpointMetadata) []*fwkdl.EndpointMetadata {
	var pending []*fwkdl.EndpointMetadata
	for _, m := range entries {
		if err := n.TryUpsertEndpoint(ctx, m); err != nil {
			log.FromContext(ctx).Error(err, "Will retry endpoint registration", "endpoint", m.ID)
			pending = append(pending, m)
		}
	}
	return pending
}

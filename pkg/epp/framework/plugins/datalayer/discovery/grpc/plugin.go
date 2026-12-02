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

// Package grpcdiscovery subscribes to full endpoint snapshots from a local discovery service.
package grpcdiscovery

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net"
	"strconv"
	"sync"
	"time"

	api "github.com/llm-d/llm-d-router/apix/discovery/v1alpha1"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

const PluginType = "grpc-discovery"

type params struct {
	Address   string `json:"address"`
	Namespace string `json:"namespace"`
	PoolName  string `json:"poolName"`
}

type discovery struct {
	name     fwkplugin.TypedName
	cfg      params
	ready    chan struct{}
	once     sync.Once
	previous map[types.NamespacedName]struct{}
}

var _ fwkdl.EndpointDiscovery = (*discovery)(nil)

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
	if err != nil || !net.ParseIP(host).IsLoopback() || portErr != nil || n < 1 || n > 65535 || cfg.Namespace == "" || cfg.PoolName == "" {
		return nil, fmt.Errorf("%s requires a loopback IP:port, namespace and poolName", PluginType)
	}
	if name == "" {
		name = PluginType
	}
	return &discovery{name: fwkplugin.TypedName{Type: PluginType, Name: name}, cfg: cfg, ready: make(chan struct{})}, nil
}

func (d *discovery) TypedName() fwkplugin.TypedName { return d.name }
func (d *discovery) Ready() <-chan struct{}         { return d.ready }
func (d *discovery) Start(ctx context.Context, n fwkdl.DiscoveryNotifier) error {
	conn, err := grpc.NewClient("passthrough:///"+d.cfg.Address, grpc.WithTransportCredentials(insecure.NewCredentials()))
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
		var last uint64
		for err == nil {
			var snapshot *api.Snapshot
			snapshot, err = stream.Recv()
			if err != nil {
				break
			}
			if snapshot.Revision <= last {
				err = fmt.Errorf("out-of-order snapshot revision %d after %d", snapshot.Revision, last)
				break
			}
			if err = d.apply(snapshot, n); err != nil {
				break
			}
			last = snapshot.Revision
			d.once.Do(func() { close(d.ready) })
			log.FromContext(ctx).Info("Applied discovery snapshot", "namespace", pool.Namespace, "pool", pool.Name, "revision", last, "endpoints", len(snapshot.Endpoints))
			delay = time.Second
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
		delay = min(2*delay, 15*time.Second)
	}
	return ctx.Err()
}

func (d *discovery) apply(s *api.Snapshot, n fwkdl.DiscoveryNotifier) error {
	if s.GetPool().GetName() != d.cfg.PoolName || s.GetPool().GetNamespace() != d.cfg.Namespace {
		return fmt.Errorf("snapshot pool mismatch")
	}
	next := make(map[types.NamespacedName]struct{}, len(s.Endpoints))
	entries := make([]*fwkdl.EndpointMetadata, 0, len(s.Endpoints))
	for _, e := range s.Endpoints {
		if e.GetId() == "" || e.GetPodName() == "" || net.ParseIP(e.GetAddress()) == nil || e.GetPort() == 0 || e.GetPort() > 65535 || e.GetRank() > math.MaxInt {
			return fmt.Errorf("invalid endpoint in snapshot revision %d", s.Revision)
		}
		id := types.NamespacedName{Namespace: d.cfg.Namespace, Name: e.Id}
		if _, ok := next[id]; ok {
			return fmt.Errorf("duplicate endpoint %s", id)
		}
		next[id] = struct{}{}
		port := strconv.FormatUint(uint64(e.Port), 10)
		entries = append(entries, &fwkdl.EndpointMetadata{
			ID: id, Name: e.PodName,
			Address: e.Address, NodeAddress: e.NodeAddress, Port: port,
			MetricsHost: net.JoinHostPort(e.Address, port), Labels: e.Labels,
			RankIndex: int(e.Rank), RankByHeader: e.RankByHeader,
		})
	}
	for _, m := range entries {
		n.Upsert(m)
	}
	for id := range d.previous {
		if _, ok := next[id]; !ok {
			n.Delete(id)
		}
	}
	d.previous = next
	return nil
}

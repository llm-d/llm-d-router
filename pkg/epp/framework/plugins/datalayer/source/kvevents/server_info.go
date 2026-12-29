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

package kvevents

import (
	"context"
	"errors"
	"fmt"
	"math"
	"net"
	"strconv"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	events "github.com/llm-d/llm-d-router/pkg/kvevents"
)

const rankQueryTimeout = 2 * time.Second

var errMissingDPRank = errors.New("server info without deployment dp rank")

// The local rank selects the gRPC listener. The engine reports the global DP rank.
func retrievePublisherRank(
	ctx context.Context, meta *fwkdl.EndpointMetadata, grpcBasePort int,
) (uint32, bool, error) {
	addr := net.JoinHostPort(meta.Address, strconv.Itoa(grpcBasePort+meta.GetRankIndex()))
	conn, err := grpc.NewClient(addr, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		return 0, false, fmt.Errorf("dial %s: %w", addr, err)
	}
	defer func() { _ = conn.Close() }()
	queryCtx, cancel := context.WithTimeout(ctx, rankQueryTimeout)
	defer cancel()
	return readServerInfo(queryCtx, apiv1.NewSglangServiceClient(conn))
}

// A server can advertise sources for other ranks. Only its own source counts.
func readServerInfo(ctx context.Context, client apiv1.SglangServiceClient) (dpRank uint32, publishes bool, err error) {
	resp, err := client.GetServerInfo(ctx, &apiv1.GetServerInfoRequest{})
	if err != nil {
		return 0, false, fmt.Errorf("get server info: %w", err)
	}
	di := resp.GetDeploymentInfo()
	if di == nil || di.DpRank == nil {
		return 0, false, errMissingDPRank
	}
	for _, src := range di.GetKvEventSources() {
		if src.GetDpRank() == di.GetDpRank() {
			return di.GetDpRank(), true, nil
		}
	}
	return di.GetDpRank(), false, nil
}

// ServingStreamManager starts a subscriber identified by discovered endpoint.
type ServingStreamManager interface {
	EnsureGRPCSubscriber(context.Context, string, string, string, events.DiscoverGRPCSource) error
}

// EnsureServingStream uses the same address for discovery and streaming. For
// a rank-multiplexed listener, the routing rank also selects the wire source.
func EnsureServingStream(ctx context.Context, sm ServingStreamManager, meta *fwkdl.EndpointMetadata) error {
	port, err := strconv.ParseUint(meta.Port, 10, 16)
	if err != nil || port == 0 {
		return fmt.Errorf("invalid KV event serving port %q", meta.Port)
	}
	var wantedRank *uint32
	if meta.RankByHeader {
		if meta.RankIndex < 0 || uint64(meta.RankIndex) > math.MaxUint32 {
			return fmt.Errorf("invalid KV event serving rank %d", meta.RankIndex)
		}
		wantedRank = new(uint32(meta.RankIndex))
	}
	return sm.EnsureGRPCSubscriber(ctx, meta.ID.String(), PodIdentifier(meta),
		net.JoinHostPort(meta.Address, meta.Port),
		func(ctx context.Context, conn grpc.ClientConnInterface) (uint32, string, error) {
			return discoverServingStream(ctx, vllmpb.NewControlClient(conn), wantedRank)
		})
}

func discoverServingStream(ctx context.Context, client vllmpb.ControlClient, wantedRank *uint32) (uint32, string, error) {
	ctx, cancel := context.WithTimeout(ctx, rankQueryTimeout)
	defer cancel()
	response, err := client.GetKvEventSources(ctx, &vllmpb.GetKvEventSourcesRequest{})
	if err != nil {
		return 0, "", err
	}
	rank, err := advertisedStreamRank(response.GetSources(), wantedRank)
	if err != nil {
		return 0, "", err
	}
	info, err := client.GetModelInfo(ctx, &vllmpb.GetModelInfoRequest{})
	if err != nil {
		return 0, "", err
	}
	model := info.GetServedModelName()
	if model == "" {
		model = info.GetModelId()
	}
	if model == "" {
		return 0, "", status.Error(codes.FailedPrecondition, "KV event source has no serving model name")
	}
	return rank, model, nil
}

func advertisedStreamRank(sources []*vllmpb.KvEventSource, wantedRank *uint32) (uint32, error) {
	var selected *uint32
	for _, src := range sources {
		if src.GetTransport() != events.TransportGRPC {
			continue
		}
		if src.DataParallelRank == nil {
			return 0, status.Error(codes.FailedPrecondition, "gRPC KV event source omits its rank")
		}
		rank := src.GetDataParallelRank()
		if wantedRank != nil && rank != *wantedRank {
			continue
		}
		if src.GetEncoding() != "protobuf" || src.GetSchemaVersion() != 1 {
			return 0, status.Errorf(codes.FailedPrecondition, "unsupported KV event encoding %q or schema version %d",
				src.GetEncoding(), src.GetSchemaVersion())
		}
		if selected != nil {
			return 0, status.Error(codes.FailedPrecondition, "multiple gRPC KV event sources match the endpoint")
		}
		selected = &rank
	}
	if selected == nil {
		return 0, status.Error(codes.FailedPrecondition, "no matching gRPC KV event source")
	}
	return *selected, nil
}

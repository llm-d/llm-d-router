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
	"net"
	"strconv"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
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

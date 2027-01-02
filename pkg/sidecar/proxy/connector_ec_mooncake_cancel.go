/*
Copyright 2027 The llm-d Authors.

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

package proxy

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"strconv"
	"time"

	"github.com/go-zeromq/zmq4"
	"github.com/go-zeromq/zmq4/security/null"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/routing"
)

const ecMooncakePushesKey contextKey = "ec_mooncake_pushes"

type ecMooncakePushes struct {
	host              string
	port              int
	transferIDs       []string
	decoderIsConsumer bool
}

// Only the HTTP leg that consumes the encoder output can reject these pushes.
// A 5xx can also mean the proxy lost the response after the engine took ownership.
func cancelRejectedECMooncake(ctx context.Context, status int) {
	if status < http.StatusBadRequest || status >= http.StatusInternalServerError {
		return
	}
	cancelECMooncakePushes(ctx)
}

// A disconnect is conclusive only before the first consumer dispatch.
func cancelDisconnectedECMooncake(ctx context.Context) bool {
	if ctx.Err() == nil || ctx.Value(ecMooncakePushesKey) == nil {
		return false
	}
	cancelECMooncakePushes(ctx)
	return true
}

// A prefiller can already own the transfers when chunked decode starts.
func cancelDisconnectedECMooncakeDecoder(ctx context.Context) bool {
	if ctx.Err() == nil {
		return false
	}
	pushes, _ := ctx.Value(ecMooncakePushesKey).(*ecMooncakePushes)
	if pushes == nil || !pushes.decoderIsConsumer {
		return false
	}
	cancelECMooncakePushes(ctx)
	return true
}

func cancelECMooncakePushes(ctx context.Context) {
	pushes, _ := ctx.Value(ecMooncakePushesKey).(*ecMooncakePushes)
	if pushes == nil {
		return
	}

	// Cleanup must survive the request and stay outside the prefill timeout.
	// Share one deadline across discovery, every shard and every item.
	logger := log.FromContext(ctx)
	deadline := time.Now().Add(time.Second)
	go func() {
		if err := pushes.cancel(context.WithoutCancel(ctx), deadline); err != nil {
			logger.Error(err, "failed to cancel unused EC Mooncake transfers", "consumer", pushes.host)
		}
	}()
}

func (p *ecMooncakePushes) cancel(ctx context.Context, deadline time.Time) error {
	// Rank zero advertises the full list of consumer ports.
	ranks, result := p.cancelRank(ctx, 0, deadline)
	for rank := 1; rank < ranks; rank++ {
		if time.Now().After(deadline) {
			return errors.Join(result, context.DeadlineExceeded)
		}
		if _, err := p.cancelRank(ctx, rank, deadline); err != nil {
			result = errors.Join(result, fmt.Errorf("rank %d: %w", rank, err))
		}
	}
	return result
}

func (p *ecMooncakePushes) cancelRank(ctx context.Context, rank int, deadline time.Time) (int, error) {
	addr := net.JoinHostPort(p.host, strconv.Itoa(p.port+rank))
	dialer := net.Dialer{Deadline: deadline}
	conn, err := dialer.DialContext(ctx, "tcp", addr)
	if err != nil {
		return 0, err
	}
	defer conn.Close()
	// The REQ socket's timeout does not cover the ZMTP handshake or a blocked read.
	if err := conn.SetDeadline(deadline); err != nil {
		return 0, err
	}
	req, err := zmq4.Open(conn, null.Security(), zmq4.Req, nil, false, nil)
	if err != nil {
		return 0, err
	}

	var ranks int
	if rank == 0 {
		peers, err := ecMooncakeControl(req, map[string]string{"op": "peers"})
		if err != nil {
			return 0, err
		}
		// vLLM binds each rank at ec_port + rank on the same consumer.
		ranks = len(peers.Result.Ports)
		if !peers.OK || ranks == 0 {
			return 0, errors.New("missing EC Mooncake peer list")
		}
		for i, port := range peers.Result.Ports {
			if port != p.port+i || !routing.IsTCPPort(port) {
				return 0, fmt.Errorf("unexpected EC Mooncake port %d for rank %d", port, i)
			}
		}
	}
	var failed int
	for _, id := range p.transferIDs {
		reply, err := ecMooncakeControl(req, map[string]string{"op": "cancel", ecMooncakeFieldTransferID: id})
		if err != nil {
			return ranks, err
		}
		if !reply.OK || !reply.Result.Cancelled {
			failed++
		}
	}
	if failed > 0 {
		return ranks, fmt.Errorf("EC Mooncake consumer did not cancel %d transfers", failed)
	}
	return ranks, nil
}

type ecMooncakeReply struct {
	OK     bool `json:"ok"`
	Result struct {
		Ports     []int `json:"ports"`
		Cancelled bool  `json:"cancelled"`
	} `json:"result"`
}

func ecMooncakeControl(req *zmq4.Conn, payload map[string]string) (ecMooncakeReply, error) {
	var reply ecMooncakeReply
	data, err := json.Marshal(payload)
	if err != nil {
		return reply, err
	}
	// A REQ message starts with an empty envelope delimiter.
	if err := req.SendMsg(zmq4.NewMsgFrom(nil, data)); err != nil {
		return reply, err
	}
	msg, err := req.RecvMsg()
	if err != nil {
		return reply, err
	}
	if len(msg.Frames) != 2 || len(msg.Frames[0]) != 0 {
		return reply, errors.New("invalid EC Mooncake reply envelope")
	}
	if err := json.Unmarshal(msg.Frames[1], &reply); err != nil {
		return reply, err
	}
	return reply, nil
}

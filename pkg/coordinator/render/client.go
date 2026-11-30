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

// Package render is the Coordinator's client of a co-located render sidecar,
// served as llm_d.render.v1.Render on a Unix domain socket.
//
// RAW: llm_d.render.v1 is a draft contract.
package render

import (
	"context"
	"errors"
	"fmt"
	"sync/atomic"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	healthpb "google.golang.org/grpc/health/grpc_health_v1"
)

const renderServiceName = "llm_d.render.v1.Render"

// ErrNotServing reports that the sidecar's last health check did not return
// SERVING, or that a sidecar call failed after it.
var ErrNotServing = errors.New("render sidecar is not serving")

type Client struct {
	conn        *grpc.ClientConn
	health      healthpb.HealthClient
	failureHold time.Duration
	serving     atomic.Bool
	// failedUntil is the UnixNano time before which Ready fails after a
	// failed sidecar call.
	failedUntil atomic.Int64
}

// Dial connects lazily: the first call or health check opens the socket.
// After a failed sidecar call, Ready fails for failureHold even if health
// checks pass, so a readiness probe observes the failure.
func Dial(socketPath string, failureHold time.Duration) (*Client, error) {
	conn, err := grpc.NewClient("unix://"+socketPath, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		return nil, fmt.Errorf("render sidecar: dial %s: %w", socketPath, err)
	}
	return &Client{
		conn:        conn,
		health:      healthpb.NewHealthClient(conn),
		failureHold: failureHold,
	}, nil
}

func (c *Client) Close() error {
	return c.conn.Close()
}

func (c *Client) Ready() error {
	if !c.serving.Load() || time.Now().UnixNano() < c.failedUntil.Load() {
		return ErrNotServing
	}
	return nil
}

func (c *Client) MarkFailed() {
	c.failedUntil.Store(time.Now().Add(c.failureHold).UnixNano())
}

// WatchHealth checks the render service every interval until ctx ends.
func (c *Client) WatchHealth(ctx context.Context, interval time.Duration) {
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		c.serving.Store(c.check(ctx, interval))
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}
	}
}

// check asks for the render service by name: a sidecar may report the overall
// "" status as SERVING before its model loads and while it drains.
func (c *Client) check(ctx context.Context, timeout time.Duration) bool {
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	resp, err := c.health.Check(ctx, &healthpb.HealthCheckRequest{Service: renderServiceName})
	return err == nil && resp.GetStatus() == healthpb.HealthCheckResponse_SERVING
}

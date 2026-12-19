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

package p2p

import (
	"context"
	"errors"
	"fmt"
	"io"
	"slices"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/encoding"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
	ctrl "sigs.k8s.io/controller-runtime"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/internal/v2pb"
)

const (
	protocolVersionV1 = "v1"
	protocolVersionV2 = "v2"

	// linkProtocolV1 is the zero value so peerLink values created without an
	// explicit protocol default to v1.
	linkProtocolV1 int32 = 0
	linkProtocolV2 int32 = 1

	// v2FrameHeadroom reserves framing space above a 1 MiB payload so one
	// maximum-size element plus protobuf headers fits in a single v2 frame.
	v2FrameHeadroom   = 64 << 10
	maxV2MessageBytes = maxMessageBytes + v2FrameHeadroom
	maxV2QueuedBytes  = 8 * maxV2MessageBytes
	minV2FrameBytes   = 1024
)

var (
	errV2Unsupported    = errors.New("peer does not support p2p-syncer v2")
	errHandshakeTimeout = errors.New("p2p-syncer: v2 handshake timed out")
)

func init() {
	encoding.RegisterCodec(frameCodec{})
}

type v2Server struct {
	v2pb.UnimplementedPeerSyncServer
	syncer *P2PSyncer
}

func parseProtocolVersion(raw string) (string, error) {
	switch raw {
	case "", protocolVersionV1:
		return protocolVersionV1, nil
	case protocolVersionV2:
		return protocolVersionV2, nil
	default:
		return "", fmt.Errorf("p2p-syncer: protocolVersion %q must be one of %s|%s", raw, protocolVersionV1, protocolVersionV2)
	}
}

func hasV2Capability(caps []v2pb.Capability, want v2pb.Capability) bool {
	return slices.Contains(caps, want)
}

func classifyV2Error(err error) error {
	if status.Code(err) == codes.Unimplemented {
		return fmt.Errorf("%w: %w", errV2Unsupported, err)
	}
	return err
}

func (srv *v2Server) Sync(stream grpc.BidiStreamingServer[v2pb.SyncRequest, v2pb.SyncResponse]) error {
	s := srv.syncer
	streamSeq := s.nextStreamSeq.Add(1)
	req, err := recvFirstV2(stream, handshakeTimeout)
	if err != nil {
		return err
	}
	hello := req.GetHello()
	if hello == nil || hello.GetReplicaId() == "" {
		return status.Error(codes.InvalidArgument, "p2p-syncer: first v2 message must be hello with replica_id")
	}
	if !hasV2Capability(hello.GetCapabilities(), v2pb.Capability_CAPABILITY_SNAPSHOTS) {
		return status.Error(codes.Unimplemented, "p2p-syncer: peer lacks snapshot capability")
	}
	replicaID := hello.GetReplicaId()
	podName := hello.GetPodName()
	if replicaID == s.replicaID {
		return nil
	}
	if err := s.activateStreamPeer(replicaID, podName, streamSeq, time.Now()); err != nil {
		return err
	}
	if err := stream.Send(&v2pb.SyncResponse{
		Body: &v2pb.SyncResponse_HelloAck{
			HelloAck: &v2pb.HelloAck{
				ReplicaId:     s.replicaID,
				PodName:       s.podName,
				MaxFrameBytes: uint32(maxV2MessageBytes),
				Capabilities:  []v2pb.Capability{v2pb.Capability_CAPABILITY_SNAPSHOTS},
			},
		},
	}); err != nil {
		return err
	}
	for {
		req, err := stream.Recv()
		if err != nil {
			return nil
		}
		switch body := req.GetBody().(type) {
		case *v2pb.SyncRequest_Heartbeat:
			s.applyFromStream(heartbeatKey, envelope{Replica: replicaID, Pod: podName}, streamSeq, time.Now())
		case *v2pb.SyncRequest_Snapshot:
			snap := body.Snapshot
			var vals map[string][]byte
			if len(snap.GetValues()) > 0 {
				vals = make(map[string][]byte, len(snap.GetValues()))
				for _, ev := range snap.GetValues() {
					vals[ev.GetEndpointId()] = ev.GetPayload()
				}
			}
			s.applyFromStream(fwkdl.StateKey(snap.GetStateKey()), envelope{
				Key:     snap.GetStateKey(),
				Replica: replicaID,
				Pod:     podName,
				Values:  vals,
				Deleted: snap.GetDeleted(),
			}, streamSeq, time.Now())
		}
	}
}

func recvFirstV2(stream grpc.BidiStreamingServer[v2pb.SyncRequest, v2pb.SyncResponse], timeout time.Duration) (*v2pb.SyncRequest, error) {
	type result struct {
		req *v2pb.SyncRequest
		err error
	}
	ch := make(chan result, 1)
	go func() {
		req, err := stream.Recv()
		ch <- result{req: req, err: err}
	}()
	timer := time.NewTimer(timeout)
	defer timer.Stop()
	select {
	case <-stream.Context().Done():
		return nil, stream.Context().Err()
	case <-timer.C:
		return nil, status.Error(codes.DeadlineExceeded, errHandshakeTimeout.Error())
	case out := <-ch:
		return out.req, out.err
	}
}

// activateStreamPeer registers a v2 peer stream as the active stream for
// replicaID, rejecting peers past maxPeers and closing superseded streams.
func (s *P2PSyncer) activateStreamPeer(replicaID, pod string, streamSeq uint64, now time.Time) error {
	s.recvMu.Lock()
	defer s.recvMu.Unlock()
	peer, ok := s.peers[replicaID]
	if !ok {
		if len(s.peers) >= maxPeers {
			s.peerLimitLog.Do(func() {
				ctrl.LoggerFrom(s.ctx).Error(fmt.Errorf("more than %d peer replicas", maxPeers),
					"p2p-syncer: dropped a message", "pod", pod, "replica", replicaID)
			})
			return status.Errorf(codes.ResourceExhausted, "p2p-syncer: more than %d peer replicas", maxPeers)
		}
		peer = &peerState{pod: pod}
		s.peers[replicaID] = peer
		s.newPeerLog.Do(func() {
			ctrl.LoggerFrom(s.ctx).Info("p2p-syncer: receiving from peer", "pod", pod, "replica", replicaID)
		})
	}
	if streamSeq < peer.activeStream {
		return status.Error(codes.Aborted, "p2p-syncer: stream superseded")
	}
	peer.activeStream = streamSeq
	peer.pod = pod
	peer.heardAt = now
	return nil
}

func (s *P2PSyncer) runPeerStream(ctx context.Context, link *peerLink) error {
	if s.protocolVersion != protocolVersionV2 {
		link.protocol.Store(linkProtocolV1)
		return s.stream(ctx, link)
	}
	link.protocol.Store(linkProtocolV2)
	err := s.streamV2(ctx, link)
	if !errors.Is(err, errV2Unsupported) {
		return err
	}
	link.v2FallbackLog.Do(func() {
		ctrl.LoggerFrom(s.ctx).Info("p2p-syncer: peer does not support v2, falling back to v1", "peer", link.id.String())
	})
	link.protocol.Store(linkProtocolV1)
	link.drainV2()
	return s.stream(ctx, link)
}

func (s *P2PSyncer) streamV2(ctx context.Context, link *peerLink) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	stream, err := v2pb.NewPeerSyncClient(link.conn).Sync(ctx, grpc.WaitForReady(true))
	if err != nil {
		return classifyV2Error(err)
	}
	hello := &v2pb.SyncRequest{
		Body: &v2pb.SyncRequest_Hello{
			Hello: &v2pb.Hello{
				ReplicaId:     s.replicaID,
				PodName:       s.podName,
				MaxFrameBytes: uint32(maxV2MessageBytes),
				Capabilities:  []v2pb.Capability{v2pb.Capability_CAPABILITY_SNAPSHOTS},
			},
		},
	}
	if err := stream.Send(hello); err != nil {
		// When a v1-only server rejects the unknown service with Unimplemented,
		// Send can return io.EOF while Recv carries the gRPC status.
		if errors.Is(err, io.EOF) {
			if _, recvErr := stream.Recv(); recvErr != nil {
				return classifyV2Error(recvErr)
			}
		}
		return classifyV2Error(err)
	}
	type recvOutcome struct {
		resp *v2pb.SyncResponse
		err  error
	}
	first := make(chan recvOutcome, 1)
	ended := make(chan error, 1)
	go func() {
		resp, recvErr := stream.Recv()
		first <- recvOutcome{resp: resp, err: recvErr}
		if recvErr != nil {
			return
		}
		for {
			if _, recvErr = stream.Recv(); recvErr != nil {
				ended <- recvErr
				return
			}
		}
	}()
	timer := time.NewTimer(handshakeTimeout)
	var ack *v2pb.HelloAck
	select {
	case <-ctx.Done():
		timer.Stop()
		return ctx.Err()
	case <-timer.C:
		return errHandshakeTimeout
	case out := <-first:
		timer.Stop()
		if out.err != nil {
			return classifyV2Error(out.err)
		}
		ack = out.resp.GetHelloAck()
	}
	if ack == nil || !hasV2Capability(ack.GetCapabilities(), v2pb.Capability_CAPABILITY_SNAPSHOTS) {
		return errV2Unsupported
	}
	negotiated := int64(ack.GetMaxFrameBytes())
	if negotiated >= minV2FrameBytes && negotiated < maxV2MessageBytes {
		link.v2MaxFrame.Store(negotiated)
	} else {
		link.v2MaxFrame.Store(maxV2MessageBytes)
	}
	link.downSince.Store(0)
	s.resendAll()
	ctrl.LoggerFrom(s.ctx).Info("p2p-syncer: peer link connected", "peer", link.id.String(), "protocol", protocolVersionV2)
	defer func() { link.downSince.Store(time.Now().UnixNano()) }()
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case err := <-ended:
			return fmt.Errorf("v2 stream ended: %w", err)
		case req := <-link.v2Queue:
			link.v2QueuedBytes.Add(-int64(proto.Size(req)))
			if err := stream.Send(req); err != nil {
				return err
			}
		}
	}
}

func (l *peerLink) drainV2() {
	if l.v2Queue == nil {
		return
	}
	for {
		select {
		case req := <-l.v2Queue:
			l.v2QueuedBytes.Add(-int64(proto.Size(req)))
		default:
			return
		}
	}
}

func (s *P2PSyncer) hasV1Link() bool {
	for _, link := range *s.linkList.Load() {
		if link.protocol.Load() == linkProtocolV1 {
			return true
		}
	}
	return false
}

func (s *P2PSyncer) v2MaxFrameBytes() int {
	limit := maxV2MessageBytes
	for _, link := range *s.linkList.Load() {
		if link.protocol.Load() != linkProtocolV2 {
			continue
		}
		if peerLimit := int(link.v2MaxFrame.Load()); peerLimit >= minV2FrameBytes && peerLimit < limit {
			limit = peerLimit
		}
	}
	return limit
}

// sendValuesV2 delivers values to v2 peers under the negotiated v2 frame limit,
// and also sends v1 frames to any mixed-rollout v1 peers. Returns failures for
// v2 peers so callers can keep recording v2-valid values even when a v1 peer
// cannot accept an oversized entry; all v1 errors are still reported in failures.
func (s *P2PSyncer) sendValuesV2(key fwkdl.StateKey, values map[string][]byte, failures map[string]error) map[string]error {
	v2Failures := make(map[string]error)
	s.packAndEnqueueV2(key, values, s.v2MaxFrameBytes(), v2Failures)
	for endpointID, err := range v2Failures {
		failures[endpointID] = err
	}
	if s.hasV1Link() {
		v1Failures := make(map[string]error)
		s.sendValues(key, values, v1Failures)
		for endpointID, err := range v1Failures {
			if _, exists := failures[endpointID]; !exists {
				failures[endpointID] = err
			}
			if errors.Is(err, errMessageTooLarge) {
				s.v1OversizeLog.Do(func() {
					ctrl.LoggerFrom(s.ctx).Error(err, "p2p-syncer: skipped oversized value for v1 peer during mixed rollout",
						"key", string(key), "endpoint", endpointID)
				})
			}
		}
	}
	return v2Failures
}

func (s *P2PSyncer) packAndEnqueueV2(key fwkdl.StateKey, values map[string][]byte, limit int, failures map[string]error) {
	entries := make([]*v2pb.EndpointValue, 0, len(values))
	for endpointID, data := range values {
		entries = append(entries, &v2pb.EndpointValue{EndpointId: endpointID, Payload: data})
	}
	req := &v2pb.SyncRequest{
		Body: &v2pb.SyncRequest_Snapshot{
			Snapshot: &v2pb.SnapshotBatch{
				StateKey: string(key),
				Values:   entries,
			},
		},
	}
	size := proto.Size(req)
	if size > limit {
		if len(values) > 1 {
			first := make(map[string][]byte, len(values)/2)
			second := make(map[string][]byte, len(values)-len(values)/2)
			for endpointID, data := range values {
				if len(first) < len(values)/2 {
					first[endpointID] = data
				} else {
					second[endpointID] = data
				}
			}
			s.packAndEnqueueV2(key, first, limit, failures)
			s.packAndEnqueueV2(key, second, limit, failures)
			return
		}
		err := fmt.Errorf("p2p-syncer: %w: %d bytes, limit %d", errMessageTooLarge, size, limit)
		for endpointID := range values {
			failures[endpointID] = err
		}
		return
	}
	s.enqueueV2(req, int64(size))
}

func (s *P2PSyncer) enqueueV2(req *v2pb.SyncRequest, size int64) {
	s.lastSend.Store(time.Now().UnixNano())
	for _, link := range *s.linkList.Load() {
		if link.protocol.Load() != linkProtocolV2 || link.v2Queue == nil {
			continue
		}
		if link.v2QueuedBytes.Add(size) > maxV2QueuedBytes {
			link.v2QueuedBytes.Add(-size)
			s.logQueueFull(link)
			continue
		}
		select {
		case link.v2Queue <- req:
		default:
			link.v2QueuedBytes.Add(-size)
			s.logQueueFull(link)
		}
	}
}

func (s *P2PSyncer) broadcastDelete(key fwkdl.StateKey, endpointID string) error {
	if s.protocolVersion != protocolVersionV2 {
		return s.broadcast(key, envelope{Deleted: []string{endpointID}})
	}
	req := &v2pb.SyncRequest{
		Body: &v2pb.SyncRequest_Snapshot{
			Snapshot: &v2pb.SnapshotBatch{
				StateKey: string(key),
				Deleted:  []string{endpointID},
			},
		},
	}
	s.enqueueV2(req, int64(proto.Size(req)))
	if s.hasV1Link() {
		return s.broadcast(key, envelope{Deleted: []string{endpointID}})
	}
	return nil
}

func (s *P2PSyncer) sendHeartbeat() {
	if s.protocolVersion != protocolVersionV2 {
		_ = s.broadcast(heartbeatKey, envelope{})
		return
	}
	req := &v2pb.SyncRequest{Body: &v2pb.SyncRequest_Heartbeat{Heartbeat: &v2pb.Heartbeat{}}}
	s.enqueueV2(req, int64(proto.Size(req)))
	if s.hasV1Link() {
		_ = s.broadcast(heartbeatKey, envelope{})
	}
}

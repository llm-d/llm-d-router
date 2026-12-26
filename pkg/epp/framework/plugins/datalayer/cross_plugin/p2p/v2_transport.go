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
	"sync/atomic"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/encoding"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/encoding/protowire"
	"google.golang.org/protobuf/proto"
	ctrl "sigs.k8s.io/controller-runtime"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/internal/v2pb"
)

const (
	protocolVersionV1 = "v1"
	protocolVersionV2 = "v2"

	// linkProtocolV1 and linkProtocolV2 also index P2PSyncer.lastSend; v1 is
	// the zero value so peerLink values default to v1.
	linkProtocolV1 int32 = 0
	linkProtocolV2 int32 = 1

	// v2FrameHeadroom reserves framing space above the maximum element payload
	// so one maximum-size element plus protobuf headers fits in one v2 frame.
	v2FrameHeadroom   = 64 << 10
	maxV2MessageBytes = max(maxMessageBytes, fwkdl.MaxSequencedElementBytes) + v2FrameHeadroom
	maxV2QueuedBytes  = 8 * maxV2MessageBytes
	minV2FrameBytes   = 1024
)

var (
	errV2Unsupported    = errors.New("peer does not support p2p-syncer v2")
	errHandshakeTimeout = errors.New("p2p-syncer: v2 handshake timed out")
	errMissingHelloAck  = errors.New("p2p-syncer: first v2 response must be hello_ack")
)

func init() {
	encoding.RegisterCodec(frameCodec{})
}

// preencodedProtoCodec sends pre-marshaled protobuf frames as-is while
// marshaling proto.Message requests and unmarshaling responses normally.
type preencodedProtoCodec struct{}

func (preencodedProtoCodec) Marshal(v any) ([]byte, error) {
	if raw, ok := v.([]byte); ok {
		return raw, nil
	}
	msg, ok := v.(proto.Message)
	if !ok {
		return nil, fmt.Errorf("p2p-syncer: cannot marshal %T", v)
	}
	return proto.Marshal(msg)
}

func (preencodedProtoCodec) Unmarshal(data []byte, v any) error {
	msg, ok := v.(proto.Message)
	if !ok {
		return fmt.Errorf("p2p-syncer: cannot unmarshal into %T", v)
	}
	return proto.Unmarshal(data, msg)
}

func (preencodedProtoCodec) Name() string { return "proto" }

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
	var (
		authID     peerIdentity
		verifyMTLS = s.tls != nil && s.tls.mtls
	)
	if verifyMTLS {
		var err error
		authID, err = peerIdentityFromStream(stream.Context(), s.tls)
		if err != nil {
			s.identityLog.Do(func() { ctrl.LoggerFrom(s.ctx).Error(err, "p2p-syncer: rejected unauthenticated v2 stream") })
			return status.Error(codes.Unauthenticated, err.Error())
		}
	}
	streamSeq := s.beginInboundStream()
	var trackedReplica string
	defer func() { s.endInboundStream(trackedReplica, streamSeq) }()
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
	if verifyMTLS {
		if err := s.tls.verifyEnvelope(authID, "", envelope{Replica: replicaID, Pod: podName}); err != nil {
			s.identityLog.Do(func() {
				ctrl.LoggerFrom(s.ctx).Error(err, "p2p-syncer: rejected v2 hello with mismatched identity",
					"authPod", authID.Pod, "authNamespace", authID.Namespace, "replica", replicaID, "pod", podName)
			})
			return status.Error(codes.PermissionDenied, err.Error())
		}
	}
	if replicaID == s.replicaID {
		return nil
	}
	if err := s.activateStreamPeer(replicaID, podName, streamSeq, time.Now()); err != nil {
		return err
	}
	trackedReplica = replicaID
	clientMaxFrame := clampV2ClientFrameBytes(hello.GetMaxFrameBytes())
	if err := stream.Send(&v2pb.SyncResponse{
		Body: &v2pb.SyncResponse_HelloAck{
			HelloAck: &v2pb.HelloAck{
				ReplicaId:     s.replicaID,
				PodName:       s.podName,
				MaxFrameBytes: uint32(maxV2MessageBytes),
				Capabilities:  []v2pb.Capability{v2pb.Capability_CAPABILITY_SNAPSHOTS, v2pb.Capability_CAPABILITY_SEQUENCED},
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
		case *v2pb.SyncRequest_Leaving:
			return s.applyLeavingV2(replicaID, streamSeq, time.Now())
		case *v2pb.SyncRequest_Heartbeat:
			if !s.applySnapshotV2(heartbeatKey, replicaID, podName, nil, nil, streamSeq, time.Now()) {
				return status.Error(codes.Aborted, "p2p-syncer: stream superseded")
			}
		case *v2pb.SyncRequest_Snapshot:
			snap := body.Snapshot
			if !s.applySnapshotV2(fwkdl.StateKey(snap.GetStateKey()), replicaID, podName, snap.GetValues(), snap.GetDeleted(), streamSeq, time.Now()) {
				return status.Error(codes.Aborted, "p2p-syncer: stream superseded")
			}
		case *v2pb.SyncRequest_Sequence:
			batch := body.Sequence
			active, repairs := s.applySequenceBatchV2(fwkdl.StateKey(batch.GetStateKey()), replicaID, podName, batch.GetPages(), streamSeq, time.Now())
			if !active {
				return status.Error(codes.Aborted, "p2p-syncer: stream superseded")
			}
			if len(repairs) > 0 {
				if err := sendRepairRequestsV2(stream, batch.GetStateKey(), repairs, clientMaxFrame); err != nil {
					return err
				}
			}
		}
	}
}

func (s *P2PSyncer) applyLeavingV2(replica string, streamSeq uint64, now time.Time) error {
	s.recvMu.Lock()
	defer s.recvMu.Unlock()
	// Keep the stream watermark until endInboundStream retires it. An older
	// stream may still be waiting to identify itself.
	if st := s.peerStreams[replica]; st == nil || st.active != streamSeq {
		return status.Error(codes.Aborted, "p2p-syncer: stream superseded")
	}
	delete(s.peers, replica)
	for key, byEndpoint := range s.received {
		for endpointID := range byEndpoint {
			if s.applyDeleteLocked(replica, byEndpoint, endpointID, now) {
				s.refreshAggregateLocked(key, endpointID)
			}
		}
	}
	return nil
}

func (s *P2PSyncer) applySnapshotV2(
	key fwkdl.StateKey,
	replica, pod string,
	values []*v2pb.EndpointValue,
	deleted []string,
	streamSeq uint64,
	now time.Time,
) bool {
	s.recvMu.Lock()
	defer s.recvMu.Unlock()
	accepted, active, _ := s.acceptPeerStreamLocked(linkProtocolV2, replica, pod, streamSeq, false, now)
	if !accepted || !active {
		return active
	}
	ks := s.specs[key]
	if ks == nil || (len(values) == 0 && len(deleted) == 0) {
		return true
	}
	byEndpoint := s.ensureReceivedLocked(key)
	var ids [16]string
	changed := ids[:0]
	for _, ev := range values {
		if s.applyValueLocked(linkProtocolV2, key, replica, ks, byEndpoint, ev.GetEndpointId(), ev.GetPayload(), now) {
			changed = append(changed, ev.GetEndpointId())
		}
	}
	changed = s.applyDeletesLocked(replica, byEndpoint, deleted, now, changed)
	s.evictOverLimitLocked(linkProtocolV2, key, byEndpoint)
	s.refreshAggregatesLocked(key, changed)
	return true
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
// replicaID, rejecting peers past maxPeers and superseded streams.
func (s *P2PSyncer) activateStreamPeer(replicaID, pod string, streamSeq uint64, now time.Time) error {
	s.recvMu.Lock()
	defer s.recvMu.Unlock()
	accepted, active, _ := s.acceptPeerStreamLocked(linkProtocolV2, replicaID, pod, streamSeq, true, now)
	if !active {
		return status.Error(codes.Aborted, "p2p-syncer: stream superseded")
	}
	if !accepted {
		return status.Errorf(codes.ResourceExhausted, "p2p-syncer: more than %d peer replicas", maxPeers)
	}
	return nil
}

func (s *P2PSyncer) runPeerStream(ctx context.Context, link *peerLink) error {
	if s.protocolVersion != protocolVersionV2 {
		return s.stream(ctx, link, link.ensureProtocol(linkProtocolV1))
	}
	err := s.streamV2(ctx, link)
	if !errors.Is(err, errV2Unsupported) {
		return err
	}
	if s.isLeaving() {
		return nil
	}
	link.v2FallbackLog.Do(func() {
		ctrl.LoggerFrom(s.ctx).Info("p2p-syncer: peer does not support v2, falling back to v1", "peer", link.id.String())
	})
	return s.stream(ctx, link, link.ensureProtocol(linkProtocolV1))
}

func (s *P2PSyncer) streamV2(ctx context.Context, link *peerLink) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	stream, err := v2pb.NewPeerSyncClient(link.conn).Sync(ctx,
		grpc.WaitForReady(true),
		grpc.ForceCodec(preencodedProtoCodec{}),
	)
	if err != nil {
		return classifyV2Error(err)
	}
	hello := &v2pb.SyncRequest{
		Body: &v2pb.SyncRequest_Hello{
			Hello: &v2pb.Hello{
				ReplicaId:     s.replicaID,
				PodName:       s.podName,
				MaxFrameBytes: uint32(maxV2MessageBytes),
				Capabilities:  []v2pb.Capability{v2pb.Capability_CAPABILITY_SNAPSHOTS, v2pb.Capability_CAPABILITY_SEQUENCED},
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
	repairs := newRepairTracker()
	var repairsEnabled atomic.Bool
	go func() {
		resp, recvErr := stream.Recv()
		first <- recvOutcome{resp: resp, err: recvErr}
		if recvErr != nil {
			return
		}
		for {
			resp, recvErr = stream.Recv()
			if recvErr != nil {
				ended <- recvErr
				return
			}
			if req := resp.GetRepair(); req != nil {
				if repairsEnabled.Load() {
					repairs.addBatch(s, req, time.Now())
				} else if s.metricsEnabled {
					recordRepairRequestOutcome("ignored", len(req.GetRanges()))
				}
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
	if ack == nil {
		return errMissingHelloAck
	}
	if !hasV2Capability(ack.GetCapabilities(), v2pb.Capability_CAPABILITY_SNAPSHOTS) {
		return errV2Unsupported
	}
	negotiated := int64(ack.GetMaxFrameBytes())
	if negotiated > 0 && negotiated < minV2FrameBytes {
		return errV2Unsupported
	}
	if negotiated == 0 || negotiated > maxV2MessageBytes {
		negotiated = maxV2MessageBytes
	}
	link.v2MaxFrame.Store(negotiated)
	// Switch from a prior v1 queue only after HelloAck succeeds, so a failed
	// probe against a v1-only peer keeps queued deletes intact.
	q := link.ensureProtocol(linkProtocolV2)
	capMode := v2CapSnapshot
	if hasV2Capability(ack.GetCapabilities(), v2pb.Capability_CAPABILITY_SEQUENCED) &&
		negotiated >= maxV2MessageBytes {
		capMode = v2CapSequenced
		link.repairs.Store(repairs)
		repairsEnabled.Store(true)
	}
	link.v2Cap.Store(capMode)
	defer func() {
		link.repairs.Store(nil)
		link.v2Cap.Store(v2CapUnknown)
		link.downSince.Store(time.Now().UnixNano())
	}()
	link.downSince.Store(0)
	ctrl.LoggerFrom(s.ctx).Info("p2p-syncer: peer link connected", "peer", link.id.String(), "protocol", protocolVersionV2)
	if err := s.syncLink(stream, link); err != nil {
		return err
	}
	// syncLink empties the queue, so the markers are queued after it.
	if capMode == v2CapSequenced && !s.isLeaving() {
		s.enqueueSequenceMarkersTo(link, q, int(negotiated))
	}
	sendQueued := func(frame queuedFrame) error {
		q.bytes.Add(-int64(len(frame.data)))
		if int64(len(frame.data)) > negotiated {
			return nil
		}
		return stream.SendMsg(frame.data)
	}
	var repairSlab []byte
	sendRepair := func() error {
		frame, nextSlab, hasMore, ok := repairs.nextFrame(s, int(negotiated), repairSlab, time.Now())
		repairSlab = nextSlab
		if hasMore {
			repairs.signal()
		}
		if !ok {
			return nil
		}
		if err := stream.SendMsg(frame); err != nil {
			return err
		}
		if s.metricsEnabled {
			seqRepairPagesSent.Inc()
		}
		return nil
	}
	liveSinceRepair := 0
	// Give Leaving priority even when the queue or a repair is ready.
	for !s.isLeaving() {
		if liveSinceRepair >= maxLiveFramesPerRepair {
			select {
			case <-ctx.Done():
				return ctx.Err()
			case err := <-ended:
				return fmt.Errorf("v2 stream ended: %w", err)
			case <-repairs.notify:
				liveSinceRepair = 0
				if err := sendRepair(); err != nil {
					return err
				}
				continue
			default:
				liveSinceRepair = 0
			}
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case err := <-ended:
			return fmt.Errorf("v2 stream ended: %w", err)
		case <-s.leaving:
			continue
		case frame := <-q.ch:
			liveSinceRepair++
			if err := sendQueued(frame); err != nil {
				return err
			}
		case <-repairs.notify:
			liveSinceRepair = 0
			if err := sendRepair(); err != nil {
				return err
			}
		}
	}
	// The stream's only writer bypasses the bounded data queue. Half-close
	// so peers that ignore Leaving also finish the RPC. Send alone does not
	// guarantee delivery before the serving context is canceled.
	if err := stream.Send(&v2pb.SyncRequest{Body: &v2pb.SyncRequest_Leaving{Leaving: &v2pb.Leaving{}}}); err != nil {
		return err
	}
	if err := stream.CloseSend(); err != nil {
		return err
	}
	if err := <-ended; !errors.Is(err, io.EOF) {
		return err
	}
	return nil
}

// linkProtocols inspects active link protocols and returns the minimum
// negotiated v2 frame limit. All v2 servers advertise maxV2MessageBytes;
// per-limit fan-out is needed only if distinct v2 limits are introduced.
func (s *P2PSyncer) linkProtocols() (hasV1, hasV2 bool, v2Limit int) {
	v2Limit = maxV2MessageBytes
	for _, link := range *s.linkList.Load() {
		q := link.queue.Load()
		if q == nil {
			continue
		}
		if q.protocol == linkProtocolV1 {
			hasV1 = true
			continue
		}
		if q.protocol == linkProtocolV2 {
			hasV2 = true
			if peerLimit := int(link.v2MaxFrame.Load()); peerLimit >= minV2FrameBytes && peerLimit < v2Limit {
				v2Limit = peerLimit
			}
		}
	}
	return hasV1, hasV2, v2Limit
}

// encodeValuesV2 encodes values as v2 frames under the negotiated v2 frame
// limit, and as v1 messages for mixed-rollout v1 peers. It also returns the
// failures that keep recordSent from marking an endpoint as sent: v2 failures
// when v2 or no peers exist, and combined failures when every connected peer
// uses v1. All v1 errors remain reported in failures.
func (s *P2PSyncer) encodeValuesV2(key fwkdl.StateKey, values map[string][]byte, failures map[string]error) (v2Frames, v1Msgs [][]byte, recordFailures map[string]error) {
	hasV1, hasV2, v2Limit := s.linkProtocols()
	return s.encodeSnapshotsV2(key, values, hasV1, hasV2, v2Limit, failures)
}

func (s *P2PSyncer) encodeSnapshotsV2(
	key fwkdl.StateKey,
	values map[string][]byte,
	hasV1, hasV2 bool,
	v2Limit int,
	failures map[string]error,
) (v2Frames, v1Msgs [][]byte, recordFailures map[string]error) {
	v2Failures := make(map[string]error)
	if hasV2 {
		_ = packAndEnqueueSnapshotsV2(key, values, v2Limit, v2Failures, func(frame []byte) error {
			v2Frames = append(v2Frames, frame)
			return nil
		})
	} else {
		validateV2Sizes(key, values, v2Limit, v2Failures)
	}
	for endpointID, err := range v2Failures {
		failures[endpointID] = err
	}
	if hasV1 {
		v1Failures := make(map[string]error)
		v1Values := filterV1Values(values, v2Failures, v1Failures)
		if len(v1Values) > 0 {
			_ = s.encodeValues(key, v1Values, v1Failures, func(msg []byte) error {
				v1Msgs = append(v1Msgs, msg)
				return nil
			})
		}
		for endpointID, err := range v1Failures {
			if _, exists := failures[endpointID]; !exists {
				if hasV2 {
					failures[endpointID] = &fwkdl.PartialPublishError{Err: err}
				} else {
					failures[endpointID] = err
				}
			}
			if errors.Is(err, errMessageTooLarge) {
				s.v1OversizeLog.Do(func() {
					ctrl.LoggerFrom(s.ctx).Error(err, "p2p-syncer: skipped oversized value for v1 peer during mixed rollout",
						"key", string(key), "endpoint", endpointID)
				})
			}
		}
		if !hasV2 {
			return v2Frames, v1Msgs, failures
		}
	}
	return v2Frames, v1Msgs, v2Failures
}

// filterV1Values drops entries already rejected for v2 or larger than
// maxMessageBytes before gob encoding, returning values unchanged when all fit.
func filterV1Values(values map[string][]byte, v2Failures, v1Failures map[string]error) map[string][]byte {
	skip := false
	for endpointID, data := range values {
		if _, failed := v2Failures[endpointID]; failed || len(data) > maxMessageBytes {
			skip = true
			break
		}
	}
	if !skip {
		return values
	}
	var filtered map[string][]byte
	for endpointID, data := range values {
		if _, failed := v2Failures[endpointID]; failed {
			continue
		}
		if len(data) > maxMessageBytes {
			v1Failures[endpointID] = fmt.Errorf("p2p-syncer: %w: %d bytes, limit %d", errMessageTooLarge, len(data), maxMessageBytes)
			continue
		}
		if filtered == nil {
			filtered = make(map[string][]byte, len(values)-1)
		}
		filtered[endpointID] = data
	}
	return filtered
}

func v2SnapshotBaseSize(stateKey string) int {
	if len(stateKey) == 0 {
		return 0
	}
	return protowire.SizeTag(1) + protowire.SizeBytes(len(stateKey))
}

func v2SnapshotFrameSize(snapshotSize int) int {
	return protowire.SizeTag(2) + protowire.SizeBytes(snapshotSize)
}

func v2EndpointEntrySize(ev *v2pb.EndpointValue) int {
	return protowire.SizeTag(2) + protowire.SizeBytes(proto.Size(ev))
}

func validateV2Sizes(key fwkdl.StateKey, values map[string][]byte, limit int, failures map[string]error) {
	baseSize := v2SnapshotBaseSize(string(key))
	var ev v2pb.EndpointValue
	for endpointID, data := range values {
		ev.EndpointId = endpointID
		ev.Payload = data
		if singleSize := v2SnapshotFrameSize(baseSize + v2EndpointEntrySize(&ev)); singleSize > limit {
			failures[endpointID] = fmt.Errorf("p2p-syncer: %w: %d bytes, limit %d", errMessageTooLarge, singleSize, limit)
		}
	}
}

func packAndEnqueueSnapshotsV2(key fwkdl.StateKey, values map[string][]byte, limit int, failures map[string]error, enqueue func([]byte) error) error {
	stateKey := string(key)
	baseSize := v2SnapshotBaseSize(stateKey)
	snapshotSize := baseSize
	entries := make([]v2pb.EndpointValue, len(values))
	batch := make([]*v2pb.EndpointValue, 0, len(values))

	flush := func() error {
		if len(batch) == 0 {
			return nil
		}
		req := &v2pb.SyncRequest{
			Body: &v2pb.SyncRequest_Snapshot{
				Snapshot: &v2pb.SnapshotBatch{
					StateKey: stateKey,
					Values:   batch,
				},
			},
		}
		frame, err := proto.Marshal(req)
		if err != nil {
			err = fmt.Errorf("p2p-syncer: encode v2 message: %w", err)
			for _, ev := range batch {
				failures[ev.EndpointId] = err
			}
		} else if err := enqueue(frame); err != nil {
			return err
		}
		batch = batch[:0]
		snapshotSize = baseSize
		return nil
	}

	i := 0
	for endpointID, data := range values {
		ev := &entries[i]
		i++
		ev.EndpointId = endpointID
		ev.Payload = data
		entrySize := v2EndpointEntrySize(ev)
		if singleSize := v2SnapshotFrameSize(baseSize + entrySize); singleSize > limit {
			failures[endpointID] = fmt.Errorf("p2p-syncer: %w: %d bytes, limit %d", errMessageTooLarge, singleSize, limit)
			continue
		}
		if len(batch) > 0 && v2SnapshotFrameSize(snapshotSize+entrySize) > limit {
			if err := flush(); err != nil {
				return err
			}
		}
		batch = append(batch, ev)
		snapshotSize += entrySize
	}
	return flush()
}

func (s *P2PSyncer) marshalAndEnqueueV2(req *v2pb.SyncRequest) error {
	frame, err := proto.Marshal(req)
	if err != nil {
		return fmt.Errorf("p2p-syncer: encode v2 message: %w", err)
	}
	s.enqueueV2(frame)
	return nil
}

func (s *P2PSyncer) enqueueV2(frame []byte) {
	s.enqueueProtocol(linkProtocolV2, maxV2QueuedBytes, queuedFrame{data: frame})
}

// broadcastDelete queues messages that remove endpointIDs for every peer link,
// split like values at the message limit of each protocol.
func (s *P2PSyncer) broadcastDelete(key fwkdl.StateKey, endpointIDs ...string) error {
	if s.protocolVersion != protocolVersionV2 {
		return s.broadcastDeleteV1(key, endpointIDs...)
	}
	hasV1, hasV2, v2Limit := s.linkProtocols()
	if hasV2 {
		req := &v2pb.SyncRequest{
			Body: &v2pb.SyncRequest_Snapshot{
				Snapshot: &v2pb.SnapshotBatch{
					StateKey: string(key),
					Deleted:  endpointIDs,
				},
			},
		}
		if half := len(endpointIDs) / 2; half > 0 && proto.Size(req) > v2Limit {
			return errors.Join(s.broadcastDelete(key, endpointIDs[:half]...), s.broadcastDelete(key, endpointIDs[half:]...))
		}
		frame, err := proto.Marshal(req)
		if err != nil {
			return fmt.Errorf("p2p-syncer: encode v2 message: %w", err)
		}
		s.enqueueDelete(linkProtocolV2, frame)
	}
	if hasV1 {
		return s.broadcastDeleteV1(key, endpointIDs...)
	}
	return nil
}

func (s *P2PSyncer) sendHeartbeat() {
	s.sendHeartbeats(true, true)
}

func (s *P2PSyncer) sendHeartbeatsDue(now time.Time) {
	dueV1 := now.Sub(time.Unix(0, s.lastSend[linkProtocolV1].Load())) >= s.refreshInterval
	if s.protocolVersion != protocolVersionV2 {
		if dueV1 {
			_ = s.broadcast(heartbeatKey, envelope{})
		}
		return
	}
	dueV2 := now.Sub(time.Unix(0, s.lastSend[linkProtocolV2].Load())) >= s.refreshInterval
	if dueV1 || dueV2 {
		s.sendHeartbeats(dueV1, dueV2)
	}
}

func (s *P2PSyncer) sendHeartbeats(sendV1, sendV2 bool) {
	if s.protocolVersion != protocolVersionV2 {
		if sendV1 {
			_ = s.broadcast(heartbeatKey, envelope{})
		}
		return
	}
	hasV1, hasV2, _ := s.linkProtocols()
	if sendV2 && hasV2 {
		_ = s.marshalAndEnqueueV2(&v2pb.SyncRequest{Body: &v2pb.SyncRequest_Heartbeat{Heartbeat: &v2pb.Heartbeat{}}})
	}
	if sendV1 && hasV1 {
		_ = s.broadcast(heartbeatKey, envelope{})
	}
}

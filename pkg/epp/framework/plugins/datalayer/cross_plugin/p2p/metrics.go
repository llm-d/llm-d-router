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

	"github.com/prometheus/client_golang/prometheus"
	"google.golang.org/grpc"
	compbasemetrics "k8s.io/component-base/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
)

// Values of the drops reason label. The sequence reasons are the fields of
// sequencedLimits.
const (
	dropQueueFull      = "queue_full"
	dropMaxPeers       = "max_peers"
	dropEndpointLimit  = "endpoint_limit"
	dropSequenceWindow = "sequence_window_limit"
	dropSequencePeer   = "sequence_peer_limit"
	dropSequenceTotal  = "sequence_total_limit"
)

// protocolLabels is indexed by linkProtocolV1 and linkProtocolV2.
var protocolLabels = [...]string{linkProtocolV1: protocolVersionV1, linkProtocolV2: protocolVersionV2}

// No series carries a peer label: pod names change on every rollout.
var (
	sentMessages  = newCounter("p2p_syncer_sent_messages_total", "Messages sent to peers.", "protocol")
	sentBytes     = newCounter("p2p_syncer_sent_bytes_total", "Bytes of the messages sent to peers.", "protocol")
	drops         = newCounter("p2p_syncer_drops_total", "Messages, received endpoints and received sequenced windows dropped at a limit, by reason.", "protocol", "reason")
	resends       = newCounter("p2p_syncer_resends_total", "Resends of the published state to a peer whose link connected.", "protocol")
	linkCollector = &peerLinkCollector{
		linksDesc:     newGaugeDesc("p2p_syncer_peer_links", "Links to discovered peers, by whether their stream is open.", "state"),
		maxQueuedDesc: newGaugeDesc("p2p_syncer_max_peer_queued_bytes", "Largest number of bytes queued for any single peer."),
	}
)

func newCounter(name, help string, labels ...string) *prometheus.CounterVec {
	return prometheus.NewCounterVec(prometheus.CounterOpts{
		Subsystem: metricsutil.LLMDRouterEndpointPickerSubsystem,
		Name:      name,
		Help:      metricsutil.HelpMsgWithStability(help, compbasemetrics.ALPHA),
	}, labels)
}

func newGaugeDesc(name, help string, labels ...string) *prometheus.Desc {
	return prometheus.NewDesc(
		prometheus.BuildFQName("", metricsutil.LLMDRouterEndpointPickerSubsystem, name),
		metricsutil.HelpMsgWithStability(help, compbasemetrics.ALPHA), labels, nil)
}

// createSeries starts every counter at zero, so that rate and increase see its
// first count.
func createSeries() {
	for _, protocol := range protocolLabels {
		sentMessages.WithLabelValues(protocol)
		sentBytes.WithLabelValues(protocol)
		resends.WithLabelValues(protocol)
		drops.WithLabelValues(protocol, dropQueueFull)
		drops.WithLabelValues(protocol, dropMaxPeers)
		drops.WithLabelValues(protocol, dropEndpointLimit)
	}
	for _, reason := range []string{dropSequenceWindow, dropSequencePeer, dropSequenceTotal} {
		drops.WithLabelValues(protocolVersionV2, reason)
	}
}

func (s *P2PSyncer) countDrops(protocol int32, reason string, n int) {
	if s.metricsEnabled {
		drops.WithLabelValues(protocolLabels[protocol], reason).Add(float64(n))
	}
}

// countSends intercepts the streams of peer links, so one place counts the
// resend on connect, queued frames and repair pages.
func (s *P2PSyncer) countSends(ctx context.Context, desc *grpc.StreamDesc, cc *grpc.ClientConn, method string, streamer grpc.Streamer, opts ...grpc.CallOption) (grpc.ClientStream, error) {
	stream, err := streamer(ctx, desc, cc, method, opts...)
	if err != nil || !s.metricsEnabled {
		return stream, err
	}
	protocol := protocolVersionV2
	if method == publishMethod {
		protocol = protocolVersionV1
	}
	return &countedStream{
		ClientStream: stream,
		messages:     sentMessages.WithLabelValues(protocol),
		bytes:        sentBytes.WithLabelValues(protocol),
	}, nil
}

type countedStream struct {
	grpc.ClientStream
	messages, bytes prometheus.Counter
}

// SendMsg does not count the v2 Hello and Leaving, the only messages sent
// unencoded.
func (s *countedStream) SendMsg(m any) error {
	err := s.ClientStream.SendMsg(m)
	if msg, ok := m.([]byte); ok && err == nil {
		s.messages.Inc()
		s.bytes.Add(float64(len(msg)))
	}
	return err
}

type peerLinkCollector struct {
	linksDesc, maxQueuedDesc *prometheus.Desc
}

func (c *peerLinkCollector) Describe(ch chan<- *prometheus.Desc) {
	ch <- c.linksDesc
	ch <- c.maxQueuedDesc
}

func (c *peerLinkCollector) Collect(ch chan<- prometheus.Metric) {
	connected, disconnected, maxQueued := 0, 0, int64(0)
	for _, s := range seqStateCollector.live() {
		for _, link := range *s.linkList.Load() {
			if link.downSince.Load() == 0 {
				connected++
			} else {
				disconnected++
			}
			if q := link.queue.Load(); q != nil {
				maxQueued = max(maxQueued, q.bytes.Load())
			}
		}
	}
	ch <- prometheus.MustNewConstMetric(c.linksDesc, prometheus.GaugeValue, float64(connected), "connected")
	ch <- prometheus.MustNewConstMetric(c.linksDesc, prometheus.GaugeValue, float64(disconnected), "disconnected")
	ch <- prometheus.MustNewConstMetric(c.maxQueuedDesc, prometheus.GaugeValue, float64(maxQueued))
}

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
	drops         = newCounter("p2p_syncer_drops_total", "Messages, endpoints, snapshot values, sequence pages and sequenced windows dropped at a limit, by reason.", "protocol", "reason")
	resends       = newCounter("p2p_syncer_resends_total", "Attempts to resend the published state to a peer whose link connected.", "protocol")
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

// dropCounters holds the drops counters of each protocol by reason.
type dropCounters [len(protocolLabels)]map[string]prometheus.Counter

// createSeries creates every counter, so that rate and increase see its first
// count, and returns the drops counters.
func createSeries() dropCounters {
	reasons := [...][]string{
		linkProtocolV1: {dropQueueFull, dropMaxPeers, dropEndpointLimit},
		linkProtocolV2: {dropQueueFull, dropMaxPeers, dropEndpointLimit, dropSequenceWindow, dropSequencePeer, dropSequenceTotal},
	}
	var counters dropCounters
	for i, protocol := range protocolLabels {
		sentMessages.WithLabelValues(protocol)
		sentBytes.WithLabelValues(protocol)
		resends.WithLabelValues(protocol)
		counters[i] = map[string]prometheus.Counter{}
		for _, reason := range reasons[i] {
			counters[i][reason] = drops.WithLabelValues(protocol, reason)
		}
	}
	return counters
}

// countDrops runs under recvMu for received data, so it uses the counters that
// createSeries looked up. There are none without a registry.
func (s *P2PSyncer) countDrops(protocol int32, reason string, n int) {
	if counter := s.dropCounters[protocol][reason]; counter != nil {
		counter.Add(float64(n))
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
		s.outbound.mu.Lock()
		for _, link := range *s.linkList.Load() {
			if link.downSince.Load() == 0 {
				connected++
			} else {
				disconnected++
			}
			if q := link.queue.Load(); q != nil {
				queued := q.bytes.Load() + q.deleteBytes
				// A retained batch already includes its scheduled fragment.
				if job := q.inFlight; job != nil && job.isDelete {
					if slot, ok := q.index[job.key()]; ok && q.at(slot) == job {
						queued -= q.grantBytes
					}
				}
				maxQueued = max(maxQueued, queued)
			}
		}
		s.outbound.mu.Unlock()
	}
	ch <- prometheus.MustNewConstMetric(c.linksDesc, prometheus.GaugeValue, float64(connected), "connected")
	ch <- prometheus.MustNewConstMetric(c.linksDesc, prometheus.GaugeValue, float64(disconnected), "disconnected")
	ch <- prometheus.MustNewConstMetric(c.maxQueuedDesc, prometheus.GaugeValue, float64(maxQueued))
}

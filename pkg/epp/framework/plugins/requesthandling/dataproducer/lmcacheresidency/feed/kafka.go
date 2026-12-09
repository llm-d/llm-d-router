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

package feed

import (
	"context"
	"encoding/json"
	"fmt"
	"sync/atomic"
	"time"

	"github.com/go-logr/logr"
	"github.com/twmb/franz-go/pkg/kgo"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/coord"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/index"
)

// record is one Kafka message as KafkaCacheEventSink in LMCache writes it:
// CacheEventsRequest with one batch, keyed by instance_id so one
// server's batches stay on one partition, in order.
type record struct {
	Batches []coord.EventBatch `json:"batches"`
}

// KafkaConsumer reads the cache-event topic into the index. Each EPP replica
// is its own consumer group; it starts at the end of the topic because the
// snapshot it loaded first holds everything before.
type KafkaConsumer struct {
	ix  *index.Index
	log logr.Logger
	cl  *kgo.Client

	records  atomic.Int64
	batches  atomic.Int64
	bad      atomic.Int64
	results  [5]atomic.Int64 // by index.ApplyResult
	lastRecv atomic.Int64
}

// KafkaConfig is the consumer configuration.
type KafkaConfig struct {
	BootstrapServers []string
	Topic            string
	// Group is the consumer group; empty means a direct (group-less) consumer.
	Group string
}

// NewKafkaConsumer connects to the brokers. It does not read until Run.
func NewKafkaConsumer(cfg KafkaConfig, ix *index.Index, log logr.Logger) (*KafkaConsumer, error) {
	opts := []kgo.Opt{
		kgo.SeedBrokers(cfg.BootstrapServers...),
		kgo.ConsumeTopics(cfg.Topic),
		kgo.ConsumeResetOffset(kgo.NewOffset().AtEnd()),
		kgo.DisableAutoCommit(),
	}
	if cfg.Group != "" {
		opts = append(opts, kgo.ConsumerGroup(cfg.Group))
	}
	cl, err := kgo.NewClient(opts...)
	if err != nil {
		return nil, fmt.Errorf("kafka client: %w", err)
	}
	return &KafkaConsumer{ix: ix, log: log, cl: cl}, nil
}

// Run polls until ctx ends.
func (k *KafkaConsumer) Run(ctx context.Context) {
	defer k.cl.Close()
	for {
		fetches := k.cl.PollFetches(ctx)
		if fetches.IsClientClosed() || ctx.Err() != nil {
			return
		}
		fetches.EachError(func(t string, p int32, err error) {
			k.log.V(logging.DEBUG).Info("kafka fetch error", "topic", t, "partition", p, "err", err.Error())
		})
		fetches.EachRecord(func(r *kgo.Record) {
			k.handle(r.Value)
		})
	}
}

// handle decodes one record value and applies its batches.
func (k *KafkaConsumer) handle(value []byte) {
	k.records.Add(1)
	k.lastRecv.Store(time.Now().UnixNano())
	var rec record
	if err := json.Unmarshal(value, &rec); err != nil {
		k.bad.Add(1)
		k.log.V(logging.DEBUG).Info("kafka record is not a CacheEventsRequest", "err", err.Error())
		return
	}
	for _, b := range rec.Batches {
		k.batches.Add(1)
		res := k.ix.ApplyBatch(b)
		k.results[res].Add(1)
	}
}

// Counters returns records, batches, undecodable records and the apply
// results by index.ApplyResult.
func (k *KafkaConsumer) Counters() (records, batches, bad int64, results [5]int64) {
	for i := range k.results {
		results[i] = k.results[i].Load()
	}
	return k.records.Load(), k.batches.Load(), k.bad.Load(), results
}

// LastReceived is the time of the last record, zero if none.
func (k *KafkaConsumer) LastReceived() time.Time {
	n := k.lastRecv.Load()
	if n == 0 {
		return time.Time{}
	}
	return time.Unix(0, n)
}

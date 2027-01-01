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

// Command kvevents-replay feeds a KV-event recording through a kvevents pool
// and prints the kvevents and KV-block index counters the replay moved.
//
//	kvevents-replay [--config FILE] RECORDING
//
// RECORDING is a file written through kvEventsConfig.eventRecordingPath.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
	"sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/log/zap"

	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
	"github.com/llm-d/llm-d-router/pkg/kvevents/engineadapter"
)

const usage = "usage: kvevents-replay [--config FILE] RECORDING"

func main() {
	log.SetLogger(zap.New())
	if err := run(context.Background(), os.Args[1:], os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// replayConfig holds the precise-prefix-cache-producer parameters that decide
// how events are indexed, under the keys the EPP reads. Value fields keep
// their defaults when the file sets a key to null.
type replayConfig struct {
	TokenProcessorConfig kvblock.TokenProcessorConfig `json:"tokenProcessorConfig"`
	IndexerConfig        kvcache.Config               `json:"indexerConfig"`
	KVEventsConfig       kvevents.Config              `json:"kvEventsConfig"`
}

func run(ctx context.Context, args []string, out io.Writer) error {
	flags := flag.NewFlagSet("kvevents-replay", flag.ContinueOnError)
	flags.SetOutput(io.Discard)
	configPath := flags.String("config", "",
		"JSON file with the precise-prefix-cache-producer's tokenProcessorConfig, indexerConfig and kvEventsConfig; "+
			"keys it leaves out keep the producer's defaults")
	if err := flags.Parse(args); err != nil {
		return fmt.Errorf("%w\n%s", err, usage)
	}
	if flags.NArg() != 1 {
		return errors.New(usage)
	}
	recording := flags.Arg(0)
	if _, err := os.Stat(recording); err != nil {
		return err
	}

	cfg, err := loadConfig(*configPath)
	if err != nil {
		return err
	}
	tokenProcessor, err := kvblock.NewChunkedTokenDatabase(&cfg.TokenProcessorConfig)
	if err != nil {
		return err
	}
	index, err := kvblock.NewIndex(ctx, cfg.IndexerConfig.KVBlockIndexConfig)
	if err != nil {
		return err
	}
	engineAdapter, err := engineadapter.NewAdapter(cfg.KVEventsConfig.EngineType)
	if err != nil {
		return err
	}
	adapter := &countingAdapter{EngineAdapter: engineAdapter}
	pool, err := kvevents.NewPool(&cfg.KVEventsConfig, index, tokenProcessor, adapter)
	if err != nil {
		return err
	}

	pool.Start(ctx)
	start := time.Now()
	replayErr := pool.ReplayFile(recording)
	// Shutdown returns once the workers have processed every queued message.
	pool.Shutdown(ctx)
	elapsed := time.Since(start)

	// The records before a partial final record were processed, so the
	// report is written before the replay error is returned.
	var report bytes.Buffer
	fmt.Fprintf(&report, "processed %d messages in %s\n", adapter.processed.Load(), elapsed)
	adapter.writeSequenceBreaks(&report)
	if err := writeCounters(&report); err != nil {
		return err
	}
	if _, err := report.WriteTo(out); err != nil {
		return fmt.Errorf("write report: %w", err)
	}
	if replayErr != nil {
		return fmt.Errorf("replay %s: %w", recording, replayErr)
	}
	return nil
}

// loadConfig decodes path over the producer's defaults. The replay records
// nothing, so a recording path carried over from a capture configuration is
// dropped.
func loadConfig(path string) (*replayConfig, error) {
	indexerConfig, err := kvcache.NewDefaultConfig()
	if err != nil {
		return nil, err
	}
	// The token processor config starts zero, as in the producer, so
	// NewChunkedTokenDatabase still promotes a deprecated blockSize.
	cfg := &replayConfig{
		IndexerConfig:  *indexerConfig,
		KVEventsConfig: *kvevents.DefaultConfig(),
	}
	if path != "" {
		data, err := os.ReadFile(path) //#nosec G304 -- operator-provided config file
		if err != nil {
			return nil, err
		}
		decoder := json.NewDecoder(bytes.NewReader(data))
		decoder.DisallowUnknownFields()
		if err := decoder.Decode(cfg); err != nil {
			return nil, fmt.Errorf("failed to parse %s: %w", path, err)
		}
	}
	cfg.KVEventsConfig.EventRecordingPath = ""
	// The producer sizes the sliding-window index like the prefix index.
	if kc := &cfg.KVEventsConfig; kc.IndexSlidingWindowGroups && kc.WindowIndexConfig == nil &&
		cfg.IndexerConfig.KVBlockIndexConfig != nil {
		kc.WindowIndexConfig = cfg.IndexerConfig.KVBlockIndexConfig.InMemoryConfig
	}
	return cfg, nil
}

// countingAdapter counts the messages the pool decodes and the breaks in each
// publisher's sequence.
type countingAdapter struct {
	kvevents.EngineAdapter
	processed atomic.Int64

	mu        sync.Mutex
	sequences map[publisher]*sequenceBreaks
}

type publisher struct{ topic, sourceEndpoint string }

// sequenceBreaks counts where a live subscriber can clear the pod's blocks,
// which the recording does not hold.
type sequenceBreaks struct {
	last         uint64
	resets, gaps int
}

func (a *countingAdapter) ParseMessage(msg *kvevents.RawMessage) (string, string, kvevents.EventBatch, error) {
	a.processed.Add(1)
	a.trackSequence(msg)
	return a.EngineAdapter.ParseMessage(msg)
}

// trackSequence skips sequence 0, which the batches of a snapshot and an
// engine's first event share. The next sequence shows whether there was a break.
// It also skips messages without a source, because the subscriber on the global
// socket never clears a pod.
func (a *countingAdapter) trackSequence(msg *kvevents.RawMessage) {
	if msg.Sequence == 0 || msg.SourceEndpoint == "" {
		return
	}
	key := publisher{topic: msg.Topic, sourceEndpoint: msg.SourceEndpoint}
	a.mu.Lock()
	defer a.mu.Unlock()
	breaks, seen := a.sequences[key]
	if !seen {
		if a.sequences == nil {
			a.sequences = make(map[publisher]*sequenceBreaks)
		}
		a.sequences[key] = &sequenceBreaks{last: msg.Sequence}
		return
	}
	switch {
	case msg.Sequence <= breaks.last:
		breaks.resets++
	case msg.Sequence > breaks.last+1:
		breaks.gaps++
	}
	breaks.last = msg.Sequence
}

// writeSequenceBreaks prints one line for each publisher whose sequence went
// backwards or skipped ahead, sorted by topic and source.
func (a *countingAdapter) writeSequenceBreaks(out io.Writer) {
	a.mu.Lock()
	defer a.mu.Unlock()
	var lines []string
	for key, breaks := range a.sequences {
		if breaks.resets == 0 && breaks.gaps == 0 {
			continue
		}
		lines = append(lines, fmt.Sprintf("sequence breaks{topic=%q,source=%q} resets=%d gaps=%d\n",
			key.topic, key.sourceEndpoint, breaks.resets, breaks.gaps))
	}
	slices.Sort(lines)
	for _, line := range lines {
		fmt.Fprint(out, line)
	}
}

// writeCounters prints each nonzero kvevents and KV-block index counter as
// name{labels} value, sorted by name and labels.
func writeCounters(out io.Writer) error {
	registry := prometheus.NewRegistry()
	registry.MustRegister(metrics.Collectors()...)
	families, err := registry.Gather()
	if err != nil {
		return err
	}
	for _, family := range families {
		if family.GetType() != dto.MetricType_COUNTER {
			continue
		}
		for _, metric := range family.GetMetric() {
			value := metric.GetCounter().GetValue()
			if value == 0 {
				continue
			}
			fmt.Fprintf(out, "%s%s %s\n", family.GetName(), formatLabels(metric.GetLabel()),
				strconv.FormatFloat(value, 'f', -1, 64))
		}
	}
	return nil
}

func formatLabels(pairs []*dto.LabelPair) string {
	if len(pairs) == 0 {
		return ""
	}
	labels := make([]string, len(pairs))
	for i, pair := range pairs {
		labels[i] = fmt.Sprintf("%s=%q", pair.GetName(), pair.GetValue())
	}
	return "{" + strings.Join(labels, ",") + "}"
}

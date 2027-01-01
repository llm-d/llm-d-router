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

package engine

import (
	"fmt"
	"testing"
	"time"

	"github.com/go-logr/logr"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	extractormetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
)

// BenchmarkDefaultScheduling follows the configured defaults, including the
// attribute scorers that replaced the legacy queue and cache scorers.
func BenchmarkDefaultScheduling(b *testing.B) {
	ctx := b.Context()
	loaded, err := LoadRawConfig(ctx, &Config{})
	if err != nil {
		b.Fatal(err)
	}
	const refresh = 50 * time.Millisecond
	dl := datalayer.NewRuntime(refresh)
	ds := datastore.NewDatastore(ctx, dl)
	cfg, _, _, err := InstantiateConfig(ctx, loaded.RawConfig, ds, dl, refresh, nil, nil)
	if err != nil {
		b.Fatal(err)
	}
	if err := dl.Configure(cfg.DataConfig, logr.Discard()); err != nil {
		b.Fatal(err)
	}
	scheduler := scheduling.NewSchedulerWithConfig(cfg.SchedulerConfig)
	req := &fwksched.InferenceRequest{RequestID: "benchmark", TargetModel: "model"}
	for _, n := range []int{8, 32, 100, 256} {
		b.Run(fmt.Sprintf("workers=%d", n), func(b *testing.B) {
			// Freeze a fresh scrape so the detector cannot start filtering stale
			// samples in the middle of a run.
			stamp := time.Now().Add(time.Hour)
			endpoints := make([]fwksched.Endpoint, n)
			for i := range endpoints {
				queue, kv := i%4, float64(i%75)/100
				m := &fwkdl.Metrics{WaitingQueueSize: queue, KVCacheUsagePercent: kv, UpdateTime: stamp}
				samples := fwkdl.NewScalarSampleUpdate(nil, "vllm", stamp, 0)
				samples.Observe(fwkdl.ScalarFieldWaitingQueueSize, float64(queue))
				samples.Observe(fwkdl.ScalarFieldKVCacheUsagePercent, kv)
				m.ScalarSamples = samples.Result()
				attrs := fwkdl.NewAttributes()
				attrs.Put(attrmetrics.ScalarMetricDataKey(extractormetrics.WaitingQueueSizeKey), attrmetrics.ScalarMetricValue(queue))
				attrs.Put(attrmetrics.ScalarMetricDataKey(extractormetrics.KVCacheUsagePercentKey), attrmetrics.ScalarMetricValue(kv))
				attrs.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(16-i%17, 16, 64))
				endpoints[i] = fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: fwkdl.ID{Name: fmt.Sprintf("worker-%d", i)}}, m, attrs)
			}
			result, err := scheduler.Schedule(ctx, req, endpoints)
			if err != nil {
				b.Fatal(err)
			}
			scores := result.ProfileResults[result.PrimaryProfileName].ScoredCandidates
			if len(scores) != n || scores[0].Score != 7 {
				b.Fatal("expected full queue, cache and prefix credit for worker 0")
			}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := scheduler.Schedule(ctx, req, endpoints); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

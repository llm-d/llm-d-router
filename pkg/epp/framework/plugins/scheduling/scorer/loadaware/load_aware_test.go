/*
Copyright 2025 The llm-d Authors.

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

package loadaware_test

import (
	"context"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/go-logr/logr/funcr"
	"github.com/google/go-cmp/cmp"
	k8stypes "k8s.io/apimachinery/pkg/types" // Import config for thresholds
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/loadaware"
	"github.com/llm-d/llm-d-router/test/utils"
)

// scraped returns m as a scrape that reported WaitingQueueSize writes it.
func scraped(m fwkdl.Metrics) *fwkdl.Metrics {
	m.UpdateTime = time.Now()
	samples := fwkdl.NewScalarSampleUpdate(nil, "vllm", m.UpdateTime, 0)
	samples.Observe(fwkdl.ScalarFieldWaitingQueueSize, float64(m.WaitingQueueSize))
	m.ScalarSamples = samples.Result()
	return &m
}

// scrapedWithoutQueue returns prev after a later scrape that reported running
// requests but no waiting queue.
func scrapedWithoutQueue(prev *fwkdl.Metrics) *fwkdl.Metrics {
	m := prev.Clone()
	m.UpdateTime = time.Now().Add(time.Second)
	samples := fwkdl.NewScalarSampleUpdate(m.ScalarSamples, "vllm", m.UpdateTime, 0)
	samples.Observe(fwkdl.ScalarFieldRunningRequestsSize, 12)
	m.ScalarSamples = samples.Result()
	return m
}

func TestLoadBasedScorer(t *testing.T) {
	endpointA := scheduling.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod-a"}},
		scraped(fwkdl.Metrics{
			WaitingQueueSize: 2,
		}),
		nil,
	)
	endpointB := scheduling.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod-b"}},
		scraped(fwkdl.Metrics{
			WaitingQueueSize: 0,
		}),
		nil,
	)
	endpointC := scheduling.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod-c"}},
		scraped(fwkdl.Metrics{
			WaitingQueueSize: 15,
		}),
		nil,
	)

	tests := []struct {
		name       string
		scorer     scheduling.Scorer
		req        *scheduling.InferenceRequest
		input      []scheduling.Endpoint
		wantScores map[scheduling.Endpoint]float64
	}{
		{
			name:   "load based scorer",
			scorer: loadaware.NewLoadAware(utils.NewTestContext(t), 10),
			req: &scheduling.InferenceRequest{
				TargetModel: "critical",
			},
			input: []scheduling.Endpoint{
				endpointA, endpointB, endpointC,
			},
			wantScores: map[scheduling.Endpoint]float64{
				endpointA: 0.4,
				endpointB: 0.5,
				endpointC: 0,
			},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			got := test.scorer.Score(context.Background(), nil, test.input)

			if diff := cmp.Diff(test.wantScores, got); diff != "" {
				t.Errorf("Unexpected output (-want +got): %v", diff)
			}
		})
	}
}

func TestNewLoadAwareLogsInvalidThreshold(t *testing.T) {
	var lines []string
	logger := funcr.New(func(_, args string) { lines = append(lines, args) }, funcr.Options{Verbosity: logutil.DEFAULT})
	ctx := log.IntoContext(context.Background(), logger)

	loadaware.NewLoadAware(ctx, -5)

	if len(lines) != 1 || !strings.Contains(lines[0], "queueThreshold -5 should be positive") {
		t.Errorf("expected one log line reporting the configured threshold -5, got %q", lines)
	}
}

func TestLoadBasedScorerOmitsNeverScraped(t *testing.T) {
	busy := scheduling.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod-busy"}},
		scraped(fwkdl.Metrics{WaitingQueueSize: 2}),
		nil,
	)
	idle := scheduling.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod-idle"}},
		scraped(fwkdl.Metrics{WaitingQueueSize: 0}),
		nil,
	)
	neverScraped := scheduling.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod-never-scraped"}},
		&fwkdl.Metrics{},
		nil,
	)

	scorer := loadaware.NewLoadAware(utils.NewTestContext(t), 10)
	got := scorer.Score(context.Background(), nil, []scheduling.Endpoint{busy, idle, neverScraped})

	want := map[scheduling.Endpoint]float64{
		busy: 0.4,
		idle: 0.5,
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Unexpected output (-want +got): %v", diff)
	}
}

func TestLoadBasedScorerNeedsReportedQueue(t *testing.T) {
	tests := []struct {
		name      string
		metrics   *fwkdl.Metrics
		wantScore float64
		wantSkip  bool
	}{
		{name: "queue never reported", metrics: scrapedWithoutQueue(&fwkdl.Metrics{}), wantSkip: true},
		{name: "queue missing from the latest scrape", metrics: scrapedWithoutQueue(scraped(fwkdl.Metrics{WaitingQueueSize: 32})), wantSkip: true},
		{name: "empty queue reported", metrics: scraped(fwkdl.Metrics{WaitingQueueSize: 0}), wantScore: 0.5},
		{name: "queued requests reported", metrics: scraped(fwkdl.Metrics{WaitingQueueSize: 32}), wantScore: 0.375},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			endpoint := scheduling.NewEndpoint(
				&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod"}}, tt.metrics, nil)
			scorer := loadaware.NewLoadAware(utils.NewTestContext(t), loadaware.QueueThresholdDefault)

			got := scorer.Score(context.Background(), nil, []scheduling.Endpoint{endpoint})

			score, scored := got[endpoint]
			if scored == tt.wantSkip || score != tt.wantScore {
				t.Errorf("score = %v, scored = %v; want score %v, scored %v", score, scored, tt.wantScore, !tt.wantSkip)
			}
		})
	}
}

func BenchmarkLoadAware_Score(b *testing.B) {
	for _, n := range []int{5, 25, 100} {
		b.Run(fmt.Sprintf("endpoints=%d", n), func(b *testing.B) {
			ctx := context.Background()
			scorer := loadaware.NewLoadAware(ctx, loadaware.QueueThresholdDefault)
			endpoints := make([]scheduling.Endpoint, n)
			for i := range endpoints {
				endpoints[i] = scheduling.NewEndpoint(
					&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: fmt.Sprintf("pod-%d", i)}},
					scraped(fwkdl.Metrics{WaitingQueueSize: i % 5 * 32}),
					nil,
				)
			}

			scores := scorer.Score(ctx, nil, endpoints)
			if len(scores) != n {
				b.Fatalf("scored %d endpoints, want %d", len(scores), n)
			}
			for i, want := range []float64{0.5, 0.375, 0.25, 0.125, 0} {
				if got := scores[endpoints[i]]; got != want {
					b.Fatalf("score of endpoint %d = %v, want %v", i, got, want)
				}
			}

			b.ReportAllocs()
			for b.Loop() {
				_ = scorer.Score(ctx, nil, endpoints)
			}
		})
	}
}

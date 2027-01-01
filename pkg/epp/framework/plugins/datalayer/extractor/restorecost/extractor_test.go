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

package restorecost

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/prometheus/common/expfmt"
	"github.com/prometheus/common/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrrestorecost "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/restorecost"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
)

const (
	instanceName = "restore-cost"
	fsTier       = "1:fs"
)

func newExtractor(t *testing.T) *Extractor {
	t.Helper()
	p, err := Factory(instanceName, nil, nil)
	require.NoError(t, err)
	return p.(*Extractor)
}

func extract(t *testing.T, e *Extractor, ep fwkdl.Endpoint, scrape string, at time.Time) error {
	t.Helper()
	parser := expfmt.NewTextParser(model.LegacyValidation)
	families, err := parser.TextToMetricFamilies(strings.NewReader(scrape))
	require.NoError(t, err)
	return e.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: families, Endpoint: ep, ScrapeTime: at})
}

func restoreCost(ep fwkdl.Endpoint) *attrrestorecost.RestoreCost {
	key := attrrestorecost.RestoreCostDataKey.WithNonEmptyProducerName(instanceName)
	cost, _ := fwkdl.ReadAttribute[*attrrestorecost.RestoreCost](ep.GetAttributes(), key)
	return cost
}

func loads(bytes, seconds float64) string {
	return fmt.Sprintf(`# TYPE vllm:kv_offload_load_bytes_total counter
vllm:kv_offload_load_bytes_total{engine="0",model_name="m"} %g
# TYPE vllm:kv_offload_load_time_total counter
vllm:kv_offload_load_time_total{engine="0",model_name="m"} %g
`, bytes, seconds)
}

func configInfo(bytes, tokens string) string {
	return fmt.Sprintf(`# TYPE vllm:kv_offload_config_info gauge
vllm:kv_offload_config_info{engine="0",cpu_kv_cache_size_bytes=%q,cpu_kv_cache_size_tokens=%q} 1
`, bytes, tokens)
}

// The fixture is what vLLM's metric classes write after two tensor-parallel
// workers each loaded half of 8192 tokens at 20 GB/s, and one read of the same
// tokens from a filesystem at 5 GB/s. A token has 128 KiB of KV.
func TestDispatch_VLLMScrape(t *testing.T) {
	srv := httptest.NewServer(http.FileServer(http.Dir("testdata")))
	defer srv.Close()
	u, err := url.Parse(srv.URL)
	require.NoError(t, err)
	src, err := sourcemetrics.NewHTTPMetricsDataSource("http", "/vllm-tiering-two-workers.prom", instanceName)
	require.NoError(t, err)
	require.NoError(t, src.AppendExtractor(newExtractor(t)))
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: u.Host}, nil)

	require.NoError(t, src.Dispatch(t.Context(), ep))

	cost := restoreCost(ep)
	cpu, ok := cost.SecondsPerToken(kvcache.CPUTier, 2)
	require.True(t, ok)
	assert.InEpsilon(t, 3.2768e-6, cpu, 1e-9)
	fs, ok := cost.SecondsPerToken(fsTier, 2)
	require.True(t, ok)
	assert.InEpsilon(t, 26.2144e-6+3.2768e-6, fs, 1e-9)
}

func TestExtract_Average(t *testing.T) {
	type scrape struct {
		after          time.Duration
		bytes, seconds float64
	}
	// A transfer one minute older than the latest one weighs e^-1.
	const old = 0.36787944117144233
	tests := []struct {
		name        string
		scrapes     []scrape
		wantBytes   float64
		wantSeconds float64
		wantAge     time.Duration // of the average, at the last scrape
	}{
		{name: "first_scrape_counts_all_transfers", scrapes: []scrape{{0, 1000, 1}}, wantBytes: 1000, wantSeconds: 1},
		{name: "older_transfers_weigh_less", scrapes: []scrape{{0, 1000, 1}, {time.Minute, 2000, 4}}, wantBytes: old*1000 + 1000, wantSeconds: old*1 + 3},
		{name: "idle_time_keeps_the_average", scrapes: []scrape{{0, 1000, 1}, {time.Hour, 1000, 1}}, wantBytes: 1000, wantSeconds: 1, wantAge: time.Hour},
		{name: "restarted_engine_counts_from_zero", scrapes: []scrape{{0, 1000, 1}, {time.Minute, 200, 0.4}}, wantBytes: old*1000 + 200, wantSeconds: old*1 + 0.4},
		{name: "restarted_engine_without_loads", scrapes: []scrape{{0, 1000, 1}, {time.Minute, 0, 0}}, wantBytes: 1000, wantSeconds: 1, wantAge: time.Minute},
		{name: "bytes_without_their_time_wait", scrapes: []scrape{{0, 1000, 1}, {0, 1500, 1}}, wantBytes: 1000, wantSeconds: 1},
		{name: "bytes_count_once_their_time_arrives", scrapes: []scrape{{0, 1000, 1}, {0, 1500, 1}, {0, 1500, 3}}, wantBytes: 1500, wantSeconds: 3},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			e, ep, at := newExtractor(t), fwkdl.NewEndpoint(nil, nil), time.Unix(1000, 0)
			for _, s := range tt.scrapes {
				at = at.Add(s.after)
				require.NoError(t, extract(t, e, ep, loads(s.bytes, s.seconds), at))
			}
			got := restoreCost(ep).Tiers[kvcache.CPUTier]
			assert.InEpsilon(t, tt.wantBytes, got.WeightedBytes, 1e-9)
			assert.InEpsilon(t, tt.wantSeconds, got.WeightedSeconds, 1e-9)
			assert.Equal(t, tt.wantAge, at.Sub(got.UpdatedAt))
		})
	}
}

func TestExtract_WithoutScrapeTime(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ep := fwkdl.NewEndpoint(nil, nil)
		require.NoError(t, extract(t, newExtractor(t), ep, loads(1000, 1), time.Time{}))
		assert.Zero(t, time.Since(restoreCost(ep).Tiers[kvcache.CPUTier].UpdatedAt))
	})
}

func TestExtract_Scrape(t *testing.T) {
	tests := []struct {
		name              string
		scrape            string
		wantSecondsByTier map[string]float64
		wantBytesPerToken float64
	}{
		{
			name: "engines_are_added_up",
			scrape: `# TYPE vllm:kv_offload_load_bytes_total counter
vllm:kv_offload_load_bytes_total{engine="0"} 3e9
vllm:kv_offload_load_bytes_total{engine="1"} 1e9
# TYPE vllm:kv_offload_load_time_total counter
vllm:kv_offload_load_time_total{engine="0"} 0.1
vllm:kv_offload_load_time_total{engine="1"} 0.1
`,
			wantSecondsByTier: map[string]float64{kvcache.CPUTier: 0.2 / 4e9},
		},
		{
			name: "openmetrics_names_leave_samples_untyped",
			scrape: `# TYPE vllm:kv_offload_load_bytes counter
vllm:kv_offload_load_bytes_total{engine="0"} 4e9
# TYPE vllm:kv_offload_load_time counter
vllm:kv_offload_load_time_total{engine="0"} 0.2
`,
			wantSecondsByTier: map[string]float64{kvcache.CPUTier: 0.2 / 4e9},
		},
		{
			name: "tier_without_read_time",
			scrape: loads(4e9, 0.2) + `# TYPE vllm:kv_offload_tiering_read_bytes_total counter
vllm:kv_offload_tiering_read_bytes_total{engine="0",tier="1:p2p"} 1e9
`,
			wantSecondsByTier: map[string]float64{kvcache.CPUTier: 0.2 / 4e9},
		},
		{
			name:              "cpu_only_config_info_has_no_tier",
			scrape:            configInfo("1073741824", "8192"),
			wantBytesPerToken: 128 << 10,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ep := fwkdl.NewEndpoint(nil, nil)
			require.NoError(t, extract(t, newExtractor(t), ep, tt.scrape, time.Unix(1000, 0)))
			cost := restoreCost(ep)
			require.NotNil(t, cost)
			assert.InDelta(t, tt.wantBytesPerToken, cost.BytesPerToken, 0)
			assert.Len(t, cost.Tiers, len(tt.wantSecondsByTier))
			for tier, want := range tt.wantSecondsByTier {
				got, ok := cost.Tiers[tier].SecondsPerByte()
				require.True(t, ok, tier)
				assert.InEpsilon(t, want, got, 1e-9, tier)
			}
		})
	}
}

func TestExtract_NoAttributeWithoutTransfers(t *testing.T) {
	tests := []struct {
		name   string
		scrape string
	}{
		{name: "no_offloading", scrape: "# TYPE vllm:num_requests_running gauge\nvllm:num_requests_running{engine=\"0\"} 3\n"},
		{name: "no_load_yet", scrape: loads(0, 0)},
		{name: "token_count_unknown", scrape: configInfo("4096", "None")},
		{name: "tier_without_capacity", scrape: configInfo("0", "0")},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ep := fwkdl.NewEndpoint(nil, nil)
			require.NoError(t, extract(t, newExtractor(t), ep, tt.scrape, time.Unix(1000, 0)))
			assert.Nil(t, restoreCost(ep))
		})
	}
}

func TestExtract_NonFiniteCounterFailsTheScrape(t *testing.T) {
	e, ep := newExtractor(t), fwkdl.NewEndpoint(nil, nil)
	require.NoError(t, extract(t, e, ep, loads(1000, 1), time.Unix(1000, 0)))
	want := restoreCost(ep)
	require.Error(t, extract(t, e, ep, strings.Replace(loads(2000, 2), "} 2\n", "} NaN\n", 1), time.Unix(1001, 0)))
	assert.Equal(t, want, restoreCost(ep))
}

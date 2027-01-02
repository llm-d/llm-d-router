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

package http_test

import (
	"encoding/json"
	"fmt"
	"io"
	nethttp "net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	extractormetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
)

// vllmRankPage is a captured vLLM response with the engine="0" samples repeated for each rank,
// whose number of waiting requests is firstWaiting plus its rank. With names it keeps only the
// samples of those names, as the vLLM server does for name[].
func vllmRankPage(ranks, firstWaiting int, names []string) (string, error) {
	capture, err := os.ReadFile("../../extractor/metrics/testdata/releases/vllm/v0.35.0/metrics.prom")
	if err != nil {
		return "", err
	}
	var page, comments, samples strings.Builder
	perRank := 0
	flush := func() {
		if samples.Len() > 0 {
			page.WriteString(comments.String())
		}
		for rank := range perRank {
			waiting := fmt.Sprintf("} %d\n", firstWaiting+rank)
			for line := range strings.Lines(samples.String()) {
				if strings.HasPrefix(line, "vllm:num_requests_waiting{") {
					line = line[:strings.LastIndex(line, "}")] + waiting
				}
				page.WriteString(strings.Replace(line, `engine="0"`, fmt.Sprintf(`engine="%d"`, rank), 1))
			}
		}
		comments.Reset()
		samples.Reset()
	}
	for line := range strings.Lines(string(capture)) {
		if strings.HasPrefix(line, "#") {
			if samples.Len() > 0 || strings.HasPrefix(line, "# HELP") {
				flush()
			}
			comments.WriteString(line)
			continue
		}
		if len(names) > 0 && !slices.Contains(names, line[:strings.IndexAny(line, "{ ")]) {
			continue
		}
		perRank = 1
		if strings.Contains(line, `engine="0"`) {
			perRank = ranks
		}
		samples.WriteString(line)
	}
	flush()
	return page.String(), nil
}

// BenchmarkRankScrape measures one interval of polling a vLLM server: every
// rank polls once, concurrently, over a loopback connection, and the core
// extractor reads the rank's own series. The numbers of waiting requests differ
// between ranks and change with every interval, and the last ones are checked.
//
// The server runs in this process, so ns/op, B/op and allocs/op include its
// handling of each request and the write of a page rendered beforehand. That
// cost is per fetch, so it favors sharing. The benchmark sets the scrape slots
// itself: the cost of the runtime's ticks is not included.
func BenchmarkRankScrape(b *testing.B) {
	for _, ranks := range []int{1, 8, 16} {
		for _, mode := range []struct{ name, params string }{
			{name: "auto", params: sharingDefault},
			{name: "off", params: `{"sharedScrapeTTL":"0s"}`},
		} {
			b.Run(fmt.Sprintf("ranks=%d/sharing=%s", ranks, mode.name), func(b *testing.B) {
				var fetches, sent, slot atomic.Int64
				firstWaiting := func() int { return 1 + 100*int(slot.Load()%2) }
				type pageKey struct {
					query        string
					firstWaiting int
				}
				var pages sync.Map // by pageKey
				srv := httptest.NewServer(nethttp.HandlerFunc(func(w nethttp.ResponseWriter, r *nethttp.Request) {
					fetches.Add(1)
					key := pageKey{query: r.URL.RawQuery, firstWaiting: firstWaiting()}
					page, ok := pages.Load(key)
					if !ok {
						rendered, err := vllmRankPage(ranks, key.firstWaiting, r.URL.Query()["name[]"])
						if err != nil {
							b.Error(err)
							nethttp.Error(w, err.Error(), nethttp.StatusInternalServerError)
							return
						}
						page = rendered
						pages.Store(key, page)
					}
					n, _ := io.WriteString(w, page.(string))
					sent.Add(int64(n))
				}))
				defer srv.Close()
				p, err := sourcemetrics.MetricsDataSourceFactory("metrics", fwkplugin.StrictDecoder(json.RawMessage(mode.params)), nil)
				require.NoError(b, err)
				src := p.(*metricsSource)
				core, err := extractormetrics.CoreMetricsExtractorFactory("core", nil, nil)
				require.NoError(b, err)
				require.NoError(b, src.AppendExtractor(core))
				eps := make([]fwkdl.Endpoint, ranks)
				for i := range eps {
					meta := rankMetadata("127.0.0.1", i)
					meta.MetricsHost = srv.Listener.Addr().String()
					eps[i] = fwkdl.NewEndpoint(meta, nil)
				}

				pollAll := func() {
					index := slot.Add(1)
					ctx := b.Context()
					if ranks > 1 { // the runtime gives a lone endpoint no slot
						ctx = fwkdl.WithScrapeSlot(ctx, fwkdl.ScrapeSlot{Index: index, End: time.Now().Add(time.Minute)})
					}
					var wg sync.WaitGroup
					for _, ep := range eps {
						wg.Go(func() {
							if err := src.Dispatch(ctx, ep); err != nil {
								b.Error(err)
							}
						})
					}
					wg.Wait()
				}
				requireOwnValues := func() {
					for i, ep := range eps {
						require.Equal(b, firstWaiting()+i, ep.GetMetrics().WaitingQueueSize, "rank %d", i)
					}
				}
				for range 2 { // connect, and render both pages
					pollAll()
					requireOwnValues()
				}
				fetches.Store(0)
				sent.Store(0)

				b.ReportAllocs()
				for b.Loop() {
					pollAll()
				}
				requireOwnValues()
				b.ReportMetric(float64(fetches.Load())/float64(b.N), "fetches/op")
				b.ReportMetric(float64(sent.Load())/float64(b.N), "resp-B/op")
			})
		}
	}
}

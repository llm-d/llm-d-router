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

package metrics

import (
	"fmt"
	"io"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"testing"

	dto "github.com/prometheus/client_model/go"
	"google.golang.org/protobuf/proto"
)

const cacheConfigFamily = "vllm:cache_config_info"

// partlyQuotedFamily is another spelling of cacheConfigFamily that the text parser accepts.
const partlyQuotedFamily = `vllm:cache_config_"info"`

// cacheConfigLines returns a vllm:cache_config_info family with one sample of 40 labels, the count
// in the vllm-turboquant test fixture.
func cacheConfigLines(blocks string) string {
	labels := make([]string, 0, 40)
	labels = append(labels, `num_gpu_blocks="`+blocks+`"`)
	for i := 1; i < 40; i++ {
		labels = append(labels, fmt.Sprintf(`label_%02d="value_%02d"`, i, i))
	}
	return "# HELP vllm:cache_config_info Information of the LLMEngine CacheConfig\n" +
		"# TYPE vllm:cache_config_info gauge\n" +
		"vllm:cache_config_info{" + strings.Join(labels, ",") + "} 1.0\n"
}

// rankCacheConfigLines returns cacheConfigLines with its sample repeated for each engine rank,
// under an added engine label.
func rankCacheConfigLines(blocks string, ranks int) string {
	head, sample, _ := strings.Cut(cacheConfigLines(blocks), cacheConfigFamily+"{")
	var page strings.Builder
	page.WriteString(head)
	for rank := range ranks {
		fmt.Fprintf(&page, "%s{engine=\"%d\",%s", cacheConfigFamily, rank, sample)
	}
	return page.String()
}

func highLabelPage(blocks string) string {
	return "# HELP vllm:num_requests_running Number of requests in model execution batches.\n" +
		"# TYPE vllm:num_requests_running gauge\n" +
		`vllm:num_requests_running{engine="0",model_name="m"} 3.0` + "\n" +
		cacheConfigLines(blocks) +
		"# HELP vllm:num_requests_waiting Number of requests waiting to be processed.\n" +
		"# TYPE vllm:num_requests_waiting gauge\n" +
		`vllm:num_requests_waiting{engine="0",model_name="m"} 1.0` + "\n"
}

var filteredFamilies = []string{
	cacheConfigFamily, "vllm:num_requests_running", "vllm:num_requests_waiting",
	"vllm:e2e_request_latency_seconds", "vllm:prompt_tokens_total", "latency", "a",
}

// parsers returns the whole-response and the filtered parser of a source, each with its own cache.
func parsers(t *testing.T) map[string]func(io.Reader) (PrometheusMetricMap, error) {
	t.Helper()
	whole, _ := newMetricsParser(nil)
	filtered, _ := newMetricsParser(filteredFamilies)
	return map[string]func(io.Reader) (PrometheusMetricMap, error){"whole": whole, "filtered": filtered}
}

func requireSameAsPlainParse(t *testing.T, page string, got PrometheusMetricMap) {
	t.Helper()
	want, err := parseMetrics(strings.NewReader(page))
	if err != nil {
		t.Fatalf("plain parse: %v", err)
	}
	for name, family := range got {
		if !proto.Equal(family, want[name]) {
			t.Errorf("family %s differs from the plain parse:\n got  %v\n want %v", name, family, want[name])
		}
	}
}

func TestMetricsParserReusesHighLabelFamily(t *testing.T) {
	pages := map[string]string{
		"one_rank": highLabelPage("5330"),
		"8_ranks":  strings.Replace(highLabelPage("5330"), cacheConfigLines("5330"), rankCacheConfigLines("5330", 8), 1),
		"16_ranks": strings.Replace(highLabelPage("5330"), cacheConfigLines("5330"), rankCacheConfigLines("5330", 16), 1),
	}
	for pageName, page := range pages {
		for name, parse := range parsers(t) {
			t.Run(pageName+"/"+name, func(t *testing.T) {
				first, err := parse(strings.NewReader(page))
				if err != nil {
					t.Fatalf("first parse: %v", err)
				}
				second, err := parse(strings.NewReader(page))
				if err != nil {
					t.Fatalf("second parse: %v", err)
				}
				requireSameAsPlainParse(t, page, second)
				if first[cacheConfigFamily] == nil || first[cacheConfigFamily] != second[cacheConfigFamily] {
					t.Fatalf("%s was parsed again for unchanged lines", cacheConfigFamily)
				}
				if first["vllm:num_requests_running"] == second["vllm:num_requests_running"] {
					t.Fatal("a family with few labels was reused, want a fresh parse")
				}
				if len(second) != 3 {
					t.Fatalf("families = %v, want 3", sortedKeys(second))
				}
			})
		}
	}
}

func TestMetricsParserFollowsChangesOfManyRanks(t *testing.T) {
	config := rankCacheConfigLines("5330", 16)
	page := strings.Replace(highLabelPage("5330"), cacheConfigLines("5330"), config, 1)
	with := func(changed string) string { return strings.Replace(page, config, changed, 1) }
	rank7 := `engine="7",num_gpu_blocks="5330"`
	polls := []struct{ name, page string }{
		{"first", page},
		{"value_of_one_rank", with(strings.Replace(config, "} 1.0\n", "} 2.0\n", 1))},
		{"label_value_of_one_rank", with(strings.Replace(config, rank7, `engine="7",num_gpu_blocks="6000"`, 1))},
		{"label_order_of_one_rank", with(strings.Replace(config, rank7, `num_gpu_blocks="5330",engine="7"`, 1))},
		{"rank_removed", with(rankCacheConfigLines("5330", 15))},
		{"rank_added", with(rankCacheConfigLines("5330", 17))},
		{"type_changed", with(strings.Replace(config, "gauge", "counter", 1))},
		{"family_gone", with("")},
		{"family_back", page},
	}
	for name, parse := range parsers(t) {
		t.Run(name, func(t *testing.T) {
			for _, poll := range polls {
				got, err := parse(strings.NewReader(poll.page))
				if err != nil {
					t.Fatalf("%s: %v", poll.name, err)
				}
				requireSameAsPlainParse(t, poll.page, got)
				want, _ := parseMetrics(strings.NewReader(poll.page))
				if len(got) != len(want) {
					t.Fatalf("%s: families = %v, want %v", poll.name, sortedKeys(got), sortedKeys(want))
				}
			}
		})
	}
}

// longValueLines returns a family with a HELP text of helpBytes and one sample of 17 labels, one of
// them valueBytes long.
func longValueLines(id, valueBytes, helpBytes int) string {
	var page strings.Builder
	fmt.Fprintf(&page, "# HELP a %s\n# TYPE a gauge\na{id=\"%d\",long=\"%s\"",
		strings.Repeat("h", helpBytes), id, strings.Repeat("x", valueBytes))
	for i := range 15 {
		fmt.Fprintf(&page, `,l%02d=""`, i)
	}
	page.WriteString("} 1\n")
	return page.String()
}

// For each of these response shapes, the heap the cache keeps stays within 32 MiB.
func TestMetricsParserBoundsCacheMemory(t *testing.T) {
	const budget = 32 << 20 // the README states it, so it is not read from familyCacheBytes
	heap := func() int64 {
		runtime.GC()
		var m runtime.MemStats
		runtime.ReadMemStats(&m)
		return int64(m.HeapAlloc)
	}
	for _, tc := range []struct {
		name, sample string
		pageBytes    int
		longValue    int
		longHelp     int
		pages        int
	}{
		{name: "samples_without_labels_8KiB", sample: "vllm:cache_config_info 1\n", pageBytes: 8 << 10, pages: 700},
		{name: "samples_without_labels_64KiB", sample: "vllm:cache_config_info 1\n", pageBytes: 64 << 10, pages: 120},
		{name: "samples_with_a_short_label", sample: `vllm:cache_config_info{a=""} 1` + "\n", pageBytes: 64 << 10, pages: 120},
		{name: "ranks", sample: strings.SplitAfter(cacheConfigLines("1"), "\n")[2], pageBytes: 64 << 10, pages: 80},
		{name: "one_long_label_value", longValue: 32<<10 + 1, pages: 600},
		{name: "long_help_and_label_value", longValue: 20<<10 + 1, longHelp: 20<<10 + 1, pages: 600},
	} {
		t.Run(tc.name, func(t *testing.T) {
			parse, _ := newMetricsParser(nil)
			before := heap()
			for i := range tc.pages {
				page := cacheConfigLines(strconv.Itoa(i))
				if tc.longValue > 0 {
					page = longValueLines(i, tc.longValue, tc.longHelp)
				} else {
					page += strings.Repeat(tc.sample, (tc.pageBytes-len(page))/len(tc.sample))
				}
				if _, err := parse(strings.NewReader(page)); err != nil {
					t.Fatalf("parse: %v", err)
				}
			}
			kept := heap() - before
			runtime.KeepAlive(parse)
			t.Logf("kept %.1f MiB", float64(kept)/(1<<20))
			if kept > budget {
				t.Errorf("cache keeps %d bytes, want at most %d", kept, budget)
			}
		})
	}
}

func TestMetricsParserReparsesChangedHighLabelFamily(t *testing.T) {
	for name, parse := range parsers(t) {
		t.Run(name, func(t *testing.T) {
			first, err := parse(strings.NewReader(highLabelPage("5330")))
			if err != nil {
				t.Fatalf("first parse: %v", err)
			}
			changed := highLabelPage("6000")
			second, err := parse(strings.NewReader(changed))
			if err != nil {
				t.Fatalf("second parse: %v", err)
			}
			requireSameAsPlainParse(t, changed, second)
			if first[cacheConfigFamily] == second[cacheConfigFamily] {
				t.Fatalf("%s was reused after its lines changed", cacheConfigFamily)
			}
		})
	}
}

func TestMetricsParserMatchesPlainParse(t *testing.T) {
	var highLabelBuckets strings.Builder
	highLabelBuckets.WriteString("# TYPE latency histogram\n")
	labels := make([]string, 0, 20)
	for i := range 20 {
		labels = append(labels, fmt.Sprintf(`l%02d="v"`, i))
	}
	for _, le := range []string{"1.0", "+Inf"} {
		highLabelBuckets.WriteString(`latency_bucket{` + strings.Join(labels, ",") + `,le="` + le + `"} 2` + "\n")
	}
	highLabelBuckets.WriteString(`latency_sum{` + strings.Join(labels, ",") + `} 3` + "\n")
	highLabelBuckets.WriteString(`latency_count{` + strings.Join(labels, ",") + `} 2` + "\n")

	pages := map[string]string{
		"vllm page":                        familyFilterPage + "\n",
		"high-label page":                  highLabelPage("5330"),
		"high-label histogram":             highLabelBuckets.String(),
		"untyped high-label family":        strings.Replace(cacheConfigLines("1"), "# TYPE vllm:cache_config_info gauge\n", "", 1),
		"samples of a family in two parts": cacheConfigLines("1") + "# TYPE a gauge\na 1\n" + `vllm:cache_config_info{engine="1"} 1.0` + "\n",
		"quoted name inside a family":      cacheConfigLines("1") + `{"b",engine="0"} 1` + "\n",
		"quoted name of an earlier family": strings.ReplaceAll(cacheConfigLines("1"), cacheConfigFamily, "c") + "# TYPE a gauge\na 1\n" + `{"c",engine="1"} 2` + "\n",
		"comments inside a family":         strings.Replace(cacheConfigLines("1"), "gauge\n", "gauge\n# a comment\n\n", 1) + "# TYPE a gauge\na 1\n",
	}
	for name, page := range pages {
		plain, err := parseMetrics(strings.NewReader(page))
		if err != nil {
			t.Fatalf("%s: plain parse: %v", name, err)
		}
		for parserName, parse := range parsers(t) {
			t.Run(name+"/"+parserName, func(t *testing.T) {
				for range 2 {
					got, err := parse(strings.NewReader(page))
					if err != nil {
						t.Fatalf("parse: %v", err)
					}
					requireSameAsPlainParse(t, page, got)
					if parserName == "whole" && len(got) != len(plain) {
						t.Fatalf("families = %v, want %v", sortedKeys(got), sortedKeys(plain))
					}
					for _, name := range filteredFamilies {
						if plain[name] != nil && got[name] == nil {
							t.Errorf("family %s is missing", name)
						}
					}
				}
			})
		}
	}
}

func TestMetricsParserKeepsPlainParseErrors(t *testing.T) {
	pages := map[string]string{
		"family declared twice":                          cacheConfigLines("1") + "# TYPE a gauge\na 1\n" + cacheConfigLines("2"),
		"malformed high-label line":                      strings.Replace(cacheConfigLines("1"), "} 1.0", "} one", 1),
		"error after the family":                         cacheConfigLines("1") + "# TYPE a gauge\na one\n",
		"family type repeated":                           cacheConfigLines("1") + "# TYPE b gauge\nb 1\n# TYPE " + cacheConfigFamily + " gauge\n",
		"family type repeated with a quoted name":        rankCacheConfigLines("1", 16) + `# TYPE "` + cacheConfigFamily + `" gauge` + "\n",
		"quoted family type before the family":           `# TYPE "` + cacheConfigFamily + `" counter` + "\n" + rankCacheConfigLines("1", 16),
		"family type repeated with a partly quoted name": rankCacheConfigLines("1", 16) + "# TYPE " + partlyQuotedFamily + " counter\n",
		"partly quoted family type before the family":    "# TYPE " + partlyQuotedFamily + " counter\n" + rankCacheConfigLines("1", 16),
		"family help repeated with a partly quoted name": rankCacheConfigLines("1", 16) + "# HELP " + partlyQuotedFamily + " other\n",
		"partly quoted family help before the family":    "# HELP " + partlyQuotedFamily + " other\n" + rankCacheConfigLines("1", 16),
		"gauge named as a summary sample": "# TYPE " + cacheConfigFamily + " summary\n" + cacheConfigFamily + "_count 1\n" +
			strings.ReplaceAll(cacheConfigLines("1"), cacheConfigFamily, cacheConfigFamily+"_sum"),
	}
	whole, _ := newMetricsParser(nil)
	for name, page := range pages {
		t.Run(name, func(t *testing.T) {
			partial, want := parseMetrics(strings.NewReader(page))
			if want == nil {
				t.Fatal("plain parse succeeded, want an error")
			}
			for range 2 {
				got, err := whole(strings.NewReader(page))
				if err == nil || err.Error() != want.Error() {
					t.Fatalf("error = %v, want %v", err, want)
				}
				if keys, wantKeys := strings.Join(sortedKeys(got), ","), strings.Join(sortedKeys(partial), ","); keys != wantKeys {
					t.Fatalf("families = %s, want the plain parse's %s", keys, wantKeys)
				}
			}
		})
	}
}

func TestMetricsParserDoesNotCacheOversizedFamily(t *testing.T) {
	page := strings.Replace(cacheConfigLines("1"), `label_01="value_01"`,
		`label_01="`+strings.Repeat("x", maxCachedRunBytes)+`"`, 1)
	whole, _ := newMetricsParser(nil)
	first, err := whole(strings.NewReader(page))
	if err != nil {
		t.Fatalf("first parse: %v", err)
	}
	second, err := whole(strings.NewReader(page))
	if err != nil {
		t.Fatalf("second parse: %v", err)
	}
	requireSameAsPlainParse(t, page, second)
	if first[cacheConfigFamily] == second[cacheConfigFamily] {
		t.Fatalf("a family over %d bytes was cached", maxCachedRunBytes)
	}
}

func TestMetricsParserConcurrentParses(t *testing.T) {
	pages := []string{highLabelPage("1"), highLabelPage("2"), familyFilterPage + "\n", rankCacheConfigLines("1", 16), rankCacheConfigLines("2", 16)}
	for name, parse := range parsers(t) {
		t.Run(name, func(t *testing.T) {
			var wg sync.WaitGroup
			for i := range 16 {
				wg.Go(func() {
					page := pages[i%len(pages)]
					for range 20 {
						got, err := parse(strings.NewReader(page))
						if err != nil {
							t.Errorf("parse: %v", err)
							return
						}
						requireSameAsPlainParse(t, page, got)
					}
				})
			}
			wg.Wait()
		})
	}
}

// barrierReader holds its reader at the end of the page until every reader of the group is there.
type barrierReader struct {
	io.Reader
	group *sync.WaitGroup
	once  sync.Once
}

func (r *barrierReader) Read(p []byte) (int, error) {
	n, err := r.Reader.Read(p)
	if err == io.EOF {
		r.once.Do(r.group.Done)
		r.group.Wait()
	}
	return n, err
}

// Ranks that parse one new page at the same moment add one entry's worth of memory to the cache, so
// the entries of other servers stay.
func TestMetricsParserKeepsFamiliesAfterConcurrentParsesOfNewPages(t *testing.T) {
	const parses = 16
	sample := strings.SplitAfter(cacheConfigLines("1"), "\n")[2]
	page := func(i int) string { // about maxCachedRunBytes of text
		head := cacheConfigLines(strconv.Itoa(i))
		return head + strings.Repeat(sample, (maxCachedRunBytes-len(head))/len(sample))
	}
	parse, _ := newMetricsParser(nil)
	mustParse := func(r io.Reader) PrometheusMetricMap {
		families, err := parse(r)
		if err != nil {
			t.Errorf("parse: %v", err)
		}
		return families
	}
	const alone, together = 40, 3 // together they fit in the cache
	first := mustParse(strings.NewReader(page(0)))
	for i := 1; i < alone; i++ {
		mustParse(strings.NewReader(page(i)))
	}
	for i := alone; i < alone+together; i++ {
		var group, wg sync.WaitGroup
		group.Add(parses)
		for range parses {
			wg.Go(func() { mustParse(&barrierReader{Reader: strings.NewReader(page(i)), group: &group}) })
		}
		wg.Wait()
	}
	again := mustParse(strings.NewReader(page(0)))
	if first[cacheConfigFamily] == nil || first[cacheConfigFamily] != again[cacheConfigFamily] {
		t.Fatalf("%s of the first page was dropped from a cache with room for it", cacheConfigFamily)
	}
}

func TestFamilyCacheDropsLeastRecentlyUsedEntry(t *testing.T) {
	cache := newFamilyCache()
	entry := cachedFamily{family: &dto.MetricFamily{}}
	for key := range uint64(familyCacheSize) {
		cache.add(key, entry)
	}
	cache.lookup(0)
	cache.add(familyCacheSize, entry)
	for key, want := range map[uint64]bool{0: true, 1: false, familyCacheSize: true} {
		if _, ok := cache.lookup(key); ok != want {
			t.Errorf("entry %d cached = %v, want %v", key, ok, want)
		}
	}
}

// Ranks that miss one key together each add it. No exported route or parser input forces that order,
// so the test adds twice itself.
func TestFamilyCacheCountsKeyAddedTwiceOnce(t *testing.T) {
	cache := newFamilyCache()
	entry := cachedFamily{raw: []byte("up 1\n"), family: &dto.MetricFamily{}}
	cache.add(1, entry)
	cache.add(1, entry)
	if want := entry.memoryBytes(); cache.bytes != want {
		t.Errorf("cache counts %d bytes, want %d for one entry", cache.bytes, want)
	}
}

// sizedEntry returns an entry whose estimated memory is 3*rawBytes from its raw text alone.
func sizedEntry(rawBytes int) cachedFamily {
	return cachedFamily{raw: make([]byte, rawBytes), family: &dto.MetricFamily{}}
}

func TestFamilyCacheEvictsLeastRecentlyUsedEntryOverByteBudget(t *testing.T) {
	cache := newFamilyCache()
	first, second, third := sizedEntry(5_000_000), sizedEntry(5_500_000), sizedEntry(5_000_000)
	if first.memoryBytes()+second.memoryBytes() > familyCacheBytes {
		t.Fatalf("test entries %d and %d exceed the budget", first.memoryBytes(), second.memoryBytes())
	}
	cache.add(0, first)
	cache.add(1, second)
	if want := first.memoryBytes() + second.memoryBytes(); cache.bytes != want {
		t.Fatalf("cache counts %d bytes, want %d for two entries", cache.bytes, want)
	}
	cache.lookup(0)
	cache.add(2, third)
	for key, want := range map[uint64]bool{0: true, 1: false, 2: true} {
		if _, ok := cache.lookup(key); ok != want {
			t.Errorf("entry %d cached = %v, want %v", key, ok, want)
		}
	}
	if want := first.memoryBytes() + third.memoryBytes(); cache.bytes != want {
		t.Errorf("cache counts %d bytes, want %d for two entries after eviction", cache.bytes, want)
	}
}

func TestFamilyCacheReplacesKeyWithEntryOfDifferentSize(t *testing.T) {
	cache := newFamilyCache()
	small := cachedFamily{raw: make([]byte, 16), family: &dto.MetricFamily{}}
	large := sizedEntry(1 << 20)
	cache.add(1, small)
	cache.add(1, large)
	if want := large.memoryBytes(); cache.bytes != want {
		t.Fatalf("cache counts %d bytes, want %d after replacing a %d-byte entry",
			cache.bytes, want, small.memoryBytes())
	}
	fill := sizedEntry((familyCacheBytes-large.memoryBytes())/3 + 1)
	cache.add(2, fill)
	if _, ok := cache.lookup(2); !ok {
		t.Fatal("entry 2 was evicted; the replaced entry's size was not subtracted")
	}
	if want := fill.memoryBytes(); cache.bytes != want {
		t.Errorf("cache counts %d bytes, want %d for entry 2", cache.bytes, want)
	}
}

func BenchmarkMetricsParser(b *testing.B) {
	// The vLLM page with its cache_config_info sample replaced by one sample of 40 labels and an
	// engine label per rank.
	for _, ranks := range []int{1, 4, 8, 16} {
		samples := strings.Split(rankCacheConfigLines("5330", ranks), "\n")[2 : 2+ranks]
		page := strings.Replace(familyFilterPage,
			`vllm:cache_config_info{block_size="64",engine="0",num_gpu_blocks="5330"} 1.0`,
			strings.Join(samples, "\n"), 1) + "\n"
		whole, _ := newMetricsParser(nil)
		b.Run(fmt.Sprintf("ranks=%d/plain", ranks), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if _, err := parseMetrics(strings.NewReader(page)); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(fmt.Sprintf("ranks=%d/source", ranks), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if _, err := whole(strings.NewReader(page)); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

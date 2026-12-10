/*
Copyright 2026 The Kubernetes Authors.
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
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/url"
	"slices"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/prometheus/common/expfmt"
	"github.com/prometheus/common/model"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/http"
)

const MetricsDataSourceType = "metrics-data-source"

// Default values for the metrics data source configuration.
const (
	defaultMetricsScheme             = "http"
	defaultMetricsPath               = "/metrics"
	defaultMetricsInsecureSkipVerify = true
)

// maxResponseBytes caps the metrics payload read from one scrape, so a hostile or broken
// model server cannot exhaust memory in the parser.
const maxResponseBytes = 8 << 20 // 8 MiB

// metricsDatasourceParams holds the configuration parameters for the metrics data source plugin.
// These values can be specified in the EndpointPickerConfig under the plugin's `parameters` field.
type metricsDatasourceParams struct {
	// Scheme defines the protocol scheme used in metrics retrieval (e.g., "http").
	Scheme string `json:"scheme"`
	// Path defines the URL path used in metrics retrieval (e.g., "/metrics"). It may
	// carry a query string (e.g., "/v1/loads?format=prometheus").
	Path string `json:"path"`
	// Port, when set, overrides the endpoint's inference port for metrics retrieval.
	// Use when the model server exposes metrics on a port other than the InferencePool target port.
	// The override applies to every endpoint of the source. On pools with multiple target ports,
	// set it only when that single port publishes per-rank labeled series (for example, SGLang's
	// rank-0 HTTP /metrics port with dp_rank) and pair it with core-metrics-extractor's filterByRank: true.
	Port *int `json:"port,omitempty"`
	// InsecureSkipVerify defines whether model server certificate should be verified or not.
	InsecureSkipVerify bool `json:"insecureSkipVerify"`
	// CACertPath is an optional PEM CA bundle to verify the scrape target cert.
	CACertPath string `json:"caCertPath"`
	// ClientCertPath and ClientKeyPath present a client certificate for mTLS, so the scrape
	// target authenticates this scraper by certificate instead of a bearer token. Both set together.
	ClientCertPath string `json:"clientCertPath"`
	ClientKeyPath  string `json:"clientKeyPath"`
	// ProxyURL sends scrapes through this HTTP proxy instead of dialing the endpoint,
	// for model servers reachable only through a proxy, such as a sidecar that adds mTLS.
	ProxyURL string `json:"proxyURL,omitempty"`
	// Interval is the scrape period (e.g. "1s"). Rounded to the nearest multiple
	// of --refresh-metrics-interval. Empty or omitted means every base tick.
	Interval string `json:"interval"`
	// SharedScrapeTTL (e.g. "500ms") lets endpoints that resolve to the same
	// scrape URL, such as the data-parallel ranks of one model server, share one
	// scrape per TTL. Must be shorter than Interval. Empty disables sharing.
	SharedScrapeTTL string `json:"sharedScrapeTTL,omitempty"`
	// Families lists metric families to keep in addition to the ones the source's extractors
	// declare (FamilyReader). Every other line of a scrape is dropped before parsing. The list
	// must cover the families of extractors that do not declare theirs; when it is empty and
	// such an extractor is bound, the source parses the whole response.
	Families []string `json:"families,omitempty"`
	// MetricNames lists additional Prometheus metric sample names to request
	// server-side via repeated `name[]` query parameters (e.g.
	// `/metrics?name[]=sglang:num_queue_reqs&...`), always unioned with families
	// declared by bound FamilyReader extractors so core extractors are never
	// starved. Falls back to unfiltered scrape if an endpoint returns an empty
	// filtered payload. Entries are also kept by the client-side family filter.
	MetricNames []string `json:"metricNames,omitempty"`
	// FilterByQueryParam, when true, appends `name[]` query parameters derived from
	// bound FamilyReader extractors (plus Families and MetricNames) to each scrape URL.
	// Falls back to no query filter if an opaque extractor without FamilyReader is bound
	// and neither MetricNames nor Families is set, and falls back to an unfiltered scrape
	// if the endpoint returns an empty body for filtered requests.
	FilterByQueryParam bool `json:"filterByQueryParam,omitempty"`
}

// NewHTTPMetricsDataSource constructs a MetricsDataSource with the given scheme and path.
// InsecureSkipVerify defaults to true (matching the factory default).
// Use this function directly in tests to bypass JSON parameter marshaling.
func NewHTTPMetricsDataSource(scheme, path, name string) (*http.HTTPDataSource[PrometheusMetricMap], error) {
	parser, observer := newMetricsParser(nil)
	return http.NewHTTPDataSource(scheme, path, http.TLSOptions{SkipVerify: defaultMetricsInsecureSkipVerify},
		MetricsDataSourceType, name, parser, observer)
}

// MetricsDataSourceFactory is a factory function used to instantiate data layer's
// metrics data source plugins specified in a configuration.
func MetricsDataSourceFactory(name string, parameters *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
	cfg := defaultDataSourceConfigParams()

	if parameters != nil { // overlay the defaults with configured values
		if err := parameters.Decode(cfg); err != nil {
			return nil, err
		}
	}

	if cfg.Port != nil && (*cfg.Port < 1 || *cfg.Port > 65535) {
		return nil, fmt.Errorf("invalid port %d: must be between 1 and 65535", *cfg.Port)
	}
	for _, metricName := range cfg.MetricNames {
		if strings.TrimSpace(metricName) == "" {
			return nil, errors.New("metricNames entries cannot be empty")
		}
	}

	intervalOpt, err := http.ParseIntervalOption(cfg.Interval)
	if err != nil {
		return nil, err
	}

	proxyOpt, err := http.ParseProxyURLOption(cfg.ProxyURL)
	if err != nil {
		return nil, err
	}

	sharedOpt, err := http.ParseSharedScrapeOption(cfg.SharedScrapeTTL)
	if err != nil {
		return nil, err
	}

	opts := []http.Option{intervalOpt, proxyOpt, sharedOpt}
	if cfg.Port != nil {
		opts = append(opts, http.WithPortOverride(*cfg.Port))
	}

	parser, observer, queryOpts := newMetricsPipeline(cfg.Families, cfg.MetricNames, cfg.FilterByQueryParam)
	opts = append(opts, observer)
	opts = append(opts, queryOpts...)

	return http.NewHTTPDataSource(cfg.Scheme, cfg.Path,
		http.TLSOptions{
			SkipVerify:     cfg.InsecureSkipVerify,
			CACertPath:     cfg.CACertPath,
			ClientCertPath: cfg.ClientCertPath,
			ClientKeyPath:  cfg.ClientKeyPath,
		},
		MetricsDataSourceType, name, parser, opts...)
}

func defaultDataSourceConfigParams() *metricsDatasourceParams {
	return &metricsDatasourceParams{
		Scheme:             defaultMetricsScheme,
		Path:               defaultMetricsPath,
		InsecureSkipVerify: defaultMetricsInsecureSkipVerify,
	}
}

func parseMetrics(data io.Reader) (PrometheusMetricMap, error) {
	parser := expfmt.NewTextParser(model.LegacyValidation)
	return parser.TextToMetricFamilies(data)
}

// FamilyReader is implemented by extractors that can name the metric families they read.
type FamilyReader interface {
	MetricFamilies() []string
}

// newMetricsParser returns the source's parser and the option that feeds it the bound
// extractors. The parser keeps the configured families and those the bound extractors declare.
// Without configured families, it parses the whole response while any bound extractor is not a
// FamilyReader. The parser reads at most maxResponseBytes from a response.
func newMetricsParser(families []string) (func(io.Reader) (PrometheusMetricMap, error), http.Option) {
	parser, observer, _ := newMetricsPipeline(families, nil, false)
	return parser, observer
}

// newMetricsPipeline constructs the streaming family parser, extractor observer,
// and optional Prometheus `name[]` query parameter options.
func newMetricsPipeline(families, metricNames []string, filterByQueryParam bool) (func(io.Reader) (PrometheusMetricMap, error), http.Option, []http.Option) {
	var (
		filter        atomic.Pointer[familyFilter]
		encodedQuery  atomic.Pointer[string]
		explicitNames = cleanMetricNames(metricNames)
		// Parser keeps both configured families and explicitly requested metricNames.
		configuredFamilies = append(slices.Clone(families), explicitNames...)
		declared           = slices.Clone(configuredFamilies)
		opaque             bool
		cache              = newFamilyCache()
		whole              = newFamilyFilter(nil)
	)
	whole.all, whole.cache = true, cache
	newFilter := func(names []string) *familyFilter {
		f := newFamilyFilter(names)
		f.cache = cache
		return f
	}
	updateQueryParams := func() {
		var names []string
		if filterByQueryParam || len(explicitNames) > 0 {
			if !opaque || len(configuredFamilies) > 0 {
				names = declared
			}
		}
		if vals := buildNameQueryValues(names); len(vals) > 0 {
			enc := vals.Encode()
			encodedQuery.Store(&enc)
		} else {
			encodedQuery.Store(nil)
		}
	}
	if len(declared) > 0 {
		filter.Store(newFilter(declared))
	}
	updateQueryParams()

	parser := func(data io.Reader) (PrometheusMetricMap, error) {
		data = io.LimitReader(data, maxResponseBytes)
		if f := filter.Load(); f != nil {
			return f.parse(data)
		}
		return whole.parse(data)
	}
	// AppendExtractor serializes the observer calls.
	observer := func(ext fwkplugin.Plugin) {
		reader, ok := ext.(FamilyReader)
		if !ok {
			if len(configuredFamilies) == 0 {
				opaque = true
				filter.Store(nil)
			}
			updateQueryParams()
			return
		}
		declared = append(declared, reader.MetricFamilies()...)
		if !opaque && len(declared) > 0 {
			filter.Store(newFilter(declared))
		}
		updateQueryParams()
	}

	var queryOpts []http.Option
	if filterByQueryParam || len(explicitNames) > 0 {
		queryOpts = append(queryOpts,
			http.WithRawQueryProvider(func() string {
				if v := encodedQuery.Load(); v != nil {
					return *v
				}
				return ""
			}),
			http.WithRetryUnfilteredOnEmpty(func(parsed any) bool {
				m, ok := parsed.(PrometheusMetricMap)
				return ok && len(m) == 0
			}),
		)
	}
	return parser, http.WithExtractorObserver(observer), queryOpts
}

func cleanMetricNames(names []string) []string {
	if len(names) == 0 {
		return nil
	}
	out := make([]string, 0, len(names))
	for _, n := range names {
		if trimmed := strings.TrimSpace(n); trimmed != "" {
			out = append(out, trimmed)
		}
	}
	return out
}

func buildNameQueryValues(names []string) url.Values {
	if len(names) == 0 {
		return nil
	}
	seen := make(map[string]struct{}, len(names))
	unique := make([]string, 0, len(names))
	for _, n := range names {
		n = strings.TrimSpace(n)
		if n == "" {
			continue
		}
		if _, ok := seen[n]; ok {
			continue
		}
		seen[n] = struct{}{}
		unique = append(unique, n)
	}
	if len(unique) == 0 {
		return nil
	}
	slices.Sort(unique)
	return url.Values{"name[]": unique}
}

// sampleSuffixes are the suffixes of histogram and summary samples, which the text parser files
// under the base family. Counters are declared under their _total name and need no suffix.
var sampleSuffixes = [][]byte{[]byte("_bucket"), []byte("_sum"), []byte("_count")}

// maxPooledBufferBytes is the largest kept-lines buffer returned to the pool, so a buffer grown by a
// large response is not held between scrapes.
const maxPooledBufferBytes = 1 << 20

// familyFilter parses only the lines of the listed metric families, or every line when all is
// set. With a cache, it reuses the parsed families of unchanged high-label lines.
type familyFilter struct {
	families map[string]struct{}
	all      bool
	cache    *familyCache
	readers  sync.Pool
	buffers  sync.Pool
}

func newFamilyFilter(families []string) *familyFilter {
	f := &familyFilter{families: make(map[string]struct{}, len(families))}
	for _, name := range families {
		f.families[name] = struct{}{}
	}
	f.readers.New = func() any { return bufio.NewReaderSize(nil, 64*1024) }
	f.buffers.New = func() any { return new(bytes.Buffer) }
	return f
}

func (f *familyFilter) parse(data io.Reader) (PrometheusMetricMap, error) {
	r := f.readers.Get().(*bufio.Reader)
	r.Reset(data)
	defer func() {
		r.Reset(nil)
		f.readers.Put(r)
	}()

	kept := f.buffers.Get().(*bytes.Buffer)
	kept.Reset()
	defer func() {
		if kept.Cap() <= maxPooledBufferBytes {
			f.buffers.Put(kept)
		}
	}()
	var long []byte // a line longer than the reader's buffer, assembled across reads
	var excluded map[string]struct{}
	var runs familyRuns
	for {
		line, err := r.ReadSlice('\n')
		if errors.Is(err, bufio.ErrBufferFull) {
			long = append(long, line...)
			continue
		}
		if long != nil {
			line = append(long, line...)
			long = nil
		}
		if f.all || f.keep(line, &excluded) {
			if f.cache != nil {
				runs.observe(line, kept.Len())
			}
			kept.Write(line)
			// The whole-response parse leaves an unterminated last line to the parser.
			if !f.all && len(line) > 0 && line[len(line)-1] != '\n' {
				kept.WriteByte('\n')
			}
		}
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}
	}
	if f.cache == nil {
		return parseMetrics(kept)
	}
	return f.cache.parse(kept.Bytes(), runs.finish(kept.Len()))
}

// keep reports whether a text-format line belongs to a listed family. A declared, unlisted
// family takes precedence over suffix matching for its samples.
func (f *familyFilter) keep(line []byte, excluded *map[string]struct{}) bool {
	kind, name, _ := lineHead(line)
	if kind == lineOther {
		return false
	}
	metadata := kind != lineSample
	if _, ok := f.families[string(name)]; ok {
		return true
	}
	if metadata {
		if f.matchesSuffix(name) {
			if *excluded == nil {
				*excluded = make(map[string]struct{})
			}
			(*excluded)[string(name)] = struct{}{}
		}
		return false
	}
	if _, ok := (*excluded)[string(name)]; ok {
		return false
	}
	return f.matchesSuffix(name)
}

func (f *familyFilter) matchesSuffix(name []byte) bool {
	for _, suffix := range sampleSuffixes {
		if bytes.HasSuffix(name, suffix) {
			if _, ok := f.families[string(name[:len(name)-len(suffix)])]; ok {
				return true
			}
		}
	}
	return false
}

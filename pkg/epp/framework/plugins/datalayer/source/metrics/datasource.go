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
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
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

// maxProxyAuthorityBytes reserves the scheme and authority of a proxy's absolute-form request target: "https://" + 253-byte host + ":65535". Only http scrapes use that form; https tunnels through CONNECT.
const maxProxyAuthorityBytes = len("https://") + 253 + len(":65535")

// maxRequestTargetBytes caps the request target (path, its query, '?' or '&', and the name[] query) so "GET ", " HTTP/1.1" and CRLF fit NGINX's default 8 KiB large_client_header_buffers.
const maxRequestTargetBytes = 8<<10 - len("GET  HTTP/1.1\r\n")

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
	// FilterByQueryParam (default true) appends Prometheus `name[]` query parameters naming the
	// families the bound extractors read; false sends only the `name[]` values in Path.
	// See the README for suffix expansion, size budget and unfiltered fallback.
	FilterByQueryParam bool `json:"filterByQueryParam"`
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

	var pathNames []string
	if u, err := url.Parse(cfg.Path); err == nil {
		pathNames = u.Query()["name[]"]
	}
	parser, observer, queryOpts := newMetricsPipeline(cfg.Families, pathNames, cfg.FilterByQueryParam, requestTargetBytes(cfg.Path, cfg.Scheme, cfg.ProxyURL))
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

// requestTargetBytes is the size of the configured path with its query plus the '?' or '&'
// that joins the name[] query, plus maxProxyAuthorityBytes for an http scrape through a proxy.
func requestTargetBytes(path, scheme, proxyURL string) int {
	proxied := proxyURL != "" && scheme == "http"
	if u, err := url.Parse(path); err == nil {
		path = u.RequestURI()
	}
	// The client sends a relative path such as "metrics" with a leading slash.
	if !strings.HasPrefix(path, "/") {
		path = "/" + path
	}
	n := len(path) + 1
	if proxied {
		n += maxProxyAuthorityBytes
	}
	return n
}

func defaultDataSourceConfigParams() *metricsDatasourceParams {
	return &metricsDatasourceParams{
		Scheme:             defaultMetricsScheme,
		Path:               defaultMetricsPath,
		InsecureSkipVerify: defaultMetricsInsecureSkipVerify,
		FilterByQueryParam: true,
	}
}

var textParsers = sync.Pool{New: func() any {
	return &pooledTextParser{parser: expfmt.NewTextParser(model.LegacyValidation)}
}}

// The parser can adopt a caller's bufio.Reader and retain its largest token.
// Reading through the wrapper gives it a private buffer and tracks input size.
type pooledTextParser struct {
	parser expfmt.TextParser
	input  io.Reader
	size   int
}

func (p *pooledTextParser) Read(b []byte) (int, error) {
	if p.input == nil {
		return 0, io.EOF
	}
	n, err := p.input.Read(b)
	p.size += n
	return n, err
}

func parseMetrics(data io.Reader) (PrometheusMetricMap, error) {
	p := textParsers.Get().(*pooledTextParser)
	p.input, p.size = data, 0
	families, err := p.parser.TextToMetricFamilies(p)
	if err == nil && p.size <= maxPooledBufferBytes {
		// An empty parse detaches the family map before the parser goes idle.
		p.input = nil
		_, _ = p.parser.TextToMetricFamilies(p)
		textParsers.Put(p)
	}
	return families, err
}

// FamilyReader is implemented by extractors that can name the metric families they read.
type FamilyReader interface {
	MetricFamilies() []string
}

// NewFilteringParser returns a parser and an HTTP source option that filters
// scrapes to the metric families declared by the bound extractors.
func NewFilteringParser() (func(io.Reader) (PrometheusMetricMap, error), http.Option) {
	return newMetricsParser(nil)
}

// EngineFamilyReader is a FamilyReader whose families depend on the endpoint's engine. The
// endpoint label labelKey names the engine. An endpoint whose label is empty, missing, or not a
// key of byEngine reads defaults; nil defaults means every family of MetricFamilies.
// EngineRequiredFamilies names, resolved the same way, the families a scrape of that engine
// must carry; a filtered scrape missing one is retried unfiltered.
type EngineFamilyReader interface {
	FamilyReader
	EngineFamilies() (labelKey string, defaults []string, byEngine map[string][]string)
	EngineRequiredFamilies() (defaults []string, byEngine map[string][]string)
}

// newMetricsParser returns the source's parser and the option that feeds it the bound
// extractors. The parser keeps the configured families and those the bound extractors declare.
// Without configured families, it parses the whole response while any bound extractor is not a
// FamilyReader. The parser reads at most maxResponseBytes from a response.
func newMetricsParser(families []string) (func(io.Reader) (PrometheusMetricMap, error), http.Option) {
	parser, observer, _ := newMetricsPipeline(families, nil, false, 0)
	return parser, observer
}

// engineReader holds the declarations of one bound EngineFamilyReader.
type engineReader struct {
	labelKey         string
	all              []string
	defaults         []string
	byEngine         map[string][]string
	requiredDefaults []string
	requiredByEngine map[string][]string
}

// families returns the reader's families for an engine; "" selects its defaults.
func (r engineReader) families(engine string) []string {
	if names, ok := r.byEngine[engine]; ok && engine != "" {
		return names
	}
	if r.defaults != nil {
		return r.defaults
	}
	return r.all
}

// required returns the families a scrape of an engine must carry; "" selects its defaults.
func (r engineReader) required(engine string) []string {
	if names, ok := r.requiredByEngine[engine]; ok && engine != "" {
		return names
	}
	return r.requiredDefaults
}

// engineQuery is the name[] query of one engine and the families its answer must carry.
type engineQuery struct {
	// encoded is the encoded name[] query; "" scrapes unfiltered.
	encoded  string
	required []string
}

// engineQueries holds the query of each engine, built once per bound extractor.
type engineQueries struct {
	labelKey string
	byEngine map[string]engineQuery
	defaults engineQuery
	// unionReaders is set when readers keyed by different labels share the union query; each
	// endpoint's required families then come from the engine each reader resolves for it.
	unionReaders []engineReader
}

// requiredFound returns how many distinct families the endpoint's answer must carry and how
// many of them m holds.
func (q *engineQueries) requiredFound(meta *fwkdl.EndpointMetadata, m PrometheusMetricMap) (found, total int) {
	if q.unionReaders == nil {
		required := q.lookup(meta).required
		for _, name := range required {
			if _, ok := m[name]; ok {
				found++
			}
		}
		return found, len(required)
	}
	engine := func(r engineReader) string {
		if meta == nil {
			return ""
		}
		return meta.Labels[r.labelKey]
	}
	for i, r := range q.unionReaders {
		required := r.required(engine(r))
		for j, name := range required {
			seen := slices.Contains(required[:j], name)
			for _, prev := range q.unionReaders[:i] {
				seen = seen || slices.Contains(prev.required(engine(prev)), name)
			}
			if seen {
				continue
			}
			total++
			if _, ok := m[name]; ok {
				found++
			}
		}
	}
	return found, total
}

// lookup resolves an endpoint's query as Extract resolves its engine: a non-empty label naming
// a known engine selects it, anything else the defaults.
func (q *engineQueries) lookup(meta *fwkdl.EndpointMetadata) engineQuery {
	if meta != nil && q.labelKey != "" {
		if engine := meta.Labels[q.labelKey]; engine != "" {
			if eq, ok := q.byEngine[engine]; ok {
				return eq
			}
		}
	}
	return q.defaults
}

// encodeNameQuery encodes the name[] query of names, or returns "" when the request target,
// the configured path and query (targetBytes, separator included) plus the encoded query,
// exceeds maxRequestTargetBytes so that engine is scraped unfiltered.
func encodeNameQuery(engine string, names []string, targetBytes int) string {
	enc := buildNameQueryValues(names).Encode()
	if targetBytes+len(enc) > maxRequestTargetBytes {
		log.Log.V(logutil.DEFAULT).Info("Prometheus name[] request target exceeds the size budget, scraping unfiltered",
			"engine", engine, "bytes", targetBytes+len(enc), "maxBytes", maxRequestTargetBytes)
		return ""
	}
	return enc
}

// buildEngineQueries builds the name[] query of every engine the readers know. Each engine's
// query holds the extras and the readers' families for that engine. Without engine readers, or
// when they disagree on the label key, every endpoint gets the union of declared families; the
// families its answer must carry come from the engine each reader resolves for it.
func buildEngineQueries(declared, extras []string, readers []engineReader, targetBytes int) *engineQueries {
	if len(buildNameQueryValues(declared)) == 0 {
		return nil
	}
	union := func() *engineQueries {
		return &engineQueries{defaults: engineQuery{encoded: encodeNameQuery("", declared, targetBytes)}}
	}
	if len(readers) == 0 {
		return union()
	}
	engines := map[string]struct{}{}
	for _, r := range readers {
		// shortcut: readers keyed by different labels share the union query; split per reader if that setup appears.
		if r.labelKey != readers[0].labelKey {
			q := union()
			q.unionReaders = readers
			return q
		}
		for engine := range r.byEngine {
			engines[engine] = struct{}{}
		}
		for engine := range r.requiredByEngine {
			engines[engine] = struct{}{}
		}
	}
	build := func(engine string) engineQuery {
		names := slices.Clone(extras)
		required := make([]string, 0, len(readers))
		for _, r := range readers {
			names = append(names, r.families(engine)...)
			required = append(required, r.required(engine)...)
		}
		slices.Sort(required)
		return engineQuery{encoded: encodeNameQuery(engine, names, targetBytes), required: slices.Compact(required)}
	}
	q := &engineQueries{labelKey: readers[0].labelKey, defaults: build("")}
	q.byEngine = make(map[string]engineQuery, len(engines))
	for engine := range engines {
		if engine != "" {
			q.byEngine[engine] = build(engine)
		}
	}
	return q
}

// newMetricsPipeline constructs the streaming family parser, extractor observer,
// and optional Prometheus `name[]` query parameter options. pathNames are the name[]
// values the configured path already sends.
func newMetricsPipeline(families, pathNames []string, filterByQueryParam bool, targetBytes int) (func(io.Reader) (PrometheusMetricMap, error), http.Option, []http.Option) {
	var (
		filter   atomic.Pointer[familyFilter]
		queries  atomic.Pointer[engineQueries]
		declared = slices.Clone(families)
		extras   = slices.Clone(families)
		readers  []engineReader
		opaque   bool
		cache    = newFamilyCache()
		whole    = newFamilyFilter(nil)
	)
	whole.all, whole.cache = true, cache
	newFilter := func(names []string) *familyFilter {
		f := newFamilyFilter(names)
		f.cache = cache
		if filterByQueryParam {
			f.requested = requestedNames(names, pathNames, readers)
		}
		return f
	}
	updateQueryParams := func() {
		if filterByQueryParam && !opaque {
			queries.Store(buildEngineQueries(declared, extras, readers, targetBytes))
		} else {
			queries.Store(nil)
		}
	}
	if len(declared) > 0 {
		filter.Store(newFilter(declared))
	}
	updateQueryParams()

	parseScrape := func(data io.Reader, checkIgnored bool) (PrometheusMetricMap, bool, error) {
		data = io.LimitReader(data, maxResponseBytes)
		if f := filter.Load(); f != nil {
			return f.parse(data, checkIgnored)
		}
		return whole.parse(data, checkIgnored)
	}
	parser := func(data io.Reader) (PrometheusMetricMap, error) {
		m, _, err := parseScrape(data, false)
		return m, err
	}
	// AppendExtractor serializes the observer calls.
	observer := func(ext fwkplugin.Plugin) {
		reader, ok := ext.(FamilyReader)
		if !ok {
			if len(families) == 0 {
				opaque = true
				filter.Store(nil)
			}
			updateQueryParams()
			return
		}
		all := reader.MetricFamilies()
		declared = append(declared, all...)
		if er, ok := reader.(EngineFamilyReader); ok {
			labelKey, defaults, byEngine := er.EngineFamilies()
			requiredDefaults, requiredByEngine := er.EngineRequiredFamilies()
			readers = append(readers, engineReader{
				labelKey: labelKey, all: all, defaults: defaults, byEngine: byEngine,
				requiredDefaults: requiredDefaults, requiredByEngine: requiredByEngine,
			})
		} else {
			extras = append(extras, all...)
		}
		if !opaque && len(declared) > 0 {
			filter.Store(newFilter(declared))
		}
		updateQueryParams()
	}

	var queryOpts []http.Option
	if filterByQueryParam {
		queryOpts = append(queryOpts,
			http.WithFilterIgnoredParser(func(data io.Reader) (any, bool, error) { return parseScrape(data, true) }),
			http.WithRawQueryProvider(func(meta *fwkdl.EndpointMetadata) string {
				if q := queries.Load(); q != nil {
					return q.lookup(meta).encoded
				}
				return ""
			}),
			// An empty answer, or one missing a family the endpoint's engine must report, means
			// the server ignored name[] or applied it incorrectly; the source then scrapes unfiltered.
			http.WithRetryUnfilteredOnEmpty(func(meta *fwkdl.EndpointMetadata, parsed any) (int, bool) {
				m, ok := parsed.(PrometheusMetricMap)
				if !ok {
					return 0, true
				}
				var found, total int
				if q := queries.Load(); q != nil {
					found, total = q.requiredFound(meta, m)
				}
				return found, len(m) > 0 && found == total
			}),
		)
	}
	return parser, http.WithExtractorObserver(observer), queryOpts
}

// querySuffixes are the sample-name suffixes sent with each declared name. prometheus_client
// matches name[] against exact sample names and client_golang against family names, and a
// declared name alone does not tell a gauge from a counter or histogram, so every declared
// name is requested with each suffix.
var querySuffixes = []string{"_total", "_bucket", "_sum", "_count"}

// buildNameQueryValues returns the sorted name[] values of names: each name, the name with
// every querySuffixes suffix, and for a name ending in _bucket, _sum or _count its parent
// family name and the parent's _bucket, _sum and _count samples, which a server filtering by
// sample name would otherwise drop. _total is never stripped, since a counter's family keeps it.
func buildNameQueryValues(names []string) url.Values {
	seen := make(map[string]struct{}, len(names)*(len(querySuffixes)+2))
	var unique []string
	add := func(n string) {
		if _, ok := seen[n]; !ok {
			seen[n] = struct{}{}
			unique = append(unique, n)
		}
	}
	for _, n := range names {
		n = strings.TrimSpace(n)
		if n == "" {
			continue
		}
		add(n)
		for _, s := range querySuffixes {
			add(n + s)
		}
		for _, s := range sampleSuffixes {
			if parent, ok := strings.CutSuffix(n, string(s)); ok && parent != "" {
				add(parent)
				for _, sibling := range sampleSuffixes {
					add(parent + string(sibling))
				}
			}
		}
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

// requestedNames returns every name[] value any endpoint can send: those of the declared names,
// of each engine reader's per-engine families, and of the path's own, expanded alike because a
// server filtering by family name answers a path name[] with its suffixed samples.
func requestedNames(declared, pathNames []string, readers []engineReader) map[string]struct{} {
	names := slices.Concat(declared, pathNames)
	for _, r := range readers {
		names = append(names, r.defaults...)
		for _, families := range r.byEngine {
			names = append(names, families...)
		}
	}
	set := map[string]struct{}{}
	for _, v := range buildNameQueryValues(names)["name[]"] {
		set[v] = struct{}{}
	}
	return set
}

// maxPooledBufferBytes is the largest kept-lines buffer returned to the pool, so a buffer grown by a
// large response is not held between scrapes.
const maxPooledBufferBytes = 1 << 20

// familyFilter parses only the lines of the listed metric families, or every line when all is
// set. With a cache, it reuses the parsed families of unchanged high-label lines.
type familyFilter struct {
	families map[string]struct{}
	// requested, when set, holds every name[] value sent; parse flags a dropped sample outside it.
	requested map[string]struct{}
	all       bool
	cache     *familyCache
	readers   sync.Pool
	buffers   sync.Pool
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

// parse also reports, when checkIgnored is set, whether it dropped a line no name[] value asked
// for, which means the server ignored name[]. The flag is local because parse runs concurrently.
func (f *familyFilter) parse(data io.Reader, checkIgnored bool) (PrometheusMetricMap, bool, error) {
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
	capped, _ := data.(*io.LimitedReader)
	var long []byte // a line longer than the reader's buffer, assembled across reads
	var excluded map[string]struct{}
	var runs familyRuns
	ignored := false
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
		// A response that fills the cap may be cut anywhere: inside a sample, after its indent, or
		// right after a newline. Fail the scrape rather than parse what is left. Checked before
		// keep, which would drop a line cut inside its name.
		if err == io.EOF && capped != nil && capped.N == 0 {
			return nil, false, fmt.Errorf("metrics response reached the %d-byte cap and may be cut: %w", maxResponseBytes, io.ErrUnexpectedEOF)
		}
		keep := f.all
		var kind lineKind
		var name []byte
		if !keep {
			kind, name, _ = lineHead(line)
			keep = f.keep(kind, name, &excluded)
		}
		if keep {
			if f.cache != nil {
				runs.observe(line, kept.Len())
			}
			kept.Write(line)
			// The whole-response parse leaves an unterminated last line to the parser.
			if !f.all && len(line) > 0 && line[len(line)-1] != '\n' {
				kept.WriteByte('\n')
			}
		} else if checkIgnored && !ignored && f.requested != nil && kind == lineSample {
			// Only samples count: prometheus_client keeps the metadata of a requested sample's family.
			// The request already carries each declared name with every sample suffix.
			_, requested := f.requested[string(name)]
			ignored = !requested
		}
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, false, err
		}
	}
	var m PrometheusMetricMap
	var err error
	if f.cache == nil {
		m, err = parseMetrics(kept)
	} else {
		m, err = f.cache.parse(kept.Bytes(), runs.finish(kept.Len()))
	}
	return m, ignored, err
}

// keep reports whether a text-format line belongs to a listed family. A declared, unlisted
// family takes precedence over suffix matching for its samples.
func (f *familyFilter) keep(kind lineKind, name []byte, excluded *map[string]struct{}) bool {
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

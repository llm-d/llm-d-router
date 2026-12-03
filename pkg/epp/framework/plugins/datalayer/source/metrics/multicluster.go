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
	"encoding/json"
	"errors"

	dto "github.com/prometheus/client_model/go"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/http"
)

const (
	// MultiClusterMetricsDataSourceType scrapes like the pod metrics source. A distinct type
	// lets a config pair it with the multicluster extractor, separate from the pod pipeline.
	MultiClusterMetricsDataSourceType = "multicluster-metrics-data-source"

	// defaultMultiClusterScheme is https, not the pod source's http: a cross-cluster scrape
	// crosses a trust boundary, so it is encrypted and verified by default.
	defaultMultiClusterScheme = "https"

	// MetricsPathsLabel lists a cluster's metrics paths, one per EPP pool (e.g. "/metrics/prefill,/metrics/decode").
	MetricsPathsLabel = "metricsPaths"
)

// NewHTTPMultiClusterMetricsDataSource constructs the source with the given scheme and path.
// Use directly in tests to bypass JSON parameter marshaling.
func NewHTTPMultiClusterMetricsDataSource(scheme, path, name string) (*http.HTTPDataSource[PrometheusMetricMap], error) {
	parser, observer := newMetricsParser(nil)
	return http.NewHTTPDataSource(scheme, path, http.TLSOptions{},
		MultiClusterMetricsDataSourceType, name, parser, observer, http.WithEndpointPaths(MetricsPathsLabel, mergeMetricMaps))
}

// MultiClusterMetricsDataSourceFactory instantiates the source. Unlike the pod source it
// verifies the peer's certificate by default, given the cross-cluster trust boundary. Set
// a caCertPath (or insecureSkipVerify) for a private cluster CA. Endpoint targeting is
// unchanged from the pod source.
func MultiClusterMetricsDataSourceFactory(name string, parameters *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	cfg := &metricsDatasourceParams{Scheme: defaultMultiClusterScheme, Path: defaultMetricsPath}

	if parameters != nil { // overlay the defaults with configured values
		if err := parameters.Decode(cfg); err != nil {
			return nil, err
		}
	}

	// The port override would replace a peer's metricsAddress host with its routable address.
	if cfg.Port != nil {
		return nil, errors.New("port is not supported by " + MultiClusterMetricsDataSourceType +
			"; set metricsAddress and metricsPort labels on the discovered endpoint instead")
	}

	intervalOpt, err := http.ParseIntervalOption(cfg.Interval)
	if err != nil {
		return nil, err
	}
	parser, observer := newMetricsParser(cfg.Families)
	return http.NewHTTPDataSource(cfg.Scheme, cfg.Path,
		http.TLSOptions{
			SkipVerify:     cfg.InsecureSkipVerify,
			CACertPath:     cfg.CACertPath,
			ClientCertPath: cfg.ClientCertPath,
			ClientKeyPath:  cfg.ClientKeyPath,
		},
		MultiClusterMetricsDataSourceType, name, parser, intervalOpt, observer,
		http.WithEndpointPaths(MetricsPathsLabel, mergeMetricMaps))
}

// mergeMetricMaps appends from's series to into's, without changing either (the parser may cache them).
func mergeMetricMaps(into, from any) any {
	a, _ := into.(PrometheusMetricMap)
	b, _ := from.(PrometheusMetricMap)
	out := make(PrometheusMetricMap, len(a)+len(b))
	for name, family := range a {
		out[name] = family
	}
	for name, family := range b {
		prev, ok := out[name]
		if !ok {
			out[name] = family
			continue
		}
		metrics := make([]*dto.Metric, 0, len(prev.GetMetric())+len(family.GetMetric()))
		metrics = append(append(metrics, prev.GetMetric()...), family.GetMetric()...)
		out[name] = &dto.MetricFamily{Name: prev.Name, Help: prev.Help, Type: prev.Type, Unit: prev.Unit, Metric: metrics}
	}
	return out
}

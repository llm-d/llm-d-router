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

// Package health provides health-data-source, a polling data source that
// probes a health URL on every endpoint. A poll succeeds when the endpoint
// answers 200 OK; the body is not parsed. The datalayer collector records each
// poll outcome, which the endpoint-health-filter reads through its pollSource.
package health

import (
	"encoding/json"
	"fmt"
	"io"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/http"
)

// HealthDataSourceType is the plugin type of the health data source.
const HealthDataSourceType = "health-data-source"

// Default values for the health data source configuration.
const (
	defaultHealthScheme             = "http"
	defaultHealthPath               = "/health"
	defaultHealthInsecureSkipVerify = true
)

// maxResponseBytes caps the health response body read from one probe. The
// body is discarded; reading it lets the connection be reused.
const maxResponseBytes = 64 << 10 // 64 KiB

// Status is the payload of a successful health poll. It carries no data: the
// poll outcome alone is the signal.
type Status struct{}

// healthDatasourceParams holds the configuration parameters for the health
// data source plugin, set under the plugin's `parameters` field in the
// EndpointPickerConfig.
type healthDatasourceParams struct {
	// Scheme is the protocol scheme of the probe, "http" or "https".
	Scheme string `json:"scheme"`
	// Path is the URL path probed on every endpoint, for example "/health". It
	// may carry a query string.
	Path string `json:"path"`
	// Port, when set, overrides the endpoint's inference port for probes.
	Port *int `json:"port,omitempty"`
	// InsecureSkipVerify defines whether the endpoint's certificate is verified.
	InsecureSkipVerify bool `json:"insecureSkipVerify"`
	// CACertPath is an optional PEM CA bundle to verify the endpoint's certificate.
	CACertPath string `json:"caCertPath"`
	// ClientCertPath and ClientKeyPath present a client certificate for mTLS.
	// Both set together.
	ClientCertPath string `json:"clientCertPath"`
	ClientKeyPath  string `json:"clientKeyPath"`
	// ProxyURL sends probes through this HTTP proxy instead of dialing the
	// endpoint, for endpoints reachable only through a proxy, such as a sidecar
	// that adds mTLS.
	ProxyURL string `json:"proxyURL,omitempty"`
	// Interval is the probe period (e.g. "2s"). Rounded to the nearest multiple
	// of --refresh-metrics-interval. Empty or omitted means every base tick.
	Interval string `json:"interval"`
	// SharedScrapeTTL (e.g. "500ms") lets endpoints that resolve to the same
	// probe URL, such as the data-parallel ranks of one model server, share one
	// probe per TTL. Must be shorter than Interval. Empty disables sharing.
	SharedScrapeTTL string `json:"sharedScrapeTTL,omitempty"`
}

// NewHTTPHealthDataSource constructs a health data source with the given
// scheme and path. InsecureSkipVerify defaults to true, matching the factory
// default. Use it in tests to bypass JSON parameter decoding.
func NewHTTPHealthDataSource(scheme, path, name string, opts ...http.Option) (*http.HTTPDataSource[Status], error) {
	opts = append([]http.Option{http.WithUseInferenceEndpoint()}, opts...)
	return http.NewHTTPDataSource(scheme, path, http.TLSOptions{SkipVerify: defaultHealthInsecureSkipVerify},
		HealthDataSourceType, name, parseHealth, opts...)
}

// HealthDataSourceFactory instantiates the health data source plugins
// specified in a configuration.
func HealthDataSourceFactory(name string, parameters *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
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

	// Probe the model server's inference address, not MetricsHost, which some
	// discovery modes point at a separate metrics listener.
	opts := []http.Option{http.WithUseInferenceEndpoint(), intervalOpt, proxyOpt, sharedOpt}
	if cfg.Port != nil {
		opts = append(opts, http.WithPortOverride(*cfg.Port))
	}

	return http.NewHTTPDataSource(cfg.Scheme, cfg.Path,
		http.TLSOptions{
			SkipVerify:     cfg.InsecureSkipVerify,
			CACertPath:     cfg.CACertPath,
			ClientCertPath: cfg.ClientCertPath,
			ClientKeyPath:  cfg.ClientKeyPath,
		},
		HealthDataSourceType, name, parseHealth, opts...)
}

func defaultDataSourceConfigParams() *healthDatasourceParams {
	return &healthDatasourceParams{
		Scheme:             defaultHealthScheme,
		Path:               defaultHealthPath,
		InsecureSkipVerify: defaultHealthInsecureSkipVerify,
	}
}

// parseHealth discards the body of a 200 OK response. The HTTP client fails
// the poll for any other status before the parser runs.
func parseHealth(data io.Reader) (Status, error) {
	if _, err := io.Copy(io.Discard, io.LimitReader(data, maxResponseBytes)); err != nil {
		return Status{}, fmt.Errorf("failed to read health response body: %w", err)
	}
	return Status{}, nil
}

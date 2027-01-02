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

package models

import (
	"encoding/json"
	"fmt"
	"io"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	extmodels "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/models"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/http"
)

const ModelsDataSourceType = "models-data-source"

// Default values for the models data source configuration.
const (
	defaultModelsScheme             = "http"
	defaultModelsInsecureSkipVerify = true
)

// modelsDatasourceParams holds the configuration parameters for the models data source plugin.
// These values can be specified in the EndpointPickerConfig under the plugin's `parameters` field.
type modelsDatasourceParams struct {
	// Scheme defines the protocol scheme used in models retrieval (e.g., "http").
	Scheme string `json:"scheme"`
	// Path defines the URL path used in models retrieval (e.g., "/v1/models").
	Path string `json:"path"`
	// InsecureSkipVerify defines whether model server certificate should be verified or not.
	InsecureSkipVerify bool `json:"insecureSkipVerify"`
	// CACertPath is an optional PEM CA bundle to verify the scrape target cert.
	CACertPath string `json:"caCertPath"`
	// ClientCertPath and ClientKeyPath present a client certificate for mTLS, so the scrape
	// target can require+verify the client.
	ClientCertPath string `json:"clientCertPath"`
	ClientKeyPath  string `json:"clientKeyPath"`
	// Interval is the scrape period (e.g. "5s"). Rounded to the nearest multiple
	// of --refresh-metrics-interval. Empty or omitted means every base tick.
	Interval string `json:"interval"`
	// SharedScrapeTTL defaults to "auto", which shares polls by URL and scrape
	// slot. A duration requires Interval and must be shorter than it. Empty
	// or "0s" disables sharing.
	SharedScrapeTTL string `json:"sharedScrapeTTL,omitempty"`
}

// NewHTTPModelsDataSource constructs a ModelsDataSource with the given scheme and path.
// InsecureSkipVerify defaults to true, matching the factory default.
func NewHTTPModelsDataSource(scheme, path, name string) (*http.HTTPDataSource[*extmodels.ModelResponse], error) {
	return newHTTPModelsDataSource(scheme, path, name)
}

// NewDefaultHTTPModelsDataSource constructs the default source used by models-responder.
func NewDefaultHTTPModelsDataSource(name string) (*http.HTTPDataSource[*extmodels.ModelResponse], error) {
	return newHTTPModelsDataSource(defaultModelsScheme, reqcommon.PathModels, name, http.WithAutoSharedScrape())
}

func newHTTPModelsDataSource(scheme, path, name string, opts ...http.Option) (*http.HTTPDataSource[*extmodels.ModelResponse], error) {
	opts = append(opts, http.WithUseInferenceEndpoint(), http.WithAuthorization(reqcommon.VLLMAPIKeyAuthorization()))
	return http.NewHTTPDataSource(scheme, path,
		http.TLSOptions{SkipVerify: defaultModelsInsecureSkipVerify},
		ModelsDataSourceType, name, parseModels, opts...)
}

// ModelDataSourceFactory is a factory function used to instantiate data layer's
// models data source plugins specified in a configuration.
func ModelDataSourceFactory(name string, parameters *json.Decoder, _ plugin.Handle) (plugin.Plugin, error) {
	cfg := defaultDataSourceConfigParams()
	if parameters != nil { // overlay the defaults with configured values
		if err := parameters.Decode(cfg); err != nil {
			return nil, err
		}
	}
	if cfg.Scheme != "http" && cfg.Scheme != "https" {
		return nil, fmt.Errorf("unsupported scheme: %s", cfg.Scheme)
	}

	intervalOpt, err := http.ParseIntervalOption(cfg.Interval)
	if err != nil {
		return nil, err
	}

	sharedOpt, err := http.ParseSharedScrapeMode(cfg.SharedScrapeTTL)
	if err != nil {
		return nil, err
	}

	// Query the model server's inference address, not MetricsHost, which some
	// discovery modes point at a separate metrics listener.
	ds, err := http.NewHTTPDataSource(cfg.Scheme, cfg.Path,
		http.TLSOptions{
			SkipVerify:     cfg.InsecureSkipVerify,
			CACertPath:     cfg.CACertPath,
			ClientCertPath: cfg.ClientCertPath,
			ClientKeyPath:  cfg.ClientKeyPath,
		},
		ModelsDataSourceType, name, parseModels, http.WithUseInferenceEndpoint(), intervalOpt, sharedOpt,
		http.WithAuthorization(reqcommon.VLLMAPIKeyAuthorization()))
	if err != nil {
		return nil, fmt.Errorf("failed to create HTTP data source: %w", err)
	}
	return ds, nil
}

func defaultDataSourceConfigParams() *modelsDatasourceParams {
	return &modelsDatasourceParams{
		Scheme:             defaultModelsScheme,
		Path:               reqcommon.PathModels,
		InsecureSkipVerify: defaultModelsInsecureSkipVerify,
		SharedScrapeTTL:    http.SharedScrapeAuto,
	}
}

func parseModels(data io.Reader) (*extmodels.ModelResponse, error) {
	body, err := io.ReadAll(data)
	if err != nil {
		return nil, fmt.Errorf("failed to read response body: %v", err)
	}
	var modelsResponse extmodels.ModelResponse
	if err := json.Unmarshal(body, &modelsResponse); err != nil {
		return nil, err
	}
	return &modelsResponse, nil
}

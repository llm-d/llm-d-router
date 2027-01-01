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
	// Port, when set, overrides the endpoint's inference port for models retrieval.
	// Use when the model server serves /v1/models on a port other than the InferencePool target port.
	// The override applies to every endpoint of the source.
	Port *int `json:"port,omitempty"`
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
	// SharedScrapeTTL (e.g. "2s") lets endpoints that resolve to the same
	// models URL, such as the data-parallel ranks of one model server, share one
	// scrape per TTL. Must be shorter than Interval. Empty disables sharing.
	SharedScrapeTTL string `json:"sharedScrapeTTL,omitempty"`
}

// NewHTTPModelsDataSource constructs a ModelsDataSource with the given scheme and path.
// InsecureSkipVerify defaults to true, matching the factory default.
func NewHTTPModelsDataSource(scheme, path, name string) (*http.HTTPDataSource[*extmodels.ModelResponse], error) {
	return http.NewHTTPDataSource(scheme, path,
		http.TLSOptions{SkipVerify: defaultModelsInsecureSkipVerify},
		ModelsDataSourceType, name, parseModels, http.WithUseInferenceEndpoint(),
		http.WithAuthorization(reqcommon.VLLMAPIKeyAuthorization()))
}

// NewDefaultHTTPModelsDataSource constructs the default source used by models-responder.
func NewDefaultHTTPModelsDataSource(name string) (*http.HTTPDataSource[*extmodels.ModelResponse], error) {
	return NewHTTPModelsDataSource(defaultModelsScheme, reqcommon.PathModels, name)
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
	if cfg.Port != nil && (*cfg.Port < 1 || *cfg.Port > 65535) {
		return nil, fmt.Errorf("invalid port %d: must be between 1 and 65535", *cfg.Port)
	}

	intervalOpt, err := http.ParseIntervalOption(cfg.Interval)
	if err != nil {
		return nil, err
	}

	sharedOpt, err := http.ParseSharedScrapeOption(cfg.SharedScrapeTTL)
	if err != nil {
		return nil, err
	}

	// Query the model server's inference host, not MetricsHost, which some
	// discovery modes point at a separate metrics listener.
	opts := []http.Option{
		http.WithUseInferenceEndpoint(), intervalOpt, sharedOpt,
		http.WithAuthorization(reqcommon.VLLMAPIKeyAuthorization()),
	}
	if cfg.Port != nil {
		opts = append(opts, http.WithPortOverride(*cfg.Port))
	}
	ds, err := http.NewHTTPDataSource(cfg.Scheme, cfg.Path,
		http.TLSOptions{
			SkipVerify:     cfg.InsecureSkipVerify,
			CACertPath:     cfg.CACertPath,
			ClientCertPath: cfg.ClientCertPath,
			ClientKeyPath:  cfg.ClientKeyPath,
		},
		ModelsDataSourceType, name, parseModels, opts...)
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

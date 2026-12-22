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

package eppsplit

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/trafficsplit"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

const (
	// DefaultHeader carries the chosen EPP version on every gateway hop.
	DefaultHeader = "x-llm-d-epp-version"
	// DefaultVersion receives the share no percent lists.
	DefaultVersion = "stable"
)

// Split names the version each request goes to.
type Split struct {
	// Default is the version for the share no percent lists. Defaults to
	// "stable".
	Default string `json:"default,omitempty"`
	// Percent fixes the percent of sessions a version receives. The rest
	// goes to Default.
	Percent map[string]float64 `json:"percent,omitempty"`
	// Routes send matching requests to a version, ahead of Percent. The
	// first match applies. Header defaults to the fairness ID, and then also
	// matches its deprecated name x-gateway-inference-fairness-id.
	Routes []trafficsplit.Route `json:"routes,omitempty"`

	// shares holds each version with a positive share, the rest on Default;
	// validate fills it.
	shares map[string]float64
}

// Config is the epp-split step's params.
type Config struct {
	Split
	// Header carries the chosen version on every gateway hop. The gateway
	// routes on it. Defaults to x-llm-d-epp-version.
	Header string `json:"header,omitempty"`
	// SessionHeaders key the sticky pick, first present wins. Without one,
	// the conversation up to its first user message keys it, and a request
	// with neither is drawn at random. The conversation is read from the JSON
	// body only, so a gRPC request needs a session header to stay on one
	// version. Defaults to [x-session-id].
	SessionHeaders []string `json:"session_headers,omitempty"`
}

func parseConfig(params map[string]any) (*Config, error) {
	clean := make(map[string]any, len(params))
	for k, v := range params {
		clean[k] = v
	}
	// The entrypoint injects connector and format defaults into every
	// step's params; they are not epp-split settings.
	delete(clean, steps.ParamKVConnector)
	delete(clean, steps.ParamECConnector)
	delete(clean, config.ParamWorkerFormat)
	delete(clean, config.ParamUseOpenAIFormat)

	raw, err := json.Marshal(clean)
	if err != nil {
		return nil, fmt.Errorf("invalid params: %w", err)
	}
	var cfg Config
	if err := strictDecode(raw, &cfg); err != nil {
		return nil, fmt.Errorf("invalid params: %w", err)
	}
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	return &cfg, nil
}

func (c *Config) validate() error {
	c.Header = strings.ToLower(c.Header)
	if c.Header == "" {
		c.Header = DefaultHeader
	}
	if len(c.SessionHeaders) == 0 {
		c.SessionHeaders = []string{reqcommon.SessionIDHeaderKey}
	}
	for i, h := range c.SessionHeaders {
		if h == "" {
			return fmt.Errorf("session_headers[%d] must not be empty", i)
		}
	}
	return c.Split.validate()
}

func (s *Split) validate() error {
	if s.Default == "" {
		s.Default = DefaultVersion
	}
	for i := range s.Routes {
		route := &s.Routes[i]
		if route.To == "" {
			return fmt.Errorf("routes[%d].to must name a version", i)
		}
		if err := route.Validate(fmt.Sprintf("routes[%d]", i), metadata.FlowFairnessIDKey); err != nil {
			return err
		}
	}
	if err := trafficsplit.ValidatePercent("percent", s.Percent); err != nil {
		return err
	}
	s.shares = make(map[string]float64, len(s.Percent)+1)
	sum := 0.0
	for version, percent := range s.Percent {
		sum += percent
		if percent > 0 {
			s.shares[version] = percent
		}
	}
	if rest := 100 - sum; rest > trafficsplit.PercentRoundoff {
		s.shares[s.Default] += rest
	}
	return nil
}

func strictDecode(raw []byte, out any) error {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	return dec.Decode(out)
}

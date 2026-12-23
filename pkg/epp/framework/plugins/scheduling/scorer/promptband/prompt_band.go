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

// Package promptband provides a minimal request-length band scorer. It exists to prove the
// custom-plugin path in BLIS before the endpoint-label-aware GLM short/long policy is added.
package promptband

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requestcontrol/dataproducer/tokenizer"
)

const PromptBandType = "prompt-band"

type parameters struct {
	Min int `json:"min"`
	Max int `json:"max"`
}

// PromptBand scores every endpoint the same: 1 when the request's prompt length is inside the
// configured band, 0 otherwise. It reads only the tokenized prompt length, which BLIS produces.
type PromptBand struct {
	typedName plugin.TypedName
	min, max  int
}

var _ scheduling.Scorer = &PromptBand{}
var _ plugin.ConsumerPlugin = &PromptBand{}

// Factory builds a PromptBand from its EndpointPickerConfig parameters.
func Factory(name string, raw *json.Decoder, _ plugin.Handle) (plugin.Plugin, error) {
	p := parameters{Min: 0, Max: 1 << 30}
	if raw != nil {
		if err := raw.Decode(&p); err != nil {
			return nil, fmt.Errorf("prompt-band: %w", err)
		}
	}
	if p.Min < 0 || p.Max < p.Min {
		return nil, fmt.Errorf("prompt-band: invalid range %d-%d", p.Min, p.Max)
	}
	return &PromptBand{
		typedName: plugin.TypedName{Type: PromptBandType, Name: name},
		min:       p.Min,
		max:       p.Max,
	}, nil
}

// TypedName returns the plugin type and instance name.
func (p *PromptBand) TypedName() plugin.TypedName { return p.typedName }

// Category returns the preference category of the scorer.
func (p *PromptBand) Category() scheduling.ScorerCategory { return scheduling.Affinity }

// Consumes declares the tokenized prompt produced by the tokenizer producer.
func (p *PromptBand) Consumes() plugin.DataDependencies {
	return plugin.DataDependencies{
		Required: map[plugin.DataKey]any{
			tokenproducer.TokenizedPromptDataKey: scheduling.TokenizedRequest{},
		},
	}
}

// Score gives every endpoint 1.0 when the prompt length is in band and 0.0 otherwise.
func (p *PromptBand) Score(_ context.Context, request *scheduling.InferenceRequest, endpoints []scheduling.Endpoint) map[scheduling.Endpoint]float64 {
	n := 0
	if request != nil && request.Body != nil && request.Body.TokenizedRequest != nil {
		n = request.Body.TokenizedRequest.TokenCount()
	}
	inBand := n >= p.min && n <= p.max

	out := make(map[scheduling.Endpoint]float64, len(endpoints))
	for _, endpoint := range endpoints {
		if inBand {
			out[endpoint] = 1.0
		} else {
			out[endpoint] = 0.0
		}
	}
	return out
}

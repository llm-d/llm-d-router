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

package promptband

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

func endpoint(name string) scheduling.Endpoint {
	return scheduling.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:      k8stypes.NamespacedName{Namespace: "default", Name: name},
		Address: "10.0.0.1",
	}, nil, nil)
}

func requestWithPrompt(tokens int) *scheduling.InferenceRequest {
	return &scheduling.InferenceRequest{
		RequestID: "test-request",
		Body: &fwkrh.InferenceRequestBody{
			TokenizedRequest: &fwkrh.TokenizedRequest{
				Prompts: []fwkrh.PromptTokens{{TokenIDs: make([]uint32, tokens)}},
			},
		},
	}
}

func TestFactoryAndScore(t *testing.T) {
	decoder := json.NewDecoder(strings.NewReader(`{"min": 100, "max": 200}`))
	p, err := Factory("band", decoder, nil)
	require.NoError(t, err)

	band, ok := p.(*PromptBand)
	require.True(t, ok)
	assert.Equal(t, scheduling.Affinity, band.Category())

	eps := []scheduling.Endpoint{endpoint("a"), endpoint("b")}
	inside := band.Score(context.Background(), requestWithPrompt(150), eps)
	assert.Len(t, inside, 2)
	for _, score := range inside {
		assert.Equal(t, 1.0, score)
	}

	outside := band.Score(context.Background(), requestWithPrompt(50), eps)
	assert.Len(t, outside, 2)
	for _, score := range outside {
		assert.Equal(t, 0.0, score)
	}

	unknown := band.Score(context.Background(), &scheduling.InferenceRequest{RequestID: "no-body"}, eps)
	for _, score := range unknown {
		assert.Equal(t, 0.0, score)
	}
}

func TestFactoryRejectsInvalidRange(t *testing.T) {
	decoder := json.NewDecoder(strings.NewReader(`{"min": 10, "max": 5}`))
	_, err := Factory("band", decoder, nil)
	require.Error(t, err)
}

func TestConsumesTokenizedPrompt(t *testing.T) {
	decoder := json.NewDecoder(strings.NewReader(`{}`))
	p, err := Factory("band", decoder, nil)
	require.NoError(t, err)

	deps := p.(*PromptBand).Consumes()
	require.Len(t, deps.Required, 1)
}

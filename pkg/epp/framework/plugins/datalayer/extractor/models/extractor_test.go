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
	"context"
	"fmt"
	"testing"

	"github.com/google/go-cmp/cmp"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrmodels "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/models"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// A model server reports its served models on /v1/models. The extractor pins
// those names so a flood of request-body names cannot fold a served model to
// other.
func TestExtractorPinsServedModelNames(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)

	extPlugin, err := ModelServerExtractorFactory("test-extractor", nil, nil)
	if err != nil {
		t.Fatalf("failed to create extractor: %v", err)
	}
	extractor := extPlugin.(*ModelExtractor)
	ep := fwkdl.NewEndpoint(nil, nil)

	const servedModel = "fake-model"
	err = extractor.Extract(context.Background(), fwkdl.PollInput[*ModelResponse]{
		Payload:  &ModelResponse{Data: []attrmodels.ModelData{{ID: servedModel}}},
		Endpoint: ep,
	})
	if err != nil {
		t.Fatalf("Extract() error = %v", err)
	}

	for i := 0; ; i++ {
		if eppmetrics.BoundModelName(fmt.Sprintf("junk-%d", i)) == metricsutil.OverflowValue {
			break
		}
	}
	if got := eppmetrics.BoundModelName(servedModel); got != servedModel {
		t.Errorf("BoundModelName(%q) = %q, want %q", servedModel, got, servedModel)
	}
}

func TestExtractorExtract(t *testing.T) {
	ctx := context.Background()

	extPlugin, err := ModelServerExtractorFactory("test-extractor", nil, nil)
	if err != nil {
		t.Fatalf("failed to create extractor: %v", err)
	}
	extractor := extPlugin.(*ModelExtractor)

	if exType := extPlugin.TypedName().Type; exType == "" {
		t.Error("empty extractor type")
	}

	if exName := extPlugin.TypedName().Name; exName == "" {
		t.Error("empty extractor name")
	}

	ep := fwkdl.NewEndpoint(nil, nil)
	if ep == nil {
		t.Fatal("expected non-nil endpoint")
	}

	model := "food-review"

	// Note: nil Payload is the dispatcher's responsibility per the
	// PollingDispatcher contract; Extract does not guard against it.
	tests := []struct {
		name    string
		data    *ModelResponse
		wantErr bool
		updated bool // whether metrics are expected to change
	}{
		{
			name:    "empty ModelsResponse",
			data:    &ModelResponse{},
			wantErr: false,
			updated: false,
		},
		{
			name: "valid models response",
			data: &ModelResponse{
				Object: "list",
				Data: []attrmodels.ModelData{
					{
						ID: model,
					},
					{
						ID:     "lora1",
						Parent: model,
					},
				},
			},
			wantErr: false,
			updated: true,
		},
	}

	key := attrmodels.ModelsAttributeKey.WithNonEmptyProducerName(attrmodels.ModelsExtractorType)
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			defer func() {
				if r := recover(); r != nil {
					t.Errorf("Extract panicked: %v", r)
				}
			}()

			attr := ep.GetAttributes()
			before, ok := attr.Get(key)
			if ok && before != nil {
				t.Error("expected empty attributes")
			}
			err := extractor.Extract(ctx, fwkdl.PollInput[*ModelResponse]{Payload: tt.data, Endpoint: ep})
			after, ok := attr.Get(key)
			if !ok && tt.updated {
				t.Error("expected updated attributes")
			}

			if tt.wantErr && err == nil {
				t.Errorf("expected error but got nil")
			}
			if !tt.wantErr && err != nil {
				t.Errorf("unexpected error: %v", err)
			}

			if tt.updated {
				if diff := cmp.Diff(before, after); diff == "" {
					t.Errorf("expected models to be updated, but no change detected")
				}
			} else {
				if diff := cmp.Diff(before, after); diff != "" {
					t.Errorf("expected no models update, but got changes:\n%s", diff)
				}
			}
		})
	}
}

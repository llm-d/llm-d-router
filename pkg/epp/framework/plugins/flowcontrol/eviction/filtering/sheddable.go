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

// Package filtering provides built-in EvictionFilterPolicy implementations.
package filtering

import (
	"encoding/json"
	"fmt"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

// SheddableFilterType only admits sheddable requests (priority < 0) into the eviction queue.
// This uses the project-wide definition of sheddable from requtil.IsSheddable.
const SheddableFilterType = "sheddable-eviction-filter"

// SheddableFilterFactory creates a SheddableFilter plugin.
// The policy has no tunable parameters, so any provided parameters block must be empty.
func SheddableFilterFactory(name string, rawConfig *json.Decoder, _ plugin.Handle) (plugin.Plugin, error) {
	if rawConfig != nil {
		var empty struct{}
		if err := rawConfig.Decode(&empty); err != nil {
			return nil, fmt.Errorf("%s takes no parameters: %w", SheddableFilterType, err)
		}
	}
	f := &SheddableFilter{name: SheddableFilterType}
	if name != "" {
		f.name = name
	}
	return f, nil
}

// SheddableFilter only admits sheddable requests (priority < 0) into the eviction queue,
// consistent with the project-wide convention in pkg/epp/util/request.IsSheddable.
type SheddableFilter struct {
	name string
}

var _ flowcontrol.EvictionFilterPolicy = &SheddableFilter{}

func (f *SheddableFilter) TypedName() plugin.TypedName {
	return plugin.TypedName{Type: SheddableFilterType, Name: f.name}
}

func (f *SheddableFilter) Accept(item *flowcontrol.EvictionItem) bool {
	return item.Priority < 0
}

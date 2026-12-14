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

// Package enginecapacity declares the EngineCapacity attribute that carries
// the concurrency limit the serving engine was configured with, for
// capacity-aware routing plugins.
package enginecapacity

import (
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

const (
	// EngineCapacityExtractorType is the plugin type identifier for the
	// engine capacity extractor.
	EngineCapacityExtractorType = "engine-capacity-extractor"
)

// EngineCapacityAttributeKey identifies the EngineCapacity attribute stored on
// each endpoint.
var EngineCapacityAttributeKey = plugin.NewDataKey("EngineCapacity", EngineCapacityExtractorType)

// EngineCapacity carries the request concurrency limit the serving engine runs
// with, parsed from the serving container's command line. A nil field means
// the engine's command line did not set the limit.
type EngineCapacity struct {
	// MaxNumSeqs is the engine's --max-num-seqs: the maximum number of
	// sequences it runs concurrently. It is the engine-derived request
	// capacity of the endpoint. The engine's --max-num-batched-tokens is
	// deliberately not carried: it bounds the tokens of a single engine step,
	// which is not the in-flight token capacity a detector's token accounting
	// needs.
	MaxNumSeqs *int64
}

// Clone returns an independent copy of the EngineCapacity.
func (c *EngineCapacity) Clone() fwkdl.Cloneable {
	if c == nil {
		return nil
	}
	cp := *c
	return &cp
}

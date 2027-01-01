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
// the request limits the serving engine was configured with, for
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

	// MaxNumSeqsAnnotation overrides the endpoint's MaxNumSeqs limit on a Pod
	// when limits come from non-CLI sources such as config files or env vars.
	MaxNumSeqsAnnotation = "llm-d.ai/max-num-seqs"

	// MaxQueuedRequestsAnnotation overrides the endpoint's MaxQueuedRequests
	// limit on a Pod when limits come from non-CLI sources such as config files
	// or env vars.
	MaxQueuedRequestsAnnotation = "llm-d.ai/max-queued-requests"
)

// EngineCapacityAttributeKey identifies the EngineCapacity attribute stored on
// each endpoint.
var EngineCapacityAttributeKey = plugin.NewDataKey("EngineCapacity", EngineCapacityExtractorType)

// EngineCapacity carries the request limits the serving engine runs with,
// parsed from the serving container's command line. A nil field means the
// engine's command line did not set the limit.
type EngineCapacity struct {
	// MaxNumSeqs is the engine-derived request capacity of the endpoint: the
	// engine's --max-num-seqs, the maximum number of sequences one
	// data-parallel engine runs concurrently, times the engines behind the
	// endpoint's port when the endpoint carries every rank of that port, and at
	// most vLLM's --max-num-queued-reqs, which counts the running requests too.
	MaxNumSeqs *int64
	// MaxQueuedRequests is the number of requests that can wait on the
	// endpoint before its engine rejects the next one. The package README
	// lists the engine flags it comes from.
	MaxQueuedRequests *int64
}

// Clone returns an independent copy of the EngineCapacity.
func (c *EngineCapacity) Clone() fwkdl.Cloneable {
	if c == nil {
		return nil
	}
	cp := *c
	return &cp
}

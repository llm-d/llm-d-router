/*
Copyright 2025 The Kubernetes Authors.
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

package requestcontrol

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"runtime/debug"
	"time"

	"github.com/go-logr/logr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// executePluginsAsDAG executes DataProducer plugins as a DAG based on their dependencies asynchronously.
// So, a plugin is executed only after all its dependencies have been executed.
// If there is a cycle or any plugin fails with error, it returns an error.
func executePluginsAsDAG(ctx context.Context, plugins []fwkrh.DataProducer, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) error {
	logger := log.FromContext(ctx)
	var scopeBuf datalayer.ScopeBuffer
	for _, plugin := range plugins {
		scopedRequest, scopedEndpoints, violations := scopeBuf.ScopeInvocation(logger, fwkrh.DataProducerExtensionPoint, plugin, request, endpoints)
		if err := runProducer(ctx, fwkrh.DataProducerExtensionPoint, plugin, scopedRequest, scopedEndpoints, violations); err != nil {
			return err
		}
	}
	return nil
}

func runProducer(ctx context.Context, extensionPoint string, plugin fwkrh.DataProducer,
	request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint, violations *datalayer.Violations) error {
	before := time.Now()
	err := produce(ctx, plugin, request, endpoints)
	name := plugin.TypedName()
	metrics.RecordPluginProcessingLatency(extensionPoint, name.Type, name.Name, time.Since(before))
	if err != nil {
		return fmt.Errorf("DataProducer %q failed: %w", name.String(), err)
	}
	if err := violations.Write(); err != nil {
		return fmt.Errorf("DataProducer %q failed: %w", name.String(), err)
	}
	return nil
}

// produce calls p.Produce and returns a panic as an error, with its stack in
// the log, so a producer that assumes a request body (a WebSocket upgrade has
// none) fails like any other producer instead of crashing the EPP: Produce
// runs on a goroutine with no other recover. runRecoveredExtractor in the
// datalayer runtime does the same for extractors.
func produce(ctx context.Context, p fwkrh.DataProducer, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) (err error) {
	defer func() {
		if r := recover(); r != nil {
			log.FromContext(ctx).Error(fmt.Errorf("%v", r), "DataProducer panicked",
				"plugin", p.TypedName().String(), "stack", string(debug.Stack()))
			err = fmt.Errorf("panicked: %v", r)
		}
	}()
	return p.Produce(ctx, request, endpoints)
}

// producerTimeout returns the producer's declared timeout when it implements
// TimeoutAwareProducer with a positive value, otherwise dataProducerTimeout.
func producerTimeout(p fwkrh.DataProducer) time.Duration {
	if tp, ok := p.(fwkrh.TimeoutAwareProducer); ok {
		if t := tp.ProduceTimeout(); t > 0 {
			return t
		}
	}
	return dataProducerTimeout
}

// dataProducerPluginsWithTimeout executes DataProducer plugins with a timeout.
// The child context is cancelled when the timeout fires so plugins can observe cancellation
// (e.g. abort outbound HTTP calls) and avoid committing state after the director has moved on.
// extensionPoint names the phase in latency metrics and scope violations.
func dataProducerPluginsWithTimeout(ctx context.Context, logger logr.Logger, extensionPoint string, timeout time.Duration, scopeBuf *datalayer.ScopeBuffer,
	plugins []fwkrh.DataProducer, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) error {
	// The timeout path does not join the producer goroutine. Allocate the
	// sync.Map before launching it so any cancellation-aware producer finishing
	// a write cannot race with scheduling over lazy store initialization.
	request.InitializeAttributeStore()
	timeoutCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	// Snapshot Body and TokenizedRequest struct fields before launching the
	// goroutine so the timeout path can detach without reading live fields
	// concurrently. A timeout restores this snapshot and drops any
	// TokenizedRequest or CacheSalt write from the timed-out producer; Prompts
	// and MultiModalFeatures backing arrays stay shared and read-only.
	var bodySnapshot fwkrequest.InferenceRequestBody
	var tokenizedSnapshot fwkrequest.TokenizedRequest
	hasBody := request.Body != nil
	if hasBody {
		bodySnapshot = *request.Body
		if bodySnapshot.TokenizedRequest != nil {
			tokenizedSnapshot = *bodySnapshot.TokenizedRequest
		}
	}

	errCh := make(chan error, 1)
	for _, plugin := range plugins {
		// Scoping copies the request and populates scopeBuf, so it runs on the
		// caller's goroutine rather than on one the timeout path may abandon
		// while the director keeps writing request fields.
		scopedRequest, scopedEndpoints, violations := scopeBuf.ScopeInvocation(logger, extensionPoint, plugin, request, endpoints)
		release := fwkrequest.RetainRequestBody(timeoutCtx)
		go func() {
			defer release()
			errCh <- runProducer(timeoutCtx, extensionPoint, plugin, scopedRequest, scopedEndpoints, violations)
		}()

		select {
		case err := <-errCh:
			if err != nil {
				*scopeBuf = datalayer.ScopeBuffer{}
				return err
			}
		case <-timeoutCtx.Done():
			// A producer may still be reading its scoped headers, body, or
			// endpoints, or finishing a TokenizedRequest write. Detach all
			// three before subsequent stages can mutate or read them.
			request.Headers = maps.Clone(request.Headers)
			if hasBody {
				request.Body = detachRequestBody(bodySnapshot, tokenizedSnapshot)
			}
			*scopeBuf = datalayer.ScopeBuffer{}
			if errors.Is(timeoutCtx.Err(), context.DeadlineExceeded) {
				return fmt.Errorf("DataProducer execution timed out: %w", timeoutCtx.Err())
			}
			return timeoutCtx.Err()
		}
	}
	return nil
}

func detachRequestBody(snapshot fwkrequest.InferenceRequestBody, tokenizedSnapshot fwkrequest.TokenizedRequest) *fwkrequest.InferenceRequestBody {
	detached := snapshot
	if detached.TokenizedRequest != nil {
		tr := tokenizedSnapshot
		detached.TokenizedRequest = &tr
	}
	if m, ok := detached.Payload.(fwkrequest.PayloadMap); ok && m != nil {
		detached.Payload = clonePayloadMap(m)
	}
	return &detached
}

func clonePayloadMap(m fwkrequest.PayloadMap) fwkrequest.PayloadMap {
	cloned := make(fwkrequest.PayloadMap, len(m))
	for k, v := range m {
		cloned[k] = cloneJSONValue(v)
	}
	return cloned
}

// cloneJSONValue deep-copies encoding/json container types (PayloadMap,
// map[string]any, []any). Other values, including json.RawMessage and typed
// maps or slices, are shared by reference and must not be mutated in place.
func cloneJSONValue(v any) any {
	switch val := v.(type) {
	case fwkrequest.PayloadMap:
		if val == nil {
			return val
		}
		return clonePayloadMap(val)
	case map[string]any:
		if val == nil {
			return val
		}
		cloned := make(map[string]any, len(val))
		for k, elem := range val {
			cloned[k] = cloneJSONValue(elem)
		}
		return cloned
	case []any:
		if val == nil {
			return val
		}
		cloned := make([]any, len(val))
		for i, elem := range val {
			cloned[i] = cloneJSONValue(elem)
		}
		return cloned
	default:
		return v
	}
}

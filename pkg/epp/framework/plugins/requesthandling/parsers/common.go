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

package parsers

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"sync/atomic"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwkplugins "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins"
)

const (
	// MethodPathKey is the header key for the request path.
	MethodPathKey = ":path"
)

// NewUsage builds a Usage struct from prompt, completion, and cached prompt
// token counts.
func NewUsage(promptTokens, completionTokens, cachedTokens int) *fwkrequest.Usage {
	return NewUsageOptionalCached(promptTokens, completionTokens, &cachedTokens)
}

// NewUsageOptionalCached is NewUsage for an engine that can omit the cached
// prompt token count. A nil cachedTokens leaves PromptTokenDetails nil.
func NewUsageOptionalCached(promptTokens, completionTokens int, cachedTokens *int) *fwkrequest.Usage {
	usage := &fwkrequest.Usage{
		PromptTokens:     promptTokens,
		CompletionTokens: completionTokens,
		TotalTokens:      promptTokens + completionTokens,
	}
	if cachedTokens != nil {
		usage.PromptTokenDetails = &fwkrequest.PromptTokenDetails{
			CachedTokens: *cachedTokens,
		}
	}
	return usage
}

// ParseUnaryFrame returns the payload of body, which must hold exactly one
// gRPC frame. A unary request carries one message, so bytes after the frame
// are a malformed request that the parser rejects before scheduling runs.
func ParseUnaryFrame(body []byte) ([]byte, error) {
	payload, err := grpcframe.ParsePayload(body)
	if err != nil {
		return nil, err
	}
	if grpcframe.HeaderLen+len(payload) != len(body) {
		return nil, fmt.Errorf("%w: %d bytes after the frame", grpcframe.ErrMalformed, len(body)-grpcframe.HeaderLen-len(payload))
	}
	return payload, nil
}

// ClampToInt converts an unsigned token count from a protobuf message to int.
// It saturates at math.MaxInt.
func ClampToInt[T ~uint32 | ~uint64](v T) int {
	if uint64(v) > uint64(math.MaxInt) {
		return math.MaxInt
	}
	return int(v) //#nosec G115 -- guarded by MaxInt check above
}

// ComposeSGLangCacheSalt combines SGLang's extra_key and cache_salt into the
// canonical cache_salt string used for prefix-cache indexing. SGLang partitions
// its cache on (extra_key, cache_salt) while publishing only cache_salt in KV
// events; encoding the pair keeps extra_key requests from matching blocks
// indexed under a bare cache_salt.
func ComposeSGLangCacheSalt(extraKey, cacheSalt string) (string, error) {
	if extraKey == "" {
		return cacheSalt, nil
	}
	pair, err := json.Marshal([]string{extraKey, cacheSalt})
	if err != nil {
		return "", err
	}
	return string(pair), nil
}

// ToVLLMPriority is an order-reversing map from EPP priority (descending,
// Kubernetes PriorityClass style: higher = more urgent, 0 = default) to vLLM
// priority (ascending, POSIX nice / min-heap style: lower = earlier handling,
// 0 = default). It fixes 0 -> 0 and saturates outside (-math.MaxInt32,
// math.MaxInt32] so two's-complement asymmetry at math.MinInt32 and
// out-of-range int inputs stay monotone without int32 overflow.
func ToVLLMPriority(priority int) int32 {
	if priority <= math.MinInt32 {
		return math.MaxInt32
	}
	if priority > math.MaxInt32 {
		return math.MinInt32
	}
	return -int32(priority) //#nosec G115 -- range checked above
}

// EngineAgnosticPriorityRewriter delegates to RewritePriority and warns at most
// once per parser instance when propagating priority to an endpoint without
// llm-d.ai/engine-type and ctx.Logger has a configured sink.
type EngineAgnosticPriorityRewriter struct {
	warnedMissingEngineType atomic.Bool
}

// RewritePriority delegates to RewritePriority and emits a once-per-instance
// warning when propagating priority without an engine-type label.
func (r *EngineAgnosticPriorityRewriter) RewritePriority(ctx fwkrh.PriorityRewriteContext, payload fwkrequest.MarshalablePayload, priority int) (fwkrequest.MarshalablePayload, bool, error) {
	rewritten, mutated, err := RewritePriority(ctx, payload, priority)
	if err != nil || !mutated {
		return rewritten, mutated, err
	}
	if !r.warnedMissingEngineType.Load() &&
		(ctx.TargetEndpoint == nil || ctx.TargetEndpoint.Labels[fwkplugins.EngineTypeLabelKey] == "") &&
		ctx.Logger.GetSink() != nil &&
		r.warnedMissingEngineType.CompareAndSwap(false, true) {
		ctx.Logger.Info("WARNING: propagating priority without " + fwkplugins.EngineTypeLabelKey + " label; assuming higher values are more urgent. Label vLLM pods " + fwkplugins.EngineTypeLabelKey + "=vllm to negate priority.")
	}
	return rewritten, true, nil
}

// RewritePriority replaces any client-supplied priority in a JSON-map payload
// with the EPP-resolved priority (higher is more urgent) and reports whether it
// changed. Non-map payloads are returned unchanged. For endpoints labeled
// llm-d.ai/engine-type=vllm, it delegates to RewritePriorityForVLLM; other
// targets still receive 0 (for example, SGLang's --default-priority-value).
func RewritePriority(ctx fwkrh.PriorityRewriteContext, payload fwkrequest.MarshalablePayload, priority int) (fwkrequest.MarshalablePayload, bool, error) {
	if isVLLMTarget(ctx) {
		return RewritePriorityForVLLM(payload, priority)
	}
	return RewritePriorityForSGLang(payload, priority)
}

// RewritePriorityForSGLang is RewritePriority for SGLang targets regardless of
// endpoint labels, writing 0 even when absent (SGLang supports
// --default-priority-value).
func RewritePriorityForSGLang(payload fwkrequest.MarshalablePayload, priority int) (fwkrequest.MarshalablePayload, bool, error) {
	m, ok := payload.(fwkrequest.PayloadMap)
	if !ok {
		return payload, false, nil
	}
	m[reqcommon.FieldPriority] = priority
	return m, true, nil
}

// RewritePriorityForVLLM is RewritePriority for vLLM targets regardless of
// endpoint labels. It converts priority with ToVLLMPriority and leaves the
// payload unchanged when priority is absent and the resolved value is 0.
func RewritePriorityForVLLM(payload fwkrequest.MarshalablePayload, priority int) (fwkrequest.MarshalablePayload, bool, error) {
	m, ok := payload.(fwkrequest.PayloadMap)
	if !ok {
		return payload, false, nil
	}
	if priority == 0 {
		if _, ok := m[reqcommon.FieldPriority]; !ok {
			return payload, false, nil
		}
	}
	m[reqcommon.FieldPriority] = int(ToVLLMPriority(priority))
	return m, true, nil
}

// isVLLMTarget reports whether the scheduled endpoint is a vLLM backend.
func isVLLMTarget(ctx fwkrh.PriorityRewriteContext) bool {
	meta := ctx.TargetEndpoint
	if meta == nil || meta.Labels == nil {
		return false
	}
	return strings.EqualFold(meta.Labels[fwkplugins.EngineTypeLabelKey], "vllm")
}

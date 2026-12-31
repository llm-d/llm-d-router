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

package disagg

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"

	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
)

// PrefixBasedEncodeDeciderPluginType is the type of the encode decider that looks at the
// prefix cache of the endpoint that reads the encoder output.
const PrefixBasedEncodeDeciderPluginType = "prefix-based-encode-decider"

// PrefixBasedEncodeDeciderParameters configures the prefix-based-encode-decider.
type PrefixBasedEncodeDeciderParameters struct {
	// PrefixMatchInfoProducerName selects the prefix-cache producer whose
	// PrefixCacheMatchInfo is read. Empty selects the approximate-prefix producer.
	PrefixMatchInfoProducerName string `json:"prefixMatchInfoProducerName,omitempty"`
}

// PrefixBasedEncodeDecider runs the encode stage only when the reading endpoint has to
// compute the placeholder tokens of a media item. A model server does not look up the
// embedding of an item whose tokens are all in its prefix cache.
type PrefixBasedEncodeDecider struct {
	typedName         plugin.TypedName
	prefixMatchInfoDK plugin.DataKey
}

var (
	_ deciderPlugin         = &PrefixBasedEncodeDecider{}
	_ cachedMediaCounter    = &PrefixBasedEncodeDecider{}
	_ plugin.ConsumerPlugin = &PrefixBasedEncodeDecider{}
)

// PrefixBasedEncodeDeciderPluginFactory creates a prefix-based-encode-decider.
func PrefixBasedEncodeDeciderPluginFactory(name string, rawParameters *json.Decoder, _ plugin.Handle) (plugin.Plugin, error) {
	params := PrefixBasedEncodeDeciderParameters{}
	if rawParameters != nil {
		if err := rawParameters.Decode(&params); err != nil {
			return nil, fmt.Errorf("failed to parse %s plugin config: %w", PrefixBasedEncodeDeciderPluginType, err)
		}
	}
	return &PrefixBasedEncodeDecider{
		typedName:         plugin.TypedName{Type: PrefixBasedEncodeDeciderPluginType, Name: name},
		prefixMatchInfoDK: attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(params.PrefixMatchInfoProducerName),
	}, nil
}

// TypedName returns the typed name of the plugin.
func (d *PrefixBasedEncodeDecider) TypedName() plugin.TypedName {
	return d.typedName
}

// Consumes declares the tokenized prompt, which holds the position of each media item, and
// the prefix match of the reading endpoint.
func (d *PrefixBasedEncodeDecider) Consumes() plugin.DataDependencies {
	return plugin.DataDependencies{
		Required: map[plugin.DataKey]any{
			tokenproducer.TokenizedPromptDataKey: fwkrequest.TokenizedRequest{},
			d.prefixMatchInfoDK:                  attrprefix.PrefixCacheMatchInfo{},
		},
	}
}

// disaggregate reports whether the endpoint has to compute the tokens of a media item. It also
// reports true when it cannot tell (see cachedMediaItems).
func (d *PrefixBasedEncodeDecider) disaggregate(ctx context.Context, request *scheduling.InferenceRequest, endpoint scheduling.Endpoint) bool {
	if !hasMultimodalContent(request) {
		return false
	}
	cached, total := d.cachedMediaItems(request, endpoint)
	if total > 0 && cached == total {
		log.FromContext(ctx).V(logging.DEBUG).Info("Prefix cache covers every media item, encode not required", "items", total)
		return false
	}
	return true
}

// cachedMediaItems implements cachedMediaCounter. No item counts as cached without a prefix match,
// for a request with more than one prompt, for a request that makes the model server compute the
// whole prompt, and for a vLLM gRPC request. With more than one modality it is all items or none,
// because the parts of a message can then have another order than the prompt.
func (d *PrefixBasedEncodeDecider) cachedMediaItems(request *scheduling.InferenceRequest, endpoint scheduling.Endpoint) (cached, total int) {
	if !hasMultimodalContent(request) || len(request.Body.TokenizedRequest.Prompts) != 1 {
		return 0, 0
	}
	items := request.Body.TokenizedRequest.Prompts[0].MultiModalFeatures
	value, _ := attrprefix.PeekAttribute(endpoint, d.prefixMatchInfoDK)
	matchInfo, ok := value.(*attrprefix.PrefixCacheMatchInfo)
	if !ok || matchInfo == nil || decodeSkipsExternalKV(request) || isVLLMGRPCRequest(request) {
		return 0, len(items)
	}
	cachedTokens := matchInfo.CachedTokens()
	for cached < len(items) && items[cached].Length > 0 && items[cached].Offset+items[cached].Length <= cachedTokens {
		cached++
	}
	otherModality := func(item fwkrequest.MultiModalFeature) bool { return item.Modality != items[0].Modality }
	if cached < len(items) && slices.ContainsFunc(items, otherModality) {
		return 0, len(items)
	}
	return cached, len(items)
}

// isVLLMGRPCRequest reports whether the request calls vLLM's gRPC inference service. Its worker can
// need the prepared prompt that only the encode stage returns (--language-model-only
// --enable-mm-embeds).
func isVLLMGRPCRequest(request *scheduling.InferenceRequest) bool {
	path := inferencePath(request)
	return fwkrequest.MatchPathSuffix(path, vllmpb.Inference_Generate_FullMethodName) ||
		fwkrequest.MatchPathSuffix(path, vllmpb.Inference_GenerateStream_FullMethodName)
}

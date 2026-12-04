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

package preciseprefixcache_test

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	srckvevents "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/kvevents"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/preciseprefixcache"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanggrpc"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllminference"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
)

func TestGRPCMMHashesHeader_DrivesPrecisePrefixCacheMatch(t *testing.T) {
	const (
		modelName     = "mm-model"
		blockSize     = 16
		producerName  = "cache"
		matchingHash  = "img-hash-match"
		differentHash = "img-hash-other"
	)

	ctx, cancel := context.WithCancel(t.Context())
	t.Cleanup(cancel)

	evCfg := kvevents.DefaultConfig()
	evCfg.PodDiscoveryConfig.PodLabelSelector = ""
	evSource, err := srckvevents.New(ctx, "events", evCfg)
	require.NoError(t, err)

	handle := plugin.NewEppHandle(ctx, nil)
	handle.AddPlugin("events", evSource)

	rawPrefix, err := preciseprefixcache.PluginFactory(
		producerName,
		json.NewDecoder(strings.NewReader(`{"kvEventsSourceRef":"events","tokenProcessorConfig":{"blockSize":16}}`)),
		handle,
	)
	require.NoError(t, err)
	prefixProducer := rawPrefix.(*preciseprefixcache.Producer)

	rawTok, err := tokenproducer.PluginFactory(
		"tok",
		json.NewDecoder(strings.NewReader(`{"backend":"passthrough"}`)),
		handle,
	)
	require.NoError(t, err)
	tokProducer := rawTok.(fwkrh.DataProducer)

	tokens := make([]uint32, 2*blockSize)
	int64Tokens := make([]int64, len(tokens))
	for i := range tokens {
		tokens[i] = uint32(100 + i)
		int64Tokens[i] = int64(tokens[i])
	}

	type podSpec struct {
		name      string
		addr      string
		extraKeys [][]any
	}
	pods := []podSpec{
		{
			name:      "pod-hit",
			addr:      "10.0.0.1",
			extraKeys: [][]any{nil, {[]any{matchingHash, 0}}},
		},
		{
			name:      "pod-wrong-mm",
			addr:      "10.0.0.2",
			extraKeys: [][]any{nil, {[]any{differentHash, 0}}},
		},
		{
			name:      "pod-text-only",
			addr:      "10.0.0.3",
			extraKeys: nil,
		},
	}

	for i, pod := range pods {
		ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:      k8stypes.NamespacedName{Name: pod.name},
			Address: pod.addr,
			Port:    "8080",
		}, nil)
		require.NoError(t, prefixProducer.Extract(ctx, fwkdl.EndpointEvent{
			Type:     fwkdl.EventAddOrUpdate,
			Endpoint: ep,
		}))
		src := kvevents.EventSource{Endpoint: pod.addr + ":8080", ModelName: modelName}
		baseHash := uint64((i + 1) * 1000)
		require.NoError(t, evSource.ProcessEvents(ctx, src, kvevents.EventBatch{
			Events: []kvevents.GenericEvent{&kvevents.BlockStoredEvent{
				BlockHashes: []uint64{baseHash, baseHash + 1},
				Tokens:      tokens,
				BlockSize:   blockSize,
				ExtraKeys:   pod.extraKeys,
			}},
		}))
	}

	mmHeader, err := reqcommon.EncodeMMHashes([]reqcommon.MMHashEntry{
		{
			Modality:       reqcommon.ModalityImage,
			Hash:           matchingHash,
			HasPlaceholder: true,
			Offset:         blockSize,
			Length:         blockSize,
		},
	})
	require.NoError(t, err)

	vllmFrame, err := grpcframe.MarshalProto(&vllmpb.GenerateRequest{
		Model:  modelName,
		Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: tokens}},
	})
	require.NoError(t, err)

	sglangFrame, err := grpcframe.MarshalProto(&sglangapiv1.GenerateRequest{
		InputIds: &sglangapiv1.TokenIdsOrList{
			Value: &sglangapiv1.TokenIdsOrList_One{One: &sglangapiv1.TokenIds{Ids: int64Tokens}},
		},
		MmHashes: &sglangapiv1.StringListOrList{
			Value: &sglangapiv1.StringListOrList_One{One: &sglangapiv1.StringList{Items: []string{matchingHash}}},
		},
	})
	require.NoError(t, err)

	freshEndpoints := func() []scheduling.Endpoint {
		out := make([]scheduling.Endpoint, len(pods))
		for i, pod := range pods {
			out[i] = scheduling.NewEndpoint(&fwkdl.EndpointMetadata{
				ID:      k8stypes.NamespacedName{Name: pod.name},
				Address: pod.addr,
				Port:    "8080",
			}, nil, nil)
		}
		return out
	}

	matchInfo := func(t *testing.T, ep scheduling.Endpoint) *attrprefix.PrefixCacheMatchInfo {
		t.Helper()
		raw, ok := ep.Get(attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(producerName))
		require.True(t, ok, "missing match info for %s", ep.GetMetadata().ID.Name)
		info, ok := raw.(*attrprefix.PrefixCacheMatchInfo)
		require.True(t, ok)
		return info
	}

	runPipeline := func(t *testing.T, parser fwkrh.Parser, frame []byte, headers map[string]string) []scheduling.Endpoint {
		t.Helper()
		parsed, parseErr := parser.ParseRequest(ctx, frame, headers)
		require.NoError(t, parseErr)
		req := &scheduling.InferenceRequest{
			RequestID:   "req-mm-int",
			TargetModel: modelName,
			Headers:     headers,
			Body:        parsed.Body,
		}
		endpoints := freshEndpoints()
		require.NoError(t, tokProducer.Produce(ctx, req, endpoints))
		require.NoError(t, prefixProducer.Produce(ctx, req, endpoints))
		return endpoints
	}

	t.Run("vllm_grpc_with_mm_hashes_header", func(t *testing.T) {
		endpoints := runPipeline(t, vllminference.NewVllmInferenceParser(), vllmFrame, map[string]string{
			":path":                     vllmpb.Inference_Generate_FullMethodName,
			reqcommon.MMHashesHeaderKey: mmHeader,
		})

		hit := matchInfo(t, endpoints[0])
		require.Equal(t, 2, hit.MatchBlocks())
		require.NotNil(t, hit.MM())
		require.Equal(t, 1, hit.MM().MatchBlocks)
		require.Equal(t, blockSize, hit.MM().MatchTokens)

		wrongMM := matchInfo(t, endpoints[1])
		require.Equal(t, 1, wrongMM.MatchBlocks())
		require.NotNil(t, wrongMM.MM())
		require.Equal(t, 0, wrongMM.MM().MatchBlocks)

		textOnly := matchInfo(t, endpoints[2])
		require.Equal(t, 1, textOnly.MatchBlocks())
		require.NotNil(t, textOnly.MM())
		require.Equal(t, 0, textOnly.MM().MatchBlocks)
	})

	t.Run("sglang_grpc_with_mm_hashes_header", func(t *testing.T) {
		endpoints := runPipeline(t, sglanggrpc.NewSGLangGRPCParser(), sglangFrame, map[string]string{
			":path":                     sglangapiv1.SglangService_Generate_FullMethodName,
			reqcommon.MMHashesHeaderKey: mmHeader,
		})

		hit := matchInfo(t, endpoints[0])
		require.Equal(t, 2, hit.MatchBlocks())
		require.NotNil(t, hit.MM())
		require.Equal(t, 1, hit.MM().MatchBlocks)
		require.Equal(t, blockSize, hit.MM().MatchTokens)

		wrongMM := matchInfo(t, endpoints[1])
		require.Equal(t, 1, wrongMM.MatchBlocks())
		require.NotNil(t, wrongMM.MM())
		require.Equal(t, 0, wrongMM.MM().MatchBlocks)

		textOnly := matchInfo(t, endpoints[2])
		require.Equal(t, 1, textOnly.MatchBlocks())
		require.NotNil(t, textOnly.MM())
		require.Equal(t, 0, textOnly.MM().MatchBlocks)
	})

	t.Run("vllm_grpc_without_mm_hashes_header_matches_text_only_pod", func(t *testing.T) {
		endpoints := runPipeline(t, vllminference.NewVllmInferenceParser(), vllmFrame, map[string]string{
			":path": vllmpb.Inference_Generate_FullMethodName,
		})

		hit := matchInfo(t, endpoints[0])
		require.Equal(t, 1, hit.MatchBlocks())
		require.Nil(t, hit.MM())

		textOnly := matchInfo(t, endpoints[2])
		require.Equal(t, 2, textOnly.MatchBlocks())
		require.Nil(t, textOnly.MM())
	})
}

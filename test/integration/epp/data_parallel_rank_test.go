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

package epp

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
	"k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	fwkepp "github.com/llm-d/llm-d-router/test/framework/epp"
	eppharness "github.com/llm-d/llm-d-router/test/framework/epp/harness"
	fwkk8s "github.com/llm-d/llm-d-router/test/framework/k8s"
)

// TestDataParallelRank_VllmInference runs pod discovery, scheduling, and the header
// mutation together. The pool has one pod without ranks and one pod that serves two
// data-parallel ranks behind its port. The request is a vllm.Inference call, where
// the rank header reaches the model server as gRPC metadata.
func TestDataParallelRank_VllmInference(t *testing.T) {
	const clientRank = "7"

	tests := []struct {
		name string
		// queues holds the queue size of each entry of rankPoolEndpoints. The shortest queue wins.
		queues       [3]int
		wantEndpoint string
		wantRank     string
	}{
		{
			name:         "a rank endpoint gets its rank in place of the client value",
			queues:       [3]int{5, 9, 0},
			wantEndpoint: "192.168.1.2:8000",
			wantRank:     "1",
		},
		{
			name:         "a pod without ranks keeps the client value",
			queues:       [3]int{0, 5, 9},
			wantEndpoint: "192.168.1.1:8000",
			wantRank:     "",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			h := newRankPoolHarness(t, testConfigWithVllmInferenceParser, tt.queues)

			payload, err := grpcframe.MarshalProto(&vllmpb.GenerateRequest{
				Model:  modelMyModel,
				Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{11, 22, 33}}},
			})
			require.NoError(t, err)
			// The EPP answers the request with one header response and one body response.
			responses := streamRequests(t, h, fwkepp.ReqRaw(map[string]string{
				reqcommon.RequestIDHeaderKey:   "rank-request",
				":path":                        vllmpb.Inference_GenerateStream_FullMethodName,
				metadata.ObjectiveKey:          inferenceObjectiveWithPriority4,
				routing.DataParallelRankHeader: clientRank,
			}, string(payload)), 2)

			mutation := responses[0].GetRequestHeaders().GetResponse().GetHeaderMutation()
			setHeaders := mutation.GetSetHeaders()
			require.Equal(t, tt.wantEndpoint, headerValue(setHeaders, metadata.DestinationEndpointKey))
			require.Equal(t, tt.wantRank, headerValue(setHeaders, routing.DataParallelRankHeader))
			require.Equal(t, tt.wantRank, headerValue(setHeaders, reqcommon.SGLangOverrideRoutedDPRankHeaderKey))
			require.NotContains(t, mutation.GetRemoveHeaders(), routing.DataParallelRankHeader)
		})
	}
}

// TestDataParallelRank_SGLangGenerate covers sglang.api.v1 Generate, where SGLang
// reads the rank only from routed_dp_rank in the request body.
func TestDataParallelRank_SGLangGenerate(t *testing.T) {
	tests := []struct {
		name string
		// queues holds the queue size of each entry of rankPoolEndpoints. The shortest queue wins.
		queues       [3]int
		wantEndpoint string
		// wantRank is the forwarded routed_dp_rank, or nil when the body carries none.
		wantRank *int64
	}{
		{
			name:         "a rank endpoint gets its rank in the body",
			queues:       [3]int{5, 9, 0},
			wantEndpoint: "192.168.1.2:8000",
			wantRank:     proto.Int64(1),
		},
		{
			name:         "a pod without ranks gets no rank in the body",
			queues:       [3]int{0, 5, 9},
			wantEndpoint: "192.168.1.1:8000",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			h := newRankPoolHarness(t, testConfigWithSGLangGRPCParser, tt.queues)

			// The client routed_dp_rank is dropped before the EPP writes its own.
			payload, err := grpcframe.MarshalProto(&sglangapiv1.GenerateRequest{
				InputIds:     &sglangapiv1.TokenIdsOrList{Value: &sglangapiv1.TokenIdsOrList_One{One: &sglangapiv1.TokenIds{Ids: []int64{11, 22, 33}}}},
				RoutedDpRank: proto.Int64(7),
			})
			require.NoError(t, err)
			// The EPP answers the request with one header response and one body response.
			responses := streamRequests(t, h, fwkepp.ReqRaw(map[string]string{
				reqcommon.RequestIDHeaderKey: "rank-request",
				":path":                      sglangapiv1.SglangService_Generate_FullMethodName,
				reqcommon.HeaderContentType:  grpcframe.MediaType,
			}, string(payload)), 2)

			setHeaders := responses[0].GetRequestHeaders().GetResponse().GetHeaderMutation().GetSetHeaders()
			require.Equal(t, tt.wantEndpoint, headerValue(setHeaders, metadata.DestinationEndpointKey))
			forwarded, err := grpcframe.ParsePayload(responses[1].GetRequestBody().GetResponse().GetBodyMutation().GetStreamedResponse().GetBody())
			require.NoError(t, err)
			var got sglangapiv1.GenerateRequest
			require.NoError(t, proto.Unmarshal(forwarded, &got))
			require.Equal(t, tt.wantRank, got.RoutedDpRank)
		})
	}
}

// rankPoolEndpoints are the endpoints of the pool newRankPoolHarness starts:
// one pod without ranks and one pod that serves two data-parallel ranks behind
// its port.
var rankPoolEndpoints = []string{"pod-0-rank-0", "pod-1-rank-0", "pod-1-rank-1"}

// newRankPoolHarness starts an EPP over the rankPoolEndpoints pool, with queues
// as the queue size of each endpoint.
func newRankPoolHarness(t *testing.T, configText string, queues [3]int) *eppharness.TestHarness {
	t.Helper()
	const rankCountAnnotation = "llm-d.ai/data-parallel-size-local"
	ctx := t.Context()
	h := eppharness.NewTestHarness(ctx, t, eppharness.WithStandardMode(),
		eppharness.WithConfigText(configText)).WithBaseResources()

	metrics := make(map[types.NamespacedName]*fwkdl.Metrics, len(rankPoolEndpoints))
	for i, name := range rankPoolEndpoints {
		metrics[types.NamespacedName{Namespace: h.Namespace, Name: name}] = &fwkdl.Metrics{
			WaitingQueueSize: queues[i],
			ActiveModels:     map[string]int{},
			WaitingModels:    map[string]int{},
		}
	}
	h.SetPodMetrics(metrics)

	for i, annotations := range []map[string]string{nil, {rankCountAnnotation: "2"}} {
		pod := fwkk8s.MakePod(fmt.Sprintf("pod-%d", i)).
			Namespace(h.Namespace).
			ReadyCondition().
			Labels(map[string]string{"app": eppharness.TestPoolName}).
			IP(fmt.Sprintf("192.168.1.%d", i+1)).
			Complete().
			ObjRef()
		pod.Annotations = annotations

		// Create drops the status, so the test sets it again.
		status := pod.Status
		require.NoError(t, eppharness.K8sClient().Create(ctx, pod))
		pod.Status = status
		require.NoError(t, eppharness.K8sClient().Status().Update(ctx, pod))
	}
	h.WaitForSync(len(rankPoolEndpoints), modelMyModel).WaitForMetricsDelivery()
	return h
}

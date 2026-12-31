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

package vllmgrpc

import (
	"context"
	"encoding/binary"
	"testing"

	"github.com/go-logr/logr"
	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/testing/protocmp"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/log"
	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	pb "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmgrpc/api/gen"
)

// helper function to simulate the gRPC payload framing
// [1 byte compression flag] [4 bytes message length] [message bytes...]
func createGrpcPayload(t *testing.T, msg proto.Message) []byte {
	t.Helper()
	b, err := proto.Marshal(msg)
	if err != nil {
		t.Fatalf("failed to marshal proto: %v", err)
	}

	payload := make([]byte, 5+len(b))
	payload[0] = 0                                           // 0 = uncompressed
	binary.BigEndian.PutUint32(payload[1:5], uint32(len(b))) //#nosec G115 -- test fixture, small proto messages
	copy(payload[5:], b)

	return payload
}

func TestVllmGRPCParser_PluginLifecycle(t *testing.T) {
	parser := NewVllmGRPCParser()

	wantName := fwkplugin.TypedName{
		Type: VllmGRPCParserType,
		Name: VllmGRPCParserType,
	}
	if diff := cmp.Diff(wantName, parser.TypedName()); diff != "" {
		t.Errorf("TypedName() mismatch (-want +got):\n%s", diff)
	}

	parser.WithName("custom-name")
	wantName.Name = "custom-name"
	if diff := cmp.Diff(wantName, parser.TypedName()); diff != "" {
		t.Errorf("TypedName() mismatch (-want +got):\n%s", diff)
	}

	plugin, err := VllmGRPCParserPluginFactory("factory-name", nil, nil)
	if err != nil {
		t.Fatalf("unexpected error from factory: %v", err)
	}

	p, ok := plugin.(*VllmGRPCParser)
	if !ok {
		t.Fatalf("expected *VllmGRPCParser, got %T", plugin)
	}

	wantName.Name = "factory-name"
	if diff := cmp.Diff(wantName, p.TypedName()); diff != "" {
		t.Errorf("TypedName() mismatch (-want +got):\n%s", diff)
	}
}

func TestVllmGRPCParser_ParseRequest(t *testing.T) {
	tests := []struct {
		name                       string
		reqMsg                     proto.Message
		headers                    map[string]string
		malformedData              []byte
		wantErr                    bool
		wantSkipResponseProcessing bool
		want                       *fwkrequest.InferenceRequestBody
	}{
		{
			name: "Valid Text Request",
			reqMsg: &pb.GenerateRequest{
				Input: &pb.GenerateRequest_Text{
					Text: "Hello world",
				},
			},
			headers: map[string]string{":path": "/vllm.grpc.engine.VllmEngine/Generate"},
			want: &fwkrequest.InferenceRequestBody{
				Completions: &fwkrequest.CompletionsRequest{
					Prompt: fwkrequest.Prompt{Raw: "Hello world"},
				},
				Payload: fwkrequest.PayloadProto{
					Message: &pb.GenerateRequest{
						Input: &pb.GenerateRequest_Text{
							Text: "Hello world",
						},
					},
				},
			},
		},
		{
			name: "Valid Tokenized Request",
			reqMsg: &pb.GenerateRequest{
				Input: &pb.GenerateRequest_Tokenized{
					Tokenized: &pb.TokenizedInput{
						OriginalText: "Tokenized hello",
						InputIds:     []uint32{11, 12, 13},
					},
				},
			},
			headers: map[string]string{":path": "/vllm.grpc.engine.VllmEngine/Generate"},
			want: &fwkrequest.InferenceRequestBody{
				Completions: &fwkrequest.CompletionsRequest{
					Prompt: fwkrequest.Prompt{
						TokenIDs: [][]uint32{{11, 12, 13}},
					},
				},
				Payload: fwkrequest.PayloadProto{
					Message: &pb.GenerateRequest{
						Input: &pb.GenerateRequest_Tokenized{
							Tokenized: &pb.TokenizedInput{
								OriginalText: "Tokenized hello",
								InputIds:     []uint32{11, 12, 13},
							},
						},
					}},
				TokenizedRequest: &fwkrequest.TokenizedRequest{
					Prompts: []fwkrequest.PromptTokens{{TokenIDs: []uint32{11, 12, 13}}},
				},
			},
		},
		{
			name: "Valid Tokenized Request With Multimodal Inputs",
			reqMsg: &pb.GenerateRequest{
				Input: &pb.GenerateRequest_Tokenized{
					Tokenized: &pb.TokenizedInput{
						OriginalText: "Describe image",
						InputIds:     []uint32{101, 102, 103, 104, 105},
					},
				},
				MmInputs: &pb.MultimodalInputs{
					MmPlaceholders: []*pb.PlaceholderRange{
						{Offset: 1, Length: 2},
						{Offset: 4, Length: 1},
					},
					MmHashes: []string{"hash-a", "hash-b"},
				},
			},
			headers: map[string]string{":path": "/vllm.grpc.engine.VllmEngine/Generate"},
			want: &fwkrequest.InferenceRequestBody{
				Completions: &fwkrequest.CompletionsRequest{
					Prompt: fwkrequest.Prompt{TokenIDs: [][]uint32{{101, 102, 103, 104, 105}}},
				},
				Payload: fwkrequest.PayloadProto{
					Message: &pb.GenerateRequest{
						Input: &pb.GenerateRequest_Tokenized{
							Tokenized: &pb.TokenizedInput{
								OriginalText: "Describe image",
								InputIds:     []uint32{101, 102, 103, 104, 105},
							},
						},
						MmInputs: &pb.MultimodalInputs{
							MmPlaceholders: []*pb.PlaceholderRange{
								{Offset: 1, Length: 2},
								{Offset: 4, Length: 1},
							},
							MmHashes: []string{"hash-a", "hash-b"},
						},
					},
				},
				TokenizedRequest: &fwkrequest.TokenizedRequest{
					Prompts: []fwkrequest.PromptTokens{{
						TokenIDs: []uint32{101, 102, 103, 104, 105},
						MultiModalFeatures: []fwkrequest.MultiModalFeature{
							{Modality: reqcommon.ModalityImage, Hash: "hash-a", Offset: 1, Length: 2},
							{Modality: reqcommon.ModalityImage, Hash: "hash-b", Offset: 4, Length: 1},
						},
					}},
				},
			},
		},
		{
			name: "Multimodal Hash Length Mismatch Empties All Hashes",
			reqMsg: &pb.GenerateRequest{
				Input: &pb.GenerateRequest_Tokenized{
					Tokenized: &pb.TokenizedInput{
						OriginalText: "Two images",
						InputIds:     []uint32{201, 202, 203, 204},
					},
				},
				MmInputs: &pb.MultimodalInputs{
					MmPlaceholders: []*pb.PlaceholderRange{
						{Offset: 0, Length: 1},
						{Offset: 2, Length: 2},
					},
					MmHashes: []string{"hash-only"},
				},
			},
			headers: map[string]string{":path": "/vllm.grpc.engine.VllmEngine/Generate"},
			want: &fwkrequest.InferenceRequestBody{
				Completions: &fwkrequest.CompletionsRequest{
					Prompt: fwkrequest.Prompt{TokenIDs: [][]uint32{{201, 202, 203, 204}}},
				},
				Payload: fwkrequest.PayloadProto{
					Message: &pb.GenerateRequest{
						Input: &pb.GenerateRequest_Tokenized{
							Tokenized: &pb.TokenizedInput{
								OriginalText: "Two images",
								InputIds:     []uint32{201, 202, 203, 204},
							},
						},
						MmInputs: &pb.MultimodalInputs{
							MmPlaceholders: []*pb.PlaceholderRange{
								{Offset: 0, Length: 1},
								{Offset: 2, Length: 2},
							},
							MmHashes: []string{"hash-only"},
						},
					},
				},
				TokenizedRequest: &fwkrequest.TokenizedRequest{
					Prompts: []fwkrequest.PromptTokens{{
						TokenIDs: []uint32{201, 202, 203, 204},
						// Positional pairing is ambiguous on a length mismatch,
						// so no hash is paired; spans stay for media detection.
						MultiModalFeatures: []fwkrequest.MultiModalFeature{
							{Modality: reqcommon.ModalityImage, Hash: "", Offset: 0, Length: 1},
							{Modality: reqcommon.ModalityImage, Hash: "", Offset: 2, Length: 2},
						},
					}},
				},
			},
		},
		{
			name: "Multimodal Hash Surplus Empties All Hashes",
			reqMsg: &pb.GenerateRequest{
				Input: &pb.GenerateRequest_Tokenized{
					Tokenized: &pb.TokenizedInput{
						OriginalText: "One image",
						InputIds:     []uint32{201, 202, 203},
					},
				},
				MmInputs: &pb.MultimodalInputs{
					MmPlaceholders: []*pb.PlaceholderRange{
						{Offset: 1, Length: 1},
					},
					MmHashes: []string{"hash-a", "hash-b"},
				},
			},
			headers: map[string]string{":path": "/vllm.grpc.engine.VllmEngine/Generate"},
			want: &fwkrequest.InferenceRequestBody{
				Completions: &fwkrequest.CompletionsRequest{
					Prompt: fwkrequest.Prompt{TokenIDs: [][]uint32{{201, 202, 203}}},
				},
				Payload: fwkrequest.PayloadProto{
					Message: &pb.GenerateRequest{
						Input: &pb.GenerateRequest_Tokenized{
							Tokenized: &pb.TokenizedInput{
								OriginalText: "One image",
								InputIds:     []uint32{201, 202, 203},
							},
						},
						MmInputs: &pb.MultimodalInputs{
							MmPlaceholders: []*pb.PlaceholderRange{
								{Offset: 1, Length: 1},
							},
							MmHashes: []string{"hash-a", "hash-b"},
						},
					},
				},
				TokenizedRequest: &fwkrequest.TokenizedRequest{
					Prompts: []fwkrequest.PromptTokens{{
						TokenIDs: []uint32{201, 202, 203},
						MultiModalFeatures: []fwkrequest.MultiModalFeature{
							{Modality: reqcommon.ModalityImage, Hash: "", Offset: 1, Length: 1},
						},
					}},
				},
			},
		},
		{
			name: "Multimodal Empty Hash Keeps Position For Later Items",
			reqMsg: &pb.GenerateRequest{
				Input: &pb.GenerateRequest_Tokenized{
					Tokenized: &pb.TokenizedInput{
						OriginalText: "Three images",
						InputIds:     []uint32{201, 202, 203, 204, 205, 206},
					},
				},
				MmInputs: &pb.MultimodalInputs{
					MmPlaceholders: []*pb.PlaceholderRange{
						{Offset: 0, Length: 1},
						{Offset: 2, Length: 1},
						{Offset: 4, Length: 1},
					},
					MmHashes: []string{"hash-a", "", "hash-c"},
				},
			},
			headers: map[string]string{":path": "/vllm.grpc.engine.VllmEngine/Generate"},
			want: &fwkrequest.InferenceRequestBody{
				Completions: &fwkrequest.CompletionsRequest{
					Prompt: fwkrequest.Prompt{TokenIDs: [][]uint32{{201, 202, 203, 204, 205, 206}}},
				},
				Payload: fwkrequest.PayloadProto{
					Message: &pb.GenerateRequest{
						Input: &pb.GenerateRequest_Tokenized{
							Tokenized: &pb.TokenizedInput{
								OriginalText: "Three images",
								InputIds:     []uint32{201, 202, 203, 204, 205, 206},
							},
						},
						MmInputs: &pb.MultimodalInputs{
							MmPlaceholders: []*pb.PlaceholderRange{
								{Offset: 0, Length: 1},
								{Offset: 2, Length: 1},
								{Offset: 4, Length: 1},
							},
							MmHashes: []string{"hash-a", "", "hash-c"},
						},
					},
				},
				TokenizedRequest: &fwkrequest.TokenizedRequest{
					Prompts: []fwkrequest.PromptTokens{{
						TokenIDs: []uint32{201, 202, 203, 204, 205, 206},
						MultiModalFeatures: []fwkrequest.MultiModalFeature{
							{Modality: reqcommon.ModalityImage, Hash: "hash-a", Offset: 0, Length: 1},
							{Modality: reqcommon.ModalityImage, Hash: "", Offset: 2, Length: 1},
							{Modality: reqcommon.ModalityImage, Hash: "hash-c", Offset: 4, Length: 1},
						},
					}},
				},
			},
		},
		{
			name: "Multimodal Inputs Without Hashes Keep Featureless Features",
			reqMsg: &pb.GenerateRequest{
				Input: &pb.GenerateRequest_Tokenized{
					Tokenized: &pb.TokenizedInput{
						OriginalText: "One image",
						InputIds:     []uint32{201, 202, 203},
					},
				},
				MmInputs: &pb.MultimodalInputs{
					MmPlaceholders: []*pb.PlaceholderRange{
						{Offset: 1, Length: 1},
					},
				},
			},
			headers: map[string]string{":path": "/vllm.grpc.engine.VllmEngine/Generate"},
			want: &fwkrequest.InferenceRequestBody{
				Completions: &fwkrequest.CompletionsRequest{
					Prompt: fwkrequest.Prompt{TokenIDs: [][]uint32{{201, 202, 203}}},
				},
				Payload: fwkrequest.PayloadProto{
					Message: &pb.GenerateRequest{
						Input: &pb.GenerateRequest_Tokenized{
							Tokenized: &pb.TokenizedInput{
								OriginalText: "One image",
								InputIds:     []uint32{201, 202, 203},
							},
						},
						MmInputs: &pb.MultimodalInputs{
							MmPlaceholders: []*pb.PlaceholderRange{
								{Offset: 1, Length: 1},
							},
						},
					},
				},
				TokenizedRequest: &fwkrequest.TokenizedRequest{
					Prompts: []fwkrequest.PromptTokens{{
						TokenIDs: []uint32{201, 202, 203},
						// Media detection (the E/P/D encode decider) counts these
						// features even without hashes; the cache-key conversion
						// excludes them from block hashing.
						MultiModalFeatures: []fwkrequest.MultiModalFeature{
							{Modality: reqcommon.ModalityImage, Hash: "", Offset: 1, Length: 1},
						},
					}},
				},
			},
		},
		{
			name:          "Malformed gRPC payload (too short)",
			malformedData: []byte{0, 0, 0},
			headers:       map[string]string{":path": "/vllm.grpc.engine.VllmEngine/Generate"},
			wantErr:       true,
		},
		{
			name:          "Compressed payload (unsupported)",
			malformedData: []byte{1, 0, 0, 0, 0}, // Flag 1 = compressed
			headers:       map[string]string{":path": "/vllm.grpc.engine.VllmEngine/Generate"},
			wantErr:       true,
		},
		{
			name:    "Nil Input Request",
			reqMsg:  &pb.GenerateRequest{},
			headers: map[string]string{":path": "/vllm.grpc.engine.VllmEngine/Generate"},
			wantErr: true,
		},
		{
			name: "Valid Text Request with Stream",
			reqMsg: &pb.GenerateRequest{
				Input: &pb.GenerateRequest_Text{
					Text: "Hello world",
				},
				Stream: true,
			},
			headers: map[string]string{":path": "/vllm.grpc.engine.VllmEngine/Generate"},
			want: &fwkrequest.InferenceRequestBody{
				Stream: true,
				Completions: &fwkrequest.CompletionsRequest{
					Prompt: fwkrequest.Prompt{Raw: "Hello world"},
				},
				Payload: fwkrequest.PayloadProto{
					Message: &pb.GenerateRequest{
						Input: &pb.GenerateRequest_Text{
							Text: "Hello world",
						},
						Stream: true,
					}},
			},
		},
		{
			name: "Valid Embed Request",
			reqMsg: &pb.EmbedRequest{
				Tokenized: &pb.TokenizedInput{
					OriginalText: "Embed this",
					InputIds:     []uint32{4, 5, 6},
				},
			},
			headers: map[string]string{":path": "/vllm.grpc.engine.VllmEngine/Embed"},
			want: &fwkrequest.InferenceRequestBody{
				Embeddings: &fwkrequest.EmbeddingsRequest{
					Input: fwkrequest.EmbeddingsInput{
						TokenIDs: [][]uint32{{4, 5, 6}},
					},
				},
				Payload: fwkrequest.PayloadProto{
					Message: &pb.EmbedRequest{
						Tokenized: &pb.TokenizedInput{
							OriginalText: "Embed this",
							InputIds:     []uint32{4, 5, 6},
						},
					},
				},
			},
		},
		{
			name:                       "Unsupported Path skip",
			reqMsg:                     &pb.GenerateRequest{Input: &pb.GenerateRequest_Text{Text: "hello"}},
			headers:                    map[string]string{":path": "/unsupported/path"},
			wantSkipResponseProcessing: true,
		},
		{
			name:    "Embed Request missing tokenized input",
			reqMsg:  &pb.EmbedRequest{},
			headers: map[string]string{":path": "/vllm.grpc.engine.VllmEngine/Embed"},
			wantErr: true,
		},
	}
	parser := NewVllmGRPCParser()
	ctx := context.Background()

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var payload []byte
			if tt.malformedData != nil {
				payload = tt.malformedData
			} else {
				payload = createGrpcPayload(t, tt.reqMsg)
			}

			got, err := parser.ParseRequest(ctx, payload, tt.headers)

			if (err != nil) != tt.wantErr {
				t.Fatalf("ParseRequest() error = %v, wantErr %v", err, tt.wantErr)
			}

			if tt.wantErr {
				return
			}

			if got.SkipResponseProcessing != tt.wantSkipResponseProcessing {
				t.Errorf("got.SkipResponseProcessing = %v, want %v", got.SkipResponseProcessing, tt.wantSkipResponseProcessing)
			}

			if tt.wantSkipResponseProcessing && tt.want == nil {
				tt.want = &fwkrequest.InferenceRequestBody{
					Payload: fwkrequest.RawPayload(payload),
				}
			}

			if diff := cmp.Diff(tt.want, got.Body, protocmp.Transform()); diff != "" {
				t.Errorf("ParseRequest() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestVllmGRPCParser_ParseRequest_MaxOutputTokens(t *testing.T) {
	parser := NewVllmGRPCParser()
	ctx := context.Background()
	headers := map[string]string{":path": "/vllm.grpc.engine.VllmEngine/Generate"}

	tests := []struct {
		name   string
		reqMsg *pb.GenerateRequest
		want   *int64
	}{
		{
			name: "text input with max_tokens",
			reqMsg: &pb.GenerateRequest{
				Input:          &pb.GenerateRequest_Text{Text: "hello"},
				SamplingParams: &pb.SamplingParams{MaxTokens: ptr.To(uint32(256))},
			},
			want: ptr.To(int64(256)),
		},
		{
			name: "tokenized input with max_tokens",
			reqMsg: &pb.GenerateRequest{
				Input:          &pb.GenerateRequest_Tokenized{Tokenized: &pb.TokenizedInput{InputIds: []uint32{1, 2, 3}}},
				SamplingParams: &pb.SamplingParams{MaxTokens: ptr.To(uint32(128))},
			},
			want: ptr.To(int64(128)),
		},
		{
			name:   "no sampling params",
			reqMsg: &pb.GenerateRequest{Input: &pb.GenerateRequest_Text{Text: "hello"}},
			want:   nil,
		},
		{
			name: "sampling params without max_tokens",
			reqMsg: &pb.GenerateRequest{
				Input:          &pb.GenerateRequest_Text{Text: "hello"},
				SamplingParams: &pb.SamplingParams{},
			},
			want: nil,
		},
		{
			name: "explicit zero max_tokens binds",
			reqMsg: &pb.GenerateRequest{
				Input:          &pb.GenerateRequest_Text{Text: "hello"},
				SamplingParams: &pb.SamplingParams{MaxTokens: ptr.To(uint32(0))},
			},
			want: ptr.To(int64(0)),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parser.ParseRequest(ctx, createGrpcPayload(t, tt.reqMsg), headers)
			if err != nil {
				t.Fatalf("ParseRequest() error = %v", err)
			}
			if diff := cmp.Diff(tt.want, got.Body.MaxOutputTokens); diff != "" {
				t.Errorf("MaxOutputTokens mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestVllmGRPCParser_ParseResponse(t *testing.T) {
	tests := []struct {
		name    string
		respMsg proto.Message
		wantErr bool
		want    *fwkrh.ParsedResponse
	}{
		{
			name: "Valid Chunk Response",
			respMsg: &pb.GenerateResponse{
				Response: &pb.GenerateResponse_Chunk{
					Chunk: &pb.GenerateStreamChunk{
						TokenIds:         []uint32{1, 2, 3},
						PromptTokens:     10,
						CompletionTokens: 5,
						CachedTokens:     2,
					},
				},
			},
			want: &fwkrh.ParsedResponse{
				Usage: &fwkrequest.Usage{
					PromptTokens:     10,
					CompletionTokens: 5,
					TotalTokens:      15,
					PromptTokenDetails: &fwkrequest.PromptTokenDetails{
						CachedTokens: 2,
					},
				},
			},
		},

		{
			name: "Valid Complete Response",
			respMsg: &pb.GenerateResponse{
				Response: &pb.GenerateResponse_Complete{
					Complete: &pb.GenerateComplete{
						FinishReason:     "stop",
						PromptTokens:     20,
						CompletionTokens: 15,
						CachedTokens:     5,
					},
				},
			},
			want: &fwkrh.ParsedResponse{
				Usage: &fwkrequest.Usage{
					PromptTokens:     20,
					CompletionTokens: 15,
					TotalTokens:      35,
					PromptTokenDetails: &fwkrequest.PromptTokenDetails{
						CachedTokens: 5,
					},
				},
				FinishReason: "stop",
			},
		},
		{
			name: "Empty Chunk (No Tokens, Streaming intermediate)",
			respMsg: &pb.GenerateResponse{
				Response: &pb.GenerateResponse_Chunk{
					Chunk: &pb.GenerateStreamChunk{
						TokenIds: []uint32{4},
						// PromptTokens and CompletionTokens are 0
					},
				},
			},
			want: &fwkrh.ParsedResponse{
				Usage: nil,
			},
		},
		{
			name:    "Nil Response",
			respMsg: &pb.GenerateResponse{},
			wantErr: true,
		},
		{
			name: "Valid Embed Response",
			respMsg: &pb.EmbedResponse{
				PromptTokens: 10,
				Embedding:    []float32{1.0, 2.0},
				EmbeddingDim: 2,
			},
			want: &fwkrh.ParsedResponse{
				Usage: &fwkrequest.Usage{
					PromptTokens:     10,
					CompletionTokens: 0,
					TotalTokens:      10,
				},
			},
		},
		{
			name: "Valid Embed Response with Context",
			respMsg: &pb.EmbedResponse{
				PromptTokens: 10,
				Embedding:    []float32{1.0, 2.0},
				EmbeddingDim: 2,
			},
			want: &fwkrh.ParsedResponse{
				Usage: &fwkrequest.Usage{
					PromptTokens:     10,
					CompletionTokens: 0,
					TotalTokens:      10,
				},
			},
		},
		{
			name: "Valid Generate Response with Context",
			respMsg: &pb.GenerateResponse{
				Response: &pb.GenerateResponse_Complete{
					Complete: &pb.GenerateComplete{
						PromptTokens:     20,
						CompletionTokens: 15,
					},
				},
			},
			want: &fwkrh.ParsedResponse{
				Usage: &fwkrequest.Usage{
					PromptTokens:     20,
					CompletionTokens: 15,
					TotalTokens:      35,
					PromptTokenDetails: &fwkrequest.PromptTokenDetails{
						CachedTokens: 0,
					},
				},
			},
		},
	}

	parser := NewVllmGRPCParser()

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			payload := createGrpcPayload(t, tt.respMsg)
			got, err := parser.ParseResponse(context.Background(), payload, nil, false)

			if (err != nil) != tt.wantErr {
				t.Fatalf("ParseResponse() error = %v, wantErr %v", err, tt.wantErr)
			}

			if tt.wantErr {
				return
			}

			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("ParseResponse() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestVllmGRPCParser_ParseResponse_MultipleFrames covers bodies that hold more
// than one gRPC frame. The handler reassembles frames before parsing, and Envoy
// can deliver two messages in one body chunk, so a terminal Complete frame can
// share a body with a preceding chunk.
func TestVllmGRPCParser_ParseResponse_MultipleFrames(t *testing.T) {
	chunk := func(tokenIDs []uint32, prompt, completion, cached uint32) proto.Message {
		return &pb.GenerateResponse{
			Response: &pb.GenerateResponse_Chunk{
				Chunk: &pb.GenerateStreamChunk{
					TokenIds:         tokenIDs,
					PromptTokens:     prompt,
					CompletionTokens: completion,
					CachedTokens:     cached,
				},
			},
		}
	}
	complete := func(prompt, completion, cached uint32) proto.Message {
		return &pb.GenerateResponse{
			Response: &pb.GenerateResponse_Complete{
				Complete: &pb.GenerateComplete{
					FinishReason:     "stop",
					PromptTokens:     prompt,
					CompletionTokens: completion,
					CachedTokens:     cached,
				},
			},
		}
	}

	tests := []struct {
		name string
		msgs []proto.Message
		want *fwkrh.ParsedResponse
	}{
		{
			name: "Complete usage survives a preceding chunk in the same body",
			msgs: []proto.Message{chunk([]uint32{7}, 0, 0, 0), complete(11, 22, 3)},
			want: &fwkrh.ParsedResponse{
				Usage: &fwkrequest.Usage{
					PromptTokens:       11,
					CompletionTokens:   22,
					TotalTokens:        33,
					PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 3},
				},
				FinishReason: "stop",
			},
		},
		{
			name: "Cumulative counts of a later chunk replace the earlier ones",
			msgs: []proto.Message{chunk([]uint32{1}, 10, 1, 0), chunk([]uint32{2}, 10, 2, 0)},
			want: &fwkrh.ParsedResponse{
				Usage: &fwkrequest.Usage{
					PromptTokens:       10,
					CompletionTokens:   2,
					TotalTokens:        12,
					PromptTokenDetails: &fwkrequest.PromptTokenDetails{},
				},
			},
		},
		{
			name: "A zero cached count does not erase the one an earlier frame reported",
			msgs: []proto.Message{chunk([]uint32{1}, 10, 1, 4), complete(10, 9, 0)},
			want: &fwkrh.ParsedResponse{
				Usage: &fwkrequest.Usage{
					PromptTokens:       10,
					CompletionTokens:   9,
					TotalTokens:        19,
					PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 4},
				},
				FinishReason: "stop",
			},
		},
		{
			name: "A frame without counts does not clear the counts before it",
			msgs: []proto.Message{complete(10, 9, 2), chunk([]uint32{3}, 0, 0, 0)},
			want: &fwkrh.ParsedResponse{
				Usage: &fwkrequest.Usage{
					PromptTokens:       10,
					CompletionTokens:   9,
					TotalTokens:        19,
					PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 2},
				},
				FinishReason: "stop",
			},
		},
		{
			name: "Only chunks without counts report no usage",
			msgs: []proto.Message{chunk([]uint32{1}, 0, 0, 0), chunk([]uint32{2}, 0, 0, 0)},
			want: &fwkrh.ParsedResponse{},
		},
	}

	parser := NewVllmGRPCParser()
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var body []byte
			for _, msg := range tt.msgs {
				body = append(body, createGrpcPayload(t, msg)...)
			}

			got, err := parser.ParseResponse(context.Background(), body, nil, false)
			if err != nil {
				t.Fatalf("ParseResponse() error = %v, want nil", err)
			}
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("ParseResponse() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestVllmGRPCParser_ParseResponse_TruncatedTrailingFrame checks that a body
// whose last frame is cut short still reports the usage of the frames before it.
func TestVllmGRPCParser_ParseResponse_TruncatedTrailingFrame(t *testing.T) {
	body := createGrpcPayload(t, &pb.GenerateResponse{
		Response: &pb.GenerateResponse_Complete{
			Complete: &pb.GenerateComplete{
				FinishReason:     "stop",
				PromptTokens:     5,
				CompletionTokens: 6,
			},
		},
	})
	body = append(body, 0, 0, 0)

	got, err := NewVllmGRPCParser().ParseResponse(context.Background(), body, nil, false)
	if err == nil {
		t.Fatal("ParseResponse() error = nil, want a truncated frame error")
	}
	want := &fwkrh.ParsedResponse{
		Usage: &fwkrequest.Usage{
			PromptTokens:       5,
			CompletionTokens:   6,
			TotalTokens:        11,
			PromptTokenDetails: &fwkrequest.PromptTokenDetails{},
		},
		FinishReason: "stop",
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("ParseResponse() mismatch (-want +got):\n%s", diff)
	}
}

func TestVllmGRPCParser_Claims(t *testing.T) {
	parser := NewVllmGRPCParser()
	got := parser.Claims()
	want := fwkrh.Claims{
		Paths: []string{
			vllmGeneratePath,
			vllmEmbedPath,
		},
		Protocols: []v1.AppProtocol{v1.AppProtocolH2C},
	}

	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Claims() mismatch (-want +got):\n%s", diff)
	}
}

// capturedLog records one Info call's level, message, and structured fields.
type capturedLog struct {
	level  int
	msg    string
	fields map[string]any
}

// logCaptureSink records Info calls through DEBUG.
type logCaptureSink struct {
	infos []capturedLog
}

func (s *logCaptureSink) Init(logr.RuntimeInfo)       {}
func (s *logCaptureSink) Enabled(level int) bool      { return level <= logging.DEBUG }
func (s *logCaptureSink) Error(error, string, ...any) {}
func (s *logCaptureSink) Info(level int, msg string, kvs ...any) {
	fields := make(map[string]any, len(kvs)/2)
	for i := 0; i+1 < len(kvs); i += 2 {
		if k, ok := kvs[i].(string); ok {
			fields[k] = kvs[i+1]
		}
	}
	s.infos = append(s.infos, capturedLog{level: level, msg: msg, fields: fields})
}
func (s *logCaptureSink) WithValues(...any) logr.LogSink { return s }
func (s *logCaptureSink) WithName(string) logr.LogSink   { return s }

func TestVllmGRPCParser_MultimodalHashLogging(t *testing.T) {
	placeholders := []*pb.PlaceholderRange{{Length: 1}, {Offset: 1, Length: 1}, {Offset: 2, Length: 1}}
	hashlessLog := func(total int, indices ...int) capturedLog {
		return capturedLog{
			level:  logging.DEBUG,
			msg:    "multimodal placeholders without hashes are excluded from cache keys",
			fields: map[string]any{"count": len(indices), "indices": indices, "totalFeatures": total},
		}
	}
	parser := NewVllmGRPCParser()
	for _, tt := range []struct {
		name         string
		placeholders []*pb.PlaceholderRange
		hashes       []string
		want         []capturedLog
	}{
		{
			name:         "nonconsecutive empty hashes",
			placeholders: placeholders,
			hashes:       []string{"", "hash-b", ""},
			want:         []capturedLog{hashlessLog(3, 0, 2)},
		},
		{
			name:         "one empty hash",
			placeholders: placeholders,
			hashes:       []string{"hash-a", "", "hash-c"},
			want:         []capturedLog{hashlessLog(3, 1)},
		},
		{
			name:         "absent hashes",
			placeholders: placeholders[:2],
			want:         []capturedLog{hashlessLog(2, 0, 1)},
		},
		{
			name:         "mismatched lengths",
			placeholders: placeholders[:2],
			hashes:       []string{"hash-a"},
			want: []capturedLog{
				{
					level:  logging.DEBUG,
					msg:    "mm_hashes and mm_placeholders lengths differ; no hash is paired",
					fields: map[string]any{"hashes": 1, "placeholders": 2},
				},
				hashlessLog(2, 0, 1),
			},
		},
		{
			name:         "all hashes present",
			placeholders: placeholders[:2],
			hashes:       []string{"hash-a", "hash-b"},
		},
		{
			name:   "orphan hashes",
			hashes: []string{"orphan"},
			want: []capturedLog{
				{
					level:  logging.DEBUG,
					msg:    "mm_hashes without mm_placeholders; dropping multimodal hashes",
					fields: map[string]any{"hashes": 1},
				},
			},
		},
		{name: "no features or hashes"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			sink := &logCaptureSink{}
			ctx := log.IntoContext(context.Background(), logr.New(sink))
			req := &pb.GenerateRequest{
				Input: &pb.GenerateRequest_Tokenized{
					Tokenized: &pb.TokenizedInput{InputIds: []uint32{1, 2, 3}},
				},
				MmInputs: &pb.MultimodalInputs{MmPlaceholders: tt.placeholders, MmHashes: tt.hashes},
			}
			_, err := parser.ParseRequest(ctx, createGrpcPayload(t, req),
				map[string]string{":path": "/vllm.grpc.engine.VllmEngine/Generate"})
			require.NoError(t, err)
			assert.ElementsMatch(t, tt.want, sink.infos)
		})
	}
}

func TestVllmGRPCParser_ParseResponse_FinishReason(t *testing.T) {
	t.Parallel()

	parser := NewVllmGRPCParser()
	tests := []struct {
		name             string
		finishReason     string
		wantHasToolCalls bool
	}{
		{name: "stop", finishReason: "stop"},
		{name: "length", finishReason: "length"},
		{name: "abort", finishReason: "abort"},
		{name: "tool_calls", finishReason: "tool_calls", wantHasToolCalls: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			payload := createGrpcPayload(t, &pb.GenerateResponse{
				Response: &pb.GenerateResponse_Complete{
					Complete: &pb.GenerateComplete{
						FinishReason:     tt.finishReason,
						PromptTokens:     10,
						CompletionTokens: 5,
					},
				},
			})
			got, err := parser.ParseResponse(context.Background(), payload, nil, true)
			require.NoError(t, err)
			require.NotNil(t, got)
			assert.Equal(t, tt.finishReason, got.FinishReason)
			assert.Equal(t, tt.wantHasToolCalls, got.HasToolCalls)
		})
	}
}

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

package vertexai

import (
	"context"
	"encoding/binary"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/testing/protocmp"
	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	"cloud.google.com/go/aiplatform/apiv1beta1/aiplatformpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"google.golang.org/genproto/googleapis/api/httpbody"
	"google.golang.org/protobuf/proto"
)

func TestParseRequest(t *testing.T) {
	parser := NewVertexAIParser()

	jsonPayload := []byte(`{"messages":[{"role":"user","content":"Hello"}],"stream":true}`)

	reqMsg := &aiplatformpb.ChatCompletionsRequest{
		HttpBody: &httpbody.HttpBody{
			Data: jsonPayload,
		},
	}

	validBody, err := createGrpcFrame(reqMsg)
	if err != nil {
		t.Fatalf("Failed to create gRPC frame: %v", err)
	}

	streamRawPredictResponsesPayload := []byte(`{"input":"Hello from stream raw predict"}`)

	streamRawPredictReqMsg := &aiplatformpb.StreamRawPredictRequest{
		HttpBody: &httpbody.HttpBody{
			Data: streamRawPredictResponsesPayload,
		},
	}

	validStreamRawPredictBody, err := createGrpcFrame(streamRawPredictReqMsg)
	if err != nil {
		t.Fatalf("Failed to create gRPC frame: %v", err)
	}

	rawPredictResponsesPayload := []byte(`{"input":"Hello from raw predict"}`)

	rawPredictReqMsg := &aiplatformpb.RawPredictRequest{
		HttpBody: &httpbody.HttpBody{
			Data: rawPredictResponsesPayload,
		},
	}

	validRawPredictBody, err := createGrpcFrame(rawPredictReqMsg)
	if err != nil {
		t.Fatalf("Failed to create gRPC frame: %v", err)
	}

	tests := []struct {
		name       string
		body       []byte
		headers    map[string]string
		wantErr    string
		wantResult *fwkrh.ParseResult
	}{
		{
			name: "Success - ChatCompletions",
			body: validBody,
			headers: map[string]string{
				":path":        "/google.cloud.aiplatform.v1beta1.PredictionService/ChatCompletions",
				"content-type": "application/grpc",
			},
			wantResult: &fwkrh.ParseResult{
				Body: &fwkrequest.InferenceRequestBody{
					ChatCompletions: &fwkrequest.ChatCompletionsRequest{
						Messages: []fwkrequest.Message{
							{Role: "user", Content: fwkrequest.Content{Raw: "Hello"}},
						},
					},
					Stream:     true,
					Payload:    fwkrequest.PayloadProto{Message: reqMsg},
					RawBody:    reqMsg.GetHttpBody().GetData(),
					ParsedPath: reqcommon.PathChatCompletions,
				},
				SkipResponseProcessing: false,
			},
		},
		{
			name: "Success - StreamRawPredict",
			body: validStreamRawPredictBody,
			headers: map[string]string{
				":path":        "/google.cloud.aiplatform.v1beta1.PredictionService/StreamRawPredict",
				"content-type": "application/grpc",
			},
			wantResult: &fwkrh.ParseResult{
				Body: &fwkrequest.InferenceRequestBody{
					Responses: &fwkrequest.ResponsesRequest{
						Input: "Hello from stream raw predict",
					},
					Payload:    fwkrequest.PayloadProto{Message: streamRawPredictReqMsg},
					RawBody:    streamRawPredictReqMsg.GetHttpBody().GetData(),
					ParsedPath: reqcommon.PathResponses,
				},
				SkipResponseProcessing: false,
			},
		},
		{
			name: "Success - RawPredict",
			body: validRawPredictBody,
			headers: map[string]string{
				":path":        "/google.cloud.aiplatform.v1beta1.PredictionService/RawPredict",
				"content-type": "application/grpc",
			},
			wantResult: &fwkrh.ParseResult{
				Body: &fwkrequest.InferenceRequestBody{
					Responses: &fwkrequest.ResponsesRequest{
						Input: "Hello from raw predict",
					},
					Payload:    fwkrequest.PayloadProto{Message: rawPredictReqMsg},
					RawBody:    rawPredictReqMsg.GetHttpBody().GetData(),
					ParsedPath: reqcommon.PathResponses,
				},
				SkipResponseProcessing: false,
			},
		},
		{
			name:    "Unsupported Path",
			body:    []byte{},
			headers: map[string]string{":path": "/unsupported/path", "content-type": "application/grpc"},
			wantResult: &fwkrh.ParseResult{
				Body: &fwkrequest.InferenceRequestBody{
					Payload: fwkrequest.RawPayload([]byte{}),
				},
				SkipResponseProcessing: true,
			},
		},
		{
			name:    "Invalid gRPC frame",
			body:    []byte{0, 0, 0, 0}, // Too short
			headers: map[string]string{":path": "/google.cloud.aiplatform.v1beta1.PredictionService/ChatCompletions", "content-type": "application/grpc"},
			wantErr: "invalid gRPC frame",
		},
		{
			name:    "Invalid proto message",
			body:    []byte{0, 0, 0, 0, 1, 0xFF}, // Valid header, invalid payload
			headers: map[string]string{":path": "/google.cloud.aiplatform.v1beta1.PredictionService/ChatCompletions", "content-type": "application/grpc"},
			wantErr: "unmarshaling ChatCompletionsRequest",
		},
		{
			name:    "Invalid proto message - StreamRawPredict",
			body:    []byte{0, 0, 0, 0, 1, 0xFF}, // Valid header, invalid payload
			headers: map[string]string{":path": "/google.cloud.aiplatform.v1beta1.PredictionService/StreamRawPredict", "content-type": "application/grpc"},
			wantErr: "unmarshaling StreamRawPredictRequest",
		},
		{
			name:    "Invalid proto message - RawPredict",
			body:    []byte{0, 0, 0, 0, 1, 0xFF}, // Valid header, invalid payload
			headers: map[string]string{":path": "/google.cloud.aiplatform.v1beta1.PredictionService/RawPredict", "content-type": "application/grpc"},
			wantErr: "unmarshaling RawPredictRequest",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			res, err := parser.ParseRequest(context.Background(), tc.body, tc.headers)
			if tc.wantErr != "" {
				if err == nil {
					t.Fatal("Expected error, got nil")
				}
				if !strings.Contains(err.Error(), tc.wantErr) {
					t.Errorf("Expected error containing %q, got %v", tc.wantErr, err)
				}
				return
			}
			if err != nil {
				t.Fatalf("ParseRequest failed: %v", err)
			}

			if diff := cmp.Diff(tc.wantResult, res, protocmp.Transform()); diff != "" {
				t.Errorf("ParseResult mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func createGrpcFrame(msg proto.Message) ([]byte, error) {
	payload, err := proto.Marshal(msg)
	if err != nil {
		return nil, err
	}
	return createGrpcFrameRaw(payload)
}

func TestParseResponse(t *testing.T) {
	parser := NewVertexAIParser()

	jsonPayload := []byte(`{"object":"chat.completion","usage":{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30}}`)
	httpBody := &httpbody.HttpBody{
		Data: jsonPayload,
	}
	httpBodyBytes, err := proto.Marshal(httpBody)
	if err != nil {
		t.Fatalf("Failed to marshal HttpBody: %v", err)
	}
	validBody, err := createGrpcFrameRaw(httpBodyBytes)
	if err != nil {
		t.Fatalf("Failed to create gRPC frame: %v", err)
	}

	invalidProtoBody, _ := createGrpcFrameRaw([]byte{0xFF})

	contentBytes, err := proto.Marshal(&httpbody.HttpBody{Data: []byte(`{"choices":[{"delta":{"content":"Hi"}}]}`)})
	if err != nil {
		t.Fatalf("Failed to marshal HttpBody: %v", err)
	}
	contentFrame, err := createGrpcFrameRaw(contentBytes)
	if err != nil {
		t.Fatalf("Failed to create gRPC frame: %v", err)
	}
	twoFrameBody := append(append([]byte{}, contentFrame...), validBody...)

	eventStreamBytes, err := proto.Marshal(&httpbody.HttpBody{
		ContentType: "text/event-stream",
		Data:        []byte("data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":20,\"total_tokens\":30}}\n\ndata: [DONE]\n\n"),
	})
	if err != nil {
		t.Fatalf("Failed to marshal HttpBody: %v", err)
	}
	eventStreamBody, err := createGrpcFrameRaw(eventStreamBytes)
	if err != nil {
		t.Fatalf("Failed to create gRPC frame: %v", err)
	}

	tests := []struct {
		name       string
		body       []byte
		headers    map[string]string
		wantErr    string
		wantResult *fwkrh.ParsedResponse
	}{
		{
			name:       "Empty body",
			body:       []byte{},
			headers:    nil,
			wantResult: nil,
		},
		{
			name:    "Valid JSON response",
			body:    validBody,
			headers: map[string]string{"content-type": "application/grpc"},
			wantResult: &fwkrh.ParsedResponse{
				Usage: &fwkrequest.Usage{PromptTokens: 10, CompletionTokens: 20, TotalTokens: 30},
			},
		},
		{
			name:    "Usage in a later frame of the chunk",
			body:    twoFrameBody,
			headers: map[string]string{"content-type": "application/grpc"},
			wantResult: &fwkrh.ParsedResponse{
				Usage: &fwkrequest.Usage{PromptTokens: 10, CompletionTokens: 20, TotalTokens: 30},
			},
		},
		{
			name:    "Event stream HttpBody",
			body:    eventStreamBody,
			headers: map[string]string{"content-type": "application/grpc"},
			wantResult: &fwkrh.ParsedResponse{
				Usage:          &fwkrequest.Usage{PromptTokens: 10, CompletionTokens: 20, TotalTokens: 30},
				StreamedEvents: 2,
			},
		},
		{
			name:    "Usage read past an invalid frame",
			body:    append(append([]byte{}, invalidProtoBody...), validBody...),
			headers: map[string]string{"content-type": "application/grpc"},
			wantErr: "unmarshaling HttpBody response",
			wantResult: &fwkrh.ParsedResponse{
				Usage: &fwkrequest.Usage{PromptTokens: 10, CompletionTokens: 20, TotalTokens: 30},
			},
		},
		{
			name:    "Usage read before an incomplete trailing frame",
			body:    append(append([]byte{}, validBody...), contentFrame[:8]...),
			headers: map[string]string{"content-type": "application/grpc"},
			wantErr: "incomplete gRPC payload",
			wantResult: &fwkrh.ParsedResponse{
				Usage: &fwkrequest.Usage{PromptTokens: 10, CompletionTokens: 20, TotalTokens: 30},
			},
		},
		{
			name:    "Invalid gRPC frame",
			body:    []byte{0, 0, 0, 0},
			headers: map[string]string{"content-type": "application/grpc"},
			wantErr: "invalid gRPC frame",
		},
		{
			name:    "Invalid proto message",
			body:    invalidProtoBody,
			headers: map[string]string{"content-type": "application/grpc"},
			wantErr: "unmarshaling HttpBody response",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			resp, err := parser.ParseResponse(context.Background(), tc.body, tc.headers, false)
			if tc.wantErr != "" {
				if err == nil {
					t.Fatal("Expected error, got nil")
				}
				if !strings.Contains(err.Error(), tc.wantErr) {
					t.Errorf("Expected error containing %q, got %v", tc.wantErr, err)
				}
			} else if err != nil {
				t.Fatalf("ParseResponse failed: %v", err)
			}

			if diff := cmp.Diff(tc.wantResult, resp, protocmp.Transform()); diff != "" {
				t.Errorf("ParsedResponse mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestParseResponseStopReasonAcrossFrames(t *testing.T) {
	parser := NewVertexAIParser()
	frame := func(data string) []byte {
		body := &httpbody.HttpBody{ContentType: "text/event-stream", Data: []byte(data)}
		payload, err := proto.Marshal(body)
		if err != nil {
			t.Fatalf("Failed to marshal HttpBody: %v", err)
		}
		framed, err := createGrpcFrameRaw(payload)
		if err != nil {
			t.Fatalf("Failed to create gRPC frame: %v", err)
		}
		return framed
	}

	tests := []struct {
		name         string
		body         []byte
		want         fwkrh.StopReason
		wantTerminal bool
	}{
		{
			name: "function_call_then_completed",
			body: append(
				frame("event: response.output_item.done\ndata: "+`{"type":"response.output_item.done","item":{"type":"function_call"}}`+"\n\n"),
				frame("event: response.completed\ndata: "+`{"type":"response.completed","response":{}}`+"\n\n")...,
			),
			want: fwkrh.StopReasonToolCall,
		},
		{
			name: "function_call_then_failed",
			body: append(
				frame("event: response.output_item.done\ndata: "+`{"type":"response.output_item.done","item":{"type":"function_call"}}`+"\n\n"),
				frame("event: response.failed\ndata: "+`{"type":"response.failed","response":{"status":"failed"}}`+"\n\n")...,
			),
			want:         fwkrh.StopReasonUnknown,
			wantTerminal: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parser.ParseResponse(context.Background(), tt.body, map[string]string{"content-type": "application/grpc"}, true)
			require.NoError(t, err)
			require.Equal(t, tt.want, got.StopReason)
			require.Equal(t, tt.wantTerminal, got.StopReasonTerminalFailure)
		})
	}
}

func TestVertexAIParser_Metadata(t *testing.T) {
	parser := NewVertexAIParser()

	typedName := parser.TypedName()
	if typedName.Type != VertexAIParserType {
		t.Errorf("Expected type %s, got %s", VertexAIParserType, typedName.Type)
	}
	if typedName.Name != VertexAIParserType {
		t.Errorf("Expected name %s, got %s", VertexAIParserType, typedName.Name)
	}

	got := parser.Claims()
	want := fwkrh.Claims{
		Paths: []string{
			chatCompletionsMethod,
			streamRawPredictServiceMethod,
			rawPredictServiceMethod,
		},
		Protocols: []v1.AppProtocol{v1.AppProtocolH2C},
	}

	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Claims() mismatch (-want +got):\n%s", diff)
	}
}

func createGrpcFrameRaw(payload []byte) ([]byte, error) {
	frame := make([]byte, 5+len(payload))
	frame[0] = 0                                                // uncompressed
	binary.BigEndian.PutUint32(frame[1:], uint32(len(payload))) //#nosec G115 -- test fixture, small gRPC frame payloads
	copy(frame[5:], payload)
	return frame, nil
}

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

package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"testing"

	corev3 "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	pb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/types/known/structpb"
	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	apixv1 "github.com/llm-d/llm-d-router/apix/v1"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/handlers"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
	fwkapix "github.com/llm-d/llm-d-router/test/framework/apix"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

const (
	podName    = "pod1"
	podAddress = "1.2.3.4"
	poolPort   = int32(5678)
	namespace  = "ns1"
)

func testMetadataContext(t *testing.T, phase string) *corev3.Metadata {
	t.Helper()
	value, err := structpb.NewStruct(map[string]any{"phase": phase})
	require.NoError(t, err)
	return &corev3.Metadata{
		FilterMetadata: map[string]*structpb.Struct{"test": value},
	}
}

func TestServer(t *testing.T) {
	tests := []struct {
		name              string
		streamInRequest   bool
		streamingResponse bool
		hasTrailer        bool
	}{
		{
			name:              "Streaming response with trailers",
			streamInRequest:   false,
			streamingResponse: true,
			hasTrailer:        true,
		},
		{
			name:              "Non-streaming response with trailers",
			streamInRequest:   false,
			streamingResponse: false,
			hasTrailer:        true,
		},
		{
			name:              "Streaming response without trailers",
			streamInRequest:   false,
			streamingResponse: true,
			hasTrailer:        false,
		},
		{
			name:              "Non-streaming response without trailers",
			streamInRequest:   false,
			streamingResponse: false,
			hasTrailer:        false,
		},
		{
			name:              "Request with stream=true and streaming response with trailers",
			streamInRequest:   true,
			streamingResponse: true,
			hasTrailer:        true,
		},
		{
			name:              "Request with stream=true with non-streaming response header",
			streamInRequest:   true,
			streamingResponse: false,
			hasTrailer:        true,
		},
		{
			name:              "Streaming solely by response header",
			streamInRequest:   false,
			streamingResponse: true,
			hasTrailer:        false,
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			runStreamingTest(t, test.streamInRequest, test.streamingResponse, test.hasTrailer)
		})
	}
}

func TestServer_TextToSpeechRawAudioStream(t *testing.T) {
	model := fwkapix.MakeV1InferenceObjective("v1").
		CreationTimestamp(metav1.Unix(1000, 0)).ObjRef()

	director := &testDirector{}
	ctx, cancel, ds := testutils.PrepareForTestStreamingServer(t, []*apixv1.InferenceObjective{model},
		[]*v1.Pod{{ObjectMeta: metav1.ObjectMeta{Name: podName}}}, "test-pool1", namespace, poolPort)
	streamingServer := handlers.NewStreamingServerWithEngine(engine.NewWithDependencies(engine.Dependencies{
		Datastore:      ds,
		Director:       director,
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
	}), 0, 0)

	testListener, errChan := testutils.SetupTestStreamingServer(ctx, t, streamingServer)
	process, conn := testutils.GetStreamingServerClient(ctx, t, testListener)
	defer conn.Close()

	headers := testutils.BuildEnvoyGRPCHeaders(map[string]string{
		":method":      "POST",
		":path":        "/v1/audio/speech",
		"x-request-id": "test-request-id",
	}, true)
	require.NoError(t, process.Send(&pb.ProcessingRequest{
		Request: &pb.ProcessingRequest_RequestHeaders{
			RequestHeaders: headers,
		},
	}))

	requestBody := []byte(`{
		"model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
		"input": "Stream this response.",
		"stream": false,
		"stream_format": "audio",
		"response_format": "pcm"
	}`)
	require.NoError(t, process.Send(&pb.ProcessingRequest{
		Request: &pb.ProcessingRequest_RequestBody{
			RequestBody: &pb.HttpBody{
				Body:        requestBody,
				EndOfStream: true,
			},
		},
	}))

	response, err := process.Recv()
	require.NoError(t, err)
	require.NotNil(t, response.GetRequestHeaders())
	response, err = process.Recv()
	require.NoError(t, err)
	require.NotNil(t, response.GetRequestBody())
	require.NotNil(t, director.lastInferenceRequestBody)
	require.True(t, director.lastInferenceRequestBody.Stream)

	headers = testutils.BuildEnvoyGRPCHeaders(map[string]string{
		"content-type": "audio/pcm",
	}, true)
	require.NoError(t, process.Send(&pb.ProcessingRequest{
		Request: &pb.ProcessingRequest_ResponseHeaders{
			ResponseHeaders: headers,
		},
	}))
	response, err = process.Recv()
	require.NoError(t, err)
	require.NotNil(t, response.GetResponseHeaders())

	chunks := [][]byte{[]byte("first audio chunk"), []byte("second audio chunk")}
	for i, chunk := range chunks {
		endOfStream := i == len(chunks)-1
		require.NoError(t, sendResponseBody(process, chunk, endOfStream))

		response, err = process.Recv()
		require.NoError(t, err)
		bodyResponse := response.GetResponseBody()
		require.NotNil(t, bodyResponse)
		streamedResponse := bodyResponse.Response.BodyMutation.GetStreamedResponse()
		require.NotNil(t, streamedResponse)
		require.Equal(t, chunk, streamedResponse.Body)
		require.Equal(t, endOfStream, streamedResponse.EndOfStream)
	}

	require.Equal(t, 1, director.handleResponseBodyEndStreamCount)

	cancel()
	require.NoError(t, <-errChan)
	testListener.Close()
}

func runStreamingTest(t *testing.T, streamInRequest bool, streamingResponse bool, hasTrailers bool) {
	t.Helper()

	expectedMutatedBodyMap := map[string]any{
		"model":  "v1",
		"prompt": "Is banana tasty?",
	}
	if streamInRequest {
		expectedMutatedBodyMap["stream"] = true
	}
	expectedMutatedBodyBytes, _ := json.Marshal(expectedMutatedBodyMap)
	contentLength := strconv.Itoa(len(expectedMutatedBodyBytes))
	expectedBody := string(expectedMutatedBodyBytes)
	expectedRequestHeaders := map[string]string{
		metadata.DestinationEndpointKey: fmt.Sprintf("%s:%d", podAddress, poolPort),
		"Content-Length":                contentLength,
	}
	// The EPP returns the request ID it resolved, so the client can quote the
	// value the EPP logs and spans carry.
	expectedResponseHeaders := map[string]string{"x-went-into-resp-headers": "true", "x-request-id": "test-request-id"}
	expectedSchedulerHeaders := map[string]string{":method": "POST", "x-test": "body", "x-request-id": "test-request-id"}

	model := fwkapix.MakeV1InferenceObjective("v1").
		CreationTimestamp(metav1.Unix(1000, 0)).ObjRef()

	director := &testDirector{}
	ctx, cancel, ds := testutils.PrepareForTestStreamingServer(t, []*apixv1.InferenceObjective{model},
		[]*v1.Pod{{ObjectMeta: metav1.ObjectMeta{Name: podName}}}, "test-pool1", namespace, poolPort)
	streamingServer := handlers.NewStreamingServerWithEngine(engine.NewWithDependencies(engine.Dependencies{
		Config:         engine.Config{EnableRequestIDResponseHeader: true},
		Datastore:      ds,
		Director:       director,
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
	}), 0, 0)

	testListener, errChan := testutils.SetupTestStreamingServer(ctx, t, streamingServer)
	process, conn := testutils.GetStreamingServerClient(ctx, t, testListener)
	defer conn.Close()

	// Send request headers - no response expected
	headers := testutils.BuildEnvoyGRPCHeaders(map[string]string{
		"x-test":                   "body",
		":method":                  "POST",
		metadata.FlowFairnessIDKey: "a-very-interesting-fairness-id",
		"x-request-id":             "test-request-id",
	}, true)
	request := &pb.ProcessingRequest{
		Request: &pb.ProcessingRequest_RequestHeaders{
			RequestHeaders: headers,
		},
		MetadataContext: testMetadataContext(t, "headers"),
	}
	err := process.Send(request)
	if err != nil {
		t.Error("Error sending request headers", err)
	}

	// Send request body
	requestBody := "{\"model\":\"food-review\",\"prompt\":\"Is banana tasty?\"}"
	if streamInRequest {
		requestBody = "{\"model\":\"food-review\",\"prompt\":\"Is banana tasty?\",\"stream\":true}"
	}
	request = &pb.ProcessingRequest{
		Request: &pb.ProcessingRequest_RequestBody{
			RequestBody: &pb.HttpBody{
				Body:        []byte(requestBody),
				EndOfStream: true,
			},
		},
		MetadataContext: testMetadataContext(t, "body"),
	}
	err = process.Send(request)
	if err != nil {
		t.Error("Error sending request body", err)
	}

	// Receive request headers and check
	responseReqHeaders, err := process.Recv()
	if err != nil {
		t.Error("Error receiving response", err)
	} else {
		switch {
		case responseReqHeaders == nil || responseReqHeaders.GetRequestHeaders() == nil ||
			responseReqHeaders.GetRequestHeaders().Response == nil ||
			responseReqHeaders.GetRequestHeaders().Response.HeaderMutation == nil ||
			responseReqHeaders.GetRequestHeaders().Response.HeaderMutation.SetHeaders == nil:
			t.Error("Invalid request headers response")
		case !testutils.CheckEnvoyGRPCHeaders(t, responseReqHeaders.GetRequestHeaders().Response, expectedRequestHeaders):
			t.Error("Incorrect request headers")
		default:
			reqRemoved := responseReqHeaders.GetRequestHeaders().Response.HeaderMutation.GetRemoveHeaders()
			for _, preserved := range []string{"x-test", "x-request-id", ":method"} {
				require.NotContains(t, reqRemoved, preserved, "unchanged request header must not be removed")
			}
		}
	}

	// Receive request body and check
	responseReqBody, err := process.Recv()
	if err != nil {
		t.Error("Error receiving response", err)
	} else {
		if responseReqBody == nil || responseReqBody.GetRequestBody() == nil ||
			responseReqBody.GetRequestBody().Response == nil ||
			responseReqBody.GetRequestBody().Response.BodyMutation == nil ||
			responseReqBody.GetRequestBody().Response.BodyMutation.GetStreamedResponse() == nil {
			t.Error("Invalid request body response")
		} else {
			body := responseReqBody.GetRequestBody().Response.BodyMutation.GetStreamedResponse().Body
			if string(body) != expectedBody {
				t.Errorf("Incorrect body %s expected %s", string(body), expectedBody)
			}
		}
	}

	// Check headers passed to the scheduler
	for expectedKey, expectedValue := range expectedSchedulerHeaders {
		got, ok := director.requestHeaders[expectedKey]
		if !ok {
			t.Errorf("Missing header %s", expectedKey)
		} else if got != expectedValue {
			t.Errorf("Incorrect value for header %s, want %s got %s", expectedKey, expectedValue, got)
		}
	}
	require.Equal(t, map[string]any{
		"test": map[string]any{"phase": "body"},
	}, director.requestMetadata)

	// Send response headers
	if streamingResponse {
		// If response is streaming, the header should have text/event-stream.
		headers = testutils.BuildEnvoyGRPCHeaders(map[string]string{"x-test": "body", ":method": "POST", "content-type": "text/event-stream"}, true)
	} else {
		headers = testutils.BuildEnvoyGRPCHeaders(map[string]string{"x-test": "body", ":method": "POST"}, false)
	}

	request = &pb.ProcessingRequest{
		Request: &pb.ProcessingRequest_ResponseHeaders{
			ResponseHeaders: headers,
		},
	}
	err = process.Send(request)
	if err != nil {
		t.Error("Error sending response", err)
	}

	// Receive response headers and check
	response, err := process.Recv()
	if err != nil {
		t.Error("Error receiving response", err)
	} else {
		switch {
		case response == nil || response.GetResponseHeaders() == nil || response.GetResponseHeaders().Response == nil ||
			response.GetResponseHeaders().Response.HeaderMutation == nil ||
			response.GetResponseHeaders().Response.HeaderMutation.SetHeaders == nil:
			t.Error("Invalid response")
		case !testutils.CheckEnvoyGRPCHeaders(t, response.GetResponseHeaders().Response, expectedResponseHeaders):
			t.Error("Incorrect response headers")
		default:
			respRemoved := response.GetResponseHeaders().Response.HeaderMutation.GetRemoveHeaders()
			for _, preserved := range []string{"x-test", ":method", "content-type"} {
				require.NotContains(t, respRemoved, preserved, "unchanged response header must not be removed")
			}
		}
	}

	// EndOfStream (eos) is true ONLY if we are NOT sending trailers later.
	if err := sendResponseBody(process, []byte("test response body"), !hasTrailers); err != nil {
		t.Fatalf("failed to send response body: %v", err)
	}

	switch {
	case !hasTrailers:
		if err := recvResponseBody(process); err != nil {
			t.Fatalf("failed to receive response body (no trailers case): %v", err)
		}
	case streamInRequest || streamingResponse:
		// For streaming case, ext_proc will first receive the response before getting trailers.
		if err := recvResponseBody(process); err != nil {
			t.Fatalf("failed to receive response body (streaming case): %v", err)
		}
		if err := sendResponseTrailers(process); err != nil {
			t.Fatalf("failed to send response trailers (streaming case): %v", err)
		}
		if err := recvResponseTrailers(process); err != nil {
			t.Fatalf("failed to receive response trailers (streaming case): %v", err)
		}
	default:
		// For non-streaming case, ext_proc will receive response until the trailer is sent by the client.
		if err := sendResponseTrailers(process); err != nil {
			t.Fatalf("failed to send response trailers (non-streaming case): %v", err)
		}
		if err := recvResponseBody(process); err != nil {
			t.Fatalf("failed to receive response body (non-streaming case): %v", err)
		}
		if err := recvResponseTrailers(process); err != nil {
			t.Fatalf("failed to receive response trailers (non-streaming case): %v", err)
		}
	}

	if director.handleResponseBodyEndStreamCount != 1 {
		t.Errorf("HandleResponseBody was called with endOfStream=true %d times, expected 1", director.handleResponseBodyEndStreamCount)
	}

	cancel()
	require.NoError(t, <-errChan)
	testListener.Close()
}

func sendResponseBody(stream pb.ExternalProcessor_ProcessClient, data []byte, eos bool) error {
	req := &pb.ProcessingRequest{
		Request: &pb.ProcessingRequest_ResponseBody{
			ResponseBody: &pb.HttpBody{
				Body:        data,
				EndOfStream: eos,
			},
		},
	}
	if err := stream.Send(req); err != nil {
		return fmt.Errorf("sendBody failed: %w", err)
	}
	return nil
}

func sendResponseTrailers(stream pb.ExternalProcessor_ProcessClient) error {
	req := &pb.ProcessingRequest{
		Request: &pb.ProcessingRequest_ResponseTrailers{
			ResponseTrailers: &pb.HttpTrailers{},
		},
	}
	if err := stream.Send(req); err != nil {
		return fmt.Errorf("sendTrailers failed: %w", err)
	}
	return nil
}

func recvResponseBody(stream pb.ExternalProcessor_ProcessClient) error {
	resp, err := stream.Recv()
	if err != nil {
		return fmt.Errorf("recvBody failed: %w", err)
	}
	if resp == nil || resp.GetResponseBody() == nil {
		return fmt.Errorf("recvBody: expected ResponseBody, got %v", resp)
	}
	return nil
}

func recvResponseTrailers(stream pb.ExternalProcessor_ProcessClient) error {
	resp, err := stream.Recv()
	if err != nil {
		return fmt.Errorf("recvTrailers failed: %w", err)
	}
	if resp == nil || resp.GetResponseTrailers() == nil {
		return fmt.Errorf("recvTrailers: expected ResponseTrailers, got %v", resp)
	}
	return nil
}

type testDirector struct {
	requestHeaders                   map[string]string
	requestMetadata                  map[string]any
	handleResponseBodyEndStreamCount int
	lastInferenceRequestBody         *fwkrequest.InferenceRequestBody
}

func (ts *testDirector) HandleRequest(ctx context.Context, reqCtx *requestcontrol.RequestContext, inferenceRequestBody *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	ts.requestHeaders = reqCtx.Request.Headers
	ts.requestMetadata = reqCtx.Request.Metadata
	ts.lastInferenceRequestBody = inferenceRequestBody

	bodyMap := make(map[string]any)
	if err := json.Unmarshal(reqCtx.Request.RawBody, &bodyMap); err != nil {
		return reqCtx, err
	}
	bodyMap["model"] = "v1"

	var marshalErr error
	reqCtx.Request.RawBody, marshalErr = json.Marshal(bodyMap)
	if marshalErr != nil {
		return reqCtx, marshalErr
	}
	reqCtx.RequestSize = len(reqCtx.Request.RawBody)
	reqCtx.TargetEndpoint = fmt.Sprintf("%s:%d", podAddress, poolPort)

	// Populate SchedulingRequest for testing request-based streaming detection.
	reqCtx.SchedulingRequest = &scheduling.InferenceRequest{
		Body: inferenceRequestBody,
	}

	return reqCtx, nil
}

func (ts *testDirector) HandleResponseHeader(ctx context.Context, reqCtx *requestcontrol.RequestContext) *requestcontrol.RequestContext {
	return reqCtx
}

func (ts *testDirector) HandleResponseBody(ctx context.Context, reqCtx *requestcontrol.RequestContext, endOfStream bool) *requestcontrol.RequestContext {
	if endOfStream {
		ts.handleResponseBodyEndStreamCount++
	}
	return reqCtx
}
func (ts *testDirector) GetRandomEndpoint() *fwkdl.EndpointMetadata {
	return &fwkdl.EndpointMetadata{
		Address: podAddress,
		Port:    strconv.Itoa(int(poolPort)),
	}
}

type mockParser struct {
	skip bool
}

func (m *mockParser) ParseRequest(ctx context.Context, body []byte, headers map[string]string) (*fwkrh.ParseResult, error) {
	if m.skip {
		return &fwkrh.ParseResult{
			SkipResponseProcessing: true,
			Body:                   &fwkrequest.InferenceRequestBody{Payload: fwkrequest.RawPayload(body)},
		}, nil
	}
	return &fwkrh.ParseResult{SkipResponseProcessing: false, Body: &fwkrequest.InferenceRequestBody{}}, nil
}

func (m *mockParser) ParseResponse(ctx context.Context, body []byte, headers map[string]string, endofStream bool) (*fwkrh.ParsedResponse, error) {
	return nil, errors.New("sentinel error for mock parser")
}
func (m *mockParser) Claims() fwkrh.Claims {
	return fwkrh.Claims{
		Paths:     []string{"completions"},
		Protocols: nil,
	}
}

func (m *mockParser) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "mock-parser", Name: "mock-parser"}
}

func TestServer_Skip(t *testing.T) {
	t.Parallel()

	director := &testDirector{}
	mockPar := &mockParser{skip: true}

	model := fwkapix.MakeV1InferenceObjective("v1").
		CreationTimestamp(metav1.Unix(1000, 0)).ObjRef()

	ctx, cancel, ds := testutils.PrepareForTestStreamingServer(t, []*apixv1.InferenceObjective{model},
		[]*v1.Pod{{ObjectMeta: metav1.ObjectMeta{Name: podName}}}, "test-pool1", namespace, poolPort)
	streamingServer := handlers.NewStreamingServerWithEngine(engine.NewWithDependencies(engine.Dependencies{
		Datastore:      ds,
		Director:       director,
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{mockPar}, logr.Discard()),
	}), 0, 0)

	testListener, errChan := testutils.SetupTestStreamingServer(ctx, t, streamingServer)
	process, conn := testutils.GetStreamingServerClient(ctx, t, testListener)
	defer conn.Close()

	// Send request headers
	headers := testutils.BuildEnvoyGRPCHeaders(map[string]string{
		"x-request-id": "test-request-id",
	}, false)
	request := &pb.ProcessingRequest{
		Request: &pb.ProcessingRequest_RequestHeaders{
			RequestHeaders: headers,
		},
	}
	err := process.Send(request)
	require.NoError(t, err)

	// Send request body (which will trigger ParseRequest)
	request = &pb.ProcessingRequest{
		Request: &pb.ProcessingRequest_RequestBody{
			RequestBody: &pb.HttpBody{
				Body:        []byte(`{"model":"test"}`),
				EndOfStream: true,
			},
		},
	}
	err = process.Send(request)
	require.NoError(t, err)

	// Receive request headers and check
	response, err := process.Recv()
	require.NoError(t, err)

	if response == nil || response.GetRequestHeaders() == nil {
		t.Fatal("Expected RequestHeaders response")
	}

	// Receive request body and check
	response, err = process.Recv()
	require.NoError(t, err)

	if response == nil || response.GetRequestBody() == nil {
		t.Fatal("Expected RequestBody response")
	}

	// Verify that the stream is closed by checking if Recv returns EOF or error
	_, err = process.Recv()
	require.Error(t, err, "Expected error or EOF when receiving after skip")

	// Verify that the director's HandleRequest was called even for skipped request
	require.NotEmpty(t, director.requestHeaders, "HandleRequest should have been called for skipped request")
	require.Equal(t, "test-request-id", director.requestHeaders["x-request-id"])

	// Verify that the body was forced to have RawPayload
	require.NotNil(t, director.lastInferenceRequestBody, "InferenceRequestBody should be non-nil")
	require.NotNil(t, director.lastInferenceRequestBody.Payload, "Payload should be non-nil")
	rawPayload, ok := director.lastInferenceRequestBody.Payload.(fwkrequest.RawPayload)
	require.True(t, ok, "Payload should be RawPayload")
	require.Equal(t, []byte(`{"model":"test"}`), []byte(rawPayload), "Payload should match raw body")

	cancel()
	require.NoError(t, <-errChan)
	testListener.Close()
}

func TestServer_GRPCReceiveLimit(t *testing.T) {
	// We will send a request body that is larger than 4MB (e.g., 5MB).
	// Since the test gRPC server defaults to 4MB receive limit, EPP should reject it.

	model := fwkapix.MakeV1InferenceObjective("v1").
		CreationTimestamp(metav1.Unix(1000, 0)).ObjRef()

	director := &testDirector{}
	ctx, cancel, ds := testutils.PrepareForTestStreamingServer(t, []*apixv1.InferenceObjective{model},
		[]*v1.Pod{{ObjectMeta: metav1.ObjectMeta{Name: podName}}}, "test-pool1", namespace, poolPort)

	streamingServer := handlers.NewStreamingServerWithEngine(engine.NewWithDependencies(engine.Dependencies{
		Datastore:      ds,
		Director:       director,
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
	}), 0, 0)

	testListener, errChan := testutils.SetupTestStreamingServer(ctx, t, streamingServer)
	process, conn := testutils.GetStreamingServerClient(ctx, t, testListener)
	defer conn.Close()

	// 1. Send request headers - no response expected yet
	headers := testutils.BuildEnvoyGRPCHeaders(map[string]string{
		"x-test":                   "body",
		":method":                  "POST",
		metadata.FlowFairnessIDKey: "test-fairness",
		"x-request-id":             "test-request-id",
	}, true)
	request := &pb.ProcessingRequest{
		Request: &pb.ProcessingRequest_RequestHeaders{
			RequestHeaders: headers,
		},
	}
	err := process.Send(request)
	require.NoError(t, err)

	// 2. Send a large request body (5MB of dummy text to exceed the 4MB default limit)
	// 5MB = 5 * 1024 * 1024 bytes
	largeBodySize := 5 * 1024 * 1024
	largeBodyBytes := make([]byte, largeBodySize)
	for i := range largeBodyBytes {
		largeBodyBytes[i] = 'a'
	}

	// Wrap in valid JSON
	largeBodyJSON, err := json.Marshal(map[string]any{
		"model":  "food-review",
		"prompt": string(largeBodyBytes),
	})
	require.NoError(t, err)

	request = &pb.ProcessingRequest{
		Request: &pb.ProcessingRequest_RequestBody{
			RequestBody: &pb.HttpBody{
				Body:        largeBodyJSON,
				EndOfStream: true,
			},
		},
	}

	// Send should trigger EPP's gRPC server error.
	// Note: Send is asynchronous and might succeed locally, but EPP's server will abort.
	_ = process.Send(request)

	// 3. Receive must fail with a ResourceExhausted or stream closed error.
	_, err = process.Recv()
	require.Error(t, err, "Expected gRPC stream to abort due to 5MB message exceeding 4MB limit")
	t.Logf("Successfully reproduced gRPC stream limit error: %v", err)

	cancel()
	require.NoError(t, <-errChan)
	testListener.Close()
}

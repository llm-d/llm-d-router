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

package handlers

import (
	"context"
	"io"
	"net/http"
	"testing"

	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	envoyTypePb "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
)

type responderTestDatastore struct {
	datastore.Datastore
	endpoints []fwkdl.Endpoint
}

func (d *responderTestDatastore) PoolGet() (*datalayer.EndpointPool, error) {
	return &datalayer.EndpointPool{}, nil
}

func (d *responderTestDatastore) PodList(_ func(fwkdl.Endpoint) bool) []fwkdl.Endpoint {
	return d.endpoints
}

type testResponder struct {
	response *fwkrh.LocalResponse
	err      error
	calls    int
}

type responderProcessServer struct {
	mockProcessServer
	request  *extProcPb.ProcessingRequest
	received bool
}

func (s *responderProcessServer) Recv() (*extProcPb.ProcessingRequest, error) {
	if s.received {
		return nil, io.EOF
	}
	s.received = true
	return s.request, nil
}

func (r *testResponder) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "test-responder", Name: "test-responder"}
}

func (r *testResponder) Respond(_ context.Context, _ *fwkrh.RequestLine, _ []fwkdl.Endpoint) (*fwkrh.LocalResponse, error) {
	r.calls++
	return r.response, r.err
}

func requestHeaders(method string) *extProcPb.ProcessingRequest_RequestHeaders {
	return &extProcPb.ProcessingRequest_RequestHeaders{
		RequestHeaders: &extProcPb.HttpHeaders{
			Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
				{Key: ":method", Value: method},
				{Key: ":path", Value: reqcommon.PathModels},
			}},
			EndOfStream: true,
		},
	}
}

func TestProcessResponderAnswersGet(t *testing.T) {
	t.Parallel()

	responder := &testResponder{response: &fwkrh.LocalResponse{
		StatusCode: http.StatusOK,
		Headers:    map[string]string{"content-type": "application/json"},
		Body:       []byte(`{"object":"list"}`),
	}}
	server := newTestStreamingServer(engine.Dependencies{
		Datastore:  &responderTestDatastore{},
		Director:   &mockDirector{},
		Responders: []fwkrh.Responder{responder},
	})
	process := &responderProcessServer{
		request: &extProcPb.ProcessingRequest{Request: requestHeaders(http.MethodGet)},
	}

	require.NoError(t, server.Process(process))
	assert.Equal(t, 1, responder.calls)
	require.Len(t, process.sentResponses, 1)
	immediate := process.sentResponses[0].GetImmediateResponse()
	require.NotNil(t, immediate)
	assert.Equal(t, envoyTypePb.StatusCode_OK, immediate.Status.Code)
	assert.Equal(t, []byte(`{"object":"list"}`), immediate.Body)
}

func TestProcessResponderWithNilDatastore(t *testing.T) {
	t.Parallel()

	responder := &testResponder{response: &fwkrh.LocalResponse{StatusCode: http.StatusOK}}
	server := newTestStreamingServer(engine.Dependencies{
		Director:   &mockDirector{},
		Responders: []fwkrh.Responder{responder},
	})
	process := &responderProcessServer{
		request: &extProcPb.ProcessingRequest{Request: requestHeaders(http.MethodGet)},
	}

	require.NoError(t, server.Process(process))
	assert.Equal(t, 1, responder.calls)
	require.Len(t, process.sentResponses, 1)
	require.NotNil(t, process.sentResponses[0].GetImmediateResponse())
}

func TestImmediateResponseRendersStatusHeadersAndBody(t *testing.T) {
	t.Parallel()

	response := localReplyToImmediateResponse(&engine.LocalReply{
		StatusCode: http.StatusCreated,
		Headers: map[string]string{
			"content-type": "application/json",
			"x-test":       "value",
		},
		Body: []byte("body"),
	})

	immediate := response.GetImmediateResponse()
	require.NotNil(t, immediate)
	assert.Equal(t, envoyTypePb.StatusCode_Created, immediate.Status.Code)
	assert.Equal(t, []byte("body"), immediate.Body)
	gotHeaders := make(map[string]string, len(immediate.Headers.SetHeaders))
	for _, header := range immediate.Headers.SetHeaders {
		gotHeaders[header.Header.Key] = string(header.Header.RawValue)
	}
	assert.Equal(t, map[string]string{"content-type": "application/json", "x-test": "value"}, gotHeaders)
}

func TestImmediateResponseDefaultsZeroStatusToOK(t *testing.T) {
	t.Parallel()

	response := localReplyToImmediateResponse(&engine.LocalReply{})

	immediate := response.GetImmediateResponse()
	require.NotNil(t, immediate)
	assert.Equal(t, envoyTypePb.StatusCode_OK, immediate.Status.Code)
}

func TestRequestAnsweredLocalSendsImmediateResponse(t *testing.T) {
	t.Parallel()

	server := &mockProcessServer{}
	st := streamState{
		requestState: requestAnsweredLocal,
		localResp: localReplyToImmediateResponse(&engine.LocalReply{
			StatusCode: http.StatusOK,
			Body:       []byte("local"),
		}),
	}

	require.NoError(t, st.sendIfNeeded(server, nil, logr.Discard()))
	require.Len(t, server.sentResponses, 1)
	assert.Equal(t, []byte("local"), server.sentResponses[0].GetImmediateResponse().Body)
}

func TestProcessResponderErrorReturns503(t *testing.T) {
	t.Parallel()

	responder := &testResponder{err: errcommon.Error{
		Code: errcommon.ServiceUnavailable,
		Msg:  "model data unavailable",
	}}
	server := newTestStreamingServer(engine.Dependencies{
		Datastore:  &responderTestDatastore{},
		Director:   &mockDirector{},
		Responders: []fwkrh.Responder{responder},
	})
	process := &responderProcessServer{
		request: &extProcPb.ProcessingRequest{
			Request: &extProcPb.ProcessingRequest_RequestHeaders{
				RequestHeaders: requestHeaders(http.MethodGet).RequestHeaders,
			},
		},
	}

	require.NoError(t, server.Process(process))

	require.Len(t, process.sentResponses, 1)
	immediate := process.sentResponses[0].GetImmediateResponse()
	require.NotNil(t, immediate)
	assert.Equal(t, envoyTypePb.StatusCode_ServiceUnavailable, immediate.Status.Code)
	assert.Contains(t, string(immediate.Body), "model data unavailable")
}

func TestProcessDecliningResponderFallsBack(t *testing.T) {
	t.Parallel()

	responder := &testResponder{}
	server := newTestStreamingServer(engine.Dependencies{
		Datastore:  &responderTestDatastore{},
		Director:   &mockDirector{},
		Responders: []fwkrh.Responder{responder},
	})
	process := &responderProcessServer{
		request: &extProcPb.ProcessingRequest{Request: requestHeaders(http.MethodGet)},
	}

	require.NoError(t, server.Process(process))
	assert.Equal(t, 1, responder.calls)
	require.Len(t, process.sentResponses, 1)
	assert.Nil(t, process.sentResponses[0].GetImmediateResponse())
	assert.NotNil(t, process.sentResponses[0].GetRequestHeaders())
}

func TestProcessDoesNotOfferPostToResponder(t *testing.T) {
	t.Parallel()

	responder := &testResponder{response: &fwkrh.LocalResponse{StatusCode: http.StatusOK}}
	server := newTestStreamingServer(engine.Dependencies{
		Datastore:  &responderTestDatastore{},
		Director:   &mockDirector{},
		Responders: []fwkrh.Responder{responder},
	})
	process := &responderProcessServer{
		request: &extProcPb.ProcessingRequest{Request: requestHeaders(http.MethodPost)},
	}

	require.NoError(t, server.Process(process))
	assert.Zero(t, responder.calls)
	require.Len(t, process.sentResponses, 1)
	assert.Nil(t, process.sentResponses[0].GetImmediateResponse())
	assert.NotNil(t, process.sentResponses[0].GetRequestHeaders())
}

func TestProcessResponderAnswersModelsGetWithTETrailers(t *testing.T) {
	t.Parallel()

	responder := &testResponder{response: &fwkrh.LocalResponse{
		StatusCode: http.StatusOK,
		Headers:    map[string]string{"content-type": "application/json"},
		Body:       []byte(`{"object":"list"}`),
	}}
	server := newTestStreamingServer(engine.Dependencies{
		Datastore:      &responderTestDatastore{},
		Director:       &mockDirector{},
		ParserRegistry: grpcTestRegistry(t),
		Responders:     []fwkrh.Responder{responder},
	})
	req := headersFrame(map[string]string{
		":method": http.MethodGet,
		":path":   reqcommon.PathModels,
		"te":      "trailers",
	})
	req.RequestHeaders.EndOfStream = true
	process := &responderProcessServer{
		request: &extProcPb.ProcessingRequest{Request: req},
	}

	require.NoError(t, server.Process(process))
	assert.Equal(t, 1, responder.calls)
	require.Len(t, process.sentResponses, 1)
	immediate := process.sentResponses[0].GetImmediateResponse()
	require.NotNil(t, immediate)
	assert.Equal(t, envoyTypePb.StatusCode_OK, immediate.Status.Code)
}

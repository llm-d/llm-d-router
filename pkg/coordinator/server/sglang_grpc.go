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

package server

import (
	"errors"
	"net/http"

	"google.golang.org/protobuf/proto"

	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/sglangjson"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/sglangwire"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

func scanSGLangGenerate(_ *http.Request, payload []byte) (grpcScanResult, error) {
	// A top-level wire scan replaces a full proto.Unmarshal. It drops client
	// bootstrap fields, and both legs then send genReq.Payload without a copy.
	// The SGLang worker validates nested fields.
	genReq, err := sglangwire.ScanGenerateRequest(payload)
	if err != nil {
		return grpcScanResult{}, err
	}
	return grpcScanResult{
		req:          &pipeline.SGLangGRPCRequest{Payload: genReq.Payload},
		stream:       true, // SglangService/Generate is always server-streaming on the wire.
		clientStream: genReq.Stream,
	}, nil
}

// sglangStrippedTopLevelFields lists SGLang disaggregation fields owned by the
// coordinator. Client copies on HTTP /generate are stripped during JSON
// translation, matching sglangwire.ScanGenerateRequest on native gRPC ingress.
var sglangStrippedTopLevelFields = map[string]struct{}{
	reqcommon.FieldBootstrapHost:       {},
	reqcommon.FieldBootstrapPort:       {},
	reqcommon.FieldBootstrapRoom:       {},
	reqcommon.FieldRoutedDPRank:        {},
	reqcommon.FieldDisaggPrefillDPRank: {},
}

type httpSGLangGenerateResult struct {
	payload       []byte
	expectArray   bool
	droppedFields []string
}

// prepareSGLangGenerateFromHTTP translates an inbound HTTP POST /generate JSON
// request body into a bootstrap-free sglang.api.v1.GenerateRequest payload so
// the pipeline executes worker calls over sglang.api.v1 gRPC.
func prepareSGLangGenerateFromHTTP(rawBody []byte) (httpSGLangGenerateResult, error) {
	var (
		pbReq   sglangapiv1.GenerateRequest
		dropped []string
	)
	opts := sglangjson.UnmarshalOptions{
		StripTopLevelFields: sglangStrippedTopLevelFields,
		OnStrippedField: func(name string) {
			dropped = append(dropped, name)
		},
	}
	if err := opts.Unmarshal(rawBody, &pbReq); err != nil {
		return httpSGLangGenerateResult{}, err
	}
	if err := validateSGLangPrompt(&pbReq); err != nil {
		return httpSGLangGenerateResult{}, err
	}

	payload, err := proto.Marshal(&pbReq)
	if err != nil {
		return httpSGLangGenerateResult{}, errors.New("failed to encode GenerateRequest")
	}
	scanned, err := sglangwire.ScanGenerateRequest(payload)
	if err != nil {
		return httpSGLangGenerateResult{}, errors.New("failed to scan GenerateRequest")
	}

	return httpSGLangGenerateResult{
		payload:       scanned.Payload,
		expectArray:   isSGLangBatchOrMultiSample(&pbReq),
		droppedFields: dropped,
	}, nil
}

func validateSGLangPrompt(req *sglangapiv1.GenerateRequest) error {
	hasText := req.GetText().GetValue() != nil
	hasInputIDs := req.GetInputIds().GetValue() != nil
	if !hasText && !hasInputIDs {
		return errors.New("text or input_ids is required")
	}
	if hasText && hasInputIDs {
		return errors.New("cannot specify both text and input_ids")
	}
	if many := req.GetText().GetMany(); many != nil && len(many.GetItems()) == 0 {
		return errors.New("text batch cannot be empty")
	}
	if one := req.GetInputIds().GetOne(); one != nil && len(one.GetIds()) == 0 {
		return errors.New("input_ids cannot be empty")
	}
	if many := req.GetInputIds().GetMany(); many != nil {
		if len(many.GetItems()) == 0 {
			return errors.New("input_ids batch cannot be empty")
		}
		for _, item := range many.GetItems() {
			if len(item.GetIds()) == 0 {
				return errors.New("input_ids batch item cannot be empty")
			}
		}
	}
	return nil
}

func isSGLangBatchOrMultiSample(req *sglangapiv1.GenerateRequest) bool {
	if req.GetText().GetMany() != nil ||
		req.GetInputIds().GetMany() != nil ||
		req.GetSamplingParams().GetMany() != nil ||
		req.GetRid().GetMany() != nil {
		return true
	}
	if sp := req.GetSamplingParams().GetOne(); sp != nil && sp.GetN() > 1 {
		return true
	}
	return false
}

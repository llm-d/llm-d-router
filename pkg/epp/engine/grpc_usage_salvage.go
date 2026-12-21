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

package engine

import (
	"context"
	"maps"

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
)

type grpcUsageSalvage struct {
	scanner fwkrh.OversizedGRPCUsageScanner
}

func newOversizedGRPCScanner(s *Session) fwkrh.OversizedGRPCUsageScanner {
	salvager, ok := s.Parser.(fwkrh.OversizedGRPCUsageSalvager)
	if !ok {
		return nil
	}
	return salvager.NewOversizedGRPCUsageScanner()
}

func startGRPCUsageSalvage(s *Session, payloadStart []byte) {
	scanner := newOversizedGRPCScanner(s)
	if scanner == nil {
		return
	}
	scanner.Feed(payloadStart)
	s.grpcSalvage = &grpcUsageSalvage{scanner: scanner}
}

func continueGRPCUsageSalvage(s *Session, payload []byte) {
	if s.grpcSalvage != nil {
		s.grpcSalvage.scanner.Feed(payload)
	}
}

func finishGRPCUsageSalvage(ctx context.Context, s *Session, salvaged *fwkrh.ParsedResponse) *fwkrh.ParsedResponse {
	if s.grpcSalvage == nil {
		return salvaged
	}
	scanner := s.grpcSalvage.scanner
	s.grpcSalvage = nil
	return mergeSalvagedGRPCFrame(ctx, salvaged, scanner.Finish())
}

func salvageGRPCFrame(ctx context.Context, s *Session, payload []byte, salvaged *fwkrh.ParsedResponse) *fwkrh.ParsedResponse {
	scanner := newOversizedGRPCScanner(s)
	if scanner == nil {
		return salvaged
	}
	scanner.Feed(payload)
	return mergeSalvagedGRPCFrame(ctx, salvaged, scanner.Finish())
}

func mergeSalvagedGRPCFrame(ctx context.Context, dst, frame *fwkrh.ParsedResponse) *fwkrh.ParsedResponse {
	if frame == nil {
		return dst
	}
	if dst == nil {
		dst = &fwkrh.ParsedResponse{}
	}
	dst.StreamedEvents += frame.StreamedEvents
	if frame.Usage != nil {
		if dst.Usage == nil {
			dst.Usage = &fwkrequest.Usage{}
		}
		mergeUsage(dst.Usage, *frame.Usage)
		log.FromContext(ctx).V(logutil.DEFAULT).Info("salvaged usage from an oversized gRPC frame", "limit", maxGRPCFrameBytes)
	}
	if len(frame.SampleCompletionTokens) > 0 {
		if dst.SampleCompletionTokens == nil {
			dst.SampleCompletionTokens = make(map[int]int, len(frame.SampleCompletionTokens))
		}
		maps.Copy(dst.SampleCompletionTokens, frame.SampleCompletionTokens)
	}
	return dst
}

func chunkSampleCompletionTokens(parsed, salvaged *fwkrh.ParsedResponse) map[int]int {
	var parsedSamples, salvagedSamples map[int]int
	if parsed != nil {
		parsedSamples = parsed.SampleCompletionTokens
	}
	if salvaged != nil {
		salvagedSamples = salvaged.SampleCompletionTokens
	}
	if len(salvagedSamples) == 0 {
		return parsedSamples
	}
	if len(parsedSamples) == 0 {
		return salvagedSamples
	}
	merged := make(map[int]int, len(parsedSamples)+len(salvagedSamples))
	maps.Copy(merged, parsedSamples)
	maps.Copy(merged, salvagedSamples)
	return merged
}

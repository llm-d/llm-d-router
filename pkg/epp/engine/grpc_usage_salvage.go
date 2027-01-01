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

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
)

type grpcFrameSkip struct {
	remaining uint64
	scanner   fwkrh.OversizedGRPCUsageScanner
}

func (s *Session) skipGRPCFrame(ctx context.Context, size uint32, chunk, kept []byte, endOfStream bool) ([]byte, []byte) {
	log.FromContext(ctx).V(logutil.DEFAULT).Info("dropping oversized gRPC frame from response parsing", "limit", maxGRPCFrameBytes)
	skip := grpcFrameSkip{remaining: uint64(size)}
	if parser, ok := s.Parser.(fwkrh.OversizedGRPCUsageSalvager); ok {
		skip.scanner = parser.NewOversizedGRPCUsageScanner()
	}
	chunk, kept = skip.consume(chunk, kept)
	if skip.remaining > 0 && !endOfStream {
		s.grpcSkip = &grpcFrameSkip{remaining: skip.remaining, scanner: skip.scanner}
	}
	return chunk, kept
}

func (skip *grpcFrameSkip) consume(chunk, kept []byte) ([]byte, []byte) {
	n := min(skip.remaining, uint64(len(chunk)))
	skip.remaining -= n
	if skip.scanner != nil {
		skip.scanner.Feed(chunk[:n])
		if skip.remaining == 0 {
			kept = skip.scanner.AppendUsageFrame(kept)
		}
	}
	return chunk[n:], kept
}

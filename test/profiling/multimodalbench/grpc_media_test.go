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

package multimodalbench

import (
	"context"
	"crypto/rand"
	"fmt"
	"runtime"
	"testing"
	"time"

	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/protobuf/proto"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllminference"
)

// BenchmarkGRPCMediaExchange measures what the ext_proc exchange costs a
// vllm.Inference call with one raw image. There is no worker and no gateway
// behind it: a client sends the call to the EPP in Envoy-sized chunks and reads
// it back. 0MiB is the same call without the image bytes.
func BenchmarkGRPCMediaExchange(b *testing.B) {
	for _, mib := range []int{0, 1, 16, 64} {
		if testing.Short() && mib > 1 {
			break
		}
		b.Run(fmt.Sprintf("%dMiB", mib), func(b *testing.B) {
			pod := &fwkdl.EndpointMetadata{Address: "127.0.0.1", Port: "8000"}
			client := startExtProc(b, newBenchEngine(pod, trace.SpanKindServer, vllminference.NewVllmInferenceParser()))
			frame := grpcMediaFrame(b, mib<<20)
			// Warm up the gRPC connection before timing.
			exchangeGRPCRequest(b, client, frame, nil)

			var exchange time.Duration
			b.ReportAllocs()
			cpuStart, cpuOK := processCPUTime()
			for b.Loop() {
				exchange += exchangeGRPCRequest(b, client, frame, nil)
			}
			cpuEnd, _ := processCPUTime()
			b.ReportMetric(ms(exchange)/float64(b.N), "exchange-ms/op")
			if cpuOK {
				b.ReportMetric(ms(cpuEnd-cpuStart)/float64(b.N), "cpu-ms/op")
			}

			idle := liveHeap()
			exchangeGRPCRequest(b, client, frame, func() {
				// The EPP can still be returning from the send of the last chunk.
				time.Sleep(10 * time.Millisecond)
				b.ReportMetric(max(liveHeap()-idle, 0)/(1<<20), "held-MiB")
			})
			runtime.KeepAlive(frame)
		})
	}
}

// liveHeap returns the bytes of the live heap. Two GCs clear the buffers that
// one leaves in the victim caches of sync.Pool.
func liveHeap() float64 {
	runtime.GC()
	runtime.GC()
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	return float64(m.HeapAlloc)
}

// grpcMediaFrame returns the gRPC frame of a vllm.Inference request with 1,000
// prompt tokens and one image of imageBytes random bytes.
func grpcMediaFrame(b *testing.B, imageBytes int) []byte {
	b.Helper()
	image := make([]byte, imageBytes)
	_, _ = rand.Read(image)
	payload, err := proto.Marshal(&vllmpb.GenerateRequest{
		RequestId: "bench",
		Model:     benchModelName,
		Prompt:    &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: make([]uint32, 1000)}},
		Media: []*vllmpb.MediaItem{{
			Modality: vllmpb.Modality_MODALITY_IMAGE,
			Uuid:     "bench-image",
			Source:   &vllmpb.MediaItem_RawBytes{RawBytes: image},
		}},
	})
	if err != nil {
		b.Fatalf("marshal request: %v", err)
	}
	frame, err := grpcframe.FramePayload(payload)
	if err != nil {
		b.Fatalf("frame request: %v", err)
	}
	return frame
}

// exchangeGRPCRequest sends one call through ext_proc and returns the time from
// its headers until the EPP has returned the last byte of its body. waiting runs
// after that, while the stream waits for the headers of the worker's response.
func exchangeGRPCRequest(b *testing.B, client extProcPb.ExternalProcessorClient, frame []byte, waiting func()) time.Duration {
	b.Helper()
	ctx, cancel := context.WithTimeout(b.Context(), benchRequestTimeout)
	defer cancel()
	stream, err := client.Process(ctx)
	if err != nil {
		b.Fatalf("open ext_proc stream: %v", err)
	}
	send := func(req *extProcPb.ProcessingRequest) {
		if err := stream.Send(req); err != nil {
			b.Fatalf("send to ext_proc: %v", err)
		}
	}

	start := time.Now()
	send(&extProcPb.ProcessingRequest{Request: &extProcPb.ProcessingRequest_RequestHeaders{
		RequestHeaders: &extProcPb.HttpHeaders{Headers: headerMap(
			":method", "POST",
			":path", vllmpb.Inference_GenerateStream_FullMethodName,
			"content-type", grpcframe.MediaType,
			"te", "trailers",
		)},
	}})
	for sent := 0; sent < len(frame); {
		end := min(sent+envoyBodyChunkBytes, len(frame))
		send(&extProcPb.ProcessingRequest{Request: &extProcPb.ProcessingRequest_RequestBody{
			RequestBody: &extProcPb.HttpBody{Body: frame[sent:end], EndOfStream: end == len(frame)},
		}})
		sent = end
	}
	returned := 0
	for done := false; !done; {
		resp, err := stream.Recv()
		if err != nil {
			b.Fatalf("recv request phase: %v", err)
		}
		if immediate := resp.GetImmediateResponse(); immediate != nil {
			b.Fatalf("unexpected ext_proc immediate response: %v", immediate.GetStatus().GetCode())
		}
		body := resp.GetRequestBody().GetResponse().GetBodyMutation().GetStreamedResponse()
		returned += len(body.GetBody())
		done = body.GetEndOfStream()
	}
	exchange := time.Since(start)
	if returned != len(frame) {
		b.Fatalf("the EPP returned %d of %d bytes", returned, len(frame))
	}
	if waiting != nil {
		waiting()
	}

	// A worker's response without a body ends the stream.
	send(&extProcPb.ProcessingRequest{Request: &extProcPb.ProcessingRequest_ResponseHeaders{
		ResponseHeaders: &extProcPb.HttpHeaders{Headers: headerMap(":status", "200"), EndOfStream: true},
	}})
	if _, err := stream.Recv(); err != nil {
		b.Fatalf("recv response headers: %v", err)
	}
	return exchange
}

func headerMap(pairs ...string) *configPb.HeaderMap {
	headers := &configPb.HeaderMap{}
	for i := 0; i < len(pairs); i += 2 {
		headers.Headers = append(headers.Headers, &configPb.HeaderValue{Key: pairs[i], RawValue: []byte(pairs[i+1])})
	}
	return headers
}

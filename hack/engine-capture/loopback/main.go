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

// Command loopback records the token requests of a vLLM frontend sidecar. It
// takes the place of the Coordinator's callback listener: it sends corpus.json
// to the frontend, keeps the GenerateRequest that each request comes back as,
// and stores it next to the tokens that a reference server renders for the same
// request. See README.md in the parent directory.
package main

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"slices"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/health"
	healthpb "google.golang.org/grpc/health/grpc_health_v1"
	"google.golang.org/protobuf/proto"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
)

// request is one entry of the corpus.
type request struct {
	Name string `json:"name"`
	Path string `json:"path"`
	// SameAs names an earlier entry that is the same conversation for another
	// API, so its tokens are the reference.
	SameAs string          `json:"same_as,omitempty"`
	Body   json.RawMessage `json:"body"`
}

// recorded is one line of callbacks.ndjson.
type recorded struct {
	Name      string   `json:"name"`
	Request   []byte   `json:"request"`
	Reference []uint32 `json:"reference_token_ids"`
}

// worker answers every request with one token and hands it to the recorder.
type worker struct {
	vllmpb.UnimplementedInferenceServer
	requests chan *vllmpb.GenerateRequest
}

func (w *worker) GenerateStream(req *vllmpb.GenerateRequest, stream grpc.ServerStreamingServer[vllmpb.GenerateResponse]) error {
	w.requests <- req
	ids := req.GetTokenIds().GetIds()
	prompt := &vllmpb.PromptInfo{NumPromptTokens: uint32(len(ids)), TokenIds: ids} //#nosec G115 -- a corpus prompt
	if err := stream.Send(&vllmpb.GenerateResponse{PromptInfo: prompt}); err != nil {
		return err
	}
	return stream.Send(&vllmpb.GenerateResponse{Outputs: &vllmpb.SequenceOutput{
		NumTokens: 1, TokenIds: ids[len(ids)-1:],
		FinishInfo: &vllmpb.FinishInfo{NumOutputTokens: 1, FinishReason: vllmpb.FinishInfo_STOP},
	}})
}

func main() {
	listen := flag.String("listen", "127.0.0.1:8081", "address the frontend's --remote-generation-url points to")
	frontend := flag.String("frontend", "http://127.0.0.1:8000", "URL of the frontend sidecar")
	reference := flag.String("reference", "http://127.0.0.1:8001", "URL of the server whose /render tokens are the reference")
	corpus := flag.String("corpus", "hack/engine-capture/loopback/corpus.json", "requests to send")
	flag.Parse()
	if err := run(*listen, *frontend, *reference, *corpus, os.Stdout); err != nil {
		log.Fatal(err)
	}
}

func run(listen, frontend, reference, corpus string, out io.Writer) error {
	raw, err := os.ReadFile(corpus) //#nosec G304 -- the path is a flag
	if err != nil {
		return err
	}
	var requests []request
	if err := json.Unmarshal(raw, &requests); err != nil {
		return err
	}
	listener, err := net.Listen("tcp", listen)
	if err != nil {
		return err
	}
	w := &worker{requests: make(chan *vllmpb.GenerateRequest, 1)}
	server := grpc.NewServer()
	vllmpb.RegisterInferenceServer(server, w)
	status := health.NewServer()
	status.SetServingStatus(vllmpb.Inference_ServiceDesc.ServiceName, healthpb.HealthCheckResponse_SERVING)
	healthpb.RegisterHealthServer(server, status)
	go func() { _ = server.Serve(listener) }()
	defer server.Stop()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	for _, url := range []string{frontend + "/health_generate", reference + "/health"} {
		if err := waitReady(ctx, url); err != nil {
			return err
		}
	}

	result := make([]recorded, 0, len(requests))
	tokens := map[string][]uint32{}
	for _, r := range requests {
		if _, err := do(ctx, http.MethodPost, frontend+r.Path, r.Body); err != nil {
			return fmt.Errorf("%s: %w", r.Name, err)
		}
		callback := <-w.requests
		callback.RequestId = r.Name
		payload, err := proto.MarshalOptions{Deterministic: true}.Marshal(callback)
		if err != nil {
			return err
		}
		if r.SameAs == "" {
			body, err := do(ctx, http.MethodPost, reference+r.Path+"/render", r.Body)
			if err != nil {
				return fmt.Errorf("%s: %w", r.Name, err)
			}
			if tokens[r.Name], err = renderedTokens(body); err != nil {
				return fmt.Errorf("%s: %w", r.Name, err)
			}
		}
		result = append(result, recorded{Name: r.Name, Request: payload, Reference: tokens[cmp.Or(r.SameAs, r.Name)]})
	}
	encoder := json.NewEncoder(out)
	for _, r := range result {
		if err := encoder.Encode(r); err != nil {
			return err
		}
	}
	return nil
}

// waitReady polls url until it answers 200, because the servers may still start.
func waitReady(ctx context.Context, url string) error {
	for {
		_, err := do(ctx, http.MethodGet, url, nil)
		if err == nil {
			return nil
		}
		select {
		case <-ctx.Done():
			return fmt.Errorf("not ready: %w", err)
		case <-time.After(time.Second):
		}
	}
}

// renderedTokens reads the reply of a /render route. The Completions route
// returns a list with one entry for each prompt.
func renderedTokens(body []byte) ([]uint32, error) {
	type rendered struct {
		TokenIDs []uint32 `json:"token_ids"`
	}
	if !bytes.HasPrefix(body, []byte("[")) {
		body = slices.Concat([]byte("["), body, []byte("]"))
	}
	var prompts []rendered
	if err := json.Unmarshal(body, &prompts); err != nil {
		return nil, err
	}
	if len(prompts) != 1 {
		return nil, fmt.Errorf("rendered %d prompts, want 1", len(prompts))
	}
	return prompts[0].TokenIDs, nil
}

func do(ctx context.Context, method, url string, body []byte) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, method, url, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	answer, err := io.ReadAll(resp.Body)
	if err == nil && resp.StatusCode != http.StatusOK {
		err = fmt.Errorf("%s: %s: %s", url, resp.Status, answer)
	}
	return answer, err
}

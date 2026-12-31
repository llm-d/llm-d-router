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
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline/builder"
	"github.com/llm-d/llm-d-router/pkg/coordinator/server"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	"github.com/llm-d/llm-d-router/pkg/epp/proxy"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/capture"
)

const (
	captureModel = "capture-model"
	// captureBlockTokens is the block size of the prefix cache of the EPP, of the
	// mock workers and of the hashes in the records.
	captureBlockTokens = 16
)

// captureEPPConfig routes on the rendered prompt: by the prefix that the EPP
// expects in the cache of a pod, and by the prompt lengths that a pod is meant
// for. max-score-picker breaks ties at random and a record holds no scores, so
// rank-scorer gives every pod a small weight of its own.
const captureEPPConfig = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: file-discovery
  name: pods
  parameters:
    path: %q
    watchFile: false
- type: openai-parser
- type: token-producer
  parameters:
    modelName: ` + captureModel + `
    vllm:
      url: %q
- type: approx-prefix-cache-producer
  parameters:
    autoTune: false
    blockSizeTokens: 16
    lruCapacityPerServer: 48
- type: prefill-filter
- type: label-selector-filter
  name: decode-filter
  parameters:
    matchExpressions:
    - key: llm-d.ai/role
      operator: In
      values: ["decode"]
- type: prefix-cache-scorer
- type: context-length-aware
- type: label-producer
  name: pod-labels
  parameters:
    labels:
    - label: rank
      attributeKey: rank
- type: endpoint-attribute-weight-scorer
  name: rank-scorer
  parameters:
    attributeKey: rank
    producer: pod-labels
    weights: {"0": 5, "1": 4, "2": 3, "3": 2, "4": 1}
- type: max-score-picker
- type: header-profile-handler
requestHandler:
  bodyFieldsSanitizationPolicy: trustCaller
  parsers:
  - pluginRef: openai-parser
schedulingProfiles:
- name: prefill
  plugins:
  - pluginRef: prefill-filter
  - pluginRef: prefix-cache-scorer
    weight: 100
  - pluginRef: context-length-aware
    weight: 100
  - pluginRef: rank-scorer
    weight: 0.01
  - pluginRef: max-score-picker
- name: decode
  plugins:
  - pluginRef: decode-filter
  - pluginRef: prefix-cache-scorer
    weight: 100
  - pluginRef: context-length-aware
    weight: 100
  - pluginRef: rank-scorer
    weight: 0.01
  - pluginRef: max-score-picker
dataLayer:
  discovery:
    endpoints:
      pluginRef: pods
`

// capturePods are the endpoints of both runs.
var capturePods = []struct{ role, contextRange string }{
	{"prefill", "0-220"}, {"prefill", "221-600"}, {"decode", "0-160"}, {"decode", "161-320"}, {"decode", "321-700"},
}

// captureRequest is one line of the request list.
type captureRequest struct {
	Path string         `json:"path"`
	Body map[string]any `json:"body"`
}

// captureRequests returns the request list: ten chats of five turns that share
// three system prompts, sent in turns, and ten text completions. Two of the
// chats have the same text and differ only in the cache salt. Every second
// request is streamed.
func captureRequests() []captureRequest {
	words := func(seed, n int) string {
		text := make([]string, n)
		for i := range text {
			text[i] = fmt.Sprintf("w%d", (seed*7919+i*i*31+i*104729)%4999)
		}
		return strings.Join(text, " ")
	}
	const chats, turns = 10, 5
	messages := make([][]any, chats)
	salts := map[int]string{8: "tenant-a", 9: "tenant-b"}
	for chat := range messages {
		messages[chat] = []any{map[string]any{"role": "system", "content": words(chat%3, 90+40*(chat%3))}}
	}
	var requests []captureRequest
	add := func(path string, body map[string]any) {
		body["model"], body["max_tokens"], body["stream"] = captureModel, 4, len(requests)%2 == 1
		requests = append(requests, captureRequest{Path: path, Body: body})
	}
	for turn := range turns {
		for chat := range messages {
			seed := 100 * chat
			if salts[chat] != "" {
				seed = 800
			}
			messages[chat] = append(messages[chat], map[string]any{"role": "user", "content": words(seed+2*turn+10, 25+15*(chat%4))})
			body := map[string]any{"messages": append([]any(nil), messages[chat]...)}
			if salt := salts[chat]; salt != "" {
				body["cache_salt"] = salt
			}
			add(reqcommon.PathChatCompletions, body)
			messages[chat] = append(messages[chat], map[string]any{"role": "assistant", "content": words(seed+2*turn+11, 20)})
		}
		for i := range 2 {
			add(reqcommon.PathCompletions, map[string]any{"prompt": words(5000+i, 40*(turn+1))})
		}
	}
	return requests
}

// captureTokens is the tokenizer of the mock render service and of the mock
// workers: one token for each role and each word.
func captureTokens(body map[string]any) []int {
	var tokens []int
	add := func(word string) {
		h := fnv.New32a()
		_, _ = h.Write([]byte(word))
		tokens = append(tokens, 1+int(h.Sum32()%100000))
	}
	messages, _ := body["messages"].([]any)
	for _, m := range messages {
		message, _ := m.(map[string]any)
		add(fmt.Sprintf("<%v>", message["role"]))
		for _, word := range strings.Fields(fmt.Sprint(message["content"])) {
			add(word)
		}
	}
	switch prompt := body["prompt"].(type) {
	case string:
		for _, word := range strings.Fields(prompt) {
			add(word)
		}
	case []any:
		// The render step replaced the text with its token IDs.
		for _, id := range prompt {
			number, _ := id.(float64)
			tokens = append(tokens, int(number))
		}
	}
	return tokens
}

// startCaptureRenderer serves the render endpoints and counts the calls.
func startCaptureRenderer(t *testing.T) (url string, calls *atomic.Int64) {
	t.Helper()
	calls = &atomic.Int64{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		var rendered any = map[string]any{"token_ids": captureTokens(body)}
		if strings.HasPrefix(r.URL.Path, reqcommon.PathCompletions) {
			rendered = []any{rendered}
		}
		calls.Add(1)
		w.Header().Set("Content-Type", reqcommon.ContentTypeJSON)
		_ = json.NewEncoder(w).Encode(rendered)
	}))
	t.Cleanup(srv.Close)
	return srv.URL, calls
}

// startCaptureWorker is a pod that remembers every prompt block it has seen, per
// cache salt, and reports the cached prefix in usage.
func startCaptureWorker(t *testing.T) (host, port string) {
	t.Helper()
	var mu sync.Mutex
	seen := map[string]bool{}
	cachedTokens := func(salt string, tokens []int) int {
		mu.Lock()
		defer mu.Unlock()
		cached, hit := 0, true
		for end := captureBlockTokens; end <= len(tokens); end += captureBlockTokens {
			key := fmt.Sprint(salt, tokens[:end])
			if hit = hit && seen[key]; hit {
				cached = end
			}
			seen[key] = true
		}
		return cached
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		salt, _ := body["cache_salt"].(string)
		tokens := captureTokens(body)
		reply := map[string]any{
			"id": "cmpl-1", "model": captureModel, "object": "chat.completion",
			"choices": []any{map[string]any{"index": 0, "text": "ok", "message": map[string]any{"role": "assistant", "content": "ok"}, "finish_reason": "stop"}},
			"usage": map[string]any{
				"prompt_tokens": len(tokens), "completion_tokens": 4, "total_tokens": len(tokens) + 4,
				"prompt_tokens_details": map[string]any{"cached_tokens": cachedTokens(salt, tokens)},
			},
		}
		if r.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhasePrefill {
			reply["kv_transfer_params"] = map[string]any{"remote_block_ids": []int{1}, "remote_engine_id": "prefill", "remote_host": "127.0.0.1", "remote_port": 5557}
		} else if stream, _ := body["stream"].(bool); stream {
			data, _ := json.Marshal(reply)
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintf(w, "data: %s\n\n%s", data, sseDone)
			return
		}
		w.Header().Set("Content-Type", reqcommon.ContentTypeJSON)
		_ = json.NewEncoder(w).Encode(reply)
	}))
	t.Cleanup(srv.Close)
	host, port, err := net.SplitHostPort(srv.Listener.Addr().String())
	require.NoError(t, err)
	return host, port
}

// captureTopology sends the request list through topo, one request at a time,
// and returns the scheduling capture of its engine as NDJSON, with the number of
// render calls.
func captureTopology(t *testing.T, topo topologyKind, requests []captureRequest) (records []byte, renderCalls int64) {
	t.Helper()
	renderURL, calls := startCaptureRenderer(t)
	endpoints := []byte("endpoints:\n")
	for i, pod := range capturePods {
		host, port := startCaptureWorker(t)
		endpoints = fmt.Appendf(endpoints, "- name: %s-%d\n  address: %q\n  port: %q\n  labels: {llm-d.ai/role: %s, llm-d.ai/context-length-range: %q, rank: \"%d\"}\n",
			pod.role, i, host, port, pod.role, pod.contextRange, i)
	}
	path := filepath.Join(t.TempDir(), "endpoints.yaml")
	require.NoError(t, os.WriteFile(path, endpoints, 0o600))

	ctx := logr.NewContext(t.Context(), logr.Discard())
	cfg := engine.DefaultConfig()
	cfg.ConfigText = fmt.Sprintf(captureEPPConfig, path, renderURL)
	cfg.AllowExperimentalPlugins = true
	raw, err := engine.LoadRawConfig(ctx, &cfg)
	require.NoError(t, err)
	recorder := &capture.Recorder{}
	eng, err := engine.New(ctx, cfg, engine.WithRawConfig(raw), engine.WithLogger(logr.Discard()), engine.WithCaptureRecorder(recorder))
	require.NoError(t, err)
	engCtx, stop := context.WithCancel(ctx)
	stopped := make(chan struct{})
	go func() {
		defer close(stopped)
		assert.NoError(t, eng.Start(engCtx))
	}()
	t.Cleanup(func() { stop(); <-stopped })
	require.EventuallyWithT(t, func(c *assert.CollectT) { assert.NoError(c, eng.Ready()) }, 10*time.Second, 5*time.Millisecond)

	podTransport := &http.Transport{}
	t.Cleanup(podTransport.CloseIdleConnections)
	var client *gateway.Client
	if topo == topologyLinked {
		// The EPP reuses what a trusted caller has rendered and parsed, as in
		// cmd/router.
		const trustToken = "in-process"
		rt := proxy.NewRoundTripper(eng, proxy.Config{PodTransport: podTransport, TrustToken: trustToken})
		client = gateway.NewWithRoundTripper(rt, "http://in-process", gateway.WithInProcessTrustToken(trustToken))
	} else {
		gw := startExtProcGateway(t, eng, podTransport)
		client = gateway.New(config.GatewayConfig{Address: gw.httpServer.URL, Timeout: benchRequestTimeout})
	}
	coordinator := &config.Config{Pipeline: config.PipelineConfig{
		KVConnector: kv.NIXL,
		Steps:       []config.StepConfig{{Type: "render", Params: map[string]any{"address": renderURL}}, {Type: "prefill"}, {Type: "decode"}},
	}}
	pipeline, err := builder.Build(coordinator, client)
	require.NoError(t, err)
	srv, err := server.New(coordinator.Server, pipeline, client)
	require.NoError(t, err)
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	served := make(chan struct{})
	go func() {
		defer close(served)
		_ = srv.Serve(engCtx, lis)
	}()
	t.Cleanup(func() {
		assert.NoError(t, srv.Shutdown(context.Background()))
		<-served
	})
	front := &http.Client{Transport: &http.Transport{}, Timeout: benchRequestTimeout}
	t.Cleanup(front.CloseIdleConnections)

	session, err := recorder.Start(capture.Config{BlockSize: captureBlockTokens})
	require.NoError(t, err)
	for i, request := range requests {
		body, err := json.Marshal(request.Body)
		require.NoError(t, err)
		resp, err := front.Post("http://"+lis.Addr().String()+request.Path, reqcommon.ContentTypeJSON, bytes.NewReader(body))
		require.NoError(t, err)
		reply, err := io.ReadAll(resp.Body)
		require.NoError(t, err)
		require.NoError(t, resp.Body.Close())
		require.Equal(t, http.StatusOK, resp.StatusCode, "request %d: %s", i, reply)
	}
	recorder.Stop()
	var out bytes.Buffer
	require.NoError(t, session.WriteRecords(ctx, &out))
	status := session.Status()
	require.Zero(t, status.Dropped)
	require.Zero(t, status.Unfinished)
	require.Equal(t, int64(2*len(requests)), status.Records)
	return out.Bytes(), calls.Load()
}

// TestRoutingCapture sends one request list through both topologies and writes
// the scheduling capture of each, with the list and the EPP config, for
// `doctor compare`:
//
//	CAPTURE_DIR=/tmp/capture go test ./test/profiling/multimodalbench -run TestRoutingCapture
//	go run ./tools/doctor compare /tmp/capture/ext_proc.ndjson /tmp/capture/linked.ndjson
func TestRoutingCapture(t *testing.T) {
	dir := os.Getenv("CAPTURE_DIR")
	if dir == "" {
		t.Skip("CAPTURE_DIR is not set")
	}
	engine.RegisterInTreePlugins()
	require.NoError(t, os.MkdirAll(dir, 0o755))
	write := func(name string, data []byte) {
		require.NoError(t, os.WriteFile(filepath.Join(dir, name), data, 0o644))
	}

	requests := captureRequests()
	var list bytes.Buffer
	for _, request := range requests {
		require.NoError(t, json.NewEncoder(&list).Encode(request))
	}
	write("requests.ndjson", list.Bytes())
	write("epp-config.yaml", fmt.Appendf(nil, captureEPPConfig, "endpoints.yaml", "http://render:8000"))
	for _, topo := range []topologyKind{topologyExtProc, topologyLinked} {
		records, renderCalls := captureTopology(t, topo, requests)
		write(string(topo)+".ndjson", records)
		t.Logf("%s: %d requests, %d decisions, %d render calls", topo, len(requests), bytes.Count(records, []byte("\n")), renderCalls)
	}
}

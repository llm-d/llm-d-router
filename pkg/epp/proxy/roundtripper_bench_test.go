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

package proxy

import (
	"bytes"
	"context"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	apixv1 "github.com/llm-d/llm-d-router/apix/v1"
	v1alpha2 "github.com/llm-d/llm-d-router/apix/v1alpha2"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/single"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/queuedepth"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
)

type benchDatastore struct {
	pool      *datalayer.EndpointPool
	endpoints []fwkdl.Endpoint
}

func (d *benchDatastore) PoolGet() (*datalayer.EndpointPool, error) {
	return d.pool, nil
}

func (d *benchDatastore) ObjectiveGet(string) *apixv1.InferenceObjective {
	return nil
}

func (d *benchDatastore) PodList(predicate func(fwkdl.Endpoint) bool) []fwkdl.Endpoint {
	if predicate == nil {
		return d.endpoints
	}
	out := make([]fwkdl.Endpoint, 0, len(d.endpoints))
	for _, ep := range d.endpoints {
		if predicate(ep) {
			out = append(out, ep)
		}
	}
	return out
}

func (d *benchDatastore) ModelRewriteGet(string) (*v1alpha2.InferenceModelRewriteRule, string) {
	return nil, ""
}

func (d *benchDatastore) Locate(_ context.Context, _ map[string]any) []fwkdl.Endpoint {
	return d.endpoints
}

var benchChatResponseBody = []byte(`{"id":"chatcmpl-bench","object":"chat.completion","created":1700000000,"model":"llama-3-8b","choices":[{"index":0,"message":{"role":"assistant","content":"Hello! How can I help you today?"},"finish_reason":"stop"}],"usage":{"prompt_tokens":128,"completion_tokens":12,"total_tokens":140}}`)

type benchPodTransport struct {
	respHeader http.Header
}

func (t *benchPodTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.Body != nil {
		var scratch [2048]byte
		for {
			_, err := req.Body.Read(scratch[:])
			if err != nil {
				break
			}
		}
		_ = req.Body.Close()
	}
	return &http.Response{
		Status:        "200 OK",
		StatusCode:    http.StatusOK,
		Proto:         "HTTP/1.1",
		ProtoMajor:    1,
		ProtoMinor:    1,
		Header:        t.respHeader.Clone(),
		Body:          io.NopCloser(bytes.NewReader(benchChatResponseBody)),
		ContentLength: int64(len(benchChatResponseBody)),
		Request:       req,
	}, nil
}

func makeSmallChat1KB() []byte {
	const prefix = `{"model":"llama-3-8b","max_tokens":64,"temperature":0.2,"messages":[{"role":"system","content":"You are a concise assistant."},{"role":"user","content":"`
	const suffix = `"}]}`
	padLen := 1024 - len(prefix) - len(suffix)
	return []byte(prefix + strings.Repeat("a", padLen) + suffix)
}

func newBenchRoundTripper(b *testing.B) (*RoundTripper, []byte, http.Header, *url.URL) {
	b.Helper()
	metrics.Register()

	endpoints := make([]fwkdl.Endpoint, 4)
	for i := range endpoints {
		endpoints[i] = fwkdl.NewEndpoint(
			&fwkdl.EndpointMetadata{
				ID:      types.NamespacedName{Namespace: "default", Name: "pod-" + strconv.Itoa(i)},
				Address: "10.0.0." + strconv.Itoa(10+i),
				Port:    "8000",
				Labels:  map[string]string{"app": "vllm"},
			},
			&fwkdl.Metrics{
				ActiveModels:        map[string]int{"llama-3-8b": 1},
				WaitingModels:       map[string]int{},
				WaitingQueueSize:    i,
				KVCacheUsagePercent: 0.25,
				RunningRequestsSize: i + 1,
			},
		)
	}
	ds := &benchDatastore{
		pool:      &datalayer.EndpointPool{Namespace: "default", Name: "bench-pool"},
		endpoints: endpoints,
	}

	profile := scheduling.NewSchedulerProfile().
		WithName("default").
		WithScorers(scheduling.NewWeightedScorer(queuedepth.NewQueueScorer(), 1)).
		WithPicker(maxscore.NewMaxScorePicker(1))
	schedCfg := scheduling.NewSchedulerConfig(
		single.NewSingleProfileHandler(),
		map[string]fwksched.SchedulerProfile{"default": profile},
	)
	sched := scheduling.NewSchedulerWithConfig(schedCfg)
	admission := requestcontrol.NewLegacyAdmissionController(nil, ds)
	dir := requestcontrol.NewDirectorWithConfig(ds, sched, admission, ds, requestcontrol.NewConfig(), "bench-pool")

	registry := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard())
	eng := engine.NewWithDependencies(engine.Dependencies{
		Config: engine.Config{
			MaxRequestBodySize:     4 << 20,
			RequestBodyMemoryLimit: 64 << 20,
		},
		Director:       dir,
		ParserRegistry: registry,
	})

	respHeader := http.Header{
		"Content-Type":   {reqcommon.ContentTypeJSON},
		"Content-Length": {strconv.Itoa(len(benchChatResponseBody))},
		"Date":           {"Mon, 01 Jan 2026 00:00:00 GMT"},
		"Server":         {"vllm"},
	}
	rt := NewRoundTripper(eng, Config{
		PodTransport:  &benchPodTransport{respHeader: respHeader},
		HeaderTimeout: 30 * time.Second,
	})

	payload := makeSmallChat1KB()
	reqHeader := http.Header{
		"Content-Type":    {reqcommon.ContentTypeJSON},
		"Accept":          {reqcommon.ContentTypeJSON},
		"Authorization":   {"Bearer bench-token"},
		"User-Agent":      {"llm-d-bench/1.0"},
		"X-Request-Id":    {"bench-req-0001"},
		"X-Forwarded-For": {"10.1.2.3"},
	}
	u, err := url.Parse("http://epp.local" + chatPath)
	if err != nil {
		b.Fatal(err)
	}
	return rt, payload, reqHeader, u
}

func runBenchRoundTripOnce(ctx context.Context, b *testing.B, rt *RoundTripper, payload []byte, reqHeader http.Header, u *url.URL, readBuf []byte) {
	req := &http.Request{
		Method:        http.MethodPost,
		URL:           u,
		Proto:         "HTTP/1.1",
		ProtoMajor:    1,
		ProtoMinor:    1,
		Header:        reqHeader,
		Body:          io.NopCloser(bytes.NewReader(payload)),
		ContentLength: int64(len(payload)),
		Host:          u.Host,
	}
	req = req.WithContext(ctx)

	resp, err := rt.RoundTrip(req)
	if err != nil {
		b.Fatalf("RoundTrip failed: %v", err)
	}
	for {
		_, rerr := resp.Body.Read(readBuf)
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			b.Fatalf("Read failed: %v", rerr)
		}
	}
	if err := resp.Body.Close(); err != nil {
		b.Fatalf("Close failed: %v", err)
	}
}

func BenchmarkRoundTrip_SmallChat1KB(b *testing.B) {
	rt, payload, reqHeader, u := newBenchRoundTripper(b)
	ctx := log.IntoContext(b.Context(), logr.Discard())
	var readBuf [4096]byte

	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		runBenchRoundTripOnce(ctx, b, rt, payload, reqHeader, u, readBuf[:])
	}
}

func BenchmarkRoundTrip_SmallChat1KB_Parallel(b *testing.B) {
	rt, payload, reqHeader, u := newBenchRoundTripper(b)
	ctx := log.IntoContext(b.Context(), logr.Discard())

	b.ReportAllocs()
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		var readBuf [4096]byte
		for pb.Next() {
			runBenchRoundTripOnce(ctx, b, rt, payload, reqHeader, u, readBuf[:])
		}
	})
}

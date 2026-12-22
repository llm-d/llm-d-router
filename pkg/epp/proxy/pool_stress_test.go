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
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/textproto"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fctypes "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/ordering/slodeadline"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/single"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/queuedepth"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/util/request"
)

type stressRTFunc func(*http.Request) (*http.Response, error)

func (f stressRTFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func newStressDatastore(n int) *benchDatastore {
	endpoints := make([]fwkdl.Endpoint, n)
	for i := range endpoints {
		endpoints[i] = fwkdl.NewEndpoint(
			&fwkdl.EndpointMetadata{
				ID:      types.NamespacedName{Namespace: "default", Name: "stress-pod-" + strconv.Itoa(i)},
				Address: "10.0.1." + strconv.Itoa(10+i),
				Port:    "8000",
				Labels:  map[string]string{"app": "vllm"},
			},
			&fwkdl.Metrics{
				ActiveModels:        map[string]int{"bench-model": 1},
				WaitingModels:       map[string]int{},
				WaitingQueueSize:    i,
				KVCacheUsagePercent: 0.2,
				RunningRequestsSize: i + 1,
			},
		)
	}
	return &benchDatastore{
		pool:      &datalayer.EndpointPool{Namespace: "default", Name: "stress-pool"},
		endpoints: endpoints,
	}
}

func newStressEngine(ds *benchDatastore, rcCfg *requestcontrol.Config) *engine.Engine {
	return newStressEngineWithAdmission(ds, rcCfg, requestcontrol.NewLegacyAdmissionController(nil, ds))
}

func newStressEngineWithAdmission(ds *benchDatastore, rcCfg *requestcontrol.Config, admission requestcontrol.AdmissionController) *engine.Engine {
	profile := scheduling.NewSchedulerProfile().
		WithName("default").
		WithScorers(scheduling.NewWeightedScorer(queuedepth.NewQueueScorer(), 1)).
		WithPicker(maxscore.NewMaxScorePicker(1))
	schedCfg := scheduling.NewSchedulerConfig(
		single.NewSingleProfileHandler(),
		map[string]fwksched.SchedulerProfile{"default": profile},
	)
	sched := scheduling.NewSchedulerWithConfig(schedCfg)
	dir := requestcontrol.NewDirectorWithConfig(ds, sched, admission, ds, rcCfg, "stress-pool")
	registry := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard())
	return engine.NewWithDependencies(engine.Dependencies{
		Director:       dir,
		ParserRegistry: registry,
		Config: engine.Config{
			MaxRequestBodySize:     4 << 20,
			RequestBodyMemoryLimit: 64 << 20,
		},
	})
}

func TestHeaderHelpers_MatchStdlib(t *testing.T) {
	t.Parallel()

	keys := make([]string, 0, 15+len(request.InputControlHeaders)+len(request.InternalRoutingHeaders))
	keys = append(keys,
		"content-type", "Content-Type", "CONTENT-TYPE",
		"accept-encoding", "Accept-Encoding",
		"x-request-id", "X-Request-Id", "X-Request-ID",
		"x-custom-unknown-header", "X-Custom-Unknown-Header",
		"x-went-into-resp-headers",
		metadata.DestinationEndpointKey,
		"X-Mixed-Case-Key",
		"already-lower",
		"X-Non-ASCII-\u00c9",
	)
	for k := range request.InputControlHeaders {
		keys = append(keys, k)
	}
	for k := range request.InternalRoutingHeaders {
		keys = append(keys, k)
	}

	for _, k := range keys {
		assert.Equal(t, textproto.CanonicalMIMEHeaderKey(k), canonicalHeaderKey(k), "canonicalHeaderKey(%q)", k)
		assert.Equal(t, strings.ToLower(k), lowerHeaderKey(k), "lowerHeaderKey(%q)", k)
	}

	h := http.Header{}
	setHeader(h, "x-went-into-resp-headers", "true")
	assert.Equal(t, "true", h.Get("X-Went-Into-Resp-Headers"))
	setHeader(h, "x-custom-foo", "bar")
	assert.Equal(t, "bar", h.Get("X-Custom-Foo"))
	delHeader(h, "x-custom-foo")
	assert.Empty(t, h.Get("X-Custom-Foo"))
	// Deleting from nil header map must not panic.
	delHeader(nil, "x-custom-foo")
}

// echoCheckTransport verifies that each request's unique headers and body match
// on the upstream side (catching any cross-request pool data leaks) and returns
// a valid OpenAI chat completion response echoing the request ID.
type echoCheckTransport struct{}

func (tr *echoCheckTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	body, err := io.ReadAll(req.Body)
	_ = req.Body.Close()
	if err != nil {
		return nil, err
	}
	reqID := req.Header.Get("X-Request-Id")
	tenant := req.Header.Get("X-Tenant-Id")

	var parsed struct {
		Model    string `json:"model"`
		Messages []struct {
			Content string `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		return nil, fmt.Errorf("unmarshal body: %w", err)
	}
	// Every request embeds its own reqID and tenant into the prompt content;
	// verify no cross-request header/body contamination occurred.
	if len(parsed.Messages) == 0 || !strings.Contains(parsed.Messages[0].Content, reqID) || !strings.Contains(parsed.Messages[0].Content, tenant) {
		return nil, fmt.Errorf("cross-request leak detected: reqID=%q tenant=%q content=%q", reqID, tenant, parsed.Messages[0].Content)
	}
	// Destination header must always be stripped by proxy.outbound.
	if req.Header.Get(metadata.DestinationEndpointKey) != "" {
		return nil, errors.New("destination endpoint header leaked upstream")
	}

	respBody := `{"id":"` + reqID + `","object":"chat.completion","created":1700000000,"model":"` + parsed.Model + `","choices":[{"index":0,"message":{"role":"assistant","content":"ack-` + reqID + `"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":4,"total_tokens":14}}`
	h := make(http.Header, 3)
	h.Set("Content-Type", "application/json")
	h.Set("X-Echo-Request-Id", reqID)
	return &http.Response{
		Status:        "200 OK",
		StatusCode:    http.StatusOK,
		Proto:         "HTTP/1.1",
		ProtoMajor:    1,
		ProtoMinor:    1,
		Header:        h,
		Body:          io.NopCloser(strings.NewReader(respBody)),
		ContentLength: int64(len(respBody)),
		Request:       req,
	}, nil
}

func TestRoundTrip_PoolConcurrentStressNoLeaks(t *testing.T) {
	t.Parallel()

	eng := newStressEngine(newStressDatastore(4), requestcontrol.NewConfig())
	rt := NewRoundTripper(eng, Config{
		PodTransport:  &echoCheckTransport{},
		BackendScheme: "http",
		HeaderTimeout: 5 * time.Second,
	})

	const (
		workers = 32
		iters   = 40
	)
	var wg sync.WaitGroup
	var errCount atomic.Int64
	for w := range workers {
		wg.Add(1)
		go func(workerID int) {
			defer wg.Done()
			for i := range iters {
				reqID := "req-w" + strconv.Itoa(workerID) + "-i" + strconv.Itoa(i)
				tenant := "tenant-" + strconv.Itoa((workerID*7+i)%13)
				payload := []byte(`{"model":"bench-model","messages":[{"role":"user","content":"hello ` + reqID + ` ` + tenant + `"}]}`)

				var body io.Reader
				switch i % 4 {
				case 0:
					body = bytes.NewReader(payload)
				case 1:
					body = bytes.NewBuffer(payload)
				case 2:
					body = strings.NewReader(string(payload))
				case 3:
					// A pipe body streams the upload instead of declaring its length.
					pr, pw := io.Pipe()
					go func(data []byte) {
						_, _ = pw.Write(data)
						_ = pw.Close()
					}(payload)
					body = pr
				}

				req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://epp.local/v1/chat/completions", body)
				if err != nil {
					errCount.Add(1)
					return
				}
				req.Header.Set("Content-Type", "application/json")
				req.Header.Set("X-Request-Id", reqID)
				req.Header.Set("X-Tenant-Id", tenant)
				req.Header.Set("Accept-Encoding", "gzip")
				if i%4 != 3 {
					req.ContentLength = int64(len(payload))
				}

				resp, err := rt.RoundTrip(req)
				if err != nil {
					t.Errorf("worker %d iter %d RoundTrip error: %v", workerID, i, err)
					errCount.Add(1)
					return
				}
				if resp.StatusCode != http.StatusOK {
					t.Errorf("worker %d iter %d status=%d", workerID, i, resp.StatusCode)
					errCount.Add(1)
				}
				if got := resp.Header.Get("X-Echo-Request-Id"); got != reqID {
					t.Errorf("worker %d iter %d echo header mismatch: got %q want %q", workerID, i, got, reqID)
					errCount.Add(1)
				}
				if resp.Header.Get("X-Went-Into-Resp-Headers") != "true" {
					t.Errorf("worker %d iter %d missing response mutation header", workerID, i)
					errCount.Add(1)
				}

				if i%7 == 0 {
					// Exercise early close + drain path, double close, and read-after-close.
					_ = resp.Body.Close()
					_ = resp.Body.Close()
					_, _ = resp.Body.Read(make([]byte, 16))
					continue
				}

				respBytes, readErr := io.ReadAll(resp.Body)
				_ = resp.Body.Close()
				// Second Close and post-Close Read must be safe after call/Session release.
				_ = resp.Body.Close()
				_, _ = resp.Body.Read(make([]byte, 16))
				if readErr != nil {
					t.Errorf("worker %d iter %d read error: %v", workerID, i, readErr)
					errCount.Add(1)
					return
				}
				if !strings.Contains(string(respBytes), "ack-"+reqID) {
					t.Errorf("worker %d iter %d body mismatch: %s", workerID, i, string(respBytes))
					errCount.Add(1)
				}
			}
		}(w)
	}
	wg.Wait()
	require.Zero(t, errCount.Load())
	assert.Zero(t, eng.RequestBodyBudget().UsedBytes(), "all body budget reservations must be released")
}

// stragglingProducer intentionally outlives its timeout and keeps reading
// request.Headers and request.Body after RoundTrip + Session.Release complete.
type stragglingProducer struct {
	releaseCh chan struct{}
	doneWg    sync.WaitGroup
}

func (p *stragglingProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "straggling-test", Name: "straggler"}
}

func (p *stragglingProducer) Produces() map[fwkplugin.DataKey]any { return nil }
func (p *stragglingProducer) Consumes() map[fwkplugin.DataKey]any { return nil }

func (p *stragglingProducer) ProduceTimeout() time.Duration {
	return 5 * time.Millisecond
}

func (p *stragglingProducer) Produce(_ context.Context, req *fwksched.InferenceRequest, _ []fwksched.Endpoint) error {
	p.doneWg.Add(1)
	defer p.doneWg.Done()
	// Wait until after the request has timed out, completed, and released its Session.
	<-p.releaseCh
	// Read headers and body concurrently with subsequent requests reusing the Session pool.
	for k, v := range req.Headers {
		_ = len(k) + len(v)
	}
	if req.Body != nil {
		_ = len(req.Body.Model)
	}
	return nil
}

func TestRoundTrip_StragglingDataProducerRaceFree(t *testing.T) {
	t.Parallel()

	producer := &stragglingProducer{releaseCh: make(chan struct{})}
	rcCfg := requestcontrol.NewConfig().WithDataProducerPlugins(producer)
	eng := newStressEngine(newStressDatastore(2), rcCfg)
	rt := NewRoundTripper(eng, Config{
		PodTransport:  &echoCheckTransport{},
		BackendScheme: "http",
		HeaderTimeout: 5 * time.Second,
	})

	// Run two waves of requests: wave 1 times out the producer and releases its
	// Session; wave 2 reuses pooled Sessions while wave 1's straggling producer
	// goroutines are released and read their original req.Headers + req.Body.
	runReq := func(id string) {
		payload := []byte(`{"model":"bench-model","messages":[{"role":"user","content":"msg ` + id + ` t1"}]}`)
		// runReq runs on worker goroutines, so it reports with assert.
		req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://epp.local/v1/chat/completions", bytes.NewReader(payload))
		if !assert.NoError(t, err) {
			return
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Request-Id", id)
		req.Header.Set("X-Tenant-Id", "t1")
		resp, err := rt.RoundTrip(req)
		if !assert.NoError(t, err) {
			return
		}
		_, err = io.ReadAll(resp.Body)
		assert.NoError(t, err)
		assert.NoError(t, resp.Body.Close())
	}

	var wg sync.WaitGroup
	for i := range 8 {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			runReq("wave1-" + strconv.Itoa(i))
		}(i)
	}
	wg.Wait()

	// Unblock straggling producers concurrently with a second wave that hits the Session pool.
	close(producer.releaseCh)
	for i := range 8 {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			runReq("wave2-" + strconv.Itoa(i))
		}(i)
	}
	wg.Wait()
	producer.doneWg.Wait()
	assert.Zero(t, eng.RequestBodyBudget().UsedBytes())
}

func TestRoundTrip_HeaderTimerTimeoutPoolRaceFree(t *testing.T) {
	t.Parallel()

	eng := newStressEngine(newStressDatastore(1), requestcontrol.NewConfig())
	slowTransport := stressRTFunc(func(req *http.Request) (*http.Response, error) {
		<-req.Context().Done()
		return nil, req.Context().Err()
	})
	rt := NewRoundTripper(eng, Config{
		PodTransport:  slowTransport,
		BackendScheme: "http",
		HeaderTimeout: 5 * time.Millisecond,
	})

	var wg sync.WaitGroup
	for i := range 16 {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			payload := []byte(`{"model":"bench-model","messages":[{"role":"user","content":"timeout ` + strconv.Itoa(i) + `"}]}`)
			req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://epp.local/v1/chat/completions", bytes.NewReader(payload))
			if !assert.NoError(t, err) {
				return
			}
			req.Header.Set("Content-Type", "application/json")
			resp, err := rt.RoundTrip(req)
			if resp != nil {
				_ = resp.Body.Close()
			}
			assert.ErrorIs(t, err, ErrResponseHeaderTimeout)
		}(i)
	}
	wg.Wait()
}

// retainingFlowController keeps every request it admits, as the flow controller
// keeps a request whose client cancelled while queued until its cleanup sweep
// removes the item. A request carrying x-hold waits until its context ends.
type retainingFlowController struct {
	mu       sync.Mutex
	retained []fwkfc.FlowControlRequest
	held     chan fwkfc.FlowControlRequest
}

func (f *retainingFlowController) EnqueueAndWait(ctx context.Context, req fwkfc.FlowControlRequest) (fctypes.QueueOutcome, error) {
	f.mu.Lock()
	f.retained = append(f.retained, req)
	f.mu.Unlock()
	if _, hold := req.InferenceRequest().Headers["x-hold"]; !hold {
		return fctypes.QueueOutcomeDispatched, nil
	}
	f.held <- req
	<-ctx.Done()
	return fctypes.QueueOutcomeEvictedContextCancelled, fmt.Errorf("%w: %w", fctypes.ErrEvicted, fctypes.ErrContextCancelled)
}

// TestRoundTrip_CancelWhileQueuedHeadersOutliveRelease cancels a request while
// flow control holds it, so its session is released, then keeps ordering the
// retained queue item with the SLO-deadline policy while later requests reuse
// pooled sessions. The retained request headers must stay intact and race-free.
func TestRoundTrip_CancelWhileQueuedHeadersOutliveRelease(t *testing.T) {
	t.Parallel()

	ds := newStressDatastore(2)
	fc := &retainingFlowController{held: make(chan fwkfc.FlowControlRequest, 1)}
	eng := newStressEngineWithAdmission(ds, requestcontrol.NewConfig(), requestcontrol.NewFlowControlAdmissionController(fc, "stress-pool", ds))
	rt := NewRoundTripper(eng, Config{
		PodTransport:  &echoCheckTransport{},
		BackendScheme: "http",
		HeaderTimeout: 5 * time.Second,
	})
	plugin, err := slodeadline.SLODeadlineOrderingPolicyFactory("", nil, nil)
	require.NoError(t, err)
	policy, ok := plugin.(fwkfc.OrderingPolicy)
	require.True(t, ok)

	newReq := func(ctx context.Context, id string, extra map[string]string) *http.Request {
		payload := []byte(`{"model":"bench-model","messages":[{"role":"user","content":"msg ` + id + ` t1"}]}`)
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://epp.local/v1/chat/completions", bytes.NewReader(payload))
		require.NoError(t, err)
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Request-Id", id)
		req.Header.Set("X-Tenant-Id", "t1")
		for k, v := range extra {
			req.Header.Set(k, v)
		}
		return req
	}

	holdCtx, cancel := context.WithCancel(t.Context())
	holdDone := make(chan error, 1)
	go func() {
		resp, err := rt.RoundTrip(newReq(holdCtx, "held", map[string]string{"X-Hold": "true", metadata.TTFTSLOHeaderKey: "100"}))
		if resp != nil {
			_ = resp.Body.Close()
		}
		holdDone <- err
	}()
	held := <-fc.held
	cancel()
	require.Error(t, <-holdDone)

	// A request without an SLO sorts after the held one only while the held
	// request still carries its own SLO header.
	heldItem := &fwkfcmocks.MockQueueItemAccessor{OriginalRequestV: held, EnqueueTimeV: time.Now()}
	otherItem := &fwkfcmocks.MockQueueItemAccessor{
		OriginalRequestV: &fwkfcmocks.MockFlowControlRequest{InferenceRequestV: &fwksched.InferenceRequest{}},
		EnqueueTimeV:     heldItem.EnqueueTimeV.Add(-time.Second),
	}
	stop := make(chan struct{})
	sorted := make(chan struct{})
	go func() {
		defer close(sorted)
		for {
			select {
			case <-stop:
				return
			default:
				_ = policy.Less(heldItem, otherItem)
			}
		}
	}()

	for i := range 32 {
		resp, err := rt.RoundTrip(newReq(t.Context(), "after-"+strconv.Itoa(i), nil))
		require.NoError(t, err)
		_, err = io.ReadAll(resp.Body)
		require.NoError(t, err)
		require.NoError(t, resp.Body.Close())
	}
	close(stop)
	<-sorted

	assert.Equal(t, "held", held.InferenceRequest().Headers["x-request-id"])
	assert.True(t, policy.Less(heldItem, otherItem), "the held request must keep its SLO header")
}

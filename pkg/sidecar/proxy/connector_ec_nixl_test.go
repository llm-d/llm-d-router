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
	"fmt"
	"io"
	"maps"
	"net/http"
	"net/http/httptest"
	"net/http/httputil"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

// errorCaptureSink is a logr.LogSink that records every Error call. Used to
// verify per-goroutine error visibility in the encoder fan-out path.
type errorCaptureSink struct {
	mu     sync.Mutex
	errors []capturedError
}

type capturedError struct {
	err error
	msg string
	kv  []any
}

func (c *errorCaptureSink) Init(_ logr.RuntimeInfo)        {}
func (c *errorCaptureSink) Enabled(_ int) bool             { return true }
func (c *errorCaptureSink) Info(_ int, _ string, _ ...any) {}
func (c *errorCaptureSink) Error(err error, msg string, kv ...any) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.errors = append(c.errors, capturedError{err: err, msg: msg, kv: kv})
}
func (c *errorCaptureSink) WithValues(_ ...any) logr.LogSink { return c }
func (c *errorCaptureSink) WithName(_ string) logr.LogSink   { return c }

func (c *errorCaptureSink) snapshot() []capturedError {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make([]capturedError, len(c.errors))
	copy(out, c.errors)
	return out
}

// TestFanoutEncoderCollectAggregates verifies that ec_transfer_params from
// each encoder response are merged into a single flat map keyed by the
// per-image mm_hash.
func TestFanoutEncoderCollectAggregates(t *testing.T) {
	var seq atomic.Int32
	// Each encoder response carries a distinct hash key so the merged map
	// retains both entries instead of collapsing under a shared key.
	encoderBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		i := seq.Add(1) - 1
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = fmt.Fprintf(w, `{
			"choices": [{"message": {"content": ""}}],
			"ec_transfer_params": {"hash-%d": {"peer_host": "10.0.0.%d"}}
		}`, i, i)
	}))
	defer encoderBackend.Close()

	encoderURL, err := url.Parse(encoderBackend.URL)
	assert.NoError(t, err)
	srv := NewProxy(Config{Port: "0", DecoderURL: encoderURL})
	srv.logger = log.Log

	req := userMessageRequest(
		imageURLItem("https://example.com/img1.jpg"),
		imageURLItem("https://example.com/img2.jpg"),
	)

	params, contributed, items, err := srv.fanoutEncoderCollect(context.Background(), httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, nil), req, []string{encoderURL.Host}, "test-req-id", reqcommon.APITypeChatCompletions)
	assert.NoError(t, err)
	assert.Len(t, items, 2, "total item count")
	assert.Equal(t, 2, contributed, "both encoder responses carried ec_transfer_params")
	assert.Len(t, params, 2, "one flat-map entry per distinct hash")
	for k, v := range params {
		entry, ok := v.(map[string]any)
		assert.Truef(t, ok, "params[%q] should be a map", k)
		assert.Containsf(t, entry, "peer_host", "params[%q] should carry transfer metadata", k)
	}
}

// TestFanoutEncoderCollectPrimesEachItem pins which content part each encoder
// request carries. Counting requests cannot see a fanout that primes one item
// repeatedly, and for ec-nixl that keys ec_transfer_params to an image the
// encoder never processed: a silent cache miss, or another image's features
// reaching the prefiller. The encoder here derives its params key from the part
// it was handed, so the merged map names the parts actually primed.
func TestFanoutEncoderCollectPrimesEachItem(t *testing.T) {
	const sameURL = "https://example.com/same.jpg"
	tests := []struct {
		name      string
		request   map[string]any
		apiType   reqcommon.APIType
		wantParts []map[string]any
	}{
		{
			name:    "chat primes each distinct image URL",
			request: userMessageRequest(imageURLItem("https://example.com/img1.jpg"), imageURLItem("https://example.com/img2.jpg")),
			apiType: reqcommon.APITypeChatCompletions,
			wantParts: []map[string]any{
				imageURLItem("https://example.com/img1.jpg"),
				imageURLItem("https://example.com/img2.jpg"),
			},
		},
		{
			// One URL at two detail levels is two encoder inputs, so each
			// request carries its own detail rather than the first one twice.
			name: "responses primes each input_image detail level",
			request: responsesInputRequest(
				map[string]any{"type": "input_image", "image_url": sameURL, "detail": "low"},
				map[string]any{"type": "input_image", "image_url": sameURL, "detail": "high"},
			),
			apiType: reqcommon.APITypeResponses,
			wantParts: []map[string]any{
				{"type": "input_image", "image_url": sameURL, "detail": "low"},
				{"type": "input_image", "image_url": sameURL, "detail": "high"},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var mu sync.Mutex
			var gotParts []map[string]any
			encoderBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var body map[string]any
				assert.NoError(t, json.NewDecoder(r.Body).Decode(&body))
				part := primedPart(t, body, tt.apiType)
				mu.Lock()
				gotParts = append(gotParts, part)
				mu.Unlock()

				resp, err := json.Marshal(map[string]any{
					reqcommon.FieldECTransferParams: map[string]any{
						partKey(t, part): map[string]any{"peer_host": "10.0.0.1"},
					},
				})
				assert.NoError(t, err)
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write(resp)
			}))
			defer encoderBackend.Close()

			encoderURL, err := url.Parse(encoderBackend.URL)
			assert.NoError(t, err)
			srv := NewProxy(Config{Port: "0", DecoderURL: encoderURL})
			srv.logger = log.Log

			params, contributed, items, err := srv.fanoutEncoderCollect(
				context.Background(), httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, nil), tt.request, []string{encoderURL.Host}, "test-req-id", tt.apiType)
			assert.NoError(t, err)
			assert.Len(t, items, len(tt.wantParts), "one encoder request per extracted part")
			assert.Equal(t, len(tt.wantParts), contributed)

			mu.Lock()
			defer mu.Unlock()
			assert.ElementsMatch(t, tt.wantParts, gotParts, "each encoder request must carry its own part")

			// Priming one part twice collapses the merged map onto a single
			// key, which the counts above cannot see.
			wantKeys := make([]string, 0, len(tt.wantParts))
			for _, part := range tt.wantParts {
				wantKeys = append(wantKeys, partKey(t, part))
			}
			gotKeys := make([]string, 0, len(params))
			for k := range params {
				gotKeys = append(gotKeys, k)
			}
			assert.ElementsMatch(t, wantKeys, gotKeys, "params must name every primed part")
		})
	}
}

// primedPart returns the single content part an encoder priming body carries,
// read from whichever carrier the API uses.
func primedPart(t *testing.T, body map[string]any, apiType reqcommon.APIType) map[string]any {
	t.Helper()
	carrier := reqcommon.FieldMessages
	if apiType == reqcommon.APITypeResponses {
		carrier = reqcommon.FieldInput
	}
	turns, ok := body[carrier].([]any)
	if !assert.Truef(t, ok && len(turns) == 1, "want one turn under %s, got %#v", carrier, body[carrier]) {
		return nil
	}
	turn, ok := turns[0].(map[string]any)
	if !assert.Truef(t, ok, "turn is %#v", turns[0]) {
		return nil
	}
	content, ok := turn[reqcommon.FieldContent].([]any)
	if !assert.Truef(t, ok && len(content) == 1, "want one content part, got %#v", turn[reqcommon.FieldContent]) {
		return nil
	}
	part, ok := content[0].(map[string]any)
	if !assert.Truef(t, ok, "content part is %#v", content[0]) {
		return nil
	}
	return part
}

// partKey names a content part so an encoder response can be traced back to it.
func partKey(t *testing.T, part map[string]any) string {
	t.Helper()
	key, err := json.Marshal(part)
	assert.NoError(t, err)
	return string(key)
}

// TestFanoutEncoderCollectMissingField verifies the warn-and-continue
// behaviour: an encoder response without ec_transfer_params yields a nil
// slot but does NOT fail the request. Mirrors NIXLv2's tolerance for
// missing kv_transfer_params.
func TestFanoutEncoderCollectMissingField(t *testing.T) {
	encoderBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// No ec_transfer_params field.
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":""}}]}`))
	}))
	defer encoderBackend.Close()

	encoderURL, err := url.Parse(encoderBackend.URL)
	assert.NoError(t, err)
	srv := NewProxy(Config{Port: "0", DecoderURL: encoderURL})
	srv.logger = log.Log

	req := userMessageRequest(imageURLItem("https://example.com/img.jpg"))
	params, contributed, items, err := srv.fanoutEncoderCollect(context.Background(), httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, nil), req, []string{encoderURL.Host}, "test-req-id", reqcommon.APITypeChatCompletions)
	assert.NoError(t, err, "missing ec_transfer_params must not fail the request")
	assert.Len(t, items, 1, "one item processed")
	assert.Equal(t, 0, contributed, "no encoder response carried ec_transfer_params")
	assert.Empty(t, params, "no entries merged into the flat map")
}

// TestFanoutEncoderCollectEncoderError verifies that a non-2xx encoder
// response is hard-fail (consistent with fanoutEncoderPrimer).
func TestFanoutEncoderCollectEncoderError(t *testing.T) {
	encoderBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(`{"error":"boom"}`))
	}))
	defer encoderBackend.Close()

	encoderURL, err := url.Parse(encoderBackend.URL)
	assert.NoError(t, err)
	srv := NewProxy(Config{Port: "0", DecoderURL: encoderURL})
	srv.logger = log.Log

	req := userMessageRequest(imageURLItem("https://example.com/img.jpg"))
	_, _, _, err = srv.fanoutEncoderCollect(context.Background(), httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, nil), req, []string{encoderURL.Host}, "test-req-id", reqcommon.APITypeChatCompletions)
	assert.Error(t, err, "5xx from encoder must surface as an error")
}

// TestHandleECEPDThreadsParamsToPrefill verifies that handleECNIXL mutates
// the prefill request body to carry a flat ec_transfer_params map keyed by
// the per-image mm_hash, and sets cache_hit_threshold=0. Bypasses the
// real P/D connector by stubbing s.handlePDConnector. The contract under
// test is "what gets handed to the P/D connector", not the P/D connector's
// downstream behaviour.
func TestHandleECEPDThreadsParamsToPrefill(t *testing.T) {
	var seq atomic.Int32
	// Distinct hash key per encoder response so the merged map retains
	// both entries instead of collapsing under a shared key.
	encoderBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		i := seq.Add(1) - 1
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = fmt.Fprintf(w, `{
			"choices": [{"message": {"content": ""}}],
			"ec_transfer_params": {"hash-%d": {"peer_host": "10.0.0.%d", "peer_port": 5500}}
		}`, i, i)
	}))
	defer encoderBackend.Close()

	encoderURL, err := url.Parse(encoderBackend.URL)
	assert.NoError(t, err)
	srv := NewProxy(Config{Port: "0", DecoderURL: encoderURL})
	srv.logger = log.Log

	// Capture what handleECNIXL hands to the P/D connector instead of
	// running real prefill→decode plumbing.
	var capturedBody []byte
	srv.handlePDConnector = func(_ http.ResponseWriter, r *http.Request, _ string, _ p2pRouting, _ reqcommon.APIType) {
		buf, err := io.ReadAll(r.Body)
		assert.NoError(t, err)
		capturedBody = buf
	}

	reqBody, _ := json.Marshal(userMessageRequest(
		imageURLItem("https://example.com/img1.jpg"),
		imageURLItem("https://example.com/img2.jpg"),
	))
	httpReq := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, io.NopCloser(bytes.NewReader(reqBody)))
	rw := httptest.NewRecorder()

	srv.handleECNIXL(rw, httpReq, "fake-prefiller:8000", []string{encoderURL.Host}, p2pRouting{}, reqcommon.APITypeChatCompletions)

	if !assert.NotNil(t, capturedBody, "handlePDConnector should have been invoked") {
		return
	}
	var parsed map[string]any
	assert.NoError(t, json.Unmarshal(capturedBody, &parsed))

	ec, ok := parsed[reqcommon.FieldECTransferParams].(map[string]any)
	assert.True(t, ok, "prefill body should carry ec_transfer_params as an object")
	assert.Len(t, ec, 2, "one entry per distinct hash from the encoder responses")
	for k, v := range ec {
		entry, ok := v.(map[string]any)
		assert.Truef(t, ok, "ec[%q] should be an object", k)
		assert.Containsf(t, entry, "peer_host", "ec[%q] should carry transfer metadata", k)
	}

	threshold, ok := parsed[reqcommon.FieldCacheHitThreshold]
	assert.True(t, ok, "cache_hit_threshold should be set")
	// JSON numbers unmarshal to float64.
	assert.Equal(t, float64(0), threshold, "cache_hit_threshold should be 0")
}

// TestHandleECNIXLPrimesAnthropicImages covers a /v1/messages body whose
// images are Anthropic image blocks, including one nested in tool_result.
// The encoder speaks chat completions, so those blocks have to arrive as
// image_url parts, and the prefill body still has to carry ec_transfer_params.
func TestHandleECNIXLPrimesAnthropicImages(t *testing.T) {
	var mu sync.Mutex
	var bodies []string
	encoderBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		buf, err := io.ReadAll(r.Body)
		assert.NoError(t, err)
		mu.Lock()
		bodies = append(bodies, string(buf))
		i := len(bodies) - 1
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = fmt.Fprintf(w, `{
			"choices": [{"message": {"content": ""}}],
			"ec_transfer_params": {"hash-%d": {"peer_host": "10.0.0.%d"}}
		}`, i, i)
	}))
	defer encoderBackend.Close()

	encoderURL, err := url.Parse(encoderBackend.URL)
	assert.NoError(t, err)
	srv := NewProxy(Config{Port: "0", DecoderURL: encoderURL})
	srv.logger = log.Log

	var capturedBody []byte
	srv.handlePDConnector = func(_ http.ResponseWriter, r *http.Request, _ string, _ p2pRouting, _ reqcommon.APIType) {
		buf, err := io.ReadAll(r.Body)
		assert.NoError(t, err)
		capturedBody = buf
	}

	messages, err := json.Marshal([]any{
		map[string]any{"role": "user", "content": []any{
			map[string]any{"type": "image", "source": map[string]any{"type": "url", "url": "https://example.com/a.png"}},
			map[string]any{"type": "tool_result", "tool_use_id": "toolu_1", "content": []any{
				map[string]any{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/png", "data": "aaaa"}},
			}},
		}},
	})
	assert.NoError(t, err)
	reqBody, err := json.Marshal(map[string]any{"messages": json.RawMessage(messages)})
	assert.NoError(t, err)

	httpReq := httptest.NewRequest(http.MethodPost, reqcommon.PathMessages, io.NopCloser(bytes.NewReader(reqBody)))
	srv.handleECNIXL(httptest.NewRecorder(), httpReq, "fake-prefiller:8000", []string{encoderURL.Host}, p2pRouting{}, reqcommon.APITypeMessages)

	mu.Lock()
	got := append([]string(nil), bodies...)
	mu.Unlock()
	assert.Len(t, got, 2)
	assert.Contains(t, strings.Join(got, "\n"), "https://example.com/a.png")
	assert.Contains(t, strings.Join(got, "\n"), "data:image/png;base64,aaaa")
	for _, body := range got {
		assert.Contains(t, body, `"type":"image_url"`)
		assert.NotContains(t, body, `"source"`)
	}

	if !assert.NotNil(t, capturedBody, "handlePDConnector should have been invoked") {
		return
	}
	var parsed map[string]any
	assert.NoError(t, json.Unmarshal(capturedBody, &parsed))
	ec, ok := parsed[reqcommon.FieldECTransferParams].(map[string]any)
	assert.True(t, ok, "prefill body should carry ec_transfer_params")
	assert.Len(t, ec, 2)
}

// TestHandleECEPDAllMissingDoesNotAddField verifies the all-missing
// degradation branch: when every encoder response lacks ec_transfer_params,
// the connector forwards the prefill request WITHOUT the field set (so
// downstream behaviour matches primer-mode rather than threading nils).
// cache_hit_threshold should still be set.
func TestHandleECEPDAllMissingDoesNotAddField(t *testing.T) {
	encoderBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Encoder 2xx but no ec_transfer_params.
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":""}}]}`))
	}))
	defer encoderBackend.Close()

	encoderURL, err := url.Parse(encoderBackend.URL)
	assert.NoError(t, err)
	srv := NewProxy(Config{Port: "0", DecoderURL: encoderURL})
	srv.logger = log.Log

	var capturedBody []byte
	srv.handlePDConnector = func(_ http.ResponseWriter, r *http.Request, _ string, _ p2pRouting, _ reqcommon.APIType) {
		buf, err := io.ReadAll(r.Body)
		assert.NoError(t, err)
		capturedBody = buf
	}

	reqBody, _ := json.Marshal(userMessageRequest(
		imageURLItem("https://example.com/img1.jpg"),
		imageURLItem("https://example.com/img2.jpg"),
	))
	httpReq := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, io.NopCloser(bytes.NewReader(reqBody)))
	rw := httptest.NewRecorder()

	srv.handleECNIXL(rw, httpReq, "fake-prefiller:8000", []string{encoderURL.Host}, p2pRouting{}, reqcommon.APITypeChatCompletions)

	if !assert.NotNil(t, capturedBody, "handlePDConnector should have been invoked") {
		return
	}
	var parsed map[string]any
	assert.NoError(t, json.Unmarshal(capturedBody, &parsed))

	_, ok := parsed[reqcommon.FieldECTransferParams]
	assert.False(t, ok, "prefill body must NOT carry ec_transfer_params when all encoder responses lacked it")

	threshold, ok := parsed[reqcommon.FieldCacheHitThreshold]
	assert.True(t, ok, "cache_hit_threshold should still be set even when ec params are absent")
	assert.Equal(t, float64(0), threshold)
}

// TestHandleECEPDPartiallyPopulated verifies the partial-populated branch:
// when some encoder responses carry ec_transfer_params and others don't,
// the connector attaches the flat map containing only the contributed
// entries (missing items contribute no keys).
//
// The backend routes by the per-item x-request-id header
// (format "<reqID>-enc-<idx>") set by fanoutEncoder. Item 0 returns params;
// item 1 does not. This is deterministic regardless of goroutine scheduling.
func TestHandleECEPDPartiallyPopulated(t *testing.T) {
	encoderBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Parse the item index from the trailing "-enc-<idx>" suffix.
		reqID := r.Header.Get("x-request-id")
		var idx int
		_, _ = fmt.Sscanf(reqID[len(reqID)-1:], "%d", &idx)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		if idx == 0 {
			_, _ = fmt.Fprintf(w, `{
				"choices": [{"message": {"content": ""}}],
				"ec_transfer_params": {"hash-0": {"peer_host": "10.0.0.0"}}
			}`)
		} else {
			_, _ = w.Write([]byte(`{"choices":[{"message":{"content":""}}]}`))
		}
	}))
	defer encoderBackend.Close()

	encoderURL, err := url.Parse(encoderBackend.URL)
	assert.NoError(t, err)
	srv := NewProxy(Config{Port: "0", DecoderURL: encoderURL})
	srv.logger = log.Log

	var capturedBody []byte
	srv.handlePDConnector = func(_ http.ResponseWriter, r *http.Request, _ string, _ p2pRouting, _ reqcommon.APIType) {
		buf, err := io.ReadAll(r.Body)
		assert.NoError(t, err)
		capturedBody = buf
	}

	reqBody, _ := json.Marshal(userMessageRequest(
		imageURLItem("https://example.com/img1.jpg"),
		imageURLItem("https://example.com/img2.jpg"),
	))
	httpReq := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, io.NopCloser(bytes.NewReader(reqBody)))
	rw := httptest.NewRecorder()

	srv.handleECNIXL(rw, httpReq, "fake-prefiller:8000", []string{encoderURL.Host}, p2pRouting{}, reqcommon.APITypeChatCompletions)

	if !assert.NotNil(t, capturedBody, "handlePDConnector should have been invoked") {
		return
	}
	var parsed map[string]any
	assert.NoError(t, json.Unmarshal(capturedBody, &parsed))

	ec, ok := parsed[reqcommon.FieldECTransferParams].(map[string]any)
	assert.True(t, ok, "prefill body should carry ec_transfer_params (at least one item populated)")
	assert.Len(t, ec, 1, "only item 0 contributes a hash key; item 1 has no ec_transfer_params")
	entry, ok := ec["hash-0"].(map[string]any)
	assert.True(t, ok, "ec[\"hash-0\"] should be an object")
	assert.Contains(t, entry, "peer_host", "ec[\"hash-0\"] should carry transfer metadata")
}

// TestFanoutEncoderFailFastCancellation verifies the errgroup fail-fast
// behavior: when one encoder goroutine returns an error, the function must
// return well before a slow sibling would finish on its own. The test uses
// wall-clock time as the observable signal.
//
// A barrier (allConnected) ensures both backend handlers have started before
// the failing one responds, preventing the race where the error goroutine
// cancels gctx before the sibling even connects.
func TestFanoutEncoderFailFastCancellation(t *testing.T) {
	const slowEncoderDelay = 5 * time.Second

	var seq atomic.Int32
	allConnected := make(chan struct{})

	encoderBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		idx := int(seq.Add(1) - 1)
		if idx == 1 {
			close(allConnected)
		}
		<-allConnected // both handlers wait until second has started

		if idx == 0 {
			w.WriteHeader(http.StatusInternalServerError)
			_, _ = w.Write([]byte(`{"error":"boom"}`))
			return
		}
		// Sibling: block until client drops the connection or the slow timeout
		// expires, whichever comes first. Without fail-fast this takes
		// slowEncoderDelay; with fail-fast the transport cancels the request
		// and grp.Wait() returns before the timeout fires.
		select {
		case <-r.Context().Done():
		case <-time.After(slowEncoderDelay):
		}
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{}`))
	}))
	defer encoderBackend.Close()

	encoderURL, err := url.Parse(encoderBackend.URL)
	assert.NoError(t, err)
	srv := NewProxy(Config{Port: "0", DecoderURL: encoderURL})
	srv.logger = log.Log

	req := userMessageRequest(
		imageURLItem("https://example.com/img1.jpg"),
		imageURLItem("https://example.com/img2.jpg"),
	)

	start := time.Now()
	_, _, _, err = srv.fanoutEncoderCollect(context.Background(), httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, nil), req, []string{encoderURL.Host}, "test-cancel", reqcommon.APITypeChatCompletions)
	elapsed := time.Since(start)

	assert.Error(t, err, "5xx from one encoder must surface as an error")
	assert.Less(t, elapsed, slowEncoderDelay/2,
		"fanoutEncoderCollect must return before half the slow sibling's delay (%s); got %s", slowEncoderDelay, elapsed)
}

// TestFanoutEncoderAllFail verifies that when every encoder goroutine returns
// an error, fanoutEncoderCollect still surfaces an error (the first one).
func TestFanoutEncoderAllFail(t *testing.T) {
	encoderBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(`{"error":"boom"}`))
	}))
	defer encoderBackend.Close()

	encoderURL, err := url.Parse(encoderBackend.URL)
	assert.NoError(t, err)
	srv := NewProxy(Config{Port: "0", DecoderURL: encoderURL})
	srv.logger = log.Log

	req := userMessageRequest(
		imageURLItem("https://example.com/img1.jpg"),
		imageURLItem("https://example.com/img2.jpg"),
		imageURLItem("https://example.com/img3.jpg"),
	)
	_, _, _, err = srv.fanoutEncoderCollect(context.Background(), httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, nil), req, []string{encoderURL.Host}, "test-all-fail", reqcommon.APITypeChatCompletions)
	assert.Error(t, err, "all-fail must surface an error")
}

// TestFanoutEncoderParentContextCancel verifies that canceling the caller's
// context (r.Context() from handleECNIXL) propagates through errgroup's derived
// context to the in-flight HTTP requests, causing fanoutEncoderCollect to return
// early rather than waiting for slow encoders.
func TestFanoutEncoderParentContextCancel(t *testing.T) {
	const slowEncoderDelay = 5 * time.Second

	encoderBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Block until the client cancels or the slow timeout fires.
		select {
		case <-r.Context().Done():
		case <-time.After(slowEncoderDelay):
		}
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{}`))
	}))
	defer encoderBackend.Close()

	encoderURL, err := url.Parse(encoderBackend.URL)
	assert.NoError(t, err)
	srv := NewProxy(Config{Port: "0", DecoderURL: encoderURL})
	srv.logger = log.Log

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	req := userMessageRequest(imageURLItem("https://example.com/img.jpg"))

	// Cancel the parent context after a short delay to simulate client disconnection.
	go func() {
		time.Sleep(100 * time.Millisecond)
		cancel()
	}()

	start := time.Now()
	_, _, _, err = srv.fanoutEncoderCollect(ctx, httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, nil), req, []string{encoderURL.Host}, "test-ctx-cancel", reqcommon.APITypeChatCompletions)
	elapsed := time.Since(start)

	assert.Error(t, err, "canceled parent context must surface as an error")
	assert.Less(t, elapsed, slowEncoderDelay/2,
		"fanoutEncoderCollect must return after parent context cancellation, not wait for slow encoder; got %s", elapsed)
}

// TestFanoutEncoderPerErrorVisibility verifies the "sibling visibility"
// guarantee: every failing goroutine logs its own error before returning,
// even though grp.Wait surfaces only the first error to the caller.
//
// The reviewer concern: the previous implementation used a buffered errChan
// and only the error that won the race was reachable. Operators lost N-1
// errors to silent discard. This test asserts each failed item produces a
// distinct log entry.
func TestFanoutEncoderPerErrorVisibility(t *testing.T) {
	// Barrier: hold all encoder responses until every goroutine has connected.
	// Without this barrier, fail-fast cancellation could prevent later
	// goroutines from ever issuing their failing response, defeating the
	// "every failure is logged" assertion.
	var connected atomic.Int32
	allConnected := make(chan struct{})
	const failingItems = 3

	encoderBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if connected.Add(1) == failingItems {
			close(allConnected)
		}
		<-allConnected
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(`{"error":"boom"}`))
	}))
	defer encoderBackend.Close()

	encoderURL, err := url.Parse(encoderBackend.URL)
	assert.NoError(t, err)
	srv := NewProxy(Config{Port: "0", DecoderURL: encoderURL})

	sink := &errorCaptureSink{}
	srv.logger = logr.New(sink)

	req := userMessageRequest(
		imageURLItem("https://example.com/img1.jpg"),
		imageURLItem("https://example.com/img2.jpg"),
		imageURLItem("https://example.com/img3.jpg"),
	)
	// The connector reads its logger from the context, so the capture sink has
	// to be seeded the way disaggregatedPrefillHandler seeds it.
	_, _, _, err = srv.fanoutEncoderCollect(log.IntoContext(context.Background(), srv.logger), httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, nil), req, []string{encoderURL.Host}, "test-visibility", reqcommon.APITypeChatCompletions)
	assert.Error(t, err, "all encoders return 5xx; an error must surface")

	captured := sink.snapshot()

	// Build the set of item indices observed in error log lines.
	seenItems := make(map[int]struct{})
	for _, e := range captured {
		// kv is "encoder fanout" key-value pairs: ["item", idx, "requestID", ...]
		for i := 0; i+1 < len(e.kv); i += 2 {
			if e.kv[i] == "item" {
				if idx, ok := e.kv[i+1].(int); ok {
					seenItems[idx] = struct{}{}
				}
			}
		}
	}
	assert.Lenf(t, seenItems, failingItems,
		"expected one error log per failed item; got logs for items %v (raw=%d entries)", seenItems, len(captured))
}

// TestFanoutEncoderCollectEmptyHostPorts verifies that fanoutEncoder returns
// an error immediately when encoderHostPorts is empty, rather than panicking
// with a division-by-zero on the round-robin index.
func TestFanoutEncoderCollectEmptyHostPorts(t *testing.T) {
	srv := NewProxy(Config{Port: "0"})
	srv.logger = log.Log

	req := userMessageRequest(imageURLItem("https://example.com/img.jpg"))
	_, _, _, err := srv.fanoutEncoderCollect(context.Background(), httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, nil), req, nil, "test-empty-hosts", reqcommon.APITypeChatCompletions)
	assert.Error(t, err, "empty encoderHostPorts must return an error, not panic")
}

// TestHandleECNIXLEmptyEncodeEndPoints verifies that handleECNIXL skips the
// encoder block entirely and calls runPDPipeline directly when encodeEndPoints
// is empty. The prefill request must still reach the P/D connector unmodified
// (no ec_transfer_params), but cache_hit_threshold must be set to 0.
func TestHandleECNIXLEmptyEncodeEndPoints(t *testing.T) {
	decoderBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer decoderBackend.Close()

	decoderURL, err := url.Parse(decoderBackend.URL)
	assert.NoError(t, err)
	srv := NewProxy(Config{Port: "0", DecoderURL: decoderURL})
	srv.logger = log.Log

	var capturedBody []byte
	srv.handlePDConnector = func(_ http.ResponseWriter, r *http.Request, _ string, _ p2pRouting, _ reqcommon.APIType) {
		buf, err := io.ReadAll(r.Body)
		assert.NoError(t, err)
		capturedBody = buf
	}

	reqBody, _ := json.Marshal(userMessageRequest(imageURLItem("https://example.com/img.jpg")))
	httpReq := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, io.NopCloser(bytes.NewReader(reqBody)))
	rw := httptest.NewRecorder()

	srv.handleECNIXL(rw, httpReq, "fake-prefiller:8000", nil, p2pRouting{}, reqcommon.APITypeChatCompletions)

	if !assert.NotNil(t, capturedBody, "handlePDConnector should have been invoked") {
		return
	}
	var parsed map[string]any
	assert.NoError(t, json.Unmarshal(capturedBody, &parsed))
	_, hasEC := parsed[reqcommon.FieldECTransferParams]
	assert.False(t, hasEC, "ec_transfer_params must not be set when no encoders were called")
	threshold, ok := parsed[reqcommon.FieldCacheHitThreshold]
	assert.True(t, ok, "cache_hit_threshold must be set")
	assert.Equal(t, float64(0), threshold)
}

// TestHandleECNIXLTextOnlyRequest verifies the text-only path: when the
// request body has no multimodal items, fanoutEncoderCollect returns total=0
// and the encoder block is skipped. The request still reaches the P/D
// connector with cache_hit_threshold=0 but without ec_transfer_params.
func TestHandleECNIXLTextOnlyRequest(t *testing.T) {
	// Encoder backend should never be called for a text-only request.
	encoderCalled := false
	encoderBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		encoderCalled = true
		w.WriteHeader(http.StatusOK)
	}))
	defer encoderBackend.Close()

	encoderURL, err := url.Parse(encoderBackend.URL)
	assert.NoError(t, err)
	srv := NewProxy(Config{Port: "0", DecoderURL: encoderURL})
	srv.logger = log.Log

	var capturedBody []byte
	srv.handlePDConnector = func(_ http.ResponseWriter, r *http.Request, _ string, _ p2pRouting, _ reqcommon.APIType) {
		buf, err := io.ReadAll(r.Body)
		assert.NoError(t, err)
		capturedBody = buf
	}

	// Text-only message: no image_url / audio_url / video_url items.
	textOnly := map[string]any{
		"model": "test-model",
		"messages": []any{
			map[string]any{"role": "user", "content": "hello world"},
		},
	}
	reqBody, _ := json.Marshal(textOnly)
	httpReq := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, io.NopCloser(bytes.NewReader(reqBody)))
	rw := httptest.NewRecorder()

	srv.handleECNIXL(rw, httpReq, "fake-prefiller:8000", []string{encoderURL.Host}, p2pRouting{}, reqcommon.APITypeChatCompletions)

	assert.False(t, encoderCalled, "encoder backend must not be called for a text-only request")
	if !assert.NotNil(t, capturedBody, "handlePDConnector should have been invoked") {
		return
	}
	var parsed map[string]any
	assert.NoError(t, json.Unmarshal(capturedBody, &parsed))
	_, hasEC := parsed[reqcommon.FieldECTransferParams]
	assert.False(t, hasEC, "ec_transfer_params must not be set for a text-only request")
	threshold, ok := parsed[reqcommon.FieldCacheHitThreshold]
	assert.True(t, ok, "cache_hit_threshold must be set")
	assert.Equal(t, float64(0), threshold)
}

// TestHandleECNIXLDecoderDirect verifies the decoder-direct branch of
// runPDPipeline: when prefillEndPoint is empty, the request bypasses
// handlePDConnector and goes straight to the decoder proxy. handlePDConnector
// must not be called.
func TestHandleECNIXLDecoderDirect(t *testing.T) {
	var decoderBody []byte
	decoderBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		buf, err := io.ReadAll(r.Body)
		if err == nil {
			decoderBody = buf
		}
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"choices":[]}`))
	}))
	defer decoderBackend.Close()

	encoderBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":""}}],"ec_transfer_params":{"hash-0":{"peer_host":"10.0.0.1"}}}`))
	}))
	defer encoderBackend.Close()

	decoderURL, err := url.Parse(decoderBackend.URL)
	assert.NoError(t, err)
	encoderURL, err := url.Parse(encoderBackend.URL)
	assert.NoError(t, err)

	srv := NewProxy(Config{Port: "0", DecoderURL: decoderURL})
	srv.logger = log.Log
	srv.decoderProxy = httputil.NewSingleHostReverseProxy(decoderURL)

	pdConnectorCalled := false
	srv.handlePDConnector = func(_ http.ResponseWriter, _ *http.Request, _ string, _ p2pRouting, _ reqcommon.APIType) {
		pdConnectorCalled = true
	}

	reqBody, _ := json.Marshal(userMessageRequest(imageURLItem("https://example.com/img.jpg")))
	httpReq := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, io.NopCloser(bytes.NewReader(reqBody)))
	rw := httptest.NewRecorder()

	// Empty prefillEndPoint triggers the decoder-direct branch.
	srv.handleECNIXL(rw, httpReq, "", []string{encoderURL.Host}, p2pRouting{}, reqcommon.APITypeChatCompletions)

	assert.False(t, pdConnectorCalled, "handlePDConnector must not be called when prefillEndPoint is empty")
	if !assert.NotNil(t, decoderBody, "decoder backend should have received the request") {
		return
	}
	var parsed map[string]any
	assert.NoError(t, json.Unmarshal(decoderBody, &parsed))
	_, hasEC := parsed[reqcommon.FieldECTransferParams]
	assert.True(t, hasEC, "decoder-direct request should carry ec_transfer_params from encoder")
	threshold, ok := parsed[reqcommon.FieldCacheHitThreshold]
	assert.True(t, ok, "cache_hit_threshold must be set")
	assert.Equal(t, float64(0), threshold)
}

// The direct encoder-to-decoder branch is a decoder-only forward too, so a
// caller's do_remote_prefill must not reach the decoder from it either.
func TestHandleECNIXLDecoderDirectDropsCallerPDFlags(t *testing.T) {
	var decoderBody []byte
	decoderBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		decoderBody, _ = io.ReadAll(r.Body)
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"choices":[]}`))
	}))
	defer decoderBackend.Close()
	encoderBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":""}}],"ec_transfer_params":{"hash-0":{"peer_host":"10.0.0.1"}}}`))
	}))
	defer encoderBackend.Close()
	decoderURL, err := url.Parse(decoderBackend.URL)
	assert.NoError(t, err)
	encoderURL, err := url.Parse(encoderBackend.URL)
	assert.NoError(t, err)

	srv := NewProxy(Config{Port: "0", DecoderURL: decoderURL})
	srv.logger = log.Log
	srv.decoderProxy = httputil.NewSingleHostReverseProxy(decoderURL)

	request := userMessageRequest(imageURLItem("https://example.com/img.jpg"))
	request[reqcommon.FieldKVTransferParams] = map[string]any{reqcommon.FieldDoRemotePrefill: true}
	request[reqcommon.FieldBootstrapHost] = "10.0.0.66"
	reqBody, _ := json.Marshal(request)
	httpReq := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, io.NopCloser(bytes.NewReader(reqBody)))

	srv.handleECNIXL(httptest.NewRecorder(), httpReq, "", []string{encoderURL.Host}, p2pRouting{}, reqcommon.APITypeChatCompletions)

	var parsed map[string]any
	if !assert.NoError(t, json.Unmarshal(decoderBody, &parsed)) {
		return
	}
	assert.NotContains(t, parsed, reqcommon.FieldKVTransferParams)
	assert.NotContains(t, parsed, reqcommon.FieldBootstrapHost)
}

// TestECEPDDecodeBody verifies where ec_transfer_params lands once the real
// NIXLv2 connector runs behind handleECNIXL: the prefill stage consumes the
// encoder cache, so it keeps the field; decode behind a prefiller has no
// ECConnector and must not receive it; the direct encoder-to-decoder branch
// has no prefiller, so decode is the consumer and keeps it.
func TestECEPDDecodeBody(t *testing.T) {
	tests := []struct {
		name            string
		prefillEndpoint bool
		mutate          func(cfg *Config, decodeURL *url.URL)
		wantPrefillEC   bool
		wantDecodeEC    bool
	}{
		{
			name:            "nixlv2 serial",
			prefillEndpoint: true,
			wantPrefillEC:   true,
			wantDecodeEC:    false,
		},
		{
			name:            "nixlv2 parallel write",
			prefillEndpoint: true,
			mutate: func(cfg *Config, decodeURL *url.URL) {
				cfg.MoRIIOWriteMode = true
				cfg.MoRIIOParallelDispatch = true
				cfg.MoRIIODecodePodIP = decodeURL.Hostname()
				cfg.MoRIIODecodeNotifyPort = 61005
				cfg.MoRIIODecodeHandshakePort = 6301
				cfg.MoRIIOPrefillNotifyPort = 61006
				cfg.MoRIIOPrefillHandshakePort = 6302
				cfg.MoRIIOTPSize = 1
				cfg.MoRIIODPSize = 1
			},
			wantPrefillEC: true,
			wantDecodeEC:  false,
		},
		{
			name:            "direct encoder to decoder",
			prefillEndpoint: false,
			wantDecodeEC:    true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			prefillBodies := make(chan []byte, 4)
			decodeBodies := make(chan []byte, 4)
			prefillIDs := make(chan []string, 4)
			decodeIDs := make(chan []string, 4)
			encoderIDs := make(chan string, 4)

			recorder := func(out chan<- []byte, ids chan<- []string, resp string) http.HandlerFunc {
				return func(w http.ResponseWriter, r *http.Request) {
					ids <- r.Header.Values(reqcommon.RequestIDHeaderKey)
					buf, _ := io.ReadAll(r.Body)
					out <- buf
					w.Header().Set("Content-Type", "application/json")
					w.WriteHeader(http.StatusOK)
					_, _ = w.Write([]byte(resp))
				}
			}

			encoderBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				encoderIDs <- r.Header.Get(reqcommon.RequestIDHeaderKey)
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte(`{"choices":[{"message":{"content":""}}],"ec_transfer_params":{"hash-0":{"peer_host":"10.0.0.1"}}}`))
			}))
			defer encoderBackend.Close()
			prefillBackend := httptest.NewServer(recorder(prefillBodies, prefillIDs,
				`{"choices":[],"kv_transfer_params":{"do_remote_prefill":true}}`))
			defer prefillBackend.Close()
			decodeBackend := httptest.NewServer(recorder(decodeBodies, decodeIDs, `{"choices":[]}`))
			defer decodeBackend.Close()

			encoderURL, err := url.Parse(encoderBackend.URL)
			assert.NoError(t, err)
			decodeURL, err := url.Parse(decodeBackend.URL)
			assert.NoError(t, err)

			cfg := Config{Port: "0", DecoderURL: decodeURL}
			if tc.mutate != nil {
				tc.mutate(&cfg, decodeURL)
			}
			srv := NewProxy(cfg)
			srv.logger = log.Log
			srv.decoderProxy = httputil.NewSingleHostReverseProxy(decodeURL)

			prefillHost := ""
			if tc.prefillEndpoint {
				prefillHost = prefillBackend.Listener.Addr().String()
			}

			reqBody, _ := json.Marshal(userMessageRequest(imageURLItem("https://example.com/img.jpg")))
			httpReq := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, io.NopCloser(bytes.NewReader(reqBody)))
			httpReq.Header.Set(reqcommon.RequestIDHeaderKey, testInboundRequestID)
			rw := httptest.NewRecorder()

			srv.handleECNIXL(rw, httpReq, prefillHost, []string{encoderURL.Host}, p2pRouting{}, reqcommon.APITypeChatCompletions)

			assertEC := func(stage string, bodies <-chan []byte, want bool) {
				t.Helper()
				var raw []byte
				select {
				case raw = <-bodies:
				case <-time.After(5 * time.Second):
					t.Fatalf("%s backend received no request", stage)
				}
				var parsed map[string]any
				assert.NoError(t, json.Unmarshal(raw, &parsed))
				ec, has := parsed[reqcommon.FieldECTransferParams]
				assert.Equalf(t, want, has, "%s body ec_transfer_params presence", stage)
				if want {
					assert.Contains(t, ec, "hash-0")
				}
			}
			if tc.prefillEndpoint {
				assertEC("prefill", prefillBodies, tc.wantPrefillEC)
			}
			assertEC("decode", decodeBodies, tc.wantDecodeEC)

			// The inbound x-request-id is the sidecar's ID on every stage. Encoder
			// sub-requests add "-enc-N", and each engine request carries it once.
			assert.Equal(t, testInboundRequestID+"-enc-0", <-encoderIDs, "encoder x-request-id")
			if tc.prefillEndpoint {
				assert.Equal(t, []string{testInboundRequestID}, <-prefillIDs, "prefill x-request-id values")
			}
			assert.Equal(t, []string{testInboundRequestID}, <-decodeIDs, "decode x-request-id values")
		})
	}
}

// runECNIXLMetadataOnly runs handleECNIXL with --ec-nixl-metadata-only against
// a fake encoder and returns the parts the encoder saw, by media URL, and the
// body handed to the P/D connector. respond returns the ec_transfer_params JSON
// for an encoder request's part.
func runECNIXLMetadataOnly(t *testing.T, path string, apiType reqcommon.APIType, body string, respond func(part map[string]any) string) (map[string]map[string]any, map[string]any) {
	t.Helper()
	var mu sync.Mutex
	encoded := make(map[string]map[string]any)
	encoder := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req map[string]any
		assert.NoError(t, json.NewDecoder(r.Body).Decode(&req))
		part := primedPart(t, req, apiType)
		mu.Lock()
		encoded[reqcommon.MediaPartURL(part)] = part
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":""}}],"ec_transfer_params":` + respond(part) + `}`))
	}))
	t.Cleanup(encoder.Close)
	encoderURL, err := url.Parse(encoder.URL)
	require.NoError(t, err)

	srv := NewProxy(Config{Port: "0", DecoderURL: encoderURL, ECConnector: constants.ECConnectorNIXL, ECNIXLMetadataOnly: true})
	srv.logger = log.Log
	var prefillBody map[string]any
	srv.handlePDConnector = func(_ http.ResponseWriter, r *http.Request, _ string, _ p2pRouting, _ reqcommon.APIType) {
		assert.NoError(t, json.NewDecoder(r.Body).Decode(&prefillBody))
	}
	req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
	rec := httptest.NewRecorder()
	srv.handleECNIXL(rec, req, "prefiller:8000", []string{encoderURL.Host}, p2pRouting{}, apiType)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	require.NotNil(t, prefillBody)
	return encoded, prefillBody
}

func TestHandleECNIXLMetadataOnly(t *testing.T) {
	const img, img2 = "data:image/png;base64,YQ==", "data:image/png;base64,Yg=="
	const audio, video = "data:audio/wav;base64,YQ==", "data:video/mp4;base64,YQ=="
	const remote = "https://example.com/camera.jpg"
	const metadata = `"metadata":{"image_grid_thw":[[1,4,6]]}`
	const published = `"peer_host":"10.0.0.1","peer_port":5500`
	withUUID := func(part map[string]any) map[string]any {
		out := maps.Clone(part)
		out[reqcommon.FieldUUID] = ecContentUUID(part)
		return out
	}
	embeds := func(uuid string) map[string]any {
		return map[string]any{
			"type":         "image_embeds",
			"image_embeds": map[string]any{"image_grid_thw": []any{float64(1), float64(4), float64(6)}},
			"uuid":         uuid,
		}
	}
	videoItem := map[string]any{"type": "video_url", "video_url": map[string]any{"url": video}}

	tests := []struct {
		name    string
		content string
		// respond returns the encoder's ec_transfer_params for the part with url.
		respond     func(url, uuid string) string
		wantContent []any
	}{
		{
			// The engine folds processing options into the hash, so it reports
			// a key other than the uuid it was sent.
			name: "published_media_is_replaced",
			content: `{"type":"text","text":"compare"},{"type":"image_url","image_url":{"url":"` + img + `"}},` +
				`{"type":"image_url","image_url":{"url":"` + img2 + `"},"uuid":"client-uuid"}`,
			respond: func(_, uuid string) string {
				return `{"engine-` + uuid + `":{` + metadata + `,` + published + `}}`
			},
			wantContent: []any{
				map[string]any{"type": "text", "text": "compare"},
				embeds(ecContentUUID(imageURLItem(img))),
				embeds("client-uuid"),
			},
		},
		{
			// vLLM rejects a request with both raw images and image_embeds parts.
			name:    "one_unavailable_embedding_keeps_all_images",
			content: `{"type":"image_url","image_url":{"url":"` + img + `"}},{"type":"image_url","image_url":{"url":"` + img2 + `"}}`,
			respond: func(url, uuid string) string {
				if url == img {
					return `{"` + uuid + `":{"metadata":{},"unavailable":true}}`
				}
				return `{"` + uuid + `":{` + metadata + `,` + published + `}}`
			},
			wantContent: []any{withUUID(imageURLItem(img)), withUUID(imageURLItem(img2))},
		},
		{
			name:        "embedding_without_metadata_keeps_media_with_uuid",
			content:     `{"type":"image_url","image_url":{"url":"` + img + `"}}`,
			respond:     func(_, uuid string) string { return `{"` + uuid + `":{"metadata":{},` + published + `}}` },
			wantContent: []any{withUUID(imageURLItem(img))},
		},
		{
			// What a remote URL serves can change, so both sides hash the content.
			name:    "remote_url_keeps_all_images",
			content: `{"type":"image_url","image_url":{"url":"` + remote + `"}},{"type":"image_url","image_url":{"url":"` + img + `"}}`,
			respond: func(url, uuid string) string {
				if url == remote {
					return `{"content-hash":{` + metadata + `,` + published + `}}`
				}
				return `{"` + uuid + `":{` + metadata + `,` + published + `}}`
			},
			wantContent: []any{imageURLItem(remote), withUUID(imageURLItem(img))},
		},
		{
			name:    "remote_url_with_client_uuid_is_replaced",
			content: `{"type":"image_url","image_url":{"url":"` + remote + `"},"uuid":"client-uuid"}`,
			respond: func(_, uuid string) string {
				return `{"` + uuid + `":{` + metadata + `,` + published + `}}`
			},
			wantContent: []any{embeds("client-uuid")},
		},
		{
			name:    "a_kept_video_leaves_images_replaced",
			content: `{"type":"image_url","image_url":{"url":"` + img + `"}},{"type":"video_url","video_url":{"url":"` + video + `"}}`,
			respond: func(url, uuid string) string {
				if url == video {
					return `{"` + uuid + `":{"metadata":{},` + published + `}}`
				}
				return `{"` + uuid + `":{` + metadata + `,` + published + `}}`
			},
			wantContent: []any{embeds(ecContentUUID(imageURLItem(img))), withUUID(videoItem)},
		},
		{
			name:    "audio_and_a_missing_item_keep_all_media",
			content: `{"type":"image_url","image_url":{"url":"` + img + `"}},{"type":"audio_url","audio_url":{"url":"` + audio + `"}}`,
			respond: func(url, uuid string) string {
				if url == audio {
					return `{"` + uuid + `":{"metadata":{},` + published + `}}`
				}
				return `{"` + uuid + `":{` + metadata + `,` + published + `}}`
			},
			wantContent: []any{withUUID(imageURLItem(img)), withUUID(audioURLItem(audio))},
		},
		{
			name:    "video_with_an_audio_track_keeps_all_media",
			content: `{"type":"image_url","image_url":{"url":"` + img + `"}},{"type":"video_url","video_url":{"url":"` + video + `"}}`,
			respond: func(url, uuid string) string {
				if url == video {
					return `{"` + uuid + `":{"metadata":{"video_grid_thw":[[2,4,6]]},` + published + `},"a":{"metadata":{"audio_num_tokens":[5]},` + published + `}}`
				}
				return `{"` + uuid + `":{` + metadata + `,` + published + `}}`
			},
			wantContent: []any{withUUID(imageURLItem(img)), withUUID(videoItem)},
		},
		{
			name:    "remote_video_with_an_audio_track_keeps_all_media",
			content: `{"type":"image_url","image_url":{"url":"` + img + `"}},{"type":"video_url","video_url":{"url":"` + remote + `"}}`,
			respond: func(url, uuid string) string {
				if url == remote {
					return `{"v":{"metadata":{"video_grid_thw":[[2,4,6]]},` + published + `},"a":{"metadata":{"audio_num_tokens":[5]},` + published + `}}`
				}
				return `{"` + uuid + `":{` + metadata + `,` + published + `}}`
			},
			wantContent: []any{withUUID(imageURLItem(img)), videoURLItem(remote)},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			reported := make(map[string]any)
			var mu sync.Mutex
			encoded, prefillBody := runECNIXLMetadataOnly(t, reqcommon.PathChatCompletions, reqcommon.APITypeChatCompletions,
				`{"model":"m","messages":[{"role":"user","content":[`+tt.content+`]}]}`,
				func(part map[string]any) string {
					uuid, _ := part[reqcommon.FieldUUID].(string)
					if reqcommon.MediaPartURL(part) != remote {
						assert.NotEmpty(t, uuid, "the encoder keys the item by the uuid")
					}
					params := tt.respond(reqcommon.MediaPartURL(part), uuid)
					mu.Lock()
					defer mu.Unlock()
					assert.NoError(t, json.Unmarshal([]byte(params), &reported))
					return params
				})
			assert.Equal(t, tt.wantContent, prefillContent(t, prefillBody))
			assert.Equal(t, reported, prefillBody[reqcommon.FieldECTransferParams], "every descriptor is forwarded")
			assert.NotEmpty(t, encoded)
		})
	}
}

// TestHandleECNIXLMetadataOnlyResponses pins that a Responses request keeps its
// media: no uuid is sent to the encoder, so both sides hash the content.
func TestHandleECNIXLMetadataOnlyResponses(t *testing.T) {
	const img = "https://example.com/a.jpg"
	encoded, prefillBody := runECNIXLMetadataOnly(t, reqcommon.PathResponses, reqcommon.APITypeResponses,
		`{"model":"m","input":[{"role":"user","content":[{"type":"input_image","image_url":"`+img+`"}]}]}`,
		func(_ map[string]any) string {
			return `{"content-hash":{"metadata":{"image_grid_thw":[[1,4,6]]},"peer_host":"10.0.0.1"}}`
		})
	assert.NotContains(t, encoded[img], reqcommon.FieldUUID)
	input := prefillBody[reqcommon.FieldInput].([]any)
	assert.Equal(t, []any{inputImageItem(img)}, input[0].(map[string]any)[reqcommon.FieldContent])
}

// TestRewriteECNIXLMessagesRepeatedImage pins that the merged descriptor
// decides: for a repeated image the entry of an encoder that could not publish
// it can take the place of a usable one.
func TestRewriteECNIXLMessagesRepeatedImage(t *testing.T) {
	const img = "https://example.com/a.jpg"
	body := userMessageRequest(imageURLItem(img), imageURLItem(img))
	metadata := map[string]any{"image_grid_thw": []any{[]any{1, 4, 6}}}
	items := []ecNIXLItem{
		{partType: "image_url", uuid: "u", mmHash: "u", metadata: metadata},
		{partType: "image_url", uuid: "u", mmHash: "u"},
	}
	rewritten, err := rewriteECNIXLMessages(body, map[string]any{"u": map[string]any{"unavailable": true}}, items)
	require.NoError(t, err)
	assert.Zero(t, rewritten)
	b, err := json.Marshal(body)
	require.NoError(t, err)
	var got map[string]any
	require.NoError(t, json.Unmarshal(b, &got))
	raw := imageURLItem(img)
	raw[reqcommon.FieldUUID] = "u"
	assert.Equal(t, []any{raw, raw}, prefillContent(t, got))
}

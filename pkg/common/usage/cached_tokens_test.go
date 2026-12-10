/*
Copyright 2025 The llm-d Authors.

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

package usage

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

type readerFromResponseWriter struct {
	header http.Header
	body   bytes.Buffer
	status int
}

func (w *readerFromResponseWriter) Header() http.Header {
	if w.header == nil {
		w.header = http.Header{}
	}
	return w.header
}

func (w *readerFromResponseWriter) Write(body []byte) (int, error) {
	return w.body.Write(body)
}

func (w *readerFromResponseWriter) WriteHeader(statusCode int) {
	w.status = statusCode
}

func (w *readerFromResponseWriter) ReadFrom(src io.Reader) (int64, error) {
	return io.Copy(&w.body, src)
}

// cachedTokensOf reads usage.prompt_tokens_details.cached_tokens out of a JSON
// document, failing the test if any level is missing.
func cachedTokensOf(t *testing.T, body []byte) int {
	t.Helper()
	var document map[string]any
	if err := json.Unmarshal(body, &document); err != nil {
		t.Fatalf("unmarshal %s: %v", body, err)
	}
	cachedTokens, ok := CachedTokens(document[reqcommon.FieldUsage])
	if !ok {
		t.Fatalf("no cached tokens in %s", body)
	}
	return cachedTokens
}

func TestReplaceCachedTokens(t *testing.T) {
	tests := []struct {
		name string
		body string
		want string
	}{
		{
			name: "json usage",
			body: `{"usage":{"prompt_tokens":64,"prompt_tokens_details":{"cached_tokens":49}}}`,
			want: `{"usage":{"prompt_tokens":64,"prompt_tokens_details":{"cached_tokens":7}}}`,
		},
		{
			name: "json usage details without cached tokens",
			body: `{"usage":{"prompt_tokens":64,"prompt_tokens_details":{}}}`,
			want: `{"usage":{"prompt_tokens":64,"prompt_tokens_details":{"cached_tokens":7}}}`,
		},
		{
			name: "json usage without details",
			body: `{"usage":{"prompt_tokens":64}}`,
			want: `{"usage":{"prompt_tokens":64,"prompt_tokens_details":{"cached_tokens":7}}}`,
		},
		{
			// Only usage is decoded: key order and number formatting elsewhere
			// stay as the worker wrote them.
			name: "json values outside usage",
			body: `{"choices":[{"message":{"role":"assistant","content":"hi"},"index":0,"logprobs":{"content":[{"token":"hi","logprob":0.0}]}}],"usage":{"prompt_tokens":64,"prompt_tokens_details":{"cached_tokens":49}}}`,
			want: `{"choices":[{"message":{"role":"assistant","content":"hi"},"index":0,"logprobs":{"content":[{"token":"hi","logprob":0.0}]}}],"usage":{"prompt_tokens":64,"prompt_tokens_details":{"cached_tokens":7}}}`,
		},
		{
			// Responses reports input_tokens_details; the prompt_tokens_details
			// the other routes use must not be added alongside it.
			name: "responses usage",
			body: `{"usage":{"input_tokens":64,"input_tokens_details":{"cached_tokens":500},"total_tokens":68}}`,
			want: `{"usage":{"input_tokens":64,"input_tokens_details":{"cached_tokens":7},"total_tokens":68}}`,
		},
		{
			// The Messages API carries its own cache counts and defines neither
			// details object, so the block is left as it came.
			name: "messages usage",
			body: `{"usage":{"cache_read_input_tokens":500,"input_tokens":64,"output_tokens":4}}`,
			want: `{"usage":{"cache_read_input_tokens":500,"input_tokens":64,"output_tokens":4}}`,
		},
		{
			// A Messages block without the cache fields still follows the
			// Messages schema: it never reports total_tokens, so no details
			// object is added to it.
			name: "messages usage without cache counts",
			body: `{"usage":{"input_tokens":64,"output_tokens":4}}`,
			want: `{"usage":{"input_tokens":64,"output_tokens":4}}`,
		},
		{
			name: "messages usage with cache creation",
			body: `{"usage":{"input_tokens":64,"cache_creation_input_tokens":4608,"output_tokens":4}}`,
			want: `{"usage":{"input_tokens":64,"cache_creation_input_tokens":4608,"output_tokens":4}}`,
		},
		{
			name: "streamed usage frame",
			body: "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":64,\"prompt_tokens_details\":{\"cached_tokens\":49}}}\n\ndata: [DONE]\n",
			want: "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":64,\"prompt_tokens_details\":{\"cached_tokens\":7}}}\n\ndata: [DONE]\n",
		},
		{
			name: "streamed usage frame without cached tokens",
			body: "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":64,\"prompt_tokens_details\":{}}}\n\ndata: [DONE]\n",
			want: "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":64,\"prompt_tokens_details\":{\"cached_tokens\":7}}}\n\ndata: [DONE]\n",
		},
		{
			name: "streamed responses completed event",
			body: "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":64,\"input_tokens_details\":{\"cached_tokens\":500},\"total_tokens\":68}}}\n\n",
			want: "event: response.completed\ndata: {\"response\":{\"usage\":{\"input_tokens\":64,\"input_tokens_details\":{\"cached_tokens\":7},\"total_tokens\":68}},\"type\":\"response.completed\"}\n\n",
		},
		{
			name: "streamed responses incomplete event",
			body: "data: {\"type\":\"response.incomplete\",\"response\":{\"usage\":{\"input_tokens\":64,\"input_tokens_details\":{\"cached_tokens\":500}}}}\n\n",
			want: "data: {\"response\":{\"usage\":{\"input_tokens\":64,\"input_tokens_details\":{\"cached_tokens\":7}}},\"type\":\"response.incomplete\"}\n\n",
		},
		{
			// Responses events before the terminal one carry no usage.
			name: "streamed responses event without usage",
			body: "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"usage\":null}}\n\n",
			want: "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"usage\":null}}\n\n",
		},
		{
			name: "non-JSON streamed data lines",
			body: "event: ping\ndata: not-json\n\ndata: [DONE]\n",
			want: "event: ping\ndata: not-json\n\ndata: [DONE]\n",
		},
		{
			// The common streamed frame: the guard skips it before any unmarshalling.
			name: "streamed content frame without usage",
			body: `data: {"choices":[{"delta":{"content":" the"}}]}` + "\n\ndata: [DONE]\n",
			want: `data: {"choices":[{"delta":{"content":" the"}}]}` + "\n\ndata: [DONE]\n",
		},
		{
			// JSON escapes any quote inside a string, so free text only produces
			// the `"usage"` byte sequence when a whole string value is the word
			// itself, which is what a model streaming that word one token at a
			// time sends. The guard matches and the parse does run; the frame must
			// still come back byte-for-byte unchanged.
			name: "streamed content frame past the usage guard",
			body: `data: {"choices":[{"delta":{"content":"usage"}}]}` + "\n",
			want: `data: {"choices":[{"delta":{"content":"usage"}}]}` + "\n",
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if got := string(replaceCachedTokens([]byte(test.body), 7)); got != test.want {
				t.Errorf("replaceCachedTokens() = %s, want %s", got, test.want)
			}
		})
	}
}

// The guard is what keeps the per-frame cost off content frames, so assert that
// the two frames above sit on the sides of it the comments claim.
func TestUsageKeyGuard(t *testing.T) {
	contentFrame := []byte(`data: {"choices":[{"delta":{"content":" the"}}]}` + "\n")
	if bytes.Contains(contentFrame, usageKey) {
		t.Errorf("content frame must not match the usage guard: %s", contentFrame)
	}

	wordFrame := []byte(`data: {"choices":[{"delta":{"content":"usage"}}]}` + "\n")
	if !bytes.Contains(wordFrame, usageKey) {
		t.Errorf("frame streaming the word itself must match the usage guard: %s", wordFrame)
	}
	payload := bytes.TrimPrefix(bytes.TrimRight(wordFrame, "\n"), []byte(reqcommon.SSEDataPrefix))
	if !json.Valid(payload) {
		t.Errorf("frame payload must be valid JSON for the parse to run: %s", payload)
	}
}

func TestCachedTokens(t *testing.T) {
	tests := []struct {
		name   string
		block  any
		want   int
		wantOK bool
	}{
		{
			name:  "absent usage block",
			block: nil,
		},
		{
			name:  "usage without prompt token details",
			block: map[string]any{"prompt_tokens": float64(64)},
		},
		{
			name:  "null prompt token details",
			block: map[string]any{"prompt_tokens": float64(64), "prompt_tokens_details": nil},
		},
		{
			name:   "explicit zero",
			block:  map[string]any{"prompt_tokens_details": map[string]any{"cached_tokens": float64(0)}},
			wantOK: true,
		},
		{
			name:   "cached tokens",
			block:  map[string]any{"prompt_tokens_details": map[string]any{"cached_tokens": float64(49)}},
			want:   49,
			wantOK: true,
		},
		{
			name:   "responses cached tokens",
			block:  map[string]any{"input_tokens_details": map[string]any{"cached_tokens": float64(49)}},
			want:   49,
			wantOK: true,
		},
		{
			name:   "both details objects",
			block:  map[string]any{"input_tokens_details": map[string]any{"cached_tokens": float64(49)}, "prompt_tokens_details": map[string]any{"cached_tokens": float64(7)}},
			want:   49,
			wantOK: true,
		},
		{
			name:  "messages cache counts",
			block: map[string]any{"cache_read_input_tokens": float64(49), "input_tokens": float64(64)},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			got, ok := CachedTokens(test.block)
			if ok != test.wantOK || got != test.want {
				t.Errorf("CachedTokens() = (%d, %t), want (%d, %t)", got, ok, test.want, test.wantOK)
			}
		})
	}
}

// A prefiller response carries cached tokens under its usage field; the sidecar
// and the coordinator both read it from there.
func TestCachedTokens_PrefillerResponseWithoutUsage(t *testing.T) {
	response := map[string]any{
		reqcommon.FieldKVTransferParams: map[string]any{
			reqcommon.FieldRemoteBlockIDs: []any{float64(1), float64(2), float64(3)},
		},
	}
	if _, ok := CachedTokens(response[reqcommon.FieldUsage]); ok {
		t.Error("CachedTokens() reported a count for a response without usage")
	}
}

func TestResponseWriter_BuffersJSONSplitAcrossWrites(t *testing.T) {
	recorder := httptest.NewRecorder()
	recorder.Header().Set("Content-Type", reqcommon.ContentTypeJSON)
	writer, finalize := NewCachedTokensResponseWriter(recorder, 7, false)

	writeChunk(t, writer, `{"usage":{"prompt_tokens":64,`)
	if recorder.Body.Len() != 0 {
		t.Fatalf("partial JSON was forwarded: %s", recorder.Body.String())
	}

	writeChunk(t, writer, `"prompt_tokens_details":{"cached_tokens":49}}}`)
	if err := finalize(); err != nil {
		t.Fatal(err)
	}

	want := `{"usage":{"prompt_tokens":64,"prompt_tokens_details":{"cached_tokens":7}}}`
	if got := recorder.Body.String(); got != want {
		t.Errorf("body = %s, want %s", got, want)
	}
}

func TestResponseWriter_FlushesIncompleteJSONUnchanged(t *testing.T) {
	recorder := httptest.NewRecorder()
	writer, finalize := NewCachedTokensResponseWriter(recorder, 7, false)

	const body = `{"usage":`
	writeChunk(t, writer, body)
	if recorder.Body.Len() != 0 {
		t.Fatalf("partial JSON was forwarded: %s", recorder.Body.String())
	}
	if err := finalize(); err != nil {
		t.Fatal(err)
	}

	if got := recorder.Body.String(); got != body {
		t.Errorf("body = %s, want %s", got, body)
	}
}

// The request's own stream flag decides the rewrite mode: the upstream content
// type is not known when the writer is built.
func TestResponseWriter_UsesTheRequestModeNotTheContentType(t *testing.T) {
	recorder := httptest.NewRecorder()
	recorder.Header().Set("Content-Type", "text/event-stream")
	writer, finalize := NewCachedTokensResponseWriter(recorder, 7, false)

	writeChunk(t, writer, `{"usage":{"prompt_tokens_details":{"cached_tokens":49}}}`)
	if err := finalize(); err != nil {
		t.Fatal(err)
	}

	want := `{"usage":{"prompt_tokens_details":{"cached_tokens":7}}}`
	if got := recorder.Body.String(); got != want {
		t.Errorf("body = %s, want %s", got, want)
	}
}

func TestResponseWriter_BuffersStreamedFramesSplitAcrossWrites(t *testing.T) {
	tests := []struct {
		name   string
		chunks []string
	}{
		{
			name:   "split before the data prefix",
			chunks: []string{"da", "ta: {\"choices\":[],\"usage\":{\"prompt_tokens\":64,\"prompt_tokens_details\":{\"cached_tokens\":49}}}\n\ndata: [DONE]\n"},
		},
		{
			name:   "split inside the JSON payload",
			chunks: []string{`data: {"choices":[],"usage":{"prompt_tokens":64,`, `"prompt_tokens_details":{"cached_tokens":49}}}` + "\n\n"},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			recorder := httptest.NewRecorder()
			recorder.Header().Set("Content-Type", "text/event-stream")
			writer, finalize := NewCachedTokensResponseWriter(recorder, 7, true)

			writeChunk(t, writer, test.chunks[0])
			if recorder.Body.Len() != 0 {
				t.Fatalf("partial frame was forwarded: %s", recorder.Body.String())
			}
			for _, chunk := range test.chunks[1:] {
				writeChunk(t, writer, chunk)
			}
			if err := finalize(); err != nil {
				t.Fatal(err)
			}

			if got := cachedTokensOf(t, framePayload(t, recorder.Body.String())); got != 7 {
				t.Errorf("cached_tokens = %d, want 7", got)
			}
		})
	}
}

// EOF without a final newline is malformed SSE; the frame is still rewritten
// rather than dropped.
func TestResponseWriter_FinalizesStreamedFrameWithoutTrailingNewline(t *testing.T) {
	recorder := httptest.NewRecorder()
	recorder.Header().Set("Content-Type", "text/event-stream")
	writer, finalize := NewCachedTokensResponseWriter(recorder, 7, true)

	writeChunk(t, writer, `data: {"choices":[],"usage":{"prompt_tokens":64,"prompt_tokens_details":{"cached_tokens":49}}}`)
	if recorder.Body.Len() != 0 {
		t.Fatalf("frame without a newline was forwarded before the flush: %s", recorder.Body.String())
	}
	if err := finalize(); err != nil {
		t.Fatal(err)
	}

	if got := cachedTokensOf(t, framePayload(t, recorder.Body.String())); got != 7 {
		t.Errorf("cached_tokens = %d, want 7", got)
	}
}

// A ResponseWriter that implements io.ReaderFrom keeps it through the wrap, and
// the rewrite still applies: ReadFrom would otherwise bypass Write.
func TestResponseWriter_PreservesReaderFrom(t *testing.T) {
	tests := []struct {
		name      string
		streaming bool
		body      string
	}{
		{
			name: "non-streaming JSON",
			body: `{"usage":{"prompt_tokens":64,"prompt_tokens_details":{"cached_tokens":49}}}`,
		},
		{
			name:      "streamed frames",
			streaming: true,
			body:      "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":64,\"prompt_tokens_details\":{\"cached_tokens\":49}}}\n\ndata: [DONE]\n",
		},
		{
			name:      "streamed frame without a trailing newline",
			streaming: true,
			body:      "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":64,\"prompt_tokens_details\":{\"cached_tokens\":49}}}",
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			base := &readerFromResponseWriter{}
			writer, _ := NewCachedTokensResponseWriter(base, 7, test.streaming)
			readerFrom, ok := writer.(io.ReaderFrom)
			if !ok {
				t.Fatal("wrapped writer dropped io.ReaderFrom")
			}

			n, err := readerFrom.ReadFrom(strings.NewReader(test.body))
			if err != nil {
				t.Fatal(err)
			}
			if n != int64(len(test.body)) {
				t.Errorf("ReadFrom() = %d, want %d", n, len(test.body))
			}

			written := base.body.String()
			payload := []byte(written)
			if test.streaming {
				if strings.Contains(test.body, reqcommon.SSEDoneMarker) && !strings.Contains(written, reqcommon.SSEDoneMarker) {
					t.Errorf("body dropped the done marker: %s", written)
				}
				payload = framePayload(t, written)
			}
			if got := cachedTokensOf(t, payload); got != 7 {
				t.Errorf("cached_tokens = %d, want 7", got)
			}
		})
	}
}

// A passthrough writer has already forwarded an unterminated last line when
// the flush runs, so the flush may only observe it: writing it again would
// send the client the line twice, and skipping the observer would lose a
// usage block that arrived without a trailing newline.
func TestResponseWriter_PassthroughFlushObservesUnterminatedTailOnce(t *testing.T) {
	tests := []struct {
		name      string
		tail      string
		wantSeen  int
		wantCount float64
	}{
		{name: "usage frame", tail: `data: {"choices":[],"usage":{"prompt_tokens":64}}`, wantSeen: 1, wantCount: 64},
		{name: "done marker", tail: `data: [DONE]`, wantSeen: 0},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			recorder := httptest.NewRecorder()
			var seen []map[string]any
			writer, finalize := NewResponseWriter(recorder, Options{OnUsage: func(block map[string]any) {
				seen = append(seen, block)
			}}, true)

			body := "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n" + test.tail
			writeChunk(t, writer, body)
			if err := finalize(); err != nil {
				t.Fatal(err)
			}

			if got := recorder.Body.String(); got != body {
				t.Fatalf("passthrough body changed or duplicated the tail:\n got %q\nwant %q", got, body)
			}
			if len(seen) != test.wantSeen {
				t.Fatalf("observer saw %d usage blocks, want %d", len(seen), test.wantSeen)
			}
			if test.wantSeen == 1 && seen[0][reqcommon.FieldPromptTokens] != test.wantCount {
				t.Fatalf("observed prompt_tokens = %v, want %v", seen[0][reqcommon.FieldPromptTokens], test.wantCount)
			}
		})
	}
}

func writeChunk(t *testing.T, w http.ResponseWriter, chunk string) {
	t.Helper()
	n, err := w.Write([]byte(chunk))
	if err != nil {
		t.Fatal(err)
	}
	// The caller counts the bytes it handed over, not the rewritten length.
	if n != len(chunk) {
		t.Fatalf("Write() = %d, want %d", n, len(chunk))
	}
}

// framePayload returns the JSON of the first SSE data frame in body.
func framePayload(t *testing.T, body string) []byte {
	t.Helper()
	for line := range strings.SplitSeq(body, "\n") {
		data, ok := strings.CutPrefix(line, reqcommon.SSEDataPrefix)
		if ok && strings.TrimSpace(data) != reqcommon.SSEDoneMarker {
			return []byte(data)
		}
	}
	t.Fatalf("no data frame in %s", body)
	return nil
}

// Streamed responses send one SSE frame per token and only the final frame carries
// usage, so these two benchmarks bracket the per-frame cost of the rewrite.
var (
	benchContentFrame = []byte(`data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","created":1730000000,"model":"meta-llama/Llama-3.1-8B-Instruct","choices":[{"index":0,"delta":{"content":" the"},"logprobs":null,"finish_reason":null}]}` + "\n")
	benchUsageFrame   = []byte(`data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","created":1730000000,"model":"meta-llama/Llama-3.1-8B-Instruct","choices":[],"usage":{"prompt_tokens":1024,"completion_tokens":256,"total_tokens":1280,"prompt_tokens_details":{"cached_tokens":1024}}}` + "\n")
)

func BenchmarkReplaceCachedTokensSSELineContentFrame(b *testing.B) {
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		replaceCachedTokensSSELine(benchContentFrame, 512)
	}
}

func BenchmarkReplaceCachedTokensSSELineUsageFrame(b *testing.B) {
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		replaceCachedTokensSSELine(benchUsageFrame, 512)
	}
}

// A large non-streaming response, written in the 32 KiB chunks
// httputil.ReverseProxy writes. The two sizes show how the cost scales.
func BenchmarkResponseWriterChunkedJSON(b *testing.B) {
	const entry = `{"token":"the","logprob":-0.1234567,"bytes":[116,104,101],"top_logprobs":[{"token":"the","logprob":-0.1234567,"bytes":[116,104,101]},{"token":"a","logprob":-2.5,"bytes":[97]}]}`
	for _, size := range []struct {
		name  string
		bytes int
	}{{"1MiB", 1 << 20}, {"8MiB", 8 << 20}} {
		var document bytes.Buffer
		document.WriteString(`{"choices":[{"index":0,"message":{"role":"assistant","content":"x"},"logprobs":{"content":[`)
		for document.Len() < size.bytes {
			document.WriteString(entry + ",")
		}
		document.WriteString(entry + `]}}],"usage":{"prompt_tokens":10,"prompt_tokens_details":{"cached_tokens":0}}}`)
		body := document.Bytes()

		b.Run(size.name, func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(body)))
			for i := 0; i < b.N; i++ {
				writer, finalize := NewCachedTokensResponseWriter(httptest.NewRecorder(), 7, false)
				for chunk := range slices.Chunk(body, 32<<10) {
					_, _ = writer.Write(chunk)
				}
				if err := finalize(); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// A server that reports cached_tokens as a string still reads.
func TestCachedTokens_StringCount(t *testing.T) {
	got, ok := CachedTokens(map[string]any{"prompt_tokens_details": map[string]any{"cached_tokens": "49"}})
	if !ok || got != 49 {
		t.Errorf("CachedTokens() = (%d, %t), want (49, true)", got, ok)
	}
}

// A matching string count is left in place: the rewrite injects the tracked
// count only when the reported one differs or cannot be read.
func TestSetCachedTokens_MatchingStringCountStays(t *testing.T) {
	block := map[string]any{
		reqcommon.FieldPromptTokens:        float64(64),
		reqcommon.FieldPromptTokensDetails: map[string]any{reqcommon.FieldCachedTokens: "49"},
	}
	if SetCachedTokens(block, 49) {
		t.Error("SetCachedTokens rewrote a count that already matches")
	}
	if got := block[reqcommon.FieldPromptTokensDetails].(map[string]any)[reqcommon.FieldCachedTokens]; got != "49" {
		t.Errorf("cached_tokens = %v, want the server's original string \"49\"", got)
	}
}

type discardResponseWriter struct {
	header http.Header
}

func (w *discardResponseWriter) Header() http.Header         { return w.header }
func (w *discardResponseWriter) Write(p []byte) (int, error) { return len(p), nil }
func (w *discardResponseWriter) WriteHeader(int)             {}

type sliceCaptureResponseWriter struct {
	header http.Header
	writes [][]byte
}

func (w *sliceCaptureResponseWriter) Header() http.Header { return w.header }
func (w *sliceCaptureResponseWriter) Write(p []byte) (int, error) {
	w.writes = append(w.writes, p)
	return len(p), nil
}
func (w *sliceCaptureResponseWriter) WriteHeader(int) {}

func TestResponseWriter_SSEContentChunkAllocs(t *testing.T) {
	nonDataUsageChunk := []byte("event: \"usage\"\n: \"usage\"\nid: \"usage\"\n" + string(benchSSEChunk))
	tests := []struct {
		name        string
		chunk       []byte
		passthrough bool
		splitFirst  bool
	}{
		{name: "single_event", chunk: benchSSEChunk},
		{name: "multi_event", chunk: benchSSEMultiChunk},
		{name: "passthrough_single_event", chunk: benchSSEChunk, passthrough: true},
		{name: "after_split_frame_recovery", chunk: benchSSEChunk, splitFirst: true},
		{name: "passthrough_after_split_frame_recovery", chunk: benchSSEChunk, passthrough: true, splitFirst: true},
		{name: "usage_on_non_data_lines", chunk: nonDataUsageChunk},
		{name: "passthrough_usage_on_non_data_lines", chunk: nonDataUsageChunk, passthrough: true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			sink := &discardResponseWriter{header: http.Header{}}
			var writer http.ResponseWriter
			if tc.passthrough {
				writer, _ = NewResponseWriter(sink, Options{OnUsage: func(map[string]any) {}}, true)
			} else {
				writer, _ = NewCachedTokensResponseWriter(sink, 48, true)
			}
			if tc.splitFirst {
				writeChunk(t, writer, `data: {"choices":[{"delta":{"content":"a"}}`)
				writeChunk(t, writer, "]}\n\n")
			}

			allocs := testing.AllocsPerRun(100, func() {
				if _, err := writer.Write(tc.chunk); err != nil {
					t.Errorf("Write failed: %v", err)
				}
			})
			if allocs != 0 {
				t.Errorf("allocs = %v, want 0", allocs)
			}
		})
	}
}

// A write without a newline only extends the buffered line, so it must not
// allocate a rewrite buffer the size of that line.
func TestResponseWriter_SSEPartialLineWriteAllocs(t *testing.T) {
	sink := &discardResponseWriter{header: http.Header{}}
	writer, _ := NewCachedTokensResponseWriter(sink, 48, true)
	writeChunk(t, writer, `data: {"choices":[{"delta":{"content":"`)
	chunk := bytes.Repeat([]byte("x"), 64)

	// AllocsPerRun truncates the average, so occasional streamBuffer growth
	// passes while one output allocation per write fails.
	allocs := testing.AllocsPerRun(100, func() {
		if _, err := writer.Write(chunk); err != nil {
			t.Errorf("Write failed: %v", err)
		}
	})
	if allocs != 0 {
		t.Errorf("allocs = %v, want 0", allocs)
	}
}

func TestResponseWriter_SSEContentChunkZeroCopyRecorder(t *testing.T) {
	rec := httptest.NewRecorder()
	rec.Body.Grow(len(benchSSEChunk))
	writer, _ := NewCachedTokensResponseWriter(rec, 48, true)

	allocs := testing.AllocsPerRun(100, func() {
		rec.Body.Reset()
		if _, err := writer.Write(benchSSEChunk); err != nil {
			t.Errorf("Write failed: %v", err)
		}
	})
	if allocs != 0 {
		t.Errorf("allocs = %v, want 0", allocs)
	}
	if rec.Body.String() != string(benchSSEChunk) {
		t.Errorf("body = %q, want %q", rec.Body.String(), string(benchSSEChunk))
	}
}

func TestResponseWriter_SSEFastPathForwardsOriginalSlice(t *testing.T) {
	capture := &sliceCaptureResponseWriter{header: http.Header{}}
	writer, finalize := NewCachedTokensResponseWriter(capture, 48, true)

	chunk1 := []byte("data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n")
	if _, err := writer.Write(chunk1); err != nil {
		t.Fatal(err)
	}
	if len(capture.writes) != 1 || &capture.writes[0][0] != &chunk1[0] {
		t.Fatal("fast path copied content chunk instead of forwarding original slice")
	}

	nonDataUsage := []byte("event: \"usage\"\n: \"usage\"\nid: \"usage\"\ndata: {\"choices\":[{\"delta\":{\"content\":\"u\"}}]}\n\n")
	capture.writes = nil
	if _, err := writer.Write(nonDataUsage); err != nil {
		t.Fatal(err)
	}
	if len(capture.writes) != 1 || &capture.writes[0][0] != &nonDataUsage[0] {
		t.Fatal("fast path copied chunk with non-data usage lines instead of forwarding original slice")
	}

	// Split a frame across two writes, then confirm the next complete chunk
	// re-enters the fast path and forwards its backing slice directly.
	capture.writes = nil
	part1 := []byte(`data: {"choices":[{"delta":{"content":"split"}}`)
	part2 := []byte("]}\n\n")
	if _, err := writer.Write(part1); err != nil {
		t.Fatal(err)
	}
	if _, err := writer.Write(part2); err != nil {
		t.Fatal(err)
	}
	afterSplit := []byte("data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n")
	capture.writes = nil
	if _, err := writer.Write(afterSplit); err != nil {
		t.Fatal(err)
	}
	if len(capture.writes) != 1 || &capture.writes[0][0] != &afterSplit[0] {
		t.Fatal("writer did not recover to zero-copy fast path after split frame drained")
	}
	if err := finalize(); err != nil {
		t.Fatal(err)
	}
}

func TestResponseWriter_SSEFastPathEdgeCases(t *testing.T) {
	contentLine := `data: {"choices":[{"delta":{"content":"hi"}}]}`
	usageIn := `{"choices":[],"usage":{"prompt_tokens":64,"prompt_tokens_details":{"cached_tokens":49}}}`
	usageOut := `{"choices":[],"usage":{"prompt_tokens":64,"prompt_tokens_details":{"cached_tokens":7}}}`

	tests := []struct {
		name          string
		chunks        [][]byte
		dropUsageOnly bool
		wantBody      string
		wantObserved  int
	}{
		{
			name:         "empty_nil_and_empty_slice_writes",
			chunks:       [][]byte{nil, {}, []byte(contentLine + "\n\n"), []byte("data: " + usageIn + "\n\n")},
			wantBody:     contentLine + "\n\ndata: " + usageOut + "\n\n",
			wantObserved: 1,
		},
		{
			name:         "crlf_content_and_usage",
			chunks:       [][]byte{[]byte(contentLine + "\r\n\r\n"), []byte("data: " + usageIn + "\r\n\r\n")},
			wantBody:     contentLine + "\r\n\r\ndata: " + usageOut + "\r\n\r\n",
			wantObserved: 1,
		},
		{
			name:         "multi_event_content_only",
			chunks:       [][]byte{[]byte(contentLine + "\n\n" + contentLine + "\n\n")},
			wantBody:     contentLine + "\n\n" + contentLine + "\n\n",
			wantObserved: 0,
		},
		{
			name:         "multi_event_content_then_usage",
			chunks:       [][]byte{[]byte(contentLine + "\n\ndata: " + usageIn + "\n\n")},
			wantBody:     contentLine + "\n\ndata: " + usageOut + "\n\n",
			wantObserved: 1,
		},
		{
			name:         "multi_event_usage_then_content",
			chunks:       [][]byte{[]byte("data: " + usageIn + "\n\n" + contentLine + "\n\n")},
			wantBody:     "data: " + usageOut + "\n\n" + contentLine + "\n\n",
			wantObserved: 1,
		},
		{
			name:         "spaceless_data_prefix_usage",
			chunks:       [][]byte{[]byte("data:" + usageIn + "\n\n")},
			wantBody:     "data: " + usageOut + "\n\n",
			wantObserved: 1,
		},
		{
			name:         "extra_spaces_data_prefix_usage",
			chunks:       [][]byte{[]byte("data:   " + usageIn + "\n\n")},
			wantBody:     "data: " + usageOut + "\n\n",
			wantObserved: 1,
		},
		{
			name:         "usage_on_non_data_lines",
			chunks:       [][]byte{[]byte("event: \"usage\"\n: \"usage\"\nid: \"usage\"\n" + contentLine + "\n\n")},
			wantBody:     "event: \"usage\"\n: \"usage\"\nid: \"usage\"\n" + contentLine + "\n\n",
			wantObserved: 0,
		},
		{
			name:         "usage_line_split_across_many_writes",
			chunks:       [][]byte{[]byte(contentLine + "\n\nda"), []byte("ta: " + usageIn[:20]), []byte(usageIn[20:40]), []byte(usageIn[40:] + "\r"), []byte("\n\r\n")},
			wantBody:     contentLine + "\n\ndata: " + usageOut + "\r\n\r\n",
			wantObserved: 1,
		},
		{
			name:         "empty_writes_keep_partial_usage_line",
			chunks:       [][]byte{[]byte("data: " + usageIn[:30]), nil, {}, []byte(usageIn[30:] + "\n\n")},
			wantBody:     "data: " + usageOut + "\n\n",
			wantObserved: 1,
		},
		{
			name:         "unterminated_usage_line_flushed_on_finalize",
			chunks:       [][]byte{[]byte(contentLine + "\n\n"), []byte("data: " + usageIn[:30]), []byte(usageIn[30:])},
			wantBody:     contentLine + "\n\ndata: " + usageOut,
			wantObserved: 1,
		},
		{
			name:          "drop_usage_only_in_mixed_chunk_then_pass_through",
			chunks:        [][]byte{[]byte(contentLine + "\n\ndata: " + usageIn + "\n\ndata: [DONE]\n\n"), []byte(contentLine + "\n\n")},
			dropUsageOnly: true,
			wantBody:      contentLine + "\n\n\ndata: [DONE]\n\n" + contentLine + "\n\n",
			wantObserved:  1,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rec := httptest.NewRecorder()
			cached := 7
			observed := 0
			writer, finalize := NewResponseWriter(rec, Options{
				CachedTokens:       &cached,
				DropUsageOnlyFrame: tc.dropUsageOnly,
				OnUsage: func(map[string]any) {
					observed++
				},
			}, true)

			for _, chunk := range tc.chunks {
				n, err := writer.Write(chunk)
				if err != nil {
					t.Fatalf("Write(%q) failed: %v", chunk, err)
				}
				if n != len(chunk) {
					t.Fatalf("Write(%q) = %d, want %d", chunk, n, len(chunk))
				}
			}
			if err := finalize(); err != nil {
				t.Fatalf("finalize failed: %v", err)
			}
			if got := rec.Body.String(); got != tc.wantBody {
				t.Errorf("body =\n%q\nwant\n%q", got, tc.wantBody)
			}
			if observed != tc.wantObserved {
				t.Errorf("observed = %d, want %d", observed, tc.wantObserved)
			}
		})
	}
}

func TestResponseWriter_SSEPassthroughFastPathEdgeCases(t *testing.T) {
	contentLine := `data: {"choices":[{"delta":{"content":"hi"}}]}`
	usageIn := `{"choices":[],"usage":{"prompt_tokens":64,"prompt_tokens_details":{"cached_tokens":49}}}`

	tests := []struct {
		name         string
		chunks       [][]byte
		wantBody     string
		wantObserved int
	}{
		{
			name:         "empty_nil_and_empty_slice_writes",
			chunks:       [][]byte{nil, {}, []byte(contentLine + "\n\n"), []byte("data: " + usageIn + "\n\n")},
			wantBody:     contentLine + "\n\ndata: " + usageIn + "\n\n",
			wantObserved: 1,
		},
		{
			name:         "crlf_content_and_usage",
			chunks:       [][]byte{[]byte(contentLine + "\r\n\r\n"), []byte("data: " + usageIn + "\r\n\r\n")},
			wantBody:     contentLine + "\r\n\r\ndata: " + usageIn + "\r\n\r\n",
			wantObserved: 1,
		},
		{
			name:         "multi_event_content_only",
			chunks:       [][]byte{[]byte(contentLine + "\n\n" + contentLine + "\n\n")},
			wantBody:     contentLine + "\n\n" + contentLine + "\n\n",
			wantObserved: 0,
		},
		{
			name:         "multi_event_content_then_usage",
			chunks:       [][]byte{[]byte(contentLine + "\n\ndata: " + usageIn + "\n\n")},
			wantBody:     contentLine + "\n\ndata: " + usageIn + "\n\n",
			wantObserved: 1,
		},
		{
			name:         "multi_event_usage_then_content",
			chunks:       [][]byte{[]byte("data: " + usageIn + "\n\n" + contentLine + "\n\n")},
			wantBody:     "data: " + usageIn + "\n\n" + contentLine + "\n\n",
			wantObserved: 1,
		},
		{
			name:         "spaceless_data_prefix_usage",
			chunks:       [][]byte{[]byte("data:" + usageIn + "\n\n")},
			wantBody:     "data:" + usageIn + "\n\n",
			wantObserved: 1,
		},
		{
			name:         "extra_spaces_data_prefix_usage",
			chunks:       [][]byte{[]byte("data:   " + usageIn + "\n\n")},
			wantBody:     "data:   " + usageIn + "\n\n",
			wantObserved: 1,
		},
		{
			name:         "usage_on_non_data_lines",
			chunks:       [][]byte{[]byte("event: \"usage\"\n: \"usage\"\nid: \"usage\"\n" + contentLine + "\n\n")},
			wantBody:     "event: \"usage\"\n: \"usage\"\nid: \"usage\"\n" + contentLine + "\n\n",
			wantObserved: 0,
		},
		{
			name:         "split_frame_recovery_then_usage",
			chunks:       [][]byte{[]byte(`data: {"choices":[{"delta":{"content":"a"}}`), []byte("]}\n\n"), []byte(contentLine + "\n\n"), []byte("data: " + usageIn + "\n\n")},
			wantBody:     `data: {"choices":[{"delta":{"content":"a"}}]}` + "\n\n" + contentLine + "\n\ndata: " + usageIn + "\n\n",
			wantObserved: 1,
		},
		{
			name:         "usage_line_split_across_many_writes",
			chunks:       [][]byte{[]byte(contentLine + "\n\nda"), []byte("ta: " + usageIn[:20]), []byte(usageIn[20:40]), []byte(usageIn[40:] + "\r"), []byte("\n\r\n")},
			wantBody:     contentLine + "\n\ndata: " + usageIn + "\r\n\r\n",
			wantObserved: 1,
		},
		{
			name:         "empty_writes_keep_partial_usage_line",
			chunks:       [][]byte{[]byte("data: " + usageIn[:30]), nil, {}, []byte(usageIn[30:] + "\n\n")},
			wantBody:     "data: " + usageIn + "\n\n",
			wantObserved: 1,
		},
		{
			name:         "unterminated_usage_line_observed_on_finalize",
			chunks:       [][]byte{[]byte(contentLine + "\n\n"), []byte("data: " + usageIn[:30]), []byte(usageIn[30:])},
			wantBody:     contentLine + "\n\ndata: " + usageIn,
			wantObserved: 1,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rec := httptest.NewRecorder()
			observed := 0
			writer, finalize := NewResponseWriter(rec, Options{
				OnUsage: func(map[string]any) {
					observed++
				},
			}, true)

			for _, chunk := range tc.chunks {
				n, err := writer.Write(chunk)
				if err != nil {
					t.Fatalf("Write(%q) failed: %v", chunk, err)
				}
				if n != len(chunk) {
					t.Fatalf("Write(%q) = %d, want %d", chunk, n, len(chunk))
				}
			}
			if err := finalize(); err != nil {
				t.Fatalf("finalize failed: %v", err)
			}
			if got := rec.Body.String(); got != tc.wantBody {
				t.Errorf("body =\n%q\nwant\n%q", got, tc.wantBody)
			}
			if observed != tc.wantObserved {
				t.Errorf("observed = %d, want %d", observed, tc.wantObserved)
			}
		})
	}
}

// A line completes in the write that carries its newline, even when that
// newline is the whole write or sits mid-write, without waiting for finalize.
func TestResponseWriter_SSELineCompletedByLaterWrite(t *testing.T) {
	usageIn := `{"choices":[],"usage":{"prompt_tokens":64,"prompt_tokens_details":{"cached_tokens":49}}}`
	usageOut := `{"choices":[],"usage":{"prompt_tokens":64,"prompt_tokens_details":{"cached_tokens":7}}}`

	tests := []struct {
		name         string
		watchOnly    bool
		chunks       []string
		wantBody     string
		wantObserved int
	}{
		{
			name:         "rewrite_newline_alone",
			chunks:       []string{"data: " + usageIn, "\n"},
			wantBody:     "data: " + usageOut + "\n",
			wantObserved: 1,
		},
		{
			name:         "rewrite_newline_mid_write",
			chunks:       []string{"data: " + usageIn[:30], usageIn[30:] + "\ndata: par"},
			wantBody:     "data: " + usageOut + "\n",
			wantObserved: 1,
		},
		{
			name:         "watch_newline_alone",
			watchOnly:    true,
			chunks:       []string{"data: " + usageIn, "\n"},
			wantBody:     "data: " + usageIn + "\n",
			wantObserved: 1,
		},
		{
			name:         "watch_newline_mid_write",
			watchOnly:    true,
			chunks:       []string{"data: " + usageIn[:30], usageIn[30:] + "\ndata: par"},
			wantBody:     "data: " + usageIn + "\ndata: par",
			wantObserved: 1,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rec := httptest.NewRecorder()
			observed := 0
			opts := Options{OnUsage: func(map[string]any) { observed++ }}
			if !tc.watchOnly {
				cached := 7
				opts.CachedTokens = &cached
			}
			writer, _ := NewResponseWriter(rec, opts, true)

			for _, chunk := range tc.chunks {
				writeChunk(t, writer, chunk)
			}
			if got := rec.Body.String(); got != tc.wantBody {
				t.Errorf("body before finalize =\n%q\nwant\n%q", got, tc.wantBody)
			}
			if observed != tc.wantObserved {
				t.Errorf("observed before finalize = %d, want %d", observed, tc.wantObserved)
			}
		})
	}
}

// benchSSEChunk is a realistic ~160-byte SSE content event from vLLM.
var (
	benchSSEChunk      = []byte(`data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","created":1730000000,"model":"llama-3.1-8b","choices":[{"index":0,"delta":{"content":" the"}}]}` + "\n\n")
	benchSSEMultiChunk = append(slices.Clone(benchSSEChunk), benchSSEChunk...)
)

func BenchmarkResponseWriterSSEContentChunk(b *testing.B) {
	cases := []struct {
		name        string
		chunk       []byte
		passthrough bool
	}{
		{name: "single_event", chunk: benchSSEChunk},
		{name: "multi_event", chunk: benchSSEMultiChunk},
		{name: "passthrough_single_event", chunk: benchSSEChunk, passthrough: true},
	}

	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			sink := &discardResponseWriter{header: http.Header{}}
			var writer http.ResponseWriter
			if tc.passthrough {
				writer, _ = NewResponseWriter(sink, Options{OnUsage: func(map[string]any) {}}, true)
			} else {
				writer, _ = NewCachedTokensResponseWriter(sink, 48, true)
			}
			b.ReportAllocs()
			b.SetBytes(int64(len(tc.chunk)))
			for b.Loop() {
				if _, err := writer.Write(tc.chunk); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// Measures buffering and scanning cost for one long SSE line delivered in
// small writes.
func BenchmarkResponseWriterLongSSELineInSmallWrites(b *testing.B) {
	line := []byte("data: {\"choices\":[{\"delta\":{\"content\":\"" + strings.Repeat("x", 1<<20) + "\"}}]}\n")
	cases := []struct {
		name        string
		passthrough bool
	}{
		{name: "rewrite"},
		{name: "passthrough", passthrough: true},
	}

	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			sink := &discardResponseWriter{header: http.Header{}}
			b.ReportAllocs()
			b.SetBytes(int64(len(line)))
			for b.Loop() {
				var writer http.ResponseWriter
				var finalize func() error
				if tc.passthrough {
					writer, finalize = NewResponseWriter(sink, Options{OnUsage: func(map[string]any) {}}, true)
				} else {
					writer, finalize = NewCachedTokensResponseWriter(sink, 48, true)
				}
				for chunk := range slices.Chunk(line, 64) {
					if _, err := writer.Write(chunk); err != nil {
						b.Fatal(err)
					}
				}
				if err := finalize(); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestCreatedCacheTokens(t *testing.T) {
	tests := []struct {
		name   string
		block  any
		want   int
		wantOK bool
	}{
		{
			name:  "absent usage block",
			block: nil,
		},
		{
			name:  "usage without prompt token details",
			block: map[string]any{"prompt_tokens": float64(64)},
		},
		{
			name:  "details without created cache tokens",
			block: map[string]any{"prompt_tokens_details": map[string]any{"cached_tokens": float64(49)}},
		},
		{
			name:  "input token details without cache write tokens",
			block: map[string]any{"input_tokens_details": map[string]any{"cached_tokens": float64(49)}},
		},
		{
			name:   "explicit zero",
			block:  map[string]any{"prompt_tokens_details": map[string]any{"created_cache_tokens": float64(0)}},
			wantOK: true,
		},
		{
			name:   "created cache tokens",
			block:  map[string]any{"prompt_tokens_details": map[string]any{"created_cache_tokens": float64(4608)}},
			want:   4608,
			wantOK: true,
		},
		{
			name:   "responses cache write tokens",
			block:  map[string]any{"input_tokens_details": map[string]any{"cache_write_tokens": float64(4608)}},
			want:   4608,
			wantOK: true,
		},
		{
			name:   "responses cache write tokens zero",
			block:  map[string]any{"input_tokens_details": map[string]any{"cache_write_tokens": float64(0)}},
			wantOK: true,
		},
		{
			name:  "messages cache counts",
			block: map[string]any{"cache_creation_input_tokens": float64(4608), "input_tokens": float64(64)},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			got, ok := CreatedCacheTokens(test.block)
			if ok != test.wantOK || got != test.want {
				t.Errorf("CreatedCacheTokens() = (%d, %t), want (%d, %t)", got, ok, test.want, test.wantOK)
			}
		})
	}
}

func TestResponseWriter_RewritesCreatedCacheTokens(t *testing.T) {
	tests := []struct {
		name string
		body string
		want string
	}{
		{
			name: "json usage",
			body: `{"usage":{"prompt_tokens":64,"prompt_tokens_details":{"cached_tokens":0,"created_cache_tokens":0}}}`,
			want: `{"usage":{"prompt_tokens":64,"prompt_tokens_details":{"cached_tokens":0,"created_cache_tokens":4608}}}`,
		},
		{
			name: "json usage details without created cache tokens",
			body: `{"usage":{"prompt_tokens":64,"prompt_tokens_details":{"cached_tokens":0}}}`,
			want: `{"usage":{"prompt_tokens":64,"prompt_tokens_details":{"cached_tokens":0,"created_cache_tokens":4608}}}`,
		},
		{
			name: "json usage without details",
			body: `{"usage":{"prompt_tokens":64}}`,
			want: `{"usage":{"prompt_tokens":64,"prompt_tokens_details":{"created_cache_tokens":4608}}}`,
		},
		{
			name: "responses usage",
			body: `{"usage":{"input_tokens":64,"input_tokens_details":{"cached_tokens":0,"cache_write_tokens":0},"total_tokens":68}}`,
			want: `{"usage":{"input_tokens":64,"input_tokens_details":{"cache_write_tokens":4608,"cached_tokens":0},"total_tokens":68}}`,
		},
		{
			name: "responses usage details without cache write tokens",
			body: `{"usage":{"input_tokens":64,"input_tokens_details":{"cached_tokens":0},"total_tokens":68}}`,
			want: `{"usage":{"input_tokens":64,"input_tokens_details":{"cache_write_tokens":4608,"cached_tokens":0},"total_tokens":68}}`,
		},
		{
			name: "responses usage without details",
			body: `{"usage":{"input_tokens":64,"total_tokens":68}}`,
			want: `{"usage":{"input_tokens":64,"input_tokens_details":{"cache_write_tokens":4608},"total_tokens":68}}`,
		},
		{
			// A Messages block without the cache fields still follows the
			// Messages schema: it never reports total_tokens, so no details
			// object is added to it.
			name: "messages usage without cache counts",
			body: `{"usage":{"input_tokens":64,"output_tokens":4}}`,
			want: `{"usage":{"input_tokens":64,"output_tokens":4}}`,
		},
		{
			name: "messages usage with cache creation",
			body: `{"usage":{"input_tokens":64,"cache_creation_input_tokens":4608,"output_tokens":4}}`,
			want: `{"usage":{"input_tokens":64,"cache_creation_input_tokens":4608,"output_tokens":4}}`,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			recorder := httptest.NewRecorder()
			created := 4608
			writer, finalize := NewResponseWriter(recorder, Options{CreatedCacheTokens: &created}, false)
			writeChunk(t, writer, test.body)
			if err := finalize(); err != nil {
				t.Fatal(err)
			}
			if got := recorder.Body.String(); got != test.want {
				t.Errorf("body = %s, want %s", got, test.want)
			}
		})
	}
}

// A decode worker reports zero created cache tokens because it never runs the
// prefill; with the prefiller's count the client must see the writes, and the
// hit count the prefiller measured must be substituted at the same time.
func TestResponseWriter_RewritesBothCounts(t *testing.T) {
	recorder := httptest.NewRecorder()
	recorder.Header().Set("Content-Type", reqcommon.ContentTypeJSON)
	cached, created := 7, 4608
	writer, finalize := NewResponseWriter(recorder, Options{CachedTokens: &cached, CreatedCacheTokens: &created}, false)

	writeChunk(t, writer, `{"usage":{"prompt_tokens":64,`)
	if recorder.Body.Len() != 0 {
		t.Fatalf("partial JSON was forwarded: %s", recorder.Body.String())
	}
	writeChunk(t, writer, `"prompt_tokens_details":{"cached_tokens":49,"created_cache_tokens":0}}}`)
	if err := finalize(); err != nil {
		t.Fatal(err)
	}

	want := `{"usage":{"prompt_tokens":64,"prompt_tokens_details":{"cached_tokens":7,"created_cache_tokens":4608}}}`
	if got := recorder.Body.String(); got != want {
		t.Errorf("body = %s, want %s", got, want)
	}
}

func TestResponseWriter_RewritesCreatedCacheTokensStreamed(t *testing.T) {
	recorder := httptest.NewRecorder()
	recorder.Header().Set("Content-Type", "text/event-stream")
	created := 4608
	writer, finalize := NewResponseWriter(recorder, Options{CreatedCacheTokens: &created}, true)

	writeChunk(t, writer, `data: {"choices":[],"usage":{"prompt_tokens":64,`)
	writeChunk(t, writer, `"prompt_tokens_details":{"cached_tokens":0,"created_cache_tokens":0}}}`+"\n\n")
	writeChunk(t, writer, "data: [DONE]\n")
	if err := finalize(); err != nil {
		t.Fatal(err)
	}

	body := recorder.Body.String()
	if !strings.Contains(body, `"created_cache_tokens":4608`) {
		t.Errorf("streamed usage frame was not rewritten: %s", body)
	}
	if !strings.Contains(body, "data: [DONE]") {
		t.Errorf("stream terminator was dropped: %s", body)
	}
}

// A streamed Responses event carries usage under response.usage; the write
// count lands in input_tokens_details.cache_write_tokens there.
func TestResponseWriter_RewritesCacheWriteTokensStreamedResponses(t *testing.T) {
	recorder := httptest.NewRecorder()
	recorder.Header().Set("Content-Type", "text/event-stream")
	created := 4608
	writer, finalize := NewResponseWriter(recorder, Options{CreatedCacheTokens: &created}, true)

	writeChunk(t, writer, `data: {"type":"response.completed","response":{"usage":`)
	writeChunk(t, writer, `{"input_tokens":64,"input_tokens_details":{"cached_tokens":0,"cache_write_tokens":0},"total_tokens":68}}}`+"\n\n")
	writeChunk(t, writer, "data: [DONE]\n")
	if err := finalize(); err != nil {
		t.Fatal(err)
	}

	body := recorder.Body.String()
	if !strings.Contains(body, `"cache_write_tokens":4608`) {
		t.Errorf("streamed usage event was not rewritten: %s", body)
	}
	if !strings.Contains(body, "data: [DONE]") {
		t.Errorf("stream terminator was dropped: %s", body)
	}
}

// An option that is not set must not inject the field it governs: a writer
// built for the hit count alone leaves created_cache_tokens as the worker
// sent it, absent or not.
func TestResponseWriter_DoesNotInjectUnsetCounts(t *testing.T) {
	recorder := httptest.NewRecorder()
	cached := 7
	writer, finalize := NewResponseWriter(recorder, Options{CachedTokens: &cached}, false)

	writeChunk(t, writer, `{"usage":{"prompt_tokens":64,"prompt_tokens_details":{"cached_tokens":49}}}`)
	if err := finalize(); err != nil {
		t.Fatal(err)
	}

	want := `{"usage":{"prompt_tokens":64,"prompt_tokens_details":{"cached_tokens":7}}}`
	if got := recorder.Body.String(); got != want {
		t.Errorf("body = %s, want %s", got, want)
	}
}

func TestOptionsApply(t *testing.T) {
	cached, created := 4, 9
	for _, tc := range []struct {
		name        string
		block       string
		cached      *int
		created     *int
		wantChanged bool
		wantBlock   string
		wantSeen    string
	}{
		{
			name:        "reports_then_rewrites",
			block:       `{"prompt_tokens":10,"prompt_tokens_details":{"cached_tokens":96}}`,
			cached:      &cached,
			wantChanged: true,
			wantBlock:   `{"prompt_tokens":10,"prompt_tokens_details":{"cached_tokens":4}}`,
			wantSeen:    `{"prompt_tokens":10,"prompt_tokens_details":{"cached_tokens":96}}`,
		},
		{
			name:        "rewrites_the_cache_write_count",
			block:       `{"prompt_tokens":10,"prompt_tokens_details":{"cached_tokens":96,"created_cache_tokens":4096}}`,
			created:     &created,
			wantChanged: true,
			wantBlock:   `{"prompt_tokens":10,"prompt_tokens_details":{"cached_tokens":96,"created_cache_tokens":9}}`,
			wantSeen:    `{"prompt_tokens":10,"prompt_tokens_details":{"cached_tokens":96,"created_cache_tokens":4096}}`,
		},
		{
			name:      "reports_without_a_cached_count",
			block:     `{"prompt_tokens":10}`,
			wantBlock: `{"prompt_tokens":10}`,
			wantSeen:  `{"prompt_tokens":10}`,
		},
		{
			name:      "leaves_messages_schema_alone",
			block:     `{"input_tokens":5,"cache_read_input_tokens":2}`,
			cached:    &cached,
			wantBlock: `{"cache_read_input_tokens":2,"input_tokens":5}`,
			wantSeen:  `{"cache_read_input_tokens":2,"input_tokens":5}`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var block map[string]any
			if err := json.Unmarshal([]byte(tc.block), &block); err != nil {
				t.Fatal(err)
			}
			var seen []byte
			opts := Options{CachedTokens: tc.cached, CreatedCacheTokens: tc.created, OnUsage: func(b map[string]any) { seen, _ = json.Marshal(b) }}

			changed := opts.Apply(block)
			got, _ := json.Marshal(block)
			if changed != tc.wantChanged || string(got) != tc.wantBlock || string(seen) != tc.wantSeen {
				t.Fatalf("Apply = %v, block %s, seen %s; want %v, %s, %s", changed, got, seen, tc.wantChanged, tc.wantBlock, tc.wantSeen)
			}
		})
	}
}

func TestOptionsApply_NilBlock(t *testing.T) {
	cached := 4
	reported := false
	opts := Options{CachedTokens: &cached, OnUsage: func(map[string]any) { reported = true }}
	if opts.Apply(nil) || reported {
		t.Fatal("a nil block is neither reported nor rewritten")
	}
}

// TestOptionsApply_MatchesResponseWriter verifies that Apply on a reply's
// top-level usage block gives the block the response writer gives the same
// reply, so a reply encoded from decoded fields follows the writer's rules.
func TestOptionsApply_MatchesResponseWriter(t *testing.T) {
	cached := 7
	for _, tc := range []struct {
		name  string
		block string
	}{
		{"chat_with_details", `{"prompt_tokens":100,"completion_tokens":1,"prompt_tokens_details":{"cached_tokens":96}}`},
		{"chat_without_details", `{"prompt_tokens":100,"completion_tokens":1}`},
		{"responses", `{"input_tokens":100,"output_tokens":1,"input_tokens_details":{"cached_tokens":96}}`},
		{"messages", `{"input_tokens":5,"output_tokens":1,"cache_read_input_tokens":2}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var writerSeen, applySeen int
			recorder := httptest.NewRecorder()
			w, finalize := NewResponseWriter(recorder, Options{CachedTokens: &cached, OnUsage: func(map[string]any) { writerSeen++ }}, false)
			if _, err := w.Write([]byte(`{"id":"r","usage":` + tc.block + `}`)); err != nil {
				t.Fatal(err)
			}
			if err := finalize(); err != nil {
				t.Fatal(err)
			}
			var reply struct {
				Usage map[string]any `json:"usage"`
			}
			if err := json.Unmarshal(recorder.Body.Bytes(), &reply); err != nil {
				t.Fatal(err)
			}

			var block map[string]any
			if err := json.Unmarshal([]byte(tc.block), &block); err != nil {
				t.Fatal(err)
			}
			Options{CachedTokens: &cached, OnUsage: func(map[string]any) { applySeen++ }}.Apply(block)

			fromWriter, _ := json.Marshal(reply.Usage)
			fromApply, _ := json.Marshal(block)
			if string(fromWriter) != string(fromApply) || writerSeen != applySeen {
				t.Fatalf("writer %s (reported %d), Apply %s (reported %d)", fromWriter, writerSeen, fromApply, applySeen)
			}
		})
	}
}

func TestResponseWriter_SSEObserver_PassthroughAndTailFlush(t *testing.T) {
	obs := NewSSEResponseObserver()
	recorder := httptest.NewRecorder()
	w, finalize := NewResponseWriter(recorder, Options{SSEObserver: obs}, true)

	// Non-usage chunk (passthrough fast path)
	writeChunk(t, w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n")
	// Mid-stream error frame
	writeChunk(t, w, "data: {\"error\":{\"code\":503,\"message\":\"overloaded\"}}\n\n")
	// Unterminated trailing usage line buffered until flush/finalize.
	writeChunk(t, w, `data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120,"prompt_tokens_details":{"cached_tokens":40}}}`)

	// Simulate eppResponseBody.Close() flushing observer before finalize().
	obs.Flush()
	if err := finalize(); err != nil {
		t.Fatal(err)
	}

	snap := obs.Snapshot()
	if snap.StreamedEvents != 3 {
		t.Fatalf("StreamedEvents = %d, want 3 (must not double-count tail on finalize)", snap.StreamedEvents)
	}
	if snap.StreamErrorStatus != 503 {
		t.Fatalf("StreamErrorStatus = %d, want 503", snap.StreamErrorStatus)
	}
	if !snap.HasUsage || snap.Usage.PromptTokens != 100 || snap.Usage.CompletionTokens != 20 || snap.Usage.TotalTokens != 120 || !snap.Usage.HasCachedTokens || snap.Usage.CachedTokens != 40 {
		t.Fatalf("unexpected usage snapshot: %+v", snap)
	}
}

func TestResponseWriter_SSEObserver_DroppedUsageFrame(t *testing.T) {
	obs := NewSSEResponseObserver()
	recorder := httptest.NewRecorder()
	w, finalize := NewResponseWriter(recorder, Options{DropUsageOnlyFrame: true, SSEObserver: obs}, true)

	writeChunk(t, w, "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n")
	writeChunk(t, w, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":3,\"total_tokens\":12}}\n\n")
	writeChunk(t, w, "data: [DONE]\n\n")
	if err := finalize(); err != nil {
		t.Fatal(err)
	}

	if strings.Contains(recorder.Body.String(), "usage") {
		t.Fatalf("usage-only frame must be dropped, got %s", recorder.Body.String())
	}
	snap := obs.Snapshot()
	if snap.StreamedEvents != 2 {
		t.Fatalf("StreamedEvents = %d, want 2 (the dropped frame still counts)", snap.StreamedEvents)
	}
	if !snap.HasUsage || snap.Usage.PromptTokens != 9 || snap.Usage.CompletionTokens != 3 || snap.Usage.TotalTokens != 12 {
		t.Fatalf("observer must record the dropped frame's usage, got %+v", snap)
	}
}

func TestResponseWriter_SSEObserver_LineSplitAcrossWrites(t *testing.T) {
	cached := 1
	for name, opts := range map[string]Options{
		"passthrough": {},
		"rewrite":     {CachedTokens: &cached},
	} {
		t.Run(name, func(t *testing.T) {
			obs := NewSSEResponseObserver()
			opts.SSEObserver = obs
			w, finalize := NewResponseWriter(httptest.NewRecorder(), opts, true)

			line := "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":50,\"completion_tokens\":4,\"total_tokens\":54,\"prompt_tokens_details\":{\"cached_tokens\":10}}}\n\n"
			half := strings.Index(line, "usage") + 2
			writeChunk(t, w, "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n"+line[:half])
			writeChunk(t, w, line[half:])
			writeChunk(t, w, "data: [DONE]\n\n")
			if err := finalize(); err != nil {
				t.Fatal(err)
			}

			snap := obs.Snapshot()
			if snap.StreamedEvents != 2 {
				t.Fatalf("StreamedEvents = %d, want 2", snap.StreamedEvents)
			}
			if !snap.HasUsage || snap.Usage.PromptTokens != 50 || snap.Usage.CompletionTokens != 4 || !snap.Usage.HasCachedTokens || snap.Usage.CachedTokens != 10 {
				t.Fatalf("unexpected usage snapshot: %+v", snap)
			}
		})
	}
}

func TestResponseWriter_SSEObserver_SeesPreRewriteUsage(t *testing.T) {
	obs := NewSSEResponseObserver()
	recorder := httptest.NewRecorder()
	cached := 88
	w, finalize := NewResponseWriter(recorder, Options{
		CachedTokens: &cached,
		SSEObserver:  obs,
	}, true)

	writeChunk(t, w, "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n")
	writeChunk(t, w, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":5,\"total_tokens\":105,\"prompt_tokens_details\":{\"cached_tokens\":12}}}\n\n")
	writeChunk(t, w, "data: [DONE]\n\n")
	if err := finalize(); err != nil {
		t.Fatal(err)
	}

	// Client gets the rewritten cached_tokens (88).
	if !strings.Contains(recorder.Body.String(), `"cached_tokens":88`) {
		t.Fatalf("expected rewritten cached_tokens=88 in body, got %s", recorder.Body.String())
	}
	// Observer sees the worker-reported pre-rewrite cached_tokens (12).
	snap := obs.Snapshot()
	if snap.StreamedEvents != 2 {
		t.Fatalf("StreamedEvents = %d, want 2 ([DONE] excluded)", snap.StreamedEvents)
	}
	if !snap.HasUsage || !snap.Usage.HasCachedTokens || snap.Usage.CachedTokens != 12 {
		t.Fatalf("observer must record pre-rewrite cached_tokens=12, got %+v", snap)
	}
}

func TestResponseWriter_SSEObserver_ResponsesAndMessages(t *testing.T) {
	t.Run("responses", func(t *testing.T) {
		obs := NewSSEResponseObserver()
		recorder := httptest.NewRecorder()
		w, finalize := NewResponseWriter(recorder, Options{SSEObserver: obs}, true)

		writeChunk(t, w, "data: {\"type\":\"response.in_progress\",\"response\":{\"usage\":{\"input_tokens\":5}}}\n\n")
		writeChunk(t, w, "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":40,\"output_tokens\":10,\"total_tokens\":50,\"input_tokens_details\":{\"cached_tokens\":15}}}}\n\n")
		if err := finalize(); err != nil {
			t.Fatal(err)
		}
		snap := obs.Snapshot()
		if !snap.HasUsage || snap.Usage.PromptTokens != 40 || snap.Usage.CompletionTokens != 10 || snap.Usage.TotalTokens != 50 || !snap.Usage.HasCachedTokens || snap.Usage.CachedTokens != 15 {
			t.Fatalf("unexpected responses snapshot: %+v", snap)
		}
	})

	t.Run("messages", func(t *testing.T) {
		obs := NewSSEResponseObserver()
		recorder := httptest.NewRecorder()
		w, finalize := NewResponseWriter(recorder, Options{SSEObserver: obs}, true)

		writeChunk(t, w, "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":10,\"cache_read_input_tokens\":30,\"cache_creation_input_tokens\":5,\"output_tokens\":1}}}\n\n")
		writeChunk(t, w, "data: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":12}}\n\n")
		if err := finalize(); err != nil {
			t.Fatal(err)
		}
		snap := obs.Snapshot()
		if !snap.HasUsage || snap.Usage.PromptTokens != 45 || snap.Usage.CompletionTokens != 12 || snap.Usage.TotalTokens != 57 || !snap.Usage.HasCachedTokens || snap.Usage.CachedTokens != 30 {
			t.Fatalf("unexpected messages snapshot: %+v", snap)
		}
	})
}

func TestResponseWriter_SSEObserver_ZeroAllocOnNonUsageChunks(t *testing.T) {
	obs := NewSSEResponseObserver()
	chunk := []byte("data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"token\"}}]}\n\n")
	w, _ := NewResponseWriter(&discardResponseWriter{header: make(http.Header)}, Options{SSEObserver: obs}, true)

	allocs := testing.AllocsPerRun(200, func() {
		if _, err := w.Write(chunk); err != nil {
			t.Fatal(err)
		}
	})
	if allocs != 0 {
		t.Fatalf("expected 0 allocs per non-usage SSE chunk with SSEObserver, got %v", allocs)
	}
}

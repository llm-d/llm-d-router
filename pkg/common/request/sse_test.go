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

package request

import (
	"net/http"
	"slices"
	"strings"
	"testing"
)

func TestIsEventStream(t *testing.T) {
	tests := []struct {
		name        string
		contentType string
		want        bool
	}{
		{name: "with_charset", contentType: "text/event-stream; charset=utf-8", want: true},
		{name: "upper_case", contentType: "Text/Event-Stream", want: true},
		{name: "grpc", contentType: "application/grpc", want: false},
		{name: "empty", contentType: "", want: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := IsEventStream(tt.contentType); got != tt.want {
				t.Fatalf("IsEventStream(%q) = %v, want %v", tt.contentType, got, tt.want)
			}
		})
	}
}

func TestSSEDataPayload(t *testing.T) {
	tests := []struct {
		name   string
		line   string
		want   string
		wantOK bool
	}{
		{name: "wire form", line: `data: {"a":1}`, want: `{"a":1}`, wantOK: true},
		{name: "no space after colon", line: `data:{"a":1}`, want: `{"a":1}`, wantOK: true},
		{name: "second space stays in the payload", line: `data:  x`, want: ` x`, wantOK: true},
		{name: "empty payload", line: `data: `, want: ``, wantOK: true},
		{name: "empty payload without space", line: `data:`, want: ``, wantOK: true},
		{name: "terminator is a payload", line: `data: [DONE]`, want: `[DONE]`, wantOK: true},
		{name: "another field", line: `event: message`, wantOK: false},
		{name: "comment", line: `: keep-alive`, wantOK: false},
		{name: "empty line", line: ``, wantOK: false},
		{name: "field whose name starts with data", line: `database: x`, wantOK: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, ok := SSEDataPayload([]byte(tt.line))
			if ok != tt.wantOK || string(got) != tt.want {
				t.Fatalf("SSEDataPayload(%q) = (%q, %v), want (%q, %v)", tt.line, got, ok, tt.want, tt.wantOK)
			}
		})
	}
}

func TestSSEIsDone(t *testing.T) {
	tests := []struct {
		name    string
		payload string
		want    bool
	}{
		{name: "terminator", payload: "[DONE]", want: true},
		{name: "terminator with padding", payload: " [DONE] ", want: true},
		{name: "json", payload: `{"a":1}`, want: false},
		{name: "empty", payload: "", want: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := SSEIsDone([]byte(tt.payload)); got != tt.want {
				t.Fatalf("SSEIsDone(%q) = %v, want %v", tt.payload, got, tt.want)
			}
		})
	}
}

// TestSSEErrorStatus maps a mid-stream error frame to the HTTP status it
// names: the OpenAI envelope's numeric code, the Responses error event's
// string code, or the Anthropic error type. A frame that names no usable
// status is a server error.
// An error frame is recognised in both forms model servers stream: the OpenAI
// envelope with a top-level error object (chat, text, generate) and a typed
// error event (Responses, Messages). It reports the status it names, and any
// other data frame reports 0.
func TestSSEPayloadErrorStatus(t *testing.T) {
	tests := []struct {
		name    string
		payload string
		want    int
	}{
		{"openai_numeric_code", `{"error":{"message":"m","type":"BadRequestError","code":400}}`, http.StatusBadRequest},
		{"openai_5xx_code", `{"error":{"message":"m","type":"InternalServerError","code":500}}`, http.StatusInternalServerError},
		{"openai_code_out_of_range", `{"error":{"message":"m","code":200}}`, http.StatusInternalServerError},
		{"openai_no_code", `{"error":{"message":"m"}}`, http.StatusInternalServerError},
		{"vllm_chat_error", `{"error":{"message":"Internal server error","type":"InternalServerError","param":null,"code":500}}`, http.StatusInternalServerError},
		{"sglang_spaced_envelope", `{"error": {"message": "m", "type": "InternalServerError", "code": 503}}`, http.StatusServiceUnavailable},
		{"responses_string_code", `{"type":"error","code":"server_error","message":"m"}`, http.StatusInternalServerError},
		{"anthropic_overloaded", `{"type":"error","error":{"type":"overloaded_error","message":"m"}}`, http.StatusServiceUnavailable},
		{"anthropic_rate_limit", `{"type":"error","error":{"type":"rate_limit_error","message":"m"}}`, http.StatusTooManyRequests},
		{"anthropic_invalid_request", `{"type":"error","error":{"type":"invalid_request_error","message":"m"}}`, http.StatusBadRequest},
		{"anthropic_not_found", `{"type":"error","error":{"type":"not_found_error","message":"m"}}`, http.StatusNotFound},
		{"anthropic_api_error", `{"type":"error","error":{"type":"api_error","message":"m"}}`, http.StatusInternalServerError},
		{"anthropic_unknown_type", `{"type":"error","error":{"type":"some_new_error","message":"m"}}`, http.StatusInternalServerError},
		{"spaced_type_error_event", `{"type" : "error", "error": {"type": "overloaded_error", "message": "m"}}`, http.StatusServiceUnavailable},
		{"chat_chunk", `{"id":"c","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}`, 0},
		{"generated_error_token", `{"id":"c","choices":[{"index":0,"delta":{"content":"error"}}]}`, 0},
		{"content_quoting_error", `{"id":"c","choices":[{"index":0,"delta":{"content":"\"error\": {}"}}]}`, 0},
		{"finish_reason_error", `{"id":"c","choices":[{"index":0,"delta":{},"finish_reason":"error"}]}`, 0},
		{"null_error_field", `{"id":"c","choices":[],"error":null}`, 0},
		{"responses_lifecycle_event", `{"type":"response.completed","response":{"id":"r","status":"completed","error":null}}`, 0},
		{"responses_failed_event", `{"type":"response.failed","response":{"status":"failed","error":{"code":"server_error"}}}`, 0},
		{"not_json", `"error" {`, 0},
		{"done", `[DONE]`, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := SSEPayloadErrorStatus([]byte(tt.payload)); got != tt.want {
				t.Fatalf("SSEPayloadErrorStatus(%s) = %d, want %d", tt.payload, got, tt.want)
			}
		})
	}
}

func TestSSEChunkErrorStatus(t *testing.T) {
	tests := []struct {
		name  string
		chunk string
		want  int
	}{
		{"error_after_reply_chunk", "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: {\"error\":{\"message\":\"m\",\"code\":500}}\n\ndata: [DONE]\n\n", http.StatusInternalServerError},
		{"crlf_lines", "data: {\"error\":{\"message\":\"m\",\"code\":400}}\r\n\r\n", http.StatusBadRequest},
		{"anthropic_error_event", "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"m\"}}\n\n", http.StatusServiceUnavailable},
		{"event_name_only", "event: error\n", 0},
		{"error_object_outside_data_line", ": {\"error\":{\"code\":500}}\n", 0},
		{"no_error", "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n", 0},
		{"empty", "", 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := SSEChunkErrorStatus([]byte(tt.chunk)); got != tt.want {
				t.Fatalf("SSEChunkErrorStatus(%q) = %d, want %d", tt.chunk, got, tt.want)
			}
		})
	}
}

func TestSSEOpeningBeforeContent(t *testing.T) {
	longComment := ": " + strings.Repeat("x", 4<<20)
	const (
		created    = "event: response.created\ndata: {\"type\":\"response.created\"}\n\n"
		queued     = "event: response.queued\ndata: {\"type\":\"response.queued\"}\n\n"
		inProgress = "event: response.in_progress\ndata: {\"type\":\"response.in_progress\"}\n\n"
		itemAdded  = "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\"}\n\n"
	)
	crlf := func(s string) string { return strings.ReplaceAll(s, "\n", "\r\n") }
	bytewise := func(s string) []string { return strings.Split(s, "") }
	tests := []struct {
		name   string
		chunks []string
		want   []bool
	}{
		{"keepalive", []string{": keepalive\n\n"}, []bool{true}},
		{"keepalives", []string{": keepalive\n\n: keepalive\n\n"}, []bool{true}},
		{"crlf_keepalive", []string{": keepalive\r\n\r\n"}, []bool{true}},
		{"blank_lines", []string{"\n\r\n"}, []bool{true}},
		{"empty", []string{""}, []bool{true}},
		{"keepalive_split_in_comment", []string{": keep", "alive\n\n", "data: {}\n\n"}, []bool{true, true, false}},
		{"keepalive_split_at_colon", []string{":", " keepalive\n\n"}, []bool{true, true}},
		{"crlf_split", []string{": keepalive\r", "\n\r", "\n"}, []bool{true, true, true}},
		{"cr_keepalive", []string{": keepalive\r\r"}, []bool{true}},
		{"cr_keepalive_then_data", []string{": keepalive\r\r", "data: {}\n\n"}, []bool{true, false}},
		{"cr_ends_comment_before_data", []string{": keepalive\rdata: {}\n"}, []bool{false}},
		{"cr_split_before_data", []string{": keepalive\r", "data: {}\n"}, []bool{true, false}},
		{"blank_lines_then_data", []string{"\n\n\r\n\r", "\r", "data: {}\n"}, []bool{true, true, false}},
		{"long_comment_split", []string{longComment, "\n\n", "data: {}\n\n"}, []bool{true, true, false}},
		{"data_line", []string{"data: {}\n\n"}, []bool{false}},
		{"keepalive_then_data", []string{": keepalive\n\ndata: {}\n\n"}, []bool{false}},
		{"event_line", []string{"event: message_start\n"}, []bool{false}},
		{"partial_data_line", []string{"da", "ta: {}\n\n"}, []bool{false, false}},
		{"long_data_line", []string{"data: " + strings.Repeat("x", 4<<20) + "\n\n"}, []bool{false}},
		{"comment_after_data", []string{"data: {}\n\n", ": keepalive\n\n"}, []bool{false, false}},
		{"carriage_return_then_data", []string{"\r", "data: {}\n"}, []bool{true, false}},
		{"space_before_colon", []string{" : keepalive\n"}, []bool{false}},
		{"responses_events", []string{created, queued, inProgress, itemAdded}, []bool{true, true, true, false}},
		{"responses_events_in_one_chunk", []string{created + inProgress, itemAdded}, []bool{true, false}},
		{"responses_events_and_content_in_one_chunk", []string{created + inProgress + itemAdded}, []bool{false}},
		{"responses_event_then_keepalive", []string{created, ": keepalive\n\n", itemAdded}, []bool{true, true, false}},
		{"responses_event_after_content", []string{itemAdded, inProgress}, []bool{false, false}},
		{"responses_event_ends_the_stream", []string{created, "event: response.failed\ndata: {}\n\n"}, []bool{true, false}},
		{"responses_event_without_space", []string{"event:response.created\ndata:{}\n\n", itemAdded}, []bool{true, false}},
		{"responses_event_crlf", []string{crlf(created + inProgress), crlf(itemAdded)}, []bool{true, false}},
		{"responses_event_crlf_split", []string{"event: response.created\r", "\ndata: {}\r", "\n\r", "\ndata: {}\r\n"}, []bool{true, true, true, false}},
		{"responses_event_cr", []string{"event: response.created\rdata: {}\r\r", "data: {}\r"}, []bool{true, false}},
		{"responses_event_split_in_data", []string{created[:40], created[40:] + inProgress[:50], inProgress[50:], itemAdded}, []bool{true, true, true, false}},
		{"responses_event_with_long_data", []string{"event: response.created\ndata: " + strings.Repeat("x", 4<<20), "\n\n", itemAdded}, []bool{true, true, false}},
		{"responses_event_with_two_data_lines", []string{"event: response.created\ndata: {\n", "data: }\n\n", itemAdded}, []bool{true, true, false}},
		{"responses_event_ended_before_data", []string{"event: response.created\n\n", "data: {}\n\n"}, []bool{true, false}},
		{"responses_event_bytewise", bytewise(created + inProgress), slices.Repeat([]bool{true}, len(created+inProgress))},
		{"responses_event_name_cut", []string{"event: response.", "output_text.delta\n"}, []bool{true, false}},
		{"responses_event_longer_name", []string{"event: response.created", ".more\n"}, []bool{true, false}},
		{"responses_event_shorter_name", []string{"event: response.create\n"}, []bool{false}},
		{"responses_type_without_event_line", []string{"data: {\"type\":\"response.created\"}\n\n"}, []bool{false}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var opening SSEOpening
			got := make([]bool, 0, len(tt.chunks))
			for _, chunk := range tt.chunks {
				got = append(got, opening.BeforeContent([]byte(chunk)))
			}
			if !slices.Equal(got, tt.want) {
				t.Fatalf("BeforeContent over %q = %v, want %v", tt.name, got, tt.want)
			}
		})
	}
}

// A healthy chunk that holds the name error is rejected before any decoding.
func TestSSEChunkErrorStatusHealthyChunkAllocs(t *testing.T) {
	tests := []struct {
		name  string
		chunk string
	}{
		{"generated_error_token", "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"error\"}}]}\n\n"},
		{"finish_reason_error", "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"error\"}]}\n\n"},
		{"responses_lifecycle_event", "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r\",\"status\":\"completed\",\"error\":null,\"output\":[]}}\n\n"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			chunk := []byte(tt.chunk)
			if allocs := testing.AllocsPerRun(100, func() { SSEChunkErrorStatus(chunk) }); allocs != 0 {
				t.Fatalf("SSEChunkErrorStatus allocated %v times, want 0", allocs)
			}
		})
	}
}

func TestSGLangGenerateAbortStatus(t *testing.T) {
	tests := []struct {
		name  string
		chunk string
		want  int
	}{
		{"queue_full", "data: {\"text\":\"\",\"output_ids\":[],\"meta_info\":{\"id\":\"r\",\"finish_reason\":{\"type\":\"abort\",\"status_code\":503,\"message\":\"The request queue is full.\"},\"completion_tokens\":0}}\n\ndata: [DONE]\n\n", http.StatusServiceUnavailable},
		{"input_over_kv_pool", "data: {\"text\":\"!\",\"output_ids\":[0],\"meta_info\":{\"id\":\"r\",\"finish_reason\":{\"type\":\"abort\",\"message\":\"Input length (6001 tokens) exceeds the maximum allowed length (4089 tokens).\",\"status_code\":400,\"err_type\":\"BadRequestError\"},\"prompt_tokens\":1,\"completion_tokens\":1}}\n\ndata: [DONE]\n\n", http.StatusBadRequest},
		{"abort_after_text", "data: {\"text\":\"hi\",\"output_ids\":[1],\"meta_info\":{\"id\":\"r\",\"finish_reason\":null}}\n\ndata: {\"text\":\"hi\",\"output_ids\":[],\"meta_info\":{\"id\":\"r\",\"finish_reason\":{\"type\":\"abort\",\"status_code\":500,\"message\":\"m\"}}}\n\n", http.StatusInternalServerError},
		{"spaced_crlf", "data: {\"text\": \"\", \"meta_info\": {\"finish_reason\": {\"type\": \"abort\", \"status_code\": 503}}}\r\n\r\n", http.StatusServiceUnavailable},
		{"batched_sample", "data: {\"text\":\"\",\"output_ids\":[],\"meta_info\":{\"id\":\"r\",\"finish_reason\":{\"type\":\"abort\",\"status_code\":503,\"message\":\"The request queue is full.\"},\"completion_tokens\":0},\"index\":1}\n\n", 0},
		{"abort_without_status", "data: {\"text\":\"hi\",\"meta_info\":{\"finish_reason\":{\"type\":\"abort\",\"message\":\"m\"}}}\n\n", 0},
		{"status_below_400", "data: {\"text\":\"hi\",\"meta_info\":{\"finish_reason\":{\"type\":\"abort\",\"status_code\":200}}}\n\n", 0},
		{"status_600", "data: {\"text\":\"hi\",\"meta_info\":{\"finish_reason\":{\"type\":\"abort\",\"status_code\":600}}}\n\n", 0},
		{"stop", "data: {\"text\":\"hi\",\"meta_info\":{\"finish_reason\":{\"type\":\"stop\",\"matched\":2}}}\n\n", 0},
		{"generated_text_quoting_abort", "data: {\"text\":\"\\\"type\\\":\\\"abort\\\",\\\"status_code\\\":503\",\"meta_info\":{\"finish_reason\":null}}\n\n", 0},
		{"abort_type_outside_finish_reason", "data: {\"type\":\"abort\",\"status_code\":503}\n\n", 0},
		{"abort_outside_data_line", ": {\"meta_info\":{\"finish_reason\":{\"type\":\"abort\",\"status_code\":503}}}\n", 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := SGLangGenerateAbortStatus([]byte(tt.chunk)); got != tt.want {
				t.Fatalf("SGLangGenerateAbortStatus(%q) = %d, want %d", tt.chunk, got, tt.want)
			}
		})
	}
}

func TestSGLangGenerateAbortStatusHealthyChunkAllocs(t *testing.T) {
	tests := []struct {
		name  string
		chunk string
	}{
		{"generated_text_quoting_abort", "data: {\"text\":\"he said \\\"abort\\\" twice\",\"output_ids\":[1],\"meta_info\":{\"id\":\"r\",\"finish_reason\":null}}\n\n"},
		{"stop", "data: {\"text\":\"hi\",\"output_ids\":[1],\"meta_info\":{\"id\":\"r\",\"finish_reason\":{\"type\":\"stop\",\"matched\":2}}}\n\n"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			chunk := []byte(tt.chunk)
			if allocs := testing.AllocsPerRun(100, func() { SGLangGenerateAbortStatus(chunk) }); allocs != 0 {
				t.Fatalf("SGLangGenerateAbortStatus allocated %v times, want 0", allocs)
			}
		})
	}
}

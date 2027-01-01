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

package contextlengthaware_test

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/contextlengthaware"
)

func TestAgentMessageCountsLikeUserMessage(t *testing.T) {
	ctx := t.Context()
	tokenPlugin, err := tokenproducer.PluginFactory("tok", json.NewDecoder(strings.NewReader(
		`{"backend":"estimate","estimate":{"calibratePromptTokens":true}}`,
	)), fwkplugin.NewEppHandle(ctx, nil))
	require.NoError(t, err)
	producer := tokenPlugin.(fwkrh.DataProducer)

	filterPlugin, err := contextlengthaware.Factory("ctx-filter", json.NewDecoder(strings.NewReader(
		`{"enableFiltering":true}`,
	)), nil)
	require.NoError(t, err)
	filter := filterPlugin.(*contextlengthaware.ContextLengthAware)
	endpoints := []scheduling.Endpoint{
		testEndpoint("small", "10.0.0.1", "0-512"),
		testEndpoint("large", "10.0.0.2", "513-8192"),
	}

	user := func(parts ...string) string {
		return `{"type":"message","role":"user","content":[` + strings.Join(parts, ",") + `]}`
	}
	inputText := func(s string) string { return fmt.Sprintf(`{"type":"input_text","text":%q}`, s) }
	encryptedText := func(s string) string {
		return fmt.Sprintf(`{"type":"encrypted_content","encrypted_content":%q}`, s)
	}
	item := func(kind string, parts ...string) string {
		return fmt.Sprintf(`{"type":%q,"content":[%s]}`, kind, strings.Join(parts, ","))
	}
	first, second := strings.Repeat("a", 2048), strings.Repeat("z", 2048)
	long := first + second
	const image = `{"type":"input_image","image_url":"https://example.com/image.png"}`
	const fileImage = `{"type":"input_image","file_id":"file-123"}`
	imageWithDetail := func(detail string) string {
		return strings.TrimSuffix(image, "}") + `,"detail":` + detail + "}"
	}

	estimateAndFilter := func(t *testing.T, item string) (*fwkrequest.TokenizedRequest, []string) {
		t.Helper()
		// Instructions leave tokens to calibrate even when the input item is skipped.
		wire := fmt.Sprintf(`{"model":"test-model","instructions":"seed","input":[%s]}`, item)
		parsed := parseWireRequest(t, "/v1/responses", []byte(wire))
		req := &scheduling.InferenceRequest{TargetModel: "test-model", Body: parsed.Body}
		require.NoError(t, producer.Produce(ctx, req, endpoints))
		require.NotNil(t, req.Body.TokenizedRequest)
		return req.Body.TokenizedRequest, endpointNames(filter.Filter(ctx, req, endpoints))
	}

	for _, tc := range []struct {
		name      string
		input     string
		control   string
		wantLarge bool
		wantScale float64
	}{
		{
			name: "input_text", input: item("agent_message", inputText(long)),
			control: user(inputText(long)), wantLarge: true, wantScale: 1,
		},
		{
			name: "encrypted_content", input: item("agent_message", encryptedText(long)),
			control: user(inputText(long)), wantLarge: true, wantScale: 1,
		},
		{
			name: "mixed_text", input: item("agent_message", inputText(first), encryptedText(second)),
			control: user(inputText(long)), wantLarge: true, wantScale: 1,
		},
		{
			name: "text_around_image", input: item("agent_message", inputText(first), image, encryptedText(second)),
			control: user(inputText(first), image, inputText(second)), wantLarge: true,
		},
		{
			name: "unknown_item", input: item("unknown_item", inputText(long)),
		},
		{
			name:  "malformed_part",
			input: item("agent_message", inputText(long), image, `{"type":"encrypted_content","encrypted_content":42}`),
		},
		{
			name:  "malformed_image",
			input: item("agent_message", inputText(long), `{"type":"input_image","image_url":42}`),
		},
		{
			name:  "numeric_image_detail",
			input: item("agent_message", inputText(long), imageWithDetail("42")),
		},
		{
			name:  "null_image_detail",
			input: item("agent_message", inputText(long), imageWithDetail("null")),
		},
		{
			name:  "unknown_image_detail",
			input: item("agent_message", inputText(long), imageWithDetail(`"medium"`)),
		},
		{
			name: "supported_image_details",
			input: item("agent_message", inputText(long), imageWithDetail(`"auto"`),
				imageWithDetail(`"low"`), imageWithDetail(`"high"`), imageWithDetail(`"original"`)),
			control: user(inputText(long), image, image, image, image), wantLarge: true,
		},
		{
			name:  "non_array_content",
			input: `{"type":"agent_message","content":{"type":"input_text","text":"ignored"}}`,
		},
		{
			name:  "non_object_part",
			input: item("agent_message", inputText(long), `"not an object"`),
		},
		{
			name:  "non_string_input_text",
			input: item("agent_message", inputText(long), `{"type":"input_text","text":42}`),
		},
		{
			name: "image_with_file_id_only", input: item("agent_message", inputText(long), fileImage),
			control: user(inputText(long), fileImage), wantLarge: true,
		},
		{
			name:  "image_without_url_or_file_id",
			input: item("agent_message", inputText(long), `{"type":"input_image"}`),
		},
		{
			name:  "unknown_part",
			input: item("agent_message", inputText(long), `{"type":"output_text","text":"not input text"}`),
		},
		{
			name:  "encrypted_reasoning",
			input: fmt.Sprintf(`{"type":"reasoning","encrypted_content":%q}`, long),
		},
		{
			name: "ordinary_message_encrypted_part", input: user(encryptedText(long)),
			control: user(),
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			control, controlEndpoints := estimateAndFilter(t, tc.control)
			wantEndpoints := []string{"small"}
			if tc.wantLarge {
				wantEndpoints = []string{"large"}
				require.Greater(t, control.TokenCount(), 512)
			} else {
				require.Positive(t, control.PromptTokenScale)
			}
			require.Equal(t, wantEndpoints, controlEndpoints)

			got, gotEndpoints := estimateAndFilter(t, tc.input)
			assert.Equal(t, control.TokenCount(), got.TokenCount(), "estimated token count")
			assert.Equal(t, controlEndpoints, gotEndpoints, "eligible endpoints")
			assert.Equal(t, tc.wantScale, got.PromptTokenScale)
			if control.TokenCount() == got.TokenCount() {
				assert.Equal(t, control.Prompts, got.Prompts, "token stream and image positions")
			}
		})
	}
}

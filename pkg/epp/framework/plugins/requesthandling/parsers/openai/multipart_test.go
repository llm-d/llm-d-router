/*
Copyright 2026 The Kubernetes Authors.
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

package openai

import (
	"bytes"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
)

const (
	formModelHeader = "--b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n"
	formPromptPart  = "--b\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\na cat\r\n"
	// The media holds near misses of the delimiter and of a model part.
	formFilePart = "--b\r\ncontent-type: audio/wav\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\n" +
		"\x00\xff\r\n--bx\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nalias\r\n-\r\n"
	// A file part that the transcriptions parser reads past.
	formOtherFilePart = "--b\r\nContent-Disposition: form-data; name=\"extra\"; filename=\"x\"\r\n\r\nextra\r\n"
	formEnd           = "--b--\r\n"
)

var formHeaders = map[string]string{
	":path":                     "/v1/audio/transcriptions",
	reqcommon.HeaderContentType: "multipart/form-data; boundary=b",
}

var formRewriteCases = []struct {
	name      string
	body      string
	wantModel string
	wantBody  string // for the target org/real-model
}{
	{
		name:      "model_before_file",
		body:      formModelHeader + "alias\r\n" + formPromptPart + formFilePart + formEnd,
		wantModel: "alias",
		wantBody:  formModelHeader + "org/real-model\r\n" + formPromptPart + formFilePart + formEnd,
	},
	{
		name:      "model_after_file",
		body:      formPromptPart + formFilePart + formModelHeader + "alias\r\n" + formEnd,
		wantModel: "alias",
		wantBody:  formPromptPart + formFilePart + formModelHeader + "org/real-model\r\n" + formEnd,
	},
	{
		name:      "last_of_repeated_models",
		body:      formModelHeader + "first\r\n" + formPromptPart + formModelHeader + "alias\r\n" + formFilePart + formEnd,
		wantModel: "alias",
		wantBody:  formModelHeader + "first\r\n" + formPromptPart + formModelHeader + "org/real-model\r\n" + formFilePart + formEnd,
	},
	{
		name:     "empty_model",
		body:     formModelHeader + "\r\n" + formFilePart + formEnd,
		wantBody: formModelHeader + "org/real-model\r\n" + formFilePart + formEnd,
	},
	{
		name:     "no_model",
		body:     formPromptPart + formFilePart + formEnd,
		wantBody: formPromptPart + formFilePart + formModelHeader + "org/real-model\r\n" + formEnd,
	},
	{
		name:     "no_model_and_unread_file_last",
		body:     formFilePart + formOtherFilePart + formEnd,
		wantBody: formFilePart + formOtherFilePart + formModelHeader + "org/real-model\r\n" + formEnd,
	},
	{
		// Model servers do not decode the value either.
		name: "quoted_printable_model",
		body: "--b\r\nContent-Transfer-Encoding: quoted-printable\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\norg=2Falias\r\n" +
			formFilePart + formEnd,
		wantModel: "org=2Falias",
		wantBody: "--b\r\nContent-Transfer-Encoding: quoted-printable\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\norg/real-model\r\n" +
			formFilePart + formEnd,
	},
	{
		name:      "preamble_with_delimiter_text",
		body:      "see --b\r\n--bx\r\n\r\n" + formModelHeader + "alias\r\n" + formFilePart + formEnd,
		wantModel: "alias",
		wantBody:  "see --b\r\n--bx\r\n\r\n" + formModelHeader + "org/real-model\r\n" + formFilePart + formEnd,
	},
	{
		name:      "lf_line_endings",
		body:      strings.ReplaceAll(formPromptPart+formModelHeader+"alias\r\n"+formEnd, "\r\n", "\n"),
		wantModel: "alias",
		wantBody:  strings.ReplaceAll(formPromptPart+formModelHeader+"org/real-model\r\n"+formEnd, "\r\n", "\n"),
	},
}

func rewriteFormModel(t *testing.T, payload request.RequestPayload, model string) []byte {
	t.Helper()
	marshalable, ok := payload.(request.MarshalablePayload)
	if !ok {
		t.Fatalf("Payload = %T, want a MarshalablePayload", payload)
	}
	rewritten, err := NewOpenAIParser().RewriteModelName(marshalable, model)
	if err != nil {
		t.Fatal(err)
	}
	wire, err := rewritten.Marshal()
	if err != nil {
		t.Fatal(err)
	}
	return wire
}

func TestOpenAIParser_RewriteModelNameMultipart(t *testing.T) {
	for _, tt := range formRewriteCases {
		t.Run(tt.name, func(t *testing.T) {
			body := []byte(tt.body)
			parsed, err := NewOpenAIParser().ParseRequest(t.Context(), body, formHeaders)
			if err != nil {
				t.Fatal(err)
			}
			if parsed.Body.Model != tt.wantModel {
				t.Errorf("Model = %q, want %q", parsed.Body.Model, tt.wantModel)
			}
			got := rewriteFormModel(t, parsed.Body.Payload, "org/real-model")
			if diff := cmp.Diff(tt.wantBody, string(got)); diff != "" {
				t.Errorf("rewritten form mismatch (-want +got):\n%s", diff)
			}
			if string(body) != tt.body {
				t.Error("the received body was modified")
			}
		})
	}
}

// FuzzOpenAIParser_RewriteModelNameMultipart checks that the model position
// agrees with the multipart reader: a rewritten form parses to the new model
// and otherwise to the same fields and media.
func FuzzOpenAIParser_RewriteModelNameMultipart(f *testing.F) {
	for _, tt := range formRewriteCases {
		f.Add([]byte(tt.body))
	}
	f.Fuzz(func(t *testing.T, body []byte) {
		parsed, err := NewOpenAIParser().ParseRequest(t.Context(), body, formHeaders)
		if err != nil {
			t.Skip()
		}
		payload, ok := parsed.Body.Payload.(request.MultipartPayload)
		if !ok {
			t.Fatalf("Payload = %T, want MultipartPayload", parsed.Body.Payload)
		}
		if got := string(payload.Body[payload.ModelStart:payload.ModelEnd]); got != parsed.Body.Model {
			t.Fatalf("model at recorded position = %q, want %q", got, parsed.Body.Model)
		}
		// ParseRequest also accepts a body without parts, and delimiters without the
		// CRLF that RFC 2046 puts before them.
		if payload.ModelEnd == 0 || !bytes.HasPrefix(payload.Body[payload.ModelEnd:], []byte("\r\n--b")) {
			t.Skip()
		}
		reparsed, err := NewOpenAIParser().ParseRequest(t.Context(), rewriteFormModel(t, payload, "org/real-model"), formHeaders)
		if err != nil {
			t.Fatalf("rewritten form is not accepted: %v", err)
		}
		if reparsed.Body.Model != "org/real-model" {
			t.Errorf("Model = %q, want org/real-model", reparsed.Body.Model)
		}
		if diff := cmp.Diff(parsed.Body.Transcriptions, reparsed.Body.Transcriptions); diff != "" {
			t.Errorf("Transcriptions mismatch (-original +rewritten):\n%s", diff)
		}
	})
}

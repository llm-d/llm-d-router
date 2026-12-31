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

package openai

import (
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
)

const (
	conversationsPath = "/v1/conversations"
	speechPath        = "/v1/audio/speech"
	audioGeneratePath = "/v1/audio/generate"
	imagesPath        = "/v1/images/generations"
)

// withRepeatedKey returns body with a repeated key, which the one-scan decode
// leaves to the typed decode.
func withRepeatedKey(body string) string {
	repeated := strings.TrimSuffix(body, "}") + `,"zz":1,"zz":1}`
	return strings.Replace(repeated, "{,", "{", 1)
}

// The one-scan decode of an accepted body gives what the typed decode gives.
func TestParseRequest_OtherRoutesMatchTypedDecode(t *testing.T) {
	parser := NewOpenAIParser()
	for _, tc := range []struct{ name, path, body string }{
		{"conversations_message", conversationsPath, `{"items":[{"type":"message","role":"user","content":"hi"}]}`},
		{"conversations_all_fields", conversationsPath, `{"items":[{"role":"user","content":[{"type":"input_text","text":"a"}]},{"role":"assistant","content":"b"}],"metadata":{"k":1,"o":{"a":[1.5]}},"cache_salt":"s"}`},
		{"conversations_null_fields", conversationsPath, `{"items":[{"role":"user"}],"metadata":null,"cache_salt":null}`},
		{"speech_text", speechPath, `{"input":"text"}`},
		{"speech_empty_text", speechPath, `{"input":""}`},
		{"speech_escapes_and_unicode", speechPath, `{"input":"a\"b\\n\u00e9\ud83d\ude00\ud800 é😀","instructions":"\u00e9"}`},
		{"speech_all_fields", speechPath, `{"input":"text","instructions":"slowly","ref_text":"r","cache_salt":"s","voice":"v","language":"en","task_type":"t",` +
			`"ref_audio":"data:audio/wav;base64,AAAA","ref_audio_2":"data:audio/wav;base64,BBBB","references":[{"a":1}],"ref_audio_codes":[[1,2]],` +
			`"extra_params":{"e":1.5},"speaker_embedding":[0.1],"x_vector_only_mode":true}`},
		{"speech_null_fields", speechPath, `{"input":"text","instructions":null,"ref_text":null,"cache_salt":null,"voice":null,"speaker":null,"language":null,"task_type":null,` +
			`"ref_audio":null,"ref_audio_2":null,"references":null,"ref_audio_codes":null,"extra_params":null,"speaker_embedding":null,"x_vector_only_mode":null}`},
		{"speech_voice_object", speechPath, `{"input":"text","voice":{"id":"v"}}`},
		{"speech_voice_object_with_null_id", speechPath, `{"input":"text","voice":{"id":null}}`},
		{"speech_speaker", speechPath, `{"input":"text","speaker":"v"}`},
		{"speech_voice_wins_over_speaker", speechPath, `{"input":"text","speaker":7,"voice":"v"}`},
		{"speech_null_voice_wins_over_speaker", speechPath, `{"input":"text","speaker":"s","voice":null}`},
		{"speech_scalar_conditioning", speechPath, `{"input":"text","references":"r","extra_params":1,"x_vector_only_mode":false}`},
		{"speech_ref_audio_object", speechPath, `{"input":"text","ref_audio":{"url":"u"},"stream":true}`},
		{"audio_generate_text", audioGeneratePath, `{"input":"rain","negative_prompt":"wind"}`},
		{"audio_generate_empty_text", audioGeneratePath, `{"input":"","negative_prompt":null}`},
		{"images_prompt", imagesPath, `{"prompt":"a cat"}`},
		{"images_all_fields", imagesPath, `{"prompt":"a cat","n":2,"size":"1024x1024","num_inference_steps":20,"layers":3,"resolution":640,"negative_prompt":"dog"}`},
		{"images_null_fields", imagesPath, `{"prompt":"a cat","n":null,"size":null,"num_inference_steps":null,"layers":null,"resolution":null,"negative_prompt":null}`},
		{"images_other_layer_and_resolution_forms", imagesPath, `{"prompt":"a cat","layers":"2","resolution":{"w":1}}`},
		{"images_ignored_layer_and_resolution_forms", imagesPath, `{"prompt":"a cat","layers":1.5,"resolution":[1]}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			headers := map[string]string{":path": tc.path}
			got, err := parser.ParseRequest(t.Context(), []byte(tc.body), headers)
			if err != nil {
				t.Fatalf("ParseRequest() error = %v", err)
			}
			want, err := parser.ParseRequest(t.Context(), []byte(withRepeatedKey(tc.body)), headers)
			if err != nil {
				t.Fatalf("typed decode error = %v", err)
			}
			wantPayload, _ := want.Body.Payload.AsMap()
			delete(wantPayload, "zz")
			want.Body.RawBody = got.Body.RawBody
			if diff := cmp.Diff(want.Body, got.Body); diff != "" {
				t.Errorf("ParseRequest() mismatch (-typed +got):\n%s", diff)
			}
		})
	}
}

// Both decodes reject a body with the same error.
func TestParseRequest_OtherRoutesKeepErrors(t *testing.T) {
	const (
		noItems       = "error extracting request body: invalid conversations request: must have items field"
		noSpeechInput = "error extracting request body: invalid text to speech request: must have string input field"
		noAudioInput  = "error extracting request body: invalid audio generate request: must have string input field"
		noImagePrompt = "error extracting request body: invalid images generations request: must have prompt field"
	)
	parser := NewOpenAIParser()
	for _, tc := range []struct{ name, path, body, wantErr string }{
		{"conversations_no_items", conversationsPath, `{}`, noItems},
		{"conversations_empty_items", conversationsPath, `{"items":[]}`, noItems},
		{"conversations_null_items", conversationsPath, `{"items":null}`, noItems},
		{"conversations_items_string", conversationsPath, `{"items":"hi"}`, "error extracting request body: invalid conversations request: items: cannot unmarshal string into array"},
		{"conversations_items_object", conversationsPath, `{"items":{"role":"user"}}`, "error extracting request body: invalid conversations request: items: cannot unmarshal object into array"},
		{"conversations_role_number", conversationsPath, `{"items":[{"role":5}]}`, "error extracting request body: invalid conversations request: items.0.role: cannot unmarshal number into string"},
		{"conversations_metadata_string", conversationsPath, `{"items":[{"role":"user"}],"metadata":"m"}`, "error extracting request body: invalid conversations request: metadata: cannot unmarshal string into object"},
		{"conversations_cache_salt_number", conversationsPath, `{"items":[{"role":"user"}],"cache_salt":5}`, "error extracting request body: invalid conversations request: cache_salt: cannot unmarshal number into string"},
		{"speech_no_input", speechPath, `{"voice":"v"}`, noSpeechInput},
		{"speech_null_input", speechPath, `{"input":null}`, noSpeechInput},
		{"speech_number_input", speechPath, `{"input":5}`, "error extracting request body: invalid text to speech request: input: cannot unmarshal number into string"},
		{"speech_array_input", speechPath, `{"input":["a"]}`, "error extracting request body: invalid text to speech request: input: cannot unmarshal array into string"},
		{"speech_instructions_number", speechPath, `{"input":"text","instructions":5}`, "error extracting request body: invalid text to speech request: instructions: cannot unmarshal number into string"},
		{"speech_ref_text_array", speechPath, `{"input":"text","ref_text":["r"]}`, "error extracting request body: invalid text to speech request: ref_text: cannot unmarshal array into string"},
		{"speech_voice_number", speechPath, `{"input":"text","voice":5}`, "error extracting request body: invalid text to speech request: voice must be a string or an object with an id"},
		{"speech_voice_array", speechPath, `{"input":"text","voice":["v"]}`, "error extracting request body: invalid text to speech request: voice must be a string or an object with an id"},
		{"speech_voice_object_without_id", speechPath, `{"input":"text","voice":{"name":"v"}}`, "error extracting request body: invalid text to speech request: a voice object must have an id"},
		{"speech_speaker_id_number", speechPath, `{"input":"text","speaker":{"id":5}}`, "error extracting request body: invalid text to speech request: a voice object's id must be a string"},
		{"speech_x_vector_only_mode_string", speechPath, `{"input":"text","x_vector_only_mode":"true"}`, "error extracting request body: invalid text to speech request: x_vector_only_mode: cannot unmarshal string into bool"},
		{"audio_generate_no_input", audioGeneratePath, `{"negative_prompt":"wind"}`, noAudioInput},
		{"audio_generate_null_input", audioGeneratePath, `{"input":null}`, noAudioInput},
		{"audio_generate_number_input", audioGeneratePath, `{"input":5}`, "error extracting request body: invalid audio generate request: input: cannot unmarshal number into string"},
		{"audio_generate_negative_prompt_array", audioGeneratePath, `{"input":"rain","negative_prompt":["w"]}`, "error extracting request body: invalid audio generate request: negative_prompt: cannot unmarshal array into string"},
		{"images_no_prompt", imagesPath, `{"n":1}`, noImagePrompt},
		{"images_empty_prompt", imagesPath, `{"prompt":""}`, noImagePrompt},
		{"images_null_prompt", imagesPath, `{"prompt":null}`, noImagePrompt},
		{"images_number_prompt", imagesPath, `{"prompt":5}`, "error extracting request body: invalid images generations request: prompt: cannot unmarshal number into string"},
		{"images_array_prompt", imagesPath, `{"prompt":["a cat"]}`, "error extracting request body: invalid images generations request: prompt: cannot unmarshal array into string"},
		{"images_n_string", imagesPath, `{"prompt":"a cat","n":"2"}`, "error extracting request body: invalid images generations request: n: cannot unmarshal string into int64"},
		{"images_n_fraction", imagesPath, `{"prompt":"a cat","n":1.5}`, "error extracting request body: invalid images generations request: n: cannot unmarshal number 1.5 into int64"},
		{"images_steps_above_int64", imagesPath, `{"prompt":"a cat","num_inference_steps":9223372036854775808}`, "error extracting request body: invalid images generations request: num_inference_steps: cannot unmarshal number 9223372036854775808 into int64"},
		{"images_size_number", imagesPath, `{"prompt":"a cat","size":1024}`, "error extracting request body: invalid images generations request: size: cannot unmarshal number into string"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, body := range []string{tc.body, withRepeatedKey(tc.body)} {
				_, err := parser.ParseRequest(t.Context(), []byte(body), map[string]string{":path": tc.path})
				if err == nil || err.Error() != tc.wantErr {
					t.Errorf("ParseRequest(%s) error = %v, want %s", body, err, tc.wantErr)
				}
			}
		})
	}
}

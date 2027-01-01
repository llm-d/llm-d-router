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

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

// typedDecodeBody returns body with a repeated key, which the one-scan decode
// leaves to the typed decode.
func typedDecodeBody(body string) string {
	repeated := strings.TrimSuffix(body, "}") + `,"zz":1,"zz":1}`
	return strings.Replace(repeated, "{,", "{", 1)
}

// The one-scan decode of an accepted body gives what the typed decode gives.
func TestParseRequest_OneScanMatchesTypedDecode(t *testing.T) {
	parser := NewOpenAIParser()
	for _, tc := range []struct{ name, path, body string }{
		{"completions_text", reqcommon.PathCompletions, `{"prompt":"text"}`},
		{"completions_empty_prompt_with_embeds", reqcommon.PathCompletions, `{"prompt":"","prompt_embeds":["e"]}`},
		{"completions_escapes_and_unicode", reqcommon.PathCompletions, `{"prompt":"a\"b\\n\u00e9\ud83d\ude00\ud800 é😀"}`},
		{"completions_text_array", reqcommon.PathCompletions, `{"prompt":["a","b"],"cache_salt":"s","echo":true}`},
		{"completions_token_ids", reqcommon.PathCompletions, `{"prompt":[1,2,3],"echo":false}`},
		{"completions_token_id_arrays", reqcommon.PathCompletions, `{"prompt":[[1,2],[3]],"stream":true}`},
		{"completions_other_number_forms", reqcommon.PathCompletions, `{"prompt":[1.0,2e0]}`},
		{"completions_case_variant_next_to_prompt", reqcommon.PathCompletions, `{"prompt":"text","Prompt":"other"}`},
		{"completions_null_fields", reqcommon.PathCompletions, `{"prompt":"text","cache_salt":null,"echo":null}`},
		{"completions_echo_string", reqcommon.PathCompletions, `{"prompt":"text","echo":"true"}`},
		{"completions_echo_number", reqcommon.PathCompletions, `{"prompt":"text","echo":1}`},
		{"completions_echo_array", reqcommon.PathCompletions, `{"prompt":"text","echo":[true]}`},
		{"completions_other_fields", reqcommon.PathCompletions, `{"prompt":"text","model":7,"max_tokens":3}`},
		{"embeddings_text", reqcommon.PathEmbeddings, `{"input":"text","cache_salt":"s"}`},
		{"embeddings_escapes_and_unicode", reqcommon.PathEmbeddings, `{"input":"a\"b\\n\u00e9\ud83d\ude00\ud800 é😀"}`},
		{"embeddings_text_array", reqcommon.PathEmbeddings, `{"input":["a","b"]}`},
		{"embeddings_token_ids", reqcommon.PathEmbeddings, `{"input":[1,2,3]}`},
		{"embeddings_token_id_arrays", reqcommon.PathEmbeddings, `{"input":[[1,2],[3]]}`},
		{"embeddings_conversation_as_input", reqcommon.PathEmbeddings, `{"input":[{"role":"user","content":"hi"}]}`},
		{"embeddings_conversations_as_input", reqcommon.PathEmbeddings, `{"input":[[{"role":"user","content":"hi"}],[{"role":"user","content":[{"type":"text","text":"x"}]}]]}`},
		{"embeddings_messages_win_over_input", reqcommon.PathEmbeddings, `{"messages":[{"role":"user","content":"hi"}],"input":"text"}`},
		{"embeddings_empty_messages", reqcommon.PathEmbeddings, `{"messages":[],"input":"text"}`},
		{"embeddings_null_messages", reqcommon.PathEmbeddings, `{"messages":null,"input":[1,2]}`},
		{"conversations_message", reqcommon.PathConversations, `{"items":[{"type":"message","role":"user","content":"hi"}]}`},
		{"conversations_all_fields", reqcommon.PathConversations, `{"items":[{"role":"user","content":[{"type":"input_text","text":"a"}]},{"role":"assistant","content":"b"}],"metadata":{"k":1,"o":{"a":[1.5]}},"cache_salt":"s"}`},
		{"conversations_null_fields", reqcommon.PathConversations, `{"items":[{"role":"user"}],"metadata":null,"cache_salt":null}`},
		{"speech_text", reqcommon.PathAudioSpeech, `{"input":"text"}`},
		{"speech_empty_text", reqcommon.PathAudioSpeech, `{"input":""}`},
		{"speech_escapes_and_unicode", reqcommon.PathAudioSpeech, `{"input":"a\"b\\n\u00e9\ud83d\ude00\ud800 é😀","instructions":"\u00e9"}`},
		{"speech_all_fields", reqcommon.PathAudioSpeech, `{"input":"text","instructions":"slowly","ref_text":"r","cache_salt":"s","voice":"v","language":"en","task_type":"t",` +
			`"ref_audio":"data:audio/wav;base64,AAAA","ref_audio_2":"data:audio/wav;base64,BBBB","references":[{"a":1}],"ref_audio_codes":[[1,2]],` +
			`"extra_params":{"e":1.5},"speaker_embedding":[0.1],"x_vector_only_mode":true}`},
		{"speech_null_fields", reqcommon.PathAudioSpeech, `{"input":"text","instructions":null,"ref_text":null,"cache_salt":null,"voice":null,"speaker":null,"language":null,"task_type":null,` +
			`"ref_audio":null,"ref_audio_2":null,"references":null,"ref_audio_codes":null,"extra_params":null,"speaker_embedding":null,"x_vector_only_mode":null}`},
		{"speech_voice_object", reqcommon.PathAudioSpeech, `{"input":"text","voice":{"id":"v"}}`},
		{"speech_voice_object_with_null_id", reqcommon.PathAudioSpeech, `{"input":"text","voice":{"id":null}}`},
		{"speech_speaker", reqcommon.PathAudioSpeech, `{"input":"text","speaker":"v"}`},
		{"speech_voice_wins_over_speaker", reqcommon.PathAudioSpeech, `{"input":"text","speaker":7,"voice":"v"}`},
		{"speech_null_voice_wins_over_speaker", reqcommon.PathAudioSpeech, `{"input":"text","speaker":"s","voice":null}`},
		{"speech_scalar_conditioning", reqcommon.PathAudioSpeech, `{"input":"text","references":"r","extra_params":1,"x_vector_only_mode":false}`},
		{"speech_ref_audio_object", reqcommon.PathAudioSpeech, `{"input":"text","ref_audio":{"url":"u"},"stream":true}`},
		{"audio_generate_text", reqcommon.PathAudioGenerate, `{"input":"rain","negative_prompt":"wind"}`},
		{"audio_generate_empty_text", reqcommon.PathAudioGenerate, `{"input":"","negative_prompt":null}`},
		{"images_prompt", reqcommon.PathImagesGenerations, `{"prompt":"a cat"}`},
		{"images_all_fields", reqcommon.PathImagesGenerations, `{"prompt":"a cat","n":2,"size":"1024x1024","num_inference_steps":20,"layers":3,"resolution":640,"negative_prompt":"dog"}`},
		{"images_null_fields", reqcommon.PathImagesGenerations, `{"prompt":"a cat","n":null,"size":null,"num_inference_steps":null,"layers":null,"resolution":null,"negative_prompt":null}`},
		{"images_other_layer_and_resolution_forms", reqcommon.PathImagesGenerations, `{"prompt":"a cat","layers":"2","resolution":{"w":1}}`},
		{"images_ignored_layer_and_resolution_forms", reqcommon.PathImagesGenerations, `{"prompt":"a cat","layers":1.5,"resolution":[1]}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			headers := map[string]string{":path": tc.path}
			got, err := parser.ParseRequest(t.Context(), []byte(tc.body), headers)
			if err != nil {
				t.Fatalf("ParseRequest() error = %v", err)
			}
			want, err := parser.ParseRequest(t.Context(), []byte(typedDecodeBody(tc.body)), headers)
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
func TestParseRequest_OneScanKeepsErrors(t *testing.T) {
	const (
		noPrompt      = "error extracting request body: invalid completions request: must have prompt field"
		noInput       = "error extracting request body: invalid embeddings request: must have input or messages field"
		noItems       = "error extracting request body: invalid conversations request: must have items field"
		noSpeechInput = "error extracting request body: invalid text to speech request: must have string input field"
		noAudioInput  = "error extracting request body: invalid audio generate request: must have string input field"
		noImagePrompt = "error extracting request body: invalid images generations request: must have prompt field"
	)
	parser := NewOpenAIParser()
	for _, tc := range []struct{ name, path, body, wantErr string }{
		{"completions_negative_token_id", reqcommon.PathCompletions, `{"prompt":[-1]}`, noPrompt},
		{"completions_fractional_token_id", reqcommon.PathCompletions, `{"prompt":[1.5]}`, noPrompt},
		{"completions_mixed_array", reqcommon.PathCompletions, `{"prompt":[1,"a"]}`, noPrompt},
		{"completions_empty_array", reqcommon.PathCompletions, `{"prompt":[]}`, noPrompt},
		{"completions_null_prompt", reqcommon.PathCompletions, `{"prompt":null}`, noPrompt},
		{"completions_number_prompt", reqcommon.PathCompletions, `{"prompt":5}`, noPrompt},
		{"completions_object_prompt", reqcommon.PathCompletions, `{"prompt":{"a":1}}`, noPrompt},
		{"completions_case_variant_only", reqcommon.PathCompletions, `{"Prompt":"text"}`, noPrompt},
		{"completions_cache_salt_number", reqcommon.PathCompletions, `{"prompt":"text","cache_salt":5}`, "error extracting request body: invalid completions request: cache_salt: cannot unmarshal number into string"},
		{"completions_cache_salt_array", reqcommon.PathCompletions, `{"prompt":"text","cache_salt":["s"]}`, "error extracting request body: invalid completions request: cache_salt: cannot unmarshal array into string"},
		{"embeddings_empty_text", reqcommon.PathEmbeddings, `{"input":""}`, noInput},
		{"embeddings_fractional_token_id", reqcommon.PathEmbeddings, `{"input":[1.5]}`, noInput},
		{"embeddings_mixed_array", reqcommon.PathEmbeddings, `{"input":[1,"a"]}`, noInput},
		{"embeddings_empty_array", reqcommon.PathEmbeddings, `{"input":[]}`, noInput},
		{"embeddings_null_input", reqcommon.PathEmbeddings, `{"input":null}`, noInput},
		{"embeddings_number_input", reqcommon.PathEmbeddings, `{"input":5}`, noInput},
		{"embeddings_object_input", reqcommon.PathEmbeddings, `{"input":{"a":1}}`, noInput},
		{"embeddings_case_variant_only", reqcommon.PathEmbeddings, `{"Input":"text"}`, noInput},
		{"embeddings_nested_empty_messages", reqcommon.PathEmbeddings, `{"messages":[[]]}`, noInput},
		{"embeddings_messages_string", reqcommon.PathEmbeddings, `{"messages":"m","input":"text"}`, noInput},
		{"embeddings_messages_object", reqcommon.PathEmbeddings, `{"messages":{"role":"user"}}`, noInput},
		{"embeddings_role_number", reqcommon.PathEmbeddings, `{"messages":[{"role":5}],"input":"text"}`, "error extracting request body: invalid embeddings request: 0.role: cannot unmarshal number into string"},
		{"embeddings_cache_salt_number", reqcommon.PathEmbeddings, `{"input":"text","cache_salt":5}`, "error extracting request body: invalid embeddings request: cache_salt: cannot unmarshal number into string"},
		{"embeddings_cache_salt_array", reqcommon.PathEmbeddings, `{"input":"text","cache_salt":["s"]}`, "error extracting request body: invalid embeddings request: cache_salt: cannot unmarshal array into string"},
		{"embeddings_no_fields", reqcommon.PathEmbeddings, `{}`, noInput},
		{"conversations_no_items", reqcommon.PathConversations, `{}`, noItems},
		{"conversations_empty_items", reqcommon.PathConversations, `{"items":[]}`, noItems},
		{"conversations_null_items", reqcommon.PathConversations, `{"items":null}`, noItems},
		{"conversations_items_string", reqcommon.PathConversations, `{"items":"hi"}`, "error extracting request body: invalid conversations request: items: cannot unmarshal string into array"},
		{"conversations_items_object", reqcommon.PathConversations, `{"items":{"role":"user"}}`, "error extracting request body: invalid conversations request: items: cannot unmarshal object into array"},
		{"conversations_role_number", reqcommon.PathConversations, `{"items":[{"role":5}]}`, "error extracting request body: invalid conversations request: items.0.role: cannot unmarshal number into string"},
		{"conversations_metadata_string", reqcommon.PathConversations, `{"items":[{"role":"user"}],"metadata":"m"}`, "error extracting request body: invalid conversations request: metadata: cannot unmarshal string into object"},
		{"conversations_cache_salt_number", reqcommon.PathConversations, `{"items":[{"role":"user"}],"cache_salt":5}`, "error extracting request body: invalid conversations request: cache_salt: cannot unmarshal number into string"},
		{"speech_no_input", reqcommon.PathAudioSpeech, `{"voice":"v"}`, noSpeechInput},
		{"speech_null_input", reqcommon.PathAudioSpeech, `{"input":null}`, noSpeechInput},
		{"speech_number_input", reqcommon.PathAudioSpeech, `{"input":5}`, "error extracting request body: invalid text to speech request: input: cannot unmarshal number into string"},
		{"speech_array_input", reqcommon.PathAudioSpeech, `{"input":["a"]}`, "error extracting request body: invalid text to speech request: input: cannot unmarshal array into string"},
		{"speech_instructions_number", reqcommon.PathAudioSpeech, `{"input":"text","instructions":5}`, "error extracting request body: invalid text to speech request: instructions: cannot unmarshal number into string"},
		{"speech_ref_text_array", reqcommon.PathAudioSpeech, `{"input":"text","ref_text":["r"]}`, "error extracting request body: invalid text to speech request: ref_text: cannot unmarshal array into string"},
		{"speech_voice_number", reqcommon.PathAudioSpeech, `{"input":"text","voice":5}`, "error extracting request body: invalid text to speech request: voice must be a string or an object with an id"},
		{"speech_voice_array", reqcommon.PathAudioSpeech, `{"input":"text","voice":["v"]}`, "error extracting request body: invalid text to speech request: voice must be a string or an object with an id"},
		{"speech_voice_object_without_id", reqcommon.PathAudioSpeech, `{"input":"text","voice":{"name":"v"}}`, "error extracting request body: invalid text to speech request: a voice object must have an id"},
		{"speech_speaker_id_number", reqcommon.PathAudioSpeech, `{"input":"text","speaker":{"id":5}}`, "error extracting request body: invalid text to speech request: a voice object's id must be a string"},
		{"speech_x_vector_only_mode_string", reqcommon.PathAudioSpeech, `{"input":"text","x_vector_only_mode":"true"}`, "error extracting request body: invalid text to speech request: x_vector_only_mode: cannot unmarshal string into bool"},
		{"audio_generate_no_input", reqcommon.PathAudioGenerate, `{"negative_prompt":"wind"}`, noAudioInput},
		{"audio_generate_null_input", reqcommon.PathAudioGenerate, `{"input":null}`, noAudioInput},
		{"audio_generate_number_input", reqcommon.PathAudioGenerate, `{"input":5}`, "error extracting request body: invalid audio generate request: input: cannot unmarshal number into string"},
		{"audio_generate_negative_prompt_array", reqcommon.PathAudioGenerate, `{"input":"rain","negative_prompt":["w"]}`, "error extracting request body: invalid audio generate request: negative_prompt: cannot unmarshal array into string"},
		{"images_no_prompt", reqcommon.PathImagesGenerations, `{"n":1}`, noImagePrompt},
		{"images_empty_prompt", reqcommon.PathImagesGenerations, `{"prompt":""}`, noImagePrompt},
		{"images_null_prompt", reqcommon.PathImagesGenerations, `{"prompt":null}`, noImagePrompt},
		{"images_number_prompt", reqcommon.PathImagesGenerations, `{"prompt":5}`, "error extracting request body: invalid images generations request: prompt: cannot unmarshal number into string"},
		{"images_array_prompt", reqcommon.PathImagesGenerations, `{"prompt":["a cat"]}`, "error extracting request body: invalid images generations request: prompt: cannot unmarshal array into string"},
		{"images_n_string", reqcommon.PathImagesGenerations, `{"prompt":"a cat","n":"2"}`, "error extracting request body: invalid images generations request: n: cannot unmarshal string into int64"},
		{"images_n_fraction", reqcommon.PathImagesGenerations, `{"prompt":"a cat","n":1.5}`, "error extracting request body: invalid images generations request: n: cannot unmarshal number 1.5 into int64"},
		{"images_steps_above_int64", reqcommon.PathImagesGenerations, `{"prompt":"a cat","num_inference_steps":9223372036854775808}`, "error extracting request body: invalid images generations request: num_inference_steps: cannot unmarshal number 9223372036854775808 into int64"},
		{"images_size_number", reqcommon.PathImagesGenerations, `{"prompt":"a cat","size":1024}`, "error extracting request body: invalid images generations request: size: cannot unmarshal number into string"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, body := range []string{tc.body, typedDecodeBody(tc.body)} {
				_, err := parser.ParseRequest(t.Context(), []byte(body), map[string]string{":path": tc.path})
				if err == nil || err.Error() != tc.wantErr {
					t.Errorf("ParseRequest(%s) error = %v, want %s", body, err, tc.wantErr)
				}
			}
		})
	}
}

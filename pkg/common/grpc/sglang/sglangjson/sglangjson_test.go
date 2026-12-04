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

package sglangjson_test

import (
	"math"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/testing/protocmp"

	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/sglangjson"
)

func TestUnmarshalGenerateRequest(t *testing.T) {
	t.Run("single_text_with_sampling_params_and_extensions", func(t *testing.T) {
		raw := `{
			"model": "ignored-top-level",
			"unknown_python_field": {"nested": [1, 2, 3]},
			"rid": "req-42",
			"text": "hello world",
			"stream": true,
			"sampling_params": {
				"max_new_tokens": 64,
				"stop": ["\n", "END"],
				"stop_token_ids": [2, 128001],
				"temperature": 0.75,
				"top_p": 0.9,
				"top_k": 50,
				"min_p": 0.05,
				"frequency_penalty": 0.1,
				"presence_penalty": 0.2,
				"repetition_penalty": 1.1,
				"min_new_tokens": 4,
				"n": 2,
				"json_schema": "{\"type\":\"object\"}",
				"ignore_eos": true,
				"skip_special_tokens": false,
				"spaces_between_special_tokens": false,
				"no_stop_trim": true,
				"stream_interval": 2,
				"logit_bias": {"42": 1.5, "100": -2.25},
				"sampling_seed": 9007199254740993,
				"custom_params": {"alpha": 1, "flags": [true, "x"]},
				"beam_width": 4,
				"watermark": {"enabled": true, "key": "k", "context_window": 3},
				"choice": ["yes", "no"]
			},
			"return_logprob": true,
			"logprob_start_len": 0,
			"top_logprobs_num": 5,
			"token_ids_logprob": [10, 20],
			"return_hidden_states": false,
			"return_text_in_logprobs": true,
			"extra_key": "ns-a",
			"priority": -3,
			"cache_salt": "salt-1",
			"require_reasoning": true,
			"lora_path": "adapter-1",
			"routing_key": "rk-1",
			"max_thinking_tokens": 256,
			"session_id": "sess-9",
			"custom_labels": {"team": "infra", "tier": "gold"},
			"images_config": {"image_mode": "rgb", "prefix": "img_"},
			"return_prompt_token_ids": true,
			"routed_experts_start_len": 12,
			"return_sampling_mask": true,
			"modalities": ["text", null, "image"]
		}`

		var got sglangapiv1.GenerateRequest
		if err := sglangjson.Unmarshal([]byte(raw), &got); err != nil {
			t.Fatalf("Unmarshal() error = %v", err)
		}

		want := &sglangapiv1.GenerateRequest{
			Rid:    &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "req-42"}},
			Text:   &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "hello world"}},
			Stream: proto.Bool(true),
			SamplingParams: &sglangapiv1.SamplingParamsOrList{
				Value: &sglangapiv1.SamplingParamsOrList_One{
					One: &sglangapiv1.SamplingParams{
						MaxNewTokens:               proto.Int64(64),
						Stop:                       &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_Many{Many: &sglangapiv1.StringList{Items: []string{"\n", "END"}}}},
						StopTokenIds:               &sglangapiv1.Int64List{Items: []int64{2, 128001}},
						Temperature:                proto.Float64(0.75),
						TopP:                       proto.Float64(0.9),
						TopK:                       proto.Int64(50),
						MinP:                       proto.Float64(0.05),
						FrequencyPenalty:           proto.Float64(0.1),
						PresencePenalty:            proto.Float64(0.2),
						RepetitionPenalty:          proto.Float64(1.1),
						MinNewTokens:               proto.Int64(4),
						N:                          proto.Int64(2),
						JsonSchema:                 proto.String(`{"type":"object"}`),
						IgnoreEos:                  proto.Bool(true),
						SkipSpecialTokens:          proto.Bool(false),
						SpacesBetweenSpecialTokens: proto.Bool(false),
						NoStopTrim:                 proto.Bool(true),
						StreamInterval:             proto.Int64(2),
						LogitBias:                  map[string]float64{"42": 1.5, "100": -2.25},
						SamplingSeed:               proto.Int64(9007199254740993),
						CustomParams:               proto.String(`{"alpha": 1, "flags": [true, "x"]}`),
						BeamWidth:                  proto.Int64(4),
						Watermark: &sglangapiv1.WatermarkRequestConfig{
							Enabled:       proto.Bool(true),
							Key:           proto.String("k"),
							ContextWindow: proto.Int64(3),
						},
						Choice: []string{"yes", "no"},
					},
				},
			},
			ReturnLogprob:        &sglangapiv1.BoolOrList{Value: &sglangapiv1.BoolOrList_One{One: true}},
			LogprobStartLen:      &sglangapiv1.Int64OrList{Value: &sglangapiv1.Int64OrList_One{One: 0}},
			TopLogprobsNum:       &sglangapiv1.Int64OrList{Value: &sglangapiv1.Int64OrList_One{One: 5}},
			TokenIdsLogprob:      &sglangapiv1.TokenIdsOrList{Value: &sglangapiv1.TokenIdsOrList_One{One: &sglangapiv1.TokenIds{Ids: []int64{10, 20}}}},
			ReturnHiddenStates:   &sglangapiv1.BoolOrList{Value: &sglangapiv1.BoolOrList_One{One: false}},
			ReturnTextInLogprobs: proto.Bool(true),
			ExtraKey:             &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "ns-a"}},
			Priority:             proto.Int64(-3),
			CacheSalt:            &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "salt-1"}},
			RequireReasoning:     proto.Bool(true),
			LoraPath: &sglangapiv1.OptionalStringOrList{
				Value: &sglangapiv1.OptionalStringOrList_One{One: &sglangapiv1.OptionalString{Value: proto.String("adapter-1")}},
			},
			RoutingKey:        proto.String("rk-1"),
			MaxThinkingTokens: proto.Uint64(256),
			SessionId:         proto.String("sess-9"),
			CustomLabels:      map[string]string{"team": "infra", "tier": "gold"},
			ImagesConfig: &sglangapiv1.ImagesConfig{
				ImageMode: proto.String("rgb"),
				Prefix:    "img_",
			},
			ReturnPromptTokenIds:  true,
			RoutedExpertsStartLen: 12,
			ReturnSamplingMask:    &sglangapiv1.BoolOrList{Value: &sglangapiv1.BoolOrList_One{One: true}},
			Modalities: &sglangapiv1.OptionalStringList{
				Items: []*sglangapiv1.OptionalString{
					{Value: proto.String("text")},
					{},
					{Value: proto.String("image")},
				},
			},
		}

		if diff := cmp.Diff(want, &got, protocmp.Transform()); diff != "" {
			t.Fatalf("GenerateRequest mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("batch_one_or_many_and_media_shapes", func(t *testing.T) {
		raw := `{
			"input_ids": [[1, 2, 3], [4, 5]],
			"sampling_params": [{"temperature": 0.2}, {"temperature": 0.8}],
			"lora_path": ["lora-a", null],
			"image_data": [null, ["https://img.example/1.png", {"url": "https://img.example/2.png", "detail": "high", "image_grid_thw": [[1, 2, 3]]}]],
			"video_data": "https://vid.example/a.mp4",
			"audio_data": ["https://aud.example/a.wav", null],
			"mm_hashes": [["h1", "h2"], ["h3"]],
			"kv_hints": {
				"protocol_version": "1",
				"message_id": "m1",
				"actions": [{"action_id": "a1", "action_type": "pin", "action_version": "1", "payload": {"ttl": 30}}]
			}
		}`

		var got sglangapiv1.GenerateRequest
		if err := sglangjson.Unmarshal([]byte(raw), &got); err != nil {
			t.Fatalf("Unmarshal() error = %v", err)
		}

		want := &sglangapiv1.GenerateRequest{
			InputIds: &sglangapiv1.TokenIdsOrList{
				Value: &sglangapiv1.TokenIdsOrList_Many{
					Many: &sglangapiv1.TokenIdsList{
						Items: []*sglangapiv1.TokenIds{
							{Ids: []int64{1, 2, 3}},
							{Ids: []int64{4, 5}},
						},
					},
				},
			},
			SamplingParams: &sglangapiv1.SamplingParamsOrList{
				Value: &sglangapiv1.SamplingParamsOrList_Many{
					Many: &sglangapiv1.SamplingParamsList{
						Items: []*sglangapiv1.SamplingParams{
							{Temperature: proto.Float64(0.2)},
							{Temperature: proto.Float64(0.8)},
						},
					},
				},
			},
			LoraPath: &sglangapiv1.OptionalStringOrList{
				Value: &sglangapiv1.OptionalStringOrList_Many{
					Many: &sglangapiv1.OptionalStringList{
						Items: []*sglangapiv1.OptionalString{
							{Value: proto.String("lora-a")},
							{},
						},
					},
				},
			},
			ImageData: &sglangapiv1.MediaInput{
				Value: &sglangapiv1.MediaInput_Nested{
					Nested: &sglangapiv1.MediaItemsList{
						Items: []*sglangapiv1.OptionalMediaItems{
							{},
							{
								Items: &sglangapiv1.MediaItems{
									Items: []*sglangapiv1.OptionalMediaItem{
										{Item: &sglangapiv1.MediaItem{Value: &sglangapiv1.MediaItem_Source{Source: "https://img.example/1.png"}}},
										{Item: &sglangapiv1.MediaItem{Value: &sglangapiv1.MediaItem_Ref{Ref: &sglangapiv1.MediaRef{
											Url:    "https://img.example/2.png",
											Detail: proto.String("high"),
											ImageGridThw: &sglangapiv1.ImageGridThw{
												Rows: []*sglangapiv1.Int64List{{Items: []int64{1, 2, 3}}},
											},
										}}}},
									},
								},
							},
						},
					},
				},
			},
			VideoData: &sglangapiv1.MediaInput{
				Value: &sglangapiv1.MediaInput_Item{
					Item: &sglangapiv1.MediaItem{Value: &sglangapiv1.MediaItem_Source{Source: "https://vid.example/a.mp4"}},
				},
			},
			AudioData: &sglangapiv1.MediaInput{
				Value: &sglangapiv1.MediaInput_Many{
					Many: &sglangapiv1.MediaItems{
						Items: []*sglangapiv1.OptionalMediaItem{
							{Item: &sglangapiv1.MediaItem{Value: &sglangapiv1.MediaItem_Source{Source: "https://aud.example/a.wav"}}},
							{},
						},
					},
				},
			},
			MmHashes: &sglangapiv1.StringListOrList{
				Value: &sglangapiv1.StringListOrList_Many{
					Many: &sglangapiv1.StringListList{
						Items: []*sglangapiv1.StringList{
							{Items: []string{"h1", "h2"}},
							{Items: []string{"h3"}},
						},
					},
				},
			},
			KvHints: &sglangapiv1.KvHintsEnvelopeOrList{
				Value: &sglangapiv1.KvHintsEnvelopeOrList_One{
					One: &sglangapiv1.KvHintsEnvelope{
						ProtocolVersion: "1",
						MessageId:       "m1",
						Actions: []*sglangapiv1.KvHintAction{
							{
								ActionId:      "a1",
								ActionType:    "pin",
								ActionVersion: "1",
								Payload:       proto.String(`{"ttl": 30}`),
							},
						},
					},
				},
			},
		}

		if diff := cmp.Diff(want, &got, protocmp.Transform()); diff != "" {
			t.Fatalf("GenerateRequest mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("null_policies", func(t *testing.T) {
		raw := `{
			"text": "hi",
			"stream": null,
			"session_params": null,
			"sampling_params": {
				"max_new_tokens": null,
				"temperature": null,
				"top_k": null,
				"skip_special_tokens": null,
				"n": null,
				"stop": null,
				"choice": null,
				"logit_bias": null
			}
		}`

		var got sglangapiv1.GenerateRequest
		if err := sglangjson.Unmarshal([]byte(raw), &got); err != nil {
			t.Fatalf("Unmarshal() error = %v", err)
		}

		want := &sglangapiv1.GenerateRequest{
			Text:   &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "hi"}},
			Stream: proto.Bool(false),
			SamplingParams: &sglangapiv1.SamplingParamsOrList{
				Value: &sglangapiv1.SamplingParamsOrList_One{
					One: &sglangapiv1.SamplingParams{
						Temperature:       proto.Float64(1),
						TopK:              proto.Int64(1 << 30),
						SkipSpecialTokens: proto.Bool(true),
						N:                 proto.Int64(1),
					},
				},
			},
		}
		if diff := cmp.Diff(want, &got, protocmp.Transform()); diff != "" {
			t.Fatalf("null policy mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("strip_top_level_fields", func(t *testing.T) {
		raw := `{
			"text": "hi",
			"bootstrap_host": "10.0.0.1",
			"bootstrap_port": "malformed-type-still-stripped",
			"bootstrap_room": 999,
			"bootstrap_host": "10.0.0.2",
			"routed_dp_rank": 1,
			"disagg_prefill_dp_rank": 2
		}`
		var stripped []string
		opts := sglangjson.UnmarshalOptions{
			StripTopLevelFields: map[string]struct{}{
				"bootstrap_host":         {},
				"bootstrap_port":         {},
				"bootstrap_room":         {},
				"routed_dp_rank":         {},
				"disagg_prefill_dp_rank": {},
			},
			OnStrippedField: func(name string) {
				stripped = append(stripped, name)
			},
		}

		var got sglangapiv1.GenerateRequest
		if err := opts.Unmarshal([]byte(raw), &got); err != nil {
			t.Fatalf("Unmarshal() error = %v", err)
		}
		want := &sglangapiv1.GenerateRequest{
			Text: &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "hi"}},
		}
		if diff := cmp.Diff(want, &got, protocmp.Transform()); diff != "" {
			t.Fatalf("stripped request mismatch (-want +got):\n%s", diff)
		}
		wantStripped := []string{"bootstrap_host", "bootstrap_port", "bootstrap_room", "routed_dp_rank", "disagg_prefill_dp_rank"}
		if diff := cmp.Diff(wantStripped, stripped); diff != "" {
			t.Fatalf("stripped field list mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestUnmarshalGenerateRequestErrors(t *testing.T) {
	cases := []struct {
		name    string
		raw     string
		wantErr string
	}{
		{
			name:    "invalid_json",
			raw:     `{"text":`,
			wantErr: "invalid JSON",
		},
		{
			name:    "non_object_root",
			raw:     `["hello"]`,
			wantErr: "expected JSON object",
		},
		{
			name:    "sampling_params_unknown_field_denied",
			raw:     `{"text":"hi","sampling_params":{"not_a_param":1}}`,
			wantErr: `sampling_params: unknown field "not_a_param"`,
		},
		{
			name:    "watermark_unknown_field_denied",
			raw:     `{"text":"hi","sampling_params":{"watermark":{"enabled":true,"extra":1}}}`,
			wantErr: `sampling_params.watermark: unknown field "extra"`,
		},
		{
			name:    "media_ref_unknown_field_denied",
			raw:     `{"text":"hi","image_data":{"url":"https://x/a.png","bad":true}}`,
			wantErr: `image_data: unknown field "bad"`,
		},
		{
			name:    "logit_bias_non_integer_key",
			raw:     `{"text":"hi","sampling_params":{"logit_bias":{"abc":1.0}}}`,
			wantErr: "expected integer string key",
		},
		{
			name:    "non_optional_scalar_rejects_null",
			raw:     `{"text":"hi","return_prompt_token_ids":null}`,
			wantErr: "return_prompt_token_ids: null is not allowed",
		},
		{
			name:    "media_ref_url_rejects_null",
			raw:     `{"text":"hi","image_data":{"url":null}}`,
			wantErr: "image_data.url: null is not allowed",
		},
		{
			name:    "fractional_int64_rejected",
			raw:     `{"text":"hi","sampling_params":{"max_new_tokens":1.5}}`,
			wantErr: "sampling_params.max_new_tokens: expected 64-bit integer",
		},
		{
			name:    "string_for_bool_rejected",
			raw:     `{"text":"hi","stream":"true"}`,
			wantErr: "stream: expected boolean",
		},
		{
			name:    "non_array_input_ids_rejected",
			raw:     `{"input_ids":"1,2,3"}`,
			wantErr: "input_ids: expected JSON array",
		},
		{
			name:    "negative_uint64_rejected",
			raw:     `{"text":"hi","max_thinking_tokens":-1}`,
			wantErr: "max_thinking_tokens: expected 64-bit unsigned integer",
		},
		{
			name:    "media_input_number_rejected",
			raw:     `{"text":"hi","image_data":123}`,
			wantErr: "image_data: unexpected number",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var req sglangapiv1.GenerateRequest
			err := sglangjson.Unmarshal([]byte(tc.raw), &req)
			if err == nil {
				t.Fatalf("Unmarshal(%s) succeeded, want error containing %q", tc.raw, tc.wantErr)
			}
			if !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("Unmarshal() error = %q, want substring %q", err.Error(), tc.wantErr)
			}
		})
	}
}

func TestMarshalGenerateResponse(t *testing.T) {
	t.Run("field_order_and_emit_null_when_absent", func(t *testing.T) {
		resp := &sglangapiv1.GenerateResponse{
			Text: "Hi",
			MetaInfo: &sglangapiv1.GenerateMetaInfo{
				Id:               "req-1",
				PromptTokens:     12,
				CompletionTokens: 3,
				CachedTokens:     8,
				ReasoningTokens:  0,
			},
			OutputIds: &sglangapiv1.TokenIds{Ids: []int64{101, 102}},
		}

		got, err := sglangjson.Marshal(resp)
		if err != nil {
			t.Fatalf("Marshal() error = %v", err)
		}
		want := `{"text":"Hi","meta_info":{"id":"req-1","prompt_tokens":12,"completion_tokens":3,"finish_reason":null,"cached_tokens":8,"reasoning_tokens":0,"cached_tokens_details":null,"dp_rank":null},"output_ids":[101,102]}`
		if string(got) != want {
			t.Fatalf("Marshal() =\n%s\nwant:\n%s", got, want)
		}
	})

	t.Run("logprobs_tuples_non_finite_and_finish_reasons", func(t *testing.T) {
		nan := math.NaN()
		resp := &sglangapiv1.GenerateResponse{
			Text: "done <tag>&",
			MetaInfo: &sglangapiv1.GenerateMetaInfo{
				Id:               "req-2",
				PromptTokens:     4,
				CompletionTokens: 2,
				FinishReason: &sglangapiv1.FinishReason{
					Kind: &sglangapiv1.FinishReason_Stop{
						Stop: &sglangapiv1.FinishStop{
							Matched: &sglangapiv1.Matched{
								Value: &sglangapiv1.Matched_Token{Token: 2},
							},
						},
					},
				},
				OutputTokenLogprobs: &sglangapiv1.LogprobEntries{
					Entries: []*sglangapiv1.LogprobEntry{
						{Logprob: &nan, TokenId: 10},
						{Logprob: proto.Float64(-0.5), TokenId: 11, Text: proto.String("hi")},
					},
				},
				InputTokenLogprobs: &sglangapiv1.LogprobEntries{},
				OutputTopLogprobs: []*sglangapiv1.NullableTopLogprobs{
					{},
					{Row: &sglangapiv1.TopLogprobRow{Entries: []*sglangapiv1.LogprobEntry{
						{Logprob: proto.Float64(-0.25), TokenId: 11, Text: proto.String("hi")},
					}}},
				},
				CachedTokens: 2,
				CachedTokensDetails: &sglangapiv1.CachedTokensDetails{
					Device: 2,
					Host:   0,
				},
				DpRank: proto.Uint32(1),
			},
			OutputIds:      &sglangapiv1.TokenIds{},
			Index:          proto.Uint32(0),
			PromptTokenIds: &sglangapiv1.TokenIds{Ids: []int64{1, 2, 3, 4}},
		}

		got, err := sglangjson.Marshal(resp)
		if err != nil {
			t.Fatalf("Marshal() error = %v", err)
		}
		want := `{"text":"done <tag>&","meta_info":{"id":"req-2","prompt_tokens":4,"completion_tokens":2,"finish_reason":{"type":"stop","matched":2},"output_token_logprobs":[[null,10,null],[-0.5,11,"hi"]],"input_token_logprobs":[],"output_top_logprobs":[null,[[-0.25,11,"hi"]]],"cached_tokens":2,"reasoning_tokens":0,"cached_tokens_details":{"device":2,"host":0},"dp_rank":1},"output_ids":[],"index":0,"prompt_token_ids":[1,2,3,4]}`
		if string(got) != want {
			t.Fatalf("Marshal() =\n%s\nwant:\n%s", got, want)
		}
	})

	t.Run("finish_reason_variants_and_roundtrip", func(t *testing.T) {
		cases := []struct {
			name string
			in   *sglangapiv1.FinishReason
			want string
		}{
			{
				name: "stop_empty_matched",
				in:   &sglangapiv1.FinishReason{Kind: &sglangapiv1.FinishReason_Stop{Stop: &sglangapiv1.FinishStop{}}},
				want: `{"type":"stop","matched":null}`,
			},
			{
				name: "stop_matched_str",
				in: &sglangapiv1.FinishReason{Kind: &sglangapiv1.FinishReason_Stop{Stop: &sglangapiv1.FinishStop{
					Matched: &sglangapiv1.Matched{Value: &sglangapiv1.Matched_Str{Str: "END"}},
				}}},
				want: `{"type":"stop","matched":"END"}`,
			},
			{
				name: "stop_matched_tokens",
				in: &sglangapiv1.FinishReason{Kind: &sglangapiv1.FinishReason_Stop{Stop: &sglangapiv1.FinishStop{
					Matched: &sglangapiv1.Matched{Value: &sglangapiv1.Matched_Tokens{Tokens: &sglangapiv1.MatchedTokens{Ids: []int64{7, 8}}}},
				}}},
				want: `{"type":"stop","matched":[7,8]}`,
			},
			{
				name: "length_with_ignored_stop",
				in: &sglangapiv1.FinishReason{Kind: &sglangapiv1.FinishReason_Length{Length: &sglangapiv1.FinishLength{
					Length:      proto.Uint64(16),
					IgnoredStop: &sglangapiv1.IgnoredStop{Position: 9},
				}}},
				want: `{"type":"length","length":16,"ignored_stop":{"position":9}}`,
			},
			{
				name: "abort_with_nulls",
				in: &sglangapiv1.FinishReason{Kind: &sglangapiv1.FinishReason_Abort{Abort: &sglangapiv1.FinishAbort{
					Message: proto.String("cancelled"),
				}}},
				want: `{"type":"abort","message":"cancelled","status_code":null,"err_type":null}`,
			},
			{
				name: "unknown_variant_passthrough",
				in: &sglangapiv1.FinishReason{Kind: &sglangapiv1.FinishReason_Unknown{
					Unknown: `{"type":"future_reason","detail":42}`,
				}},
				want: `{"type":"future_reason","detail":42}`,
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				got, err := sglangjson.Marshal(tc.in)
				if err != nil {
					t.Fatalf("Marshal() error = %v", err)
				}
				if string(got) != tc.want {
					t.Fatalf("Marshal() = %s, want %s", got, tc.want)
				}
				var decoded sglangapiv1.FinishReason
				if err := sglangjson.Unmarshal(got, &decoded); err != nil {
					t.Fatalf("Unmarshal(%s) error = %v", got, err)
				}
				if diff := cmp.Diff(tc.in, &decoded, protocmp.Transform()); diff != "" {
					t.Fatalf("roundtrip mismatch (-want +got):\n%s", diff)
				}
			})
		}
	})

	t.Run("stream_error_body", func(t *testing.T) {
		streamErr := &sglangapiv1.GenerateStreamError{
			Error: &sglangapiv1.ErrorBody{
				Message:   "prompt too long",
				Code:      400,
				Type:      proto.String("ValueError"),
				Retryable: proto.Bool(false),
			},
			Index: proto.Uint32(1),
		}
		got, err := sglangjson.Marshal(streamErr)
		if err != nil {
			t.Fatalf("Marshal() error = %v", err)
		}
		want := `{"error":{"message":"prompt too long","code":400,"type":"ValueError","retryable":false},"index":1}`
		if string(got) != want {
			t.Fatalf("Marshal() = %s, want %s", got, want)
		}
	})

	t.Run("invalid_utf8_in_text_replaced", func(t *testing.T) {
		resp := &sglangapiv1.GenerateResponse{
			Text: "ok\xff\u2028end",
		}
		got, err := sglangjson.Marshal(resp)
		if err != nil {
			t.Fatalf("Marshal() error = %v", err)
		}
		want := `{"text":"ok\ufffd\u2028end"}`
		if string(got) != want {
			t.Fatalf("Marshal() = %s, want %s", got, want)
		}
	})
}

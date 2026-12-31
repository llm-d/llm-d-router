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

package handlers

import (
	"bytes"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/testing/protocmp"
	"google.golang.org/protobuf/types/known/structpb"

	"github.com/llm-d/llm-d-router/pkg/common/envoy"
)

func TestResponseBodyEnvelopeMatchesFreshResponses(t *testing.T) {
	meta := &structpb.Struct{Fields: map[string]*structpb.Value{"x": structpb.NewStringValue("y")}}
	cases := []struct {
		name string
		body []byte
		eos  bool
		meta *structpb.Struct
	}{
		{name: "empty", body: nil, eos: false, meta: nil},
		{name: "empty_eos_with_metadata", body: []byte{}, eos: true, meta: meta},
		{name: "content", body: []byte("data: {}\n\n"), eos: false, meta: nil},
		{name: "content_eos_with_metadata", body: []byte("data: [DONE]\n\n"), eos: true, meta: meta},
		{name: "at_frame_limit", body: bytes.Repeat([]byte("a"), envoy.BodyByteLimit), eos: false, meta: nil},
	}
	var st streamState
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			st.queueResponseBody(tc.body, tc.eos, tc.meta)
			require.NotNil(t, st.respBodySingle)
			require.Empty(t, st.respBodyResp)
			want := generateResponseBodyResponses(tc.body, tc.eos, tc.meta)
			require.Len(t, want, 1)
			if diff := cmp.Diff(want[0], st.respBodySingle, protocmp.Transform()); diff != "" {
				t.Fatalf("reused envelope differs from fresh response (-want +got):\n%s", diff)
			}
		})
	}

	t.Run("multi_frame_uses_fresh_responses", func(t *testing.T) {
		body := bytes.Repeat([]byte("b"), envoy.BodyByteLimit+1)
		st.queueResponseBody(body, true, meta)
		require.Nil(t, st.respBodySingle)
		want := generateResponseBodyResponses(body, true, meta)
		require.Len(t, st.respBodyResp, len(want))
		for i := range want {
			if diff := cmp.Diff(want[i], st.respBodyResp[i], protocmp.Transform()); diff != "" {
				t.Fatalf("frame %d differs (-want +got):\n%s", i, diff)
			}
		}
	})

	t.Run("single_frame_clears_multi_frame_queue", func(t *testing.T) {
		st.queueResponseBody([]byte("tail"), true, nil)
		require.NotNil(t, st.respBodySingle)
		require.Empty(t, st.respBodyResp)
	})
}

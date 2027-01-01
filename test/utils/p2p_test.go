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

package utils

import "testing"

func TestP2PLogError(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		logs string
		want string
	}{
		{
			name: "clean_logs",
			logs: "p2p-syncer: peer link connected\np2p-syncer: receiving from peer\nunmarshal completed",
		},
		{
			name: "dropped_message",
			logs: "ok\nE0101 p2p-syncer: dropped a message peer=ns/pod\n",
			want: "E0101 p2p-syncer: dropped a message peer=ns/pod",
		},
		{
			name: "dropped_sequenced_window",
			logs: "E0101 p2p-syncer: dropped sequenced window key=approx-prefix:x",
			want: "E0101 p2p-syncer: dropped sequenced window key=approx-prefix:x",
		},
		{
			name: "tls_identity_rejection",
			logs: "E0101 p2p-syncer: rejected v2 hello with mismatched identity",
			want: "E0101 p2p-syncer: rejected v2 hello with mismatched identity",
		},
		{
			name: "unmarshal_with_error",
			logs: "WARN Unmarshal payload ERROR: EOF",
			want: "WARN Unmarshal payload ERROR: EOF",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if got := P2PLogError(tc.logs); got != tc.want {
				t.Fatalf("P2PLogError() = %q, want %q", got, tc.want)
			}
		})
	}
}

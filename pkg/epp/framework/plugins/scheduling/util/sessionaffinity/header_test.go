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

package sessionaffinity

import (
	"bytes"
	"context"
	"encoding/base64"
	"strings"
	"testing"

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
)

func TestDecodePodName(t *testing.T) {
	tests := []struct {
		name  string
		token string
		want  string
	}{
		{
			name:  "valid token",
			token: base64.StdEncoding.EncodeToString([]byte("default/pod-a")),
			want:  "default/pod-a",
		},
		{
			name:  "empty token",
			token: "",
			want:  "",
		},
		{
			name:  "invalid token",
			token: "not-base64!!",
			want:  "",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var buf bytes.Buffer
			ctx := log.IntoContext(context.Background(), logutil.NewTestLoggerWithWriter(&buf))

			if got := DecodePodName(ctx, tt.token); got != tt.want {
				t.Errorf("DecodePodName() = %q, want %q", got, tt.want)
			}
			// The token is client input, so a malformed value must not log at error level.
			if strings.Contains(buf.String(), "ERROR") {
				t.Errorf("DecodePodName() logged at error level:\n%s", buf.String())
			}
		})
	}
}

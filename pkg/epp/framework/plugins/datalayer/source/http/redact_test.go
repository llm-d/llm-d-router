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

package http

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestRedactScrapeURL(t *testing.T) {
	tests := []struct {
		name, in, want string
	}{
		{name: "plain", in: "http://10.0.0.1:8000/metrics", want: "http://10.0.0.1:8000/metrics"},
		{name: "query_dropped", in: "http://h:8000/metrics?token=s3cret&a=b", want: "http://h:8000/metrics"},
		{name: "userinfo_dropped", in: "https://user:pw@h/metrics", want: "https://h/metrics"},
		{name: "fragment_dropped", in: "http://h/metrics#frag", want: "http://h/metrics"},
		{name: "malformed", in: "http://[::1/metrics?token=x", want: ""},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, redactScrapeURL(tc.in))
		})
	}
}

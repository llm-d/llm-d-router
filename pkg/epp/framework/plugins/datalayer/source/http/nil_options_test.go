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
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// A nil provider or retry predicate leaves the feature off, as it did before the per-endpoint
// variants existed, rather than panicking on the first Poll.
func TestNilQueryOptionsAreIgnored(t *testing.T) {
	tests := []struct {
		name string
		opts []Option
	}{
		{name: "nil_raw_query_provider", opts: []Option{WithRawQueryProvider(nil)}},
		{name: "nil_retry_predicate", opts: []Option{
			WithRawQueryProvider(func() string { return "name%5B%5D=m" }),
			WithRetryUnfilteredOnEmpty(nil),
		}},
		{name: "both_nil", opts: []Option{WithRawQueryProvider(nil), WithRetryUnfilteredOnEmpty(nil)}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cl := &filterTestClient{}
			ds := newFilterTestDS(cl, tc.opts...)
			ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: "10.0.0.1:30000"}, fwkdl.NewMetrics())
			assert.NotPanics(t, func() {
				_, err := ds.Poll(t.Context(), ep)
				require.NoError(t, err)
			})
		})
	}
}

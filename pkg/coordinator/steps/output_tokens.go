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

package steps

import (
	"github.com/llm-d/llm-d-router/pkg/common/usage"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// setOutputTokens records n as the request's output token count, replacing any
// earlier report. The pointer is allocated once per request and rewritten in
// place, so a stream that reports a running count on every usage frame costs
// one allocation rather than one per frame.
func setOutputTokens(reqCtx *pipeline.RequestContext, n int) {
	if reqCtx.OutputTokens == nil {
		reqCtx.OutputTokens = new(int)
	}
	*reqCtx.OutputTokens = n
}

// observeOutputTokens records the output token count a response's usage block
// reports. A block without one leaves the request's count as it stands, so a
// streamed response whose final frame omits the field keeps the last number
// the worker did report.
func observeOutputTokens(reqCtx *pipeline.RequestContext, block map[string]any) {
	if n, ok := usage.OutputTokens(block); ok {
		setOutputTokens(reqCtx, n)
	}
}

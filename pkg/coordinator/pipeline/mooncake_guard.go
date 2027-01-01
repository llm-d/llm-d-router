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

package pipeline

// RequestValidator is a step-level admission check the server runs before the
// pipeline executes. It lets a connector reject a request it cannot serve
// before scheduling spends a prefill slot on it, while keeping the rule in the
// package that owns it.
type RequestValidator interface {
	// ValidateRequest returns an error wrapping ErrBadRequest for a request
	// the pipeline must not start.
	ValidateRequest(reqCtx *RequestContext) error
}

// ValidateRequest runs every validator in the pipeline in step order and
// returns the first rejection.
func (p *Pipeline) ValidateRequest(reqCtx *RequestContext) error {
	for _, step := range p.steps {
		if v, ok := step.(RequestValidator); ok {
			if err := v.ValidateRequest(reqCtx); err != nil {
				return err
			}
		}
	}
	return nil
}

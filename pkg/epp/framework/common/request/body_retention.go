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

package request

import "context"

type requestBodyRetentionKey struct{}

func noopRelease() {}

// WithRequestBodyRetention carries an ownership hook for asynchronous work that
// can retain the request body after StreamingServer.Process releases its own
// reference.
func WithRequestBodyRetention(ctx context.Context, retain func() func()) context.Context {
	if retain == nil {
		return ctx
	}
	return context.WithValue(ctx, requestBodyRetentionKey{}, retain)
}

// RetainRequestBody acquires an additional reference to the request body budget
// reservation until the returned release function runs. When ctx carries no
// hook, it returns a no-op function without allocating.
func RetainRequestBody(ctx context.Context) func() {
	if retain, ok := ctx.Value(requestBodyRetentionKey{}).(func() func()); ok && retain != nil {
		return retain()
	}
	return noopRelease
}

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

package contracts

import (
	"context"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// DispatchCheck prepares projected work asynchronously. TryDispatch leaves the item
// queued on false. Reserved attaches its cost before the director can start scheduling.
type DispatchCheck interface {
	Prepare()
	TryDispatch(pool []datalayer.Endpoint, ceiling float64) bool
	Reserved(requestID string)
}

type dispatchCheckKey struct{}

func WithDispatchCheck(ctx context.Context, check DispatchCheck) context.Context {
	return context.WithValue(ctx, dispatchCheckKey{}, check)
}

func DispatchCheckFrom(ctx context.Context) DispatchCheck {
	check, _ := ctx.Value(dispatchCheckKey{}).(DispatchCheck)
	return check
}

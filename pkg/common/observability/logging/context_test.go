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

package logging_test

import (
	"bytes"
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
)

func TestFromContextUsesTheLoggerOfTheContext(t *testing.T) {
	var out bytes.Buffer
	logger := logging.NewTestLoggerWithWriter(&out).WithName("request").WithValues("id", "r1")
	ctx := log.IntoContext(t.Context(), logger)

	logging.FromContext(ctx).Info("from context")

	assert.Contains(t, out.String(), "from context")
	assert.Contains(t, out.String(), "request")
	assert.Contains(t, out.String(), "r1")
}

func TestFromContextFallsBackToTheRootLogger(t *testing.T) {
	var none context.Context
	assert.Equal(t, log.Log, logging.FromContext(none))
	assert.Equal(t, log.Log, logging.FromContext(context.Background()))
}

func TestFromContextDoesNotAllocate(t *testing.T) {
	ctx := log.IntoContext(t.Context(), logging.NewTestLogger())
	assert.Zero(t, testing.AllocsPerRun(100, func() {
		_ = logging.FromContext(ctx).V(logging.TRACE).Enabled()
		_ = logging.FromContext(context.Background()).V(logging.TRACE).Enabled()
	}))
}

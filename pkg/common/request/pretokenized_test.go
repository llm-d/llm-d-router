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

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestPreTokenizedPromptContext(t *testing.T) {
	t.Parallel()

	t.Run("nil_and_empty_context", func(t *testing.T) {
		t.Parallel()
		//nolint:staticcheck // SA1012: intentionally testing nil-context guard.
		assert.Nil(t, PreTokenizedPromptFromContext(nil))
		assert.Nil(t, PreTokenizedPromptFromContext(context.Background()))
	})

	t.Run("round_trip_with_features", func(t *testing.T) {
		t.Parallel()
		want := &PreTokenizedPrompt{
			TokenIDs: []uint32{1, 10, 20, 30},
			MultiModalFeatures: []PreTokenizedFeature{{
				Modality: ModalityImage,
				Hash:     "abc123",
				Offset:   1,
				Length:   2,
			}},
		}
		ctx := WithPreTokenizedPrompt(context.Background(), want)
		got := PreTokenizedPromptFromContext(ctx)
		require.Same(t, want, got)
		assert.Equal(t, want.TokenIDs, got.TokenIDs)
		assert.Equal(t, want.MultiModalFeatures, got.MultiModalFeatures)
	})

	t.Run("nil_or_empty_clears_inherited_prompt", func(t *testing.T) {
		t.Parallel()
		base := context.Background()
		// No allocation / same context when nothing is inherited.
		assert.Equal(t, base, WithPreTokenizedPrompt(base, nil))
		assert.Equal(t, base, WithPreTokenizedPrompt(base, &PreTokenizedPrompt{}))

		inherited := WithPreTokenizedPrompt(base, &PreTokenizedPrompt{TokenIDs: []uint32{1, 2}})
		require.NotNil(t, PreTokenizedPromptFromContext(inherited))

		clearedNil := WithPreTokenizedPrompt(inherited, nil)
		assert.Nil(t, PreTokenizedPromptFromContext(clearedNil))

		clearedEmpty := WithPreTokenizedPrompt(inherited, &PreTokenizedPrompt{})
		assert.Nil(t, PreTokenizedPromptFromContext(clearedEmpty))

		// Original context stays untouched.
		require.NotNil(t, PreTokenizedPromptFromContext(inherited))
	})
}

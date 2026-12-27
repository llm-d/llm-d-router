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

package approximateprefix

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"
)

func TestSchedulingContextState_Clone(t *testing.T) {
	server1 := ServerID(k8stypes.NamespacedName{Name: "pod1", Namespace: "default"})
	server2 := ServerID(k8stypes.NamespacedName{Name: "pod2", Namespace: "default"})

	orig := &SchedulingContextState{
		PerPromptHashes: [][]blockHash{
			{1, 2},
		},
		PrefixCacheServers: map[ServerID]int{
			server1: 2,
		},
		PredictedCachedTokens: map[ServerID]int{
			server1: 128,
		},
		BestAvailableCachedTokens: 128,
		BlockSize:                 64,
		ScheduledEpoch:            7,
	}

	clonedState, ok := orig.Clone().(*SchedulingContextState)
	require.True(t, ok)
	require.NotNil(t, clonedState)

	assert.Equal(t, orig.BlockSize, clonedState.BlockSize)
	assert.Equal(t, orig.BestAvailableCachedTokens, clonedState.BestAvailableCachedTokens)
	assert.Equal(t, orig.PrefixCacheServers, clonedState.PrefixCacheServers)
	assert.Equal(t, orig.PredictedCachedTokens, clonedState.PredictedCachedTokens)
	assert.Equal(t, orig.PerPromptHashes, clonedState.PerPromptHashes)
	assert.Equal(t, orig.ScheduledEpoch, clonedState.ScheduledEpoch)

	// Verify deep copy of slices and maps.
	clonedState.PerPromptHashes[0][0] = 999
	assert.NotEqual(t, orig.PerPromptHashes[0][0], clonedState.PerPromptHashes[0][0])

	clonedState.PrefixCacheServers[server2] = 5
	assert.NotContains(t, orig.PrefixCacheServers, server2)

	clonedState.PredictedCachedTokens[server2] = 256
	assert.NotContains(t, orig.PredictedCachedTokens, server2)
}

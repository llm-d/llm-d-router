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

package p2p

import (
	"strconv"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
)

func TestSetBatchUnchangedInFlightLoadAllocations(t *testing.T) {
	s := newP2PSyncer(t.Context(), "p2p", "a", "", "", time.Hour, time.Minute)
	loads := newLoads()
	ids := make([]string, 32)
	for i := range ids {
		ids[i] = "vortex/backend-rank-" + strconv.Itoa(i)
		loads.set(ids[i], int64(i+1))
	}
	spec := loads.spec()
	require.Empty(t, s.SetBatch(t.Context(), spec, ids, 0))
	allocs := testing.AllocsPerRun(20, func() {
		if failures := s.SetBatch(t.Context(), spec, ids, 0); len(failures) != 0 {
			t.Fatal(failures)
		}
	})
	// Each Read allocates a load. Encoding every load also allocates a gob stream per endpoint.
	require.LessOrEqual(t, allocs, float64(64))
}

func TestSetBatchPublishesMutatedLoad(t *testing.T) {
	a := newReplica(t, "a", time.Hour, time.Minute)
	b := newReplica(t, "b", time.Hour, time.Minute)
	mesh(a, b)
	b.publish(t)
	live := &attrconcurrency.InFlightLoad{Requests: 1}
	spec := a.loads.spec()
	spec.Read = func(string) fwkdl.Cloneable { return live }
	publish := func() {
		t.Helper()
		require.NoError(t, a.syncer.Set(t.Context(), spec, testEndpointID))
		require.Eventually(t, func() bool { return b.requests(testEndpointID) == live.Requests }, eventually, tick)
	}
	publish()
	live.Requests++
	publish()
}

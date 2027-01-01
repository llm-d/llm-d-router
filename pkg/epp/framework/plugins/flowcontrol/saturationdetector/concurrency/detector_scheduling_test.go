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

package concurrency

import (
	"errors"
	"fmt"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
)

// releaseThenRejectLoads gives, per mode, the pod load when flow control
// releases the request and when the filter runs.
// The released request costs 30 uncached tokens, the limits are 3 requests and 100 tokens.
// In tokens and hybrid mode only the token check fails: 2 requests stay below the limit and 90+30 tokens do not fit.
// Requests mode has no token check, so the request count reaches the limit instead.
var releaseThenRejectLoads = map[concurrencyMode][2]attrconcurrency.InFlightLoad{
	modeRequests: {{Requests: 2}, {Requests: 3}},
	modeTokens:   {{Requests: 1, Tokens: 60}, {Requests: 2, Tokens: 90}},
	modeHybrid:   {{Requests: 1, Tokens: 60}, {Requests: 2, Tokens: 90}},
}

// scheduleReleasedRequest classifies the rejection in the race from issue #2881.
// Flow control releases a request while the pool is below its limit.
// Another request reaches PreRequest on the same pod before the filter runs.
// The filter then has no endpoint that fits the released request.
// The loads are set directly, so the test does not model dispatch reservations.
func scheduleReleasedRequest(t *testing.T, mode concurrencyMode, failClosed bool) (*fwksched.ProfileRunResult, error) {
	t.Helper()
	ctx := t.Context()
	// The data layer caches declared dependencies by plugin name, and the modes declare different keys.
	d := newDetector(fmt.Sprintf("test-detector-%s-%t", mode, failClosed), config{
		mode:                mode,
		maxConcurrency:      3,
		maxTokenConcurrency: 100,
		failClosed:          failClosed,
	}, logr.Discard())
	loads := releaseThenRejectLoads[mode]

	meta := &datalayer.EndpointMetadata{ID: types.NamespacedName{Name: "pod1", Namespace: "default"}}
	pod := datalayer.NewEndpoint(meta, nil)
	candidateAt := func(load attrconcurrency.InFlightLoad) fwksched.Endpoint {
		datalayer.NewSlot[*attrconcurrency.InFlightLoad](attrconcurrency.InFlightLoadDataKey).Put(pod.GetAttributes(), &load)
		candidate := fwksched.NewEndpoint(meta, pod.GetMetrics(), pod.GetAttributes())
		candidate.Put(attrconcurrency.UncachedRequestTokensDataKey, &attrconcurrency.UncachedRequestTokens{Tokens: 30})
		return candidate
	}

	atRelease := candidateAt(loads[0])
	require.Less(t, d.Saturation(ctx, []datalayer.Endpoint{pod}), 1.0, "flow control releases the request")
	if failClosed {
		require.Len(t, d.Filter(ctx, nil, []fwksched.Endpoint{atRelease}), 1, "the request fits at release")
	}

	profile := scheduling.NewSchedulerProfile().
		WithFilters(d).
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))
	return profile.Run(ctx, &fwksched.InferenceRequest{RequestID: "released"}, []fwksched.Endpoint{candidateAt(loads[1])})
}

// TestDetector_ReleaseThenRejectIsSaturated checks that with failOpen false the
// drain is a 429 saturation rejection and not a 503 for an empty pool.
func TestDetector_ReleaseThenRejectIsSaturated(t *testing.T) {
	t.Parallel()

	for _, mode := range []concurrencyMode{modeRequests, modeTokens, modeHybrid} {
		t.Run(string(mode), func(t *testing.T) {
			t.Parallel()
			result, err := scheduleReleasedRequest(t, mode, true)
			require.Nil(t, result)
			var typedErr errcommon.Error
			require.True(t, errors.As(err, &typedErr), "error is not an errcommon.Error: %v", err)
			require.Equal(t, errcommon.ResourceExhausted, typedErr.Code)
			require.Equal(t, string(errcommon.RequestDroppedReasonSaturated), typedErr.Headers[errcommon.RequestDroppedReasonHeaderKey])
		})
	}
}

// TestDetector_ReleaseThenRejectFailOpen checks that with failOpen true the
// released request is still scheduled.
func TestDetector_ReleaseThenRejectFailOpen(t *testing.T) {
	t.Parallel()

	for _, mode := range []concurrencyMode{modeRequests, modeTokens, modeHybrid} {
		t.Run(string(mode), func(t *testing.T) {
			t.Parallel()
			result, err := scheduleReleasedRequest(t, mode, false)
			require.NoError(t, err)
			require.Len(t, result.TargetEndpoints, 1)
		})
	}
}

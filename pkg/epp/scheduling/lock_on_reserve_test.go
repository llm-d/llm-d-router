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

package scheduling

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/single"
)

// gateReserver is a minimal EndpointReserver for the gating assertions.
type gateReserver struct{}

func (*gateReserver) ReserveProfileResult(context.Context, string, string, *fwksched.ProfileRunResult) {
}

// gatePickTimeScorer is a minimal PickTimeScorer.
type gatePickTimeScorer struct{}

func (gatePickTimeScorer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "gate-pick-time", Name: "gate-pick-time"}
}
func (gatePickTimeScorer) Category() fwksched.ScorerCategory { return fwksched.Distribution }
func (gatePickTimeScorer) ScoreAtPick() bool                 { return true }
func (gatePickTimeScorer) Score(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	scores := make(map[fwksched.Endpoint]float64, len(endpoints))
	for _, e := range endpoints {
		scores[e] = 1
	}
	return scores
}

var _ fwksched.PickTimeScorer = gatePickTimeScorer{}

// TestLockOnReserveIsGated documents why the profile reserve is conditionally
// locked, and fails if the gate is ever removed.
//
// Taking pickMu around a reserve that no pick-time scorer is racing against
// queues a burst's reservations behind each other: reserving writes plugin
// state and updates trackers, so request k's reservation becomes visible at
// roughly k hold-times instead of immediately. The scorers read the load
// without the lock, so that delay only hides reservations from them and
// reopens the concurrent-burst herd. Measured on 16 endpoints with the
// production prefix profile, removing the gate raised the busiest pod's excess
// from 2.4 to 3.9 requests (95% CI of the difference [+0.4, +2.6]).
func TestLockOnReserveIsGated(t *testing.T) {
	t.Parallel()

	newScheduler := func(scorer *WeightedScorer) *Scheduler {
		profile := NewSchedulerProfile().WithPicker(maxscore.NewMaxScorePicker(1))
		if scorer != nil {
			profile = profile.WithScorers(scorer)
		}
		config := NewSchedulerConfig(
			single.NewSingleProfileHandler(),
			map[string]fwksched.SchedulerProfile{"p1": profile},
		).WithReservers([]fwksched.EndpointReserver{&gateReserver{}})
		return NewSchedulerWithConfig(config)
	}

	reserveGate := func(s *Scheduler) bool {
		profile, ok := s.profiles["p1"].(*SchedulerProfile)
		require.True(t, ok)
		return profile.lockOnReserve
	}

	t.Run("no pick-time scorer reserves without the lock", func(t *testing.T) {
		t.Parallel()
		require.False(t, reserveGate(newScheduler(nil)),
			"a reserve with no locked reader must not take pickMu")
	})

	t.Run("pick-time scorer serializes the reserve", func(t *testing.T) {
		t.Parallel()
		require.True(t, reserveGate(newScheduler(NewWeightedScorer(gatePickTimeScorer{}, 1))),
			"a reserve raced by pickWithLiveLoad must take pickMu")
	})

	t.Run("no reservers wires no lock work", func(t *testing.T) {
		t.Parallel()
		profile := NewSchedulerProfile().
			WithScorers(NewWeightedScorer(gatePickTimeScorer{}, 1)).
			WithPicker(maxscore.NewMaxScorePicker(1))
		s := NewSchedulerWithConfig(NewSchedulerConfig(
			single.NewSingleProfileHandler(),
			map[string]fwksched.SchedulerProfile{"p1": profile},
		))
		require.False(t, reserveGate(s), "no reservers means no lock to take")
	})
}

// TestReserveStaysLockFreeWithoutALockedReader is the behavioral half: the
// profile runs with a pickMu that something else already holds. With no
// pick-time scorer the reserve must not touch it, so Run returns. If the gate
// is removed, Run blocks on pickMu and the test times out, which is exactly
// the regression that cost 1.5 requests of excess per burst on 16 endpoints.
func TestReserveStaysLockFreeWithoutALockedReader(t *testing.T) {
	t.Parallel()

	endpoint := fwksched.NewEndpoint(&datalayer.EndpointMetadata{
		ID: k8stypes.NamespacedName{Namespace: "default", Name: "pod1"},
	}, nil, datalayer.NewAttributes())

	held := &sync.Mutex{}
	held.Lock() // stand in for a concurrent holder of the shared pick mutex

	profile := NewSchedulerProfile().WithPicker(maxscore.NewMaxScorePicker(1))
	profile.bindReservations("p1", []fwksched.EndpointReserver{&gateReserver{}}, held, false)

	done := make(chan struct{})
	go func() {
		defer close(done)
		_, _ = profile.Run(context.Background(), &fwksched.InferenceRequest{RequestID: "r1"},
			[]fwksched.Endpoint{endpoint})
	}()

	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("Run blocked on pickMu although no pick-time scorer reads under it: " +
			"the reserve must stay lock-free when nothing is racing it")
	}
}

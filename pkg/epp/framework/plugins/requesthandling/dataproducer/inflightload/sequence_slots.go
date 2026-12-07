/*
Copyright 2026 The Kubernetes Authors.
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

package inflightload

import (
	"math"
	"sync/atomic"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

// sequenceSlotCounter carries the producer's counter for one endpoint
// generation through scheduling snapshots. The counter belongs to that
// endpoint even when a replacement has the same discovery ID.
type sequenceSlotCounter struct {
	booked  atomic.Int64
	retired atomic.Bool
}

// sequenceSlotCounterRef is a private handle, so scheduling snapshots keep
// the same counter while its owning endpoint generation is replaced.
type sequenceSlotCounterRef struct {
	counter *sequenceSlotCounter
}

func (r sequenceSlotCounterRef) Clone() datalayer.Cloneable { return r }

func (p *InFlightLoadProducer) endpointSequenceSlots(endpoint datalayer.Endpoint) int64 {
	if !p.trackSequenceSlots {
		return 0
	}
	if value, ok := endpoint.GetAttributes().Get(p.sequenceSlotCounterKey); ok {
		counter := value.(sequenceSlotCounterRef).counter
		if !counter.retired.Load() {
			return counter.booked.Load()
		}
	}
	return 0
}

func (p *InFlightLoadProducer) localSequenceSlots(endpointID string) int64 {
	if !p.trackSequenceSlots {
		return 0
	}
	if endpoint, ok := p.registeredEndpoints.Load(endpointID); ok {
		return p.endpointSequenceSlots(endpoint.(datalayer.Endpoint))
	}
	return 0
}

func (e *addedTokensEntry) bookSequenceSlots(slots int64) {
	if e.slotCounter == nil {
		return
	}
	e.slotCounter.Add(slots)
	e.slots.Store(slots)
	// Only the winning entry books. If teardown beat this booking, finish
	// the same rollback that teardown would have made after publication.
	if e.requests.Load() == 0 {
		e.releaseSequenceSlots()
	}
}

func (e *addedTokensEntry) releaseSequenceSlots() {
	if e.slotCounter == nil {
		return
	}
	if slots := e.slots.Swap(0); slots > 0 {
		decrementClamped(e.slotCounter, slots)
	}
}

// requestedSequenceSlots measures requested fanout for supported OpenAI JSON
// requests. The first increment covers one colocated target. It books the
// original fanout through the whole response because individual sequences
// can finish at different times and engine metrics cannot identify them.
func requestedSequenceSlots(body *fwkrequest.InferenceRequestBody, result *fwksched.SchedulingResult) int64 {
	if body == nil || body.Payload == nil || len(result.ProfileResults) != 1 {
		return 0
	}
	target := result.ProfileResults[result.PrimaryProfileName]
	if target == nil || len(target.TargetEndpoints) != 1 || target.TargetEndpoints[0] == nil {
		return 0
	}
	metadata := target.TargetEndpoints[0].GetMetadata()
	if metadata == nil {
		return 0
	}
	switch metadata.Labels[bylabel.RoleLabel] {
	case bylabel.RoleEncode, bylabel.RolePrefill, bylabel.RoleEncodePrefill, bylabel.RoleDecode:
		return 0
	}
	var prompts int
	switch {
	case body.ChatCompletions != nil:
		prompts = 1
	case body.Completions != nil:
		prompt := body.Completions.Prompt
		prompts = max(len(prompt.Strings), len(prompt.TokenIDs))
		if prompt.Raw != "" {
			prompts = 1
		}
	}
	payload, ok := body.Payload.AsMap()
	if !ok || prompts == 0 || payload["best_of"] != nil {
		return 0
	}
	choices := 1
	if value := payload[reqcommon.FieldN]; value != nil {
		count, err := reqcommon.NonNegativeInt(value)
		if err != nil || count == 0 {
			return 0
		}
		choices = count
	}
	// Reject unrepresentable requests without silently trimming their demand.
	// An endpoint sum can hold over four billion of the largest bookings.
	if choices > math.MaxInt32/prompts {
		return 0
	}
	return int64(choices * prompts)
}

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

package server

import (
	"sync"

	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
)

const renderRetryAfterSeconds = "1"

// A nil renderSlots sets no limit.
type renderSlots chan struct{}

func newRenderSlots(limit int) renderSlots {
	if limit == 0 {
		return nil
	}
	return make(renderSlots, limit)
}

func (s renderSlots) acquire() *renderSlot {
	if s != nil {
		select {
		case s <- struct{}{}:
		default:
			return nil
		}
	}
	coordmetrics.IncRenderInflight()
	return &renderSlot{slots: s}
}

type renderSlot struct {
	slots       renderSlots
	releaseOnce sync.Once
}

func (s *renderSlot) release() {
	s.releaseOnce.Do(func() {
		coordmetrics.DecRenderInflight()
		if s.slots != nil {
			<-s.slots
		}
	})
}

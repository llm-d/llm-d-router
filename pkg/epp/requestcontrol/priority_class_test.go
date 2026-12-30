/*
Copyright 2026 The Kubernetes Authors.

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

package requestcontrol

import (
	"errors"
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

func TestParsePriorityClass(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		headers  map[string]string
		repeated bool
		want     parsedPriorityClass
	}{
		{
			name: "missing header is critical",
			want: parsedPriorityClass{class: metadata.PriorityClassCritical},
		},
		{
			name:    "critical",
			headers: map[string]string{metadata.PriorityClassKey: "critical"},
			want:    parsedPriorityClass{class: metadata.PriorityClassCritical},
		},
		{
			name:    "sheddable",
			headers: map[string]string{metadata.PriorityClassKey: "sheddable"},
			want:    parsedPriorityClass{class: metadata.PriorityClassSheddable},
		},
		{
			name:    "another_case_of_critical_is_invalid",
			headers: map[string]string{metadata.PriorityClassKey: "Critical"},
			want:    parsedPriorityClass{class: metadata.PriorityClassCritical, invalid: true},
		},
		{
			name:    "another_case_of_sheddable_is_invalid",
			headers: map[string]string{metadata.PriorityClassKey: "Sheddable"},
			want:    parsedPriorityClass{class: metadata.PriorityClassCritical, invalid: true},
		},
		{
			name:    "surrounding_space_is_invalid",
			headers: map[string]string{metadata.PriorityClassKey: " sheddable "},
			want:    parsedPriorityClass{class: metadata.PriorityClassCritical, invalid: true},
		},
		{
			name:    "comma_joined_values_are_invalid",
			headers: map[string]string{metadata.PriorityClassKey: "sheddable,critical"},
			want:    parsedPriorityClass{class: metadata.PriorityClassCritical, invalid: true},
		},
		{
			name:     "repeated_header_ending_in_sheddable_is_invalid",
			headers:  map[string]string{metadata.PriorityClassKey: "sheddable"},
			repeated: true,
			want:     parsedPriorityClass{class: metadata.PriorityClassCritical, invalid: true},
		},
		{
			name:     "repeated_header_ending_in_critical_is_invalid",
			headers:  map[string]string{metadata.PriorityClassKey: "critical"},
			repeated: true,
			want:     parsedPriorityClass{class: metadata.PriorityClassCritical, invalid: true},
		},
		{
			name:    "empty value is critical and invalid",
			headers: map[string]string{metadata.PriorityClassKey: ""},
			want:    parsedPriorityClass{class: metadata.PriorityClassCritical, invalid: true},
		},
		{
			name:    "whitespace is critical and invalid",
			headers: map[string]string{metadata.PriorityClassKey: "   "},
			want:    parsedPriorityClass{class: metadata.PriorityClassCritical, invalid: true},
		},
		{
			name:    "unrecognized value is critical and invalid",
			headers: map[string]string{metadata.PriorityClassKey: "excess"},
			want:    parsedPriorityClass{class: metadata.PriorityClassCritical, invalid: true},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, test.want, parsePriorityClass(test.headers, test.repeated))
		})
	}
}

func TestAdmissionPriority(t *testing.T) {
	t.Parallel()

	sheddable := parsedPriorityClass{class: metadata.PriorityClassSheddable}
	critical := parsedPriorityClass{class: metadata.PriorityClassCritical}
	invalid := parsedPriorityClass{class: metadata.PriorityClassCritical, invalid: true}

	tests := []struct {
		name              string
		objectivePriority int
		class             parsedPriorityClass
		want              int
	}{
		{name: "sheddable replaces a positive objective", objectivePriority: 2, class: sheddable, want: metadata.SheddableAdmissionPriority},
		{name: "sheddable replaces an already negative objective", objectivePriority: -5, class: sheddable, want: metadata.SheddableAdmissionPriority},
		{name: "critical keeps a positive objective", objectivePriority: 2, class: critical, want: 2},
		{name: "critical does not promote a negative objective", objectivePriority: -1, class: critical, want: -1},
		{name: "critical_keeps_a_priority_below_the_sheddable_band", objectivePriority: -5, class: critical, want: -5},
		{name: "invalid keeps the objective priority", objectivePriority: 2, class: invalid, want: 2},
		{name: "invalid_keeps_a_priority_below_the_sheddable_band", objectivePriority: -5, class: invalid, want: -5},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, test.want, admissionPriority(test.objectivePriority, test.class))
		})
	}
}

func TestPriorityClassShed(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		err  error
		want bool
	}{
		{
			name: "saturated pool",
			err: errcommon.Error{
				Code:    errcommon.ResourceExhausted,
				Msg:     "system saturated, sheddable request dropped",
				Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonSaturated)},
			},
			want: true,
		},
		{
			name: "flow control capacity",
			err: errcommon.Error{
				Code:    errcommon.ResourceExhausted,
				Msg:     "request rejected by flow control",
				Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonSaturated)},
			},
			want: true,
		},
		{
			name: "queue expiry",
			err: errcommon.Error{
				Code:    errcommon.ResourceExhausted,
				Msg:     "request timed out in queue",
				Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonTTLExpired)},
			},
		},
		{
			name: "per_flow_limit",
			err: errcommon.Error{
				Code:    errcommon.ResourceExhausted,
				Msg:     "request rejected by flow control",
				Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonFlowLimit)},
			},
		},
		{
			name: "no endpoints",
			err: errcommon.Error{
				Code:    errcommon.ServiceUnavailable,
				Msg:     "no endpoints available",
				Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonNoEndpoints)},
			},
		},
		{
			name: "client disconnect",
			err: errcommon.Error{
				Code:    errcommon.ServiceUnavailable,
				Msg:     "client disconnected",
				Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonContextCancelled)},
			},
		},
		{
			name: "wrapped saturated drop",
			err: fmt.Errorf("admit: %w", errcommon.Error{
				Code:    errcommon.ResourceExhausted,
				Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonSaturated)},
			}),
			want: true,
		},
		{
			name: "plain error",
			err:  errors.New("boom"),
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			_, saturated := saturatedAdmissionError(test.err)
			assert.Equal(t, test.want, saturated)
		})
	}
}

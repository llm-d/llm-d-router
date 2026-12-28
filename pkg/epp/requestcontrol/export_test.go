/*
Copyright 2025 The Kubernetes Authors.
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

package requestcontrol

import (
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// The tests in package requestcontrol_test drive the director through the
// ext_proc server in pkg/epp/handlers. That package imports this one, so those
// tests cannot be part of it. This file exposes the helpers they share with the
// tests in this package.

// NewSinglePodDirectorWith exposes newSinglePodDirectorWith.
var NewSinglePodDirectorWith = newSinglePodDirectorWith

// NewMockScheduler returns a scheduler that answers every request with result.
func NewMockScheduler(result *fwksched.SchedulingResult) Scheduler {
	return &mockScheduler{scheduleResults: result}
}

// NewMockAdmissionPlugin returns an admitter that denies every request with
// denialError, or admits it when denialError is nil.
func NewMockAdmissionPlugin(name string, denialError error) fwkrh.Admitter {
	return newMockAdmissionPlugin(name, denialError)
}

// NewMockRequestHeaderPlugin returns a request header plugin that applies modify to the request.
func NewMockRequestHeaderPlugin(name string, modify func(*fwksched.InferenceRequest)) fwkrh.RequestHeaderProcessor {
	return &mockRequestHeaderPlugin{name: name, modifyFn: modify}
}

// WithMockAdmissionRelease replaces d's admission controller with a mock that invokes release on
// ReleaseDispatchReservation.
func WithMockAdmissionRelease(d *Director, release func(requestID string)) {
	d.admissionController = &mockAdmissionController{releaseDispatch: release}
}

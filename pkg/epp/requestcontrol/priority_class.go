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

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

// sheddableAdmissionPriority is the negative band used when the priority class is
// sheddable. It matches the default negative flow-control band: any priority below
// zero is sheddable, and every over-quota request shares this one band.
const sheddableAdmissionPriority = metadata.SheddableAdmissionPriority

// parsedPriorityClass is the resolved priority-class hint.
// class is always critical or sheddable. invalid means the header was present
// but empty, unrecognized, or repeated, so class was forced to critical.
type parsedPriorityClass struct {
	class   string
	invalid bool
}

// admissionPriority applies the priority class to the InferenceObjective priority.
// Sheddable replaces that priority with the negative band. Critical, missing, and
// invalid values leave it unchanged, including when the objective is already negative.
func admissionPriority(objectivePriority int, class parsedPriorityClass) int {
	if class.class == metadata.PriorityClassSheddable {
		return sheddableAdmissionPriority
	}
	return objectivePriority
}

// parsePriorityClass reads x-llm-d-inference-priority-class.
// Values match exactly and in lowercase. A missing header is critical. An empty or
// unrecognized value is critical and invalid, and so is a repeated header, whatever its
// values. The raw header value is not retained.
func parsePriorityClass(headers map[string]string, repeated bool) parsedPriorityClass {
	if repeated {
		return parsedPriorityClass{class: metadata.PriorityClassCritical, invalid: true}
	}
	value, ok := metadata.GetLowerCaseHeaderValue(headers, metadata.PriorityClassKey)
	if !ok {
		return parsedPriorityClass{class: metadata.PriorityClassCritical}
	}
	switch value {
	case metadata.PriorityClassCritical:
		return parsedPriorityClass{class: metadata.PriorityClassCritical}
	case metadata.PriorityClassSheddable:
		return parsedPriorityClass{class: metadata.PriorityClassSheddable}
	default:
		return parsedPriorityClass{class: metadata.PriorityClassCritical, invalid: true}
	}
}

// priorityClassShed reports whether admission rejected a request because the pool, or the
// flow-control queue in front of it, was full. Both rejections carry rejected-saturated.
// A queue-wait expiry, a per-flow limit, a missing pool, a client disconnect, and an internal
// error are not sheds.
func priorityClassShed(err error) bool {
	var admissionErr errcommon.Error
	return errors.As(err, &admissionErr) &&
		admissionErr.Headers[errcommon.RequestDroppedReasonHeaderKey] == string(errcommon.RequestDroppedReasonSaturated)
}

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

package utils

import (
	"fmt"
	"math"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/util/sets"
)

// Workload kinds carrying a spec.template that ApplyDeploymentOverrides mutates.
// The router chart renders the EPP as a StatefulSet for priorityRouting or
// gkePreferredBackends and as a Deployment otherwise.
const (
	KindDeployment  = "Deployment"
	KindStatefulSet = "StatefulSet"
)

const (
	// Kubernetes corev1.Probe defaults applied when a manifest omits the field.
	defaultProbePeriodSeconds    int32 = 10
	defaultProbeFailureThreshold int32 = 3
)

var overridableKinds = sets.New(KindDeployment, KindStatefulSet)

// DeploymentOverrides configures test-only mutations applied to workload
// objects before creation so E2E suites do not modify manifests shared with dev
// environments. Zero-valued fields leave the corresponding pod template fields
// unchanged.
type DeploymentOverrides struct {
	// TerminationGracePeriodSeconds, when non-nil, sets
	// spec.template.spec.terminationGracePeriodSeconds.
	TerminationGracePeriodSeconds *int64

	// ProbePeriodSeconds, when positive, lowers periodSeconds on existing
	// readinessProbe and startupProbe definitions across containers and
	// initContainers whose effective period is larger, scaling failureThreshold
	// with ceiling division so period * failureThreshold does not shrink.
	// livenessProbe and timeoutSeconds are left unchanged.
	ProbePeriodSeconds int32
}

// ApplyDeploymentOverrides mutates obj in place when obj carries a pod template
// this package can override, which is a Deployment or a StatefulSet. Other kinds
// and nil inputs are left unchanged.
func ApplyDeploymentOverrides(obj *unstructured.Unstructured, overrides DeploymentOverrides) error {
	if overrides.TerminationGracePeriodSeconds != nil && *overrides.TerminationGracePeriodSeconds < 0 {
		return fmt.Errorf("terminationGracePeriodSeconds must be non-negative, got %d", *overrides.TerminationGracePeriodSeconds)
	}
	if overrides.ProbePeriodSeconds < 0 {
		return fmt.Errorf("probePeriodSeconds must be non-negative, got %d", overrides.ProbePeriodSeconds)
	}
	if overrides.TerminationGracePeriodSeconds == nil && overrides.ProbePeriodSeconds == 0 {
		return nil
	}
	if obj == nil || !overridableKinds.Has(obj.GetKind()) {
		return nil
	}
	// Deployment and StatefulSet expose the same spec.template, so overrides act
	// on that subtree rather than on a kind-specific workload type.
	rawTemplate, found, err := unstructured.NestedMap(obj.Object, "spec", "template")
	if err != nil {
		return fmt.Errorf("read pod template of %s %q: %w", obj.GetKind(), obj.GetName(), err)
	}
	if !found {
		return fmt.Errorf("%s %q has no spec.template", obj.GetKind(), obj.GetName())
	}
	var template corev1.PodTemplateSpec
	if err := runtime.DefaultUnstructuredConverter.FromUnstructured(rawTemplate, &template); err != nil {
		return fmt.Errorf("decode pod template of %s %q: %w", obj.GetKind(), obj.GetName(), err)
	}
	if overrides.TerminationGracePeriodSeconds != nil {
		template.Spec.TerminationGracePeriodSeconds = overrides.TerminationGracePeriodSeconds
	}
	if overrides.ProbePeriodSeconds > 0 {
		tightenContainerProbes(template.Spec.Containers, overrides.ProbePeriodSeconds)
		tightenContainerProbes(template.Spec.InitContainers, overrides.ProbePeriodSeconds)
	}
	updated, err := runtime.DefaultUnstructuredConverter.ToUnstructured(&template)
	if err != nil {
		return fmt.Errorf("encode pod template of %s %q: %w", obj.GetKind(), obj.GetName(), err)
	}
	if err := unstructured.SetNestedMap(obj.Object, updated, "spec", "template"); err != nil {
		return fmt.Errorf("set pod template of %s %q: %w", obj.GetKind(), obj.GetName(), err)
	}
	return nil
}

func tightenContainerProbes(containers []corev1.Container, targetPeriod int32) {
	for i := range containers {
		tightenProbe(containers[i].ReadinessProbe, targetPeriod)
		tightenProbe(containers[i].StartupProbe, targetPeriod)
	}
}

func tightenProbe(probe *corev1.Probe, targetPeriod int32) {
	if probe == nil {
		return
	}
	oldPeriod := probe.PeriodSeconds
	if oldPeriod <= 0 {
		oldPeriod = defaultProbePeriodSeconds
	}
	if oldPeriod <= targetPeriod {
		return
	}
	oldThreshold := probe.FailureThreshold
	if oldThreshold <= 0 {
		oldThreshold = defaultProbeFailureThreshold
	}
	scaled := (int64(oldPeriod)*int64(oldThreshold) + int64(targetPeriod) - 1) / int64(targetPeriod)
	if scaled > math.MaxInt32 {
		scaled = math.MaxInt32
	}
	probe.PeriodSeconds = targetPeriod
	probe.FailureThreshold = int32(scaled)
}

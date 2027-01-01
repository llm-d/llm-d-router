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

package config

import (
	"fmt"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
)

// Config is the configuration loaded from the text based configuration
type Config struct {
	SchedulerConfig    *scheduling.SchedulerConfig
	SaturationDetector fwkfc.SaturationDetector
	DataConfig         *datalayer.Config
	FlowControlConfig  *flowcontrol.Config
	ParserRegistry     *parsing.ParserRegistry
	// PropagatePriority mirrors requestHandler.propagatePriority: when true the
	// director injects the resolved priority into the outbound request body.
	PropagatePriority bool
	// ComposeFairnessIDs mirrors requestHandler.composeFairnessIDs: when true the
	// director composes the fairness-ID header with the agent identity into
	// "<tenant>/<session>".
	ComposeFairnessIDs bool
	// RequestStreamUsage mirrors requestHandler.requestStreamUsage: when true
	// the director asks for usage in OpenAI chat completions, completions and
	// vLLM /inference/v1/generate streams whose client did not.
	RequestStreamUsage bool
	// ForwardInputControlHeaders mirrors requestHandler.forwardInputControlHeaders:
	// when true the EPP passes the client's input-control headers to the chosen
	// endpoint (a multi-cluster hub's cluster EPPs).
	ForwardInputControlHeaders bool
	// BodyFieldsSanitizationPolicy mirrors
	// requestHandler.bodyFieldsSanitizationPolicy: "strip" (default), "reject",
	// or "trustCaller".
	BodyFieldsSanitizationPolicy reqcommon.BodyFieldsSanitizationPolicy
	// TrustedCallerAuth verifies x-llm-d-trusted-caller-auth headers from
	// trusted internal callers such as the Coordinator. Nil when unconfigured.
	TrustedCallerAuth *reqcommon.TrustedCallerAuth
	// DataProducerPhases places the producers listed in
	// requestHandler.dataProducers, keyed by plugin name, in
	// DataProducerPhaseRequestHandling. Producers not listed are absent.
	DataProducerPhases map[string]fwkrh.DataProducerPhase
	// SerializeSchedulingProducers mirrors
	// requestHandler.serializeSchedulingProducers: plugin instance names whose
	// scheduling-phase Produce -> Admit -> Schedule -> PreRequest commit run
	// atomically under the Director's scheduling lock.
	SerializeSchedulingProducers []string
}

func (c *Config) String() string {
	if c == nil {
		return "<nil>"
	}
	// Define a local type definition to prevent infinite recursion when calling Sprintf("%+v").
	// A new type definition inherits the struct fields but does not copy its methods,
	// bypassing the Stringer check and allowing a safe reflection-based field dump.
	type temp Config
	return fmt.Sprintf("%+v", temp(*c))
}

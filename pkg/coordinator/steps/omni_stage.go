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

package steps

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// OmniStageStepName is the type name an omni-stage step registers under.
const OmniStageStepName = "omni-stage"

// omniRunPath is the per-stage endpoint each Omni stage server exposes.
const omniRunPath = "/v1/run"

func init() {
	pipeline.Register(OmniStageStepName, NewOmniStageStep)
}

// OmniStageStep drives one stage of a multi-stage Omni pipeline (for example
// thinker -> talker -> code2wav) by calling that stage's /v1/run over the
// gateway. It is the control plane only: it triggers the stage, lets the
// endpoint picker choose a replica (via the x-llm-d-epp-profile header), and
// threads the small stage-handoff token to the next step. The heavy payload
// (hidden states, audio) moves out-of-band between stage workers over Omni's
// own connector and never passes through the coordinator.
//
// A pipeline registers one omni-stage step per stage, in order. Stage 0 sends
// the request body as the stage input; each later stage sends the handoff token
// its predecessor stored on RequestContext. The stage whose /v1/run returns a
// final output is terminal and ends the pipeline.
//
// NOTE (scaffold): the request/response shaping here follows Omni's current
// one-shot /v1/run contract. Route-aware pre/post (building the OpenAI response
// from the terminal stage) and streaming are tracked separately and are not
// implemented in this step yet; see writeTerminalOutput.
type OmniStageStep struct {
	stageID  int
	profile  string
	gwClient *gateway.Client
}

// NewOmniStageStep builds an OmniStageStep from its YAML params. Required:
//   - stage_id: the non-negative stage index this step drives.
//   - profile:  the scheduling-profile name sent as x-llm-d-epp-profile, which
//     selects the stage's pool so the endpoint picker scores its replicas
//     (for example "thinker", "talker", "code2wav").
func NewOmniStageStep(gwClient *gateway.Client, params map[string]any) (pipeline.Step, error) {
	if gwClient == nil {
		return nil, errors.New("omni-stage: gateway client is required")
	}
	stageID, ok, err := paramInt(params, "stage_id")
	if err != nil {
		return nil, fmt.Errorf("omni-stage: %w", err)
	}
	if !ok {
		return nil, errors.New("omni-stage: stage_id is required")
	}
	if stageID < 0 {
		return nil, fmt.Errorf("omni-stage: stage_id must be non-negative, got %d", stageID)
	}
	profile, err := paramString(params, "profile")
	if err != nil {
		return nil, fmt.Errorf("omni-stage: %w", err)
	}
	if profile == "" {
		return nil, errors.New("omni-stage: profile is required")
	}
	return &OmniStageStep{stageID: stageID, profile: profile, gwClient: gwClient}, nil
}

func (s *OmniStageStep) Name() string { return OmniStageStepName }

// runRequest is the JSON body of a /v1/run call. StageInput is a prompt object
// for stage 0 and the encoded handoff string returned by the previous call for
// later stages (Omni's RunRequest.stage_input: dict | str).
//
// Omni's RunRequest also carries an optional replica_id for cross-stage replica
// pinning; it is intentionally omitted here until that affinity is designed, so
// the endpoint picker chooses each stage's replica freely.
type runRequest struct {
	StageID    int `json:"stage_id"`
	StageInput any `json:"stage_input"`
}

// runResponse is the JSON body a /v1/run call returns: either the next stage's
// id and handoff token, or the terminal stage's encoded output.
type runResponse struct {
	StageID    *int    `json:"stage_id,omitempty"`
	StageInput *string `json:"stage_input,omitempty"`
	Output     *string `json:"output,omitempty"`
}

// Execute calls this stage's /v1/run and either threads the handoff to the next
// step or, when the stage is terminal, writes the output and ends the pipeline
// with pipeline.ErrPipelineDone.
func (s *OmniStageStep) Execute(ctx context.Context, reqCtx *pipeline.RequestContext) error {
	logger := log.FromContext(ctx).WithName(OmniStageStepName)

	stageInput, err := s.stageInput(reqCtx)
	if err != nil {
		return err
	}

	body, err := json.Marshal(runRequest{StageID: s.stageID, StageInput: stageInput})
	if err != nil {
		return fmt.Errorf("omni-stage: marshal: %w", err)
	}

	logger.V(logutil.DEFAULT).Info("running stage", "stage_id", s.stageID, "profile", s.profile)
	resp, err := postToGateway(ctx, logger, s.gwClient, gatewayRequest{
		logMsg:   "run request",
		step:     OmniStageStepName,
		upstream: coordmetrics.UpstreamOmniStage,
		path:     omniRunPath,
		body:     body,
		headers:  gatewayHeaders(reqCtx, s.profile),
	})
	if err != nil {
		return err
	}
	defer func() { _ = resp.Body.Close() }()

	var out runResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return fmt.Errorf("omni-stage: decode stage %d response: %w", s.stageID, err)
	}

	// Terminal stage: the pipeline ends here.
	if out.Output != nil {
		if err := s.writeTerminalOutput(reqCtx, *out.Output); err != nil {
			return err
		}
		return pipeline.ErrPipelineDone
	}

	// Non-terminal: thread the handoff to the next omni-stage step.
	if out.StageInput == nil || out.StageID == nil {
		return fmt.Errorf("omni-stage: stage %d returned neither an output nor a next stage_input", s.stageID)
	}
	if *out.StageID != s.stageID+1 {
		return fmt.Errorf("omni-stage: stage %d returned next stage_id %d, expected %d",
			s.stageID, *out.StageID, s.stageID+1)
	}
	reqCtx.OmniStageInput = *out.StageInput
	return nil
}

// stageInput returns the stage_input for this call. Stage 0 sends the request
// body as the prompt object; a later stage sends the handoff token its
// predecessor stored on RequestContext.
func (s *OmniStageStep) stageInput(reqCtx *pipeline.RequestContext) (any, error) {
	if s.stageID == 0 {
		// NOTE (scaffold): stage 0 currently forwards the parsed request body as
		// the prompt object. Route-aware /v1/run will take the original chat body
		// and do pre-processing in the stage; this is the placeholder until then.
		return reqCtx.Body, nil
	}
	if reqCtx.OmniStageInput == "" {
		return nil, fmt.Errorf("omni-stage: stage %d has no upstream stage_input "+
			"(is an earlier omni-stage step missing from the pipeline?)", s.stageID)
	}
	return reqCtx.OmniStageInput, nil
}

// writeTerminalOutput emits the terminal stage's result to the client.
//
// NOTE (scaffold): Omni's terminal /v1/run returns an opaque encoded output
// (a msgpack-serialized RequestOutput) that only Python can turn into an OpenAI
// chat response. Until route-aware /v1/run returns a client-shaped response,
// this writes the encoded output verbatim so the sequencing is testable
// end-to-end; it is the seam that route-aware post-processing replaces. It is
// written as octet-stream rather than JSON because the payload is an opaque
// blob, not a JSON document.
func (s *OmniStageStep) writeTerminalOutput(reqCtx *pipeline.RequestContext, output string) error {
	if reqCtx.ResponseWriter == nil {
		// A terminal step reached without a ResponseWriter is a coordinator bug:
		// ErrPipelineDone would otherwise report success with nothing written.
		return fmt.Errorf("omni-stage: stage %d is terminal but no ResponseWriter is set", s.stageID)
	}
	reqCtx.ResponseWriter.Header().Set("Content-Type", "application/octet-stream")
	reqCtx.ResponseWriter.WriteHeader(http.StatusOK)
	_, err := reqCtx.ResponseWriter.Write([]byte(output))
	return err
}

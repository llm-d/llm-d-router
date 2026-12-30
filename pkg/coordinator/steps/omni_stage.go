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

// OmniStageStepName is the config type an omni-stage step registers under.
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
// its predecessor stored on RequestContext. A stage whose /v1/run returns a
// final output is terminal and ends the pipeline.
//
// Route-aware pre/post processing, streaming, and the out-of-band connector
// handshake are tracked in llm-d/llm-d-router#4879.
type OmniStageStep struct {
	stageID  int
	profile  string
	terminal bool
	// name is the per-stage step name reported by Name(), so metrics, timings,
	// and spans are attributed to this stage rather than merged across stages.
	name     string
	gwClient *gateway.Client
}

// NewOmniStageStep builds an OmniStageStep from its YAML params. Required:
//   - stage_id: the non-negative stage index this step drives.
//   - profile:  the scheduling-profile name sent as x-llm-d-epp-profile, which
//     selects the stage's pool so the endpoint picker scores its replicas
//     (for example "thinker", "talker", "code2wav").
//
// Optional:
//   - terminal: set true on the stage that must return the final output. A
//     terminal stage that returns a next stage_input instead is an error,
//     rather than ending the pipeline with an empty response.
func NewOmniStageStep(gwClient *gateway.Client, params map[string]any) (pipeline.Step, error) {
	if gwClient == nil {
		return nil, errors.New("omni-stage: gateway client is required")
	}
	if err := rejectUnknownParams(OmniStageStepName, params, "stage_id", "profile", "terminal"); err != nil {
		return nil, err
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
	terminal, _, err := paramBool(params, "terminal")
	if err != nil {
		return nil, fmt.Errorf("omni-stage: %w", err)
	}
	return &OmniStageStep{
		stageID:  stageID,
		profile:  profile,
		terminal: terminal,
		name:     OmniStageStepName + "/" + profile,
		gwClient: gwClient,
	}, nil
}

func (s *OmniStageStep) Name() string { return s.name }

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
// step or, when the stage returns a final output, writes it and ends the
// pipeline with pipeline.ErrPipelineDone.
func (s *OmniStageStep) Execute(ctx context.Context, reqCtx *pipeline.RequestContext) error {
	logger := log.FromContext(ctx).WithName(s.name)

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
		step:     s.name,
		upstream: coordmetrics.UpstreamOmniStage,
		path:     omniRunPath,
		body:     [][]byte{body},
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

	// A response must carry exactly one of output or stage_input.
	if out.Output != nil && out.StageInput != nil {
		return fmt.Errorf("omni-stage: stage %d returned both an output and a next stage_input", s.stageID)
	}

	// Terminal: the stage produced the final output, so the pipeline ends.
	if out.Output != nil {
		if err := s.writeTerminalOutput(reqCtx, *out.Output); err != nil {
			return err
		}
		return pipeline.ErrPipelineDone
	}

	// A terminal stage must return an output; a handoff (or nothing) is a bug
	// that would otherwise end the pipeline with an empty response.
	if s.terminal {
		return fmt.Errorf("omni-stage: terminal stage %d returned no output", s.stageID)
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

// stageInput returns the stage_input for this call. Stage 0 forwards the parsed
// request body as the prompt object; a later stage sends the handoff token its
// predecessor stored on RequestContext.
func (s *OmniStageStep) stageInput(reqCtx *pipeline.RequestContext) (any, error) {
	if s.stageID == 0 {
		return reqCtx.Body, nil
	}
	if reqCtx.OmniStageInput == "" {
		return nil, fmt.Errorf("omni-stage: stage %d has no upstream stage_input "+
			"(is an earlier omni-stage step missing from the pipeline?)", s.stageID)
	}
	return reqCtx.OmniStageInput, nil
}

// writeTerminalOutput writes the terminal stage's encoded output to the client
// verbatim, as an opaque blob (application/octet-stream). Route-aware response
// assembly (turning it into a route-shaped response) is tracked in
// llm-d/llm-d-router#4879.
func (s *OmniStageStep) writeTerminalOutput(reqCtx *pipeline.RequestContext, output string) error {
	if reqCtx.ResponseWriter == nil {
		// A terminal stage reached without a ResponseWriter is a coordinator bug:
		// ErrPipelineDone would otherwise report success with nothing written.
		return fmt.Errorf("omni-stage: stage %d is terminal but no ResponseWriter is set", s.stageID)
	}
	reqCtx.ResponseWriter.Header().Set("Content-Type", "application/octet-stream")
	reqCtx.ResponseWriter.WriteHeader(http.StatusOK)
	if _, err := reqCtx.ResponseWriter.Write([]byte(output)); err != nil {
		// The 200 and headers are already on the wire, so signal that the client
		// was answered and the handler must not write a second response.
		return &pipeline.ResponseWrittenError{Step: s.name, StatusCode: http.StatusOK, Cause: err}
	}
	return nil
}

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
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"

	"github.com/go-logr/logr"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/usage"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// Values of the prompt_token_parity step parameter (ParamPromptTokenParity).
const (
	promptTokenParityOff   = "off"
	promptTokenParityWarn  = "warn"
	promptTokenParityError = "error"
)

func parsePromptTokenParity(params map[string]any) (string, error) {
	mode, err := paramString(params, ParamPromptTokenParity)
	if err != nil {
		return "", err
	}
	switch mode {
	case "":
		return promptTokenParityWarn, nil
	case promptTokenParityOff, promptTokenParityWarn, promptTokenParityError:
		return mode, nil
	default:
		return "", fmt.Errorf("%s must be %q, %q or %q, got %q",
			ParamPromptTokenParity, promptTokenParityOff, promptTokenParityWarn, promptTokenParityError, mode)
	}
}

// parityCheck compares the prompt token count a worker reports with the
// number of token IDs the render step produced, which is what the EPP scored
// and, when prefill ran, what it ran on. A difference means the worker rendered a different
// prompt: it ignored forwarded IDs (vLLM does for messages with non-text
// content or with echo set) or the two renderers disagree (tokenizer, chat
// template, processor version, chat_template_kwargs). Either way a KV cache
// built from the rendered sequence does not match and the worker silently
// recomputes the prompt, so the only visible symptom without this check is a
// slower request. The decode step and the conditional-decode fast path both
// run it; a served cache hit is a KV-reuse case like any other.
type parityCheck struct {
	logger       logr.Logger
	step         string
	mode         string
	requestID    string
	model        string
	apiType      reqcommon.APIType
	idsForwarded bool
	expected     int
	reported     bool
}

// setupParity prepares the parity check for one leg whose request body is
// about to be sent. It returns nil when the mode is off, no tokens were
// rendered, a generate request carries content_parts (the worker expands their
// placeholders, so its count differs from the client's token_ids), or the
// client's stream_options is present but not an object: the body is then
// forwarded byte for byte and the worker's own answer to it is not something to
// compare. Otherwise it may add stream_options.include_usage to body so a
// streamed chat, completions or vLLM generate reply carries a usage frame to
// compare, and reports that through injected so the response writer drops that
// frame again.
func setupParity(step, mode string, logger logr.Logger, reqCtx *pipeline.RequestContext, body map[string]any) (check *parityCheck, injected bool) {
	if mode == promptTokenParityOff || len(reqCtx.TokenIDs) == 0 {
		return nil, false
	}
	apiType := reqcommon.DetectAPIType(reqCtx.OriginalPath)
	if apiType == reqcommon.APITypeVLLMGenerate && hasContentParts(body) {
		return nil, false
	}
	injected, invalid := reqcommon.InjectIncludeUsage(body, reqCtx.Stream, apiType)
	if invalid {
		return nil, false
	}
	return &parityCheck{
		logger:       logger,
		step:         step,
		mode:         mode,
		requestID:    reqCtx.RequestID,
		model:        reqCtx.Model,
		apiType:      apiType,
		idsForwarded: idsForwardedIn(body, apiType),
		expected:     expectedPromptTokens(reqCtx, body, apiType),
	}, injected
}

// expectedPromptTokens returns the prompt token count the worker should report.
// A completions worker cuts its prompt to truncate_prompt_tokens. Render applies
// that limit to a text prompt but keeps a client's token array whole. A limit of
// -1 stands for the model's own, which is not known here.
func expectedPromptTokens(reqCtx *pipeline.RequestContext, body map[string]any, apiType reqcommon.APIType) int {
	count := len(reqCtx.TokenIDs)
	if apiType != reqcommon.APITypeCompletions {
		return count
	}
	value, _ := reqcommon.FieldValue(body, reqcommon.FieldTruncatePromptTokens)
	if limit, err := reqcommon.NonNegativeInt(value); err == nil {
		return min(count, limit)
	}
	return count
}

// hasContentParts reports whether body carries any content_parts element. Raw
// JSON is read only up to the first one, since it can hold large inline media.
func hasContentParts(body map[string]any) bool {
	switch parts := body["content_parts"].(type) {
	case json.RawMessage:
		dec := json.NewDecoder(bytes.NewReader(parts))
		start, err := dec.Token()
		return err == nil && start == json.Delim('[') && dec.More()
	case []any:
		return len(parts) > 0
	default:
		return false
	}
}

// idsForwardedIn reports whether the leg's body carries the prompt's token IDs,
// so the worker should not render at all: the generate route by definition,
// completions when the prompt holds IDs from the step or from the client, and the
// chat-shaped routes when kv_transfer_params.prompt_token_ids is set (vLLM reuses
// it on text requests). It reads the body rather than the route so the label follows
// whatever a step sends.
func idsForwardedIn(body map[string]any, apiType reqcommon.APIType) bool {
	switch apiType {
	case reqcommon.APITypeVLLMGenerate:
		return true
	case reqcommon.APITypeCompletions:
		_, ok := body[reqcommon.FieldPrompt].([]uint32)
		return ok
	}
	kv, ok := body[reqcommon.FieldKVTransferParams].(map[string]any)
	return ok && kv[reqcommon.FieldPromptTokenIDs] != nil
}

// willScanSSEStream reports whether parityResponseWriter will wrap a streaming
// response in an SSE-scanning usage.ResponseWriter.
func willScanSSEStream(reqCtx *pipeline.RequestContext, check *parityCheck) bool {
	return reqCtx.Stream && (reqCtx.PrefillCachedTokens != nil || reqCtx.PrefillCreatedCacheTokens != nil || check != nil)
}

// parityResponseWriter returns the writer a leg's response is streamed
// through, and the function that flushes whatever it buffered. Without a
// prefill count and without a parity check the client gets the worker's bytes
// untouched; with only a check the writer is a passthrough that reads usage on
// the side.
func parityResponseWriter(reqCtx *pipeline.RequestContext, check *parityCheck, injected bool, sseObs *usage.SSEResponseObserver) (http.ResponseWriter, func() error) {
	if reqCtx.PrefillCachedTokens == nil && reqCtx.PrefillCreatedCacheTokens == nil && check == nil {
		return reqCtx.ResponseWriter, func() error { return nil }
	}
	opts := usageOptions(reqCtx, check, injected)
	if reqCtx.Stream {
		opts.SSEObserver = sseObs
	}
	return usage.NewResponseWriter(reqCtx.ResponseWriter, opts, reqCtx.Stream)
}

// usageOptions is what a leg's reply does with its usage blocks: report them to
// the parity check, write the prefill cache-hit count into them, and, when the
// step injected include_usage, drop the usage-only frame the client did not ask
// for.
func usageOptions(reqCtx *pipeline.RequestContext, check *parityCheck, injected bool) usage.Options {
	opts := usage.Options{
		CachedTokens:       reqCtx.PrefillCachedTokens,
		CreatedCacheTokens: reqCtx.PrefillCreatedCacheTokens,
		DropUsageOnlyFrame: injected,
	}
	if check != nil {
		opts.OnUsage = check.onUsage
	}
	return opts
}

// applyForcedUsage does for a forced reply's usage block what
// parityResponseWriter does for a pass-through reply's, in the same order: the
// parity check reads the block as the pod reported it, then the cached-token
// and cache-write counts are overwritten with prefill's. A forced reply is
// encoded from its fold, so its block is read and rewritten in place before
// encoding.
func applyForcedUsage(reqCtx *pipeline.RequestContext, check *parityCheck, block map[string]any) {
	usageOptions(reqCtx, check, false).Apply(block)
}

// onUsage is called for each usage block in the response. Only the first
// block that carries a prompt count is judged: a streamed Messages response
// reports input_tokens on message_start and again on the final usage, and both
// describe the same prompt. usage.PromptTokens folds the Messages cache split
// back in, so a request whose prompt was served from prefill's KV compares as
// a match, not a short count.
func (p *parityCheck) onUsage(block map[string]any) {
	if p.reported {
		return
	}
	got, ok := usage.PromptTokens(block)
	if !ok {
		return
	}
	p.reported = true
	recordPromptTokenMismatch(p.logger, p.mode, p.step, p.requestID, p.model, p.apiType, p.idsForwarded, p.expected, got)
}

// recordPromptTokenMismatch compares got against expected and records the
// prompt_token_mismatch_total metric and log entry when they differ. On HTTP
// paths expected is the count from expectedPromptTokens. On gRPC legs it is the
// number of token IDs in the client request, or the prefill worker's count.
func recordPromptTokenMismatch(
	logger logr.Logger,
	mode, step, requestID, model string,
	apiType reqcommon.APIType,
	idsForwarded bool,
	expected, got int,
) {
	if mode == promptTokenParityOff || got == expected {
		return
	}
	coordmetrics.IncPromptTokenMismatch(model, apiType.String(), idsForwarded)
	keysAndValues := []any{
		"request_id", requestID,
		"step", step,
		"expected_tokens", expected,
		"worker_prompt_tokens", got,
		"api_type", apiType,
		"ids_forwarded", idsForwarded,
	}
	if mode == promptTokenParityError {
		coordmetrics.IncStepErrorTotal(step, coordmetrics.ErrorCodePromptTokenMismatch)
		logger.Error(nil, "prompt token mismatch", keysAndValues...)
		return
	}
	logger.Info("prompt token mismatch", keysAndValues...)
}

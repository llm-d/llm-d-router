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

package tokenizer

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"time"

	"github.com/cespare/xxhash/v2"
	"github.com/google/uuid"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
)

// errUnsupportedBody reports a body a backend cannot read, such as the
// passthrough parser's raw payload. It has no prompt to tokenize, so the
// plugin produces no TokenizedRequest and returns no error.
var errUnsupportedBody = errors.New("unsupported request body type")

// tokenInputProducer turns a request body into a TokenizedRequest. Backends vary
// in fidelity (render, passthrough, or estimate); callers never branch on which produced it.
type tokenInputProducer interface {
	produce(ctx context.Context, body *fwkrequest.InferenceRequestBody) (*fwkrequest.TokenizedRequest, error)
}

// passthroughBackend accepts only pre-tokenized Generate requests that already
// carry exact engine token IDs (token-array Completions, token-array
// Embeddings, and kv_transfer_params.prompt_token_ids are handled before
// backend dispatch by clientPromptTokenIDs, and pre-populated TokenizedRequest
// skips Produce). Text prompts return errUnsupportedBody so pseudo-tokens never
// reach exact-token consumers.
type passthroughBackend struct{}

func (passthroughBackend) produce(_ context.Context, body *fwkrequest.InferenceRequestBody) (*fwkrequest.TokenizedRequest, error) {
	if body.Generate != nil && len(body.Generate.TokenIDs) > 0 {
		return &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{
			TokenIDs:           body.Generate.TokenIDs,
			MultiModalFeatures: convertMMFeaturesToUpstream(body.Generate.Features),
		}}}, nil
	}
	return nil, errUnsupportedBody
}

// timeoutAware is implemented by backends (and the tokenizers they wrap) whose
// produce step can exceed the default data-producer timeout and that manage
// their own. The plugin surfaces it so the director extends its budget.
type timeoutAware interface {
	produceTimeout() time.Duration
}

// produceTimeout reports the wrapped tokenizer's timeout when it manages one.
func (b renderBackend) produceTimeout() time.Duration {
	if ta, ok := b.tk.(timeoutAware); ok {
		return ta.produceTimeout()
	}
	return 0
}

const (
	// warmupImage is a 1x1 PNG data URL used to prime the multimodal processor.
	warmupImage = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="

	warmupAttempts      = 24
	warmupRetryInterval = 5 * time.Second
)

// warmer is implemented by backends that prime themselves at load time.
type warmer interface {
	warmup(ctx context.Context)
}

// warmup primes the render path so the first request does not pay the cold-start
// cost. It retries a text render until the backend responds, then issues a
// best-effort multimodal render. It returns on success, on the attempt cap, on
// an authentication rejection, or on context cancellation.
func (b renderBackend) warmup(ctx context.Context) {
	logger := log.FromContext(ctx)
	ctx = withUnobservedRender(ctx)
	// The warmup credential, when set, authenticates the probe's render calls.
	if b.warmupAuth != "" {
		ctx = withAuthHeader(ctx, b.warmupAuth)
	}
	for i := 0; i < warmupAttempts; i++ {
		_, err := b.legacyMessages.useLegacy(ctx, b.tk, b.modelName)
		if err == nil {
			_, err = b.legacyResponses.useLegacy(ctx, b.tk, b.modelName)
		}
		if err == nil {
			_, err = b.produce(ctx, warmupChat(b.modelName))
		}
		if err == nil {
			_, _ = b.produce(ctx, warmupChat(b.modelName, warmupImage))
			logger.V(logutil.DEBUG).Info("token-producer backend warmed up", "attempts", i+1)
			return
		}
		// An auth rejection will not clear on retry.
		if isRenderAuthError(err) {
			logger.V(logutil.DEFAULT).Info(
				"token-producer backend requires authentication, skipping warmup; "+
					"the first request pays the cold-start cost",
				"err", err)
			return
		}
		select {
		case <-time.After(warmupRetryInterval):
		case <-ctx.Done():
			return
		}
	}
	logger.V(logutil.DEBUG).Info("token-producer backend warmup did not complete")
}

// warmupChat constructs a probe, not an inference request.
func warmupChat(model string, imageURLs ...string) *fwkrequest.InferenceRequestBody {
	parts := make([]any, 0, 1+len(imageURLs))
	parts = append(parts, map[string]any{"type": "text", "text": "warmup"})
	for _, url := range imageURLs {
		parts = append(parts, map[string]any{"type": "image_url", "image_url": map[string]any{"url": url}})
	}
	return &fwkrequest.InferenceRequestBody{
		ChatCompletions: &fwkrequest.ChatCompletionsRequest{},
		Payload:         fwkrequest.PayloadMap{"model": model, "messages": []any{map[string]any{"role": "user", "content": parts}}},
	}
}

// renderBackend produces real token IDs and owns protocol dispatch, including
// the pre-tokenized (Generate) passthrough.
type renderBackend struct {
	tk              tokenizer
	modelName       string
	legacyMessages  *legacyMessagesMode
	legacyResponses *legacyResponsesMode
	warmupAuth      string
}

func (b renderBackend) produce(ctx context.Context, body *fwkrequest.InferenceRequestBody) (*fwkrequest.TokenizedRequest, error) {
	switch {
	case body.Completions != nil:
		return b.renderCompletions(ctx, body)
	case body.ChatCompletions != nil:
		tokenIDs, mmFeatures, err := b.tk.RenderChat(ctx, body.WirePayload())
		if err != nil {
			return nil, fmt.Errorf("tokenization failed: %w", err)
		}
		return &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{
			TokenIDs:           tokenIDs,
			MultiModalFeatures: convertMMFeaturesToUpstream(mmFeatures),
		}}}, nil
	case body.Messages != nil:
		legacy, err := b.legacyMessages.useLegacy(ctx, b.tk, b.modelName)
		if err != nil {
			return nil, err
		}
		if legacy {
			return b.renderLegacyMessages(ctx, body)
		}
		tokenIDs, mmFeatures, err := b.tk.RenderMessages(ctx, body.WirePayload())
		if err != nil {
			return nil, fmt.Errorf("tokenization failed: %w", err)
		}
		return &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{
			TokenIDs:           tokenIDs,
			MultiModalFeatures: convertMMFeaturesToUpstream(mmFeatures),
		}}}, nil
	case body.Generate != nil && len(body.Generate.TokenIDs) > 0:
		return &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{
			TokenIDs:           body.Generate.TokenIDs,
			MultiModalFeatures: convertMMFeaturesToUpstream(body.Generate.Features),
		}}}, nil
	case body.Generate != nil && body.Generate.Text != "":
		tokenIDs, _, err := b.tk.Render(ctx, fwkrequest.PayloadMap{"model": b.modelName, "prompt": body.Generate.Text})
		if err != nil {
			return nil, fmt.Errorf("tokenization failed: %w", err)
		}
		return fwkrequest.NewTokenizedRequest(tokenIDs), nil
	case body.Responses != nil:
		legacy, err := b.legacyResponses.useLegacy(ctx, b.tk, b.modelName)
		if err != nil {
			return nil, err
		}
		if legacy {
			return b.renderLegacyResponses(ctx, body)
		}
		tokenIDs, mmFeatures, err := b.tk.RenderResponses(ctx, body.WirePayload())
		if err != nil {
			return nil, fmt.Errorf("tokenization failed: %w", err)
		}
		return &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{
			TokenIDs:           tokenIDs,
			MultiModalFeatures: convertMMFeaturesToUpstream(mmFeatures),
		}}}, nil
	default:
		return nil, errUnsupportedBody
	}
}

// CacheSaltFromBody returns the cache salt from whichever protocol is populated.
// The protocol switch lives here so producers populate TokenizedRequest.CacheSalt
// from one place and consumers read only that field. A speech request with
// extra_params.use_random carries a fresh random component, so the result must be
// derived once per request and stored.
func CacheSaltFromBody(body *fwkrequest.InferenceRequestBody) string {
	switch {
	case body.Conversations != nil:
		return body.Conversations.CacheSalt
	case body.Responses != nil:
		return body.Responses.CacheSalt
	case body.ChatCompletions != nil:
		return body.ChatCompletions.CacheSalt
	case body.Messages != nil:
		return body.Messages.CacheSalt
	case body.Completions != nil:
		return body.Completions.CacheSalt
	case body.Embeddings != nil:
		return body.Embeddings.CacheSalt
	case body.Generate != nil:
		return body.Generate.CacheSalt
	case body.TextToSpeech != nil:
		return speechCacheSalt(body.TextToSpeech)
	case body.Decisions != nil:
		return decisionCacheSalt(body.Decisions)
	default:
		return ""
	}
}

// CacheSaltDomainFromBody returns an internal, non-wire cache partition key for
// endpoints whose prompt framing differs from text endpoints, or "" otherwise.
func CacheSaltDomainFromBody(body *fwkrequest.InferenceRequestBody) string {
	if body == nil || body.Decisions == nil {
		return ""
	}
	if body.Decisions.Protocol != "" {
		return body.Decisions.Protocol
	}
	return fwkrequest.DecisionsPathSuffix
}

func writeSaltString(d *xxhash.Digest, lenBuf []byte, s string) {
	binary.LittleEndian.PutUint64(lenBuf, uint64(len(s)))
	_, _ = d.Write(lenBuf)
	_, _ = d.WriteString(s)
}

func writeSaltBytes(d *xxhash.Digest, lenBuf []byte, b []byte) {
	binary.LittleEndian.PutUint64(lenBuf, uint64(len(b)))
	_, _ = d.Write(lenBuf)
	_, _ = d.Write(b)
}

// decisionCacheSalt derives the prefix-cache salt for a structured decisions
// request (/v1/decisions or /v1/systemone) from its canonicalized
// chat_template_kwargs and optional client cache_salt. Protocol isolation is
// enforced separately via TokenizedRequest.CacheSaltDomain so a client on a
// text endpoint cannot collide with a decisions partition by forging cache_salt.
func decisionCacheSalt(req *fwkrequest.DecisionsRequest) string {
	d := xxhash.New()
	var lenBuf [8]byte
	var kwargs []byte
	if trimmed := bytes.TrimSpace(req.ChatTemplateKwargs); len(trimmed) > 0 && !bytes.Equal(trimmed, jsonNullBytes) {
		if canon := canonicalJSON(trimmed); !bytes.Equal(canon, jsonEmptyObjectBytes) {
			kwargs = canon
		}
	}
	writeSaltBytes(d, lenBuf[:], kwargs)
	writeSaltString(d, lenBuf[:], req.CacheSalt)
	return strconv.FormatUint(d.Sum64(), 16)
}

// speechCacheSalt derives the prefix-cache salt for a speech request from its
// text and conditioning, mirroring the engine's conditioning salt. The engine
// hashes the full input into that salt over placeholder token IDs, so requests
// sharing a text prefix but differing in suffix share no prompt block.
// Seeding the router's block hashes the same way keeps its fingerprint aligned
// with the engine's cache; without the salt, requests differing only in voice,
// language, or reference audio would fingerprint identically. A client-supplied
// salt composes with the derived one, the way the engine composes them.
// Server-side conditioning the request cannot carry, such as a re-uploaded
// voice's creation time, stays outside the router's fingerprint.
//
// extra_params.use_random selects randomized conditioning: the engine salts
// every such request freshly, so no two of them share a prefix cache entry
// even when the request bytes are identical. The derived salt appends a fresh
// random component for those, keeping the router's fingerprint as isolated as
// the engine's.
func speechCacheSalt(tts *fwkrequest.TextToSpeechRequest) string {
	d := xxhash.New()
	var lenBuf [8]byte
	for _, part := range []string{
		tts.Input,
		tts.Instructions,
		tts.RefText,
		tts.Voice,
		tts.Language,
		tts.TaskType,
	} {
		writeSaltString(d, lenBuf[:], part)
	}
	for _, raw := range [][]byte{tts.RefAudio, tts.RefAudio2, tts.References, tts.RefAudioCodes, tts.ExtraParams, tts.SpeakerEmbedding} {
		writeSaltBytes(d, lenBuf[:], raw)
	}
	xVector := ""
	if tts.XVectorOnlyMode != nil {
		xVector = strconv.FormatBool(*tts.XVectorOnlyMode)
	}
	writeSaltString(d, lenBuf[:], xVector)
	derived := strconv.FormatUint(d.Sum64(), 16)
	if extraParamsUseRandom(tts.ExtraParams) {
		derived += ":" + uuid.NewString()
	}
	if tts.CacheSalt == "" {
		return derived
	}
	return tts.CacheSalt + ":" + derived
}

// extraParamsUseRandom reports whether the raw extra-params object selects
// randomized conditioning. A malformed object selects nothing.
func extraParamsUseRandom(raw json.RawMessage) bool {
	if len(raw) == 0 {
		return false
	}
	var extra struct {
		UseRandom bool `json:"use_random"`
	}
	return json.Unmarshal(raw, &extra) == nil && extra.UseRandom
}

// renderCompletions delegates every prompt shape, including token IDs, to vLLM.
func (b renderBackend) renderCompletions(ctx context.Context, body *fwkrequest.InferenceRequestBody) (*fwkrequest.TokenizedRequest, error) {
	payload := body.WirePayload()
	// Native gRPC text has no HTTP envelope. Keep its compatibility path
	// separate from native HTTP rendering; tokenized gRPC bypasses Produce.
	if _, ok := payload.(fwkrequest.PayloadProto); ok {
		payload = fwkrequest.PayloadMap{"model": b.modelName, "prompt": body.Completions.Prompt.PlainText()}
	}
	allTokenIDs, _, err := b.tk.Render(ctx, payload)
	if err != nil {
		return nil, fmt.Errorf("tokenization failed: %w", err)
	}
	return fwkrequest.NewTokenizedRequest(allTokenIDs), nil
}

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

package request

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"strconv"
	"strings"
)

// CapSingleToken rewrites body into a synthetic, non-streaming,
// single-output-token prefill or encode request. It returns the map
// the caps were written into: sampling_params for the vLLM generate API, body itself
// otherwise. The vLLM generate API also expects transfer params in that map, so a
// caller adding them needs no second lookup.
//
// The caps to rewrite come from APIType.tokenLimitFields, so each API's output
// caps are named in one place. min_tokens is a floor rather than a cap, so it is
// stripped instead of capped: it defaults to 0 in vLLM, so removing it keeps
// min_tokens <= max_tokens=1 without raising the floor above the cap (vLLM's
// SamplingParams rejects min_tokens > max_tokens).
//
// n is stripped so the leg runs one sequence: vLLM splits n > 1 into child
// requests but returns kv_transfer_params for only one of them, and the other
// children hold their KV blocks until the lease expires.
// Only decode needs the client's response options. Echoed text, token IDs and
// log probabilities can otherwise make prefill output grow with the prompt.
//
// A Messages body with thinking enabled loses its thinking object: the API
// requires budget_tokens below max_tokens, so the budget cannot stand next to a
// cap of 1, and the leg has no thinking to budget. vLLM applies an enabled
// thinking only as a sampling budget, so the prompt the leg prefills is the one
// the decode leg sends. A disabled thinking stays: it selects a reasoning effort
// that can change the rendered prompt.
//
// A Responses body also pins store to false: the field defaults to true in the
// Responses schema, so a synthetic leg would ask the worker to retain its
// output. vLLM retains one only when VLLM_ENABLE_RESPONSES_API_STORE is set and
// otherwise clears the field, so the pin matters on a store-enabled deployment.
// The other APIs define no store field, so setting it there would put an
// unknown field on the wire.
//
// body is rewritten in place, so the caller passes its own copy. A one-level
// copy is enough: the generate sampling_params is always replaced with a map
// body owns, so the rewrite never reaches a nested map the body was cloned from.
func CapSingleToken(body map[string]any, apiType APIType) map[string]any {
	limits := body
	if apiType == APITypeVLLMGenerate {
		sp, _ := body[FieldSamplingParams].(map[string]any)
		limits = maps.Clone(sp)
		if limits == nil {
			limits = make(map[string]any, 1)
		}
		body[FieldSamplingParams] = limits
	}
	for _, field := range apiType.tokenLimitFields() {
		limits[field] = 1
	}
	delete(limits, FieldMinTokens)
	delete(limits, FieldN)
	delete(limits, FieldPromptLogprobs)
	delete(limits, FieldPromptLogprobTokenIDs)
	delete(limits, FieldPromptLogprobStart)
	delete(limits, FieldLogprobs)
	delete(limits, FieldLogprobTokenIDs)
	delete(limits, FieldTopLogprobs)
	delete(body, FieldEcho)
	delete(body, FieldReturnPromptText)
	delete(body, FieldReturnTokenIDs)
	if apiType == APITypeMessages {
		if thinking, _ := FieldValue(body, FieldThinking); thinkingType(thinking) == ThinkingTypeEnabled {
			delete(body, FieldThinking)
		}
	}

	body[FieldStream] = false
	delete(body, FieldStreamOptions)
	if apiType == APITypeResponses {
		body[FieldStore] = false
	}
	return limits
}

// thinkingType returns the type of a decoded thinking object, or "" when the
// value is not an object or carries no string type.
func thinkingType(thinking any) string {
	obj, ok := thinking.(map[string]any)
	if !ok {
		return ""
	}
	t, _ := obj[FieldType].(string)
	return t
}

// samplingLimitsMap returns the map that holds a request's output caps and
// sampling fields: sampling_params for the vLLM generate API, body itself
// otherwise. ok is false only for a vLLM generate body with no sampling_params
// object, so its caps cannot be read.
func samplingLimitsMap(body map[string]any, apiType APIType) (map[string]any, bool) {
	if apiType == APITypeVLLMGenerate {
		sp, ok := body[FieldSamplingParams].(map[string]any)
		return sp, ok
	}
	return body, true
}

// OutputTokenLimit reports the output token cap the body carries, reading the
// same fields CapSingleToken writes. ok is false when no field names a usable,
// non-negative integer cap, which a caller sizing a response buffer treats as
// an unbounded response. The first field in APIType.tokenLimitFields order that
// resolves to such a value wins.
func OutputTokenLimit(body map[string]any, apiType APIType) (int, bool) {
	limits, ok := samplingLimitsMap(body, apiType)
	if !ok {
		return 0, false
	}
	for _, field := range apiType.tokenLimitFields() {
		v, set := FieldValue(limits, field)
		if !set {
			continue
		}
		if n, err := NonNegativeInt(v); err == nil {
			return n, true
		}
	}
	return 0, false
}

// OutputChoiceCount reports how many independent completions the request asks
// for (the n field), read from the same map as OutputTokenLimit. It returns 1
// when n is absent, unreadable, or below 1, since the server then produces a
// single completion. A caller sizing a response buffer multiplies the
// per-completion estimate by this count: the server streams n completions and
// buffers them together.
func OutputChoiceCount(body map[string]any, apiType APIType) int {
	limits, ok := samplingLimitsMap(body, apiType)
	if !ok {
		return 1
	}
	v, set := FieldValue(limits, FieldN)
	if !set {
		return 1
	}
	if n, err := NonNegativeInt(v); err == nil && n >= 1 {
		return n
	}
	return 1
}

// SkipsExternalKV reports whether vLLM computes the whole prompt of body
// itself and does not load KV from its KV connector, as it does for a request
// that asks for prompt logprobs or beam search. KV that a prefill pod transfers
// for such a request goes unused, and vLLM's Rust frontend rejects a beam search
// request that carries transfer params. CapSingleToken removes the prompt
// logprob fields.
func SkipsExternalKV(body map[string]any, apiType APIType) bool {
	switch apiType {
	case APITypeVLLMGenerate:
		v, _ := FieldValue(body, FieldSamplingParams)
		sp, _ := v.(map[string]any)
		// vLLM up to v0.33 loads connector KV for prompt logprobs when
		// skip_reading_prefix_cache is false; later versions do not.
		return fieldTrue(sp, FieldSkipReadingPrefixCache) ||
			fieldSet(sp, FieldPromptLogprobs) || fieldSet(sp, FieldPromptLogprobTokenIDs)
	case APITypeCompletions:
		// vLLM derives prompt_logprobs from logprobs when echo is set.
		return beamSearchEnabled(body) ||
			fieldSet(body, FieldPromptLogprobs) ||
			fieldTrue(body, FieldEcho) && fieldSet(body, FieldLogprobs)
	case APITypeChatCompletions:
		// vLLM derives prompt_logprobs from top_logprobs, which defaults to 0,
		// when echo is set. Its Rust frontend does so only for a non-streaming
		// request and loads connector KV for a streaming one, so a streaming
		// echo keeps P/D.
		return beamSearchEnabled(body) ||
			fieldSet(body, FieldPromptLogprobs) ||
			fieldTrue(body, FieldEcho) && !fieldTrue(body, FieldStream)
	default:
		return false
	}
}

// errTokenIDList stops the scan of a flat token-ID list at its first element.
var errTokenIDList = errors.New("flat token-ID list")

// PromptCount returns the number of prompts vLLM reads from a /v1/completions
// body. A string, a flat token-ID list, and a single embedding are one prompt
// each, and prompt_embeds add to prompt.
func PromptCount(body map[string]any) int {
	return countPrompts(body[FieldPrompt]) + countPrompts(body[FieldPromptEmbeds])
}

func countPrompts(v any) int {
	switch p := v.(type) {
	case nil:
		return 0
	case json.RawMessage:
		if string(bytes.TrimSpace(p)) == "null" {
			return 0
		}
		n := 0
		isArray, err := VisitJSONArrayElements(p, func(elem json.RawMessage) error {
			if elem[0] != '"' && elem[0] != '[' {
				return errTokenIDList
			}
			n++
			return nil
		})
		if !isArray || err != nil {
			return 1
		}
		return n
	case []any:
		if len(p) > 0 {
			switch p[0].(type) {
			case string, []any:
			default:
				return 1
			}
		}
		return len(p)
	default:
		return 1
	}
}

// SkipsPrefixCache reports whether to assume vLLM skips prefix cache reads.
func SkipsPrefixCache(body map[string]any, apiType APIType) bool {
	switch apiType {
	case APITypeVLLMGenerate:
		v, _ := FieldValue(body, FieldSamplingParams)
		sp, _ := v.(map[string]any)
		// An explicit false allows cache reads even with prompt logprobs on
		// vLLM through v0.33. Later versions limit reuse to prompt_logprob_start.
		skip, _ := FieldValue(sp, FieldSkipReadingPrefixCache)
		if b, ok := skip.(bool); ok {
			return b
		}
		return fieldSet(sp, FieldPromptLogprobs) || fieldSet(sp, FieldPromptLogprobTokenIDs)
	case APITypeCompletions, APITypeChatCompletions:
		// Beam search computes no prompt logprobs and reads the prefix cache.
		return SkipsExternalKV(body, apiType) && !beamSearchEnabled(body)
	default:
		return false
	}
}

func fieldSet(body map[string]any, field string) bool {
	_, set := FieldValue(body, field)
	return set
}

func fieldTrue(body map[string]any, field string) bool {
	v, _ := FieldValue(body, field)
	b, _ := v.(bool)
	return b
}

// PlaceholderIsEmbed reads the optional is_embed mask of a JSON-decoded
// mm_placeholders entry. Absent or null means every position takes an
// embedding and returns nil. vLLM rejects a mask whose length is not the span
// length, so a mask must be an array of exactly length booleans.
func PlaceholderIsEmbed(raw any, length int) ([]bool, error) {
	if raw == nil {
		return nil, nil
	}
	arr, ok := raw.([]any)
	if !ok {
		return nil, fmt.Errorf("must be an array of booleans or null, got %T", raw)
	}
	if len(arr) != length {
		return nil, fmt.Errorf("has %d entries, want length %d", len(arr), length)
	}
	if length == 0 {
		// gRPC cannot tell an empty repeated field from an absent one, so the
		// HTTP body sends no key either.
		return nil, nil
	}
	mask := make([]bool, len(arr))
	for i, v := range arr {
		b, isBool := v.(bool)
		if !isBool {
			return nil, fmt.Errorf("entry %d must be a boolean, got %T", i, v)
		}
		mask[i] = b
	}
	return mask, nil
}

// NonNegativeInt coerces a JSON-decoded number into a non-negative int. A client
// body decodes a number as float64, a body decoded with UseNumber as
// json.Number, and a body built in-process may hold a Go integer. A value that
// is negative, non-integral, or outside int range is an error rather than a
// truncation.
func NonNegativeInt(v any) (int, error) {
	switch n := v.(type) {
	case float64:
		return nonNegativeFloatToInt(n, v)
	case json.Number:
		// Int64 reads an integer literal exactly, but JSON also writes integers
		// as 100.0 or 1e3, which ParseInt rejects and a float64 decode would
		// accept; the fallback keeps the two branches reading the same values.
		if i, err := n.Int64(); err == nil {
			return nonNegativeInt64(i)
		}
		f, err := n.Float64()
		if err != nil {
			return 0, err
		}
		return nonNegativeFloatToInt(f, v)
	case int:
		return nonNegativeInt64(int64(n))
	case int64:
		return nonNegativeInt64(n)
	default:
		return 0, fmt.Errorf("expected number, got %T", v)
	}
}

func nonNegativeInt64(i int64) (int, error) {
	if i < 0 || i > math.MaxInt {
		return 0, fmt.Errorf("expected non-negative integer, got %d", i)
	}
	return int(i), nil
}

func nonNegativeFloatToInt(f float64, v any) (int, error) {
	// float64 cannot represent MaxInt exactly (on 64-bit it rounds up to 2^63),
	// and converting a value at or past that bound to int is platform-defined,
	// so the bound is the first float64 past MaxInt.
	if f < 0 || f != math.Trunc(f) || f >= float64(1<<(strconv.IntSize-1)) {
		return 0, fmt.Errorf("expected non-negative integer, got %v", v)
	}
	return int(f), nil
}

// StreamRequested reports the client's stream flag. A null stream is unset.
// Non-null, non-boolean values are rejected because a model server may coerce
// them to true while the router treats them as non-streaming.
func StreamRequested(body map[string]any) (bool, error) {
	v, set := FieldValue(body, FieldStream)
	if !set {
		return false, nil
	}
	stream, isBool := v.(bool)
	if !isBool {
		return false, errors.New("stream must be a boolean")
	}
	return stream, nil
}

// RejectStatefulResponsesFields reports an error naming the first field it
// finds that depends on state the router does not keep: previous_response_id
// and conversation reference a prior turn, background asks for an async job
// the router cannot poll, and file_id is part of the Responses file
// hydration API, referring to a file the router never stored.
//
// store is absent from that list: it asks the worker to retain a response
// object rather than to resolve one the router never kept, so a request
// carrying it is served rather than refused.
//
// body may hold its values decoded or as json.RawMessage, so a caller that
// decodes only the fields it reads passes its body as-is. An input that reads
// as neither an array nor a string is refused: the file_id walk cannot run on
// it, so reporting no file_id would pass on a request whose input was never
// inspected.
func RejectStatefulResponsesFields(body map[string]any) error {
	for _, field := range []string{FieldPreviousResponseID, FieldConversation} {
		if _, set := FieldValue(body, field); set {
			return fmt.Errorf("field %q is not supported by the router", field)
		}
	}
	if BoolFieldEnabled(body, FieldBackground) {
		return fmt.Errorf("field %q is not supported by the router", FieldBackground)
	}
	hasFile, readable := InputReferencesFile(body[FieldInput])
	if !readable {
		return fmt.Errorf("field %q could not be read as a JSON array or string", FieldInput)
	}
	if hasFile {
		return fmt.Errorf("field %q is not supported by the router", FieldFileID)
	}
	return nil
}

// FieldValue resolves body[field], reporting whether the client set it. An
// explicit null is not set: SDKs serialize an unset optional that way, and
// refusing it would name a field the client believes it omitted. Bytes that do
// not decode report set with a nil value, so a field that cannot be read is
// refused rather than passed on.
//
// A body decoded selectively (the coordinator decodes only an allow-list of
// fields and leaves the rest as json.RawMessage, so they forward byte-for-byte)
// needs this to read a non-inspected field: the raw bytes are unmarshaled here on
// demand. A plain type assertion on body[field] would see json.RawMessage and miss
// the value.
func FieldValue(body map[string]any, field string) (any, bool) {
	v, ok := body[field]
	if !ok {
		return nil, false
	}
	if raw, isRaw := v.(json.RawMessage); isRaw {
		var decoded any
		if err := json.Unmarshal(raw, &decoded); err != nil {
			return nil, true
		}
		return decoded, decoded != nil
	}
	return v, v != nil
}

// BoolFieldEnabled reports whether body[field] enables a boolean option. An
// absent field, an explicit null, and a JSON bool false are off; any other
// value (including non-boolean values and undecodable raw bytes) is treated
// as enabled because downstream engines such as vLLM coerce fields through
// pydantic and may interpret values this package cannot read as false as true.
func BoolFieldEnabled(body map[string]any, field string) bool {
	v, set := FieldValue(body, field)
	if !set {
		return false
	}
	enabled, isBool := v.(bool)
	return !isBool || enabled
}

// ParseBool parses a boolean string with the values the model servers' request
// parsing (pydantic) accepts, in any letter case.
func ParseBool(value string) (bool, error) {
	switch strings.ToLower(value) {
	case "1", "on", "t", "true", "y", "yes":
		return true, nil
	case "0", "off", "f", "false", "n", "no":
		return false, nil
	}
	return false, fmt.Errorf("invalid boolean %q", value)
}

// beamSearchEnabled reports whether vLLM runs beam search for body. Its Python
// frontend also accepts 0, 1, and the strings ParseBool accepts. A value vLLM
// rejects counts as enabled.
func beamSearchEnabled(body map[string]any) bool {
	v, set := FieldValue(body, FieldUseBeamSearch)
	if !set {
		return false
	}
	switch b := v.(type) {
	case bool:
		return b
	case string:
		enabled, err := ParseBool(b)
		return err != nil || enabled
	default:
		n, err := NonNegativeInt(v)
		return err != nil || n != 0
	}
}

var (
	rawFileIDKey     = []byte(`"` + FieldFileID + `"`)
	rawUnicodeEscape = []byte(`\u`)
)

// InputReferencesFile reports whether a Responses input value (decoded or raw)
// nests a Files API file_id reference. readable is false when v is neither
// absent, null, a JSON string, nor a valid JSON array.
func InputReferencesFile(v any) (hasFile, readable bool) {
	switch t := v.(type) {
	case nil, string:
		return false, true
	case []any:
		return ReferencesFile(t), true
	case json.RawMessage:
		return rawInputReferencesFile(t)
	default:
		return false, false
	}
}

// rawInputReferencesFile validates a raw Responses input in place when it is a
// string, null, or an array with no non-null file_id key. Arrays that may hold
// one are decoded, with UseNumber if a number is outside float64 range: such an
// input remains readable, matching what the model server parses.
func rawInputReferencesFile(raw json.RawMessage) (hasFile, readable bool) {
	raw = trimJSONSpace(raw)
	if len(raw) == 0 {
		return false, false
	}
	switch raw[0] {
	case '"':
		end, _, ok := scanJSONString(raw, 0)
		return false, ok && end == len(raw)
	case 'n':
		return false, bytes.Equal(raw, jsonNull)
	case '[':
		if !mayContainNonNullFileID(raw) {
			ok, _ := VisitJSONArrayElements(raw, func(json.RawMessage) error { return nil })
			return false, ok
		}
		var decoded []any
		if err := json.Unmarshal(raw, &decoded); err != nil {
			var typeErr *json.UnmarshalTypeError
			if !errors.As(err, &typeErr) {
				return false, false
			}
			decoded = nil
			dec := json.NewDecoder(bytes.NewReader(raw))
			dec.UseNumber()
			if dec.Decode(&decoded) != nil || !errors.Is(dec.Decode(&struct{}{}), io.EOF) {
				return false, false
			}
		}
		return ReferencesFile(decoded), true
	default:
		return false, false
	}
}

// mayContainNonNullFileID reports whether raw contains a \u escape (which could
// spell FieldFileID) or a literal "file_id" key followed by a non-null value.
func mayContainNonNullFileID(raw []byte) bool {
	if bytes.Contains(raw, rawUnicodeEscape) {
		return true
	}
	for {
		_, after, found := bytes.Cut(raw, rawFileIDKey)
		if !found {
			return false
		}
		raw = after[skipJSONSpace(after, 0):]
		if len(raw) == 0 || raw[0] != ':' {
			continue
		}
		raw = raw[skipJSONSpace(raw, 1):]
		if !bytes.HasPrefix(raw, jsonNull) {
			return true
		}
	}
}

// fileHydrationPartTypes are the content part types whose FieldFileID names a
// Files API upload. A file_id on any other object names no upload the router
// would have to hydrate: an annotation on a replayed assistant turn carries one
// under a type this map does not hold, so the walk passes over it.
var fileHydrationPartTypes = map[string]bool{
	PartTypeInputImage:         true,
	PartTypeInputFile:          true,
	PartTypeComputerScreenshot: true,
}

// ReferencesFile reports whether v nests a content part naming a Files API
// upload. The depth varies: a message content part, a computer_call_output's
// output object, and a function_call_output's output array all carry one.
//
// A file_id of null names no upload. The input schema declares the field
// nullable on an input_image and an input_file, and a computer_screenshot
// replayed from a prior response carries one, so refusing it would name a field
// the client believes it omitted. Values reach this walk fully decoded, so a
// JSON null arrives as a nil.
func ReferencesFile(v any) bool {
	switch t := v.(type) {
	case map[string]any:
		if partType, _ := t[FieldType].(string); fileHydrationPartTypes[partType] {
			if fileID, ok := t[FieldFileID]; ok && fileID != nil {
				return true
			}
		}
		for _, nested := range t {
			if ReferencesFile(nested) {
				return true
			}
		}
	case []any:
		for _, nested := range t {
			if ReferencesFile(nested) {
				return true
			}
		}
	}
	return false
}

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

// Package eppsplit provides the epp-split coordinator step, which sends a
// fixed percent of sessions to a canary EPP. It picks a version once per
// request and sets it as a header that every gateway hop carries, so the
// gateway routes encode, prefill and decode to the same EPP version.
package eppsplit

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math/rand/v2"
	"net/http"
	"strings"

	"github.com/cespare/xxhash/v2"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/trafficsplit"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

// StepName is the step's type string in the pipeline config.
const StepName = "epp-split"

// Sources of a pick, the source label of the epp_split_total metric.
const (
	sourceRoute   = "route"
	sourceSession = "session"
	sourcePrefix  = "prefix"
	sourceRandom  = "random"
	sourceSingle  = "single"
)

// fieldCacheControl marks a cache breakpoint on an Anthropic content block.
// Clients move it to the newest messages as a conversation grows.
const fieldCacheControl = "cache_control"

func init() {
	pipeline.Register(StepName, New)
}

// state is the step's configuration.
type state struct {
	sessionHeaders []string
	split          *Split
}

// Step picks the EPP version of each request.
type Step struct {
	state *state
}

// New builds the step from its params.
func New(_ *gateway.Client, params map[string]any) (pipeline.Step, error) {
	st, err := newState(params)
	if err != nil {
		return nil, err
	}
	return &Step{state: st}, nil
}

func newState(params map[string]any) (*state, error) {
	cfg, err := parseConfig(params)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", StepName, err)
	}
	split := cfg.Split
	return &state{sessionHeaders: cfg.SessionHeaders, split: &split}, nil
}

// Name returns the step name.
func (s *Step) Name() string { return StepName }

// Execute picks the version every phase call carries. The server strips a
// client-sent version header on every path, so only this pick reaches the
// gateway.
func (s *Step) Execute(ctx context.Context, reqCtx *pipeline.RequestContext) error {
	version, source := s.state.pick(reqCtx)
	if source == sourceRandom {
		log.FromContext(ctx).WithName(StepName).V(logutil.DEBUG).Info(
			"no session header or conversation prefix, drew the EPP version at random", "version", version)
	}
	reqCtx.EPPVersion = version
	coordmetrics.IncEPPSplit(reqCtx.Model, version, source)
	return nil
}

func (st *state) pick(reqCtx *pipeline.RequestContext) (string, string) {
	split := st.split
	for i := range split.Routes {
		route := &split.Routes[i]
		if route.Matches(headerValue(reqCtx.OriginalHeaders, route.Header)) {
			return route.To, sourceRoute
		}
	}
	// Only one version has a share: nothing to key on.
	if len(split.shares) == 1 {
		for version := range split.shares {
			return version, sourceSingle
		}
	}
	key, source := st.key(reqCtx)
	return trafficsplit.Pick(split.shares, key), source
}

// headerValue returns the header's value, also under its deprecated names,
// as the EPP reads it.
func headerValue(headers http.Header, name string) string {
	for _, alias := range metadata.HeaderNames(name) {
		if v := headers.Get(alias); v != "" {
			return v
		}
	}
	return ""
}

// key returns the sticky key of the request: a session header, else the
// conversation up to its first user message, else a random draw.
func (st *state) key(reqCtx *pipeline.RequestContext) (uint64, string) {
	for _, h := range st.sessionHeaders {
		if v := reqCtx.OriginalHeaders.Get(h); v != "" {
			return xxhash.Sum64String(v), sourceSession
		}
	}
	if key, ok := conversationKey(reqCtx.Body); ok {
		return key, sourcePrefix
	}
	return rand.Uint64(), sourceRandom //#nosec G404 -- traffic split, not security-sensitive
}

// conversationKey hashes the chat or Responses conversation up to and
// including its first user message, so every turn of a conversation gets the
// same key. It reports false when the body has no such message.
//
// The server keeps messages, input and the other uninspected fields as
// json.RawMessage, so they are decoded here, one item at a time, stopping at
// the first user message rather than decoding the whole history. The server
// rejects stateful Responses requests before any step runs.
func conversationKey(body map[string]any) (uint64, bool) {
	var digest xxhash.Digest
	digest.Reset()
	write := func(v any) bool {
		raw, ok := compactJSON(v)
		if !ok {
			return false
		}
		_, _ = digest.Write(raw)
		_, _ = digest.Write([]byte{0})
		return true
	}
	writeContent := func(v any, isSystem bool) bool {
		content, ok := decodedJSON(v)
		return ok && write(stableContent(content, isSystem))
	}
	if v, ok := body[reqcommon.FieldCacheSalt]; ok && !write(v) {
		return 0, false
	}
	// Anthropic messages put the system prompt beside the messages, and
	// Responses put instructions beside the input.
	for _, field := range []string{"system", reqcommon.FieldInstructions} {
		if v, ok := body[field]; ok && !writeContent(v, true) {
			return 0, false
		}
	}
	items, ok := body[reqcommon.FieldMessages]
	if !ok {
		input, ok := body[reqcommon.FieldInput]
		if !ok {
			return 0, false
		}
		// A string input is one user message.
		if text, isText := stringValue(input); isText {
			// Write it as the user item a later turn sends it as.
			if text == "" || !write(reqcommon.RoleUser) || !write(text) {
				return 0, false
			}
			return digest.Sum64(), true
		}
		items = input
	}
	found := false
	err := eachItem(items, func(item map[string]json.RawMessage) bool {
		var role string
		if json.Unmarshal(item[reqcommon.FieldRole], &role) != nil || !write(role) {
			return false
		}
		isUser := role == reqcommon.RoleUser
		if !writeContent(item[reqcommon.FieldContent], !isUser) {
			return false
		}
		found = isUser
		return !found
	})
	if err != nil || !found {
		return 0, false
	}
	return digest.Sum64(), true
}

// stringValue returns v as a string when it is one, raw or decoded.
func stringValue(v any) (string, bool) {
	if raw, ok := v.(json.RawMessage); ok {
		var s string
		err := json.Unmarshal(raw, &s)
		return s, err == nil
	}
	s, ok := v.(string)
	return s, ok
}

// compactJSON returns v in one canonical JSON form, so the same text hashes
// the same whether a turn sends it raw or decoded, with other whitespace or
// with other escaping (\u00e9, \/, \u003c).
func compactJSON(v any) ([]byte, bool) {
	v, ok := decodedJSON(v)
	if !ok {
		return nil, false
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, false
	}
	return bytes.TrimSuffix(buf.Bytes(), []byte("\n")), true
}

// decodedJSON returns v, decoded when it is raw.
func decodedJSON(v any) (any, bool) {
	raw, isRaw := v.(json.RawMessage)
	if !isRaw {
		return v, true
	}
	var decoded any
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	err := dec.Decode(&decoded)
	return decoded, err == nil
}

// stableContent returns decoded content without what a client changes between
// turns: cache_control, the billing line of a system text, and whether text is
// a string or text parts. Text-only content becomes one string. It does not
// modify content.
func stableContent(content any, isSystem bool) any {
	stableText := func(text string) string {
		if isSystem {
			return reqcommon.StripAnthropicBillingLine(text)
		}
		return text
	}
	if text, isText := content.(string); isText {
		return stableText(text)
	}
	parts, isArray := content.([]any)
	if !isArray {
		return content
	}
	var joined strings.Builder
	textOnly := true
	stable := make([]any, len(parts))
	for i, item := range parts {
		part, isObject := item.(map[string]any)
		if !isObject {
			stable[i], textOnly = item, false
			continue
		}
		part = maps.Clone(part)
		delete(part, fieldCacheControl)
		if text, isText := partText(part); isText {
			text = stableText(text)
			part[reqcommon.FieldText] = text
			joined.WriteString(text)
		} else {
			textOnly = false
		}
		stable[i] = part
	}
	if textOnly {
		return joined.String()
	}
	return stable
}

// partText returns the text of a text part of any API.
func partText(part map[string]any) (string, bool) {
	switch part[reqcommon.FieldType] {
	case reqcommon.PartTypeText, reqcommon.PartTypeInputText, reqcommon.PartTypeOutputText:
		text, ok := part[reqcommon.FieldText].(string)
		return text, ok
	}
	return "", false
}

// eachItem calls fn on each object of an array, given as json.RawMessage or
// []any, until fn returns false.
func eachItem(items any, fn func(map[string]json.RawMessage) bool) error {
	raw, ok := items.(json.RawMessage)
	if !ok {
		var err error
		if raw, err = json.Marshal(items); err != nil {
			return err
		}
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	if tok, err := dec.Token(); err != nil || tok != json.Delim('[') {
		return errors.New("not an array")
	}
	for dec.More() {
		var item map[string]json.RawMessage
		if err := dec.Decode(&item); err != nil {
			return err
		}
		if !fn(item) {
			return nil
		}
	}
	return nil
}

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
// gateway routes render, prefill and decode to the same EPP version.
package eppsplit

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand/v2"
	"net/http"
	"sync/atomic"

	"github.com/cespare/xxhash/v2"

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

func init() {
	pipeline.Register(StepName, New)
}

// state is one configuration of the step, replaced whole on reconfigure.
type state struct {
	header         string
	sessionHeaders []string
	split          *Split
}

// Step picks the EPP version of each request.
type Step struct {
	state atomic.Pointer[state]
}

// New builds the step from its params.
func New(_ *gateway.Client, params map[string]any) (pipeline.Step, error) {
	st, err := newState(params)
	if err != nil {
		return nil, err
	}
	s := &Step{}
	s.state.Store(st)
	return s, nil
}

func newState(params map[string]any) (*state, error) {
	cfg, err := parseConfig(params)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", StepName, err)
	}
	split := cfg.Split
	return &state{header: cfg.Header, sessionHeaders: cfg.SessionHeaders, split: &split}, nil
}

// PrepareReconfigure validates new params and returns a function that
// switches the step to them, for the coordinator's config reload.
func (s *Step) PrepareReconfigure(params map[string]any) (func(), error) {
	st, err := newState(params)
	if err != nil {
		return nil, err
	}
	return func() { s.state.Store(st) }, nil
}

// Name returns the step name.
func (s *Step) Name() string { return StepName }

// Execute sets the version header, replacing any value the client sent.
func (s *Step) Execute(_ context.Context, reqCtx *pipeline.RequestContext) error {
	st := s.state.Load()
	version, source := st.pick(reqCtx)
	reqCtx.OriginalHeaders.Set(st.header, version)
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

// headerValue returns the header's value, reading the fairness ID under its
// deprecated name too, as the EPP does.
func headerValue(headers http.Header, name string) string {
	if v := headers.Get(name); v != "" || name != metadata.FlowFairnessIDKey {
		return v
	}
	return headers.Get(metadata.OldFlowFairnessIDKey)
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
// the first user message rather than decoding the whole history.
func conversationKey(body map[string]any) (uint64, bool) {
	// A Responses request referencing server-side state omits earlier turns.
	for _, field := range []string{reqcommon.FieldPreviousResponseID, reqcommon.FieldConversation} {
		if _, set := reqcommon.FieldValue(body, field); set {
			return 0, false
		}
	}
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
	// Anthropic messages put the system prompt beside the messages, and
	// Responses put instructions beside the input.
	for _, field := range []string{"cache_salt", "system", "instructions"} {
		if v, ok := body[field]; ok && !write(v) {
			return 0, false
		}
	}
	items, ok := body["messages"]
	if !ok {
		input, ok := body["input"]
		if !ok {
			return 0, false
		}
		// A string input is one user message.
		if text, isText := stringValue(input); isText {
			// Write it as the user item a later turn sends it as.
			if text == "" || !write("user") || !write(text) {
				return 0, false
			}
			return digest.Sum64(), true
		}
		items = input
	}
	found := false
	err := eachItem(items, func(item map[string]json.RawMessage) bool {
		var role string
		if json.Unmarshal(item["role"], &role) != nil || !write(role) || !write(item["content"]) {
			return false
		}
		found = role == "user"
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

// compactJSON returns v as compact JSON, so a field sent with other
// whitespace on a later turn hashes the same.
func compactJSON(v any) ([]byte, bool) {
	raw, isRaw := v.(json.RawMessage)
	if !isRaw {
		var err error
		if raw, err = json.Marshal(v); err != nil {
			return nil, false
		}
	}
	var buf bytes.Buffer
	if err := json.Compact(&buf, raw); err != nil {
		return nil, false
	}
	return buf.Bytes(), true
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

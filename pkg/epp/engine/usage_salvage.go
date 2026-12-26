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

package engine

import (
	"context"
	"encoding/json"
	"slices"

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	usagepkg "github.com/llm-d/llm-d-router/pkg/common/usage"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
)

// maxSalvageObjectBytes caps the retained bytes of a usage object collected
// from a dropped line. Array contents inside the object are skipped, so they
// do not count toward the cap.
const maxSalvageObjectBytes = 64 << 10

// salvageDroppedSSELine feeds the bytes of an SSE line dropped for exceeding
// maxSSELineBytes. A dropped line can carry the request's only usage event.
// lineDone marks the end of the dropped line, flushing the collected usage.
// The scan starts at the beginning of the dropped line, so string parsing stays
// in phase and usage keys echoed inside a string value never match.
func salvageDroppedSSELine(ctx context.Context, s *Session, dropped []byte, lineDone bool) {
	if s.sseSalvage == nil {
		if len(dropped) == 0 {
			return
		}
		s.sseSalvage = newUsageSalvager(ctx, s.Parser, &s.responseParserPanicked)
	}
	s.sseSalvage.feed(ctx, dropped)
	if !lineDone {
		return
	}
	usage := s.sseSalvage.finish()
	s.sseSalvage = nil
	if usage != nil {
		// Fold into a pending bucket that is merged after the parser runs.
		if s.salvagedUsage == nil {
			s.salvagedUsage = &fwkrequest.Usage{}
		}
		mergeUsage(s.salvagedUsage, *usage)
		s.salvagedCompletionTokens += usage.CompletionTokens
		// A salvaged event of a parser that reports per-sample counts is one
		// sample's final event. Start the per-sample sum here so it also applies
		// when every sample's final event was dropped and no chunk lists a sample.
		if _, ok := s.Parser.(fwkrh.SSEUsageSalvager); ok && s.sampleCompletionTokens == nil {
			s.sampleCompletionTokens = map[int]int{}
		}
		log.FromContext(ctx).V(logutil.DEFAULT).Info("salvaged usage from a dropped oversized SSE line",
			"limit", maxSSELineBytes)
	}
}

// scanDroppedSSEUsage returns the usage object carried by a full dropped SSE
// line, the last one winning like the streaming parsers.
func scanDroppedSSEUsage(data []byte) *fwkrequest.Usage {
	salvager := newUsageSalvager(context.Background(), nil, nil)
	salvager.feed(context.Background(), data)
	return salvager.finish()
}

// usageSalvager scans the byte stream of one dropped SSE line as it arrives,
// collecting JSON objects under the selected usage field. It retains a partial
// key candidate and the usage object being collected. A usage value over
// maxSalvageObjectBytes is discarded and skipped to its closing brace.
type usageSalvager struct {
	field       string
	wrappers    []string
	decode      func([]byte) *fwkrequest.Usage
	parser      fwkrh.Parser
	panicked    *bool
	state       int
	depth       int
	wrapped     bool
	escape      bool
	keyBytes    int
	str         []byte
	obj         []byte
	objInString bool
	objEscape   bool
	objDepth    int
	objArrays   int
	last        *fwkrequest.Usage
}

func newUsageSalvager(ctx context.Context, parser fwkrh.Parser, panicked *bool) *usageSalvager {
	if salvager, ok := parser.(fwkrh.SSEUsageSalvager); ok {
		field, decode, ok := callSSEUsageSalvage(ctx, parser, salvager, panicked)
		if !ok || decode == nil {
			return &usageSalvager{}
		}
		return &usageSalvager{
			field:    field,
			keyBytes: len(field),
			decode:   decode,
			parser:   parser,
			panicked: panicked,
		}
	}
	// A usage key under any other object can be request data the server echoes,
	// such as Responses metadata.
	s := &usageSalvager{field: reqcommon.FieldUsage, wrappers: usagepkg.WrapperFields, keyBytes: len(reqcommon.FieldUsage), decode: parseSalvagedUsage}
	for _, wrapper := range s.wrappers {
		s.keyBytes = max(s.keyBytes, len(wrapper))
	}
	return s
}

const (
	scanOutsideString = iota
	scanInString
	scanAfterUsageKey
	scanAfterColon
	scanCollect
	scanSkipObject
)

// feed advances the scan by the given bytes of the dropped line.
func (s *usageSalvager) feed(ctx context.Context, data []byte) {
	if s.decode == nil {
		return
	}
	for _, c := range data {
		s.step(ctx, c)
	}
}

func (s *usageSalvager) step(ctx context.Context, c byte) {
	switch s.state {
	case scanOutsideString:
		switch c {
		case '"':
			s.str = s.str[:0]
			s.escape = false
			s.state = scanInString
		case '{', '[':
			s.depth++
			if s.depth == 2 {
				s.wrapped = slices.Contains(s.wrappers, string(s.str))
			}
		case '}', ']':
			s.depth--
		}
	case scanInString:
		switch {
		case s.escape:
			s.escape = false
		case c == '\\':
			s.escape = true
			if len(s.str) <= s.keyBytes {
				s.str = append(s.str, c)
			}
		case c == '"':
			if string(s.str) == s.field && (s.depth == 1 || s.depth == 2 && s.wrapped) {
				s.state = scanAfterUsageKey
			} else {
				s.state = scanOutsideString
			}
		default:
			// Keep one extra byte past keyBytes so an overlong string never matches.
			if len(s.str) <= s.keyBytes {
				s.str = append(s.str, c)
			}
		}
	case scanAfterUsageKey:
		if c == ':' {
			s.state = scanAfterColon
		} else if c != ' ' && c != '\t' {
			s.state = scanOutsideString
			s.step(ctx, c)
		}
	case scanAfterColon:
		switch c {
		case '{':
			s.obj = s.obj[:0]
			s.obj = append(s.obj, c)
			s.objInString, s.objEscape, s.objDepth, s.objArrays = false, false, 1, 0
			s.state = scanCollect
		case '"':
			// Enter the string so its closing quote stays in phase.
			s.str = s.str[:0]
			s.escape = false
			s.state = scanInString
		case ' ', '\t', '\n', '\r':
		default:
			s.state = scanOutsideString
			s.step(ctx, c)
		}
	case scanCollect:
		inArray := s.objArrays > 0
		s.trackUsageValue(c)
		if !inArray || s.objArrays == 0 {
			s.obj = append(s.obj, c)
		}
		if s.objDepth == 0 {
			s.objArrays = 0
			var usage *fwkrequest.Usage
			if s.parser != nil {
				usage = callSSEUsageDecode(ctx, s.parser, s.decode, s.obj, s.panicked)
			} else {
				usage = s.decode(s.obj)
			}
			if usage != nil {
				s.last = usage
			}
			s.state = scanOutsideString
		} else if len(s.obj) > maxSalvageObjectBytes {
			// Skip the rest of this value with string and depth tracking in phase.
			s.obj = nil
			s.state = scanSkipObject
		}
	case scanSkipObject:
		s.trackUsageValue(c)
		if s.objDepth == 0 {
			s.objInString = false
			s.objEscape = false
			s.objArrays = 0
			s.state = scanOutsideString
		}
	}
}

// trackUsageValue updates string, brace, and array-bracket depth for one byte
// inside a usage value. The caller owns when the value ends.
func (s *usageSalvager) trackUsageValue(c byte) {
	switch {
	case s.objEscape:
		s.objEscape = false
	case s.objInString && c == '\\':
		s.objEscape = true
	case c == '"':
		s.objInString = !s.objInString
	case !s.objInString && c == '{':
		s.objDepth++
	case !s.objInString && c == '}':
		s.objDepth--
	case !s.objInString && c == '[':
		s.objArrays++
	case !s.objInString && c == ']':
		if s.objArrays > 0 {
			s.objArrays--
		}
	}
}

func (s *usageSalvager) finish() *fwkrequest.Usage {
	return s.last
}

// parseSalvagedUsage decodes a usage object covering the OpenAI chat
// (prompt_tokens/completion_tokens), Responses, and Anthropic
// (input_tokens/output_tokens) field namings.
func parseSalvagedUsage(obj []byte) *fwkrequest.Usage {
	var fields map[string]any
	if err := json.Unmarshal(obj, &fields); err != nil {
		return nil
	}
	prompt, _ := usagepkg.PromptTokens(fields)
	var completion int
	for _, key := range []string{reqcommon.FieldCompletionTokens, reqcommon.FieldOutputTokens} {
		if f, ok := fields[key].(float64); ok {
			completion = int(f)
			break
		}
	}
	if prompt == 0 && completion == 0 {
		return nil
	}
	usage := &fwkrequest.Usage{
		PromptTokens:     prompt,
		CompletionTokens: completion,
	}
	if f, ok := fields[reqcommon.FieldTotalTokens].(float64); ok {
		usage.TotalTokens = int(f)
	}
	if usage.TotalTokens == 0 {
		usage.TotalTokens = usage.PromptTokens + usage.CompletionTokens
	}
	if cached, ok := usagepkg.CachedTokens(fields); ok {
		usage.PromptTokenDetails = &fwkrequest.PromptTokenDetails{CachedTokens: cached}
	}
	// Anthropic reports the cache read at the root of the usage object.
	if usage.PromptTokenDetails == nil {
		if f, ok := fields[reqcommon.FieldCacheReadInputTokens].(float64); ok && int(f) != 0 {
			usage.PromptTokenDetails = &fwkrequest.PromptTokenDetails{CachedTokens: int(f)}
		}
	}
	return usage
}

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

package specaccept

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	dto "github.com/prometheus/client_model/go"
	"github.com/prometheus/common/model"
)

const (
	//#nosec G101 -- Prometheus metric name, not a credential
	DefaultAcceptedTokensMetric = "vllm:spec_decode_num_accepted_tokens_total"
	//#nosec G101 -- Prometheus metric name, not a credential
	DefaultDraftTokensMetric = "vllm:spec_decode_num_draft_tokens_total"
	// DefaultRankLabelName matches vLLM's per-engine data-parallel rank label.
	DefaultRankLabelName           = "engine"
	DefaultMinDraftTokensPerUpdate = 200.0
	DefaultStaleAfter              = 10 * time.Second
	DefaultMinSinceBootDrafts      = 1000.0
	DefaultEWMAAlpha               = 0.5
	asciiSpace                     = " \t\n\f\r"
)

type apiParams struct {
	AcceptedTokensMetric    string   `json:"acceptedTokensMetric,omitempty"`
	DraftTokensMetric       string   `json:"draftTokensMetric,omitempty"`
	MinDraftTokensPerUpdate *float64 `json:"minDraftTokensPerUpdate,omitempty"`
	StaleAfter              string   `json:"staleAfter,omitempty"`
	MinSinceBootDrafts      *float64 `json:"minSinceBootDrafts,omitempty"`
	EWMAAlpha               *float64 `json:"ewmaAlpha,omitempty"`
	RankLabelName           *string  `json:"rankLabelName,omitempty"`
	FilterByRank            bool     `json:"filterByRank,omitempty"`
}

type config struct {
	acceptedSpec, draftSpec                                *metricSpec
	minDraftTokensPerUpdate, minSinceBootDrafts, ewmaAlpha float64
	staleAfter                                             time.Duration
	rankLabelName                                          string
	filterByRank                                           bool
}

func decodeAndValidateConfig(dec *json.Decoder) (config, error) {
	raw := apiParams{AcceptedTokensMetric: DefaultAcceptedTokensMetric, DraftTokensMetric: DefaultDraftTokensMetric}
	if dec != nil {
		dec.DisallowUnknownFields()
		if err := dec.Decode(&raw); err != nil {
			return config{}, fmt.Errorf("decode spec-accept-rate-extractor parameters: %w", err)
		}
		var trailing any
		if err := dec.Decode(&trailing); err == nil {
			return config{}, errors.New("decode spec-accept-rate-extractor parameters: unexpected trailing JSON content")
		} else if !errors.Is(err, io.EOF) {
			return config{}, fmt.Errorf("decode spec-accept-rate-extractor parameters: %w", err)
		}
	}
	var errs []error
	acceptedSpec := parseConfiguredSpec(raw.AcceptedTokensMetric, DefaultAcceptedTokensMetric, "acceptedTokensMetric", &errs)
	draftSpec := parseConfiguredSpec(raw.DraftTokensMetric, DefaultDraftTokensMetric, "draftTokensMetric", &errs)
	if acceptedSpec != nil && draftSpec != nil && !acceptedSpec.disjointFrom(draftSpec) {
		errs = append(errs, fmt.Errorf("acceptedTokensMetric %q and draftTokensMetric %q must select provably disjoint series", raw.AcceptedTokensMetric, raw.DraftTokensMetric))
	}
	staleAfter := DefaultStaleAfter
	if raw.StaleAfter != "" {
		if d, err := time.ParseDuration(raw.StaleAfter); err != nil {
			errs = append(errs, fmt.Errorf("staleAfter %q: %w", raw.StaleAfter, err))
		} else if d <= 0 {
			errs = append(errs, fmt.Errorf("staleAfter must be > 0, got %s", d))
		} else {
			staleAfter = d
		}
	}
	rankLabel := DefaultRankLabelName
	if raw.RankLabelName != nil {
		if rankLabel = *raw.RankLabelName; rankLabel != "" && !model.LegacyValidation.IsValidLabelName(rankLabel) {
			errs = append(errs, fmt.Errorf("rankLabelName %q is not a valid Prometheus label name", rankLabel))
		}
	}
	return config{
		acceptedSpec: acceptedSpec, draftSpec: draftSpec, staleAfter: staleAfter,
		minDraftTokensPerUpdate: validateFloat(raw.MinDraftTokensPerUpdate, DefaultMinDraftTokensPerUpdate, math.Inf(1), "minDraftTokensPerUpdate", &errs),
		minSinceBootDrafts:      validateFloat(raw.MinSinceBootDrafts, DefaultMinSinceBootDrafts, math.Inf(1), "minSinceBootDrafts", &errs),
		ewmaAlpha:               validateFloat(raw.EWMAAlpha, DefaultEWMAAlpha, 1.0, "ewmaAlpha", &errs),
		rankLabelName:           rankLabel, filterByRank: raw.FilterByRank,
	}, errors.Join(errs...)
}

func parseConfiguredSpec(raw, def, field string, errs *[]error) *metricSpec {
	if raw == "" {
		raw = def
	}
	spec, err := parseMetricSpec(raw)
	if err != nil {
		*errs = append(*errs, fmt.Errorf("%s: %w", field, err))
	}
	return spec
}

func validateFloat(ptr *float64, def, maxVal float64, name string, errs *[]error) float64 {
	if ptr == nil {
		return def
	}
	v := *ptr
	if math.IsNaN(v) || math.IsInf(v, 0) || v <= 0 || (!math.IsInf(maxVal, 1) && v > maxVal) {
		*errs = append(*errs, fmt.Errorf("%s must be finite and in (0, %v], got %v", name, maxVal, v))
	}
	return v
}

type metricSpec struct {
	name              string
	labels, notLabels map[string]string
}

// disjointFrom reports whether s and other cannot match any common series under
// PromQL missing-label-as-empty semantics.
func (s *metricSpec) disjointFrom(other *metricSpec) bool {
	if s.name != other.name {
		return true
	}
	conflicts := func(eq, otherEq, otherNe map[string]string) bool {
		for k, v := range eq {
			if ov, ok := otherEq[k]; ok && ov != v {
				return true
			}
			if ex, ok := otherNe[k]; ok && ex == v {
				return true
			}
		}
		return false
	}
	return conflicts(s.labels, other.labels, other.notLabels) || conflicts(other.labels, nil, s.notLabels)
}

func labelValue(labels []*dto.LabelPair, name string) (string, bool) {
	for _, lp := range labels {
		if lp.GetName() == name {
			return lp.GetValue(), true
		}
	}
	return "", false
}

func (s *metricSpec) labelsMatch(metricLabels []*dto.LabelPair) bool {
	for name, want := range s.labels {
		if actual, _ := labelValue(metricLabels, name); actual != want {
			return false
		}
	}
	for name, excl := range s.notLabels {
		if actual, _ := labelValue(metricLabels, name); actual == excl {
			return false
		}
	}
	return true
}

func putMatcher(m *map[string]string, label, value, kind, spec string) error {
	if *m == nil {
		*m = make(map[string]string)
	}
	if prev, ok := (*m)[label]; ok && prev != value {
		return fmt.Errorf("multiple %s values for label %q in %q", kind, label, spec)
	}
	(*m)[label] = value
	return nil
}

func parseMetricSpec(spec string) (*metricSpec, error) {
	trimmed := strings.Trim(spec, asciiSpace)
	if trimmed == "" {
		return nil, errors.New("metric specification cannot be empty")
	}
	name, rest, hasLabels := strings.Cut(trimmed, "{")
	if name = strings.Trim(name, asciiSpace); !model.LegacyValidation.IsValidMetricName(name) {
		return nil, fmt.Errorf("not a valid metric specification: %q", spec)
	}
	var labels, notLabels map[string]string
	rest = strings.TrimLeftFunc(rest, unicode.IsSpace)
	for hasLabels {
		rest = strings.TrimLeft(rest, asciiSpace)
		if after, ok := strings.CutPrefix(rest, "}"); ok {
			if strings.Trim(after, asciiSpace) != "" {
				return nil, fmt.Errorf("not a valid metric specification: %q", spec)
			}
			break
		}
		label, op, value, tail, err := nextLabelMatcher(rest)
		if err != nil {
			return nil, fmt.Errorf("invalid label matcher in %q: %w", spec, err)
		}
		target, kind := &labels, "required"
		if op == "!=" {
			target, kind = &notLabels, "excluded"
		}
		if err := putMatcher(target, label, value, kind, spec); err != nil {
			return nil, err
		}
		rest = strings.TrimLeft(tail, asciiSpace)
		var ok bool
		if t := strings.TrimLeftFunc(rest, unicode.IsSpace); strings.HasPrefix(t, "}") {
			rest = t
		} else if rest, ok = strings.CutPrefix(rest, ","); !ok {
			return nil, fmt.Errorf("expected ',' or '}' after label %q in %q", label, spec)
		}
	}
	for label, want := range labels {
		if excl, ok := notLabels[label]; ok && excl == want {
			return nil, fmt.Errorf("contradictory matchers for label %q in %q", label, spec)
		}
	}
	return &metricSpec{name: name, labels: labels, notLabels: notLabels}, nil
}

func nextLabelMatcher(s string) (label, op, value, rest string, err error) {
	i := strings.IndexAny(s, "!=")
	if i < 0 {
		return "", "", "", "", errors.New("missing '=' or '!='")
	}
	if label = strings.Trim(s[:i], asciiSpace); !model.LegacyValidation.IsValidLabelName(label) {
		return "", "", "", "", fmt.Errorf("invalid label name %q", label)
	}
	if op = "="; s[i] == '!' {
		op = "!="
	}
	if strings.HasPrefix(s[i:], "!~") || !strings.HasPrefix(s[i:], op) {
		return "", "", "", "", errors.New("unsupported or missing matcher operator")
	}
	if s = strings.TrimLeft(s[i+len(op):], asciiSpace); s != "" && strings.ContainsRune("\"'`", rune(s[0])) {
		value, rest, err = unquoteLabelValue(s)
		return label, op, value, rest, err
	}
	if s != "" && (s[0] == '=' || s[0] == '~') {
		return "", "", "", "", errors.New("unsupported matcher operator")
	}
	end := strings.IndexAny(s, `",}`+asciiSpace)
	if end < 0 {
		end = len(s)
	}
	if end == 0 {
		return "", "", "", "", errors.New("missing label value")
	}
	return label, op, s[:end], s[end:], nil
}

func unquoteLabelValue(s string) (value, rest string, err error) {
	if s[0] == '`' {
		end := strings.IndexByte(s[1:], '`')
		if end < 0 || !utf8.ValidString(s[1:1+end]) || strings.ContainsRune(s[1:1+end], utf8.RuneError) {
			return "", "", errors.New("invalid or unterminated backtick value")
		}
		return s[1 : 1+end], s[2+end:], nil
	}
	quote, b := s[0], strings.Builder{}
	for s = s[1:]; s != ""; {
		if s[0] == quote {
			return b.String(), s[1:], nil
		}
		if r, _ := utf8.DecodeRuneInString(s); s[0] == '\n' || r == utf8.RuneError {
			return "", "", errors.New("unterminated or invalid UTF-8 quoted value")
		}
		r, multibyte, tail, err := strconv.UnquoteChar(s, quote)
		if err != nil {
			return "", "", fmt.Errorf("invalid escape sequence in quoted value: %w", err)
		}
		if r < utf8.RuneSelf || !multibyte {
			b.WriteByte(byte(r)) //nolint:gosec // G115: single-byte escape fits in byte
		} else {
			b.WriteRune(r)
		}
		s = tail
	}
	return "", "", errors.New("unterminated quoted value")
}

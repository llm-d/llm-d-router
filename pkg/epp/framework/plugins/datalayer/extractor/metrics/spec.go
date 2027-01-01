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

package metrics

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	dto "github.com/prometheus/client_model/go"
	"github.com/prometheus/common/model"

	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
)

// Spec represents a single metric's specification.
type Spec struct {
	Name      string            // the metric's name
	Labels    map[string]string // maps metric's label name to required value
	NotLabels map[string]string // maps metric's label name to excluded value
}

// asciiSpace is the ASCII whitespace set of regexp \s.
const asciiSpace = " \t\n\f\r"

// parseStringToSpec converts a string to a metrics.Spec.
// Inputs are expected in PromQL Instant Vector Selector syntax:
// metric_name{label1="value1",label2!='value2'}, where labels are optional.
// Values may be double-, single- or backtick-quoted as in PromQL, or left
// unquoted ({label1=value1}).
func parseStringToSpec(spec string) (*Spec, error) {
	if spec == "" {
		// allow empty string to represent the nil Spec
		return nil, nil //nolint:nilnil
	}

	name, rest, hasLabels := strings.Cut(strings.Trim(spec, asciiSpace), "{")
	name = strings.Trim(name, asciiSpace)
	if !model.LegacyValidation.IsValidMetricName(name) {
		return nil, fmt.Errorf("not a valid metric specification: %q", spec)
	}

	metricLabels := make(map[string]string)
	var metricNotLabels map[string]string
	// Any Unicode space just inside '{' and '}' is skipped;
	// between matchers only asciiSpace is.
	rest = strings.TrimLeftFunc(rest, unicode.IsSpace)
	for hasLabels {
		rest = strings.TrimLeft(rest, asciiSpace)
		if after, ok := strings.CutPrefix(rest, "}"); ok {
			if after != "" {
				return nil, fmt.Errorf("not a valid metric specification: %q", spec)
			}
			break
		}
		label, op, value, tail, err := nextLabelMatcher(rest)
		if err != nil {
			return nil, fmt.Errorf("invalid label pair %q in specification: %q: %w", rest, spec, err)
		}
		if op == "!=" {
			if metricNotLabels == nil {
				metricNotLabels = make(map[string]string)
			}
			if prev, ok := metricNotLabels[label]; ok && prev != value {
				return nil, fmt.Errorf("multiple excluded values for label %q in specification: %q", label, spec)
			}
			metricNotLabels[label] = value
		} else {
			if prev, ok := metricLabels[label]; ok && prev != value {
				return nil, fmt.Errorf("multiple required values for label %q in specification: %q", label, spec)
			}
			metricLabels[label] = value
		}
		rest = strings.TrimLeft(tail, asciiSpace)
		if t := strings.TrimLeftFunc(rest, unicode.IsSpace); strings.HasPrefix(t, "}") {
			rest = t
		} else {
			var ok bool
			if rest, ok = strings.CutPrefix(rest, ","); !ok {
				return nil, fmt.Errorf("expected ',' or '}' after label %q in specification: %q", label, spec)
			}
		}
	}

	return &Spec{Name: name, Labels: metricLabels, NotLabels: metricNotLabels}, nil
}

// nextLabelMatcher reads one label="value" or label!="value" matcher from the
// start of s and returns the text after it. The value is a PromQL string
// literal or an unquoted token, so ',', '=' and '}' may appear inside quotes.
func nextLabelMatcher(s string) (label, op, value, rest string, err error) {
	i := strings.IndexAny(s, "!=")
	if i < 0 {
		return "", "", "", "", errors.New("missing '=' or '!='")
	}
	label = strings.Trim(s[:i], asciiSpace)
	if !model.LegacyValidation.IsValidLabelName(label) {
		return "", "", "", "", fmt.Errorf("invalid label name %q", label)
	}
	if strings.HasPrefix(s[i:], "!~") {
		return "", "", "", "", errors.New("unsupported matcher operator")
	}
	op = "="
	if s[i] == '!' {
		op = "!="
	}
	if !strings.HasPrefix(s[i:], op) {
		return "", "", "", "", errors.New("missing '=' or '!='")
	}
	s = strings.TrimLeft(s[i+len(op):], asciiSpace)
	if s != "" && strings.ContainsRune("\"'`", rune(s[0])) {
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

// unquoteLabelValue decodes the PromQL string literal at the start of s and
// returns the text after it. Backtick strings are raw. strconv.Unquote cannot
// be used for '...' strings, which Go reads as a single rune.
func unquoteLabelValue(s string) (value, rest string, err error) {
	quote := s[0]
	if quote == '`' {
		end := strings.IndexByte(s[1:], '`')
		if end < 0 {
			return "", "", errors.New("unterminated quoted value")
		}
		if raw := s[1 : 1+end]; !utf8.ValidString(raw) || strings.ContainsRune(raw, utf8.RuneError) {
			return "", "", errors.New("invalid UTF-8 or literal U+FFFD in quoted value")
		}
		return s[1 : 1+end], s[2+end:], nil
	}
	var b strings.Builder
	for s = s[1:]; s != ""; {
		switch s[0] {
		case quote:
			return b.String(), s[1:], nil
		case '\n': // PromQL rejects a raw newline inside "..." and '...'.
			return "", "", errors.New("unterminated quoted value")
		}
		// UnquoteChar turns a malformed byte into U+FFFD; PromQL rejects it.
		if r, _ := utf8.DecodeRuneInString(s); r == utf8.RuneError {
			return "", "", errors.New("invalid UTF-8 or literal U+FFFD in quoted value")
		}
		r, multibyte, tail, err := strconv.UnquoteChar(s, quote)
		if err != nil {
			return "", "", fmt.Errorf("invalid escape sequence in quoted value: %w", err)
		}
		if r < utf8.RuneSelf || !multibyte {
			b.WriteByte(byte(r)) //nolint:gosec // G115: a single-byte escape (\x, octal) is at most 0xFF
		} else {
			b.WriteRune(r)
		}
		s = tail
	}
	return "", "", errors.New("unterminated quoted value")
}

// errMetricNotFound classifies errors where a configured metric family or
// matching series is absent from a scrape payload, as opposed to malformed
// values (such as NaN/Inf or unsupported metric types).
var errMetricNotFound = errors.New("metric not found")

type metricNotFoundError struct {
	msg string
}

func (e metricNotFoundError) Error() string { return e.msg }
func (e metricNotFoundError) Unwrap() error { return errMetricNotFound }

// extract the metric family is common to standard and LoRA spec's.
func extractFamily(spec *Spec, families sourcemetrics.PrometheusMetricMap) (*dto.MetricFamily, error) {
	if spec == nil {
		return nil, errors.New("metric specification is nil")
	}

	family, exists := families[spec.Name]
	if !exists {
		return nil, metricNotFoundError{msg: fmt.Sprintf("metric family %q not found", spec.Name)}
	}

	if len(family.GetMetric()) == 0 {
		return nil, metricNotFoundError{msg: fmt.Sprintf("no metrics found for %q", spec.Name)}
	}
	switch family.GetType() {
	case dto.MetricType_GAUGE, dto.MetricType_COUNTER, dto.MetricType_UNTYPED:
	default:
		return nil, fmt.Errorf("unsupported metric type %v for %q", family.GetType(), spec.Name)
	}
	return family, nil
}

// rankFilter narrows a metric family's series to one data-parallel rank without
// copying the scraped map or families. The zero value (empty label) matches
// every series, and series without label are kept.
type rankFilter struct {
	label string
	value string
}

func (f rankFilter) matches(metric *dto.Metric) bool {
	if f.label == "" {
		return true
	}
	v, ok := labelValue(metric, f.label)
	return !ok || v == f.value
}

func (spec *Spec) noMatchError(rank rankFilter) error {
	if rank.label != "" {
		return metricNotFoundError{msg: fmt.Sprintf(
			"no matching metric found for %q with labels %v and excluded label values %v for %s=%q",
			spec.Name,
			spec.Labels,
			spec.NotLabels,
			rank.label,
			rank.value,
		)}
	}
	return metricNotFoundError{msg: fmt.Sprintf(
		"no matching metric found for %q with labels %v and excluded label values %v",
		spec.Name,
		spec.Labels,
		spec.NotLabels,
	)}
}

// getLatestMetric retrieves the latest metric based on Spec.
func (spec *Spec) getLatestMetric(families sourcemetrics.PrometheusMetricMap, rank rankFilter) (*dto.Metric, error) {
	family, err := extractFamily(spec, families)
	if err != nil {
		return nil, err
	}

	var latest *dto.Metric
	var recent int64 = -1

	for _, metric := range family.GetMetric() {
		if rank.matches(metric) && spec.labelsMatch(metric.GetLabel()) {
			ts := metric.GetTimestampMs()
			if ts > recent {
				recent = ts
				latest = metric
			}
		}
	}

	if latest == nil {
		return nil, spec.noMatchError(rank)
	}

	if v := extractValue(latest); math.IsNaN(v) || math.IsInf(v, 0) {
		return nil, fmt.Errorf("non-finite metric value %v for %q", v, spec.Name)
	}

	return latest, nil
}

// aggregation selects how the series of one metric family fold into a single value.
// The README section "Families with several series" gives the choice per metric.
type aggregation int

const (
	aggregateSum aggregation = iota
	aggregateMax
)

// aggregateMetric folds every series matching Spec into one value, so a pod
// exposing one series per engine reports all of its engines. A non-finite
// value on any matching series fails the whole family.
func (spec *Spec) aggregateMetric(families sourcemetrics.PrometheusMetricMap, agg aggregation, rank rankFilter) (float64, error) {
	return spec.aggregateSeries(families, agg, rank, "")
}

// countSeries returns the number of series matching Spec, whatever their rank.
func (spec *Spec) countSeries(families sourcemetrics.PrometheusMetricMap) int {
	count := 0
	for _, metric := range families[spec.Name].GetMetric() {
		if spec.labelsMatch(metric.GetLabel()) {
			count++
		}
	}
	return count
}

// aggregateSeries folds matching series like aggregateMetric. When agg is
// aggregateSum and dedupShardLabel is non-empty, intra-shard parallelism
// replicas (pp_rank, tp_rank, moe_ep_rank) that share every other label
// collapse to the lowest rank tuple whenever matching series carry
// dedupShardLabel (e.g. dp_rank). A non-finite value on any matching series
// fails the whole family before deduplication.
func (spec *Spec) aggregateSeries(families sourcemetrics.PrometheusMetricMap, agg aggregation, rank rankFilter, dedupShardLabel string) (float64, error) {
	family, err := extractFamily(spec, families)
	if err != nil {
		return 0, err
	}

	rawMetrics := family.GetMetric()
	canDedup := agg == aggregateSum && dedupShardLabel != ""

	var (
		result          float64
		matched         int
		hasShardLabel   bool
		hasReplicaLabel bool
	)

	for _, metric := range rawMetrics {
		if !rank.matches(metric) || !spec.labelsMatch(metric.GetLabel()) {
			continue
		}
		value := extractValue(metric)
		if math.IsNaN(value) || math.IsInf(value, 0) {
			return 0, fmt.Errorf("non-finite metric value %v for %q", value, spec.Name)
		}
		if canDedup {
			if !hasShardLabel {
				if v, ok := labelValue(metric, dedupShardLabel); ok && v != "" {
					hasShardLabel = true
				}
			}
			if !hasReplicaLabel && hasIntraShardRankLabel(metric) {
				hasReplicaLabel = true
			}
		}
		switch {
		case matched == 0:
			result = value
		case agg == aggregateSum:
			result += value
		case value > result:
			result = value
		}
		matched++
	}

	if matched == 0 {
		return 0, spec.noMatchError(rank)
	}
	if canDedup && hasShardLabel && matched > 1 && hasReplicaLabel {
		return spec.sumDeduplicatedReplicas(rawMetrics, rank, matched), nil
	}
	return result, nil
}

// intraShardRankIndex maps SGLang intra-shard parallelism labels in tie-break
// priority order: pp_rank first so PP>1 selects stage 0 (which owns the waiting
// queue), followed by tp_rank and moe_ep_rank.
func intraShardRankIndex(name string) int {
	switch name {
	case "pp_rank":
		return 0
	case "tp_rank":
		return 1
	case "moe_ep_rank":
		return 2
	default:
		return -1
	}
}

func hasIntraShardRankLabel(metric *dto.Metric) bool {
	for _, lp := range metric.GetLabel() {
		if intraShardRankIndex(lp.GetName()) >= 0 {
			return true
		}
	}
	return false
}

// sumDeduplicatedReplicas sums matching series after collapsing intra-shard
// replicas (pp_rank, tp_rank, moe_ep_rank) that share all other labels to
// their lowest rank tuple. Using lowest-rank collapse instead of filtering to
// tp_rank="0" preserves SGLang DP-Attention shards where dp_rank=k runs on
// non-zero tp_rank=k*tp_per_dp.
func (spec *Spec) sumDeduplicatedReplicas(metrics []*dto.Metric, rank rankFilter, matched int) float64 {
	type replicaPick struct {
		value float64
		rank  [3]int
	}
	picks := make(map[string]replicaPick, matched)
	order := make([]string, 0, matched)
	for _, metric := range metrics {
		if !rank.matches(metric) || !spec.labelsMatch(metric.GetLabel()) {
			continue
		}
		key, r := replicaIdentity(metric)
		cur, seen := picks[key]
		if !seen {
			order = append(order, key)
		}
		if !seen || lowerReplicaRank(r, cur.rank) {
			picks[key] = replicaPick{value: extractValue(metric), rank: r}
		}
	}
	var sum float64
	for _, key := range order {
		sum += picks[key].value
	}
	return sum
}

func replicaIdentity(m *dto.Metric) (string, [3]int) {
	rank := [3]int{math.MaxInt, math.MaxInt, math.MaxInt}
	var inlineBuf [8]*dto.LabelPair
	nonReplica := inlineBuf[:0]
	inOrder := true
	totalLen := 0
	var prevName string
	for _, lp := range m.GetLabel() {
		name := lp.GetName()
		if idx := intraShardRankIndex(name); idx >= 0 {
			rank[idx] = parseReplicaRank(lp.GetValue())
			continue
		}
		if len(nonReplica) > 0 && name < prevName {
			inOrder = false
		}
		prevName = name
		totalLen += len(name) + 1 + len(lp.GetValue())
		nonReplica = append(nonReplica, lp)
	}
	if len(nonReplica) == 0 {
		return "", rank
	}
	if !inOrder {
		slices.SortFunc(nonReplica, func(a, b *dto.LabelPair) int {
			if cmp := strings.Compare(a.GetName(), b.GetName()); cmp != 0 {
				return cmp
			}
			return strings.Compare(a.GetValue(), b.GetValue())
		})
	}
	var sb strings.Builder
	sb.Grow(totalLen + len(nonReplica) - 1)
	for i, lp := range nonReplica {
		if i > 0 {
			sb.WriteByte('\xff')
		}
		sb.WriteString(lp.GetName())
		sb.WriteByte('=')
		sb.WriteString(lp.GetValue())
	}
	return sb.String(), rank
}

func parseReplicaRank(v string) int {
	n, err := strconv.Atoi(v)
	if err != nil || n < 0 {
		return math.MaxInt
	}
	return n
}

func lowerReplicaRank(a, b [3]int) bool {
	for i := range a {
		if a[i] != b[i] {
			return a[i] < b[i]
		}
	}
	return false
}

// maxValueReason returns the largest positive integer value across the series
// matching Spec, read from the gauge or counter value or, when labelName is
// set, from that label. A pod running several engines reports one series per
// engine, and each series is one engine's value. Series whose value is
// missing, non-numeric (vLLM writes "None" for a capacity it cannot compute),
// or not positive are skipped. ok is false when no series qualifies, and when
// any matching series is NaN, infinite, or beyond the int range: the largest
// of the remaining series can be lower than the true maximum. skipErr is
// non-nil when extraction is skipped due to an absent family, unmatched series,
// missing labelName, or non-finite/out-of-range value; healthy zero or "None"
// values on a matched series return skipErr == nil.
func (spec *Spec) maxValueReason(families sourcemetrics.PrometheusMetricMap, labelName string, rank rankFilter) (value int, ok bool, skipErr error) {
	family, err := extractFamily(spec, families)
	if err != nil {
		return 0, false, err
	}
	matched := 0
	labelFound := false
	for _, metric := range family.GetMetric() {
		if !rank.matches(metric) || !spec.labelsMatch(metric.GetLabel()) {
			continue
		}
		matched++
		var v float64
		if labelName == "" {
			v = extractValue(metric)
		} else {
			raw, found := labelValue(metric, labelName)
			if !found {
				continue
			}
			labelFound = true
			parsed, err := strconv.ParseFloat(raw, 64)
			if err != nil {
				continue
			}
			v = parsed
		}
		// float64(math.MaxInt) rounds up to 2^63, which does not fit an int.
		if math.IsNaN(v) || math.IsInf(v, 0) || v >= float64(math.MaxInt) {
			return 0, false, fmt.Errorf("non-finite or out-of-range metric value %v for %q", v, spec.Name)
		}
		if v <= 0 {
			continue
		}
		if int(v) > value {
			value, ok = int(v), true
		}
	}
	if matched == 0 {
		return 0, false, spec.noMatchError(rank)
	}
	if labelName != "" && !labelFound {
		return 0, false, fmt.Errorf("label %q not found on %q", labelName, spec.Name)
	}
	return value, ok, nil
}

// hasPositiveValueReason reports whether a series matching Spec has a value
// above zero. A family that is absent or has no matching series has none. ok
// is false when a matching series is NaN or infinite. skipErr is non-nil when
// the family is absent, no series matches, or a matched series is non-finite;
// healthy zero series return skipErr == nil.
func (spec *Spec) hasPositiveValueReason(families sourcemetrics.PrometheusMetricMap, rank rankFilter) (detected, ok bool, skipErr error) {
	family, err := extractFamily(spec, families)
	if err != nil {
		return false, true, err
	}
	matched := 0
	for _, metric := range family.GetMetric() {
		if !rank.matches(metric) || !spec.labelsMatch(metric.GetLabel()) {
			continue
		}
		matched++
		v := extractValue(metric)
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return false, false, fmt.Errorf("non-finite metric value %v for %q", v, spec.Name)
		}
		if v > 0 {
			detected = true
		}
	}
	if matched == 0 {
		return false, true, spec.noMatchError(rank)
	}
	return detected, true, nil
}

// labelValue returns the value of the named label on metric.
func labelValue(metric *dto.Metric, name string) (string, bool) {
	for _, label := range metric.GetLabel() {
		if label.GetName() == name {
			return label.GetValue(), true
		}
	}
	return "", false
}

// labelsMatch checks if metric labels match the specification labels. As in
// PromQL, a series without a label has that label's value "".
// Scans the label pairs directly rather than building a map: this runs per
// series per scrape tick, and specs carry at most a couple of label matchers.
func (spec *Spec) labelsMatch(metricLabels []*dto.LabelPair) bool {
	for name, value := range spec.Labels {
		actual := ""
		for _, label := range metricLabels {
			if label.GetName() == name {
				actual = label.GetValue()
				break
			}
		}
		if actual != value {
			return false
		}
	}
	for name, value := range spec.NotLabels {
		actual := ""
		for _, label := range metricLabels {
			if label.GetName() == name {
				actual = label.GetValue()
				break
			}
		}
		if actual == value {
			return false
		}
	}
	return true
}

// extractValue gets the numeric value from different metric types.
// Gauge, Counter and Untyped samples carry one; the text parser files a
// sample whose family has no TYPE line as Untyped.
func extractValue(metric *dto.Metric) float64 {
	if metric == nil {
		return 0
	}
	if gauge := metric.GetGauge(); gauge != nil {
		return gauge.GetValue()
	}
	if counter := metric.GetCounter(); counter != nil {
		return counter.GetValue()
	}
	if untyped := metric.GetUntyped(); untyped != nil {
		return untyped.GetValue()
	}
	return 0
}

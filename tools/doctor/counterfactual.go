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

package main

import (
	"cmp"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/capture"
)

// factors are the multiples of a scorer's weight at which picks are replayed.
var factors = [...]float64{0, 0.5, 2}

func counterfactual(args []string, out io.Writer) error {
	fs := flag.NewFlagSet("counterfactual", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	profile := fs.String("profile", "", "scheduling profile to report; every profile when empty")
	if err := fs.Parse(args); err != nil {
		return fmt.Errorf("%w\n%s", err, usage)
	}
	if fs.NArg() == 0 {
		return errors.New(usage)
	}
	records, err := readRecords(fs.Args())
	if err != nil {
		return err
	}
	if *profile != "" {
		if records, err = profileRecords(records, *profile); err != nil {
			return err
		}
	}
	reports, err := computeCounterfactual(records)
	if err != nil {
		return err
	}
	var b strings.Builder
	for _, p := range reports {
		p.write(&b)
	}
	_, err = io.WriteString(out, b.String())
	return err
}

// computeCounterfactual replays the records of each profile, in profile name
// order.
func computeCounterfactual(records []capture.Record) ([]*profileReport, error) {
	profiles := map[string]*profileReport{}
	skipped := map[string]int{}
	decided := 0
	for i := range records {
		r := &records[i]
		if err := checkVersion(r); err != nil {
			return nil, err
		}
		p := profiles[r.Profile]
		if p == nil {
			p = &profileReport{name: r.Profile, skipped: map[string]int{}}
			profiles[r.Profile] = p
		}
		d, tied, skip := newDecision(r)
		switch {
		case skip != "":
			p.skipped[skip]++
			skipped[skip]++
			continue
		case tied:
			p.tied++
		default:
			p.replayed++
			for s, scorer := range r.Scorers {
				p.scorer(scorer).add(d, s)
			}
		}
		decided++
	}
	switch {
	case len(records) == 0:
		return nil, errors.New("no record to replay")
	case decided == 0:
		return nil, fmt.Errorf("no record to replay: %d skipped (%s)", len(records), summary(skipped))
	}
	return slices.SortedFunc(maps.Values(profiles), func(a, b *profileReport) int {
		return strings.Compare(a.name, b.name)
	}), nil
}

// decision is a record the pass replays. scores, clamped to [0, 1] as the
// scheduler adds them, and their weighted sums cover the candidates; pick
// indexes them.
type decision struct {
	weights []float64
	scores  [][]float64
	sums    []float64
	pick    int
}

// newDecision returns the decision r holds and whether its pick tied another
// candidate, or the reason the pass skips r.
func newDecision(r *capture.Record) (decision, bool, string) {
	d := decision{pick: slices.Index(r.Candidates, r.Endpoint)}
	switch {
	case r.Endpoint == "":
		return d, false, "failed"
	case len(r.Scorers) == 0:
		return d, false, "without scores"
	case r.Picker != maxscore.MaxScorePickerType:
		return d, false, "with picker " + strconv.Quote(r.Picker)
	case len(r.Candidates) < 2:
		return d, false, "with one candidate"
	case d.pick < 0, len(r.Scores) != len(r.Candidates):
		return d, false, "malformed"
	}
	for _, scorer := range r.Scorers {
		d.weights = append(d.weights, scorer.Weight)
	}
	for _, raw := range r.Scores {
		if len(raw) != len(r.Scorers) {
			return d, false, "malformed"
		}
		scores := make([]float64, len(raw))
		sum := 0.0
		for j, x := range raw {
			scores[j] = min(max(x, 0), 1)
			sum += scores[j] * d.weights[j]
		}
		d.scores = append(d.scores, scores)
		d.sums = append(d.sums, sum)
	}
	best, tied := d.sums[d.pick], false
	for i, sum := range d.sums {
		if sum > best {
			return d, false, "with the pick below another candidate"
		}
		tied = tied || i != d.pick && sum == best
	}
	return d, tied, ""
}

// span is the open range of factors k, lo < k < hi, by which one scorer's
// weight can be scaled while the pick keeps the highest weighted sum alone.
// A tie is a flip, since the max-score picker rotates among tied endpoints.
type span struct{ lo, hi float64 }

func (s span) holds(k float64) bool { return s.lo < k && k < s.hi }

// span returns the factors of scorer s's weight at which the pick holds.
func (d decision) span(s int) span {
	held := span{lo: math.Inf(-1), hi: math.Inf(1)}
	for i, scores := range d.scores {
		// Each unit of the factor adds slope to candidate i's sum relative to
		// the pick's, which leads by margin at factor 1.
		margin := d.sums[d.pick] - d.sums[i]
		slope := d.weights[s] * (scores[s] - d.scores[d.pick][s])
		switch {
		case slope > 0:
			held.hi = min(held.hi, 1+margin/slope)
		case slope < 0:
			held.lo = max(held.lo, 1+margin/slope)
		}
	}
	return held
}

// holdsAlone reports whether the pick holds when every scorer other than s
// has weight 0.
func (d decision) holdsAlone(s int) bool {
	pick := d.weights[s] * d.scores[d.pick][s]
	for i, scores := range d.scores {
		if i != d.pick && d.weights[s]*scores[s] >= pick {
			return false
		}
	}
	return true
}

// profileReport is the pass over the records of one profile.
type profileReport struct {
	name           string
	replayed, tied int
	skipped        map[string]int
	scorers        []*scorerReport
}

// scorer returns the report of s, created on first use. A scorer whose weight
// changed during the captures gets one report per weight.
func (p *profileReport) scorer(s capture.Scorer) *scorerReport {
	for _, r := range p.scorers {
		if r.name == s.Name && r.weight == s.Weight {
			return r
		}
	}
	r := &scorerReport{name: s.Name, weight: s.Weight}
	p.scorers = append(p.scorers, r)
	return r
}

// scorerReport aggregates one scorer at one weight over the replayed records.
type scorerReport struct {
	name   string
	weight float64
	// flips counts the picks that change at each of factors, then with every
	// other scorer at weight 0.
	flips [len(factors) + 1]int
	// lo and hi hold the span of each record.
	lo, hi []float64
}

func (r *scorerReport) add(d decision, s int) {
	held := d.span(s)
	for i, k := range factors {
		if !held.holds(k) {
			r.flips[i]++
		}
	}
	if !d.holdsAlone(s) {
		r.flips[len(factors)]++
	}
	r.lo = append(r.lo, held.lo)
	r.hi = append(r.hi, held.hi)
}

// band returns the factors between which at most 5% of the picks flip.
func (r *scorerReport) band() (float64, float64) {
	lo, hi := slices.Sorted(slices.Values(r.lo)), slices.Sorted(slices.Values(r.hi))
	n := len(lo)
	return lo[(95*n+99)/100-1], hi[5*n/100]
}

// row returns the scorer's cells: name, weight, the share of picks that flip
// at each factor and alone, the 95% band, and the dead and dominant flags.
func (r *scorerReport) row() []string {
	cells := []string{r.name, strconv.FormatFloat(r.weight, 'g', -1, 64)}
	for _, n := range r.flips {
		cells = append(cells, fmt.Sprintf("%.1f%%", 100*float64(n)/float64(len(r.lo))))
	}
	lo, hi := r.band()
	last := formatBand(max(lo, 0)) + "-" + formatBand(hi)
	if slices.Max(r.lo) < factors[0] && slices.Min(r.hi) > factors[len(factors)-1] {
		last += "  dead"
	}
	if r.flips[len(factors)] == 0 {
		last += "  dominant"
	}
	return append(cells, last)
}

func (p *profileReport) write(b *strings.Builder) {
	header := make([]string, 0, len(factors)+4)
	header = append(header, "scorer", "weight", "flips at "+formatFactor(factors[0]))
	for _, k := range factors[1:] {
		header = append(header, formatFactor(k))
	}
	header = append(header, "alone", "95% hold")
	rows := make([][]string, 0, 1+len(p.scorers))
	rows = append(rows, header)
	for _, s := range p.scorers {
		rows = append(rows, s.row())
	}
	widths := make([]int, len(rows[0]))
	for _, row := range rows {
		for i, cell := range row {
			widths[i] = max(widths[i], len(cell))
		}
	}
	fmt.Fprintf(b, "COUNTERFACTUAL profile %q (one scorer's weight scaled at a time)\n", p.name)
	for _, row := range rows {
		fmt.Fprintf(b, "  %-*s", widths[0], row[0])
		for i := 1; i < len(row)-1; i++ {
			fmt.Fprintf(b, "  %*s", widths[i], row[i])
		}
		b.WriteString("  " + row[len(row)-1] + "\n")
	}
	skipped := total(p.skipped)
	fmt.Fprintf(b, "records: %d (%d replayed, %d tied", p.replayed+p.tied+skipped, p.replayed, p.tied)
	if skipped > 0 {
		fmt.Fprintf(b, ", %d skipped: %s", skipped, summary(p.skipped))
	}
	b.WriteString(")\n")
}

func formatFactor(k float64) string { return strconv.FormatFloat(k, 'f', -1, 64) + "x" }

func formatBand(k float64) string {
	if math.IsInf(k, 1) {
		return "inf"
	}
	return strconv.FormatFloat(k, 'f', 2, 64)
}

func total(counts map[string]int) int {
	n := 0
	for _, c := range counts {
		n += c
	}
	return n
}

// summary lists counts by reason, largest first.
func summary(counts map[string]int) string {
	reasons := slices.SortedFunc(maps.Keys(counts), func(a, b string) int {
		return cmp.Or(cmp.Compare(counts[b], counts[a]), strings.Compare(a, b))
	})
	parts := make([]string, 0, len(reasons))
	for _, reason := range reasons {
		parts = append(parts, strconv.Itoa(counts[reason])+" "+reason)
	}
	return strings.Join(parts, ", ")
}

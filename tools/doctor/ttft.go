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
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/capture"
)

// ttft compares the TTFTs that latency producers predicted with the TTFTs
// their requests got.
func ttft(args []string, out io.Writer) error {
	fs := flag.NewFlagSet("ttft", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	window := fs.Duration("pair-window", time.Second, "longest time between two requests with the same prompt that are compared as a pair")
	if err := fs.Parse(args); err != nil {
		return fmt.Errorf("%w\n%s", err, usage)
	}
	if fs.NArg() == 0 || *window < 0 {
		return errors.New(usage)
	}
	records, err := readRecords(fs.Args())
	if err != nil {
		return err
	}
	c, err := compareTTFT(firstTokenRecords(records), *window)
	if err != nil {
		return err
	}
	return c.write(out)
}

// firstTokenRecords returns one record per request: the record with the
// measured TTFT, which is the one of the profile whose endpoint computed the
// first token, or the request's first record when none has it.
func firstTokenRecords(records []capture.Record) []capture.Record {
	type decision struct {
		requestID string
		time      int64
	}
	var requests []capture.Record
	index := map[decision]int{}
	for _, r := range records {
		key := decision{r.RequestID, r.Time.UnixNano()}
		i, ok := index[key]
		switch {
		case !ok:
			index[key] = len(requests)
			requests = append(requests, r)
		case r.TTFTMs != nil:
			requests[i] = r
		}
	}
	return requests
}

// ttftComparison holds, per producer, its errors on the same requests: those
// with a measured TTFT and an estimate from every producer in the capture.
type ttftComparison struct {
	producers []producerErrors
	compared  int
	untimed   int // no measured TTFT
	partial   int // timed, but a producer has no estimate

	window time.Duration
	pairs  int
}

// producerErrors are one producer's errors, one element per compared request
// or pair.
type producerErrors struct {
	name      string
	estimated int // timed requests it has an estimate for

	absMs, relative, ratio []float64

	// signRight counts the pairs whose slower endpoint the producer predicted
	// slower, and pairAbsMs is the error of the predicted difference.
	signRight int
	pairAbsMs []float64
}

// compareTTFT computes the comparison over records, in time order.
func compareTTFT(records []capture.Record, window time.Duration) (ttftComparison, error) {
	c := ttftComparison{window: window}
	names := map[string]bool{}
	for i := range records {
		if err := checkVersion(&records[i]); err != nil {
			return c, err
		}
		for name := range records[i].TTFTEstimatesMs {
			names[name] = true
		}
	}
	if len(names) == 0 {
		return c, errors.New("no record has a TTFT estimate: no latency producer ran during the capture")
	}
	for _, name := range slices.Sorted(maps.Keys(names)) {
		c.producers = append(c.producers, producerErrors{name: name})
	}

	var compared []capture.Record
	for _, r := range records {
		if r.TTFTMs == nil || *r.TTFTMs <= 0 {
			c.untimed++
			continue
		}
		complete := true
		for i := range c.producers {
			if _, ok := r.TTFTEstimatesMs[c.producers[i].name]; ok {
				c.producers[i].estimated++
			} else {
				complete = false
			}
		}
		if !complete {
			c.partial++
			continue
		}
		compared = append(compared, r)
	}
	c.compared = len(compared)
	if c.compared == 0 {
		return c, fmt.Errorf("no request to compare: %d without a measured TTFT, %d without an estimate from every producer (%s)",
			c.untimed, c.partial, strings.Join(slices.Sorted(maps.Keys(names)), ", "))
	}
	pairs := pairPrompts(compared, window)
	c.pairs = len(pairs)
	for i := range c.producers {
		p := &c.producers[i]
		for _, r := range compared {
			measured, estimate := *r.TTFTMs, r.TTFTEstimatesMs[p.name]
			p.absMs = append(p.absMs, math.Abs(estimate-measured))
			p.relative = append(p.relative, math.Abs(estimate-measured)/measured)
			p.ratio = append(p.ratio, estimate/measured)
		}
		for _, pair := range pairs {
			measured := *pair[0].TTFTMs - *pair[1].TTFTMs
			estimate := pair[0].TTFTEstimatesMs[p.name] - pair[1].TTFTEstimatesMs[p.name]
			if measured*estimate > 0 {
				p.signRight++
			}
			p.pairAbsMs = append(p.pairAbsMs, math.Abs(estimate-measured))
		}
	}
	return c, nil
}

// pairPrompts pairs requests that sent the same prompt to two endpoints of one
// profile within window of each other. records are in time order, and each is in
// at most one pair, with the nearest earlier request that is not in one yet.
func pairPrompts(records []capture.Record, window time.Duration) [][2]capture.Record {
	// The last hash names the whole prompt: each hash covers the blocks before it.
	type prompt struct {
		profile, scheme   string
		blockSize, blocks int
		last              uint64
	}
	var pairs [][2]capture.Record
	unpaired := map[prompt][]capture.Record{}
	for _, r := range records {
		n := len(r.BlockHashes)
		if n == 0 {
			continue
		}
		key := prompt{r.Profile, r.HashScheme, r.BlockSize, n, r.BlockHashes[n-1]}
		waiting := slices.DeleteFunc(unpaired[key], func(w capture.Record) bool { return r.Time.Sub(w.Time) > window })
		i := len(waiting) - 1
		for i >= 0 && waiting[i].Endpoint == r.Endpoint {
			i--
		}
		if i < 0 {
			unpaired[key] = append(waiting, r)
			continue
		}
		pairs = append(pairs, [2]capture.Record{waiting[i], r})
		unpaired[key] = slices.Delete(waiting, i, i+1)
	}
	return pairs
}

func (c ttftComparison) write(w io.Writer) error {
	var b strings.Builder
	fmt.Fprintln(&b, "TTFT ESTIMATES (predicted for the picked endpoint, against measured)")
	c.writeTable(&b, []string{"estimated", "error p50", "p90", "error p50", "p90", "predicted/measured p50"},
		func(p producerErrors) []string {
			return []string{
				strconv.Itoa(p.estimated),
				milliseconds(percentile(p.absMs, 50)), milliseconds(percentile(p.absMs, 90)),
				percent(percentile(p.relative, 50)), percent(percentile(p.relative, 90)),
				fmt.Sprintf("%.2f", percentile(p.ratio, 50)),
			}
		})
	fmt.Fprintf(&b, "requests: %d (%d compared, %d without a measured TTFT, %d without an estimate from every producer)\n",
		c.compared+c.untimed+c.partial, c.compared, c.untimed, c.partial)

	fmt.Fprintf(&b, "\nENDPOINT DIFFERENCES (the same prompt on two endpoints within %s)\n", c.window)
	if c.pairs == 0 {
		fmt.Fprintln(&b, "  no pair: send each prompt twice to measure how well the producers rank endpoints")
	} else {
		c.writeTable(&b, []string{"right sign", "error p50", "p90"}, func(p producerErrors) []string {
			return []string{
				percent(float64(p.signRight) / float64(c.pairs)),
				milliseconds(percentile(p.pairAbsMs, 50)), milliseconds(percentile(p.pairAbsMs, 90)),
			}
		})
		fmt.Fprintf(&b, "pairs: %d\n", c.pairs)
	}
	_, err := io.WriteString(w, b.String())
	return err
}

// writeTable writes one row per producer: its name, then its cells under
// columns, aligned to the right.
func (c ttftComparison) writeTable(b *strings.Builder, columns []string, cells func(producerErrors) []string) {
	rows := make([][]string, 0, len(c.producers)+1)
	rows = append(rows, append([]string{"producer"}, columns...))
	for _, p := range c.producers {
		rows = append(rows, append([]string{p.name}, cells(p)...))
	}
	widths := make([]int, len(rows[0]))
	for _, row := range rows {
		for i, cell := range row {
			widths[i] = max(widths[i], len(cell))
		}
	}
	for _, row := range rows {
		fmt.Fprintf(b, "  %-*s", widths[0], row[0])
		for i, cell := range row[1:] {
			fmt.Fprintf(b, "  %*s", widths[i+1], cell)
		}
		b.WriteByte('\n')
	}
}

func milliseconds(v float64) string { return fmt.Sprintf("%.1f ms", v) }

func percent(v float64) string { return fmt.Sprintf("%.1f%%", 100*v) }

// percentile returns the nearest-rank p-th percentile of values.
func percentile(values []float64, p int) float64 {
	sorted := slices.Sorted(slices.Values(values))
	return sorted[(len(sorted)*p+99)/100-1]
}

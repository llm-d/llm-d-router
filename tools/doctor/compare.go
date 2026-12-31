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
	"fmt"
	"io"
	"slices"
	"strconv"
	"text/tabwriter"

	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/capture"
)

// maxDifferences bounds the differences compare lists. The table counts all of them.
const maxDifferences = 20

// compare writes how the decisions of two captures differ. It returns an error when they do, or when
// a capture has no record.
func compare(args []string, out io.Writer) error {
	if len(args) != 2 {
		return errors.New(usage)
	}
	var captures [2][]capture.Record
	for i, path := range args {
		records, err := readRecords([]string{path})
		if err != nil {
			return err
		}
		if len(records) == 0 {
			return fmt.Errorf("%s: no record to compare", path)
		}
		for j := range records {
			if err := checkVersion(&records[j]); err != nil {
				return fmt.Errorf("%s: %w", path, err)
			}
		}
		captures[i] = records
	}
	rows, differences := compareCaptures(captures[0], captures[1])
	return writeComparison(out, rows, differences)
}

// comparison counts, for one scheduling profile, the decisions of two captures that agree.
type comparison struct {
	profile                                 string
	a, b                                    int
	prompt, candidates, endpoint, predicted int
}

// compareCaptures pairs the nth decision of each profile in a with the nth in b. A pair whose prompts
// differ is counted, but its other fields are not compared.
func compareCaptures(a, b []capture.Record) (rows []comparison, differences []string) {
	byProfile := func(records []capture.Record) map[string][]capture.Record {
		profiles := map[string][]capture.Record{}
		for _, r := range records {
			profiles[r.Profile] = append(profiles[r.Profile], r)
		}
		return profiles
	}
	pa, pb := byProfile(a), byProfile(b)
	names := make([]string, 0, len(pa)+len(pb))
	for name := range pa {
		names = append(names, name)
	}
	for name := range pb {
		if _, ok := pa[name]; !ok {
			names = append(names, name)
		}
	}
	slices.Sort(names)

	for _, name := range names {
		row := comparison{profile: name, a: len(pa[name]), b: len(pb[name])}
		if row.a != row.b {
			differences = append(differences, fmt.Sprintf("%s: %d decisions | %d", name, row.a, row.b))
		}
		for i := range min(row.a, row.b) {
			x, y := pa[name][i], pb[name][i]
			check := func(same bool, count *int, field string, left, right any) {
				if same {
					*count++
					return
				}
				differences = append(differences, fmt.Sprintf("%s %d (%s | %s): %s %v | %v",
					name, i+1, x.RequestID, y.RequestID, field, left, right))
			}
			// Without hashes, as for a request that was not tokenized, nothing shows that the prompts are the same.
			if len(x.BlockHashes) == 0 && len(y.BlockHashes) == 0 {
				check(false, &row.prompt, "no prompt blocks to compare, counts", 0, 0)
				continue
			}
			if x.HashScheme != y.HashScheme || x.BlockSize != y.BlockSize || !slices.Equal(x.BlockHashes, y.BlockHashes) {
				check(false, &row.prompt, "prompt blocks differ,", promptBlocks(x), promptBlocks(y))
				continue
			}
			row.prompt++
			left, right := slices.Sorted(slices.Values(x.Candidates)), slices.Sorted(slices.Values(y.Candidates))
			check(slices.Equal(left, right), &row.candidates, "candidates", left, right)
			check(x.Endpoint == y.Endpoint, &row.endpoint, "endpoint", x.Endpoint, y.Endpoint)
			check(tokens(x) == tokens(y), &row.predicted, "predicted cached tokens", tokens(x), tokens(y))
		}
		rows = append(rows, row)
	}
	return rows, differences
}

// promptBlocks returns how many prompt blocks r has and how they were hashed.
func promptBlocks(r capture.Record) string {
	return fmt.Sprintf("count %d, blockSize %d, hashScheme %q", len(r.BlockHashes), r.BlockSize, r.HashScheme)
}

// tokens returns the predicted cached tokens, "none" when no prefix producer ran.
func tokens(r capture.Record) string {
	if r.PredictedCachedTokens == nil {
		return "none"
	}
	return strconv.Itoa(*r.PredictedCachedTokens)
}

// writeComparison prints the table and the first differences. It returns an error when there is one.
func writeComparison(out io.Writer, rows []comparison, differences []string) error {
	w := tabwriter.NewWriter(out, 0, 0, 2, ' ', 0)
	fmt.Fprintln(w, "profile\tdecisions\tsame prompt\tsame candidates\tsame endpoint\tsame predicted cached tokens")
	for _, r := range rows {
		fmt.Fprintf(w, "%s\t%d | %d\t%d\t%d\t%d\t%d\n", r.profile, r.a, r.b, r.prompt, r.candidates, r.endpoint, r.predicted)
	}
	if err := w.Flush(); err != nil {
		return err
	}
	for _, d := range differences[:min(len(differences), maxDifferences)] {
		if _, err := fmt.Fprintln(out, d); err != nil {
			return err
		}
	}
	if len(differences) > 0 {
		return fmt.Errorf("the captures differ in %d places", len(differences))
	}
	return nil
}

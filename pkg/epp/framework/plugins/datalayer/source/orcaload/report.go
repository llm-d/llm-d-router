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

package orcaload

import (
	"math"
	"strconv"
	"strings"

	attrloadsnapshot "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/loadsnapshot"
)

// parseReport reads an ORCA report in the text format, for example
//
//	TEXT named_metrics.num_requests_running=4, named_metrics.kv_cache_usage_perc=0.25
//
// It returns false when the header has another format, a value is not a valid
// load, or no known metric is there. vLLM's Python frontend writes one entry per
// data-parallel engine, so counts are added up and the KV-cache usage is averaged.
func parseReport(header string) (*attrloadsnapshot.LoadSnapshot, bool) {
	format, metrics, _ := strings.Cut(strings.TrimSpace(header), " ")
	if !strings.EqualFold(format, textFormat) {
		return nil, false
	}
	snapshot := &attrloadsnapshot.LoadSnapshot{}
	var usage float64
	var engines int
	for entry := range strings.SplitSeq(metrics, ",") {
		name, value, _ := strings.Cut(strings.TrimSpace(entry), "=")
		switch name {
		case "named_metrics.num_requests_running", "named_metrics.num_requests_waiting", "named_metrics.kv_cache_usage_perc":
		default:
			continue
		}
		number, err := strconv.ParseFloat(value, 64)
		if err != nil || !(number >= 0 && number <= math.MaxInt32) {
			return nil, false
		}
		switch name {
		case "named_metrics.num_requests_running":
			snapshot.RunningReqs += int64(number)
			snapshot.Present |= attrloadsnapshot.FieldRunningReqs
		case "named_metrics.num_requests_waiting":
			snapshot.WaitingReqs += int64(number)
			snapshot.Present |= attrloadsnapshot.FieldWaitingReqs
		default:
			usage += number
			engines++
		}
	}
	if engines > 0 {
		snapshot.KVCacheUsage = min(usage/float64(engines), 1)
		snapshot.Present |= attrloadsnapshot.FieldKVCacheUsage
	}
	return snapshot, snapshot.Present != 0
}

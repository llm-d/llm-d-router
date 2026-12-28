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

package runahead

import (
	"context"
	"errors"
	"fmt"
	"math"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

// DatalayerSourceConfig configures DatalayerTelemetrySource.
type DatalayerSourceConfig struct {
	Endpoints                      func(ctx context.Context) []fwkdl.Endpoint
	MaxTelemetryAge                time.Duration
	AllowLegacyAggregateTimestamps bool
}

// DatalayerTelemetrySource builds run-ahead Observations from live datalayer
// decode endpoints.
type DatalayerTelemetrySource struct {
	endpoints                      func(ctx context.Context) []fwkdl.Endpoint
	maxTelemetryAge                time.Duration
	allowLegacyAggregateTimestamps bool
}

var _ TelemetrySource = (*DatalayerTelemetrySource)(nil)

// NewDatalayerTelemetrySource validates cfg and returns a DatalayerTelemetrySource.
func NewDatalayerTelemetrySource(cfg DatalayerSourceConfig) (*DatalayerTelemetrySource, error) {
	if cfg.Endpoints == nil {
		return nil, errors.New("endpoints provider is required")
	}
	if cfg.MaxTelemetryAge <= 0 {
		return nil, fmt.Errorf("maxTelemetryAge must be positive, got %s", cfg.MaxTelemetryAge)
	}
	return &DatalayerTelemetrySource{
		endpoints:                      cfg.Endpoints,
		maxTelemetryAge:                cfg.MaxTelemetryAge,
		allowLegacyAggregateTimestamps: cfg.AllowLegacyAggregateTimestamps,
	}, nil
}

// Sample reads live decode endpoint counts, active decode load, and freshness.
func (s *DatalayerTelemetrySource) Sample(ctx context.Context, now time.Time) (Observation, error) {
	if now.IsZero() {
		now = time.Now()
	}
	decode := filterDecodeEndpoints(s.endpoints(ctx))
	if len(decode) == 0 {
		return Observation{
			DecodeEndpointCount: 0,
			TelemetryFresh:      false,
		}, nil
	}

	obs := Observation{
		DecodeEndpointCount: len(decode),
		TelemetryFresh:      true,
	}

	for _, ep := range decode {
		m := ep.GetMetrics()
		if m == nil {
			obs.TelemetryFresh = false
			continue
		}
		if m.ScalarSamples != nil {
			runSample, runOK := m.ScalarSample(fwkdl.ScalarFieldRunningRequestsSize)
			if !runOK || !isSampleFresh(runSample, now, s.maxTelemetryAge) {
				obs.TelemetryFresh = false
			} else if nextActive, ok := addActiveDecode(obs.ActiveDecode, runSample.Value); !ok {
				obs.TelemetryFresh = false
			} else {
				obs.ActiveDecode = nextActive
			}
			continue
		}

		if !s.allowLegacyAggregateTimestamps {
			obs.TelemetryFresh = false
			continue
		}
		switch {
		case m.UpdateTime.IsZero() || !isTimeFresh(m.UpdateTime, now, s.maxTelemetryAge) || m.RunningRequestsSize < 0:
			obs.TelemetryFresh = false
		case int64(m.RunningRequestsSize) > math.MaxInt64-obs.ActiveDecode:
			obs.TelemetryFresh = false
		default:
			obs.ActiveDecode += int64(m.RunningRequestsSize)
		}
	}

	return obs, nil
}

// filterDecodeEndpoints matches Processor.partitionEndpoints role classification:
// unlabeled or metadata-less endpoints default to decode, interleaved pods enter
// the decode bucket, and prefill-only, encode-only, or unrecognized roles are excluded.
func filterDecodeEndpoints(endpoints []fwkdl.Endpoint) []fwkdl.Endpoint {
	var decode []fwkdl.Endpoint
	for _, ep := range endpoints {
		if ep == nil {
			continue
		}
		role, ok := "", false
		if meta := ep.GetMetadata(); meta != nil {
			role, ok = meta.Labels[bylabel.RoleLabel]
		}
		if !ok {
			role = bylabel.RoleDecode
		}
		switch role {
		case bylabel.RoleDecode, bylabel.RolePrefillDecode, bylabel.RoleEncodePrefillDecode:
			decode = append(decode, ep)
		}
	}
	return decode
}

func isSampleFresh(sample fwkdl.ScalarSample, now time.Time, maxAge time.Duration) bool {
	if now.IsZero() {
		return sample.FreshWithin(maxAge)
	}
	return isTimeFresh(sample.ScrapeTime, now, maxAge)
}

func isTimeFresh(scrapeTime, now time.Time, maxAge time.Duration) bool {
	if now.IsZero() {
		now = time.Now()
	}
	return !scrapeTime.IsZero() && now.Sub(scrapeTime) <= maxAge
}

func addActiveDecode(acc int64, v float64) (int64, bool) {
	if !isValidMetricFloat(v) {
		return 0, false
	}
	rounded := math.Round(v)
	if rounded >= math.Exp2(63) {
		return 0, false
	}
	n := int64(rounded)
	if n > math.MaxInt64-acc {
		return 0, false
	}
	return acc + n, true
}

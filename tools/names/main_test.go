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
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestNamesFileIsCurrent(t *testing.T) {
	want, err := collect("../..")
	require.NoError(t, err)
	got, err := os.ReadFile(filepath.Join("../..", namesFile))
	require.NoError(t, err)
	require.Equal(t, string(want), string(got), "run make update-names")
}

func collectFrom(t *testing.T, files map[string]string) (string, error) {
	t.Helper()
	root := t.TempDir()
	for name, code := range files {
		file := filepath.Join(root, name)
		require.NoError(t, os.MkdirAll(filepath.Dir(file), 0o755))
		require.NoError(t, os.WriteFile(file, []byte(code), 0o600))
	}
	got, err := collect(root)
	return string(got), err
}

// The names come from constants of other packages and from the arguments of
// functions, as in the metrics of p2p-syncer.
func TestCollect(t *testing.T) {
	got, err := collectFrom(t, map[string]string{
		"cmd/epp/main.go": "package main",
		"pkg/util/util.go": `package util
const (
	Subsystem = "llm_d_epp"
	Objective = "x-llm-d-inference-objective"
	RequestID = "x-request-id"
)`,
		"pkg/a/a.go": `package a
import (
	prom "github.com/prometheus/client_golang/prometheus"
	"github.com/llm-d/llm-d-router/pkg/util"
)
const prefix = "seq_"
var ready, repairs = prom.NewGauge(prom.GaugeOpts{Subsystem: util.Subsystem, Name: "ready"}), seqCounter("repairs_total")
func seqCounter(name string) prom.Counter { return counter("help", prefix+name) }
func counter(help, name string) prom.Counter {
	return prom.NewCounter(prom.CounterOpts{Subsystem: util.Subsystem, Name: name, Help: help})
}
func descs() []*prom.Desc {
	fqName := func(n string) string { return prom.BuildFQName("", util.Subsystem, n) }
	return []*prom.Desc{prom.NewDesc(fqName("weight"), "", nil, nil), prom.NewDesc("llm_d_epp_size", "", nil, nil)}
}`,
	})
	require.NoError(t, err)
	require.Equal(t, header+`deprecatedHeaders:
  x-gateway-inference-objective: x-llm-d-inference-objective
headers:
- x-llm-d-inference-objective
metrics:
- llm_d_epp_ready
- llm_d_epp_seq_repairs_total
- llm_d_epp_size
- llm_d_epp_weight
`, got)
}

func TestCollectReportsAnUnreadableName(t *testing.T) {
	_, err := collectFrom(t, map[string]string{
		"cmd/epp/main.go": "package main",
		"pkg/a/a.go": `package a
import "github.com/prometheus/client_golang/prometheus"
var name = "x"
var opts = prometheus.CounterOpts{Name: name}`,
	})
	require.ErrorContains(t, err, "pkg/a/a.go:4:41: cannot read the metric name")
}

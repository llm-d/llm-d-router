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

package requestcontrol

import (
	"context"
	"errors"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const dataProducerFailuresMetric = "llm_d_epp_data_producer_failures_total"

type chainProducer struct {
	name     string
	produces fwkplugin.DataKey
	requires []fwkplugin.DataKey
	optional []fwkplugin.DataKey
	err      error
	// hang makes Produce wait until its context is done.
	hang bool
	// timeout, when positive, is returned by ProduceTimeout.
	timeout time.Duration
	// onProduce, when set, runs at the start of Produce.
	onProduce func()
	ran       atomic.Bool
}

func (p *chainProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "chain", Name: p.name}
}

func (p *chainProducer) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{p.produces: 0}
}

func (p *chainProducer) Consumes() fwkplugin.DataDependencies {
	deps := fwkplugin.DataDependencies{Required: map[fwkplugin.DataKey]any{}, Optional: map[fwkplugin.DataKey]any{}}
	for _, key := range p.requires {
		deps.Required[key] = 0
	}
	for _, key := range p.optional {
		deps.Optional[key] = 0
	}
	return deps
}

func (p *chainProducer) ProduceTimeout() time.Duration {
	return p.timeout
}

func (p *chainProducer) Produce(ctx context.Context, _ *fwksched.InferenceRequest, _ []fwksched.Endpoint) error {
	p.ran.Store(true)
	if p.onProduce != nil {
		p.onProduce()
	}
	if p.hang {
		<-ctx.Done()
		return ctx.Err()
	}
	return p.err
}

func newDirectorWithProducers(producers ...*chainProducer) *Director {
	plugins := make([]fwkrh.DataProducer, len(producers))
	for i, p := range producers {
		plugins[i] = p
	}
	return &Director{requestControlPlugins: Config{dataProducerPlugins: plugins}}
}

// runSchedulingProducers runs d's Scheduling-phase producers on an empty request.
func runSchedulingProducers(ctx context.Context, d *Director) error {
	return d.runDataProducers(ctx, fwkrh.DataProducerExtensionPoint, d.requestControlPlugins.dataProducerPlugins,
		&fwksched.InferenceRequest{}, nil, map[string]struct{}{})
}

// A failing producer skips only the producers that require its output, directly
// or through another skipped producer; independent producers and producers that
// only optionally consume its output still run.
func TestRunDataProducerPluginsContinuesPastFailure(t *testing.T) {
	metrics.Register()
	metrics.Reset()
	t.Cleanup(metrics.Reset)
	keyA, keyB, keyC := fwkplugin.NewDataKey("a", "a"), fwkplugin.NewDataKey("b", "b"), fwkplugin.NewDataKey("c", "c")
	a := &chainProducer{name: "a", produces: keyA, err: errors.New("unsupported body")}
	b := &chainProducer{name: "b", produces: keyB}
	c := &chainProducer{name: "c", produces: keyC, requires: []fwkplugin.DataKey{keyA}}
	d := &chainProducer{name: "d", produces: fwkplugin.NewDataKey("d", "d"), requires: []fwkplugin.DataKey{keyC}}
	e := &chainProducer{name: "e", produces: fwkplugin.NewDataKey("e", "e"), requires: []fwkplugin.DataKey{keyB}}
	f := &chainProducer{name: "f", produces: fwkplugin.NewDataKey("f", "f"), optional: []fwkplugin.DataKey{keyA}}

	err := runSchedulingProducers(context.Background(), newDirectorWithProducers(a, b, c, d, e, f))

	require.Error(t, err)
	assert.ErrorContains(t, err, `DataProducer "a/chain" failed: unsupported body`)
	assert.ErrorContains(t, err, `DataProducer "c/chain" skipped`)
	assert.ErrorContains(t, err, `DataProducer "d/chain" skipped`)
	assert.True(t, a.ran.Load())
	assert.True(t, b.ran.Load(), "b does not depend on a")
	assert.False(t, c.ran.Load(), "c requires a's output")
	assert.False(t, d.ran.Load(), "d requires the output of c, which was skipped")
	assert.True(t, e.ran.Load(), "e requires only b's output")
	assert.True(t, f.ran.Load(), "f only optionally consumes a's output")
	assert.Equal(t, map[string]float64{
		"extension_point=DataProducer,plugin_name=a,plugin_type=chain,reason=error":   1,
		"extension_point=DataProducer,plugin_name=c,plugin_type=chain,reason=skipped": 1,
		"extension_point=DataProducer,plugin_name=d,plugin_type=chain,reason=skipped": 1,
	}, counterSeries(t, dataProducerFailuresMetric))
}

// A producer that times out counts as failed: the producers that require its
// output are skipped and the others still run.
func TestRunDataProducerPluginsContinuesPastTimeout(t *testing.T) {
	metrics.Register()
	metrics.Reset()
	t.Cleanup(metrics.Reset)
	keyA := fwkplugin.NewDataKey("a", "a")
	a := &chainProducer{name: "a", produces: keyA, hang: true, timeout: 20 * time.Millisecond}
	b := &chainProducer{name: "b", produces: fwkplugin.NewDataKey("b", "b")}
	c := &chainProducer{name: "c", produces: fwkplugin.NewDataKey("c", "c"), requires: []fwkplugin.DataKey{keyA}}

	err := runSchedulingProducers(context.Background(), newDirectorWithProducers(a, b, c))

	require.ErrorIs(t, err, context.DeadlineExceeded)
	assert.ErrorContains(t, err, `"a/chain"`)
	assert.ErrorContains(t, err, `DataProducer "c/chain" skipped: required input a/a was not produced`)
	assert.True(t, b.ran.Load(), "b does not depend on a")
	assert.False(t, c.ran.Load(), "c requires a's output")
	assert.Equal(t, map[string]float64{
		"extension_point=DataProducer,plugin_name=a,plugin_type=chain,reason=timeout": 1,
		"extension_point=DataProducer,plugin_name=c,plugin_type=chain,reason=skipped": 1,
	}, counterSeries(t, dataProducerFailuresMetric))
}

// Once the request's context is done, no further producer is started, and the
// cancellation is reported once.
func TestRunDataProducerPluginsStopsWhenRequestIsDone(t *testing.T) {
	metrics.Register()
	metrics.Reset()
	t.Cleanup(metrics.Reset)
	t.Run("done before the first producer", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		a := &chainProducer{name: "a", produces: fwkplugin.NewDataKey("a", "a")}

		err := runSchedulingProducers(ctx, newDirectorWithProducers(a))

		require.ErrorIs(t, err, context.Canceled)
		assert.Never(t, a.ran.Load, 50*time.Millisecond, 5*time.Millisecond, "no producer starts for a request that is done")
	})
	t.Run("cancelled while a producer runs", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		a := &chainProducer{name: "a", produces: fwkplugin.NewDataKey("a", "a"), hang: true, onProduce: cancel}
		b := &chainProducer{name: "b", produces: fwkplugin.NewDataKey("b", "b")}

		err := runSchedulingProducers(ctx, newDirectorWithProducers(a, b))

		require.ErrorIs(t, err, context.Canceled)
		assert.Equal(t, 1, strings.Count(err.Error(), context.Canceled.Error()))
		assert.False(t, b.ran.Load(), "no producer starts after the request is done")
		assert.Empty(t, counterSeries(t, dataProducerFailuresMetric), "a cancelled request is not a producer failure")
	})
}

func TestRunDataProducerPluginsWithoutFailures(t *testing.T) {
	metrics.Register()
	metrics.Reset()
	t.Cleanup(metrics.Reset)
	keyA := fwkplugin.NewDataKey("a", "a")
	a := &chainProducer{name: "a", produces: keyA}
	b := &chainProducer{name: "b", produces: fwkplugin.NewDataKey("b", "b"), requires: []fwkplugin.DataKey{keyA}}

	require.NoError(t, runSchedulingProducers(context.Background(), newDirectorWithProducers(a, b)))
	assert.True(t, a.ran.Load())
	assert.True(t, b.ran.Load())
	assert.Empty(t, counterSeries(t, dataProducerFailuresMetric))
}

// A producer that panics fails the request in either phase: no later producer
// runs, and the client gets an internal error without the panic value. After a
// producer that returns an error, the request goes on.
func TestDirector_ProducerPanicFailsRequest(t *testing.T) {
	metrics.Register()
	t.Cleanup(metrics.Reset)
	failing := &chainProducer{name: "failing", err: errors.New("unsupported body")}
	for _, tt := range []struct {
		name     string
		phase    fwkrh.DataProducerPhase
		producer fwkrh.DataProducer
		wantMsg  string
	}{
		{"request_handling_panic", fwkrh.DataProducerPhaseRequestHandling, &panickingPlugin{},
			"RequestHandlingDataProducer plugin panicking/mock panicked"},
		{"scheduling_panic", fwkrh.DataProducerPhaseScheduling, &panickingPlugin{},
			"DataProducer plugin panicking/mock panicked"},
		{"request_handling_error", fwkrh.DataProducerPhaseRequestHandling, failing, ""},
		{"scheduling_error", fwkrh.DataProducerPhaseScheduling, failing, ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			metrics.Reset()
			later := &chainProducer{name: "later", produces: fwkplugin.NewDataKey("later", "later")}
			cfg := NewConfig()
			if tt.phase == fwkrh.DataProducerPhaseRequestHandling {
				cfg.WithRequestHandlingDataProducers(tt.producer, later)
			} else {
				cfg.WithDataProducerPlugins(tt.producer, later)
			}
			dir, ctx := newSinglePodDirectorWith(t, &mockScheduler{scheduleResults: singlePodSchedulingResult()}, cfg)
			reqCtx, request := requestHandlingTestRequest(t, "producer-panic")
			parsed, err := reqCtx.Parser.ParseRequest(ctx, request.RawBody, request.Headers)
			require.NoError(t, err)

			_, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)

			if tt.wantMsg == "" {
				require.NoError(t, err)
				assert.True(t, later.ran.Load(), "a producer error skips only its consumers")
				return
			}
			assert.Equal(t, errcommon.Error{Code: errcommon.Internal, Msg: tt.wantMsg}, err)
			assert.False(t, later.ran.Load(), "no producer runs after a panic")
			assert.Empty(t, counterSeries(t, dataProducerFailuresMetric), "a panic is counted in plugin_panics_total only")
		})
	}
}

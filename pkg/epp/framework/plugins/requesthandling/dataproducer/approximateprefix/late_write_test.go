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

package approximateprefix

import (
	"context"
	"slices"
	"testing"

	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// A request is scheduled on an endpoint that is then deleted and returns under
// the same name with an empty KV cache. A write for that request that runs
// after the delete, before or after the endpoint returns, must not index the
// returning endpoint or refill the recent window the syncer publishes. The
// same write before the delete is cleared by the delete, and without a delete
// it is indexed. The delete can also land between Locate and Produce, so the
// endpoint is a candidate but no longer registered when Produce runs.
func TestLateWriteAfterDeleteDoesNotIndexReturningEndpoint(t *testing.T) {
	type when int
	const (
		noDelete when = iota
		beforeDelete
		afterDelete
		afterReturn
		beforeProduce
	)
	writers := []struct {
		name   string
		params string
		handle func() plugin.Handle
	}{
		{"prerequest", `{}`, testHandle},
		{"continuation", `{"indexCompletions":true}`, testHandle},
		{"synced", `{"indexCompletions":true}`, testHandleWithSyncer},
	}
	timings := []struct {
		name string
		when when
	}{
		{"no delete", noDelete},
		{"write before delete", beforeDelete},
		{"write after delete", afterDelete},
		{"write after the endpoint returns", afterReturn},
		{"delete between locate and produce", beforeProduce},
	}
	for _, w := range writers {
		for _, tm := range timings {
			t.Run(w.name+"/"+tm.name, func(t *testing.T) {
				ctx := context.Background()
				f := newContinuationFixtureWithParams(t, estimateTokenProducer, defaultLRUCapacityPerServer, w.params, w.handle())
				id := f.decode.GetMetadata().ID
				extract := func(eventType fwkdl.EventType, ep fwkdl.Endpoint) {
					require.NoError(t, f.p.Extract(ctx, fwkdl.EndpointEvent{Type: eventType, Endpoint: ep}))
				}
				live := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: id}, fwkdl.NewMetrics())
				extract(fwkdl.EventAddOrUpdate, live)

				req := completionsRequest(contPrompt)
				result := &fwksched.SchedulingResult{
					PrimaryProfileName: "decode",
					ProfileResults: map[string]*fwksched.ProfileRunResult{
						"decode": {TargetEndpoints: []fwksched.Endpoint{f.decode}},
					},
				}
				if tm.when == beforeProduce {
					extract(fwkdl.EventDelete, live)
				}
				// The request is scheduled on the endpoint (registered, unless deleted above).
				require.NoError(t, f.p.Produce(ctx, req, []fwksched.Endpoint{f.decode}))
				preRequest := func() {
					require.NoError(t, f.p.PreRequest(ctx, req, result))
					f.p.wg.Wait()
				}
				respond := func() {
					f.endStream(t, req, &fwkrh.Completion{Text: contCompletion, FinishReason: "stop"}, fwkrh.TerminationCauseNatural)
				}
				write := func() {
					switch w.name {
					case "prerequest":
						preRequest()
					case "continuation":
						respond()
					default:
						preRequest()
						respond()
					}
				}
				if w.name == "continuation" {
					preRequest()
				}

				switch tm.when {
				case noDelete:
					write()
				case beforeDelete:
					write()
					extract(fwkdl.EventDelete, live)
					extract(fwkdl.EventAddOrUpdate, fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: id}, fwkdl.NewMetrics()))
				case afterDelete:
					extract(fwkdl.EventDelete, live)
					write()
					extract(fwkdl.EventAddOrUpdate, fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: id}, fwkdl.NewMetrics()))
				case afterReturn:
					extract(fwkdl.EventDelete, live)
					extract(fwkdl.EventAddOrUpdate, fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: id}, fwkdl.NewMetrics()))
					write()
				case beforeProduce:
					write()
					extract(fwkdl.EventAddOrUpdate, fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: id}, fwkdl.NewMetrics()))
				}
				// The endpoint is registered, so a cleanup tick keeps whatever it holds.
				f.p.removeInactivePods(ctx, nil)

				matched, _ := f.nextTurn(t)
				if tm.when == noDelete {
					want := fullPromptBlocks
					if w.name != "prerequest" {
						want = nextTurnBlocks()
					}
					require.Equal(t, want, matched, "the write was not indexed")
					if f.p.syncerActive() {
						require.NotEmpty(t, f.p.recent.snapshot(id.String()))
					}
					return
				}
				require.False(t, slices.Contains(f.p.indexerInst.Pods(), ServerID(id)), "returning endpoint is in the index")
				if f.p.syncerActive() {
					require.Empty(t, f.p.recent.snapshot(id.String()), "returning endpoint has prompts in the recent window")
				}
				require.Zero(t, matched, "returning endpoint matches blocks it does not hold")
			})
		}
	}
}

// A routine AddOrUpdate for the same Endpoint object between scheduling and the
// write keeps its registration epoch, so the write is still indexed.
func TestWriteAfterRoutineUpdateIsIndexed(t *testing.T) {
	ctx := context.Background()
	f := newContinuationFixtureWithParams(t, estimateTokenProducer, defaultLRUCapacityPerServer, `{}`, testHandle())
	id := f.decode.GetMetadata().ID
	live := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: id}, fwkdl.NewMetrics())
	require.NoError(t, f.p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: live}))

	req := completionsRequest(contPrompt)
	require.NoError(t, f.p.Produce(ctx, req, []fwksched.Endpoint{f.decode}))
	require.NoError(t, f.p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: live}))
	result := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"decode": {TargetEndpoints: []fwksched.Endpoint{f.decode}},
		},
	}
	require.NoError(t, f.p.PreRequest(ctx, req, result))
	f.p.wg.Wait()

	matched, _ := f.nextTurn(t)
	require.Positive(t, matched, "the write was not indexed")
}

// An endpoint replaced by a new Endpoint object through a direct AddOrUpdate,
// with no delete in between, gets a new registration epoch, so a write for a
// request scheduled on the previous object is not indexed.
func TestLateWriteAfterReplacementDoesNotIndexNewEndpoint(t *testing.T) {
	writers := []struct {
		name   string
		params string
		handle func() plugin.Handle
	}{
		{"prerequest", `{}`, testHandle},
		{"continuation", `{"indexCompletions":true}`, testHandle},
		{"synced", `{"indexCompletions":true}`, testHandleWithSyncer},
	}
	for _, w := range writers {
		t.Run(w.name, func(t *testing.T) {
			ctx := context.Background()
			f := newContinuationFixtureWithParams(t, estimateTokenProducer, defaultLRUCapacityPerServer, w.params, w.handle())
			id := f.decode.GetMetadata().ID
			extract := func(ep fwkdl.Endpoint) {
				require.NoError(t, f.p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
			}
			extract(fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: id}, fwkdl.NewMetrics()))

			req := completionsRequest(contPrompt)
			result := &fwksched.SchedulingResult{
				PrimaryProfileName: "decode",
				ProfileResults: map[string]*fwksched.ProfileRunResult{
					"decode": {TargetEndpoints: []fwksched.Endpoint{f.decode}},
				},
			}
			// The request is scheduled on the endpoint.
			require.NoError(t, f.p.Produce(ctx, req, []fwksched.Endpoint{f.decode}))
			preRequest := func() {
				require.NoError(t, f.p.PreRequest(ctx, req, result))
				f.p.wg.Wait()
			}
			respond := func() {
				f.endStream(t, req, &fwkrh.Completion{Text: contCompletion, FinishReason: "stop"}, fwkrh.TerminationCauseNatural)
			}
			if w.name == "continuation" {
				preRequest()
			}
			// The endpoint is replaced by a new object without a delete.
			extract(fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: id}, fwkdl.NewMetrics()))
			switch w.name {
			case "prerequest":
				preRequest()
			case "continuation":
				respond()
			default:
				preRequest()
				respond()
			}

			matched, _ := f.nextTurn(t)
			if w.name == "continuation" {
				// The prompt was indexed before the replacement; the continuation was not.
				require.Equal(t, fullPromptBlocks, matched, "continuation indexed on the replacement")
			} else {
				require.Zero(t, matched, "replacement matches blocks it does not hold")
			}
			if f.p.syncerActive() {
				require.Empty(t, f.p.recent.snapshot(id.String()), "replacement has prompts in the recent window")
			}
		})
	}
}

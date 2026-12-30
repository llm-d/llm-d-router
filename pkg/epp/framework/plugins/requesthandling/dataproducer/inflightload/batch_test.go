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

package inflightload

import (
	"bytes"
	"context"
	"encoding/json"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/tokenload"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
)

func TestBatchPrefillLoadRanking(t *testing.T) {
	ctx := t.Context()
	producer := newTestProducer(t)
	producer.addEstimatedOutputTokens = false
	a := newEventEndpoint("batch", bylabel.RolePrefillDecode, prefillAddress)
	b := newEventEndpoint("other", bylabel.RolePrefillDecode, decodeAddress)
	eps := []fwksched.Endpoint{a, b}
	for _, ep := range []*stubSchedulingEndpoint{a, b} {
		require.NoError(t, producer.Extract(ctx, datalayer.EndpointEvent{Endpoint: ep, Type: datalayer.EventAddOrUpdate}))
	}
	config, err := json.Marshal(tokenload.Config{InFlightLoadProducerName: producer.TypedName().Name})
	require.NoError(t, err)
	plugin, err := tokenload.TokenLoadScorerFactory("score", json.NewDecoder(bytes.NewReader(config)), nil)
	require.NoError(t, err)
	scorer := plugin.(*tokenload.TokenLoadScorer)
	batch := newStampedRequest("batch", seq(0, 64), seq(700, 32768))
	batch.Body.Stream = true
	other := newStampedRequest("other", seq(1200, 8192))
	for i, req := range []*fwksched.InferenceRequest{batch, other} {
		req.SchedulingResult = &fwksched.SchedulingResult{PrimaryProfileName: "default", ProfileResults: map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: eps[i : i+1]}}}
		require.NoError(t, producer.PreRequest(ctx, req, req.SchedulingResult))
	}
	next := newStampedRequest("next", seq(50, 1024))
	require.NoError(t, producer.Produce(ctx, next, eps))
	scores := scorer.Score(ctx, next, eps)
	require.Greater(t, scores[b], scores[a])
	batch.Body = batch.Body.ResponsePhaseView()
	producer.ResponseBody(ctx, batch, &fwkrh.Response{StartOfStream: true}, nil)
	scores = scorer.Score(ctx, next, eps)
	require.Greater(t, scores[b], scores[a], "only the short prompt has started")
	require.Equal(t, int64(32832), producer.GetTokens(fullEndpointName("batch")))
	producer.ResponseBody(ctx, batch, &fwkrh.Response{BatchPrefill: fwkrh.BatchPrefillDone}, nil)
	scores = scorer.Score(ctx, next, eps)
	require.Greater(t, scores[a], scores[b])
	require.Zero(t, producer.pendingTracker.get(fullEndpointName("batch")))
	require.Equal(t, int64(1), producer.requestTracker.get(fullEndpointName("batch")))
	producer.ResponseBody(ctx, batch, &fwkrh.Response{EndOfStream: true, BatchPrefill: fwkrh.BatchPrefillReported}, nil)
	producer.ResponseBody(ctx, other, &fwkrh.Response{EndOfStream: true}, nil)
}

func TestBatchPrefillGeneratedBlock(t *testing.T) {
	ctx := t.Context()
	p := newKVEventsProducer(t, "batch-generated")
	first, second := seq(0, 64), seq(500, 128)
	req := newStampedRequest("batch-generated", first, second)
	req.SchedulingResult = pdResult(newEventEndpoint("p", bylabel.RolePrefill, prefillAddress), newEventEndpoint("d", bylabel.RoleDecode, decodeAddress))
	require.NoError(t, p.PreRequest(ctx, req, req.SchedulingResult))
	source := kvevents.EventSource{Endpoint: decodeSource}
	for _, block := range [][]uint32{first, seq(900, 64)} {
		require.NoError(t, p.ProcessEvents(ctx, source, storeBatch(req.RequestID, block)))
		require.Equal(t, int64(192), p.GetTokens(fullEndpointName("p")))
	}
	require.NoError(t, p.ProcessEvents(ctx, source, storeBatch(req.RequestID, second)))
	require.Equal(t, int64(192), p.GetTokens(fullEndpointName("p")))
	p.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true, EndOfStream: true}, nil)
	require.Zero(t, p.GetTokens(fullEndpointName("p")))
}

func TestBatchPrefillStreamingKV(t *testing.T) {
	ctx := t.Context()
	p := newKVEventsProducer(t, "batch-stream")
	p.addEstimatedOutputTokens = true
	first := seq(0, 64)
	req := newStampedRequest("batch-stream", first, first)
	req.Body.Stream = true
	req.SchedulingResult = pdResult(newEventEndpoint("p", bylabel.RolePrefill, prefillAddress), newEventEndpoint("d", bylabel.RoleDecode, decodeAddress))
	pid, did := fullEndpointName("p"), fullEndpointName("d")
	p.completionTracker.add(pid)
	p.completionTracker.add(did)
	require.NoError(t, p.PreRequest(ctx, req, req.SchedulingResult))
	require.NoError(t, p.ProcessEvents(ctx, kvevents.EventSource{Endpoint: decodeSource}, storeBatch(req.RequestID, first)))
	p.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true, BatchPrefill: fwkrh.BatchPrefillPending}, nil)
	require.Equal(t, int64(128), p.GetTokens(pid))
	require.Zero(t, p.completionTracker.rate(pid, time.Now()))
	require.Empty(t, p.watch.byRequest)
	p.ResponseBody(ctx, req, &fwkrh.Response{BatchPrefill: fwkrh.BatchPrefillDone}, nil)
	require.Zero(t, p.GetTokens(pid))
	require.Zero(t, p.requestTracker.get(pid))
	require.Positive(t, p.GetTokens(did))
	p.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true, BatchPrefill: fwkrh.BatchPrefillReported}, nil)
	require.Zero(t, p.GetTokens(did))
	require.InDelta(t, 1.0/completionFallbackWindowSeconds, p.completionTracker.rate(pid, time.Now()), 1e-9)
}

func TestBatchPrefillTermination(t *testing.T) {
	for _, tc := range []struct {
		name  string
		cause fwkrh.TerminationCause
	}{
		{"client_disconnect", fwkrh.TerminationCauseClientDisconnect},
		{"error", fwkrh.TerminationCauseError},
		{"evicted", fwkrh.TerminationCauseEvicted},
		{"natural", fwkrh.TerminationCauseNatural},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := newTestProducer(t)
			p.addEstimatedOutputTokens = false
			ctx := t.Context()
			req := newStampedRequest("batch", seq(0, 64), seq(500, 200))
			req.Body.Stream = true
			req.SchedulingResult = makeSchedulingResult("batch")
			id := fullEndpointName("batch")
			require.NoError(t, p.PreRequest(ctx, req, req.SchedulingResult))
			p.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true, BatchPrefill: fwkrh.BatchPrefillPending}, nil)
			require.Positive(t, p.GetTokens(id))
			for range 2 {
				p.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true, TerminationCause: tc.cause}, nil)
				require.Zero(t, p.GetTokens(id))
				require.Zero(t, p.requestTracker.get(id))
				require.Zero(t, p.pendingTracker.get(id))
			}
		})
	}
}

func TestBatchPrefillSharedTail(t *testing.T) {
	p := newKVEventsProducer(t, "batch-shared-tail")
	first := seq(0, 64)
	second := append(seq(1200, 32768), first...)
	req := newStampedRequest("tail", first, second)
	req.SchedulingResult = pdResult(newEventEndpoint("p", bylabel.RolePrefill, prefillAddress), newEventEndpoint("d", bylabel.RoleDecode, decodeAddress))
	require.NoError(t, p.PreRequest(t.Context(), req, req.SchedulingResult))
	before := p.GetTokens(fullEndpointName("p"))
	require.Equal(t, int64(32896), before)
	for range 2 {
		require.NoError(t, p.ProcessEvents(t.Context(), kvevents.EventSource{Endpoint: decodeSource}, storeBatch(req.RequestID, first)))
		require.Equal(t, before, p.GetTokens(fullEndpointName("p")), "only the short input was stored")
	}
	p.ResponseBody(t.Context(), req, &fwkrh.Response{StartOfStream: true, EndOfStream: true}, nil)
	require.Zero(t, p.GetTokens(fullEndpointName("p")))
	require.Empty(t, p.watch.byRequest)
}

func TestBatchPrefillEchoStalled(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		p := newTestProducerWithFastJanitor(t)
		p.addEstimatedOutputTokens = false
		req := newStampedRequest("stalled", seq(0, 64), seq(900, 64))
		req.Body.Stream = true
		result, err := openai.NewOpenAIParser().ParseRequest(t.Context(), []byte(`{"prompt":["a","b"],"echo":true,"stream":true}`), map[string]string{":path": "/v1/completions"})
		require.NoError(t, err)
		req.SchedulingResult = makeSchedulingResult("stalled")
		require.NoError(t, p.PreRequest(t.Context(), req, req.SchedulingResult))
		require.NotNil(t, result.ObserveBatchPrefill)
		complete := result.ObserveBatchPrefill([]byte("data: {\"choices\":[{\"index\":0,\"text\":\"a\"},{\"index\":1,\"text\":\"b\"}]}\n\n"))
		require.False(t, complete)
		p.ResponseBody(t.Context(), req, &fwkrh.Response{StartOfStream: true, BatchPrefill: fwkrh.BatchPrefillPending}, nil)
		require.Equal(t, int64(128), p.GetTokens(fullEndpointName("stalled")))
		time.Sleep(150 * time.Millisecond)
		synctest.Wait()
		require.Zero(t, p.GetTokens(fullEndpointName("stalled")), "stalled stream with an open context")
	})
}

func TestBatchPrefillNoObserver(t *testing.T) {
	p := newTestProducer(t)
	req := newStampedRequest("no-observer", seq(0, 64), seq(900, 64))
	req.Body.Stream = true
	req.SchedulingResult = pdResult(newEventEndpoint("p", bylabel.RolePrefill, prefillAddress), newEventEndpoint("d", bylabel.RoleDecode, decodeAddress))
	pid := fullEndpointName("p")
	p.completionTracker.add(pid)
	require.NoError(t, p.PreRequest(t.Context(), req, req.SchedulingResult))
	p.ResponseBody(t.Context(), req, &fwkrh.Response{StartOfStream: true}, nil)
	require.Positive(t, p.GetTokens(pid))
	require.Zero(t, p.completionTracker.rate(pid, time.Now()))
	p.ResponseBody(t.Context(), req, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, nil)
	require.InDelta(t, 1.0/completionFallbackWindowSeconds, p.completionTracker.rate(pid, time.Now()), 1e-9)
	require.Zero(t, p.GetTokens(pid))
}

func TestBatchPrefillNoObserverAfterExpiry(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		p := newTestProducerWithFastJanitor(t)
		req := newStampedRequest("after-timeout", seq(0, 64), seq(900, 64))
		req.Body.Stream = true
		req.SchedulingResult = pdResult(newEventEndpoint("p", bylabel.RolePrefill, prefillAddress), newEventEndpoint("d", bylabel.RoleDecode, decodeAddress))
		pid, did := fullEndpointName("p"), fullEndpointName("d")
		p.completionTracker.add(pid)
		p.completionTracker.add(did)
		require.NoError(t, p.PreRequest(t.Context(), req, req.SchedulingResult))
		p.ResponseBody(t.Context(), req, &fwkrh.Response{StartOfStream: true}, nil)
		require.Positive(t, p.GetTokens(pid))
		time.Sleep(150 * time.Millisecond)
		synctest.Wait()
		require.Zero(t, p.GetTokens(pid))
		p.ResponseBody(t.Context(), req, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, nil)
		require.Positive(t, p.completionTracker.rate(did, time.Now()))
		require.InDelta(t, 1.0/completionFallbackWindowSeconds, p.completionTracker.rate(pid, time.Now()), 1e-9)
	})
}

func TestBatchPrefillInteriorBlock(t *testing.T) {
	p := newKVEventsProducer(t, "batch-interior")
	shared := seq(90000, 64)
	first := append(append([]uint32{}, shared...), seq(95000, 64)...)
	second := append(seq(1, 32768), shared...)
	req := newStampedRequest("interior", first, second)
	req.SchedulingResult = pdResult(newEventEndpoint("p", bylabel.RolePrefill, prefillAddress), newEventEndpoint("d", bylabel.RoleDecode, decodeAddress))
	require.NoError(t, p.PreRequest(t.Context(), req, req.SchedulingResult))
	pid := fullEndpointName("p")
	before := p.GetTokens(pid)
	require.Positive(t, before)
	for _, tokens := range [][]uint32{first[:64], first[64:]} {
		require.NoError(t, p.ProcessEvents(t.Context(), kvevents.EventSource{Endpoint: decodeSource}, storeBatch(req.RequestID, tokens)))
	}
	require.Equal(t, before, p.GetTokens(pid), "only the short input emitted its blocks")
	p.ResponseBody(t.Context(), req, &fwkrh.Response{StartOfStream: true, EndOfStream: true}, nil)
	require.Zero(t, p.GetTokens(pid))
}

func TestBatchPrefillLiveness(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		p := newTestProducerWithFastJanitor(t)
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		req := newStampedRequest("live", seq(0, 64), seq(500, 200))
		req.Body.Stream = true
		req.SchedulingResult = makeSchedulingResult("live")
		id := fullEndpointName("live")
		require.NoError(t, p.PreRequest(ctx, req, req.SchedulingResult))
		time.Sleep(150 * time.Millisecond)
		synctest.Wait()
		require.Equal(t, int64(1), p.requestTracker.get(id), "live before the first frame")
		for i := range 6 {
			p.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: i == 0, BatchPrefill: fwkrh.BatchPrefillPending}, nil)
			time.Sleep(25 * time.Millisecond)
			synctest.Wait()
			require.Equal(t, int64(1), p.requestTracker.get(id), "active while waiting for the second prompt")
		}
		p.ResponseBody(ctx, req, &fwkrh.Response{BatchPrefill: fwkrh.BatchPrefillDone}, nil)
		require.Equal(t, int64(1), p.requestTracker.get(id))
		time.Sleep(150 * time.Millisecond)
		synctest.Wait()
		require.Zero(t, p.requestTracker.get(id))
	})
}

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
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/p2psource"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/prefixcacheaffinity"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/single"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/capture"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

type concurrentAdmissionController struct{}

func (concurrentAdmissionController) Admit(context.Context, *RequestContext, int) error {
	return nil
}

type concurrentIOProducer struct {
	name          string
	key           fwkplugin.DataKey
	delay         time.Duration
	inFlight      atomic.Int32
	maxConcurrent atomic.Int32
}

func (p *concurrentIOProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "mock-io-producer", Name: p.name}
}

func (p *concurrentIOProducer) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{p.key: 0}
}

func (p *concurrentIOProducer) ProduceTimeout() time.Duration {
	return 5 * time.Second
}

func (p *concurrentIOProducer) Produce(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) error {
	cur := p.inFlight.Add(1)
	for {
		prev := p.maxConcurrent.Load()
		if cur <= prev || p.maxConcurrent.CompareAndSwap(prev, cur) {
			break
		}
	}
	time.Sleep(p.delay)
	p.inFlight.Add(-1)
	for _, ep := range endpoints {
		ep.Put(p.key, mockProducedDataType{value: 1})
	}
	return nil
}

// nonOptedInRPCProducer implements DataProducer and PreRequest without
// TimeoutAwareProducer or SerializedSchedulingProducer (matching sidecar-RPC
// producers such as predicted-latency-producer).
type nonOptedInRPCProducer struct {
	name          string
	key           fwkplugin.DataKey
	delay         time.Duration
	inFlight      atomic.Int32
	maxConcurrent atomic.Int32
}

func (p *nonOptedInRPCProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "mock-rpc-prereq-producer", Name: p.name}
}

func (p *nonOptedInRPCProducer) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{p.key: 0}
}

func (p *nonOptedInRPCProducer) Produce(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) error {
	cur := p.inFlight.Add(1)
	for {
		prev := p.maxConcurrent.Load()
		if cur <= prev || p.maxConcurrent.CompareAndSwap(prev, cur) {
			break
		}
	}
	time.Sleep(p.delay)
	p.inFlight.Add(-1)
	for _, ep := range endpoints {
		ep.Put(p.key, mockProducedDataType{value: 1})
	}
	return nil
}

func (p *nonOptedInRPCProducer) PreRequest(_ context.Context, _ *fwksched.InferenceRequest, _ *fwksched.SchedulingResult) error {
	return nil
}

type statefulLoadProducer struct {
	name         string
	reqKey       fwkplugin.DataKey
	key          fwkplugin.DataKey
	mu           sync.Mutex
	counts       map[string]int
	onPreRequest func()
}

func (p *statefulLoadProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "mock-stateful-load", Name: p.name}
}

func (p *statefulLoadProducer) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{p.key: 0}
}

func (p *statefulLoadProducer) Consumes() fwkplugin.DataDependencies {
	if p.reqKey.String() == "" {
		return fwkplugin.DataDependencies{}
	}
	return fwkplugin.DataDependencies{Required: map[fwkplugin.DataKey]any{p.reqKey: 0}}
}

func (p *statefulLoadProducer) Produce(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, ep := range endpoints {
		id := ep.GetMetadata().ID.String()
		ep.Put(p.key, mockProducedDataType{value: p.counts[id]})
	}
	return nil
}

func (p *statefulLoadProducer) PreRequest(_ context.Context, _ *fwksched.InferenceRequest, result *fwksched.SchedulingResult) error {
	target := result.ProfileResults[result.PrimaryProfileName].TargetEndpoints[0]
	id := target.GetMetadata().ID.String()
	p.mu.Lock()
	p.counts[id]++
	p.mu.Unlock()
	if p.onPreRequest != nil {
		p.onPreRequest()
	}
	return nil
}

type timeoutAwareSerializedProducer struct {
	*concurrentIOProducer
}

type leastLoadedScheduler struct {
	key fwkplugin.DataKey
}

func (s *leastLoadedScheduler) Schedule(_ context.Context, _ *fwksched.InferenceRequest, candidates []fwksched.Endpoint) (*fwksched.SchedulingResult, error) {
	best := candidates[0]
	bestLoad := int(^uint(0) >> 1)
	for _, ep := range candidates {
		raw, ok := ep.Get(s.key)
		load := 0
		if ok {
			load = raw.(mockProducedDataType).value
		}
		if load < bestLoad {
			bestLoad = load
			best = ep
		}
	}
	return &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{best}},
		},
	}, nil
}

func TestDirector_ConcurrentTurn0BurstDoesNotHerdAndKeepsIOConcurrent(t *testing.T) {
	ioKey := fwkplugin.NewDataKey("tokens", "mock-io-producer")
	loadKey := fwkplugin.NewDataKey("load", "mock-stateful-load")

	ioProd := &concurrentIOProducer{name: "io", key: ioKey, delay: 5 * time.Millisecond}
	loadProd := &statefulLoadProducer{
		name:   "load",
		reqKey: ioKey,
		key:    loadKey,
		counts: make(map[string]int),
	}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{ioProd, loadProd})

	pods := make([]fwkdl.Endpoint, 4)
	for i := range pods {
		pods[i] = fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:      types.NamespacedName{Name: fmt.Sprintf("pod-%d", i), Namespace: "default"},
			Address: fmt.Sprintf("10.0.0.%d", i+1),
			Port:    "8000",
		}, &fwkdl.Metrics{})
	}
	ds := &mockDatastore{pods: pods}
	cfg := NewConfig().
		WithDataProducerPlugins(ioProd, loadProd).
		WithPreRequestPlugins(loadProd).
		WithSerializeSchedulingProducers([]string{"load"})
	dir := NewDirectorWithConfig(ds, &leastLoadedScheduler{key: loadKey}, concurrentAdmissionController{}, NewDatastoreEndpointCandidates(ds), cfg, "test-pool")

	const totalRequests = 100
	start := make(chan struct{})
	var wg sync.WaitGroup
	errs := make(chan error, totalRequests)

	for i := range totalRequests {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			reqCtx, request := requestHandlingTestRequest(t, fmt.Sprintf("burst-%d", idx))
			parseResult, err := reqCtx.Parser.ParseRequest(context.Background(), request.RawBody, request.Headers)
			if err != nil {
				errs <- err
				return
			}
			<-start
			_, err = dir.HandleRequest(context.Background(), reqCtx, parseResult.Body)
			if err != nil {
				errs <- err
			}
		}(i)
	}

	close(start)
	wg.Wait()
	close(errs)
	for err := range errs {
		require.NoError(t, err)
	}

	assert.Greater(t, int(ioProd.maxConcurrent.Load()), 4, "TimeoutAwareProducer should execute concurrently outside scheduleMu")

	loadProd.mu.Lock()
	defer loadProd.mu.Unlock()
	for i := range pods {
		id := pods[i].GetMetadata().ID.String()
		assert.Equal(t, 25, loadProd.counts[id], "endpoint %s should receive exact 1/4 share of burst", id)
	}
}

// A DataProducer + PreRequest plugin that does not opt into
// SerializedSchedulingProducer (for example, a sidecar RPC producer) must run
// concurrently outside scheduleMu.
func TestDirector_NonOptedInPreRequestProducerRunsConcurrently(t *testing.T) {
	rpcKey := fwkplugin.NewDataKey("rpc", "mock-rpc-prereq-producer")
	rpcProd := &nonOptedInRPCProducer{name: "rpc", key: rpcKey, delay: 10 * time.Millisecond}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{rpcProd})

	pods := []fwkdl.Endpoint{
		fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:      types.NamespacedName{Name: "pod-0", Namespace: "default"},
			Address: "10.0.0.1",
			Port:    "8000",
		}, &fwkdl.Metrics{}),
	}
	ds := &mockDatastore{pods: pods}
	cfg := NewConfig().
		WithDataProducerPlugins(rpcProd).
		WithPreRequestPlugins(rpcProd)
	dir := NewDirectorWithConfig(ds, &leastLoadedScheduler{key: rpcKey}, concurrentAdmissionController{}, NewDatastoreEndpointCandidates(ds), cfg, "test-pool")

	const totalRequests = 24
	start := make(chan struct{})
	var wg sync.WaitGroup
	errs := make(chan error, totalRequests)

	for i := range totalRequests {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			reqCtx, request := requestHandlingTestRequest(t, fmt.Sprintf("rpc-%d", idx))
			parseResult, err := reqCtx.Parser.ParseRequest(context.Background(), request.RawBody, request.Headers)
			if err != nil {
				errs <- err
				return
			}
			<-start
			_, err = dir.HandleRequest(context.Background(), reqCtx, parseResult.Body)
			if err != nil {
				errs <- err
			}
		}(i)
	}

	close(start)
	wg.Wait()
	close(errs)
	for err := range errs {
		require.NoError(t, err)
	}

	assert.Greater(t, int(rpcProd.maxConcurrent.Load()), 4, "non-opted-in DataProducer+PreRequest must not be serialized by scheduleMu")
}

type dependentNonOptedInProducer struct {
	name   string
	key    fwkplugin.DataKey
	reqKey fwkplugin.DataKey
	optKey fwkplugin.DataKey
}

func (p *dependentNonOptedInProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "mock-dependent-producer", Name: p.name}
}

func (p *dependentNonOptedInProducer) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{p.key: 0}
}

func (p *dependentNonOptedInProducer) Consumes() fwkplugin.DataDependencies {
	deps := fwkplugin.DataDependencies{}
	if p.reqKey.String() != "" {
		deps.Required = map[fwkplugin.DataKey]any{p.reqKey: 0}
	}
	if p.optKey.String() != "" {
		deps.Optional = map[fwkplugin.DataKey]any{p.optKey: 0}
	}
	return deps
}

func (p *dependentNonOptedInProducer) Produce(_ context.Context, _ *fwksched.InferenceRequest, _ []fwksched.Endpoint) error {
	return nil
}

func TestSplitSchedulingProducers(t *testing.T) {
	ioKey := fwkplugin.NewDataKey("io", "test")
	aKey := fwkplugin.NewDataKey("a", "test")
	bKey := fwkplugin.NewDataKey("b", "test")
	cKey := fwkplugin.NewDataKey("c", "test")

	ioProd := &concurrentIOProducer{name: "io", key: ioKey}
	rpcProd := &nonOptedInRPCProducer{name: "rpc", key: fwkplugin.NewDataKey("rpc", "test")}
	optInA := &statefulLoadProducer{name: "a", key: aKey}
	optInB := &statefulLoadProducer{name: "b", key: bKey}
	optInBDependsA := &statefulLoadProducer{name: "b-dep-a", reqKey: aKey, key: bKey}
	optOut := &statefulLoadProducer{name: "off", key: fwkplugin.NewDataKey("off", "test")}
	timeoutOptIn := &timeoutAwareSerializedProducer{concurrentIOProducer: ioProd}
	depReqA := &dependentNonOptedInProducer{name: "dep-req-a", key: cKey, reqKey: aKey}
	depOptA := &dependentNonOptedInProducer{name: "dep-opt-a", key: cKey, optKey: aKey}
	depReqB := &dependentNonOptedInProducer{name: "dep-req-b", key: cKey, reqKey: bKey}

	names := func(ps []fwkrh.DataProducer) []string {
		out := make([]string, len(ps))
		for i, p := range ps {
			out[i] = p.TypedName().Name
		}
		return out
	}

	for _, tc := range []struct {
		name           string
		plugins        []fwkrh.DataProducer
		serializeNames []string
		wantUnlocked   []string
		wantLocked     []string
		wantDemoted    int
	}{
		{name: "empty", plugins: nil, serializeNames: []string{"a"}, wantUnlocked: []string{}, wantLocked: []string{}},
		{name: "empty serializeNames", plugins: []fwkrh.DataProducer{ioProd, optInA}, serializeNames: nil, wantUnlocked: []string{"io", "a"}, wantLocked: []string{}},
		{name: "non opted-in PreRequest stays unlocked", plugins: []fwkrh.DataProducer{ioProd, rpcProd}, serializeNames: []string{"a"}, wantUnlocked: []string{"io", "rpc"}, wantLocked: []string{}},
		{name: "single trailing opt-in", plugins: []fwkrh.DataProducer{ioProd, optInA}, serializeNames: []string{"a"}, wantUnlocked: []string{"io"}, wantLocked: []string{"a"}},
		{name: "two contiguous trailing opt-ins", plugins: []fwkrh.DataProducer{ioProd, optInA, optInB}, serializeNames: []string{"a", "b"}, wantUnlocked: []string{"io"}, wantLocked: []string{"a", "b"}},
		{name: "independent non opted-in after opt-in does not disable serialization", plugins: []fwkrh.DataProducer{optInA, rpcProd}, serializeNames: []string{"a"}, wantUnlocked: []string{"rpc"}, wantLocked: []string{"a"}},
		{name: "independent opt-out between opt-ins keeps both opt-ins locked in order", plugins: []fwkrh.DataProducer{optInA, optOut, optInB}, serializeNames: []string{"a", "b"}, wantUnlocked: []string{"off"}, wantLocked: []string{"a", "b"}},
		{name: "TimeoutAwareProducer is never locked but does not block independent opt-in", plugins: []fwkrh.DataProducer{optInA, timeoutOptIn}, serializeNames: []string{"a", "io"}, wantUnlocked: []string{"io"}, wantLocked: []string{"a"}},
		{name: "downstream required consumer demotes opt-in producer", plugins: []fwkrh.DataProducer{ioProd, optInA, depReqA}, serializeNames: []string{"a"}, wantUnlocked: []string{"io", "a", "dep-req-a"}, wantLocked: []string{}, wantDemoted: 1},
		{name: "downstream optional consumer demotes opt-in producer", plugins: []fwkrh.DataProducer{ioProd, optInA, depOptA}, serializeNames: []string{"a"}, wantUnlocked: []string{"io", "a", "dep-opt-a"}, wantLocked: []string{}, wantDemoted: 1},
		{name: "transitive downstream consumer demotes upstream opt-in chain", plugins: []fwkrh.DataProducer{optInA, optInBDependsA, depReqB}, serializeNames: []string{"a", "b-dep-a"}, wantUnlocked: []string{"a", "b-dep-a", "dep-req-b"}, wantLocked: []string{}, wantDemoted: 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			unlocked, locked, demoted := splitSchedulingProducers(tc.plugins, tc.serializeNames)
			assert.Equal(t, tc.wantUnlocked, names(unlocked))
			assert.Equal(t, tc.wantLocked, names(locked))
			assert.Len(t, demoted, tc.wantDemoted)
		})
	}
}

type slowUnlockedPreRequestProducer struct {
	name          string
	key           fwkplugin.DataKey
	delay         time.Duration
	inFlight      atomic.Int32
	maxConcurrent atomic.Int32
}

func (p *slowUnlockedPreRequestProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "mock-slow-prereq", Name: p.name}
}

func (p *slowUnlockedPreRequestProducer) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{p.key: 0}
}

func (p *slowUnlockedPreRequestProducer) Produce(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) error {
	for _, ep := range endpoints {
		ep.Put(p.key, mockProducedDataType{value: 1})
	}
	return nil
}

func (p *slowUnlockedPreRequestProducer) PreRequest(_ context.Context, _ *fwksched.InferenceRequest, _ *fwksched.SchedulingResult) error {
	cur := p.inFlight.Add(1)
	for {
		prev := p.maxConcurrent.Load()
		if cur <= prev || p.maxConcurrent.CompareAndSwap(prev, cur) {
			break
		}
	}
	time.Sleep(p.delay)
	p.inFlight.Add(-1)
	return nil
}

// When an unlocked DataProducer+PreRequest (such as precise-prefix-cache) runs
// alongside a serialized DataProducer+PreRequest (such as inflight-load), the
// unlocked PreRequest must run concurrently outside scheduleMu while the
// serialized producer still prevents burst herding.
func TestDirector_UnlockedPreRequestRunsOutsideScheduleMu(t *testing.T) {
	prefixKey := fwkplugin.NewDataKey("prefix", "mock-slow-prereq")
	loadKey := fwkplugin.NewDataKey("load", "mock-stateful-load")

	prefixProd := &slowUnlockedPreRequestProducer{name: "prefix", key: prefixKey, delay: 8 * time.Millisecond}
	loadProd := &statefulLoadProducer{
		name:   "load",
		reqKey: prefixKey,
		key:    loadKey,
		counts: make(map[string]int),
	}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{prefixProd, loadProd})

	pods := make([]fwkdl.Endpoint, 4)
	for i := range pods {
		pods[i] = fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:      types.NamespacedName{Name: fmt.Sprintf("pod-%d", i), Namespace: "default"},
			Address: fmt.Sprintf("10.0.0.%d", i+1),
			Port:    "8000",
		}, &fwkdl.Metrics{})
	}
	ds := &mockDatastore{pods: pods}
	cfg := NewConfig().
		WithDataProducerPlugins(prefixProd, loadProd).
		WithPreRequestPlugins(loadProd, prefixProd).
		WithSerializeSchedulingProducers([]string{"load"})
	dir := NewDirectorWithConfig(ds, &leastLoadedScheduler{key: loadKey}, concurrentAdmissionController{}, NewDatastoreEndpointCandidates(ds), cfg, "test-pool")

	const totalRequests = 40
	start := make(chan struct{})
	var wg sync.WaitGroup
	errs := make(chan error, totalRequests)

	for i := range totalRequests {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			reqCtx, request := requestHandlingTestRequest(t, fmt.Sprintf("unlock-%d", idx))
			parseResult, err := reqCtx.Parser.ParseRequest(context.Background(), request.RawBody, request.Headers)
			if err != nil {
				errs <- err
				return
			}
			<-start
			_, err = dir.HandleRequest(context.Background(), reqCtx, parseResult.Body)
			if err != nil {
				errs <- err
			}
		}(i)
	}

	close(start)
	wg.Wait()
	close(errs)
	for err := range errs {
		require.NoError(t, err)
	}

	assert.Greater(t, int(prefixProd.maxConcurrent.Load()), 4, "unlocked PreRequest should run concurrently outside scheduleMu")

	loadProd.mu.Lock()
	defer loadProd.mu.Unlock()
	for i := range pods {
		id := pods[i].GetMetadata().ID.String()
		assert.Equal(t, 10, loadProd.counts[id], "endpoint %s should receive exact 1/4 share of burst", id)
	}
}

type stubTokenProducer struct{}

func (*stubTokenProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "token-producer", Name: "token-producer"}
}

func (*stubTokenProducer) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{tokenproducer.TokenizedPromptDataKey: fwkrequest.TokenizedRequest{}}
}

func (*stubTokenProducer) Produce(_ context.Context, req *fwksched.InferenceRequest, _ []fwksched.Endpoint) error {
	req.PutAttribute(tokenproducer.TokenizedPromptDataKey, fwkrequest.TokenizedRequest{
		Prompts: []fwkrequest.PromptTokens{{TokenIDs: []uint32{1, 2, 3, 4}}},
	})
	return nil
}

type stubPrefixProducer struct{}

func (*stubPrefixProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "approx-prefix-cache-producer", Name: "approx-prefix-cache-producer"}
}

func (*stubPrefixProducer) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{attrprefix.PrefixCacheMatchInfoDataKey: attrprefix.PrefixCacheMatchInfo{}}
}

func (*stubPrefixProducer) Produce(_ context.Context, _ *fwksched.InferenceRequest, _ []fwksched.Endpoint) error {
	return nil
}

type leastInFlightRequestsScheduler struct {
	key fwkplugin.DataKey
}

func (s *leastInFlightRequestsScheduler) Schedule(_ context.Context, _ *fwksched.InferenceRequest, candidates []fwksched.Endpoint) (*fwksched.SchedulingResult, error) {
	best := candidates[0]
	bestReqs := int64(^uint64(0) >> 1)
	for _, ep := range candidates {
		var reqs int64
		if raw, ok := ep.Get(s.key); ok {
			if load, ok := raw.(*attrconcurrency.InFlightLoad); ok && load != nil {
				reqs = load.Requests
			}
		}
		if reqs < bestReqs {
			bestReqs = reqs
			best = ep
		}
	}
	return &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{best}},
		},
	}, nil
}

// Regression test: under ValidateAndOrderDataDependencies + OrderPlugins,
// p2p-source-producer sorts after inflight-load-producer alphabetically, yet
// has no dependency on InFlightLoad. splitSchedulingProducers must keep
// p2p-source-producer unlocked while still serializing inflight-load-producer
// so concurrent bursts do not herd.
func TestDirector_OrderPluginsWithP2PSourcePreservesInFlightSerialization(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	rawCfg, err := json.Marshal(inflightload.Config{})
	require.NoError(t, err)
	loadAny, err := inflightload.InFlightLoadProducerFactory(
		"inflight-load-producer",
		json.NewDecoder(bytes.NewReader(rawCfg)),
		testutils.NewTestHandle(ctx),
	)
	require.NoError(t, err)
	loadProd := loadAny.(*inflightload.InFlightLoadProducer)

	tokProd := &stubTokenProducer{}
	prefixProd := &stubPrefixProducer{}
	p2pProd := p2psource.New("p2p-source-producer", p2psource.Config{})

	allPlugins := []fwkplugin.Plugin{tokProd, prefixProd, loadProd, p2pProd}
	ordered, err := datalayer.ValidateAndOrderDataDependencies(allPlugins)
	require.NoError(t, err)
	datalayer.RegisterScopeSpecs(allPlugins)

	cfg := NewConfig().
		WithDataProducerPlugins(tokProd, prefixProd, loadProd, p2pProd).
		WithPreRequestPlugins(loadProd, p2pProd).
		WithSerializeSchedulingProducers([]string{"inflight-load-producer"})
	cfg.OrderPlugins(ordered)

	// Confirm the production ordering hazard: p2p-source-producer sorts after
	// inflight-load-producer via ascending TypedName tie-break.
	idxLoad := slices.IndexFunc(cfg.dataProducerPlugins, func(p fwkrh.DataProducer) bool {
		return p.TypedName() == loadProd.TypedName()
	})
	idxP2P := slices.IndexFunc(cfg.dataProducerPlugins, func(p fwkrh.DataProducer) bool {
		return p.TypedName() == p2pProd.TypedName()
	})
	require.Greater(t, idxP2P, idxLoad, "p2p-source-producer should sort after inflight-load-producer under OrderPlugins")

	unlocked, locked, demoted := splitSchedulingProducers(cfg.dataProducerPlugins, cfg.SerializeSchedulingProducers())
	require.Empty(t, demoted)
	require.Len(t, locked, 1)
	require.Equal(t, loadProd.TypedName(), locked[0].TypedName())
	require.Len(t, unlocked, 3)

	pods := make([]fwkdl.Endpoint, 4)
	for i := range pods {
		pods[i] = fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:      types.NamespacedName{Name: fmt.Sprintf("pod-%d", i), Namespace: "default"},
			Address: fmt.Sprintf("10.0.0.%d", i+1),
			Port:    "8000",
		}, &fwkdl.Metrics{})
		require.NoError(t, loadProd.Extract(ctx, fwkdl.EndpointEvent{
			Type:     fwkdl.EventAddOrUpdate,
			Endpoint: pods[i],
		}))
	}
	ds := &mockDatastore{pods: pods}
	loadKey := attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName("inflight-load-producer")
	dir := NewDirectorWithConfig(ds, &leastInFlightRequestsScheduler{key: loadKey}, concurrentAdmissionController{}, NewDatastoreEndpointCandidates(ds), cfg, "test-pool")

	const totalRequests = 100
	start := make(chan struct{})
	var wg sync.WaitGroup
	errs := make(chan error, totalRequests)
	var countsMu sync.Mutex
	counts := make(map[string]int, len(pods))

	for i := range totalRequests {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			reqCtx, request := requestHandlingTestRequest(t, fmt.Sprintf("p2p-burst-%d", idx))
			parseResult, err := reqCtx.Parser.ParseRequest(ctx, request.RawBody, request.Headers)
			if err != nil {
				errs <- err
				return
			}
			<-start
			outCtx, err := dir.HandleRequest(ctx, reqCtx, parseResult.Body)
			if err != nil {
				errs <- err
				return
			}
			target := outCtx.SchedulingRequest.SchedulingResult.ProfileResults["default"].TargetEndpoints[0]
			countsMu.Lock()
			counts[target.GetMetadata().ID.String()]++
			countsMu.Unlock()
		}(i)
	}

	close(start)
	wg.Wait()
	close(errs)
	for err := range errs {
		require.NoError(t, err)
	}

	for i := range pods {
		id := pods[i].GetMetadata().ID.String()
		assert.Equal(t, 25, counts[id], "endpoint %s should receive exact 1/4 share even with p2p-source-producer configured", id)
	}
}

type orderedPreRequestHook struct {
	name string
	fn   func(req *fwksched.InferenceRequest)
}

func (h *orderedPreRequestHook) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "mock-ordered-prereq", Name: h.name}
}

func (h *orderedPreRequestHook) PreRequest(_ context.Context, req *fwksched.InferenceRequest, _ *fwksched.SchedulingResult) error {
	if h.fn != nil {
		h.fn(req)
	}
	return nil
}

type reservationTrackingAdmissionController struct {
	mu           sync.Mutex
	active       map[string]struct{}
	releaseCount int
	onRelease    func(requestID string)
}

func (a *reservationTrackingAdmissionController) Admit(_ context.Context, reqCtx *RequestContext, _ int) error {
	a.mu.Lock()
	a.active[reqCtx.Request.ID] = struct{}{}
	a.mu.Unlock()
	return nil
}

func (a *reservationTrackingAdmissionController) ReleaseDispatchReservation(requestID string) {
	a.mu.Lock()
	delete(a.active, requestID)
	a.releaseCount++
	a.mu.Unlock()
	if a.onRelease != nil {
		a.onRelease(requestID)
	}
}

func (a *reservationTrackingAdmissionController) activeCount() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return len(a.active)
}

// Regression test: when lockedPre runs inside scheduleMu, the flow-control
// dispatch reservation must be released inside scheduleMu right after lockedPre
// (before unlockedPre runs and before the next request enters scheduleMu), so
// concurrency detectors never double-count in-flight load and reservations.
func TestDirector_SerializedDispatchReservationReleasedBeforeUnlockedPreAndNextRequest(t *testing.T) {
	loadKey := fwkplugin.NewDataKey("load", "mock-stateful-load")
	var (
		mu     sync.Mutex
		events []string
	)

	loadProd := &statefulLoadProducer{
		name:   "load",
		key:    loadKey,
		counts: make(map[string]int),
	}

	inUnlockedPre := make(chan struct{})
	releaseUnlockedPre := make(chan struct{})
	unlockedHook := &orderedPreRequestHook{
		name: "unlocked-prereq",
		fn: func(req *fwksched.InferenceRequest) {
			mu.Lock()
			events = append(events, "unlockedPre:"+req.RequestID)
			mu.Unlock()
			if req.RequestID == "req-1" {
				close(inUnlockedPre)
				<-releaseUnlockedPre
			}
		},
	}

	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{loadProd})

	pods := []fwkdl.Endpoint{
		fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:      types.NamespacedName{Name: "pod-0", Namespace: "default"},
			Address: "10.0.0.1",
			Port:    "8000",
		}, &fwkdl.Metrics{}),
	}
	ds := &mockDatastore{pods: pods}
	cfg := NewConfig().
		WithDataProducerPlugins(loadProd).
		WithPreRequestPlugins(loadProd, unlockedHook).
		WithSerializeSchedulingProducers([]string{"load"})

	ac := &reservationTrackingAdmissionController{
		active: make(map[string]struct{}),
		onRelease: func(requestID string) {
			mu.Lock()
			events = append(events, "release:"+requestID)
			mu.Unlock()
		},
	}

	// Verify inside Schedule for req-2 (while req-1 is still paused inside
	// unlockedPre) that req-1's reservation was already released and only
	// req-2's reservation is active alongside req-1's committed load.
	var req2ObservedActive int
	var req2ObservedLoad int
	baseSched := &leastLoadedScheduler{key: loadKey}
	sched := &callbackScheduler{
		inner: baseSched,
		onSchedule: func(req *fwksched.InferenceRequest, candidates []fwksched.Endpoint) {
			if req.RequestID == "req-2" {
				req2ObservedActive = ac.activeCount()
				if raw, ok := candidates[0].Get(loadKey); ok {
					req2ObservedLoad = raw.(mockProducedDataType).value
				}
			}
		},
	}
	dir := NewDirectorWithConfig(ds, sched, ac, NewDatastoreEndpointCandidates(ds), cfg, "test-pool")

	reqCtx1, request1 := requestHandlingTestRequest(t, "req-1")
	parseResult1, err := reqCtx1.Parser.ParseRequest(context.Background(), request1.RawBody, request1.Headers)
	require.NoError(t, err)
	errCh := make(chan error, 1)
	go func() {
		_, err := dir.HandleRequest(context.Background(), reqCtx1, parseResult1.Body)
		errCh <- err
	}()

	// Wait until req-1 has exited scheduleMu and entered unlockedPre.
	<-inUnlockedPre

	// Dispatch req-2 while req-1 is still in unlockedPre.
	reqCtx2, request2 := requestHandlingTestRequest(t, "req-2")
	parseResult2, err := reqCtx2.Parser.ParseRequest(context.Background(), request2.RawBody, request2.Headers)
	require.NoError(t, err)
	_, err = dir.HandleRequest(context.Background(), reqCtx2, parseResult2.Body)
	require.NoError(t, err)

	close(releaseUnlockedPre)
	require.NoError(t, <-errCh)

	assert.Equal(t, 1, req2ObservedLoad, "req-2 must observe req-1's committed in-flight load")
	assert.Equal(t, 1, req2ObservedActive, "req-1's dispatch reservation must be released before req-2 enters Schedule (no double-counting)")

	ac.mu.Lock()
	assert.Equal(t, 2, ac.releaseCount, "each request must release its reservation exactly once")
	assert.Empty(t, ac.active, "all dispatch reservations must be released after completion")
	ac.mu.Unlock()

	mu.Lock()
	idxRelease1 := slices.Index(events, "release:req-1")
	idxUnlocked1 := slices.Index(events, "unlockedPre:req-1")
	idxRelease2 := slices.Index(events, "release:req-2")
	idxUnlocked2 := slices.Index(events, "unlockedPre:req-2")
	mu.Unlock()
	assert.Less(t, idxRelease1, idxUnlocked1, "req-1 reservation must release before unlockedPre")
	assert.Less(t, idxRelease2, idxUnlocked2, "req-2 reservation must release before unlockedPre")
}

type callbackScheduler struct {
	inner      Scheduler
	onSchedule func(req *fwksched.InferenceRequest, candidates []fwksched.Endpoint)
}

func (s *callbackScheduler) Schedule(ctx context.Context, req *fwksched.InferenceRequest, candidates []fwksched.Endpoint) (*fwksched.SchedulingResult, error) {
	if s.onSchedule != nil {
		s.onSchedule(req, candidates)
	}
	return s.inner.Schedule(ctx, req, candidates)
}

type inverseTokenLoadScorer struct {
	key fwkplugin.DataKey
}

func (s *inverseTokenLoadScorer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "mock-inverse-token-load-scorer", Name: "inverse-token-load"}
}

func (s *inverseTokenLoadScorer) Category() fwksched.ScorerCategory {
	return fwksched.Balance
}

func (s *inverseTokenLoadScorer) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{
		Optional: map[fwkplugin.DataKey]any{s.key: attrconcurrency.InFlightLoad{}},
	}
}

func (s *inverseTokenLoadScorer) Score(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	scores := make(map[fwksched.Endpoint]float64, len(endpoints))
	for _, ep := range endpoints {
		var tokens int64
		if raw, ok := ep.Get(s.key); ok {
			if load, ok := raw.(*attrconcurrency.InFlightLoad); ok && load != nil {
				tokens = load.Tokens
			}
		}
		scores[ep] = 1.0 / (1.0 + float64(tokens))
	}
	return scores
}

type fixedTokenProducer struct {
	count int
}

func (*fixedTokenProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "token-producer", Name: "token-producer"}
}

func (*fixedTokenProducer) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{tokenproducer.TokenizedPromptDataKey: fwkrequest.TokenizedRequest{}}
}

func (p *fixedTokenProducer) Produce(_ context.Context, req *fwksched.InferenceRequest, _ []fwksched.Endpoint) error {
	ids := make([]uint32, p.count)
	tr := fwkrequest.TokenizedRequest{
		Prompts: []fwkrequest.PromptTokens{{TokenIDs: ids}},
	}
	req.PutAttribute(tokenproducer.TokenizedPromptDataKey, tr)
	if req.Body != nil {
		req.Body.TokenizedRequest = &tr
	}
	return nil
}

// Skewed-load burst with real MaxScorePicker: four endpoints start with
// non-tied loads [0, 500, 1000, 1500]. Without serialization, all concurrent
// requests read the same skewed snapshot and herd onto pod-0 (even though
// MaxScorePicker round-robins identical ties). With serialization, 14
// concurrent 500-token requests water-fill the four pods to [2500, 2500, 2500, 2500].
func TestDirector_ConcurrentSkewedBurstWithMaxScorePicker(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	rawCfg, err := json.Marshal(inflightload.Config{})
	require.NoError(t, err)
	loadAny, err := inflightload.InFlightLoadProducerFactory(
		"inflight-load-producer",
		json.NewDecoder(bytes.NewReader(rawCfg)),
		testutils.NewTestHandle(ctx),
	)
	require.NoError(t, err)
	loadProd := loadAny.(*inflightload.InFlightLoadProducer)

	tokProd := &fixedTokenProducer{count: 500}
	loadKey := attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName("inflight-load-producer")
	scorer := &inverseTokenLoadScorer{key: loadKey}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{tokProd, loadProd, scorer})

	pods := make([]fwkdl.Endpoint, 4)
	for i := range pods {
		pods[i] = fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:      types.NamespacedName{Name: fmt.Sprintf("pod-%d", i), Namespace: "default"},
			Address: fmt.Sprintf("10.0.0.%d", i+1),
			Port:    "8000",
		}, &fwkdl.Metrics{})
		require.NoError(t, loadProd.Extract(ctx, fwkdl.EndpointEvent{
			Type:     fwkdl.EventAddOrUpdate,
			Endpoint: pods[i],
		}))
	}

	// Seed skewed initial loads [0, 500, 1000, 1500] via PreRequest.
	for i := 1; i < len(pods); i++ {
		for j := range i {
			seedReq := &fwksched.InferenceRequest{
				RequestID: fmt.Sprintf("seed-%d-%d", i, j),
				Body: &fwkrequest.InferenceRequestBody{
					TokenizedRequest: &fwkrequest.TokenizedRequest{
						Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, 500)}},
					},
				},
			}
			seedRes := &fwksched.SchedulingResult{
				PrimaryProfileName: "default",
				ProfileResults: map[string]*fwksched.ProfileRunResult{
					"default": {TargetEndpoints: []fwksched.Endpoint{fwksched.NewEndpoint(pods[i].GetMetadata(), pods[i].GetMetrics(), pods[i].GetAttributes())}},
				},
			}
			require.NoError(t, loadProd.PreRequest(ctx, seedReq, seedRes))
		}
	}

	profile := scheduling.NewSchedulerProfile().
		WithScorers(scheduling.NewWeightedScorer(scorer, 1)).
		WithPicker(maxscore.NewMaxScorePicker(1))
	sched := scheduling.NewSchedulerWithConfig(scheduling.NewSchedulerConfig(
		single.NewSingleProfileHandler(),
		map[string]fwksched.SchedulerProfile{"default": profile},
	))

	ds := &mockDatastore{pods: pods}
	cfg := NewConfig().
		WithDataProducerPlugins(tokProd, loadProd).
		WithPreRequestPlugins(loadProd).
		WithSerializeSchedulingProducers([]string{"inflight-load-producer"})
	dir := NewDirectorWithConfig(ds, sched, concurrentAdmissionController{}, NewDatastoreEndpointCandidates(ds), cfg, "test-pool")

	// Initial total = 0 + 500 + 1000 + 1500 = 3000.
	// Adding 14 * 500 = 7000 tokens -> total 10000 -> exact water-fill [2500, 2500, 2500, 2500].
	const burstRequests = 14
	start := make(chan struct{})
	var wg sync.WaitGroup
	errs := make(chan error, burstRequests)
	for i := range burstRequests {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			reqCtx, request := requestHandlingTestRequest(t, fmt.Sprintf("skew-%d", idx))
			parseResult, err := reqCtx.Parser.ParseRequest(ctx, request.RawBody, request.Headers)
			if err != nil {
				errs <- err
				return
			}
			<-start
			_, err = dir.HandleRequest(ctx, reqCtx, parseResult.Body)
			if err != nil {
				errs <- err
			}
		}(i)
	}
	close(start)
	wg.Wait()
	close(errs)
	for err := range errs {
		require.NoError(t, err)
	}

	for i := range pods {
		id := pods[i].GetMetadata().ID.String()
		assert.Equal(t, int64(2500), loadProd.GetTokens(id), "pod %s should water-fill to 2500 tokens", id)
	}
}

type failingPreRequestHook struct {
	name string
	err  error
}

func (h *failingPreRequestHook) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "mock-failing-prereq", Name: h.name}
}

func (h *failingPreRequestHook) PreRequest(_ context.Context, _ *fwksched.InferenceRequest, _ *fwksched.SchedulingResult) error {
	return h.err
}

// PreRequest execution order [before, locked, after] must be preserved when
// serializeSchedulingProducers is configured.
func TestDirector_SerializedSchedulingPreservesPreRequestOrder(t *testing.T) {
	loadKey := fwkplugin.NewDataKey("load", "mock-stateful-load")
	var (
		mu    sync.Mutex
		order []string
	)
	loadProd := &statefulLoadProducer{
		name:   "load",
		key:    loadKey,
		counts: make(map[string]int),
		onPreRequest: func() {
			mu.Lock()
			order = append(order, "load")
			mu.Unlock()
		},
	}
	beforeHook := &orderedPreRequestHook{
		name: "before",
		fn: func(_ *fwksched.InferenceRequest) {
			mu.Lock()
			order = append(order, "before")
			mu.Unlock()
		},
	}
	afterHook := &orderedPreRequestHook{
		name: "after",
		fn: func(_ *fwksched.InferenceRequest) {
			mu.Lock()
			order = append(order, "after")
			mu.Unlock()
		},
	}
	// Wrap loadProd's PreRequest observation via a tracking plugin right after beforeHook.
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{loadProd})

	pods := []fwkdl.Endpoint{
		fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:      types.NamespacedName{Name: "pod-0", Namespace: "default"},
			Address: "10.0.0.1",
			Port:    "8000",
		}, &fwkdl.Metrics{}),
	}
	ds := &mockDatastore{pods: pods}
	cfg := NewConfig().
		WithDataProducerPlugins(loadProd).
		WithPreRequestPlugins(beforeHook, loadProd, afterHook).
		WithSerializeSchedulingProducers([]string{"load"})
	dir := NewDirectorWithConfig(ds, &leastLoadedScheduler{key: loadKey}, concurrentAdmissionController{}, NewDatastoreEndpointCandidates(ds), cfg, "test-pool")

	before, locked, after := splitPreRequestPlugins(cfg.preRequestPlugins, []fwkrh.DataProducer{loadProd})
	require.Len(t, before, 1)
	require.Equal(t, "before", before[0].TypedName().Name)
	require.Len(t, locked, 1)
	require.Equal(t, "load", locked[0].TypedName().Name)
	require.Len(t, after, 1)
	require.Equal(t, "after", after[0].TypedName().Name)

	reqCtx, request := requestHandlingTestRequest(t, "order-1")
	parseResult, err := reqCtx.Parser.ParseRequest(context.Background(), request.RawBody, request.Headers)
	require.NoError(t, err)
	_, err = dir.HandleRequest(context.Background(), reqCtx, parseResult.Body)
	require.NoError(t, err)

	assert.Equal(t, []string{"before", "load", "after"}, order)
	assert.Equal(t, 1, loadProd.counts["default/pod-0"])
}

// If a trailing unlocked PreRequest plugin returns an error after
// InFlightLoadProducer committed under scheduleSem, Director's RequestAbandoned
// cleanup must roll back the committed tokens and request count (zero leak).
func TestDirector_SerializedSchedulingNoTokenLeakOnUnlockedPreError(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	rawCfg, err := json.Marshal(inflightload.Config{})
	require.NoError(t, err)
	loadAny, err := inflightload.InFlightLoadProducerFactory(
		"inflight-load-producer",
		json.NewDecoder(bytes.NewReader(rawCfg)),
		testutils.NewTestHandle(ctx),
	)
	require.NoError(t, err)
	loadProd := loadAny.(*inflightload.InFlightLoadProducer)

	tokProd := &fixedTokenProducer{count: 500}
	failHook := &failingPreRequestHook{name: "reject-after", err: errors.New("rejected by trailing PreRequest")}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{tokProd, loadProd})

	pod := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:      types.NamespacedName{Name: "pod-0", Namespace: "default"},
		Address: "10.0.0.1",
		Port:    "8000",
	}, &fwkdl.Metrics{})
	require.NoError(t, loadProd.Extract(ctx, fwkdl.EndpointEvent{
		Type:     fwkdl.EventAddOrUpdate,
		Endpoint: pod,
	}))

	ds := &mockDatastore{pods: []fwkdl.Endpoint{pod}}
	loadKey := attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName("inflight-load-producer")
	cfg := NewConfig().
		WithDataProducerPlugins(tokProd, loadProd).
		WithPreRequestPlugins(loadProd, failHook).
		WithSerializeSchedulingProducers([]string{"inflight-load-producer"})
	dir := NewDirectorWithConfig(ds, &leastInFlightRequestsScheduler{key: loadKey}, concurrentAdmissionController{}, NewDatastoreEndpointCandidates(ds), cfg, "test-pool")

	reqCtx, request := requestHandlingTestRequest(t, "leak-check-1")
	parseResult, err := reqCtx.Parser.ParseRequest(ctx, request.RawBody, request.Headers)
	require.NoError(t, err)
	_, err = dir.HandleRequest(ctx, reqCtx, parseResult.Body)
	require.Error(t, err)

	eid := pod.GetMetadata().ID.String()
	assert.Equal(t, int64(0), loadProd.GetTokens(eid), "abandoned request must not leak tokens")
	assert.Equal(t, int64(0), loadProd.GetRequests(eid), "abandoned request must not leak requests")
}

// A waiting request whose context is canceled while another request holds
// scheduleSem must abort promptly without entering Produce or Schedule.
func TestDirector_SerializedSchedulingHonorsContextCancellation(t *testing.T) {
	loadKey := fwkplugin.NewDataKey("load", "mock-stateful-load")
	loadProd := &statefulLoadProducer{name: "load", key: loadKey, counts: make(map[string]int)}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{loadProd})

	pods := []fwkdl.Endpoint{
		fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:      types.NamespacedName{Name: "pod-0", Namespace: "default"},
			Address: "10.0.0.1",
			Port:    "8000",
		}, &fwkdl.Metrics{}),
	}
	ds := &mockDatastore{pods: pods}
	cfg := NewConfig().
		WithDataProducerPlugins(loadProd).
		WithPreRequestPlugins(loadProd).
		WithSerializeSchedulingProducers([]string{"load"})

	inSchedule := make(chan struct{})
	releaseSchedule := make(chan struct{})
	var req2Scheduled atomic.Bool
	sched := &callbackScheduler{
		inner: &leastLoadedScheduler{key: loadKey},
		onSchedule: func(req *fwksched.InferenceRequest, _ []fwksched.Endpoint) {
			switch req.RequestID {
			case "hold-1":
				close(inSchedule)
				<-releaseSchedule
			case "timeout-2", "canceled-3", "pre-canceled-4":
				req2Scheduled.Store(true)
			}
		},
	}
	dir := NewDirectorWithConfig(ds, sched, concurrentAdmissionController{}, NewDatastoreEndpointCandidates(ds), cfg, "test-pool")

	reqCtx1, request1 := requestHandlingTestRequest(t, "hold-1")
	parseResult1, err := reqCtx1.Parser.ParseRequest(context.Background(), request1.RawBody, request1.Headers)
	require.NoError(t, err)
	errCh := make(chan error, 1)
	go func() {
		_, err := dir.HandleRequest(context.Background(), reqCtx1, parseResult1.Body)
		errCh <- err
	}()
	<-inSchedule

	// 1) context.DeadlineExceeded while waiting for scheduleSem returns
	// errcommon.RequestTimeout with RequestDroppedReasonTTLExpired.
	waitCtx, cancelWait := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancelWait()
	reqCtx2, request2 := requestHandlingTestRequest(t, "timeout-2")
	parseResult2, err := reqCtx2.Parser.ParseRequest(context.Background(), request2.RawBody, request2.Headers)
	require.NoError(t, err)
	_, err = dir.HandleRequest(waitCtx, reqCtx2, parseResult2.Body)
	var timeoutErr errcommon.Error
	require.ErrorAs(t, err, &timeoutErr)
	assert.Equal(t, errcommon.RequestTimeout, timeoutErr.Code)
	assert.Equal(t, errcommon.RequestTimeout, errcommon.CanonicalCode(err))
	assert.Equal(t, string(errcommon.RequestDroppedReasonTTLExpired), timeoutErr.Headers[errcommon.RequestDroppedReasonHeaderKey])
	assert.Equal(t, string(errcommon.RequestDroppedReasonTTLExpired), admissionReason(err))

	// 2) context.Canceled while waiting for scheduleSem returns
	// errcommon.ServiceUnavailable with RequestDroppedReasonContextCancelled.
	cancelCtx, cancel := context.WithCancel(context.Background())
	reqCtx3, request3 := requestHandlingTestRequest(t, "canceled-3")
	parseResult3, err := reqCtx3.Parser.ParseRequest(context.Background(), request3.RawBody, request3.Headers)
	require.NoError(t, err)
	go func() {
		time.Sleep(15 * time.Millisecond)
		cancel()
	}()
	_, err = dir.HandleRequest(cancelCtx, reqCtx3, parseResult3.Body)
	var cancelErr errcommon.Error
	require.ErrorAs(t, err, &cancelErr)
	assert.Equal(t, errcommon.ServiceUnavailable, cancelErr.Code)
	assert.Equal(t, errcommon.ServiceUnavailable, errcommon.CanonicalCode(err))
	assert.Equal(t, string(errcommon.RequestDroppedReasonContextCancelled), cancelErr.Headers[errcommon.RequestDroppedReasonHeaderKey])
	assert.Equal(t, string(errcommon.RequestDroppedReasonContextCancelled), admissionReason(err))

	// 3) Already-canceled context takes the fast path before blocking on scheduleSem.
	preCanceledCtx, preCancel := context.WithCancel(context.Background())
	preCancel()
	reqCtx4, request4 := requestHandlingTestRequest(t, "pre-canceled-4")
	parseResult4, err := reqCtx4.Parser.ParseRequest(context.Background(), request4.RawBody, request4.Headers)
	require.NoError(t, err)
	_, err = dir.HandleRequest(preCanceledCtx, reqCtx4, parseResult4.Body)
	var preCancelErr errcommon.Error
	require.ErrorAs(t, err, &preCancelErr)
	assert.Equal(t, errcommon.ServiceUnavailable, preCancelErr.Code)
	assert.Equal(t, string(errcommon.RequestDroppedReasonContextCancelled), preCancelErr.Headers[errcommon.RequestDroppedReasonHeaderKey])
	assert.Equal(t, string(errcommon.RequestDroppedReasonContextCancelled), admissionReason(err))

	assert.False(t, req2Scheduled.Load(), "canceled or timed-out waiters must not enter Schedule")

	close(releaseSchedule)
	require.NoError(t, <-errCh)
	assert.Equal(t, 1, loadProd.counts["default/pod-0"])
}

type panicOnceProducer struct {
	name     string
	key      fwkplugin.DataKey
	panicked atomic.Bool
}

func (p *panicOnceProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "panic-once", Name: p.name}
}
func (p *panicOnceProducer) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{p.key: 0}
}
func (p *panicOnceProducer) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{}
}
func (p *panicOnceProducer) Produce(_ context.Context, _ *fwksched.InferenceRequest, _ []fwksched.Endpoint) error {
	if p.panicked.CompareAndSwap(false, true) {
		panic("boom in locked producer")
	}
	return nil
}

// A panicking serialized DataProducer must fail the request with an internal
// error, skip subsequent serialized producers, and release scheduleSem so
// following requests still proceed.
func TestDirector_SerializedSchedulingPanicFailsRequestAndReleasesLock(t *testing.T) {
	panicKey := fwkplugin.NewDataKey("panic-key", "panic-once")
	loadKey := fwkplugin.NewDataKey("load", "mock-stateful-load")
	panicker := &panicOnceProducer{name: "panicker", key: panicKey}
	loadProd := &statefulLoadProducer{name: "load", key: loadKey, counts: make(map[string]int)}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{panicker, loadProd})

	cfg := NewConfig().
		WithDataProducerPlugins(panicker, loadProd).
		WithPreRequestPlugins(loadProd).
		WithSerializeSchedulingProducers([]string{"panicker", "load"})

	dir, ctx := newSinglePodDirectorWith(t, &leastLoadedScheduler{key: loadKey}, cfg)

	reqCtx1, req1 := requestHandlingTestRequest(t, "panic-1")
	parsed1, err := reqCtx1.Parser.ParseRequest(ctx, req1.RawBody, req1.Headers)
	require.NoError(t, err)
	_, err = dir.HandleRequest(ctx, reqCtx1, parsed1.Body)
	assert.Equal(t, errcommon.Error{Code: errcommon.Internal, Msg: "DataProducer plugin panicker/panic-once panicked"}, err)
	assert.Empty(t, loadProd.counts, "panicked request must not run later locked producers or PreRequest")

	// Next request must acquire scheduleSem cleanly without deadlocking.
	reqCtx2, req2 := requestHandlingTestRequest(t, "after-panic-2")
	parsed2, err := reqCtx2.Parser.ParseRequest(ctx, req2.RawBody, req2.Headers)
	require.NoError(t, err)
	_, err = dir.HandleRequest(ctx, reqCtx2, parsed2.Body)
	require.NoError(t, err)
	var totalDispatched int
	for _, n := range loadProd.counts {
		totalDispatched += n
	}
	assert.Equal(t, 1, totalDispatched)
}

// Under serialized scheduling, HandleRequest must still sample decisions into
// the capture recorder and finalize them on HandleResponseBody.
func TestDirector_SerializedSchedulingCapturesDecisions(t *testing.T) {
	loadKey := fwkplugin.NewDataKey("load", "mock-stateful-load")
	loadProd := &statefulLoadProducer{name: "load", key: loadKey, counts: make(map[string]int)}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{loadProd})

	cfg := NewConfig().
		WithDataProducerPlugins(loadProd).
		WithPreRequestPlugins(loadProd).
		WithSerializeSchedulingProducers([]string{"load"})

	dir, ctx := newSinglePodDirectorWith(t, &leastLoadedScheduler{key: loadKey}, cfg)

	var recorder capture.Recorder
	session, err := recorder.Start(capture.Config{BlockSize: 16})
	require.NoError(t, err)
	dir.SetCaptureRecorder(&recorder)

	request := captureTestRequest(32)
	reqCtx, err := dir.HandleRequest(ctx, &RequestContext{
		Request:  &Request{ID: request.RequestID, Headers: request.Headers},
		Response: &Response{Headers: map[string]string{}},
	}, request.Body)
	require.NoError(t, err)
	require.NotNil(t, reqCtx.Capture, "serialized HandleRequest must capture decision")

	reqCtx.Usage = fwkrequest.Usage{PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 16}}
	dir.HandleResponseBody(ctx, reqCtx, true)
	require.Nil(t, reqCtx.Capture)

	recorder.Stop()
	_, records := readCapture(t, session)
	require.Len(t, records, 1)
	assert.Equal(t, request.RequestID, records[0].RequestID)
	assert.Equal(t, ptr.To(16), records[0].EngineCachedTokens)
}

// Under serialized scheduling, finalizePreparedRequest must record prefix cache
// outcomes exactly once after all PreRequest phases complete.
func TestDirector_SerializedSchedulingRecordsPrefixOutcomes(t *testing.T) {
	ctx := t.Context()
	prefixName := "serialized-outcome-prefix"
	handle := fwkplugin.NewEppHandle(ctx, nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
	prefixProd, err := approximateprefix.ApproxPrefixCacheFactory(prefixName, nil, handle)
	require.NoError(t, err)

	loadKey := fwkplugin.NewDataKey("load", "mock-stateful-load")
	loadProd := &statefulLoadProducer{name: "load", key: loadKey, counts: make(map[string]int)}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{loadProd, prefixProd})

	podA := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:      types.NamespacedName{Name: "pod-a", Namespace: "default"},
		Address: "10.0.0.1",
		Port:    "8000",
	}, &fwkdl.Metrics{UpdateTime: time.Unix(1, 0)})
	podB := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:      types.NamespacedName{Name: "pod-b", Namespace: "default"},
		Address: "10.0.0.2",
		Port:    "8000",
	}, &fwkdl.Metrics{UpdateTime: time.Unix(1, 0)})
	ds := &mockDatastore{pods: []fwkdl.Endpoint{podA, podB}}

	affinity, err := prefixcacheaffinity.Factory("warm", fwkplugin.StrictDecoder(json.RawMessage(`{"prefixMatchInfoProducerName":"`+prefixName+`","maxTTFTPenaltyMs":0}`)), nil)
	require.NoError(t, err)
	profile := scheduling.NewSchedulerProfile().
		WithName("default").
		WithFilters(affinity.(fwksched.Filter)).
		WithPicker(maxscore.NewMaxScorePicker(1))
	sched := scheduling.NewSchedulerWithConfig(scheduling.NewSchedulerConfig(single.NewSingleProfileHandler(), map[string]fwksched.SchedulerProfile{
		"default": profile,
	}))

	// Put loadProd before prefixProd in PreRequest so loadProd runs in lockedPre
	// and prefixProd runs in preAfterLocked.
	cfg := NewConfig().
		WithDataProducerPlugins(prefixProd.(fwkrh.DataProducer), loadProd).
		WithPreRequestPlugins(loadProd, prefixProd.(fwkrh.PreRequest)).
		WithSerializeSchedulingProducers([]string{"load"})
	dir := NewDirectorWithConfig(ds, sched, concurrentAdmissionController{}, NewDatastoreEndpointCandidates(ds), cfg, "test-pool")

	req := &fwksched.InferenceRequest{
		RequestID: "serialized-outcome-req",
		Headers:   map[string]string{},
		Body: &fwkrequest.InferenceRequestBody{
			Model:            "m",
			Payload:          fwkrequest.PayloadMap{},
			TokenizedRequest: fwkrequest.NewTokenizedRequest([][]uint32{make([]uint32, 256)}),
		},
	}
	_, err = dir.HandleRequest(ctx, &RequestContext{
		Request:  &Request{ID: req.RequestID, Headers: req.Headers},
		Response: &Response{Headers: map[string]string{}},
	}, req.Body)
	require.NoError(t, err)

	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	var count float64
	for _, family := range families {
		if family.GetName() != "llm_d_epp_prefix_cache_outcome_requests_total" {
			continue
		}
		for _, m := range family.GetMetric() {
			for _, label := range m.GetLabel() {
				if label.GetName() == "plugin_name" && label.GetValue() == prefixName {
					count += m.GetCounter().GetValue()
				}
			}
		}
	}
	assert.Equal(t, float64(1), count, "prefix cache outcome must be recorded exactly once")
}

type staticResultScheduler struct {
	mu      sync.Mutex
	results []*fwksched.SchedulingResult
	idx     int
}

func (s *staticResultScheduler) Schedule(_ context.Context, _ *fwksched.InferenceRequest, _ []fwksched.Endpoint) (*fwksched.SchedulingResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	r := s.results[s.idx]
	if s.idx+1 < len(s.results) {
		s.idx++
	}
	return r, nil
}

type targetRecordingPreRequest struct {
	name          string
	seenByProfile map[string][]string
}

func (p *targetRecordingPreRequest) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "target-recording-pre", Name: p.name}
}

func (p *targetRecordingPreRequest) PreRequest(_ context.Context, _ *fwksched.InferenceRequest, result *fwksched.SchedulingResult) error {
	p.seenByProfile = make(map[string][]string, len(result.ProfileResults))
	for prof, pr := range result.ProfileResults {
		names := make([]string, 0, len(pr.TargetEndpoints))
		for _, ep := range pr.TargetEndpoints {
			names = append(names, ep.GetMetadata().ID.Name)
		}
		p.seenByProfile[prof] = names
	}
	return nil
}

// Under serialized scheduling, normalizeSchedulingResult must filter
// RankByHeader primary fallbacks and deduplicate secondary-profile ranks before
// preBeforeLocked and lockedPre run (matching unlocked prepareRequest).
func TestDirector_SerializedSchedulingNormalizesRankByHeaderBeforeLockedPreRequest(t *testing.T) {
	mkEP := func(name, addr string, rank int, rankByHeader bool) fwksched.Endpoint {
		return fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:           types.NamespacedName{Name: name, Namespace: "default"},
			Address:      addr,
			Port:         "8000",
			RankIndex:    rank,
			RankByHeader: rankByHeader,
		}, &fwkdl.Metrics{}, nil)
	}
	decRank1 := mkEP("pod1-rank-1", "10.0.0.1", 3, true)
	decRank0 := mkEP("pod1-rank-0", "10.0.0.1", 2, true)
	decPlain := mkEP("pod2", "10.0.0.2", 0, false)
	encRank0 := mkEP("enc1-rank-0", "10.0.1.1", 0, true)
	encRank1 := mkEP("enc1-rank-1", "10.0.1.1", 1, true)
	encPlain := mkEP("enc2", "10.0.1.2", 0, false)

	loadKey := fwkplugin.NewDataKey("load", "mock-stateful-load")
	loadProd := &statefulLoadProducer{name: "load", key: loadKey, counts: make(map[string]int)}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{loadProd})

	beforePre := &targetRecordingPreRequest{name: "before"}
	afterPre := &targetRecordingPreRequest{name: "after"}

	ds := &mockDatastore{pods: []fwkdl.Endpoint{
		fwkdl.NewEndpoint(decRank1.GetMetadata(), &fwkdl.Metrics{}),
	}}
	sched := &staticResultScheduler{
		results: []*fwksched.SchedulingResult{{
			PrimaryProfileName: "decode",
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"decode": {TargetEndpoints: []fwksched.Endpoint{decRank1, decRank0, decPlain}},
				"encode": {TargetEndpoints: []fwksched.Endpoint{encRank0, encRank1, encPlain}},
			},
		}},
	}
	cfg := NewConfig().
		WithDataProducerPlugins(loadProd).
		WithPreRequestPlugins(beforePre, loadProd, afterPre).
		WithSerializeSchedulingProducers([]string{"load"})
	dir := NewDirectorWithConfig(ds, sched, concurrentAdmissionController{}, NewDatastoreEndpointCandidates(ds), cfg, "test-pool")

	reqCtx := &RequestContext{
		Request:  &Request{ID: "rank-serialized", Headers: map[string]string{}},
		Response: &Response{Headers: map[string]string{}},
	}
	got, err := dir.HandleRequest(t.Context(), reqCtx, &fwkrequest.InferenceRequestBody{Model: "m", Payload: fwkrequest.PayloadMap{}})
	require.NoError(t, err)
	assert.Equal(t, "10.0.0.1:8000", got.TargetEndpoint)
	assert.Equal(t, "3", got.Request.Headers[routing.DataParallelRankHeader])
	assert.Equal(t, []string{"pod1-rank-1"}, beforePre.seenByProfile["decode"], "preBeforeLocked must see RankByHeader-filtered primary targets")
	assert.Equal(t, []string{"enc1-rank-0", "enc2"}, beforePre.seenByProfile["encode"], "preBeforeLocked must see RankByHeader-deduplicated secondary targets")
	assert.Equal(t, []string{"pod1-rank-1"}, afterPre.seenByProfile["decode"])
	assert.Equal(t, []string{"enc1-rank-0", "enc2"}, afterPre.seenByProfile["encode"])
}

// Under serialized scheduling, a nil or empty SchedulingResult must return
// Internal without invoking locked PreRequest plugins, without panicking in
// captureDecision, and while releasing scheduleSem for subsequent requests.
func TestDirector_SerializedSchedulingEmptyResultSkipsLockedPreAndCapture(t *testing.T) {
	loadKey := fwkplugin.NewDataKey("load", "mock-stateful-load")
	loadProd := &statefulLoadProducer{name: "load", key: loadKey, counts: make(map[string]int)}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{loadProd})

	pod := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:      types.NamespacedName{Name: "pod-0", Namespace: "default"},
		Address: "10.0.0.1",
		Port:    "8000",
	}, &fwkdl.Metrics{})
	schedPod := fwksched.NewEndpoint(pod.GetMetadata(), &fwkdl.Metrics{}, nil)

	sched := &staticResultScheduler{
		results: []*fwksched.SchedulingResult{
			nil,
			{PrimaryProfileName: "default", ProfileResults: map[string]*fwksched.ProfileRunResult{}},
			{
				PrimaryProfileName: "default",
				ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{schedPod}}},
			},
		},
	}

	cfg := NewConfig().
		WithDataProducerPlugins(loadProd).
		WithPreRequestPlugins(loadProd).
		WithSerializeSchedulingProducers([]string{"load"})
	dir, ctx := newSinglePodDirectorWith(t, sched, cfg)

	var recorder capture.Recorder
	session, err := recorder.Start(capture.Config{BlockSize: 16})
	require.NoError(t, err)
	dir.SetCaptureRecorder(&recorder)

	for _, id := range []string{"nil-result", "empty-result"} {
		req := captureTestRequest(32)
		req.RequestID = id
		got, err := dir.HandleRequest(ctx, &RequestContext{
			Request:  &Request{ID: id, Headers: req.Headers},
			Response: &Response{Headers: map[string]string{}},
		}, req.Body)
		var ec errcommon.Error
		require.ErrorAs(t, err, &ec)
		assert.Equal(t, errcommon.Internal, ec.Code)
		assert.Nil(t, got.Capture)
		assert.Empty(t, loadProd.counts, "locked PreRequest must not run on %s", id)
	}

	// Verify scheduleSem was released and a subsequent valid request succeeds and captures.
	okReq := captureTestRequest(32)
	okReq.RequestID = "valid-after-empty"
	got, err := dir.HandleRequest(ctx, &RequestContext{
		Request:  &Request{ID: okReq.RequestID, Headers: okReq.Headers},
		Response: &Response{Headers: map[string]string{}},
	}, okReq.Body)
	require.NoError(t, err)
	require.NotNil(t, got.Capture)
	assert.Equal(t, 1, loadProd.counts["default/pod-0"])

	dir.HandleResponseBody(ctx, got, true)
	recorder.Stop()
	_, records := readCapture(t, session)
	require.Len(t, records, 1)
	assert.Equal(t, "valid-after-empty", records[0].RequestID)
}

func BenchmarkDirector_SerializeScheduling(b *testing.B) {
	for _, serialized := range []bool{false, true} {
		name := "unlocked"
		if serialized {
			name = "serialized"
		}
		b.Run(name, func(b *testing.B) {
			loadKey := fwkplugin.NewDataKey("load", "mock-stateful-load")
			loadProd := &statefulLoadProducer{name: "load", key: loadKey, counts: make(map[string]int)}
			datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{loadProd})

			pods := make([]fwkdl.Endpoint, 4)
			for i := range pods {
				pods[i] = fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
					ID:      types.NamespacedName{Name: fmt.Sprintf("pod-%d", i), Namespace: "default"},
					Address: fmt.Sprintf("10.0.0.%d", i+1),
					Port:    "8000",
				}, &fwkdl.Metrics{})
			}
			ds := &mockDatastore{pods: pods}
			cfg := NewConfig().
				WithDataProducerPlugins(loadProd).
				WithPreRequestPlugins(loadProd)
			if serialized {
				cfg.WithSerializeSchedulingProducers([]string{"load"})
			}
			dir := NewDirectorWithConfig(ds, &leastLoadedScheduler{key: loadKey}, concurrentAdmissionController{}, NewDatastoreEndpointCandidates(ds), cfg, "test-pool")

			ctx := context.Background()
			rawBody := []byte(`{"model":"m","prompt":"p"}`)
			parser := openai.NewOpenAIParser()
			b.ReportAllocs()
			b.ResetTimer()
			for i := range b.N {
				id := fmt.Sprintf("bench-%d", i)
				headers := map[string]string{
					reqcommon.RequestIDHeaderKey: id,
					":path":                      "/v1/completions",
				}
				parseResult, err := parser.ParseRequest(ctx, rawBody, headers)
				if err != nil {
					b.Fatal(err)
				}
				reqCtx := &RequestContext{
					Request: &Request{
						ID:      id,
						Headers: headers,
						RawBody: rawBody,
					},
					Parser: parser,
				}
				if _, err := dir.HandleRequest(ctx, reqCtx, parseResult.Body); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

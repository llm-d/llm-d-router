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

package requestcontrol_test

import (
	"context"
	"net/http"
	"strconv"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/eviction"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/eviction/filtering"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/eviction/ordering"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

const testPriorityHeader = "x-test-priority"

type headerPriorityPlugin struct{}

func (*headerPriorityPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "test-priority", Name: "header-priority"}
}

func (*headerPriorityPlugin) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{fwkrh.PriorityKey: 0}
}

func (*headerPriorityPlugin) RequestHeader(_ context.Context, req *fwksched.InferenceRequest) error {
	p, err := strconv.Atoi(req.Headers[testPriorityHeader])
	if err != nil {
		return err
	}
	req.PutAttribute(fwkrh.PriorityKey, p)
	return nil
}

func TestSession_SkippedResponsesExcludedFromEvictionQueue(t *testing.T) {
	endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		Address: "192.168.1.100",
		Port:    "8000",
		ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
	}, nil, fwkdl.NewAttributes())
	scheduler := requestcontrol.NewMockScheduler(&fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"decode": {TargetEndpoints: []fwksched.Endpoint{endpoint}},
		},
	})
	admit := requestcontrol.NewMockAdmissionPlugin("admit", nil)
	priorityPlugin := &headerPriorityPlugin{}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{priorityPlugin, admit})

	cfg := requestcontrol.NewConfig().
		WithAdmissionPlugins(admit).
		WithRequestHeaderPlugins(priorityPlugin)
	director, ctx := requestcontrol.NewSinglePodDirectorWith(t, scheduler, cfg)

	evictor := eviction.NewRequestEvictor(
		&ordering.PriorityThenTimeOrdering{},
		&filtering.SheddableFilter{},
		eviction.NewImmediateResponseEvictor(),
	)
	director.SetRequestEvictor(evictor)

	parsers := parsing.NewParserRegistry([]fwkrh.Parser{
		openai.NewOpenAIParser(),
		anthropic.NewAnthropicParser(),
	}, logr.Discard())
	deps := engine.SessionDeps{
		Director:       director,
		ParserRegistry: parsers,
		EvictionLookup: evictor.EvictionRegistry(),
	}

	const body = `{"model":"model","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`
	start := func(method, path string, priority int, isWebSocket bool) *engine.Session {
		t.Helper()
		sess := engine.NewSession(ctx, deps)
		t.Cleanup(func() { sess.Close(ctx) })
		action, err := sess.OnRequestHeaders(ctx, engine.RequestHeadersInput{
			Method:      method,
			Path:        path,
			Headers:     map[string]string{testPriorityHeader: strconv.Itoa(priority)},
			HasBody:     !isWebSocket,
			IsWebSocket: isWebSocket,
		})
		require.NoError(t, err)
		if isWebSocket {
			require.False(t, action.NeedBody)
			require.NotNil(t, action.Decision)
			require.True(t, action.Decision.SkipResponseProcessing)
			return sess
		}
		require.True(t, action.NeedBody)
		decision, err := sess.OnRequestBody(sess.CallContext(), []byte(body), nil)
		require.NoError(t, err)
		require.Equal(t, priority == -2, decision.SkipResponseProcessing)
		return sess
	}

	skipped := []*engine.Session{
		start(http.MethodPost, reqcommon.PathChatCompletions+"/render", -2, false),
		start(http.MethodPost, reqcommon.PathMessages+"/count_tokens", -2, false),
		start(http.MethodGet, "/v1/realtime?model=model", -2, true),
	}
	decode := start(http.MethodPost, reqcommon.PathChatCompletions, -1, false)

	inFlight, evictable := evictor.Stats()
	assert.Equal(t, 1, inFlight)
	assert.Equal(t, 1, evictable)
	for _, sess := range skipped {
		assert.Nil(t, evictor.EvictionRegistry().Get(sess.Request.ID))
	}
	assert.NotNil(t, evictor.EvictionRegistry().Get(decode.Request.ID))

	evicted, err := evictor.EvictN(ctx, 1, 0)
	require.NoError(t, err)
	assert.Equal(t, []string{decode.Request.ID}, evicted)
	assert.ErrorIs(t, decode.Context().Err(), context.Canceled)
	reply := decode.EvictionReply()
	require.NotNil(t, reply)
	assert.Equal(t, http.StatusTooManyRequests, reply.StatusCode)

	for _, sess := range skipped {
		assert.NoError(t, sess.Context().Err())
		assert.Nil(t, sess.EvictionReply())
		sess.Close(ctx)
		assert.Equal(t, fwkrh.TerminationCauseNotObserved, sess.TerminationCause)
	}
	decode.Close(ctx)
	assert.Equal(t, fwkrh.TerminationCauseEvicted, decode.TerminationCause)

	inFlight, evictable = evictor.Stats()
	assert.Zero(t, inFlight)
	assert.Zero(t, evictable)
}

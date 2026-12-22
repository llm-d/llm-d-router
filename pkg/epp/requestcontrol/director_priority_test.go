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
	"maps"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwkplugins "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanghttp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/systemone"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmhttp"
	requtil "github.com/llm-d/llm-d-router/pkg/epp/util/request"
)

func TestDirector_PriorityRewrite(t *testing.T) {
	const warnMsg = "WARNING: propagating priority without " + fwkplugins.EngineTypeLabelKey
	chat := []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}]}`)
	decisions := []byte(`{"model":"llama-3-8b","input":"x","questions":[{"type":"predicate","instructions":"ok"}]}`)
	sysOne := []byte(`{"model":"llama-3-8b","state":"s","questions":{"q":{"type":"predicate","instructions":"ok"}}}`)
	vllmGen := []byte(`{"model":"llama-3-8b","token_ids":[1,2,3]}`)
	vllmGenWithPrio := []byte(`{"model":"llama-3-8b","token_ids":[1,2,3],"priority":5}`)
	sglangGen := []byte(`{"model":"llama-3-8b","input_ids":[1,2,3]}`)
	sglangLabel := map[string]string{fwkplugins.EngineTypeLabelKey: "sglang"}

	tests := []struct {
		name         string
		parser       fwkrh.Parser
		path         string
		body         []byte
		labels       map[string]string
		propagate    bool
		wantWarnings int
		wantMutated  bool
	}{
		{name: "openai_unlabeled_warns_once", parser: openai.NewOpenAIParser(), path: reqcommon.PathChatCompletions, body: chat, propagate: true, wantWarnings: 1, wantMutated: true},
		{name: "systemone_unlabeled_warns_once", parser: systemone.NewSystemOneParser(), path: "/v1/" + fwkrequest.SystemOnePathSuffix, body: sysOne, propagate: true, wantWarnings: 1, wantMutated: true},
		{name: "openai_labeled_sglang_no_warning", parser: openai.NewOpenAIParser(), path: reqcommon.PathChatCompletions, body: chat, labels: sglangLabel, propagate: true, wantMutated: true},
		{name: "openai_decisions_no_warning", parser: openai.NewOpenAIParser(), path: "/v1/" + fwkrequest.DecisionsPathSuffix, body: decisions, propagate: true},
		{name: "vllmhttp_unlabeled_no_warning", parser: vllmhttp.NewVllmHTTPParser(), path: reqcommon.PathVLLMGenerate, body: vllmGenWithPrio, propagate: true, wantMutated: true},
		{name: "vllmhttp_priority_zero_omitted_noop", parser: vllmhttp.NewVllmHTTPParser(), path: reqcommon.PathVLLMGenerate, body: vllmGen, propagate: true},
		{name: "sglanghttp_unlabeled_no_warning", parser: sglanghttp.NewSGLangHTTPParser(), path: reqcommon.PathSGLangGenerate, body: sglangGen, propagate: true, wantMutated: true},
		{name: "propagate_disabled_keeps_headers", parser: openai.NewOpenAIParser(), path: reqcommon.PathChatCompletions, body: chat},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := newSanitizeScheduleResult()
			result.ProfileResults["default"].TargetEndpoints[0].GetMetadata().Labels = maps.Clone(tt.labels)
			dir, ctx := newSinglePodDirector(t, result)
			dir.requestControlPlugins = *NewConfig().
				WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
				WithPropagatePriority(tt.propagate)

			var logBuf strings.Builder
			ctx = log.IntoContext(ctx, logutil.NewTestLoggerWithWriter(&logBuf))

			for range 2 {
				headers := map[string]string{
					":path":                              tt.path,
					requtil.VllmPriorityHeader:           "-10",
					requtil.SGLangOverridePriorityHeader: "10",
				}
				parsed, err := tt.parser.ParseRequest(ctx, tt.body, headers)
				require.NoError(t, err)
				reqCtx := &RequestContext{Request: &Request{ID: "req-prio", Headers: headers, RawBody: tt.body}, Parser: tt.parser}
				_, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)
				require.NoError(t, err)
				require.Equal(t, tt.wantMutated, parsed.Body.Mutated)
				if tt.wantMutated {
					require.Equal(t, 0, parsed.Body.Payload.(fwkrequest.PayloadMap)[reqcommon.FieldPriority])
				}
				for _, h := range []string{requtil.VllmPriorityHeader, requtil.SGLangOverridePriorityHeader} {
					_, present := reqCtx.Request.Headers[h]
					require.Equal(t, !tt.propagate, present, "header %s", h)
				}
			}
			require.Equal(t, tt.wantWarnings, strings.Count(logBuf.String(), warnMsg))
		})
	}
}

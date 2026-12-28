/*
Copyright 2026 The Kubernetes Authors.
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

package prefix

import (
	"fmt"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

// BenchmarkScore scores 100 endpoints for one request.
func BenchmarkScore(b *testing.B) {
	const (
		numEndpoints = 100
		totalBlocks  = 128
		blockSize    = 64
	)
	ctx := log.IntoContext(b.Context(), logr.Discard())
	for _, tc := range []struct {
		name              string
		matchLengthWeight float64
		withMatchInfo     int
	}{
		{name: "match_ratio", withMatchInfo: numEndpoints},
		{name: "match_length", matchLengthWeight: 0.5, withMatchInfo: numEndpoints},
		{name: "half_without_match_info", withMatchInfo: numEndpoints / 2},
	} {
		b.Run(tc.name, func(b *testing.B) {
			p, err := New(ctx, PrefixCacheScorerPluginType, "")
			require.NoError(b, err)
			p.matchLengthWeight = tc.matchLengthWeight
			p.matchLengthScaleTokens = defaultMatchLengthScaleTokens
			endpoints := make([]fwksched.Endpoint, numEndpoints)
			for i := range endpoints {
				endpoints[i] = fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
					ID: k8stypes.NamespacedName{Name: fmt.Sprintf("pod-%d", i)},
				}, fwkdl.NewMetrics(), nil)
				if i < tc.withMatchInfo {
					endpoints[i].Put(p.prefixMatchDataKey, attrprefix.NewPrefixCacheMatchInfo(totalBlocks-i, totalBlocks, blockSize))
				}
			}
			request := &fwksched.InferenceRequest{}
			scores := p.Score(ctx, request, endpoints)
			require.Len(b, scores, numEndpoints)
			require.InDelta(b, 1, scores[endpoints[0]], 1e-9, "the first endpoint has the whole prompt")
			b.ReportAllocs()
			for b.Loop() {
				p.Score(ctx, request, endpoints)
			}
		})
	}
}

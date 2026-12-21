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

package tokenizer

import (
	"context"
	"math"
	"sync"
	"sync/atomic"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

const (
	// calibrationMinRawTokens skips short prompts whose fixed chat-template
	// overhead dominates the actual-to-estimated ratio (64 pseudo-tokens ~256 B).
	calibrationMinRawTokens = 64
	// calibrationMinSamples holds the published scale at 1.0 until enough
	// completed responses have been observed to damp startup variance.
	calibrationMinSamples = 10
	// calibrationWindow caps the running average's divisor so each new sample
	// retains at least 1/calibrationWindow weight and tracks workload shifts.
	calibrationWindow = 100
	// calibrationMaxSampleWeight caps each observation's token weight (~16 KB of
	// pseudo-tokens) so long prompts outweigh fixed chat-template overhead on
	// short chats without letting a single giant prompt dominate the average.
	calibrationMaxSampleWeight = 4096.0
	// calibrationMinScale and calibrationMaxScale define the accepted ratio range
	// for observations: 0.5 (~8 bytes/token) to BytesPerToken (~1 byte/token, the
	// byte-level BPE ceiling for BytesPerToken-byte pseudo-tokens). Samples
	// outside this range are dropped as anomalies rather than clamped.
	calibrationMinScale = 0.5
	calibrationMaxScale = float64(fwkrequest.BytesPerToken)
)

// promptScaleCalibrator tracks a token-weighted running ratio between
// engine-reported prompt tokens and byte-estimated pseudo-token counts for one
// plugin instance. Reads on the Produce hot path are a single lock-free atomic
// load.
type promptScaleCalibrator struct {
	mu        sync.Mutex // guards avgRaw, avgActual, and samples
	avgRaw    float64
	avgActual float64
	samples   int
	_         [64]byte // keep published off the 64-byte mutex cache line regardless of alignment
	// published stores math.Float64bits of the active scale factor. Starts at 1.0
	// and updates once samples reaches calibrationMinSamples.
	published atomic.Uint64
}

func newPromptScaleCalibrator() *promptScaleCalibrator {
	c := &promptScaleCalibrator{}
	c.published.Store(math.Float64bits(1.0))
	return c
}

// scale returns the currently published prompt-token scale factor (1.0 before
// warmup, within [calibrationMinScale, calibrationMaxScale] thereafter).
func (c *promptScaleCalibrator) scale() float64 {
	return math.Float64frombits(c.published.Load())
}

// observe folds one completed text-only prompt observation into the calibrator.
// rawPseudoTokens must be the unscaled byte-packed pseudo-token count so the
// estimator never feeds back on its own scale factor.
func (c *promptScaleCalibrator) observe(rawPseudoTokens, actualPromptTokens int) {
	if rawPseudoTokens < calibrationMinRawTokens || actualPromptTokens <= 0 {
		return
	}
	ratio := float64(actualPromptTokens) / float64(rawPseudoTokens)
	if ratio < calibrationMinScale || ratio > calibrationMaxScale {
		return
	}
	weight := min(float64(rawPseudoTokens), calibrationMaxSampleWeight)

	c.mu.Lock()
	defer c.mu.Unlock()
	c.samples = min(c.samples+1, calibrationWindow)
	alpha := 1.0 / float64(c.samples)
	c.avgRaw += alpha * (weight - c.avgRaw)
	c.avgActual += alpha * (weight*ratio - c.avgActual)
	if c.samples >= calibrationMinSamples && c.avgRaw > 0 {
		bits := math.Float64bits(min(max(c.avgActual/c.avgRaw, calibrationMinScale), calibrationMaxScale))
		if c.published.Load() != bits {
			c.published.Store(bits)
		}
	}
}

// calibratingPlugin wraps Plugin when backend is estimate and
// estimate.calibratePromptTokens is true. Only the wrapper implements
// fwkrh.ResponseBodyProcessor so disabled deployments and other backends add
// no response-body streaming hook in Director.HandleResponseBody.
type calibratingPlugin struct {
	*Plugin
}

var (
	_ fwkrh.DataProducer                = (*calibratingPlugin)(nil)
	_ plugin.ConsumerPlugin             = (*calibratingPlugin)(nil)
	_ fwkrh.TimeoutAwareProducer        = (*calibratingPlugin)(nil)
	_ datalayer.Registrant              = (*calibratingPlugin)(nil)
	_ fwkrh.ResponseBodyProcessor       = (*calibratingPlugin)(nil)
	_ fwkrh.ResponseBodyEndOfStreamOnly = (*calibratingPlugin)(nil)
)

// ResponseBodyEndOfStreamOnly implements fwkrh.ResponseBodyEndOfStreamOnly so
// the Director invokes ResponseBody only at EndOfStream and avoids per-chunk
// overhead and async response-body queues on streamed responses.
func (*calibratingPlugin) ResponseBodyEndOfStreamOnly() bool {
	return true
}

// ResponseBody implements fwkrh.ResponseBodyProcessor. On a naturally completed
// successful EndOfStream response that carries positive prompt token usage, it
// updates the calibrator from the raw unscaled pseudo-token count retained on
// InferenceRequestBody.TokenizedRequest (preserved by ResponsePhaseView).
func (c *calibratingPlugin) ResponseBody(_ context.Context, request *scheduling.InferenceRequest, response *fwkrh.Response, _ *datalayer.EndpointMetadata) {
	if c.calibrator == nil || request == nil || request.Body == nil || request.Body.TokenizedRequest == nil || response == nil {
		return
	}
	if !response.EndOfStream || response.TerminationCause != fwkrh.TerminationCauseNatural {
		return
	}
	if response.IsErrorResponse() {
		return
	}
	if response.Usage.PromptTokens <= 0 {
		return
	}
	tp := request.Body.TokenizedRequest
	if !finitePositive(tp.PromptTokenScale) || len(tp.Prompts) != 1 || len(tp.Prompts[0].MultiModalFeatures) != 0 {
		return
	}
	c.calibrator.observe(len(tp.Prompts[0].TokenIDs), response.Usage.PromptTokens)
}

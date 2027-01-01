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

// Package tokenizer provides a DataProducer plugin that tokenizes the request
// prompt and publishes the result on InferenceRequestBody.TokenizedRequest for
// downstream consumers (scorers, filters, other data producers).
package tokenizer

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"time"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/tokenization"
	tokenizerTypes "github.com/llm-d/llm-d-router/pkg/kvcache/tokenization/types"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/trace"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	mmobs "github.com/llm-d/llm-d-router/pkg/epp/framework/common/observability/multimodal"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	rhplugins "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/util/sessionaffinity"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

type tokenizer interface {
	Render(ctx context.Context, payload fwkrequest.RequestPayload) ([][]uint32, [][]tokenizerTypes.Offset, error)
	RenderChat(ctx context.Context, payload fwkrequest.RequestPayload) ([]uint32, *tokenization.MultiModalFeatures, error)
	RenderMessages(ctx context.Context, payload fwkrequest.RequestPayload) ([]uint32, *tokenization.MultiModalFeatures, error)
	RenderResponses(ctx context.Context, payload fwkrequest.RequestPayload) ([]uint32, *tokenization.MultiModalFeatures, error)
}

const (
	// PluginType is the canonical type name used to register the plugin.
	PluginType = "token-producer"

	tokenizedPromptKeyID = "TokenizedPrompt"
)

// Backend identifiers, used by the 'backend' config field and reported on the
// tokenize span and by Plugin.Backend.
const (
	BackendVLLM        = "vllm"
	BackendEstimate    = "estimate"
	BackendPassthrough = "passthrough"
)

// ProducedData attribute keys and values published by token-producer for
// Level-2 consumer dependency matching.
const (
	// AttrBackend names the configured token-producer backend.
	AttrBackend = "backend"
	// AttrExactTokens reports whether the configured backend emits exact
	// engine token IDs ("true") rather than byte-packed estimates ("false").
	AttrExactTokens  = "exact_tokens"
	ExactTokensTrue  = "true"
	ExactTokensFalse = "false"
)

// resultSkippedNoTokens marks a tokenize span whose backend returned no tokens,
// distinguishing it from a span missing attributes for any other reason.
const resultSkippedNoTokens = "skipped_no_tokens"

// resultSkippedCircuitOpen marks a tokenize span whose render call the circuit breaker skipped.
const resultSkippedCircuitOpen = "skipped_circuit_open"

var TokenizedPromptDataKey = plugin.NewDataKey(tokenizedPromptKeyID, PluginType)

// tokenizerPluginConfig holds the configuration for the tokenizer plugin.
//
// Backend selection: 'backend' names the backend explicitly. Without it, the
// backend is inferred: `vllm` or `modelName` selects the vLLM HTTP /render
// backend, `estimate` selects the tokenizer-free byte-packing backend, which is
// also the zero-config default when neither is set.
type tokenizerPluginConfig struct {
	// Backend selects the backend ("vllm", "passthrough", or "estimate"); when
	// set, all backend-specific fields must match it.
	Backend string `json:"backend,omitempty"`
	// VLLM configures the vLLM /render backend.
	VLLM *vllmConfig `json:"vllm,omitempty"`
	// Estimate selects the tokenizer-free byte-packing backend; mutually
	// exclusive with 'vllm' and needs no 'modelName'.
	Estimate *estimateConfig `json:"estimate,omitempty"`
	// ModelName is used for startup probes, native gRPC text, and legacy Messages.
	// Native HTTP rendering keeps the effective model, including aliases and adapters.
	ModelName string `json:"modelName"`
}

// estimateConfig configures the estimation backend. Empty fields use built-in defaults.
type estimateConfig struct {
	// Image tunes multimodal image placeholder-token estimation.
	Image *imageEstimateConfig `json:"image,omitempty"`
	// Video tunes multimodal video placeholder-token estimation.
	Video *videoEstimateConfig `json:"video,omitempty"`
	// Audio tunes multimodal audio placeholder-token estimation.
	Audio *audioEstimateConfig `json:"audio,omitempty"`
	// MaxMultimodalTokens bounds the placeholder tokens of all multimodal assets
	// in one request. Zero uses defaultMaxMultimodalTokens; it cannot exceed
	// maxEstimatedPromptTokens.
	MaxMultimodalTokens int `json:"maxMultimodalTokens,omitempty"`
	// CalibratePromptTokens enables online prompt token-count calibration from
	// completed response usage.PromptTokens. Defaults to false.
	CalibratePromptTokens bool `json:"calibratePromptTokens,omitempty"`
}

// maxMMTokens returns the configured multimodal placeholder budget, or zero when
// unset so the backend applies its default.
func (c *estimateConfig) maxMMTokens() int {
	if c == nil {
		return 0
	}
	return c.MaxMultimodalTokens
}

// validate checks the estimate configuration, returning the first invalid
// setting. Zero is valid everywhere and selects a built-in default.
func (c *estimateConfig) validate() error {
	if c == nil {
		return nil
	}
	if c.MaxMultimodalTokens < 0 {
		return fmt.Errorf("estimate.maxMultimodalTokens must be non-negative, got %d", c.MaxMultimodalTokens)
	}
	if c.MaxMultimodalTokens > maxEstimatedPromptTokens {
		return fmt.Errorf("estimate.maxMultimodalTokens must not exceed %d, got %d", maxEstimatedPromptTokens, c.MaxMultimodalTokens)
	}
	if c.Video != nil && c.Video.MaxVideoTokens < 0 {
		return fmt.Errorf("estimate.video.maxVideoTokens must be non-negative, got %d", c.Video.MaxVideoTokens)
	}
	if c.Audio != nil && c.Audio.MaxAudioTokens < 0 {
		return fmt.Errorf("estimate.audio.maxAudioTokens must be non-negative, got %d", c.Audio.MaxAudioTokens)
	}
	return nil
}

// audioEstimateConfig tunes how an audio's placeholder-token count is estimated:
// min(durationSeconds*tokensPerSecond, maxAudioTokens) + overheadTokens. Clip
// duration is resolved per clip rather than configured: the
// x-llm-d-audio-duration-seconds header wins, then the payload itself, then
// defaultDuration.
type audioEstimateConfig struct {
	// TokensPerSecond is the placeholder tokens per second of audio, 25 for
	// gemma4 and 13 for Qwen3-Omni.
	TokensPerSecond float64 `json:"tokensPerSecond,omitempty"`
	// OverheadTokens is the fixed prompt template + text token overhead added
	// to every audio estimate.
	OverheadTokens int `json:"overheadTokens,omitempty"`
	// DefaultBytesPerSecond converts a payload length to seconds when the clip is
	// not PCM WAV, whose own header carries an exact byte rate, and the request
	// does not carry an x-llm-d-audio-bytes-per-second header either.
	DefaultBytesPerSecond int `json:"defaultBytesPerSecond,omitempty"`
	// DefaultDuration is the clip length in seconds used when neither the header
	// nor the payload provides one, as for a clip referenced by URL.
	DefaultDuration float64 `json:"defaultDuration,omitempty"`
	// MaxAudioTokens caps the audio tower's tokens for a clip, before the
	// overhead is added, so it matches the model's own limit (750 for gemma4).
	// Zero means no per-clip cap; estimate.maxMultimodalTokens still bounds the
	// request.
	MaxAudioTokens int `json:"maxAudioTokens,omitempty"`
}

// imageEstimateConfig tunes how an image's placeholder-token count is estimated.
// Empty fields fall back to built-in defaults (dynamic mode, 640x360, factor 1024).
type imageEstimateConfig struct {
	// Mode selects "dynamic" (width*height/factor) or "static" (a constant count).
	Mode string `json:"mode,omitempty"`
	// DefaultResolution is the fallback resolution for dynamic mode when an
	// image's dimensions cannot be decoded.
	DefaultResolution *resolution `json:"defaultResolution,omitempty"`
	// Static configures the static (constant per-image) mode.
	Static *staticImageConfig `json:"static,omitempty"`
	// Dynamic configures the dynamic (pixels/factor) mode.
	Dynamic *dynamicImageConfig `json:"dynamic,omitempty"`
}

// staticImageConfig is the static-mode parameter.
type staticImageConfig struct {
	// StaticToken is the per-image placeholder count.
	StaticToken int `json:"staticToken,omitempty"`
}

// dynamicImageConfig is the dynamic-mode parameter.
type dynamicImageConfig struct {
	// Factor maps pixels to placeholder tokens (width*height/factor).
	Factor int `json:"factor,omitempty"`
}

// resolution is an image or video-frame width/height in pixels.
type resolution struct {
	Width  int `json:"width"`
	Height int `json:"height"`
}

// videoEstimateConfig tunes how a video's placeholder-token count is estimated:
// min(frames * tokensPerFrame, maxVideoTokens). Empty fields fall back to
// built-in defaults. qwen3 is dynamic tokens-per-frame + sampled frames; gemma4
// is static tokens-per-frame + strided frames. Duration and resolution are not
// decoded from the video; they come from these fields.
type videoEstimateConfig struct {
	// DefaultResolution is the per-frame resolution used for dynamic
	// tokens-per-frame.
	DefaultResolution *resolution `json:"defaultResolution,omitempty"`
	// DefaultDuration is the video length in seconds used for frame counting.
	DefaultDuration float64 `json:"defaultDuration,omitempty"`
	// TokensPerFrame configures the per-frame placeholder count.
	TokensPerFrame *tokensPerFrameConfig `json:"tokensPerFrame,omitempty"`
	// Frames configures how many frames are sampled from the video.
	Frames *framesConfig `json:"frames,omitempty"`
	// MaxVideoTokens caps the total placeholder count. Zero means no per-video
	// cap; estimate.maxMultimodalTokens still bounds the request.
	MaxVideoTokens int `json:"maxVideoTokens,omitempty"`
}

// tokensPerFrameConfig configures the per-frame placeholder count.
type tokensPerFrameConfig struct {
	// Mode selects "dynamic" (width*height/factor) or "static" (a constant count).
	Mode string `json:"mode,omitempty"`
	// Static configures the static (constant per-frame) mode.
	Static *tokensPerFrameStaticMode `json:"static,omitempty"`
	// Dynamic configures the dynamic (pixels/factor) mode.
	Dynamic *tokensPerFrameDynamicMode `json:"dynamic,omitempty"`
}

// tokensPerFrameStaticMode is the static-mode parameter.
type tokensPerFrameStaticMode struct {
	// NumTokensPerFrame is the per-frame placeholder count.
	NumTokensPerFrame int `json:"numTokensPerFrame,omitempty"`
}

// tokensPerFrameDynamicMode is the dynamic-mode parameter.
type tokensPerFrameDynamicMode struct {
	// Factor maps a frame's pixels to placeholder tokens (width*height/factor).
	Factor int `json:"factor,omitempty"`
}

// framesConfig configures how many frames are counted from a video. MinFrames
// and MaxFrames clamp the count in both modes; the mode sub-structs hold the
// mode-specific knobs.
type framesConfig struct {
	// Mode selects "sampled" (duration*sampleFPS) or "strided"
	// (duration*sourceFPS/frameStride).
	Mode string `json:"mode,omitempty"`
	// MinFrames floors the frame count. Zero means no floor.
	MinFrames int `json:"minFrames,omitempty"`
	// MaxFrames caps the frame count. Zero means uncapped.
	MaxFrames int `json:"maxFrames,omitempty"`
	// Sampled configures the sampled (duration*sampleFPS) mode.
	Sampled *framesSampledMode `json:"sampled,omitempty"`
	// Strided configures the strided (duration*sourceFPS/frameStride) mode.
	Strided *framesStridedMode `json:"strided,omitempty"`
}

// framesSampledMode configures the sampled frame-count mode.
type framesSampledMode struct {
	// SampleFPS is the sampling rate.
	SampleFPS float64 `json:"sampleFPS,omitempty"`
	// TemporalPatchSize merges every N sampled frames into one token group,
	// modeling temporal patch merging (e.g. qwen3-vl uses 2). Values < 2 apply
	// no merging.
	TemporalPatchSize int `json:"temporalPatchSize,omitempty"`
}

// framesStridedMode configures the strided frame-count mode.
type framesStridedMode struct {
	// DefaultSourceFPS is the fallback source frame rate, used when the
	// x-llm-d-video-fps header is absent.
	DefaultSourceFPS float64 `json:"defaultSourceFPS,omitempty"`
	// FrameStride keeps every Nth source frame.
	FrameStride int `json:"frameStride,omitempty"`
}

// resolveBackend returns the configured backend and validates that all
// backend-specific fields match it. When 'backend' is unset, the backend is
// inferred from 'vllm', 'modelName', and 'estimate'.
func (c *tokenizerPluginConfig) resolveBackend() (string, error) {
	if c.Backend != "" {
		switch c.Backend {
		case BackendVLLM:
			if c.Estimate != nil {
				return "", fmt.Errorf("'backend' is %q but 'estimate' is set", BackendVLLM)
			}
			if c.ModelName == "" {
				return "", fmt.Errorf("'modelName' must be specified when 'backend' is %q", BackendVLLM)
			}
			return BackendVLLM, nil
		case BackendEstimate:
			if c.VLLM != nil || c.ModelName != "" {
				return "", fmt.Errorf("'backend' is %q but 'vllm' or 'modelName' is set", BackendEstimate)
			}
			return BackendEstimate, nil
		case BackendPassthrough:
			if c.VLLM != nil || c.ModelName != "" || c.Estimate != nil {
				return "", fmt.Errorf("'backend' is %q but 'vllm', 'modelName', or 'estimate' is set", BackendPassthrough)
			}
			return BackendPassthrough, nil
		default:
			return "", fmt.Errorf("'backend' must be %q, %q, or %q, got %q", BackendEstimate, BackendPassthrough, BackendVLLM, c.Backend)
		}
	}
	if c.Estimate != nil && (c.VLLM != nil || c.ModelName != "") {
		return "", errors.New("only one of 'estimate' or 'vllm' may be set")
	}
	// modelName is required only by the real-tokenizer backend; the zero-config
	// path selects the estimate backend, which needs none.
	if c.VLLM != nil || c.ModelName != "" {
		if c.ModelName == "" {
			return "", errors.New("'modelName' must be specified")
		}
		return BackendVLLM, nil
	}
	return BackendEstimate, nil
}

// PluginFactory is the factory function for the tokenizer plugin.
func PluginFactory(name string, rawParameters *json.Decoder, handle plugin.Handle) (plugin.Plugin, error) {
	config := tokenizerPluginConfig{}

	if rawParameters != nil {
		if err := rawParameters.Decode(&config); err != nil {
			return nil, fmt.Errorf("failed to parse the parameters of the '%s' plugin - %w", PluginType, err)
		}
	}

	if _, err := config.resolveBackend(); err != nil {
		return nil, fmt.Errorf("invalid configuration for '%s' plugin: %w", PluginType, err)
	}
	if config.Estimate != nil && config.Estimate.Image != nil {
		if m := config.Estimate.Image.Mode; m != "" && m != imageModeDynamic && m != imageModeStatic {
			return nil, fmt.Errorf("invalid configuration for '%s' plugin: estimate.image.mode must be %q or %q", PluginType, imageModeDynamic, imageModeStatic)
		}
	}
	if config.Estimate != nil && config.Estimate.Video != nil {
		vid := config.Estimate.Video
		if vid.TokensPerFrame != nil {
			if m := vid.TokensPerFrame.Mode; m != "" && m != videoTPFModeDynamic && m != videoTPFModeStatic {
				return nil, fmt.Errorf("invalid configuration for '%s' plugin: estimate.video.tokensPerFrame.mode must be %q or %q", PluginType, videoTPFModeDynamic, videoTPFModeStatic)
			}
		}
		if vid.Frames != nil {
			if m := vid.Frames.Mode; m != "" && m != videoFramesModeSampled && m != videoFramesModeStrided {
				return nil, fmt.Errorf("invalid configuration for '%s' plugin: estimate.video.frames.mode must be %q or %q", PluginType, videoFramesModeSampled, videoFramesModeStrided)
			}
		}
	}

	p, err := NewPlugin(handle.Context(), name, &config)
	if err != nil {
		return nil, err
	}
	if p.calibrator != nil {
		return &calibratingPlugin{Plugin: p}, nil
	}

	return p, nil
}

// NewPlugin constructs the backend named by 'backend', or the one the
// configuration implies without it: vllm /render (selected by 'vllm' or
// 'modelName'), or estimate byte-packing (the default when neither is set).
// Callers that want the conditional ResponseBodyProcessor hook for
// estimate.calibratePromptTokens should construct the plugin via PluginFactory.
func NewPlugin(ctx context.Context, name string, config *tokenizerPluginConfig) (*Plugin, error) {
	backendName, err := config.resolveBackend()
	if err != nil {
		return nil, fmt.Errorf("invalid configuration for '%s' plugin: %w", PluginType, err)
	}
	if err := config.Estimate.validate(); err != nil {
		return nil, fmt.Errorf("invalid configuration for '%s' plugin: %w", PluginType, err)
	}
	var backend tokenInputProducer
	var endpointPicker *discoveredEndpointPicker
	var calibrator *promptScaleCalibrator
	switch backendName {
	case BackendVLLM:
		cfg := config.VLLM
		if cfg == nil {
			cfg = &vllmConfig{}
		}
		renderer, err := newVLLMHTTPRenderer(cfg)
		if err != nil {
			return nil, fmt.Errorf("failed to initialize vLLM HTTP renderer for '%s' plugin - %w", PluginType, err)
		}
		renderer.pluginName = name
		registerRenderMetrics()
		for path := range renderer.breakers {
			renderCircuitOpen.WithLabelValues(PluginType, name, path).Set(0)
		}
		legacyMessages, err := configureLegacyMessages(ctx, name, cfg.MessagesRenderMode)
		if err != nil {
			return nil, err
		}
		legacyResponses, err := configureLegacyResponses(ctx, name, cfg.ResponsesRenderMode)
		if err != nil {
			return nil, err
		}
		backend = renderBackend{
			tk: renderer, modelName: config.ModelName,
			legacyMessages: legacyMessages, legacyResponses: legacyResponses,
			warmupAuth: reqcommon.VLLMAPIKeyAuthorization(),
		}
		endpointPicker, _ = renderer.endpointPicker.(*discoveredEndpointPicker)
		if endpointPicker != nil && endpointPicker.config.DiscoverModelLimits {
			go endpointPicker.watchModelLimits(ctx, renderer.client, config.ModelName)
		}
	case BackendPassthrough:
		backend = passthroughBackend{}
	default:
		if config.Estimate != nil && config.Estimate.CalibratePromptTokens {
			calibrator = newPromptScaleCalibrator()
		}
		backend = estimateBackend{
			img: newImageEstimator(config.Estimate), vid: newVideoEstimator(config.Estimate),
			aud: newAudioEstimator(config.Estimate), maxMMTokens: config.Estimate.maxMMTokens(),
			calibrator: calibrator,
		}
	}

	typedName := plugin.TypedName{Type: PluginType, Name: name}
	p := &Plugin{
		typedName:   typedName,
		backend:     backend,
		backendName: backendName,
		dk:          TokenizedPromptDataKey.WithNonEmptyProducerName(name),
		calibrator:  calibrator,
	}
	if endpointPicker != nil {
		p.endpointDiscovery = newEndpointDiscoveryHandler(typedName, endpointPicker)
		if lb := endpointPicker.config.LoadBalancer; lb != nil && lb.Type == sessionAffinityLoadBalancerType {
			sessionConfig := sessionaffinity.SessionIDConfig{Sources: lb.Sources}
			sessionConfig.ApplyDefaults()
			p.sessionSources = sessionConfig.Sources
		}
	}
	if w, ok := backend.(warmer); ok {
		go w.warmup(ctx)
	}
	return p, nil
}

// Plugin tokenizes the prompt in the incoming request and writes the result to
// InferenceRequestBody.TokenizedRequest for downstream DataProducer / scoring plugins.
type Plugin struct {
	typedName plugin.TypedName
	backend   tokenInputProducer
	// backendName identifies the configured backend on the tokenize span.
	backendName       string
	dk                plugin.DataKey
	endpointDiscovery *endpointDiscoveryHandler
	sessionSources    []sessionaffinity.SessionIDSource
	calibrator        *promptScaleCalibrator
}

// compile-time assertions.
var (
	_ fwkrh.DataProducer         = &Plugin{}
	_ plugin.ConsumerPlugin      = &Plugin{}
	_ fwkrh.TimeoutAwareProducer = &Plugin{}
	_ datalayer.Registrant       = &Plugin{}
)

// TypedName returns the typed name of the plugin.
func (p *Plugin) TypedName() plugin.TypedName {
	return p.typedName
}

// Backend returns the configured backend identifier (BackendVLLM,
// BackendPassthrough, or BackendEstimate).
func (p *Plugin) Backend() string {
	return p.backendName
}

// exactTokensAttr returns ExactTokensTrue for backends that emit exact engine
// token IDs and ExactTokensFalse otherwise (fail-closed for unknown backends).
func (p *Plugin) exactTokensAttr() string {
	switch p.backendName {
	case BackendVLLM, BackendPassthrough:
		return ExactTokensTrue
	default:
		return ExactTokensFalse
	}
}

// Consumes declares request attributes used for render session affinity.
func (p *Plugin) Consumes() plugin.DataDependencies {
	return sessionaffinity.SourcesConsumes(p.sessionSources)
}

// Produces returns the data keys this plugin produces, along with the
// configured backend name and exact_tokens capability attribute for Level-2
// consumer dependency validation.
func (p *Plugin) Produces() map[plugin.DataKey]any {
	return map[plugin.DataKey]any{
		p.dk: plugin.ProducedData{
			Type: fwkrequest.TokenizedRequest{},
			Attributes: map[string]string{
				AttrBackend:     p.backendName,
				AttrExactTokens: p.exactTokensAttr(),
			},
		},
	}
}

// RegisterDependencies wires discovery-backed renderers to endpoint lifecycle events.
func (p *Plugin) RegisterDependencies(r datalayer.Registrar) error {
	if p.endpointDiscovery == nil {
		return nil
	}
	return r.Register(datalayer.PendingRegistration{
		Owner:         p.TypedName(),
		SourceType:    sourcenotifications.EndpointNotificationSourceType,
		Extractor:     p.endpointDiscovery,
		DefaultSource: sourcenotifications.NewEndpointDataSource(sourcenotifications.EndpointNotificationSourceType, sourcenotifications.EndpointNotificationSourceType),
	})
}

// ProduceTimeout surfaces the backend's render timeout when it manages one, so
// the director extends the data-producer budget past its default. Returns 0 to
// keep the default (e.g. the estimate backend, which is in-memory).
func (p *Plugin) ProduceTimeout() time.Duration {
	if ta, ok := p.backend.(timeoutAware); ok {
		return ta.produceTimeout()
	}
	return 0
}

// Produce derives the request's TokenizedRequest via the configured backend and
// stores it on the body. Skips when one is already present, when the EPP does
// not see the body, when the vllm backend receives an in-process PromptTokens
// on ctx (for example from the Coordinator render step), or when the request
// carries prompt token IDs of its own (see expandedGeneratePrompt and
// clientPromptTokenIDs); errors propagate to the Director, which logs and
// continues.
//
// The tokenize span opens below the skip paths, so it is emitted only when the
// backend is invoked.
func (p *Plugin) Produce(ctx context.Context, request *scheduling.InferenceRequest, _ []scheduling.Endpoint) error {
	if request.Body == nil {
		return errors.New("request body is nil")
	}
	if request.Body.RenderRequest || request.Body.HeadersOnly {
		return nil
	}
	if completion := request.Body.Completions; completion != nil && completion.HasPromptEmbeds {
		// Text token IDs only describe part of a mixed completion request.
		return nil
	}
	if request.Body.TokenizedRequest != nil {
		// A parser (e.g. vLLM gRPC) may pre-populate tokens without a salt;
		// ensure cache-salt isolation still applies on the skip path.
		if request.Body.TokenizedRequest.CacheSalt == "" {
			request.Body.TokenizedRequest.CacheSalt = CacheSaltFromBody(request.Body)
		}
		return nil
	}
	// Restrict context-carried rendered prompts to the vllm backend so estimate
	// (byte-packed pseudo-tokens) and passthrough (wire-only tokens) keep exact
	// routing parity with remote-gateway mode.
	if p.backendName == BackendVLLM {
		if preTokenized := reqcommon.PreTokenizedPromptFromContext(ctx); preTokenized != nil {
			tp := &fwkrequest.TokenizedRequest{
				Prompts:   []fwkrequest.PromptTokens{*preTokenized},
				CacheSalt: CacheSaltFromBody(request.Body),
			}
			request.Body.TokenizedRequest = tp
			if v := log.FromContext(ctx).V(logging.DEBUG); v.Enabled() {
				v.Info("using context-carried pre-tokenized prompt",
					"tokenCount", tp.TokenCount(), "mmFeatures", len(preTokenized.MultiModalFeatures))
			}
			return nil
		}
	}
	if tp := expandedGeneratePrompt(ctx, request); tp != nil {
		request.Body.TokenizedRequest = tp
		return nil
	}
	arrays, ignored := clientPromptTokenIDs(request.Body)
	if arrays != nil {
		tp := fwkrequest.NewTokenizedRequest(arrays)
		tp.CacheSalt = CacheSaltFromBody(request.Body)
		request.Body.TokenizedRequest = tp
		log.FromContext(ctx).V(logging.DEBUG).Info("using client-supplied prompt token IDs", "tokenCount", tp.TokenCount())
		return nil
	}
	if ignored != "" {
		log.FromContext(ctx).V(logging.DEBUG).Info("ignoring client-supplied prompt token IDs, rendering", "reason", ignored)
	}

	if session := sessionaffinity.ResolveSessionID(ctx, request, p.sessionSources); session != "" {
		ctx = context.WithValue(ctx, renderAffinityKeyCtxKey{}, request.TargetModel+"\x00"+session)
	}
	ctx = withMMMetadata(ctx, parseMMMetadataHeaders(request.Headers))
	if auth, ok := metadata.GetLowerCaseHeaderValue(request.Headers, "authorization"); ok {
		ctx = withAuthHeader(ctx, auth)
	}

	ctx, span := tracing.Tracer(rhplugins.TracerScope).Start(ctx, "tokenize",
		trace.WithSpanKind(trace.SpanKindInternal),
	)
	defer span.End()
	// On the default (tracing-disabled) path Start returns a non-recording span;
	// skip attribute construction, which walks the request's multimodal features.
	tracingActive := span.IsRecording()
	if tracingActive {
		attrs := []attribute.KeyValue{
			semconv.LLMDEPPTokenProducerBackend(p.backendName),
		}
		if request.TargetModel != "" {
			attrs = append(attrs, semconv.GenAIRequestModel(request.TargetModel))
		}
		if clientRequestID := request.Headers[reqcommon.RequestIDHeaderKey]; clientRequestID != "" {
			attrs = append(attrs, semconv.GenAIRequestID(clientRequestID))
		}
		span.SetAttributes(attrs...)
	}

	tp, err := p.backend.produce(ctx, request.Body)
	if errors.Is(err, errRenderCircuitOpen) {
		// Returning no tokens instead of an error lets producers that require
		// the tokenized prompt run and take their no-token path.
		if tracingActive {
			span.SetAttributes(semconv.LLMDEPPTokenProducerResult(resultSkippedCircuitOpen))
		}
		return nil
	}
	if err != nil && !errors.Is(err, errUnsupportedBody) {
		span.SetStatus(codes.Error, err.Error())
		return err
	}
	if tp == nil || (tp.TokenCount() == 0 && !hasMultiModalFeatures(tp)) {
		if tracingActive {
			span.SetAttributes(semconv.LLMDEPPTokenProducerResult(resultSkippedNoTokens))
		}
		return nil
	}
	tp.CacheSalt = CacheSaltFromBody(request.Body)
	request.Body.TokenizedRequest = tp

	if tracingActive {
		span.SetAttributes(append(mmobs.SpanAttributes(request),
			semconv.LLMDEPPTokenProducerTokenCount(tp.TokenCount()),
		)...)
	}
	return nil
}

// hasMultiModalFeatures reports whether any prompt of tp carries a multimodal
// feature, which keeps a TokenizedRequest worth storing without token IDs.
func hasMultiModalFeatures(tp *fwkrequest.TokenizedRequest) bool {
	for _, p := range tp.Prompts {
		if len(p.MultiModalFeatures) > 0 {
			return true
		}
	}
	return false
}

// convertMMFeaturesToUpstream flattens the kv-cache map-shaped multimodal
// metadata into a flat list sorted by placeholder offset so consumers see
// items in prompt order. Returns nil when no content is present.
func convertMMFeaturesToUpstream(src *tokenization.MultiModalFeatures) []fwkrequest.MultiModalFeature {
	if src == nil || len(src.MMHashes) == 0 {
		return nil
	}

	var items []fwkrequest.MultiModalFeature
	for modality, hashes := range src.MMHashes {
		ranges, ok := src.MMPlaceholders[modality]
		if !ok {
			continue
		}
		n := len(hashes)
		if len(ranges) < n {
			n = len(ranges)
		}
		for i := 0; i < n; i++ {
			items = append(items, fwkrequest.MultiModalFeature{
				Modality: reqcommon.Modality(modality),
				Hash:     hashes[i],
				Offset:   ranges[i].Offset,
				Length:   ranges[i].Length,
			})
		}
	}
	if len(items) == 0 {
		return nil
	}
	sort.Slice(items, func(i, j int) bool { return items[i].Offset < items[j].Offset })
	return items
}

// ConvertMMFeaturesFromUpstream regroups the flat list of multimodal features
// back into the kv-cache map-shape expected by kvblock.ComputeBlockExtraFeatures.
// Features without a hash are excluded: hashing an empty identity contributes
// only position bytes, so prompts with different media would collide on those
// blocks (issue #4155). Their spans revert to the featureless block hash.
func ConvertMMFeaturesFromUpstream(features []fwkrequest.MultiModalFeature) (map[string][]string, map[string][]kvblock.PlaceholderRange) {
	if len(features) == 0 {
		return nil, nil
	}
	hashes := make(map[string][]string)
	ranges := make(map[string][]kvblock.PlaceholderRange)
	for _, f := range features {
		if f.Hash == "" {
			continue
		}
		k := string(f.Modality)
		hashes[k] = append(hashes[k], f.Hash)
		ranges[k] = append(ranges[k], kvblock.PlaceholderRange{
			Offset: f.Offset,
			Length: f.Length,
		})
	}
	return hashes, ranges
}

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

package server

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"slices"
	"sync"

	"github.com/go-chi/chi/v5"
	"github.com/go-chi/chi/v5/middleware"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

const (
	callbackProbeDrainLimit  = 4096
	pathSGLangServerInfo     = "/server_info"
	pathSGLangModelInfo      = "/model_info"
	pathSGLangHealth         = "/health"
	pathSGLangHealthGenerate = "/health_generate"
	pathSGLangAbort          = "/abort_request"
	sglangRID                = "rid"
)

type sglangModelInfo struct {
	ServedModelName string `json:"served_model_name"`
}

// Only expose OpenAI request settings and inline system support to the frontend.
type sglangServerInfo struct {
	AllowAutoTruncate                   *bool                      `json:"allow_auto_truncate,omitempty"`
	CompletionTemplate                  *string                    `json:"completion_template,omitempty"`
	ContextLength                       *uint64                    `json:"context_length,omitempty"`
	DefaultChatTemplateKwargs           map[string]json.RawMessage `json:"default_chat_template_kwargs,omitempty"`
	EnableCacheReport                   *bool                      `json:"enable_cache_report,omitempty"`
	IncrementalStreamingOutput          *bool                      `json:"incremental_streaming_output,omitempty"`
	SupportsMistralCommonThinking       *bool                      `json:"supports_mistral_common_thinking,omitempty"`
	ReasoningParser                     *string                    `json:"reasoning_parser,omitempty"`
	ReturnInputIDs                      *bool                      `json:"return_input_ids,omitempty"`
	ReturnOutputIDs                     *bool                      `json:"return_output_ids,omitempty"`
	SamplingDefaults                    *string                    `json:"sampling_defaults,omitempty"`
	ServedModelName                     *string                    `json:"served_model_name,omitempty"`
	StreamResponseDefaultIncludeUsage   *bool                      `json:"stream_response_default_include_usage,omitempty"`
	TokenizerMetricsCustomLabelsHeader  *string                    `json:"tokenizer_metrics_custom_labels_header,omitempty"`
	TokenizerMetricsAllowedCustomLabels []string                   `json:"tokenizer_metrics_allowed_custom_labels,omitempty"`
	ToolCallParser                      *string                    `json:"tool_call_parser,omitempty"`
	SupportsInlineSystem                *bool                      `json:"supports_inline_system,omitempty"`
}

type ridBucket struct {
	first *sglangCallbackRequest
	rest  []*sglangCallbackRequest
}

type sglangCallbackRequest struct {
	cancel context.CancelFunc
}

type sglangCallback struct {
	server  *Server
	gateway *gateway.Client
	mu      sync.Mutex
	all     map[*sglangCallbackRequest]struct{}
	byRID   map[string]ridBucket
}

func (s *Server) sglangCallbackHandler(gw *gateway.Client) http.Handler {
	callback := &sglangCallback{
		server:  s,
		gateway: gw,
		all:     make(map[*sglangCallbackRequest]struct{}),
		byRID:   make(map[string]ridBucket),
	}
	r := chi.NewRouter()
	r.Use(middleware.Recoverer)
	r.Post(reqcommon.PathSGLangGenerate, callback.generate)
	r.Get(pathSGLangServerInfo, callback.serverInfo)
	r.Get(pathSGLangModelInfo, callback.modelInfo)
	r.Get(pathSGLangHealth, s.handleHealth)
	r.Get(pathSGLangHealthGenerate, callback.healthGenerate)
	r.Post(pathSGLangAbort, callback.abort)
	return otelHandler(r)
}

func (c *sglangCallback) generate(w http.ResponseWriter, r *http.Request) {
	c.server.serveInference(w, r, c)
}

func (c *sglangCallback) execute(parent context.Context, w *countingResponseWriter, req *pipeline.RequestContext) error {
	var ids []string
	value, _ := reqcommon.FieldValue(req.Body, sglangRID)
	switch rid := value.(type) {
	case nil:
	case string:
		ids = append(ids, rid)
	case []any:
		for _, value := range rid {
			id, ok := value.(string)
			if !ok {
				return pipeline.ErrBadRequest
			}
			ids = append(ids, id)
		}
	default:
		return pipeline.ErrBadRequest
	}

	ctx, cancel := context.WithCancel(parent)
	request := &sglangCallbackRequest{cancel: cancel}
	c.mu.Lock()
	c.all[request] = struct{}{}
	for _, id := range ids {
		b := c.byRID[id]
		if b.first == nil {
			b.first = request
		} else if b.first != request && !slices.Contains(b.rest, request) {
			b.rest = append(b.rest, request)
		}
		c.byRID[id] = b
	}
	c.mu.Unlock()
	defer func() {
		cancel()
		c.mu.Lock()
		delete(c.all, request)
		for _, id := range ids {
			b := c.byRID[id]
			if b.first == request {
				if len(b.rest) == 0 {
					delete(c.byRID, id)
					continue
				}
				b.first = b.rest[0]
				b.rest = slices.Delete(b.rest, 0, 1)
			} else if i := slices.Index(b.rest, request); i >= 0 {
				b.rest = slices.Delete(b.rest, i, i+1)
			} else {
				continue
			}
			c.byRID[id] = b
		}
		c.mu.Unlock()
	}()

	err := c.server.pipeline.Execute(ctx, req)
	if ctx.Err() != nil && (err == nil || pipeline.IsClientCancellation(ctx, err)) {
		if parent.Err() == nil && w.status == 0 && w.BytesWritten() == 0 {
			w.WriteHeader(http.StatusRequestTimeout)
		}
		return nil
	}
	return err
}

func (c *sglangCallback) abort(w http.ResponseWriter, r *http.Request) {
	limit := c.server.maxRequestBodySize * config.BytesPerMB
	body, err := readRequestBody(r.Body, r.ContentLength, limit)
	if err != nil {
		http.Error(w, reqcommon.ReadRequestBodyErrorMessage, http.StatusBadRequest)
		return
	}
	if int64(len(body)) > limit {
		http.Error(w, "request body too large", http.StatusRequestEntityTooLarge)
		return
	}

	var abort struct {
		RID string `json:"rid"`
		All bool   `json:"abort_all"`
	}
	if err := json.Unmarshal(body, &abort); err != nil || (!abort.All && abort.RID == "") {
		http.Error(w, "abort requires a request ID or abort_all", http.StatusBadRequest)
		return
	}

	c.mu.Lock()
	var cancels []context.CancelFunc
	if abort.All {
		cancels = make([]context.CancelFunc, 0, len(c.all))
		for request := range c.all {
			cancels = append(cancels, request.cancel)
		}
	} else if b := c.byRID[abort.RID]; b.first != nil {
		cancels = make([]context.CancelFunc, 0, 1+len(b.rest))
		cancels = append(cancels, b.first.cancel)
		for _, request := range b.rest {
			cancels = append(cancels, request.cancel)
		}
	}
	c.mu.Unlock()
	for _, cancel := range cancels {
		cancel()
	}
	w.WriteHeader(http.StatusOK)
}

func (c *sglangCallback) modelInfo(w http.ResponseWriter, r *http.Request) {
	c.writeInfo(w, r, pathSGLangModelInfo, &sglangModelInfo{})
}

func (c *sglangCallback) serverInfo(w http.ResponseWriter, r *http.Request) {
	c.writeInfo(w, r, pathSGLangServerInfo, &sglangServerInfo{})
}

func (c *sglangCallback) probeContext(r *http.Request) (context.Context, context.CancelFunc) {
	timeout := c.server.callbackServer.ReadTimeout
	if timeout <= 0 {
		timeout = config.DefaultServerReadTimeout
	}
	return context.WithTimeout(r.Context(), timeout)
}

func drainProbe(body io.Reader) {
	_, _ = io.Copy(io.Discard, io.LimitReader(body, callbackProbeDrainLimit))
}

func (c *sglangCallback) writeInfo(w http.ResponseWriter, r *http.Request, path string, info any) {
	ctx, cancel := c.probeContext(r)
	defer cancel()
	resp, err := c.gateway.GetStreaming(ctx, path, map[string]string{reqcommon.EPPProfileHeaderKey: gateway.PhaseDecode})
	if err != nil {
		serverLog.Error(err, "fetching SGLang worker info")
		w.WriteHeader(http.StatusBadGateway)
		return
	}
	defer resp.Body.Close()
	defer drainProbe(resp.Body)
	if resp.StatusCode != http.StatusOK {
		w.WriteHeader(http.StatusBadGateway)
		return
	}

	if err := json.NewDecoder(io.LimitReader(resp.Body, c.server.maxRequestBodySize*config.BytesPerMB)).Decode(info); err != nil {
		serverLog.Error(err, "decoding SGLang worker info")
		w.WriteHeader(http.StatusBadGateway)
		return
	}
	// sgl-router only loads OpenAI settings when the streaming mode is present.
	if server, ok := info.(*sglangServerInfo); ok && server.IncrementalStreamingOutput == nil {
		serverLog.Error(errors.New("missing incremental_streaming_output"), "decoding SGLang worker info")
		w.WriteHeader(http.StatusBadGateway)
		return
	}
	if model, ok := info.(*sglangModelInfo); ok && model.ServedModelName == "" {
		serverLog.Error(errors.New("missing served_model_name"), "decoding SGLang worker info")
		w.WriteHeader(http.StatusBadGateway)
		return
	}

	w.Header().Set(gateway.ContentTypeHeader, reqcommon.ContentTypeJSON)
	if err := json.NewEncoder(w).Encode(info); err != nil {
		serverLog.Error(err, "writing SGLang worker info")
	}
}

func (c *sglangCallback) healthGenerate(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := c.probeContext(r)
	defer cancel()
	resp, err := c.gateway.GetStreaming(ctx, pathSGLangHealthGenerate, map[string]string{reqcommon.EPPProfileHeaderKey: gateway.PhaseDecode})
	if err != nil {
		serverLog.Error(err, "checking SGLang generation health")
		w.WriteHeader(http.StatusServiceUnavailable)
		return
	}
	defer resp.Body.Close()
	defer drainProbe(resp.Body)
	if resp.StatusCode != http.StatusOK {
		w.WriteHeader(http.StatusServiceUnavailable)
		return
	}
	w.WriteHeader(http.StatusOK)
}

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

package steps

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/url"

	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// canRerunCall reports whether a failed HTTP call can run again. Only an
// in-process transport dials the worker pod. Behind a remote gateway, the
// coordinator cannot tell a failure of the pod from one of the gateway.
func canRerunCall(gwClient *gateway.Client, reqCtx *pipeline.RequestContext) bool {
	return gwClient.IsInProcess() && reqCtx.CanRerunStep()
}

// rerunOnCallFailure returns the error that asks the pipeline to run step
// again after its HTTP call failed with err, or nil when the failure does not
// qualify. It applies to a prefill or decode call that ended without response
// headers, such as a refused connection. A caller must return the error before
// it writes to the client.
//
// A header timeout does not qualify, since a second attempt can wait as long
// again.
func rerunOnCallFailure(ctx context.Context, gwClient *gateway.Client, step string, reqCtx *pipeline.RequestContext, err error) error {
	if err == nil || ctx.Err() != nil || !canRerunCall(gwClient, reqCtx) || isHeaderTimeout(err) {
		return nil
	}
	var answered *pipeline.UpstreamError
	if errors.As(err, &answered) {
		return nil
	}
	from, ok := rerunFrom(step, reqCtx.PrefillRan, reqCtx.EncodeFanout > 0)
	if !ok {
		return nil
	}
	return &pipeline.StepRerunError{
		Step:  step,
		From:  from,
		Cause: fmt.Errorf("%w: %w", &pipeline.UpstreamError{Step: step}, err),
	}
}

// isHeaderTimeout reports whether the wait for the response headers ran out. A
// socket error can be a timeout too, for example when a pod does not answer the
// dial, but the request then waited for no headers.
func isHeaderTimeout(err error) bool {
	var socket *net.OpError
	if errors.As(err, &socket) {
		return false
	}
	// http.Client wraps every error in a *url.Error, whose Timeout method does
	// not see a timeout that is wrapped once more.
	var urlErr *url.Error
	for errors.As(err, &urlErr) {
		err = urlErr.Err
	}
	var timeout interface{ Timeout() bool }
	return errors.As(err, &timeout) && timeout.Timeout()
}

// rerunTransport sends the decode call through the gateway client and turns a
// failure that qualifies into a StepRerunError, which the decode proxy records
// without an answer to the client.
type rerunTransport struct {
	gwClient *gateway.Client
	reqCtx   *pipeline.RequestContext
}

func (t *rerunTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	resp, err := t.gwClient.Transport().RoundTrip(req)
	if rerun := rerunOnCallFailure(req.Context(), t.gwClient, DecodeStepName, t.reqCtx, err); rerun != nil {
		return nil, rerun
	}
	return resp, err
}

// cloneItems copies the maps and arrays of decoded prompt items. Strings, and
// so the inline media, stay shared.
func cloneItems(items []any) []any {
	out := make([]any, len(items))
	for i, item := range items {
		out[i] = cloneJSON(item)
	}
	return out
}

func cloneJSON(v any) any {
	switch v := v.(type) {
	case map[string]any:
		out := make(map[string]any, len(v))
		for name, field := range v {
			out[name] = cloneJSON(field)
		}
		return out
	case []any:
		return cloneItems(v)
	default:
		return v
	}
}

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
	"context"
	"fmt"
	"runtime/debug"

	"sigs.k8s.io/controller-runtime/pkg/log"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// requestAbandonedExtensionPoint labels the panics of RequestAbandoned, which
// is an optional method of other hooks and no extension point of its own.
const requestAbandonedExtensionPoint = "RequestAbandoned"

// PluginPanicError returns the client-facing internal error for a recovered
// plugin panic without including the raw panic value.
func PluginPanicError(extensionPoint string, name fwkplugin.TypedName) errcommon.Error {
	return errcommon.Error{Code: errcommon.Internal, Msg: fmt.Sprintf("%s plugin %s panicked", extensionPoint, name)}
}

// recoverHook is deferred around one plugin hook call. A panic in the hook is
// logged with its stack and counted in plugin_panics_total. Pass err when the
// request depends on the hook's result, even when the hook has no error return.
// A panic then fails the request instead of skipping the hook. Pass nil for
// observation and cleanup hooks so the request continues.
func recoverHook(ctx context.Context, extensionPoint string, plugin fwkplugin.Plugin, err *error) {
	r := recover()
	if r == nil {
		return
	}
	name := plugin.TypedName()
	metrics.RecordPluginPanic(extensionPoint, name.Type, name.Name)
	logPluginPanic(ctx, r, extensionPoint, name)
	if err != nil {
		*err = PluginPanicError(extensionPoint, name)
	}
}

func logPluginPanic(ctx context.Context, r any, extensionPoint string, name fwkplugin.TypedName) {
	log.FromContext(ctx).Error(fmt.Errorf("%v", r), "Plugin panicked", "extensionPoint", extensionPoint, "plugin", name,
		"stack", string(debug.Stack()))
}

func callRequestHeader(ctx context.Context, plugin fwkrh.RequestHeaderProcessor, request *fwksched.InferenceRequest) (err error) {
	defer recoverHook(ctx, fwkrh.RequestHeaderExtensionPoint, plugin, &err)
	return plugin.RequestHeader(ctx, request)
}

func callScreen(ctx context.Context, plugin fwkrh.Screener, request *fwksched.InferenceRequest,
	endpoints []fwksched.Endpoint) (screened []fwksched.Endpoint, err error) {
	defer recoverHook(ctx, fwkrh.ScreenerExtensionPoint, plugin, &err)
	return plugin.Screen(ctx, request, endpoints), nil
}

func callAdmit(ctx context.Context, plugin fwkrh.Admitter, request *fwksched.InferenceRequest,
	endpoints []fwksched.Endpoint) (err error) {
	defer recoverHook(ctx, fwkrh.AdmissionExtensionPoint, plugin, &err)
	return plugin.Admit(ctx, request, endpoints)
}

func callPreRequest(ctx context.Context, plugin fwkrh.PreRequest, request *fwksched.InferenceRequest,
	result *fwksched.SchedulingResult) (err error) {
	defer recoverHook(ctx, fwkrh.PreRequestExtensionPoint, plugin, &err)
	return plugin.PreRequest(ctx, request, result)
}

func callResponseHeader(ctx context.Context, plugin fwkrh.ResponseHeaderProcessor, request *fwksched.InferenceRequest,
	response *fwkrh.Response, targetEndpoint *fwkdl.EndpointMetadata) {
	defer recoverHook(ctx, fwkrh.ResponseReceivedExtensionPoint, plugin, nil)
	plugin.ResponseHeader(ctx, request, response, targetEndpoint)
}

func callImmediateResponseHeader(ctx context.Context, plugin fwkplugin.Plugin, processor fwkrh.ImmediateResponseHeaderProcessor,
	request *fwksched.InferenceRequest, headers map[string]string, targetEndpoint *fwkdl.EndpointMetadata) {
	defer recoverHook(ctx, fwkrh.ResponseReceivedExtensionPoint, plugin, nil)
	processor.ImmediateResponseHeader(ctx, request, headers, targetEndpoint)
}

// callResponseBody runs for every chunk, so a plugin that keeps panicking is
// counted every time but logged once per response.
func callResponseBody(ctx context.Context, plugin fwkrh.ResponseBodyProcessor, scoped *scopedResponseStreamingPlugin,
	response *fwkrh.Response, targetEndpoint *fwkdl.EndpointMetadata) {
	defer func() {
		r := recover()
		if r == nil {
			return
		}
		name := plugin.TypedName()
		metrics.RecordPluginPanic(fwkrh.ResponseStreamingExtensionPoint, name.Type, name.Name)
		if !scoped.panicked {
			scoped.panicked = true
			logPluginPanic(ctx, r, fwkrh.ResponseStreamingExtensionPoint, name)
		}
	}()
	plugin.ResponseBody(ctx, scoped.request, response, targetEndpoint)
}

func callRequestAbandoned(ctx context.Context, plugin fwkplugin.Plugin, abandoner fwkrh.RequestAbandoned,
	request *fwksched.InferenceRequest) {
	defer recoverHook(ctx, requestAbandonedExtensionPoint, plugin, nil)
	abandoner.RequestAbandoned(ctx, request)
}

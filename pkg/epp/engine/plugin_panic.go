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

package engine

import (
	"context"
	"fmt"
	"runtime/debug"

	"sigs.k8s.io/controller-runtime/pkg/log"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const responderExtensionPoint = "Responder"

func recordEnginePluginPanic(ctx context.Context, r any, extensionPoint string, plg fwkplugin.Plugin, logged *bool) fwkplugin.TypedName {
	name := plg.TypedName()
	metrics.RecordPluginPanic(extensionPoint, name.Type, name.Name)
	if logged == nil || !*logged {
		if logged != nil {
			*logged = true
		}
		log.FromContext(ctx).Error(fmt.Errorf("%v", r), "Plugin panicked",
			"extensionPoint", extensionPoint, "plugin", name, "stack", string(debug.Stack()))
	}
	return name
}

func enginePluginPanicError(extensionPoint string, name fwkplugin.TypedName) errcommon.Error {
	return errcommon.Error{
		Code: errcommon.Internal,
		Msg:  fmt.Sprintf("%s plugin %s panicked", extensionPoint, name),
	}
}

func callResponder(
	ctx context.Context,
	responder fwkrh.Responder,
	reqLine *fwkrh.RequestLine,
	endpoints []fwkdl.Endpoint,
) (resp *fwkrh.LocalResponse, err error) {
	defer func() {
		if r := recover(); r != nil {
			name := recordEnginePluginPanic(ctx, r, responderExtensionPoint, responder, nil)
			resp = nil
			err = enginePluginPanicError(responderExtensionPoint, name)
		}
	}()
	return responder.Respond(ctx, reqLine, endpoints)
}

func callParseRequest(
	ctx context.Context,
	parser fwkrh.Parser,
	body []byte,
	headers map[string]string,
) (result *fwkrh.ParseResult, panicked bool, err error) {
	defer func() {
		if r := recover(); r != nil {
			name := recordEnginePluginPanic(ctx, r, fwkrh.RequestParsingExtensionPoint, parser, nil)
			result = nil
			panicked = true
			err = enginePluginPanicError(fwkrh.RequestParsingExtensionPoint, name)
		}
	}()
	result, err = parser.ParseRequest(ctx, body, headers)
	return result, false, err
}

// callParseResponse runs per chunk, so a panicking parser is counted on every
// chunk and logged once per response via logged.
func callParseResponse(
	ctx context.Context,
	parser fwkrh.Parser,
	body []byte,
	headers map[string]string,
	endOfStream bool,
	logged *bool,
) (parsed *fwkrh.ParsedResponse, err error) {
	defer func() {
		if r := recover(); r != nil {
			recordEnginePluginPanic(ctx, r, fwkrh.ResponseParsingExtensionPoint, parser, logged)
			parsed = nil
			err = nil
		}
	}()
	return parser.ParseResponse(ctx, body, headers, endOfStream)
}

func callSSEUsageSalvage(
	ctx context.Context,
	parser fwkrh.Parser,
	salvager fwkrh.SSEUsageSalvager,
	logged *bool,
) (field string, decode func([]byte) *fwkrequest.Usage, ok bool) {
	defer func() {
		if r := recover(); r != nil {
			recordEnginePluginPanic(ctx, r, fwkrh.ResponseParsingExtensionPoint, parser, logged)
		}
	}()
	field, decode = salvager.SSEUsageSalvage()
	return field, decode, true
}

func callSSEUsageDecode(
	ctx context.Context,
	parser fwkrh.Parser,
	decode func([]byte) *fwkrequest.Usage,
	obj []byte,
	logged *bool,
) (usage *fwkrequest.Usage) {
	defer func() {
		if r := recover(); r != nil {
			recordEnginePluginPanic(ctx, r, fwkrh.ResponseParsingExtensionPoint, parser, logged)
		}
	}()
	return decode(obj)
}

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
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

func recordAndWrapPluginPanic(ctx context.Context, r any, extensionPoint string, plg fwkplugin.Plugin) errcommon.Error {
	name := plg.TypedName()
	metrics.RecordPluginPanic(extensionPoint, name.Type, name.Name)
	log.FromContext(ctx).Error(fmt.Errorf("%v", r), "Plugin panicked",
		"extensionPoint", extensionPoint, "plugin", name, "stack", string(debug.Stack()))
	return errcommon.Error{
		Code: errcommon.Internal,
		Msg:  fmt.Sprintf("%s plugin %s panicked", extensionPoint, name),
	}
}

func callStageSaturation(ctx context.Context, sd flowcontrol.SaturationDetector, pool []fwkdl.Endpoint) (sat float64, err error) {
	defer func() {
		if r := recover(); r != nil {
			sat = 0
			err = recordAndWrapPluginPanic(ctx, r, contracts.SaturationDetectorExtensionPoint, sd)
		}
	}()
	return stageSaturation(ctx, sd, pool), nil
}

func callTrustedRoutingHeaderName(
	ctx context.Context,
	screener fwkrh.Screener,
	protected fwkrh.TrustedRoutingHeaderScreener,
) (name string, err error) {
	defer func() {
		if r := recover(); r != nil {
			name = ""
			err = recordAndWrapPluginPanic(ctx, r, fwkrh.ScreenerExtensionPoint, screener)
		}
	}()
	return protected.TrustedRoutingHeaderName(), nil
}

func callDropTransferFields(
	ctx context.Context,
	parser fwkrh.Parser,
	dropper fwkrh.TransferFieldsDropper,
	payload fwkrequest.MarshalablePayload,
) (rewritten fwkrequest.MarshalablePayload, dropped []string, err error) {
	defer func() {
		if r := recover(); r != nil {
			rewritten = nil
			dropped = nil
			err = recordAndWrapPluginPanic(ctx, r, fwkrh.RequestParsingExtensionPoint, parser)
		}
	}()
	return dropper.DropTransferFields(payload)
}

func callRewriteModelName(
	ctx context.Context,
	parser fwkrh.Parser,
	rewriter fwkrh.ModelNameRewriter,
	payload fwkrequest.MarshalablePayload,
	model string,
) (rewritten fwkrequest.MarshalablePayload, err error) {
	defer func() {
		if r := recover(); r != nil {
			rewritten = nil
			err = recordAndWrapPluginPanic(ctx, r, fwkrh.RequestParsingExtensionPoint, parser)
		}
	}()
	return rewriter.RewriteModelName(payload, model)
}

func callRequestStreamUsage(
	ctx context.Context,
	parser fwkrh.Parser,
	requester fwkrh.StreamUsageRequester,
	requestPath string,
	payload fwkrequest.MarshalablePayload,
) (requested fwkrequest.MarshalablePayload, changed bool, err error) {
	defer func() {
		if r := recover(); r != nil {
			requested = nil
			changed = false
			err = recordAndWrapPluginPanic(ctx, r, fwkrh.RequestParsingExtensionPoint, parser)
		}
	}()
	requested, changed = requester.RequestStreamUsage(requestPath, payload)
	return requested, changed, nil
}

func callRewritePriority(
	ctx context.Context,
	parser fwkrh.Parser,
	rewriter fwkrh.PriorityRewriter,
	rewriteCtx fwkrh.PriorityRewriteContext,
	payload fwkrequest.MarshalablePayload,
	priority int,
) (mutatedPayload fwkrequest.MarshalablePayload, mutated bool, err error) {
	defer func() {
		if r := recover(); r != nil {
			mutatedPayload = nil
			mutated = false
			err = recordAndWrapPluginPanic(ctx, r, fwkrh.RequestParsingExtensionPoint, parser)
		}
	}()
	return rewriter.RewritePriority(rewriteCtx, payload, priority)
}

func callRewriteDataParallelRank(
	ctx context.Context,
	parser fwkrh.Parser,
	rewriter fwkrh.DataParallelRankRewriter,
	payload fwkrequest.MarshalablePayload,
	rank int,
) (rewritten fwkrequest.MarshalablePayload, mutated bool, err error) {
	defer func() {
		if r := recover(); r != nil {
			rewritten = nil
			mutated = false
			err = recordAndWrapPluginPanic(ctx, r, fwkrh.RequestParsingExtensionPoint, parser)
		}
	}()
	return rewriter.RewriteDataParallelRank(payload, rank)
}

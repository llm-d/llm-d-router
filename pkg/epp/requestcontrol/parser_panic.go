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

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
)

func callStageSaturation(ctx context.Context, sd flowcontrol.SaturationDetector, pool []fwkdl.Endpoint) (sat float64, err error) {
	defer recoverHook(ctx, contracts.SaturationDetectorExtensionPoint, sd, &err)
	return stageSaturation(ctx, sd, pool), nil
}

func callTrustedRoutingHeaderName(
	ctx context.Context,
	screener fwkrh.Screener,
	protected fwkrh.TrustedRoutingHeaderScreener,
) (name string, err error) {
	defer recoverHook(ctx, fwkrh.ScreenerExtensionPoint, screener, &err)
	return protected.TrustedRoutingHeaderName(), nil
}

func callDropTransferFields(
	ctx context.Context,
	parser fwkrh.Parser,
	dropper fwkrh.TransferFieldsDropper,
	payload fwkrequest.MarshalablePayload,
) (rewritten fwkrequest.MarshalablePayload, dropped []string, err error) {
	defer recoverHook(ctx, fwkrh.RequestParsingExtensionPoint, parser, &err)
	return dropper.DropTransferFields(payload)
}

func callRewriteModelName(
	ctx context.Context,
	parser fwkrh.Parser,
	rewriter fwkrh.ModelNameRewriter,
	payload fwkrequest.MarshalablePayload,
	model string,
) (rewritten fwkrequest.MarshalablePayload, err error) {
	defer recoverHook(ctx, fwkrh.RequestParsingExtensionPoint, parser, &err)
	return rewriter.RewriteModelName(payload, model)
}

func callRequestStreamUsage(
	ctx context.Context,
	parser fwkrh.Parser,
	requester fwkrh.StreamUsageRequester,
	requestPath string,
	payload fwkrequest.MarshalablePayload,
) (requested fwkrequest.MarshalablePayload, changed bool, err error) {
	defer recoverHook(ctx, fwkrh.RequestParsingExtensionPoint, parser, &err)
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
	defer recoverHook(ctx, fwkrh.RequestParsingExtensionPoint, parser, &err)
	return rewriter.RewritePriority(rewriteCtx, payload, priority)
}

func callRewriteDataParallelRank(
	ctx context.Context,
	parser fwkrh.Parser,
	rewriter fwkrh.DataParallelRankRewriter,
	payload fwkrequest.MarshalablePayload,
	rank int,
) (rewritten fwkrequest.MarshalablePayload, mutated bool, err error) {
	defer recoverHook(ctx, fwkrh.RequestParsingExtensionPoint, parser, &err)
	return rewriter.RewriteDataParallelRank(payload, rank)
}

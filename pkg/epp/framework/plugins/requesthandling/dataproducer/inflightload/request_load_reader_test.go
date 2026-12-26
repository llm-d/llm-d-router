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

package inflightload

import (
	"context"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

func TestInFlightLoadProducer_LookupRequest_Boundaries(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	targets, ok := producer.LookupRequest("")
	assert.False(t, ok)
	assert.Nil(t, targets)

	targets, ok = producer.LookupRequest("unknown-req")
	assert.False(t, ok)
	assert.Nil(t, targets)

	var reader RequestLoadReader = producer
	targets, ok = reader.LookupRequest("unknown-req")
	assert.False(t, ok)
	assert.Nil(t, targets)
}

// A repeated dispatch of one request moves its load to the new endpoint.
func TestInFlightLoadProducer_RepeatedPreRequestReleasesEarlierLoad(t *testing.T) {
	t.Parallel()

	for name, second := range map[string]string{"same_endpoint": "pod-a", "other_endpoint": "pod-b"} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			producer := newTestProducer(t)
			req := makeTokenRequest("req-repeated", 32)
			firstID, secondID := fullEndpointName("pod-a"), fullEndpointName(second)
			for _, pod := range []string{"pod-a", second} {
				res := &fwksched.SchedulingResult{
					PrimaryProfileName: "default",
					ProfileResults: map[string]*fwksched.ProfileRunResult{
						"default": {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint(pod)}},
					},
				}
				require.NoError(t, producer.PreRequest(t.Context(), req, res))
				req.SchedulingResult = res
			}
			assert.Equal(t, int64(1), producer.GetRequests(secondID))
			if firstID != secondID {
				assert.Zero(t, producer.GetRequests(firstID))
				assert.Zero(t, producer.GetTokens(firstID))
			}

			producer.ResponseBody(t.Context(), req, &fwkrh.Response{StartOfStream: true, EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, nil)
			assert.Zero(t, producer.GetRequests(secondID))
			assert.Zero(t, producer.GetTokens(secondID))
		})
	}
}

// An encode worker never decodes, so its profile stays out of decode while the
// response streams.
func TestInFlightLoadProducer_LookupRequest_EncodeProfileIsNotInDecode(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	encodeEP := newStubSchedulingEndpoint("encode-pod")
	encodeEP.metadata.Labels = map[string]string{bylabel.RoleLabel: bylabel.RoleEncode}
	req := makeTokenRequest("req-encode", 32)
	req.SchedulingResult = &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"encode": {TargetEndpoints: []fwksched.Endpoint{encodeEP}},
			"decode": {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("decode-pod")}},
		},
	}
	require.NoError(t, producer.PreRequest(t.Context(), req, req.SchedulingResult))
	producer.ResponseBody(t.Context(), req, &fwkrh.Response{StartOfStream: true}, nil)

	targets, ok := producer.LookupRequest(req.RequestID)
	require.True(t, ok)
	inDecode := map[string]bool{}
	for _, target := range targets {
		inDecode[target.Profile] = target.InDecode
	}
	assert.Equal(t, map[string]bool{"encode": false, "decode": true}, inDecode)
}

func TestInFlightLoadProducer_LookupRequest_PDReleasesPrefillAtStartOfStream(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	ctx := context.Background()

	prefillEP := newStubSchedulingEndpoint("prefill-pod")
	decodeEP := newStubSchedulingEndpoint("decode-pod")
	prefillID := fullEndpointName("prefill-pod")
	decodeID := fullEndpointName("decode-pod")

	req := makeTokenRequest("req-pd-lookup", 32)
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		PrefillProfileName: "prefill",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"prefill": {TargetEndpoints: []fwksched.Endpoint{prefillEP}},
			"decode":  {TargetEndpoints: []fwksched.Endpoint{decodeEP}},
		},
	}

	require.NoError(t, producer.PreRequest(ctx, req, res))

	// Before StartOfStream, both prefill and decode profiles are live.
	targets, ok := producer.LookupRequest(req.RequestID)
	require.True(t, ok)
	require.Len(t, targets, 2)
	assert.Equal(t, RequestTargetLoad{
		EndpointID:   decodeID,
		Profile:      "decode",
		Tokens:       32 + UnknownOutputTokens,
		PromptTokens: 32,
		InDecode:     false,
	}, targets[0])
	assert.Equal(t, RequestTargetLoad{
		EndpointID:   prefillID,
		Profile:      "prefill",
		Tokens:       32 + UnknownOutputTokens,
		PromptTokens: 32,
		InDecode:     false,
	}, targets[1])

	// At StartOfStream, the prefill profile disappears and decode transitions to InDecode=true.
	req.SchedulingResult = res
	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)

	targets, ok = producer.LookupRequest(req.RequestID)
	require.True(t, ok)
	require.Len(t, targets, 1)
	assert.Equal(t, decodeID, targets[0].EndpointID)
	assert.Equal(t, "decode", targets[0].Profile)
	assert.Equal(t, int64(32), targets[0].PromptTokens)
	assert.True(t, targets[0].InDecode)
	assert.Zero(t, producer.GetRequests(prefillID), "prefill request counter must be released at StartOfStream")
	assert.Equal(t, int64(1), producer.GetRequests(decodeID), "decode request counter must remain held until EndOfStream")

	// At EndOfStream, the decode profile is released and LookupRequest returns false.
	producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, nil)
	targets, ok = producer.LookupRequest(req.RequestID)
	assert.False(t, ok)
	assert.Nil(t, targets)
	assert.Zero(t, producer.GetRequests(decodeID))
	assert.Zero(t, producer.GetTokens(decodeID))
}

func TestInFlightLoadProducer_LookupRequest_RollbackOnDisconnect(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	producer := newTestProducer(t)
	producer.PluginState = fwkplugin.NewPluginState(
		ctx,
		fwkplugin.WithStalenessThreshold(500*time.Millisecond),
		fwkplugin.WithCleanupInterval(10*time.Millisecond),
	)

	reqCtx, reqCancel := context.WithCancel(context.Background())
	ep := newStubSchedulingEndpoint("disconnect-pod")
	epID := fullEndpointName("disconnect-pod")
	req := makeTokenRequest("req-disconnect", 16)
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{ep}},
		},
	}

	require.NoError(t, producer.PreRequest(reqCtx, req, res))
	targets, ok := producer.LookupRequest(req.RequestID)
	require.True(t, ok)
	require.Len(t, targets, 1)

	// Confirm LookupRequest does not refresh LastAccessTime (so it never defeats janitor reaping).
	firstAccess, hasAccess := producer.PluginState.LastAccessTime(req.RequestID)
	require.True(t, hasAccess)
	_, ok = producer.LookupRequest(req.RequestID)
	require.True(t, ok)
	afterPeek, hasAccess := producer.PluginState.LastAccessTime(req.RequestID)
	require.True(t, hasAccess)
	assert.Equal(t, firstAccess, afterPeek, "LookupRequest must not extend PluginState staleness")

	// Cancel the request context (client disconnect) and verify janitor reaps the entry and rolls back counters.
	reqCancel()
	require.Eventually(t, func() bool {
		_, stillLive := producer.LookupRequest(req.RequestID)
		return !stillLive && producer.GetRequests(epID) == 0 && producer.GetTokens(epID) == 0
	}, 5*time.Second, 10*time.Millisecond)
}

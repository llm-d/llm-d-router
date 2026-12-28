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

package disagg_test

import (
	"context"
	"testing"
	"time"

	"github.com/google/uuid"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	extcompat "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/compat"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/disagg"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/loadaware"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
	"github.com/llm-d/llm-d-router/test/utils"
)

const (
	encode = "encode"

	ecCompatKeyLabel = "llm-d.ai/ec-compat-key"
)

// newECCompatExtractor returns the compat-extractor of a test pool. It stamps the endpoints and
// tracks the keys in use for ec-compat-filter.
func newECCompatExtractor(t *testing.T) *extcompat.Extractor {
	t.Helper()
	extractor, err := extcompat.Factory("", jsonDecoder(`{"keys":[{"attributeKey":"`+disagg.DefaultECCompatAttributeKey+`","keyLabel":"`+ecCompatKeyLabel+`"}]}`), nil)
	require.NoError(t, err)
	return extractor.(*extcompat.Extractor)
}

// ecCompatSchedEndpoint returns an endpoint that reported queue waiting requests, stamped by
// extractor from its key label. The load-aware scorer of the profiles prefers the
// shorter queue, so a test gives the incompatible endpoint the shorter queue and only the filter
// can make the scheduler pick the compatible one.
func ecCompatSchedEndpoint(t *testing.T, extractor *extcompat.Extractor, name, role, key string, queue int) fwksched.Endpoint {
	t.Helper()
	labels := map[string]string{bylabel.RoleLabel: role}
	if key != "" {
		labels[ecCompatKeyLabel] = key
	}
	md := &fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: name}, Address: name, Labels: labels}
	dlEndpoint := fwkdl.NewEndpoint(md, nil)
	require.NoError(t, extractor.Extract(context.Background(),
		fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: dlEndpoint}))
	return fwksched.NewEndpoint(md, scrapedQueue(queue, time.Now()), dlEndpoint.GetAttributes())
}

func ecCompatSchedProfile(ctx context.Context, filters ...fwksched.Filter) fwksched.SchedulerProfile {
	return scheduling.NewSchedulerProfile().
		WithFilters(filters...).
		WithScorers(scheduling.NewWeightedScorer(loadaware.NewLoadAware(ctx, loadaware.QueueThresholdDefault), 1)).
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))
}

func imageRequest() *fwksched.InferenceRequest {
	return &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: "m",
		Body: &fwkrequest.InferenceRequestBody{
			ChatCompletions: &fwkrequest.ChatCompletionsRequest{
				Messages: []fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Structured: []fwkrequest.ContentBlock{
					{Type: "image_url", ImageURL: fwkrequest.ImageBlock{URL: "https://example.com/img.jpg"}},
				}}}},
			},
			TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{
				MultiModalFeatures: []fwkrequest.MultiModalFeature{{Modality: reqcommon.ModalityImage}},
			}}},
		},
	}
}

func pickedName(t *testing.T, res *fwksched.SchedulingResult, profile string) string {
	t.Helper()
	require.NotNil(t, res.ProfileResults[profile], profile)
	require.NotEmpty(t, res.ProfileResults[profile].TargetEndpoints, profile)
	return res.ProfileResults[profile].TargetEndpoints[0].GetMetadata().ID.Name
}

// ecCompatEPDScheduler returns a decode-first E/P/D scheduler with ec-compat-filter in the
// prefill profile, whose pick reads the encoder cache.
func ecCompatEPDScheduler(ctx context.Context, t *testing.T, extractor *extcompat.Extractor) *scheduling.Scheduler {
	t.Helper()
	filter := disagg.NewECCompatFilter("", disagg.ECCompatFilterParameters{}, extractor)
	pdDecider, err := disagg.AlwaysDisaggPDDeciderPluginFactory("pd", nil, nil)
	require.NoError(t, err)
	handler := disagg.NewDisaggProfileHandler(decode, prefill, encode,
		pdDecider.(*disagg.AlwaysDisaggPDDecider), disagg.NewAlwaysDisaggEncodeDecider())
	return scheduling.NewSchedulerWithConfig(scheduling.NewSchedulerConfig(handler, map[string]fwksched.SchedulerProfile{
		decode:  ecCompatSchedProfile(ctx, bylabel.NewDecodeRole()),
		encode:  ecCompatSchedProfile(ctx, bylabel.NewEncodeRole()),
		prefill: ecCompatSchedProfile(ctx, bylabel.NewPrefillRole(), filter),
	}))
}

func TestECCompatScheduleEncodePrefillDecode(t *testing.T) {
	ctx := utils.NewTestContext(t)
	extractor := newECCompatExtractor(t)
	pool := []fwksched.Endpoint{
		ecCompatSchedEndpoint(t, extractor, "decode", bylabel.RoleDecode, "", 0),
		ecCompatSchedEndpoint(t, extractor, "encode-k1", bylabel.RoleEncode, "k1", 0),
		ecCompatSchedEndpoint(t, extractor, "prefill-k2", bylabel.RolePrefill, "k2", 0),
		ecCompatSchedEndpoint(t, extractor, "prefill-k1", bylabel.RolePrefill, "k1", 5),
	}

	got, err := ecCompatEPDScheduler(ctx, t, extractor).Schedule(ctx, imageRequest(), pool)
	require.NoError(t, err)
	assert.Equal(t, "decode", pickedName(t, got, decode))
	assert.Equal(t, "encode-k1", pickedName(t, got, encode))
	assert.Equal(t, "prefill-k1", pickedName(t, got, prefill))
}

func TestECCompatScheduleNoCompatiblePrefill(t *testing.T) {
	ctx := utils.NewTestContext(t)
	extractor := newECCompatExtractor(t)
	pool := []fwksched.Endpoint{
		ecCompatSchedEndpoint(t, extractor, "decode", bylabel.RoleDecode, "", 0),
		ecCompatSchedEndpoint(t, extractor, "encode-k1", bylabel.RoleEncode, "k1", 0),
		ecCompatSchedEndpoint(t, extractor, "prefill-k2", bylabel.RolePrefill, "k2", 0),
	}

	_, err := ecCompatEPDScheduler(ctx, t, extractor).Schedule(ctx, imageRequest(), pool)
	assert.Error(t, err, "the prefill stage is required and no prefill endpoint can read the encoder cache")
}

// TestECCompatScheduleEncodeDecode runs a decode-first E/PD scheduler, in which the decode pick
// reads the encoder cache, with ec-compat-filter in the encode profile.
func TestECCompatScheduleEncodeDecode(t *testing.T) {
	ctx := utils.NewTestContext(t)
	extractor := newECCompatExtractor(t)
	filter := disagg.NewECCompatFilter("", disagg.ECCompatFilterParameters{}, extractor)
	handler := disagg.NewDisaggProfileHandler(decode, prefill, encode, nil, disagg.NewAlwaysDisaggEncodeDecider())
	scheduler := scheduling.NewSchedulerWithConfig(scheduling.NewSchedulerConfig(handler, map[string]fwksched.SchedulerProfile{
		decode: ecCompatSchedProfile(ctx, bylabel.NewDecodeRole()),
		encode: ecCompatSchedProfile(ctx, bylabel.NewEncodeRole(), filter),
	}))
	pool := []fwksched.Endpoint{
		ecCompatSchedEndpoint(t, extractor, "decode-k1", bylabel.RolePrefillDecode, "k1", 0),
		ecCompatSchedEndpoint(t, extractor, "encode-k2", bylabel.RoleEncode, "k2", 0),
		ecCompatSchedEndpoint(t, extractor, "encode-k1", bylabel.RoleEncode, "k1", 5),
	}

	got, err := scheduler.Schedule(ctx, imageRequest(), pool)
	require.NoError(t, err)
	assert.Equal(t, "decode-k1", pickedName(t, got, decode))
	assert.Equal(t, "encode-k1", pickedName(t, got, encode))
}

// TestECCompatScheduleEncodeBeforePrefillDecision runs a decode-first E/P/D scheduler with
// ec-compat-filter in the encode and prefill profiles. The prefill stage is decided after encode,
// so the filter compares the encode candidates with the decode pick.
func TestECCompatScheduleEncodeBeforePrefillDecision(t *testing.T) {
	ctx := utils.NewTestContext(t)
	extractor := newECCompatExtractor(t)
	filter := disagg.NewECCompatFilter("", disagg.ECCompatFilterParameters{}, extractor)
	handler := disagg.NewDisaggProfileHandler(decode, prefill, encode,
		&disagg.AlwaysDisaggPDDecider{}, disagg.NewAlwaysDisaggEncodeDecider())
	scheduler := scheduling.NewSchedulerWithConfig(scheduling.NewSchedulerConfig(handler, map[string]fwksched.SchedulerProfile{
		decode:  ecCompatSchedProfile(ctx, bylabel.NewDecodeRole()),
		encode:  ecCompatSchedProfile(ctx, bylabel.NewEncodeRole(), filter),
		prefill: ecCompatSchedProfile(ctx, bylabel.NewPrefillRole(), filter),
	}))
	pool := []fwksched.Endpoint{
		ecCompatSchedEndpoint(t, extractor, "decode-k1", bylabel.RoleDecode, "k1", 0),
		ecCompatSchedEndpoint(t, extractor, "encode-k2", bylabel.RoleEncode, "k2", 0),
		ecCompatSchedEndpoint(t, extractor, "encode-k1", bylabel.RoleEncode, "k1", 5),
		ecCompatSchedEndpoint(t, extractor, "prefill-k2", bylabel.RolePrefill, "k2", 0),
		ecCompatSchedEndpoint(t, extractor, "prefill-k1", bylabel.RolePrefill, "k1", 5),
	}

	got, err := scheduler.Schedule(ctx, imageRequest(), pool)
	require.NoError(t, err)
	assert.Equal(t, "decode-k1", pickedName(t, got, decode))
	assert.Equal(t, "encode-k1", pickedName(t, got, encode))
	assert.Equal(t, "prefill-k1", pickedName(t, got, prefill))
}

// TestECCompatScheduleNoEncoderForDecodePick checks that the encode stage is skipped when no
// encode candidate is compatible with the decode pick, although the prefill pick reads the
// encoder cache and a prefill candidate has the key of the encoder.
func TestECCompatScheduleNoEncoderForDecodePick(t *testing.T) {
	ctx := utils.NewTestContext(t)
	extractor := newECCompatExtractor(t)
	filter := disagg.NewECCompatFilter("", disagg.ECCompatFilterParameters{}, extractor)
	handler := disagg.NewDisaggProfileHandler(decode, prefill, encode,
		&disagg.AlwaysDisaggPDDecider{}, disagg.NewAlwaysDisaggEncodeDecider())
	scheduler := scheduling.NewSchedulerWithConfig(scheduling.NewSchedulerConfig(handler, map[string]fwksched.SchedulerProfile{
		decode:  ecCompatSchedProfile(ctx, bylabel.NewDecodeRole()),
		encode:  ecCompatSchedProfile(ctx, bylabel.NewEncodeRole(), filter),
		prefill: ecCompatSchedProfile(ctx, bylabel.NewPrefillRole(), filter),
	}))
	pool := []fwksched.Endpoint{
		ecCompatSchedEndpoint(t, extractor, "decode-k1", bylabel.RoleDecode, "k1", 0),
		ecCompatSchedEndpoint(t, extractor, "encode-k2", bylabel.RoleEncode, "k2", 0),
		ecCompatSchedEndpoint(t, extractor, "prefill-k2", bylabel.RolePrefill, "k2", 0),
	}

	got, err := scheduler.Schedule(ctx, imageRequest(), pool)
	require.NoError(t, err)
	assert.Equal(t, "decode-k1", pickedName(t, got, decode))
	assert.Equal(t, "prefill-k2", pickedName(t, got, prefill))
	assert.Nil(t, got.ProfileResults[encode])
}

// TestECCompatScheduleKeyOnPrefillOnly checks that a key in the pool makes the encode and decode
// endpoints without a key incompatible, so the request runs without an encode stage and does not
// pick an encoder that no prefill endpoint can read.
func TestECCompatScheduleKeyOnPrefillOnly(t *testing.T) {
	ctx := utils.NewTestContext(t)
	extractor := newECCompatExtractor(t)
	filter := disagg.NewECCompatFilter("", disagg.ECCompatFilterParameters{}, extractor)
	handler := disagg.NewDisaggProfileHandler(decode, prefill, encode,
		&disagg.AlwaysDisaggPDDecider{}, disagg.NewAlwaysDisaggEncodeDecider())
	scheduler := scheduling.NewSchedulerWithConfig(scheduling.NewSchedulerConfig(handler, map[string]fwksched.SchedulerProfile{
		decode:  ecCompatSchedProfile(ctx, bylabel.NewDecodeRole()),
		encode:  ecCompatSchedProfile(ctx, bylabel.NewEncodeRole(), filter),
		prefill: ecCompatSchedProfile(ctx, bylabel.NewPrefillRole(), filter),
	}))
	pool := []fwksched.Endpoint{
		ecCompatSchedEndpoint(t, extractor, "decode", bylabel.RoleDecode, "", 0),
		ecCompatSchedEndpoint(t, extractor, "encode", bylabel.RoleEncode, "", 0),
		ecCompatSchedEndpoint(t, extractor, "prefill-k1", bylabel.RolePrefill, "k1", 0),
	}

	got, err := scheduler.Schedule(ctx, imageRequest(), pool)
	require.NoError(t, err)
	assert.Equal(t, "decode", pickedName(t, got, decode))
	assert.Equal(t, "prefill-k1", pickedName(t, got, prefill))
	assert.Nil(t, got.ProfileResults[encode])
}

// TestECCompatScheduleWithoutPDRoute runs E/P/D schedulers with ec-compat-filter in every
// profile for a request without a P/D route. The prefill stage is skipped, so the decode pick
// reads the encoder cache and the filter checks the encode-decode pair.
func TestECCompatScheduleWithoutPDRoute(t *testing.T) {
	decodeFirst, prefillFirst := newECCompatExtractor(t), newECCompatExtractor(t)
	tests := []struct {
		name      string
		handler   *disagg.Handler
		extractor *extcompat.Extractor
		pool      []fwksched.Endpoint
		want      map[string]string
	}{
		{
			name: "decode_first",
			handler: disagg.NewDisaggProfileHandler(decode, prefill, encode,
				&disagg.AlwaysDisaggPDDecider{}, disagg.NewAlwaysDisaggEncodeDecider()),
			extractor: decodeFirst,
			pool: []fwksched.Endpoint{
				ecCompatSchedEndpoint(t, decodeFirst, "decode-k1", bylabel.RoleDecode, "k1", 0),
				ecCompatSchedEndpoint(t, decodeFirst, "encode-k2", bylabel.RoleEncode, "k2", 0),
				ecCompatSchedEndpoint(t, decodeFirst, "encode-k1", bylabel.RoleEncode, "k1", 5),
				ecCompatSchedEndpoint(t, decodeFirst, "prefill-k1", bylabel.RolePrefill, "k1", 0),
			},
			want: map[string]string{decode: "decode-k1", encode: "encode-k1"},
		},
		{
			// The prefill-first configuration rejects a prefill decider.
			name: "prefill_first",
			handler: disagg.NewDisaggProfileHandler(decode, prefill, encode,
				nil, disagg.NewAlwaysDisaggEncodeDecider()).WithStageOrder(disagg.StageOrderPrefillFirst),
			extractor: prefillFirst,
			pool: []fwksched.Endpoint{
				ecCompatSchedEndpoint(t, prefillFirst, "decode-k2", bylabel.RoleDecode, "k2", 0),
				ecCompatSchedEndpoint(t, prefillFirst, "decode-k1", bylabel.RoleDecode, "k1", 5),
				ecCompatSchedEndpoint(t, prefillFirst, "encode-k1", bylabel.RoleEncode, "k1", 0),
				ecCompatSchedEndpoint(t, prefillFirst, "prefill-k1", bylabel.RolePrefill, "k1", 0),
			},
			want: map[string]string{decode: "decode-k1", encode: "encode-k1"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := utils.NewTestContext(t)
			filter := disagg.NewECCompatFilter("", disagg.ECCompatFilterParameters{}, tt.extractor)
			scheduler := scheduling.NewSchedulerWithConfig(scheduling.NewSchedulerConfig(tt.handler, map[string]fwksched.SchedulerProfile{
				decode:  ecCompatSchedProfile(ctx, bylabel.NewDecodeRole(), filter),
				encode:  ecCompatSchedProfile(ctx, bylabel.NewEncodeRole(), filter),
				prefill: ecCompatSchedProfile(ctx, bylabel.NewPrefillRole(), filter),
			}))
			request := imageRequest()
			request.Headers = map[string]string{":path": reqcommon.PathEmbeddings}

			got, err := scheduler.Schedule(ctx, request, tt.pool)
			require.NoError(t, err)
			for profile, name := range tt.want {
				assert.Equal(t, name, pickedName(t, got, profile), profile)
			}
			assert.Nil(t, got.ProfileResults[prefill], "a request without a P/D route skips prefill")
		})
	}
}

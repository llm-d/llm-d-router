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

// ecCompatSchedEndpoint returns an endpoint that reported queue waiting requests, stamped by a
// compat-extractor from its key label. The load-aware scorer of the profiles prefers the
// shorter queue, so a test gives the incompatible endpoint the shorter queue and only the filter
// can make the scheduler pick the compatible one.
func ecCompatSchedEndpoint(t *testing.T, name, role, key string, queue int) fwksched.Endpoint {
	t.Helper()
	labels := map[string]string{bylabel.RoleLabel: role}
	if key != "" {
		labels[ecCompatKeyLabel] = key
	}
	md := &fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: name}, Address: name, Labels: labels}
	dlEndpoint := fwkdl.NewEndpoint(md, nil)
	extractor, err := extcompat.Factory("", jsonDecoder(`{"keys":[{"attributeKey":"`+disagg.DefaultECCompatAttributeKey+`","keyLabel":"`+ecCompatKeyLabel+`"}]}`), nil)
	require.NoError(t, err)
	require.NoError(t, extractor.(fwkdl.EndpointExtractor).Extract(context.Background(),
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
func ecCompatEPDScheduler(ctx context.Context, t *testing.T) *scheduling.Scheduler {
	t.Helper()
	filter := disagg.NewECCompatFilter("", disagg.ECCompatFilterParameters{})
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
	pool := []fwksched.Endpoint{
		ecCompatSchedEndpoint(t, "decode", bylabel.RoleDecode, "", 0),
		ecCompatSchedEndpoint(t, "encode-k1", bylabel.RoleEncode, "k1", 0),
		ecCompatSchedEndpoint(t, "prefill-k2", bylabel.RolePrefill, "k2", 0),
		ecCompatSchedEndpoint(t, "prefill-k1", bylabel.RolePrefill, "k1", 5),
	}

	got, err := ecCompatEPDScheduler(ctx, t).Schedule(ctx, imageRequest(), pool)
	require.NoError(t, err)
	assert.Equal(t, "decode", pickedName(t, got, decode))
	assert.Equal(t, "encode-k1", pickedName(t, got, encode))
	assert.Equal(t, "prefill-k1", pickedName(t, got, prefill))
}

func TestECCompatScheduleNoCompatiblePrefill(t *testing.T) {
	ctx := utils.NewTestContext(t)
	pool := []fwksched.Endpoint{
		ecCompatSchedEndpoint(t, "decode", bylabel.RoleDecode, "", 0),
		ecCompatSchedEndpoint(t, "encode-k1", bylabel.RoleEncode, "k1", 0),
		ecCompatSchedEndpoint(t, "prefill-k2", bylabel.RolePrefill, "k2", 0),
	}

	_, err := ecCompatEPDScheduler(ctx, t).Schedule(ctx, imageRequest(), pool)
	assert.Error(t, err, "the prefill stage is required and no prefill endpoint can read the encoder cache")
}

// TestECCompatScheduleEncodeDecode runs a decode-first E/PD scheduler, in which the decode pick
// reads the encoder cache, with ec-compat-filter in the encode profile.
func TestECCompatScheduleEncodeDecode(t *testing.T) {
	ctx := utils.NewTestContext(t)
	filter := disagg.NewECCompatFilter("", disagg.ECCompatFilterParameters{})
	handler := disagg.NewDisaggProfileHandler(decode, prefill, encode, nil, disagg.NewAlwaysDisaggEncodeDecider())
	scheduler := scheduling.NewSchedulerWithConfig(scheduling.NewSchedulerConfig(handler, map[string]fwksched.SchedulerProfile{
		decode: ecCompatSchedProfile(ctx, bylabel.NewDecodeRole()),
		encode: ecCompatSchedProfile(ctx, bylabel.NewEncodeRole(), filter),
	}))
	pool := []fwksched.Endpoint{
		ecCompatSchedEndpoint(t, "decode-k1", bylabel.RolePrefillDecode, "k1", 0),
		ecCompatSchedEndpoint(t, "encode-k2", bylabel.RoleEncode, "k2", 0),
		ecCompatSchedEndpoint(t, "encode-k1", bylabel.RoleEncode, "k1", 5),
	}

	got, err := scheduler.Schedule(ctx, imageRequest(), pool)
	require.NoError(t, err)
	assert.Equal(t, "decode-k1", pickedName(t, got, decode))
	assert.Equal(t, "encode-k1", pickedName(t, got, encode))
}

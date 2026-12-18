/*
Copyright 2025 The llm-d Authors.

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
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/go-logr/logr/testr"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"github.com/google/uuid"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	k8stypes "k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log" // Import config for thresholds

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/utilization"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/disagg"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/loadaware"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
)

const (
	prefill = "prefill"
	decode  = "decode"

	// averageCharactersPerToken derives token counts from character-length
	// prompt fixtures in tests.
	averageCharactersPerToken = 4
)

// completionsBody builds a completions request body whose tokenized prompt carries
// len(prompt)/averageCharactersPerToken token IDs, which the decider reads as
// the input token count.
func completionsBody(prompt string) *fwkrequest.InferenceRequestBody {
	return &fwkrequest.InferenceRequestBody{
		Completions:      &fwkrequest.CompletionsRequest{Prompt: fwkrequest.Prompt{Raw: prompt}},
		TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, len(prompt)/averageCharactersPerToken)}}},
	}
}

// scrapedQueue returns metrics as a scrape at time at that reported queue
// waiting requests writes them.
func scrapedQueue(queue int, at time.Time) *fwkdl.Metrics {
	samples := fwkdl.NewScalarSampleUpdate(nil, "vllm", at, 0)
	samples.Observe(fwkdl.ScalarFieldWaitingQueueSize, float64(queue))
	return &fwkdl.Metrics{WaitingQueueSize: queue, UpdateTime: at, ScalarSamples: samples.Result()}
}

// Tests the scheduler expected behavior.
func TestPDSchedule(t *testing.T) {
	scrapedAt := time.Now()
	endpoint1 := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{
			ID:      k8stypes.NamespacedName{Name: "endpoint1"},
			Address: "1.2.3.4",
			Labels:  map[string]string{bylabel.RoleLabel: bylabel.RolePrefill},
		},
		scrapedQueue(0, scrapedAt),
		fwkdl.NewAttributes(),
	)
	endpoint2 := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{
			ID:      k8stypes.NamespacedName{Name: "endpoint2"},
			Address: "5.6.7.8",
			Labels:  map[string]string{bylabel.RoleLabel: bylabel.RoleDecode},
		},
		scrapedQueue(0, scrapedAt),
		fwkdl.NewAttributes(),
	)
	noRoleEndpoint1 := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{
			ID:      k8stypes.NamespacedName{Name: "noRoleEndpoint1"},
			Address: "1.1.1.1",
		},
		scrapedQueue(2, scrapedAt),
		fwkdl.NewAttributes(),
	)

	prefillDecodeResult := &fwksched.SchedulingResult{
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			decode: {
				TargetEndpoints: []fwksched.Endpoint{
					&fwksched.ScoredEndpoint{
						Endpoint: endpoint2,
					},
				},
			},
			prefill: {
				TargetEndpoints: []fwksched.Endpoint{
					&fwksched.ScoredEndpoint{
						Endpoint: endpoint1,
					},
				},
			},
		},

		PrimaryProfileName: decode,
		PrefillProfileName: prefill,
	}

	decodeResult := &fwksched.SchedulingResult{
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			decode: {
				TargetEndpoints: []fwksched.Endpoint{
					&fwksched.ScoredEndpoint{
						Endpoint: endpoint2,
					},
				},
			},
		},
		PrimaryProfileName: decode,
		PrefillProfileName: prefill,
	}

	tests := []struct {
		name     string
		req      *fwksched.InferenceRequest
		input    []fwksched.Endpoint
		wantRes  *fwksched.SchedulingResult
		wantRes2 *fwksched.SchedulingResult // a subsequent call to check prefix cache and how it affects PD
		err      bool
	}{
		{
			name: "no candidate endpoints",
			req: &fwksched.InferenceRequest{
				RequestID:   uuid.NewString(),
				TargetModel: "any-model",
				Body:        completionsBody("12345678901"),
			},
			input: []fwksched.Endpoint{},
			err:   true,
		},
		{
			name: "one decode endpoint, long prompt, no prefill endpoint available",
			req: &fwksched.InferenceRequest{
				RequestID:   uuid.NewString(),
				TargetModel: "critical",
				Body:        completionsBody("12345678901"),
			},
			// The long, uncached prompt makes the decider pick the prefill profile,
			// but no Prefill-role endpoint is present: the request must fail rather
			// than silently complete decode-only.
			input: []fwksched.Endpoint{endpoint2},
			err:   true,
		},
		{
			name: "one decode endpoint, long prompt, embeddings path, no prefill endpoint available",
			req: &fwksched.InferenceRequest{
				RequestID:   uuid.NewString(),
				TargetModel: "critical",
				Body:        completionsBody("12345678901"),
				Headers:     map[string]string{":path": reqcommon.PathEmbeddings},
			},
			// The sidecar has no P/D route for embeddings, so the request
			// completes decode-only instead of failing for a missing prefill pod.
			input:   []fwksched.Endpoint{endpoint2},
			wantRes: decodeResult,
		},
		{
			name: "1P1D - long prompt, embeddings path",
			req: &fwksched.InferenceRequest{
				RequestID:   uuid.NewString(),
				TargetModel: "critical",
				Body:        completionsBody("12345678906"),
				Headers:     map[string]string{":path": reqcommon.PathEmbeddings},
			},
			input:   []fwksched.Endpoint{endpoint1, endpoint2},
			wantRes: decodeResult,
		},
		{
			name: "one prefill endpoint, long prompt",
			req: &fwksched.InferenceRequest{
				RequestID:   uuid.NewString(),
				TargetModel: "critical",
				Body:        completionsBody("12345678901"),
			},
			// no Decode endpoint
			input: []fwksched.Endpoint{endpoint1},
			err:   true,
		},
		{
			name: "1P1D - long prompt",
			req: &fwksched.InferenceRequest{
				RequestID:   uuid.NewString(),
				TargetModel: "critical",
				Body:        completionsBody("12345678906"),
			},
			// endpoint2 will be picked in the decode profile result, endpoint1 will be in the prefill profile result
			input:    []fwksched.Endpoint{endpoint1, endpoint2},
			wantRes:  prefillDecodeResult,
			wantRes2: decodeResult,
		},
		{
			name: "1P1Dshort",
			req: &fwksched.InferenceRequest{
				RequestID:   uuid.NewString(),
				TargetModel: "critical",
				Body:        completionsBody("12345"),
			},
			// endpoint2 will be picked because it is the decode endpoint, endpoint1 shouldn't be picked,
			// because the prompt is too short
			input:    []fwksched.Endpoint{endpoint1, endpoint2},
			wantRes:  decodeResult,
			wantRes2: decodeResult,
		},
		{
			name: "TestRolesWithNoDecode",
			req: &fwksched.InferenceRequest{
				RequestID:   uuid.NewString(),
				TargetModel: "critical",
				Body:        completionsBody("12345678901"),
			},
			input: []fwksched.Endpoint{endpoint1, noRoleEndpoint1},
			wantRes: &fwksched.SchedulingResult{
				ProfileResults: map[string]*fwksched.ProfileRunResult{
					decode: {
						TargetEndpoints: []fwksched.Endpoint{
							&fwksched.ScoredEndpoint{
								Endpoint: noRoleEndpoint1,
							},
						},
					},
					prefill: {
						TargetEndpoints: []fwksched.Endpoint{
							&fwksched.ScoredEndpoint{
								Endpoint: endpoint1,
							},
						},
					},
				},
				PrimaryProfileName: decode,
				PrefillProfileName: prefill,
			},
		},
		{
			name: "1P2D - long prompt",
			req: &fwksched.InferenceRequest{
				RequestID:   uuid.NewString(),
				TargetModel: "critical",
				Body:        completionsBody("1234567890123456789012345678901234567890"),
			},
			// endpoint2 will be picked in the decode profile result cause it has higher score than noRoleEndpoint1
			// endpoint1 will be in the prefill profile result
			input:    []fwksched.Endpoint{endpoint1, endpoint2, noRoleEndpoint1},
			wantRes:  prefillDecodeResult,
			wantRes2: decodeResult,
		},
	}

	ctx := context.Background()
	logger := testr.New(t)
	ctx = log.IntoContext(ctx, logger)

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			//  initialize scheduler with config
			prefixScorer, err := prefix.New(ctx, prefix.PrefixCacheScorerPluginType, "")
			assert.NoError(t, err, "Prefix plugin creation returned unexpected error")
			datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{prefixScorer})

			prefillSchedulerProfile := scheduling.NewSchedulerProfile().
				WithFilters(bylabel.NewPrefillRole()).
				WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))
			err = prefillSchedulerProfile.AddPlugins(scheduling.NewWeightedScorer(prefixScorer, 50))
			assert.NoError(t, err, "SchedulerProfile AddPlugins returned unexpected error")

			decodeSchedulerProfile := scheduling.NewSchedulerProfile().
				WithFilters(bylabel.NewDecodeRole()).
				WithScorers(scheduling.NewWeightedScorer(loadaware.NewLoadAware(ctx, loadaware.QueueThresholdDefault), 1)).
				WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))
			err = decodeSchedulerProfile.AddPlugins(scheduling.NewWeightedScorer(prefixScorer, 0))
			assert.NoError(t, err, "SchedulerProfile AddPlugins returned unexpected error")

			deciderPlugin, err := disagg.NewPrefixBasedPDDecider(disagg.PrefixBasedPDDeciderConfig{NonCachedTokens: 2})
			assert.NoError(t, err)

			profileHandle := disagg.NewDisaggProfileHandler(decode, prefill, "",
				deciderPlugin, nil)

			schedulerConfig := scheduling.NewSchedulerConfig(profileHandle, map[string]fwksched.SchedulerProfile{
				prefill: prefillSchedulerProfile,
				decode:  decodeSchedulerProfile,
			})
			scheduler := scheduling.NewSchedulerWithConfig(schedulerConfig)

			inputTokens := len(test.req.Body.Completions.Prompt.Raw) / averageCharactersPerToken
			for _, pod := range test.input {
				pod.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(0, inputTokens, 1))
			}
			got, err := scheduler.Schedule(ctx, test.req, test.input)

			if test.err != (err != nil) {
				t.Errorf("Unexpected error, got %v, want %v", err, test.err)
			}
			if test.err {
				var typedErr errcommon.Error
				if !errors.As(err, &typedErr) {
					t.Fatalf("Schedule error is not an errcommon.Error: %v", err)
				}
				assert.Equal(t, errcommon.ServiceUnavailable, typedErr.Code)
				assert.Equal(t, string(errcommon.RequestDroppedReasonNoEndpoints), typedErr.Headers[errcommon.RequestDroppedReasonHeaderKey])
			}

			if diff := cmp.Diff(test.wantRes, got, cmpopts.IgnoreUnexported(fwkdl.Attributes{}), cmpopts.IgnoreFields(fwksched.ScoredEndpoint{}, "Score"),
				cmpopts.IgnoreFields(fwksched.ProfileRunResult{}, "ScoredCandidates")); diff != "" {
				t.Errorf("Unexpected output (-want +got): %v", diff)
			}
			if test.wantRes2 != nil { // Checking the prefix match in the decode pod.
				// update number of cached tokens for the following schedule call
				for _, pod := range test.input {
					pod.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(inputTokens, inputTokens, 1))
				}

				// Fresh request for the second schedule call so per-request
				// memoization from the first call doesn't leak. Production
				// models each schedule call as its own *InferenceRequest.
				nextReq := &fwksched.InferenceRequest{
					RequestID:   uuid.NewString(),
					TargetModel: test.req.TargetModel,
					Body:        test.req.Body,
					Headers:     test.req.Headers,
				}
				got, err = scheduler.Schedule(ctx, nextReq, test.input)
				if test.err != (err != nil) {
					t.Errorf("Unexpected error in schedule call, got %v, want %v", err, test.err)
				}

				if diff := cmp.Diff(test.wantRes2, got, cmpopts.IgnoreUnexported(fwkdl.Attributes{}), cmpopts.IgnoreFields(fwksched.ScoredEndpoint{}, "Score"),
					cmpopts.IgnoreFields(fwksched.ProfileRunResult{}, "ScoredCandidates")); diff != "" {
					t.Errorf("Unexpected output in subsequent schedule call (-want +got): %v", diff)
				}
			}
		})
	}
}

func TestPDSchedule_AggregatedFallback(t *testing.T) {
	const fallback = "fallback"
	const encode = "encode"
	capacity, err := utilization.Factory("capacity", json.NewDecoder(strings.NewReader(
		`{"conditions":[{"metric":"running-requests","maxValue":0}]}`)), nil)
	require.NoError(t, err)
	profiles := map[string]fwksched.SchedulerProfile{}
	for name, role := range map[string]string{decode: bylabel.RoleDecode, prefill: bylabel.RolePrefill, fallback: bylabel.RolePrefillDecode, encode: bylabel.RoleEncode} {
		selector, err := bylabel.NewSelector(name, &metav1.LabelSelector{MatchLabels: map[string]string{bylabel.RoleLabel: role}})
		require.NoError(t, err)
		profiles[name] = scheduling.NewSchedulerProfile().WithFilters(selector, capacity.(fwksched.Filter)).
			WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))
	}
	pod := func(role string, running int) fwksched.Endpoint {
		return fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
			ID: k8stypes.NamespacedName{Name: role}, Labels: map[string]string{bylabel.RoleLabel: role},
		}, &fwkdl.Metrics{RunningRequestsSize: running}, fwkdl.NewAttributes())
	}
	decodePod := pod(bylabel.RoleDecode, 0)
	prefillPod := pod(bylabel.RolePrefill, 0)
	backupPod := pod(bylabel.RolePrefillDecode, 0)
	encodePod := pod(bylabel.RoleEncode, 0)
	pd := disagg.NewDisaggProfileHandler(decode, prefill, "", &disagg.AlwaysDisaggPDDecider{}, nil).WithFallbackProfile(fallback)
	epd := disagg.NewDisaggProfileHandler(decode, prefill, encode, &disagg.AlwaysDisaggPDDecider{}, disagg.NewAlwaysDisaggEncodeDecider()).WithFallbackProfile(fallback)
	decodeOnly := disagg.NewDisaggProfileHandler(decode, prefill, "", nil, nil).WithFallbackProfile(fallback)
	schedule := func(t *testing.T, ctx context.Context, handler *disagg.Handler, endpoints []fwksched.Endpoint, wantRuns []string, wantDecisions float64) (*fwksched.InferenceRequest, *fwksched.SchedulingResult, error) {
		t.Helper()
		var runs []string
		observed := make(map[string]fwksched.SchedulerProfile, len(profiles))
		for name, profile := range profiles {
			observed[name] = profileFunc(func(ctx context.Context, req *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) (*fwksched.ProfileRunResult, error) {
				runs = append(runs, name)
				if name == prefill || name == fallback {
					_, hasPeer := fwksched.ReadRequestAttribute[fwksched.Endpoint](req, disagg.PeerEndpointAttributeKey)
					assert.Equal(t, name == prefill, hasPeer)
				}
				return profile.Run(ctx, req, endpoints)
			})
		}
		req := &fwksched.InferenceRequest{RequestID: uuid.NewString(), TargetModel: "critical", Body: completionsBody("12345678901"), Headers: map[string]string{reqcommon.RequestIDHeaderKey: "test-request"}}
		req.Body.TokenizedRequest.Prompts[0].MultiModalFeatures = []fwkrequest.MultiModalFeature{{Modality: reqcommon.ModalityImage, Hash: "image", Length: 1}}
		counter := disagg.LlmdDisaggDecisionCount.WithLabelValues(handler.TypedName().Name, handler.TypedName().Type, req.TargetModel, disagg.DisaggPathFallback)
		before := testutil.ToFloat64(counter)
		scheduler := scheduling.NewSchedulerWithConfig(scheduling.NewSchedulerConfig(handler, observed))
		result, err := scheduler.Schedule(ctx, req, endpoints)
		assert.Equal(t, wantRuns, runs)
		assert.Equal(t, before+wantDecisions, testutil.ToFloat64(counter))
		return req, result, err
	}

	for _, tc := range []struct {
		name      string
		handler   *disagg.Handler
		endpoints []fwksched.Endpoint
		runs      []string
	}{
		{"decode_unavailable", pd, []fwksched.Endpoint{prefillPod, backupPod}, []string{decode, fallback}},
		{"required_prefill_unavailable", pd, []fwksched.Endpoint{decodePod, backupPod}, []string{decode, prefill, fallback}},
		{"decode_at_capacity", pd, []fwksched.Endpoint{pod(bylabel.RoleDecode, 1), prefillPod, backupPod}, []string{decode, fallback}},
		{"required_prefill_at_capacity", pd, []fwksched.Endpoint{decodePod, pod(bylabel.RolePrefill, 1), backupPod}, []string{decode, prefill, fallback}},
		{"encode_succeeds_before_prefill_fails", epd, []fwksched.Endpoint{decodePod, backupPod, encodePod}, []string{decode, encode, prefill, fallback}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req, got, err := schedule(t, t.Context(), tc.handler, tc.endpoints, tc.runs, 1)
			require.NoError(t, err)
			require.Equal(t, fallback, got.PrimaryProfileName)
			require.Len(t, got.ProfileResults, 1)
			require.Equal(t, backupPod.GetMetadata().ID, got.PrimaryEndpoint().GetMetadata().ID)
			for _, header := range []string{routing.PrefillEndpointHeader, routing.PrefillDataParallelRankHeader, routing.EncoderEndpointsHeader} {
				routing.SetRoutingHeader(req.Headers, header, "stale")
			}
			require.NoError(t, tc.handler.PreRequest(t.Context(), req, got))
			assert.Equal(t, map[string]string{reqcommon.RequestIDHeaderKey: "test-request"}, req.Headers)
		})
	}

	t.Run("prefill_declined", func(t *testing.T) {
		_, got, err := schedule(t, t.Context(), decodeOnly, []fwksched.Endpoint{decodePod, backupPod}, []string{decode}, 0)
		require.NoError(t, err)
		assert.Equal(t, decode, got.PrimaryProfileName)
		assert.NotContains(t, got.ProfileResults, prefill)
	})
	t.Run("encode_unavailable_retains_pd", func(t *testing.T) {
		_, got, err := schedule(t, t.Context(), epd, []fwksched.Endpoint{decodePod, prefillPod, backupPod}, []string{decode, encode, prefill}, 0)
		require.NoError(t, err)
		assert.Equal(t, decode, got.PrimaryProfileName)
		assert.Contains(t, got.ProfileResults, prefill)
		assert.Nil(t, got.ProfileResults[encode])
	})

	cancelled, cancel := context.WithCancel(t.Context())
	cancel()
	for _, tc := range []struct {
		name      string
		ctx       context.Context
		handler   *disagg.Handler
		endpoints []fwksched.Endpoint
		runs      []string
	}{
		{"fallback_unavailable", t.Context(), pd, []fwksched.Endpoint{prefillPod}, []string{decode, fallback}},
		{"fallback_at_capacity", t.Context(), pd, []fwksched.Endpoint{pod(bylabel.RolePrefillDecode, 1)}, []string{decode, fallback}},
		{"request_cancelled", cancelled, pd, []fwksched.Endpoint{backupPod}, []string{decode}},
		{"encode_succeeds_but_fallback_unavailable", t.Context(), epd, []fwksched.Endpoint{decodePod, encodePod}, []string{decode, encode, prefill, fallback}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, got, err := schedule(t, tc.ctx, tc.handler, tc.endpoints, tc.runs, 0)
			require.Nil(t, got)
			var rejection errcommon.Error
			require.ErrorAs(t, err, &rejection)
			assert.Equal(t, errcommon.ServiceUnavailable, rejection.Code)
			assert.Equal(t, string(errcommon.RequestDroppedReasonNoEndpoints), rejection.Headers[errcommon.RequestDroppedReasonHeaderKey])
		})
	}
}

type profileFunc func(context.Context, *fwksched.InferenceRequest, []fwksched.Endpoint) (*fwksched.ProfileRunResult, error)

func (f profileFunc) Run(ctx context.Context, req *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) (*fwksched.ProfileRunResult, error) {
	return f(ctx, req, endpoints)
}

func TestPDSchedule_PrefillFirst(t *testing.T) {
	ctx := context.Background()
	scrapedAt := time.Now()

	endpoint1 := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{
			ID:      k8stypes.NamespacedName{Name: "endpoint1"},
			Address: "1.2.3.4",
			Labels:  map[string]string{bylabel.RoleLabel: bylabel.RolePrefill},
		},
		scrapedQueue(0, scrapedAt),
		fwkdl.NewAttributes(),
	)
	endpoint2 := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{
			ID:      k8stypes.NamespacedName{Name: "endpoint2"},
			Address: "5.6.7.8",
			Labels:  map[string]string{bylabel.RoleLabel: bylabel.RoleDecode},
		},
		scrapedQueue(0, scrapedAt),
		fwkdl.NewAttributes(),
	)

	prefillDecodeResult := &fwksched.SchedulingResult{
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			decode: {
				TargetEndpoints: []fwksched.Endpoint{
					&fwksched.ScoredEndpoint{
						Endpoint: endpoint2,
					},
				},
			},
			prefill: {
				TargetEndpoints: []fwksched.Endpoint{
					&fwksched.ScoredEndpoint{
						Endpoint: endpoint1,
					},
				},
			},
		},
		PrimaryProfileName: decode,
		PrefillProfileName: prefill,
	}

	prefillSchedulerProfile := scheduling.NewSchedulerProfile().
		WithFilters(bylabel.NewPrefillRole()).
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))

	decodeSchedulerProfile := scheduling.NewSchedulerProfile().
		WithFilters(bylabel.NewDecodeRole()).
		WithPicker(maxscore.NewMaxScorePicker(picker.DefaultMaxNumOfEndpoints))

	profileHandle := disagg.NewDisaggProfileHandler(decode, prefill, "",
		nil, nil).WithStageOrder(disagg.StageOrderPrefillFirst)

	schedulerConfig := scheduling.NewSchedulerConfig(profileHandle, map[string]fwksched.SchedulerProfile{
		prefill: prefillSchedulerProfile,
		decode:  decodeSchedulerProfile,
	})
	scheduler := scheduling.NewSchedulerWithConfig(schedulerConfig)

	req := &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: "critical",
		Body:        completionsBody("12345678906"),
	}
	input := []fwksched.Endpoint{endpoint1, endpoint2}

	got, err := scheduler.Schedule(ctx, req, input)
	assert.NoError(t, err)

	if diff := cmp.Diff(prefillDecodeResult, got, cmpopts.IgnoreUnexported(fwkdl.Attributes{}), cmpopts.IgnoreFields(fwksched.ScoredEndpoint{}, "Score"),
		cmpopts.IgnoreFields(fwksched.ProfileRunResult{}, "ScoredCandidates")); diff != "" {
		t.Errorf("Unexpected output (-want +got): %v", diff)
	}
}

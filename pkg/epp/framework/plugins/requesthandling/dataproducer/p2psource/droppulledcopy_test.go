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

package p2psource

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
)

type kvHintAction struct {
	ActionID      string         `json:"action_id"`
	ActionType    string         `json:"action_type"`
	ActionVersion string         `json:"action_version"`
	Payload       map[string]any `json:"payload"`
}

func parsedKVHintActions(t *testing.T, body *fwkrequest.InferenceRequestBody) []kvHintAction {
	t.Helper()
	payload, ok := body.Payload.(fwkrequest.PayloadMap)
	if !ok {
		return nil
	}
	raw, ok := payload[reqcommon.FieldKVHints]
	if !ok {
		return nil
	}
	encoded, err := json.Marshal(raw)
	require.NoError(t, err)
	var envelope struct {
		Actions []kvHintAction `json:"actions"`
	}
	if err := json.Unmarshal(encoded, &envelope); err != nil {
		return nil
	}
	return envelope.Actions
}

func countDropPulledCopyActions(actions []kvHintAction) int {
	count := 0
	for _, action := range actions {
		if action.ActionType == "cpu.invalidate" && action.ActionVersion == "1.0" &&
			action.Payload["scope"] == "promotions" {
			count++
		}
	}
	return count
}

// The drop-pulled-copy hint follows only a kept pull, when the option is on,
// the source has tier data, and the body is neither a remote_decoder prefill
// nor a decode request.
func TestPreRequest_DropPulledCopies(t *testing.T) {
	type endpointSpec struct {
		name    string
		address string
		blocks  int
		waiting int
		hasTier bool
	}
	const retainHint = `{"protocol_version":"0.1","message_id":"m1","actions":[` +
		`{"action_id":"a1","action_type":"cpu.retain","action_version":"1.0","payload":{"lease_id":"s","ttl_s":60}}]}`
	tests := []struct {
		name               string
		drop               bool
		eps                []endpointSpec
		bodyKind           string
		costModel          bool
		prefillProfile     bool
		wantSource         bool
		wantHint           bool
		wantExistingRetain bool
		wantInvalidHints   bool
	}{
		{
			name: "option_off",
			drop: false,
			eps: []endpointSpec{
				{name: "pod-a", address: "10.0.0.1", blocks: 1, hasTier: true},
				{name: "pod-b", address: "10.0.0.2", blocks: 4, hasTier: true},
			},
			wantSource: true,
		},
		{
			name: "option_on",
			drop: true,
			eps: []endpointSpec{
				{name: "pod-a", address: "10.0.0.1", blocks: 1, hasTier: true},
				{name: "pod-b", address: "10.0.0.2", blocks: 4, hasTier: true},
			},
			wantSource: true,
			wantHint:   true,
		},
		{
			name: "no_tier_data",
			drop: true,
			eps: []endpointSpec{
				{name: "pod-a", address: "10.0.0.1", blocks: 1},
				{name: "pod-b", address: "10.0.0.2", blocks: 4},
			},
			wantSource: true,
		},
		{
			name: "remote_decoder_prefill",
			drop: true,
			eps: []endpointSpec{
				{name: "pod-a", address: "10.0.0.1", blocks: 1, hasTier: true},
				{name: "pod-b", address: "10.0.0.2", blocks: 4, hasTier: true},
			},
			bodyKind:   "remote_decoder",
			wantSource: true,
		},
		{
			name: "null_remote_decoder",
			drop: true,
			eps: []endpointSpec{
				{name: "pod-a", address: "10.0.0.1", blocks: 1, hasTier: true},
				{name: "pod-b", address: "10.0.0.2", blocks: 4, hasTier: true},
			},
			bodyKind:   "null_remote_decoder",
			wantSource: true,
		},
		{
			name: "prefill_profile",
			drop: true,
			eps: []endpointSpec{
				{name: "pod-a", address: "10.0.0.1", blocks: 1, hasTier: true},
				{name: "pod-b", address: "10.0.0.2", blocks: 4, hasTier: true},
			},
			prefillProfile: true,
			wantSource:     true,
			wantHint:       true,
		},
		{
			name: "nixl_do_remote_decode",
			drop: true,
			eps: []endpointSpec{
				{name: "pod-a", address: "10.0.0.1", blocks: 1, hasTier: true},
				{name: "pod-b", address: "10.0.0.2", blocks: 4, hasTier: true},
			},
			bodyKind:   "do_remote_decode",
			wantSource: true,
			wantHint:   true,
		},
		{
			name: "declined_pull",
			drop: true,
			eps: []endpointSpec{
				{name: "pod-a", address: "10.0.0.1", blocks: 1, waiting: 1, hasTier: true},
				{name: "pod-b", address: "10.0.0.2", blocks: 4, hasTier: true},
			},
			costModel: true,
		},
		{
			name: "self_source",
			drop: true,
			eps: []endpointSpec{
				{name: "pod-a", address: "10.0.0.1", blocks: 4, hasTier: true},
			},
		},
		{
			name: "decode_request",
			drop: true,
			eps: []endpointSpec{
				{name: "pod-a", address: "10.0.0.1", blocks: 1, hasTier: true},
				{name: "pod-b", address: "10.0.0.2", blocks: 4, hasTier: true},
			},
			bodyKind: "remote_prefiller",
		},
		{
			name: "unparsed_body",
			drop: true,
			eps: []endpointSpec{
				{name: "pod-a", address: "10.0.0.1", blocks: 1, hasTier: true},
				{name: "pod-b", address: "10.0.0.2", blocks: 4, hasTier: true},
			},
			bodyKind: "raw",
		},
		{
			name: "trusted_caller_existing_kv_hints_kept",
			drop: true,
			eps: []endpointSpec{
				{name: "pod-a", address: "10.0.0.1", blocks: 1, hasTier: true},
				{name: "pod-b", address: "10.0.0.2", blocks: 4, hasTier: true},
			},
			bodyKind:           "existing_hints",
			wantSource:         true,
			wantHint:           true,
			wantExistingRetain: true,
		},
		{
			name: "invalid_kv_hints_leaves_pull",
			drop: true,
			eps: []endpointSpec{
				{name: "pod-a", address: "10.0.0.1", blocks: 1, hasTier: true},
				{name: "pod-b", address: "10.0.0.2", blocks: 4, hasTier: true},
			},
			bodyKind:         "invalid_hints",
			wantSource:       true,
			wantInvalidHints: true,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			cfg := Config{MinCachedTokenDelta: 1, DropPulledCopies: tc.drop}
			if tc.costModel {
				cfg.CostModel = rigCostModel()
			}
			p := New("test", cfg)

			eps := make([]scheduling.Endpoint, len(tc.eps))
			for i, spec := range tc.eps {
				switch {
				case !spec.hasTier:
					eps[i] = endpoint(p, spec.name, spec.address, spec.blocks)
				case spec.waiting != 0:
					eps[i] = tierEndpointWithLoad(p, spec.name, spec.address, spec.blocks, spec.waiting)
				default:
					eps[i] = tierEndpoint(p, spec.name, spec.address, spec.blocks,
						map[string]int{kvcache.CPUTier: spec.blocks})
				}
			}
			req := &scheduling.InferenceRequest{RequestID: "req-" + tc.name, Headers: map[string]string{}, Body: bodyWith(map[string]any{})}
			switch tc.bodyKind {
			case "remote_decoder":
				req.Body = bodyWith(map[string]any{
					reqcommon.FieldKVTransferParams: map[string]any{
						reqcommon.FieldRemoteDecoder: map[string]any{reqcommon.FieldKVRequestID: "K"},
					},
				})
			case "null_remote_decoder":
				req.Body = bodyWith(map[string]any{
					reqcommon.FieldKVTransferParams: map[string]any{reqcommon.FieldRemoteDecoder: nil},
				})
			case "do_remote_decode":
				req.Body = bodyWith(map[string]any{
					reqcommon.FieldKVTransferParams: map[string]any{
						reqcommon.FieldDoRemoteDecode: true,
					},
				})
			case "remote_prefiller":
				req.Body = bodyWith(map[string]any{
					reqcommon.FieldKVTransferParams: map[string]any{
						reqcommon.FieldRemotePrefiller: map[string]any{reqcommon.FieldKVRequestID: "K"},
					},
				})
			case "raw":
				req.Body = &fwkrequest.InferenceRequestBody{Payload: fwkrequest.RawPayload([]byte(`{}`))}
			case "existing_hints":
				req.Body = bodyWith(map[string]any{reqcommon.FieldKVHints: json.RawMessage(retainHint)})
			case "invalid_hints":
				req.Body = bodyWith(map[string]any{reqcommon.FieldKVHints: "not-an-envelope"})
			}

			result := decodeOnly(eps[0])
			if tc.prefillProfile {
				result = prefillOnly(eps[0])
			}
			require.NoError(t, p.Produce(ctx, req, eps))
			require.NoError(t, p.PreRequest(ctx, req, result))

			if tc.wantSource {
				assertSource(t, req, "10.0.0.2", defaultP2PConnectorPort)
			} else {
				assertNoSource(t, req)
			}
			actions := parsedKVHintActions(t, req.Body)
			if tc.wantHint {
				assert.Equal(t, 1, countDropPulledCopyActions(actions))
			} else {
				assert.Zero(t, countDropPulledCopyActions(actions))
			}
			if tc.wantExistingRetain {
				require.NotEmpty(t, actions)
				assert.Equal(t, "a1", actions[0].ActionID)
				assert.Equal(t, "cpu.retain", actions[0].ActionType)
			}
			if tc.wantInvalidHints {
				assert.Equal(t, "not-an-envelope", req.Body.Payload.(fwkrequest.PayloadMap)[reqcommon.FieldKVHints])
			}
		})
	}
}

// The decision log records dropPulledCopy on a pulled decision only when the
// option is on.
func TestPreRequest_DecisionLogDropPulledCopy(t *testing.T) {
	tests := []struct {
		name      string
		drop      bool
		tier      bool
		self      bool
		hints     any
		wantField string
	}{
		{name: "option_off_omits_field", drop: false, tier: true},
		{name: "option_on_and_hint_sent", drop: true, tier: true, wantField: `"dropPulledCopy"=true`},
		{name: "option_on_without_tier_data", drop: true, tier: false, wantField: `"dropPulledCopy"=false`},
		{name: "option_on_with_invalid_kv_hints", drop: true, tier: true, hints: "not-an-envelope", wantField: `"dropPulledCopy"=false`},
		{name: "non_pulled_decision_omits_field", drop: true, tier: true, self: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var lines []string
			capture := funcr.New(func(_, args string) { lines = append(lines, args) }, funcr.Options{Verbosity: int(logging.DEFAULT)})
			ctx := log.IntoContext(t.Context(), capture)
			p := New("test", Config{MinCachedTokenDelta: 1, DropPulledCopies: tc.drop})
			eps := []scheduling.Endpoint{
				endpoint(p, "pod-a", "10.0.0.1", 1),
				endpoint(p, "pod-b", "10.0.0.2", 4),
			}
			if tc.tier {
				eps[0] = tierEndpoint(p, "pod-a", "10.0.0.1", 1, map[string]int{kvcache.CPUTier: 1})
				eps[1] = tierEndpoint(p, "pod-b", "10.0.0.2", 4, map[string]int{kvcache.CPUTier: 4})
			}
			if tc.self {
				eps = []scheduling.Endpoint{tierEndpoint(p, "pod-a", "10.0.0.1", 4, map[string]int{kvcache.CPUTier: 4})}
			}
			body := map[string]any{}
			if tc.hints != nil {
				body[reqcommon.FieldKVHints] = tc.hints
			}
			req := &scheduling.InferenceRequest{RequestID: "req-log-" + tc.name, Headers: map[string]string{}, Body: bodyWith(body)}
			require.NoError(t, p.Produce(ctx, req, eps))
			require.NoError(t, p.PreRequest(ctx, req, decodeOnly(eps[0])))
			require.Len(t, lines, 1)
			if tc.wantField == "" {
				assert.NotContains(t, lines[0], `"dropPulledCopy"`)
			} else {
				assert.Contains(t, lines[0], tc.wantField)
			}
		})
	}
}

func TestPluginFactory_DropPulledCopies(t *testing.T) {
	off, err := PluginFactory("off", nil, nil)
	require.NoError(t, err)
	assert.False(t, off.(*Producer).dropPulledCopies)

	on, err := PluginFactory("on", json.NewDecoder(strings.NewReader(`{"dropPulledCopies": true}`)), nil)
	require.NoError(t, err)
	assert.True(t, on.(*Producer).dropPulledCopies)
}

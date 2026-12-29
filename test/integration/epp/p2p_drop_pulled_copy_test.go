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

package epp

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"testing"
	"time"

	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/go-zeromq/zmq4"
	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
	fwkepp "github.com/llm-d/llm-d-router/test/framework/epp"
	eppharness "github.com/llm-d/llm-d-router/test/framework/epp/harness"
	fwknet "github.com/llm-d/llm-d-router/test/framework/net"
)

func p2pForwardedBody(t *testing.T, h *eppharness.TestHarness) ([]byte, error) {
	t.Helper()
	client, err := extProcPb.NewExternalProcessorClient(h.GRPCConn()).Process(t.Context())
	if err != nil {
		return nil, err
	}
	defer func() { _ = client.CloseSend() }()
	body := `{"model":"` + modelMyModel + `","messages":[{"role":"user","content":"hi"}],` +
		`"max_tokens":10,"kv_transfer_params":{"prompt_token_ids":[1,2,3,4,5,6,7,8,9]}}`
	responses, err := fwkepp.StreamedRequest(t, client, fwkepp.ReqRaw(map[string]string{
		":path":                      "/v1/chat/completions",
		reqcommon.RequestIDHeaderKey: "p2p-drop-pulled-copy",
		metadata.ObjectiveKey:        modelMyModel,
		metadata.ModelNameRewriteKey: modelMyModelTarget,
	}, body), 2)
	if err != nil {
		return nil, err
	}
	if len(responses) != 2 {
		return nil, fmt.Errorf("got %d responses, want 2", len(responses))
	}
	return responses[1].GetRequestBody().GetResponse().GetBodyMutation().GetStreamedResponse().GetBody(), nil
}

// A request routed with dropPulledCopies on forwards both the pull source and
// the drop-pulled-copy hint in its body.
func TestP2PSource_DropPulledCopiesHermetic(t *testing.T) {
	ctx := t.Context()
	port, err := fwknet.GetFreePort()
	require.NoError(t, err)
	endpoint := fmt.Sprintf("tcp://127.0.0.1:%d", port)
	configText := fmt.Sprintf(`
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: openai-parser
- type: token-producer
  parameters:
    backend: passthrough
- type: precise-prefix-cache-producer
  name: precise-cache
  parameters:
    tokenProcessorConfig:
      blockSizeTokens: 2
    kvEventsConfig:
      discoverPods: false
      zmqEndpoint: %s
- type: p2p-source-producer
  name: p2p-cache-source
  parameters:
    prefixMatchInfoProducerName: precise-cache
    dropPulledCopies: true
- type: queue-scorer
- type: max-score-picker
- type: mock-metrics-source
- type: core-metrics-extractor
requestHandler:
  bodyFieldsSanitizationPolicy: trustCaller
  parsers:
  - pluginRef: openai-parser
dataLayer:
  injectDefaults: false
  sources:
  - pluginRef: mock-metrics-source
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: queue-scorer
  - pluginRef: max-score-picker
`, endpoint)
	h := eppharness.NewTestHarness(ctx, t, eppharness.WithStandardMode(), eppharness.WithConfigText(configText)).WithBaseResources()
	pods := []eppharness.PodState{eppharness.P(0, 0, 0.1, modelMyModelTarget), eppharness.P(1, 5, 0.1, modelMyModelTarget)}
	h.WithPods(pods).WaitForSync(len(pods), modelMyModel).WaitForMetricsDelivery()

	pub := zmq4.NewPub(ctx)
	require.NoError(t, pub.Dial(endpoint))
	t.Cleanup(func() { _ = pub.Close() })
	payload := func(pod string, event []any) ([]byte, []byte, error) {
		encoded, err := msgpack.Marshal([]any{1234567890.0, []any{event}, nil})
		if err != nil {
			return nil, nil, err
		}
		topic := []byte(fmt.Sprintf("kv@%s@%s", pod, modelMyModelTarget))
		return topic, encoded, nil
	}
	sourceTopic, sourcePayload, err := payload("192.168.1.2:8000", []any{
		string(kvevents.EventTypeBlockStored), []uint64{101, 102, 103, 104}, nil,
		[]uint32{1, 2, 3, 4, 5, 6, 7, 8}, 2, nil, "CPU",
	})
	require.NoError(t, err)
	computingTopic, computingPayload, err := payload("192.168.1.1:8000", []any{
		string(kvevents.EventTypeBlockStored), []uint64{101}, nil, []uint32{1, 2}, 2, nil, "CPU",
	})
	require.NoError(t, err)
	var seq uint64
	hasHint := func(body []byte) bool {
		var forwarded map[string]any
		if json.Unmarshal(body, &forwarded) != nil {
			return false
		}
		kv, _ := forwarded[reqcommon.FieldKVTransferParams].(map[string]any)
		if kv == nil || kv[reqcommon.FieldRemoteKVSource] == nil {
			return false
		}
		hints, _ := forwarded[reqcommon.FieldKVHints].(map[string]any)
		actions, _ := hints["actions"].([]any)
		for _, action := range actions {
			a, _ := action.(map[string]any)
			p, _ := a["payload"].(map[string]any)
			if a["action_type"] == "cpu.invalidate" && p["scope"] == "promotions" {
				return true
			}
		}
		return false
	}
	require.Eventually(t, func() bool {
		seq++
		for _, msg := range []struct {
			topic, payload []byte
		}{{sourceTopic, sourcePayload}, {computingTopic, computingPayload}} {
			if err := pub.Send(zmq4.NewMsgFrom(msg.topic, binary.BigEndian.AppendUint64(nil, seq), msg.payload)); err != nil {
				return false
			}
		}
		body, err := p2pForwardedBody(t, h)
		return err == nil && hasHint(body)
	}, 10*time.Second, 50*time.Millisecond, "request body must carry remote_kv_source and the drop hint")

	body, err := p2pForwardedBody(t, h)
	require.NoError(t, err)
	require.True(t, hasHint(body))
}

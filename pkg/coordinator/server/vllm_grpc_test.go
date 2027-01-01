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

package server_test

import (
	"bufio"
	"bytes"
	"context"
	"crypto/tls"
	"encoding/base64"
	"encoding/json"
	"io"
	"math"
	"net"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/google/go-cmp/cmp"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials"
	"google.golang.org/grpc/encoding/gzip"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/encoding/protowire"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/protoadapt"
	"google.golang.org/protobuf/testing/protocmp"
	"google.golang.org/protobuf/types/known/structpb"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/vllmwire"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/ec"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/metrics/metricstest"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline/builder"
	"github.com/llm-d/llm-d-router/pkg/coordinator/server"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps/asyncbroker"
)

func dialVLLMClient(t *testing.T, addr string) vllmpb.InferenceClient {
	t.Helper()
	return vllmpb.NewInferenceClient(grpctest.Dial(t, addr))
}

func newVLLMPDPipeline(t *testing.T, gw *gateway.Client, kvName string) *pipeline.Pipeline {
	t.Helper()
	prefill, err := steps.NewPrefillStep(gw, map[string]any{steps.ParamKVConnector: kvName})
	require.NoError(t, err)
	decode, err := steps.NewDecodeStep(gw, map[string]any{steps.ParamKVConnector: kvName})
	require.NoError(t, err)
	p, err := pipeline.NewWithForwardResponseHeaders(
		[]pipeline.Step{prefill, decode},
		[]string{reqcommon.DisaggregatedRevisionHeaderKey},
	)
	require.NoError(t, err)
	return p
}

func probeCount(t *testing.T, reg *prometheus.Registry, result string) float64 {
	t.Helper()
	families, err := reg.Gather()
	require.NoError(t, err)
	total := 0.0
	for _, family := range families {
		if family.GetName() != "llm_d_coordinator_conditional_decode_probes_total" {
			continue
		}
		for _, m := range family.GetMetric() {
			for _, l := range m.GetLabel() {
				if l.GetName() == "result" && l.GetValue() == result {
					total += m.GetCounter().GetValue()
				}
			}
		}
	}
	return total
}

func unmarshalGatewayVLLMReq(t *testing.T, r *http.Request) *vllmpb.GenerateRequest {
	t.Helper()
	var genReq vllmpb.GenerateRequest
	grpctest.ReadRequest(t, r, &genReq)
	return &genReq
}

func writeGatewayVLLMFrames(t *testing.T, w http.ResponseWriter, frames ...*vllmpb.GenerateResponse) {
	t.Helper()
	msgs := make([]proto.Message, len(frames))
	for i, f := range frames {
		msgs[i] = f
	}
	grpctest.WriteFrames(t, w, msgs...)
}

func TestVLLMGRPC_PrefillDecodeAllKVConnectors(t *testing.T) {
	for _, kvName := range []string{kv.NIXL, kv.SharedStorage, kv.Offloading} {
		t.Run(kvName, func(t *testing.T) {
			var (
				mu             sync.Mutex
				stageOrder     []string
				prefillDone    atomic.Bool
				prefillPath    string
				decodePath     string
				prefillReq     *vllmpb.GenerateRequest
				decodeReq      *vllmpb.GenerateRequest
				prefillHeaders http.Header
				decodeHeaders  http.Header
			)

			// Build a non-canonical intermediate stream frame (2-byte varint 0x81,0x00
			// for SequenceOutput.num_tokens = 1) so any re-marshal in the coordinator
			// would normalize it to 0x01 and fail the byte-exact check below.
			var seqBody []byte
			seqBody = protowire.AppendTag(seqBody, 3, protowire.VarintType) // num_tokens
			seqBody = append(seqBody, 0x81, 0x00)                           // non-canonical 1
			seqBody = protowire.AppendTag(seqBody, 4, protowire.VarintType) // token_ids
			seqBody = protowire.AppendVarint(seqBody, 101)
			var respPayload []byte
			respPayload = protowire.AppendTag(respPayload, 2, protowire.BytesType) // outputs
			respPayload = protowire.AppendBytes(respPayload, seqBody)
			nonCanonicalIntermediateFrame := grpctest.FramePayload(t, respPayload)

			gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				require.Equal(t, 2, r.ProtoMajor, "gateway must receive HTTP/2")
				genReq := unmarshalGatewayVLLMReq(t, r)
				phase := r.Header.Get(reqcommon.EPPProfileHeaderKey)

				switch phase {
				case gateway.PhasePrefill:
					mu.Lock()
					stageOrder = append(stageOrder, "prefill")
					prefillPath = r.URL.Path
					prefillReq = proto.Clone(genReq).(*vllmpb.GenerateRequest)
					prefillHeaders = r.Header.Clone()
					mu.Unlock()

					w.Header().Set(reqcommon.PeerTopologyHeaderKey, "host=node-p,zone=us-central1-a")
					w.Header().Set(reqcommon.DisaggregatedRevisionHeaderKey, "rev-vllm-42")
					if kvName == kv.Offloading {
						w.Header().Set(routing.KVCachePrefillHeader, "10.4.5.6:29500")
					}

					var kvOut *structpb.Struct
					if kvName == kv.NIXL {
						var sErr error
						kvOut, sErr = structpb.NewStruct(map[string]any{
							"do_remote_prefill": true,
							"remote_engine_id":  "eng-prefill-1",
							"remote_host":       "10.1.2.3",
							"remote_port":       5557,
							"remote_block_ids":  []any{11, 12},
						})
						require.NoError(t, sErr)
					}
					prefillDone.Store(true)
					writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{
						PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 64},
						Outputs: &vllmpb.SequenceOutput{
							NumTokens: 1,
							TokenIds:  []uint32{99},
							FinishInfo: &vllmpb.FinishInfo{
								FinishReason:     vllmpb.FinishInfo_LENGTH,
								NumOutputTokens:  1,
								NumCachedTokens:  proto.Uint32(36),
								KvTransferParams: kvOut,
							},
						},
					})

				case gateway.PhaseDecode:
					require.True(t, prefillDone.Load(), "vLLM P/D must execute sequentially: prefill before decode")
					mu.Lock()
					stageOrder = append(stageOrder, "decode")
					decodePath = r.URL.Path
					decodeReq = proto.Clone(genReq).(*vllmpb.GenerateRequest)
					decodeHeaders = r.Header.Clone()
					mu.Unlock()

					w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
					w.Header().Set("x-worker-pod", "decode-pod-7")
					w.Header().Set(reqcommon.PeerTopologyHeaderKey, "internal-must-be-stripped")
					w.WriteHeader(http.StatusOK)

					terminalFrame := grpctest.Frame(t, &vllmpb.GenerateResponse{
						PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 64},
						Outputs: &vllmpb.SequenceOutput{
							NumTokens: 1,
							TokenIds:  []uint32{102},
							Text:      "world",
							FinishInfo: &vllmpb.FinishInfo{
								FinishReason:    vllmpb.FinishInfo_STOP,
								StopReason:      &vllmpb.FinishInfo_StopTokenId{StopTokenId: 2},
								NumOutputTokens: 2,
								// Decode worker reports 64 handoff blocks; coordinator must
								// overwrite this with prefill's 36 prompt-cache hits.
								NumCachedTokens: proto.Uint32(64),
							},
						},
					})

					if r.URL.Path == vllmpb.Inference_GenerateStream_FullMethodName {
						_, _ = w.Write(nonCanonicalIntermediateFrame)
						_ = http.NewResponseController(w).Flush()
					}
					_, _ = w.Write(terminalFrame)
					grpctest.WriteStatusTrailer(w, codes.OK, "")

				default:
					t.Errorf("unexpected phase %q", phase)
				}
			}))

			gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
			addr := startCoordinatorH2C(t, config.ServerConfig{}, newVLLMPDPipeline(t, gwClient, kvName), gwClient)
			client := dialVLLMClient(t, addr)

			attackerKV, err := structpb.NewStruct(map[string]any{"remote_host": "evil.internal"})
			require.NoError(t, err)
			attackerEC, err := structpb.NewStruct(map[string]any{"evil_hash": "evil"})
			require.NoError(t, err)

			clientReq := &vllmpb.GenerateRequest{
				RequestId: "client-req-1",
				Model:     "meta-llama/Llama-3.1-8B",
				Prompt:    &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 10, 20, 30}}},
				Stopping:  &vllmpb.StoppingCriteria{MaxNewTokens: 64, MinNewTokens: 8},
				Response:  &vllmpb.ResponseOptions{OutputTokenIds: true, OutputText: proto.Bool(true)},
				Kv: &vllmpb.KVCacheParameters{
					CacheSalt:                "tenant-salt",
					BypassPrefixCache:        true,
					KvTransferParamsEncoding: &vllmpb.KVCacheParameters_KvTransferParams{KvTransferParams: attackerKV},
					EcTransferParamsEncoding: &vllmpb.KVCacheParameters_EcTransferParams{EcTransferParams: attackerEC},
				},
			}

			mdCtx := metadata.NewOutgoingContext(testCtx(t), metadata.Pairs(
				reqcommon.RequestIDHeaderKey, "trace-req-99",
				"x-data-parallel-rank", "3",
				reqcommon.EPPProfileHeaderKey, "attacker-injected-profile",
			))

			// 1. Unary /vllm.Inference/Generate
			var respHeader metadata.MD
			unaryResp, err := client.Generate(mdCtx, clientReq, grpc.Header(&respHeader))
			require.NoError(t, err)
			require.Equal(t, uint32(36), unaryResp.GetOutputs().GetFinishInfo().GetNumCachedTokens())
			require.Equal(t, []uint32{102}, unaryResp.GetOutputs().GetTokenIds())
			require.Equal(t, []string{"decode-pod-7"}, respHeader.Get("x-worker-pod"))
			require.Empty(t, respHeader.Get(reqcommon.PeerTopologyHeaderKey), "internal topology header must be stripped")

			mu.Lock()
			require.Equal(t, []string{"prefill", "decode"}, stageOrder)
			require.Equal(t, vllmpb.Inference_Generate_FullMethodName, prefillPath)
			require.Equal(t, vllmpb.Inference_Generate_FullMethodName, decodePath)

			// Prefill overrides stopping (max_new_tokens=1, min_new_tokens=0), preserves
			// cache_salt & bypass_prefix_cache, and strips client transfer params.
			require.Equal(t, uint32(1), prefillReq.GetStopping().GetMaxNewTokens())
			require.Zero(t, prefillReq.GetStopping().GetMinNewTokens())
			require.Equal(t, "tenant-salt", prefillReq.GetKv().GetCacheSalt())
			require.True(t, prefillReq.GetKv().GetBypassPrefixCache())
			require.Nil(t, prefillReq.GetKv().GetEcTransferParams())

			// Decode preserves client stopping (max=64, min=8) and KV cache flags.
			require.Equal(t, uint32(64), decodeReq.GetStopping().GetMaxNewTokens())
			require.Equal(t, uint32(8), decodeReq.GetStopping().GetMinNewTokens())
			require.Equal(t, "tenant-salt", decodeReq.GetKv().GetCacheSalt())
			require.True(t, decodeReq.GetKv().GetBypassPrefixCache())
			require.Nil(t, decodeReq.GetKv().GetEcTransferParams())

			// Each leg's request is rebuilt from the wire segments, so the client's
			// token prompt must reach both legs without being rendered to text.
			require.Equal(t, []uint32{1, 10, 20, 30}, prefillReq.GetTokenIds().GetIds())
			require.Empty(t, prefillReq.GetText())
			require.Equal(t, []uint32{1, 10, 20, 30}, decodeReq.GetTokenIds().GetIds())
			require.Empty(t, decodeReq.GetText())

			// Headers propagated cleanly across stages while stripping attacker profile.
			require.Equal(t, gateway.PhasePrefill, prefillHeaders.Get(reqcommon.EPPProfileHeaderKey))
			require.Equal(t, "trace-req-99", prefillHeaders.Get(reqcommon.RequestIDHeaderKey))
			require.Equal(t, "3", prefillHeaders.Get("X-Data-Parallel-Rank"))
			require.Equal(t, "trace-req-99", decodeHeaders.Get(reqcommon.RequestIDHeaderKey))
			require.Equal(t, "3", decodeHeaders.Get("X-Data-Parallel-Rank"))
			require.Equal(t, "host=node-p,zone=us-central1-a", decodeHeaders.Get(reqcommon.PeerTopologyHeaderKey))
			require.Equal(t, "rev-vllm-42", decodeHeaders.Get(reqcommon.DisaggregatedRevisionHeaderKey))

			switch kvName {
			case kv.NIXL:
				require.Equal(t, true, prefillReq.GetKv().GetKvTransferParams().AsMap()["do_remote_decode"])
				require.Equal(t, "10.1.2.3", decodeReq.GetKv().GetKvTransferParams().AsMap()["remote_host"])
			case kv.SharedStorage:
				require.Equal(t, map[string]any{
					"do_remote_decode":  true,
					"do_remote_prefill": false,
				}, prefillReq.GetKv().GetKvTransferParams().AsMap())
				require.Equal(t, map[string]any{
					"do_remote_decode":  false,
					"do_remote_prefill": true,
				}, decodeReq.GetKv().GetKvTransferParams().AsMap())
			case kv.Offloading:
				remoteDec, _ := prefillReq.GetKv().GetKvTransferParams().AsMap()["remote_decoder"].(map[string]any)
				kvReqID, _ := remoteDec["kv_request_id"].(string)
				require.NotEmpty(t, kvReqID)
				decodeKV := decodeReq.GetKv().GetKvTransferParams().AsMap()
				require.Equal(t, map[string]any{
					"kv_request_id": kvReqID,
					"remote_host":   "10.4.5.6",
					"remote_port":   float64(29500),
				}, decodeKV["remote_prefiller"])
			}
			stageOrder = nil
			prefillDone.Store(false)
			mu.Unlock()

			// 2. Streaming /vllm.Inference/GenerateStream — verify raw wire bytes on
			// intermediate frame are forwarded verbatim without re-marshaling.
			rawBody := grpctest.Frame(t, clientReq)
			h2Client := gateway.New(config.GatewayConfig{Address: "http://" + addr})
			streamHTTPResp, err := h2Client.StreamGRPC(
				testCtx(t),
				vllmpb.Inference_GenerateStream_FullMethodName,
				map[string]string{reqcommon.RequestIDHeaderKey: "stream-req-1"},
				rawBody,
			)
			require.NoError(t, err)
			defer func() { _ = streamHTTPResp.Body.Close() }()

			frames := grpctest.ReadFrames(t, streamHTTPResp.Body)
			require.Len(t, frames, 2)
			require.Equal(t, nonCanonicalIntermediateFrame, frames[0], "intermediate token frame must be forwarded verbatim without re-marshal")

			var termResp vllmpb.GenerateResponse
			grpctest.Unmarshal(t, frames[1], &termResp)
			require.Equal(t, uint32(36), termResp.GetOutputs().GetFinishInfo().GetNumCachedTokens())

			statusStr, ok := grpcframe.Status(streamHTTPResp.Trailer)
			require.True(t, ok)
			require.Equal(t, grpcframe.StatusOK, statusStr)
		})
	}

	t.Run("kv-offloading missing prefill p2p header returns Internal and records prefill step error", func(t *testing.T) {
		reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
		var decodeCalled atomic.Bool
		gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch r.Header.Get(reqcommon.EPPProfileHeaderKey) {
			case gateway.PhasePrefill:
				// Intentionally omit x-llm-d-kv-cache-prefill-p2p-host-port.
				writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{
					Outputs: &vllmpb.SequenceOutput{
						FinishInfo: &vllmpb.FinishInfo{FinishReason: vllmpb.FinishInfo_LENGTH, NumOutputTokens: 1},
					},
				})
			case gateway.PhaseDecode:
				decodeCalled.Store(true)
			}
		}))

		gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
		addr := startCoordinatorH2C(t, config.ServerConfig{}, newVLLMPDPipeline(t, gwClient, kv.Offloading), gwClient)
		client := dialVLLMClient(t, addr)

		_, err := client.Generate(testCtx(t), &vllmpb.GenerateRequest{
			Prompt: &vllmpb.GenerateRequest_Text{Text: "missing offloading header"},
		})
		require.Equal(t, codes.Internal, status.Code(err))
		require.False(t, decodeCalled.Load())
		require.Equal(t, float64(1), stepErrors(t, reg, steps.PrefillStepName))
		require.Zero(t, stepErrors(t, reg, steps.DecodeStepName))
	})
}

func TestVLLMGRPC_ConditionalDecodeHitAndMiss(t *testing.T) {
	newCondPipeline := func(t *testing.T, gw *gateway.Client) *pipeline.Pipeline {
		t.Helper()
		cond, err := steps.NewConditionalDecodeStep(gw, nil)
		require.NoError(t, err)
		prefill, err := steps.NewPrefillStep(gw, map[string]any{steps.ParamKVConnector: kv.SharedStorage})
		require.NoError(t, err)
		decode, err := steps.NewDecodeStep(gw, map[string]any{steps.ParamKVConnector: kv.SharedStorage})
		require.NoError(t, err)
		return pipeline.New([]pipeline.Step{cond, prefill, decode})
	}

	t.Run("cache_hit_short_circuits_prefill_and_decode_and_sends_media_on_probe", func(t *testing.T) {
		reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
		var (
			prefillCalls, regularDecodeCalls atomic.Int32
			mu                               sync.Mutex
			probeReq                         *vllmpb.GenerateRequest
		)

		gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			genReq := unmarshalGatewayVLLMReq(t, r)
			phase := r.Header.Get(reqcommon.EPPProfileHeaderKey)
			if phase == gateway.PhaseDecode && r.Header.Get("Prefer") == "if-available" {
				mu.Lock()
				probeReq = proto.Clone(genReq).(*vllmpb.GenerateRequest)
				mu.Unlock()
				writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{
					Outputs: &vllmpb.SequenceOutput{
						Text:     "cached-hit",
						TokenIds: []uint32{77},
						FinishInfo: &vllmpb.FinishInfo{
							FinishReason:    vllmpb.FinishInfo_STOP,
							NumOutputTokens: 1,
							NumCachedTokens: proto.Uint32(16),
						},
					},
				})
				return
			}
			if phase == gateway.PhasePrefill {
				prefillCalls.Add(1)
			} else {
				regularDecodeCalls.Add(1)
			}
		}))

		gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
		addr := startCoordinatorH2C(t, config.ServerConfig{}, newCondPipeline(t, gwClient), gwClient)
		client := dialVLLMClient(t, addr)

		resp, err := client.Generate(testCtx(t), &vllmpb.GenerateRequest{
			Prompt: &vllmpb.GenerateRequest_Text{Text: "hit"},
			Media: []*vllmpb.MediaItem{
				{
					Modality: vllmpb.Modality_MODALITY_IMAGE,
					Uuid:     "probe-img-1",
					Source:   &vllmpb.MediaItem_RawBytes{RawBytes: []byte("pixel-bytes")},
				},
			},
		})
		require.NoError(t, err)
		require.Equal(t, "cached-hit", resp.GetOutputs().GetText())
		require.Zero(t, prefillCalls.Load())
		require.Zero(t, regularDecodeCalls.Load())
		require.Equal(t, float64(1), probeCount(t, reg, coordmetrics.ProbeResultServed))
		mu.Lock()
		require.Len(t, probeReq.GetMedia(), 1)
		require.Equal(t, []byte("pixel-bytes"), probeReq.GetMedia()[0].GetRawBytes())
		mu.Unlock()
	})

	for _, missMode := range []string{"grpc_trailers_only", "grpc_trailing_header", "http_412"} {
		t.Run("cache miss via "+missMode+" falls through to prefill and decode", func(t *testing.T) {
			reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
			var prefillCalls, decodeCalls atomic.Int32

			gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				phase := r.Header.Get(reqcommon.EPPProfileHeaderKey)
				if phase == gateway.PhaseDecode && r.Header.Get("Prefer") == "if-available" {
					switch missMode {
					case "grpc_trailers_only":
						grpcframe.WriteError(w, codes.FailedPrecondition, "prefix cache below threshold")
					case "grpc_trailing_header":
						w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
						w.WriteHeader(http.StatusOK)
						_ = http.NewResponseController(w).Flush()
						grpctest.WriteStatusTrailer(w, codes.FailedPrecondition, "")
					case "http_412":
						w.WriteHeader(http.StatusPreconditionFailed)
					}
					return
				}
				switch phase {
				case gateway.PhasePrefill:
					prefillCalls.Add(1)
					writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{
						Outputs: &vllmpb.SequenceOutput{
							FinishInfo: &vllmpb.FinishInfo{
								FinishReason:    vllmpb.FinishInfo_LENGTH,
								NumOutputTokens: 1,
								NumCachedTokens: proto.Uint32(12),
							},
						},
					})
				case gateway.PhaseDecode:
					decodeCalls.Add(1)
					writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{
						Outputs: &vllmpb.SequenceOutput{
							Text:     "from-pd",
							TokenIds: []uint32{88},
							FinishInfo: &vllmpb.FinishInfo{
								FinishReason:    vllmpb.FinishInfo_STOP,
								NumOutputTokens: 1,
								NumCachedTokens: proto.Uint32(64),
							},
						},
					})
				}
			}))

			gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
			addr := startCoordinatorH2C(t, config.ServerConfig{}, newCondPipeline(t, gwClient), gwClient)
			client := dialVLLMClient(t, addr)

			stream, err := client.GenerateStream(testCtx(t), &vllmpb.GenerateRequest{
				Prompt: &vllmpb.GenerateRequest_Text{Text: "miss"},
			})
			require.NoError(t, err)
			msg, err := stream.Recv()
			require.NoError(t, err)
			require.Equal(t, "from-pd", msg.GetOutputs().GetText())
			require.Equal(t, uint32(12), msg.GetOutputs().GetFinishInfo().GetNumCachedTokens())
			_, err = stream.Recv()
			require.ErrorIs(t, err, io.EOF)

			require.Equal(t, int32(1), prefillCalls.Load())
			require.Equal(t, int32(1), decodeCalls.Load())
			require.Equal(t, float64(1), probeCount(t, reg, coordmetrics.ProbeResultDeferred))
		})
	}
}

func requirePreparedPrompt(t *testing.T, prompt *vllmpb.PromptInfo, prefill, decode *vllmpb.GenerateRequest) {
	t.Helper()
	for _, req := range []*vllmpb.GenerateRequest{prefill, decode} {
		require.Equal(t, prompt.GetTokenIds(), req.GetTokenIds().GetIds())
		require.Empty(t, cmp.Diff(prompt.GetMedia(), req.GetMedia(), protocmp.Transform()))
		require.Nil(t, req.GetMediaIoKwargs())
	}
	require.NotNil(t, decode.GetKv().GetKvTransferParams())
	require.Nil(t, decode.GetKv().GetEcTransferParams())
}

func TestVLLMGRPC_EncodePrefillDecodeMultimodalAndSkipsJSONSteps(t *testing.T) {
	mr := miniredis.RunT(t)
	prompt := &vllmpb.PromptInfo{
		TokenIds: []uint32{1, 151655, 151655, 151655, 2},
		Media: []*vllmpb.MediaItem{
			{Modality: vllmpb.Modality_MODALITY_IMAGE, Uuid: "img-hash-1", Source: &vllmpb.MediaItem_Features{Features: &vllmpb.PreprocessedMediaFeatures{
				Identifier: "img-hash-1", MmHash: proto.String("img-hash-1"), Offset: 1, Length: 1, Kwargs: []byte{0x80},
			}}},
			{Modality: vllmpb.Modality_MODALITY_IMAGE, Uuid: "img-uri-2", Source: &vllmpb.MediaItem_Features{Features: &vllmpb.PreprocessedMediaFeatures{
				Identifier: "img-hash-2", Offset: 2, Length: 2, Kwargs: []byte{0x81, 0xa3, 'c', 'p', 'u', 1},
			}}},
		},
	}
	kvOut, err := structpb.NewStruct(map[string]any{
		"do_remote_prefill": true,
		"remote_block_ids":  []any{[]any{1}},
		"remote_host":       "10.8.0.2",
		"remote_port":       6002,
	})
	require.NoError(t, err)

	for _, ecName := range []string{ec.NIXL, ec.SharedStorage} {
		t.Run(ecName, func(t *testing.T) {
			var (
				mu         sync.Mutex
				stages     []string
				encodeReq  *vllmpb.GenerateRequest
				prefillReq *vllmpb.GenerateRequest
				decodeReq  *vllmpb.GenerateRequest
			)

			var ecOut *structpb.Struct
			if ecName == ec.NIXL {
				desc := map[string]any{"remote_host": "10.8.0.1", "remote_port": 6001}
				ecOut, err = structpb.NewStruct(map[string]any{"img-hash-1": desc, "img-hash-2": desc})
				require.NoError(t, err)
			}
			gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				genReq := unmarshalGatewayVLLMReq(t, r)
				phase := r.Header.Get(reqcommon.EPPProfileHeaderKey)

				mu.Lock()
				stages = append(stages, phase)
				mu.Unlock()

				switch phase {
				case gateway.PhaseEncode:
					mu.Lock()
					encodeReq = proto.Clone(genReq).(*vllmpb.GenerateRequest)
					mu.Unlock()
					writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{
						PromptInfo: prompt,
						Outputs: &vllmpb.SequenceOutput{
							FinishInfo: &vllmpb.FinishInfo{
								FinishReason:     vllmpb.FinishInfo_LENGTH,
								NumOutputTokens:  1,
								EcTransferParams: ecOut,
							},
						},
					})

				case gateway.PhasePrefill:
					mu.Lock()
					prefillReq = proto.Clone(genReq).(*vllmpb.GenerateRequest)
					mu.Unlock()
					writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{
						Outputs: &vllmpb.SequenceOutput{
							FinishInfo: &vllmpb.FinishInfo{
								FinishReason:     vllmpb.FinishInfo_LENGTH,
								NumOutputTokens:  1,
								NumCachedTokens:  proto.Uint32(8),
								KvTransferParams: kvOut,
							},
						},
					})

				case gateway.PhaseDecode:
					mu.Lock()
					decodeReq = proto.Clone(genReq).(*vllmpb.GenerateRequest)
					mu.Unlock()
					writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{
						Outputs: &vllmpb.SequenceOutput{
							Text:     "mm-answer",
							TokenIds: []uint32{500},
							FinishInfo: &vllmpb.FinishInfo{
								FinishReason:    vllmpb.FinishInfo_STOP,
								NumOutputTokens: 1,
								NumCachedTokens: proto.Uint32(32),
							},
						},
					})
				}
			}))

			gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
			cfg := &config.Config{
				Pipeline: config.PipelineConfig{
					WorkerProtocol: config.WorkerProtocolGRPC,
					KVConnector:    kv.NIXL,
					ECConnector:    ecName,
					WorkerFormat:   config.WorkerFormatTokens,
					Steps: []config.StepConfig{
						{
							Type: asyncbroker.StepName,
							Params: map[string]any{
								"redis_url":   "redis://" + mr.Addr(),
								"wakeup_mode": "poll",
							},
						},
						{Type: steps.ReplaceMediaURLsStepName},
						{Type: steps.RenderStepName, Params: map[string]any{"address": "http://127.0.0.1:1"}},
						{Type: steps.EncodeStepName},
						{Type: steps.PrefillStepName},
						{Type: steps.DecodeStepName},
					},
				},
			}
			p, err := builder.Build(cfg, gwClient)
			require.NoError(t, err)

			addr := startCoordinatorH2C(t, config.ServerConfig{}, p, gwClient, server.WithWorkerProtocol(config.WorkerProtocolGRPC))
			client := dialVLLMClient(t, addr)

			// Even with x-async-mode: enqueue, async-broker leaves native gRPC untouched.
			mdCtx := metadata.NewOutgoingContext(testCtx(t), metadata.Pairs("x-async-mode", "enqueue"))
			resp, err := client.Generate(mdCtx, &vllmpb.GenerateRequest{
				Model:    "qwen-vl",
				Prompt:   &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 151655, 2}}},
				Stopping: &vllmpb.StoppingCriteria{MaxNewTokens: 32, MinNewTokens: 5},
				Media: []*vllmpb.MediaItem{
					{
						Modality: vllmpb.Modality_MODALITY_IMAGE,
						Uuid:     "img-hash-1",
						Source: &vllmpb.MediaItem_Features{
							Features: &vllmpb.PreprocessedMediaFeatures{
								Identifier: "img-hash-1",
								Offset:     1,
								Length:     1,
								MmHash:     proto.String("img-hash-1"),
								Kwargs:     []byte("raw-tensor"),
							},
						},
					},
					{
						Modality: vllmpb.Modality_MODALITY_IMAGE,
						Uuid:     "img-uri-2",
						Source:   &vllmpb.MediaItem_DataUri{DataUri: "data:image/png;base64,AAAA"},
					},
				},
			})
			require.NoError(t, err)
			require.Equal(t, "mm-answer", resp.GetOutputs().GetText())
			require.Equal(t, uint32(8), resp.GetOutputs().GetFinishInfo().GetNumCachedTokens())

			mu.Lock()
			defer mu.Unlock()
			require.Equal(t, []string{gateway.PhaseEncode, gateway.PhasePrefill, gateway.PhaseDecode}, stages)

			require.Equal(t, uint32(1), encodeReq.GetStopping().GetMaxNewTokens())
			require.Zero(t, encodeReq.GetStopping().GetMinNewTokens())
			require.True(t, encodeReq.GetResponse().GetPromptTokenIds())
			require.True(t, encodeReq.GetResponse().GetPromptMedia())
			require.Len(t, encodeReq.GetMedia(), 2)
			require.Equal(t, []byte("raw-tensor"), encodeReq.GetMedia()[0].GetFeatures().GetKwargs())
			require.Equal(t, "data:image/png;base64,AAAA", encodeReq.GetMedia()[1].GetDataUri())

			requirePreparedPrompt(t, prompt, prefillReq, decodeReq)
			require.Empty(t, cmp.Diff(ecOut, prefillReq.GetKv().GetEcTransferParams(), protocmp.Transform()))
		})
	}
}

type stubVLLMInferenceServer struct {
	vllmpb.UnimplementedInferenceServer
	mu      sync.Mutex
	lastReq *vllmpb.GenerateRequest
}

func (s *stubVLLMInferenceServer) Generate(_ context.Context, req *vllmpb.GenerateRequest) (*vllmpb.GenerateResponse, error) {
	s.mu.Lock()
	s.lastReq = proto.Clone(req).(*vllmpb.GenerateRequest)
	s.mu.Unlock()
	return &vllmpb.GenerateResponse{
		PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 4},
		Outputs: &vllmpb.SequenceOutput{
			Text:      "unary:" + req.GetText(),
			NumTokens: 1,
			TokenIds:  []uint32{7},
			FinishInfo: &vllmpb.FinishInfo{
				FinishReason:    vllmpb.FinishInfo_STOP,
				NumOutputTokens: 1,
				NumCachedTokens: proto.Uint32(2),
			},
		},
	}, nil
}

func (s *stubVLLMInferenceServer) GenerateStream(req *vllmpb.GenerateRequest, stream grpc.ServerStreamingServer[vllmpb.GenerateResponse]) error {
	s.mu.Lock()
	s.lastReq = proto.Clone(req).(*vllmpb.GenerateRequest)
	s.mu.Unlock()
	if err := stream.Send(&vllmpb.GenerateResponse{
		PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 4},
		Outputs:    &vllmpb.SequenceOutput{Text: "tok1:", NumTokens: 1, TokenIds: []uint32{7}},
	}); err != nil {
		return err
	}
	return stream.Send(&vllmpb.GenerateResponse{
		Outputs: &vllmpb.SequenceOutput{
			Text:      req.GetText(),
			NumTokens: 1,
			TokenIds:  []uint32{8},
			FinishInfo: &vllmpb.FinishInfo{
				FinishReason:    vllmpb.FinishInfo_STOP,
				NumOutputTokens: 2,
				NumCachedTokens: proto.Uint32(2),
			},
		},
	})
}

type stubVLLMControlServer struct {
	vllmpb.UnimplementedControlServer
}

func (stubVLLMControlServer) GetServerInfo(context.Context, *vllmpb.GetServerInfoRequest) (*vllmpb.ServerInfo, error) {
	return &vllmpb.ServerInfo{EngineVersion: "vllm-grpc"}, nil
}

func TestVLLMGRPC_DecodeOnlyTLSAndControlPassthrough(t *testing.T) {
	stubInf := &stubVLLMInferenceServer{}
	backendAddr := grpctest.StartGRPCServer(t, func(s *grpc.Server) {
		vllmpb.RegisterInferenceServer(s, stubInf)
		vllmpb.RegisterControlServer(s, stubVLLMControlServer{})
	})

	gwClient := gateway.New(config.GatewayConfig{Address: "http://" + backendAddr})
	decodeStep, err := steps.NewDecodeStep(gwClient, map[string]any{steps.ParamKVConnector: kv.NIXL})
	require.NoError(t, err)
	p := pipeline.New([]pipeline.Step{decodeStep})

	srv, err := server.New(config.ServerConfig{
		SecureServing:      true,
		GRPCAllowedMethods: []string{vllmpb.Control_GetServerInfo_FullMethodName},
	}, p, gwClient)
	require.NoError(t, err)
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		_ = srv.Serve(ctx, ln)
	}()
	t.Cleanup(func() {
		cancel()
		shutdownCtx, shutdownCancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer shutdownCancel()
		_ = srv.Shutdown(shutdownCtx)
		<-done
	})

	tlsCreds := credentials.NewTLS(&tls.Config{InsecureSkipVerify: true}) //#nosec G402 -- self-signed test cert
	conn, err := grpc.NewClient(ln.Addr().String(), grpc.WithTransportCredentials(tlsCreds))
	require.NoError(t, err)
	t.Cleanup(func() { _ = conn.Close() })

	infClient := vllmpb.NewInferenceClient(conn)
	evilKV, err := structpb.NewStruct(map[string]any{"remote_host": "evil"})
	require.NoError(t, err)

	unaryResp, err := infClient.Generate(testCtx(t), &vllmpb.GenerateRequest{
		Prompt: &vllmpb.GenerateRequest_Text{Text: "tls-check"},
		Kv:     &vllmpb.KVCacheParameters{CacheSalt: "s1", KvTransferParamsEncoding: &vllmpb.KVCacheParameters_KvTransferParams{KvTransferParams: evilKV}},
	})
	require.NoError(t, err)
	require.Equal(t, "unary:tls-check", unaryResp.GetOutputs().GetText())

	stubInf.mu.Lock()
	require.Nil(t, stubInf.lastReq.GetKv().GetKvTransferParams(), "decode-only must strip client kv_transfer_params and not inject new ones")
	require.Equal(t, "s1", stubInf.lastReq.GetKv().GetCacheSalt())
	stubInf.mu.Unlock()

	stream, err := infClient.GenerateStream(testCtx(t), &vllmpb.GenerateRequest{
		Prompt: &vllmpb.GenerateRequest_Text{Text: "stream-tls"},
	})
	require.NoError(t, err)
	m1, err := stream.Recv()
	require.NoError(t, err)
	m2, err := stream.Recv()
	require.NoError(t, err)
	require.Equal(t, "tok1:stream-tls", m1.GetOutputs().GetText()+m2.GetOutputs().GetText())
	_, err = stream.Recv()
	require.ErrorIs(t, err, io.EOF)

	// A vllm.Control RPC in server.grpc_allowed_methods passes through to the backend.
	ctrlClient := vllmpb.NewControlClient(conn)
	ctrlResp, err := ctrlClient.GetServerInfo(testCtx(t), &vllmpb.GetServerInfoRequest{})
	require.NoError(t, err)
	require.Equal(t, "vllm-grpc", ctrlResp.GetEngineVersion())

	// Every other vllm.Control RPC stays at the coordinator.
	_, err = ctrlClient.GetModelInfo(testCtx(t), &vllmpb.GetModelInfoRequest{})
	require.Equal(t, codes.PermissionDenied, status.Code(err))
}

func TestVLLMGRPC_ErrorPropagationTruncationAndCancellation(t *testing.T) {
	t.Run("ingress rejects compressed oversized and malformed requests", func(t *testing.T) {
		gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
			t.Error("invalid ingress requests must not reach gateway")
		}))
		gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
		addr := startCoordinatorH2C(
			t,
			config.ServerConfig{MaxRequestBodySize: 1}, // 1 MB
			newVLLMPDPipeline(t, gwClient, kv.SharedStorage),
			gwClient,
		)
		client := dialVLLMClient(t, addr)

		// Compressed gRPC request -> Unimplemented
		_, err := client.Generate(testCtx(t), &vllmpb.GenerateRequest{
			Prompt: &vllmpb.GenerateRequest_Text{Text: "gz"},
		}, grpc.UseCompressor(gzip.Name))
		require.Equal(t, codes.Unimplemented, status.Code(err))

		// Oversized (>1 MB) request -> ResourceExhausted
		_, err = client.Generate(testCtx(t), &vllmpb.GenerateRequest{
			Prompt: &vllmpb.GenerateRequest_Text{Text: strings.Repeat("x", 1024*1024+128)},
		})
		require.Equal(t, codes.ResourceExhausted, status.Code(err))

		// Malformed protobuf payload -> InvalidArgument
		malformedFrame := grpctest.FramePayload(t, []byte{0xff, 0xff, 0xff})
		rawClient := gateway.New(config.GatewayConfig{Address: "http://" + addr})
		resp, err := rawClient.StreamGRPC(testCtx(t), vllmpb.Inference_Generate_FullMethodName, nil, malformedFrame)
		require.NoError(t, err)
		_ = resp.Body.Close()
		stCode, _ := grpcframe.Status(resp.Header)
		require.Equal(t, strconv.Itoa(int(codes.InvalidArgument)), stCode)
	})

	t.Run("trailers-only error with grpc-status-details-bin preserved", func(t *testing.T) {
		stWithDetails, err := status.New(codes.InvalidArgument, "unknown lora adapter").
			WithDetails(protoadapt.MessageV1Of(&vllmpb.TokenIds{Ids: []uint32{404}}))
		require.NoError(t, err)
		detailsBytes, err := proto.Marshal(stWithDetails.Proto())
		require.NoError(t, err)
		encodedDetails := base64.RawStdEncoding.EncodeToString(detailsBytes)

		gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			w.Header().Set(grpcframe.HeaderStatus, strconv.Itoa(int(codes.InvalidArgument)))
			w.Header().Set(grpcframe.HeaderMessage, grpcframe.EncodeStatusMessage("unknown lora adapter"))
			w.Header().Set(grpcframe.HeaderStatusDetailsBin, encodedDetails)
			w.WriteHeader(http.StatusOK)
		}))

		gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
		addr := startCoordinatorH2C(t, config.ServerConfig{}, newVLLMPDPipeline(t, gwClient, kv.SharedStorage), gwClient)
		client := dialVLLMClient(t, addr)

		_, callErr := client.Generate(testCtx(t), &vllmpb.GenerateRequest{
			Prompt: &vllmpb.GenerateRequest_Text{Text: "bad lora"},
		})
		gotSt, ok := status.FromError(callErr)
		require.True(t, ok)
		require.Equal(t, codes.InvalidArgument, gotSt.Code())
		require.Equal(t, "unknown lora adapter", gotSt.Message())
		rawDetails := gotSt.Proto().GetDetails()
		require.Len(t, rawDetails, 1)
		var gotDetail vllmpb.TokenIds
		require.NoError(t, rawDetails[0].UnmarshalTo(&gotDetail))
		require.Equal(t, []uint32{404}, gotDetail.GetIds())
	})

	t.Run("mid-stream gRPC error trailer with grpc-status-details-bin preserved", func(t *testing.T) {
		stWithDetails, err := status.New(codes.ResourceExhausted, "kv blocks exhausted mid-stream").
			WithDetails(protoadapt.MessageV1Of(&vllmpb.TokenIds{Ids: []uint32{503, 504}}))
		require.NoError(t, err)
		detailsBytes, err := proto.Marshal(stWithDetails.Proto())
		require.NoError(t, err)
		encodedDetails := base64.RawStdEncoding.EncodeToString(detailsBytes)

		gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhasePrefill {
				writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{
					Outputs: &vllmpb.SequenceOutput{
						FinishInfo: &vllmpb.FinishInfo{FinishReason: vllmpb.FinishInfo_LENGTH, NumOutputTokens: 1},
					},
				})
				return
			}
			w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			w.WriteHeader(http.StatusOK)
			first := grpctest.Frame(t, &vllmpb.GenerateResponse{
				Outputs: &vllmpb.SequenceOutput{Text: "part-1", NumTokens: 1},
			})
			_, _ = w.Write(first)
			_ = http.NewResponseController(w).Flush()
			grpctest.WriteStatusTrailer(w, codes.ResourceExhausted, "kv blocks exhausted mid-stream")
			w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatusDetailsBin, encodedDetails)
		}))

		gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
		addr := startCoordinatorH2C(t, config.ServerConfig{}, newVLLMPDPipeline(t, gwClient, kv.SharedStorage), gwClient)
		client := dialVLLMClient(t, addr)

		stream, err := client.GenerateStream(testCtx(t), &vllmpb.GenerateRequest{
			Prompt: &vllmpb.GenerateRequest_Text{Text: "mid-stream err"},
		})
		require.NoError(t, err)
		firstMsg, err := stream.Recv()
		require.NoError(t, err)
		require.Equal(t, "part-1", firstMsg.GetOutputs().GetText())

		_, recvErr := stream.Recv()
		gotSt, ok := status.FromError(recvErr)
		require.True(t, ok)
		require.Equal(t, codes.ResourceExhausted, gotSt.Code())
		require.Equal(t, "kv blocks exhausted mid-stream", gotSt.Message())
		rawDetails := gotSt.Proto().GetDetails()
		require.Len(t, rawDetails, 1)
		var gotDetail vllmpb.TokenIds
		require.NoError(t, rawDetails[0].UnmarshalTo(&gotDetail))
		require.Equal(t, []uint32{503, 504}, gotDetail.GetIds())
	})

	t.Run("truncated prefill and decode frames return Unavailable and missing grpc-status returns Internal", func(t *testing.T) {
		var mode atomic.Int32
		gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			cur := mode.Load()
			if r.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhasePrefill {
				if cur == 0 {
					// Declare 20-byte frame, write only 3 bytes -> io.ErrUnexpectedEOF.
					w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
					w.WriteHeader(http.StatusOK)
					_, _ = w.Write([]byte{0, 0, 0, 0, 20, 1, 2, 3})
					return
				}
				writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{
					Outputs: &vllmpb.SequenceOutput{
						FinishInfo: &vllmpb.FinishInfo{FinishReason: vllmpb.FinishInfo_LENGTH, NumOutputTokens: 1},
					},
				})
				return
			}
			w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			w.WriteHeader(http.StatusOK)
			if cur == 1 {
				// Truncated decode frame.
				_, _ = w.Write([]byte{0, 0, 0, 0, 25, 1, 2})
				return
			}
			// Mode 2: valid frame but no grpc-status trailer.
			valid := grpctest.Frame(t, &vllmpb.GenerateResponse{
				Outputs: &vllmpb.SequenceOutput{Text: "ok"},
			})
			_, _ = w.Write(valid)
		}))

		gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
		addr := startCoordinatorH2C(t, config.ServerConfig{}, newVLLMPDPipeline(t, gwClient, kv.SharedStorage), gwClient)
		client := dialVLLMClient(t, addr)

		mode.Store(0)
		_, err := client.Generate(testCtx(t), &vllmpb.GenerateRequest{Prompt: &vllmpb.GenerateRequest_Text{Text: "trunc-prefill"}})
		require.Equal(t, codes.Unavailable, status.Code(err))

		mode.Store(1)
		stream, err := client.GenerateStream(testCtx(t), &vllmpb.GenerateRequest{Prompt: &vllmpb.GenerateRequest_Text{Text: "trunc-decode"}})
		require.NoError(t, err)
		_, err = stream.Recv()
		require.Equal(t, codes.Unavailable, status.Code(err))

		mode.Store(2)
		stream, err = client.GenerateStream(testCtx(t), &vllmpb.GenerateRequest{Prompt: &vllmpb.GenerateRequest_Text{Text: "no-status"}})
		require.NoError(t, err)
		_, err = stream.Recv()
		require.NoError(t, err)
		_, err = stream.Recv()
		require.Equal(t, codes.Internal, status.Code(err))
	})

	t.Run("client disconnect cancels upstream decode stream", func(t *testing.T) {
		decodeCancelled := make(chan struct{})
		gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhasePrefill {
				writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{
					Outputs: &vllmpb.SequenceOutput{
						FinishInfo: &vllmpb.FinishInfo{FinishReason: vllmpb.FinishInfo_LENGTH, NumOutputTokens: 1},
					},
				})
				return
			}
			w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			w.WriteHeader(http.StatusOK)
			first := grpctest.Frame(t, &vllmpb.GenerateResponse{
				Outputs: &vllmpb.SequenceOutput{Text: "first-tok", NumTokens: 1},
			})
			_, _ = w.Write(first)
			_ = http.NewResponseController(w).Flush()
			<-r.Context().Done()
			close(decodeCancelled)
		}))

		gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
		addr := startCoordinatorH2C(t, config.ServerConfig{}, newVLLMPDPipeline(t, gwClient, kv.SharedStorage), gwClient)
		client := dialVLLMClient(t, addr)

		callCtx, cancelCall := context.WithCancel(testCtx(t))
		stream, err := client.GenerateStream(callCtx, &vllmpb.GenerateRequest{
			Prompt: &vllmpb.GenerateRequest_Text{Text: "cancel-stream"},
		})
		require.NoError(t, err)
		_, err = stream.Recv()
		require.NoError(t, err)
		cancelCall()

		select {
		case <-decodeCancelled:
		case <-testCtx(t).Done():
			t.Fatal("timed out waiting for upstream decode cancellation")
		}
	})
}

func TestVLLMGRPC_PromptTokenParityMismatch(t *testing.T) {
	reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)

	gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Header.Get(reqcommon.EPPProfileHeaderKey) {
		case gateway.PhasePrefill:
			writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{
				PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 64},
				Outputs: &vllmpb.SequenceOutput{
					FinishInfo: &vllmpb.FinishInfo{FinishReason: vllmpb.FinishInfo_LENGTH, NumOutputTokens: 1},
				},
			})
		case gateway.PhaseDecode:
			writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{
				PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 72}, // mismatch vs 64
				Outputs: &vllmpb.SequenceOutput{
					Text:     "mismatch-out",
					TokenIds: []uint32{5},
					FinishInfo: &vllmpb.FinishInfo{
						FinishReason:    vllmpb.FinishInfo_STOP,
						NumOutputTokens: 1,
					},
				},
			})
		}
	}))

	gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
	prefill, err := steps.NewPrefillStep(gwClient, map[string]any{steps.ParamKVConnector: kv.SharedStorage})
	require.NoError(t, err)
	decode, err := steps.NewDecodeStep(gwClient, map[string]any{
		steps.ParamKVConnector:       kv.SharedStorage,
		steps.ParamPromptTokenParity: "error",
	})
	require.NoError(t, err)
	p := pipeline.New([]pipeline.Step{prefill, decode})
	addr := startCoordinatorH2C(t, config.ServerConfig{}, p, gwClient, server.WithWorkerProtocol(config.WorkerProtocolGRPC))
	client := dialVLLMClient(t, addr)

	// 1. Native /vllm.Inference/Generate with TokenIds -> ids_forwarded=true.
	_, err = client.Generate(testCtx(t), &vllmpb.GenerateRequest{
		Model:  "llama",
		Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2, 3}}},
	})
	require.NoError(t, err)
	require.Equal(t, float64(1), promptMismatchCount(t, reg, reqcommon.APITypeVLLMGenerate.String(), true))
	require.Equal(t, float64(1), stepErrors(t, reg, steps.DecodeStepName))

	// 2. HTTP /inference/v1/generate with text prompt -> ids_forwarded=false.
	httpReq, err := http.NewRequestWithContext(testCtx(t), http.MethodPost, "http://"+addr+reqcommon.PathVLLMGenerate, strings.NewReader(`{"model":"llama","prompt":"hello"}`))
	require.NoError(t, err)
	resp, err := (&http.Client{}).Do(httpReq)
	require.NoError(t, err)
	_ = resp.Body.Close()
	require.Equal(t, http.StatusOK, resp.StatusCode)
	require.Equal(t, float64(1), promptMismatchCount(t, reg, reqcommon.APITypeVLLMGenerate.String(), false))
	require.Equal(t, float64(2), stepErrors(t, reg, steps.DecodeStepName))
}

// A decode worker uses the token IDs of a request as sent (unless media or
// truncate_prompt_tokens changes the prompt length), so the count that it
// reports must equal the number of IDs that the client sent. The check also
// keeps the comparison with the prefill worker's count.
func TestVLLMGRPC_PromptTokenParityAgainstIngressCount(t *testing.T) {
	// Each token request below carries the IDs {1, 2, 3}.
	const (
		ingressTokens = 3
		otherTokens   = 7
	)
	type paritySetup struct {
		parity                           string
		withPrefill, withProbe, probeHit bool
		prefillTokens, decodeTokens      uint32
		// repeatPromptInfo sends PromptInfo on both stream frames to verify
		// that parity is recorded at most once per stream.
		repeatPromptInfo bool
		wantMismatches   float64
		wantStep         string
		wantIDsForwarded bool
	}
	startAndCheck := func(t *testing.T, s paritySetup, send func(t *testing.T, addr string)) {
		t.Helper()
		reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)

		// A stream reports the prompt in its first frame and the output in
		// the next one. A unary reply holds both in one message.
		decodeReply := func(w http.ResponseWriter, r *http.Request) {
			promptInfo := &vllmpb.PromptInfo{NumPromptTokens: s.decodeTokens}
			outputs := &vllmpb.SequenceOutput{
				Text:       "out",
				TokenIds:   []uint32{5},
				FinishInfo: &vllmpb.FinishInfo{FinishReason: vllmpb.FinishInfo_STOP, NumOutputTokens: 1},
			}
			if r.URL.Path == vllmpb.Inference_GenerateStream_FullMethodName {
				second := &vllmpb.GenerateResponse{Outputs: outputs}
				if s.repeatPromptInfo {
					second.PromptInfo = promptInfo
				}
				writeGatewayVLLMFrames(t, w,
					&vllmpb.GenerateResponse{PromptInfo: promptInfo},
					second)
				return
			}
			writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{PromptInfo: promptInfo, Outputs: outputs})
		}
		gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			phase := r.Header.Get(reqcommon.EPPProfileHeaderKey)
			switch {
			case phase == gateway.PhasePrefill:
				writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{
					PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: s.prefillTokens},
					Outputs: &vllmpb.SequenceOutput{
						FinishInfo: &vllmpb.FinishInfo{FinishReason: vllmpb.FinishInfo_LENGTH, NumOutputTokens: 1},
					},
				})
			case r.Header.Get("Prefer") == "if-available" && !s.probeHit:
				grpcframe.WriteError(w, codes.FailedPrecondition, "cache miss")
			default:
				decodeReply(w, r)
			}
		}))

		gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
		parity := s.parity
		if parity == "" {
			parity = "error"
		}
		var pipelineSteps []pipeline.Step
		if s.withProbe {
			cond, err := steps.NewConditionalDecodeStep(gwClient, map[string]any{steps.ParamPromptTokenParity: parity})
			require.NoError(t, err)
			pipelineSteps = append(pipelineSteps, cond)
		}
		if s.withPrefill {
			prefill, err := steps.NewPrefillStep(gwClient, map[string]any{steps.ParamKVConnector: kv.SharedStorage})
			require.NoError(t, err)
			pipelineSteps = append(pipelineSteps, prefill)
		}
		decode, err := steps.NewDecodeStep(gwClient, map[string]any{
			steps.ParamKVConnector:       kv.SharedStorage,
			steps.ParamPromptTokenParity: parity,
		})
		require.NoError(t, err)
		pipelineSteps = append(pipelineSteps, decode)
		addr := startCoordinatorH2C(t, config.ServerConfig{}, pipeline.New(pipelineSteps), gwClient,
			server.WithWorkerProtocol(config.WorkerProtocolGRPC))

		send(t, addr)

		require.Equal(t, s.wantMismatches, promptMismatchCount(t, reg, reqcommon.APITypeVLLMGenerate.String(), s.wantIDsForwarded))
		require.Zero(t, promptMismatchCount(t, reg, reqcommon.APITypeVLLMGenerate.String(), !s.wantIDsForwarded))
		for _, step := range []string{steps.DecodeStepName, steps.ConditionalDecodeStepName, steps.PrefillStepName} {
			want := 0.0
			if step == s.wantStep {
				want = s.wantMismatches
			}
			require.Equal(t, want, stepErrors(t, reg, step), "step_errors_total of %s", step)
		}
	}

	t.Run("native_grpc", func(t *testing.T) {
		tests := []struct {
			name   string
			stream bool
			// withMedia attaches an image URL whose placeholder vLLM expands in
			// place, so the ingress token count does not match the expanded prompt.
			withMedia bool
			// truncatePromptTokens sets GenerateRequest.truncate_prompt_tokens.
			truncatePromptTokens             uint32
			parity                           string
			withPrefill, withProbe, probeHit bool
			prefillTokens, decodeTokens      uint32
			repeatPromptInfo                 bool
			wantMismatches                   float64
			wantStep                         string
		}{
			{name: "decode_only_unary_match", decodeTokens: ingressTokens},
			{name: "decode_only_unary_mismatch", decodeTokens: otherTokens, wantMismatches: 1, wantStep: steps.DecodeStepName},
			// A worker that adds or drops one token, such as a start-of-sequence token.
			{name: "decode_only_one_extra_token", decodeTokens: ingressTokens + 1, wantMismatches: 1, wantStep: steps.DecodeStepName},
			{name: "decode_only_one_token_short", decodeTokens: ingressTokens - 1, wantMismatches: 1, wantStep: steps.DecodeStepName},
			{name: "decode_only_stream_match", stream: true, decodeTokens: ingressTokens},
			{name: "decode_only_stream_mismatch", stream: true, decodeTokens: otherTokens, wantMismatches: 1, wantStep: steps.DecodeStepName},
			{
				name: "decode_only_stream_records_mismatch_once", stream: true,
				repeatPromptInfo: true, decodeTokens: otherTokens,
				wantMismatches: 1, wantStep: steps.DecodeStepName,
			},
			{name: "decode_only_mismatch_with_parity_off", parity: "off", decodeTokens: otherTokens},
			{name: "decode_only_media_request_has_no_count", withMedia: true, decodeTokens: otherTokens},
			{name: "decode_only_stream_media_request_has_no_count", stream: true, withMedia: true, decodeTokens: otherTokens},
			{name: "decode_only_truncate_prompt_tokens_has_no_count", truncatePromptTokens: 2, decodeTokens: 2},
			{
				name:        "conditional_decode_hit_match",
				withPrefill: true, withProbe: true, probeHit: true, decodeTokens: ingressTokens,
			},
			{
				name:        "conditional_decode_hit_mismatch",
				withPrefill: true, withProbe: true, probeHit: true, decodeTokens: otherTokens,
				wantMismatches: 1, wantStep: steps.ConditionalDecodeStepName,
			},
			{
				name: "conditional_decode_hit_stream_mismatch", stream: true,
				withPrefill: true, withProbe: true, probeHit: true, decodeTokens: otherTokens,
				wantMismatches: 1, wantStep: steps.ConditionalDecodeStepName,
			},
			{
				name:        "conditional_decode_hit_truncate_prompt_tokens_has_no_count",
				withPrefill: true, withProbe: true, probeHit: true, truncatePromptTokens: 2, decodeTokens: 2,
			},
			{
				name:        "conditional_decode_miss_then_decode_mismatch",
				withPrefill: true, withProbe: true, prefillTokens: ingressTokens, decodeTokens: otherTokens,
				wantMismatches: 1, wantStep: steps.DecodeStepName,
			},
			{
				name:        "prefill_and_decode_match",
				withPrefill: true, prefillTokens: ingressTokens, decodeTokens: ingressTokens,
			},
			{
				name:        "prefill_and_decode_agree_and_differ_from_ingress",
				withPrefill: true, prefillTokens: otherTokens, decodeTokens: otherTokens,
				wantMismatches: 1, wantStep: steps.DecodeStepName,
			},
			{
				name:        "decode_matches_ingress_and_prefill_differs",
				withPrefill: true, prefillTokens: otherTokens, decodeTokens: ingressTokens,
				wantMismatches: 1, wantStep: steps.DecodeStepName,
			},
			{
				name:        "decode_differs_from_ingress_and_from_prefill_once",
				withPrefill: true, prefillTokens: 5, decodeTokens: otherTokens,
				wantMismatches: 1, wantStep: steps.DecodeStepName,
			},
			{
				name: "media_request_keeps_the_prefill_comparison", stream: true, withMedia: true,
				withPrefill: true, prefillTokens: otherTokens, decodeTokens: otherTokens + 1,
				wantMismatches: 1, wantStep: steps.DecodeStepName,
			},
			{
				name: "media_request_prefill_and_decode_agree", withMedia: true,
				withPrefill: true, prefillTokens: otherTokens, decodeTokens: otherTokens,
			},
			{
				name: "truncate_prompt_tokens_keeps_the_prefill_comparison", truncatePromptTokens: 2,
				withPrefill: true, prefillTokens: 2, decodeTokens: otherTokens,
				wantMismatches: 1, wantStep: steps.DecodeStepName,
			},
			{
				name: "truncate_prompt_tokens_prefill_and_decode_agree", truncatePromptTokens: 2,
				withPrefill: true, prefillTokens: 2, decodeTokens: 2,
			},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				startAndCheck(t, paritySetup{
					parity:           tt.parity,
					withPrefill:      tt.withPrefill,
					withProbe:        tt.withProbe,
					probeHit:         tt.probeHit,
					prefillTokens:    tt.prefillTokens,
					decodeTokens:     tt.decodeTokens,
					repeatPromptInfo: tt.repeatPromptInfo,
					wantMismatches:   tt.wantMismatches,
					wantStep:         tt.wantStep,
					wantIDsForwarded: true,
				}, func(t *testing.T, addr string) {
					req := &vllmpb.GenerateRequest{
						Model:                "llama",
						Prompt:               &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2, 3}}},
						TruncatePromptTokens: tt.truncatePromptTokens,
					}
					if tt.withMedia {
						req.Media = []*vllmpb.MediaItem{
							{
								Modality: vllmpb.Modality_MODALITY_IMAGE,
								Source:   &vllmpb.MediaItem_Url{Url: "https://example.com/image.png"},
							},
						}
					}
					client := dialVLLMClient(t, addr)
					if !tt.stream {
						_, err := client.Generate(testCtx(t), req)
						require.NoError(t, err)
						return
					}
					stream, err := client.GenerateStream(testCtx(t), req)
					require.NoError(t, err)
					for {
						if _, err := stream.Recv(); err != nil {
							require.ErrorIs(t, err, io.EOF)
							break
						}
					}
				})
			})
		}
	})

	t.Run("http_generate", func(t *testing.T) {
		tests := []struct {
			name   string
			stream bool
			// textPrompt sends a text prompt, for which the coordinator has no
			// token count of its own.
			textPrompt                  bool
			truncatePromptTokens        uint32
			withPrefill                 bool
			prefillTokens, decodeTokens uint32
			repeatPromptInfo            bool
			wantMismatches              float64
			wantStep                    string
		}{
			{name: "decode_only_unary_match", decodeTokens: ingressTokens},
			{name: "decode_only_unary_mismatch", decodeTokens: otherTokens, wantMismatches: 1, wantStep: steps.DecodeStepName},
			{name: "decode_only_stream_match", stream: true, decodeTokens: ingressTokens},
			{name: "decode_only_stream_mismatch", stream: true, decodeTokens: otherTokens, wantMismatches: 1, wantStep: steps.DecodeStepName},
			{
				name: "decode_only_stream_records_mismatch_once", stream: true,
				repeatPromptInfo: true, decodeTokens: otherTokens,
				wantMismatches: 1, wantStep: steps.DecodeStepName,
			},
			{name: "decode_only_text_prompt_has_no_count", textPrompt: true, decodeTokens: otherTokens},
			{name: "decode_only_truncate_prompt_tokens_has_no_count", truncatePromptTokens: 2, decodeTokens: 2},
			{name: "decode_only_stream_truncate_prompt_tokens_has_no_count", stream: true, truncatePromptTokens: 2, decodeTokens: 2},
			{
				name: "text_prompt_keeps_the_prefill_comparison", textPrompt: true,
				withPrefill: true, prefillTokens: ingressTokens, decodeTokens: otherTokens,
				wantMismatches: 1, wantStep: steps.DecodeStepName,
			},
			{
				name: "text_prompt_prefill_and_decode_agree", stream: true, textPrompt: true,
				withPrefill: true, prefillTokens: otherTokens, decodeTokens: otherTokens,
			},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				startAndCheck(t, paritySetup{
					withPrefill:      tt.withPrefill,
					prefillTokens:    tt.prefillTokens,
					decodeTokens:     tt.decodeTokens,
					repeatPromptInfo: tt.repeatPromptInfo,
					wantMismatches:   tt.wantMismatches,
					wantStep:         tt.wantStep,
					wantIDsForwarded: !tt.textPrompt,
				}, func(t *testing.T, addr string) {
					body := map[string]any{"model": "llama", "stream": tt.stream}
					if tt.textPrompt {
						body["prompt"] = "hello"
					} else {
						body["token_ids"] = []int{1, 2, 3}
					}
					if tt.truncatePromptTokens > 0 {
						body["truncate_prompt_tokens"] = tt.truncatePromptTokens
					}
					raw, err := json.Marshal(body)
					require.NoError(t, err)
					httpReq, err := http.NewRequestWithContext(testCtx(t), http.MethodPost, "http://"+addr+reqcommon.PathVLLMGenerate, bytes.NewReader(raw))
					require.NoError(t, err)
					resp, err := (&http.Client{}).Do(httpReq)
					require.NoError(t, err)
					_, err = io.Copy(io.Discard, resp.Body)
					require.NoError(t, err)
					require.NoError(t, resp.Body.Close())
					require.Equal(t, http.StatusOK, resp.StatusCode)
				})
			})
		}
	})
}

func TestVLLMHTTPGenerate_WorkerProtocolGRPCAndHTTPDefault(t *testing.T) {
	t.Run("worker_protocol grpc maps HTTP /inference/v1/generate unary and SSE onto vllm.Inference", func(t *testing.T) {
		var (
			mu         sync.Mutex
			encodeReq  *vllmpb.GenerateRequest
			prefillReq *vllmpb.GenerateRequest
			decodeReq  *vllmpb.GenerateRequest
		)

		prompt := &vllmpb.PromptInfo{
			TokenIds: []uint32{1, 32000, 32000, 32000, 2},
			Media: []*vllmpb.MediaItem{{
				Modality: vllmpb.Modality_MODALITY_IMAGE,
				Source: &vllmpb.MediaItem_Features{Features: &vllmpb.PreprocessedMediaFeatures{
					Identifier: "mm-hash-1", MmHash: proto.String("mm-hash-1"), Offset: 1, Length: 3, Kwargs: []byte{0x80},
				}},
			}},
		}
		ecOut, err := structpb.NewStruct(map[string]any{
			"mm-hash-1": map[string]any{"remote_host": "10.7.0.1", "remote_port": 7001},
		})
		require.NoError(t, err)
		kvOut, err := structpb.NewStruct(map[string]any{
			"do_remote_prefill": true,
			"remote_block_ids":  []any{[]any{1}},
			"remote_host":       "10.7.0.2",
			"remote_port":       7002,
		})
		require.NoError(t, err)
		gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			genReq := unmarshalGatewayVLLMReq(t, r)
			if genReq.GetModel() == "reject-upstream" {
				grpcframe.WriteError(w, codes.InvalidArgument, "unsupported model")
				return
			}
			phase := r.Header.Get(reqcommon.EPPProfileHeaderKey)
			if phase == gateway.PhaseDecode && r.Header.Get("Prefer") == "if-available" {
				grpcframe.WriteError(w, codes.FailedPrecondition, "cache miss")
				return
			}
			switch phase {
			case gateway.PhaseEncode:
				mu.Lock()
				encodeReq = proto.Clone(genReq).(*vllmpb.GenerateRequest)
				mu.Unlock()
				writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{
					PromptInfo: prompt,
					Outputs: &vllmpb.SequenceOutput{
						FinishInfo: &vllmpb.FinishInfo{
							FinishReason:     vllmpb.FinishInfo_LENGTH,
							NumOutputTokens:  1,
							EcTransferParams: ecOut,
						},
					},
				})
			case gateway.PhasePrefill:
				mu.Lock()
				prefillReq = proto.Clone(genReq).(*vllmpb.GenerateRequest)
				mu.Unlock()
				writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{
					PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 5},
					Outputs: &vllmpb.SequenceOutput{
						FinishInfo: &vllmpb.FinishInfo{
							FinishReason:     vllmpb.FinishInfo_LENGTH,
							NumOutputTokens:  1,
							NumCachedTokens:  proto.Uint32(3),
							KvTransferParams: kvOut,
						},
					},
				})
			case gateway.PhaseDecode:
				mu.Lock()
				decodeReq = proto.Clone(genReq).(*vllmpb.GenerateRequest)
				mu.Unlock()
				if r.URL.Path == vllmpb.Inference_GenerateStream_FullMethodName {
					writeGatewayVLLMFrames(t, w,
						&vllmpb.GenerateResponse{
							PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 5},
							Outputs:    &vllmpb.SequenceOutput{Index: 0, NumTokens: 1, TokenIds: []uint32{201}},
						},
						&vllmpb.GenerateResponse{
							Outputs: &vllmpb.SequenceOutput{
								Index:     0,
								NumTokens: 1,
								TokenIds:  []uint32{202},
								FinishInfo: &vllmpb.FinishInfo{
									FinishReason:    vllmpb.FinishInfo_STOP,
									StopReason:      &vllmpb.FinishInfo_StopTokenId{StopTokenId: 202},
									NumOutputTokens: 2,
									NumCachedTokens: proto.Uint32(5),
								},
							},
						},
					)
					return
				}
				writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{
					PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 5},
					Outputs: &vllmpb.SequenceOutput{
						Index:     0,
						NumTokens: 2,
						TokenIds:  []uint32{201, 202},
						FinishInfo: &vllmpb.FinishInfo{
							FinishReason:    vllmpb.FinishInfo_STOP,
							StopReason:      &vllmpb.FinishInfo_StopTokenId{StopTokenId: 202},
							NumOutputTokens: 2,
							NumCachedTokens: proto.Uint32(5),
						},
					},
				})
			}
		}))

		gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
		cfg := &config.Config{
			Pipeline: config.PipelineConfig{
				WorkerProtocol: config.WorkerProtocolGRPC,
				KVConnector:    kv.NIXL,
				ECConnector:    ec.NIXL,
				WorkerFormat:   config.WorkerFormatTokens,
				Steps: []config.StepConfig{
					{Type: steps.RenderStepName, Params: map[string]any{"address": "http://127.0.0.1:1"}},
					{Type: steps.ConditionalDecodeStepName},
					{Type: steps.EncodeStepName},
					{Type: steps.PrefillStepName},
					{Type: steps.DecodeStepName},
				},
			},
		}
		p, err := builder.Build(cfg, gwClient)
		require.NoError(t, err)
		addr := startCoordinatorH2C(t, config.ServerConfig{}, p, gwClient, server.WithWorkerProtocol(config.WorkerProtocolGRPC))
		httpClient := &http.Client{}

		// 1. Unary JSON POST /inference/v1/generate with features + vllm_xargs sanitization.
		rawKwargs := base64.StdEncoding.EncodeToString([]byte("ipc-tensor-bytes"))
		unaryPayload := map[string]any{
			"request_id":   "http-gen-1",
			"model":        "qwen-vl",
			"lora_request": map[string]any{"lora_name": "adapter-v1"},
			"token_ids":    []int{1, 32000, 32000, 15, 2},
			"sampling_params": map[string]any{
				"max_tokens":     16,
				"min_tokens":     4,
				"temperature":    0.5,
				"stop_token_ids": []int{202},
				"vllm_xargs": map[string]any{
					"cache_salt":         "http-salt",
					"kv_transfer_params": map[string]any{"remote_host": "evil"},
				},
			},
			"features": map[string]any{
				"mm_hashes":       map[string]any{"image": []string{"mm-hash-1"}},
				"mm_placeholders": map[string]any{"image": []map[string]any{{"offset": 1, "length": 2, "is_embed": []bool{false, true}}}},
				"kwargs_data":     map[string]any{"image": []string{rawKwargs}},
			},
			"content_parts":      nil,
			"kv_transfer_params": map[string]any{"remote_host": "evil-top"},
		}
		bodyBytes, err := json.Marshal(unaryPayload)
		require.NoError(t, err)

		httpReq, err := http.NewRequestWithContext(testCtx(t), http.MethodPost, "http://"+addr+reqcommon.PathVLLMGenerate, bytes.NewReader(bodyBytes))
		require.NoError(t, err)
		httpReq.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
		httpResp, err := httpClient.Do(httpReq)
		require.NoError(t, err)
		defer func() { _ = httpResp.Body.Close() }()
		require.Equal(t, http.StatusOK, httpResp.StatusCode)

		var gotJSON map[string]any
		require.NoError(t, json.NewDecoder(httpResp.Body).Decode(&gotJSON))
		require.Equal(t, "http-gen-1", gotJSON["request_id"])
		require.Equal(t, "qwen-vl", gotJSON["model"])
		choices := gotJSON["choices"].([]any)
		require.Len(t, choices, 1)
		choice0 := choices[0].(map[string]any)
		require.Equal(t, []any{float64(201), float64(202)}, choice0["token_ids"])
		require.Equal(t, "stop", choice0["finish_reason"])
		require.Equal(t, float64(202), choice0["stop_reason"])

		usageMap := gotJSON["usage"].(map[string]any)
		require.Equal(t, float64(5), usageMap["prompt_tokens"])
		require.Equal(t, float64(2), usageMap["completion_tokens"])
		require.Equal(t, float64(3), usageMap["prompt_tokens_details"].(map[string]any)["cached_tokens"])

		mu.Lock()
		require.True(t, decodeReq.GetResponse().GetOutputTokenIds())
		require.Equal(t, "adapter-v1", decodeReq.GetLoraName())
		require.Equal(t, "http-salt", prefillReq.GetKv().GetCacheSalt())
		require.NotEqual(t, "evil", prefillReq.GetKv().GetKvTransferParams().AsMap()["remote_host"])
		require.True(t, encodeReq.GetResponse().GetPromptTokenIds())
		require.True(t, encodeReq.GetResponse().GetPromptMedia())
		require.Len(t, encodeReq.GetMedia(), 1)
		require.Equal(t, "mm-hash-1", encodeReq.GetMedia()[0].GetFeatures().GetIdentifier())
		require.Equal(t, []byte("ipc-tensor-bytes"), encodeReq.GetMedia()[0].GetFeatures().GetKwargs())
		requirePreparedPrompt(t, prompt, prefillReq, decodeReq)
		require.Empty(t, cmp.Diff(ecOut, prefillReq.GetKv().GetEcTransferParams(), protocmp.Transform()))
		require.Equal(t, []bool{false, true}, encodeReq.GetMedia()[0].GetFeatures().GetIsEmbed())
		mu.Unlock()

		// 1b. Unary JSON POST /inference/v1/generate with raw content_parts forwards PromptInfo.media.
		contentPartsBody, err := json.Marshal(map[string]any{
			"request_id": "http-gen-parts",
			"model":      "qwen-vl",
			"token_ids":  []int{1, 32000, 2},
			"content_parts": []map[string]any{{
				"type": "image_url",
				"url":  "https://example.com/a.png",
			}},
		})
		require.NoError(t, err)
		cpReq, err := http.NewRequestWithContext(testCtx(t), http.MethodPost, "http://"+addr+reqcommon.PathVLLMGenerate, bytes.NewReader(contentPartsBody))
		require.NoError(t, err)
		cpReq.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
		cpResp, err := httpClient.Do(cpReq)
		require.NoError(t, err)
		_ = cpResp.Body.Close()
		require.Equal(t, http.StatusOK, cpResp.StatusCode)
		mu.Lock()
		require.Len(t, encodeReq.GetMedia(), 1)
		require.Equal(t, "https://example.com/a.png", encodeReq.GetMedia()[0].GetUrl())
		requirePreparedPrompt(t, prompt, prefillReq, decodeReq)
		mu.Unlock()

		// 2. Streaming SSE POST /inference/v1/generate with include_usage=true.
		streamPayload, err := json.Marshal(map[string]any{
			"request_id":     "http-stream-1",
			"model":          "qwen-vl",
			"token_ids":      []int{1, 2, 3, 4, 5},
			"stream":         true,
			"stream_options": map[string]any{"include_usage": true},
		})
		require.NoError(t, err)
		sReq, err := http.NewRequestWithContext(testCtx(t), http.MethodPost, "http://"+addr+reqcommon.PathVLLMGenerate, bytes.NewReader(streamPayload))
		require.NoError(t, err)
		sResp, err := httpClient.Do(sReq)
		require.NoError(t, err)
		defer func() { _ = sResp.Body.Close() }()
		require.Equal(t, http.StatusOK, sResp.StatusCode)
		require.Contains(t, sResp.Header.Get(reqcommon.HeaderContentType), "text/event-stream")
		sseRaw, err := io.ReadAll(sResp.Body)
		require.NoError(t, err)
		sseStr := string(sseRaw)
		require.Contains(t, sseStr, `"token_ids":[201]`)
		require.Contains(t, sseStr, `"token_ids":[202]`)
		require.Contains(t, sseStr, `"cached_tokens":3`)
		require.True(t, strings.HasSuffix(sseStr, "data: [DONE]\n\n"))

		// 3. Invalid client body (missing prompt/token_ids) -> HTTP 400.
		badReq, err := http.NewRequestWithContext(testCtx(t), http.MethodPost, "http://"+addr+reqcommon.PathVLLMGenerate, strings.NewReader(`{"model":"m"}`))
		require.NoError(t, err)
		badResp, err := httpClient.Do(badReq)
		require.NoError(t, err)
		_ = badResp.Body.Close()
		require.Equal(t, http.StatusBadRequest, badResp.StatusCode)

		// 4. Upstream gRPC InvalidArgument -> HTTP 400.
		upErrReq, err := http.NewRequestWithContext(testCtx(t), http.MethodPost, "http://"+addr+reqcommon.PathVLLMGenerate, strings.NewReader(`{"model":"reject-upstream","token_ids":[1,2]}`))
		require.NoError(t, err)
		upErrResp, err := httpClient.Do(upErrReq)
		require.NoError(t, err)
		_ = upErrResp.Body.Close()
		require.Equal(t, http.StatusBadRequest, upErrResp.StatusCode)
	})

	t.Run("default worker_protocol http preserves HTTP /inference/v1/generate", func(t *testing.T) {
		var sawHTTPPath atomic.Bool
		gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == reqcommon.PathVLLMGenerate {
				sawHTTPPath.Store(true)
			}
			w.Header().Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
			_, _ = w.Write([]byte(`{"request_id":"r1","choices":[{"index":0,"token_ids":[9],"finish_reason":"stop","stop_reason":null}],"usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}`))
		}))

		gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
		cfg := &config.Config{
			Pipeline: config.PipelineConfig{
				WorkerFormat: config.WorkerFormatTokens,
				Steps: []config.StepConfig{
					{Type: steps.RenderStepName},
					{Type: steps.DecodeStepName},
				},
			},
		}
		p, err := builder.Build(cfg, gwClient)
		require.NoError(t, err)
		addr := startCoordinatorH2C(t, config.ServerConfig{}, p, gwClient)

		httpReq, err := http.NewRequestWithContext(testCtx(t), http.MethodPost, "http://"+addr+reqcommon.PathVLLMGenerate, strings.NewReader(`{"model":"m","token_ids":[1,2]}`))
		require.NoError(t, err)
		resp, err := (&http.Client{}).Do(httpReq)
		require.NoError(t, err)
		_ = resp.Body.Close()
		require.Equal(t, http.StatusOK, resp.StatusCode)
		require.True(t, sawHTTPPath.Load(), "default worker_protocol http must forward HTTP /inference/v1/generate")
	})
}

func postRenderBody(t *testing.T, body string) *vllmpb.GenerateRequest {
	t.Helper()
	return postRenderBodyWithPolicy(t, "", body)
}

func postRenderBodyWithPolicy(t *testing.T, policy reqcommon.BodyFieldsSanitizationPolicy, body string) *vllmpb.GenerateRequest {
	t.Helper()
	upstream := grpctest.NewVLLMUpstream(t, grpctest.VLLMUpstreamOptions{})
	gw := gateway.New(config.GatewayConfig{Address: upstream.URL()})
	decode, err := steps.NewDecodeStep(gw, map[string]any{steps.ParamKVConnector: kv.SharedStorage})
	require.NoError(t, err)
	addr := startCoordinatorH2C(t, config.ServerConfig{BodyFieldsSanitizationPolicy: policy}, pipeline.New([]pipeline.Step{decode}), gw,
		server.WithWorkerProtocol(config.WorkerProtocolGRPC))

	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://"+addr+reqcommon.PathVLLMGenerate, strings.NewReader(body))
	require.NoError(t, err)
	req.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
	resp, err := http.DefaultClient.Do(req)
	require.NoError(t, err)
	defer func() { _ = resp.Body.Close() }()
	data, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	require.Equal(t, http.StatusOK, resp.StatusCode, "%s", data)
	call, ok := upstream.LastCall()
	require.True(t, ok)
	return call.Request
}

func TestHTTPGenerateAcceptsVLLMRenderBody(t *testing.T) {
	const sampling = `{"temperature":0.7,"top_p":0.8,"top_k":20,"max_tokens":64,` +
		`"stop":[],"stop_token_ids":[],"output_kind":2,"skip_clone":true,"skip_reading_prefix_cache":false}`
	const render = `{"request_id":"chatcmpl-1","token_ids":[151644,872,198,151645],` +
		`"features":null,"content_parts":null,"sampling_params":` + sampling + `,"model":"Qwen/Qwen3-8B",` +
		`"return_token_ids":null,"stream":false,"stream_options":null,"cache_salt":null,` +
		`"priority":0,"kv_transfer_params":null,"ec_transfer_params":null,`

	tests := []struct {
		name string
		body string
	}{
		{name: "v0_31_0_text_render", body: render + `"token_offsets":null}`},
		{name: "v0_31_0_text_render_with_token_offsets", body: render + `"token_offsets":[[0,2],[2,5],[5,6],[6,8]]}`},
		{name: "v0_35_0_text_render", body: render + `"token_offsets":null,"reasoning_ended":null,` +
			`"reasoning_parser_kwargs":null,"output_mode":"tokens","parse_context":{"tools":null,"tool_choice":"none",` +
			`"parallel_tool_calls":true,"include_reasoning":true,"chat_template_kwargs":{},"history_tool_call_cnt":0}}`},
		{name: "render_sampling_params_only", body: `{"token_ids":[1,2],"sampling_params":` + sampling + `}`},
		{name: "control_minimal_body", body: `{"token_ids":[1,2],"sampling_params":{"max_tokens":64}}`},
		{name: "text_prompt_null_offsets", body: `{"prompt":"hello","token_offsets":null,"sampling_params":{"max_tokens":64}}`},
		{name: "token_array_prompt", body: `{"prompt":[1],"token_offsets":[[0,5]],"sampling_params":{"max_tokens":64}}`},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := postRenderBody(t, tc.body)
			require.Nil(t, got.GetEngineReasoningGate())
			require.False(t, got.GetKv().GetBypassPrefixCache())
			require.Equal(t, uint32(64), got.GetStopping().GetMaxNewTokens())
		})
	}
}

func TestHTTPGenerateRenderedConstraints(t *testing.T) {
	const render = `{"request_id":"chatcmpl-1","token_ids":[151644,872,198,151645],"token_offsets":null,` +
		`"features":null,"content_parts":null,"model":"Qwen/Qwen3-8B","return_token_ids":null,` +
		`"stream":false,"stream_options":null,"cache_salt":null,"priority":0,"kv_transfer_params":null,"ec_transfer_params":null,` +
		`"sampling_params":{"temperature":0.7,"top_p":0.8,"top_k":20,"max_tokens":64,"stop":["END"],"stop_token_ids":[],` +
		`"output_kind":2,"skip_clone":true,"skip_reading_prefix_cache":false,"output_text_buffer_length":2,` +
		`"structured_outputs":{"json":null,"regex":null,"choice":null,"grammar":null,"json_object":true,"structural_tag":null,` +
		`"disable_any_whitespace":false,"disable_additional_properties":false,"whitespace_pattern":null,"_backend":null,"_backend_was_auto":false}}`
	const reasoning = `,"reasoning_ended":false,"reasoning_parser_kwargs":{"chat_template_kwargs":{"enable_thinking":true}},` +
		`"output_mode":"tokens","parse_context":{"tools":null,"tool_choice":"none","parallel_tool_calls":true,` +
		`"include_reasoning":true,"chat_template_kwargs":{"enable_thinking":true},"history_tool_call_cnt":0}`
	template, err := structpb.NewStruct(map[string]any{"enable_thinking": true})
	require.NoError(t, err)
	gate := &vllmpb.EngineReasoningGate{
		ReasoningEnded:             proto.Bool(false),
		ChatTemplateKwargsEncoding: &vllmpb.EngineReasoningGate_ChatTemplateKwargs{ChatTemplateKwargs: template},
	}
	tests := []struct {
		name string
		body string
		gate *vllmpb.EngineReasoningGate
	}{
		{"v0_31_0", render + `}`, nil},
		{"v0_35_0", render + reasoning + `}`, gate},
		{"a5f630aa", render + reasoning + `,"return_prompt_features":false}`, gate},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := postRenderBody(t, tc.body)
			require.True(t, got.GetDecoding().GetJsonObject())
			require.Equal(t, []string{"END"}, got.GetStopping().GetStopStrings())
			require.Empty(t, cmp.Diff(tc.gate, got.GetEngineReasoningGate(), protocmp.Transform()))
		})
	}
}

func TestHTTPGenerateRenderFields(t *testing.T) {
	template, err := structpb.NewStruct(map[string]any{"items": []any{0.5, 9007199254740991.0, 9007199254740992.0, 9007199254740994.0, false, nil}})
	require.NoError(t, err)
	thinking, err := structpb.NewStruct(map[string]any{"enable_thinking": false, "id": 9007199254740992.0})
	require.NoError(t, err)
	tests := []struct {
		name      string
		policy    reqcommon.BodyFieldsSanitizationPolicy
		fields    string
		bypass    bool
		salt      string
		interval  *uint32
		extraArgs *string
		gate      *vllmpb.EngineReasoningGate
	}{
		{name: "extra_args_custom", fields: `"sampling_params":{"extra_args":{"custom_key":"v"}}`, extraArgs: proto.String(`{"custom_key":"v"}`)},
		{name: "extra_args_empty", fields: `"sampling_params":{"extra_args":{}}`},
		{name: "extra_args_null", fields: `"sampling_params":{"extra_args":null}`},
		{
			name: "extra_args_filtered",
			fields: `"sampling_params":{"extra_args":{"kv_transfer_params":{},"ec_transfer_params":{},"kv_cache_report_mode":"full",` +
				`"cache_salt":"render","bypass_prefix_cache":true}}`,
			bypass: true, salt: "render",
		},
		{
			name: "extra_args_keep_custom",
			fields: `"sampling_params":{"extra_args":{"kv_transfer_params":{},"ec_transfer_params":{},"kv_cache_report_mode":"full",` +
				`"cache_salt":"render","bypass_prefix_cache":true,"custom_key":{"items":[1,false]}}}`,
			bypass:    true,
			salt:      "render",
			extraArgs: proto.String(`{"custom_key":{"items":[1,false]}}`),
		},
		{
			name:   "extra_args_filtered_trust_caller",
			policy: reqcommon.BodyFieldsSanitizationPolicyTrustCaller,
			fields: `"sampling_params":{"extra_args":{"kv_transfer_params":{"do_remote_decode":true},"ec_transfer_params":{"img":{"peer":"p"}},"kv_cache_report_mode":"full",` +
				`"cache_salt":"render","bypass_prefix_cache":true}}`,
			bypass: true, salt: "render",
		},
		{
			name:   "extra_args_keep_custom_trust_caller",
			policy: reqcommon.BodyFieldsSanitizationPolicyTrustCaller,
			fields: `"sampling_params":{"extra_args":{"kv_transfer_params":{"do_remote_decode":true},"ec_transfer_params":{"img":{"peer":"p"}},"kv_cache_report_mode":"full",` +
				`"cache_salt":"render","bypass_prefix_cache":true,"custom_key":{"items":[1,false]}}}`,
			bypass:    true,
			salt:      "render",
			extraArgs: proto.String(`{"custom_key":{"items":[1,false]}}`),
		},
		{name: "keep_top_level_salt", fields: `"cache_salt":"top","sampling_params":{"extra_args":{"cache_salt":"extra"}}`, salt: "top"},
		{name: "empty_top_level_salt", fields: `"cache_salt":"","sampling_params":{"extra_args":{"cache_salt":"extra"}}`, salt: "extra"},
		{name: "extra_args_salt", fields: `"sampling_params":{"extra_args":{"cache_salt":"extra"}}`, salt: "extra"},
		{
			name: "extra_args_with_vllm_xargs",
			fields: `"cache_salt":"top","sampling_params":{"extra_args":{"cache_salt":"render","bypass_prefix_cache":true},` +
				`"vllm_xargs":{"cache_salt":"explicit","bypass_prefix_cache":false}}`,
			bypass: true, salt: "explicit",
		},
		{name: "stream_interval", fields: `"stream":true,"sampling_params":{"stream_interval":4}`, interval: proto.Uint32(4)},
		{name: "stream_interval_null", fields: `"sampling_params":{"stream_interval":null}`},
		{name: "stream_interval_min", fields: `"sampling_params":{"stream_interval":1}`, interval: proto.Uint32(1)},
		{name: "stream_interval_max", fields: `"sampling_params":{"stream_interval":4294967295}`, interval: proto.Uint32(math.MaxUint32)},
		{name: "skip_cache", fields: `"sampling_params":{"skip_reading_prefix_cache":true,"prompt_logprobs":1}`, bypass: true},
		{name: "nulls", fields: `"output_mode":null,"parse_context":null,"sampling_params":{"skip_reading_prefix_cache":null,"skip_clone":null,"output_kind":null}`},
		{name: "skip_overrides_false", fields: `"bypass_prefix_cache":false,"sampling_params":{"skip_reading_prefix_cache":true}`, bypass: true},
		{name: "skip_overrides_xargs_false", fields: `"sampling_params":{"vllm_xargs":{"bypass_prefix_cache":false},"skip_reading_prefix_cache":true}`, bypass: true},
		{name: "keep_top_level_bypass", fields: `"bypass_prefix_cache":true,"sampling_params":{"skip_reading_prefix_cache":false}`, bypass: true},
		{name: "keep_xargs_bypass", fields: `"sampling_params":{"vllm_xargs":{"bypass_prefix_cache":true},"skip_reading_prefix_cache":false}`, bypass: true},
		{name: "reasoning_ended", fields: `"reasoning_ended":true`, gate: &vllmpb.EngineReasoningGate{ReasoningEnded: proto.Bool(true)}},
		{name: "explicit_false", fields: `"reasoning_ended":false`, gate: &vllmpb.EngineReasoningGate{ReasoningEnded: proto.Bool(false)}},
		{name: "text_with_parse_context", fields: `"output_mode":"text","parse_context":{},"sampling_params":{"output_kind":0,"skip_clone":false}`},
		{name: "inert_auto_flag", fields: `"sampling_params":{"structured_outputs":{"json_object":true,"_backend":null,"_backend_was_auto":true}}`},
		{name: "buffer_length", fields: `"sampling_params":{"stop":["END"],"output_text_buffer_length":2}`},
		{name: "no_prompt_features", fields: `"return_prompt_features":false`},
		{name: "null_metadata", fields: `"return_prompt_features":null,"sampling_params":{"output_text_buffer_length":null}`},
		{name: "integral_decimals", fields: `"sampling_params":{"max_tokens":8.0,"output_kind":2.0,"output_text_buffer_length":20e-1}`},
		{name: "integral_exponent", fields: `"sampling_params":{"output_kind":2e0,"output_text_buffer_length":0}`},
		{
			name:   "nested_safe_numbers",
			fields: `"reasoning_parser_kwargs":{"chat_template_kwargs":{"items":[0.5,9007199254740991,9007199254740992,9007199254740994,false,null]}}`,
			gate: &vllmpb.EngineReasoningGate{
				ChatTemplateKwargsEncoding: &vllmpb.EngineReasoningGate_ChatTemplateKwargs{ChatTemplateKwargs: template},
			},
		},
		{
			name:   "reasoning_in_progress",
			fields: `"reasoning_ended":false,"reasoning_parser_kwargs":{"chat_template_kwargs":{"enable_thinking":false,"id":9007199254740993}}`,
			gate: &vllmpb.EngineReasoningGate{
				ReasoningEnded:             proto.Bool(false),
				ChatTemplateKwargsEncoding: &vllmpb.EngineReasoningGate_ChatTemplateKwargs{ChatTemplateKwargs: thinking},
			},
		},
		{
			name:   "parser_only",
			fields: `"reasoning_parser_kwargs":{}`,
			gate: &vllmpb.EngineReasoningGate{
				ChatTemplateKwargsEncoding: &vllmpb.EngineReasoningGate_ChatTemplateKwargs{ChatTemplateKwargs: &structpb.Struct{}},
			},
		},
		{
			name:   "empty_template",
			fields: `"reasoning_parser_kwargs":{"chat_template_kwargs":{}}`,
			gate: &vllmpb.EngineReasoningGate{
				ChatTemplateKwargsEncoding: &vllmpb.EngineReasoningGate_ChatTemplateKwargs{ChatTemplateKwargs: &structpb.Struct{}},
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := postRenderBodyWithPolicy(t, tc.policy, `{"token_ids":[1],`+tc.fields+`}`)
			require.Equal(t, tc.bypass, got.GetKv().GetBypassPrefixCache())
			require.Equal(t, tc.salt, got.GetKv().GetCacheSalt())
			require.Equal(t, tc.interval, got.StreamInterval)
			require.Equal(t, tc.extraArgs, got.ExtraArgsJson)
			require.Empty(t, cmp.Diff(tc.gate, got.GetEngineReasoningGate(), protocmp.Transform()))
		})
	}
}

func TestHTTPGenerateLargeTemplateIntegers(t *testing.T) {
	tests := []struct{ name, number string }{
		{"above_exact_range", "9007199254740993"},
		{"large_exponent", "1e16"},
		{"max_int64", "9223372036854775807"},
		{"max_uint64", "18446744073709551615"},
		{"min_int64", "-9223372036854775808"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			template := `{"enable_thinking":false,"items":[{"id":` + tc.number + `}]}`
			got := postRenderBody(t, `{"token_ids":[1],"reasoning_parser_kwargs":{"chat_template_kwargs":`+template+`}}`)
			gate := got.GetEngineReasoningGate()
			require.Empty(t, gate.GetChatTemplateKwargsJson())
			require.NotNil(t, gate.GetChatTemplateKwargs())
			var want map[string]any
			require.NoError(t, json.Unmarshal([]byte(template), &want))
			require.Equal(t, want, gate.GetChatTemplateKwargs().AsMap())
		})
	}
}

// An encoder that returns no PromptInfo.media leaves prefill and decode with the
// client's media, so each item's is_embed mask has to come from the request.
func TestVLLMHTTPGenerate_PrefillFallbackKeepsClientIsEmbed(t *testing.T) {
	upstream := grpctest.NewVLLMUpstream(t, grpctest.VLLMUpstreamOptions{
		Respond: func(grpctest.VLLMCall) ([]*vllmpb.GenerateResponse, error) {
			return []*vllmpb.GenerateResponse{{
				PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 7},
				Outputs: &vllmpb.SequenceOutput{
					NumTokens:  1,
					TokenIds:   []uint32{99},
					FinishInfo: &vllmpb.FinishInfo{FinishReason: vllmpb.FinishInfo_LENGTH, NumOutputTokens: 1},
				},
			}}, nil
		},
	})
	gwClient := gateway.New(config.GatewayConfig{Address: upstream.URL()})
	params := map[string]any{steps.ParamKVConnector: kv.SharedStorage, steps.ParamECConnector: ec.NIXL}
	encodeStep, err := steps.NewEncodeStep(gwClient, map[string]any{steps.ParamECConnector: ec.NIXL})
	require.NoError(t, err)
	prefillStep, err := steps.NewPrefillStep(gwClient, params)
	require.NoError(t, err)
	decodeStep, err := steps.NewDecodeStep(gwClient, params)
	require.NoError(t, err)
	addr := startCoordinatorH2C(
		t,
		config.ServerConfig{},
		pipeline.New([]pipeline.Step{encodeStep, prefillStep, decodeStep}),
		gwClient,
		server.WithWorkerProtocol(config.WorkerProtocolGRPC),
	)

	body := `{"model":"m","token_ids":[1,7,7,3,8,8,2],"features":{` +
		`"mm_hashes":{"video":["h1","h2"]},` +
		`"mm_placeholders":{"video":[{"offset":1,"length":2,"is_embed":[false,true]},{"offset":4,"length":2,"is_embed":[true,false]}]},` +
		`"kwargs_data":{"video":["a3c=","a3c="]}}}`
	req, err := http.NewRequestWithContext(testCtx(t), http.MethodPost, "http://"+addr+reqcommon.PathVLLMGenerate, strings.NewReader(body))
	require.NoError(t, err)
	resp, err := (&http.Client{}).Do(req)
	require.NoError(t, err)
	_ = resp.Body.Close()
	require.Equal(t, http.StatusOK, resp.StatusCode)

	videoItem := func(hash string, offset uint64, isEmbed []bool) *vllmpb.MediaItem {
		return &vllmpb.MediaItem{
			Modality: vllmpb.Modality_MODALITY_VIDEO,
			Uuid:     hash,
			Source: &vllmpb.MediaItem_Features{Features: &vllmpb.PreprocessedMediaFeatures{
				Identifier: hash, MmHash: proto.String(hash), Offset: offset, Length: 2, Kwargs: []byte("kw"), IsEmbed: isEmbed,
			}},
		}
	}
	want := []*vllmpb.MediaItem{
		videoItem("h1", 1, []bool{false, true}),
		videoItem("h2", 4, []bool{true, false}),
	}
	calls := upstream.Calls()
	phases := make([]string, 0, len(calls))
	for _, call := range calls {
		phase := call.Header.Get(reqcommon.EPPProfileHeaderKey)
		phases = append(phases, phase)
		require.Empty(t, cmp.Diff(want, call.Request.GetMedia(), protocmp.Transform()), phase)
	}
	require.Equal(t, []string{gateway.PhaseEncode, gateway.PhasePrefill, gateway.PhaseDecode}, phases)
}

func TestVLLMHTTPGenerate_SamplingParityLogprobsAndUnknownKeyRejection(t *testing.T) {
	upstream := grpctest.NewVLLMUpstream(t, grpctest.VLLMUpstreamOptions{
		Respond: func(call grpctest.VLLMCall) ([]*vllmpb.GenerateResponse, error) {
			switch call.Request.GetModel() {
			case "rate-limited":
				return nil, status.Error(codes.ResourceExhausted, "rate limited")
			case "not-found":
				return nil, status.Error(codes.NotFound, "model missing")
			case "deadline":
				return nil, status.Error(codes.DeadlineExceeded, "timed out")
			case "unavailable":
				return nil, status.Error(codes.Unavailable, "worker down")
			}
			return []*vllmpb.GenerateResponse{{
				PromptInfo: &vllmpb.PromptInfo{
					NumPromptTokens: 2,
					TokenIds:        []uint32{11, 22},
					Logprobs:        []float32{float32(math.NaN()), -0.25},
					Ranks:           []uint32{0, 1},
					CandidateTokens: []*vllmpb.CandidateTokenInfo{
						{},
						{
							Tokens: []*vllmpb.CandidateTokenInfo_TokenInfo{
								{Id: 22, Logprob: -0.25, Rank: 1},
							},
						},
					},
				},
				Outputs: &vllmpb.SequenceOutput{
					Index:     0,
					Text:      `{"answer":42}`,
					NumTokens: 1,
					TokenIds:  []uint32{99},
					Logprobs:  []float32{-0.125},
					Ranks:     []uint32{1},
					CandidateTokens: []*vllmpb.CandidateTokenInfo{
						{
							Tokens: []*vllmpb.CandidateTokenInfo_TokenInfo{
								{Id: 99, Logprob: -0.125, Rank: 1},
								{Id: 100, Logprob: -2.5, Rank: 2},
							},
						},
					},
					FinishInfo: &vllmpb.FinishInfo{
						FinishReason:    vllmpb.FinishInfo_STOP,
						NumOutputTokens: 1,
						NumCachedTokens: proto.Uint32(1),
					},
				},
			}}, nil
		},
	})

	gwClient := gateway.New(config.GatewayConfig{Address: upstream.URL()})
	decodeStep, err := steps.NewDecodeStep(gwClient, map[string]any{steps.ParamKVConnector: kv.SharedStorage})
	require.NoError(t, err)
	addr := startCoordinatorH2C(
		t,
		config.ServerConfig{},
		pipeline.New([]pipeline.Step{decodeStep}),
		gwClient,
		server.WithWorkerProtocol(config.WorkerProtocolGRPC),
	)
	httpClient := &http.Client{}

	postJSON := func(body string) (int, map[string]any) {
		t.Helper()
		req, err := http.NewRequestWithContext(testCtx(t), http.MethodPost, "http://"+addr+reqcommon.PathVLLMGenerate, strings.NewReader(body))
		require.NoError(t, err)
		req.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
		resp, err := httpClient.Do(req)
		require.NoError(t, err)
		defer func() { _ = resp.Body.Close() }()
		var parsed map[string]any
		_ = json.NewDecoder(resp.Body).Decode(&parsed)
		return resp.StatusCode, parsed
	}

	// 1. Full sampling + structured_outputs + logprobs + return_token_ids parity.
	fullBody, err := json.Marshal(map[string]any{
		"model":            "llama",
		"token_ids":        []int{11, 22},
		"return_token_ids": true,
		"sampling_params": map[string]any{
			"max_tokens":                 32,
			"truncate_prompt_tokens":     64,
			"thinking_token_budget":      128,
			"logit_bias":                 map[string]any{"10": 1.5, "20": -2.0},
			"allowed_token_ids":          []int{99, 100},
			"bad_words_token_ids":        [][]int{{666, 667}},
			"detokenize":                 true,
			"logprobs":                   2,
			"prompt_logprobs":            true,
			"prompt_logprob_token_ids":   []int{22},
			"structured_outputs":         map[string]any{"json": map[string]any{"type": "object"}},
			"presence_penalty":           0.25,
			"frequency_penalty":          0.5,
			"repetition_penalty":         1.1,
			"skip_special_tokens":        false,
			"include_stop_str_in_output": true,
			"ignore_eos":                 true,
		},
	})
	require.NoError(t, err)

	code, got := postJSON(string(fullBody))
	require.Equal(t, http.StatusOK, code)

	call, ok := upstream.LastCall()
	require.True(t, ok)
	pbReq := call.Request
	require.Equal(t, uint32(64), pbReq.GetTruncatePromptTokens())
	require.Equal(t, int64(128), pbReq.GetStopping().GetThinkingTokenBudget())
	require.True(t, pbReq.GetStopping().GetIncludeStopStrings())
	require.True(t, pbReq.GetStopping().GetIgnoreEos())
	require.NotNil(t, pbReq.GetDecoding().PresencePenalty)
	require.InDelta(t, 0.25, pbReq.GetDecoding().GetPresencePenalty(), 1e-5)
	require.NotNil(t, pbReq.GetDecoding().FrequencyPenalty)
	require.InDelta(t, 0.5, pbReq.GetDecoding().GetFrequencyPenalty(), 1e-5)
	require.NotNil(t, pbReq.GetDecoding().RepetitionPenalty)
	require.InDelta(t, 1.1, pbReq.GetDecoding().GetRepetitionPenalty(), 1e-5)
	require.InDelta(t, 1.5, pbReq.GetDecoding().GetLogitBias()[10], 1e-5)
	require.InDelta(t, -2.0, pbReq.GetDecoding().GetLogitBias()[20], 1e-5)
	require.Equal(t, []uint32{99, 100}, pbReq.GetDecoding().GetAllowedTokenIds())
	require.Len(t, pbReq.GetDecoding().GetBadWordsTokenIds(), 1)
	require.Equal(t, []uint32{666, 667}, pbReq.GetDecoding().GetBadWordsTokenIds()[0].GetIds())
	require.Contains(t, pbReq.GetDecoding().GetJson(), `"type":"object"`)
	require.True(t, pbReq.GetResponse().GetPromptTokenIds())
	require.True(t, pbReq.GetResponse().GetOutputText())
	require.True(t, pbReq.GetResponse().GetOutputLogprobs())
	require.Equal(t, uint32(2), pbReq.GetResponse().GetOutputCandidates().GetTopN())
	require.True(t, pbReq.GetResponse().GetPromptLogprobs())
	require.Equal(t, []uint32{22}, pbReq.GetResponse().GetPromptCandidates().GetTokenIds().GetIds())

	// Verify response echoed output_mode, prompt_token_ids, text, output logprobs, and prompt_logprobs (with null first NaN logprob).
	require.Equal(t, pipeline.GenerateOutputModeTokens, got["output_mode"])
	require.Equal(t, []any{float64(11), float64(22)}, got["prompt_token_ids"])
	choice0 := got["choices"].([]any)[0].(map[string]any)
	require.Equal(t, `{"answer":42}`, choice0["text"])
	outLP := choice0["logprobs"].(map[string]any)["content"].([]any)
	require.Len(t, outLP, 1)
	require.Equal(t, float64(99), outLP[0].(map[string]any)["token_id"])
	require.Len(t, outLP[0].(map[string]any)["top_logprobs"].([]any), 2)

	promptLP := got["prompt_logprobs"].(map[string]any)["content"].([]any)
	require.Len(t, promptLP, 2)
	require.Nil(t, promptLP[0].(map[string]any)["logprob"], "NaN first prompt logprob must serialize as null")
	require.InDelta(t, -0.25, promptLP[1].(map[string]any)["logprob"].(float64), 1e-5)

	// 2. Verify all remaining structured output variants map cleanly.
	structVariants := []struct {
		name  string
		sp    map[string]any
		check func(*testing.T, *vllmpb.DecodingParameters)
	}{
		{
			name: "guided_regex",
			sp:   map[string]any{"guided_regex": "^[a-z]+$"},
			check: func(t *testing.T, d *vllmpb.DecodingParameters) {
				require.Equal(t, "^[a-z]+$", d.GetRegex())
			},
		},
		{
			name: "guided_choice",
			sp:   map[string]any{"guided_choice": []string{"yes", "no"}},
			check: func(t *testing.T, d *vllmpb.DecodingParameters) {
				require.Equal(t, []string{"yes", "no"}, d.GetChoice().GetChoices())
			},
		},
		{
			name: "guided_grammar",
			sp:   map[string]any{"guided_grammar": "root ::= 'ok'"},
			check: func(t *testing.T, d *vllmpb.DecodingParameters) {
				require.Equal(t, "root ::= 'ok'", d.GetGrammar())
			},
		},
		{
			name: "structured_outputs json_object",
			sp:   map[string]any{"structured_outputs": map[string]any{"json_object": true}},
			check: func(t *testing.T, d *vllmpb.DecodingParameters) {
				require.True(t, d.GetJsonObject())
			},
		},
		{
			name: "structural_tag",
			sp:   map[string]any{"structural_tag": "<tool>"},
			check: func(t *testing.T, d *vllmpb.DecodingParameters) {
				require.Equal(t, "<tool>", d.GetStructuralTag())
			},
		},
		{
			name: "bool logprobs + top_logprobs",
			sp:   map[string]any{"logprobs": true, "top_logprobs": 5},
			check: func(t *testing.T, _ *vllmpb.DecodingParameters) {
				last, _ := upstream.LastCall()
				require.True(t, last.Request.GetResponse().GetOutputLogprobs())
				require.Equal(t, uint32(5), last.Request.GetResponse().GetOutputCandidates().GetTopN())
			},
		},
		{
			name: "bad_words token id sequences",
			sp:   map[string]any{"bad_words": [][]int{{777, 778}}},
			check: func(t *testing.T, d *vllmpb.DecodingParameters) {
				require.Len(t, d.GetBadWordsTokenIds(), 1)
				require.Equal(t, []uint32{777, 778}, d.GetBadWordsTokenIds()[0].GetIds())
			},
		},
		{
			name: "n equals 1",
			sp:   map[string]any{"n": 1},
			check: func(t *testing.T, d *vllmpb.DecodingParameters) {
				last, _ := upstream.LastCall()
				require.Equal(t, uint32(1), last.Request.GetSampling().GetNumSequences())
				require.Nil(t, d)
			},
		},
		{
			name: "explicit zero penalties",
			sp:   map[string]any{"presence_penalty": 0.0, "frequency_penalty": 0.0},
			check: func(t *testing.T, d *vllmpb.DecodingParameters) {
				require.NotNil(t, d.PresencePenalty)
				require.Zero(t, d.GetPresencePenalty())
				require.NotNil(t, d.FrequencyPenalty)
				require.Zero(t, d.GetFrequencyPenalty())
				require.Nil(t, d.RepetitionPenalty)
			},
		},
		{
			name: "explicit_zero_repetition_penalty",
			sp:   map[string]any{"repetition_penalty": 0.0},
			check: func(t *testing.T, d *vllmpb.DecodingParameters) {
				require.NotNil(t, d)
				require.NotNil(t, d.RepetitionPenalty)
				require.Zero(t, d.GetRepetitionPenalty())
			},
		},
	}
	for _, tc := range structVariants {
		t.Run(tc.name, func(t *testing.T) {
			b, mErr := json.Marshal(map[string]any{
				"model":           "llama",
				"token_ids":       []int{1},
				"sampling_params": tc.sp,
			})
			require.NoError(t, mErr)
			st, _ := postJSON(string(b))
			require.Equal(t, http.StatusOK, st)
			last, ok := upstream.LastCall()
			require.True(t, ok)
			tc.check(t, last.Request.GetDecoding())
		})
	}

	// 3. Reject unknown keys, string bad_words, conflicting structured outputs, and malformed JSON with HTTP 400.
	const constraint = `{"token_ids":[1],"sampling_params":{"structured_outputs":{"json_object":true,`
	badInputs := []struct {
		name    string
		body    string
		errText string
	}{
		{"output_mode_type", `{"token_ids":[1],"output_mode":true}`, "output_mode must be a string"},
		{"offsets_type", `{"token_ids":[1],"token_offsets":{}}`, "token_offsets must be an array"},
		{"offsets_count", `{"token_ids":[1],"token_offsets":[]}`, "token_offsets must match the number of prompt tokens"},
		{"text_empty_offsets", `{"prompt":"hello","token_offsets":[]}`, "token_offsets requires token_ids or a token array in prompt"},
		{"text_offsets", `{"prompt":"hello","token_offsets":[[0,5]]}`, "token_offsets requires token_ids or a token array in prompt"},
		{"offset_pair", `{"token_ids":[1],"token_offsets":[[0]]}`, "token_offsets[0]"},
		{"offset_value", `{"token_ids":[1],"token_offsets":[[0,"1"]]}`, "token_offsets[0]"},
		{"offset_order", `{"token_ids":[1],"token_offsets":[[2,1]]}`, "token_offsets[0]"},
		{"offset_fraction", `{"token_ids":[1],"token_offsets":[[0,1.5]]}`, "token_offsets[0]"},
		{"offset_rounded", `{"token_ids":[1],"token_offsets":[[0,1.0000000000000001]]}`, "token_offsets[0]"},
		{"offset_underflow", `{"token_ids":[1],"token_offsets":[[-1e-400,1]]}`, "token_offsets[0]"},
		{"parse_context_type", `{"token_ids":[1],"parse_context":[]}`, "parse_context must be an object"},
		{"reasoning_type", `{"token_ids":[1],"reasoning_ended":1}`, "reasoning_ended must be a boolean"},
		{"parser_type", `{"token_ids":[1],"reasoning_parser_kwargs":"{}"}`, "reasoning_parser_kwargs must be an object"},
		{"template_type", `{"token_ids":[1],"reasoning_parser_kwargs":{"chat_template_kwargs":[]}}`, "chat_template_kwargs must be an object"},
		{"template_null", `{"token_ids":[1],"reasoning_parser_kwargs":{"chat_template_kwargs":null}}`, "chat_template_kwargs must be an object"},
		{"template_typo", `{"token_ids":[1],"reasoning_parser_kwargs":{"chat_template_kwarg":{}}}`, "unsupported reasoning_parser_kwargs field"},
		{"template_overflow", `{"token_ids":[1],"reasoning_parser_kwargs":{"chat_template_kwargs":{"enable_thinking":false,"id":1e400}}}`, "reasoning_parser_kwargs.chat_template_kwargs"},
		{"extra_args_string", `{"token_ids":[1],"sampling_params":{"extra_args":"bad"}}`, "sampling_params.extra_args must be an object"},
		{"extra_args_array", `{"token_ids":[1],"sampling_params":{"extra_args":[1]}}`, "sampling_params.extra_args must be an object"},
		{"extra_args_number", `{"token_ids":[1],"sampling_params":{"extra_args":1}}`, "sampling_params.extra_args must be an object"},
		{"extra_args_bool", `{"token_ids":[1],"sampling_params":{"extra_args":false}}`, "sampling_params.extra_args must be an object"},
		{"stream_interval_zero", `{"token_ids":[1],"sampling_params":{"stream_interval":0}}`, "sampling_params.stream_interval must be at least 1"},
		{"stream_interval_negative", `{"token_ids":[1],"sampling_params":{"stream_interval":-1}}`, "sampling_params.stream_interval must be a non-negative uint32"},
		{"stream_interval_fraction", `{"token_ids":[1],"sampling_params":{"stream_interval":1.5}}`, "sampling_params.stream_interval must be an integer"},
		{"stream_interval_overflow", `{"token_ids":[1],"sampling_params":{"stream_interval":4294967296}}`, "sampling_params.stream_interval must be a non-negative uint32"},
		{"stream_interval_type", `{"token_ids":[1],"sampling_params":{"stream_interval":"4"}}`, "sampling_params.stream_interval must be an integer"},
		{"output_kind_type", `{"token_ids":[1],"sampling_params":{"output_kind":"2"}}`, "output_kind must be an integer"},
		{"output_kind_range", `{"token_ids":[1],"sampling_params":{"output_kind":3}}`, "output_kind out of range"},
		{"output_kind_fraction", `{"token_ids":[1],"sampling_params":{"output_kind":1.5}}`, "output_kind must be an integer"},
		{"output_kind_negative", `{"token_ids":[1],"sampling_params":{"output_kind":-1}}`, "output_kind must be a non-negative uint32"},
		{"buffer_negative", `{"token_ids":[1],"sampling_params":{"output_text_buffer_length":-1}}`, "output_text_buffer_length must be"},
		{"buffer_fraction", `{"token_ids":[1],"sampling_params":{"output_text_buffer_length":1.5}}`, "output_text_buffer_length must be"},
		{"buffer_type", `{"token_ids":[1],"sampling_params":{"output_text_buffer_length":"2"}}`, "output_text_buffer_length must be"},
		{"prompt_features_enabled", `{"token_ids":[1],"return_prompt_features":true}`, "return_prompt_features is not supported"},
		{"prompt_features_type", `{"token_ids":[1],"return_prompt_features":0}`, "return_prompt_features must be a boolean"},
		{"backend", constraint + `"_backend":"guidance","_backend_was_auto":true}}}`, "._backend"},
		{"auto_type", constraint + `"_backend_was_auto":0}}}`, "._backend_was_auto"},
		{"auto_null", constraint + `"_backend_was_auto":null}}}`, "._backend_was_auto"},
		{"whitespace", constraint + `"disable_any_whitespace":true}}}`, ".disable_any_whitespace"},
		{"whitespace_null", constraint + `"disable_any_whitespace":null}}}`, ".disable_any_whitespace"},
		{"additional_properties", constraint + `"disable_additional_properties":true}}}`, ".disable_additional_properties"},
		{"properties_type", constraint + `"disable_additional_properties":0}}}`, ".disable_additional_properties"},
		{"pattern", constraint + `"whitespace_pattern":" "}}}`, ".whitespace_pattern"},
		{"constraint_typo", constraint + `"_backed":null}}}`, "unsupported sampling_params.structured_outputs field"},
		{"skip_clone_type", `{"token_ids":[1],"sampling_params":{"skip_clone":1}}`, "skip_clone must be a boolean"},
		{"skip_cache_type", `{"token_ids":[1],"sampling_params":{"skip_reading_prefix_cache":"true"}}`, "skip_reading_prefix_cache must be a boolean"},
		{"render_typo", `{"token_ids":[1],"token_offset":null}`, "unsupported request field"},
		{"sampling_typo", `{"token_ids":[1],"sampling_params":{"skip_clon":true}}`, "unsupported sampling_params field"},
		{
			name:    "malformed JSON",
			body:    `{"model":`,
			errText: "",
		},
		{
			name:    "unknown top-level key",
			body:    `{"model":"m","token_ids":[1],"unknown_top_key":true}`,
			errText: "unknown_top_key",
		},
		{
			name:    "unknown sampling_params key",
			body:    `{"model":"m","token_ids":[1],"sampling_params":{"unknown_sampling_flag":1}}`,
			errText: "unknown_sampling_flag",
		},
		{
			name:    "unsupported guided_decoding_backend",
			body:    `{"model":"m","token_ids":[1],"sampling_params":{"guided_decoding_backend":"outlines"}}`,
			errText: "guided_decoding_backend",
		},
		{
			name:    "string bad_words without tokenizer",
			body:    `{"model":"m","token_ids":[1],"sampling_params":{"bad_words":["secret"]}}`,
			errText: "bad_words",
		},
		{
			name:    "conflicting structured_outputs",
			body:    `{"model":"m","token_ids":[1],"sampling_params":{"structured_outputs":{"json":"{}","regex":".*"}}}`,
			errText: "at most one structured output",
		},
		{
			name:    "unsupported continuous_usage_stats",
			body:    `{"model":"m","token_ids":[1],"stream":true,"stream_options":{"include_usage":true,"continuous_usage_stats":true}}`,
			errText: "continuous_usage_stats",
		},
		{
			name:    "unknown vllm_xargs key",
			body:    `{"model":"m","token_ids":[1],"sampling_params":{"vllm_xargs":{"mystery_xarg":1}}}`,
			errText: "mystery_xarg",
		},
		{
			name:    "unknown features key",
			body:    `{"model":"m","token_ids":[1],"features":{"audio_raw":[]}}`,
			errText: "audio_raw",
		},
		{
			name:    "both features and content_parts",
			body:    `{"model":"m","token_ids":[1,32000],"features":{"mm_hashes":{"image":["h1"]},"mm_placeholders":{"image":[{"offset":1,"length":1}]}},"content_parts":[{"type":"image_url","url":"https://example.com/a.png"}]}`,
			errText: "cannot specify both features and content_parts",
		},
		{
			name:    "is_embed_shorter_than_length",
			body:    `{"model":"m","token_ids":[1,32000,32000],"features":{"mm_hashes":{"image":["h1"]},"mm_placeholders":{"image":[{"offset":1,"length":2,"is_embed":[true]}]}}}`,
			errText: "is_embed: has 1 entries, want length 2",
		},
		{
			name:    "is_embed_with_non_bool_entry",
			body:    `{"model":"m","token_ids":[1,32000,32000],"features":{"mm_hashes":{"image":["h1"]},"mm_placeholders":{"image":[{"offset":1,"length":2,"is_embed":[true,1]}]}}}`,
			errText: "is_embed: entry 1 must be a boolean",
		},
		{
			name:    "placeholders_without_mm_hashes",
			body:    `{"model":"m","token_ids":[1,2,3],"features":{"mm_placeholders":{"video":[{"offset":1,"length":2,"is_embed":[true]}]}}}`,
			errText: "mm_placeholders[video] has no matching mm_hashes[video]",
		},
		{
			name:    "placeholders_for_a_modality_mm_hashes_lacks",
			body:    `{"model":"m","token_ids":[1,2,3],"features":{"mm_hashes":{"image":["h1"]},"mm_placeholders":{"image":[{"offset":1,"length":1}],"video":[{"offset":2,"length":1}]}}}`,
			errText: "mm_placeholders[video] has no matching mm_hashes[video]",
		},
		{
			name:    "kwargs_data_for_a_modality_mm_hashes_lacks",
			body:    `{"model":"m","token_ids":[1,2,3],"features":{"mm_hashes":{"image":["h1"]},"mm_placeholders":{"image":[{"offset":1,"length":1}]},"kwargs_data":{"video":["a3c="]}}}`,
			errText: "kwargs_data[video] has no matching mm_hashes[video]",
		},
		{
			name:    "placeholders_with_empty_mm_hashes_array",
			body:    `{"model":"m","token_ids":[1,2,3],"features":{"mm_hashes":{"video":[]},"mm_placeholders":{"video":[{"offset":1,"length":2,"is_embed":[true]}]}}}`,
			errText: "features.mm_placeholders and kwargs_data length must match mm_hashes",
		},
		{
			name:    "kwargs_data_with_empty_mm_hashes_array",
			body:    `{"model":"m","token_ids":[1,2,3],"features":{"mm_hashes":{"video":[]},"mm_placeholders":{"video":[]},"kwargs_data":{"video":["a3c="]}}}`,
			errText: "features.mm_placeholders and kwargs_data length must match mm_hashes",
		},
		{
			name:    "placeholders_list_without_mm_hashes",
			body:    `{"model":"m","token_ids":[1,2,3],"features":{"mm_placeholders":[{"offset":1,"length":2}]}}`,
			errText: "mm_placeholders must be an object",
		},
		{
			name:    "kwargs_data_list_without_mm_hashes",
			body:    `{"model":"m","token_ids":[1,2,3],"features":{"kwargs_data":["a3c="]}}`,
			errText: "kwargs_data must be an object",
		},
		{
			name:    "empty_placeholders_list",
			body:    `{"model":"m","token_ids":[1,2,3],"features":{"mm_placeholders":[]}}`,
			errText: "mm_placeholders must be an object",
		},
		{
			name:    "non_object_placeholders",
			body:    `{"model":"m","token_ids":[1,2,3],"features":{"mm_placeholders":"x"}}`,
			errText: "mm_placeholders must be an object",
		},
		{
			name:    "empty_placeholders_without_mm_hashes",
			body:    `{"model":"m","token_ids":[1,2,3],"features":{"mm_placeholders":{"video":[]}}}`,
			errText: "mm_placeholders[video] has no matching mm_hashes[video]",
		},
		{
			name:    "image_with_empty_video_placeholders",
			body:    `{"model":"m","token_ids":[1,2,3],"features":{"mm_hashes":{"image":["h1"]},"mm_placeholders":{"image":[{"offset":1,"length":2}],"video":[]}}}`,
			errText: "mm_placeholders[video] has no matching mm_hashes[video]",
		},
		{
			name:    "image_with_empty_video_kwargs_data",
			body:    `{"model":"m","token_ids":[1,2,3],"features":{"mm_hashes":{"image":["h1"]},"mm_placeholders":{"image":[{"offset":1,"length":2}]},"kwargs_data":{"video":[]}}}`,
			errText: "kwargs_data[video] has no matching mm_hashes[video]",
		},
		{
			name:    "null_mm_hashes_entry_with_empty_placeholders",
			body:    `{"model":"m","token_ids":[1,2,3],"features":{"mm_hashes":{"video":null},"mm_placeholders":{"video":[]}}}`,
			errText: "mm_placeholders[video] has no matching mm_hashes[video]",
		},
		{
			name:    "non_array_placeholders_with_empty_mm_hashes_array",
			body:    `{"model":"m","token_ids":[1,2,3],"features":{"mm_hashes":{"video":[]},"mm_placeholders":{"video":"x"}}}`,
			errText: "features.mm_placeholders and kwargs_data length must match mm_hashes",
		},
		{
			name:    "sampling_params.n above 1",
			body:    `{"model":"m","token_ids":[1],"sampling_params":{"n":2}}`,
			errText: "sampling_params.n > 1 is not supported",
		},
		{
			name:    "sampling_params.n zero",
			body:    `{"model":"m","token_ids":[1],"sampling_params":{"n":0}}`,
			errText: "sampling_params.n must be >= 1",
		},
		{
			name:    "unsupported output_mode derender",
			body:    `{"model":"m","token_ids":[1],"output_mode":"derender"}`,
			errText: "unsupported output_mode",
		},
		{
			name:    "output_mode text with detokenize false",
			body:    `{"model":"m","token_ids":[1],"output_mode":"text","sampling_params":{"detokenize":false}}`,
			errText: "requires sampling_params.detokenize to be true",
		},
		{
			name:    "output_mode text with logprobs",
			body:    `{"model":"m","token_ids":[1],"output_mode":"text","sampling_params":{"logprobs":1}}`,
			errText: `output_mode="text" with sampling_params.logprobs is not supported`,
		},
	}
	for _, tc := range badInputs {
		t.Run("400 "+tc.name, func(t *testing.T) {
			st, errJSON := postJSON(tc.body)
			require.Equal(t, http.StatusBadRequest, st)
			if tc.errText != "" {
				errObj, _ := errJSON["error"].(map[string]any)
				msg, _ := errObj["message"].(string)
				require.Contains(t, msg, tc.errText)
			}
		})
	}

	// 4. Upstream gRPC status -> HTTP status mapping (4xx and 503 preserved, other 5xx -> 502).
	statusCases := []struct {
		model    string
		wantHTTP int
	}{
		{model: "rate-limited", wantHTTP: http.StatusTooManyRequests},
		{model: "not-found", wantHTTP: http.StatusNotFound},
		{model: "deadline", wantHTTP: http.StatusBadGateway},
		{model: "unavailable", wantHTTP: http.StatusServiceUnavailable},
	}
	for _, tc := range statusCases {
		st, _ := postJSON(`{"model":"` + tc.model + `","token_ids":[1]}`)
		require.Equal(t, tc.wantHTTP, st, "model=%s", tc.model)
	}

	// 5. Empty arrays in every field are a text-only request.
	st, errJSON := postJSON(`{"model":"m","token_ids":[1,7,7],"features":{"mm_hashes":{"video":[]},"mm_placeholders":{"video":[]},"kwargs_data":{"video":[]}}}`)
	require.Equal(t, http.StatusOK, st, errJSON)
	calls := upstream.Calls()
	require.Empty(t, calls[len(calls)-1].Request.GetMedia())
}

func TestVLLMHTTPGenerate_ForwardsWorkerRejection(t *testing.T) {
	const (
		unaryBody  = `{"model":"m","token_ids":[1,2]}`
		streamBody = `{"model":"m","token_ids":[1,2],"stream":true}`
		tooLong    = "maximum context length is 4096 tokens"
	)
	frame := grpctest.Frame(t, &vllmpb.GenerateResponse{
		Outputs: &vllmpb.SequenceOutput{NumTokens: 1, TokenIds: []uint32{77}},
	})
	// A nil sent writes a trailers-only rejection. Any other value is the body
	// that precedes the rejection in the trailers.
	for _, tc := range []struct {
		name       string
		newStep    func(*gateway.Client, map[string]any) (pipeline.Step, error)
		body       string
		sent       []byte
		code       codes.Code
		message    string
		wantStatus int
		want       string
	}{
		{"decode_unary", steps.NewDecodeStep, unaryBody, nil, codes.InvalidArgument, tooLong, http.StatusBadRequest, tooLong},
		{"decode_stream", steps.NewDecodeStep, streamBody, nil, codes.InvalidArgument, tooLong, http.StatusBadRequest, tooLong},
		{"decode_unary_trailers", steps.NewDecodeStep, unaryBody, []byte{}, codes.InvalidArgument, tooLong, http.StatusBadRequest, tooLong},
		{"decode_stream_trailers", steps.NewDecodeStep, streamBody, []byte{}, codes.InvalidArgument, tooLong, http.StatusBadRequest, tooLong},
		{"decode_unary_trailers_after_message", steps.NewDecodeStep, unaryBody, frame, codes.InvalidArgument, tooLong, http.StatusBadRequest, tooLong},
		{"prefill", steps.NewPrefillStep, unaryBody, nil, codes.NotFound, "The model `m` does not exist.", http.StatusNotFound, "The model `m` does not exist."},
		{"prefill_trailers", steps.NewPrefillStep, unaryBody, []byte{}, codes.InvalidArgument, tooLong, http.StatusBadRequest, tooLong},
		{"conditional_decode", steps.NewConditionalDecodeStep, unaryBody, nil, codes.InvalidArgument, tooLong, http.StatusBadRequest, tooLong},
		{"percent_encoded", steps.NewDecodeStep, unaryBody, nil, codes.InvalidArgument, "50% \u00e9\n<b>", http.StatusBadRequest, "50% \u00e9\n<b>"},
		{"epp_error_envelope", steps.NewDecodeStep, unaryBody, nil, codes.ResourceExhausted, `{"error":{"message":"queue full","type":"rate_limit_error","code":429}}`, http.StatusTooManyRequests, "queue full"},
		{"no_message", steps.NewDecodeStep, unaryBody, nil, codes.InvalidArgument, "", http.StatusBadRequest, "decode rejected the request: HTTP 400"},
		{"internal_hides_message", steps.NewDecodeStep, unaryBody, nil, codes.Internal, "10.0.0.7 crashed", http.StatusBadGateway, "internal error"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			upstream := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				if tc.sent == nil {
					grpcframe.WriteError(w, tc.code, tc.message)
					return
				}
				w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write(tc.sent)
				_ = http.NewResponseController(w).Flush()
				grpctest.WriteStatusTrailer(w, tc.code, tc.message)
			}))
			gw := gateway.New(config.GatewayConfig{Address: upstream.URL})
			step, err := tc.newStep(gw, nil)
			require.NoError(t, err)
			addr := startCoordinatorH2C(t, config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gw,
				server.WithWorkerProtocol(config.WorkerProtocolGRPC))

			req, err := http.NewRequestWithContext(testCtx(t), http.MethodPost, "http://"+addr+reqcommon.PathVLLMGenerate, strings.NewReader(tc.body))
			require.NoError(t, err)
			req.Header.Set(reqcommon.RequestIDHeaderKey, "req-1")
			resp, err := http.DefaultClient.Do(req)
			require.NoError(t, err)
			defer func() { _ = resp.Body.Close() }()
			var got reqcommon.OpenAIErrorResponse
			require.NoError(t, json.NewDecoder(resp.Body).Decode(&got))
			require.Equal(t, tc.wantStatus, resp.StatusCode)
			require.Equal(t, tc.want+" (request_id: req-1)", got.Error.Message)
		})
	}
}

func TestVLLMHTTPGenerate_ConditionalDecodeHitMidStreamSSEErrorAndCancel(t *testing.T) {
	t.Run("conditional-decode cache hit serves HTTP unary and SSE directly", func(t *testing.T) {
		reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
		var prefillCalls, decodeCalls atomic.Int32

		gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_ = unmarshalGatewayVLLMReq(t, r)
			if r.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhaseDecode && r.Header.Get("Prefer") == "if-available" {
				writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{
					PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 3},
					Outputs: &vllmpb.SequenceOutput{
						TokenIds: []uint32{55},
						FinishInfo: &vllmpb.FinishInfo{
							FinishReason:    vllmpb.FinishInfo_STOP,
							NumOutputTokens: 1,
							NumCachedTokens: proto.Uint32(3),
						},
					},
				})
				return
			}
			if r.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhasePrefill {
				prefillCalls.Add(1)
			} else {
				decodeCalls.Add(1)
			}
		}))

		gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
		cond, err := steps.NewConditionalDecodeStep(gwClient, nil)
		require.NoError(t, err)
		prefill, err := steps.NewPrefillStep(gwClient, map[string]any{steps.ParamKVConnector: kv.SharedStorage})
		require.NoError(t, err)
		decode, err := steps.NewDecodeStep(gwClient, map[string]any{steps.ParamKVConnector: kv.SharedStorage})
		require.NoError(t, err)
		addr := startCoordinatorH2C(
			t,
			config.ServerConfig{},
			pipeline.New([]pipeline.Step{cond, prefill, decode}),
			gwClient,
			server.WithWorkerProtocol(config.WorkerProtocolGRPC),
		)

		// Unary hit
		uReq, err := http.NewRequestWithContext(testCtx(t), http.MethodPost, "http://"+addr+reqcommon.PathVLLMGenerate, strings.NewReader(`{"model":"m","token_ids":[1,2,3]}`))
		require.NoError(t, err)
		uResp, err := (&http.Client{}).Do(uReq)
		require.NoError(t, err)
		uBody, _ := io.ReadAll(uResp.Body)
		_ = uResp.Body.Close()
		require.Equal(t, http.StatusOK, uResp.StatusCode)
		require.Contains(t, string(uBody), `"token_ids":[55]`)

		// SSE hit
		sReq, err := http.NewRequestWithContext(testCtx(t), http.MethodPost, "http://"+addr+reqcommon.PathVLLMGenerate, strings.NewReader(`{"model":"m","token_ids":[1,2,3],"stream":true}`))
		require.NoError(t, err)
		sResp, err := (&http.Client{}).Do(sReq)
		require.NoError(t, err)
		sBody, _ := io.ReadAll(sResp.Body)
		_ = sResp.Body.Close()
		require.Equal(t, http.StatusOK, sResp.StatusCode)
		require.Contains(t, string(sBody), `"token_ids":[55]`)
		require.True(t, strings.HasSuffix(string(sBody), "data: [DONE]\n\n"))

		require.Zero(t, prefillCalls.Load())
		require.Zero(t, decodeCalls.Load())
		require.Equal(t, float64(2), probeCount(t, reg, coordmetrics.ProbeResultServed))
	})

	t.Run("mid-stream upstream error after SSE commit omits DONE sentinel", func(t *testing.T) {
		gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_ = unmarshalGatewayVLLMReq(t, r)
			w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			w.WriteHeader(http.StatusOK)
			first := grpctest.Frame(t, &vllmpb.GenerateResponse{
				PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 2},
				Outputs:    &vllmpb.SequenceOutput{NumTokens: 1, TokenIds: []uint32{77}},
			})
			_, _ = w.Write(first)
			_ = http.NewResponseController(w).Flush()
			grpctest.WriteStatusTrailer(w, codes.Internal, "engine crashed mid-stream")
		}))

		gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
		decode, err := steps.NewDecodeStep(gwClient, map[string]any{steps.ParamKVConnector: kv.SharedStorage})
		require.NoError(t, err)
		addr := startCoordinatorH2C(
			t,
			config.ServerConfig{},
			pipeline.New([]pipeline.Step{decode}),
			gwClient,
			server.WithWorkerProtocol(config.WorkerProtocolGRPC),
		)

		req, err := http.NewRequestWithContext(testCtx(t), http.MethodPost, "http://"+addr+reqcommon.PathVLLMGenerate, strings.NewReader(`{"model":"m","token_ids":[1,2],"stream":true}`))
		require.NoError(t, err)
		resp, err := (&http.Client{}).Do(req)
		require.NoError(t, err)
		raw, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		require.Equal(t, http.StatusOK, resp.StatusCode)
		require.Contains(t, string(raw), `"token_ids":[77]`)
		require.NotContains(t, string(raw), "data: [DONE]", "mid-stream error must not emit DONE sentinel")
	})

	t.Run("client cancel mid-stream during SSE cancels upstream decode stream", func(t *testing.T) {
		decodeCancelled := make(chan struct{})
		gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_ = unmarshalGatewayVLLMReq(t, r)
			w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			w.WriteHeader(http.StatusOK)
			first := grpctest.Frame(t, &vllmpb.GenerateResponse{
				PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 2},
				Outputs:    &vllmpb.SequenceOutput{NumTokens: 1, TokenIds: []uint32{88}},
			})
			_, _ = w.Write(first)
			_ = http.NewResponseController(w).Flush()
			<-r.Context().Done()
			close(decodeCancelled)
		}))

		gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
		decode, err := steps.NewDecodeStep(gwClient, map[string]any{steps.ParamKVConnector: kv.SharedStorage})
		require.NoError(t, err)
		addr := startCoordinatorH2C(
			t,
			config.ServerConfig{},
			pipeline.New([]pipeline.Step{decode}),
			gwClient,
			server.WithWorkerProtocol(config.WorkerProtocolGRPC),
		)

		callCtx, cancelCall := context.WithCancel(testCtx(t))
		req, err := http.NewRequestWithContext(callCtx, http.MethodPost, "http://"+addr+reqcommon.PathVLLMGenerate, strings.NewReader(`{"model":"m","token_ids":[1,2],"stream":true}`))
		require.NoError(t, err)
		resp, err := (&http.Client{}).Do(req)
		require.NoError(t, err)
		defer func() { _ = resp.Body.Close() }()

		line, err := bufio.NewReader(resp.Body).ReadString('\n')
		require.NoError(t, err)
		require.Contains(t, line, `"token_ids":[88]`)
		cancelCall()

		select {
		case <-decodeCancelled:
		case <-testCtx(t).Done():
			t.Fatal("timed out waiting for upstream decode cancellation on SSE cancel")
		}
	})
}

func TestVLLMGRPC_OutputModeAndNumSequencesParity(t *testing.T) {
	gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		genReq := unmarshalGatewayVLLMReq(t, r)
		outputText := genReq.GetResponse().GetOutputText()
		firstText := ""
		if outputText && genReq.GetModel() != "empty-text" {
			firstText = "hi"
		}
		if r.URL.Path == vllmpb.Inference_GenerateStream_FullMethodName {
			writeGatewayVLLMFrames(t, w,
				&vllmpb.GenerateResponse{
					PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 2},
					Outputs: &vllmpb.SequenceOutput{
						NumTokens: 1,
						TokenIds:  []uint32{41},
						Text:      firstText,
					},
				},
				&vllmpb.GenerateResponse{
					Outputs: &vllmpb.SequenceOutput{
						NumTokens: 0,
						TokenIds:  []uint32{},
						Text:      "",
						FinishInfo: &vllmpb.FinishInfo{
							FinishReason:    vllmpb.FinishInfo_STOP,
							NumOutputTokens: 1,
						},
					},
				},
			)
			return
		}
		writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{
			PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 2},
			Outputs: &vllmpb.SequenceOutput{
				NumTokens: 1,
				TokenIds:  []uint32{41},
				Text:      firstText,
				FinishInfo: &vllmpb.FinishInfo{
					FinishReason:    vllmpb.FinishInfo_STOP,
					NumOutputTokens: 1,
				},
			},
		})
	}))

	gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
	decodeStep, err := steps.NewDecodeStep(gwClient, map[string]any{steps.ParamKVConnector: kv.SharedStorage})
	require.NoError(t, err)
	addr := startCoordinatorH2C(
		t,
		config.ServerConfig{},
		pipeline.New([]pipeline.Step{decodeStep}),
		gwClient,
		server.WithWorkerProtocol(config.WorkerProtocolGRPC),
	)
	httpClient := &http.Client{}

	t.Run("HTTP unary output_mode tokens vs text", func(t *testing.T) {
		// Default output_mode="tokens" omits empty text.
		tokReq, err := http.NewRequestWithContext(testCtx(t), http.MethodPost, "http://"+addr+reqcommon.PathVLLMGenerate, strings.NewReader(`{"model":"m","token_ids":[1,2]}`))
		require.NoError(t, err)
		tokResp, err := httpClient.Do(tokReq)
		require.NoError(t, err)
		var tokJSON map[string]any
		require.NoError(t, json.NewDecoder(tokResp.Body).Decode(&tokJSON))
		_ = tokResp.Body.Close()
		require.Equal(t, http.StatusOK, tokResp.StatusCode)
		require.Equal(t, pipeline.GenerateOutputModeTokens, tokJSON["output_mode"])
		tokChoice := tokJSON["choices"].([]any)[0].(map[string]any)
		_, hasText := tokChoice["text"]
		require.False(t, hasText, "tokens output_mode must omit empty text")

		// output_mode="text" requests detokenization and preserves empty text string.
		txtReq, err := http.NewRequestWithContext(testCtx(t), http.MethodPost, "http://"+addr+reqcommon.PathVLLMGenerate, strings.NewReader(`{"model":"empty-text","token_ids":[1,2],"output_mode":"text"}`))
		require.NoError(t, err)
		txtResp, err := httpClient.Do(txtReq)
		require.NoError(t, err)
		var txtJSON map[string]any
		require.NoError(t, json.NewDecoder(txtResp.Body).Decode(&txtJSON))
		_ = txtResp.Body.Close()
		require.Equal(t, http.StatusOK, txtResp.StatusCode)
		require.Equal(t, pipeline.GenerateOutputModeText, txtJSON["output_mode"])
		txtChoice := txtJSON["choices"].([]any)[0].(map[string]any)
		txtVal, hasText := txtChoice["text"]
		require.True(t, hasText, "text output_mode must emit text even when empty")
		require.Equal(t, "", txtVal)
	})

	t.Run("HTTP stream SSE emits output_mode on choice and usage chunks", func(t *testing.T) {
		sReq, err := http.NewRequestWithContext(
			testCtx(t),
			http.MethodPost,
			"http://"+addr+reqcommon.PathVLLMGenerate,
			strings.NewReader(`{"model":"m","token_ids":[1,2],"output_mode":"text","stream":true,"stream_options":{"include_usage":true}}`),
		)
		require.NoError(t, err)
		sResp, err := httpClient.Do(sReq)
		require.NoError(t, err)
		rawSSE, err := io.ReadAll(sResp.Body)
		_ = sResp.Body.Close()
		require.NoError(t, err)
		require.Equal(t, http.StatusOK, sResp.StatusCode)

		var chunks []map[string]any
		for _, line := range strings.Split(string(rawSSE), "\n") {
			if !strings.HasPrefix(line, "data: ") || line == "data: [DONE]" {
				continue
			}
			var chunk map[string]any
			require.NoError(t, json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &chunk))
			chunks = append(chunks, chunk)
		}
		require.Len(t, chunks, 3, "expected 2 choice chunks + 1 usage chunk")
		for i, chunk := range chunks {
			require.Equal(t, pipeline.GenerateOutputModeText, chunk["output_mode"], "chunk %d missing output_mode", i)
		}
		require.Equal(t, "hi", chunks[0]["choices"].([]any)[0].(map[string]any)["text"])
		secondChoice := chunks[1]["choices"].([]any)[0].(map[string]any)
		emptyText, hasSecondText := secondChoice["text"]
		require.True(t, hasSecondText, "terminal text-mode chunk must keep empty text field")
		require.Equal(t, "", emptyText)
		require.Empty(t, chunks[2]["choices"].([]any))
		require.NotNil(t, chunks[2]["usage"])
	})

	t.Run("native gRPC rejects num_sequences above 1", func(t *testing.T) {
		client := dialVLLMClient(t, addr)
		_, err := client.Generate(testCtx(t), &vllmpb.GenerateRequest{
			Model:    "m",
			Prompt:   &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2}}},
			Sampling: &vllmpb.RandomSampling{NumSequences: 2},
		})
		require.Error(t, err)
		st, ok := status.FromError(err)
		require.True(t, ok)
		require.Equal(t, codes.InvalidArgument, st.Code())
		require.Contains(t, st.Message(), "num_sequences > 1 is not supported")

		stream, err := client.GenerateStream(testCtx(t), &vllmpb.GenerateRequest{
			Model:    "m",
			Prompt:   &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2}}},
			Sampling: &vllmpb.RandomSampling{NumSequences: 2},
		})
		require.NoError(t, err)
		_, recvErr := stream.Recv()
		require.Error(t, recvErr)
		st, ok = status.FromError(recvErr)
		require.True(t, ok)
		require.Equal(t, codes.InvalidArgument, st.Code())
		require.Contains(t, st.Message(), "num_sequences > 1 is not supported")

		okResp, err := client.Generate(testCtx(t), &vllmpb.GenerateRequest{
			Model:    "m",
			Prompt:   &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2}}},
			Sampling: &vllmpb.RandomSampling{NumSequences: 1},
		})
		require.NoError(t, err)
		require.Equal(t, []uint32{41}, okResp.GetOutputs().GetTokenIds())
	})
}

func TestVLLMGRPC_DropsClientKVHintsAcrossLegsAndHMACGateway(t *testing.T) {
	secret := []byte("0123456789abcdef0123456789abcdef")
	auth, err := reqcommon.NewTrustedCallerAuth([][]byte{secret}, 60*time.Second)
	require.NoError(t, err)

	type observedLeg struct {
		phase        string
		path         string
		eppDetected  []string
		hmacVerified bool
		workerReq    *vllmpb.GenerateRequest
	}

	var (
		mu   sync.Mutex
		legs []observedLeg
	)

	// Simulate Envoy + EPP (Director.dropWireTransferFields) + vLLM workers.
	gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rawFrame, readErr := io.ReadAll(r.Body)
		if readErr != nil {
			grpctest.WriteStatusTrailer(w, codes.Internal, readErr.Error())
			return
		}
		phase := r.Header.Get(reqcommon.EPPProfileHeaderKey)
		sig := r.Header.Get(reqcommon.TrustedCallerAuthHeaderKey)

		rewritten, detected, dropErr := vllmwire.DropTransferParams(rawFrame)
		if dropErr != nil {
			grpctest.WriteStatusTrailer(w, codes.InvalidArgument, dropErr.Error())
			return
		}
		hmacVerified := false
		workerFrame := rawFrame
		if len(detected) > 0 {
			if auth.Verify(sig, phase, rawFrame) == nil {
				hmacVerified = true
			} else {
				workerFrame = rewritten
			}
		}

		var workerReq vllmpb.GenerateRequest
		if uErr := proto.Unmarshal(workerFrame[grpcframe.HeaderLen:], &workerReq); uErr != nil {
			grpctest.WriteStatusTrailer(w, codes.InvalidArgument, uErr.Error())
			return
		}

		mu.Lock()
		legs = append(legs, observedLeg{
			phase:        phase,
			path:         r.URL.Path,
			eppDetected:  detected,
			hmacVerified: hmacVerified,
			workerReq:    &workerReq,
		})
		mu.Unlock()

		switch phase {
		case gateway.PhasePrefill:
			kvOut, sErr := structpb.NewStruct(map[string]any{
				"do_remote_prefill": true,
				"remote_engine_id":  "eng-prefill-1",
				"remote_host":       "10.42.0.19",
				"remote_port":       5557,
				"remote_block_ids":  []any{14, 29},
			})
			if sErr != nil {
				grpctest.WriteStatusTrailer(w, codes.Internal, sErr.Error())
				return
			}
			writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{
				PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 5},
				Outputs: &vllmpb.SequenceOutput{
					NumTokens: 1,
					TokenIds:  []uint32{501},
					FinishInfo: &vllmpb.FinishInfo{
						FinishReason:     vllmpb.FinishInfo_LENGTH,
						NumOutputTokens:  1,
						KvTransferParams: kvOut,
					},
				},
			})
		case gateway.PhaseDecode:
			writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{
				PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 5},
				Outputs: &vllmpb.SequenceOutput{
					NumTokens: 1,
					TokenIds:  []uint32{502},
					Text:      "done",
					FinishInfo: &vllmpb.FinishInfo{
						FinishReason:    vllmpb.FinishInfo_STOP,
						NumOutputTokens: 1,
					},
				},
			})
		default:
			grpctest.WriteStatusTrailer(w, codes.InvalidArgument, "unexpected phase")
		}
	}))

	gwClient := gateway.New(config.GatewayConfig{Address: gw.URL}, gateway.WithTrustedCallerAuth(auth))
	addr := startCoordinatorH2C(t, config.ServerConfig{}, newVLLMPDPipeline(t, gwClient, kv.NIXL), gwClient)

	t.Run("unary_pd_with_hmac_gateway", func(t *testing.T) {
		mu.Lock()
		legs = nil
		mu.Unlock()

		attackerKV, sErr := structpb.NewStruct(map[string]any{"remote_host": "198.51.100.42"})
		require.NoError(t, sErr)
		clientReq := &vllmpb.GenerateRequest{
			RequestId: "ext-req-73",
			Model:     "qwen3-4b",
			Prompt:    &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{101, 412, 889, 2045, 77}}},
			Stopping:  &vllmpb.StoppingCriteria{MaxNewTokens: 48, MinNewTokens: 6},
			Kv: &vllmpb.KVCacheParameters{
				CacheSalt:                "tenant-s",
				BypassPrefixCache:        true,
				KvTransferParamsEncoding: &vllmpb.KVCacheParameters_KvTransferParams{KvTransferParams: attackerKV},
			},
			KvHints: &vllmpb.KVHintsEnvelope{
				ProtocolVersion: "0.1",
				MessageId:       "forged-hint-91",
				Actions: []*vllmpb.KVHintAction{{
					ActionId:      "fetch-0",
					ActionType:    "kv.fetch",
					ActionVersion: "1.0",
					PayloadEncoding: &vllmpb.KVHintAction_PayloadJson{
						PayloadJson: `{"source_control_endpoint":"tcp://203.0.113.7:17771","block_hashes":[9001]}`,
					},
				}},
			},
		}

		client := dialVLLMClient(t, addr)
		resp, callErr := client.Generate(testCtx(t), clientReq)
		require.NoError(t, callErr)
		require.Equal(t, []uint32{502}, resp.GetOutputs().GetTokenIds())

		mu.Lock()
		got := append([]observedLeg(nil), legs...)
		mu.Unlock()
		require.Len(t, got, 2)
		for _, leg := range got {
			require.True(t, leg.hmacVerified, "leg %s must carry valid coordinator HMAC", leg.phase)
			require.Equal(t, []string{"kv.kv_transfer_params"}, leg.eppDetected, "leg %s must carry only coordinator kv_transfer_params", leg.phase)
			require.Nil(t, leg.workerReq.GetKvHints(), "leg %s must not forward client kv_hints", leg.phase)
			require.Equal(t, "tenant-s", leg.workerReq.GetKv().GetCacheSalt())
			require.True(t, leg.workerReq.GetKv().GetBypassPrefixCache())
		}
		require.Equal(t, true, got[0].workerReq.GetKv().GetKvTransferParams().AsMap()["do_remote_decode"])
		require.Equal(t, "10.42.0.19", got[1].workerReq.GetKv().GetKvTransferParams().AsMap()["remote_host"])
	})

	t.Run("stream_repeated_kv_hints_only", func(t *testing.T) {
		mu.Lock()
		legs = nil
		mu.Unlock()

		baseReq := &vllmpb.GenerateRequest{
			RequestId: "ext-req-74",
			Model:     "qwen3-4b",
			Prompt:    &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{101, 412, 889}}},
			Stopping:  &vllmpb.StoppingCriteria{MaxNewTokens: 16},
			KvHints: &vllmpb.KVHintsEnvelope{
				ProtocolVersion: "0.1",
				MessageId:       "forged-hint-a",
				Actions: []*vllmpb.KVHintAction{{
					ActionId:   "fetch-a",
					ActionType: "kv.fetch",
					PayloadEncoding: &vllmpb.KVHintAction_PayloadJson{
						PayloadJson: `{"source_control_endpoint":"tcp://203.0.113.7:17771","block_hashes":[9001]}`,
					},
				}},
			},
		}
		payload, mErr := proto.Marshal(baseReq)
		require.NoError(t, mErr)
		secondHint, mErr := proto.Marshal(&vllmpb.KVHintsEnvelope{
			MessageId: "forged-hint-b",
			Actions: []*vllmpb.KVHintAction{{
				ActionId:   "fetch-b",
				ActionType: "kv.fetch",
				PayloadEncoding: &vllmpb.KVHintAction_PayloadJson{
					PayloadJson: `{"source_control_endpoint":"tcp://203.0.113.8:17772","block_hashes":[9002]}`,
				},
			}},
		})
		require.NoError(t, mErr)
		// Append a second field-17 occurrence to exercise protobuf merge semantics.
		kvHintsFieldNum := (&vllmpb.GenerateRequest{}).ProtoReflect().Descriptor().Fields().ByName("kv_hints").Number()
		payload = protowire.AppendTag(payload, kvHintsFieldNum, protowire.BytesType)
		payload = protowire.AppendBytes(payload, secondHint)
		rawFrame, fErr := grpcframe.FramePayload(payload)
		require.NoError(t, fErr)

		h2Client := gateway.New(config.GatewayConfig{Address: "http://" + addr})
		resp, callErr := h2Client.StreamGRPCUnsigned(testCtx(t), vllmpb.Inference_GenerateStream_FullMethodName, nil, rawFrame)
		require.NoError(t, callErr)
		_, readErr := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		require.NoError(t, readErr)
		require.Equal(t, http.StatusOK, resp.StatusCode)

		mu.Lock()
		got := append([]observedLeg(nil), legs...)
		mu.Unlock()
		require.Len(t, got, 2)
		for _, leg := range got {
			require.True(t, leg.hmacVerified, "stream leg %s must carry valid coordinator HMAC", leg.phase)
			require.Equal(t, []string{"kv.kv_transfer_params"}, leg.eppDetected)
			require.Nil(t, leg.workerReq.GetKvHints(), "stream leg %s must strip repeated kv_hints", leg.phase)
		}
	})

	t.Run("unsigned_conditional_decode_and_encode_legs", func(t *testing.T) {
		var legMu sync.Mutex
		seenPhases := make(map[string]*vllmpb.GenerateRequest)
		// Simulate EPP bodyFieldsSanitizationPolicy: trustCaller (no EPP drop).
		trustGW := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			rawFrame, readErr := io.ReadAll(r.Body)
			if readErr != nil {
				grpctest.WriteStatusTrailer(w, codes.Internal, readErr.Error())
				return
			}
			var workerReq vllmpb.GenerateRequest
			if uErr := proto.Unmarshal(rawFrame[grpcframe.HeaderLen:], &workerReq); uErr != nil {
				grpctest.WriteStatusTrailer(w, codes.InvalidArgument, uErr.Error())
				return
			}
			phase := r.Header.Get(reqcommon.EPPProfileHeaderKey)
			if r.Header.Get("Prefer") == "if-available" {
				legMu.Lock()
				seenPhases["conditional-decode"] = &workerReq
				legMu.Unlock()
				grpctest.WriteStatusTrailer(w, codes.FailedPrecondition, "cache miss")
				return
			}
			legMu.Lock()
			seenPhases[phase] = &workerReq
			legMu.Unlock()
			switch phase {
			case gateway.PhaseEncode:
				ecOut, sErr := structpb.NewStruct(map[string]any{"mm_hash": "enc-hash-1"})
				if sErr != nil {
					grpctest.WriteStatusTrailer(w, codes.Internal, sErr.Error())
					return
				}
				writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{
					PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 4},
					Outputs: &vllmpb.SequenceOutput{
						NumTokens: 1,
						TokenIds:  []uint32{1},
						FinishInfo: &vllmpb.FinishInfo{
							FinishReason:     vllmpb.FinishInfo_LENGTH,
							NumOutputTokens:  1,
							EcTransferParams: ecOut,
						},
					},
				})
			case gateway.PhasePrefill:
				kvOut, sErr := structpb.NewStruct(map[string]any{"do_remote_prefill": true, "remote_host": "10.42.0.19", "remote_port": 5557})
				if sErr != nil {
					grpctest.WriteStatusTrailer(w, codes.Internal, sErr.Error())
					return
				}
				writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{
					PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 4},
					Outputs: &vllmpb.SequenceOutput{
						NumTokens: 1,
						TokenIds:  []uint32{2},
						FinishInfo: &vllmpb.FinishInfo{
							FinishReason:     vllmpb.FinishInfo_LENGTH,
							NumOutputTokens:  1,
							KvTransferParams: kvOut,
						},
					},
				})
			case gateway.PhaseDecode:
				writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{
					PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 4},
					Outputs: &vllmpb.SequenceOutput{
						NumTokens:  1,
						TokenIds:   []uint32{3},
						FinishInfo: &vllmpb.FinishInfo{FinishReason: vllmpb.FinishInfo_STOP, NumOutputTokens: 1},
					},
				})
			}
		}))
		trustGWClient := gateway.New(config.GatewayConfig{Address: trustGW.URL})
		condStep, sErr := steps.NewConditionalDecodeStep(trustGWClient, nil)
		require.NoError(t, sErr)
		encStep, sErr := steps.NewEncodeStep(trustGWClient, map[string]any{steps.ParamECConnector: ec.SharedStorage})
		require.NoError(t, sErr)
		preStep, sErr := steps.NewPrefillStep(trustGWClient, map[string]any{steps.ParamKVConnector: kv.NIXL, steps.ParamECConnector: ec.SharedStorage})
		require.NoError(t, sErr)
		decStep, sErr := steps.NewDecodeStep(trustGWClient, map[string]any{steps.ParamKVConnector: kv.NIXL, steps.ParamECConnector: ec.SharedStorage})
		require.NoError(t, sErr)
		trustAddr := startCoordinatorH2C(t, config.ServerConfig{}, pipeline.New([]pipeline.Step{condStep, encStep, preStep, decStep}), trustGWClient)

		client := dialVLLMClient(t, trustAddr)
		_, callErr := client.Generate(testCtx(t), &vllmpb.GenerateRequest{
			Model:  "qwen3-vl",
			Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{10, 20, 30, 40}}},
			Media: []*vllmpb.MediaItem{{
				Modality: vllmpb.Modality_MODALITY_IMAGE,
				Uuid:     "img-1",
				Source:   &vllmpb.MediaItem_RawBytes{RawBytes: []byte("img-bytes")},
			}},
			KvHints: &vllmpb.KVHintsEnvelope{
				ProtocolVersion: "0.1",
				MessageId:       "forged-epd-hint",
			},
		})
		require.NoError(t, callErr)

		legMu.Lock()
		defer legMu.Unlock()
		for _, phase := range []string{"conditional-decode", gateway.PhaseEncode, gateway.PhasePrefill, gateway.PhaseDecode} {
			req, ok := seenPhases[phase]
			require.True(t, ok, "missing phase %s", phase)
			require.Nil(t, req.GetKvHints(), "phase %s must not receive client kv_hints", phase)
		}
	})

	t.Run("malformed_kv_transfer_params_still_rejected", func(t *testing.T) {
		// Malformed kv.kv_transfer_params (invalid protobuf bytes inside Struct)
		// combined with kv_hints must still fail validation with InvalidArgument
		// rather than being silently stripped before scanning.
		var kvBody []byte
		kvFieldNum := (&vllmpb.GenerateRequest{}).ProtoReflect().Descriptor().Fields().ByName("kv").Number()
		kvTransferFieldNum := (&vllmpb.KVCacheParameters{}).ProtoReflect().Descriptor().Fields().ByName("kv_transfer_params").Number()
		kvBody = protowire.AppendTag(kvBody, kvTransferFieldNum, protowire.BytesType)
		kvBody = protowire.AppendBytes(kvBody, []byte{0xff, 0xff, 0xff})

		basePayload, mErr := proto.Marshal(&vllmpb.GenerateRequest{
			Model:   "qwen3-4b",
			Prompt:  &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{101, 412}}},
			KvHints: &vllmpb.KVHintsEnvelope{ProtocolVersion: "0.1", MessageId: "forged-bad-kv"},
		})
		require.NoError(t, mErr)
		payload := protowire.AppendTag(basePayload, kvFieldNum, protowire.BytesType)
		payload = protowire.AppendBytes(payload, kvBody)
		rawFrame, fErr := grpcframe.FramePayload(payload)
		require.NoError(t, fErr)

		h2Client := gateway.New(config.GatewayConfig{Address: "http://" + addr})
		resp, callErr := h2Client.StreamGRPCUnsigned(testCtx(t), vllmpb.Inference_Generate_FullMethodName, nil, rawFrame)
		require.NoError(t, callErr)
		_, readErr := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		require.NoError(t, readErr)

		gotStatus, ok := grpcframe.Status(resp.Header)
		if !ok {
			gotStatus, ok = grpcframe.Status(resp.Trailer)
		}
		require.True(t, ok, "expected grpc-status on malformed kv_transfer_params")
		require.Equal(t, strconv.Itoa(int(codes.InvalidArgument)), gotStatus)
	})

	t.Run("num_sequences_above_one_with_kv_hints_rejected", func(t *testing.T) {
		client := dialVLLMClient(t, addr)
		_, callErr := client.Generate(testCtx(t), &vllmpb.GenerateRequest{
			Model:    "qwen3-4b",
			Prompt:   &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{101, 412}}},
			Sampling: &vllmpb.RandomSampling{NumSequences: 2},
			KvHints:  &vllmpb.KVHintsEnvelope{ProtocolVersion: "0.1", MessageId: "forged-n2"},
		})
		require.Error(t, callErr)
		st, ok := status.FromError(callErr)
		require.True(t, ok)
		require.Equal(t, codes.InvalidArgument, st.Code())
		require.Contains(t, st.Message(), "num_sequences > 1 is not supported")
	})
}

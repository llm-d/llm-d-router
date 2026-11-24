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

package proxy

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"net"
	"net/http"
	"slices"
	"strconv"
	"strings"

	"golang.org/x/crypto/blake2s"

	"github.com/llm-d/llm-d-router/pkg/common/routing"
)

// pickDPRank returns a deterministic DP rank for a request as
// blake2s(requestID) mod dpSize. With dpSize > 1, vLLM's API servers share a
// port via SO_REUSEPORT and the kernel may route a disagg pair's prefill and
// decode requests to different DP ranks; pinning both requests to the same rank
// keeps the MoRI-IO handshake from addressing a peer that is not listening.
// dpSize <= 1 returns 0 so single-DP deployments are unaffected.
func pickDPRank(requestID string, dpSize int) int {
	if dpSize <= 1 {
		return 0
	}
	h, err := blake2s.New256(nil)
	if err != nil {
		// Only fails on invalid key length, never for nil; fail safe to rank 0.
		return 0
	}
	_, _ = h.Write([]byte(requestID))
	sum := h.Sum(nil)
	// mod is bounded by dpSize, an int, so it always fits; the explicit
	// check keeps the uint64 -> int conversion provably safe rather than
	// relying on that invariant.
	mod := binary.BigEndian.Uint64(sum[:8]) % uint64(dpSize)
	if mod > uint64(math.MaxInt) {
		return 0
	}
	return int(mod)
}

// pickDPRanks returns a deterministic global rank and its pod-local equivalent.
func pickDPRanks(requestID string, dpSize, dpSizeLocal int) (global, local int) {
	global = pickDPRank(requestID, dpSize)
	return global, foldDPRankToLocal(global, dpSize, dpSizeLocal)
}

// foldDPRankToLocal converts a global DP rank to the range accepted by one
// pod's API server. An unset local size preserves single-pod behavior.
func foldDPRankToLocal(dpRank, dpSize, dpSizeLocal int) int {
	if dpSizeLocal > 0 {
		return dpRank % dpSizeLocal
	}
	if dpSize > 0 {
		return dpRank % dpSize
	}
	return 0
}

// resolveDecodeDPRank prefers a valid prefill-returned global DP rank.
// Missing or invalid values return a deterministic hash rank. The caller maps
// that fallback to the selected prefill pod in multi-pod deployments.
// usedReturned reports whether the prefill-provided rank was accepted.
func resolveDecodeDPRank(prefillKV any, requestID string, dpSize int) (rank int, usedReturned bool) {
	fallback := pickDPRank(requestID, dpSize)
	if dpSize <= 1 {
		// Single-DP: the rank is always 0 and the header is not set.
		return fallback, false
	}
	pkv, ok := prefillKV.(map[string]any)
	if !ok {
		return fallback, false
	}
	rv, present := pkv[requestFieldRemoteDPRank]
	if !present {
		return fallback, false
	}
	if ri, ok := toWholeInt(rv); ok && ri >= 0 && ri < dpSize {
		return ri, true
	}
	return fallback, false
}

// moriioPerRankPorts reports whether every vLLM DP rank serves on its own
// port behind its own sidecar listener (--data-parallel-size > 1 with MoRI-IO
// WRITE mode). Ranks are derived from the routed ports.
func (c *Config) moriioPerRankPorts() bool {
	return c.MoRIIOWriteMode && c.DataParallelSize > 1
}

// perRankLocalDPRank maps a rank port to its pod-local DP rank. Prefill pods
// serve rank r on the same base+r ports as the decode sidecar listeners.
func (s *Server) perRankLocalDPRank(hostPort string) (int, error) {
	_, portStr, err := net.SplitHostPort(strings.TrimPrefix(hostPort, "http://"))
	if err != nil {
		return 0, err
	}
	port, err := strconv.Atoi(portStr)
	if err != nil {
		return 0, err
	}
	listenPort, err := strconv.Atoi(s.config.Port)
	if err != nil {
		return 0, err
	}
	local := port - (listenPort - s.dataParallelRank)
	if local < 0 || local >= s.config.DataParallelSize {
		return 0, fmt.Errorf("port %d is outside the %d DP rank ports starting at --port %d",
			port, s.config.DataParallelSize, listenPort-s.dataParallelRank)
	}
	return local, nil
}

// perRankDecodeDPRank returns the global DP rank of the decode server that r
// is dispatched to: this listener's rank, or the rank named by the deprecated
// x-data-parallel-host-port header that rank 0 forwards on.
func (s *Server) perRankDecodeDPRank(r *http.Request) (int, error) {
	local := s.dataParallelRank
	if hostPort := r.Header.Get(routing.DataParallelEndpointHeader); s.forwardDataParallel && hostPort != "" {
		if s.dataParallelProxies[hostPort] == nil {
			return 0, fmt.Errorf("no data-parallel rank listens on %q", hostPort)
		}
		var err error
		if local, err = s.perRankLocalDPRank(hostPort); err != nil {
			return 0, err
		}
	}
	pod := 0
	if len(s.config.MoRIIODecodeHosts) > 0 {
		pod = slices.Index(s.config.MoRIIODecodeHosts, s.config.MoRIIODecodePodIP)
		if pod < 0 {
			return 0, fmt.Errorf("decode pod %q is not in --moriio-decode-hosts", s.config.MoRIIODecodePodIP)
		}
	}
	return pod*s.config.DataParallelSize + local, nil
}

// perRankPrefillDPRank returns the global DP rank of the prefill server the
// router selected at prefillHostPort.
func (s *Server) perRankPrefillDPRank(ctx context.Context, prefillHostPort string) (int, error) {
	local, err := s.perRankLocalDPRank(prefillHostPort)
	if err != nil {
		return 0, err
	}
	pod := 0
	if s.config.MoRIIODPSize > s.config.DataParallelSize {
		prefillHost := s.resolver().resolveOne(ctx, routing.ExtractHost(prefillHostPort))
		if pod = slices.Index(s.currentRemoteHosts(ctx), prefillHost); pod < 0 {
			return 0, fmt.Errorf("prefill pod %q is not in --moriio-remote-hosts", prefillHost)
		}
	}
	return pod*s.config.DataParallelSize + local, nil
}

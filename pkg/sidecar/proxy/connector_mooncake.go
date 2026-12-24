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

package proxy

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math/rand/v2"
	"net"
	"net/http"
	"strconv"
	"time"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

// Mooncake transfer fields
const requestFieldRemoteBootstrapAddr = "remote_bootstrap_addr"

const (
	mooncakeBootstrapTimeout         = 5 * time.Second // set to same value as the other timeout on vllm
	mooncakeBootstrapRefreshCooldown = 5 * time.Second // minimum interval between miss-triggered bootstrap refreshes
)

var mooncakeBootstrapClient = &http.Client{CheckRedirect: reqcommon.RejectRedirect}

func (s *Server) handleMooncake(w http.ResponseWriter, r *http.Request, prefillPodHostPort string, p2p p2pRouting, apiType reqcommon.APIType) {
	logger := log.FromContext(r.Context())
	logger.V(logging.DEBUG).Info("running Mooncake protocol", "url", prefillPodHostPort)

	original, requestData, ok := s.requestBody(r, w, p2p)
	if !ok {
		return
	}
	toolFields, _ := captureInferenceToolCallingRequest(r, apiType, original)

	dpRank, prefillKV, decodeKV, err := s.prepareMooncakeKVParams(r.Context(), prefillPodHostPort)
	if err != nil {
		failMooncakeBootstrap(w, r, prefillPodHostPort, err)
		return
	}

	// Build prefill request body
	prefillData := maps.Clone(requestData)
	prefillData[reqcommon.FieldKVTransferParams] = prefillKV
	// The EPP may forward the rendered prompt as kv_transfer_params.prompt_token_ids;
	// both hops replace kv_transfer_params, so carry the IDs or both pods re-tokenize.
	promptTokenIDs := s.clientPromptTokenIDs(requestData)
	setPromptTokenIDs(prefillKV, promptTokenIDs)
	// update fields from original body; return asap.
	reqcommon.CapSingleToken(prefillData, apiType)

	prefillBody, err := json.Marshal(prefillData)
	if err != nil {
		if err := errorJSONInvalid(w, r, err); err != nil {
			logger.Error(err, "failed to send error response to client")
		}
		return
	}

	// Guarded: stringifying the body allocates a copy per request even when
	// TRACE is disabled.
	if trace := logger.V(logging.TRACE); trace.Enabled() {
		trace.Info("Prefill request", logBodyBytesKey, len(prefillBody))
	}

	// Build decode request body
	decodeData := maps.Clone(requestData)
	// Only prefill reads the encoder cache; decode gets KV from prefill and a decoder without an ECConnector warns on the field.
	delete(decodeData, reqcommon.FieldECTransferParams)
	decodeData[reqcommon.FieldKVTransferParams] = decodeKV
	setPromptTokenIDs(decodeKV, promptTokenIDs)

	decodeBody, err := json.Marshal(decodeData)
	if err != nil {
		if err := errorJSONInvalid(w, r, err); err != nil {
			logger.Error(err, "failed to send error response to client")
		}
		return
	}

	if trace := logger.V(logging.TRACE); trace.Enabled() {
		trace.Info("Decode request", logBodyBytesKey, len(decodeBody))
	}

	writer, evictIfFailed := s.trackMooncakeEngineMap(r.Context(), w, prefillPodHostPort)
	defer evictIfFailed()
	streaming, _ := requestData[reqcommon.FieldStream].(bool)
	s.runConcurrentPD(writer, r, prefillBody, decodeBody, prefillPodHostPort, constants.KVConnectorMooncake, streaming, func(prefillReq, _ *http.Request) {
		// Route prefill to the same DP rank whose engine_id was given to decode, so the
		// KV it produces lands on the engine decode pulls from. No-op for a single rank.
		prefillReq.Header.Set(routing.DataParallelRankHeader, dpRank)
	}, toolFields, true)
}

// failMooncakeBootstrap answers a request whose engine_id lookup on the prefill
// bootstrap server failed. The bootstrap server runs inside the prefill engine,
// so the failure is marked as a prefill failure before the 502 is written,
// unless the client disconnected and cancelled the lookup itself.
func failMooncakeBootstrap(w http.ResponseWriter, r *http.Request, prefillPodHostPort string, err error) {
	logger := log.FromContext(r.Context())
	if r.Context().Err() != nil {
		logger.V(logging.DEFAULT).Info("client disconnected during mooncake bootstrap query", "prefill", prefillPodHostPort)
	} else {
		observeStageError(r.Context(), routing.StagePrefill)
		logger.Error(jsonErrorForLog(err), "failed to query mooncake engine ID", "prefill", prefillPodHostPort)
	}
	if err := errorBadGateway(w, r); err != nil {
		logger.Error(err, "failed to send error response to client")
	}
}

// trackMooncakeEngineMap wraps w so a response that shows the prefill backend
// failed drops the cached dp_rank -> engine_id map for prefillPodHostPort. vLLM
// mints a new engine_id at every start, so a prefill that restarts on the same
// address leaves the cache naming a dead engine. A failed prefill and a failed
// decode both reach the client through the writer runConcurrentPD is given, in
// either wire form (an HTTP status or a grpc-status on a 200), so the returned
// wrapper covers both legs and both Mooncake handlers.
//
// The eviction is deferred, without recover, because the reverse proxy aborts a
// broken stream with http.ErrAbortHandler, which unwinds past a straight-line
// check once the response has started. Only an upstream failure counts: a 4xx
// leaves the map valid, and evicting on a load-shedding 429 would make every
// rejected request pay a bootstrap /query during overload. A stream that the
// caller abandoned without receiving a byte also counts: its headers are already
// a 200, so a stalled transfer leaves no failure in the response.
func (s *Server) trackMooncakeEngineMap(ctx context.Context, w http.ResponseWriter, prefillPodHostPort string) (http.ResponseWriter, func()) {
	writer, status := captureResponseStatus(w)
	return writer, func() {
		if !status.upstreamFailed() && !status.abandoned(ctx) {
			return
		}
		s.mooncakeEngineIDs.Remove(prefillPodHostPort)
		log.FromContext(ctx).V(logging.TRACE).Info("dropped cached mooncake engine map after failed response", "prefill", prefillPodHostPort)
	}
}

func (s *Server) prepareMooncakeKVParams(ctx context.Context, prefillPodHostPort string) (dpRank string, prefillKV, decodeKV map[string]any, err error) {
	bootstrapAddr := "http://" + net.JoinHostPort(routing.ExtractHost(prefillPodHostPort), strconv.Itoa(s.config.MooncakeBootstrapPort))
	engineMap, fromCache, err := s.getMooncakeEngineMap(ctx, prefillPodHostPort, bootstrapAddr)
	if err != nil {
		return "", nil, nil, err
	}
	// Use the prefill rank the EPP picked. Refresh once when a cached map lacks
	// an explicit rank, and fail if it is still absent. When no rank is set,
	// pick uniformly across the cached ranks to spread prefill load evenly.
	dpRank, _ = ctx.Value(prefillDPRankKey).(string)
	var engineID string
	if dpRank == "" {
		dpRank, engineID = pickMooncakeRank(engineMap)
	} else {
		var ok bool
		engineID, ok = engineMap[dpRank]
		if !ok && fromCache {
			refreshedMap, refreshed, refreshErr := s.refreshMooncakeEngineMap(ctx, prefillPodHostPort, bootstrapAddr)
			if refreshErr != nil {
				return "", nil, nil, refreshErr
			}
			if refreshed {
				engineID, ok = refreshedMap[dpRank]
			}
		}
		if !ok {
			return "", nil, nil, fmt.Errorf("mooncake prefill %s has no engine_id for dp_rank %q", prefillPodHostPort, dpRank)
		}
	}
	transferID := "xfer-" + newUUID()
	log.FromContext(ctx).V(logging.TRACE).Info("mooncake protocol info",
		"transfer_id", transferID,
		"bootstrap_addr", bootstrapAddr,
		"dp_rank", dpRank,
		"engine_id", engineID)

	prefillKV = map[string]any{
		reqcommon.FieldDoRemotePrefill: false,
		reqcommon.FieldDoRemoteDecode:  true,
		requestFieldTransferID:         transferID,
	}
	decodeKV = map[string]any{
		reqcommon.FieldDoRemotePrefill:  true,
		reqcommon.FieldDoRemoteDecode:   false,
		requestFieldTransferID:          transferID,
		requestFieldRemoteBootstrapAddr: bootstrapAddr,
		reqcommon.FieldRemoteEngineID:   engineID,
	}
	return dpRank, prefillKV, decodeKV, nil
}

// pickMooncakeRank returns a dp_rank chosen uniformly at random from engineMap
// and its engine_id. Ranging over a small Go map biases the first entry toward
// the slot following empty slots (with two entries, one comes first 7 times in
// 8), so picking the k-th yielded entry for a uniform k avoids skew without
// allocating.
func pickMooncakeRank(engineMap map[string]string) (string, string) {
	if len(engineMap) == 0 {
		return "", ""
	}
	target := rand.IntN(len(engineMap)) // #nosec G404 -- non-crypto use, load distribution across DP ranks
	i := 0
	for dpRank, engineID := range engineMap {
		if i == target {
			return dpRank, engineID
		}
		i++
	}
	return "", ""
}

// getMooncakeEngineMap returns the dp_rank -> engine_id mapping for the given
// prefill and reports whether the mapping came from the cache.
func (s *Server) getMooncakeEngineMap(ctx context.Context, prefillHostPort, bootstrapAddr string) (map[string]string, bool, error) {
	if m, ok := s.mooncakeEngineIDs.Get(prefillHostPort); ok {
		return m, true, nil
	}
	m, err := s.fetchMooncakeEngineMapCoalesced(ctx, prefillHostPort, bootstrapAddr, false)
	return m, false, err
}

// refreshMooncakeEngineMap re-queries the bootstrap server for a cached prefill
// whose map lacked an explicit rank. Concurrent refreshes coalesce per prefill
// host:port, and repeated misses within mooncakeRefreshCooldown skip querying.
func (s *Server) refreshMooncakeEngineMap(ctx context.Context, prefillHostPort, bootstrapAddr string) (map[string]string, bool, error) {
	if s.mooncakeRefreshOnCooldown(prefillHostPort) {
		return nil, false, nil
	}
	m, err := s.fetchMooncakeEngineMapCoalesced(ctx, prefillHostPort, bootstrapAddr, true)
	if err != nil {
		return nil, false, err
	}
	return m, true, nil
}

func (s *Server) mooncakeRefreshOnCooldown(prefillHostPort string) bool {
	if s.mooncakeRefreshAt == nil || s.mooncakeRefreshCooldown <= 0 {
		return false
	}
	last, ok := s.mooncakeRefreshAt.Get(prefillHostPort)
	return ok && time.Since(last) < s.mooncakeRefreshCooldown
}

// fetchMooncakeEngineMapCoalesced deduplicates concurrent bootstrap fetches per
// prefill host:port. It detaches cancellation from the initiating request so a
// cancelled caller does not abort a shared fetch while still returning on ctx.Done().
func (s *Server) fetchMooncakeEngineMapCoalesced(ctx context.Context, prefillHostPort, bootstrapAddr string, isRefresh bool) (map[string]string, error) {
	if s.mooncakeRefreshGroup == nil {
		if isRefresh && s.mooncakeRefreshAt != nil {
			defer func() {
				s.mooncakeRefreshAt.Add(prefillHostPort, time.Now())
			}()
		}
		return s.fetchMooncakeEngineMap(ctx, prefillHostPort, bootstrapAddr)
	}
	ch := s.mooncakeRefreshGroup.DoChan(prefillHostPort, func() (any, error) {
		if isRefresh && s.mooncakeRefreshOnCooldown(prefillHostPort) {
			if m, ok := s.mooncakeEngineIDs.Get(prefillHostPort); ok {
				return m, nil
			}
		}
		if isRefresh && s.mooncakeRefreshAt != nil {
			defer func() {
				s.mooncakeRefreshAt.Add(prefillHostPort, time.Now())
			}()
		}
		return s.fetchMooncakeEngineMap(context.WithoutCancel(ctx), prefillHostPort, bootstrapAddr)
	})
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case res := <-ch:
		if res.Err != nil {
			return nil, res.Err
		}
		return res.Val.(map[string]string), nil
	}
}

// fetchMooncakeEngineMap queries the bootstrap server for the dp_rank -> engine_id
// mapping and stores the refreshed map in the cache on success.
func (s *Server) fetchMooncakeEngineMap(ctx context.Context, prefillHostPort, bootstrapAddr string) (map[string]string, error) {
	ctx, cancel := context.WithTimeout(ctx, mooncakeBootstrapTimeout)
	defer cancel()

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, bootstrapAddr+"/query", nil)
	if err != nil {
		return nil, fmt.Errorf("failed to get mooncake bootstrap request: %w", err)
	}
	resp, err := mooncakeBootstrapClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("failed to query bootstrap endpoint: %w", err)
	}
	defer resp.Body.Close()

	if isHTTPError(resp.StatusCode) {
		return nil, fmt.Errorf("bootstrap endpoint returned status %d", resp.StatusCode)
	}

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("failed to read bootstrap response: %w", err)
	}

	// response format: {"0": {"engine_id": "...", ...}, "1": {...}}
	// key is dp_ranks; each rank has its own engine_id.
	var data map[string]map[string]any
	if err := json.Unmarshal(body, &data); err != nil {
		return nil, fmt.Errorf("failed to parse bootstrap response: %w", err)
	}

	engineMap := make(map[string]string, len(data))
	for dpRank, entry := range data {
		if id, ok := entry["engine_id"].(string); ok {
			engineMap[dpRank] = id
		}
	}
	if len(engineMap) == 0 {
		return nil, errors.New("engine_id not found in bootstrap response")
	}
	// add the full map into LRU
	s.mooncakeEngineIDs.Add(prefillHostPort, engineMap)
	return engineMap, nil
}

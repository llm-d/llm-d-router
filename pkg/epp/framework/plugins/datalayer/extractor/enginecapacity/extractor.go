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

// Package enginecapacity provides a datalayer plugin that stamps each endpoint
// with an EngineCapacity attribute carrying the request limits the serving
// engine was configured with.
//
// The limits are parsed from the pod's serving container command line
// (--max-num-seqs and the engine's queue cap) at Pod notification time and
// cached per pod. An engine whose command line sets neither yields no
// attribute, and consumers keep their configured capacity.
//
// vLLM applies --max-num-seqs to each data-parallel engine. An endpoint that
// carries every rank behind its port (RankByHeader unset) gets --max-num-seqs
// times the engines that port runs requests on; a rank endpoint gets
// --max-num-seqs.
package enginecapacity

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"sync"

	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkplugins "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins"
	attrenginecapacity "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/enginecapacity"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
)

var (
	_ fwkplugin.Plugin            = (*EngineCapacityExtractor)(nil)
	_ fwkplugin.ProducerPlugin    = (*EngineCapacityExtractor)(nil)
	_ fwkdl.Registrant            = (*EngineCapacityExtractor)(nil)
	_ fwkdl.EndpointExtractor     = (*endpointHandler)(nil)
	_ fwkdl.NotificationExtractor = (*podNotificationHandler)(nil)
)

// podGVK is the core/v1 Pod GVK watched by the pod notification handler.
var podGVK = schema.GroupVersionKind{Group: "", Version: "v1", Kind: "Pod"}

const (
	//#nosec G101 -- engine flag name, not a credential
	maxNumSeqsFlag = "--max-num-seqs"

	// maxNumQueuedReqsFlag is vLLM's cap on the waiting and running requests
	// of every engine behind one API server.
	maxNumQueuedReqsFlag = "--max-num-queued-reqs"
	// maxQueuedRequestsFlag is SGLang's cap on the waiting queue of one
	// data-parallel rank. A prefill or decode server ignores it.
	maxQueuedRequestsFlag = "--max-queued-requests"
	// disaggregationModeFlag makes an SGLang server a prefill or a decode
	// server. Its default, disaggregationModeNull, is unified serving.
	disaggregationModeFlag = "--disaggregation-mode"
	disaggregationModeNull = "null"
	// maxWaitingQueueLengthFlag is llm-d-inference-sim's cap on the waiting
	// queue of one data-parallel rank. Each rank serves on a port of its own.
	maxWaitingQueueLengthFlag = "--max-waiting-queue-length"

	// maxRunningRequestsFlag is SGLang's cap on concurrent running requests.
	// With attention data parallelism, SGLang divides it across attention-DP ranks.
	maxRunningRequestsFlag = "--max-running-requests"
	// enableDPAttentionFlag enables attention data parallelism in SGLang.
	enableDPAttentionFlag = "--enable-dp-attention"

	// maxBatchSizeFlag is trtllm-serve's cap on concurrent sequences in a batch.
	maxBatchSizeFlag = "--max-batch-size"
)

// Engine type names matching core-metrics-extractor's built-in engine labels.
const (
	engineVLLM         = "vllm"
	engineVLLMOmni     = "vllm-omni"
	engineSGLang       = "sglang"
	engineTRTLLMServe  = "trtllm-serve"
	engineTritonTRTLLM = "triton-tensorrt-llm"
	engineTriton       = "triton"
	engineAtom         = "atom"
	engineTokenSpeed   = "tokenspeed"
)

// vLLM data-parallel flags, each in its long and short form.
var (
	dataParallelSizeFlags      = []string{"--data-parallel-size", "-dp"}
	dataParallelSizeLocalFlags = []string{"--data-parallel-size-local", "-dpl"}
	dataParallelRankFlags      = []string{"--data-parallel-rank", "-dpn"}
	dataParallelStartRankFlags = []string{"--data-parallel-start-rank", "-dpr"}
	hybridLBFlags              = []string{"--data-parallel-hybrid-lb", "-dph"}
	externalLBFlags            = []string{"--data-parallel-external-lb", "-dpe"}
	multiPortExternalLBFlags   = []string{"--data-parallel-multi-port-external-lb", "-dpm"}
)

// SGLang data-parallel flags. A server runs one scheduler for each rank, and
// the ranks are the product of the two sizes.
var (
	sglangDPSizeFlags     = []string{"--dp-size", "--data-parallel-size"}
	sglangAttnDPSizeFlags = []string{"--attn-dp-size", "--attention-data-parallel-size"}
)

// podCapacity is the request capacity parsed from a pod's command line.
type podCapacity struct {
	// hasSeqs reports that the command line sets --max-num-seqs. Without it
	// engine and port are zero.
	hasSeqs bool
	// engine is the limit of one data-parallel engine: --max-num-seqs, or vLLM's
	// --max-num-queued-reqs when that is lower. Zero for an engine that rejects
	// every request.
	engine int64
	// port is engine times the engines behind one API server port, saturated
	// at math.MaxInt64.
	port int64
	// engineQueue and portQueue are the requests that can wait on one engine
	// and on the engines of the pod behind a single port. Nil when the command
	// line does not tell.
	engineQueue, portQueue *int64
	// rankPerPort reports that each of several endpoints on the pod carries one
	// rank's running capacity even when RankByHeader is false (for example,
	// SGLang serving one rank per port).
	rankPerPort bool
}

// forEndpoint returns the EngineCapacity of an endpoint of a pod that has
// podEndpoints of them. Each of several endpoints has the queue of one engine:
// the ranks share a port behind a header or, as with SGLang's Rust server, have
// a port each, which the command line does not show.
func (c podCapacity) forEndpoint(ep fwkdl.Endpoint, podEndpoints int) *attrenginecapacity.EngineCapacity {
	seqs, queue := c.port, c.portQueue
	if podEndpoints > 1 {
		queue = c.engineQueue
		if c.rankPerPort {
			seqs = c.engine
		}
	}
	if meta := ep.GetMetadata(); meta != nil && meta.RankByHeader {
		seqs, queue = c.engine, c.engineQueue
	}
	capacity := &attrenginecapacity.EngineCapacity{MaxQueuedRequests: queue}
	if c.hasSeqs {
		capacity.MaxNumSeqs = &seqs
	}
	return capacity
}

// EngineCapacityExtractor stamps each endpoint with an EngineCapacity attribute.
// It registers for both endpoint lifecycle events and Pod k8s notifications.
type EngineCapacityExtractor struct {
	typedName      fwkplugin.TypedName
	dk             fwkplugin.DataKey
	engineLabelKey string
	// slot pins the EngineCapacity value type at construction so a future change
	// to the declared type surfaces at the assignment boundary, not in
	// downstream readers.
	slot *fwkdl.Slot[*attrenginecapacity.EngineCapacity]

	// mu guards endpoints and capacities.
	mu sync.Mutex
	// endpoints maps pod identity to all live Endpoints for that pod.
	// Outer key: {Name, Namespace}; inner key: endpoint NamespacedName.
	// One pod may have N rank endpoints, each with a distinct inner key.
	endpoints map[types.NamespacedName]map[types.NamespacedName]fwkdl.Endpoint
	// capacities caches the limits parsed from each pod's command line
	// (ready pods only). Populated by Pod notifications; cleared on pod
	// delete. A pod whose command line sets no limit has no entry.
	capacities map[types.NamespacedName]podCapacity
}

type extractorParams struct {
	// EngineLabelKey is the Pod label key used to identify the engine type.
	// Defaults to llm-d.ai/engine-type.
	EngineLabelKey string `json:"engineLabelKey,omitempty"`
}

// Factory is the plugin factory for engine-capacity-extractor.
func Factory(name string, parameters *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	if name == "" {
		name = attrenginecapacity.EngineCapacityExtractorType
	}
	var params extractorParams
	if parameters != nil {
		if err := parameters.Decode(&params); err != nil {
			return nil, fmt.Errorf("failed to unmarshal engine-capacity-extractor config: %w", err)
		}
	}
	engineLabelKey := params.EngineLabelKey
	if engineLabelKey == "" {
		engineLabelKey = fwkplugins.EngineTypeLabelKey
	}
	return &EngineCapacityExtractor{
		typedName:      fwkplugin.TypedName{Type: attrenginecapacity.EngineCapacityExtractorType, Name: name},
		dk:             attrenginecapacity.EngineCapacityAttributeKey.WithNonEmptyProducerName(name),
		engineLabelKey: engineLabelKey,
		slot:           fwkdl.NewSlot[*attrenginecapacity.EngineCapacity](attrenginecapacity.EngineCapacityAttributeKey.WithNonEmptyProducerName(name)),
		endpoints:      make(map[types.NamespacedName]map[types.NamespacedName]fwkdl.Endpoint),
		capacities:     make(map[types.NamespacedName]podCapacity),
	}, nil
}

// TypedName returns the plugin type and name.
func (e *EngineCapacityExtractor) TypedName() fwkplugin.TypedName {
	return e.typedName
}

// Produces declares the EngineCapacity attribute both of this extractor's
// handlers publish.
func (e *EngineCapacityExtractor) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{e.dk: attrenginecapacity.EngineCapacity{}}
}

// RegisterDependencies wires this extractor to both an endpoint source and a Pod
// notification source. Both sources are auto-created if absent from user config.
func (e *EngineCapacityExtractor) RegisterDependencies(r fwkdl.Registrar) error {
	if err := r.Register(fwkdl.PendingRegistration{
		Owner:      e.typedName,
		SourceType: sourcenotifications.EndpointNotificationSourceType,
		Extractor:  &endpointHandler{ext: e},
		DefaultSource: sourcenotifications.NewEndpointDataSource(
			sourcenotifications.EndpointNotificationSourceType,
			sourcenotifications.EndpointNotificationSourceType,
		),
	}); err != nil {
		return err
	}
	return r.Register(fwkdl.PendingRegistration{
		Owner:      e.typedName,
		SourceType: sourcenotifications.NotificationSourceType,
		Extractor:  &podNotificationHandler{ext: e},
		DefaultSource: sourcenotifications.NewK8sNotificationSource(
			sourcenotifications.NotificationSourceType,
			e.typedName.Name+"/pod",
			podGVK,
		),
	})
}

// stampLocked writes the pod's cached capacity to its endpoints. The caller
// holds mu.
func (e *EngineCapacityExtractor) stampLocked(pod types.NamespacedName) {
	capacity, ok := e.capacities[pod]
	if !ok {
		return
	}
	endpoints := e.endpoints[pod]
	for _, ep := range endpoints {
		e.slot.Put(ep.GetAttributes(), capacity.forEndpoint(ep, len(endpoints)))
	}
}

// podKey returns the pod identity key from endpoint metadata.
// One pod may produce multiple endpoints (one per rank), all sharing the same key.
func podKey(meta *fwkdl.EndpointMetadata) types.NamespacedName {
	return types.NamespacedName{Name: meta.Name, Namespace: meta.ID.Namespace}
}

// endpointHandler handles endpoint lifecycle events, stamping the cached
// engine capacity of the endpoint's pod onto the pod's endpoints: a new
// endpoint can change the capacity of the ones before it.
type endpointHandler struct {
	ext *EngineCapacityExtractor
}

func (h *endpointHandler) TypedName() fwkplugin.TypedName {
	tn := h.ext.typedName
	tn.Name += "/endpoint"
	return tn
}

func (h *endpointHandler) Extract(_ context.Context, event fwkdl.EndpointEvent) error {
	meta := event.Endpoint.GetMetadata()
	if meta == nil {
		return nil
	}

	key := podKey(meta)
	epKey := meta.GetID()

	h.ext.mu.Lock()
	defer h.ext.mu.Unlock()

	if event.Type == fwkdl.EventDelete {
		eps := h.ext.endpoints[key]
		delete(eps, epKey)
		if len(eps) == 0 {
			delete(h.ext.endpoints, key)
		} else if len(eps) == 1 && meta.RankByHeader {
			// Without the last of the other header-routed endpoints, the one left
			// fronts all ranks on the port.
			h.ext.stampLocked(key)
		}
		return nil
	}

	if h.ext.endpoints[key] == nil {
		h.ext.endpoints[key] = make(map[types.NamespacedName]fwkdl.Endpoint)
	}
	h.ext.endpoints[key][epKey] = event.Endpoint
	h.ext.stampLocked(key)
	return nil
}

// podNotificationHandler handles Pod k8s notification events: it parses the
// serving container's command line, caches the parsed limits for ready pods,
// and stamps all current endpoints of the pod. The cache entry is evicted when
// the pod is deleted or becomes not-ready.
type podNotificationHandler struct {
	ext *EngineCapacityExtractor
}

func (h *podNotificationHandler) TypedName() fwkplugin.TypedName {
	tn := h.ext.typedName
	tn.Name += "/pod"
	return tn
}

func (h *podNotificationHandler) GVK() schema.GroupVersionKind {
	return podGVK
}

func (h *podNotificationHandler) Extract(ctx context.Context, event fwkdl.NotificationEvent) error {
	obj := event.Object
	key := types.NamespacedName{Name: obj.GetName(), Namespace: obj.GetNamespace()}

	if event.Type == fwkdl.EventDelete || !isPodReady(obj) {
		h.ext.mu.Lock()
		delete(h.ext.capacities, key)
		h.ext.mu.Unlock()
		return nil
	}

	capacity, ok := parsePodEngineCapacityWithLabel(ctx, obj, h.ext.engineLabelKey)
	if !ok {
		h.ext.mu.Lock()
		if _, had := h.ext.capacities[key]; had {
			delete(h.ext.capacities, key)
			for _, ep := range h.ext.endpoints[key] {
				h.ext.slot.Put(ep.GetAttributes(), &attrenginecapacity.EngineCapacity{})
			}
		}
		h.ext.mu.Unlock()
		return nil
	}

	// Stamping under the lock orders this write against the endpoint handler's,
	// which runs after a metadata update (rank endpoint or not) and so stamps
	// last with the endpoint's current metadata.
	h.ext.mu.Lock()
	defer h.ext.mu.Unlock()
	h.ext.capacities[key] = capacity
	h.ext.stampLocked(key)
	return nil
}

// parsePodEngineCapacity extracts the engine's request limits using the
// default engine-type label key.
func parsePodEngineCapacity(obj *unstructured.Unstructured) (podCapacity, bool) {
	return parsePodEngineCapacityWithLabel(context.Background(), obj, fwkplugins.EngineTypeLabelKey)
}

// parsePodEngineCapacityWithLabel extracts the engine's request limits and
// data-parallel layout from the pod's containers, then applies any explicit Pod
// annotation overrides. The first container whose command line sets a limit
// supplies the CLI-derived values. Reports false when neither container flags
// nor Pod annotations set a limit.
func parsePodEngineCapacityWithLabel(ctx context.Context, obj *unstructured.Unstructured, engineLabelKey string) (podCapacity, bool) {
	engineType := strings.ToLower(strings.TrimSpace(obj.GetLabels()[engineLabelKey]))
	var capacity podCapacity
	containers, _, _ := unstructured.NestedSlice(obj.Object, "spec", "containers")
	for _, c := range containers {
		container, ok := c.(map[string]any)
		if !ok {
			continue
		}
		var tokens []string
		for _, field := range []string{"command", "args"} {
			raw, _, _ := unstructured.NestedStringSlice(container, field)
			for _, entry := range raw {
				for _, token := range strings.Fields(entry) {
					tokens = append(tokens, normalizeFlagName(token))
				}
			}
		}
		if parsed := parseContainerCapacity(tokens, engineType); parsed != (podCapacity{}) {
			capacity = parsed
			break
		}
	}
	pod := types.NamespacedName{Name: obj.GetName(), Namespace: obj.GetNamespace()}
	capacity = applyPodAnnotations(ctx, pod, capacity, obj.GetAnnotations())
	if capacity == (podCapacity{}) {
		return podCapacity{}, false
	}
	return capacity, true
}

// applyPodAnnotations overlays explicit Pod annotation overrides onto the
// CLI-derived capacity. Each annotation is applied independently.
func applyPodAnnotations(ctx context.Context, pod types.NamespacedName, capacity podCapacity, annotations map[string]string) podCapacity {
	if seqs := parseNonNegativeAnnotation(ctx, pod, annotations, attrenginecapacity.MaxNumSeqsAnnotation); seqs != nil {
		capacity.hasSeqs = true
		capacity.engine = *seqs
		capacity.port = *seqs
	}
	if queue := parseNonNegativeAnnotation(ctx, pod, annotations, attrenginecapacity.MaxQueuedRequestsAnnotation); queue != nil {
		capacity.engineQueue = queue
		capacity.portQueue = queue
	}
	return capacity
}

func parseNonNegativeAnnotation(ctx context.Context, pod types.NamespacedName, annotations map[string]string, key string) *int64 {
	raw, ok := annotations[key]
	if !ok {
		return nil
	}
	parsed, err := strconv.ParseInt(strings.TrimSpace(raw), 10, 64)
	if err != nil || parsed < 0 {
		log.FromContext(ctx).Info("Ignoring invalid engine capacity annotation",
			"pod", pod, "annotation", key, "value", raw)
		return nil
	}
	return &parsed
}

// parseContainerCapacity extracts request limits from a single container's
// normalized command-line tokens, dispatched by engineType.
func parseContainerCapacity(tokens []string, engineType string) podCapacity {
	switch engineType {
	case engineVLLM, engineVLLMOmni, engineAtom:
		return parseVLLMCapacity(tokens)
	case engineSGLang:
		return parseSGLangCapacity(tokens)
	case engineTRTLLMServe:
		return parseTRTLLMServeCapacity(tokens)
	case engineTokenSpeed:
		return parseTokenSpeedCapacity(tokens)
	case engineTritonTRTLLM, engineTriton:
		// Triton configures capacity via model repository config.pbtxt rather
		// than container CLI flags; operators supply limits via Pod annotations.
		return podCapacity{}
	default:
		if engineType != "" {
			return podCapacity{}
		}
		return parseFallbackCapacity(tokens)
	}
}

func parseVLLMCapacity(tokens []string) podCapacity {
	var capacity podCapacity
	if maxNumSeqs := parseMaxNumSeqs(tokens); maxNumSeqs != nil {
		capacity.hasSeqs = true
		capacity.engine = *maxNumSeqs
		capacity.port = saturatingMul(*maxNumSeqs, portEngines(tokens))
		// vLLM's cap counts the running requests too, so no more than the cap ever run.
		// A cap of 0 rejects every request.
		if inFlight := lastNonNegativeInt(tokens, maxNumQueuedReqsFlag); inFlight != nil {
			capacity.engine = min(capacity.engine, *inFlight)
			capacity.port = min(capacity.port, *inFlight)
		}
	}
	if inFlight := lastNonNegativeInt(tokens, maxNumQueuedReqsFlag); inFlight != nil && (capacity.port > 0 || *inFlight == 0) {
		waiting := max(0, *inFlight-capacity.port)
		capacity.engineQueue = &waiting
		capacity.portQueue = &waiting
	}
	if capacity.engineQueue == nil {
		if queued := lastNonNegativeInt(tokens, maxWaitingQueueLengthFlag); queued != nil {
			capacity.engineQueue = queued
			capacity.portQueue = queued
		}
	}
	return capacity
}

func parseSGLangCapacity(tokens []string) podCapacity {
	var capacity podCapacity
	ranks := sglangRanks(tokens)
	if maxRunning := lastPositiveInt(tokens, maxRunningRequestsFlag); maxRunning != nil {
		capacity.hasSeqs = true
		capacity.rankPerPort = true
		perRank := max(1, *maxRunning/sglangAttentionDPDivisor(tokens))
		capacity.engine = perRank
		capacity.port = saturatingMul(perRank, ranks)
	}
	mode := lastValue(tokens, disaggregationModeFlag)
	unified := mode == "" || mode == disaggregationModeNull
	if queued := lastNonNegativeInt(tokens, maxQueuedRequestsFlag); queued != nil && unified {
		total := saturatingMul(*queued, ranks)
		capacity.engineQueue = queued
		capacity.portQueue = &total
	}
	return capacity
}

func parseTokenSpeedCapacity(tokens []string) podCapacity {
	var capacity podCapacity
	if maxNumSeqs := parseMaxNumSeqs(tokens); maxNumSeqs != nil {
		capacity.hasSeqs = true
		capacity.port = *maxNumSeqs
		dpSize := int64(1)
		if dp := lastPositiveInt(tokens, dataParallelSizeFlags...); dp != nil {
			dpSize = *dp
		}
		capacity.engine = max(1, *maxNumSeqs/dpSize)
	}
	return capacity
}

func parseTRTLLMServeCapacity(tokens []string) podCapacity {
	var capacity podCapacity
	if maxBatch := lastPositiveInt(tokens, maxBatchSizeFlag); maxBatch != nil {
		capacity.hasSeqs = true
		capacity.engine = *maxBatch
		capacity.port = *maxBatch
	}
	return capacity
}

func parseFallbackCapacity(tokens []string) podCapacity {
	if capacity := parseVLLMCapacity(tokens); capacity != (podCapacity{}) {
		return capacity
	}
	if capacity := parseSGLangCapacity(tokens); capacity != (podCapacity{}) {
		return capacity
	}
	if capacity := parseTRTLLMServeCapacity(tokens); capacity != (podCapacity{}) {
		return capacity
	}
	return podCapacity{}
}

// sglangAttentionDPDivisor returns the number of attention data-parallel ranks
// that split SGLang's --max-running-requests.
func sglangAttentionDPDivisor(tokens []string) int64 {
	if attnDP := lastPositiveInt(tokens, sglangAttnDPSizeFlags...); attnDP != nil && *attnDP > 1 {
		return *attnDP
	}
	if lastBool(tokens, enableDPAttentionFlag) {
		if dp := lastPositiveInt(tokens, sglangDPSizeFlags...); dp != nil {
			return *dp
		}
	}
	return 1
}

// sglangRanks returns the number of data-parallel ranks of an SGLang server,
// each with a scheduler and waiting queue of its own.
func sglangRanks(tokens []string) int64 {
	ranks := int64(1)
	for _, flags := range [][]string{sglangDPSizeFlags, sglangAttnDPSizeFlags} {
		if size := lastPositiveInt(tokens, flags...); size != nil {
			ranks = saturatingMul(ranks, *size)
		}
	}
	return ranks
}

// saturatingMul multiplies a, which is not negative, by a positive b, saturated
// at math.MaxInt64.
func saturatingMul(a, b int64) int64 {
	if a > math.MaxInt64/b {
		return math.MaxInt64
	}
	return a * b
}

// normalizeFlagName rewrites underscores in the name of a "--" flag to dashes,
// as vLLM's argument parser does, so "--max_num_seqs=64" reads as
// "--max-num-seqs=64". Values and single-dash flags are unchanged.
func normalizeFlagName(token string) string {
	if !strings.HasPrefix(token, "--") {
		return token
	}
	name, value, hasValue := strings.Cut(token, "=")
	name = strings.ReplaceAll(name, "_", "-")
	if !hasValue {
		return name
	}
	return name + "=" + value
}

// parseMaxNumSeqs scans a command line for --max-num-seqs.
func parseMaxNumSeqs(tokens []string) *int64 {
	return lastPositiveInt(tokens, maxNumSeqsFlag)
}

// portEngines returns the number of data-parallel engines that one API server
// port of a vllm serve command line runs requests on, resolving the flags as
// vllm serve does: one engine in external load-balancing mode, the local
// engines in hybrid mode, and every engine of the data-parallel group in
// internal mode. Hybrid mode without --data-parallel-size-local returns one.
func portEngines(tokens []string) int64 {
	size := lastPositiveInt(tokens, dataParallelSizeFlags...)
	if size == nil || *size == 1 {
		return 1
	}
	if hasFlag(tokens, dataParallelRankFlags...) ||
		lastBool(tokens, externalLBFlags...) || lastBool(tokens, multiPortExternalLBFlags...) {
		return 1
	}
	local := lastPositiveInt(tokens, dataParallelSizeLocalFlags...)
	hybrid := lastBool(tokens, hybridLBFlags...) || (local != nil && hasFlag(tokens, dataParallelStartRankFlags...))
	switch {
	case !hybrid:
		return *size
	case local == nil:
		return 1
	default:
		return min(*local, *size)
	}
}

// lastPositiveInt returns the last value of the flags named that is a strictly
// positive integer.
func lastPositiveInt(tokens []string, names ...string) *int64 {
	return lastInt(tokens, 1, names...)
}

// lastNonNegativeInt returns the last value of the flags named that is an
// integer of 0 or more, for a cap that an engine accepts as 0.
func lastNonNegativeInt(tokens []string, names ...string) *int64 {
	return lastInt(tokens, 0, names...)
}

// lastInt returns the last value of the flags named that is an integer of at
// least minimum; any other value is ignored. A later occurrence overrides an
// earlier one, matching engine flag parsing.
func lastInt(tokens []string, minimum int64, names ...string) *int64 {
	var last *int64
	for _, value := range flagValues(tokens, names...) {
		if parsed, err := strconv.ParseInt(value, 10, 64); err == nil && parsed >= minimum {
			last = &parsed
		}
	}
	return last
}

// lastValue returns the last value of the flag named, or an empty string when
// the command line does not set it.
func lastValue(tokens []string, name string) string {
	values := flagValues(tokens, name)
	if len(values) == 0 {
		return ""
	}
	return values[len(values)-1]
}

// hasFlag reports whether the command line sets any of the flags named.
func hasFlag(tokens []string, names ...string) bool {
	return slices.ContainsFunc(tokens, func(token string) bool {
		flag, _, _ := strings.Cut(token, "=")
		return slices.Contains(names, flag)
	})
}

// lastBool reports the value of a boolean flag given by its long and short
// names: true after a set, false after "--no-" plus the long name, with a later
// occurrence overriding an earlier one.
func lastBool(tokens []string, names ...string) bool {
	negated := "--no-" + strings.TrimPrefix(names[0], "--")
	value := false
	for _, token := range tokens {
		switch {
		case slices.Contains(names, token):
			value = true
		case token == negated:
			value = false
		}
	}
	return value
}

// flagValues returns the value of each occurrence of the flags named, in both
// the "--flag value" and the "--flag=value" form. A missing value is an empty
// string.
func flagValues(tokens []string, names ...string) []string {
	var values []string
	for i, token := range tokens {
		flag, value, hasInline := strings.Cut(token, "=")
		if !slices.Contains(names, flag) {
			continue
		}
		if !hasInline {
			value = nextToken(tokens, i)
		}
		values = append(values, value)
	}
	return values
}

// nextToken returns the token following index i when one exists and is not
// itself a flag, otherwise the empty string.
func nextToken(tokens []string, i int) string {
	if i+1 >= len(tokens) || strings.HasPrefix(tokens[i+1], "-") {
		return ""
	}
	return tokens[i+1]
}

// isPodReady returns true if the pod's Ready condition is True.
func isPodReady(obj *unstructured.Unstructured) bool {
	conditions, _, _ := unstructured.NestedSlice(obj.Object, "status", "conditions")
	for _, c := range conditions {
		cond, ok := c.(map[string]any)
		if !ok {
			continue
		}
		t, _, _ := unstructured.NestedString(cond, "type")
		if t != "Ready" {
			continue
		}
		s, _, _ := unstructured.NestedString(cond, "status")
		return s == "True"
	}
	return false
}

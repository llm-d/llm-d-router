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
// The limits are parsed from the command lines of the pod's containers
// (--max-num-seqs and the engine's queue cap) at Pod notification time and
// cached per pod. An endpoint gets those of the engine behind its port. A pod
// whose command lines set neither yields no attribute, and consumers keep their
// configured capacity.
//
// vLLM applies --max-num-seqs to each data-parallel engine. An endpoint that
// carries every rank behind its port (RankByHeader unset) gets --max-num-seqs
// times the engines that port runs requests on; a rank endpoint gets
// --max-num-seqs.
package enginecapacity

import (
	"context"
	"encoding/json"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"
	"sync"

	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrenginecapacity "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/enginecapacity"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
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

	// portFlag is the port that a container listens on.
	portFlag = "--port"

	// rustServerEnv switches SGLang to its Rust server, where each data-parallel
	// rank listens on a port of its own.
	rustServerEnv = "SGLANG_RUST_SERVER"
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

// podEngines is what the command lines and ports of a pod's containers say
// about its engines.
type podEngines struct {
	// engines are the containers whose command line sets a limit.
	engines []engineContainer
	// sidecars maps the port of an llm-d sidecar to the ports of the engine
	// behind it. The one of the data-parallel rank comes first.
	sidecars map[string][]string
	// otherPorts are the ports of the containers that set no limit.
	otherPorts []string
}

// engineContainer is a container that sets a limit, and its ports as far as the
// pod spec tells them.
type engineContainer struct {
	ports    []string
	capacity podCapacity
}

// onPort returns the index of the engine that listens on the port or has an
// llm-d sidecar there, or -1. A container without limits that listens on the
// target ends the search.
func (p podEngines) onPort(port string) int {
	targets, ok := p.sidecars[port]
	if !ok {
		targets = []string{port}
	}
	for _, target := range targets {
		if i := slices.IndexFunc(p.engines, func(e engineContainer) bool { return slices.Contains(e.ports, target) }); i >= 0 {
			return i
		}
		if slices.Contains(p.otherPorts, target) {
			return -1
		}
	}
	return -1
}

// assign writes the index of the engine behind each port to assigned, or -1
// when the pod spec does not tell. A pod with one engine needs no port: the
// engine is behind every port, as with one port for each rank or a proxy of
// another kind in front. There are two exceptions. An llm-d sidecar whose target
// is not a port of the engine leads to another container. A second container can
// be an engine without limits, so its port gets none when the engine is reached
// on its own port.
func (p podEngines) assign(ports []string, assigned []int) {
	reached := false
	for i, port := range ports {
		assigned[i] = p.onPort(port)
		reached = reached || assigned[i] >= 0
	}
	if len(p.engines) != 1 {
		return
	}
	for i, port := range ports {
		if assigned[i] >= 0 {
			continue
		}
		if targets, ok := p.sidecars[port]; ok {
			// The engine can be the target when nothing tells its port.
			if len(p.engines[0].ports) == 0 && !slices.ContainsFunc(targets, func(target string) bool { return slices.Contains(p.otherPorts, target) }) {
				assigned[i] = 0
			}
			continue
		}
		if !reached || !slices.Contains(p.otherPorts, port) {
			assigned[i] = 0
		}
	}
}

// podCapacity is the request capacity parsed from the command line of an
// engine container.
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
	// and on the engines of the container behind a single port. Nil when the command
	// line does not tell.
	engineQueue, portQueue *int64
}

// forEndpoint returns the EngineCapacity of an endpoint of a container that has
// endpoints of them. Each of several endpoints has the queue of one engine:
// the ranks share a port behind a header, or have a port each.
func (c podCapacity) forEndpoint(ep fwkdl.Endpoint, endpoints int) *attrenginecapacity.EngineCapacity {
	seqs, queue := c.port, c.portQueue
	if endpoints > 1 {
		queue = c.engineQueue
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
	typedName fwkplugin.TypedName
	dk        fwkplugin.DataKey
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
	// capacities caches the limits parsed from each pod's command lines
	// (ready pods only). Populated by Pod notifications; cleared on pod
	// delete. A pod whose command lines set no limit has no entry.
	capacities map[types.NamespacedName]podEngines
}

// Factory is the plugin factory for engine-capacity-extractor.
func Factory(name string, parameters *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	if name == "" {
		name = attrenginecapacity.EngineCapacityExtractorType
	}
	return &EngineCapacityExtractor{
		typedName:  fwkplugin.TypedName{Type: attrenginecapacity.EngineCapacityExtractorType, Name: name},
		dk:         attrenginecapacity.EngineCapacityAttributeKey.WithNonEmptyProducerName(name),
		slot:       fwkdl.NewSlot[*attrenginecapacity.EngineCapacity](attrenginecapacity.EngineCapacityAttributeKey.WithNonEmptyProducerName(name)),
		endpoints:  make(map[types.NamespacedName]map[types.NamespacedName]fwkdl.Endpoint),
		capacities: make(map[types.NamespacedName]podEngines),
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

// stampLocked writes the cached capacity of the pod's engines to their
// endpoints. An endpoint whose engine is unknown gets a capacity without
// limits, since it can carry limits from before the pod's next endpoint came.
// The caller holds mu.
func (e *EngineCapacityExtractor) stampLocked(pod types.NamespacedName) {
	engines, ok := e.capacities[pod]
	if !ok || len(e.endpoints[pod]) == 0 {
		return
	}
	endpoints := slices.Collect(maps.Values(e.endpoints[pod]))
	ports := make([]string, len(endpoints))
	for i, ep := range endpoints {
		if meta := ep.GetMetadata(); meta != nil {
			ports[i] = meta.Port
		}
	}
	assigned := make([]int, len(endpoints))
	engines.assign(ports, assigned)
	perEngine := make([]int, len(engines.engines))
	for _, engine := range assigned {
		if engine >= 0 {
			perEngine[engine]++
		}
	}
	for i, ep := range endpoints {
		var capacity *attrenginecapacity.EngineCapacity
		if engine := assigned[i]; engine >= 0 {
			capacity = engines.engines[engine].capacity.forEndpoint(ep, perEngine[engine])
		} else {
			capacity = &attrenginecapacity.EngineCapacity{}
		}
		e.slot.Put(ep.GetAttributes(), capacity)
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
		} else if meta.RankByHeader {
			// Without the last of the other header-routed endpoints of its container,
			// the one left fronts all ranks on the port.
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
// containers' command lines and ports, caches the parsed limits for ready pods,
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

func (h *podNotificationHandler) Extract(_ context.Context, event fwkdl.NotificationEvent) error {
	obj := event.Object
	key := types.NamespacedName{Name: obj.GetName(), Namespace: obj.GetNamespace()}

	if event.Type == fwkdl.EventDelete || !isPodReady(obj) {
		h.ext.mu.Lock()
		delete(h.ext.capacities, key)
		h.ext.mu.Unlock()
		return nil
	}

	engines := parsePodEngines(obj)
	if len(engines.engines) == 0 {
		return nil
	}

	// Stamping under the lock orders this write against the endpoint handler's,
	// which runs after a metadata update (rank endpoint or not) and so stamps
	// last with the endpoint's current metadata.
	h.ext.mu.Lock()
	defer h.ext.mu.Unlock()
	h.ext.capacities[key] = engines
	h.ext.stampLocked(key)
	return nil
}

// parsePodEngines reads the command line and the ports of the pod's containers.
func parsePodEngines(obj *unstructured.Unstructured) podEngines {
	var pod podEngines
	containers := nestedSlice(obj.Object, "spec", "containers")
	initContainers := nestedSlice(obj.Object, "spec", "initContainers")
	for i, c := range slices.Concat(containers, initContainers) {
		container, ok := c.(map[string]any)
		// A sidecar is an init container that restarts. The others end before the
		// pod is ready.
		if !ok || i >= len(containers) && container["restartPolicy"] != "Always" {
			continue
		}
		tokens := commandLine(container)
		ports := containerPorts(container, tokens)
		if capacity := parseCapacity(tokens); capacity != (podCapacity{}) {
			if capacity.portQueue != capacity.engineQueue && hasRustServer(container) {
				capacity.portQueue = capacity.engineQueue
			}
			pod.engines = append(pod.engines, engineContainer{ports: ports, capacity: capacity})
			continue
		}
		pod.otherPorts = append(pod.otherPorts, ports...)
		if target := lastValue(tokens, "--"+constants.ModelServerPortFlag); target != "" {
			if pod.sidecars == nil {
				pod.sidecars = make(map[string][]string, len(ports))
			}
			for _, port := range ports {
				pod.sidecars[port] = []string{target}
			}
			addSidecarRanks(pod.sidecars, tokens, target)
		}
	}
	return pod
}

// addSidecarRanks adds the ports that a sidecar listens on, one for each
// data-parallel rank. They count up from --port or its default, and the sidecar
// forwards each to the same rank counted up from --model-server-port.
func addSidecarRanks(sidecars map[string][]string, tokens []string, target string) {
	ranks := 1
	if size := lastPositiveInt(tokens, "--"+constants.DataParallelSizeFlag); size != nil {
		ranks = fwkdl.MaxDataParallelSizeLocal
		if *size >= 1 && *size < int64(ranks) {
			ranks = int(*size)
		}
	}
	listen := lastValue(tokens, "--"+constants.PortFlag)
	if listen == "" {
		listen = constants.DefaultPort
	}
	first, err := strconv.Atoi(listen)
	if err != nil {
		return
	}
	engine, err := strconv.Atoi(target)
	if err != nil {
		return
	}
	for rank := range ranks {
		sidecars[strconv.Itoa(first+rank)] = []string{strconv.Itoa(engine + rank), target}
	}
}

// nestedSlice returns the slice at the path, or nil. It is not a copy, so the
// caller must not change it.
func nestedSlice(obj map[string]any, fields ...string) []any {
	raw, _, err := unstructured.NestedFieldNoCopy(obj, fields...)
	if err != nil {
		return nil
	}
	list, _ := raw.([]any)
	return list
}

// commandLine returns the tokens of a container's command and args.
func commandLine(container map[string]any) []string {
	var tokens []string
	for _, field := range []string{"command", "args"} {
		raw, _, _ := unstructured.NestedStringSlice(container, field)
		for _, entry := range raw {
			for _, token := range strings.Fields(entry) {
				tokens = append(tokens, normalizeFlagName(token))
			}
		}
	}
	return tokens
}

// hasRustServer reports whether the container's env turns SGLang's Rust server
// on, with the values that SGLang accepts.
func hasRustServer(container map[string]any) bool {
	on := false
	for _, e := range nestedSlice(container, "env") {
		if entry, ok := e.(map[string]any); ok && entry["name"] == rustServerEnv {
			value, _ := entry["value"].(string)
			on = slices.Contains([]string{"true", "1", "yes", "y", "on"}, strings.ToLower(value))
		}
	}
	return on
}

// containerPorts returns the ports that a container declares and the one on its
// command line.
func containerPorts(container map[string]any, tokens []string) []string {
	var ports []string
	for _, d := range nestedSlice(container, "ports") {
		if entry, ok := d.(map[string]any); ok {
			if port, ok, _ := unstructured.NestedInt64(entry, "containerPort"); ok {
				ports = append(ports, strconv.FormatInt(port, 10))
			}
		}
	}
	if port := lastValue(tokens, portFlag); port != "" && !slices.Contains(ports, port) {
		ports = append(ports, port)
	}
	return ports
}

// parseCapacity extracts the engine's request limits and data-parallel layout
// from a command line. The result is zero when it sets no limit.
func parseCapacity(tokens []string) podCapacity {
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
	capacity.engineQueue, capacity.portQueue = parseQueueCap(tokens, capacity.port)
	return capacity
}

// parseQueueCap returns the requests that can wait on one engine and on the
// engines behind one API server port before the server rejects the next one,
// or nil when the command line does not tell. portSeqs is the --max-num-seqs
// total of the port, or zero when unknown.
func parseQueueCap(tokens []string, portSeqs int64) (engine, port *int64) {
	mode := lastValue(tokens, disaggregationModeFlag)
	unified := mode == "" || mode == disaggregationModeNull
	if queued := lastNonNegativeInt(tokens, maxQueuedRequestsFlag); queued != nil && unified {
		total := saturatingMul(*queued, sglangRanks(tokens))
		return queued, &total
	}
	if queued := lastNonNegativeInt(tokens, maxWaitingQueueLengthFlag); queued != nil {
		return queued, queued
	}
	// The engines share vLLM's cap, so it bounds the queue of each and of all.
	// A cap of 0 leaves no room for a waiting request, whatever --max-num-seqs.
	if inFlight := lastNonNegativeInt(tokens, maxNumQueuedReqsFlag); inFlight != nil && (portSeqs > 0 || *inFlight == 0) {
		waiting := max(0, *inFlight-portSeqs)
		return &waiting, &waiting
	}
	return nil, nil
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
	for _, c := range nestedSlice(obj.Object, "status", "conditions") {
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

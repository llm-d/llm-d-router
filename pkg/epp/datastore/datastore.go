/*
Copyright 2025 The Kubernetes Authors.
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

package datastore

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"math"
	"net"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/log"

	apixv1 "github.com/llm-d/llm-d-router/apix/v1"
	"github.com/llm-d/llm-d-router/apix/v1alpha2"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	podutil "github.com/llm-d/llm-d-router/pkg/epp/util/pod"
)

var (
	errPoolNotSynced = errors.New("InferencePool is not initialized in data store")
	// errRegistrationDropped reports an endpoint that could not be tracked: its collector is
	// still registered from an earlier registration (an upsert overlapping an in-flight delete)
	// or failed to start. Callers match it with errors.Is to decide whether to retry.
	errRegistrationDropped = errors.New("endpoint registration dropped: collector already registered or failed to start")
	AllPodsPredicate       = func(_ fwkdl.Endpoint) bool { return true }
)

const (
	// activePortsAnnotation is used to specify which ports on a pod should be considered
	// as active for inference traffic. The value should be a comma-separated list of port numbers.
	// Example: "8000,8001,8002"
	activePortsAnnotation = "llm-d.ai/active-ports"
)

// The datastore is a local cache of relevant data for the given InferencePool (currently all pulled from k8s-api)
type Datastore interface {
	// InferencePool operations
	// PoolSet sets the given pool in datastore. If the given pool has different label selector than the previous pool
	// that was stored, the function triggers a resync of the pods to keep the datastore updated. If the given pool
	// is nil, this call triggers the datastore.Clear() function.
	PoolSet(ctx context.Context, reader client.Reader, endpointPool *datalayer.EndpointPool) error
	PoolGet() (*datalayer.EndpointPool, error)
	PoolHasSynced() bool
	PoolLabelsMatch(podLabels map[string]string) bool
	WithEndpointPool(pool *datalayer.EndpointPool) Datastore
	// WithDataParallelStartRankLabel names the pod label holding the pod's index in a
	// data-parallel group that spans pods. A rank endpoint's RankIndex is
	// index*ranksPerPort + localRank. Empty means every pod starts at rank 0.
	WithDataParallelStartRankLabel(label string) Datastore

	// InferenceObjective operations
	ObjectiveSet(infObjective *apixv1.InferenceObjective)
	// ObjectiveGet and ObjectiveGetAll return the stored objectives, which are
	// shared with concurrent readers and must not be modified.
	ObjectiveGet(objectiveName string) *apixv1.InferenceObjective
	ObjectiveDelete(namespacedName types.NamespacedName)
	ObjectiveGetAll() []*apixv1.InferenceObjective

	// InferenceModelRewrite operations
	ModelRewriteSet(infModelRewrite *v1alpha2.InferenceModelRewrite)
	ModelRewriteDelete(namespacedName types.NamespacedName)
	// ModelRewriteGet returns the highest-precedence rewrite rule for a given
	// model name (prioritizing exact matches over generic wildcard rules) and
	// the name of the InferenceModelRewrite object.
	ModelRewriteGet(modelName string) (*v1alpha2.InferenceModelRewriteRule, string)
	ModelRewriteGetAll() []*v1alpha2.InferenceModelRewrite

	// PodList lists pods matching the given predicate.
	PodList(predicate func(fwkdl.Endpoint) bool) []fwkdl.Endpoint
	// PodUpdateOrAddIfNotExist stores or updates the endpoints for the given pod. It returns an
	// error when an endpoint registration was dropped (see upsertEndpoint); the pod is then not
	// tracked by the datastore and the caller must retry (e.g. by requeuing the reconcile).
	PodUpdateOrAddIfNotExist(ctx context.Context, pod *corev1.Pod) error
	PodDelete(podName string)

	// EndpointUpsert adds or updates an endpoint from a non-Kubernetes discovery source.
	// A dropped registration is logged; the endpoint stays untracked until the discovery
	// source re-emits it.
	EndpointUpsert(ctx context.Context, meta *fwkdl.EndpointMetadata)
	// EndpointDelete removes the endpoint with the given namespaced name.
	EndpointDelete(id types.NamespacedName)

	// Clears the pool and its endpoints, happens when the pool gets deleted.
	Clear()
}

// compile-time type assertion
var _ Datastore = &datastore{}

// NewDatastore creates a new data store.
func NewDatastore(parentCtx context.Context, epFactory datalayer.EndpointFactory) Datastore {
	// Initialize with defaults
	return &datastore{
		parentCtx:     parentCtx,
		pool:          nil,
		mu:            sync.RWMutex{},
		objectives:    make(map[string]*apixv1.InferenceObjective),
		modelRewrites: newModelRewriteStore(),
		pods:          &sync.Map{},
		epf:           epFactory,
	}
}

type datastore struct {
	// parentCtx controls the lifecycle of the background metrics goroutines that spawn up by the datastore.
	parentCtx context.Context
	// mu is used to synchronize access to pool, objectives, and rewrites.
	mu   sync.RWMutex
	pool *datalayer.EndpointPool
	// key: InferenceObjective name, value: *InferenceObjective
	objectives map[string]*apixv1.InferenceObjective
	// modelRewrites store for InferenceModelRewrite objects.
	modelRewrites *modelRewriteStore
	// key: types.NamespacedName, value: fwkdl.Endpoint
	// sync.Map: mostly godoc case 1: an endpoint is stored, then loaded until it is removed or its
	// address or port changes. Pod and endpoint events write it without mu.
	pods *sync.Map
	epf  datalayer.EndpointFactory
	// podsVersion is bumped on every pods mutation. PodList compares it against
	// snapshotVersion to decide whether podsSnapshot must be rebuilt, so concurrent
	// readers between mutations share one rebuild instead of each re-ranging pods.
	podsVersion atomic.Uint64
	// snapshotMu guards podsSnapshot and snapshotVersion.
	snapshotMu      sync.RWMutex
	snapshotVersion uint64
	podsSnapshot    []fwkdl.Endpoint
	// needsResync forces the next PoolSet to run podResyncAll even when the pool is unchanged.
	// PoolSet stores the pool before resyncing, so without this flag a PoolSet retried after a
	// resync failure would compare the incoming pool against the already-stored identical pool
	// and skip the resync. Guarded by mu.
	needsResync bool
	// startRankLabel names the pod label holding the pod's index in its data-parallel group.
	// Set once at startup.
	startRankLabel string
}

func (ds *datastore) WithEndpointPool(pool *datalayer.EndpointPool) Datastore {
	ds.pool = pool
	return ds
}

func (ds *datastore) WithDataParallelStartRankLabel(label string) Datastore {
	ds.startRankLabel = label
	return ds
}

// dataParallelStartRank returns the global data-parallel rank of the pod's first rank
// endpoint, for a pod serving ranksPerPort ranks.
func (ds *datastore) dataParallelStartRank(pod *corev1.Pod, ranksPerPort int) (int, error) {
	if ds.startRankLabel == "" {
		return 0, nil
	}
	value, ok := pod.GetLabels()[ds.startRankLabel]
	if !ok {
		return 0, fmt.Errorf("pod has no %q label", ds.startRankLabel)
	}
	index, err := strconv.Atoi(value)
	if err != nil || index < 0 {
		return 0, fmt.Errorf("pod label %q is %q, not a non-negative integer", ds.startRankLabel, value)
	}
	if ranksPerPort > 0 && index > (math.MaxInt-(ranksPerPort-1))/ranksPerPort {
		return 0, fmt.Errorf("pod label %q is %q, which overflows int with %d ranks per port", ds.startRankLabel, value, ranksPerPort)
	}
	return index * ranksPerPort, nil
}
func (ds *datastore) Clear() {
	var stale staleSeries
	ds.mu.Lock()
	ds.pool = nil
	// Objectives and rewrites stay: their reconcilers own their lifecycle.
	// Upserts store without ds.mu and can add an endpoint during this loop, so each entry is
	// deleted and released together. An entry the loop does not visit stays for the next
	// PoolSet resync.
	ds.pods.Range(func(k, _ any) bool {
		if v, ok := ds.pods.LoadAndDelete(k); ok {
			ds.releaseEndpoint(v.(fwkdl.Endpoint), &stale)
		}
		return true
	})
	ds.podsVersion.Add(1)
	ds.mu.Unlock()
	ds.pruneSchedulerAttempts(stale)
}

// /// Pool APIs ///
func (ds *datastore) PoolSet(ctx context.Context, reader client.Reader, endpointPool *datalayer.EndpointPool) error {
	if endpointPool == nil {
		ds.Clear()
		return nil
	}
	logger := log.FromContext(ctx)
	var stale staleSeries
	// Deferred first so it runs after the unlock below.
	defer func() { ds.pruneSchedulerAttempts(stale) }()
	ds.mu.Lock()
	defer ds.mu.Unlock()

	oldEndpointPool := ds.pool
	ds.pool = endpointPool

	selectorChanged := oldEndpointPool == nil || !selectorEqual(oldEndpointPool.Selector, endpointPool.Selector)
	targetPortsChanged := oldEndpointPool != nil && !slices.Equal(oldEndpointPool.TargetPorts, endpointPool.TargetPorts)

	if selectorChanged || targetPortsChanged || ds.needsResync {
		logger.V(logutil.DEFAULT).Info("Updating endpoints", "selector", endpointPool.Selector, "targetPortsChanged", targetPortsChanged)
		// A full resync is required to address the following cases:
		// 1) At startup, the pod events may get processed before the pool is synced with the datastore,
		//    and hence they will not be added to the store since pool selector is not known yet
		// 2) If the selector on the pool was updated, then we will not get any pod events, and so we need
		//    to resync the whole pool: remove pods in the store that don't match the new selector and add
		//    the ones that may have existed already to the store.
		// 3) If the targetPorts changed, we need to resync to remove orphaned rank endpoints that no longer
		//    exist in the new targetPorts configuration.
		if err := ds.podResyncAll(ctx, reader, &stale); err != nil {
			ds.needsResync = true
			return fmt.Errorf("failed to update pods according to the pool selector - %w", err)
		}
		ds.needsResync = false
	}

	return nil
}

func (ds *datastore) PoolGet() (*datalayer.EndpointPool, error) {
	ds.mu.RLock()
	defer ds.mu.RUnlock()
	if ds.pool == nil {
		return nil, errPoolNotSynced
	}
	return ds.pool, nil
}

func (ds *datastore) PoolHasSynced() bool {
	ds.mu.RLock()
	defer ds.mu.RUnlock()
	return ds.pool != nil
}

func (ds *datastore) PoolLabelsMatch(podLabels map[string]string) bool {
	ds.mu.RLock()
	defer ds.mu.RUnlock()
	if ds.pool == nil || ds.pool.Selector == nil {
		return false
	}
	return ds.pool.Selector.Matches(labels.Set(podLabels))
}

// /// InferenceObjective APIs ///
func (ds *datastore) ObjectiveSet(infObjective *apixv1.InferenceObjective) {
	ds.mu.Lock()
	defer ds.mu.Unlock()
	ds.objectives[infObjective.Name] = infObjective
}

func (ds *datastore) ObjectiveGet(objectiveName string) *apixv1.InferenceObjective {
	ds.mu.RLock()
	defer ds.mu.RUnlock()
	return ds.objectives[objectiveName]
}

func (ds *datastore) ObjectiveDelete(namespacedName types.NamespacedName) {
	ds.mu.Lock()
	defer ds.mu.Unlock()
	delete(ds.objectives, namespacedName.Name)
}

func (ds *datastore) ObjectiveGetAll() []*apixv1.InferenceObjective {
	ds.mu.RLock()
	defer ds.mu.RUnlock()
	res := make([]*apixv1.InferenceObjective, 0, len(ds.objectives))
	for _, v := range ds.objectives {
		res = append(res, v)
	}
	return res
}

func (ds *datastore) ModelRewriteSet(infModelRewrite *v1alpha2.InferenceModelRewrite) {
	// Configured model names always emit their real metric label; only
	// unconfigured request-supplied names are subject to the cardinality cap.
	metrics.PreAdmitModelLabels(configuredModelNames(infModelRewrite)...)
	ds.mu.Lock()
	defer ds.mu.Unlock()
	ds.modelRewrites.set(infModelRewrite)
}

func (ds *datastore) ModelRewriteDelete(namespacedName types.NamespacedName) {
	ds.mu.Lock()
	defer ds.mu.Unlock()
	ds.modelRewrites.delete(namespacedName)
}

func (ds *datastore) ModelRewriteGet(modelName string) (*v1alpha2.InferenceModelRewriteRule, string) {
	ds.mu.RLock()
	defer ds.mu.RUnlock()
	return ds.modelRewrites.getRule(modelName)
}

func (ds *datastore) ModelRewriteGetAll() []*v1alpha2.InferenceModelRewrite {
	ds.mu.RLock()
	defer ds.mu.RUnlock()
	return ds.modelRewrites.getAll()
}

// /// Pods/endpoints APIs ///
// TODO: add a flag for callers to specify the staleness threshold for metrics.
// ref: https://github.com/kubernetes-sigs/gateway-api-inference-extension/pull/1046#discussion_r2246351694
func (ds *datastore) PodList(predicate func(fwkdl.Endpoint) bool) []fwkdl.Endpoint {
	snapshot := ds.podsSnapshotCurrent()
	res := make([]fwkdl.Endpoint, 0, len(snapshot))
	for _, ep := range snapshot {
		if predicate(ep) {
			res = append(res, ep)
		}
	}
	return res
}

// podsSnapshotCurrent returns a slice of all tracked endpoints, rebuilding it from
// ds.pods only when a mutation has happened since the last rebuild. The returned
// slice is shared with concurrent callers and must not be modified.
func (ds *datastore) podsSnapshotCurrent() []fwkdl.Endpoint {
	ds.snapshotMu.RLock()
	if ds.snapshotVersion == ds.podsVersion.Load() {
		snapshot := ds.podsSnapshot
		ds.snapshotMu.RUnlock()
		return snapshot
	}
	ds.snapshotMu.RUnlock()

	ds.snapshotMu.Lock()
	defer ds.snapshotMu.Unlock()
	version := ds.podsVersion.Load()
	if ds.snapshotVersion == version {
		return ds.podsSnapshot
	}

	snapshot := []fwkdl.Endpoint{}
	ds.pods.Range(func(_, v any) bool {
		snapshot = append(snapshot, v.(fwkdl.Endpoint))
		return true
	})
	ds.podsSnapshot = snapshot
	ds.snapshotVersion = version
	return snapshot
}

func (ds *datastore) PodUpdateOrAddIfNotExist(ctx context.Context, pod *corev1.Pod) error {
	// Take a reference to pool under read lock to avoid racing with PoolSet().
	// This is safe because PoolSet() replaces the entire pool struct rather than
	// updating it in-place.
	ds.mu.RLock()
	pool := ds.pool
	ds.mu.RUnlock()

	if pool == nil {
		// Without the pool's target ports the pod cannot be mapped to endpoints; the resync
		// triggered when the pool syncs picks the pod up.
		log.FromContext(ctx).V(logutil.DEBUG).Info("Skipping pod upsert, InferencePool not synced", "name", pod.Name)
		return nil
	}
	var stale staleSeries
	err := ds.podUpdateOrAddIfNotExist(ctx, pod, pool, &stale)
	ds.pruneSchedulerAttempts(stale)
	return err
}

// podUpdateOrAddIfNotExist is the lock-free inner implementation.
// Callers must ensure pool is a non-nil consistent snapshot (either read under lock
// or already held, as in podResyncAll which runs under ds.mu.Lock via PoolSet).
// It returns a joined error covering every endpoint of the pod whose registration was dropped.
func (ds *datastore) podUpdateOrAddIfNotExist(ctx context.Context, pod *corev1.Pod, pool *datalayer.EndpointPool, stale *staleSeries) error {
	if pool == nil {
		return nil
	}

	labels := make(map[string]string, len(pod.GetLabels()))
	maps.Copy(labels, pod.GetLabels())

	pods := []*fwkdl.EndpointMetadata{}
	activePorts := extractActivePorts(pod, pool.TargetPorts)
	ranksPerPort, startRank, err := ds.podRanks(pod, pool)
	if err != nil {
		// The pod's ranks cannot be addressed; drop all of its endpoints.
		log.FromContext(ctx).Error(err, "Pod will not receive traffic", "pod", pod.Name, "namespace", pod.Namespace)
		activePorts = sets.New[int]()
	}
	for portIdx, port := range pool.TargetPorts {
		if !activePorts.Has(port) {
			continue
		}
		for _, idx := range rankIndexes(portIdx, ranksPerPort) {
			meta := &fwkdl.EndpointMetadata{
				ID:          createEndpointNamespacedName(pod, idx),
				Name:        pod.Name,
				Address:     pod.Status.PodIP,
				NodeAddress: pod.Status.HostIP,
				Port:        strconv.Itoa(port),
				MetricsHost: net.JoinHostPort(pod.Status.PodIP, strconv.Itoa(port)),
				Labels:      labels,
				RankIndex:   startRank + idx,
			}
			meta.RankByHeader = ranksPerPort > 1
			pods = append(pods, meta)
		}
	}

	if len(pods) == 0 {
		logger := log.FromContext(ctx)
		logger.V(logutil.VERBOSE).Info("No container ports match pool targetPorts, pod will not receive traffic",
			"pod", pod.Name, "namespace", pod.Namespace, "targetPorts", pool.TargetPorts)
	}

	added := false
	var errs []error
	existingEpSet := sets.Set[types.NamespacedName]{}
	for _, endpointMetadata := range pods {
		existingEpSet.Insert(endpointMetadata.ID)
		created, err := ds.upsertEndpoint(ctx, endpointMetadata, stale)
		if err != nil {
			errs = append(errs, err)
			continue
		}
		if created {
			added = true
		}
	}
	logger := log.FromContext(ctx)
	if len(errs) == 0 {
		if added {
			logger.V(logutil.DEFAULT).Info("Pod added", "name", pod.Name)
		} else {
			logger.V(logutil.DEFAULT).Info("Pod already exists", "name", pod.Name)
		}
	}

	// Remove the pod's endpoints that were not created above: inactive ports, and ranks
	// beyond a lowered rank count. The names of a pod's endpoints are known, so this looks
	// them up and does not scan the endpoints of the other pods.
	for idx := range max(len(pool.TargetPorts), fwkdl.MaxDataParallelSizeLocal) {
		id := createEndpointNamespacedName(pod, idx)
		if existingEpSet.Has(id) {
			continue
		}
		if ep, ok := ds.pods.LoadAndDelete(id); ok {
			ds.podsVersion.Add(1)
			ds.releaseEndpoint(ep.(fwkdl.Endpoint), stale)
		}
	}

	return errors.Join(errs...)
}

func (ds *datastore) PodDelete(podName string) {
	var stale staleSeries
	ds.pods.Range(func(k, v any) bool {
		ep := v.(fwkdl.Endpoint)
		if ep.GetMetadata().Name == podName {
			ds.pods.Delete(k)
			ds.podsVersion.Add(1)
			ds.releaseEndpoint(ep, &stale)
		}
		return true
	})
	ds.pruneSchedulerAttempts(stale)
}

func (ds *datastore) EndpointUpsert(ctx context.Context, meta *fwkdl.EndpointMetadata) {
	var stale staleSeries
	if _, err := ds.upsertEndpoint(ctx, meta, &stale); err != nil {
		log.FromContext(ctx).Error(err, "failed to register endpoint", "endpoint", meta.ID)
	}
	ds.pruneSchedulerAttempts(stale)
}

func (ds *datastore) EndpointDelete(id types.NamespacedName) {
	if v, ok := ds.pods.LoadAndDelete(id); ok {
		ds.podsVersion.Add(1)
		var stale staleSeries
		ds.releaseEndpoint(v.(fwkdl.Endpoint), &stale)
		ds.pruneSchedulerAttempts(stale)
	}
}

// schedulerAttemptKey is the endpoint part of the llm_d_epp_scheduler_attempts_total labels.
// Data-parallel ranks behind one port share it.
type schedulerAttemptKey struct {
	name, namespace, port string
}

func schedulerAttemptKeyOf(meta *fwkdl.EndpointMetadata) schedulerAttemptKey {
	return schedulerAttemptKey{name: meta.Name, namespace: meta.ID.Namespace, port: meta.Port}
}

// staleSeries collects the scheduler attempt keys of endpoints removed or relabelled by one
// operation, so their series are pruned in one pass after ds.mu is released.
type staleSeries []schedulerAttemptKey

func (s *staleSeries) add(meta *fwkdl.EndpointMetadata) {
	*s = append(*s, schedulerAttemptKeyOf(meta))
}

// releaseEndpoint releases an endpoint already removed from the pods map and records its
// scheduler attempt key for pruning.
func (ds *datastore) releaseEndpoint(ep fwkdl.Endpoint, stale *staleSeries) {
	ds.epf.ReleaseEndpoint(ep)
	stale.add(ep.GetMetadata())
}

// pruneSchedulerAttempts deletes the scheduler attempt series of the stale keys that no
// remaining endpoint uses. It scans the pods map once and must run without ds.mu held: the
// delete takes the metric's write lock, which per-request recording waits on.
func (ds *datastore) pruneSchedulerAttempts(stale staleSeries) {
	if len(stale) == 0 {
		return
	}
	keys := make(map[schedulerAttemptKey]struct{}, len(stale))
	for _, k := range stale {
		keys[k] = struct{}{}
	}
	ds.pods.Range(func(_, v any) bool {
		delete(keys, schedulerAttemptKeyOf(v.(fwkdl.Endpoint).GetMetadata()))
		return len(keys) > 0
	})
	for k := range keys {
		metrics.DeleteSchedulerAttemptsEndpoint(k.name, k.namespace, k.port)
	}
}

// upsertEndpoint stores or updates a single endpoint in the pods map.
// Returns true if the endpoint was newly created, false if it already existed.
// Shared by EndpointUpsert and podUpdateOrAddIfNotExist.
//
// It returns an error wrapping errRegistrationDropped when the endpoint cannot be tracked:
// NewEndpoint returns nil when a collector is still registered for this endpoint or the
// collector failed to start. When a concurrent upsert has stored an entry for the key, this
// call's metadata is applied through the update path; when no entry exists (the upsert
// overlapped an in-flight delete that removed the entry before deregistering the collector,
// or the collector failed to start), the endpoint is untracked and the caller must retry.
func (ds *datastore) upsertEndpoint(ctx context.Context, meta *fwkdl.EndpointMetadata, stale *staleSeries) (bool, error) {
	replaced := false
	for {
		if existing, ok := ds.pods.Load(meta.ID); ok {
			ep := existing.(fwkdl.Endpoint)
			old := ep.GetMetadata()
			if old.Equal(meta) {
				return false, nil
			}
			if (old.Address != meta.Address || old.Port != meta.Port) && !replaced {
				// A new address or port under the same ID is a different server. Release the old
				// endpoint so that plugins drop the state they keep for it, then register
				// the new one through the create path below. A call releases at most once;
				// a failed CompareAndDelete means another goroutine changed the entry, so
				// the next iteration looks at it again.
				if ds.pods.CompareAndDelete(meta.ID, existing) {
					replaced = true
					ds.podsVersion.Add(1)
					ds.releaseEndpoint(ep, stale)
				}
				continue
			}
			if schedulerAttemptKeyOf(old) != schedulerAttemptKeyOf(meta) {
				// An in-place change of name, namespace or port leaves the old series behind.
				stale.add(old)
			}
			ep.UpdateMetadata(meta)
			ds.epf.UpdateEndpoint(ctx, ep)
			return false, nil
		}
		ep := ds.epf.NewEndpoint(ds.parentCtx, meta)
		if ep == nil {
			if _, ok := ds.pods.Load(meta.ID); ok {
				// A concurrent upsert won the registration; apply this call's metadata through
				// the update path above.
				continue
			}
			return false, fmt.Errorf("endpoint %s: %w", meta.ID, errRegistrationDropped)
		}
		ds.pods.Store(meta.ID, ep)
		ds.podsVersion.Add(1)
		return true, nil
	}
}

func (ds *datastore) podResyncAll(ctx context.Context, reader client.Reader, stale *staleSeries) error {
	logger := log.FromContext(ctx)
	podList := &corev1.PodList{}
	if err := reader.List(ctx, podList, &client.ListOptions{
		LabelSelector: ds.pool.Selector,
		Namespace:     ds.pool.Namespace,
	}); err != nil {
		return fmt.Errorf("failed to list pods - %w", err)
	}

	// Track active endpoints by their full name (including rank suffix).
	// This ensures orphaned rank endpoints are removed when targetPorts shrinks.
	activeEndpoints := sets.New[types.NamespacedName]()
	var errs []error
	for _, pod := range podList.Items {
		if !podutil.IsPodReady(&pod) {
			continue
		}
		// Calculate expected endpoint names based on current targetPorts.
		ranksPerPort, _, err := ds.podRanks(&pod, ds.pool)
		if err != nil {
			ranksPerPort = 1
		}
		for portIdx := range ds.pool.TargetPorts {
			for _, idx := range rankIndexes(portIdx, ranksPerPort) {
				activeEndpoints.Insert(createEndpointNamespacedName(&pod, idx))
			}
		}
		if err := ds.podUpdateOrAddIfNotExist(ctx, &pod, ds.pool, stale); err != nil {
			// Propagate so PoolSet fails; needsResync makes the retried PoolSet resync again.
			errs = append(errs, err)
		}
	}

	// Remove endpoints that don't belong to the pool, are not ready, or are orphaned ranks.
	ds.pods.Range(func(k, v any) bool {
		ep := v.(fwkdl.Endpoint)
		endpointName := ep.GetMetadata().ID
		if !activeEndpoints.Has(endpointName) {
			logger.V(logutil.VERBOSE).Info("Removing endpoint", "endpoint", endpointName)
			ds.pods.Delete(k)
			ds.podsVersion.Add(1)
			ds.releaseEndpoint(ep, stale)
		}
		return true
	})

	return errors.Join(errs...)
}

// extractActivePorts extracts the active ports from a pod's annotations.
func extractActivePorts(pod *corev1.Pod, targetPorts []int) sets.Set[int] {
	allPorts := sets.New(targetPorts...)
	annotations := pod.GetAnnotations()
	portsAnnotation, ok := annotations[activePortsAnnotation]
	if !ok {
		return allPorts
	}

	activePorts := sets.New[int]()
	portStrs := strings.SplitSeq(portsAnnotation, ",")
	for portStr := range portStrs {
		var portNum int
		_, err := fmt.Sscanf(strings.TrimSpace(portStr), "%d", &portNum)
		if err == nil && portNum > 0 && allPorts.Has(portNum) {
			activePorts.Insert(portNum)
		}
	}
	return activePorts
}

// podRanks returns the number of data-parallel ranks the pod serves behind its target port,
// from fwkdl.DataParallelSizeLocalAnnotation, and the global data-parallel rank of its first rank.
// A pod without the annotation has one rank starting at 0.
func (ds *datastore) podRanks(pod *corev1.Pod, pool *datalayer.EndpointPool) (ranksPerPort, startRank int, err error) {
	value, ok := pod.GetAnnotations()[fwkdl.DataParallelSizeLocalAnnotation]
	if !ok {
		return 1, 0, nil
	}
	n, err := strconv.Atoi(strings.TrimSpace(value))
	if err != nil || n < 1 || n > fwkdl.MaxDataParallelSizeLocal {
		return 0, 0, fmt.Errorf("pod annotation %q is %q, not an integer from 1 to %d",
			fwkdl.DataParallelSizeLocalAnnotation, value, fwkdl.MaxDataParallelSizeLocal)
	}
	if n > 1 && len(pool.TargetPorts) != 1 {
		return 0, 0, fmt.Errorf("pod serves %d data-parallel ranks per port, which requires exactly one target port, got %d",
			n, len(pool.TargetPorts))
	}
	if n == 1 {
		return 1, 0, nil
	}
	startRank, err = ds.dataParallelStartRank(pod, n)
	return n, startRank, err
}

// rankIndexes returns the RankIndex values of the endpoints served on the target port at portIdx.
func rankIndexes(portIdx, ranksPerPort int) []int {
	idxs := make([]int, ranksPerPort)
	for rank := range idxs {
		idxs[rank] = portIdx*ranksPerPort + rank
	}
	return idxs
}

// createEndpointNamespacedName creates a namespaced name for an endpoint based on pod and rank index.
// This ensures consistent naming between PodUpdateOrAddIfNotExist and podResyncAll.
func createEndpointNamespacedName(pod *corev1.Pod, idx int) types.NamespacedName {
	return types.NamespacedName{
		Name:      pod.Name + "-rank-" + strconv.Itoa(idx),
		Namespace: pod.Namespace,
	}
}

func selectorEqual(a, b labels.Selector) bool {
	if a == nil && b == nil {
		return true
	}
	if a == nil || b == nil {
		return false
	}
	return a.String() == b.String()
}

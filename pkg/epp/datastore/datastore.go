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
	"cmp"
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
	"github.com/llm-d/llm-d-router/pkg/common/routing"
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
	errGlobalRankOverlap   = errors.New("global data-parallel rank overlap")
	AllPodsPredicate       = func(_ fwkdl.Endpoint) bool { return true }
)

const (
	// activePortsAnnotation is used to specify which ports on a pod should be considered
	// as active for inference traffic. The value should be a comma-separated list of port numbers.
	// Example: "8000,8001,8002"
	activePortsAnnotation  = "llm-d.ai/active-ports"
	maxDeferredOverlapPods = 1024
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
		parentCtx:      parentCtx,
		pool:           nil,
		mu:             sync.RWMutex{},
		objectives:     make(map[string]*apixv1.InferenceObjective),
		modelRewrites:  newModelRewriteStore(),
		pods:           &sync.Map{},
		epf:            epFactory,
		dpDeferredPods: make(map[string]*corev1.Pod),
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
	// dpRankMu serializes global rank overlap checks, rank-space consistency
	// checks, deferred overlap tracking, and multi-rank endpoint writes. Lock
	// order when nested: ds.mu -> ds.dpRankMu.
	dpRankMu sync.Mutex
	// startRankWarned tracks pod names for which the missing start-rank-label
	// warning has already been emitted; cleaned up on pod removal, resolution, or Clear.
	startRankWarned sync.Map
	// dpDeferredPods holds deep copies of pods rejected solely due to a same-group
	// global rank overlap, keyed by Namespace/Name. Guarded by dpRankMu.
	dpDeferredPods map[string]*corev1.Pod
	// hasDeferredPods mirrors len(dpDeferredPods) > 0 so single-rank pod updates
	// can skip dpRankMu when no deferred pods wait for rank release.
	hasDeferredPods atomic.Bool
	// poolGen increments on Clear and on pool selector or targetPort changes
	// while ds.mu and ds.dpRankMu are held, so concurrent updates using a stale
	// pool snapshot cannot overwrite a cleared or recreated pool.
	poolGen atomic.Uint64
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
	var (
		stale     staleSeries
		toRelease []fwkdl.Endpoint
	)
	ds.mu.Lock()
	ds.dpRankMu.Lock()
	ds.pool = nil
	ds.poolGen.Add(1)
	// Objectives and rewrites stay: their reconcilers own their lifecycle.
	// Multi-rank updates serialize on dpRankMu and single-rank fast-path updates
	// check poolGen under dpRankMu before publishing or cleaning up obsolete ranks,
	// so snapshots from before Clear cannot overwrite a cleared or recreated pool.
	// Release endpoints after unlocking dpRankMu so a single-rank update paused in
	// NewEndpoint can observe poolGen and release its stale endpoint without
	// blocking Clear.
	ds.pods.Range(func(k, _ any) bool {
		if v, ok := ds.pods.LoadAndDelete(k); ok {
			toRelease = append(toRelease, v.(fwkdl.Endpoint))
		}
		return true
	})
	ds.podsVersion.Add(1)
	ds.startRankWarned.Clear()
	ds.clearDeferredPodsLocked()
	ds.dpRankMu.Unlock()
	for _, ep := range toRelease {
		ds.releaseEndpoint(ep, &stale)
	}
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
	// Deferred first so it runs after ds.mu and dpRankMu are released.
	defer func() { ds.pruneSchedulerAttempts(stale) }()
	ds.mu.Lock()

	oldEndpointPool := ds.pool
	ds.pool = endpointPool

	selectorChanged := oldEndpointPool == nil || !selectorEqual(oldEndpointPool.Selector, endpointPool.Selector)
	targetPortsChanged := oldEndpointPool != nil && !slices.Equal(oldEndpointPool.TargetPorts, endpointPool.TargetPorts)

	if selectorChanged || targetPortsChanged || ds.needsResync {
		defer ds.mu.Unlock()
		logger.V(logutil.DEFAULT).Info("Updating endpoints", "selector", endpointPool.Selector, "targetPortsChanged", targetPortsChanged)
		// Bump poolGen before resyncing so updates snapshotting the previous pool
		// are fenced even if reader.List fails and needsResync triggers a retry.
		if selectorChanged || targetPortsChanged {
			ds.dpRankMu.Lock()
			ds.poolGen.Add(1)
			if selectorChanged {
				for key, candidate := range ds.dpDeferredPods {
					if !poolMatchesLabels(endpointPool, candidate.GetLabels()) {
						delete(ds.dpDeferredPods, key)
					}
				}
				ds.hasDeferredPods.Store(len(ds.dpDeferredPods) > 0)
			}
			ds.dpRankMu.Unlock()
		}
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
		return nil
	}

	retryDeferred := ds.hasDeferredPods.Load()
	poolGen := ds.poolGen.Load()
	ds.mu.Unlock()

	if retryDeferred {
		ds.dpRankMu.Lock()
		defer ds.dpRankMu.Unlock()
		if ds.poolGen.Load() == poolGen && len(ds.dpDeferredPods) > 0 {
			ds.reevaluateDeferredPodsLocked(ctx, endpointPool, &stale, nil)
		}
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

func poolMatchesLabels(pool *datalayer.EndpointPool, podLabels map[string]string) bool {
	if pool == nil || pool.Selector == nil {
		return false
	}
	return pool.Selector.Matches(labels.Set(podLabels))
}

func (ds *datastore) PoolLabelsMatch(podLabels map[string]string) bool {
	ds.mu.RLock()
	defer ds.mu.RUnlock()
	return poolMatchesLabels(ds.pool, podLabels)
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

type globalRankClaim struct {
	groupKey  string
	rankIndex int
}

type claimedRankRange struct {
	podName string
	start   int
	last    int
}

func deferredPodKey(namespace, name string) string {
	return namespace + "/" + name
}

func (ds *datastore) backgroundCtx() context.Context {
	if ds.parentCtx != nil {
		return ds.parentCtx
	}
	return context.Background()
}

func (ds *datastore) deferOverlapPodLocked(pod *corev1.Pod) bool {
	if ds.dpDeferredPods == nil {
		ds.dpDeferredPods = make(map[string]*corev1.Pod)
	}
	key := deferredPodKey(pod.Namespace, pod.Name)
	if _, exists := ds.dpDeferredPods[key]; !exists && len(ds.dpDeferredPods) >= maxDeferredOverlapPods {
		return false
	}
	ds.dpDeferredPods[key] = pod.DeepCopy()
	ds.hasDeferredPods.Store(true)
	return true
}

func (ds *datastore) deleteDeferredPodKeyLocked(key string) {
	delete(ds.dpDeferredPods, key)
	ds.hasDeferredPods.Store(len(ds.dpDeferredPods) > 0)
}

func (ds *datastore) deleteDeferredPodByNameLocked(podName string) {
	for key, p := range ds.dpDeferredPods {
		if p.Name == podName {
			delete(ds.dpDeferredPods, key)
		}
	}
	ds.hasDeferredPods.Store(len(ds.dpDeferredPods) > 0)
}

func (ds *datastore) clearDeferredPodsLocked() {
	clear(ds.dpDeferredPods)
	ds.hasDeferredPods.Store(false)
}

func (ds *datastore) hasRankByHeaderEndpoint(pod *corev1.Pod, pool *datalayer.EndpointPool) bool {
	for idx := range max(len(pool.TargetPorts), fwkdl.MaxDataParallelSizeLocal) {
		if existing, ok := ds.pods.Load(createEndpointNamespacedName(pod, idx)); ok {
			if existing.(fwkdl.Endpoint).GetMetadata().RankByHeader {
				return true
			}
		}
	}
	return false
}

func (ds *datastore) isSingleRankFencedLocked(pod *corev1.Pod, pool *datalayer.EndpointPool, poolGen uint64) bool {
	if ds.poolGen.Load() != poolGen || ds.hasRankByHeaderEndpoint(pod, pool) {
		return true
	}
	_, deferred := ds.dpDeferredPods[deferredPodKey(pod.Namespace, pod.Name)]
	return deferred
}

func globalRankClaimed(ranges []claimedRankRange, rank int) bool {
	for _, r := range ranges {
		if rank >= r.start && rank <= r.last {
			return true
		}
	}
	return false
}

func (ds *datastore) PodUpdateOrAddIfNotExist(ctx context.Context, pod *corev1.Pod) error {
	// Take a reference to pool under read lock to avoid racing with PoolSet().
	// This is safe because PoolSet() replaces the entire pool struct rather than
	// updating it in-place.
	ds.mu.RLock()
	pool := ds.pool
	poolGen := ds.poolGen.Load()
	ds.mu.RUnlock()

	if pool == nil {
		// Without the pool's target ports the pod cannot be mapped to endpoints; the resync
		// triggered when the pool syncs picks the pod up.
		log.FromContext(ctx).V(logutil.DEBUG).Info("Skipping pod upsert, InferencePool not synced", "name", pod.Name)
		return nil
	}
	ranksPerPort, startRank, hasCLIStartRank, rankErr := ds.podRanks(pod, pool)
	needsRankLock := rankErr != nil || ranksPerPort > 1 || ds.hasDeferredPods.Load()
	if !needsRankLock {
		if _, warned := ds.startRankWarned.Load(pod.Name); warned {
			needsRankLock = true
		} else if ds.hasRankByHeaderEndpoint(pod, pool) {
			needsRankLock = true
		}
	}

	var (
		stale staleSeries
		err   error
	)
	if needsRankLock {
		ds.dpRankMu.Lock()
		if ds.poolGen.Load() != poolGen {
			ds.dpRankMu.Unlock()
			return nil
		}
		err = ds.podUpdateOrAddLocked(ctx, pod, pool, ranksPerPort, startRank, hasCLIStartRank, rankErr, &stale, true)
		ds.dpRankMu.Unlock()
	} else {
		err = ds.applySingleRankPodEndpoints(ctx, pod, pool, extractActivePorts(pod, pool.TargetPorts), poolGen, &stale)
	}
	ds.pruneSchedulerAttempts(stale)
	return err
}

// applySingleRankPodEndpoints runs NewEndpoint without holding dpRankMu so Clear
// cannot deadlock against a paused factory call, while fencing every commit and
// obsolete-endpoint cleanup against poolGen changes and concurrent ranked writes.
func (ds *datastore) applySingleRankPodEndpoints(
	ctx context.Context,
	pod *corev1.Pod,
	pool *datalayer.EndpointPool,
	activePorts sets.Set[int],
	poolGen uint64,
	stale *staleSeries,
) error {
	pods := buildPodEndpointMetas(pod, pool, activePorts, 1, 0, "")
	if len(pods) == 0 {
		log.FromContext(ctx).V(logutil.VERBOSE).Info("No container ports match pool targetPorts, pod will not receive traffic",
			"pod", pod.Name, "namespace", pod.Namespace, "targetPorts", pool.TargetPorts)
	}

	added := false
	var errs []error
	existingEpSet := sets.Set[types.NamespacedName]{}
	for _, meta := range pods {
		existingEpSet.Insert(meta.ID)
		created, fenced, err := ds.upsertSingleRankEndpoint(ctx, pod, pool, meta, poolGen, stale)
		if fenced {
			return nil
		}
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

	var obsolete []fwkdl.Endpoint
	ds.dpRankMu.Lock()
	if ds.isSingleRankFencedLocked(pod, pool, poolGen) {
		ds.dpRankMu.Unlock()
		return nil
	}
	for idx := range max(len(pool.TargetPorts), fwkdl.MaxDataParallelSizeLocal) {
		id := createEndpointNamespacedName(pod, idx)
		if existingEpSet.Has(id) {
			continue
		}
		if ep, ok := ds.pods.LoadAndDelete(id); ok {
			ds.podsVersion.Add(1)
			obsolete = append(obsolete, ep.(fwkdl.Endpoint))
		}
	}
	ds.dpRankMu.Unlock()
	for _, ep := range obsolete {
		ds.releaseEndpoint(ep, stale)
	}

	return errors.Join(errs...)
}

func (ds *datastore) upsertSingleRankEndpoint(
	ctx context.Context,
	pod *corev1.Pod,
	pool *datalayer.EndpointPool,
	meta *fwkdl.EndpointMetadata,
	poolGen uint64,
	stale *staleSeries,
) (created, fenced bool, err error) {
	replaced := false
	for {
		ds.dpRankMu.Lock()
		if ds.isSingleRankFencedLocked(pod, pool, poolGen) {
			ds.dpRankMu.Unlock()
			return false, true, nil
		}
		if existing, ok := ds.pods.Load(meta.ID); ok {
			ep := existing.(fwkdl.Endpoint)
			old := ep.GetMetadata()
			if old.Equal(meta) {
				ds.dpRankMu.Unlock()
				return false, false, nil
			}
			if (old.Address != meta.Address || old.Port != meta.Port) && !replaced {
				if ds.pods.CompareAndDelete(meta.ID, existing) {
					replaced = true
					ds.podsVersion.Add(1)
					ds.dpRankMu.Unlock()
					ds.releaseEndpoint(ep, stale)
					continue
				}
				ds.dpRankMu.Unlock()
				continue
			}
			if schedulerAttemptKeyOf(old) != schedulerAttemptKeyOf(meta) {
				stale.add(old)
			}
			ep.UpdateMetadata(meta)
			ds.epf.UpdateEndpoint(ctx, ep)
			ds.dpRankMu.Unlock()
			return false, false, nil
		}
		ds.dpRankMu.Unlock()

		ep := ds.epf.NewEndpoint(ds.parentCtx, meta)

		ds.dpRankMu.Lock()
		if ds.isSingleRankFencedLocked(pod, pool, poolGen) {
			ds.dpRankMu.Unlock()
			if ep != nil {
				ds.epf.ReleaseEndpoint(ep)
			}
			return false, true, nil
		}
		if ep == nil {
			if _, ok := ds.pods.Load(meta.ID); ok {
				ds.dpRankMu.Unlock()
				continue
			}
			ds.dpRankMu.Unlock()
			return false, false, fmt.Errorf("endpoint %s: %w", meta.ID, errRegistrationDropped)
		}
		if _, loaded := ds.pods.LoadOrStore(meta.ID, ep); loaded {
			ds.dpRankMu.Unlock()
			ds.epf.ReleaseEndpoint(ep)
			continue
		}
		ds.podsVersion.Add(1)
		ds.dpRankMu.Unlock()
		return true, false, nil
	}
}

// podUpdateOrAddLocked applies one pod update while ds.dpRankMu is held.
// When reevaluateDeferred is true, shrinking or dropping global ranks in an
// LWS group re-evaluates pods deferred on overlap in that group.
func (ds *datastore) podUpdateOrAddLocked(
	ctx context.Context,
	pod *corev1.Pod,
	pool *datalayer.EndpointPool,
	ranksPerPort, startRank int,
	hasCLIStartRank bool,
	err error,
	stale *staleSeries,
	reevaluateDeferred bool,
) error {
	var oldClaims []globalRankClaim
	if reevaluateDeferred && len(ds.dpDeferredPods) > 0 {
		for idx := range max(len(pool.TargetPorts), fwkdl.MaxDataParallelSizeLocal) {
			existing, ok := ds.pods.Load(createEndpointNamespacedName(pod, idx))
			if !ok {
				continue
			}
			md := existing.(fwkdl.Endpoint).GetMetadata()
			if md.RankByHeader && md.RankSpace == routing.DataParallelRankSpaceGlobal {
				if gk := podutil.DataParallelGroupKey(md.Labels); gk != "" {
					oldClaims = append(oldClaims, globalRankClaim{groupKey: gk, rankIndex: md.RankIndex})
				}
			}
		}
	}

	activePorts := extractActivePorts(pod, pool.TargetPorts)
	var (
		rankSpace       routing.DataParallelRankSpace
		overlapDeferred bool
	)
	if err == nil && ranksPerPort > 1 {
		if ds.startRankLabel != "" {
			rankSpace = routing.DataParallelRankSpaceGlobal
		} else {
			rankSpace = routing.DataParallelRankSpaceLocal
		}
		if len(activePorts) > 0 {
			err = ds.checkRankSpaceConflict(rankSpace, func(md *fwkdl.EndpointMetadata) bool {
				return md.Name == pod.Name && md.ID.Namespace == pod.Namespace
			})
			if err == nil && rankSpace == routing.DataParallelRankSpaceGlobal {
				err = ds.checkGlobalRankOverlap(pod, startRank, ranksPerPort)
				overlapDeferred = errors.Is(err, errGlobalRankOverlap)
			}
		}
	}

	key := deferredPodKey(pod.Namespace, pod.Name)
	if err != nil {
		// The pod's ranks cannot be addressed; drop all of its endpoints.
		ds.startRankWarned.Delete(pod.Name)
		if overlapDeferred {
			stored := ds.deferOverlapPodLocked(pod)
			if reevaluateDeferred {
				log.FromContext(ctx).Error(err, "Pod will not receive traffic", "pod", pod.Name, "namespace", pod.Namespace, "deferred", stored)
			} else {
				log.FromContext(ctx).V(logutil.DEBUG).Info("Deferred pod remains blocked by global rank overlap",
					"pod", pod.Name, "namespace", pod.Namespace, "error", err, "deferred", stored)
			}
		} else {
			ds.deleteDeferredPodKeyLocked(key)
			log.FromContext(ctx).Error(err, "Pod will not receive traffic", "pod", pod.Name, "namespace", pod.Namespace)
		}
		activePorts = sets.New[int]()
	} else {
		ds.deleteDeferredPodKeyLocked(key)
		ds.maybeWarnUnconfiguredStartRank(ctx, pod, ranksPerPort, hasCLIStartRank)
	}

	admittedMetas, upsertErr := ds.applyPodEndpoints(ctx, pod, pool, activePorts, ranksPerPort, startRank, rankSpace, stale)

	if len(oldClaims) > 0 && len(ds.dpDeferredPods) > 0 {
		admittedClaims := make(map[globalRankClaim]struct{}, len(admittedMetas))
		for _, meta := range admittedMetas {
			if meta.RankByHeader && meta.RankSpace == routing.DataParallelRankSpaceGlobal {
				if gk := podutil.DataParallelGroupKey(meta.Labels); gk != "" {
					admittedClaims[globalRankClaim{groupKey: gk, rankIndex: meta.RankIndex}] = struct{}{}
				}
			}
		}
		releasedGroups := sets.New[string]()
		for _, claim := range oldClaims {
			if _, stillClaimed := admittedClaims[claim]; !stillClaimed {
				releasedGroups.Insert(claim.groupKey)
			}
		}
		if releasedGroups.Len() > 0 {
			ds.reevaluateDeferredPodsLocked(ctx, pool, stale, releasedGroups)
		}
	}

	return upsertErr
}

func buildPodEndpointMetas(
	pod *corev1.Pod,
	pool *datalayer.EndpointPool,
	activePorts sets.Set[int],
	ranksPerPort, startRank int,
	rankSpace routing.DataParallelRankSpace,
) []*fwkdl.EndpointMetadata {
	if len(activePorts) == 0 {
		return nil
	}
	podLabels := make(map[string]string, len(pod.GetLabels()))
	maps.Copy(podLabels, pod.GetLabels())
	pods := make([]*fwkdl.EndpointMetadata, 0, len(activePorts)*max(ranksPerPort, 1))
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
				Labels:      podLabels,
				RankIndex:   startRank + idx,
			}
			meta.RankByHeader = ranksPerPort > 1
			meta.RankSpace = rankSpace
			pods = append(pods, meta)
		}
	}
	return pods
}

func (ds *datastore) applyPodEndpoints(
	ctx context.Context,
	pod *corev1.Pod,
	pool *datalayer.EndpointPool,
	activePorts sets.Set[int],
	ranksPerPort, startRank int,
	rankSpace routing.DataParallelRankSpace,
	stale *staleSeries,
) ([]*fwkdl.EndpointMetadata, error) {
	pods := buildPodEndpointMetas(pod, pool, activePorts, ranksPerPort, startRank, rankSpace)
	if len(pods) == 0 {
		logger := log.FromContext(ctx)
		logger.V(logutil.VERBOSE).Info("No container ports match pool targetPorts, pod will not receive traffic",
			"pod", pod.Name, "namespace", pod.Namespace, "targetPorts", pool.TargetPorts)
	}

	added := false
	var errs []error
	admitted := make([]*fwkdl.EndpointMetadata, 0, len(pods))
	existingEpSet := sets.Set[types.NamespacedName]{}
	for _, endpointMetadata := range pods {
		existingEpSet.Insert(endpointMetadata.ID)
		created, err := ds.upsertEndpoint(ctx, endpointMetadata, stale)
		if err != nil {
			errs = append(errs, err)
			continue
		}
		admitted = append(admitted, endpointMetadata)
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

	return admitted, errors.Join(errs...)
}

func (ds *datastore) reevaluateDeferredPodsLocked(ctx context.Context, pool *datalayer.EndpointPool, stale *staleSeries, groups sets.Set[string]) {
	var keys []string
	for key, candidate := range ds.dpDeferredPods {
		if groups == nil || groups.Has(podutil.DataParallelGroupKey(candidate.GetLabels())) {
			keys = append(keys, key)
		}
	}
	slices.Sort(keys)
	for _, key := range keys {
		candidate := ds.dpDeferredPods[key]
		if candidate == nil {
			continue
		}
		if !poolMatchesLabels(pool, candidate.GetLabels()) {
			ds.deleteDeferredPodKeyLocked(key)
			continue
		}
		ranksPerPort, startRank, hasCLIStartRank, rankErr := ds.podRanks(candidate, pool)
		if upsertErr := ds.podUpdateOrAddLocked(ctx, candidate, pool, ranksPerPort, startRank, hasCLIStartRank, rankErr, stale, false); upsertErr != nil {
			// Roll back any partial ranks created in the failed attempt so a
			// half-admitted pod is never stranded alongside its deferral entry.
			for idx := range max(len(pool.TargetPorts), fwkdl.MaxDataParallelSizeLocal) {
				id := createEndpointNamespacedName(candidate, idx)
				if ep, ok := ds.pods.LoadAndDelete(id); ok {
					ds.podsVersion.Add(1)
					ds.releaseEndpoint(ep.(fwkdl.Endpoint), stale)
				}
			}
			ds.startRankWarned.Delete(candidate.Name)
			ds.deferOverlapPodLocked(candidate)
			log.FromContext(ctx).Error(upsertErr, "failed to admit deferred pod", "pod", candidate.Name, "namespace", candidate.Namespace)
		}
	}
}

func (ds *datastore) PodDelete(podName string) {
	ds.mu.RLock()
	pool := ds.pool
	poolGen := ds.poolGen.Load()
	ds.mu.RUnlock()

	var stale staleSeries
	releasedGroups := sets.New[string]()
	ds.dpRankMu.Lock()
	ds.startRankWarned.Delete(podName)
	ds.deleteDeferredPodByNameLocked(podName)
	ds.pods.Range(func(k, v any) bool {
		ep := v.(fwkdl.Endpoint)
		md := ep.GetMetadata()
		if md.Name == podName {
			if md.RankByHeader && md.RankSpace == routing.DataParallelRankSpaceGlobal {
				if gk := podutil.DataParallelGroupKey(md.Labels); gk != "" {
					releasedGroups.Insert(gk)
				}
			}
			if prev, deleted := ds.pods.LoadAndDelete(k); deleted {
				prevMD := prev.(fwkdl.Endpoint).GetMetadata()
				if prevMD.RankByHeader && prevMD.RankSpace == routing.DataParallelRankSpaceGlobal {
					if gk := podutil.DataParallelGroupKey(prevMD.Labels); gk != "" {
						releasedGroups.Insert(gk)
					}
				}
				ds.podsVersion.Add(1)
				ds.releaseEndpoint(prev.(fwkdl.Endpoint), &stale)
			}
		}
		return true
	})
	if releasedGroups.Len() > 0 && len(ds.dpDeferredPods) > 0 && pool != nil && ds.poolGen.Load() == poolGen {
		ds.reevaluateDeferredPodsLocked(ds.backgroundCtx(), pool, &stale, releasedGroups)
	}
	ds.dpRankMu.Unlock()
	ds.pruneSchedulerAttempts(stale)
}

func (ds *datastore) EndpointUpsert(ctx context.Context, meta *fwkdl.EndpointMetadata) {
	var stale staleSeries
	var err error
	if meta.RankByHeader && meta.RankSpace != "" {
		ds.dpRankMu.Lock()
		if conflictErr := ds.checkRankSpaceConflict(meta.RankSpace, func(md *fwkdl.EndpointMetadata) bool {
			return md.ID == meta.ID
		}); conflictErr != nil {
			ds.dpRankMu.Unlock()
			log.FromContext(ctx).Error(conflictErr, "skipping endpoint with conflicting data-parallel rank space", "endpoint", meta.ID)
			return
		}
		_, err = ds.upsertEndpoint(ctx, meta, &stale)
		ds.dpRankMu.Unlock()
	} else {
		_, err = ds.upsertEndpoint(ctx, meta, &stale)
	}
	if err != nil {
		log.FromContext(ctx).Error(err, "failed to register endpoint", "endpoint", meta.ID)
	}
	ds.pruneSchedulerAttempts(stale)
}

func (ds *datastore) EndpointDelete(id types.NamespacedName) {
	var stale staleSeries
	ds.dpRankMu.Lock()
	if v, ok := ds.pods.LoadAndDelete(id); ok {
		ds.podsVersion.Add(1)
		ds.releaseEndpoint(v.(fwkdl.Endpoint), &stale)
	}
	ds.dpRankMu.Unlock()
	ds.pruneSchedulerAttempts(stale)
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

	readyPods := make([]*corev1.Pod, 0, len(podList.Items))
	livePods := sets.New[string]()
	for i := range podList.Items {
		if podutil.IsPodReady(&podList.Items[i]) {
			readyPods = append(readyPods, &podList.Items[i])
			livePods.Insert(podList.Items[i].Name)
		}
	}
	slices.SortFunc(readyPods, func(a, b *corev1.Pod) int {
		return cmp.Or(cmp.Compare(a.Namespace, b.Namespace), cmp.Compare(a.Name, b.Name))
	})

	ds.dpRankMu.Lock()
	defer ds.dpRankMu.Unlock()
	// Fence single-rank updates that started while needsResync was true before this resync commits.
	ds.poolGen.Add(1)
	ds.clearDeferredPodsLocked()

	type plannedPod struct {
		pod   *corev1.Pod
		metas []*fwkdl.EndpointMetadata
	}
	claimedGlobal := make(map[string][]claimedRankRange)
	plannedByID := make(map[types.NamespacedName]*fwkdl.EndpointMetadata, len(readyPods))
	planned := make([]plannedPod, 0, len(readyPods))

	// Phase 1: plan all ready pods against the snapshot so shrinking or swapping
	// pods never conflict with stale endpoints from the previous state.
	for _, pod := range readyPods {
		activePorts := extractActivePorts(pod, ds.pool.TargetPorts)
		ranksPerPort, startRank, hasCLIStartRank, err := ds.podRanks(pod, ds.pool)
		var (
			rankSpace       routing.DataParallelRankSpace
			overlapDeferred bool
			groupKey        string
			lastRank        int
		)
		if err == nil && ranksPerPort > 1 {
			if ds.startRankLabel != "" {
				rankSpace = routing.DataParallelRankSpaceGlobal
			} else {
				rankSpace = routing.DataParallelRankSpaceLocal
			}
			if len(activePorts) > 0 && rankSpace == routing.DataParallelRankSpaceGlobal {
				groupKey = podutil.DataParallelGroupKey(pod.GetLabels())
				if groupKey != "" {
					if startRank > math.MaxInt-(ranksPerPort-1) {
						err = fmt.Errorf("pod global rank range starting at %d with %d ranks per port overflows int", startRank, ranksPerPort)
					} else {
						lastRank = startRank + (ranksPerPort - 1)
						for _, r := range claimedGlobal[groupKey] {
							if startRank <= r.last && r.start <= lastRank {
								err = fmt.Errorf("%w: pod global rank range [%d, %d] overlaps with pod %q in data-parallel group %q",
									errGlobalRankOverlap, startRank, lastRank, r.podName, groupKey)
								overlapDeferred = true
								break
							}
						}
					}
				}
			}
		}
		if err != nil {
			ds.startRankWarned.Delete(pod.Name)
			stored := false
			if overlapDeferred {
				stored = ds.deferOverlapPodLocked(pod)
			}
			log.FromContext(ctx).Error(err, "Pod will not receive traffic", "pod", pod.Name, "namespace", pod.Namespace, "deferred", stored)
			continue
		}
		if ranksPerPort > 1 && len(activePorts) > 0 && rankSpace == routing.DataParallelRankSpaceGlobal && groupKey != "" {
			claimedGlobal[groupKey] = append(claimedGlobal[groupKey], claimedRankRange{
				podName: pod.Name,
				start:   startRank,
				last:    lastRank,
			})
		}
		ds.maybeWarnUnconfiguredStartRank(ctx, pod, ranksPerPort, hasCLIStartRank)
		metas := buildPodEndpointMetas(pod, ds.pool, activePorts, ranksPerPort, startRank, rankSpace)
		for _, meta := range metas {
			plannedByID[meta.ID] = meta
		}
		planned = append(planned, plannedPod{pod: pod, metas: metas})
	}

	// Phase 2: remove stale, unready, shrinking, or orphaned endpoints and any
	// retained global endpoints whose old rank overlaps a planned claim in the
	// same LWS group, so swaps never transiently expose duplicate global ranks.
	ds.pods.Range(func(k, v any) bool {
		ep := v.(fwkdl.Endpoint)
		old := ep.GetMetadata()
		next, active := plannedByID[old.ID]
		remove := !active
		if !remove && old.RankByHeader && old.RankSpace == routing.DataParallelRankSpaceGlobal {
			if oldGroup := podutil.DataParallelGroupKey(old.Labels); oldGroup != "" {
				claimChanged := !next.RankByHeader ||
					next.RankSpace != routing.DataParallelRankSpaceGlobal ||
					podutil.DataParallelGroupKey(next.Labels) != oldGroup ||
					next.RankIndex != old.RankIndex
				if claimChanged && globalRankClaimed(claimedGlobal[oldGroup], old.RankIndex) {
					remove = true
				}
			}
		}
		if remove {
			logger.V(logutil.VERBOSE).Info("Removing endpoint", "endpoint", old.ID)
			if prev, deleted := ds.pods.LoadAndDelete(k); deleted {
				ds.podsVersion.Add(1)
				ds.releaseEndpoint(prev.(fwkdl.Endpoint), stale)
			}
		}
		return true
	})

	// Phase 3: upsert all planned endpoints.
	var errs []error
	for _, p := range planned {
		if len(p.metas) == 0 {
			logger.V(logutil.VERBOSE).Info("No container ports match pool targetPorts, pod will not receive traffic",
				"pod", p.pod.Name, "namespace", p.pod.Namespace, "targetPorts", ds.pool.TargetPorts)
		}
		added := false
		var podErrs []error
		for _, meta := range p.metas {
			created, err := ds.upsertEndpoint(ctx, meta, stale)
			if err != nil {
				podErrs = append(podErrs, err)
				continue
			}
			if created {
				added = true
			}
		}
		if len(podErrs) == 0 {
			if added {
				logger.V(logutil.DEFAULT).Info("Pod added", "name", p.pod.Name)
			} else {
				logger.V(logutil.DEFAULT).Info("Pod already exists", "name", p.pod.Name)
			}
		} else {
			errs = append(errs, podErrs...)
		}
	}

	ds.startRankWarned.Range(func(k, _ any) bool {
		if name, ok := k.(string); ok && !livePods.Has(name) {
			ds.startRankWarned.Delete(k)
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
// from fwkdl.DataParallelSizeLocalAnnotation, the global data-parallel rank of its first rank,
// and whether the pod containers explicitly declare a start-rank flag.
// A pod without the annotation has one rank starting at 0.
func (ds *datastore) podRanks(pod *corev1.Pod, pool *datalayer.EndpointPool) (ranksPerPort, startRank int, hasCLIStartRank bool, err error) {
	value, ok := pod.GetAnnotations()[fwkdl.DataParallelSizeLocalAnnotation]
	if !ok {
		return 1, 0, false, nil
	}
	n, err := strconv.Atoi(strings.TrimSpace(value))
	if err != nil || n < 1 || n > fwkdl.MaxDataParallelSizeLocal {
		return 0, 0, false, fmt.Errorf("pod annotation %q is %q, not an integer from 1 to %d",
			fwkdl.DataParallelSizeLocalAnnotation, value, fwkdl.MaxDataParallelSizeLocal)
	}
	if n > 1 && len(pool.TargetPorts) != 1 {
		return 0, 0, false, fmt.Errorf("pod serves %d data-parallel ranks per port, which requires exactly one target port, got %d",
			n, len(pool.TargetPorts))
	}
	if n == 1 {
		return 1, 0, false, nil
	}
	startRank, err = ds.dataParallelStartRank(pod, n)
	if err != nil {
		return 0, 0, false, err
	}
	containerStartRank, hasCLI, cliErr := podutil.ContainerDataParallelStartRank(pod)
	if cliErr != nil {
		return 0, 0, false, cliErr
	}
	if hasCLI {
		if ds.startRankLabel == "" && containerStartRank > 0 {
			return 0, 0, false, fmt.Errorf("pod container sets --data-parallel-start-rank=%d, which requires --data-parallel-start-rank-label on the EPP", containerStartRank)
		}
		if ds.startRankLabel != "" && containerStartRank != startRank {
			return 0, 0, false, fmt.Errorf("pod container --data-parallel-start-rank=%d disagrees with computed start rank %d from label %q with %d ranks per port",
				containerStartRank, startRank, ds.startRankLabel, n)
		}
	}
	return n, startRank, hasCLI, nil
}

// checkGlobalRankOverlap rejects a pod whose inclusive global rank range
// [startRank, startRank+ranksPerPort-1] overlaps an already-tracked pod in the
// same non-empty LWS data-parallel group.
func (ds *datastore) checkGlobalRankOverlap(pod *corev1.Pod, startRank, ranksPerPort int) error {
	groupKey := podutil.DataParallelGroupKey(pod.GetLabels())
	if groupKey == "" {
		return nil
	}
	if startRank > math.MaxInt-(ranksPerPort-1) {
		return fmt.Errorf("pod global rank range starting at %d with %d ranks per port overflows int", startRank, ranksPerPort)
	}
	lastRank := startRank + (ranksPerPort - 1)
	var conflictErr error
	ds.pods.Range(func(_, v any) bool {
		md := v.(fwkdl.Endpoint).GetMetadata()
		if !md.RankByHeader || md.RankSpace != routing.DataParallelRankSpaceGlobal || (md.Name == pod.Name && md.ID.Namespace == pod.Namespace) {
			return true
		}
		if podutil.DataParallelGroupKey(md.Labels) != groupKey {
			return true
		}
		if md.RankIndex >= startRank && md.RankIndex <= lastRank {
			conflictErr = fmt.Errorf("%w: pod global rank %d overlaps with pod %q in data-parallel group %q", errGlobalRankOverlap, md.RankIndex, md.Name, groupKey)
			return false
		}
		return true
	})
	return conflictErr
}

// checkRankSpaceConflict rejects rank-by-header endpoints whose RankSpace disagrees
// with other tracked rank-by-header endpoints in the pool.
func (ds *datastore) checkRankSpaceConflict(rankSpace routing.DataParallelRankSpace, exempt func(*fwkdl.EndpointMetadata) bool) error {
	var conflictErr error
	ds.pods.Range(func(_, v any) bool {
		md := v.(fwkdl.Endpoint).GetMetadata()
		if !md.RankByHeader || md.RankSpace == "" || (exempt != nil && exempt(md)) {
			return true
		}
		if md.RankSpace != rankSpace {
			conflictErr = fmt.Errorf("data-parallel rank space %q conflicts with tracked endpoint %q in rank space %q", rankSpace, md.ID, md.RankSpace)
			return false
		}
		return true
	})
	return conflictErr
}

// maybeWarnUnconfiguredStartRank emits a deduplicated warning when a multi-rank pod
// carries a non-zero LWS worker-index label without --data-parallel-start-rank-label
// and without an explicit container --data-parallel-start-rank flag.
func (ds *datastore) maybeWarnUnconfiguredStartRank(ctx context.Context, pod *corev1.Pod, ranksPerPort int, hasCLIStartRank bool) {
	if ranksPerPort <= 1 || ds.startRankLabel != "" || hasCLIStartRank {
		ds.startRankWarned.Delete(pod.Name)
		return
	}
	rawIdx, ok := pod.GetLabels()[podutil.LWSWorkerIndexLabel]
	if !ok {
		ds.startRankWarned.Delete(pod.Name)
		return
	}
	workerIdx, err := strconv.Atoi(strings.TrimSpace(rawIdx))
	if err != nil || workerIdx <= 0 {
		ds.startRankWarned.Delete(pod.Name)
		return
	}
	if _, alreadyWarned := ds.startRankWarned.LoadOrStore(pod.Name, struct{}{}); !alreadyWarned {
		log.FromContext(ctx).Info("data-parallel pod has non-zero LWS worker index without --data-parallel-start-rank-label; emitting local rank space",
			"pod", pod.Name, "namespace", pod.Namespace, "label", podutil.LWSWorkerIndexLabel, "value", rawIdx)
	}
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

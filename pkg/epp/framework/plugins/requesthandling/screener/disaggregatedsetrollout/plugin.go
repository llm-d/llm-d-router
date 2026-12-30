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

package disaggregatedsetrollout

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"os"
	"slices"
	"sync"
	"sync/atomic"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/trafficsplit"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/util/rendezvous"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/util/sessionaffinity"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	podutil "github.com/llm-d/llm-d-router/pkg/epp/util/pod"
)

const (
	// PluginType is the plugin type for revision gating, strict revision
	// filtering, and revision response-header stamping.
	PluginType       = "disaggregatedset-rollout-screener"
	podExtractorType = "disaggregatedset-rollout-pod-extractor"
	setExtractorType = "disaggregatedset-rollout-set-extractor"
)

var (
	podGVK              = schema.GroupVersionKind{Group: "", Version: "v1", Kind: "Pod"}
	disaggregatedSetGVK = schema.GroupVersionKind{Group: "disaggregatedset.x-k8s.io", Version: "v1", Kind: "DisaggregatedSet"}
)

// Screener gates revisions before scheduling. ResponseHeader stamps the
// selected endpoint's revision.
type Screener struct {
	typedName                fwkplugin.TypedName
	config                   Config
	scope                    labels.Selector
	revisionHeaderName       string
	revisionLabelKey         string
	roleLabelKey             string
	revisionDecisionStateKey fwkdl.StateKey
	handle                   fwkplugin.Handle
	localRevisionDecisions   *fwkplugin.PluginState
	overflowGuard            fwksched.Filter

	// prefixCache, prefixMatchDataKey, and selections are set only when
	// affinity.prefixCache is configured.
	prefixCache        *RevisionPrefixCache
	prefixMatchDataKey fwkplugin.DataKey
	selections         *selectionFractions

	mu           sync.RWMutex
	pods         map[types.NamespacedName]podInfo
	distribution revisionDistribution
	// desiredReplicas holds, per DisaggregatedSet, the roles whose
	// status.roleStatuses[].desiredReplicas is set.
	desiredReplicas map[types.NamespacedName]map[string]int64

	// split is the active trafficSplit, guarded by mu; PrepareReconfigure
	// replaces it. Screen reads the copy in distribution.
	split *TrafficSplit

	// loggedMissingRoles holds the missing role set last logged by Screen.
	loggedMissingRoles atomic.Pointer[loggedMissingRoles]
}

type loggedMissingRoles struct {
	generation uint64
	key        string
}

type podInfo struct {
	revision string
	role     string
	// labels are the Pod's labels, so a reloaded trafficSplit.labelKey
	// applies to Pods already tracked.
	labels map[string]string
	ready  bool
}

type revisionDistribution struct {
	roleCounts        map[string]map[string]int
	shares            map[string]float64
	needsCoordination bool
	// generation increases on every rebuild so Screen can drop a stale
	// snapshot's missing roles.
	generation uint64
	// missingRoles lists the required roles with no Ready Pod in scope in
	// any revision while another role has one.
	missingRoles []string
	// waivedRoles lists the required roles the coverage check skips.
	waivedRoles []string
	// capped holds the revisions of listed classes, which overflow and the
	// cache step must not move requests into.
	capped map[string]struct{}
	// podShares are the Ready-Pod-count shares before the split.
	podShares map[string]float64
	// split is the trafficSplit these shares were computed with, and
	// routeShares[i] the podShares of the revisions split.Routes[i] targets.
	split       *TrafficSplit
	routeShares []map[string]float64
}

var (
	_ fwkplugin.Plugin                       = (*Screener)(nil)
	_ fwkplugin.ConsumerPlugin               = (*Screener)(nil)
	_ fwkrh.Screener                         = (*Screener)(nil)
	_ fwkrh.TrustedRoutingHeaderScreener     = (*Screener)(nil)
	_ fwkrh.ResponseHeaderProcessor          = (*Screener)(nil)
	_ fwkrh.ImmediateResponseHeaderProcessor = (*Screener)(nil)
	_ fwkdl.Registrant                       = (*Screener)(nil)
	_ fwkdl.NotificationExtractor            = (*podNotificationHandler)(nil)
	_ fwkdl.NotificationExtractor            = (*disaggregatedSetNotificationHandler)(nil)
)

// ConfigParser decodes the parameters for the config loader, which reads the
// overflow guard's pluginRef to create the guard before the Screener.
func ConfigParser(parameters *json.Decoder, _ fwkplugin.Handle) (any, error) {
	config := &Config{}
	if parameters == nil {
		return config, nil
	}
	if err := parameters.Decode(config); err != nil {
		return nil, fmt.Errorf("decode disaggregatedset-rollout-screener parameters: %w", err)
	}
	return config, nil
}

// Factory creates a disaggregatedset-rollout-screener from normal plugin parameters.
func Factory(name string, parameters *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
	if name == "" {
		name = PluginType
	}
	if parameters == nil {
		return nil, errors.New("disaggregatedset-rollout-screener requires parameters")
	}
	parsed, err := ConfigParser(parameters, handle)
	if err != nil {
		return nil, err
	}
	config := *parsed.(*Config)
	if err := config.Validate(); err != nil {
		return nil, err
	}
	scope, err := labels.Parse(config.Scope.LabelSelector)
	if err != nil {
		return nil, fmt.Errorf("parse scope.labelSelector: %w", err)
	}
	registerMetrics()
	screener := newScreener(name, config, scope, handle)
	if err := screener.resolveOverflowGuard(); err != nil {
		return nil, err
	}
	return screener, nil
}

func newScreener(name string, config Config, scope labels.Selector, handle fwkplugin.Handle) *Screener {
	revisionHeaderName := ""
	revisionLabelKey := ""
	roleLabelKey := ""
	if config.RevisionGating != nil {
		revisionHeaderName = config.RevisionGating.RevisionHeaderName
		revisionLabelKey = config.RevisionGating.RevisionLabelKey
		roleLabelKey = config.RevisionGating.RoleLabelKey
	}
	screener := &Screener{
		typedName:                fwkplugin.TypedName{Type: PluginType, Name: name},
		config:                   config,
		scope:                    scope,
		revisionHeaderName:       revisionHeaderName,
		revisionLabelKey:         revisionLabelKey,
		roleLabelKey:             roleLabelKey,
		revisionDecisionStateKey: fwkdl.StateKey("disaggregatedset-rollout:" + name),
		handle:                   handle,
		localRevisionDecisions:   fwkplugin.NewPluginState(handle.Context()),
		pods:                     make(map[types.NamespacedName]podInfo),
		desiredReplicas:          make(map[types.NamespacedName]map[string]int64),
	}
	screener.split = config.RevisionGating.trafficSplit()
	screener.distribution.split = screener.split
	// One entry per route before the first Pod notification, so a routed
	// request at startup finds no revision instead of an index out of range.
	screener.distribution.routeShares = routeShares(nil, nil, screener.split)
	if config.RevisionGating.affinityMode() == AffinityModePrefix && config.RevisionGating.Affinity.PrefixCache != nil {
		screener.prefixCache = config.RevisionGating.Affinity.PrefixCache
		screener.prefixMatchDataKey = attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(screener.prefixCache.ProducerName)
		screener.selections = newSelectionFractions()
	}
	return screener
}

func (c *Screener) TypedName() fwkplugin.TypedName { return c.typedName }

// TrustedRoutingHeaderName is the configured revision header.
func (c *Screener) TrustedRoutingHeaderName() string { return c.revisionHeaderName }

// Consumes declares the request attributes named by affinity sources when
// prefix affinity is enabled, requires PrefixCacheMatchInfo when
// affinity.prefixCache is set, so the prefix cache producer and the tokenizer
// it needs run during request handling, before this Screener, and declares
// what the overflow guard consumes.
func (c *Screener) Consumes() fwkplugin.DataDependencies {
	deps := fwkplugin.DataDependencies{}
	if c.config.RevisionGating.affinityMode() == AffinityModePrefix {
		deps = sessionaffinity.SourcesConsumes(c.config.RevisionGating.Affinity.Sources)
		if c.prefixCache != nil {
			deps.Required = map[fwkplugin.DataKey]any{c.prefixMatchDataKey: attrprefix.PrefixCacheMatchInfo{}}
		}
	}
	// The overflow guard runs inside Screen, on the endpoints scoped to this
	// declaration, so it reads through what the Screener declares.
	if c.overflowGuard != nil {
		deps = rendezvous.MergeGuardConsumes(deps, c.overflowGuard)
	}
	return deps
}

// RegisterDependencies requests the framework-owned core/v1 Pod notification
// source, and the DisaggregatedSet source when waiveScaledToZero is set, scoped
// to the NAMESPACE env var so a namespaced Role can grant it. No
// controller-runtime Manager or Kubernetes client enters the plugin.
func (c *Screener) RegisterDependencies(registrar fwkdl.Registrar) error {
	if !c.config.RevisionGating.Active() {
		return nil
	}
	handler := &podNotificationHandler{screener: c}
	if err := registrar.Register(fwkdl.PendingRegistration{
		Owner:      c.typedName,
		SourceType: sourcenotifications.NotificationSourceType,
		Extractor:  handler,
		DefaultSource: sourcenotifications.NewK8sNotificationSource(
			sourcenotifications.NotificationSourceType,
			c.typedName.Name+"/pod",
			podGVK,
		),
	}); err != nil {
		return err
	}
	if !c.config.RevisionGating.WaiveScaledToZero {
		return nil
	}
	return registrar.Register(fwkdl.PendingRegistration{
		Owner:      c.typedName,
		SourceType: sourcenotifications.NotificationSourceType,
		Extractor:  &disaggregatedSetNotificationHandler{screener: c},
		DefaultSource: sourcenotifications.NewK8sNotificationSource(
			sourcenotifications.NotificationSourceType,
			c.typedName.Name+"/disaggregatedset",
			disaggregatedSetGVK,
			sourcenotifications.WithNamespace(os.Getenv("NAMESPACE")),
		),
	})
}

// ResponseHeader stamps the selected revision after the upstream endpoint
// begins responding.
func (c *Screener) ResponseHeader(_ context.Context, _ *fwksched.InferenceRequest, response *fwkrh.Response, endpoint *fwkdl.EndpointMetadata) {
	if response == nil {
		return
	}
	c.stampRevisionHeader(response.Headers, endpoint)
}

// ImmediateResponseHeader stamps the selected revision on responses the EPP
// sends itself after scheduling picks an endpoint, such as conditional-decode
// 204 answers and post-scheduling 412 rejections.
func (c *Screener) ImmediateResponseHeader(_ context.Context, _ *fwksched.InferenceRequest, headers map[string]string, endpoint *fwkdl.EndpointMetadata) {
	c.stampRevisionHeader(headers, endpoint)
}

func (c *Screener) stampRevisionHeader(headers map[string]string, endpoint *fwkdl.EndpointMetadata) {
	if endpoint == nil || headers == nil || c.revisionHeaderName == "" || c.revisionLabelKey == "" {
		return
	}
	if revision := endpoint.Labels[c.revisionLabelKey]; revision != "" {
		headers[c.revisionHeaderName] = revision
	}
}

type podNotificationHandler struct {
	screener *Screener
}

func (h *podNotificationHandler) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: podExtractorType, Name: h.screener.typedName.Name + "/pod"}
}

func (h *podNotificationHandler) GVK() schema.GroupVersionKind { return podGVK }

func (h *podNotificationHandler) Extract(_ context.Context, event fwkdl.NotificationEvent) error {
	if event.Object == nil {
		return nil
	}
	key := types.NamespacedName{Name: event.Object.GetName(), Namespace: event.Object.GetNamespace()}
	if event.Type == fwkdl.EventDelete {
		h.screener.removePod(key)
		return nil
	}

	pod := &corev1.Pod{}
	if err := runtime.DefaultUnstructuredConverter.FromUnstructured(event.Object.Object, pod); err != nil {
		return fmt.Errorf("convert Pod notification %s: %w", key, err)
	}
	if !h.screener.tracksPod(pod) {
		h.screener.removePod(key)
		return nil
	}

	h.screener.mu.Lock()
	h.screener.pods[key] = podInfo{
		revision: pod.Labels[h.screener.revisionLabelKey],
		role:     pod.Labels[h.screener.roleLabelKey],
		labels:   pod.Labels,
		ready:    podutil.IsPodReady(pod),
	}
	h.screener.rebuildDistributionLocked()
	h.screener.mu.Unlock()
	return nil
}

type disaggregatedSetNotificationHandler struct {
	screener *Screener
}

func (h *disaggregatedSetNotificationHandler) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: setExtractorType, Name: h.screener.typedName.Name + "/disaggregatedset"}
}

func (h *disaggregatedSetNotificationHandler) GVK() schema.GroupVersionKind {
	return disaggregatedSetGVK
}

// Extract records each role's desiredReplicas. A role with none recorded has an
// unknown target and stays required.
func (h *disaggregatedSetNotificationHandler) Extract(ctx context.Context, event fwkdl.NotificationEvent) error {
	if event.Object == nil {
		return nil
	}
	key := types.NamespacedName{Name: event.Object.GetName(), Namespace: event.Object.GetNamespace()}
	desired := make(map[string]int64)
	if event.Type != fwkdl.EventDelete {
		statuses, _, err := unstructured.NestedSlice(event.Object.Object, "status", "roleStatuses")
		if err != nil {
			// No error is returned: a retry cannot fix the object and would hold
			// readiness. A previously seen count must not linger.
			log.FromContext(ctx).Error(err, "Unreadable status.roleStatuses; keeping every role required", "disaggregatedSet", key)
		}
		for _, item := range statuses {
			status, _ := item.(map[string]any)
			role, _, _ := unstructured.NestedString(status, "name")
			if replicas, found, _ := unstructured.NestedInt64(status, "desiredReplicas"); found && replicas >= 0 {
				desired[role] = replicas
			}
		}
	}

	h.screener.mu.Lock()
	defer h.screener.mu.Unlock()
	// Status changes often for reasons other than the counts.
	if maps.Equal(h.screener.desiredReplicas[key], desired) {
		return nil
	}
	if len(desired) == 0 {
		delete(h.screener.desiredReplicas, key)
	} else {
		h.screener.desiredReplicas[key] = desired
	}
	h.screener.rebuildDistributionLocked()
	return nil
}

func (c *Screener) tracksPod(pod *corev1.Pod) bool {
	if pod == nil || !c.config.RevisionGating.Active() {
		return false
	}
	if !c.scope.Matches(labels.Set(pod.Labels)) {
		return false
	}
	return pod.Labels[c.revisionLabelKey] != "" && pod.Labels[c.roleLabelKey] != ""
}

func (c *Screener) removePod(key types.NamespacedName) {
	c.mu.Lock()
	delete(c.pods, key)
	c.rebuildDistributionLocked()
	c.mu.Unlock()
}

func (c *Screener) rebuildDistributionLocked() {
	var requiredRoles []string
	var mode GatingMode
	var shareRole string
	if c.config.RevisionGating.Active() {
		requiredRoles = c.config.RevisionGating.RequiredRoles
		mode = c.config.RevisionGating.Mode
		shareRole = c.config.RevisionGating.ShareRole
	}
	roleCounts := make(map[string]map[string]int)
	observedRevisions := make(map[string]struct{})
	classes := make(map[string]string)
	split := c.split
	for _, pod := range c.pods {
		// NotReady Pods announce a rollout before the new revision can receive traffic.
		observedRevisions[pod.revision] = struct{}{}
		if !pod.ready {
			continue
		}
		incrementRoleCount(roleCounts, pod)
		// Pods of one revision share a class; the smallest name keeps the
		// choice deterministic if they ever disagree.
		if split != nil {
			if class := pod.labels[split.LabelKey]; class != "" && (classes[pod.revision] == "" || class < classes[pod.revision]) {
				classes[pod.revision] = class
			}
		}
	}
	configuredRoles := requiredRoles
	requiredRoles = c.effectiveRequiredRolesLocked(configuredRoles, roleCounts)
	previous := c.distribution
	next := newRevisionDistribution(roleCounts, requiredRoles, mode, shareRole)
	for _, role := range configuredRoles {
		if !slices.Contains(requiredRoles, role) {
			next.waivedRoles = append(next.waivedRoles, role)
		}
	}
	if !slices.Equal(previous.waivedRoles, next.waivedRoles) {
		log.FromContext(c.handle.Context()).Info("Changed the required roles waived from revision coverage",
			"plugin", c.typedName.Name, "waivedRoles", next.waivedRoles, "requiredRoles", configuredRoles)
	}
	next.podShares = next.shares
	next.shares = applyTrafficSplit(next.shares, classes, split)
	next.capped = listedRevisions(classes, split)
	next.split = split
	next.routeShares = routeShares(next.podShares, classes, split)
	next.needsCoordination = c.config.RevisionGating.coordinationEnabled() && len(observedRevisions) > 1
	next.missingRoles = missingRoles(roleCounts, requiredRoles)
	next.generation = previous.generation + 1
	c.distribution = next
	recordRevisionGatingShares(c.typedName.Name, mode, previous, c.distribution)
}

// effectiveRequiredRolesLocked returns the roles a revision needs a Ready Pod
// for. With waiveScaledToZero, and only while no revision covers every required
// role, it drops the roles with no Ready Pod and then, if still no revision is
// covered, the roles at desiredReplicas 0. When every required role is at
// desiredReplicas 0, none is dropped. A role is dropped only if every
// DisaggregatedSet owning an in-scope Pod reports its count; a Pod without the
// set name label makes every count unknown.
func (c *Screener) effectiveRequiredRolesLocked(required []string, roleCounts map[string]map[string]int) []string {
	if !c.config.RevisionGating.WaiveScaledToZero || anyCovered(roleCounts, required) {
		return required
	}
	sets := make(map[types.NamespacedName]struct{})
	for key, pod := range c.pods {
		sets[types.NamespacedName{Namespace: key.Namespace, Name: pod.labels[DefaultSetNameLabel]}] = struct{}{}
	}
	if len(sets) == 0 {
		return required
	}
	everySet := func(role string, match func(replicas int64) bool) bool {
		for set := range sets {
			if replicas, known := c.desiredReplicas[set][role]; !known || !match(replicas) {
				return false
			}
		}
		return true
	}
	zero := func(role string) bool {
		return everySet(role, func(replicas int64) bool { return replicas == 0 })
	}
	if !slices.ContainsFunc(required, func(role string) bool { return !zero(role) }) {
		return required
	}
	unready := missingRoles(roleCounts, required)
	kept := slices.DeleteFunc(slices.Clone(required), func(role string) bool {
		return slices.Contains(unready, role) && everySet(role, func(int64) bool { return true })
	})
	if anyCovered(roleCounts, kept) {
		return kept
	}
	return slices.DeleteFunc(kept, zero)
}

func anyCovered(roleCounts map[string]map[string]int, required []string) bool {
	for _, perRole := range roleCounts {
		if _, ok := revisionSumWeight(perRole, required); ok {
			return true
		}
	}
	return false
}

func missingRoles(roleCounts map[string]map[string]int, requiredRoles []string) []string {
	if len(roleCounts) == 0 {
		return nil
	}
	var missing []string
	for _, role := range requiredRoles {
		found := false
		for _, perRole := range roleCounts {
			if perRole[role] > 0 {
				found = true
				break
			}
		}
		if !found {
			missing = append(missing, role)
		}
	}
	return missing
}

func incrementRoleCount(counts map[string]map[string]int, pod podInfo) {
	if counts[pod.revision] == nil {
		counts[pod.revision] = make(map[string]int)
	}
	counts[pod.revision][pod.role]++
}

func newRevisionDistribution(roleCounts map[string]map[string]int, requiredRoles []string, mode GatingMode, shareRole string) revisionDistribution {
	covered := make(map[string]map[string]int, len(roleCounts))
	for revision, perRole := range roleCounts {
		if _, ok := revisionSumWeight(perRole, requiredRoles); ok {
			covered[revision] = perRole
		}
	}

	weights := make(map[string]int, len(roleCounts))
	if mode == GatingModeMaxRole {
		role := shareRole
		// A waived shareRole no longer gates coverage, so a covered revision can lack its Pods.
		if role == "" || !slices.Contains(requiredRoles, role) {
			role = dominantRole(covered, requiredRoles)
		}
		for revision, perRole := range covered {
			weights[revision] = perRole[role]
		}
	} else {
		for revision, perRole := range covered {
			weight, _ := revisionSumWeight(perRole, requiredRoles)
			weights[revision] = weight
		}
	}

	total := 0
	for _, weight := range weights {
		total += weight
	}

	shares := make(map[string]float64, len(weights))
	if total > 0 {
		for revision, weight := range weights {
			shares[revision] = float64(weight) / float64(total)
		}
	}
	return revisionDistribution{roleCounts: roleCounts, shares: shares}
}

func dominantRole(covered map[string]map[string]int, requiredRoles []string) string {
	dominant := ""
	dominantCount := -1
	for _, role := range requiredRoles {
		total := 0
		for _, perRole := range covered {
			total += perRole[role]
		}
		// RequiredRoles order resolves ties deterministically.
		if total > dominantCount {
			dominant = role
			dominantCount = total
		}
	}
	return dominant
}

func (c *Screener) distributionSnapshot() revisionDistribution {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.distribution
}

// routeShares returns, for each route, the pod-count shares of the revisions
// it targets.
func routeShares(podShares map[string]float64, classes map[string]string, split *TrafficSplit) []map[string]float64 {
	if split == nil || len(split.Routes) == 0 {
		return nil
	}
	out := make([]map[string]float64, len(split.Routes))
	for i := range split.Routes {
		for revision, share := range podShares {
			if routeTargets(split.Routes[i], classes[revision]) {
				if out[i] == nil {
					out[i] = make(map[string]float64)
				}
				out[i][revision] = share
			}
		}
	}
	return out
}

// routedShares returns the pod-count shares of the revisions in allowed that
// the first matching route targets, or nil when none matches or none is
// allowed.
func routedShares(request *fwksched.InferenceRequest, distribution revisionDistribution, allowed map[string]struct{}) map[string]float64 {
	split := distribution.split
	if split == nil || len(split.Routes) == 0 || request == nil {
		return nil
	}
	for i := range split.Routes {
		route := &split.Routes[i]
		value, _ := metadata.GetLowerCaseHeaderValue(request.Headers, route.Header)
		if !route.Matches(value) {
			continue
		}
		shares := distribution.routeShares[i]
		for revision := range shares {
			if _, ok := allowed[revision]; !ok {
				// A revision gone from this request's endpoints, such as
				// during a rollout, would leave the request no endpoint.
				return filterShares(shares, allowed)
			}
		}
		return shares
	}
	return nil
}

func filterShares(shares map[string]float64, allowed map[string]struct{}) map[string]float64 {
	var out map[string]float64
	for revision, share := range shares {
		if _, ok := allowed[revision]; ok {
			if out == nil {
				out = make(map[string]float64, len(shares))
			}
			out[revision] = share
		}
	}
	return out
}

// listedRevisions returns the revisions whose class trafficSplit lists.
func listedRevisions(classes map[string]string, split *TrafficSplit) map[string]struct{} {
	if split == nil {
		return nil
	}
	percents := split.percents(classes)
	listed := make(map[string]struct{})
	for revision, class := range classes {
		if _, ok := percents[class]; ok && class != "" {
			listed[revision] = struct{}{}
		}
	}
	return listed
}

// applyTrafficSplit gives listed classes their percent and the rest to the
// other revisions by pod-count share. Revisions at share 0 stay in the map,
// so routes and the revision header still reach them.
func applyTrafficSplit(shares map[string]float64, classes map[string]string, split *TrafficSplit) map[string]float64 {
	if split == nil || len(shares) == 0 {
		return shares
	}
	percents := split.percents(classes)
	classTotal := make(map[string]float64)
	unlisted := 0.0
	for revision, share := range shares {
		if _, listed := percents[classes[revision]]; listed && classes[revision] != "" {
			classTotal[classes[revision]] += share
		} else {
			unlisted += share
		}
	}
	pinnedPercent := 0.0
	for class := range classTotal {
		pinnedPercent += percents[class]
	}
	pinned := pinnedPercent / 100
	// Percents summing to 100 pin exactly 1, so the gap check below stays off
	// and unlisted classes get no residual share.
	if math.Abs(pinnedPercent-100) <= trafficsplit.PercentRoundoff {
		pinned = 1
	}
	if len(classTotal) == 0 {
		return shares
	}
	out := make(map[string]float64, len(shares))
	for revision, share := range shares {
		class := classes[revision]
		if _, listed := classTotal[class]; listed && class != "" {
			out[revision] = percents[class] / 100 * share / classTotal[class]
			continue
		}
		out[revision] = max(0, 1-pinned) * share / unlisted
	}
	if unlisted == 0 && pinned < 1 {
		// Only listed classes are covered and their percents leave a gap:
		// without takeOver they get no unrouted traffic; with it, all of it.
		if !split.TakeOver {
			for revision := range out {
				out[revision] = 0
			}
			return out
		}
		if pinned == 0 {
			return shares
		}
		for revision := range out {
			out[revision] /= pinned
		}
	}
	return out
}

var _ fwkplugin.Reconfigurable = (*Screener)(nil)

// PrepareReconfigure accepts a reloaded parameters block that changes only
// revisionGating.trafficSplit, and returns a function that switches to it and
// recomputes the shares from the Pods already tracked.
func (c *Screener) PrepareReconfigure(parameters *json.Decoder) (func(), error) {
	parsed, err := ConfigParser(parameters, c.handle)
	if err != nil {
		return nil, err
	}
	candidate := *parsed.(*Config)
	if err := candidate.Validate(); err != nil {
		return nil, err
	}
	same, err := equalOutsideTrafficSplit(c.config, candidate)
	if err != nil {
		return nil, err
	}
	if !same {
		return nil, fmt.Errorf("only revisionGating.trafficSplit can change while running: %w", fwkplugin.ErrStartupOnlyParameter)
	}
	split := candidate.RevisionGating.trafficSplit()
	return func() {
		c.mu.Lock()
		defer c.mu.Unlock()
		c.split = split
		c.rebuildDistributionLocked()
	}, nil
}

// equalOutsideTrafficSplit compares two validated configs, ignoring trafficSplit.
func equalOutsideTrafficSplit(a, b Config) (bool, error) {
	canonical := func(cfg Config) ([]byte, error) {
		if cfg.RevisionGating != nil {
			gating := *cfg.RevisionGating
			gating.TrafficSplit = nil
			cfg.RevisionGating = &gating
		}
		return json.Marshal(cfg)
	}
	left, err := canonical(a)
	if err != nil {
		return false, err
	}
	right, err := canonical(b)
	if err != nil {
		return false, err
	}
	return bytes.Equal(left, right), nil
}

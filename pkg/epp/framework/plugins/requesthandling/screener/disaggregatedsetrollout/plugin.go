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
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/util/rendezvous"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/util/sessionaffinity"
	podutil "github.com/llm-d/llm-d-router/pkg/epp/util/pod"
)

const (
	// PluginType is the plugin type for revision gating, strict revision
	// filtering, and revision response-header stamping.
	PluginType       = "disaggregatedset-rollout-screener"
	podExtractorType = "disaggregatedset-rollout-pod-extractor"
	setExtractorType = "disaggregatedset-rollout-set-extractor"
	// setNameLabelKey is the LWS DisaggregatedSet controller's Pod label for the owning set.
	setNameLabelKey = "disaggregatedset.x-k8s.io/name"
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
	// zeroDesiredRoles holds, per DisaggregatedSet, the roles whose
	// status.roleStatuses[].desiredReplicas is exactly 0.
	zeroDesiredRoles map[types.NamespacedName]map[string]struct{}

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
	set      string
	ready    bool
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
}

var (
	_ fwkplugin.Plugin              = (*Screener)(nil)
	_ fwkplugin.ConsumerPlugin      = (*Screener)(nil)
	_ fwkrh.Screener                = (*Screener)(nil)
	_ fwkrh.ResponseHeaderProcessor = (*Screener)(nil)
	_ fwkdl.Registrant              = (*Screener)(nil)
	_ fwkdl.NotificationExtractor   = (*podNotificationHandler)(nil)
	_ fwkdl.NotificationExtractor   = (*disaggregatedSetNotificationHandler)(nil)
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
		zeroDesiredRoles:         make(map[types.NamespacedName]map[string]struct{}),
	}
	if config.RevisionGating.affinityMode() == AffinityModePrefix && config.RevisionGating.Affinity.PrefixCache != nil {
		screener.prefixCache = config.RevisionGating.Affinity.PrefixCache
		screener.prefixMatchDataKey = attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(screener.prefixCache.ProducerName)
		screener.selections = newSelectionFractions()
	}
	return screener
}

func (c *Screener) TypedName() fwkplugin.TypedName { return c.typedName }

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
// source, and the DisaggregatedSet source when waiveScaledToZero is set. No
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
		),
	})
}

// ResponseHeader stamps the selected revision after the upstream endpoint
// begins responding.
func (c *Screener) ResponseHeader(_ context.Context, _ *fwksched.InferenceRequest, response *fwkrh.Response, endpoint *fwkdl.EndpointMetadata) {
	if endpoint == nil || response == nil || response.Headers == nil {
		return
	}
	if revision := endpoint.Labels[c.revisionLabelKey]; revision != "" {
		response.Headers[c.revisionHeaderName] = revision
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
		set:      pod.Labels[setNameLabelKey],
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

// Extract records the roles whose desiredReplicas is exactly 0. An unset
// desiredReplicas means the target is unknown, so the role stays required.
func (h *disaggregatedSetNotificationHandler) Extract(ctx context.Context, event fwkdl.NotificationEvent) error {
	if event.Object == nil {
		return nil
	}
	key := types.NamespacedName{Name: event.Object.GetName(), Namespace: event.Object.GetNamespace()}
	var zero map[string]struct{}
	if event.Type != fwkdl.EventDelete {
		statuses, _, err := unstructured.NestedSlice(event.Object.Object, "status", "roleStatuses")
		if err != nil {
			// An unreadable status is unknown, so a previously seen 0 must not linger.
			// No error is returned: a retry cannot fix the object and would hold readiness.
			log.FromContext(ctx).Error(err, "Unreadable status.roleStatuses; keeping every role required", "disaggregatedSet", key)
			h.screener.mu.Lock()
			delete(h.screener.zeroDesiredRoles, key)
			h.screener.rebuildDistributionLocked()
			h.screener.mu.Unlock()
			return nil
		}
		zero = make(map[string]struct{})
		notZero := make(map[string]struct{})
		for _, item := range statuses {
			status, ok := item.(map[string]any)
			if !ok {
				continue
			}
			role, _, _ := unstructured.NestedString(status, "name")
			desired, found, err := unstructured.NestedInt64(status, "desiredReplicas")
			if role != "" && found && err == nil && desired == 0 {
				zero[role] = struct{}{}
			} else {
				notZero[role] = struct{}{}
			}
		}
		// The CRD keys roleStatuses by name; without that marker a duplicate entry
		// must not waive a role that another entry reports above 0.
		for role := range notZero {
			delete(zero, role)
		}
	}

	h.screener.mu.Lock()
	if zero == nil {
		delete(h.screener.zeroDesiredRoles, key)
	} else {
		h.screener.zeroDesiredRoles[key] = zero
	}
	h.screener.rebuildDistributionLocked()
	h.screener.mu.Unlock()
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
	if c.config.RevisionGating.Active() {
		requiredRoles = c.config.RevisionGating.RequiredRoles
		mode = c.config.RevisionGating.Mode
	}
	requiredRoles = c.requiredRolesNotScaledToZeroLocked(requiredRoles)
	roleCounts := make(map[string]map[string]int)
	observedRevisions := make(map[string]struct{})
	for _, pod := range c.pods {
		// NotReady Pods announce a rollout before the new revision can receive traffic.
		observedRevisions[pod.revision] = struct{}{}
		if !pod.ready {
			continue
		}
		incrementRoleCount(roleCounts, pod)
	}
	previous := c.distribution
	next := newRevisionDistribution(roleCounts, requiredRoles, mode)
	next.needsCoordination = c.config.RevisionGating.coordinationEnabled() && len(observedRevisions) > 1
	next.missingRoles = missingRoles(roleCounts, requiredRoles)
	next.generation = previous.generation + 1
	c.distribution = next
	recordRevisionGatingShares(c.typedName.Name, mode, previous, c.distribution)
}

// requiredRolesNotScaledToZeroLocked drops each required role that every
// DisaggregatedSet owning an in-scope Pod reports at desiredReplicas 0. A set
// with no observed object, or an in-scope Pod without the set name label,
// counts as unknown and keeps every role required.
func (c *Screener) requiredRolesNotScaledToZeroLocked(requiredRoles []string) []string {
	if !c.config.RevisionGating.Active() || !c.config.RevisionGating.WaiveScaledToZero {
		return requiredRoles
	}
	sets := make(map[types.NamespacedName]struct{})
	for key, pod := range c.pods {
		if pod.set == "" {
			return requiredRoles
		}
		sets[types.NamespacedName{Namespace: key.Namespace, Name: pod.set}] = struct{}{}
	}
	if len(sets) == 0 {
		return requiredRoles
	}
	kept := make([]string, 0, len(requiredRoles))
	for _, role := range requiredRoles {
		waived := true
		for set := range sets {
			if _, isZero := c.zeroDesiredRoles[set][role]; !isZero {
				waived = false
				break
			}
		}
		if !waived {
			kept = append(kept, role)
		}
	}
	return kept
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

func newRevisionDistribution(roleCounts map[string]map[string]int, requiredRoles []string, mode GatingMode) revisionDistribution {
	covered := make(map[string]map[string]int, len(roleCounts))
	for revision, perRole := range roleCounts {
		if _, ok := revisionSumWeight(perRole, requiredRoles); ok {
			covered[revision] = perRole
		}
	}

	weights := make(map[string]int, len(roleCounts))
	if mode == GatingModeMaxRole {
		role := dominantRole(covered, requiredRoles)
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

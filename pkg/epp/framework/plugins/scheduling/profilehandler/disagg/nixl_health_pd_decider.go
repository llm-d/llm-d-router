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

package disagg

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/utils/clock"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

const (
	// NixlHealthPDDeciderPluginType is the type-name of the nixlHealthPDDecider plugin.
	NixlHealthPDDeciderPluginType = "nixl-health-pd-decider"

	defaultNixlFailedTransfersThreshold = 5
	defaultNixlFailureWindow            = time.Minute
	defaultNixlDeclineDuration          = 30 * time.Second
	defaultNixlMaxDeclineDuration       = 5 * time.Minute
)

// NixlHealthPDDeciderConfig holds the configuration for the nixlHealthPDDecider plugin.
type NixlHealthPDDeciderConfig struct {
	// Decider names the PD decider that decides for a decode endpoint whose
	// NIXL transfers are not failing.
	Decider string `json:"decider" pluginRef:""`

	// FailedTransfersThreshold is the number of failed NIXL transfers within
	// Window that starts a decline.
	FailedTransfersThreshold *int `json:"failedTransfersThreshold,omitempty"`

	// Window is the period over which failed transfers are counted. A decline
	// that starts within Window after the previous one ended lasts one
	// DeclineDuration longer than it.
	Window *metav1.Duration `json:"window,omitempty"`

	// DeclineDuration is the length of the first decline.
	DeclineDuration *metav1.Duration `json:"declineDuration,omitempty"`

	// MaxDeclineDuration is the upper bound on the length of a decline.
	MaxDeclineDuration *metav1.Duration `json:"maxDeclineDuration,omitempty"`
}

// nixlHealthSettings are the configuration values with defaults applied.
type nixlHealthSettings struct {
	threshold          int
	window             time.Duration
	declineDuration    time.Duration
	maxDeclineDuration time.Duration
}

func (c NixlHealthPDDeciderConfig) settings() (nixlHealthSettings, error) {
	s := nixlHealthSettings{
		threshold:          defaultNixlFailedTransfersThreshold,
		window:             defaultNixlFailureWindow,
		declineDuration:    defaultNixlDeclineDuration,
		maxDeclineDuration: defaultNixlMaxDeclineDuration,
	}
	if c.FailedTransfersThreshold != nil {
		s.threshold = *c.FailedTransfersThreshold
	}
	if c.Window != nil {
		s.window = c.Window.Duration
	}
	if c.DeclineDuration != nil {
		s.declineDuration = c.DeclineDuration.Duration
	}
	if c.MaxDeclineDuration != nil {
		s.maxDeclineDuration = c.MaxDeclineDuration.Duration
	}
	if s.threshold <= 0 {
		return s, fmt.Errorf("failedTransfersThreshold must be positive, got %d", s.threshold)
	}
	if s.window <= 0 {
		return s, fmt.Errorf("window must be positive, got %s", s.window)
	}
	if s.declineDuration <= 0 {
		return s, fmt.Errorf("declineDuration must be positive, got %s", s.declineDuration)
	}
	if s.maxDeclineDuration < s.declineDuration {
		return s, fmt.Errorf("maxDeclineDuration %s must be at least declineDuration %s", s.maxDeclineDuration, s.declineDuration)
	}
	return s, nil
}

// compile-time type assertions
var (
	_ deciderPlugin           = &NixlHealthPDDecider{}
	_ plugin.ConsumerPlugin   = &NixlHealthPDDecider{}
	_ plugin.ProducerPlugin   = &NixlHealthPDDecider{}
	_ prefixMatchInfoConsumer = &NixlHealthPDDecider{}
	_ prefillPickDecider      = &NixlHealthPDDecider{}
)

// NixlHealthPDDecider declines remote prefill for a decode endpoint whose
// engine reports failed NIXL KV transfers at or above a threshold within a
// window, and otherwise returns the decision of the decider it wraps.
//
// The engine's failed-transfer counter is cumulative. The decider keeps the
// increases it observed per endpoint, so a count reached before the decider
// first evaluated an endpoint does not count toward the threshold.
type NixlHealthPDDecider struct {
	typedName plugin.TypedName
	decider   deciderPlugin
	settings  nixlHealthSettings
	clock     clock.PassiveClock

	// mu guards endpoints and every field of transferFailures except lastSeen.
	// An evaluation that finds the counter unchanged takes only the read lock.
	mu        sync.RWMutex
	endpoints map[fwkdl.ID]*transferFailures
	// lastSweep is the time of the latest scan for idle endpoints, in Unix nanoseconds.
	lastSweep atomic.Int64
}

// transferFailures is the failed-transfer history of one decode endpoint.
type transferFailures struct {
	// lastSeen is the time of the latest evaluation, in Unix nanoseconds. It is
	// written under the read lock.
	lastSeen  atomic.Int64
	lastValue float64
	// increases holds the counter increases observed within the window, oldest first.
	increases []counterIncrease
	// declineUntil is the end of the current decline, zero when not declining.
	declineUntil time.Time
	// lastDeclineEnd is the end of the previous decline.
	lastDeclineEnd time.Time
	// declines counts the declines that each started within the window after the previous one ended.
	declines int
}

type counterIncrease struct {
	at    time.Time
	count float64
}

// NixlHealthPDDeciderConfigParser parses and validates the plugin parameters.
// The returned config declares the wrapped decider as a plugin dependency.
func NixlHealthPDDeciderConfigParser(rawParameters *json.Decoder, _ plugin.Handle) (any, error) {
	config := NixlHealthPDDeciderConfig{}
	if rawParameters != nil {
		if err := rawParameters.Decode(&config); err != nil {
			return nil, fmt.Errorf("failed to parse %s plugin config: %w", NixlHealthPDDeciderPluginType, err)
		}
	}
	if config.Decider == "" {
		return nil, fmt.Errorf("%s requires the decider parameter", NixlHealthPDDeciderPluginType)
	}
	if _, err := config.settings(); err != nil {
		return nil, fmt.Errorf("%s: %w", NixlHealthPDDeciderPluginType, err)
	}
	return config, nil
}

// NixlHealthPDDeciderPluginFactory defines the factory function for creating
// a new instance of the NixlHealthPDDecider.
func NixlHealthPDDeciderPluginFactory(name string, rawParameters *json.Decoder,
	handle plugin.Handle) (plugin.Plugin, error) {
	if handle == nil {
		return nil, errors.New("plugin handle is required")
	}
	parsed, err := NixlHealthPDDeciderConfigParser(rawParameters, handle)
	if err != nil {
		return nil, err
	}
	config := parsed.(NixlHealthPDDeciderConfig)

	p := handle.Plugin(config.Decider)
	if p == nil {
		return nil, fmt.Errorf("%s: decider plugin not found: %s", NixlHealthPDDeciderPluginType, config.Decider)
	}
	decider, ok := p.(deciderPlugin)
	if !ok {
		return nil, fmt.Errorf("%s: plugin %s is not a PD decider", NixlHealthPDDeciderPluginType, config.Decider)
	}
	if err := registerMetrics(handle.Metrics()); err != nil {
		return nil, err
	}

	d, err := NewNixlHealthPDDecider(decider, config)
	if err != nil {
		return nil, err
	}
	return d.WithName(name), nil
}

// NewNixlHealthPDDecider returns a NixlHealthPDDecider that wraps decider.
// The Decider field of config is not used.
func NewNixlHealthPDDecider(decider deciderPlugin, config NixlHealthPDDeciderConfig) (*NixlHealthPDDecider, error) {
	if decider == nil {
		return nil, errors.New("decider is required")
	}
	s, err := config.settings()
	if err != nil {
		return nil, fmt.Errorf("%s: %w", NixlHealthPDDeciderPluginType, err)
	}
	return &NixlHealthPDDecider{
		typedName: plugin.TypedName{Type: NixlHealthPDDeciderPluginType, Name: NixlHealthPDDeciderPluginType},
		decider:   decider,
		settings:  s,
		clock:     clock.RealClock{},
		endpoints: map[fwkdl.ID]*transferFailures{},
	}, nil
}

// TypedName returns the typed name of the plugin.
func (d *NixlHealthPDDecider) TypedName() plugin.TypedName {
	return d.typedName
}

// WithName sets the name of the plugin.
func (d *NixlHealthPDDecider) WithName(name string) *NixlHealthPDDecider {
	d.typedName.Name = name
	return d
}

// Produces forwards the wrapped decider's produced data keys so the profile
// handler's request scope includes them.
func (d *NixlHealthPDDecider) Produces() map[plugin.DataKey]any {
	if producer, ok := d.decider.(plugin.ProducerPlugin); ok {
		return producer.Produces()
	}
	return nil
}

// Consumes declares the failed-transfer counter, optional because engines
// without the NixlConnector do not report it. The profile handler merges it
// into its own declaration, which confines the decider's reads. The wrapped
// decider's reads are not forwarded, for the reason given on
// KVCompatPDDecider.
func (d *NixlHealthPDDecider) Consumes() plugin.DataDependencies {
	return plugin.DataDependencies{
		Optional: map[plugin.DataKey]any{
			attrmetrics.NixlFailedTransfersDataKey: attrmetrics.ScalarMetricValue(0),
		},
	}
}

func (d *NixlHealthPDDecider) prefixMatchInfoDataKey() plugin.DataKey {
	if consumer, ok := d.decider.(prefixMatchInfoConsumer); ok {
		return consumer.prefixMatchInfoDataKey()
	}
	return attrprefix.PrefixCacheMatchInfoDataKey
}

func (d *NixlHealthPDDecider) disaggregate(ctx context.Context, request *scheduling.InferenceRequest, endpoint scheduling.Endpoint) bool {
	if endpoint != nil && endpoint.GetMetadata() != nil && d.declining(ctx, endpoint) {
		recordNixlHealthDeclined(d.typedName.Name)
		log.FromContext(ctx).V(logging.DEBUG).Info("NIXL transfers failing on decode endpoint, serving decode-only",
			"endpoint", endpoint.GetMetadata().ID)
		return false
	}
	return d.decider.disaggregate(ctx, request, endpoint)
}

// acceptPrefillPick returns the answer of the wrapped decider.
func (d *NixlHealthPDDecider) acceptPrefillPick(ctx context.Context, decodeEndpoint, prefillEndpoint scheduling.Endpoint) bool {
	return acceptPrefillPick(ctx, d.decider, decodeEndpoint, prefillEndpoint)
}

// declining reports whether remote prefill is declined for the endpoint.
func (d *NixlHealthPDDecider) declining(ctx context.Context, endpoint scheduling.Endpoint) bool {
	value, ok := attrmetrics.ReadScalarMetricValue(endpoint, attrmetrics.NixlFailedTransfersDataKey)
	if !ok {
		return false
	}
	id := endpoint.GetMetadata().ID
	now := d.clock.Now()
	if now.UnixNano()-d.lastSweep.Load() >= int64(d.settings.window) {
		d.forgetIdleEndpoints(now)
	}

	d.mu.RLock()
	f, seen := d.endpoints[id]
	if seen && float64(value) == f.lastValue && (f.declineUntil.IsZero() || now.Before(f.declineUntil)) {
		f.lastSeen.Store(now.UnixNano())
		declining := !f.declineUntil.IsZero()
		d.mu.RUnlock()
		return declining
	}
	d.mu.RUnlock()
	return d.observe(ctx, endpoint, now)
}

// observe records a changed counter value, or the end of a decline, and
// reports whether remote prefill is declined for the endpoint.
func (d *NixlHealthPDDecider) observe(ctx context.Context, endpoint scheduling.Endpoint, now time.Time) bool {
	id := endpoint.GetMetadata().ID
	d.mu.Lock()
	// A value read before the lock can be older than the value another request
	// recorded, and would be taken for a restart, or after a restart for new
	// failures.
	counter, ok := attrmetrics.ReadScalarMetricValue(endpoint, attrmetrics.NixlFailedTransfersDataKey)
	if !ok {
		d.mu.Unlock()
		return false
	}
	value := float64(counter)
	f, seen := d.endpoints[id]
	if !seen {
		f = &transferFailures{lastValue: value}
		f.lastSeen.Store(now.UnixNano())
		d.endpoints[id] = f
		d.mu.Unlock()
		return false
	}
	f.lastSeen.Store(now.UnixNano())

	wasDeclining := !f.declineUntil.IsZero()
	restarted := value < f.lastValue
	switch {
	case restarted:
		// The engine restarted and its counter started again from zero. The
		// failures and declines recorded before the restart no longer apply.
		f.increases = f.increases[:0]
		f.declineUntil = time.Time{}
		f.lastDeclineEnd = time.Time{}
		f.declines = 0
		if value > 0 {
			f.increases = append(f.increases, counterIncrease{at: now, count: value})
		}
	case value > f.lastValue && !wasDeclining:
		f.increases = append(f.increases, counterIncrease{at: now, count: value - f.lastValue})
	}
	// An increase seen while declining comes from transfers that started
	// before the decline, so it is not counted.
	f.lastValue = value

	if wasDeclining && !restarted && !now.Before(f.declineUntil) {
		f.lastDeclineEnd = f.declineUntil
		f.declineUntil = time.Time{}
	}
	resumed := wasDeclining && f.declineUntil.IsZero()

	var recent float64
	var duration time.Duration
	if f.declineUntil.IsZero() {
		recent = f.recent(now, d.settings.window)
		if recent >= float64(d.settings.threshold) {
			duration = d.startDecline(f, now)
		}
	}
	declining := !f.declineUntil.IsZero()
	declines := f.declines
	d.mu.Unlock()

	logger := log.FromContext(ctx)
	if resumed {
		reason := "decline ended"
		if restarted {
			reason = "engine restarted"
		}
		logger.Info("Resuming remote prefill for the decode endpoint", "endpoint", id, "reason", reason)
	}
	if duration > 0 {
		logger.Info("NIXL failed transfers reached the threshold, declining remote prefill for the decode endpoint",
			"endpoint", id, "failedTransfers", recent, "threshold", d.settings.threshold, "window", d.settings.window,
			"declineDuration", duration, "consecutiveDeclines", declines)
	}
	return declining
}

// startDecline starts a decline for the endpoint and returns its length. The
// caller holds d.mu.
func (d *NixlHealthPDDecider) startDecline(f *transferFailures, now time.Time) time.Duration {
	consecutive := !f.lastDeclineEnd.IsZero() && now.Sub(f.lastDeclineEnd) <= d.settings.window
	switch {
	case !consecutive:
		f.declines = 1
	case time.Duration(f.declines)*d.settings.declineDuration < d.settings.maxDeclineDuration:
		f.declines++
	}
	duration := min(time.Duration(f.declines)*d.settings.declineDuration, d.settings.maxDeclineDuration)
	f.declineUntil = now.Add(duration)
	f.increases = f.increases[:0]
	return duration
}

// forgetIdleEndpoints drops the history of endpoints that were not evaluated
// within the window and whose last decline ended more than a window ago, such
// as replaced pods. It scans at most once per window.
func (d *NixlHealthPDDecider) forgetIdleEndpoints(now time.Time) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if now.UnixNano()-d.lastSweep.Load() < int64(d.settings.window) {
		return
	}
	d.lastSweep.Store(now.UnixNano())
	cutoff := now.Add(-d.settings.window).UnixNano()
	for id, f := range d.endpoints {
		if f.lastSeen.Load() > cutoff {
			continue
		}
		end := f.lastDeclineEnd
		if !f.declineUntil.IsZero() {
			end = f.declineUntil
		}
		if !end.IsZero() && now.Sub(end) <= d.settings.window {
			continue
		}
		delete(d.endpoints, id)
	}
}

// recent drops the increases older than the window ending at now and returns
// the sum of the rest.
func (f *transferFailures) recent(now time.Time, window time.Duration) float64 {
	cutoff := now.Add(-window)
	expired := 0
	for expired < len(f.increases) && !f.increases[expired].at.After(cutoff) {
		expired++
	}
	f.increases = f.increases[expired:]

	var sum float64
	for _, increase := range f.increases {
		sum += increase.count
	}
	return sum
}

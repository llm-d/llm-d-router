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

package datalayer

import (
	"context"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/runtime/schema"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	extractormocks "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
)

func TestRuntimeConfigureWithNilExtractor(t *testing.T) {
	logger := newTestLogger(t)
	r := NewRuntime(1)

	cfg := &Config{
		Sources: []DataSourceConfig{
			{
				Plugin:     &mocks.MetricsDataSource{},
				Extractors: nil, // nil extractors should be allowed
			},
		},
	}

	err := r.Configure(cfg, logger)
	assert.NoError(t, err, "Configure should succeed with nil extractors")
}

func TestRuntimeConfigureDuplicateGVKFails(t *testing.T) {
	logger := newTestLogger(t)
	r := NewRuntime(1)

	// Two notification sources with the same GVK must fail at Configure.
	gvk := schema.GroupVersionKind{Group: "", Version: "v1", Kind: "Pod"}
	src1 := mocks.NewNotificationSource("test", "source1", gvk)
	src2 := mocks.NewNotificationSource("test", "source2", gvk)

	cfg := &Config{
		Sources: []DataSourceConfig{
			{Plugin: src1, Extractors: nil},
			{Plugin: src2, Extractors: nil},
		},
	}

	err := r.Configure(cfg, logger)
	assert.Error(t, err, "Configure should fail with duplicate GVK")
	assert.Contains(t, err.Error(), "duplicate", "Error should mention duplicate GVK")
}

// NotificationSource and EndpointSource dispatch sites type-assert the
// extractor without checking ok. A mismatched extractor type would panic at
// the first event or be silently ignored at dispatch. Configure must catch it.
func TestRuntimeConfigure_NotificationSource_RequiresNotificationExtractor(t *testing.T) {
	logger := newTestLogger(t)
	r := NewRuntime(1)

	gvk := schema.GroupVersionKind{Group: "", Version: "v1", Kind: "Pod"}
	src := mocks.NewNotificationSource("notif-src", "notif", gvk)
	// A polling extractor is NOT a NotificationExtractor.
	wrongExt := extractormocks.NewPollingExtractor("polling-ext")

	cfg := &Config{
		Sources: []DataSourceConfig{
			{Plugin: src, Extractors: []fwkplugin.Plugin{wrongExt}},
		},
	}

	err := r.Configure(cfg, logger)
	require.Error(t, err, "Configure must reject a non-NotificationExtractor for a notification source")
	assert.Contains(t, err.Error(), "NotificationExtractor")
}

func TestRuntimeConfigure_EndpointSource_RequiresEndpointExtractor(t *testing.T) {
	logger := newTestLogger(t)
	r := NewRuntime(1)

	src := notifications.NewEndpointDataSource("endpoint-src", "endpoint")
	wrongExt := extractormocks.NewPollingExtractor("polling-ext")

	cfg := &Config{
		Sources: []DataSourceConfig{
			{Plugin: src, Extractors: []fwkplugin.Plugin{wrongExt}},
		},
	}

	err := r.Configure(cfg, logger)
	require.Error(t, err, "Configure must reject a non-EndpointExtractor for an endpoint source")
	assert.Contains(t, err.Error(), "EndpointExtractor")
}

// multiVariantSource implements two variant interfaces. The registerSource
// type-switch routes by first match; without an explicit guard the source
// would silently land in whichever case comes first.
type multiVariantSource struct {
	typedName fwkplugin.TypedName
	gvk       schema.GroupVersionKind
}

func (m *multiVariantSource) TypedName() fwkplugin.TypedName                     { return m.typedName }
func (m *multiVariantSource) GVK() schema.GroupVersionKind                       { return m.gvk }
func (m *multiVariantSource) Dispatch(_ context.Context, _ fwkdl.Endpoint) error { return nil }
func (m *multiVariantSource) AppendExtractor(_ fwkplugin.Plugin) error           { return nil }
func (m *multiVariantSource) Interval() time.Duration                            { return 0 }
func (m *multiVariantSource) Notify(_ context.Context, event fwkdl.NotificationEvent) (*fwkdl.NotificationEvent, error) {
	// Body never runs in this test. Configure rejects the source for
	// implementing multiple variants before any Notify call. Echo the
	// event so the return satisfies nilnil.
	return &event, nil
}

func TestRuntimeConfigure_SourceImplementingMultipleVariants_Rejected(t *testing.T) {
	logger := newTestLogger(t)
	r := NewRuntime(1)

	src := &multiVariantSource{
		typedName: fwkplugin.TypedName{Type: "ambiguous", Name: "ambiguous"},
		gvk:       schema.GroupVersionKind{Group: "", Version: "v1", Kind: "Pod"},
	}

	cfg := &Config{
		Sources: []DataSourceConfig{{Plugin: src}},
	}

	err := r.Configure(cfg, logger)
	require.Error(t, err, "a source that implements multiple variant interfaces must be rejected")
	assert.Contains(t, err.Error(), "multiple variant")
}

// intervalMockSource wraps MetricsDataSource with a configurable Interval.
type intervalMockSource struct {
	mocks.MetricsDataSource
	interval time.Duration
}

func (s *intervalMockSource) Interval() time.Duration { return s.interval }

func TestRuntimeConfigure_NonMultipleIntervalRounds(t *testing.T) {
	logger := newTestLogger(t)
	r := NewRuntime(50 * time.Millisecond)

	cfg := &Config{
		Sources: []DataSourceConfig{{
			Plugin: &intervalMockSource{interval: 75 * time.Millisecond},
		}},
	}

	require.NoError(t, r.Configure(cfg, logger))
	dispatchers := r.dispatchers.Dispatchers()
	require.Len(t, dispatchers, 1)
	for _, d := range dispatchers {
		id, ok := d.(*intervalDispatcher)
		require.True(t, ok, "expected intervalDispatcher wrapper")
		assert.Equal(t, 2, id.period) // 75ms rounds to 100ms = 2 ticks
	}
}

func TestRuntimeConfigure_SourceIntervalStoredAsPeriodTicks(t *testing.T) {
	logger := newTestLogger(t)
	r := NewRuntime(50 * time.Millisecond)

	cfg := &Config{
		Sources: []DataSourceConfig{{
			Plugin: &intervalMockSource{interval: time.Second},
		}},
	}

	require.NoError(t, r.Configure(cfg, logger))
	dispatchers := r.dispatchers.Dispatchers()
	require.Len(t, dispatchers, 1)
	for _, d := range dispatchers {
		id, ok := d.(*intervalDispatcher)
		require.True(t, ok, "expected intervalDispatcher wrapper")
		assert.Equal(t, 20, id.period) // 1s / 50ms = 20 ticks
	}
}

func TestNewRuntime_ClampsPollingIntervalToMinimum(t *testing.T) {
	r := NewRuntime(10 * time.Millisecond)
	assert.Equal(t, defaultRefreshInterval, r.pollingInterval)
}

func TestRuntimeConfigure_LowersBaseTickToSmallestInterval(t *testing.T) {
	logger := newTestLogger(t)
	r := NewRuntime(5 * time.Second)

	fast := &intervalMockSource{
		MetricsDataSource: *mocks.NewDataSource(fwkplugin.TypedName{Type: "test", Name: "fast-src"}),
		interval:          time.Second,
	}
	slow := &intervalMockSource{
		MetricsDataSource: *mocks.NewDataSource(fwkplugin.TypedName{Type: "test", Name: "slow-src"}),
		interval:          5 * time.Second,
	}

	cfg := &Config{
		Sources: []DataSourceConfig{
			{Plugin: fast},
			{Plugin: slow},
		},
	}

	require.NoError(t, r.Configure(cfg, logger))
	assert.Equal(t, time.Second, r.pollingInterval)

	dispatchers := r.dispatchers.Dispatchers()
	d, ok := dispatchers["slow-src"]
	require.True(t, ok)
	id, ok := d.(*intervalDispatcher)
	require.True(t, ok, "slow source should be wrapped")
	assert.Equal(t, 5, id.period) // 5s / 1s base = 5 ticks
}

// TestPollingIntervalsMatchConfigure verifies that PollingIntervals reports the
// interval at which Configure dispatches each polling source.
func TestPollingIntervalsMatchConfigure(t *testing.T) {
	type source struct {
		name     string
		interval time.Duration
	}
	tests := []struct {
		name            string
		pollingInterval time.Duration
		sources         []source
		want            map[string]time.Duration
	}{
		{
			name:            "default_base_tick",
			pollingInterval: 50 * time.Millisecond,
			sources:         []source{{"every-tick", 0}, {"rounded", 75 * time.Millisecond}, {"slow", time.Second}},
			want: map[string]time.Duration{
				"every-tick": 50 * time.Millisecond, "rounded": 100 * time.Millisecond, "slow": time.Second,
			},
		},
		{
			name:            "lowered_base_tick",
			pollingInterval: 5 * time.Second,
			sources:         []source{{"every-tick", 0}, {"fast", time.Second}},
			want:            map[string]time.Duration{"every-tick": time.Second, "fast": time.Second},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := &Config{}
			for _, src := range tc.sources {
				cfg.Sources = append(cfg.Sources, DataSourceConfig{Plugin: &intervalMockSource{
					MetricsDataSource: *mocks.NewDataSource(fwkplugin.TypedName{Type: "test", Name: src.name}),
					interval:          src.interval,
				}})
			}
			require.Equal(t, tc.want, PollingIntervals(cfg, tc.pollingInterval))

			r := NewRuntime(tc.pollingInterval)
			require.NoError(t, r.Configure(cfg, newTestLogger(t)))
			dispatched := map[string]time.Duration{}
			for name, d := range r.dispatchers.Dispatchers() {
				period := 1
				if id, ok := d.(*intervalDispatcher); ok {
					period = id.period
				}
				dispatched[name] = time.Duration(period) * r.pollingInterval
			}
			require.Equal(t, tc.want, dispatched)
		})
	}
}

type singleSourcePollingExtractor struct {
	*extractormocks.Extractor
	single bool
}

func (e singleSourcePollingExtractor) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "single-ext", Name: e.Extractor.TypedName().Name}
}
func (e singleSourcePollingExtractor) RequiresSingleSource() bool { return e.single }

func TestRuntimeConfigure_DuplicatePollingExtractorBinding(t *testing.T) {
	ex := func(p ...fwkplugin.Plugin) []fwkplugin.Plugin { return p }
	stateless := extractormocks.NewPollingExtractor("models-data-extractor")
	optOut := singleSourcePollingExtractor{extractormocks.NewPollingExtractor("opt-out-ext"), false}
	shared := singleSourcePollingExtractor{extractormocks.NewPollingExtractor("shared-ext"), true}
	override := singleSourcePollingExtractor{extractormocks.NewPollingExtractor("override-ext"), true}
	specB := singleSourcePollingExtractor{extractormocks.NewPollingExtractor("spec-b"), true}
	type srcSpec struct {
		srcType, name string
		exts          []fwkplugin.Plugin
	}
	type pendSpec struct {
		owner, srcType, defName string
		ext                     fwkplugin.Plugin
	}
	for _, tc := range []struct {
		name    string
		sources []srcSpec
		pending []pendSpec
		wantErr error
	}{
		{"stateless_shared_across_two_sources_allowed", []srcSpec{{"poll-a", "src-a", ex(stateless)}, {"poll-b", "src-b", ex(stateless)}}, nil, nil},
		{"requires_single_false_shared_across_two_sources_allowed", []srcSpec{{"poll-a", "src-a", ex(optOut)}, {"poll-b", "src-b", ex(optOut)}}, nil, nil},
		{"same_default_pending_extractors_on_one_source_allowed", nil, []pendSpec{
			{"first", "models-src", "models-data-source", extractormocks.NewPollingExtractor("models-data-extractor")},
			{"second", "models-src", "models-data-source", extractormocks.NewPollingExtractor("models-data-extractor")},
		}, nil},
		{"restricted_pending_yields_to_user_override_on_second_source", []srcSpec{{"poll-a", "src-a", ex(shared)}, {"poll-b", "src-b", ex(override)}}, []pendSpec{{"b", "poll-b", "", shared}}, nil},
		{"restricted_separate_named_instances_allowed", []srcSpec{{"poll-a", "src-a", ex(shared)}, {"poll-b", "src-b", ex(specB)}}, nil, nil},
		{"restricted_two_configured_sources_rejected", []srcSpec{{"poll-a", "src-a", ex(shared)}, {"poll-b", "src-b", ex(shared)}}, nil, ErrDuplicateExtractorBinding},
		{"restricted_configured_and_pending_rejected", []srcSpec{{"poll-a", "src-a", ex(shared)}, {"poll-b", "src-b", nil}}, []pendSpec{{"p", "poll-b", "", shared}}, ErrDuplicateExtractorBinding},
		{"restricted_two_pending_sources_rejected", []srcSpec{{"poll-a", "src-a", nil}, {"poll-b", "src-b", nil}}, []pendSpec{{"a", "poll-a", "", shared}, {"b", "poll-b", "", shared}}, ErrDuplicateExtractorBinding},
		{"restricted_configured_and_auto_created_default_rejected", []srcSpec{{"poll-a", "src-a", ex(shared)}}, []pendSpec{{"b", "poll-b", "def-b", shared}}, ErrDuplicateExtractorBinding},
		{"restricted_two_auto_created_defaults_rejected", nil, []pendSpec{{"a", "poll-a", "def-a", shared}, {"b", "poll-b", "def-b", shared}}, ErrDuplicateExtractorBinding},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := NewRuntime(0)
			for _, p := range tc.pending {
				reg := fwkdl.PendingRegistration{Owner: fwkplugin.TypedName{Type: "owner", Name: p.owner}, SourceType: p.srcType, Extractor: p.ext}
				if p.defName != "" {
					reg.DefaultSource = mocks.NewDataSource(fwkplugin.TypedName{Type: p.srcType, Name: p.defName})
				}
				require.NoError(t, r.Register(reg))
			}
			var cfg *Config
			if len(tc.sources) > 0 {
				cfg = &Config{Sources: make([]DataSourceConfig, 0, len(tc.sources))}
				for _, s := range tc.sources {
					cfg.Sources = append(cfg.Sources, DataSourceConfig{Plugin: mocks.NewDataSource(fwkplugin.TypedName{Type: s.srcType, Name: s.name}), Extractors: s.exts})
				}
			}
			require.ErrorIs(t, r.Configure(cfg, newTestLogger(t)), tc.wantErr)
		})
	}
}

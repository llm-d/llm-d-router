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
	"strings"
	"testing"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"

	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/concurrency"
)

func TestMultiGuardCapacity(t *testing.T) {
	for _, tc := range []struct {
		name           string
		ap, ad, bp, bd int64
		missing        string
		want           string
	}{
		{"decode saturated", 0, 12, 0, 0, "", "v2"},
		{"both available", 0, 0, 0, 0, "", "v1"},
		{"prefill saturated", 12, 0, 0, 0, "", "v2"},
		{"alternative decode full", 12, 0, 0, 12, "", "v1"},
		{"all full", 12, 12, 12, 12, "", "v1"},
		{"missing decode", 0, 0, 0, 0, "decode", "v2"},
		{"missing prefill", 0, 0, 0, 0, "prefill", "v2"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := overflowConfig()
			cfg.RevisionGating.Overflow = &RevisionOverflow{Guards: []RevisionOverflowGuard{{Role: "prefill", GuardPluginName: testGuardName}, {Role: "decode", GuardPluginName: testGuardName}}}
			s := seededOverflowScreener(t, cfg)
			var pool []fwksched.Endpoint
			for _, r := range []string{"v1", "v2"} {
				for _, role := range []string{"prefill", "decode"} {
					if r == "v1" && role == tc.missing {
						continue
					}
					load := tc.ap
					if role == "decode" {
						load = tc.ad
					}
					if r == "v2" {
						load = tc.bp
						if role == "decode" {
							load = tc.bd
						}
					}
					pool = append(pool, loadedEndpoint(r+role, r, role, load))
				}
			}
			got := s.overflowRevision(context.Background(), &fwksched.InferenceRequest{}, pool, map[string]float64{"v1": .5, "v2": .5}, nil, "v1", func(room map[string]float64) string { return pickWeightedRevision(room, .25) })
			if got != tc.want {
				t.Fatalf("got %s, want %s", got, tc.want)
			}
		})
	}
}

func TestMultiGuardConfiguration(t *testing.T) {
	for _, tc := range []struct {
		name, raw string
		valid     bool
	}{
		{"list", `{"guards":[{"role":"prefill","guardPluginName":"g"}]}`, true},
		{"empty", `{"guards":[]}`, false},
		{"null mixed legacy", `{"guards":null,"guardPluginName":"g"}`, false},
		{"case-insensitive mixed legacy", `{"Guards":[{"role":"decode","guardPluginName":"g"}],"Role":""}`, false},
		{"duplicate", `{"guards":[{"role":"prefill","guardPluginName":"g"},{"role":"prefill","guardPluginName":"h"}]}`, false},
		{"mixed", `{"guardPluginName":"g","guards":[{"role":"decode","guardPluginName":"h"}]}`, false},
		{"mixed empty legacy", `{"role":"","guards":[{"role":"decode","guardPluginName":"g"}]}`, false},
		{"missing role", `{"guards":[{"guardPluginName":"g"}]}`, false},
		{"missing name", `{"guards":[{"role":"decode"}]}`, false},
		{"unknown role", `{"guards":[{"role":"encode","guardPluginName":"g"}]}`, false},
		{"unknown field", `{"guards":[{"role":"decode","guardPluginName":"g","typo":1}]}`, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := validConfig()
			var overflow RevisionOverflow
			d := json.NewDecoder(strings.NewReader(tc.raw))
			d.DisallowUnknownFields()
			err := d.Decode(&overflow)
			if err == nil {
				cfg.RevisionGating.Overflow = &overflow
				err = cfg.Validate()
			}
			if (err == nil) != tc.valid {
				t.Fatalf("valid=%v, error=%v", tc.valid, err)
			}
		})
	}
}

func TestMultiGuardLegacyEquivalent(t *testing.T) {
	legacy := seededOverflowScreener(t, overflowConfig())
	cfg := overflowConfig()
	cfg.RevisionGating.Overflow = &RevisionOverflow{Guards: []RevisionOverflowGuard{{Role: DefaultOverflowRole, GuardPluginName: testGuardName}}}
	list := seededOverflowScreener(t, cfg)
	for _, load := range []int64{0, 11, 12} {
		for _, s := range []*Screener{legacy, list} {
			want := "v1"
			if load == 12 {
				want = "v2"
			}
			got := s.overflowRevision(t.Context(), &fwksched.InferenceRequest{}, overflowPool(load, 0), map[string]float64{"v1": .5, "v2": .5}, nil, "v1", func(room map[string]float64) string { return pickWeightedRevision(room, .2) })
			if got != want {
				t.Fatalf("load %d got %s want %s", load, got, want)
			}
		}
	}
}

func TestMultiGuardSecondGuardValidation(t *testing.T) {
	for _, name := range []string{"missing", "invalid", "fail-open"} {
		t.Run(name, func(t *testing.T) {
			cfg := overflowConfig()
			cfg.RevisionGating.Overflow = &RevisionOverflow{Guards: []RevisionOverflowGuard{{Role: "prefill", GuardPluginName: testGuardName}, {Role: "decode", GuardPluginName: name}}}
			s, err := newGuardedScreener(t, cfg, testGuardParams)
			if name == "missing" {
				if err == nil {
					t.Fatal("missing second guard accepted")
				}
				return
			}
			if name == "invalid" {
				s.handle.AddPlugin(name, newTestScreener(validConfig()))
			} else {
				guard, err := concurrency.ConcurrencyDetectorFactory(name, json.NewDecoder(strings.NewReader(`{"maxConcurrency":8,"failOpen":true}`)), s.handle)
				if err != nil {
					t.Fatal(err)
				}
				s.handle.AddPlugin(name, guard)
			}
			if err := s.resolveOverflowGuard(); err == nil {
				t.Fatalf("%s second guard accepted", name)
			}
		})
	}
}

func TestMultiGuardConfigRoundTrip(t *testing.T) {
	overflow := RevisionOverflow{Guards: []RevisionOverflowGuard{{Role: "decode", GuardPluginName: testGuardName}}}
	data, err := json.Marshal(overflow)
	if err != nil {
		t.Fatal(err)
	}
	var decoded RevisionOverflow
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatal(err)
	}
	cfg := validConfig()
	cfg.RevisionGating.Overflow = &decoded
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
}

// TestMultiGuardConsumesPrefersRequired folds guards that disagree on a key, in
// both orders, alongside the prefix cache requirement.
func TestMultiGuardConsumesPrefersRequired(t *testing.T) {
	sharedKey := fwkplugin.NewDataKey("shared", "")
	optionalKey := fwkplugin.NewDataKey("optional", "")
	requires := &fakeGuard{deps: fwkplugin.DataDependencies{Required: map[fwkplugin.DataKey]any{sharedKey: "required"}}}
	offers := &fakeGuard{deps: fwkplugin.DataDependencies{Optional: map[fwkplugin.DataKey]any{sharedKey: "optional", optionalKey: "optional"}}}
	for name, filters := range map[string][]fwksched.Filter{"required-first": {requires, offers}, "optional-first": {offers, requires}} {
		t.Run(name, func(t *testing.T) {
			s := newTestScreener(prefixCacheConfig(RevisionPrefixCache{}))
			s.overflowGuards = []resolvedOverflowGuard{{role: "prefill", filter: filters[0]}, {role: "decode", filter: filters[1]}}
			deps := s.Consumes()
			if _, ok := deps.Required[s.prefixMatchDataKey]; !ok {
				t.Fatalf("Required %v: want the prefix cache key", deps.Required)
			}
			if got := deps.Required[sharedKey]; got != "required" {
				t.Fatalf("Required[shared] = %v, want the requiring guard's witness", got)
			}
			if _, optional := deps.Optional[sharedKey]; optional {
				t.Fatal("a key one guard requires must not also be optional")
			}
			if got := deps.Optional[optionalKey]; got != "optional" {
				t.Fatalf("Optional[optional] = %v, want the guard's witness", got)
			}
		})
	}
}

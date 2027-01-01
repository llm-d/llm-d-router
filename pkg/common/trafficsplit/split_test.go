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

package trafficsplit

import (
	"math"
	"strings"
	"testing"
)

func TestRouteValidateAndMatch(t *testing.T) {
	for name, tc := range map[string]struct {
		route   Route
		wantErr string
	}{
		"no_values":   {Route{To: "c"}, "values must list at least one value"},
		"empty_value": {Route{To: "c", Values: []string{"a", ""}}, "values must not have an empty value"},
		"valid":       {Route{To: "c", Header: "X-Team", Values: []string{"a"}}, ""},
	} {
		t.Run(name, func(t *testing.T) {
			err := tc.route.Validate("routes[0]", "x-default")
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), "routes[0]."+tc.wantErr) {
					t.Fatalf("Validate error = %v, want %q", err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if tc.route.Header != "x-team" {
				t.Fatalf("header = %q, want it lowercased", tc.route.Header)
			}
			if !tc.route.Matches("a") || tc.route.Matches("b") || tc.route.Matches("") {
				t.Fatal("route must match only its values")
			}
		})
	}
	route := Route{To: "c", Values: []string{"a"}}
	if err := route.Validate("r", "x-default"); err != nil || route.Header != "x-default" {
		t.Fatalf("header = %q, err %v, want the default header", route.Header, err)
	}
}

func TestValidatePercent(t *testing.T) {
	for name, tc := range map[string]struct {
		percent map[string]float64
		wantErr string
	}{
		"empty_target":      {map[string]float64{"": 5}, "must not have an empty target"},
		"negative":          {map[string]float64{"a": -1}, "must be within [0, 100]"},
		"nan":               {map[string]float64{"a": math.NaN()}, "must be within [0, 100]"},
		"nan_with_over_100": {map[string]float64{"a": 80, "b": 80, "c": math.NaN()}, "must be within [0, 100]"},
		"pos_inf":           {map[string]float64{"a": math.Inf(1)}, "must be within [0, 100]"},
		"over_100":          {map[string]float64{"a": 60, "b": 50}, "more than 100"},
		"exactly_100":       {map[string]float64{"a": 60, "b": 40}, ""},
		"roundoff":          {map[string]float64{"a": 78.9, "b": 12.2, "c": 8.9}, ""},
	} {
		t.Run(name, func(t *testing.T) {
			err := ValidatePercent("percent", tc.percent)
			if (err == nil) != (tc.wantErr == "") || (err != nil && !strings.Contains(err.Error(), tc.wantErr)) {
				t.Fatalf("ValidatePercent error = %v, want %q", err, tc.wantErr)
			}
		})
	}
}

func TestPickIsStableWhenOthersLeave(t *testing.T) {
	full := map[string]float64{"a": 2, "b": 1, "c": 1}
	without := map[string]float64{"a": 2, "b": 1}
	for key := range uint64(2000) {
		if before := Pick(full, key); before != "c" && Pick(without, key) != before {
			t.Fatalf("key %d on %s moved when c left", key, before)
		}
	}
}

// Raising canary's share moves keys only onto canary, and its share of keys
// follows the share.
func TestPickRampMovesKeysOnlyOntoTheRaisedTarget(t *testing.T) {
	const keys = 20000
	at10, at30 := map[string]float64{"canary": 10, "stable": 90}, map[string]float64{"canary": 30, "stable": 70}
	n10, n30 := 0, 0
	for key := range uint64(keys) {
		before, after := Pick(at10, key), Pick(at30, key)
		if before == "canary" {
			n10++
			if after != "canary" {
				t.Fatalf("key %d left canary when its share rose", key)
			}
		}
		if after == "canary" {
			n30++
		}
	}
	for _, c := range []struct{ got, percent int }{{n10, 10}, {n30, 30}} {
		if share := 100 * c.got / keys; share < c.percent-1 || share > c.percent+1 {
			t.Errorf("canary got %d%% of keys, want about %d%%", share, c.percent)
		}
	}
}

func TestPickSkipsNonPositiveShares(t *testing.T) {
	if got := Pick(map[string]float64{"a": 0, "b": -1}, 7); got != "" {
		t.Fatalf("Pick = %q, want none", got)
	}
	if got := Pick(map[string]float64{"a": 0, "b": 5}, 7); got != "b" {
		t.Fatalf("Pick = %q, want b", got)
	}
}

func TestPickSkipsNonFiniteShares(t *testing.T) {
	if got := Pick(map[string]float64{"a": math.NaN(), "b": math.Inf(1), "c": math.Inf(-1)}, 7); got != "" {
		t.Fatalf("Pick = %q, want none", got)
	}
	shares := map[string]float64{"nan": math.NaN(), "posinf": math.Inf(1), "neginf": math.Inf(-1), "valid": 5}
	for key := range uint64(100) {
		if got := Pick(shares, key); got != "valid" {
			t.Fatalf("Pick(key=%d) = %q, want valid", key, got)
		}
	}
}

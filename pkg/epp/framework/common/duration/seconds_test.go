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

package duration

import (
	"math"
	"testing"
	"time"
)

func TestFromSeconds(t *testing.T) {
	tests := []struct {
		name    string
		seconds float64
		want    time.Duration
		wantErr string
	}{
		{name: "one second", seconds: 1, want: time.Second},
		{name: "one nanosecond", seconds: 1e-9, want: time.Nanosecond},
		{name: "fractional seconds", seconds: 2.5, want: 2500 * time.Millisecond},
		{name: "zero", seconds: 0, wantErr: "sweep must be > 0, got 0"},
		{name: "negative", seconds: -1, wantErr: "sweep must be > 0, got -1"},
		{name: "below one nanosecond", seconds: 1e-10, wantErr: "sweep 1e-10 is too small to represent as a duration"},
		{name: "past int64 nanoseconds", seconds: 1e10, wantErr: "sweep 1e+10 exceeds the representable duration"},
		{name: "infinity", seconds: math.Inf(1), wantErr: "sweep +Inf exceeds the representable duration"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := FromSeconds("sweep", tt.seconds)
			if tt.wantErr == "" {
				if err != nil || got != tt.want {
					t.Fatalf("FromSeconds(%v) = %v, %v, want %v, nil", tt.seconds, got, err, tt.want)
				}
				return
			}
			if err == nil || err.Error() != tt.wantErr || got != 0 {
				t.Fatalf("FromSeconds(%v) = %v, %v, want 0, %q", tt.seconds, got, err, tt.wantErr)
			}
		})
	}
}

func TestTTLAndSweep(t *testing.T) {
	tests := []struct {
		name      string
		ttl       float64
		sweep     float64
		wantTTL   time.Duration
		wantSweep time.Duration
		wantErr   string
	}{
		{name: "both set", ttl: 60, sweep: 5, wantTTL: time.Minute, wantSweep: 5 * time.Second},
		{name: "zero ttl", ttl: 0, sweep: 5, wantTTL: 0, wantSweep: 5 * time.Second},
		{name: "negative ttl", ttl: -1, sweep: 5, wantErr: "ttl must be >= 0, got -1"},
		{name: "ttl too small", ttl: 1e-10, sweep: 5, wantErr: "ttl 1e-10 is too small to represent as a duration"},
		{name: "ttl too large", ttl: 1e10, sweep: 5, wantErr: "ttl 1e+10 exceeds the representable duration"},
		{name: "zero sweep", ttl: 60, sweep: 0, wantErr: "sweep must be > 0, got 0"},
		{name: "zero sweep with zero ttl", ttl: 0, sweep: 0, wantErr: "sweep must be > 0, got 0"},
		{name: "sweep too large", ttl: 60, sweep: math.Inf(1), wantErr: "sweep +Inf exceeds the representable duration"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ttl, sweep, err := TTLAndSweep("ttl", tt.ttl, "sweep", tt.sweep)
			if tt.wantErr == "" {
				if err != nil || ttl != tt.wantTTL || sweep != tt.wantSweep {
					t.Fatalf("TTLAndSweep(%v, %v) = %v, %v, %v, want %v, %v, nil", tt.ttl, tt.sweep, ttl, sweep, err, tt.wantTTL, tt.wantSweep)
				}
				return
			}
			if err == nil || err.Error() != tt.wantErr || ttl != 0 || sweep != 0 {
				t.Fatalf("TTLAndSweep(%v, %v) = %v, %v, %v, want 0, 0, %q", tt.ttl, tt.sweep, ttl, sweep, err, tt.wantErr)
			}
		})
	}
}

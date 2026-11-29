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

package pdroutepredictor

import (
	"bufio"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"sync"
	"sync/atomic"

	"github.com/llm-d/llm-d-router/pkg/pdroutepredictor/api"
)

const maxOnlineSamples = 8192

type snapshot struct {
	Version string
	Fitted  [][]api.Observation
	groups  map[groupKey]regression
}

type Service struct {
	calibration []api.Observation
	dir         string
	mu          sync.Mutex
	trainMu     sync.Mutex
	online      []api.Observation
	seen        map[string]bool
	current     atomic.Pointer[snapshot]
}

func New(seed, dir string) (*Service, error) {
	calibration, err := loadCalibration(seed)
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(dir, 0750); err != nil {
		return nil, err
	}
	s := &Service{calibration: calibration, dir: dir, seen: make(map[string]bool)}
	if err := s.read("observations.json", &s.online); err != nil {
		return nil, err
	}
	for _, o := range s.online {
		s.seen[o.RequestID] = true
	}
	var saved snapshot
	if err := s.read("api.json", &saved); err != nil {
		return nil, err
	}
	saved.groups = make(map[groupKey]regression)
	for _, samples := range saved.Fitted {
		if len(samples) > 0 {
			saved.groups[key(samples[0].Features)] = fit(samples)
		}
	}
	s.current.Store(&saved)
	if err := s.Train(); err != nil {
		return nil, err
	}
	if seed != "" {
		active := s.current.Load()
		slog.Info("loaded calibration", "latencySamples", len(calibration),
			"latencyGroups", len(active.groups), "version", active.Version)
	}
	return s, nil
}

func loadCalibration(path string) ([]api.Observation, error) {
	if path == "" {
		return nil, nil
	}
	f, err := os.Open(path) // #nosec G304 -- The operator supplies the calibration file at startup.
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var samples []api.Observation
	ids := make(map[string]bool)
	scanner := bufio.NewScanner(f)
	for line := 1; scanner.Scan(); line++ {
		var o api.Observation
		if err := json.Unmarshal(scanner.Bytes(), &o); err != nil || !o.Valid() || ids[o.RequestID] {
			return nil, fmt.Errorf("invalid or duplicate calibration observation at line %d", line)
		}
		ids[o.RequestID] = true
		samples = append(samples, o)
	}
	return samples, scanner.Err()
}

func (s *Service) read(name string, out any) error {
	root, err := os.OpenRoot(s.dir)
	if err != nil {
		return err
	}
	defer root.Close()
	bytes, err := root.ReadFile(name)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	return json.Unmarshal(bytes, out)
}

func (s *Service) persist(name string, value any) error {
	f, err := os.CreateTemp(s.dir, name+"-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	if err = json.NewEncoder(f).Encode(value); err == nil {
		err = f.Sync()
	}
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	return os.Rename(f.Name(), filepath.Join(s.dir, name))
}

func (s *Service) observe(o api.Observation) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.seen[o.RequestID] {
		return nil
	}
	start := max(0, len(s.online)+1-maxOnlineSamples)
	next := append(append([]api.Observation(nil), s.online[start:]...), o)
	if err := s.persist("observations.json", next); err != nil {
		return err
	}
	for _, expired := range s.online[:start] {
		delete(s.seen, expired.RequestID)
	}
	s.seen[o.RequestID] = true
	s.online = next
	return nil
}

// Train swaps a snapshot only after independent holdout validation and persistence.
// A failing group retains its last working version without blocking other groups.
func (s *Service) Train() error {
	s.trainMu.Lock()
	defer s.trainMu.Unlock()
	s.mu.Lock()
	online := s.online // immutable, observe replaces the slice on every write
	s.mu.Unlock()

	type partition struct{ train, validation []api.Observation }
	partitions := make(map[groupKey]*partition)
	seen := make(map[string]bool)
	for _, batch := range [][]api.Observation{s.calibration, online} {
		for _, o := range batch {
			if seen[o.RequestID] {
				continue
			}
			seen[o.RequestID] = true
			k := key(o.Features)
			p := partitions[k]
			if p == nil {
				p = &partition{}
				partitions[k] = p
			}
			if holdout(o.RequestID) {
				p.validation = append(p.validation, o)
			} else {
				p.train = append(p.train, o)
			}
		}
	}

	active := s.current.Load()
	next := &snapshot{groups: make(map[groupKey]regression)}
	for k, r := range active.groups {
		next.groups[k] = r
	}
	changed := false
	next.Fitted = append(next.Fitted, active.Fitted...)
	for k, p := range partitions {
		if len(p.train) < minTraining {
			continue
		}
		p.train = p.train[max(0, len(p.train)-maxOnlineSamples):]
		p.validation = p.validation[max(0, len(p.validation)-256):]
		candidate := fit(p.train)
		if !validate(candidate, active.groups[k], p.validation) {
			continue
		}
		replaced := false
		for i, fitted := range next.Fitted {
			if key(fitted[0].Features) == k {
				a, _ := json.Marshal(fitted)
				b, _ := json.Marshal(p.train)
				if string(a) != string(b) {
					next.Fitted[i], next.groups[k], changed = p.train, candidate, true
				}
				replaced = true
				break
			}
		}
		if !replaced {
			next.Fitted = append(next.Fitted, p.train)
			next.groups[k], changed = candidate, true
		}
	}
	if !changed {
		return nil
	}
	sort.Slice(next.Fitted, func(i, j int) bool {
		a, b := next.Fitted[i][0].Features, next.Fitted[j][0].Features
		if a.Model != b.Model {
			return a.Model < b.Model
		}
		if a.Runtime != b.Runtime {
			return a.Runtime < b.Runtime
		}
		return a.Route < b.Route
	})
	bytes, err := json.Marshal(next.Fitted)
	if err != nil {
		return err
	}
	next.Version = fmt.Sprintf("%x", sha256.Sum256(bytes))[:16]
	if err := s.persist("api.json", next); err != nil {
		return err
	}
	s.current.Store(next)
	slog.Info("updated latency models", "version", next.Version, "groups", len(next.groups))
	return nil
}

func parse(w http.ResponseWriter, r *http.Request, out any) bool {
	d := json.NewDecoder(http.MaxBytesReader(w, r.Body, 256<<10))
	d.DisallowUnknownFields()
	if err := d.Decode(out); err != nil || d.Decode(new(any)) != io.EOF {
		http.Error(w, "invalid JSON", http.StatusBadRequest)
		return false
	}
	return true
}

func (s *Service) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusOK) })
	mux.HandleFunc("POST /v1/predict", func(w http.ResponseWriter, r *http.Request) {
		var batch api.Batch
		if !parse(w, r, &batch) {
			return
		}
		if len(batch.Candidates) > api.MaxCandidates {
			http.Error(w, "too many candidates", http.StatusBadRequest)
			return
		}
		active := s.current.Load()
		answer := api.Predictions{Version: active.Version, ByID: make(map[string]api.Prediction)}
		for _, c := range batch.Candidates {
			if c.ID == "" || !c.Features.Valid() {
				http.Error(w, "invalid candidate", http.StatusBadRequest)
				return
			}
			if p, ok := active.groups[key(c.Features)].predict(c.Features); ok {
				answer.ByID[c.ID] = p
			}
			if r.Context().Err() != nil {
				return
			}
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(answer)
	})
	mux.HandleFunc("POST /v1/observe", func(w http.ResponseWriter, r *http.Request) {
		var o api.Observation
		if !parse(w, r, &o) {
			return
		}
		if !o.Valid() {
			http.Error(w, "invalid observation", http.StatusBadRequest)
			return
		}
		if err := s.observe(o); err != nil {
			slog.Error("persist observation", "error", err)
			http.Error(w, "observation unavailable", http.StatusServiceUnavailable)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	})
	return mux
}

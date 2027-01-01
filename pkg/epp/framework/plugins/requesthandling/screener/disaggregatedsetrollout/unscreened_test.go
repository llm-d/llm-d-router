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
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr/funcr"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

// fakePool is an EPP's pool whose endpoints carry the given labels.
type fakePool struct {
	mu        sync.Mutex
	endpoints []fwkdl.Endpoint
}

func (p *fakePool) set(endpointLabels ...map[string]string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.endpoints = nil
	for _, l := range endpointLabels {
		p.endpoints = append(p.endpoints, fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Labels: l}, fwkdl.NewMetrics()))
	}
}

func (p *fakePool) PodList(func(fwkdl.Endpoint) bool) []fwkdl.Endpoint {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.endpoints
}

func rolloutLabels(revision string) map[string]string {
	return map[string]string{DefaultSetNameLabel: "my-set", DefaultRevisionLabel: revision}
}

func TestWatchUnscreened(t *testing.T) {
	const (
		missing = "Endpoints belong to a DisaggregatedSet"
		rollout = "Endpoints of several DisaggregatedSet revisions"
	)
	resetMetrics(t)
	synctest.Test(t, func(t *testing.T) {
		var mu sync.Mutex
		var logs []string
		logger := funcr.New(func(_, args string) {
			mu.Lock()
			defer mu.Unlock()
			logs = append(logs, args)
		}, funcr.Options{})
		ctx, cancel := context.WithCancel(log.IntoContext(t.Context(), logger))
		defer cancel()
		pool := &fakePool{}
		go WatchUnscreened(ctx, pool, time.Second)

		steps := []struct {
			name      string
			endpoints []map[string]string
			wantCount int
			wantLog   string
		}{
			{"endpoints outside a set", []map[string]string{{"app": "vllm"}, {DefaultSetNameLabel: "my-set"}, nil}, 0, ""},
			{"one revision", []map[string]string{rolloutLabels("a"), rolloutLabels("a")}, 1, missing},
			{"still one revision", []map[string]string{rolloutLabels("a")}, 1, ""},
			{"rollout", []map[string]string{rolloutLabels("a"), rolloutLabels("b")}, 2, rollout},
			{"rollout goes on", []map[string]string{rolloutLabels("a"), rolloutLabels("b"), rolloutLabels("b")}, 2, ""},
			{"rollout done", []map[string]string{rolloutLabels("b")}, 1, ""},
			{"next rollout", []map[string]string{rolloutLabels("b"), rolloutLabels("c")}, 2, rollout},
			{"scaled to zero", nil, 0, ""},
			{"scaled up again", []map[string]string{rolloutLabels("c")}, 1, ""},
		}
		for _, step := range steps {
			pool.set(step.endpoints...)
			time.Sleep(time.Second)
			synctest.Wait()

			if step.wantCount == 0 {
				assert.Zero(t, testutil.CollectAndCount(unscreenedRevisions), step.name)
			} else {
				assert.InDelta(t, step.wantCount, testutil.ToFloat64(unscreenedRevisions.WithLabelValues("my-set")), 0, step.name)
			}
			mu.Lock()
			if step.wantLog == "" {
				assert.Empty(t, logs, step.name)
			} else if assert.Len(t, logs, 1, step.name) {
				assert.Contains(t, logs[0], step.wantLog, step.name)
				assert.Contains(t, logs[0], "my-set", step.name)
			}
			logs = nil
			mu.Unlock()
		}
	})
}

func TestWatchUnscreenedLogsTheRevisions(t *testing.T) {
	resetMetrics(t)
	synctest.Test(t, func(t *testing.T) {
		logs := make(chan string, 1)
		logger := funcr.New(func(_, args string) { logs <- args }, funcr.Options{})
		ctx, cancel := context.WithCancel(log.IntoContext(t.Context(), logger))
		defer cancel()
		pool := &fakePool{}
		pool.set(rolloutLabels("b"), rolloutLabels("a"))
		go WatchUnscreened(ctx, pool, time.Second)

		// An EPP that starts during a rollout logs the rollout, not the missing plugin as well.
		line := <-logs
		assert.Contains(t, line, `"revisions"=["a" "b"]`)
		time.Sleep(3 * time.Second)
		synctest.Wait()
		assert.Empty(t, logs)
	})
}

func TestConfigured(t *testing.T) {
	other := &podNotificationHandler{screener: newTestScreener(validConfig())}
	assert.False(t, Configured(nil))
	assert.False(t, Configured([]fwkplugin.Plugin{other}))
	assert.True(t, Configured([]fwkplugin.Plugin{other, newTestScreener(validConfig())}))
}

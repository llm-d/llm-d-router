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

package runner

import (
	"os"
	"strings"
	"sync"
	"testing"

	"github.com/go-logr/logr/funcr"
	"github.com/spf13/pflag"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

func TestRun_LogsCompleteFlagsError(t *testing.T) {
	prevFlagSet := pflag.CommandLine
	prevArgs := os.Args
	pflag.CommandLine = pflag.NewFlagSet("epp-test", pflag.ContinueOnError)
	os.Args = []string{"epp", "--tls-min-version=1.3"}
	t.Cleanup(func() {
		pflag.CommandLine = prevFlagSet
		os.Args = prevArgs
	})

	var mu sync.Mutex
	var logged strings.Builder
	previous := setupLog
	setupLog = funcr.New(func(prefix, args string) {
		mu.Lock()
		defer mu.Unlock()
		logged.WriteString(prefix + " " + args + "\n")
	}, funcr.Options{})
	t.Cleanup(func() { setupLog = previous })

	err := NewRunner().Run(t.Context())
	require.ErrorContains(t, err, `invalid tls-min-version "1.3"`)

	mu.Lock()
	logs := logged.String()
	mu.Unlock()
	assert.Contains(t, logs, "Failed to complete flags")
	assert.Contains(t, logs, "invalid tls-min-version")
	assert.Contains(t, logs, "unknown TLS version")
}

func TestResolveEnvDefaults(t *testing.T) {
	t.Run("populates_from_env_when_unset", func(t *testing.T) {
		t.Setenv("NAMESPACE", "env-ns")
		t.Setenv("POD_NAME", "epp-7d9f8b6c5-x2k4p")
		t.Setenv("EPP_STARTUP_CONFIG_REVISION", "env-revision")
		opts := runserver.NewOptions()

		resolveEnvDefaults(opts)

		assert.Equal(t, "env-ns", opts.PoolNamespace)
		assert.Equal(t, "epp-7d9f8b6c5-x2k4p", opts.PodName)
		assert.Equal(t, "env-revision", opts.StartupConfigRevision)
	})

	t.Run("preserves_explicit_values", func(t *testing.T) {
		t.Setenv("NAMESPACE", "env-ns")
		t.Setenv("POD_NAME", "env-pod-0")
		t.Setenv("EPP_STARTUP_CONFIG_REVISION", "env-revision")
		opts := runserver.NewOptions()
		opts.PoolNamespace = "explicit-ns"
		opts.PodName = "explicit-pod-0"
		opts.StartupConfigRevision = "explicit-revision"

		resolveEnvDefaults(opts)

		assert.Equal(t, "explicit-ns", opts.PoolNamespace)
		assert.Equal(t, "explicit-pod-0", opts.PodName)
		assert.Equal(t, "explicit-revision", opts.StartupConfigRevision)
	})

	t.Run("leaves_empty_when_env_unset", func(t *testing.T) {
		t.Setenv("NAMESPACE", "")
		t.Setenv("POD_NAME", "")
		t.Setenv("EPP_STARTUP_CONFIG_REVISION", "")
		opts := runserver.NewOptions()

		resolveEnvDefaults(opts)

		assert.Empty(t, opts.PoolNamespace)
		assert.Empty(t, opts.PodName)
		assert.Empty(t, opts.StartupConfigRevision)
	})
}

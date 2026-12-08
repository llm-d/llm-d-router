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
	"context"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

func TestRunner_TrustedCallerAuthConfigWiring(t *testing.T) {
	const (
		validKey = "test-runner-trusted-caller-key-1"
		wrongKey = "test-runner-trusted-caller-key-2"
	)

	t.Run("configured_wires_verifier_into_request_control_config", func(t *testing.T) {
		t.Setenv("TEST_RUNNER_TRUSTED_CALLER_SECRET", validKey)

		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()

		opts := runserver.NewOptions()
		opts.PoolName = "trusted-caller-auth-pool"
		opts.ConfigText = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
requestHandler:
  trustedCallerAuth:
    secretEnv: TEST_RUNNER_TRUSTED_CALLER_SECRET
    maxClockSkew: 45s
`

		r := NewRunner()
		rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
		require.NoError(t, err)

		ds := datastore.NewDatastore(ctx, r.setupMetricsCollection(opts))
		_, err = r.parseConfigurationPhaseTwo(ctx, rawConfig, ds, opts.RefreshMetricsInterval)
		require.NoError(t, err)

		verifier := r.requestControlConfig.TrustedCallerAuth()
		require.NotNil(t, verifier)

		now := time.Unix(1764878400, 0)
		body := []byte(`{"model":"llama","kv_transfer_params":{"do_remote_prefill":true}}`)
		goodSigner, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte(validKey)}, 0)
		require.NoError(t, err)
		badSigner, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte(wrongKey)}, 0)
		require.NoError(t, err)

		require.NoError(t, verifier.VerifyAt(goodSigner.SignAt("decode", now, body), "decode", body, now))
		require.ErrorIs(t, verifier.VerifyAt(badSigner.SignAt("decode", now, body), "decode", body, now), reqcommon.ErrTrustedCallerAuthInvalid)
	})

	t.Run("unconfigured_leaves_verifier_nil", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()

		opts := runserver.NewOptions()
		opts.PoolName = "trusted-caller-auth-nil-pool"
		opts.ConfigText = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
`

		r := NewRunner()
		rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
		require.NoError(t, err)

		ds := datastore.NewDatastore(ctx, r.setupMetricsCollection(opts))
		_, err = r.parseConfigurationPhaseTwo(ctx, rawConfig, ds, opts.RefreshMetricsInterval)
		require.NoError(t, err)

		require.Nil(t, r.requestControlConfig.TrustedCallerAuth())
	})
}

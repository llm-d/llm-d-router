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

package engine

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
)

func TestEngine_CheckRequestBodyHeaderLimits(t *testing.T) {
	t.Parallel()

	t.Run("nil_and_unlimited_engine", func(t *testing.T) {
		t.Parallel()
		var nilEng *Engine
		require.NoError(t, nilEng.CheckRequestBodyHeaderLimits(map[string]string{"content-length": "999999"}))
		unlimited := NewWithDependencies(Dependencies{})
		require.NoError(t, unlimited.CheckRequestBodyHeaderLimits(map[string]string{"content-length": "999999"}))
	})

	t.Run("per_request_limit", func(t *testing.T) {
		t.Parallel()
		eng := NewWithDependencies(Dependencies{Config: Config{MaxRequestBodySize: 100}})
		require.NoError(t, eng.CheckRequestBodyHeaderLimits(map[string]string{"content-length": "0"}))
		require.NoError(t, eng.CheckRequestBodyHeaderLimits(map[string]string{"content-length": "100"}))
		require.NoError(t, eng.CheckRequestBodyHeaderLimits(map[string]string{"content-length": "not-a-number"}))

		err := eng.CheckRequestBodyHeaderLimits(map[string]string{"content-length": " 101 "})
		var epErr errcommon.Error
		require.ErrorAs(t, err, &epErr)
		assert.Equal(t, errcommon.PayloadTooLarge, epErr.Code)
		assert.Equal(t, "request body exceeds the 100-byte limit", epErr.Msg)
	})

	t.Run("shared_budget_limits", func(t *testing.T) {
		t.Parallel()
		eng := NewWithDependencies(Dependencies{Config: Config{
			MaxRequestBodySize:     500,
			RequestBodyMemoryLimit: 1000,
		}})
		require.True(t, eng.RequestBodyBudget().TryReserve(600))
		defer eng.RequestBodyBudget().Release(600)

		require.NoError(t, eng.CheckRequestBodyHeaderLimits(map[string]string{"content-length": "400"}))

		err := eng.CheckRequestBodyHeaderLimits(map[string]string{"content-length": "401"})
		var epErr errcommon.Error
		require.ErrorAs(t, err, &epErr)
		assert.Equal(t, errcommon.ResourceExhausted, epErr.Code)

		require.True(t, eng.RequestBodyBudget().TryReserve(400))
		defer eng.RequestBodyBudget().Release(400)

		// Content-Length: 0 passes even when the budget is full.
		require.NoError(t, eng.CheckRequestBodyHeaderLimits(map[string]string{"content-length": "0"}))

		// Missing or unparsable Content-Length rejects when the budget is full.
		err = eng.CheckRequestBodyHeaderLimits(map[string]string{})
		require.ErrorAs(t, err, &epErr)
		assert.Equal(t, errcommon.ResourceExhausted, epErr.Code)
	})
}

func TestEngine_ReserveRequestBodyChunk(t *testing.T) {
	t.Parallel()

	var nilEng *Engine
	added, err := nilEng.ReserveRequestBodyChunk(0, 64)
	require.NoError(t, err)
	assert.Zero(t, added)

	eng := NewWithDependencies(Dependencies{Config: Config{
		MaxRequestBodySize:     100,
		RequestBodyMemoryLimit: 150,
	}})

	added, err = eng.ReserveRequestBodyChunk(0, 0)
	require.NoError(t, err)
	assert.Zero(t, added)

	added, err = eng.ReserveRequestBodyChunk(0, 60)
	require.NoError(t, err)
	assert.EqualValues(t, 60, added)
	assert.EqualValues(t, 60, eng.RequestBodyBudget().UsedBytes())

	// Exceeding the per-request limit fails without charging the shared budget.
	added, err = eng.ReserveRequestBodyChunk(60, 41)
	var epErr errcommon.Error
	require.ErrorAs(t, err, &epErr)
	assert.Equal(t, errcommon.PayloadTooLarge, epErr.Code)
	assert.Equal(t, "request body exceeds the 100-byte limit", epErr.Msg)
	assert.Zero(t, added)
	assert.EqualValues(t, 60, eng.RequestBodyBudget().UsedBytes())

	// Exhaust the remaining budget with another stream and check budget rejection.
	require.True(t, eng.RequestBodyBudget().TryReserve(70))
	added, err = eng.ReserveRequestBodyChunk(60, 30)
	require.ErrorAs(t, err, &epErr)
	assert.Equal(t, errcommon.ResourceExhausted, epErr.Code)
	assert.Zero(t, added)
	assert.EqualValues(t, 130, eng.RequestBodyBudget().UsedBytes())

	eng.RequestBodyBudget().Release(130)
	assert.Zero(t, eng.RequestBodyBudget().UsedBytes())
}

func TestRequestBodyReservation(t *testing.T) {
	t.Parallel()

	budget := NewRequestBodyBudget(128)
	require.NotNil(t, budget)
	require.True(t, budget.TryReserve(0))
	require.True(t, budget.TryReserve(64))

	res := budget.NewReservation(64)
	releaseExtra := res.Retain()
	res.Release()
	assert.EqualValues(t, 64, budget.UsedBytes())

	// Retained release closures are idempotent.
	releaseExtra()
	releaseExtra()
	assert.Zero(t, budget.UsedBytes())

	// Retaining after zero returns a safe no-op.
	noopRelease := res.Retain()
	noopRelease()
	assert.Zero(t, budget.UsedBytes())
}

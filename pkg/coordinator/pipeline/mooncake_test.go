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

package pipeline

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestMooncakeHandoffLifecycle(t *testing.T) {
	reqCtx := &RequestContext{}
	handoff := BeginMooncakeHandoff(reqCtx)
	require.NotEmpty(t, handoff.TransferID)
	require.Same(t, handoff, MooncakeHandoffForPrefill(reqCtx))

	handoff.EngineID, handoff.BootstrapAddress = "engine-a", "http://10.0.0.2:8998"
	require.Same(t, handoff, ConsumeMooncakeHandoff(reqCtx))
	require.Nil(t, reqCtx.MooncakeHandoff, "a consumed handoff is cleared")
	require.Nil(t, ConsumeMooncakeHandoff(reqCtx), "one prefill hands off to one decode")
}

func TestMooncakeHandoffWithoutPrefillMetadata(t *testing.T) {
	reqCtx := &RequestContext{}
	BeginMooncakeHandoff(reqCtx)
	require.Nil(t, ConsumeMooncakeHandoff(reqCtx))
	require.Nil(t, reqCtx.MooncakeHandoff)
}

func TestAbandonMooncakeHandoff(t *testing.T) {
	reqCtx := &RequestContext{}
	BeginMooncakeHandoff(reqCtx)
	AbandonMooncakeHandoff(reqCtx)
	require.Nil(t, MooncakeHandoffForPrefill(reqCtx))
	require.Nil(t, ConsumeMooncakeHandoff(reqCtx))
}

func TestMooncakeRetriedPrefillReplacesHandoff(t *testing.T) {
	reqCtx := &RequestContext{}
	first := BeginMooncakeHandoff(reqCtx)
	first.EngineID, first.BootstrapAddress = "engine-a", "http://10.0.0.2:8998"
	second := BeginMooncakeHandoff(reqCtx)
	require.NotEqual(t, first.TransferID, second.TransferID)
	require.Nil(t, ConsumeMooncakeHandoff(reqCtx), "the abandoned attempt's metadata is not reused")
	require.Nil(t, reqCtx.MooncakeHandoff)
}

// TestMooncakeHandoffOwnedByRequest moves a handoff onto another request's
// context: only the request that began it can consume it, and a consumed
// handoff stays spent.
func TestMooncakeHandoffOwnedByRequest(t *testing.T) {
	alloc := &RequestContext{}
	other := &RequestContext{}
	handoff := BeginMooncakeHandoff(alloc)
	handoff.EngineID, handoff.BootstrapAddress = "engine-a", "http://10.0.0.2:8998"

	other.MooncakeHandoff = handoff
	require.Nil(t, MooncakeHandoffForPrefill(other), "a handoff belongs to the request that began it")
	require.Nil(t, ConsumeMooncakeHandoff(other), "a handoff cannot be consumed by another request")
	require.Same(t, handoff, other.MooncakeHandoff, "the refused request leaves the handoff in place")

	require.Same(t, handoff, ConsumeMooncakeHandoff(alloc), "the request that began the handoff consumes it")

	other.MooncakeHandoff = handoff
	alloc.MooncakeHandoff = handoff
	require.Nil(t, ConsumeMooncakeHandoff(other), "a consumed handoff is spent for every request")
	require.Nil(t, ConsumeMooncakeHandoff(alloc), "a consumed handoff cannot be consumed twice")
}

func TestMooncakeHandoffRejectsForeignContext(t *testing.T) {
	reqCtx := &RequestContext{MooncakeHandoff: &MooncakeHandoff{
		TransferID: "xfer-foreign", EngineID: "engine-a", BootstrapAddress: "http://10.0.0.2:8998",
	}}
	require.Nil(t, MooncakeHandoffForPrefill(reqCtx), "an unowned handoff is not this response's")
	require.Nil(t, ConsumeMooncakeHandoff(reqCtx), "an unowned handoff is not consumed")
	require.NotNil(t, reqCtx.MooncakeHandoff, "and it is not dropped by this request")
}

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

package lifecycle

import (
	"bytes"
	"encoding/gob"
	"encoding/json"
	"reflect"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

func TestEndpointLifecycle_Clone(t *testing.T) {
	t.Parallel()

	var nilVal *EndpointLifecycle
	require.Nil(t, nilVal.Clone())
	require.False(t, nilVal.IsInitialSync())

	ts := time.Date(2026, 12, 26, 12, 0, 0, 0, time.UTC)
	orig := &EndpointLifecycle{
		State:       StateJoining,
		EnteredAt:   ts,
		Admissions:  5,
		Completions: 3,
		InFlight:    2,
	}

	cloned, ok := orig.Clone().(*EndpointLifecycle)
	require.True(t, ok)
	require.NotSame(t, orig, cloned)
	require.True(t, orig.EnteredAt.Equal(cloned.EnteredAt))
	require.Equal(t, orig.State, cloned.State)
	require.Equal(t, orig.Admissions, cloned.Admissions)
	require.Equal(t, orig.Completions, cloned.Completions)
	require.Equal(t, orig.InFlight, cloned.InFlight)

	cloned.State = StateActive
	cloned.Admissions = 99
	cloned.Completions = 42
	cloned.InFlight = 7
	cloned.EnteredAt = ts.Add(time.Minute)
	require.Equal(t, StateJoining, orig.State)
	require.Equal(t, int64(5), orig.Admissions)
	require.Equal(t, int64(3), orig.Completions)
	require.Equal(t, int64(2), orig.InFlight)
	require.True(t, orig.EnteredAt.Equal(ts))

	// WithInitialSync copies without mutating the source and only marks StateActive.
	for _, st := range []State{StateJoining, StateDraining, StateGone, ""} {
		base := EndpointLifecycle{State: st, EnteredAt: ts}
		marked := base.WithInitialSync()
		require.False(t, marked.IsInitialSync())
		require.False(t, base.IsInitialSync())
	}

	confirmed := EndpointLifecycle{
		State:       StateActive,
		EnteredAt:   ts,
		Admissions:  4,
		Completions: 2,
		InFlight:    1,
	}
	initSync := confirmed.WithInitialSync()
	require.False(t, confirmed.IsInitialSync())
	require.True(t, initSync.IsInitialSync())

	clonedInit, ok := initSync.Clone().(*EndpointLifecycle)
	require.True(t, ok)
	require.NotSame(t, &initSync, clonedInit)
	require.True(t, clonedInit.IsInitialSync())
	clonedInit.State = StateJoining
	require.False(t, clonedInit.IsInitialSync())
	require.True(t, initSync.IsInitialSync())

	// Value decode round-trip.
	var buf bytes.Buffer
	require.NoError(t, gob.NewEncoder(&buf).Encode(&initSync))
	var decoded EndpointLifecycle
	require.NoError(t, gob.NewDecoder(bytes.NewReader(buf.Bytes())).Decode(&decoded))
	require.True(t, initSync.EnteredAt.Equal(decoded.EnteredAt))
	require.Equal(t, initSync.State, decoded.State)
	require.Equal(t, initSync.Admissions, decoded.Admissions)
	require.Equal(t, initSync.Completions, decoded.Completions)
	require.Equal(t, initSync.InFlight, decoded.InFlight)
	require.True(t, decoded.IsInitialSync())

	// Deterministic gob encoding for identical values.
	var buf2 bytes.Buffer
	require.NoError(t, gob.NewEncoder(&buf2).Encode(&initSync))
	require.Equal(t, buf.Bytes(), buf2.Bytes())

	// Pointer-prototype decode matching crossreplica.DecodeValue.
	var proto *EndpointLifecycle
	target := reflect.New(reflect.TypeOf(proto))
	require.NoError(t, gob.NewDecoder(bytes.NewReader(buf.Bytes())).Decode(target.Interface()))
	decodedPtr, ok := target.Elem().Interface().(*EndpointLifecycle)
	require.True(t, ok)
	require.NotNil(t, decodedPtr)
	require.True(t, decodedPtr.IsInitialSync())
	require.True(t, initSync.EnteredAt.Equal(decodedPtr.EnteredAt))
	require.Equal(t, initSync.Admissions, decodedPtr.Admissions)
	require.Equal(t, initSync.Completions, decodedPtr.Completions)
	require.Equal(t, initSync.InFlight, decodedPtr.InFlight)

	// Wire payload with InitialSync=true on a non-active state normalizes to false.
	var badWire bytes.Buffer
	require.NoError(t, gob.NewEncoder(&badWire).Encode(endpointLifecycleWire{
		State:       StateJoining,
		EnteredAt:   ts,
		InitialSync: true,
	}))
	var normalized EndpointLifecycle
	require.NoError(t, normalized.GobDecode(badWire.Bytes()))
	require.Equal(t, StateJoining, normalized.State)
	require.False(t, normalized.IsInitialSync())

	// JSON encoding exposes only the 5 exported fields.
	rawJSON, err := json.Marshal(initSync)
	require.NoError(t, err)
	var fields map[string]any
	require.NoError(t, json.Unmarshal(rawJSON, &fields))
	require.Len(t, fields, 5)
	require.Contains(t, fields, "state")
	require.Contains(t, fields, "enteredAt")
	require.Contains(t, fields, "admissions")
	require.Contains(t, fields, "completions")
	require.Contains(t, fields, "inFlight")
}

func BenchmarkEndpointLifecycle_Clone(b *testing.B) {
	orig := &EndpointLifecycle{
		State:       StateActive,
		EnteredAt:   time.Now(),
		Admissions:  100,
		Completions: 98,
		InFlight:    2,
	}
	var sink fwkdl.Cloneable
	b.ReportAllocs()
	for b.Loop() {
		sink = orig.Clone()
	}
	_ = sink
}

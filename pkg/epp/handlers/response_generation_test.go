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

package handlers

import (
	"testing"
	"time"
)

func TestObserveOpenAIStream(t *testing.T) {
	start := time.Now()
	var r RequestContext
	r.observeOpenAIStream([]byte("data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n: ping\n"), start)
	if !r.GeneratedTokenTimestamp.IsZero() || r.StreamCompleted {
		t.Fatal("role and keepalive produced a generation event")
	}
	tokenAt := start.Add(time.Millisecond)
	r.observeOpenAIStream([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"word\"}}]}\n"), tokenAt)
	if !r.GeneratedTokenTimestamp.Equal(tokenAt) || r.StreamCompleted {
		t.Fatal("generation time was not recorded or stream completed before the terminator")
	}
	r.observeOpenAIStream([]byte("data: [DONE]\r\n"), tokenAt.Add(time.Millisecond))
	if !r.StreamCompleted || !r.GeneratedTokenTimestamp.Equal(tokenAt) {
		t.Fatal("stream completion changed the first generation time")
	}
}

func TestObserveOpenAIStreamError(t *testing.T) {
	var r RequestContext
	r.observeOpenAIStream([]byte("data: {\"error\":{\"message\":\"generation failed\"}}\n\ndata: [DONE]\n"), time.Now())
	if r.StreamCompleted {
		t.Fatal("a stream error was recorded as a successful terminal event")
	}
}

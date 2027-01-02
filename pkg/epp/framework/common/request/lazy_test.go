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

package request

import (
	"sync"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestLazy(t *testing.T) {
	var zero Lazy[[]int]
	assert.Nil(t, zero.Get())

	set := NewLazy("set")
	assert.Equal(t, "set", set.Get())

	var loads atomic.Int32
	computed := NewLazyFunc(func() int { return int(loads.Add(1)) })
	assert.Zero(t, loads.Load(), "load must wait for the first Get")
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() { assert.Equal(t, 1, computed.Get()) })
	}
	wg.Wait()
	assert.Equal(t, int32(1), loads.Load())
}

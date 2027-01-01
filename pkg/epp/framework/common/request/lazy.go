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

import "sync"

// Lazy holds a value that is either set or computed by the first call of Get.
// The zero Lazy holds the zero value of T.
type Lazy[T any] struct {
	value T
	load  func() T
}

// NewLazy returns a Lazy that holds value.
func NewLazy[T any](value T) Lazy[T] {
	return Lazy[T]{value: value}
}

// NewLazyFunc returns a Lazy whose first Get runs load, once, and keeps the
// result.
func NewLazyFunc[T any](load func() T) Lazy[T] {
	return Lazy[T]{load: sync.OnceValue(load)}
}

// Get returns the value. It is safe for concurrent use. All calls share one
// value, so callers must not modify it.
func (l *Lazy[T]) Get() T {
	if l.load != nil {
		return l.load()
	}
	return l.value
}

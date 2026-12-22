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

package statesync

import "time"

// Defaults shared by every cross-replica publisher, so the data layer and flow control publishers
// keep the same crossReplica contract.
const (
	// DefaultSyncInterval is the publish cadence when none is configured.
	DefaultSyncInterval = 200 * time.Millisecond
	// DefaultPublishTimeout bounds one publish when none is configured.
	DefaultPublishTimeout = time.Second
	// PublishFailureLogInterval is the minimum gap between two logged publish failures.
	PublishFailureLogInterval = 30 * time.Second
)

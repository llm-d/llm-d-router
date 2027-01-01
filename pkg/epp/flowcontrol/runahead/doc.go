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

// Package runahead implements a feedforward adaptive run-ahead controller for
// disaggregated inference admission. It sizes the active run-ahead limit from
// sliding-window decode completion rate and smoothed prefill duration, bounds
// it by a prefill-adjusted KV-lease ceiling and configured min/max limits, and
// falls back to the configured static limit on cold-start, idle, or unhealthy
// telemetry.
package runahead

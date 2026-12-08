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

package types

import "time"

// RecentWaitWindow is how far back the recent wait of a priority band looks, both on the EPP that
// exports it and on the multi-cluster hub that scrapes it. Scrapes are seconds apart and most see
// no request leave a busy band, so a per-scrape mean would be 0 between departures and hide the backlog.
const RecentWaitWindow = 30 * time.Second

// PredictedWaitMinBusy is how long a band must hold requests within RecentWaitWindow before its
// dispatches give a drain rate.
const PredictedWaitMinBusy = 2 * time.Second

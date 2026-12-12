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

package metrics

import (
	"testing"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

// One completed usage, one completed response with no usage object, and one shed
// are two complete records out of three.
func TestUsageRecordsCompletenessFraction(t *testing.T) {
	Reset()
	t.Cleanup(Reset)

	RecordUsageRecord("northwind", "completed", true)
	RecordUsageRecord("northwind", "completed", false)
	RecordUsageRecord("", "shed", true)

	complete := testutil.ToFloat64(llmdUsageRecordsTotal.WithLabelValues("northwind", "completed", "true")) +
		testutil.ToFloat64(llmdUsageRecordsTotal.WithLabelValues(reqcommon.DefaultFairnessID, "shed", "true"))
	incomplete := testutil.ToFloat64(llmdUsageRecordsTotal.WithLabelValues("northwind", "completed", "false"))
	assert.Equal(t, 2.0, complete)
	assert.Equal(t, 1.0, incomplete)
	assert.InDelta(t, 2.0/3.0, complete/(complete+incomplete), 0.0001)
	assert.Equal(t, 0.0, testutil.ToFloat64(llmdUsageRecordsTotal.WithLabelValues("", "shed", "true")),
		"a missing fairness id is labeled default-flow")
}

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

package registry

import (
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	testclock "k8s.io/utils/clock/testing"
)

func TestStandingQueueKeepsShortBudgetThroughBriefRelief(t *testing.T) {
	const long, short = 10 * time.Second, 2 * time.Second
	clk := testclock.NewFakeClock(time.Unix(100, 0))
	q := newStandingQueue(long, short, clk)
	q.Start()
	enqueued := clk.Now()
	clk.Step(long)
	q.RecordDispatch(enqueued, clk.Now())
	require.True(t, q.ExpiryCutoff(clk.Now(), time.Time{}).IsZero(), "backlog alone does not make the flow standing")
	q.LongBudgetExpired(clk.Now().Add(-short), clk.Now())
	require.True(t, q.ExpiryCutoff(clk.Now().Add(short), time.Time{}).IsZero(),
		"a request that waited less than the long budget does not make the flow standing")

	q.LongBudgetExpired(enqueued, clk.Now())
	standing := clk.Now()
	require.True(t, q.ExpiryCutoff(standing.Add(short-time.Nanosecond), time.Time{}).IsZero(),
		"queued requests get a full short budget from the moment the flow stands")
	clk.Step(short)
	require.True(t, q.ExpiryCutoff(clk.Now(), time.Time{}).Equal(standing))
	q.RecordDispatch(clk.Now().Add(-short), clk.Now())

	clk.Step(short / 2)
	q.RecordDispatch(clk.Now(), clk.Now())
	require.False(t, q.ExpiryCutoff(clk.Now(), time.Time{}).IsZero(),
		"a short wait within one short budget of a long one keeps the flow standing")

	clk.Step(short / 2)
	q.RecordDispatch(clk.Now(), clk.Now())
	require.True(t, q.ExpiryCutoff(clk.Now(), time.Time{}).IsZero(),
		"a short wait one short budget after the last long one ends the standing state")
}

func TestStandingQueueOutsideABandIgnoresCallersLeaving(t *testing.T) {
	const long, short = 30 * time.Second, 3 * time.Second
	clk := testclock.NewFakeClock(time.Unix(100, 0))
	q := newStandingQueue(long, short, clk)
	q.CallerLeft(long, 0, clk.Now())
	require.True(t, q.ExpiryCutoff(clk.Now().Add(short), time.Time{}).IsZero(),
		"a queue outside a band has no count of queued requests to compare with")
}

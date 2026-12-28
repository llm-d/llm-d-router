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

package latencyobserver

import (
	"fmt"
	"math"
	"sort"
	"time"

	"github.com/DataDog/sketches-go/ddsketch"

	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
)

const (
	// defaultRelativeAccuracy bounds the relative error of every published
	// percentile and is overridable per deployment. 1% is the tightest practical
	// setting: it cost about 2.4 KB of bins per bucket on the TTFT range and
	// 3.4 KB on the per-token range, and held p50 and p95 within 1% of exact on
	// samples spanning those ranges. Widening it trades accuracy for bins, never
	// the reverse, so accuracy is the default.
	defaultRelativeAccuracy = 0.01

	// Values are clamped before insertion because a sketch's bin span follows the
	// range it observes: one pathological sample widens every bucket's store.
	// Below the floor a value is beneath any useful resolution; above the ceiling
	// it is a stalled stream rather than a rate, and clamping keeps it in the
	// distribution at the top instead of stretching the span to fit it.
	minValueSeconds = 1e-4
	maxValueSeconds = 30.0

	// Edge steps: the load axes double from their first step up to the configured
	// ceiling. Tokens start at 1k because a thousand tokens is roughly the
	// resolution a KV footprint needs; requests start at 1 so a single in-flight
	// request gets its own bucket.
	tokenEdgeStep   = 1024
	requestEdgeStep = 1

	// floorHistorySize bounds the P10 samples the service floor is drawn from.
	// The oldest sample is dropped when full, so the history spans a fixed time
	// window and the floor follows an endpoint that becomes permanently slower.
	floorHistorySize = 128

	// floorHistoryInterval is the shortest spacing between two floor-history
	// samples, so the history spans time rather than flushes. One sample per ten
	// seconds gives a history of about twenty minutes.
	floorHistoryInterval = 10 * time.Second

	// pruneBelow drops a bucket whose decayed mass has fallen beneath it. Mass
	// decays asymptotically, so without this a bucket keeps an ever-fainter
	// population and its store is never released.
	pruneBelow = 0.5
)

// geometricEdges returns bucket lower edges doubling from first up to ceiling,
// always starting at 0. Bucket i covers [edges[i], edges[i+1]); the last covers
// [edges[n-1], +inf). Doubling puts resolution where load is small, which is
// where latency changes fastest.
func geometricEdges(first, ceiling int64) []int64 {
	edges := []int64{0}
	for v := first; v > 0 && v <= ceiling; v *= 2 {
		edges = append(edges, v)
		if v > math.MaxInt64/2 {
			break
		}
	}
	return edges
}

// loadBucket is one bucket's observations: a sketch for the distribution plus the
// two scalars needed to locate it on the load axis.
type loadBucket struct {
	// sketch is nil until the bucket first receives an observation, so a bucket a
	// workload never reaches costs nothing.
	sketch *ddsketch.DDSketch
	// mass is the decayed observation count, fractional once decay has run.
	mass float64
	// sumLoad is the decayed sum of the axis values, so the bucket reports the
	// load it actually saw rather than its nominal range.
	sumLoad float64
}

// loadWindow collects one metric's observations, bucketed by an endpoint's load
// and summarised as a sketch per bucket.
type loadWindow struct {
	edges    []int64
	buckets  []loadBucket
	accuracy float64
	// floorHistory holds the P10 of each published merged view, so the floor can
	// survive a lull in which the window itself decays below the publish threshold.
	floorHistory []float64
	// lastFloorAt is when the newest history sample was taken.
	lastFloorAt time.Time
}

func newLoadWindow(edges []int64, accuracy float64) *loadWindow {
	return &loadWindow{
		edges:    edges,
		buckets:  make([]loadBucket, len(edges)),
		accuracy: accuracy,
	}
}

// indexOf returns the bucket an axis value belongs to.
func (w *loadWindow) indexOf(load int64) int {
	if load <= 0 {
		return 0
	}
	// The first edge above the value; one before it is the bucket that holds it.
	i := sort.Search(len(w.edges), func(i int) bool { return w.edges[i] > load })
	return i - 1
}

// add records one observation against the load it was taken at.
func (w *loadWindow) add(load int64, value float64) error {
	index := w.indexOf(load)
	bucket := &w.buckets[index]
	if bucket.sketch == nil {
		sketch, err := ddsketch.NewDefaultDDSketch(w.accuracy)
		if err != nil {
			return fmt.Errorf("building sketch for bucket %d: %w", index, err)
		}
		bucket.sketch = sketch
	}
	if err := bucket.sketch.Add(clampValue(value)); err != nil {
		return fmt.Errorf("adding observation to bucket %d: %w", index, err)
	}
	bucket.mass++
	bucket.sumLoad += float64(load)
	return nil
}

// decay ages every bucket by factor, so recent observations dominate. Buckets
// whose mass falls beneath pruneBelow are released, which bounds memory to the
// load range the workload still reaches.
func (w *loadWindow) decay(factor float64) {
	if factor < 0 || factor >= 1 {
		return
	}
	if factor == 0 {
		// Factor zero is full decay, for example an elapsed time long enough
		// that 0.5^(elapsed/halfLife) underflows: every observation loses all
		// its weight and every bucket is released. Reweight rejects zero, so the
		// buckets are reset here.
		for i := range w.buckets {
			w.buckets[i] = loadBucket{}
		}
		return
	}
	for i := range w.buckets {
		bucket := &w.buckets[i]
		if bucket.sketch == nil {
			continue
		}
		if err := bucket.sketch.Reweight(factor); err != nil {
			continue
		}
		bucket.mass *= factor
		bucket.sumLoad *= factor
		if bucket.mass < pruneBelow {
			*bucket = loadBucket{}
		}
	}
}

// clampValue keeps an observation inside the range the sketches are sized for.
func clampValue(value float64) float64 {
	if math.IsNaN(value) {
		return minValueSeconds
	}
	return min(max(value, minValueSeconds), maxValueSeconds)
}

// snapshot summarises the window as a curve plus the merged view of the same
// observations. Buckets below bucketMin and an overall below minMass are
// withheld, since a percentile over a handful of observations describes nothing.
// It also folds the merged view's P10 into the floor history, so it mutates the
// window; caller must hold the endpoint's lock.
func (w *loadWindow) snapshot(axis attrlatency.LoadAxis, minMass, bucketMin float64, total int64, now time.Time) *attrlatency.LoadBuckets {
	snapshot := &attrlatency.LoadBuckets{
		Axis:                 axis,
		TotalRequests:        total,
		CalibrationThreshold: minMass,
		BucketThreshold:      bucketMin,
	}

	if w.mass() >= minMass {
		snapshot.Overall = percentilesOf(w.merged())
		w.recordFloor(snapshot.Overall.P10, now)
	}
	snapshot.Floor = w.floor()

	buckets := make([]attrlatency.BucketPercentiles, 0, len(w.buckets))
	for i := range w.buckets {
		bucket := &w.buckets[i]
		if bucket.sketch == nil || bucket.mass < bucketMin || bucket.mass <= 0 {
			continue
		}
		summary := attrlatency.BucketPercentiles{
			LoadMin:     w.edges[i],
			MeanLoad:    bucket.sumLoad / bucket.mass,
			Percentiles: percentilesOf(bucket.sketch),
		}
		if i+1 < len(w.edges) {
			summary.LoadMax = w.edges[i+1]
		}
		buckets = append(buckets, summary)
	}
	snapshot.Buckets = buckets
	return snapshot
}

// recordFloor adds one flush's P10 to the floor history, dropping the oldest
// sample once the history is full. A sample is taken at most once per
// floorHistoryInterval, so the history spans time rather than flushes.
func (w *loadWindow) recordFloor(p10 float64, now time.Time) {
	if p10 <= 0 {
		return
	}
	if !w.lastFloorAt.IsZero() && now.Sub(w.lastFloorAt) < floorHistoryInterval {
		return
	}
	w.lastFloorAt = now
	w.floorHistory = append(w.floorHistory, p10)
	if len(w.floorHistory) > floorHistorySize {
		w.floorHistory = w.floorHistory[len(w.floorHistory)-floorHistorySize:]
	}
}

// floor is a low percentile of the P10 history, or zero before any flush has
// produced one.
func (w *loadWindow) floor() float64 {
	if len(w.floorHistory) == 0 {
		return 0
	}
	sorted := append([]float64(nil), w.floorHistory...)
	sort.Float64s(sorted)
	return sorted[int(0.10*float64(len(sorted)-1))]
}

// mass is the decayed observation count across every bucket.
func (w *loadWindow) mass() float64 {
	var total float64
	for i := range w.buckets {
		total += w.buckets[i].mass
	}
	return total
}

// merged combines every bucket's sketch into one distribution, which is the view
// a window without a load split would publish.
func (w *loadWindow) merged() *ddsketch.DDSketch {
	merged, err := ddsketch.NewDefaultDDSketch(w.accuracy)
	if err != nil {
		return nil
	}
	for i := range w.buckets {
		if w.buckets[i].sketch == nil {
			continue
		}
		if err := merged.MergeWith(w.buckets[i].sketch); err != nil {
			return nil
		}
	}
	return merged
}

// percentilesOf reads the published quantiles out of a sketch.
//
// The library's GetValueAtQuantile derives its rank from q * (count - 1). With
// decayed weights the count is fractional and every observation keeps the same
// share, yet the -1 term still moves the rank: a flush with no new samples can
// move the median across a gap between values. Taking the first bin whose
// cumulative weight reaches q * count depends only on the proportions, so decay
// alone never changes the reported value.
//
// The comparison carries a small tolerance relative to the total. Decay makes
// the weights fractional, and a cumulative sum that should land exactly on a
// cutoff can land one floating-point step below it; without the tolerance the
// bin crosses back over the cutoff as the values decay and the percentile jumps.
func percentilesOf(sketch *ddsketch.DDSketch) attrlatency.Percentiles {
	if sketch == nil {
		return attrlatency.Percentiles{}
	}
	total := sketch.GetCount()
	if total <= 0 {
		return attrlatency.Percentiles{}
	}
	targets := [5]float64{0.10, 0.50, 0.90, 0.95, 0.99}
	var values [5]float64
	next := 0
	var cumulative float64
	const weightTolerance = 1e-12
	// ForEach visits bins in ascending value order. The library does not guarantee
	// that order, but the default dense store iterates min..max index, and
	// TestSnapshotMatchesExactPercentiles would fail if it changed.
	sketch.ForEach(func(value, count float64) bool {
		cumulative += count
		for next < len(targets) && cumulative+weightTolerance*total >= targets[next]*total {
			values[next] = value
			next++
		}
		return next == len(targets)
	})
	for i := next; i < len(targets); i++ {
		if i > 0 {
			values[i] = values[i-1]
		}
	}
	return attrlatency.Percentiles{
		Requests: total,
		P10:      values[0],
		P50:      values[1],
		P90:      values[2],
		P95:      values[3],
		P99:      values[4],
	}
}

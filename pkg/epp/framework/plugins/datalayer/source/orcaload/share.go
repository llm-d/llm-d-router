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

package orcaload

import (
	"bytes"
	"context"
	"encoding/gob"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync"
	"time"

	k8stypes "k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrloadsnapshot "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/loadsnapshot"
)

const (
	stateKeyPrefix = "orca-load:"
	// ageRenewal is the shortest time between two encodings of one report.
	ageRenewal = time.Second
	// peerRunTTL is how long a run that sends no new report is remembered.
	peerRunTTL = time.Minute
	// The clocks of two replicas drift apart by less than one part in maxDrift.
	maxDrift = 10_000
	// peerMargin is more than the quickest delivery between two replicas takes.
	peerMargin = 10 * time.Millisecond
)

// errEndpointNotReady is returned by ImportCrossReplica for an endpoint whose add event
// or first scrape is still to come. The runtime then imports the reports again.
var errEndpointNotReady = errors.New("orca-load-source: endpoint not scraped yet")

// sharedReport is a load report of an endpoint as replicas exchange it.
type sharedReport struct {
	// Publisher names one run of a source. Read is the time from its start to the
	// response, so both together identify a report, and Read orders those of one run.
	Publisher string
	Read      time.Duration
	// Age is the time from the response to the encoding. It was measured on the
	// publisher's clock, so clock skew between replicas does not change it.
	Age time.Duration

	Present                  attrloadsnapshot.FieldMask
	RunningReqs, WaitingReqs int64
	KVCacheUsage             float64
}

// sharedReports holds the last report of each replica that has a fresh one. It does
// not change once it is published.
type sharedReports struct {
	Reports []sharedReport

	encode  sync.Once
	encoded []byte
	err     error
}

var _ fwkdl.EncodedValue = (*sharedReports)(nil)

// Clone implements fwkdl.Cloneable.
func (r *sharedReports) Clone() fwkdl.Cloneable { return r }

// Encoded implements fwkdl.EncodedValue.
func (r *sharedReports) Encoded() ([]byte, error) {
	r.encode.Do(func() {
		var buf bytes.Buffer
		r.err = gob.NewEncoder(&buf).Encode(r)
		r.encoded = buf.Bytes()
	})
	return r.encoded, r.err
}

// CrossReplicaState publishes the last report that this replica read from each
// endpoint. ImportCrossReplica writes the reports of the others, so no attribute is
// installed.
func (s *Source) CrossReplicaState() fwkdl.CrossReplicaSpec {
	return fwkdl.CrossReplicaSpec{
		StateKey:     fwkdl.StateKey(stateKeyPrefix + s.typedName.Name),
		Read:         s.ownReport,
		Aggregate:    joinReports,
		SyncDisabled: !s.share,
	}
}

// ownReport returns this replica's last report of an endpoint, or an empty value
// when it has none, its lease ran out or the endpoint has several engines by now. The
// same report keeps its encoding, which peers then take as unchanged. Only a replica
// that first receives an old report needs its current age, so the age is renewed when
// it has doubled.
func (s *Source) ownReport(endpointID string) fwkdl.Cloneable {
	cur, _ := s.loadOf(endpointID)
	if cur == nil || !cur.oneEngine() {
		return &sharedReports{}
	}
	own, now := cur.own.Load(), time.Now()
	if !own.FreshAt(now) {
		return &sharedReports{}
	}
	read, age := own.ObservedAt.Sub(s.started), now.Sub(own.ObservedAt)
	if last := cur.published.Load(); last != nil && last.Reports[0].Read == read && age < max(ageRenewal, 2*last.Reports[0].Age) {
		return last
	}
	next := &sharedReports{Reports: []sharedReport{{
		Publisher: s.publisher, Read: read, Age: age,
		Present: own.Present, RunningReqs: own.RunningReqs, WaitingReqs: own.WaitingReqs, KVCacheUsage: own.KVCacheUsage,
	}}}
	cur.published.Store(next)
	return next
}

// joinReports returns the reports of all replicas.
func joinReports(values []any) any {
	joined := &sharedReports{}
	for _, value := range values {
		if reports, ok := value.(*sharedReports); ok {
			joined.Reports = append(joined.Reports, reports.Reports...)
		}
	}
	return joined
}

// peerRun is what this replica knows of one run of a peer's source.
type peerRun struct {
	// started is when the run began on this replica's clock, estimated from the
	// reports that arrived until heard.
	started, heard time.Time
	// timed is set once a report arrived that the run read after the first contact.
	timed bool
}

// runOf returns the run that published a report which arrives now. A report that was
// held up, as by a reconnect, gives a start that is too late, so the earliest estimate
// counts, plus what the clocks can have drifted since. next is whether the run sent an
// earlier report of the same endpoint.
func (s *Source) runOf(report sharedReport, next bool, now time.Time) peerRun {
	s.runsMu.Lock()
	defer s.runsMu.Unlock()
	run, known := s.runs[report.Publisher]
	if !known {
		maps.DeleteFunc(s.runs, func(_ string, old peerRun) bool { return now.Sub(old.heard) > peerRunTTL })
	}
	started, earliest := now.Add(-report.Age-report.Read), run.started.Add(now.Sub(run.heard)/maxDrift)
	if known && earliest.Before(started) {
		started = earliest
	}
	run = peerRun{started: started, heard: now, timed: run.timed || next}
	s.runs[report.Publisher] = run
	return run
}

// ImportCrossReplica offers a peer's report as the endpoint's LoadSnapshot. The time
// of the response follows from the start of the peer's run, so a report that arrives
// late does not look newer than it is. The first reports of a run can be late without a
// sign of it, and do not replace a fresh one of this replica. An endpoint that this
// source does not read is skipped.
func (s *Source) ImportCrossReplica(_ context.Context, endpointID string, peer any) error {
	in, ok := peer.(*sharedReports)
	if !ok {
		return fmt.Errorf("load reports of %s have unexpected type %T", endpointID, peer)
	}
	cur, known := s.loadOf(endpointID)
	switch {
	case len(in.Reports) > 0 && (!known || cur != nil && cur.endpoint.GetMetrics().KVCacheUsageSeries == 0):
		return errEndpointNotReady
	case cur == nil || !cur.oneEngine():
		return nil
	}
	cur.importMu.Lock()
	defer cur.importMu.Unlock()
	now := time.Now()
	for _, report := range in.Reports {
		last, next := cur.imported[report.Publisher]
		if next && report.Read <= last {
			continue
		}
		cur.imported[report.Publisher] = report.Read
		run := s.runOf(report, next, now)
		if !run.timed && cur.own.Load().FreshAt(now) {
			continue
		}
		offer(&cur.peer, &attrloadsnapshot.LoadSnapshot{
			ObservedAt: run.started.Add(report.Read), StalenessTTL: s.ttl,
			Present: report.Present, RunningReqs: report.RunningReqs, WaitingReqs: report.WaitingReqs, KVCacheUsage: report.KVCacheUsage,
		})
	}
	maps.DeleteFunc(cur.imported, func(publisher string, _ time.Duration) bool {
		return !slices.ContainsFunc(in.Reports, func(report sharedReport) bool { return report.Publisher == publisher })
	})
	return nil
}

// loadOf is load for an endpoint that the data layer names by the string form of its ID.
func (s *Source) loadOf(endpointID string) (cur *endpointLoad, known bool) {
	namespace, name, _ := strings.Cut(endpointID, "/")
	return s.load(k8stypes.NamespacedName{Namespace: namespace, Name: name})
}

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
)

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
// when it has none or its lease ran out. The same report keeps its encoding, which
// peers then take as unchanged. Only a replica that first receives an old report
// needs its current age, so the age is renewed when it has doubled.
func (s *Source) ownReport(endpointID string) fwkdl.Cloneable {
	cur := s.loadOf(endpointID)
	if cur == nil {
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

// ImportCrossReplica makes a peer's report the endpoint's LoadSnapshot when it is
// newer than the one there. The time of the response is estimated from its age, and
// is late by the time the report spent in transit. A report that arrives again keeps
// its first estimate. An endpoint that this source does not follow is skipped.
func (s *Source) ImportCrossReplica(_ context.Context, endpointID string, peer any) error {
	in, ok := peer.(*sharedReports)
	if !ok {
		return fmt.Errorf("load reports of %s have unexpected type %T", endpointID, peer)
	}
	cur := s.loadOf(endpointID)
	if cur == nil {
		return nil
	}
	cur.importMu.Lock()
	defer cur.importMu.Unlock()
	now := time.Now()
	for _, report := range in.Reports {
		if last, known := cur.imported[report.Publisher]; known && report.Read <= last {
			continue
		}
		cur.imported[report.Publisher] = report.Read
		offer(&cur.latest, &attrloadsnapshot.LoadSnapshot{
			ObservedAt: now.Add(-report.Age), StalenessTTL: s.ttl,
			Present: report.Present, RunningReqs: report.RunningReqs, WaitingReqs: report.WaitingReqs, KVCacheUsage: report.KVCacheUsage,
		})
	}
	maps.DeleteFunc(cur.imported, func(publisher string, _ time.Duration) bool {
		return !slices.ContainsFunc(in.Reports, func(report sharedReport) bool { return report.Publisher == publisher })
	})
	return nil
}

// loadOf returns what the source holds for an endpoint that the data layer names by
// the string form of its ID, or nil.
func (s *Source) loadOf(endpointID string) *endpointLoad {
	namespace, name, _ := strings.Cut(endpointID, "/")
	cur, _ := s.load(k8stypes.NamespacedName{Namespace: namespace, Name: name})
	return cur
}

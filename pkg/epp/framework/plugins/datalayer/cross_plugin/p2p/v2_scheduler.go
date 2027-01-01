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

package p2p

import (
	"cmp"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"google.golang.org/protobuf/encoding/protowire"
	"google.golang.org/protobuf/proto"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/crossreplica"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	inflightloadconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload/constants"
)

type transferKind uint8

const (
	transferSnapshot transferKind = iota
	transferSequence
	transferRepair

	defaultBulkAllowance = int(32_000_000 * maintenanceInterval / time.Second)
	seqTargetPageBytes   = 64 << 10
)

// mu is last in lock order. The stream sends its grant without holding mu.
type outboundScheduler struct {
	mu              sync.Mutex
	refill          time.Time
	remaining, peer int
	ready           []pendingGrant
}

type pendingGrant struct {
	q *linkQueue
	p *dispatch
}

type transfer struct {
	id      [2]string
	payload []byte
	batch   *deleteBatch
	val     fwkdl.SequencedValue
	// Immutable wire sizes for the window ending at tip. Markers need none.
	elemSizes                         []int
	epoch, base, from, tip, requested uint64
	needed                            int
	delCursor                         uint32
	kind                              transferKind
	priority, isDelete, protected     bool
}

type encodedFrame struct {
	whole *dispatch
	once  sync.Once
	frame []byte
	err   error
}
type deleteBatch struct {
	ids      []string
	wireSize int
	enc      encodedFrame
}

// Only completion touches job. The writer uses the captured fields.
type dispatchItem struct {
	job                    *transfer
	endpointID             string
	epoch, base, from, end uint64
	val                    fwkdl.SequencedValue
	payload                int
	data                   []byte
}

type dispatch struct {
	shared, priority, isDelete bool
	stateKey                   string
	kind                       transferKind
	primary                    *transfer
	tip                        uint64
	size                       int
	jobs                       []*transfer
	items                      []dispatchItem
	inlineItem                 [1]dispatchItem
	delBatch                   *deleteBatch
	delFrom, delTo             int
	enc                        *encodedFrame
}

func isPriorityStateKey(key fwkdl.StateKey) bool {
	return strings.HasPrefix(string(key), inflightloadconstants.InFlightLoadStateKeyPrefix) ||
		strings.HasPrefix(string(key), attrmetrics.ScrapeStateKeyPrefix) ||
		strings.HasPrefix(string(key), crossreplica.PriorityBandDemandStateKeyPrefix) ||
		strings.HasPrefix(string(key), crossreplica.PriorityBandSnapshotStateKeyPrefix)
}

func (job *transfer) needsRepairSizes() bool {
	return job.kind == transferRepair && max(job.base, job.requested) < job.sizeBase()
}

// A same-tip trim preserves the wire sizes of the surviving generations.
func (job *transfer) trim(w *sentSequence) {
	// A trim can overtake an unlocked delta or repair measurement.
	if w.elemSizes == nil && w.base < w.tip {
		w.elemSizes, w.elemCap = trimSizes(job.elemSizes, len(job.elemSizes), w.base-job.sizeBase())
	}
	job.base, job.from, job.val, job.needed = w.base, max(w.base, job.from), w.value, 0
	job.elemSizes = w.elemSizes
	if job.from == job.tip {
		job.val, job.elemSizes = nil, nil
	}
}

// mergeSequence returns true if the queued transfer already covers the offer.
func (q *linkQueue) mergeSequence(old, job *transfer) bool {
	switch {
	case old.kind == transferSnapshot || job.kind == transferSnapshot || old.epoch < job.epoch:
		return false
	case old.epoch > job.epoch:
		return true
	case job.kind == transferRepair:
		// A marker may overtake the unlocked lookup. Leave the repair pending
		// for a fresh lookup so the payload matches the new window.
		if (old.tip > job.tip || old.base > job.base) && old.elemSizes == nil {
			return true
		}
		if old.tip >= job.tip && old.base >= job.base {
			if old.elemSizes != nil && (old.tip > job.tip || old.base > job.base || old.sizeBase() < job.sizeBase()) {
				job.val, job.elemSizes = old.val, old.elemSizes
			}
			job.base, job.tip = old.base, old.tip
		}
		job.from = max(min(old.from, job.from), job.base, job.sizeBase())
		return false
	case old == q.inFlight && old.kind == transferRepair && job.tip == old.tip && job.base > old.base:
		// A final repair page cannot acknowledge a later trim at the same tip.
		return false
	}
	if job.tip >= old.tip && job.base >= old.base {
		// An append can retract earlier payloads. Use the new window's sizes
		// even for the unsent prefix, and retain them on marker refreshes.
		if job.elemSizes != nil || job.tip != old.tip {
			old.val, old.elemSizes = job.val, job.elemSizes
		}
		old.base, old.tip, old.needed = job.base, job.tip, 0
	}
	if old.elemSizes == nil && old.tip == job.tip {
		old.val, old.elemSizes = job.val, job.elemSizes
	}
	if old.kind == transferSequence {
		old.from = min(old.from, job.from)
	}
	old.from = max(old.from, old.base, old.sizeBase())
	if old.from == old.tip {
		old.val, old.elemSizes = nil, nil
	}
	return true
}

// A batch survives a later publish of any one of its endpoints.
type transferKey struct {
	id    [2]string
	batch *transfer
}

func (job *transfer) key() transferKey {
	if job.protected {
		return transferKey{batch: job}
	}
	return transferKey{id: job.id}
}

type transferLane struct {
	entries     []*transfer
	head, count int
}

type queueSlot struct {
	lane *transferLane // nil denotes the repair at the head of the tracker.
	idx  int
}

func (q *linkQueue) at(slot queueSlot) *transfer {
	if slot.lane == nil {
		return q.repair
	}
	return slot.lane.entries[slot.idx]
}

func (q *linkQueue) lane(j *transfer) *transferLane {
	if j.kind == transferRepair {
		return nil
	}
	if j.priority {
		return &q.prio
	}
	return &q.bulk
}

func (q *linkQueue) isEmpty() bool { return len(q.index) == 0 }

func (q *linkQueue) protect(job *transfer) {
	slot := q.index[job.key()]
	delete(q.index, job.key())
	job.protected = true
	q.index[job.key()] = slot
}

type offerResult uint8

const (
	offerAccepted offerResult = iota
	offerQueueFull
	offerTooLarge
)

func (q *linkQueue) canAcceptDelete(job *transfer) bool {
	if q.deletes < sendQueueLimit && q.deleteBytes+job.deleteBytes() <= maxV2QueuedBytes {
		return true
	}
	if !job.protected {
		return false
	}

	// Only indexed single deletes can free capacity, once per endpoint.
	seen := make(map[string]struct{})
	var freedBytes int64
	for _, id := range job.batch.ids {
		if _, ok := seen[id]; ok {
			continue
		}
		slot, ok := q.index[transferKey{id: [2]string{job.id[0], id}}]
		if !ok {
			continue
		}
		if old := q.at(slot); old.isDelete {
			seen[id] = struct{}{}
			freedBytes += old.deleteBytes()
		}
	}
	return q.deletes-len(seen) < sendQueueLimit && q.deleteBytes-freedBytes+job.deleteBytes() <= maxV2QueuedBytes
}

func (job *transfer) releaseInputs() {
	job.val, job.payload, job.elemSizes = nil, nil, nil
}

// A retired job can still be referenced by an outstanding completion.
func (q *linkQueue) retire(job *transfer) {
	if q.remove(job) {
		job.releaseInputs()
	}
}

func (q *linkQueue) offer(job *transfer, clone bool) offerResult {
	if job.isDelete && job.deleteBytes() > maxV2MessageBytes {
		q.deleteDrops++
		return offerTooLarge
	}
	lane := q.lane(job)
	slot, found := q.index[job.key()]
	if found {
		old := q.at(slot)
		switch {
		case old.isDelete && !job.isDelete:
			// Preserve the removal until the writer confirms it, even across reconnect.
			q.protect(old)
			found = false
		case old.isDelete:
			return offerAccepted
		case q.mergeSequence(old, job):
			// An in-flight repair advances its requested offset on completion.
			if old != q.inFlight && old.needsRepairSizes() {
				q.retire(old)
			}
			return offerAccepted
		}
	}
	full := job.isDelete && !q.canAcceptDelete(job)
	if job.protected || full {
		for _, id := range job.batch.ids {
			if slot, ok := q.index[transferKey{id: [2]string{job.id[0], id}}]; ok {
				// Even a rejected delete retires older live work for its IDs.
				if old := q.at(slot); !full || !old.isDelete {
					q.retire(old)
				}
			}
		}
		q.compact()
		if full {
			q.deleteDrops++
			return offerQueueFull
		}
	} else if found {
		q.retire(q.at(slot))
	}
	// A queued job must not retain the other payloads in its publication array.
	if clone {
		job = new(*job)
	}
	if job.kind != transferSnapshot {
		job.from = max(job.from, job.sizeBase())
		if job.from == job.tip {
			job.val, job.elemSizes = nil, nil
		}
	}
	if lane == nil {
		slot = queueSlot{}
		q.repair = job
	} else {
		if !found || slot.lane != lane {
			slot = queueSlot{lane: lane, idx: len(lane.entries)}
			lane.entries = append(lane.entries, nil)
		}
		lane.entries[slot.idx] = job
		lane.count++
	}
	if q.index == nil {
		q.index = make(map[transferKey]queueSlot)
	}
	q.index[job.key()] = slot
	if job.isDelete {
		q.deletes++
		q.deleteBytes += job.deleteBytes()
	}
	if found {
		q.compact()
	}
	return offerAccepted
}

func (job *transfer) deleteBytes() int64 {
	if job.batch != nil {
		return int64(job.batch.wireSize)
	}
	return 0
}

// A replacement may have arrived while the writer was sending.
func (q *linkQueue) remove(job *transfer) bool {
	key := job.key()
	slot, ok := q.index[key]
	if !ok || q.at(slot) != job {
		return false
	}
	delete(q.index, key)
	if slot.lane == nil {
		q.repair = nil
	} else {
		slot.lane.entries[slot.idx] = nil
		slot.lane.count--
	}
	if job.isDelete {
		q.deletes--
		q.deleteBytes -= job.deleteBytes()
	}
	return true
}

func (q *linkQueue) completeSnapshot(sent *transfer) {
	if q.remove(sent) {
		sent.releaseInputs()
		return
	}
	// Rotate hot replacements behind other waiting entries of the same class.
	slot, ok := q.index[sent.key()]
	if !ok || slot.lane != q.lane(sent) || slot.idx == len(slot.lane.entries)-1 {
		return
	}
	l := slot.lane
	replacement := l.entries[slot.idx]
	if replacement.kind != transferSnapshot || replacement.isDelete {
		return
	}
	l.entries[slot.idx] = nil
	q.index[sent.key()] = queueSlot{lane: l, idx: len(l.entries)}
	l.entries = append(l.entries, replacement)
}

func (q *linkQueue) compact() {
	q.prio.compact(q.index)
	q.bulk.compact(q.index)
}

func (l *transferLane) compact(index map[transferKey]queueSlot) {
	if l.count == 0 {
		l.entries = l.entries[:0]
		l.head = 0
		return
	}
	for l.entries[l.head] == nil {
		l.head++
	}
	if len(l.entries)-l.count <= cap(l.entries)/2 {
		return
	}
	n := 0
	for _, j := range l.entries[l.head:] {
		if j != nil {
			l.entries[n] = j
			index[j.key()] = queueSlot{lane: l, idx: n}
			n++
		}
	}
	clear(l.entries[n:])
	l.entries = l.entries[:n]
	l.head = 0
}

func (q *linkQueue) next() *transfer {
	if q.prio.count > 0 {
		return q.prio.entries[q.prio.head]
	}
	if q.repair != nil && (q.liveSinceRepair >= maxLiveFramesPerRepair || q.bulk.count == 0) {
		return q.repair
	}
	if q.bulk.count > 0 {
		return q.bulk.entries[q.bulk.head]
	}
	return nil
}

// Skip indivisible IDs once. Only a successful send advances over valid IDs.
func (q *linkQueue) deletePage(j *transfer, limit int) *dispatch {
	p := &dispatch{primary: j, stateKey: j.id[0], priority: true, isDelete: true, delBatch: j.batch}
	ids := j.batch.ids
	if j.delCursor == 0 && j.batch.wireSize <= limit {
		p.size, p.delTo, p.enc = j.batch.wireSize, len(ids), &j.batch.enc
		return p
	}
	size := v2SnapshotBaseSize(p.stateKey)
	for i := int(j.delCursor); i < len(ids); i++ {
		entry := v2DeletedEntrySize(ids[i])
		if v2SnapshotFrameSize(size+entry) > limit {
			if i > int(j.delCursor) {
				break
			}
			q.deleteDrops++
			j.delCursor++
			continue
		}
		size += entry
		p.delTo = i + 1
	}
	if p.delTo > int(j.delCursor) {
		p.delFrom = int(j.delCursor)
		p.size = v2SnapshotFrameSize(size)
		return p
	}
	q.remove(j)
	q.compact()
	return nil
}

func (q *linkQueue) page(job *transfer, limit int, out *outboundScheduler) *dispatch {
	if !job.priority && job.needed > out.remaining {
		return nil
	}
	var candidates []*transfer
	if job.kind == transferRepair {
		var repairOnly [1]*transfer
		repairOnly[0] = job
		candidates = repairOnly[:]
	} else {
		lane := q.lane(job)
		candidates = lane.entries[lane.head:]
	}
	size := v2StringFieldSize(job.id[0])
	var firstItem dispatchItem
	hasFirst := false
	var items []dispatchItem
	soft := min(limit, seqTargetPageBytes)
	for _, j := range candidates {
		if j == nil || j.id[0] != job.id[0] {
			continue
		}
		// A later value may renew an endpoint removed by this delete.
		if j.isDelete {
			break
		}
		if j.kind != job.kind {
			continue
		}
		if job.kind == transferSnapshot {
			entry := v2EndpointValueEntrySize(j.id[1], j.payload)
			n := v2SnapshotFrameSize(size + entry)
			if n > limit {
				break
			}
			if !job.priority && n > out.remaining {
				if !hasFirst {
					job.needed = n
					return nil
				}
				break
			}
			size += entry
			item := dispatchItem{job: j, endpointID: j.id[1], data: j.payload}
			if !hasFirst {
				firstItem, hasFirst = item, true
			} else {
				if items == nil {
					items = append(items, firstItem)
				}
				items = append(items, item)
			}
			continue
		}
		header := v2SequencePageHeaderSize(j.id[1], j.epoch, j.base, j.from)
		end, payload, entry := j.fitSequenceElements(header, size, j.tip, min(soft, limit))
		if j.from == j.tip {
			entry = v2SequencePageEntrySize(header)
		} else if entry == 0 && !hasFirst {
			end, payload, entry = j.fitSequenceElements(header, size, j.from+1, limit)
		}
		if entry == 0 || v2SequenceFrameSize(size+entry) > limit {
			break
		}
		size += entry
		if !job.priority && v2SequenceFrameSize(size) > out.remaining {
			job.needed = v2SequenceFrameSize(size)
			return nil
		}
		item := dispatchItem{job: j, endpointID: j.id[1], epoch: j.epoch, base: j.base, from: j.from, end: end, payload: payload, val: j.val}
		if !hasFirst {
			firstItem, hasFirst = item, true
		} else {
			if items == nil {
				items = append(items, firstItem)
			}
			items = append(items, item)
		}
		limit = soft
		if !job.priority {
			limit = min(soft, out.remaining)
		}
		if end < j.tip || v2SequenceFrameSize(size) >= limit {
			break
		}
	}
	if job.kind == transferSnapshot {
		size = v2SnapshotFrameSize(size)
	} else {
		size = v2SequenceFrameSize(size)
	}
	p := &dispatch{primary: job, stateKey: job.id[0], kind: job.kind, priority: job.priority, tip: job.tip, items: items, size: size}
	if items == nil && hasFirst {
		p.inlineItem[0] = firstItem
		p.items = p.inlineItem[:1]
	}
	return p
}

func (out *outboundScheduler) refillBudget(now time.Time) {
	if !now.Before(out.refill) {
		out.refill = now.Add(maintenanceInterval)
		out.remaining = defaultBulkAllowance
	}
}

// The scheduler takes ownership of jobs. Payload contents remain immutable.
func (s *P2PSyncer) queueTransfersV2(mode int32, jobs []*transfer) {
	if len(jobs) == 0 {
		return
	}
	if mode == 0 {
		s.lastSend[linkProtocolV2].Store(time.Now().UnixNano())
	}
	s.scheduleBatch(time.Now(), mode, jobs, nil)
}

func (s *P2PSyncer) schedule(now time.Time) {
	s.scheduleBatch(now, 0, nil, nil)
}

func (q *linkQueue) offerBatch(jobs []*transfer, windows map[string]*sentSequence) (full, tooLarge int) {
	for _, j := range jobs {
		switch q.offer(j, true) {
		case offerQueueFull:
			full++
		case offerTooLarge:
			tooLarge++
		}
		// Markers carry no value. Only a queued suffix needs the trimmed
		// window, which the publisher holds under sendMu during fan-out.
		if windows == nil || j.base == 0 || j.from != j.tip || j.base == j.tip {
			continue
		}
		slot, ok := q.index[j.key()]
		if !ok {
			continue
		}
		pending := q.at(slot)
		w := windows[j.id[1]]
		if w != nil && pending.epoch == w.epoch && pending.tip == w.tip {
			if pending.sizeBase() < w.base {
				pending.trim(w)
			} else if pending.val != nil {
				pending.val = w.value
			}
		}
	}
	return full, tooLarge
}

// Whole publications retain their immutable inputs instead of per-endpoint ranges.
func singleFrame(jobs []*transfer) *dispatch {
	first := jobs[0]
	size := v2StringFieldSize(first.id[0])
	if first.kind == transferSnapshot {
		for _, j := range jobs {
			size += v2EndpointValueEntrySize(j.id[1], j.payload)
			if v2SnapshotFrameSize(size) > maxV2MessageBytes {
				return nil
			}
		}
		size = v2SnapshotFrameSize(size)
	} else {
		limit := seqTargetPageBytes
		if len(jobs) == 1 && first.tip == first.from+1 {
			limit = maxV2MessageBytes
		}
		for _, j := range jobs {
			header := v2SequencePageHeaderSize(j.id[1], j.epoch, j.base, j.from)
			entry := v2SequencePageEntrySize(header)
			if j.from < j.tip {
				end, _, n := j.fitSequenceElements(header, size, j.tip, limit)
				if end != j.tip {
					return nil
				}
				entry = n
			}
			size += entry
			if v2SequenceFrameSize(size) > limit {
				return nil
			}
		}
		size = v2SequenceFrameSize(size)
	}
	return &dispatch{primary: first, tip: first.tip, shared: true, jobs: jobs, kind: first.kind, stateKey: first.id[0], priority: first.priority, size: size}
}

func (p *dispatch) entryCount() int {
	if p.shared {
		return len(p.jobs)
	}
	return len(p.items)
}

func (p *dispatch) entry(i int) dispatchItem {
	if !p.shared {
		return p.items[i]
	}
	j := p.jobs[i]
	return dispatchItem{job: j, endpointID: j.id[1], epoch: j.epoch, base: j.base, from: j.from, end: j.tip, val: j.val, payload: j.payloadSize(j.tip), data: j.payload}
}

// Snapshot payloads are immutable and shared across per-link copies.
func sameBytes(a, b []byte) bool {
	return len(a) == len(b) && (len(a) == 0 || &a[0] == &b[0])
}

func (p *dispatch) sameFrame(other *dispatch) bool {
	if other == nil || p.stateKey != other.stateKey || p.kind != other.kind || p.size != other.size || p.isDelete != other.isDelete {
		return false
	}
	if p.isDelete {
		return p.delBatch != nil && p.delBatch == other.delBatch && p.delFrom == other.delFrom && p.delTo == other.delTo
	}
	if p.entryCount() != other.entryCount() {
		return false
	}
	for i := range p.entryCount() {
		a, b := p.entry(i), other.entry(i)
		if p.kind == transferSnapshot {
			if a.endpointID != b.endpointID || !sameBytes(a.data, b.data) {
				return false
			}
		} else if a.endpointID != b.endpointID || a.epoch != b.epoch || a.base != b.base || a.from != b.from || a.end != b.end || a.payload != b.payload {
			return false
		}
	}
	return true
}

// Only the winning writer lends its scratch space. Marshal owns the result.
func (p *dispatch) encode(slab []byte) ([]byte, []byte, error) {
	var frame []byte
	var err error
	if p.enc == nil {
		frame, slab, err = p.marshal(slab)
		p.releaseJobs()
	} else {
		p.enc.once.Do(func() {
			p.enc.frame, slab, p.enc.err = p.marshal(slab)
			// A queued peer may win the race to encode a whole publication.
			if p.enc.whole != nil {
				p.enc.whole.releaseJobs()
				p.enc.whole = nil
			}
		})
		frame, err = p.enc.frame, p.enc.err
	}
	// Each queued grant owns its captured inputs. Its indexed jobs may
	// still need the unsent suffix or a replacement for the next page.
	for i := range p.items {
		p.items[i].val, p.items[i].data = nil, nil
	}
	return frame, slab, err
}

func (p *dispatch) sequenceMeta(i int) (endpointID string, epoch, base, from, end uint64, val fwkdl.SequencedValue) {
	if !p.shared {
		item := p.items[i]
		return item.endpointID, item.epoch, item.base, item.from, item.end, item.val
	}
	j := p.jobs[i]
	return j.id[1], j.epoch, j.base, j.from, j.tip, j.val
}

func (p *dispatch) releaseJobs() {
	for _, j := range p.jobs {
		j.releaseInputs()
	}
}

func appendProtoString(dst []byte, s string) []byte {
	if len(s) == 0 {
		return dst
	}
	dst = protowire.AppendTag(dst, 1, protowire.BytesType)
	return protowire.AppendString(dst, s)
}

func appendProtoUint64(dst []byte, num protowire.Number, v uint64) []byte {
	if v == 0 {
		return dst
	}
	dst = protowire.AppendTag(dst, num, protowire.VarintType)
	return protowire.AppendVarint(dst, v)
}

func invalidUTF8EncodeError() error {
	return fmt.Errorf("p2p-syncer: encode v2 message: invalid UTF-8: %w", proto.Error)
}

func (p *dispatch) marshal(slab []byte) ([]byte, []byte, error) {
	if !utf8.ValidString(p.stateKey) {
		return nil, slab, invalidUTF8EncodeError()
	}
	n := p.entryCount()
	if p.kind == transferSnapshot {
		if p.isDelete {
			ids := p.delBatch.ids[p.delFrom:p.delTo]
			snapSize := v2SnapshotBaseSize(p.stateKey)
			for _, id := range ids {
				if !utf8.ValidString(id) {
					return nil, slab, invalidUTF8EncodeError()
				}
				snapSize += v2DeletedEntrySize(id)
			}
			frame := make([]byte, 0, v2SnapshotFrameSize(snapSize))
			frame = protowire.AppendTag(frame, 2, protowire.BytesType)
			frame = protowire.AppendVarint(frame, uint64(snapSize)) //#nosec G115 -- proto wire sizes are non-negative
			frame = appendProtoString(frame, p.stateKey)
			for _, id := range ids {
				frame = protowire.AppendTag(frame, 3, protowire.BytesType)
				frame = protowire.AppendString(frame, id)
			}
			return frame, slab, nil
		}
		snapSize := v2SnapshotBaseSize(p.stateKey)
		for i := range n {
			item := p.entry(i)
			if !utf8.ValidString(item.endpointID) {
				return nil, slab, invalidUTF8EncodeError()
			}
			snapSize += v2EndpointValueEntrySize(item.endpointID, item.data)
		}
		frame := make([]byte, 0, v2SnapshotFrameSize(snapSize))
		frame = protowire.AppendTag(frame, 2, protowire.BytesType)
		frame = protowire.AppendVarint(frame, uint64(snapSize)) //#nosec G115 -- proto wire sizes are non-negative
		frame = appendProtoString(frame, p.stateKey)
		for i := range n {
			item := p.entry(i)
			evSize := v2EndpointValueSize(item.endpointID, item.data)
			frame = protowire.AppendTag(frame, 2, protowire.BytesType)
			frame = protowire.AppendVarint(frame, uint64(evSize)) //#nosec G115 -- proto wire sizes are non-negative
			frame = appendProtoString(frame, item.endpointID)
			if len(item.data) > 0 {
				frame = protowire.AppendTag(frame, 2, protowire.BytesType)
				frame = protowire.AppendBytes(frame, item.data)
			}
		}
		return frame, slab, nil
	}

	slab = slab[:0]
	totalPayload := 0
	for i := range n {
		if p.shared {
			j := p.jobs[i]
			totalPayload += j.payloadSize(j.tip)
		} else {
			totalPayload += p.items[i].payload
		}
	}
	slab = slices.Grow(slab, totalPayload)

	var elemLensBuf [64]int
	elemLens := elemLensBuf[:0]
	var pageSizesBuf [16]int
	pageSizes := pageSizesBuf[:0]
	batchSize := v2StringFieldSize(p.stateKey)
	for i := range n {
		endpointID, epoch, base, from, end, val := p.sequenceMeta(i)
		if !utf8.ValidString(endpointID) {
			return nil, slab[:0], invalidUTF8EncodeError()
		}
		pageSize := v2SequencePageHeaderSize(endpointID, epoch, base, from)
		for gen := from; gen < end; gen++ {
			offset := len(slab)
			slab = val.AppendElement(slab, gen)
			elemLen := len(slab) - offset
			elemLens = append(elemLens, elemLen)
			pageSize += v2SequenceElemSize(elemLen)
		}
		pageSizes = append(pageSizes, pageSize)
		batchSize += v2SequencePageEntrySize(pageSize)
	}

	frame := make([]byte, 0, v2SequenceFrameSize(batchSize))
	frame = protowire.AppendTag(frame, 4, protowire.BytesType)
	frame = protowire.AppendVarint(frame, uint64(batchSize)) //#nosec G115 -- proto wire sizes are non-negative
	frame = appendProtoString(frame, p.stateKey)
	elemIdx := 0
	slabOff := 0
	for i := range n {
		endpointID, epoch, base, from, end, _ := p.sequenceMeta(i)
		pageSize := pageSizes[i]
		frame = protowire.AppendTag(frame, 2, protowire.BytesType)
		frame = protowire.AppendVarint(frame, uint64(pageSize)) //#nosec G115 -- proto wire sizes are non-negative
		frame = appendProtoString(frame, endpointID)
		frame = appendProtoUint64(frame, 2, epoch)
		frame = appendProtoUint64(frame, 3, base)
		frame = appendProtoUint64(frame, 4, from)
		for gen := from; gen < end; gen++ {
			elemLen := elemLens[elemIdx]
			elemIdx++
			frame = protowire.AppendTag(frame, 5, protowire.BytesType)
			frame = protowire.AppendBytes(frame, slab[slabOff:slabOff+elemLen])
			slabOff += elemLen
		}
	}
	return frame, slab[:0], nil
}

func (q *linkQueue) grant(limit int, out *outboundScheduler, rt *repairTracker) *dispatch {
	for !q.isEmpty() {
		job := q.next()
		if job.needsRepairSizes() {
			q.remove(job)
			continue
		}
		if !job.priority && q.repair == nil && q.liveSinceRepair >= maxLiveFramesPerRepair && rt != nil && rt.pending.Load() {
			return nil
		}
		if q.bytes.Load() >= job.ceiling() {
			return nil
		}
		if !job.isDelete {
			return q.page(job, limit, out)
		}
		if p := q.deletePage(job, limit); p != nil {
			return p
		}
	}
	return nil
}

func (s *P2PSyncer) allSequencedPeersIdle(priority bool) bool {
	out := &s.outbound
	out.mu.Lock()
	defer out.mu.Unlock()
	if !priority && out.remaining <= 0 && time.Now().Before(out.refill) {
		return false
	}
	for _, link := range *s.linkList.Load() {
		q := link.queue.Load()
		if q == nil || q.protocol != linkProtocolV2 || link.v2Cap.Load() != v2CapSequenced {
			continue
		}
		rt := link.repairs.Load()
		if q.opening || link.downSince.Load() != 0 || q.inFlight != nil || q.sendingHB || !q.isEmpty() || (rt != nil && rt.pending.Load()) || q.bytes.Load() != 0 {
			return false
		}
	}
	return true
}

func (s *P2PSyncer) scheduleBatch(now time.Time, mode int32, jobs []*transfer, windows map[string]*sentSequence) {
	if s.isLeaving() {
		return
	}
	out := &s.outbound
	type rejection struct {
		err   error
		link  *peerLink
		count int
		total uint64
	}
	var dropped []rejection
	type repairWake struct {
		tracker *repairTracker
		failed  *transfer
	}
	var wake []repairWake
	out.mu.Lock()
	out.refillBudget(now)
	links := *s.linkList.Load()
	start, blocked := out.peer, false
	var prev, shared *dispatch
	tried := false
	for i := range links {
		idx := (start + i) % len(links)
		link := links[idx]
		q := link.queue.Load()
		if q == nil || q.protocol != linkProtocolV2 {
			continue
		}
		capMode := link.v2Cap.Load()
		active := !q.opening && link.downSince.Load() == 0 && capMode != v2CapUnknown
		limit := cmp.Or(int(link.v2MaxFrame.Load()), maxV2MessageBytes)
		rt := link.repairs.Load()
		hadRepair := q.repair != nil
		busy := q.inFlight != nil || q.sendingHB
		var p *dispatch
		if len(jobs) > 0 && (mode == 0 || mode == capMode) && (active || jobs[0].isDelete) {
			first := jobs[0]
			if !first.isDelete && !busy && q.isEmpty() && (rt == nil || !rt.pending.Load()) && q.bytes.Load() == 0 && (first.priority || !blocked && out.remaining > 0) {
				if !tried {
					shared = singleFrame(jobs)
					tried = true
				}
				if shared != nil && shared.size <= limit && (first.priority || shared.size <= out.remaining) {
					p = shared
				}
			}
			if p == nil {
				full, tooLarge := q.offerBatch(jobs, windows)
				if full > 0 {
					dropped = append(dropped, rejection{link: link, err: errSendQueueFull, count: full})
				}
				if tooLarge > 0 {
					dropped = append(dropped, rejection{link: link, err: errMessageTooLarge, total: q.deleteDrops})
				}
			}
		}
		if !active || q.inFlight != nil {
			continue
		}
		if p == nil {
			before := q.deleteDrops
			if !q.sendingHB && (!blocked || q.prio.count > 0) {
				p = q.grant(limit, out, rt)
			}
			if q.deleteDrops != before {
				dropped = append(dropped, rejection{link: link, err: errMessageTooLarge, total: q.deleteDrops})
			}
			if p == nil {
				// Neither an idle writer nor a heartbeat completes a data grant
				// to remeasure an invalidated repair.
				if q.repair == nil && (hadRepair || q.liveSinceRepair >= maxLiveFramesPerRepair) && rt != nil && rt.pending.Load() {
					wake = append(wake, repairWake{tracker: rt})
				}
				if j := q.next(); !q.sendingHB && j != nil && !j.priority && j.needed > out.remaining && !blocked {
					blocked, out.peer = true, idx
				}
				continue
			}
			if !p.priority && blocked {
				continue
			}
		}
		job := p.primary
		if p.size == 0 || p.size > limit || !p.isDelete && p.entryCount() == 0 {
			q.retire(job)
			q.compact()
			if job.kind == transferRepair && rt != nil {
				wake = append(wake, repairWake{tracker: rt, failed: job})
			}
			continue
		}
		if q.bytes.Add(int64(p.size)) > job.ceiling() {
			q.bytes.Add(-int64(p.size))
			if p.shared {
				q.offerBatch(jobs, windows)
			}
			continue
		}
		if !p.priority {
			if job.kind != transferRepair && (q.repair != nil || rt != nil && rt.pending.Load()) {
				q.liveSinceRepair++
			} else {
				q.liveSinceRepair = 0
			}
			q.grantRefill = out.refill
			out.remaining -= p.size
			out.peer = (idx + 1) % len(links)
		}
		if p.enc == nil && len(links) > 1 {
			if p.sameFrame(prev) {
				p.enc = prev.enc
			} else {
				p.enc = &encodedFrame{}
			}
			if p.shared {
				p.enc.whole = p
			}
		}
		prev, q.inFlight = p, job
		q.grantBytes = int64(p.size)
		out.ready = append(out.ready, pendingGrant{q, p})
	}
	// Finish frame matching before any writer can release encoder inputs.
	for _, g := range out.ready {
		g.q.ready <- g.p
	}
	clear(out.ready)
	out.ready = out.ready[:0]
	out.mu.Unlock()
	for _, w := range wake {
		if w.failed != nil {
			w.tracker.failRange(w.failed, now)
		} else {
			w.tracker.signal()
		}
	}
	for _, drop := range dropped {
		if errors.Is(drop.err, errSendQueueFull) {
			for range drop.count {
				s.logQueueFull(drop.link, linkProtocolV2)
			}
		} else {
			s.logDeleteDrops(drop.err, drop.total)
		}
	}
}

func (job *transfer) ceiling() int64 {
	if job.priority {
		return maxV2QueuedBytes
	}
	return maxV2QueuedBytes - maxV2MessageBytes
}

func (s *P2PSyncer) complete(link *peerLink, q *linkQueue, p *dispatch, confirmed bool, now time.Time) bool {
	rt := link.repairs.Load()
	job := p.primary
	repairing := confirmed && job.kind == transferRepair && rt != nil
	if repairing {
		rt.mu.Lock()
	}
	s.outbound.mu.Lock()
	q.bytes.Add(-int64(p.size))
	q.inFlight = nil
	if !confirmed {
		// The next stream rebuilds live state from sent and the sequence windows.
		s.outbound.mu.Unlock()
		return false
	}
	switch {
	case repairing:
		rk := repairKey{fwkdl.StateKey(job.id[0]), job.id[1]}
		rt.advanceLocked(rk, job.epoch, job.requested, p.items[0].end, p.tip, job.tip, true, now, s.refreshInterval)
		if len(rt.queue) > 0 && rt.queue[0] == rk && rt.entries[rk].epoch == job.epoch {
			job.requested = rt.entries[rk].next
			needFrom := max(job.base, job.requested)
			if needFrom < job.sizeBase() {
				// Keep the range pending, but don't grant a marker while promotion measures it.
				q.remove(job)
			} else {
				job.from, job.needed = needFrom, 0
			}
		} else {
			q.remove(job)
		}
	case p.isDelete:
		if p.delTo == len(job.batch.ids) {
			q.remove(job)
		} else if p.delTo > 0 && p.delTo <= maxV2MessageBytes {
			// Every ID takes at least one byte in the bounded logical batch.
			job.delCursor = uint32(p.delTo)
		}
	case p.shared && !q.isEmpty():
		for _, cur := range p.jobs {
			if cur.kind == transferSnapshot {
				q.completeSnapshot(cur)
				continue
			}
			if slot, ok := q.index[cur.key()]; ok {
				next := q.at(slot)
				if next.kind == transferSequence && next.epoch == cur.epoch && next.base == cur.base && next.tip == cur.tip && next.from >= cur.from {
					q.remove(next)
				}
			}
		}
	default:
		for _, item := range p.items {
			cur := item.job
			if cur.kind == transferSnapshot {
				q.completeSnapshot(cur)
				continue
			}
			if !q.remove(cur) {
				continue
			}
			if cur.from >= item.from {
				cur.from, cur.needed = max(item.end, cur.base, cur.sizeBase()), 0
			}
			// A newer marker can advance the tip without carrying any sizes.
			if cur.from < cur.tip || item.end < cur.tip || cur.base > item.base {
				q.offer(cur, false)
			} else {
				cur.releaseInputs()
			}
		}
	}
	q.compact()
	promote := (repairing || q.repair == nil) && rt != nil && rt.pending.Load()
	reschedule := !q.sendingHB && (!q.isEmpty() || promote || !now.Before(s.outbound.refill))
	s.outbound.mu.Unlock()
	if repairing {
		rt.mu.Unlock()
		if s.metricsEnabled {
			seqRepairPagesSent.Inc()
		}
	}
	if promote {
		s.promoteRepairs(link, q, rt, now)
	}
	return reschedule
}

func (s *P2PSyncer) abortBadDispatch(link *peerLink, q *linkQueue, p *dispatch, now time.Time) bool {
	out := &s.outbound
	out.mu.Lock()
	q.bytes.Add(-int64(p.size))
	q.inFlight = nil
	refunded := !p.priority && q.grantRefill.Equal(out.refill)
	if refunded {
		out.remaining += p.size
	}
	q.retire(p.primary)
	q.compact()
	reschedule := !q.isEmpty() || !now.Before(out.refill) || refunded
	out.mu.Unlock()
	if rt := link.repairs.Load(); p.kind == transferRepair && rt != nil {
		rt.failRange(p.primary, now)
	}
	return reschedule
}

func (q *linkQueue) discardGrants(out *outboundScheduler) {
	select {
	case p := <-q.ready:
		q.bytes.Add(-int64(p.size))
		// A refill already replaces the allowance from the preceding interval.
		if !p.primary.priority && q.grantRefill.Equal(out.refill) {
			out.remaining += p.size
		}
	default:
	}
	q.inFlight = nil
	q.sendingHB = false

	if q.repair != nil {
		q.remove(q.repair)
	}
	for _, lane := range []*transferLane{&q.prio, &q.bulk} {
		for _, job := range lane.entries[lane.head:] {
			if job != nil && !job.isDelete {
				q.remove(job)
			}
		}
	}
	q.compact()
	q.liveSinceRepair = 0
}

// The tracker controls FIFO order and retries until SendMsg succeeds.
func (s *P2PSyncer) promoteRepairs(link *peerLink, q *linkQueue, t *repairTracker, now time.Time) {
	for t.pending.Load() {
		t.mu.Lock()
		if t.restart {
			t.yieldLocked()
		}
		if len(t.queue) == 0 {
			t.mu.Unlock()
			return
		}
		rk := t.queue[0]
		t.mu.Unlock()
		w, ok := s.lookupSequencedWindow(rk.stateKey, rk.endpointID)
		t.mu.Lock()
		if len(t.queue) == 0 || t.queue[0] != rk {
			t.mu.Unlock()
			return
		}
		s.outbound.mu.Lock()
		if link.repairs.Load() != t || link.queue.Load() != q || q.opening || (q.inFlight != nil && q.inFlight.kind == transferRepair) {
			s.outbound.mu.Unlock()
			t.mu.Unlock()
			return
		}
		id := s.cacheKey(rk.stateKey, rk.endpointID)
		e := t.entries[rk]
		_, live := s.cache.Load(id)
		valid := ok && live && w.epoch == e.epoch && e.next < w.tip
		if q.repair != nil && (!valid || q.repair.id != id) {
			q.remove(q.repair)
			q.compact()
		}
		if valid {
			from := max(w.base, e.next)
			if r := q.repair; r != nil && r.id == id && r.epoch == w.epoch && r.base == w.base && r.tip == w.tip && r.from == from && r.requested == e.next && from < w.tip && r.sizeBase() <= w.base && len(r.elemSizes) == len(w.elemSizes) {
				r.val, r.elemSizes, r.needed = w.value, w.elemSizes, 0
			} else {
				q.offer(&transfer{
					id: id, kind: transferRepair, epoch: w.epoch, base: w.base, tip: w.tip,
					from: from, requested: e.next, val: w.value, elemSizes: w.elemSizes,
				}, false)
			}
		} else {
			t.advanceLocked(rk, e.epoch, e.next, 0, 0, 0, false, now, s.refreshInterval)
			if len(t.queue) == 0 {
				q.liveSinceRepair = 0
			}
		}
		s.outbound.mu.Unlock()
		t.mu.Unlock()
		if valid {
			return
		}
	}
}

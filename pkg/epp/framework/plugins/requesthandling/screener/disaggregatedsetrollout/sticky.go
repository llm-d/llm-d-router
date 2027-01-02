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

package disaggregatedsetrollout

import (
	"context"
	"crypto/rand"
	"encoding/binary"
	"errors"
	"hash/fnv"
	"strconv"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/screener/disaggregatedsetrollout/stickytable"
)

// stickyPublishInterval is how often the table is published and peer entries
// are adopted.
// It is well under the syncers' default state TTL of 2s, so a replica's
// shards do not expire between publishes.
const stickyPublishInterval = 250 * time.Millisecond

// stickyPublishSpacing is the least time between a publish and one that a new
// assignment asks for.
// A session's next turn can reach another replica as soon as its first one
// ends, so an assignment does not wait for the next tick.
// The spacing bounds how often a burst of new sessions sends the same shard.
const stickyPublishSpacing = 50 * time.Millisecond

// stickySessionsInterval is how often the number of sessions the table holds
// is recorded.
// The count scans the table, so it is taken less often than a publish runs.
const stickySessionsInterval = time.Second

// stickyLoadTimeout bounds how long a replica waits for the table to load the
// peers' assignments, so an unreachable store or a replica with no peers does
// not keep the EPP out of service.
const stickyLoadTimeout = 10 * time.Second

// stickyLoadProgressAfter is how long a load runs before it is logged, so a
// replica held out of service by it says so before stickyLoadTimeout.
// It is the second after which the table logs a slow operation.
const stickyLoadProgressAfter = time.Second

// newStickyTable returns the table of a Screener with sticky assignment on,
// or nil.
func newStickyTable(name string, config Config) *stickytable.Table {
	sticky := config.RevisionGating.sticky()
	if sticky == nil {
		return nil
	}
	var replica [8]byte
	// crypto/rand.Read never returns an error.
	_, _ = rand.Read(replica[:])
	return stickytable.New(stickytable.Config{
		StateKey:    stickyStateKey(name, config),
		Replica:     binary.LittleEndian.Uint64(replica[:]),
		IdleTTL:     sticky.IdleTTL.Duration,
		MaxSessions: sticky.MaxSessions,
		Timeout:     sticky.Timeout.Duration,
	})
}

// stickyStateKey namespaces the table by the plugin name and a hash of the
// pool identity the plugin can see: the scope selector and the label keys.
// Two pools that share a store and a plugin name need different selectors.
func stickyStateKey(name string, config Config) fwkdl.StateKey {
	h := fnv.New64a()
	for _, part := range []string{config.Scope.LabelSelector, config.RevisionGating.RevisionLabelKey, config.RevisionGating.RoleLabelKey} {
		_, _ = h.Write([]byte(part))
		_, _ = h.Write([]byte{0})
	}
	return fwkdl.StateKey("disaggregatedset-rollout-sticky:" + name + ":" + strconv.FormatUint(h.Sum64(), 16))
}

// startSticky reads the syncer and starts publishing the table, once.
// It runs on the first readiness check or sticky request, not in the plugin
// factory.
// The config loader sets the syncer on the handle after it builds the
// plugins, and the runner starts the health and ext-proc servers only after
// that, so the handle is read after the syncer is set.
// The publisher keeps the syncer it was given and never reads the handle.
// Only a syncer that shares state with peers is published to.
// The session count is recorded with any syncer or none, since maxSessions
// bounds the table in every case.
func (c *Screener) startSticky() {
	c.stickyOnce.Do(func() {
		c.stickyStartedAt = time.Now()
		c.stickySyncer = c.crossReplicaSyncer()
		if c.handle != nil {
			go c.recordStickySessions(c.handle.Context())
		}
		if _, shares := c.stickySyncer.(fwkdl.CrossReplicaPeerReader); shares {
			ctx := c.handle.Context()
			go c.publishSticky(ctx, c.stickySyncer)
			time.AfterFunc(stickyLoadProgressAfter, func() { c.logStickyLoad(ctx) })
			time.AfterFunc(stickyLoadTimeout, func() { c.logStickyLoadTimeout(ctx) })
		}
	})
}

// publishSticky publishes the table through syncer until ctx ends: on every
// tick, and stickyPublishSpacing after the last publish at the earliest when
// a request assigned a session.
func (c *Screener) publishSticky(ctx context.Context, syncer fwkdl.CrossReplicaSyncer) {
	ticker := time.NewTicker(stickyPublishInterval)
	defer ticker.Stop()
	// spaced fires once a publish may follow the last one, and is nil while no
	// assignment waits for it.
	var spaced <-chan time.Time
	var last time.Time
	for {
		select {
		case <-ctx.Done():
			return
		case <-c.stickyAssigned:
			if spaced == nil {
				spaced = time.After(stickyPublishSpacing - time.Since(last))
			}
			continue
		case <-spaced:
		case <-ticker.C:
		}
		spaced = nil
		if err := c.sticky.Publish(ctx, syncer); err != nil {
			recordSticky(c.typedName.Name, stickyPublishError)
			log.FromContext(ctx).Error(err, "Publishing the sticky revision table failed", "plugin", c.typedName.Name)
		}
		last = time.Now()
	}
}

// recordStickySessions records the number of sessions the table holds until
// ctx ends.
func (c *Screener) recordStickySessions(ctx context.Context) {
	ticker := time.NewTicker(stickySessionsInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			recordStickySessions(c.typedName.Name, c.sticky.Sessions())
		}
	}
}

// logStickyLoad logs, at the verbosity the table logs slow operations, that
// the table still loads, unless the plugin has stopped.
// The table cannot have loaded a second after publishing starts: loading
// takes two refreshes a second apart, the first one at the first publish.
func (c *Screener) logStickyLoad(ctx context.Context) {
	if ctx.Err() != nil {
		return
	}
	log.FromContext(ctx).V(logging.DEFAULT).Info("The sticky revision table is still loading the peers' assignments",
		"plugin", c.typedName.Name, "waited", time.Since(c.stickyStartedAt), "loadTimeout", stickyLoadTimeout)
}

// logStickyLoadTimeout logs that the replica takes traffic without the peers'
// assignments, unless the table has loaded or the plugin has stopped.
// It names the peer discovery setting, since the Screener cannot read it: a
// p2p peer sends its shards only to replicas it has discovered, and this one
// is not Ready while it waits for them.
func (c *Screener) logStickyLoadTimeout(ctx context.Context) {
	if ctx.Err() != nil || c.sticky.Loaded() {
		return
	}
	log.FromContext(ctx).V(logging.DEFAULT).Info("The sticky revision table received no peer's assignments before the load timeout, so sessions live on other replicas can move until it does. "+
		"This is expected when no other replica runs; with p2p-syncer and k8s-peer-discovery, check that every replica sets includeNotReady",
		"plugin", c.typedName.Name, "loadTimeout", stickyLoadTimeout)
}

// stickyLoaded reports whether new sessions are assigned and stored.
// A table with no syncer, or one that shares nothing with peers, has nothing
// to load.
// Otherwise the table must have read every shard from at least one peer.
// A replica cannot tell that no peer exists from a peer it has not reached
// yet: a p2p send to no one succeeds, and no syncer reports its peer count.
// So the table also counts as loaded stickyLoadTimeout after the start, and
// a single replica stores sessions from then on.
// A p2p replica that its peers discover only once it is Ready always waits
// that long and then takes traffic before it has loaded, so p2p peer
// discovery needs includeNotReady.
func (c *Screener) stickyLoaded() bool {
	c.startSticky()
	if _, shares := c.stickySyncer.(fwkdl.CrossReplicaPeerReader); !shares {
		return true
	}
	return c.sticky.Loaded() || time.Since(c.stickyStartedAt) >= stickyLoadTimeout
}

// CheckReady implements plugin.ReadinessChecker.
// With sticky assignment, the EPP takes traffic once stickyLoaded holds.
// Until then, requests are served as described in chooseStickyRevision.
func (c *Screener) CheckReady() error {
	if c.sticky == nil || c.stickyLoaded() {
		return nil
	}
	return errStickyNotLoaded
}

var errStickyNotLoaded = errors.New("the sticky revision table has not loaded the peers' assignments")

// chooseStickyRevision keeps key on the revision assigned to it while that
// revision is covered, so a share change moves only sessions not seen
// before.
// It returns the same values as chooseRevision.
// assignShares are the shares a new session is assigned by: the pool-wide
// shares of the revisions the request's trafficSplit route targets, or of the
// default traffic.
// They are empty while the matched route has no covered revision.
// reachable holds the covered revisions that default traffic or any route
// reaches, and an assignment to one of them is kept.
// A turn that does not match the session's usual route therefore leaves the
// assignment, and a class removed from the split loses its sessions.
// Steady state assigns keys too, so a session already live when a second
// revision turns Ready keeps the revision it started on.
func (c *Screener) chooseStickyRevision(
	ctx context.Context,
	request *fwksched.InferenceRequest,
	endpoints []fwksched.Endpoint,
	shares map[string]float64,
	capped map[string]struct{},
	assignShares map[string]float64,
	reachable map[string]struct{},
	key uint64,
	keySource selectionSource,
) (string, string, selectionSource) {
	// Assignments follow the Pod watch, not a request's endpoints, so a
	// request routed to a subset of the pool cannot reassign its session.
	// assignShares and reachable come from the snapshot the request's own
	// shares were taken from, so a Pod update during screening cannot re-pick
	// a session that this request then serves on its old revision.
	isCovered := func(revision string) bool {
		_, ok := reachable[revision]
		return ok
	}
	pick := func() string { return pickRendezvousRevision(assignShares, key) }
	loaded := c.stickyLoaded()
	if !loaded {
		// Before the table loads, a covered assignment already received is
		// kept and counts as a use, so a session in use does not expire.
		// The empty pick makes Assign store nothing for any other session.
		pick = func() string { return "" }
	}
	revision, reused, err := c.sticky.Assign(ctx, c.stickySyncer, key, isCovered, pick)
	// An assignment that found no room was not stored, so there is nothing to
	// send.
	if revision != "" && !reused && !errors.Is(err, stickytable.ErrFull) {
		// One waiting signal is enough, since a publish sends every changed
		// shard.
		select {
		case c.stickyAssigned <- struct{}{}:
		default:
		}
	}
	// No revision is left while the table loads, or while assignShares is
	// empty, when the check below serves the request by its own shares.
	if revision == "" && !loaded {
		// A session this replica has not seen may be held by a peer whose
		// shards have not arrived, so it is served by rendezvous and not
		// stored, and a later request gets the peer's assignment.
		recordSticky(c.typedName.Name, stickyNotLoaded)
		revision = pickRendezvousRevision(assignShares, key)
	}
	if errors.Is(err, stickytable.ErrFull) {
		recordSticky(c.typedName.Name, stickyFull)
	}
	// A shard that filled up during GetOrSet returns ErrFull joined with the
	// GetOrSet failure, so that failure is recorded too.
	if failure := withoutErrFull(err); failure != nil {
		// The local pick still serves the request, so a slow or failing
		// syncer degrades to plain rendezvous.
		recordSticky(c.typedName.Name, stickyCoordinationError)
		log.FromContext(ctx).Error(failure, "Sticky first assignment failed; using the local pick", "plugin", c.typedName.Name)
	}
	// An assigned revision missing from this request's endpoints serves this
	// request by rendezvous, and the assignment stays for later requests.
	if _, inRequest := shares[revision]; !inRequest {
		revision, reused = pickRendezvousRevision(shares, key), false
	}
	if len(shares) <= 1 {
		return revision, revision, sourceSingle
	}
	source := keySource
	if reused {
		source = sourceSticky
	}
	// Overflow moves this request only, and the stored assignment stays.
	return revision, c.overflowRevision(ctx, request, endpoints, shares, capped, revision, func(withRoom map[string]float64) string {
		return pickRendezvousRevision(withRoom, key)
	}), source
}

// withoutErrFull returns err without stickytable.ErrFull, or nil when err
// holds nothing else.
func withoutErrFull(err error) error {
	var joined interface{ Unwrap() []error }
	if !errors.As(err, &joined) {
		if errors.Is(err, stickytable.ErrFull) {
			return nil
		}
		return err
	}
	var rest []error
	for _, e := range joined.Unwrap() {
		if e = withoutErrFull(e); e != nil {
			rest = append(rest, e)
		}
	}
	return errors.Join(rest...)
}

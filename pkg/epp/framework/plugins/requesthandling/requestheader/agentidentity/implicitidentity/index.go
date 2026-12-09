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

package implicitidentity

import (
	"fmt"
	"sync"
	"time"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/common/duration"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
)

// Default parameter values.
const (
	defaultBlockSizeTokens         = 64
	defaultContinuationSlackTokens = 16
	defaultMaxThreads              = 100000
	defaultEvictionTTLSeconds      = 3600
	defaultEvictionSweepSeconds    = 60
)

// Config configures implicit identity. An unset field selects its default.
type Config struct {
	// BlockSizeTokens is the block length in tokens. Default 64.
	BlockSizeTokens int `json:"blockSizeTokens,omitempty"`
	// ContinuationSlackTokens is how many of a thread tip's last prompt
	// tokens the next request does not have to match: full blocks that end
	// within the slack are not required, and the tokens beyond the last
	// required block are compared as one tail hash instead of per block. The
	// slack absorbs differences in how a model's chat template renders the
	// end of a prompt once it becomes history: the generation prompt and
	// empty think tags. It must cover their worst case; the tokens within it
	// are never compared, so two requests differing only there share a
	// thread. 0 requires every full block to match. Default 16.
	ContinuationSlackTokens *int `json:"continuationSlackTokens,omitempty"`
	// MaxThreads caps the threads kept. When the table is full, a request
	// that continues no thread is not recorded. Default 100000.
	MaxThreads int `json:"maxThreads,omitempty"`
	// EvictionTTLSeconds is how long a thread is kept without a request. A
	// conversation that returns later starts a new thread. Default 3600.
	EvictionTTLSeconds float64 `json:"evictionTtlSeconds,omitempty"`
	// EvictionSweepSeconds is how often idle threads are removed. Default 60.
	EvictionSweepSeconds float64 `json:"evictionSweepSeconds,omitempty"`
	// TokenizedPromptProducerName is the name of the token producer whose
	// tokens are read. Empty selects the producer with the default name.
	TokenizedPromptProducerName string `json:"tokenizedPromptProducerName,omitempty"`
}

// ApplyDefaults fills unset fields with their defaults. Run after decode and
// before Validate.
func (c *Config) ApplyDefaults() {
	if c.BlockSizeTokens == 0 {
		c.BlockSizeTokens = defaultBlockSizeTokens
	}
	if c.ContinuationSlackTokens == nil {
		slack := defaultContinuationSlackTokens
		c.ContinuationSlackTokens = &slack
	}
	if c.MaxThreads == 0 {
		c.MaxThreads = defaultMaxThreads
	}
	if c.EvictionTTLSeconds == 0 {
		c.EvictionTTLSeconds = defaultEvictionTTLSeconds
	}
	if c.EvictionSweepSeconds == 0 {
		c.EvictionSweepSeconds = defaultEvictionSweepSeconds
	}
}

// Validate rejects values the index cannot use. It expects a config already
// passed through ApplyDefaults.
func (c *Config) Validate() error {
	switch {
	case c.BlockSizeTokens < 1:
		return fmt.Errorf("blockSizeTokens must be >= 1, got %d", c.BlockSizeTokens)
	case *c.ContinuationSlackTokens < 0:
		return fmt.Errorf("continuationSlackTokens must be >= 0, got %d", *c.ContinuationSlackTokens)
	case c.MaxThreads < 1:
		return fmt.Errorf("maxThreads must be >= 1, got %d", c.MaxThreads)
	}
	if _, err := duration.FromSeconds("evictionTtlSeconds", c.EvictionTTLSeconds); err != nil {
		return err
	}
	_, err := duration.FromSeconds("evictionSweepSeconds", c.EvictionSweepSeconds)
	return err
}

// SweepInterval is how often EvictIdle should run.
func (c *Config) SweepInterval() time.Duration {
	return secondsToDuration(c.EvictionSweepSeconds)
}

func secondsToDuration(s float64) time.Duration {
	return time.Duration(s * float64(time.Second))
}

// threadRecord is one thread and its tip, the newest request on it.
type threadRecord struct {
	id       string
	lastSeen time.Time
	// prefixLen is the number of leading tip blocks the next request must
	// match, and prefixKey is the hash of the last of them.
	prefixLen int
	prefixKey prefixhash.BlockHash
	// inFlight is set while the request ResolveRequest assigned to the thread
	// has not completed, and requestID names that request. A request arriving
	// then cannot be that conversation's next turn, so it starts a new thread;
	// see ResolveRequest. The completion is reported with the same request
	// id, so a report for another request of the thread cannot clear it.
	inFlight  bool
	requestID string
	// doneSeq orders idle threads by completion: the conversation that
	// finished first tends to send its next turn first, so among otherwise
	// indistinguishable candidates the earliest completion wins.
	doneSeq uint64
	// The tail check: the tip's tokens beyond the last required block, up to
	// the slack, hashed as one sequence. Block hashes alone cannot tell two
	// conversations apart whose first messages differ inside the region
	// after the last required block; the tail hash can, at token granularity.
	tailStart int
	tailLen   int
	tailHash  uint64
}

// Index is the thread table. It is safe for concurrent use. Methods ending
// in Locked expect mu to be held.
type Index struct {
	mu  sync.Mutex
	cfg Config
	// slackTokens and ttl are the config values in the form the index uses.
	slackTokens int
	ttl         time.Duration

	seq     uint64
	threads map[string]*threadRecord
	// byPrefix maps a tip's prefixKey to the threads whose tips hold it. A
	// chained hash covers every block before it, so one key identifies the
	// whole prefix. Threads that forked from identical content share a key;
	// the matcher tells them apart by the tail hash and their in-flight
	// state; requests identical in every compared token remain ambiguous.
	byPrefix map[prefixhash.BlockHash][]*threadRecord
}

// NewIndex builds an empty thread table. It expects a config already passed
// through ApplyDefaults and Validate.
func NewIndex(cfg Config) *Index {
	return &Index{
		cfg:         cfg,
		slackTokens: *cfg.ContinuationSlackTokens,
		ttl:         secondsToDuration(cfg.EvictionTTLSeconds),
		threads:     make(map[string]*threadRecord),
		byPrefix:    make(map[prefixhash.BlockHash][]*threadRecord),
	}
}

// EvictIdle removes the threads that had no request for longer than the
// eviction TTL. It is meant to run periodically, off the request path.
func (ix *Index) EvictIdle(now time.Time) {
	ix.mu.Lock()
	defer ix.mu.Unlock()

	for id, rec := range ix.threads {
		if now.Sub(rec.lastSeen) > ix.ttl {
			ix.removePrefixLocked(rec)
			delete(ix.threads, id)
		}
	}
}

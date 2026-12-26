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

package capture

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"sync"
	"sync/atomic"
	"time"

	approxprefixconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix/constants"
)

// HashSchemePrefixHash names block hashes computed by
// prefixhash.GetBlockHashes over the prompt's tokens.
const HashSchemePrefixHash = "prefixhash"

// Default bounds of a capture.
const (
	DefaultSampleRate = 1.0
	DefaultDuration   = 5 * time.Minute
	// DefaultMaxBytes is also the most a capture may hold.
	DefaultMaxBytes = 50 << 20
	// DefaultBlockSize is the approximate prefix producer's default block
	// size, so that with the producer's defaults a record holds the hashes
	// the producer matched.
	DefaultBlockSize = 64
	// DefaultPrefixProducer is the producer that plugins read when they name
	// none.
	DefaultPrefixProducer = approxprefixconstants.ApproxPrefixCachePluginType
)

// Limits on what one start request can ask for.
const (
	MaxDuration = time.Hour
	// MinBlockSize is vLLM's default block size. Each block of a prompt costs
	// a hash on the request path.
	MinBlockSize = 16
)

// Reasons a capture stops, as Status reports them.
const (
	StopDuration   = "duration"
	StopMaxBytes   = "maxBytes"
	StopRequested  = "requested"
	StopClientGone = "clientGone"
)

// States of a capture, as Status reports them.
const (
	StateIdle    = "idle"
	StateRunning = "running"
	StateStopped = "stopped"
)

// queueLen is the number of sampled decisions that wait for the writer before
// Finish drops records.
const queueLen = 1024

// ErrRunning is returned by Start while a capture runs.
var ErrRunning = errors.New("a capture is running")

// Config bounds a capture. A zero field takes its default.
type Config struct {
	// SampleRate is the fraction of scheduling decisions recorded, in (0, 1].
	SampleRate float64
	// Duration stops the capture once it has run this long, at most
	// MaxDuration.
	Duration time.Duration
	// MaxBytes stops the capture when the next decision's records would take
	// its NDJSON past this many bytes, at most DefaultMaxBytes.
	MaxBytes int64
	// BlockSize is the length, in tokens, of the prompt blocks the records'
	// hashes cover, at least MinBlockSize.
	BlockSize int
	// PrefixProducer names the prefix producer whose match on the picked
	// endpoint a record holds as its predicted cached tokens.
	PrefixProducer string
}

func (c Config) withDefaults() (Config, error) {
	if c.SampleRate == 0 {
		c.SampleRate = DefaultSampleRate
	}
	if c.Duration == 0 {
		c.Duration = DefaultDuration
	}
	if c.MaxBytes == 0 {
		c.MaxBytes = DefaultMaxBytes
	}
	if c.BlockSize == 0 {
		c.BlockSize = DefaultBlockSize
	}
	if c.PrefixProducer == "" {
		c.PrefixProducer = DefaultPrefixProducer
	}
	switch {
	case math.IsNaN(c.SampleRate) || c.SampleRate <= 0 || c.SampleRate > 1:
		return c, fmt.Errorf("sample rate %v is not in (0, 1]", c.SampleRate)
	case c.Duration < 0 || c.Duration > MaxDuration:
		return c, fmt.Errorf("duration %v is not in (0, %v]", c.Duration, MaxDuration)
	case c.MaxBytes < 0 || c.MaxBytes > DefaultMaxBytes:
		return c, fmt.Errorf("max bytes %d is not in (0, %d]", c.MaxBytes, DefaultMaxBytes)
	case c.BlockSize < MinBlockSize:
		return c, fmt.Errorf("block size %d is below %d tokens", c.BlockSize, MinBlockSize)
	}
	return c, nil
}

// Recorder runs at most one capture at a time and keeps the most recent one
// readable. The zero value is ready to use, and a nil Recorder samples
// nothing.
type Recorder struct {
	// running is the capture that samples decisions, nil when none runs.
	running atomic.Pointer[Session]

	mu   sync.Mutex // serializes Start
	last *Session   // most recent capture, running or stopped
}

// Start starts a capture with cfg. It returns ErrRunning while another
// capture runs.
func (r *Recorder) Start(cfg Config) (*Session, error) {
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, err
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.running.Load() != nil {
		return nil, ErrRunning
	}
	s := newSession(r, cfg)
	r.last = s
	r.running.Store(s)
	go s.run(time.NewTimer(cfg.Duration))
	return s, nil
}

// Stop stops the running capture, if any, and returns the most recent
// capture, or nil before the first Start.
func (r *Recorder) Stop() *Session {
	if s := r.running.Load(); s != nil {
		s.stop(StopRequested)
	}
	return r.Last()
}

// Last returns the most recent capture, running or stopped, or nil before the
// first Start.
func (r *Recorder) Last() *Session {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.last
}

// Status returns the most recent capture's status, or an idle status before
// the first Start.
func (r *Recorder) Status() Status {
	if s := r.Last(); s != nil {
		return s.Status()
	}
	return Status{State: StateIdle}
}

// Sample returns the running capture when it records the current scheduling
// decision, and nil when no capture runs or the capture's sample rate skips
// the decision. With no capture running it costs one atomic load.
func (r *Recorder) Sample() *Session {
	if r == nil {
		return nil
	}
	s := r.running.Load()
	if s == nil {
		return nil
	}
	s.decisions.Add(1)
	if s.cfg.SampleRate < 1 && rand.Float64() >= s.cfg.SampleRate { //#nosec G404 -- request sampling, not security-sensitive
		return nil
	}
	s.sampled.Add(1)
	return s
}

// Session is one capture: its bounds, the NDJSON records it holds, and its
// counters.
type Session struct {
	recorder *Recorder
	cfg      Config
	start    time.Time

	// queue holds sampled decisions' records until the writer appends them
	// to buf.
	queue chan []Record
	// done is closed when the capture stops, and writerDone once the writer
	// has appended the records queued before the stop.
	done       chan struct{}
	writerDone chan struct{}
	stopOnce   sync.Once

	// ingest orders Finish against stop: once closed is set, no Finish
	// queues records.
	ingest sync.RWMutex
	closed bool

	decisions, sampled, dropped, unfinished atomic.Int64

	mu      sync.Mutex
	buf     []byte // one NDJSON line per record; bytes below len(buf) never change
	records int64
	// full is set when a decision's records did not fit in MaxBytes; no
	// later records are appended, so the capture has no gaps.
	full       bool
	changed    chan struct{} // closed and replaced when buf grows
	stopReason string
	stopTime   time.Time
}

func newSession(r *Recorder, cfg Config) *Session {
	return &Session{
		recorder:   r,
		cfg:        cfg,
		start:      time.Now(),
		queue:      make(chan []Record, queueLen),
		done:       make(chan struct{}),
		writerDone: make(chan struct{}),
		changed:    make(chan struct{}),
	}
}

// BlockSize is the length, in tokens, of the prompt blocks the capture's
// hashes cover.
func (s *Session) BlockSize() int {
	return s.cfg.BlockSize
}

// PrefixProducer names the prefix producer whose match the capture's records
// hold.
func (s *Session) PrefixProducer() string {
	return s.cfg.PrefixProducer
}

// Done is closed when the capture stops.
func (s *Session) Done() <-chan struct{} {
	return s.done
}

// Hold returns the records of a sampled decision, for Finish to write when
// the response ends. measuredProfile names the profile whose pick the
// response's cached tokens describe.
func (s *Session) Hold(records []Record, measuredProfile string) *Pending {
	return &Pending{session: s, records: records, measured: measuredProfile}
}

// Status returns the capture's state, bounds and counters.
func (s *Session) Status() Status {
	start := s.start
	st := Status{
		State:          StateRunning,
		StartTime:      &start,
		SampleRate:     s.cfg.SampleRate,
		Duration:       s.cfg.Duration.String(),
		MaxBytes:       s.cfg.MaxBytes,
		BlockSize:      s.cfg.BlockSize,
		PrefixProducer: s.cfg.PrefixProducer,
		Decisions:      s.decisions.Load(),
		Sampled:        s.sampled.Load(),
		Dropped:        s.dropped.Load(),
		Unfinished:     s.unfinished.Load(),
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	st.Records, st.Bytes = s.records, int64(len(s.buf))
	if s.stopReason != "" {
		stop := s.stopTime
		st.State, st.StopReason, st.StopTime = StateStopped, s.stopReason, &stop
	}
	return st
}

// WriteRecords writes the capture's records to w as NDJSON. While the capture
// runs it waits for new records and writes them, flushing w after each write
// when w has a Flush method, and returns once the capture has stopped and its
// last record is written. If ctx ends first, or a write fails, the reader is
// gone: the capture stops with StopClientGone.
func (s *Session) WriteRecords(ctx context.Context, w io.Writer) error {
	flusher, _ := w.(interface{ Flush() })
	written := 0
	for {
		s.mu.Lock()
		unwritten, changed := s.buf[written:], s.changed
		s.mu.Unlock()
		if len(unwritten) > 0 {
			if _, err := w.Write(unwritten); err != nil {
				s.stop(StopClientGone)
				return err
			}
			written += len(unwritten)
			if flusher != nil {
				flusher.Flush()
			}
			continue
		}
		select {
		case <-changed:
			continue
		case <-ctx.Done():
			s.stop(StopClientGone)
			return ctx.Err()
		case <-s.writerDone:
		}
		// The writer has exited, so buf is final.
		s.mu.Lock()
		unwritten = s.buf[written:]
		s.mu.Unlock()
		if len(unwritten) == 0 {
			return nil
		}
		if _, err := w.Write(unwritten); err != nil {
			return err
		}
		if flusher != nil {
			flusher.Flush()
		}
		return nil
	}
}

// run appends queued records to buf until the capture stops, then appends
// the records queued before the stop.
func (s *Session) run(timer *time.Timer) {
	defer close(s.writerDone)
	defer timer.Stop()
	for {
		select {
		case records := <-s.queue:
			s.write(records)
		case <-timer.C:
			s.stop(StopDuration)
		case <-s.done:
			for {
				select {
				case records := <-s.queue:
					s.write(records)
				default:
					return
				}
			}
		}
	}
}

// write appends one decision's records to buf. When they do not fit in
// MaxBytes it stops the capture, and counts these records and all later ones
// as dropped.
func (s *Session) write(records []Record) {
	var lines bytes.Buffer
	encoder := json.NewEncoder(&lines)
	for i := range records {
		if err := encoder.Encode(&records[i]); err != nil {
			s.dropped.Add(int64(len(records)))
			return
		}
	}
	s.mu.Lock()
	size := len(s.buf) + lines.Len()
	if s.full || int64(size) > s.cfg.MaxBytes {
		s.full = true
		s.mu.Unlock()
		s.dropped.Add(int64(len(records)))
		s.stop(StopMaxBytes)
		return
	}
	if size > cap(s.buf) {
		// append could leave a capacity above MaxBytes.
		grown := make([]byte, len(s.buf), max(size, min(2*cap(s.buf), int(s.cfg.MaxBytes))))
		copy(grown, s.buf)
		s.buf = grown
	}
	s.buf = append(s.buf, lines.Bytes()...)
	s.records += int64(len(records))
	close(s.changed)
	s.changed = make(chan struct{})
	s.mu.Unlock()
}

// stop ends the capture: it samples no more decisions and queues no more
// records. The writer then appends the records queued before the stop.
func (s *Session) stop(reason string) {
	s.stopOnce.Do(func() {
		s.recorder.running.CompareAndSwap(s, nil)
		s.ingest.Lock()
		s.closed = true
		s.ingest.Unlock()
		s.mu.Lock()
		s.stopReason, s.stopTime = reason, time.Now()
		s.mu.Unlock()
		close(s.done)
	})
}

// Pending holds the records of a sampled scheduling decision until the
// response ends.
type Pending struct {
	session *Session
	records []Record
	// measured is the profile that EngineCachedTokens belongs to.
	measured string
}

// SetFirstToken puts the time from the decision to the first token on every
// record: the profile whose endpoint computes the first token, such as
// prefill in disaggregated serving, need not be the primary one. A zero
// firstToken leaves the records without it.
func (p *Pending) SetFirstToken(firstToken time.Time) {
	if firstToken.IsZero() {
		return
	}
	for i := range p.records {
		ms := float64(firstToken.Sub(p.records[i].Time)) / float64(time.Millisecond)
		p.records[i].TTFTMs = &ms
	}
}

// Finish queues the records for writing, with engineCachedTokens on the
// record of the measured profile. It never blocks: when the queue is full the
// records are dropped, and when the capture has stopped they are unfinished;
// Status counts both.
func (p *Pending) Finish(engineCachedTokens *int) {
	for i := range p.records {
		if p.records[i].Profile == p.measured {
			p.records[i].EngineCachedTokens = engineCachedTokens
		}
	}
	s := p.session
	s.ingest.RLock()
	defer s.ingest.RUnlock()
	if s.closed {
		s.unfinished.Add(int64(len(p.records)))
		return
	}
	select {
	case s.queue <- p.records:
	default:
		s.dropped.Add(int64(len(p.records)))
	}
}

// Status reports a capture. Decisions and Sampled count scheduling decisions;
// the other counters count records.
type Status struct {
	State      string     `json:"state"`
	StopReason string     `json:"stopReason,omitempty"`
	StartTime  *time.Time `json:"startTime,omitempty"`
	StopTime   *time.Time `json:"stopTime,omitempty"`
	SampleRate float64    `json:"sampleRate,omitempty"`
	Duration   string     `json:"duration,omitempty"`
	MaxBytes   int64      `json:"maxBytes,omitempty"`
	BlockSize  int        `json:"blockSize,omitempty"`
	// PrefixProducer names the prefix producer whose match the records hold as
	// predicted cached tokens.
	PrefixProducer string `json:"prefixMatchInfoProducerName,omitempty"`
	// Decisions counts the scheduling decisions made while the capture ran,
	// and Sampled the ones it recorded.
	Decisions int64 `json:"decisions"`
	Sampled   int64 `json:"sampled"`
	// Records and Bytes are what the capture holds.
	Records int64 `json:"records"`
	Bytes   int64 `json:"bytes"`
	// Dropped counts records lost because the write queue was full, or because
	// the capture had reached MaxBytes.
	Dropped int64 `json:"dropped"`
	// Unfinished counts records of sampled decisions whose response ended
	// after the capture stopped.
	Unfinished int64 `json:"unfinished"`
}
